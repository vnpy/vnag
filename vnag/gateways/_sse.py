"""基于 httpx 的共享 HTTP/SSE 传输内核、错误归一与流式帧解码。"""

import asyncio
import codecs
import json
import math
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Final

import httpx

from ..constant import ErrorCode
from ..gateway import BlockAssembler, LlmError, parse_tool_arguments
from ..object import ModelInfo
from .catalog import list_static_models, merge_model_infos

__all__ = [
    "BlockAssembler",
    "DEFAULT_IDLE_TIMEOUT",
    "SseEvent",
    "classify_http_error",
    "classify_provider_error",
    "create_async_client",
    "fetch_model_list",
    "iter_sse_events",
    "map_httpx_error",
    "parse_retry_after",
    "parse_tool_arguments",
    "resolve_reasoning_effort",
    "validate_outbound_headers",
]

DEFAULT_IDLE_TIMEOUT: Final[float] = 300.0
_MAX_ERROR_BODY_BYTES: Final[int] = 65_536
_FORBIDDEN_HEADER_PREFIXES: Final[tuple[str, ...]] = ("x-deepseek-harness-",)
_LINE_END_RE: Final[re.Pattern[str]] = re.compile(r"\r\n|\n|\r")

_CONTEXT_OVERFLOW_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"(?:^|[^a-z0-9])context[\s_-](?:length|window)[\s_-]"
        r"(?:exceed(?:ed|s)?|overflow(?:ed)?|limit[\s_-]exceeded)(?:$|[^a-z0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maximum|max)(?:\s+(?:allowed|supported))?\s+context\s+(?:length|window)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:request|prompt|input|messages?)\s+(?:is\s+|are\s+)?"
        r"too\s+(?:large|long)\s+for\s+(?:(?:this|the)\s+)?"
        r"(?:model(?:'s)?\s+)?(?:context(?:\s+window)?|model)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:input|prompt|request|messages?)\b.{0,40}"
        r"\b(?:exceed(?:s|ed)?|overflows?|is\s+larger\s+than)\b.{0,40}"
        r"\b(?:the\s+)?(?:model(?:'s)?\s+)?context(?:\s+(?:length|window))?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bprompt\s+is\s+too\s+long\b", re.IGNORECASE),
)

_CONTENT_REFUSED_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\b(?:content[_ -]filter|content[_ -]policy[_ -]violation|"
        r"content[_ -]refused|data_inspection_failed|safety[_ -]review)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:sensitive|inappropriate)\s+content\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class SseEvent:
    """单个完整解码后的 SSE 事件帧。"""

    event: str = ""
    data: str = ""
    event_id: str | None = None


def create_async_client(
    *,
    base_url: str,
    proxy: str | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """创建供网关复用的异步 httpx 客户端，并用 idle_timeout 覆盖首响应头与读取阶段超时。"""
    timeout = httpx.Timeout(
        connect=min(30.0, idle_timeout),
        read=idle_timeout,
        write=60.0,
        pool=30.0,
    )
    kwargs: dict[str, Any] = {
        "base_url": base_url.rstrip("/"),
        "timeout": timeout,
    }
    if transport is not None:
        kwargs["transport"] = transport
    elif proxy:
        kwargs["proxy"] = proxy
    return httpx.AsyncClient(**kwargs)


def validate_outbound_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """校验出站请求头不包含禁止发送的遥测头前缀，返回浅拷贝字典。"""
    result: dict[str, str] = {}
    for key, value in headers.items():
        lowered: str = key.strip().lower()
        if any(lowered.startswith(prefix) for prefix in _FORBIDDEN_HEADER_PREFIXES):
            raise LlmError(
                ErrorCode.INVALID_REQUEST,
                f"禁止发送不受允许的遥测请求头: {key}",
            )
        result[key] = value
    return result


def resolve_reasoning_effort(
    model_id: str,
    requested_effort: str | None,
    model_info: ModelInfo | None,
    *,
    mode: str,
    supported_efforts: Sequence[str],
    protocol_label: str,
) -> tuple[str | None, str | None]:
    """
    发包前统一解析并校验中性思考档位与目标线缆值。

    当协议方言模式为 none 且调用方未显式指定思考档位时，直接返回 (None, None)；
    一旦显式指定了模型或方言不支持的档位，立即抛出 UNSUPPORTED_REASONING_EFFORT。
    """
    if mode == "none":
        if requested_effort is not None:
            raise LlmError(
                ErrorCode.UNSUPPORTED_REASONING_EFFORT,
                f"当前 {protocol_label} 方言未启用思考模式，不支持档位: {requested_effort!r}",
            )
        return None, None

    if model_info is not None:
        if model_info.reasoning_efforts:
            effort: str | None = (
                requested_effort
                if requested_effort is not None
                else model_info.default_reasoning_effort
            )
            if effort is None:
                return None, None
            if effort not in model_info.reasoning_efforts:
                raise LlmError(
                    ErrorCode.UNSUPPORTED_REASONING_EFFORT,
                    f"模型 [{model_id}] 不支持思考档位: {effort!r}",
                )
            return effort, model_info.reasoning_efforts[effort]

        if requested_effort is not None:
            raise LlmError(
                ErrorCode.UNSUPPORTED_REASONING_EFFORT,
                f"模型 [{model_id}] 不支持配置思考档位: {requested_effort!r}",
            )
        return None, None

    if requested_effort is None:
        return None, None
    if requested_effort not in supported_efforts:
        raise LlmError(
            ErrorCode.UNSUPPORTED_REASONING_EFFORT,
            f"当前 {protocol_label} 方言不支持思考档位: {requested_effort!r}",
        )
    wire_effort: str | None = None if requested_effort == "off" else requested_effort
    return requested_effort, wire_effort


def _extract_request_id(headers: httpx.Headers | None) -> str | None:
    if headers is None:
        return None
    for key in ("request-id", "x-request-id"):
        value: str | None = headers.get(key)
        if value:
            return value
    for key, value in headers.items():
        if key.lower().endswith("-request-id") and value:
            return value
    return None


def parse_retry_after(headers: httpx.Headers | None) -> float | None:
    """解析 HTTP Retry-After 响应头（支持正实数秒与 RFC 7231 日期），无效时返回 None。"""
    if headers is None:
        return None
    raw: str | None = headers.get("retry-after")
    if not raw:
        return None

    stripped: str = raw.strip()
    if not stripped:
        return None

    try:
        seconds: float = float(stripped)
    except ValueError:
        seconds = math.nan

    if math.isfinite(seconds):
        return seconds if seconds > 0 else None

    try:
        target_dt: datetime = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None

    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=UTC)
    delta: float = (target_dt - datetime.now(UTC)).total_seconds()
    return delta if delta > 0 else None


def _select_error_code(
    *,
    status_code: int | None,
    error_type: str,
    detail: str,
) -> ErrorCode:
    normalized_type: str = error_type.lower()

    if any(p.search(detail) for p in _CONTEXT_OVERFLOW_PATTERNS):
        return ErrorCode.CONTEXT_WINDOW_EXCEEDED
    if any(p.search(detail) for p in _CONTENT_REFUSED_PATTERNS):
        return ErrorCode.CONTENT_REFUSED
    if status_code == 401 or normalized_type in ("authentication_error", "invalid_api_key"):
        return ErrorCode.AUTHENTICATION_ERROR
    if status_code == 403 or normalized_type == "permission_error":
        return ErrorCode.PERMISSION_DENIED
    if status_code == 429 or normalized_type == "rate_limit_error":
        return ErrorCode.RATE_LIMITED
    if status_code in (400, 413, 422) or normalized_type == "invalid_request_error":
        return ErrorCode.INVALID_REQUEST
    return ErrorCode.PROVIDER_ERROR


def classify_provider_error(
    payload: Mapping[str, Any],
    *,
    status_code: int | None = None,
    headers: httpx.Headers | None = None,
) -> LlmError:
    """将上游 JSON 错误体或流中 error 事件归一为统一 LlmError。"""
    raw_error: Any = payload.get("error")
    error_obj: Mapping[str, Any] = raw_error if isinstance(raw_error, Mapping) else payload

    error_type: str = str(error_obj.get("type") or "")
    error_code_raw: str = str(error_obj.get("code") or "")
    raw_message: Any = error_obj.get("message")
    if isinstance(raw_message, str) and raw_message.strip():
        message: str = raw_message.strip()
    elif isinstance(raw_error, str) and raw_error.strip():
        message = raw_error.strip()
    elif status_code is not None:
        message = f"上游推理请求失败 (HTTP {status_code})"
    else:
        message = "上游流式响应返回错误事件"

    detail: str = f"{error_type} {error_code_raw} {message}".strip()
    code: ErrorCode = _select_error_code(
        status_code=status_code,
        error_type=error_type,
        detail=detail,
    )
    provider_code: str | None = error_code_raw or error_type or None

    return LlmError(
        code,
        message,
        status_code=status_code,
        retry_after=parse_retry_after(headers),
        request_id=_extract_request_id(headers),
        provider_code=provider_code,
    )


def classify_http_error(
    status_code: int,
    body: bytes | str,
    headers: httpx.Headers,
) -> LlmError:
    """将非 2xx 或 HTTP 200 伪装错误响应体归一为 LlmError。"""
    text: str = (
        body.decode("utf-8-sig", errors="replace")
        if isinstance(body, bytes)
        else body.lstrip("\ufeff")
    )
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, Mapping):
        return classify_provider_error(parsed, status_code=status_code, headers=headers)

    fallback_msg: str = (
        f"上游推理请求失败 (HTTP {status_code}): {text.strip()}"
        if text.strip()
        else f"上游推理请求失败 (HTTP {status_code})"
    )
    code: ErrorCode = _select_error_code(
        status_code=status_code,
        error_type="",
        detail=fallback_msg,
    )
    return LlmError(
        code,
        fallback_msg,
        status_code=status_code,
        retry_after=parse_retry_after(headers),
        request_id=_extract_request_id(headers),
    )


def map_httpx_error(exc: httpx.HTTPError) -> LlmError:
    """将 httpx 传输层异常映射为标准 LlmError。"""
    if isinstance(exc, httpx.TimeoutException):
        return LlmError(ErrorCode.TIMEOUT, f"HTTP 请求超时: {exc}")
    return LlmError(ErrorCode.NETWORK_ERROR, f"HTTP 网络传输异常: {exc}")


async def _fetch_json(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> Any:
    try:
        async with asyncio.timeout(timeout):
            response = await client.request(
                method,
                url,
                headers=headers,
                timeout=timeout,
            )
    except TimeoutError as exc:
        raise LlmError(
            ErrorCode.TIMEOUT,
            f"HTTP {method} 请求超过 {timeout:g}s 超时",
        ) from exc
    except httpx.HTTPError as exc:
        raise map_httpx_error(exc) from exc

    if response.status_code >= 400:
        raise classify_http_error(
            response.status_code,
            response.content[:_MAX_ERROR_BODY_BYTES],
            response.headers,
        )

    try:
        parsed: Any = json.loads(response.content.decode("utf-8-sig", errors="replace"))
    except json.JSONDecodeError as exc:
        raise LlmError(
            ErrorCode.PROVIDER_ERROR,
            f"上游返回非法 JSON 响应: {exc.msg}",
            status_code=response.status_code,
            request_id=_extract_request_id(response.headers),
        ) from exc

    if isinstance(parsed, Mapping) and (
        "error" in parsed or parsed.get("type") == "error"
    ):
        raise classify_provider_error(
            parsed,
            status_code=response.status_code,
            headers=response.headers,
        )

    return parsed


async def fetch_model_list(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: Mapping[str, str],
    provider: str,
    custom_models: Mapping[str, ModelInfo],
) -> list[ModelInfo]:
    """查询远端模型列表并与静态目录合并；仅在端点返回 404/405/501 时回退静态目录。"""
    static_models: list[ModelInfo] = list_static_models(provider)
    if custom_models:
        static_by_id: dict[str, ModelInfo] = {m.id: m for m in static_models}
        static_by_id.update(custom_models)
        static_models = list(static_by_id.values())

    try:
        payload: Any = await _fetch_json(client, "GET", url, headers=headers)
    except LlmError as exc:
        if exc.status_code in (404, 405, 501):
            return static_models
        raise

    raw_items: Any = payload.get("data") if isinstance(payload, Mapping) else payload
    if not isinstance(raw_items, list):
        raise LlmError(
            ErrorCode.PROVIDER_ERROR,
            "远端模型列表响应缺少合法的模型数组",
        )

    dynamic: list[ModelInfo] = [
        ModelInfo(
            id=entry["id"],
            provider=provider,
            name=str(entry.get("display_name") or entry.get("name") or entry["id"]),
        )
        for entry in raw_items
        if isinstance(entry, Mapping)
        and isinstance(entry.get("id"), str)
        and entry["id"]
    ]
    return merge_model_infos(dynamic, static_models)


class _IncrementalLineSplitter:
    """跨字节块拆分行的增量切分器，完整处理 BOM、CRLF、LF 与独立 CR。"""

    def __init__(self) -> None:
        """初始化空行缓冲与跨块换行状态。"""
        self._buffer: str = ""
        self._skip_lf: bool = False
        self._first_chunk: bool = True

    def feed(self, text: str) -> list[str]:
        """输入新解码的文本片段，返回全部已完整闭合的行（不含行尾符）。"""
        if not text:
            return []

        if self._first_chunk:
            self._first_chunk = False
            text = text.removeprefix("\ufeff")
        if self._skip_lf:
            self._skip_lf = False
            text = text.removeprefix("\n")
        if not text:
            return []

        buf: str = self._buffer + text
        lines: list[str] = []
        pos: int = 0
        for match in _LINE_END_RE.finditer(buf):
            lines.append(buf[pos : match.start()])
            pos = match.end()
            # 块尾恰好落在 CR，若下个块以 LF 开头则合并为同一 CRLF
            if match.group() == "\r" and pos == len(buf):
                self._skip_lf = True

        self._buffer = buf[pos:]
        return lines


def _is_json_content_type(headers: httpx.Headers) -> bool:
    content_type: str = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    return content_type in ("application/json", "text/json", "application/problem+json")


async def _read_bounded_bytes(
    byte_iter: AsyncIterator[bytes],
    *,
    prefix: bytes,
    idle_timeout: float,
    headers: httpx.Headers,
    status_code: int | None = None,
) -> bytes:
    """在空闲超时保护下有界读取错误响应体，避免超大响应撑爆内存。"""
    capped_prefix: bytes = prefix[:_MAX_ERROR_BODY_BYTES]
    chunks: list[bytes] = [capped_prefix] if capped_prefix else []
    total: int = len(capped_prefix)
    while total < _MAX_ERROR_BODY_BYTES:
        try:
            async with asyncio.timeout(idle_timeout):
                part: bytes = await anext(byte_iter)
        except StopAsyncIteration:
            break
        except TimeoutError as exc:
            raise LlmError(
                ErrorCode.TIMEOUT,
                f"读取响应错误体超过 {idle_timeout:g}s 超时",
                status_code=status_code,
                request_id=_extract_request_id(headers),
            ) from exc
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc

        remaining: int = _MAX_ERROR_BODY_BYTES - total
        chunks.append(part[:remaining])
        total += len(part)
    return b"".join(chunks)


def _raise_disguised_json_error(
    body: bytes,
    *,
    status_code: int,
    headers: httpx.Headers,
) -> None:
    text: str = body.decode("utf-8-sig", errors="replace").strip()
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, Mapping) and (
        "error" in parsed or parsed.get("type") == "error"
    ):
        raise classify_provider_error(parsed, status_code=status_code, headers=headers)

    raise LlmError(
        ErrorCode.PROVIDER_ERROR,
        f"流式请求收到非 SSE JSON 响应 (HTTP {status_code}): {text}",
        status_code=status_code,
        request_id=_extract_request_id(headers),
    )


def _dispatch_sse_frame(
    event_name: str,
    data_lines: list[str],
    event_id: str | None,
    headers: httpx.Headers,
) -> SseEvent | None:
    if not data_lines:
        return None

    data: str = "\n".join(data_lines)
    if event_name == "ping":
        return None

    if event_name == "error":
        try:
            parsed: Any = json.loads(data)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, Mapping):
            raise classify_provider_error(parsed, status_code=None, headers=headers)

        code: ErrorCode = _select_error_code(
            status_code=None,
            error_type="",
            detail=data,
        )
        raise LlmError(
            code,
            f"SSE 流返回错误事件: {data}",
            request_id=_extract_request_id(headers),
        )

    return SseEvent(event=event_name, data=data, event_id=event_id)


async def iter_sse_events(
    response: httpx.Response,
    *,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
) -> AsyncIterator[SseEvent]:
    """
    增量解码 httpx 流式响应中的 SSE 事件帧。

    自动处理非 2xx 错误体、HTTP 200 伪装 JSON 错误体、流中 event: error、
    UTF-8 跨块拆帧、CRLF/CR/LF 换行、多行 data 拼接、注释与 ping 心跳续命、
    逐块空闲超时以及取消或异常退出时的底层连接即时关闭。
    """
    if idle_timeout <= 0:
        raise ValueError("idle_timeout 必须大于 0")

    try:
        byte_iter = response.aiter_bytes()

        # 阶段 1：非 2xx HTTP 状态码有界读取错误体并分类
        if response.status_code >= 400:
            err_body: bytes = await _read_bounded_bytes(
                byte_iter,
                prefix=b"",
                idle_timeout=idle_timeout,
                headers=response.headers,
                status_code=response.status_code,
            )
            raise classify_http_error(response.status_code, err_body, response.headers)

        # 阶段 2：HTTP 200 但响应头明确声明为 JSON（常见代理/网关伪装错误）
        if _is_json_content_type(response.headers):
            json_body: bytes = await _read_bounded_bytes(
                byte_iter,
                prefix=b"",
                idle_timeout=idle_timeout,
                headers=response.headers,
                status_code=response.status_code,
            )
            _raise_disguised_json_error(
                json_body,
                status_code=response.status_code,
                headers=response.headers,
            )

        # 阶段 3：逐块读取字节流并增量解码 SSE 帧（每收到任意字节即刷新空闲超时）
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        splitter = _IncrementalLineSplitter()

        checked_first_token: bool = False
        raw_prefix_chunks: list[bytes] = []
        event_name: str = ""
        data_lines: list[str] = []
        event_id: str | None = None

        while True:
            try:
                async with asyncio.timeout(idle_timeout):
                    raw_chunk: bytes = await anext(byte_iter)
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise LlmError(
                    ErrorCode.TIMEOUT,
                    f"SSE 流式响应超过 {idle_timeout:g}s 未收到新数据",
                    request_id=_extract_request_id(response.headers),
                ) from exc
            except httpx.HTTPError as exc:
                raise map_httpx_error(exc) from exc

            if not raw_chunk:
                continue

            if not checked_first_token:
                raw_prefix_chunks.append(raw_chunk)

            decoded: str = decoder.decode(raw_chunk, final=False)

            # 检测 Content-Type 谎称 text/event-stream 但载荷为裸 JSON 错误体的情况（保留原始字节避免多字节截断）
            if not checked_first_token:
                stripped_text: str = decoded.lstrip("\ufeff \t\r\n")
                if stripped_text:
                    checked_first_token = True
                    if stripped_text.startswith("{"):
                        full_body: bytes = await _read_bounded_bytes(
                            byte_iter,
                            prefix=b"".join(raw_prefix_chunks),
                            idle_timeout=idle_timeout,
                            headers=response.headers,
                            status_code=response.status_code,
                        )
                        _raise_disguised_json_error(
                            full_body,
                            status_code=response.status_code,
                            headers=response.headers,
                        )
                    raw_prefix_chunks.clear()

            for line in splitter.feed(decoded):
                if line == "":
                    frame: SseEvent | None = _dispatch_sse_frame(
                        event_name,
                        data_lines,
                        event_id,
                        response.headers,
                    )
                    event_name = ""
                    data_lines = []
                    if frame is not None:
                        yield frame
                    continue

                # 注释心跳行不进入数据缓冲，仅用于刷新空闲计时器
                if line.startswith(":"):
                    continue

                field_name, sep, field_value = line.partition(":")
                if sep and field_value.startswith(" "):
                    field_value = field_value[1:]

                if field_name == "event":
                    event_name = field_value
                elif field_name == "data":
                    data_lines.append(field_value)
                elif field_name == "id" and "\x00" not in field_value:
                    event_id = field_value

        # 仅冲刷未完成的 UTF-8 尾字节；按规范不派发无空行闭合的残缺尾帧
        decoder.decode(b"", final=True)
    finally:
        await response.aclose()
