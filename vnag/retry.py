"""模型请求失败分类：识别上下文窗口溢出与可重试的瞬态故障，并计算 `TaskAgent.stream()` 首帧前重试的退避延迟。"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import json
import math
import random
import re
import ssl
from typing import Any, Final


# 重试次数与退避参数
MAX_TRANSIENT_RETRIES: Final[int] = 2  # 单步首帧前瞬态 LLM 故障最大重试次数
MAX_RETRY_DELAY_SECONDS: Final[float] = 60.0  # 单次退避等待上限，同时封顶 Retry-After
RETRY_BASE_DELAY_SECONDS: Final[float] = 1.0  # 指数退避基础延迟
_MAX_BACKOFF_EXPONENT: Final[int] = 16  # 指数退避的最大幂次，避免超大 attempt 计算溢出
_MAX_RESPONSE_BODY_BYTES: Final[int] = 4096  # 读取已缓存响应体参与文本匹配的字节上限
_RETRY_AFTER_SECONDS_PATTERN: Final[re.Pattern[str]] = re.compile(r"\d+(?:\.\d+)?")  # 秒数形式的 Retry-After

# 从异常属性与响应载荷中读取结构化错误码的字段名
_EXCEPTION_CODE_ATTRIBUTES: Final[tuple[str, ...]] = ("code", "error_code", "type", "status")
_PAYLOAD_CODE_KEYS: Final[tuple[str, ...]] = ("code", "Code", "type", "status")

# 各厂商上下文窗口溢出的错误文案（相邻无逗号的原始字符串为同一条正则的折行）
_CONTEXT_OVERFLOW_PATTERNS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"(?:^|[^a-z0-9])context[\s_-](?:length|window)"
        r"[\s_-](?:exceed(?:ed|s)?|overflow(?:ed)?|limit[\s_-]exceeded)(?:$|[^a-z0-9])",
        r"\b(?:maximum|max)(?:\s+(?:allowed|supported))?\s+context\s+(?:length|window)\b",
        r"\b(?:request|prompt|input|messages?)\s+(?:is\s+|are\s+)?too\s+(?:large|long)"
        r"\s+for\s+(?:(?:this|the|requested)\s+)?(?:model(?:'s)?\s+)?(?:context(?:\s+window)?|model)\b",
        r"\b(?:input|prompt|request|messages?)\b.{0,40}\b(?:exceed(?:s|ed)?|overflows?|is\s+larger\s+than)\b"
        r".{0,40}\b(?:the\s+)?(?:model(?:'s)?\s+)?context(?:\s+(?:length|window))?\b",
        r"\bprompt\s+(?:is\s+)?too\s+long\b",
        r"\bprompt\s+exceeds\s+max\s+length\b",
        r"\bexceeded\s+model\s+token\s+limit\b",
        r"\brange\s+of\s+input\s+length\s+should\s+be\b",
        r"(?<![a-z0-9_])request_too_large(?![a-z0-9_])",
        r"\binput\s+token\s+count\b.{0,40}\bexceeds?\s+the\s+maximum\b",
        r"\btoo\s+many\s+tokens\b.{0,40}\b(?:context|window|model|maximum)\b",
    )
)

# 限流文案：即使同时提到 token 上限也不按溢出处理
_RATE_LIMIT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:rate[\s_-]?limit|too[\s_-]+many[\s_-]+requests|(?:tokens?|requests?)[\s_-]+per[\s_-]+(?:minute|second|hour|day)"
    r"|quota[\s_-]+exceeded|\binsufficient_quota\b)",
    re.IGNORECASE,
)

# 不应重试的错误：余额/配额/计费耗尽、上下文超窗与 TLS/证书失败
_NON_RETRYABLE_ERROR_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:insufficient[\s_-]*(?:quota|balance|funds|credits?)|credit[\s_-]+balance|out[\s_-]+of[\s_-]+credits?"
    r"|quota[\s_-]*exhausted|exceeded\s+your\s+current\s+quota"
    r"|billing[\s_-]*(?:hard[\s_-]*limit|not[\s_-]*active|disabled|error|suspended|limit|exhausted|details)"
    r"|account[\s_-]*(?:deactivated|suspended)|payment[\s_-]+required"
    r"|context[\s_-]+(?:length|window)[\s_-]+exceeded|\[ssl:\s*[a-z0-9_]+\]"
    r"|(?:ssl|tls)[\s_-]*handshake|wrong[\s_-]+version[\s_-]+number|certificate[\s_-]+verify[\s_-]+failed"
    r"|self[\s_-]+signed[\s_-]+certificate)",
    re.IGNORECASE,
)
_NON_RETRYABLE_ERROR_CODES: Final[frozenset[str]] = frozenset({
    "insufficient_quota", "quota_exhausted", "billing_hard_limit_reached", "billing_not_active",
    "context_length_exceeded", "context_window_exceeded", "max_tokens_exceeded", "prompt_too_long",
})

# 可重试的结构化错误码（已小写）与 SDK 异常类名
_TRANSIENT_ERROR_CODES: Final[frozenset[str]] = frozenset({
    "overloaded_error", "rate_limit_exceeded", "rate_limit_error", "server_error", "service_unavailable",
    "unavailable", "resource_exhausted", "throttlingexception", "toomanyrequestsexception",
    "serviceunavailableexception", "internalserverexception", "modeltimeoutexception", "modelnotreadyexception",
})
_TRANSIENT_EXCEPTION_NAMES: Final[frozenset[str]] = frozenset({
    "Timeout", "TimeoutException", "ConnectionError", "NetworkError", "RemoteProtocolError",
    "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "OverloadedError",
    "ServiceUnavailableError", "ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError",
    "ConnectionClosedError", "ConnectTimeout", "ReadTimeout", "ChunkedEncodingError",
})


def is_context_overflow_error(exc: BaseException) -> bool:
    """判断异常是否为各厂商 API 可识别的上下文窗口溢出错误（优先排除 429 与速率限制）。"""
    records: list[_ExceptionRecord] = _collect_exception_records(exc)
    if any(record.status_code == 429 or _RATE_LIMIT_PATTERN.search(record.text) for record in records):
        return False
    return any(pattern.search(record.text) for record in records for pattern in _CONTEXT_OVERFLOW_PATTERNS)


def is_transient_error(exc: BaseException) -> bool:
    """判断异常是否为可重试的瞬态 LLM/网络故障（排除溢出、非重试 4xx、TLS/证书与永久配额耗尽）。"""
    if not isinstance(exc, Exception) or is_context_overflow_error(exc):
        return False

    # 异常链任一层命中不可重试特征即整体放弃；全部层都未否决时，至少一层带瞬态特征才重试
    retryable: bool = False
    for record in _collect_exception_records(exc):
        mro_names: tuple[str, ...] = tuple(cls.__name__ for cls in type(record.exception).__mro__)
        status_code: int | None = record.status_code
        if isinstance(record.exception, ssl.SSLError) or "SSLError" in mro_names:
            return False
        if record.codes & _NON_RETRYABLE_ERROR_CODES or _NON_RETRYABLE_ERROR_PATTERN.search(record.text):
            return False
        if status_code is not None and status_code not in (408, 429) and not 500 <= status_code <= 599:
            return False

        if (
            status_code is not None
            or record.codes & _TRANSIENT_ERROR_CODES
            or isinstance(record.exception, (TimeoutError, ConnectionError))
            or any(name in _TRANSIENT_EXCEPTION_NAMES for name in mro_names)
        ):
            retryable = True
    return retryable


def parse_retry_after(exc: BaseException, *, max_delay: float = MAX_RETRY_DELAY_SECONDS) -> float | None:
    """从异常链提取并解析 HTTP `Retry-After` 头（支持秒数与 HTTP-date），非法值忽略并按上限封顶。"""
    cap: float = _clamp_delay_cap(max_delay)
    for current in _iter_exception_chain(exc):
        # 依次查看 response.headers、boto3 字典响应的 HTTPHeaders 与异常自身 headers
        response: Any = getattr(current, "response", None)
        metadata: Any = response.get("ResponseMetadata") if isinstance(response, dict) else None
        for headers in (
            getattr(response, "headers", None),
            metadata.get("HTTPHeaders") if isinstance(metadata, dict) else None,
            getattr(current, "headers", None),
        ):
            if not isinstance(headers, Mapping) or not (raw_value := _extract_retry_after_value(headers)):
                continue
            if _RETRY_AFTER_SECONDS_PATTERN.fullmatch(raw_value):
                return min(float(raw_value), cap)

            try:
                retry_at: datetime = parsedate_to_datetime(raw_value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=UTC)
                wait_seconds: float = (retry_at - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
            return min(max(0.0, wait_seconds), cap)
    return None


def compute_retry_delay(
    attempt: int,
    exc: BaseException,
    *,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
    max_delay: float = MAX_RETRY_DELAY_SECONDS,
) -> float:
    """计算瞬态重试退避延迟：优先采用合法 `Retry-After`，否则按指数退避加抖动并封顶。"""
    cap: float = _clamp_delay_cap(max_delay)
    if (retry_after := parse_retry_after(exc, max_delay=cap)) is not None:
        return retry_after

    base: float = max(0.0, base_delay) if math.isfinite(base_delay) else RETRY_BASE_DELAY_SECONDS
    exponent: int = min(max(0, attempt - 1), _MAX_BACKOFF_EXPONENT)
    jitter: float = 0.75 + 0.5 * random.random()  # 在 [0.75, 1.25) 区间抖动，错开并发重试
    return min(base * 2**exponent * jitter, cap)


@dataclass(frozen=True, slots=True)
class _ExceptionRecord:
    """异常链中单层异常的分类线索。"""

    exception: BaseException
    status_code: int | None  # 4xx/5xx HTTP 状态码，缺失或非错误状态时为 None
    text: str  # 异常文本、message 与响应体等可匹配文案的拼接
    codes: set[str]  # 已去空白并转小写的结构化错误码


def _clamp_delay_cap(max_delay: float) -> float:
    """把等待上限限制在 `[0, MAX_RETRY_DELAY_SECONDS]`，非有限值回退为全局上限。"""
    return min(MAX_RETRY_DELAY_SECONDS, max(0.0, max_delay)) if math.isfinite(max_delay) else MAX_RETRY_DELAY_SECONDS


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """沿 __cause__ 与 __context__ 收集无环异常链（__cause__ 优先，并覆盖 __context__）。"""
    chain: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current: BaseException = stack.pop()
        if id(current) in seen:
            continue

        seen.add(id(current))
        chain.append(current)
        for linked in (current.__context__, current.__cause__):  # 后压入的 __cause__ 先出栈
            if linked is not None and id(linked) not in seen:
                stack.append(linked)
    return chain


def _collect_exception_records(exc: BaseException) -> list[_ExceptionRecord]:
    """沿异常链收集每层的 HTTP 错误码、文本载荷（含已缓存响应体）与结构化错误码。"""
    records: list[_ExceptionRecord] = []
    for current in _iter_exception_chain(exc):
        codes: set[str] = _normalize_codes(getattr(current, name, None) for name in _EXCEPTION_CODE_ATTRIBUTES)
        parts: list[str] = [str(current), *codes]
        if isinstance(message := getattr(current, "message", None), str) and message:
            parts.append(message)

        # SDK 常把服务端错误体挂在 body / details / response 上；dict 载荷里的错误码只补进 codes
        response: Any = getattr(current, "response", None)
        for payload in (getattr(current, "body", None), getattr(current, "details", None), response):
            payload_text, payload_codes = _read_payload(payload)
            parts.append(payload_text)
            codes |= payload_codes

        # requests/httpx 已读取的响应体缓存在 _content
        if isinstance(raw_body := getattr(response, "_content", None), (bytes, bytearray)) and raw_body:
            parts.append(raw_body[:_MAX_RESPONSE_BODY_BYTES].decode("utf-8", errors="replace"))

        text: str = " ".join(part for part in parts if part)
        records.append(_ExceptionRecord(current, _extract_status_code(current), text, codes))
    return records


def _read_payload(payload: Any) -> tuple[str, set[str]]:
    """把 dict / str 错误载荷转成可匹配文本；dict 顶层及 error/Error 层的错误码单独返回。"""
    if isinstance(payload, str):
        return payload, set()
    if not isinstance(payload, dict):
        return "", set()

    codes: set[str] = set()
    for container in (payload, payload.get("error"), payload.get("Error")):
        if isinstance(container, dict):
            codes |= _normalize_codes(container.get(key) for key in _PAYLOAD_CODE_KEYS)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str), codes


def _normalize_codes(values: Iterable[Any]) -> set[str]:
    """把字符串型错误码去空白并转小写，忽略非字符串与空值。"""
    return {value.strip().lower() for value in values if isinstance(value, str) and value.strip()}


def _extract_status_code(exc: BaseException) -> int | None:
    """提取 SDK 异常或其 response 对象上的 HTTP 错误状态码（忽略 2xx/3xx 运输层状态）。"""
    response: Any = getattr(exc, "response", None)
    metadata: Any = response.get("ResponseMetadata") if isinstance(response, dict) else None
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None,
        getattr(response, "status_code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and 400 <= candidate <= 599:
            return candidate
    return None


def _extract_retry_after_value(headers: Mapping[Any, Any]) -> str:
    """大小写无关地查找首个非空 `Retry-After` 头值，未找到时返回空串。"""
    for key, value in headers.items():
        if not isinstance(key, str) or key.lower() != "retry-after" or value is None or isinstance(value, bool):
            continue
        if text := str(value).strip():
            return text
    return ""
