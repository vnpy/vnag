"""Anthropic Messages API 网关（同时兼容 DeepSeek `/anthropic` 原生端点）。"""

import base64
from collections.abc import Generator
from dataclasses import dataclass, field
import mimetypes
from pathlib import Path
from typing import Any, Final

import httpx
from anthropic import Anthropic, Stream
from anthropic.types import Message as AnthropicMessage, MessageStreamEvent

from vnag.constant import AttachmentKind, FinishReason, Role
from vnag.gateway import BaseGateway, build_tool_call, sanitize_diagnostic
from vnag.gateways.catalog import get_model_info, list_static_models, merge_model_infos
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.tools._image import (
    ToolImageSnapshot,
    append_tool_image_notes,
    format_unavailable_tool_image_note,
    resolve_tool_image_bytes,
)


ANTHROPIC_FINISH_REASON_MAP: Final[dict[str, FinishReason]] = {
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
}

# Claude 4.7 及后续代际已弃用自定义 temperature，即使关闭 thinking 传参也会触发 400
_NO_TEMPERATURE_MARKERS: Final[tuple[str, ...]] = (
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable-5",
    "claude-mythos-5",
)

_ADAPTIVE_THINKING_MARKERS: Final[tuple[str, ...]] = (
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    *_NO_TEMPERATURE_MARKERS,
)

_EFFORT_BUDGET_MAP: Final[dict[str, int]] = {
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "max": 32768,
}

_MIN_THINKING_BUDGET: Final[int] = 1024
_EPHEMERAL_CACHE: Final[dict[str, str]] = {"type": "ephemeral"}
_ANTHROPIC_IMAGE_MIMES: Final[frozenset[str]] = frozenset({
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
})


@dataclass(slots=True)
class _PendingToolCall:
    """流式组装中的单个 Anthropic tool_use 内容块。"""

    id: str
    name: str
    initial_input: Any = None
    json_parts: list[str] = field(default_factory=list)

    def to_tool_call(self) -> ToolCall:
        """产出最终 ToolCall；无增量 JSON 时回退到 block_start 的初始输入。"""
        joined: str = "".join(self.json_parts)
        if joined:
            raw_input: Any = joined
        else:
            raw_input = "" if self.initial_input is None else self.initial_input
        return build_tool_call(self.id, self.name, raw_input)


@dataclass(slots=True)
class _PendingThinking:
    """流式组装中的单个 thinking / redacted_thinking 内容块。"""

    index: int
    block_type: str
    thinking_parts: list[str] = field(default_factory=list)
    signature_parts: list[str] = field(default_factory=list)
    redacted_data: str = ""

    def to_reasoning_item(self) -> dict[str, Any] | None:
        """在块闭合时构造完整 reasoning 字典；空块返回 None。"""
        if self.block_type == "redacted_thinking":
            if not self.redacted_data:
                return None
            return {
                "index": self.index,
                "type": "redacted_thinking",
                "data": self.redacted_data,
            }

        full_thinking: str = "".join(self.thinking_parts)
        full_signature: str = "".join(self.signature_parts)
        if not full_thinking and not full_signature:
            return None

        item: dict[str, Any] = {
            "index": self.index,
            "type": "thinking",
            "thinking": full_thinking,
        }
        if full_signature:
            item["signature"] = full_signature
        return item


def _get_or_create_thinking(
    pending: dict[int, _PendingThinking],
    index: int,
) -> _PendingThinking:
    """获取或按需初始化指定块索引的 thinking 拼装状态。"""
    state: _PendingThinking | None = pending.get(index)
    if state is None:
        state = _PendingThinking(index=index, block_type="thinking")
        pending[index] = state
    return state


def _parse_enable_cache(raw: Any, *, is_deepseek: bool) -> bool:
    """解析 enable_cache 配置（兼容布尔值及 UI 保存的字符串 auto/true/false）。"""
    default_value: bool = not is_deepseek
    if raw is None:
        return default_value
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered: str = raw.strip().lower()
        if not lowered or lowered == "auto":
            return default_value
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default_value


def _require_max_tokens(max_tokens: int | None) -> int:
    """校验 Anthropic 必传参数 max_tokens 为大于 0 的整数，缺失或非法时显式抛错。"""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens 为 Anthropic 必传参数，必须为大于 0 的整数")
    return max_tokens


def _read_non_neg_int(obj: Any, attr: str) -> int | None:
    """从 SDK usage 对象读取非负整数属性，缺失或非法时返回 None。"""
    value: Any = getattr(obj, attr, None)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _merge_anthropic_usage(raw_usage: Any, base: Usage | None = None) -> Usage:
    """将 Anthropic / DeepSeek Messages 的 usage 字段合并为非重叠四分桶 Usage。"""
    usage: Usage = base.model_copy() if base is not None else Usage()
    if raw_usage is None:
        return usage

    input_tokens: int | None = _read_non_neg_int(raw_usage, "input_tokens")
    output_tokens: int | None = _read_non_neg_int(raw_usage, "output_tokens")
    cache_read: int | None = _read_non_neg_int(raw_usage, "cache_read_input_tokens")
    cache_write: int | None = _read_non_neg_int(raw_usage, "cache_creation_input_tokens")

    if input_tokens is not None:
        usage.input_tokens = input_tokens
    if output_tokens is not None:
        usage.output_tokens = output_tokens
    if cache_read is not None:
        usage.cache_read_tokens = cache_read
    if cache_write is not None:
        usage.cache_write_tokens = cache_write
    return usage


def _apply_cache_breakpoints(create_params: dict[str, Any]) -> None:
    """按 Anthropic 缓存协议最多贴入 3 处 ephemeral 断点（system、末尾 tool、末尾消息）。"""
    system_value: Any = create_params.get("system")
    if isinstance(system_value, str) and system_value:
        create_params["system"] = [
            {
                "type": "text",
                "text": system_value,
                "cache_control": dict(_EPHEMERAL_CACHE),
            }
        ]

    tools: Any = create_params.get("tools")
    if isinstance(tools, list) and tools:
        tools[-1] = {**tools[-1], "cache_control": dict(_EPHEMERAL_CACHE)}

    wire_messages: Any = create_params.get("messages")
    if not isinstance(wire_messages, list) or not wire_messages:
        return

    last_msg: dict[str, Any] = wire_messages[-1]
    last_content: Any = last_msg.get("content")
    if isinstance(last_content, str) and last_content:
        last_msg["content"] = [
            {
                "type": "text",
                "text": last_content,
                "cache_control": dict(_EPHEMERAL_CACHE),
            }
        ]
    elif isinstance(last_content, list):
        for idx in range(len(last_content) - 1, -1, -1):
            block: Any = last_content[idx]
            if isinstance(block, dict) and block.get("type") not in (
                "thinking",
                "redacted_thinking",
            ):
                last_content[idx] = {**block, "cache_control": dict(_EPHEMERAL_CACHE)}
                break


class AnthropicGateway(BaseGateway):
    """连接 Anthropic 官方 SDK 的 Messages 协议网关，支持思维链、缓存断点与 DeepSeek `/anthropic`。"""

    default_name: str = "Anthropic"

    default_setting: dict = {
        "base_url": "",
        "api_key": "",
        "proxy": "",
        "reasoning_effort": ["auto", "off", "low", "medium", "high", "max"],
        "thinking_budget_tokens": 8192,
        "enable_cache": ["auto", "true", "false"],
    }

    def __init__(self, gateway_name: str = "") -> None:
        """构造函数"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name: str = gateway_name
        self.client: Anthropic | None = None
        self.base_url: str = ""
        self.reasoning_effort: str = ""
        self.thinking_budget_tokens: int = 8192
        self.enable_cache: bool = True

    def _is_deepseek_endpoint(self) -> bool:
        """判断当前配置的 base_url 是否指向 DeepSeek Anthropic 兼容端点。"""
        return "deepseek" in self.base_url.lower()

    def _supports_adaptive_thinking(self, model_id: str) -> bool:
        """判断模型是否属于 Claude adaptive thinking 代际。"""
        lowered: str = model_id.lower()
        return any(marker in lowered for marker in _ADAPTIVE_THINKING_MARKERS)

    def _disallows_temperature(self, model_id: str) -> bool:
        """判断模型代际是否禁止发送 temperature 采样参数。"""
        lowered: str = model_id.lower()
        return any(marker in lowered for marker in _NO_TEMPERATURE_MARKERS)

    def _read_attachment_bytes(self, attachment: Attachment) -> tuple[bytes, str]:
        """读取本地附件内容并返回 (bytes, mime)。"""
        if attachment.url:
            raise ValueError("Anthropic 网关当前仅支持本地 path 附件")
        if not attachment.path:
            raise ValueError("附件必须设置 path")

        file_path: Path = Path(attachment.path)
        if not file_path.is_file():
            raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

        mime: str = attachment.mime or mimetypes.guess_type(file_path.name)[0] or ""
        if not mime:
            raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

        return file_path.read_bytes(), mime

    def _build_attachment_blocks(
        self,
        attachments: list[Attachment],
        *,
        is_tool_result: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """将本地附件列表编码为 Anthropic image / document 内容块；历史工具图片失效时返回降级提示。"""
        content_blocks: list[dict[str, Any]] = []
        unavailable_notes: list[str] = []
        for attachment in attachments:
            if attachment.kind == AttachmentKind.IMAGE:
                if is_tool_result:
                    if attachment.url:
                        raise ValueError("Anthropic 网关当前仅支持本地 path 附件")
                    if attachment.mime and attachment.mime.lower() not in _ANTHROPIC_IMAGE_MIMES:
                        raise ValueError(f"Anthropic 不支持的图片 MIME 类型: {attachment.mime}")
                    snapshot: ToolImageSnapshot | None = resolve_tool_image_bytes(attachment)
                    if snapshot is None:
                        unavailable_notes.append(format_unavailable_tool_image_note(attachment))
                        continue
                    raw_bytes, mime = snapshot.data, snapshot.mime
                else:
                    raw_bytes, mime = self._read_attachment_bytes(attachment)

                mime = mime.lower()
                if mime not in _ANTHROPIC_IMAGE_MIMES:
                    raise ValueError(f"Anthropic 不支持的图片 MIME 类型: {mime}")
                content_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    },
                })
                continue

            if attachment.kind == AttachmentKind.FILE:
                raw_bytes, mime = self._read_attachment_bytes(attachment)
                if mime != "application/pdf":
                    raise ValueError("Anthropic 网关当前仅支持 PDF 文件附件")
                content_blocks.append({
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    },
                })
                continue

            raise ValueError(f"当前网关暂不支持附件类型: {attachment.kind.value}")

        return content_blocks, unavailable_notes

    def _build_content(
        self,
        text: str,
        attachments: list[Attachment],
        *,
        is_tool_result: bool = False,
    ) -> str | list[dict[str, Any]]:
        """构造 Anthropic 文本或文本+附件内容块列表（无有效附件时保持纯字符串）。"""
        if not attachments:
            return text

        attachment_blocks, unavailable_notes = self._build_attachment_blocks(
            attachments,
            is_tool_result=is_tool_result,
        )
        combined_text: str = append_tool_image_notes(text, unavailable_notes)
        if not attachment_blocks:
            return combined_text

        content_blocks: list[dict[str, Any]] = []
        if combined_text:
            content_blocks.append({"type": "text", "text": combined_text})
        content_blocks.extend(attachment_blocks)
        return content_blocks

    def _build_user_content(self, msg: Message) -> str | list[dict[str, Any]]:
        """构造 Anthropic user content。"""
        return self._build_content(msg.content, msg.attachments)

    def _build_tool_result_content(
        self,
        tool_result: ToolResult,
    ) -> str | list[dict[str, Any]]:
        """构造 Anthropic tool_result content：无附件保持纯字符串，有附件投影为内容块列表。"""
        return self._build_content(
            tool_result.content,
            tool_result.attachments,
            is_tool_result=True,
        )

    def _build_assistant_reasoning_blocks(
        self,
        reasoning: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """将内部结构化 reasoning 列表还原为 Anthropic 原生 thinking/redacted_thinking 块。"""
        if not reasoning:
            return []

        is_deepseek: bool = self._is_deepseek_endpoint()
        ordered: list[dict[str, Any]] = sorted(
            reasoning,
            key=lambda item: item.get("index", 0) if isinstance(item.get("index"), int) else 0,
        )
        blocks: list[dict[str, Any]] = []

        for item in ordered:
            block_type: Any = item.get("type")
            if block_type == "redacted_thinking":
                data: Any = item.get("data")
                if isinstance(data, str) and data:
                    blocks.append({"type": "redacted_thinking", "data": data})
            elif block_type == "thinking":
                text: str = str(item.get("thinking") or "")
                signature: Any = item.get("signature")
                has_signature: bool = isinstance(signature, str) and bool(signature)
                # Anthropic 端点严格要求 thinking 块携带完整 signature；DeepSeek 端点可按需无签名回放
                if has_signature:
                    blocks.append({
                        "type": "thinking",
                        "thinking": text,
                        "signature": signature,
                    })
                elif is_deepseek and text:
                    blocks.append({"type": "thinking", "thinking": text})

        return blocks

    def _convert_messages(self, messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """将内部消息列表转换为 Anthropic Messages API 格式。"""
        system_prompt: str = ""
        anthropic_messages: list[dict[str, Any]] = []

        def _to_blocks(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
            """将 Anthropic 消息内容统一规范化为内容块列表。"""
            if isinstance(content, list):
                return list(content)
            return [{"type": "text", "text": content}] if content else []

        def _append_user(content: str | list[dict[str, Any]]) -> None:
            """追加 user 消息，紧邻前一条 user 消息时规范化为块数组并合并。"""
            if anthropic_messages and anthropic_messages[-1]["role"] == "user":
                merged: list[dict[str, Any]] = _to_blocks(anthropic_messages[-1]["content"])
                merged.extend(_to_blocks(content))
                if merged:
                    anthropic_messages[-1]["content"] = merged
            else:
                anthropic_messages.append({"role": "user", "content": content})

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_prompt = msg.content
                continue

            if msg.tool_results:
                content_blocks: list[dict[str, Any]] = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.id,
                        "content": self._build_tool_result_content(tr),
                        "is_error": tr.is_error,
                    }
                    for tr in msg.tool_results
                ]
                _append_user(content_blocks)
                continue

            if msg.role == Role.ASSISTANT:
                if not msg.content and not msg.tool_calls:
                    continue

                reasoning_blocks: list[dict[str, Any]] = (
                    self._build_assistant_reasoning_blocks(msg.reasoning)
                )
                if not reasoning_blocks and not msg.tool_calls:
                    anthropic_messages.append({
                        "role": "assistant",
                        "content": msg.content,
                    })
                    continue

                content_blocks = list(reasoning_blocks)
                if msg.content:
                    content_blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                anthropic_messages.append({
                    "role": "assistant",
                    "content": content_blocks,
                })
                continue

            _append_user(self._build_user_content(msg))

        return system_prompt, anthropic_messages

    def _normalize_effort(self, reasoning_effort: str | None) -> str:
        """解析请求或网关级 reasoning_effort，统一归一为空串或小写档位。"""
        raw_effort: str = (
            reasoning_effort
            if reasoning_effort is not None
            else self.reasoning_effort
        )
        effort: str = raw_effort.strip().lower()
        return "" if effort == "auto" else effort

    def resolve_thinking_budget(
        self,
        model: str,
        reasoning_effort: str | None = None,
    ) -> int | None:
        """返回旧代际 Anthropic 固定思考预算 budget_tokens；不适用或自适应思考时返回 None。"""
        if self._is_deepseek_endpoint() or self._supports_adaptive_thinking(model):
            return None
        effort: str = self._normalize_effort(reasoning_effort)
        if not effort or effort == "off":
            return None
        return _EFFORT_BUDGET_MAP.get(effort, self.thinking_budget_tokens)

    def _build_thinking_params(
        self,
        request: Request,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
        """根据端点协议与推理档位构造 (thinking, extra_body, thinking_enabled)。"""
        effort: str = self._normalize_effort(request.reasoning_effort)

        if self._is_deepseek_endpoint():
            if not effort:
                return None, None, False
            if effort == "off":
                return {"type": "disabled"}, None, False
            wire_effort: str = "high" if effort == "on" else effort
            return (
                {"type": "enabled"},
                {"output_config": {"effort": wire_effort}},
                True,
            )

        if not effort or effort == "off":
            return None, None, False

        if self._supports_adaptive_thinking(request.model):
            wire_effort = "high" if effort == "on" else effort
            return (
                None,
                {
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": wire_effort},
                },
                True,
            )

        budget: int | None = self.resolve_thinking_budget(
            request.model, request.reasoning_effort
        )
        assert budget is not None  # 前置分支已排除 DeepSeek、adaptive 与空/off 档位
        if budget < _MIN_THINKING_BUDGET:
            raise ValueError(
                f"Anthropic 思考预算 budget_tokens ({budget}) 不能小于 {_MIN_THINKING_BUDGET}"
            )
        if request.max_tokens is not None and request.max_tokens <= budget:
            raise ValueError(
                f"max_tokens ({request.max_tokens}) 必须大于思考预算 budget_tokens ({budget})"
            )

        return {"type": "enabled", "budget_tokens": budget}, None, True

    def _build_create_params(
        self,
        request: Request,
        *,
        stream: bool,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """统一拼装 invoke() 与 stream() 的 messages.create 请求参数。"""
        resolved_max_tokens: int = (
            _require_max_tokens(request.max_tokens)
            if max_tokens is None
            else max_tokens
        )
        system_prompt, anthropic_messages = self._convert_messages(request.messages)
        thinking_param, extra_body, thinking_enabled = self._build_thinking_params(request)

        create_params: dict[str, Any] = {
            "model": request.model,
            "messages": anthropic_messages,
            "max_tokens": resolved_max_tokens,
        }
        if stream:
            create_params["stream"] = True
        if system_prompt:
            create_params["system"] = system_prompt

        # Anthropic 启用 thinking 或 Claude 4.7+ 代际禁止传 temperature；DeepSeek 端点允许共存
        if request.temperature is not None and (
            self._is_deepseek_endpoint()
            or (not thinking_enabled and not self._disallows_temperature(request.model))
        ):
            create_params["temperature"] = request.temperature

        if thinking_param is not None:
            create_params["thinking"] = thinking_param
        if extra_body is not None:
            create_params["extra_body"] = extra_body

        if request.tool_schemas:
            create_params["tools"] = [
                {
                    "name": schema.name,
                    "description": schema.description,
                    "input_schema": schema.parameters,
                }
                for schema in request.tool_schemas
            ]

        if self.enable_cache:
            _apply_cache_breakpoints(create_params)

        return create_params

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        raw_base_url: str = str(setting.get("base_url") or "").strip()
        api_key: str = setting.get("api_key", "")
        proxy: str = setting.get("proxy", "")

        if not api_key:
            self.write_log("配置不完整，请检查以下配置项：")
            self.write_log("  - api_key: API密钥未设置")
            return False

        self.base_url = raw_base_url
        raw_effort: str = str(setting.get("reasoning_effort") or "").strip()
        self.reasoning_effort = "" if raw_effort.lower() == "auto" else raw_effort
        self.thinking_budget_tokens = int(setting.get("thinking_budget_tokens") or 8192)
        self.enable_cache = _parse_enable_cache(
            setting.get("enable_cache"),
            is_deepseek=self._is_deepseek_endpoint(),
        )

        http_client: httpx.Client | None = httpx.Client(proxy=proxy) if proxy else None

        self.client = Anthropic(
            api_key=api_key,
            base_url=raw_base_url or None,
            http_client=http_client,
        )

        return True

    def invoke(self, request: Request) -> Response:
        """常规调用接口：将已准备好的消息发送给模型并一次性产出文本与推理块。"""
        max_tokens: int = _require_max_tokens(request.max_tokens)
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="LLM客户端未初始化", usage=Usage())

        create_params: dict[str, Any] = self._build_create_params(
            request, stream=False, max_tokens=max_tokens
        )
        response: AnthropicMessage = self.client.messages.create(**create_params)

        usage: Usage = _merge_anthropic_usage(response.usage)
        content: str = ""
        thinking: str = ""
        reasoning: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []

        if response.content:
            for idx, block in enumerate(response.content):
                match block.type:
                    case "thinking":
                        text: str = getattr(block, "thinking", "") or ""
                        signature: str = getattr(block, "signature", "") or ""
                        thinking += text
                        if text or signature:
                            item: dict[str, Any] = {
                                "index": idx,
                                "type": "thinking",
                                "thinking": text,
                            }
                            if signature:
                                item["signature"] = signature
                            reasoning.append(item)
                    case "redacted_thinking":
                        data: str = getattr(block, "data", "") or ""
                        if data:
                            reasoning.append({
                                "index": idx,
                                "type": "redacted_thinking",
                                "data": data,
                            })
                    case "tool_use":
                        tool_calls.append(
                            build_tool_call(block.id, block.name, block.input)
                        )
                    case "text":
                        content += block.text

        finish_reason: FinishReason = FinishReason.UNKNOWN
        if response.stop_reason:
            finish_reason = ANTHROPIC_FINISH_REASON_MAP.get(
                response.stop_reason, FinishReason.UNKNOWN
            )

        message: Message = Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            reasoning=reasoning,
            tool_calls=tool_calls,
            usage=usage,
        )

        return Response(
            id=response.id,
            content=content,
            thinking=thinking,
            usage=usage,
            finish_reason=finish_reason,
            message=message,
        )

    @staticmethod
    def _empty_stream() -> Generator[Delta]:
        """返回立即结束的空流式生成器。"""
        return
        yield

    def stream(self, request: Request) -> Generator[Delta]:
        """流式调用接口：在适配器内拼装完整 thinking 签名与密文，块闭合时一次性产出。"""
        max_tokens: int = _require_max_tokens(request.max_tokens)
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return self._empty_stream()

        client: Anthropic = self.client

        def _iter() -> Generator[Delta]:
            create_params: dict[str, Any] = self._build_create_params(
                request, stream=True, max_tokens=max_tokens
            )
            stream: Stream[MessageStreamEvent] = client.messages.create(**create_params)

            response_id: str = ""
            usage_acc: Usage = Usage()
            pending_tools: dict[int, _PendingToolCall] = {}
            pending_thinking: dict[int, _PendingThinking] = {}

            try:
                for stream_event in stream:
                    match stream_event.type:
                        case "message_start":
                            response_id = stream_event.message.id
                            usage_acc = _merge_anthropic_usage(stream_event.message.usage)

                        case "content_block_start":
                            idx: int = stream_event.index
                            cb: Any = stream_event.content_block
                            match getattr(cb, "type", ""):
                                case "tool_use":
                                    pending_tools[idx] = _PendingToolCall(
                                        id=cb.id,
                                        name=cb.name,
                                        initial_input=getattr(cb, "input", None),
                                    )
                                case "thinking":
                                    init_thinking: str = getattr(cb, "thinking", "") or ""
                                    init_sig: str = getattr(cb, "signature", "") or ""
                                    pending_thinking[idx] = _PendingThinking(
                                        index=idx,
                                        block_type="thinking",
                                        thinking_parts=[init_thinking] if init_thinking else [],
                                        signature_parts=[init_sig] if init_sig else [],
                                    )
                                    if init_thinking:
                                        yield Delta(id=response_id, thinking=init_thinking)
                                case "redacted_thinking":
                                    pending_thinking[idx] = _PendingThinking(
                                        index=idx,
                                        block_type="redacted_thinking",
                                        redacted_data=getattr(cb, "data", "") or "",
                                    )

                        case "content_block_delta":
                            idx = stream_event.index
                            delta_obj: Any = stream_event.delta
                            match getattr(delta_obj, "type", ""):
                                case "text_delta":
                                    yield Delta(id=response_id, content=delta_obj.text)
                                case "thinking_delta":
                                    thinking_chunk: str = getattr(delta_obj, "thinking", "") or ""
                                    if thinking_chunk:
                                        _get_or_create_thinking(
                                            pending_thinking, idx
                                        ).thinking_parts.append(thinking_chunk)
                                        yield Delta(id=response_id, thinking=thinking_chunk)
                                case "signature_delta":
                                    # 在适配器内拼装签名碎片，待块闭合时一次性产出，避免被覆盖
                                    sig_chunk: str = getattr(delta_obj, "signature", "") or ""
                                    if sig_chunk:
                                        _get_or_create_thinking(
                                            pending_thinking, idx
                                        ).signature_parts.append(sig_chunk)
                                case "input_json_delta":
                                    pending_tool = pending_tools.get(idx)
                                    if pending_tool is not None:
                                        pending_tool.json_parts.append(delta_obj.partial_json)

                        case "content_block_stop":
                            finished_state: _PendingThinking | None = pending_thinking.pop(
                                stream_event.index,
                                None,
                            )
                            if finished_state is not None:
                                finished_item = finished_state.to_reasoning_item()
                                if finished_item is not None:
                                    yield Delta(id=response_id, reasoning=[finished_item])

                        case "message_delta":
                            finish_reason: FinishReason = FinishReason.UNKNOWN
                            if stream_event.delta.stop_reason:
                                finish_reason = ANTHROPIC_FINISH_REASON_MAP.get(
                                    stream_event.delta.stop_reason, FinishReason.UNKNOWN
                                )

                            usage_acc = _merge_anthropic_usage(
                                getattr(stream_event, "usage", None),
                                base=usage_acc,
                            )
                            delta = Delta(
                                id=response_id,
                                finish_reason=finish_reason,
                                usage=usage_acc.model_copy(),
                            )

                            if pending_tools:
                                delta.tool_calls = [
                                    pending_tools[tool_idx].to_tool_call()
                                    for tool_idx in sorted(pending_tools)
                                ]
                                pending_tools.clear()

                                if finish_reason not in {
                                    FinishReason.TOOL_CALLS,
                                    FinishReason.LENGTH,
                                }:
                                    delta.finish_reason = FinishReason.TOOL_CALLS

                            yield delta
            finally:
                if hasattr(stream, "close"):
                    stream.close()

        return _iter()

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        """零网络查询 Anthropic 或 DeepSeek `/anthropic` 端点的静态模型元数据。"""
        provider: str = "deepseek" if self._is_deepseek_endpoint() else "anthropic"
        return get_model_info(model_id, provider=provider)

    def list_models(self) -> list[ModelInfo]:
        """查询可用模型列表并合并静态窗口与推理档位元数据；DeepSeek 端点失败时回退静态目录。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        is_deepseek: bool = self._is_deepseek_endpoint()
        provider: str = "deepseek" if is_deepseek else "anthropic"
        try:
            infos: list[ModelInfo] = [
                ModelInfo(
                    id=model.id,
                    provider=provider,
                    name=getattr(model, "display_name", None) or model.id,
                    max_output_tokens=_read_non_neg_int(model, "max_tokens") or 0,
                )
                for model in self.client.models.list(limit=1000)
            ]
        except Exception as e:
            self.write_log(sanitize_diagnostic(f"查询模型列表失败: {e}"))
            infos = []

        if infos:
            return merge_model_infos(sorted(infos, key=lambda x: x.id))
        return list_static_models("deepseek") if is_deepseek else []
