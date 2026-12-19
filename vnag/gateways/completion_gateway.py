"""纯 httpx 的 Chat Completions (/v1/chat/completions) 线协议网关实现。"""

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Self

import httpx

from ..constant import ErrorCode, FinishReason, Role
from ..gateway import (
    BaseGateway,
    LlmError,
    parse_tool_arguments,
    project_messages_for_replay,
)
from ..object import (
    BlockEndChunk,
    BlockStartChunk,
    Chunk,
    FinishChunk,
    ImageBlock,
    Message,
    ModelInfo,
    ReplayBlockMeta,
    ReplayEnvelope,
    Request,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ToolArgsDeltaChunk,
    ToolCallBlock,
    Usage,
    UsageChunk,
)
from ._sse import (
    DEFAULT_IDLE_TIMEOUT,
    classify_provider_error,
    create_async_client,
    fetch_model_list,
    iter_sse_events,
    map_httpx_error,
    resolve_reasoning_effort,
    validate_outbound_headers,
)
from .catalog import (
    CompletionsDialect,
    get_model_info,
    get_preset,
)

__all__ = [
    "CompletionGateway",
    "CompletionsDialect",
]

_FINISH_REASON_MAP: Final[dict[str, FinishReason]] = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,
    "content_filter": FinishReason.CONTENT_FILTER,
}


@dataclass
class _ToolCallSlot:
    """Chat Completions 流式解码期间的单个工具调用聚合槽位。"""

    output_index: int
    call_id: str = ""
    tool_name: str = ""
    arg_parts: list[str] = field(default_factory=list)


def _resolve_reasoning_params(
    request: Request,
    dialect: CompletionsDialect,
    model_info: ModelInfo | None,
) -> dict[str, Any]:
    """发包前校验思考档位并按方言机制构造对应的请求载荷字段。"""
    effort, wire_effort = resolve_reasoning_effort(
        request.model,
        request.reasoning_effort,
        model_info,
        mode=dialect.reasoning_mode,
        supported_efforts=dialect.supported_efforts,
        protocol_label="Chat Completions",
    )

    match dialect.reasoning_mode:
        case "none":
            return {}
        case _ if effort is None:
            return {}
        case "reasoning_effort":
            return {} if effort == "off" else {"reasoning_effort": wire_effort or effort}
        case "thinking_object":
            if effort == "off":
                return {"thinking": {"type": "disabled"}}
            thinking_obj: dict[str, Any] = {"type": "enabled", **dialect.thinking_extra}
            if wire_effort is not None:
                thinking_obj["effort"] = wire_effort
            return {"thinking": thinking_obj}
        case "enable_thinking_flag":
            return {"enable_thinking": effort != "off"}
        case "reasoning_split_flag":
            return {"reasoning_split": True} if effort != "off" else {}
        case _:
            if effort == "off":
                return {"reasoning": {"enabled": False}}
            return {"reasoning": {"effort": wire_effort or effort}}


def _serialize_user_content(message: Message) -> str | list[dict[str, Any]]:
    """序列化用户消息内容（纯文本走字符串，含图像块走多模态数组）。"""
    has_image: bool = any(isinstance(b, ImageBlock) for b in message.blocks)
    if not has_image:
        return message.text

    parts: list[dict[str, Any]] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            if block.text:
                parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            if block.url:
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": block.url},
                    }
                )
            else:
                raise LlmError(
                    ErrorCode.INVALID_REQUEST,
                    "Chat Completions 请求中的图像块当前需要提供 url 来源",
                )
    return parts


def _extract_replay_reasoning_details(message: Message) -> list[dict[str, Any]]:
    """从已通过原生回放校验的助手消息中提取结构化 reasoning_details。"""
    if message.replay is None:
        return []

    details: list[dict[str, Any]] = []
    for meta in message.replay.blocks:
        if meta.kind != "thinking":
            continue
        raw_details: Any = meta.extra.get("reasoning_details")
        if isinstance(raw_details, list):
            for entry in raw_details:
                if isinstance(entry, dict):
                    details.append(dict(entry))

    if details:
        return details

    thinking_text: str = message.thinking
    if thinking_text:
        return [{"text": thinking_text}]
    return []


def _serialize_messages(
    projected: Sequence[Message],
    *,
    dialect: CompletionsDialect,
) -> list[dict[str, Any]]:
    """
    将已投影消息列表序列化为 Chat Completions 线缆消息数组。

    仅在方言明确要求且助手消息保留有效非空思考时向 assistant 写入推理字段，
    绝不向非 assistant 角色或无思考助手消息注入空推理字段。
    """
    wire_messages: list[dict[str, Any]] = []

    for msg in projected:
        match msg.role:
            case Role.SYSTEM:
                wire_messages.append({"role": "system", "content": msg.text})
            case Role.DEVELOPER:
                wire_role: str = (
                    "developer" if dialect.supports_developer_role else "system"
                )
                wire_messages.append({"role": wire_role, "content": msg.text})
            case Role.USER:
                wire_messages.append(
                    {"role": "user", "content": _serialize_user_content(msg)}
                )
            case Role.TOOL:
                for tr in msg.tool_results:
                    wire_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.call_id,
                            "content": tr.content,
                        }
                    )
            case Role.ASSISTANT:
                assistant_dict: dict[str, Any] = {"role": "assistant"}
                text: str = msg.text
                tool_calls: list[ToolCallBlock] = msg.tool_calls
                assistant_dict["content"] = (
                    text if text else (None if tool_calls else "")
                )

                if tool_calls:
                    assistant_dict["tool_calls"] = [
                        {
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": (
                                    tc.raw_arguments
                                    if tc.raw_arguments
                                    else json.dumps(tc.arguments, ensure_ascii=False)
                                ),
                            },
                        }
                        for tc in tool_calls
                    ]

                if dialect.requires_reasoning_content_on_assistant and msg.replay is not None:
                    if dialect.reasoning_field == "reasoning_content":
                        thinking_text: str = msg.thinking
                        if thinking_text:
                            assistant_dict["reasoning_content"] = thinking_text
                    elif dialect.reasoning_field == "reasoning_details":
                        details: list[dict[str, Any]] = _extract_replay_reasoning_details(msg)
                        if details:
                            assistant_dict["reasoning_details"] = details

                wire_messages.append(assistant_dict)

    return wire_messages


def _parse_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _parse_usage(raw: Mapping[str, Any], *, cache_inclusive: bool) -> Usage:
    """解析 Chat Completions 用量对象并归一化为互不重叠的四分桶 Usage。"""
    prompt_tokens: int = _parse_int(raw.get("prompt_tokens"))
    output_tokens: int = _parse_int(raw.get("completion_tokens"))

    details: Any = raw.get("prompt_tokens_details")
    cache_read: int = 0
    cache_write: int = 0
    if isinstance(details, Mapping):
        cache_read = _parse_int(details.get("cached_tokens"))
        cache_write = _parse_int(details.get("cache_write_tokens"))

    if cache_read == 0:
        cache_read = _parse_int(raw.get("prompt_cache_hit_tokens"))
    if cache_write == 0:
        cache_write = _parse_int(raw.get("cache_creation_input_tokens"))

    input_tokens: int = (
        max(0, prompt_tokens - cache_read - cache_write)
        if cache_inclusive
        else prompt_tokens
    )
    return Usage(
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
    )


def _merge_reasoning_details(
    target: list[dict[str, Any]],
    incoming: Sequence[Any],
) -> str:
    """合入流式 reasoning_details 增量并提取可展示的纯文本增量。"""
    text_fragments: list[str] = []
    for entry in incoming:
        if not isinstance(entry, Mapping):
            continue
        item: dict[str, Any] = dict(entry)
        piece: Any = item.get("text")
        if isinstance(piece, str) and piece:
            text_fragments.append(piece)

        # 连续同类型且同索引的纯文本明细项就地拼接，避免碎片膨胀
        if (
            target
            and isinstance(piece, str)
            and isinstance(target[-1].get("text"), str)
            and target[-1].get("type") == item.get("type")
            and target[-1].get("index") == item.get("index")
            and target[-1].get("id") == item.get("id")
        ):
            target[-1]["text"] = f"{target[-1]['text']}{piece}"
        else:
            target.append(item)

    return "".join(text_fragments)


def _extract_thinking_delta(
    delta: Mapping[str, Any],
    dialect: CompletionsDialect,
    thinking_details: list[dict[str, Any]],
) -> tuple[str, bool]:
    """按方言声明的 reasoning_field 提取单帧思考文本增量与状态更新标记。"""
    if dialect.reasoning_field == "reasoning_content":
        raw_rc: Any = delta.get("reasoning_content")
        if isinstance(raw_rc, str) and raw_rc:
            return raw_rc, True
    elif dialect.reasoning_field == "reasoning_details":
        raw_rd: Any = delta.get("reasoning_details")
        if isinstance(raw_rd, list) and raw_rd:
            before_len: int = len(thinking_details)
            text: str = _merge_reasoning_details(thinking_details, raw_rd)
            return text, bool(text) or len(thinking_details) > before_len
    return "", False


class CompletionGateway(BaseGateway):
    """基于纯 httpx 与声明式 CompletionsDialect 的 /v1/chat/completions 线协议网关。"""

    default_name: str = "completions"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        provider: str,
        dialect: CompletionsDialect | None = None,
        proxy: str | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        models: Sequence[ModelInfo] = (),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """初始化 Chat Completions 协议网关并创建复用的异步 HTTP 连接池。"""
        if not base_url.strip():
            raise ValueError("base_url 不能为空")
        if not provider.strip():
            raise ValueError("provider 不能为空")
        if idle_timeout <= 0:
            raise ValueError("idle_timeout 必须大于 0")

        self.base_url: str = base_url.strip().rstrip("/")
        self.provider: str = provider.strip()
        self.dialect: CompletionsDialect = (
            dialect.model_copy(deep=True)
            if dialect is not None
            else CompletionsDialect()
        )
        self.idle_timeout: float = idle_timeout
        self._api_key: str = api_key
        self._custom_models: dict[str, ModelInfo] = {
            item.id: item.model_copy(deep=True) for item in models
        }
        self._client: httpx.AsyncClient = create_async_client(
            base_url=self.base_url,
            proxy=proxy,
            idle_timeout=idle_timeout,
            transport=transport,
        )

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        api_key: str = "",
        base_url: str | None = None,
        provider: str | None = None,
        dialect: CompletionsDialect | None = None,
        proxy: str | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        models: Sequence[ModelInfo] = (),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> Self:
        """基于 catalog 中的声明式预设快速构造 CompletionGateway。"""
        spec = get_preset(preset, protocol="completions")
        if not isinstance(spec.dialect, CompletionsDialect):
            raise TypeError(f"预设 [{preset}] 的方言不是 CompletionsDialect")
        return cls(
            base_url=base_url or spec.base_url,
            api_key=api_key,
            provider=provider or spec.provider,
            dialect=dialect or spec.dialect,
            proxy=proxy,
            idle_timeout=idle_timeout,
            models=models,
            transport=transport,
        )

    async def close(self) -> None:
        """关闭底层 httpx 异步客户端与连接池。"""
        await self._client.aclose()

    def _resolve_model_info(self, model_id: str) -> ModelInfo | None:
        custom: ModelInfo | None = self._custom_models.get(model_id)
        if custom is not None:
            return custom
        return get_model_info(self.provider, model_id)

    def _build_headers(self, dialect: CompletionsDialect) -> dict[str, str]:
        headers: dict[str, str] = {
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        if dialect.extra_headers:
            headers.update(dialect.extra_headers)
        return validate_outbound_headers(headers)

    def _build_request_body(
        self,
        request: Request,
    ) -> tuple[dict[str, Any], CompletionsDialect]:
        """校验参数、经统一投影入口处理历史并构造出站 JSON 请求体。"""
        # 阶段 1：解析模型元数据与 compat 覆写，发包前校验思考档位
        model_info: ModelInfo | None = self._resolve_model_info(request.model)
        effective_dialect: CompletionsDialect = (
            self.dialect.with_overrides(model_info.compat)
            if model_info is not None and model_info.compat
            else self.dialect
        )
        reasoning_params: dict[str, Any] = _resolve_reasoning_params(
            request,
            effective_dialect,
            model_info,
        )

        # 阶段 2：经统一回放投影入口处理消息历史并序列化线缆载荷
        projected: list[Message] = project_messages_for_replay(
            request.messages,
            protocol="completions",
            provider=self.provider,
            model=request.model,
            replay_binding=effective_dialect.replay_binding,
            tool_schemas=request.tool_schemas,
        )
        wire_messages: list[dict[str, Any]] = _serialize_messages(
            projected,
            dialect=effective_dialect,
        )

        # 阶段 3：组装标准请求体与方言控制字段
        body: dict[str, Any] = {
            "model": request.model,
            "stream": True,
            "messages": wire_messages,
            **reasoning_params,
        }
        if effective_dialect.include_usage:
            body["stream_options"] = {"include_usage": True}
        if request.max_tokens is not None:
            body[effective_dialect.max_tokens_field] = request.max_tokens
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.cache_key and effective_dialect.supports_prompt_cache_key:
            body["prompt_cache_key"] = request.cache_key
        if request.tool_schemas:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": schema.name,
                        "description": schema.description,
                        "parameters": schema.parameters,
                    },
                }
                for schema in request.tool_schemas
            ]

        return body, effective_dialect

    async def stream(self, request: Request) -> AsyncIterator[Chunk]:
        """执行单次 Chat Completions 流式推理并按序产出 Chunk，不做隐式重试。"""
        body, effective_dialect = self._build_request_body(request)
        headers: dict[str, str] = self._build_headers(effective_dialect)

        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=headers,
                json=body,
            ) as response:
                async for chunk in self._decode_stream(
                    response,
                    request=request,
                    dialect=effective_dialect,
                ):
                    yield chunk
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc

    async def _decode_stream(
        self,
        response: httpx.Response,
        *,
        request: Request,
        dialect: CompletionsDialect,
    ) -> AsyncIterator[Chunk]:
        """解析 Chat Completions SSE 帧并产出有序 Chunk 序列。"""
        next_index: int = 0
        thinking_index: int | None = None
        thinking_parts: list[str] = []
        thinking_details: list[dict[str, Any]] = []

        text_index: int | None = None
        text_parts: list[str] = []

        refusal_parts: list[str] = []
        saw_refusal: bool = False

        tool_slots: dict[int, _ToolCallSlot] = {}
        tool_order: list[int] = []
        replay_by_index: dict[int, ReplayBlockMeta] = {}

        response_id: str | None = None
        finish_reason: FinishReason | None = None
        final_usage: Usage | None = None

        def _close_thinking() -> BlockEndChunk | None:
            nonlocal thinking_index, thinking_parts, thinking_details
            if thinking_index is None:
                return None
            closed_idx: int = thinking_index
            extra: dict[str, Any] = (
                {"reasoning_details": thinking_details} if thinking_details else {}
            )
            meta = ReplayBlockMeta(kind="thinking", extra=extra)
            replay_by_index[closed_idx] = meta
            chunk = BlockEndChunk(
                index=closed_idx,
                block=ThinkingBlock(text="".join(thinking_parts)),
                replay_meta=meta,
            )
            # 重置当前块状态，若后续出现交错思考增量则开启新索引块而非丢弃
            thinking_index = None
            thinking_parts = []
            thinking_details = []
            return chunk

        def _close_text() -> BlockEndChunk | None:
            nonlocal text_index, text_parts
            if text_index is None:
                return None
            closed_idx: int = text_index
            meta = ReplayBlockMeta(kind="text")
            replay_by_index[closed_idx] = meta
            chunk = BlockEndChunk(
                index=closed_idx,
                block=TextBlock(text="".join(text_parts)),
                replay_meta=meta,
            )
            text_index = None
            text_parts = []
            return chunk

        # 阶段 1：逐帧解码 SSE 数据载荷
        async for sse_event in iter_sse_events(
            response,
            idle_timeout=self.idle_timeout,
        ):
            raw_data: str = sse_event.data.strip()
            if raw_data == "[DONE]":
                break

            try:
                payload: Any = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise LlmError(
                    ErrorCode.PROVIDER_ERROR,
                    f"Chat Completions SSE 帧包含非法 JSON: {exc.msg}",
                ) from exc

            if not isinstance(payload, Mapping):
                raise LlmError(
                    ErrorCode.PROVIDER_ERROR,
                    "Chat Completions SSE 帧载荷必须是 JSON 对象",
                )

            if "error" in payload and not payload.get("choices"):
                raise classify_provider_error(
                    payload,
                    status_code=None,
                    headers=response.headers,
                )

            raw_id: Any = payload.get("id")
            if response_id is None and isinstance(raw_id, str) and raw_id:
                response_id = raw_id

            raw_usage: Any = payload.get("usage")
            if isinstance(raw_usage, Mapping) and raw_usage:
                final_usage = _parse_usage(
                    raw_usage,
                    cache_inclusive=dialect.usage_cache_inclusive,
                )

            choices: Any = payload.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            first_choice: Any = choices[0]
            if not isinstance(first_choice, Mapping):
                continue

            delta: Any = first_choice.get("delta")
            if isinstance(delta, Mapping):
                # 处理思考增量
                thinking_delta, has_thinking_update = _extract_thinking_delta(
                    delta,
                    dialect,
                    thinking_details,
                )
                if has_thinking_update:
                    closed_text = _close_text()
                    if closed_text is not None:
                        yield closed_text
                    if thinking_index is None:
                        thinking_index = next_index
                        next_index += 1
                        yield BlockStartChunk(
                            index=thinking_index,
                            block_type="thinking",
                        )
                    if thinking_delta:
                        thinking_parts.append(thinking_delta)
                        yield ThinkingDeltaChunk(
                            index=thinking_index,
                            text=thinking_delta,
                        )

                # 处理文本增量
                raw_content: Any = delta.get("content")
                if isinstance(raw_content, str) and raw_content:
                    closed_thinking = _close_thinking()
                    if closed_thinking is not None:
                        yield closed_thinking
                    if text_index is None:
                        text_index = next_index
                        next_index += 1
                        yield BlockStartChunk(index=text_index, block_type="text")
                    text_parts.append(raw_content)
                    yield TextDeltaChunk(index=text_index, text=raw_content)

                # 处理拒答增量
                raw_refusal: Any = delta.get("refusal")
                if isinstance(raw_refusal, str) and raw_refusal:
                    saw_refusal = True
                    refusal_parts.append(raw_refusal)

                # 处理工具调用增量
                raw_tool_calls: Any = delta.get("tool_calls")
                if isinstance(raw_tool_calls, list) and raw_tool_calls:
                    closed_thinking = _close_thinking()
                    if closed_thinking is not None:
                        yield closed_thinking
                    closed_text = _close_text()
                    if closed_text is not None:
                        yield closed_text

                    for tc_entry in raw_tool_calls:
                        if not isinstance(tc_entry, Mapping):
                            continue
                        wire_idx_raw: Any = tc_entry.get("index")
                        wire_idx: int = (
                            wire_idx_raw
                            if isinstance(wire_idx_raw, int)
                            and not isinstance(wire_idx_raw, bool)
                            and wire_idx_raw >= 0
                            else len(tool_slots)
                        )
                        func_obj: Any = tc_entry.get("function")
                        func_map: Mapping[str, Any] = (
                            func_obj if isinstance(func_obj, Mapping) else {}
                        )

                        slot: _ToolCallSlot | None = tool_slots.get(wire_idx)
                        is_new_slot: bool = slot is None
                        if slot is None:
                            slot = _ToolCallSlot(output_index=next_index)
                            next_index += 1
                            tool_slots[wire_idx] = slot
                            tool_order.append(wire_idx)
                        if isinstance(tc_entry.get("id"), str) and tc_entry["id"]:
                            slot.call_id = tc_entry["id"]
                        if isinstance(func_map.get("name"), str) and func_map["name"]:
                            slot.tool_name = func_map["name"]
                        if is_new_slot:
                            yield BlockStartChunk(
                                index=slot.output_index,
                                block_type="tool_call",
                                call_id=slot.call_id,
                                tool_name=slot.tool_name,
                            )

                        raw_arg_delta: Any = func_map.get("arguments")
                        if isinstance(raw_arg_delta, str) and raw_arg_delta:
                            slot.arg_parts.append(raw_arg_delta)
                            yield ToolArgsDeltaChunk(
                                index=slot.output_index,
                                arguments_delta=raw_arg_delta,
                            )

            raw_finish: Any = first_choice.get("finish_reason")
            if isinstance(raw_finish, str) and raw_finish:
                finish_reason = _FINISH_REASON_MAP.get(
                    raw_finish,
                    FinishReason.UNKNOWN,
                )

        # 阶段 2：结算开放块、校验工具调用参数并产出终结 Chunk
        if finish_reason is None:
            raise LlmError(
                ErrorCode.NETWORK_ERROR,
                "Chat Completions SSE 流在收到 finish_reason 前意外中断",
            )

        closed_thinking = _close_thinking()
        if closed_thinking is not None:
            yield closed_thinking
        closed_text = _close_text()
        if closed_text is not None:
            yield closed_text

        # 独立处理拒答文本与拒答结束原因，保留显式 CONTENT_FILTER 优先级
        if saw_refusal:
            if finish_reason == FinishReason.STOP:
                finish_reason = FinishReason.REFUSAL
            refusal_text: str = "".join(refusal_parts)
            if refusal_text:
                refusal_idx: int = next_index
                next_index += 1
                refusal_meta = ReplayBlockMeta(kind="text")
                replay_by_index[refusal_idx] = refusal_meta
                yield BlockStartChunk(index=refusal_idx, block_type="text")
                yield TextDeltaChunk(index=refusal_idx, text=refusal_text)
                yield BlockEndChunk(
                    index=refusal_idx,
                    block=TextBlock(text=refusal_text),
                    replay_meta=refusal_meta,
                )

        # length 截断时丢弃全部半截工具调用；正常结束时严格校验工具参数必为 JSON 对象
        if finish_reason != FinishReason.LENGTH:
            for wire_idx in tool_order:
                slot = tool_slots[wire_idx]
                if not slot.tool_name:
                    raise LlmError(
                        ErrorCode.PROVIDER_ERROR,
                        "Chat Completions 工具调用缺少函数名",
                    )
                raw_args: str = "".join(slot.arg_parts)
                parsed_args: dict[str, Any] = parse_tool_arguments(
                    slot.tool_name,
                    raw_args,
                )
                tool_meta = ReplayBlockMeta(kind="tool_call")
                replay_by_index[slot.output_index] = tool_meta
                yield BlockEndChunk(
                    index=slot.output_index,
                    block=ToolCallBlock(
                        call_id=slot.call_id or f"call_{slot.output_index}",
                        name=slot.tool_name,
                        arguments=parsed_args,
                        raw_arguments=raw_args,
                    ),
                    replay_meta=tool_meta,
                )

        replay_blocks: list[ReplayBlockMeta] = [
            replay_by_index[idx] for idx in sorted(replay_by_index)
        ]

        if not replay_blocks and finish_reason == FinishReason.STOP:
            raise LlmError(
                ErrorCode.EMPTY_RESPONSE,
                "Chat Completions 推理正常结束但未返回任何内容块",
            )

        if final_usage is not None:
            yield UsageChunk(usage=final_usage)
        elif finish_reason in (FinishReason.REFUSAL, FinishReason.CONTENT_FILTER):
            yield UsageChunk(usage=Usage())

        envelope = ReplayEnvelope(
            protocol="completions",
            provider=self.provider,
            model=request.model,
            response_id=response_id,
            blocks=replay_blocks,
        )
        yield FinishChunk(finish_reason=finish_reason, replay=envelope)

    async def list_models(self) -> list[ModelInfo]:
        """查询远端 /models 并与静态能力目录合并；端点不支持列表接口时回退静态目录。"""
        headers: dict[str, str] = self._build_headers(self.dialect)
        headers["accept"] = "application/json"
        return await fetch_model_list(
            self._client,
            "/models",
            headers=headers,
            provider=self.provider,
            custom_models=self._custom_models,
        )
