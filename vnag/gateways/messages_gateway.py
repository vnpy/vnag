"""纯 httpx 的 Messages (/v1/messages) 线协议网关实现。"""

import hashlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, NoReturn, Self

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
    ToolResultBlock,
    ToolSchema,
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
    MessagesDialect,
    get_model_info,
    get_preset,
)

__all__ = [
    "MessagesDialect",
    "MessagesGateway",
]

_PREFIX_DIGEST_SEED: Final[str] = "vnag/messages-prefix/v1"

_STOP_REASON_MAP: Final[dict[str, FinishReason]] = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "refusal": FinishReason.REFUSAL,
}


def _malformed(detail: str) -> NoReturn:
    raise LlmError(ErrorCode.PROVIDER_ERROR, f"Messages {detail}")


def _require_str(mapping: Mapping[str, Any], key: str, detail: str, *, allow_empty: bool = True) -> str:
    value: Any = mapping.get(key, "" if allow_empty else None)
    if not isinstance(value, str) or (not allow_empty and not value):
        _malformed(detail)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _chain_digest(previous: str, payload: Any) -> str:
    hasher = hashlib.sha256()
    hasher.update(previous.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(_canonical_json(payload).encode("utf-8"))
    return hasher.hexdigest()


def _serialize_input_blocks(message: Message) -> list[dict[str, Any]]:
    """序列化用户或系统提醒消息的内容块为 Messages 线缆格式。"""
    blocks: list[dict[str, Any]] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            if block.text:
                blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            if block.url:
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "url", "url": block.url},
                    }
                )
            else:
                raise LlmError(
                    ErrorCode.INVALID_REQUEST,
                    "Messages 请求中的图像块当前需要提供 url 来源",
                )
    return blocks


def _serialize_tool_results(message: Message) -> list[dict[str, Any]]:
    """序列化工具结果消息为 Messages tool_result 内容块列表。"""
    blocks: list[dict[str, Any]] = []
    for block in message.blocks:
        if not isinstance(block, ToolResultBlock):
            continue
        item: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block.call_id,
            "content": block.content,
        }
        if block.is_error:
            item["is_error"] = True
        blocks.append(item)
    return blocks


def _serialize_assistant_blocks(message: Message) -> list[dict[str, Any]]:
    """序列化已投影的助手消息（有有效回放信封时按索引保真回传思考签名或密文）。"""
    blocks: list[dict[str, Any]] = []
    replay_metas: list[ReplayBlockMeta] | None = (
        message.replay.blocks
        if message.replay is not None and message.has_valid_replay_alignment()
        else None
    )

    for idx, block in enumerate(message.blocks):
        meta: ReplayBlockMeta | None = replay_metas[idx] if replay_metas else None
        if isinstance(block, ThinkingBlock):
            if block.redacted:
                if meta is not None and meta.redacted_data:
                    blocks.append(
                        {
                            "type": "redacted_thinking",
                            "data": meta.redacted_data,
                        }
                    )
            else:
                item: dict[str, Any] = {
                    "type": "thinking",
                    "thinking": block.text,
                }
                if meta is not None and meta.signature is not None:
                    item["signature"] = meta.signature
                blocks.append(item)
        elif isinstance(block, TextBlock):
            if block.text:
                blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolCallBlock):
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block.call_id,
                    "name": block.name,
                    "input": block.arguments,
                }
            )
    return blocks


class _IncrementalWireBuilder:
    """
    与 project_messages_for_replay() 协同的 O(n) 单遍线缆序列化与前缀摘要累计器。

    按实际发往上游的 wire 片段顺序递增计算链式 SHA-256 摘要，
    不提前冻结末尾尚可合并的同角色消息，也不纳入随轮次漂移的 cache_control 断点标记。
    """

    def __init__(
        self,
        *,
        system_text: str,
        wire_tools: list[dict[str, Any]],
        system_update: str,
    ) -> None:
        """初始化单遍线缆构建状态与链式前缀摘要种子。"""
        self._system_update: str = system_update
        self._wire_messages: list[dict[str, Any]] = []
        self._consumed_count: int = 0
        self._seen_conversation: bool = False
        self._digest: str = _chain_digest(
            _PREFIX_DIGEST_SEED,
            {
                "system": system_text or None,
                "tools": wire_tools or None,
            },
        )
        # 尚未闭合的末尾线缆消息缓冲（避免连续同角色消息重复拷贝或提前冻结摘要）
        self._open_role: str | None = None
        self._open_tool_results: list[dict[str, Any]] = []
        self._open_blocks: list[dict[str, Any]] = []
        self._open_asst_hasher: Any = None

    def _start_assistant_hasher(self) -> Any:
        hasher = hashlib.sha256()
        hasher.update(self._digest.encode("utf-8"))
        hasher.update(b"\x00assistant")
        return hasher

    def _close_open_message(self) -> None:
        if self._open_role is None:
            return
        if self._open_role == "user":
            content: list[dict[str, Any]] = [
                *self._open_tool_results,
                *self._open_blocks,
            ]
            wire_msg: dict[str, Any] = {"role": "user", "content": content}
            self._wire_messages.append(wire_msg)
            self._digest = _chain_digest(self._digest, wire_msg)
            self._open_tool_results = []
            self._open_blocks = []
        else:
            wire_msg = {"role": "assistant", "content": self._open_blocks}
            self._wire_messages.append(wire_msg)
            self._digest = str(self._open_asst_hasher.hexdigest())
            self._open_blocks = []
            self._open_asst_hasher = None
        self._open_role = None

    def consume(self, projected: Sequence[Message]) -> None:
        """仅处理游标之后新增的已投影消息，保持整体线性时间复杂度。"""
        total: int = len(projected)
        while self._consumed_count < total:
            msg: Message = projected[self._consumed_count]
            self._consumed_count += 1

            is_tool_result: bool = False
            if msg.role in (Role.SYSTEM, Role.DEVELOPER):
                if not self._seen_conversation or self._system_update == "top_level":
                    continue
                wire_role = "user"
                wire_blocks = _serialize_input_blocks(msg)
            elif msg.role == Role.USER:
                self._seen_conversation = True
                wire_role = "user"
                wire_blocks = _serialize_input_blocks(msg)
            elif msg.role == Role.TOOL:
                self._seen_conversation = True
                wire_role = "user"
                is_tool_result = True
                wire_blocks = _serialize_tool_results(msg)
            else:
                self._seen_conversation = True
                wire_role = "assistant"
                wire_blocks = _serialize_assistant_blocks(msg)

            if not wire_blocks:
                continue

            if self._open_role is not None and self._open_role != wire_role:
                self._close_open_message()

            if wire_role == "user":
                self._open_role = "user"
                if is_tool_result:
                    self._open_tool_results.extend(wire_blocks)
                else:
                    self._open_blocks.extend(wire_blocks)
            else:
                if self._open_role != "assistant":
                    self._open_role = "assistant"
                    self._open_asst_hasher = self._start_assistant_hasher()
                for block in wire_blocks:
                    self._open_blocks.append(block)
                    self._open_asst_hasher.update(b"\x00")
                    self._open_asst_hasher.update(
                        _canonical_json(block).encode("utf-8")
                    )

    def digest_before_assistant(
        self,
        projected: list[Message],
        _schemas: Sequence[ToolSchema],
    ) -> str:
        """供 project_messages_for_replay() 前瞻读取当前前缀摘要，不提前冻结末尾开放消息。"""
        self.consume(projected)
        if self._open_role is None:
            return self._digest
        if self._open_role == "user":
            preview_msg: dict[str, Any] = {
                "role": "user",
                "content": [*self._open_tool_results, *self._open_blocks],
            }
            return _chain_digest(self._digest, preview_msg)
        return str(self._open_asst_hasher.hexdigest())

    def finalize(self, projected: Sequence[Message]) -> tuple[list[dict[str, Any]], str]:
        """消费剩余尾部消息并闭合最后一条线缆消息的最终前缀摘要。"""
        self.consume(projected)
        self._close_open_message()
        return self._wire_messages, self._digest


@dataclass
class _MessagesStreamBlock:
    """Messages SSE 解码期单个活跃内容块的状态。"""

    output_index: int
    block_type: str
    text_parts: list[str] = field(default_factory=list)
    signature_parts: list[str] = field(default_factory=list)
    redacted: bool = False
    redacted_data: str | None = None
    call_id: str = ""
    tool_name: str = ""
    initial_input: dict[str, Any] = field(default_factory=dict)
    json_parts: list[str] = field(default_factory=list)
    closed: bool = False
    invalid_tool_error: LlmError | None = None
    replay_meta: ReplayBlockMeta | None = None


def _extract_top_level_system(
    messages: Sequence[Message],
    *,
    system_update: str,
) -> str:
    """提取需要放入顶层 system 字段的系统文本。"""
    parts: list[str] = []
    seen_conversation: bool = False
    for msg in messages:
        if msg.role in (Role.SYSTEM, Role.DEVELOPER):
            if not seen_conversation or system_update == "top_level":
                text: str = msg.text.strip()
                if text:
                    parts.append(text)
        else:
            seen_conversation = True
    return "\n\n".join(parts)


def _apply_ephemeral_breakpoints(
    body: dict[str, Any],
    *,
    system_text: str,
) -> None:
    """按 Messages 缓存协议最多放置 3 处 ephemeral 断点（system、末尾 tool、末尾消息）。"""
    marker: dict[str, str] = {"type": "ephemeral"}

    if system_text:
        body["system"] = [
            {
                "type": "text",
                "text": system_text,
                "cache_control": dict(marker),
            }
        ]

    tools: Any = body.get("tools")
    if isinstance(tools, list) and tools:
        tools[-1] = {**tools[-1], "cache_control": dict(marker)}

    wire_messages: Any = body.get("messages")
    if isinstance(wire_messages, list) and wire_messages:
        last_content: Any = wire_messages[-1].get("content")
        if isinstance(last_content, list):
            for idx in range(len(last_content) - 1, -1, -1):
                block_type: Any = last_content[idx].get("type")
                if block_type not in ("thinking", "redacted_thinking"):
                    last_content[idx] = {
                        **last_content[idx],
                        "cache_control": dict(marker),
                    }
                    break


def _update_raw_usage(counters: dict[str, int], raw: Any) -> None:
    if not isinstance(raw, Mapping):
        return
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ):
        value: Any = raw.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            counters[key] = value


def _build_usage(counters: Mapping[str, int], *, cache_inclusive: bool) -> Usage:
    raw_input: int = counters.get("input_tokens", 0)
    cache_read: int = counters.get("cache_read_input_tokens", 0)
    cache_write: int = counters.get("cache_creation_input_tokens", 0)
    output_tokens: int = counters.get("output_tokens", 0)
    input_tokens: int = (
        max(0, raw_input - cache_read - cache_write) if cache_inclusive else raw_input
    )
    return Usage(
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
    )


def _resolve_thinking(
    request: Request,
    dialect: MessagesDialect,
    model_info: ModelInfo | None,
) -> tuple[dict[str, Any], bool, int | None]:
    """发包前校验思考档位并构造对应的 Messages 线缆字段。"""
    effort, wire_effort = resolve_reasoning_effort(
        request.model,
        request.reasoning_effort,
        model_info,
        mode=dialect.thinking_mode,
        supported_efforts=dialect.supported_efforts,
        protocol_label="Messages",
    )

    match dialect.thinking_mode:
        case "none":
            return {}, False, None
        case _ if effort is None:
            return {}, False, None
        case _ if effort == "off":
            return {"thinking": {"type": "disabled"}}, False, None
        case "output_config":
            return (
                {
                    "thinking": {"type": "enabled"},
                    "output_config": {"effort": wire_effort or effort},
                },
                True,
                None,
            )
        case "adaptive":
            return (
                {
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": wire_effort or effort},
                },
                True,
                None,
            )
        case "budget":
            budget: int | None = dialect.effort_budgets.get(effort)
            if budget is None and wire_effort is not None:
                budget = dialect.effort_budgets.get(wire_effort)
            if budget is None or budget <= 0:
                raise LlmError(
                    ErrorCode.UNSUPPORTED_REASONING_EFFORT,
                    f"当前 budget 思考模式未定义档位 [{effort}] 的 token 预算",
                )
            return (
                {"thinking": {"type": "enabled", "budget_tokens": budget}},
                True,
                budget,
            )
        case _:
            return {"thinking": {"type": "enabled"}}, True, None


class MessagesGateway(BaseGateway):
    """基于纯 httpx 与声明式 MessagesDialect 的 /v1/messages 线协议网关。"""

    default_name: str = "messages"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        provider: str,
        dialect: MessagesDialect | None = None,
        proxy: str | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        models: Sequence[ModelInfo] = (),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """初始化 Messages 协议网关并创建复用的异步 HTTP 连接池。"""
        if not base_url.strip():
            raise ValueError("base_url 不能为空")
        if not provider.strip():
            raise ValueError("provider 不能为空")
        if idle_timeout <= 0:
            raise ValueError("idle_timeout 必须大于 0")

        self.base_url: str = base_url.strip().rstrip("/")
        self.provider: str = provider.strip()
        self.dialect: MessagesDialect = (
            dialect.model_copy(deep=True) if dialect is not None else MessagesDialect()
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
        dialect: MessagesDialect | None = None,
        proxy: str | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        models: Sequence[ModelInfo] = (),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> Self:
        """基于 catalog 中的声明式预设快速构造 MessagesGateway。"""
        spec = get_preset(preset, protocol="messages")
        if not isinstance(spec.dialect, MessagesDialect):
            raise TypeError(f"预设 [{preset}] 的方言不是 MessagesDialect")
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

    def _endpoint_path(self, suffix: str) -> str:
        if self.base_url.endswith("/v1"):
            return f"/{suffix}"
        return f"/v1/{suffix}"

    def _resolve_model_info(self, model_id: str) -> ModelInfo | None:
        custom: ModelInfo | None = self._custom_models.get(model_id)
        if custom is not None:
            return custom
        return get_model_info(self.provider, model_id)

    def _build_headers(self, dialect: MessagesDialect) -> dict[str, str]:
        headers: dict[str, str] = {
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        if self._api_key:
            if dialect.auth == "bearer":
                headers["authorization"] = f"Bearer {self._api_key}"
            else:
                headers["x-api-key"] = self._api_key
        if dialect.version_header:
            headers["anthropic-version"] = dialect.version_header
        if dialect.beta_headers:
            headers["anthropic-beta"] = ",".join(dialect.beta_headers)
        if dialect.extra_headers:
            headers.update(dialect.extra_headers)
        return validate_outbound_headers(headers)

    def _build_request_body(
        self,
        request: Request,
    ) -> tuple[dict[str, Any], MessagesDialect, str | None]:
        """校验参数、投影回放历史并序列化出站 JSON 请求体，同时返回最终前缀摘要。"""
        # 阶段 1：解析模型元数据与 compat 方言覆写，发包前校验思考档位
        model_info: ModelInfo | None = self._resolve_model_info(request.model)
        effective_dialect: MessagesDialect = (
            self.dialect.with_overrides(model_info.compat)
            if model_info is not None and model_info.compat
            else self.dialect
        )
        thinking_fields, thinking_enabled, budget = _resolve_thinking(
            request,
            effective_dialect,
            model_info,
        )

        # 阶段 2：计算 max_tokens 与 system/tools 骨架
        if request.max_tokens is not None:
            max_tokens: int = request.max_tokens
        elif model_info is not None and model_info.max_output_tokens > 0:
            max_tokens = model_info.max_output_tokens
        else:
            max_tokens = effective_dialect.default_max_tokens

        if budget is not None:
            if request.max_tokens is not None and request.max_tokens <= budget:
                raise LlmError(
                    ErrorCode.INVALID_REQUEST,
                    f"max_tokens ({request.max_tokens}) 必须大于思考预算 budget_tokens ({budget})",
                )
            if max_tokens <= budget:
                model_cap: int = (
                    model_info.max_output_tokens
                    if model_info is not None and model_info.max_output_tokens > budget
                    else budget + 4096
                )
                max_tokens = min(budget + 4096, model_cap)

        system_text: str = _extract_top_level_system(
            request.messages,
            system_update=effective_dialect.system_update,
        )
        wire_tools: list[dict[str, Any]] = [
            {
                "name": schema.name,
                "description": schema.description,
                "input_schema": schema.parameters,
            }
            for schema in request.tool_schemas
        ]

        # 阶段 3：经统一回放投影入口校验历史，并在 O(n) 单遍中同步序列化与累计 prefix_digest
        use_prefix_digest: bool = effective_dialect.replay_binding == "prefix_bound"
        preserve_open: bool = (
            use_prefix_digest
            and effective_dialect.thinking_mode == "budget"
            and thinking_enabled
        )
        wire_builder = _IncrementalWireBuilder(
            system_text=system_text,
            wire_tools=wire_tools,
            system_update=effective_dialect.system_update,
        )
        projected: list[Message] = project_messages_for_replay(
            request.messages,
            protocol="messages",
            provider=self.provider,
            model=request.model,
            replay_binding=effective_dialect.replay_binding,
            tool_schemas=request.tool_schemas,
            preserve_open_tool_turn=preserve_open,
            prefix_digest_fn=(
                wire_builder.digest_before_assistant if use_prefix_digest else None
            ),
        )
        wire_messages, computed_digest = wire_builder.finalize(projected)
        final_digest: str | None = computed_digest if use_prefix_digest else None

        # 阶段 4：拼装完整线缆体并按需贴入 cache_control 断点
        body: dict[str, Any] = {
            "model": request.model,
            "stream": True,
            "max_tokens": max_tokens,
            "messages": wire_messages,
            **thinking_fields,
        }
        if system_text:
            body["system"] = system_text
        if wire_tools:
            body["tools"] = wire_tools
        if not thinking_enabled or effective_dialect.allow_temperature_with_thinking:
            if request.temperature is not None:
                body["temperature"] = request.temperature
            if request.top_p is not None:
                body["top_p"] = request.top_p

        if effective_dialect.cache_control == "ephemeral_breakpoints":
            _apply_ephemeral_breakpoints(body, system_text=system_text)

        return body, effective_dialect, final_digest

    async def stream(self, request: Request) -> AsyncIterator[Chunk]:
        """执行单次 Messages 流式推理并按块序产出 Chunk，不做隐式重试。"""
        body, effective_dialect, final_digest = self._build_request_body(request)
        headers: dict[str, str] = self._build_headers(effective_dialect)
        url: str = self._endpoint_path("messages")

        try:
            async with self._client.stream(
                "POST",
                url,
                headers=headers,
                json=body,
            ) as response:
                async for chunk in self._decode_stream(
                    response,
                    request=request,
                    dialect=effective_dialect,
                    prefix_digest=final_digest,
                ):
                    yield chunk
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc

    async def _decode_stream(
        self,
        response: httpx.Response,
        *,
        request: Request,
        dialect: MessagesDialect,
        prefix_digest: str | None,
    ) -> AsyncIterator[Chunk]:
        """解析 Messages SSE 事件流并产出标准 Chunk 序列。"""
        wire_blocks: dict[int, _MessagesStreamBlock] = {}
        ordered_blocks: list[_MessagesStreamBlock] = []
        skipped_indices: set[int] = set()
        usage_counters: dict[str, int] = {}
        response_id: str | None = None
        started: bool = False
        finish_reason: FinishReason | None = None

        async for sse_event in iter_sse_events(
            response,
            idle_timeout=self.idle_timeout,
        ):
            try:
                payload: Any = json.loads(sse_event.data)
            except json.JSONDecodeError as exc:
                _malformed(f"SSE 帧包含非法 JSON: {exc.msg}")
            if not isinstance(payload, Mapping):
                _malformed("SSE 帧载荷必须是 JSON 对象")

            event_type: Any = payload.get("type")
            if event_type == "error" or ("error" in payload and not event_type):
                raise classify_provider_error(
                    payload,
                    status_code=None,
                    headers=response.headers,
                )

            match event_type:
                case "message_start":
                    message_obj: Any = payload.get("message")
                    if not isinstance(message_obj, Mapping):
                        _malformed("message_start 缺少 message 对象")
                    raw_id: Any = message_obj.get("id")
                    response_id = raw_id if isinstance(raw_id, str) and raw_id else None
                    _update_raw_usage(usage_counters, message_obj.get("usage"))
                    started = True

                case "content_block_start":
                    if not started:
                        _malformed("SSE 在 message_start 之前收到 content_block_start")
                    wire_index: int = self._parse_wire_index(payload)
                    content_block: Any = payload.get("content_block")
                    if not isinstance(content_block, Mapping):
                        _malformed("content_block_start 缺少 content_block 对象")

                    block_kind: str = str(content_block.get("type") or "")
                    if block_kind not in ("text", "thinking", "redacted_thinking", "tool_use"):
                        if dialect.unknown_block == "error":
                            _malformed(f"返回不支持的内容块类型: {block_kind!r}")
                        skipped_indices.add(wire_index)
                        continue

                    output_index: int = len(ordered_blocks)
                    state = self._start_block(output_index, block_kind, content_block)
                    wire_blocks[wire_index] = state
                    ordered_blocks.append(state)

                    if state.block_type == "tool_call":
                        yield BlockStartChunk(
                            index=output_index,
                            block_type="tool_call",
                            call_id=state.call_id,
                            tool_name=state.tool_name,
                        )
                    elif state.block_type == "thinking":
                        yield BlockStartChunk(index=output_index, block_type="thinking")
                        if not state.redacted and state.text_parts:
                            yield ThinkingDeltaChunk(
                                index=output_index,
                                text=state.text_parts[0],
                            )
                    else:
                        yield BlockStartChunk(index=output_index, block_type="text")
                        if state.text_parts:
                            yield TextDeltaChunk(
                                index=output_index,
                                text=state.text_parts[0],
                            )

                case "content_block_delta" | "content_block_stop":
                    wire_index = self._parse_wire_index(payload)
                    if wire_index in skipped_indices:
                        continue
                    state_opt: _MessagesStreamBlock | None = wire_blocks.get(wire_index)
                    if state_opt is None or state_opt.closed:
                        _malformed(f"{event_type} 指向无效或已闭合的块索引: {wire_index}")
                    emitted: Chunk | None = (
                        self._apply_delta(state_opt, payload.get("delta"))
                        if event_type == "content_block_delta"
                        else self._close_block(state_opt)
                    )
                    if emitted is not None:
                        yield emitted

                case "message_delta":
                    delta_obj: Any = payload.get("delta")
                    if isinstance(delta_obj, Mapping):
                        raw_stop: Any = delta_obj.get("stop_reason")
                        if isinstance(raw_stop, str) and raw_stop:
                            finish_reason = _STOP_REASON_MAP.get(
                                raw_stop,
                                FinishReason.UNKNOWN,
                            )
                    _update_raw_usage(usage_counters, payload.get("usage"))

                case "message_stop":
                    resolved_finish: FinishReason = finish_reason or FinishReason.STOP
                    final_usage: Usage = _build_usage(
                        usage_counters,
                        cache_inclusive=dialect.usage_cache_inclusive,
                    )

                    # 检查未闭合块：非截断时报错，截断时闭合残余文本/思考块并丢弃半截工具调用
                    for item in ordered_blocks:
                        if item.closed:
                            continue
                        if resolved_finish != FinishReason.LENGTH:
                            _malformed("在存在未闭合内容块时提前收到 message_stop")
                        if item.block_type != "tool_call":
                            end_chunk = self._close_block(item)
                            if end_chunk is not None:
                                yield end_chunk

                    # 非 max_tokens 截断场景下，任何解析失败的工具参数都必须显式报错
                    if resolved_finish != FinishReason.LENGTH:
                        for item in ordered_blocks:
                            if item.invalid_tool_error is not None:
                                raise item.invalid_tool_error

                    if not ordered_blocks and resolved_finish == FinishReason.STOP:
                        raise LlmError(
                            ErrorCode.EMPTY_RESPONSE,
                            "Messages 推理正常结束但未返回任何内容块",
                        )

                    replay_blocks: list[ReplayBlockMeta] = [
                        item.replay_meta
                        for item in ordered_blocks
                        if item.replay_meta is not None
                        and not (
                            resolved_finish == FinishReason.LENGTH
                            and item.block_type == "tool_call"
                        )
                    ]
                    envelope = ReplayEnvelope(
                        protocol="messages",
                        provider=self.provider,
                        model=request.model,
                        response_id=response_id,
                        prefix_digest=prefix_digest,
                        blocks=replay_blocks,
                    )
                    yield UsageChunk(usage=final_usage)
                    yield FinishChunk(
                        finish_reason=resolved_finish,
                        replay=envelope,
                    )
                    return

        raise LlmError(
            ErrorCode.NETWORK_ERROR,
            "Messages SSE 流在收到 message_stop 前意外中断",
        )

    def _parse_wire_index(self, payload: Mapping[str, Any]) -> int:
        raw_index: Any = payload.get("index")
        if not isinstance(raw_index, int) or isinstance(raw_index, bool) or raw_index < 0:
            _malformed(f"SSE 块索引非法: {raw_index!r}")
        return raw_index

    def _start_block(
        self,
        output_index: int,
        block_kind: str,
        content_block: Mapping[str, Any],
    ) -> _MessagesStreamBlock:
        match block_kind:
            case "text":
                initial_text: str = _require_str(content_block, "text", "text 块字段非字符串")
                return _MessagesStreamBlock(
                    output_index=output_index,
                    block_type="text",
                    text_parts=[initial_text] if initial_text else [],
                )
            case "thinking":
                initial_thinking: str = _require_str(
                    content_block, "thinking", "thinking 块字段非字符串"
                )
                raw_sig: Any = content_block.get("signature")
                return _MessagesStreamBlock(
                    output_index=output_index,
                    block_type="thinking",
                    text_parts=[initial_thinking] if initial_thinking else [],
                    signature_parts=[raw_sig] if isinstance(raw_sig, str) and raw_sig else [],
                )
            case "redacted_thinking":
                raw_data: str = _require_str(
                    content_block,
                    "data",
                    "redacted_thinking 块缺少密文 data",
                    allow_empty=False,
                )
                return _MessagesStreamBlock(
                    output_index=output_index,
                    block_type="thinking",
                    redacted=True,
                    redacted_data=raw_data,
                )
            case _:
                call_id: str = _require_str(
                    content_block, "id", "tool_use 缺少合法 id", allow_empty=False
                )
                tool_name: str = _require_str(
                    content_block, "name", "tool_use 缺少合法 name", allow_empty=False
                )
                raw_input: Any = content_block.get("input")
                if raw_input is not None and not isinstance(raw_input, dict):
                    _malformed("tool_use.input 必须是对象")
                return _MessagesStreamBlock(
                    output_index=output_index,
                    block_type="tool_call",
                    call_id=call_id,
                    tool_name=tool_name,
                    initial_input=dict(raw_input) if raw_input is not None else {},
                )

    def _apply_delta(
        self,
        state: _MessagesStreamBlock,
        raw_delta: Any,
    ) -> Chunk | None:
        if not isinstance(raw_delta, Mapping):
            _malformed("delta 必须是 JSON 对象")

        delta_type: str = str(raw_delta.get("type") or "")
        match (delta_type, state.block_type):
            case ("text_delta", "text"):
                text: str = _require_str(raw_delta, "text", "text_delta 缺少文本")
                state.text_parts.append(text)
                return TextDeltaChunk(index=state.output_index, text=text)
            case ("thinking_delta", "thinking"):
                thinking: str = _require_str(raw_delta, "thinking", "thinking_delta 缺少文本")
                state.text_parts.append(thinking)
                return ThinkingDeltaChunk(index=state.output_index, text=thinking)
            case ("signature_delta", "thinking"):
                sig: str = _require_str(raw_delta, "signature", "signature_delta 缺少签名字符串")
                state.signature_parts.append(sig)
                return None
            case ("input_json_delta", "tool_call"):
                partial_json: str = _require_str(
                    raw_delta, "partial_json", "input_json_delta 缺少字符串片段"
                )
                state.json_parts.append(partial_json)
                return ToolArgsDeltaChunk(
                    index=state.output_index,
                    arguments_delta=partial_json,
                )
            case _:
                _malformed(f"收到与块类型 [{state.block_type}] 不匹配的 delta: {delta_type!r}")

    def _close_block(self, state: _MessagesStreamBlock) -> BlockEndChunk | None:
        state.closed = True
        if state.block_type == "text":
            meta = ReplayBlockMeta(kind="text")
            state.replay_meta = meta
            return BlockEndChunk(
                index=state.output_index,
                block=TextBlock(text="".join(state.text_parts)),
                replay_meta=meta,
            )

        if state.block_type == "thinking":
            if state.redacted:
                meta = ReplayBlockMeta(
                    kind="thinking",
                    redacted_data=state.redacted_data,
                )
                state.replay_meta = meta
                return BlockEndChunk(
                    index=state.output_index,
                    block=ThinkingBlock(text="", redacted=True),
                    replay_meta=meta,
                )
            signature: str | None = (
                "".join(state.signature_parts) if state.signature_parts else None
            )
            meta = ReplayBlockMeta(kind="thinking", signature=signature)
            state.replay_meta = meta
            return BlockEndChunk(
                index=state.output_index,
                block=ThinkingBlock(text="".join(state.text_parts), redacted=False),
                replay_meta=meta,
            )

        # tool_call：有非空增量 JSON 时优先校验原始增量串，否则沿用 content_block_start.input
        joined_json: str = "".join(state.json_parts)
        raw_str: str = (
            joined_json
            if joined_json
            else json.dumps(state.initial_input, ensure_ascii=False)
        )
        try:
            parsed: dict[str, Any] = parse_tool_arguments(state.tool_name, raw_str)
        except LlmError as exc:
            # 暂存参数错误，待 message_stop 确认非 max_tokens 截断后再抛出
            state.invalid_tool_error = exc
            return None

        meta = ReplayBlockMeta(kind="tool_call")
        state.replay_meta = meta
        return BlockEndChunk(
            index=state.output_index,
            block=ToolCallBlock(
                call_id=state.call_id,
                name=state.tool_name,
                arguments=parsed,
                raw_arguments=raw_str,
            ),
            replay_meta=meta,
        )

    async def list_models(self) -> list[ModelInfo]:
        """查询远端 /v1/models 并与静态能力目录合并；端点不支持列表接口时回退静态目录。"""
        headers: dict[str, str] = self._build_headers(self.dialect)
        headers["accept"] = "application/json"
        return await fetch_model_list(
            self._client,
            self._endpoint_path("models"),
            headers=headers,
            provider=self.provider,
            custom_models=self._custom_models,
        )
