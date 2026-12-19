"""无状态推理网关抽象基类、领域异常、块聚合器与出站消息回放投影。"""

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from .constant import ErrorCode, FinishReason, Role
from .object import (
    BlockEndChunk,
    BlockStartChunk,
    BlockType,
    Chunk,
    ContentBlock,
    FinishChunk,
    Message,
    MessageSource,
    ModelInfo,
    ProtocolKind,
    ReplayBinding,
    ReplayBlockMeta,
    ReplayEnvelope,
    Request,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ToolArgsDeltaChunk,
    ToolCallBlock,
    ToolSchema,
    Usage,
    UsageChunk,
)

_MAX_DIAGNOSTIC_LEN: Final[int] = 512
_BEARER_OR_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(\bbearer\s+|(?:api[_-]?key|x-api-key|authorization)\s*["']?\s*[:=]\s*["']?)([^\s"',;{}]{6,})"""
)
_SK_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b(sk-)[a-zA-Z0-9._-]{6,}")
_CONTROL_CHAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_diagnostic(text: str, *, max_len: int = _MAX_DIAGNOSTIC_LEN) -> str:
    """脱敏并截断错误诊断文本，避免凭据泄露或日志被超大响应体撑爆。"""
    cleaned: str = _CONTROL_CHAR_PATTERN.sub(" ", text).strip()
    cleaned = _BEARER_OR_KEY_PATTERN.sub(r"\1***", cleaned)
    cleaned = _SK_TOKEN_PATTERN.sub(r"\1***", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max(0, max_len - 3)] + "..."
    return cleaned


class LlmError(RuntimeError):
    """统一的模型推理协议、传输与参数校验异常。"""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        request_id: str | None = None,
        raw_arguments: str | None = None,
        provider_code: str | None = None,
    ) -> None:
        """初始化推理领域异常并自动脱敏限长诊断信息。"""
        self.code: ErrorCode = code
        self.message: str = sanitize_diagnostic(message)
        self.status_code: int | None = status_code
        self.retry_after: float | None = retry_after
        self.request_id: str | None = request_id
        self.raw_arguments: str | None = raw_arguments
        self.provider_code: str | None = provider_code
        super().__init__(self.message)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"包含非标准 JSON 常量: {token}")


def parse_tool_arguments(tool_name: str, raw_arguments: str) -> dict[str, Any]:
    """
    严格解析并校验模型生成的工具调用原始 JSON 参数。

    参数必须是合法的标准 JSON 对象（dict），拒绝 NaN/Infinity、非对象类型、
    超长整数与空串；失败一律抛出 LlmError(ErrorCode.INVALID_TOOL_ARGUMENTS)，
    绝不静默降级为空字典。
    """
    try:
        parsed: Any = json.loads(
            raw_arguments,
            parse_constant=_reject_json_constant,
        )
    except ValueError as exc:
        raise LlmError(
            ErrorCode.INVALID_TOOL_ARGUMENTS,
            f"工具 [{tool_name}] 参数 JSON 解析失败: {exc}",
            raw_arguments=raw_arguments,
        ) from exc

    if not isinstance(parsed, dict):
        raise LlmError(
            ErrorCode.INVALID_TOOL_ARGUMENTS,
            f"工具 [{tool_name}] 参数必须是 JSON 对象，实际为 {type(parsed).__name__}",
            raw_arguments=raw_arguments,
        )

    return parsed


@dataclass
class _PartialBlock:
    """流式组装期间的单个内容块增量状态。"""

    index: int
    block_type: BlockType
    text_parts: list[str] = field(default_factory=list)
    call_id: str = ""
    tool_name: str = ""
    arg_parts: list[str] = field(default_factory=list)
    block: ContentBlock | None = None
    replay_meta: ReplayBlockMeta | None = None


def _resolve_block_type(block: ContentBlock) -> BlockType:
    if block.type == "thinking":
        return "thinking"
    if block.type == "tool_call":
        return "tool_call"
    return "text"


class BlockAssembler:
    """
    流式 Chunk 到完整内容块与助手消息的增量聚合器。

    支持完整块事件（BlockStartChunk / BlockEndChunk）与纯增量流；
    在 FinishReason.LENGTH 截断场景下统一丢弃未执行的安全边界工具调用，
    并同步过滤 ReplayEnvelope.blocks 以保持与输出内容块的一一对齐。
    """

    def __init__(self) -> None:
        """初始化空的块聚合状态。"""
        self._partials: dict[int, _PartialBlock] = {}
        self._order: list[int] = []
        self._usage: Usage | None = None
        self._finish_reason: FinishReason = FinishReason.STOP
        self._replay: ReplayEnvelope | None = None

    @property
    def usage(self) -> Usage | None:
        """返回流式结束时汇总的 Token 用量。"""
        return self._usage.model_copy(deep=True) if self._usage is not None else None

    @property
    def finish_reason(self) -> FinishReason:
        """返回本次推理流的结束原因（未收到 FinishChunk 时默认为 STOP）。"""
        return self._finish_reason

    @property
    def replay(self) -> ReplayEnvelope | None:
        """返回与当前最终内容块严格对齐的回放信封。"""
        _, envelope = self._assemble()
        return envelope

    def push(self, chunk: Chunk) -> None:
        """按流式到达顺序消费单个 Chunk。"""
        match chunk:
            case BlockStartChunk():
                if chunk.index not in self._partials:
                    self._order.append(chunk.index)
                    self._partials[chunk.index] = _PartialBlock(
                        index=chunk.index,
                        block_type=chunk.block_type,
                        call_id=chunk.call_id,
                        tool_name=chunk.tool_name,
                    )
            case TextDeltaChunk():
                slot = self._ensure_slot(chunk.index, "text")
                if slot.block is None:
                    slot.text_parts.append(chunk.text)
            case ThinkingDeltaChunk():
                slot = self._ensure_slot(chunk.index, "thinking")
                if slot.block is None:
                    slot.text_parts.append(chunk.text)
            case ToolArgsDeltaChunk():
                slot = self._ensure_slot(chunk.index, "tool_call")
                if slot.block is None:
                    slot.arg_parts.append(chunk.arguments_delta)
            case BlockEndChunk():
                slot = self._ensure_slot(chunk.index, _resolve_block_type(chunk.block))
                # 首次闭合生效，忽略已闭合块之后的迟到分片
                if slot.block is None:
                    slot.block = chunk.block
                    slot.replay_meta = chunk.replay_meta
            case UsageChunk():
                self._usage = chunk.usage
            case FinishChunk():
                self._finish_reason = chunk.finish_reason
                self._replay = chunk.replay

    def blocks(self) -> list[ContentBlock]:
        """返回按流序聚合后的最终内容块列表。"""
        result_blocks, _ = self._assemble()
        return result_blocks

    def interrupted_blocks(self) -> list[ContentBlock]:
        """
        提取流式中断前可安全落盘的内容块前缀。

        仅保留非空的文本与明文思考块，剔除全部未派发的工具调用块。
        """
        kept: list[ContentBlock] = []
        for idx in self._order:
            slot = self._partials[idx]
            block_type = (
                slot.block.type if slot.block is not None else slot.block_type
            )
            if block_type not in ("text", "thinking"):
                continue

            materialized = self._materialize_slot(slot, validate_tools=False)
            if isinstance(materialized, TextBlock) and materialized.text.strip():
                kept.append(materialized)
            elif (
                isinstance(materialized, ThinkingBlock)
                and not materialized.redacted
                and materialized.text.strip()
            ):
                kept.append(materialized)

        return kept

    def to_message(self, *, source: MessageSource | None = None) -> Message:
        """构造聚合后的标准助手消息对象。"""
        result_blocks, envelope = self._assemble()
        resolved_source: MessageSource | None = source
        if resolved_source is None and envelope is not None:
            resolved_source = MessageSource(
                protocol=envelope.protocol,
                provider=envelope.provider,
                model=envelope.model,
            )

        return Message(
            role=Role.ASSISTANT,
            blocks=result_blocks,
            source=resolved_source,
            replay=envelope,
            usage=self.usage,
        )

    def _ensure_slot(self, index: int, block_type: BlockType) -> _PartialBlock:
        slot = self._partials.get(index)
        if slot is None:
            slot = _PartialBlock(index=index, block_type=block_type)
            self._partials[index] = slot
            self._order.append(index)
        return slot

    def _materialize_slot(
        self,
        slot: _PartialBlock,
        *,
        validate_tools: bool,
    ) -> ContentBlock:
        if slot.block is not None:
            if (
                validate_tools
                and isinstance(slot.block, ToolCallBlock)
                and slot.block.raw_arguments
            ):
                parsed = parse_tool_arguments(slot.block.name, slot.block.raw_arguments)
                return slot.block.model_copy(update={"arguments": parsed}, deep=True)
            return slot.block.model_copy(deep=True)

        if slot.block_type == "text":
            return TextBlock(text="".join(slot.text_parts))

        if slot.block_type == "thinking":
            return ThinkingBlock(text="".join(slot.text_parts))

        raw_args: str = "".join(slot.arg_parts)
        tool_name: str = slot.tool_name or f"call_{slot.index}"
        parsed_args: dict[str, Any] = (
            parse_tool_arguments(tool_name, raw_args) if validate_tools else {}
        )
        return ToolCallBlock(
            call_id=slot.call_id or f"call_{slot.index}",
            name=slot.tool_name,
            arguments=parsed_args,
            raw_arguments=raw_args,
        )

    def _assemble(self) -> tuple[list[ContentBlock], ReplayEnvelope | None]:
        all_slots: list[_PartialBlock] = [self._partials[idx] for idx in self._order]
        drop_tools: bool = self._finish_reason == FinishReason.LENGTH

        # max_tokens 截断时丢弃全部工具调用，避免执行残缺参数
        if drop_tools:
            kept_positions: list[int] = [
                pos
                for pos, slot in enumerate(all_slots)
                if (
                    slot.block.type if slot.block is not None else slot.block_type
                )
                != "tool_call"
            ]
            result_blocks: list[ContentBlock] = [
                self._materialize_slot(all_slots[pos], validate_tools=False)
                for pos in kept_positions
            ]
        else:
            kept_positions = list(range(len(all_slots)))
            result_blocks = [
                self._materialize_slot(slot, validate_tools=True)
                for slot in all_slots
            ]

        if self._replay is None:
            return result_blocks, None

        envelope = self._replay
        aligned_blocks: list[ReplayBlockMeta] | None = self._align_replay_blocks(
            envelope,
            all_slots,
            kept_positions,
            result_blocks,
        )
        if aligned_blocks is None:
            return result_blocks, None

        return (
            result_blocks,
            envelope.model_copy(update={"blocks": aligned_blocks}, deep=True),
        )

    def _align_replay_blocks(
        self,
        envelope: ReplayEnvelope,
        all_slots: list[_PartialBlock],
        kept_positions: list[int],
        result_blocks: list[ContentBlock],
    ) -> list[ReplayBlockMeta] | None:
        def _matches(metas: Sequence[ReplayBlockMeta]) -> bool:
            return len(metas) == len(result_blocks) and all(
                meta.kind == block.type
                for meta, block in zip(metas, result_blocks, strict=True)
            )

        # FinishChunk 已与最终块对齐时直接深拷贝；否则按截断保留位同步裁减
        if _matches(envelope.blocks):
            return [meta.model_copy(deep=True) for meta in envelope.blocks]
        if len(envelope.blocks) == len(all_slots):
            pruned: list[ReplayBlockMeta] = [
                envelope.blocks[pos].model_copy(deep=True) for pos in kept_positions
            ]
            if _matches(pruned):
                return pruned
        return None


class BaseGateway(ABC):
    """无状态单次模型推理网关抽象基类。"""

    default_name: str = ""

    @abstractmethod
    def stream(self, request: Request) -> AsyncIterator[Chunk]:
        """执行单次无状态流式模型推理并按序产出 Chunk，不做隐式重试。"""

    async def invoke(self, request: Request) -> Message:
        """执行单次无状态推理并聚合流式 Chunk 为完整助手消息，不做隐式重试。"""
        assembler = BlockAssembler()
        async for chunk in self.stream(request):
            assembler.push(chunk)
        return assembler.to_message()

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """查询当前网关可用的模型元数据列表。"""

    async def close(self) -> None:
        """释放底层网络客户端与连接池资源（默认无操作）。"""
        return None


def project_messages_for_replay(
    messages: Sequence[Message],
    *,
    protocol: ProtocolKind,
    provider: str,
    model: str,
    replay_binding: ReplayBinding = "model_bound",
    tool_schemas: Sequence[ToolSchema] = (),
    preserve_open_tool_turn: bool = False,
    prefix_digest_fn: Callable[[list[Message], Sequence[ToolSchema]], str] | None = None,
) -> list[Message]:
    """
    按目标协议路由、前缀摘要绑定与开放工具轮次规则投影出站消息列表。

    返回全新的消息副本列表，不修改入参对象。当消息序列以工具结果结尾且
    preserve_open_tool_turn 为 True 时，位于最后一条用户消息之后、携带工具调用的
    助手消息将保留原生回放资格，以支持手动思考模式下的工具续调。
    """
    # 定位最后一条用户消息，判断是否处于待模型续调的开放工具轮次
    last_user_idx: int = -1
    for idx, msg in enumerate(messages):
        if msg.role == Role.USER:
            last_user_idx = idx
    in_open_tool_turn: bool = bool(messages) and messages[-1].role == Role.TOOL

    # 按序投影每条消息；非助手消息直接深拷贝，助手消息校验回放资格与前缀摘要
    projected: list[Message] = []
    for idx, msg in enumerate(messages):
        if msg.role != Role.ASSISTANT:
            projected.append(msg.model_copy(deep=True))
            continue

        keep_open: bool = (
            preserve_open_tool_turn
            and in_open_tool_turn
            and idx > last_user_idx
            and bool(msg.tool_calls)
        )
        digest: str | None = (
            prefix_digest_fn(projected, tool_schemas)
            if prefix_digest_fn is not None
            else None
        )
        projected.append(
            msg.project_for_replay(
                protocol,
                provider,
                model,
                replay_binding=replay_binding,
                current_prefix_digest=digest,
                preserve_open_tool_turn=keep_open,
            )
        )

    return projected
