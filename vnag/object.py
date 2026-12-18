"""框架公共数据契约：有序内容块、版本化无损回放信封、流式 Chunk 与推理配置对象。"""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from .constant import FinishReason, Role

ProtocolKind = Literal["messages", "responses", "completions"]
ReplayBinding = Literal["prefix_bound", "model_bound", "allow_empty", "drop"]
ReplayBlockKind = Literal["text", "thinking", "tool_call"]
StreamBlockType = Literal["text", "thinking", "tool_call"]


class TextBlock(BaseModel):
    """
    纯文本内容块。
    """

    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(BaseModel):
    """
    面向展示与可移植历史的中性思考块；厂商原生回放凭据保存在 ReplayEnvelope 中。
    """

    type: Literal["thinking"] = "thinking"
    text: str = ""
    redacted: bool = False


class ToolCallBlock(BaseModel):
    """
    模型发出的工具调用块。
    """

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class ToolResultBlock(BaseModel):
    """
    工具执行结果块，附带错误语义与结构化扩展元数据。
    """

    type: Literal["tool_result"] = "tool_result"
    call_id: str
    name: str
    content: str
    is_error: bool = False
    error_code: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class ImageBlock(BaseModel):
    """
    图像附件内容块。
    """

    type: Literal["image"] = "image"
    mime: str
    attachment_id: str = ""
    path: str = ""
    url: str = ""


ContentBlock = Annotated[
    TextBlock | ThinkingBlock | ToolCallBlock | ToolResultBlock | ImageBlock,
    Field(discriminator="type"),
]


class MessageSource(BaseModel):
    """
    记录产出某条 assistant 消息的精确协议、厂商与模型路由信息。
    """

    protocol: ProtocolKind
    provider: str
    model: str
    response_model: str | None = None


class ReplayBlockMeta(BaseModel):
    """
    与 Message.blocks 按索引对齐的厂商私有回放元数据（不进入展示文本）。
    """

    kind: ReplayBlockKind
    signature: str | None = None
    redacted_data: str | None = None
    encrypted_content: str | None = None
    item_id: str | None = None
    thought_signature: str | None = None
    namespace: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def has_thinking_credential(self, *, redacted: bool = False) -> bool:
        """
        判断该块是否携带与思考形态匹配的厂商原生回放凭据。
        """
        if redacted:
            return bool(self.redacted_data or self.encrypted_content)
        return bool(self.signature or self.encrypted_content)


class ReplayEnvelope(BaseModel):
    """
    版本化无损回放信封，确保三协议保真与跨模型、跨前缀安全降级。
    """

    version: Literal[1] = 1
    protocol: ProtocolKind
    provider: str
    model: str
    response_id: str | None = None
    prefix_digest: str | None = None
    blocks: list[ReplayBlockMeta] = Field(default_factory=list)

    def matches_target(
        self,
        protocol: ProtocolKind,
        provider: str,
        model: str,
    ) -> bool:
        """
        检查信封来源是否与目标协议、厂商及模型精确一致。
        """
        return (
            self.protocol == protocol
            and self.provider == provider
            and self.model == model
        )


class Usage(BaseModel):
    """
    互不重叠的 Token 用量分桶。
    """

    input_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_input_tokens(self) -> int:
        """
        返回包含缓存读写在内的总输入 Token 数。
        """
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        """
        返回总 Token 用量（总输入加输出）。
        """
        return self.total_input_tokens + self.output_tokens


class Message(BaseModel):
    """
    标准化对话消息对象，以有序 blocks 表达多模态、思考与工具交互内容。
    """

    role: Role
    blocks: list[ContentBlock] = Field(default_factory=list)
    source: MessageSource | None = None
    replay: ReplayEnvelope | None = None
    usage: Usage | None = None

    @property
    def text(self) -> str:
        """
        按块顺序拼接所有文本块内容。
        """
        return "".join(
            block.text for block in self.blocks if isinstance(block, TextBlock)
        )

    @property
    def thinking(self) -> str:
        """
        按块顺序拼接所有明文思考块内容（跳过密文 redacted 块）。
        """
        return "".join(
            block.text
            for block in self.blocks
            if isinstance(block, ThinkingBlock) and not block.redacted
        )

    @property
    def tool_calls(self) -> list[ToolCallBlock]:
        """
        按序提取消息中的全部工具调用块。
        """
        return [
            block for block in self.blocks if isinstance(block, ToolCallBlock)
        ]

    @property
    def tool_results(self) -> list[ToolResultBlock]:
        """
        按序提取消息中的全部工具结果块。
        """
        return [
            block for block in self.blocks if isinstance(block, ToolResultBlock)
        ]

    def has_valid_replay_alignment(self) -> bool:
        """
        校验 ReplayEnvelope.blocks 是否与 Message.blocks 数量和类型逐项对齐。
        """
        if self.replay is None:
            return False
        if len(self.replay.blocks) != len(self.blocks):
            return False

        return all(
            meta.kind == block.type
            for block, meta in zip(self.blocks, self.replay.blocks, strict=True)
        )

    def can_replay_native(
        self,
        protocol: ProtocolKind,
        provider: str,
        model: str,
        *,
        replay_binding: ReplayBinding = "model_bound",
        current_prefix_digest: str | None = None,
        preserve_open_tool_turn: bool = False,
    ) -> bool:
        """
        判定该 assistant 消息能否向目标协议与模型执行原生无损回放。

        除目标路由与块结构对齐外，同时检查前缀摘要绑定（prefix_bound）与思考签名完整性；
        手动思考下当前未闭合工具轮次的最后一条 assistant 可通过 preserve_open_tool_turn
        保留原生回放，避免触发上游协议拒绝。
        """
        if self.role != Role.ASSISTANT or self.replay is None:
            return False
        if replay_binding == "drop":
            return False
        if not self.replay.matches_target(protocol, provider, model):
            return False
        if not self.has_valid_replay_alignment():
            return False

        # Messages / Responses 协议在非 allow_empty 模式下，思考块必须携带匹配形态的回放凭据
        if protocol != "completions" and replay_binding != "allow_empty":
            for block, meta in zip(self.blocks, self.replay.blocks, strict=True):
                if isinstance(block, ThinkingBlock) and not meta.has_thinking_credential(
                    redacted=block.redacted
                ):
                    return False

        # Anthropic 官方等 prefix_bound 端点在前缀变更后须剥除过期签名思考块
        if replay_binding == "prefix_bound":
            digest_matches: bool = (
                self.replay.prefix_digest is not None
                and current_prefix_digest is not None
                and self.replay.prefix_digest == current_prefix_digest
            )
            if not digest_matches and not preserve_open_tool_turn:
                return False

        return True

    def degrade_for_replay(self) -> Self:
        """
        构造降级后的可移植消息副本，剔除思考块与厂商回放信封。

        原消息保持无损不变，切换回原模型时仍可从持久日志恢复原生回放。
        """
        portable_blocks: list[ContentBlock] = [
            block.model_copy(deep=True)
            for block in self.blocks
            if not isinstance(block, ThinkingBlock)
        ]
        return type(self)(
            role=self.role,
            blocks=portable_blocks,
            source=self.source.model_copy(deep=True) if self.source else None,
            replay=None,
            usage=self.usage.model_copy(deep=True) if self.usage else None,
        )

    def project_for_replay(
        self,
        protocol: ProtocolKind,
        provider: str,
        model: str,
        *,
        replay_binding: ReplayBinding = "model_bound",
        current_prefix_digest: str | None = None,
        preserve_open_tool_turn: bool = False,
    ) -> Self:
        """
        按目标路由与回放绑定策略投影出站消息（永不原地修改当前对象）。
        """
        if self.role != Role.ASSISTANT:
            return self.model_copy(deep=True)

        if self.can_replay_native(
            protocol,
            provider,
            model,
            replay_binding=replay_binding,
            current_prefix_digest=current_prefix_digest,
            preserve_open_tool_turn=preserve_open_tool_turn,
        ):
            return self.model_copy(deep=True)

        return self.degrade_for_replay()


class ToolSchema(BaseModel):
    """
    纯描述性工具 Schema 定义（不包含执行逻辑）。
    """

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ModelRoute(BaseModel):
    """不可变模型路由值对象（用于多 Gateway 路由与子代理授权白名单）。"""

    model_config = ConfigDict(frozen=True)

    gateway: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ModelInfo(BaseModel):
    """
    模型元数据与推理能力声明（静态目录与动态列表合并后的统一结构）。
    """

    id: str
    provider: str = ""
    name: str = ""
    context_window: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=0, ge=0)
    # 中性思考档位 -> 线协议字段值（None 表示沿用协议默认开关或省略语义）；空字典表示不可调
    reasoning_efforts: dict[str, str | None] = Field(default_factory=dict)
    default_reasoning_effort: str | None = None
    compat: dict[str, Any] = Field(default_factory=dict)


class Request(BaseModel):
    """
    标准化的单次模型推理请求对象。
    """

    model: str
    messages: list[Message]
    tool_schemas: list[ToolSchema] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: str | None = None
    cache_key: str | None = None


class Profile(BaseModel):
    """
    智能体运行配置模板。
    """

    name: str
    prompt: str = ""
    tools: list[str] = Field(default_factory=list)
    use_skills: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_steps: int = Field(default=500, gt=0)


class BlockStartChunk(BaseModel):
    """
    流式内容块开始信号。
    """

    kind: Literal["block_start"] = "block_start"
    index: int = Field(ge=0)
    block_type: StreamBlockType
    call_id: str = ""
    tool_name: str = ""


class TextDeltaChunk(BaseModel):
    """
    流式文本增量块。
    """

    kind: Literal["text_delta"] = "text_delta"
    index: int = Field(ge=0)
    text: str


class ThinkingDeltaChunk(BaseModel):
    """
    流式思考增量块。
    """

    kind: Literal["thinking_delta"] = "thinking_delta"
    index: int = Field(ge=0)
    text: str


class ToolArgsDeltaChunk(BaseModel):
    """
    流式工具调用参数增量片段（原始 JSON 文本）。
    """

    kind: Literal["tool_args_delta"] = "tool_args_delta"
    index: int = Field(ge=0)
    arguments_delta: str


class BlockEndChunk(BaseModel):
    """
    流式内容块闭合信号，携带完整内容块及对应的回放元数据。
    """

    kind: Literal["block_end"] = "block_end"
    index: int = Field(ge=0)
    block: ContentBlock
    replay_meta: ReplayBlockMeta | None = None


class UsageChunk(BaseModel):
    """
    流式 Token 用量报告块。
    """

    kind: Literal["usage"] = "usage"
    usage: Usage


class FinishChunk(BaseModel):
    """
    单次模型推理流结束信号，携带结束原因与完整回放信封。
    """

    kind: Literal["finish"] = "finish"
    finish_reason: FinishReason
    replay: ReplayEnvelope | None = None


Chunk = Annotated[
    BlockStartChunk
    | TextDeltaChunk
    | ThinkingDeltaChunk
    | ToolArgsDeltaChunk
    | BlockEndChunk
    | UsageChunk
    | FinishChunk,
    Field(discriminator="kind"),
]
