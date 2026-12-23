from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from .constant import Role, FinishReason, DeltaEvent, AttachmentKind


def _reject_bool_max_tokens(value: Any) -> Any:
    """拒绝将 bool 隐式强转为 int 作为 max_tokens。"""
    if isinstance(value, bool):
        raise ValueError("max_tokens 不能为 bool")
    return value


class Message(BaseModel):
    """标准化的消息对象"""

    role: Role
    content: str = ""
    thinking: str = ""
    reasoning: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list["ToolCall"] = Field(default_factory=list)
    tool_results: list["ToolResult"] = Field(default_factory=list)
    attachments: list["Attachment"] = Field(default_factory=list)
    usage: "Usage" = Field(default_factory=lambda: Usage())
    source_gateway: str = ""
    source_model: str = ""
    history_epoch: int = 0


class Usage(BaseModel):
    """标准化的大模型用量统计（非重叠四分桶：input/cache_read/cache_write/output）。"""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """返回含缓存读写在内的总输入 token 数。"""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


class Request(BaseModel):
    """标准化的LLM请求对象"""

    model: str
    messages: list[Message]
    tool_schemas: list["ToolSchema"] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: str | None = None

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _validate_max_tokens(cls, value: Any) -> Any:
        """禁止 bool 隐式强转为 1/0 绕过正整数约束。"""
        return _reject_bool_max_tokens(value)


class Response(BaseModel):
    """标准化的LLM阻塞式响应对象"""
    id: str
    content: str
    thinking: str = ""
    usage: Usage
    finish_reason: FinishReason | None = None
    message: Message | None = None


class Delta(BaseModel):
    """标准化的LLM流式响应块"""

    id: str
    content: str | None = None
    thinking: str | None = None
    reasoning: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list["ToolCall"] | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
    event: DeltaEvent | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ToolSchema(BaseModel):
    """统一的工具类（纯描述，不包含执行逻辑）"""
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    def get_schema(self) -> dict[str, Any]:
        """返回工具的 Schema 定义"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }


class ToolError(RuntimeError):
    """工具业务或参数错误，统一由引擎转换为 is_error=True 的 ToolResult。"""


class ToolCall(BaseModel):
    """工具调用请求"""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = Field(default=None, exclude=True)
    parse_error: str | None = None


class ToolResult(BaseModel):
    """工具执行结果（通用格式）。"""

    id: str  # 工具调用ID，用于关联原始的工具调用
    name: str  # 工具名称，某些API（如Gemini）需要
    content: str  # 工具执行结果内容
    is_error: bool = False  # 标识是否为错误结果（Anthropic支持）
    attachments: list["Attachment"] = Field(default_factory=list)


class ToolOutput(BaseModel):
    """本地工具结构化输出载体（同时携带文本说明与附件列表）。"""

    content: str = ""
    attachments: list["Attachment"] = Field(default_factory=list)


class Profile(BaseModel):
    """智能体配置数据"""

    name: str
    prompt: str
    tools: list[str]
    use_skills: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    max_iterations: int = 200
    compaction_threshold: int = 0
    compaction_turns: int = 3
    compaction_ratio: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    reasoning_effort: str | None = None
    _dynamic_prompt: tuple[str, str] | None = PrivateAttr(default=None)

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """复制配置对象；显式覆写 prompt 时清除内置动态提示词标记。"""
        copied: Self = super().model_copy(update=update, deep=deep)
        if update and "prompt" in update:
            copied._dynamic_prompt = None
        return copied

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _validate_max_tokens(cls, value: Any) -> Any:
        """禁止 bool 隐式强转为 1/0 绕过输出预算校验。"""
        return _reject_bool_max_tokens(value)


class SessionMeta(BaseModel):
    """轻量会话元数据（用于冷启动列表展示与按需加载索引）。"""

    id: str
    profile: str
    name: str
    gateway_name: str = ""
    model: str = ""
    parent_id: str | None = None


class Session(BaseModel):
    """聊天交互会话历史"""

    id: str
    profile: str
    name: str
    gateway_name: str = ""
    model: str = ""
    messages: list[Message] = Field(default_factory=list)
    summary: str = ""
    offset: int = 1
    reasoning_effort: str | None = None
    history_epoch: int = 0
    parent_id: str | None = None


class Attachment(BaseModel):
    """标准化的附件对象"""

    kind: AttachmentKind
    name: str = ""
    mime: str = ""
    url: str = ""
    path: str = ""
    sha256: str = ""


class ModelInfo(BaseModel):
    """标准化的模型信息与能力元数据。"""

    id: str
    provider: str = ""
    name: str = ""
    context_window: int = 0
    max_output_tokens: int = 0
    reasoning_efforts: list[str] = Field(default_factory=list)
    default_reasoning_effort: str | None = None
