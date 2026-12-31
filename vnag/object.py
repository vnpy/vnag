"""框架核心数据模型定义（消息、请求/响应、流式块、工具、配置与会话）。"""


from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from .constant import AttachmentKind, DeltaEvent, FinishReason, Role


def _reject_bool_max_tokens(value: object) -> object:
    """拒绝将 bool 隐式强转为 int 作为 max_tokens。"""
    if isinstance(value, bool):
        raise ValueError("max_tokens 不能为 bool")
    return value


class Message(BaseModel):
    """标准化的消息对象。"""

    role: Role
    content: str = ""
    thinking: str = ""  # 展示用纯文本思考过程，非厂商原生加密载荷
    reasoning: list[dict[str, Any]] = Field(default_factory=list)  # 厂商原生推理/签名块（按网关、模型与代际决定能否回放）

    tool_calls: list["ToolCall"] = Field(default_factory=list)  # 助手发起的工具调用列表
    tool_results: list["ToolResult"] = Field(default_factory=list)  # 以 Role.USER 消息回填的工具结果，用于闭合上一条 tool_calls
    attachments: list["Attachment"] = Field(default_factory=list)
    usage: "Usage" = Field(default_factory=lambda: Usage())  # 单步模型调用消耗，仅助手消息填充

    source_gateway: str = ""  # 产出该助手消息的网关注册名，用于跨网关推理签名隔离
    source_model: str = ""  # 产出该助手消息的模型 ID，用于跨模型推理签名隔离
    history_epoch: int = 0  # 产出该消息时的会话代际，换模型/压缩/删轮后旧签名失效


class Usage(BaseModel):
    """标准化的大模型用量统计（非重叠四分桶：input/cache_read/cache_write/output）。"""

    input_tokens: int = 0  # 非缓存命中的常规输入 token（与下述两项缓存分桶互斥）
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """返回含缓存读写在内的总输入 token 数。"""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def add(self, incoming: Self) -> None:
        """将一帧用量按四个互不重叠的分桶累加到当前统计。"""
        self.input_tokens += incoming.input_tokens
        self.output_tokens += incoming.output_tokens
        self.cache_read_tokens += incoming.cache_read_tokens
        self.cache_write_tokens += incoming.cache_write_tokens


@dataclass(frozen=True, slots=True)
class SubagentProgress:
    """直接子会话的运行进度。用父轮、推理步和调用下标定位，不包含任务或回答。"""

    session_id: str
    turn_id: str
    step: int  # 父轮推理步，从 1 开始
    call_index: int  # 本步全部工具调用的下标，从 0 开始
    call_id: str
    name: str  # 实际执行目标
    child_id: str
    gateway: str
    model: str
    status: Literal["started", "completed", "failed", "cancelled"]
    elapsed_ms: int = 0
    usage: Usage | None = None  # 仅汇总该子会话自身收到的用量帧


type SubagentProgressCallback = Callable[[SubagentProgress], None]


class Request(BaseModel):
    """标准化的 LLM 请求对象。"""

    model: str
    messages: list[Message]
    tool_schemas: list["ToolSchema"] = Field(default_factory=list)

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, gt=0)
    reasoning_effort: str | None = None  # 推理强度档位（如 low/medium/high），None 走网关默认

    _validate_max_tokens = field_validator("max_tokens", mode="before")(_reject_bool_max_tokens)


class Response(BaseModel):
    """标准化的 LLM 同步响应对象。"""

    id: str
    content: str
    thinking: str = ""
    usage: Usage
    finish_reason: FinishReason | None = None
    message: Message | None = None


class Delta(BaseModel):
    """标准化的 LLM 流式响应块。"""

    id: str
    content: str | None = None
    thinking: str | None = None
    reasoning: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list["ToolCall"] | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None

    event: DeltaEvent | None = None  # 运行时控制事件（工具起止/交互提问/告警/报错），普通模型增量流为 None
    payload: dict[str, Any] = Field(default_factory=dict)  # 与 event 配套的结构化载荷（如 name/success/code/message）


class ToolSchema(BaseModel):
    """统一的工具 Schema 描述（纯元数据，不包含执行逻辑）。"""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    def get_schema(self) -> dict[str, Any]:
        """返回 OpenAI function calling 风格的工具 Schema 字典。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolError(RuntimeError):
    """工具业务或参数错误，统一由引擎转换为 is_error=True 的 ToolResult。"""


class ToolCall(BaseModel):
    """工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = Field(default=None, exclude=True)  # 仅在进程内保留原始坏 JSON 参数供诊断，不落盘持久化
    parse_error: str | None = None  # 工具参数解析或委派协议错误；非空时引擎跳过执行并回传协议错误


class ToolResult(BaseModel):
    """工具执行结果（通用格式）。"""

    id: str
    name: str  # 部分厂商协议（如 Gemini）回传工具结果时要求显式携带工具名
    content: str
    is_error: bool = False  # 标记业务或参数失败，由支持错误语义的协议（如 Anthropic）原生透传
    attachments: list["Attachment"] = Field(default_factory=list)

    # 仅在原会话的内存回执上有效，不接受 JSON 输入，不随存档恢复。
    _file_versions: tuple[str, str, dict[Path, str | None]] | None = PrivateAttr(default=None)

    def record_file_versions(self, session_id: str, versions: dict[Path, str | None]) -> None:
        """关联当前会话的回执正文，供出站时检查剪枝和替换。"""
        self._file_versions = (session_id, self.content, versions)

    def file_versions(self, session_id: str) -> Iterable[tuple[Path, str | None]]:
        """只向原会话提供仍然可见的文件版本。"""
        receipt = self._file_versions
        if receipt is None or receipt[0] != session_id:
            return ()
        _, content, versions = receipt
        if self.is_error or self.content != content:
            return dict.fromkeys(versions).items()
        return versions.items()


class ToolOutput(BaseModel):
    """本地工具结构化输出载体（同时携带文本说明与附件列表）。"""

    content: str = ""
    attachments: list["Attachment"] = Field(default_factory=list)


class Profile(BaseModel):
    """智能体配置数据。"""

    name: str
    prompt: str
    tools: list[str]  # 允许使用的工具名称白名单
    tool_contract: Literal[1] = 1  # 标识已按统一委派协议授权的工具清单
    use_skills: bool = False  # 是否允许用户点名和模型按权限加载技能

    temperature: float | None = None
    max_tokens: int | None = None  # 留空按模型自动计算，默认输出预算为 65,536
    max_iterations: int = 200  # 单轮 ReAct 最大推理-工具循环步数

    compaction_threshold: int = 0  # 固定触发压缩的输入 token 阈值；与 compaction_ratio 同时生效时取较小值
    compaction_turns: int = 3  # 固定阈值压缩时保留的最近完整轮数
    compaction_ratio: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)  # 按模型窗口比例触发压缩；与固定阈值同时存在时取较小值，未知窗口时回退固定阈值
    reasoning_effort: str | None = None  # 默认推理强度档位（会话级覆盖优先）

    _dynamic_prompt: tuple[str, str] | None = PrivateAttr(default=None)  # 内置动态预设标记：(基准 prompt, 追加后缀)，被覆写后清空

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """复制配置对象；显式覆写 prompt 时清除内置动态提示词标记。"""
        copied: Self = super().model_copy(update=update, deep=deep)
        if update and "prompt" in update:
            copied._dynamic_prompt = None
        return copied

    _validate_max_tokens = field_validator("max_tokens", mode="before")(_reject_bool_max_tokens)


class SessionMeta(BaseModel):
    """轻量会话元数据（用于冷启动列表展示与按需加载索引）。"""

    id: str
    profile: str
    name: str
    gateway_name: str = ""
    model: str = ""
    parent_id: str | None = None
    cwd: str = ""


class ProjectSource(BaseModel, frozen=True):
    """工作区指令来源，仅用于恢复时比对，不代表用户已授权。"""

    root: str
    path: Literal["AGENTS.md"] = "AGENTS.md"
    size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Session(BaseModel):
    """聊天交互会话历史。"""

    id: str
    profile: str
    name: str
    gateway_name: str = ""  # 绑定的网关注册名，空串表示沿用引擎默认主网关
    model: str = ""

    messages: list[Message] = Field(default_factory=list)
    summary: str = ""  # 早期历史滚动压缩生成的纯文本摘要
    offset: int = 1  # 已纳入 summary 的历史消息截断下标（始终跳过 index 0 的 system 消息）

    reasoning_effort: str | None = None
    history_epoch: int = 0  # 模型/网关切换、摘要压缩或删轮时递增，阻止跨代回放旧推理签名
    parent_id: str | None = None  # 分叉来源父会话 ID，普通根会话为 None
    project_source: ProjectSource | None = None
    cwd: str = ""  # 可选绑定的规范工作区目录路径（ACP 等多工作区宿主用于恢复校验与列表过滤）


class Attachment(BaseModel):
    """标准化的附件对象。"""

    kind: AttachmentKind
    name: str = ""
    mime: str = ""
    url: str = ""  # 远端引用 URL（与 path 互斥，工具附件禁止内联 data: URL）
    path: str = ""  # 与 url 互斥。用户附件由调用方核验路径，工具图片回放时复核 PathPolicy
    sha256: str = ""


class ModelInfo(BaseModel):
    """标准化的模型信息与能力元数据。"""

    id: str
    provider: str = ""
    name: str = ""

    context_window: int = 0  # 0 表示未知
    max_output_tokens: int = 0  # 0 表示未知
    reasoning_efforts: list[str] = Field(default_factory=list)
    default_reasoning_effort: str | None = None
