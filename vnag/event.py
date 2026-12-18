"""
纯可序列化 AgentEvent 事件契约。

所有事件对象均为纯数据模型，严禁挂载不可序列化的回调属性；
审批与提问交互统一通过会话层的幂等 respond 接口结算。
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from .constant import StopReason
from .object import Usage

FileChangeSource = Literal["native", "git_probe"]


class FileDiff(BaseModel):
    """
    单个文件变更差异记录（old_text 为 None 表示新建，new_text 为 None 表示删除）。
    """

    path: str
    old_text: str | None = None
    new_text: str | None = None


class PermissionOption(BaseModel):
    """
    权限审批可选项（如 allow_once、allow_session、deny）。
    """

    id: str
    label: str


class QuestionOption(BaseModel):
    """
    交互式提问的单个候选项。
    """

    label: str
    description: str = ""


class QuestionItem(BaseModel):
    """
    交互式提问中的单个问题条目。
    """

    id: str
    question: str
    header: str = ""
    options: list[QuestionOption] = Field(default_factory=list)
    multi_select: bool = False


class EventBase(BaseModel):
    """
    全部 AgentEvent 的公共基类，携带会话、轮次、尝试次序与子代理嵌套标识。
    """

    session_id: str
    turn_id: str = ""
    attempt_id: str = ""
    parent_tool_id: str | None = None


class TextDelta(EventBase):
    """
    助手文本增量事件。
    """

    kind: Literal["text"] = "text"
    text: str


class ThinkingDelta(EventBase):
    """
    助手思考过程增量事件。
    """

    kind: Literal["thinking"] = "thinking"
    text: str


class ToolStarted(EventBase):
    """
    工具调用开始事件。
    """

    kind: Literal["tool_start"] = "tool_start"
    call_id: str
    name: str
    title: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolUpdated(EventBase):
    """
    工具执行过程中的增量输出或文件差异事件。
    """

    kind: Literal["tool_update"] = "tool_update"
    call_id: str
    output: str = ""
    diffs: list[FileDiff] = Field(default_factory=list)


class ToolFinished(EventBase):
    """
    工具调用完成事件。
    """

    kind: Literal["tool_end"] = "tool_end"
    call_id: str
    name: str
    output: str = ""
    is_error: bool = False
    diffs: list[FileDiff] = Field(default_factory=list)


class FileChanged(EventBase):
    """
    文件变更摘要事件。
    """

    kind: Literal["file_changed"] = "file_changed"
    diffs: list[FileDiff]
    source: FileChangeSource = "native"


class PlanUpdated(EventBase):
    """
    任务计划列表更新事件。
    """

    kind: Literal["plan"] = "plan"
    entries: list[dict[str, str]] = Field(default_factory=list)


class ApprovalRequested(EventBase):
    """
    权限审批请求事件（由会话层的 respond_approval 按 request_id 幂等结算）。
    """

    kind: Literal["approval"] = "approval"
    request_id: str
    tool_name: str
    reason: str = ""
    options: list[PermissionOption] = Field(default_factory=list)
    diffs: list[FileDiff] = Field(default_factory=list)


class QuestionAsked(EventBase):
    """
    交互式提问事件（由会话层的 respond_question 按 request_id 幂等结算）。
    """

    kind: Literal["question"] = "question"
    request_id: str
    questions: list[QuestionItem]


class UsageReported(EventBase):
    """
    模型 Token 用量上报事件。
    """

    kind: Literal["usage"] = "usage"
    usage: Usage


class TurnEnded(EventBase):
    """
    单轮会话结束事件（diagnostic 须为不含凭据的安全摘要）。
    """

    kind: Literal["turn_end"] = "turn_end"
    stop_reason: StopReason
    diagnostic: str | None = None


AgentEvent = Annotated[
    TextDelta
    | ThinkingDelta
    | ToolStarted
    | ToolUpdated
    | ToolFinished
    | FileChanged
    | PlanUpdated
    | ApprovalRequested
    | QuestionAsked
    | UsageReported
    | TurnEnded,
    Field(discriminator="kind"),
]
