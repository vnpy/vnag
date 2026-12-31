"""TUI 跨线程只读事件载荷：由工作线程投递，供 Textual 界面线程消费。"""


from dataclasses import dataclass
from typing import Literal

from ..interaction import AskPayload
from ..object import Usage


# --- 工具卡片事件 ---


@dataclass(frozen=True, slots=True)
class ToolCardStarted:
    """工具开始执行事件，携带脱敏参数或拟议 Diff 预览及增删行统计。"""

    turn_id: int
    card_id: str
    name: str
    summary: str
    input_preview: str
    is_diff: bool = False
    diff_stats: tuple[int, int] | None = None  # (added_lines, removed_lines)


@dataclass(frozen=True, slots=True)
class ToolCardFinished:
    """工具执行结束事件，与 `ToolCardStarted` 严格按 `card_id` 成对闭合并附耗时。"""

    turn_id: int
    card_id: str
    name: str
    summary_suffix: str
    output_preview: str
    success: bool
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class ToolCardProgress:
    """在途工具卡片的子任务进度。"""

    turn_id: int
    card_id: str
    summary: str
    elapsed_seconds: float


# --- 流式正文、待办与用量事件 ---


@dataclass(frozen=True, slots=True)
class StreamTextChunk:
    """合并后的流式文本或思考增量。"""

    turn_id: int
    kind: Literal["thinking", "content"]
    text: str


@dataclass(frozen=True, slots=True)
class TodosUpdated:
    """`write_todos` 成功执行后的最新声明式待办列表快照。"""

    turn_id: int
    items: tuple[tuple[str, str], ...]  # ((content, status), ...)


@dataclass(frozen=True, slots=True)
class StepUsageReported:
    """单步推理完成后的上下文窗口占用与缓存命中快照。"""

    turn_id: int
    context_tokens: int
    cache_read_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TurnUsageDelta:
    """流式增量 Token 用量（来自 `Delta.usage`，不重复统计）。"""

    turn_id: int
    usage: Usage


@dataclass(frozen=True, slots=True)
class TurnNotice:
    """单轮过程中的结构化告警或错误提示。"""

    turn_id: int
    level: Literal["info", "warning", "error"]
    message: str
    code: str = ""


@dataclass(frozen=True, slots=True)
class SteerInjected:
    """轮中转向消息已写入历史的通知。"""

    turn_id: int
    content: str
    attachment_count: int = 0
    remaining: int = 0


# --- 交互阻塞请求（审批与提问） ---


@dataclass(frozen=True, slots=True)
class ApproveRequested:
    """工具审批请求（工作线程通过对应 `request_id` 的 Future 等待审批结果）。"""

    turn_id: int
    request_id: str
    tool_name: str
    summary: str
    input_preview: str
    is_diff: bool
    single_use: bool = False


@dataclass(frozen=True, slots=True)
class AskUserRequested:
    """`ask_user` 提问请求（工作线程通过对应 `request_id` 的 Future 等待提问结果）。"""

    turn_id: int
    request_id: str
    payload: AskPayload


# --- 后台轮次与命令收尾事件 ---


@dataclass(frozen=True, slots=True)
class TurnFinished:
    """单轮对话结束后的收尾通知，包含中止与失败状态。"""

    turn_id: int
    aborted: bool
    failed: bool
    title: str = ""


@dataclass(frozen=True, slots=True)
class CompactFinished:
    """后台手动压缩完成事件。"""

    turn_id: int
    compacted: bool
    warning: str | None
    usage: Usage


@dataclass(frozen=True, slots=True)
class TitleFinished:
    """后台手动生成标题完成事件。"""

    turn_id: int
    title: str
    error: str | None = None


type WorkerEvent = (
    ToolCardStarted
    | ToolCardFinished
    | ToolCardProgress
    | StreamTextChunk
    | TodosUpdated
    | StepUsageReported
    | TurnUsageDelta
    | TurnNotice
    | SteerInjected
    | ApproveRequested
    | AskUserRequested
    | TurnFinished
    | CompactFinished
    | TitleFinished
)
