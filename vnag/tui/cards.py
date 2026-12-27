"""工具卡片的跨线程事件载荷。"""

from dataclasses import dataclass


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
