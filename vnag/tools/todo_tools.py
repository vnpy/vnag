"""声明式待办列表工具：校验并渲染当前任务的完整待办进度清单。"""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..constant import ECMASCRIPT_WHITESPACE
from ..local import LocalTool
from ..object import ToolError

type TodoStatus = Literal["pending", "in_progress", "completed"]

_STATUS_MARKERS: Final[dict[str, str]] = {
    "pending": "[ ]",
    "in_progress": "[-]",
    "completed": "[x]",
}


class TodoItem(BaseModel):
    """单条待办事项。"""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="待办事项内容")
    status: TodoStatus = Field(
        default="pending",
        description="任务状态：pending、in_progress 或 completed",
    )


def _format_todos(items: list[TodoItem]) -> str:
    """将待办列表渲染为带状态统计的清单文本。"""
    if not items:
        return "待办列表已清空。"

    completed: int = sum(1 for item in items if item.status == "completed")
    in_progress: int = sum(1 for item in items if item.status == "in_progress")
    pending: int = len(items) - completed - in_progress

    lines: list[str] = [
        f"当前待办列表（共 {len(items)} 项：已完成 {completed}，进行中 {in_progress}，待处理 {pending}）："
    ]
    for index, item in enumerate(items, start=1):
        marker: str = _STATUS_MARKERS[item.status]
        lines.append(f"{index}. {marker} {item.content}")
    return "\n".join(lines)


def write_todos(todos: list[TodoItem]) -> str:
    """
    声明式覆盖更新当前任务的待办列表，并返回格式化进度清单。

    适用于包含多个阶段或易遗漏状态的复杂任务；每次传入完整的待办列表
    （支持 `pending`、`in_progress`、`completed` 三种状态，传空列表可清空当前待办）。
    简单两步以内任务无需建立待办。
    """
    normalized: list[TodoItem] = []
    seen: set[str] = set()
    for index, raw_item in enumerate(todos, start=1):
        # 去重和宿主回放使用相同的首尾空白规则，保留原有大小写。
        text: str = raw_item.content.strip(ECMASCRIPT_WHITESPACE)
        if not text:
            raise ToolError(f"第 {index} 条待办事项内容不能为空。")

        if text in seen:
            raise ToolError(f"第 {index} 条待办事项内容重复。")

        seen.add(text)
        normalized.append(TodoItem(content=text, status=raw_item.status))

    return _format_todos(normalized)


# 注册工具
write_todos_tool: LocalTool = LocalTool(write_todos)
