"""处理 ACP 后台任务命令，向发起会话发送命令列表和完成卡片。"""


from collections.abc import Callable
from typing import Any

from ..agent import TaskAgent
from ..host.tasks import handle_task_command, task_notice_text
from ..engine import TaskReport


def task_command_output(agent: TaskAgent, blocks: list[dict[str, Any]]) -> str | None:
    """单个文本块可执行本地任务命令，带附件或附加内容时按普通 prompt 处理。"""
    if len(blocks) != 1 or not isinstance(blocks[0], dict) or blocks[0].get("type") != "text":
        return None

    text = blocks[0].get("text")
    return handle_task_command(agent, text) if isinstance(text, str) else None


def task_commands_update() -> dict[str, Any]:
    """用 ACP v1 的命令列表通知客户端。"""
    return {
        "sessionUpdate": "available_commands_update",
        "availableCommands": [
            {"name": "tasks", "description": "查看本会话的后台任务", "input": {"hint": "[任务 ID]"}},
            {"name": "cancel", "description": "取消本会话的指定后台任务", "input": {"hint": "任务 ID"}},
        ],
    }


def subscribe_task_notices(
    agent: TaskAgent, emit_update: Callable[[dict[str, Any]], None],
) -> Callable[[], None] | None:
    """向发起会话发送终态工具卡片，卡片独立于任何前台轮次。"""
    manager = agent.engine.task_manager
    if manager is None:
        return None

    def on_complete(report: TaskReport) -> None:
        # ACP 工具卡片没有取消状态，取消和失败由标题区分。
        emit_update({
            "sessionUpdate": "tool_call",
            "toolCallId": f"background-{report.task_id}",
            "title": task_notice_text(report),
            "kind": "other",
            "status": "completed" if report.status == "completed" else "failed",
        })

    return manager.subscribe(agent.id, on_complete)
