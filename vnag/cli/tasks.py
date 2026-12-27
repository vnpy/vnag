"""交互宿主共用的后台任务命令、完成提示和非交互审批。"""


from pathlib import Path
import re
from typing import Final

from ..agent import TaskAgent, ToolApproveCallback
from ..engine import TaskReport
from ..gateway import sanitize_diagnostic
from ..object import ToolCall, ToolError
from ..policy import PermissionMode, evaluate_tool_permission, matches_workspace_policy
from .bootstrap import is_read_only_tool_call, is_workspace_edit_tool_call


# 宿主显示中文，模型工具和任务快照保留原状态名。
_STATUS_LABELS: Final[dict[str, str]] = {
    "running": "运行中",
    "cancelling": "取消中",
    "cancelled": "已取消",
    "completed": "已完成",
    "failed": "失败",
}

# 短编号用于展示，用户可继续输入更多位以消除歧义。
_SHORT_ID_CHARS: Final[int] = 8
_TASK_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{8,32}")
_TARGET_CHARS: Final[int] = 80
_PREVIEW_CHARS: Final[int] = 4096


def background_approval(
    agent: TaskAgent, *, permission_mode: PermissionMode, cwd: Path, denied_tools: frozenset[str] = frozenset(),
) -> ToolApproveCallback:
    """只继承提交时的权限档位和拒绝记录，后台不会借用前台的临时授权或弹窗。"""
    engine = agent.engine
    workspace_matched = matches_workspace_policy(agent.path_policy, cwd)

    def approve(call: ToolCall) -> bool:
        if call.name == "ask_user":
            raise ToolError("后台任务无法向用户提问")

        decision = evaluate_tool_permission(
            permission_mode,
            is_read_only=is_read_only_tool_call(engine, call),
            is_workspace_edit=is_workspace_edit_tool_call(engine, call),
            workspace_matched=workspace_matched,
            tool_name=call.name,
            denied_tools=denied_tools,
        )
        if decision == "ask":
            raise ToolError("此操作需要交互审批，请在前台执行")

        return decision == "allow"

    return approve


def task_notice_text(report: TaskReport) -> str:
    """只推送状态和查看方式，避免后台输出直接进入前台对话。"""
    short_id = report.task_id[:_SHORT_ID_CHARS]
    return f"后台任务 {short_id} {_STATUS_LABELS[report.status]}，输入 /tasks {short_id} 查看详情。"


def handle_task_command(agent: TaskAgent, text: str) -> str | None:
    """直接处理当前会话的任务命令。普通消息和未启用后台任务的宿主返回 None。"""
    manager = agent.engine.task_manager
    text = text.strip()
    if manager is None or "\n" in text or "\r" in text:
        return None

    parts = text.split(maxsplit=1)
    if not parts or parts[0] not in ("/tasks", "/cancel"):
        return None

    command = parts[0]
    reports = manager.list_tasks(agent.id)
    if command == "/tasks" and len(parts) == 1:
        return _format_task_list(reports)

    prefix = parts[1].lower() if len(parts) == 2 else ""
    if not _TASK_ID_PATTERN.fullmatch(prefix):
        return f"请输入 {command} <任务ID>，可从 /tasks 复制编号。"

    # 只在本会话的同一份快照中匹配，取消时传回完整编号，由调度器再次核对归属。
    matches = [report for report in reports if report.task_id.startswith(prefix)]
    if not matches:
        return "当前会话不存在该后台任务，或任务记录已过期。"
    if len(matches) > 1:
        return "匹配到多个后台任务，请使用完整任务 ID。"

    report = matches[0]
    if command == "/cancel":
        try:
            report = manager.cancel(agent.id, report.task_id)
        except ToolError as exc:
            return sanitize_diagnostic(str(exc))

    details = _format_summary(report, full_id=True)
    if command == "/tasks" and report.output:
        details += "\n" + sanitize_diagnostic(report.output, max_len=_PREVIEW_CHARS)

    return details


def _format_task_list(reports: list[TaskReport]) -> str:
    if not reports:
        return "当前会话暂无后台任务。"

    prefixes = {report.task_id[:_SHORT_ID_CHARS] for report in reports}
    full_id = len(prefixes) < len(reports)
    lines = [_format_summary(report, full_id=full_id) for report in reports]
    return "\n".join(["当前会话的后台任务", *lines, "用 /tasks <ID> 查看详情，/cancel <ID> 取消任务。"])


def _format_summary(report: TaskReport, *, full_id: bool) -> str:
    task_id = report.task_id if full_id else report.task_id[:_SHORT_ID_CHARS]
    target = sanitize_diagnostic(" ".join(report.target.split()), max_len=_TARGET_CHARS)
    return f"{task_id}  {_STATUS_LABELS[report.status]}  {target}".rstrip()
