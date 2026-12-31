"""绑定当前 TUI 会话的工具钩子与后台任务完成通知。"""


from collections.abc import Callable
from functools import partial
from pathlib import Path

from textual.message import Message

from ..agent import TaskAgent, ToolApproveCallback
from ..host.tasks import task_notice_text
from ..engine import TaskReport
from ..interaction import AskHandler
from ..object import SubagentProgressCallback
from ..policy import PathPolicy
from ..tracer import LogTracer
from .events import WorkerEvent
from .worker import InteractionGate, TuiTurnTracer


class BackgroundTaskFinished(Message):
    """将后台任务的终态提示送入 Textual 消息队列。"""

    def __init__(self, hooks: "SessionHooks", report: TaskReport) -> None:
        """记录投递时的会话绑定，供 UI 丢弃旧订阅的迟到消息。"""
        super().__init__()
        self.hooks: SessionHooks = hooks
        self.text: str = task_notice_text(report)


class SessionHooks:
    """接管一个会话实例的 TUI 钩子，离开会话时还原宿主原有配置。"""

    def __init__(
        self, agent: TaskAgent, gate: InteractionGate, *, cwd: Path, post_event: Callable[[WorkerEvent], None],
    ) -> None:
        """装配前台追踪、审批和提问回调。"""
        self._agent: TaskAgent = agent
        self._unsubscribe: Callable[[], None] | None = None

        # 切换会话和分叉时都要恢复外部宿主的回调，不能留下旧界面的交互闸门。
        self._tracer: LogTracer = agent.tracer
        self._approve: ToolApproveCallback | None = agent.approve
        self._approve_file_escalation = agent.approve_file_escalation
        self._ask_handler: AskHandler | None = agent.ask_handler
        self._progress: SubagentProgressCallback | None = agent.on_subagent_progress
        self._background_approval: Callable[[], ToolApproveCallback] | None = agent.background_approval

        self.tracer: TuiTurnTracer = TuiTurnTracer(
            session_id=agent.id, profile_name=agent.profile.name, cwd=cwd,
            log_dir=agent.engine.log_dir, post_event=post_event,
        )
        agent.tracer = self.tracer
        agent.approve = gate.create_approve_callback(agent)
        agent.approve_file_escalation = gate.create_approve_callback(agent, escalation=True)
        agent.ask_handler = gate.ask_user
        agent.on_subagent_progress = self.tracer.on_subagent_progress
        agent.background_approval = partial(gate.snapshot_background_approval, agent)

    def subscribe(self, post_message: Callable[[Message], bool]) -> None:
        """在界面就绪后监听当前会话。工作线程只投递消息。"""
        if (manager := self._agent.engine.task_manager) is None:
            return

        def completed(report: TaskReport) -> None:
            post_message(BackgroundTaskFinished(self, report))

        self._unsubscribe = manager.subscribe(self._agent.id, completed)

    def unsubscribe(self) -> None:
        """撤销任务通知订阅，允许外部引擎继续执行。"""
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    def task_options(self, command: str) -> list[tuple[str, str]]:
        """只补全当前会话可查看或仍在运行的任务编号。"""
        if (manager := self._agent.engine.task_manager) is None:
            return []

        return [
            (report.task_id, report.status) for report in manager.list_tasks(self._agent.id)
            if command != "/cancel" or report.status in {"running", "cancelling"}
        ]

    def fork(self, *, name: str | None, path_policy: PathPolicy) -> TaskAgent:
        """分支继承宿主钩子，当前 TUI 的临时回调在切换后重新安装。"""
        child = self._agent.fork(name=name, save=True, path_policy=path_policy)
        self._restore_callbacks(child)
        return child

    def restore(self) -> None:
        """还原原有前台钩子，并解除当前会话的后台订阅。"""
        self.unsubscribe()
        self._agent.tracer = self._tracer
        self._restore_callbacks(self._agent)

    def _restore_callbacks(self, agent: TaskAgent) -> None:
        """仅恢复可继承的回调，分支保留自己的追踪器。"""
        agent.approve = self._approve
        agent.approve_file_escalation = self._approve_file_escalation
        agent.ask_handler = self._ask_handler
        agent.on_subagent_progress = self._progress
        agent.background_approval = self._background_approval
