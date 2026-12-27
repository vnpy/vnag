"""TaskManager 管理进程内后台任务，TaskReport 提供不可变的状态快照。"""


from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from dataclasses import dataclass, field, replace
import inspect
import json
import logging
from pathlib import Path
from threading import Condition, Event
from time import monotonic
from typing import Final, Literal
from uuid import uuid4

from ...gateway import sanitize_diagnostic
from ...interaction import get_cancel_check
from ...local import is_async_callable
from ...object import ToolError


# 调度器只保留有限的终态记录，在途任务不参与淘汰。
_MAX_WORKERS: Final[int] = 8
_COMPLETED_CAPACITY: Final[int] = 128
_WAIT_POLL_SECONDS: Final[float] = 0.05  # 有外部中止信号时检查的间隔

type _TaskStatus = Literal["running", "cancelling", "cancelled", "completed", "failed"]
_ACTIVE_STATUSES: Final[tuple[_TaskStatus, ...]] = ("running", "cancelling")


@dataclass(frozen=True, slots=True)
class TaskReport:
    """可跨线程传递的任务状态快照。"""

    session_id: str
    task_id: str
    status: _TaskStatus
    output: str = ""
    target: str = ""  # 供宿主显示角色或网关和模型，不写入工具回执

    def as_json(self) -> str:
        """只向工具调用方返回任务编号、状态和可用的文本结果。"""
        payload = {"task_id": self.task_id, "status": self.status}
        if self.status in ("completed", "failed"):
            payload["output"] = self.output

        return json.dumps(payload, ensure_ascii=False)


@dataclass(slots=True, eq=False)
class TaskOwner:
    """绑定一次会话实例的后台权限。磁盘重载沿用会话编号，但不会复用旧实例的权限。"""

    session_id: str
    closed: bool = False


@dataclass(slots=True)
class _Job:
    """调度器持锁更新的任务记录。任务函数只接收独立取消信号。"""

    report: TaskReport
    owner: TaskOwner
    workspace: Path
    writable: bool
    cancelled: Event = field(default_factory=Event)
    discarded: bool = False  # 会话已卸载，隐藏记录，等实际退出再释放名额
    reported: bool = False  # 汇报轮已领取结果，仍允许宿主查询

    def belongs_to(self, owner: str | TaskOwner) -> bool:
        """宿主按会话编号查询，模型工具还必须匹配发起任务的具体会话实例。"""
        return self.report.session_id == owner if isinstance(owner, str) else self.owner is owner

    def request_cancel(self) -> None:
        """只发出取消请求，由工作线程在工具清理后发布终态。"""
        self.cancelled.set()
        self.report = replace(self.report, status="cancelling")


# 每次订阅持有独立标识，同一回调可以分别退订。
type _SessionListeners = dict[object, Callable[[TaskReport], None]]


class TaskManager:
    """
    在有界线程池中执行后台任务，按发起会话隔离查询和取消。

    宿主可通过 on_complete 接收未卸载任务的终态，也可按会话订阅。回调在工作线程执行。
    """

    def __init__(
        self, *, max_workers: int = _MAX_WORKERS, on_complete: Callable[[TaskReport], None] | None = None,
    ) -> None:
        """创建调度器并校验并发上限与同步回调。"""
        if type(max_workers) is not int or not 1 <= max_workers <= _MAX_WORKERS:
            raise ValueError(f"max_workers 必须为 1 到 {_MAX_WORKERS} 之间的整数")

        if on_complete is not None and (not callable(on_complete) or is_async_callable(on_complete)):
            raise TypeError("on_complete 必须是同步回调")

        self._capacity: int = max_workers
        self._on_complete: Callable[[TaskReport], None] | None = on_complete
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vnag-task")

        # 受理、撤销会话、结算和订阅共用一把锁。任务函数和宿主回调均在锁外执行。
        self._changed: Condition = Condition()
        self._listeners: dict[str, _SessionListeners] = {}
        self._active: dict[str, _Job] = {}
        self._completed: dict[str, _Job] = {}
        self._notifying: dict[str, _Job] = {}  # 通知可能比缓存记录存活更久，数量至多等于工作线程数
        self._closed: bool = False

    def submit(
        self, session_id: str | TaskOwner, run: Callable[[Event], str], *, workspace: Path, writable: bool,
        target: str = "",
    ) -> TaskReport:
        """预留活动名额并立即返回受理快照。相同工作区的后台写任务互斥。"""
        if not callable(run) or is_async_callable(run):
            raise TypeError("后台任务必须是同步函数")

        try:
            workspace = workspace.resolve()
        except (OSError, RuntimeError) as exc:
            raise ToolError("无法解析后台任务工作区") from exc

        owner = TaskOwner(session_id) if isinstance(session_id, str) else session_id
        # 宿主按会话编号直接提交时不依赖工具上下文。模型请求只在受理前观察父轮取消。
        parent_cancelled = get_cancel_check() if isinstance(session_id, TaskOwner) else None
        with self._changed:
            # 会话可能在审批期间被卸载，检查与预留名额必须在同一临界区。
            if owner.closed:
                raise ToolError("后台任务所属会话已关闭")
            if self._closed:
                raise ToolError("后台任务调度器已关闭")
            if parent_cancelled is not None and parent_cancelled():
                raise ToolError("后台任务已随父会话中止")

            if len(self._active) >= self._capacity:
                raise ToolError("后台任务名额已满")
            if writable and any(job.writable and job.workspace == workspace for job in self._active.values()):
                raise ToolError("当前工作区已有后台写任务")

            report = TaskReport(owner.session_id, uuid4().hex, "running", target=target)
            job = _Job(report, owner, workspace, writable)
            self._active[report.task_id] = job

            # 使用空上下文，避免后台线程继承当前轮的交互回调和取消信号。
            try:
                self._pool.submit(Context().run, self._execute, job, run)
            except Exception as exc:
                del self._active[report.task_id]
                raise ToolError("后台任务提交失败") from exc

            return report

    def list_tasks(self, session_id: str | TaskOwner) -> list[TaskReport]:
        """返回本会话的状态快照。在途任务优先，各组中较新的排在前面。"""
        with self._changed:
            return [
                job.report
                for jobs in (self._active, self._completed)
                for job in reversed(jobs.values())
                if not job.discarded and job.belongs_to(session_id)
            ]

    def subscribe(self, session_id: str, callback: Callable[[TaskReport], None]) -> Callable[[], None]:
        """订阅单个会话的完成通知，返回幂等退订函数。已在途的回调仍可能抵达。"""
        if not callable(callback) or is_async_callable(callback):
            raise TypeError("后台任务订阅者必须是同步回调")

        subscription = object()
        with self._changed:
            if self._closed:
                raise ToolError("后台任务调度器已关闭")

            self._listeners.setdefault(session_id, {})[subscription] = callback

        def unsubscribe() -> None:
            with self._changed:
                listeners = self._listeners.get(session_id)
                if listeners is None:
                    return

                listeners.pop(subscription, None)
                if not listeners:
                    del self._listeners[session_id]

        return unsubscribe

    def status(self, session_id: str | TaskOwner, task_id: str) -> TaskReport:
        """查询所属任务的当前状态。"""
        with self._changed:
            return self._get_job(session_id, task_id).report

    def cancel(self, session_id: str | TaskOwner, task_id: str) -> TaskReport:
        """请求协作式取消。执行退出后释放活动名额和写入名额。"""
        with self._changed:
            job = self._get_job(session_id, task_id)
            if job.report.status == "running":
                job.request_cancel()

            return job.report

    def wait(
        self,
        session_id: str | TaskOwner,
        task_id: str,
        *,
        timeout: float = 30,
        aborted_check: Callable[[], bool] | None = None,
    ) -> TaskReport:
        """有界等待任务终态。超时返回当前状态，等待中止时抛出工具错误。"""
        if isinstance(timeout, bool) or not isinstance(timeout, int | float) or not 0 <= timeout <= 60:
            raise ToolError("等待时间必须为 0 到 60 秒之间的有限数值")

        # 保留本次等待的记录，即使等待期间终态缓存发生淘汰也能取回结果。
        with self._changed:
            job = self._get_job(session_id, task_id)

        deadline = monotonic() + timeout
        while True:
            if aborted_check is not None and aborted_check():
                raise ToolError("等待后台任务已中止")

            with self._changed:
                if job.discarded:
                    raise ToolError("后台任务不存在")

                remaining = deadline - monotonic()
                if job.report.status not in _ACTIVE_STATUSES or remaining <= 0:
                    return job.report

                interval = min(remaining, _WAIT_POLL_SECONDS) if aborted_check is not None else remaining
                self._changed.wait(interval)

    def claim_report(self, session_id: str | TaskOwner, task_id: str) -> TaskReport:
        """原子领取终态通知。状态和结果仍可查询。"""
        with self._changed:
            job = self._get_job(session_id, task_id)
            if job.report.status in _ACTIVE_STATUSES:
                raise ToolError("后台任务尚未结束")
            if job.reported:
                raise ToolError("后台任务已汇报")

            job.reported = True
            return job.report

    def release_report(self, session_id: str | TaskOwner, task_id: str) -> None:
        """宿主在开始通知轮前失败时退回已领取的通知。"""
        with self._changed:
            job = self._completed.get(task_id)
            if job is not None and job.belongs_to(session_id):
                job.reported = False

    def discard_session(self, session_id: str | TaskOwner) -> None:
        """清理会话任务和结果。运行中的任务退出前仍保留执行名额。"""
        with self._changed:
            if isinstance(session_id, TaskOwner):
                session_id.closed = True

            for job in self._active.values():
                if job.belongs_to(session_id):
                    job.discarded = True
                    job.request_cancel()

            for task_id, job in list(self._completed.items()):
                if job.belongs_to(session_id):
                    job.discarded = True
                    del self._completed[task_id]

            for job in self._notifying.values():
                if job.belongs_to(session_id):
                    job.discarded = True

            self._changed.notify_all()

    def request_close(self) -> None:
        """停止受理、解除订阅并请求协作取消。宿主可在退出前台时先发起，再用 close 等待。"""
        with self._changed:
            self._closed = True
            self._listeners.clear()
            for job in self._active.values():
                job.request_cancel()

    def close(self) -> None:
        """停止受理并请求协作取消，等待后台线程退出。由宿主线程调用。"""
        self.request_close()
        self._pool.shutdown(wait=True)

    def _get_job(self, session_id: str | TaskOwner, task_id: str) -> _Job:
        job = self._active.get(task_id) or self._completed.get(task_id)
        if job is None or not job.belongs_to(session_id) or job.discarded:
            raise ToolError("后台任务不存在")

        return job

    def _execute(self, job: _Job, run: Callable[[Event], str]) -> None:
        # 线程启动失败时线程池可能已入队，先确认提交没有回滚。
        with self._changed:
            if job.report.task_id not in self._active:
                return

        status: _TaskStatus = "completed"
        output = ""
        try:
            if not job.cancelled.is_set():
                output = run(job.cancelled)
                if inspect.iscoroutine(output):
                    output.close()
                if not isinstance(output, str):
                    raise TypeError("后台任务必须返回字符串")
        except BaseException as exc:
            # 线程内部的失败必须归还名额，包括被 Future 捕获的进程退出异常。
            status = "failed"
            output = self._format_failure(exc)

        # 取消和结算按获取锁的先后决定胜负。先收到取消时丢弃迟到的结果。
        with self._changed:
            if job.cancelled.is_set():
                status, output = "cancelled", ""

            report = replace(job.report, status=status, output=output)
            job.report = report
            del self._active[report.task_id]

            if not job.discarded:
                self._completed[report.task_id] = job
                if len(self._completed) > _COMPLETED_CAPACITY:
                    del self._completed[next(iter(self._completed))]

            listeners = tuple(self._listeners.get(report.session_id, {}).values())
            if self._on_complete is not None:
                listeners = (self._on_complete, *listeners)
            if listeners:
                self._notifying[report.task_id] = job

            self._changed.notify_all()

        if listeners:
            self._deliver_notifications(job, listeners)

    def _deliver_notifications(self, job: _Job, listeners: tuple[Callable[[TaskReport], None], ...]) -> None:
        """按结算时的订阅快照投递。回调可重入调度器，下一次投递前复核会话。"""
        try:
            for callback in listeners:
                with self._changed:
                    if job.discarded:
                        return

                self._notify_complete(callback, job.report)
        finally:
            with self._changed:
                del self._notifying[job.report.task_id]

    @staticmethod
    def _format_failure(exc: BaseException) -> str:
        error_type = type(exc).__name__
        try:
            return sanitize_diagnostic(f"{error_type}: {exc}")
        except BaseException:
            # 自定义异常的 __str__ 也可能失败，仍须完成结算。
            return sanitize_diagnostic(error_type)

    @staticmethod
    def _notify_complete(callback: Callable[[TaskReport], object], report: TaskReport) -> None:
        try:
            result: object = callback(report)
            if inspect.iscoroutine(result):
                result.close()
            if inspect.isawaitable(result) or inspect.isasyncgen(result):
                raise TypeError("on_complete 仅支持同步回调")
        except Exception as exc:
            logging.getLogger(__name__).warning("后台任务完成回调异常 (%s)", type(exc).__name__)
