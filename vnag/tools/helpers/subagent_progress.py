"""将直接子会话的进度交给父流线程，和工具结果的按序结算相互独立。"""


from collections.abc import Callable
from contextvars import Context, copy_context
from dataclasses import dataclass, field, replace
import inspect
import logging
from queue import Empty, SimpleQueue
from time import monotonic
from typing import Literal
from uuid import uuid4

from ...object import SubagentProgress, SubagentProgressCallback, ToolCall, Usage


# 单调时钟的起点只在进程内传递，供父轮取消时计算实际耗时。
type _TimedProgress = tuple[SubagentProgress, float]


@dataclass(slots=True)
class SubagentRun:
    """一次委派私有的计时与用量，只有实际创建子会话才发出开始事件。"""

    session_id: str
    turn_id: str
    step: int
    index: int
    call_id: str
    name: str
    emit: Callable[[_TimedProgress], None]

    # 创建子会话前没有开始事件，准入失败时也不补发终态。
    event: SubagentProgress | None = None
    started: float = 0
    usage: Usage | None = None

    def start(self, child_id: str, gateway: str, model: str) -> None:
        """记录引擎选定的实际路由。"""
        self.started = monotonic()
        self.event = SubagentProgress(
            self.session_id, self.turn_id, self.step, self.index, self.call_id, self.name,
            child_id, gateway, model, "started",
        )
        self.emit((self.event, self.started))

    def add_usage(self, usage: Usage) -> None:
        """第一帧有用量时才创建独立的累计对象，区分零用量和未提供用量。"""
        if self.usage is None:
            self.usage = Usage()

        self.usage.add(usage)

    def finish(self, *, failed: bool, cancelled: bool) -> None:
        """子会话关闭后报告最终状态，取消优先于工具错误。"""
        if self.event is None:
            return

        elapsed_ms = int((monotonic() - self.started) * 1000)
        status: Literal["completed", "failed", "cancelled"] = "completed"
        if cancelled:
            status = "cancelled"
        elif failed:
            status = "failed"

        event = replace(self.event, elapsed_ms=elapsed_ms, usage=self.usage, status=status)
        self.emit((event, self.started))


@dataclass(slots=True)
class SubagentReporter:
    """每轮独立收集进度。并发工具只入队，父流消费线程负责调用观察者。"""

    session_id: str
    callback: SubagentProgressCallback | None
    turn_id: str = field(init=False, default="")

    _context: Context | None = field(init=False, default=None)
    _queue: SimpleQueue[_TimedProgress] | None = field(init=False, default=None)
    # 每组结束前清空，按本步的调用下标配对，允许模型返回空或重复的调用 ID。
    _active: dict[int, _TimedProgress] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """在进入工具作用域前捕获宿主上下文，隔离回调中独立发起的调用。"""
        if self.callback is not None:
            self._context = copy_context()
            self.turn_id = uuid4().hex
            self._queue = SimpleQueue()

    def run(self, step: int, index: int, call: ToolCall, *, concurrent: bool) -> SubagentRun:
        """串行调用可直接交付，并发调用通过当前轮队列交付。"""
        emit = self._queue.put if concurrent and self._queue is not None else self._deliver
        return SubagentRun(self.session_id, self.turn_id, step, index, call.id, call.name, emit)

    def drain(self) -> None:
        """取走当前已入队的所有事件，不等待剩余任务。"""
        if self._queue is None:
            return

        while True:
            try:
                event = self._queue.get_nowait()
            except Empty:
                return

            self._deliver(event)

    def close_group(self) -> None:
        """消费已返回事件，给尚在阻塞中的子任务补齐一次取消通知。"""
        self.drain()

        # 交付终态会从 _active 删除对应的开始事件。
        for event, started in list(self._active.values()):
            cancelled = replace(event, status="cancelled", elapsed_ms=int((monotonic() - started) * 1000))
            self._deliver((cancelled, started))

    def _deliver(self, item: _TimedProgress) -> None:
        if self.callback is None or self._context is None:
            return

        event, _ = item
        if event.status == "started":
            self._active[event.call_index] = item
        else:
            self._active.pop(event.call_index, None)

        # 观察者出错不能令已执行的角色任务重试，日志也不包含回调传入的敏感信息。
        try:
            result: object = self._context.run(self.callback, event)
            if inspect.iscoroutine(result):
                result.close()
                raise TypeError("子会话进度回调不能返回协程")
        except Exception as exc:
            self.callback = None
            self._active.clear()
            logging.getLogger(__name__).warning("本轮子会话进度回调已停用 (%s)", type(exc).__name__)
