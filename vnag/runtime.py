"""异步运行时、独立 Turn 事件流与同步桥接迭代器。"""

import asyncio
import concurrent.futures
import queue
import threading
import weakref
from collections.abc import Callable, Coroutine
from typing import Any, Self

from .event import AgentEvent

type EventEmitter = Callable[[AgentEvent], None]

_PUMP_YIELD_BATCH: int = 64

# 按事件循环追踪活动 Turn 与同步桥泵任务，完成时显式摘除避免循环引用泄漏
_LOOP_STREAMS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[asyncio.Task[None], "EventStream"]
] = weakref.WeakKeyDictionary()
_LOOP_PUMPS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[asyncio.Task[None], "SyncEventStream"]
] = weakref.WeakKeyDictionary()


def _get_loop_streams(
    loop: asyncio.AbstractEventLoop,
) -> dict[asyncio.Task[None], "EventStream"]:
    table = _LOOP_STREAMS.get(loop)
    if table is None:
        table = {}
        _LOOP_STREAMS[loop] = table
    return table


def _get_loop_pumps(
    loop: asyncio.AbstractEventLoop,
) -> dict[asyncio.Task[None], "SyncEventStream"]:
    table = _LOOP_PUMPS.get(loop)
    if table is None:
        table = {}
        _LOOP_PUMPS[loop] = table
    return table


def _attach_secondary_error(primary: BaseException, secondary: BaseException) -> None:
    if secondary is primary:
        return
    primary.add_note(f"清理阶段附加异常: {type(secondary).__name__}: {secondary}")


class PendingRequests:
    """审批与交互提问的一次性待决表（原子 pop 结算，按身份清理防复用误删）。"""

    def __init__(self) -> None:
        """初始化审批与交互提问两张独立待决表。"""
        self._approvals: dict[str, asyncio.Future[str]] = {}
        self._questions: dict[str, asyncio.Future[dict[str, Any]]] = {}

    @property
    def pending_count(self) -> int:
        """返回当前仍在挂起等待结算的请求总数。"""
        return len(self._approvals) + len(self._questions)

    async def wait_approval(self, request_id: str) -> str:
        """挂起等待指定审批请求的决策结果，取消时自动清理无悬挂状态。"""
        return await self._wait(self._approvals, request_id)

    async def wait_question(self, request_id: str) -> dict[str, Any]:
        """挂起等待指定交互提问的回答载荷，取消时自动清理无悬挂状态。"""
        return await self._wait(self._questions, request_id)

    def respond_approval(self, request_id: str, option_id: str) -> bool:
        """幂等结算审批请求；不存在、已结算、已取消或类型错配时返回 False。"""
        return self._respond(self._approvals, request_id, option_id)

    def respond_question(self, request_id: str, answers: dict[str, Any]) -> bool:
        """幂等结算交互提问；不存在、已结算、已取消或类型错配时返回 False。"""
        return self._respond(self._questions, request_id, dict(answers))

    def cancel_all(self) -> int:
        """取消并清空全部挂起中的审批与提问，返回本次实际取消的数量。"""
        futures: list[asyncio.Future[Any]] = [
            *self._approvals.values(),
            *self._questions.values(),
        ]
        self._approvals.clear()
        self._questions.clear()
        return sum(1 for fut in futures if not fut.done() and fut.cancel())

    async def _wait[V](
        self,
        table: dict[str, asyncio.Future[V]],
        request_id: str,
    ) -> V:
        if not request_id:
            raise ValueError("request_id 不能为空")
        if request_id in self._approvals or request_id in self._questions:
            raise ValueError(f"重复的待决 request_id: {request_id}")

        # 登记 Future 并等待结算；finally 按 Future 对象身份清理，避免误删已复用同 ID 的新项
        future: asyncio.Future[V] = asyncio.get_running_loop().create_future()
        table[request_id] = future
        try:
            return await future
        finally:
            if table.get(request_id) is future:
                table.pop(request_id, None)
            if not future.done():
                future.cancel()

    @staticmethod
    def _respond[V](
        table: dict[str, asyncio.Future[V]],
        request_id: str,
        value: V,
    ) -> bool:
        future: asyncio.Future[V] | None = table.pop(request_id, None)
        if future is None or future.done():
            return False
        future.set_result(value)
        return True


type TurnRunner = Callable[[EventEmitter, PendingRequests], Coroutine[Any, Any, None]]


class EventStream:
    """独立 Turn 异步事件流，支持非阻塞事件推送与单次取消结算。"""

    def __init__(
        self,
        runner: TurnRunner,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """初始化非阻塞事件队列与待决表，并在目标循环上拉起独立 Turn 任务。"""
        self._loop: asyncio.AbstractEventLoop = loop or asyncio.get_running_loop()
        self._queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        self._pending: PendingRequests = PendingRequests()

        self._cancel_requested: bool = False
        self._closed_producer: bool = False
        self._exhausted: bool = False
        self._terminal_error: BaseException | None = None

        # 注册任务完成回调作为唯一结束哨兵发布口，同时覆盖首次调度前即被取消的场景
        self._task: asyncio.Task[None] = self._loop.create_task(self._run_turn(runner))
        _get_loop_streams(self._loop)[self._task] = self
        self._task.add_done_callback(self._on_task_done)

    @property
    def done(self) -> bool:
        """返回底层 Turn 任务是否已完全结束（含异步清理阶段）。"""
        return self._task.done()

    @property
    def pending_count(self) -> int:
        """返回当前 Turn 挂起中的审批与提问数量。"""
        return self._pending.pending_count

    def emit(self, event: AgentEvent) -> None:
        """同步非阻塞推入事件；Turn 结束后的迟到事件安全丢弃。"""
        if not self._closed_producer:
            self._queue.put_nowait(event)

    def respond_approval(self, request_id: str, option_id: str) -> bool:
        """在事件循环线程上幂等结算指定审批请求。"""
        return self._pending.respond_approval(request_id, option_id)

    def respond_question(self, request_id: str, answers: dict[str, Any]) -> bool:
        """在事件循环线程上幂等结算指定提问请求。"""
        return self._pending.respond_question(request_id, answers)

    def cancel(self) -> None:
        """通过独立控制通道幂等请求取消当前 Turn（支持跨线程调用）。"""
        try:
            on_loop: bool = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False

        if on_loop:
            self._cancel_on_loop()
        elif not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._cancel_on_loop)
            except RuntimeError:
                pass

    async def aclose(self) -> None:
        """幂等请求取消上游 Turn，等待清理与结算完成后上报未消费异常。"""
        self._cancel_on_loop()
        await self._await_task_done()
        self._exhausted = True
        self._raise_undelivered_error()

    def __aiter__(self) -> Self:
        """返回异步事件迭代器自身。"""
        return self

    async def __anext__(self) -> AgentEvent:
        """消费下一条 AgentEvent；遇到 None 哨兵后等待任务收尾并按需抛出终态异常。"""
        if self._exhausted:
            raise StopAsyncIteration

        item: AgentEvent | None = await self._queue.get()
        if item is None:
            self._exhausted = True
            await self._await_task_done()
            self._raise_undelivered_error()
            raise StopAsyncIteration

        return item

    async def __aenter__(self) -> Self:
        """进入异步上下文管理器并返回当前事件流。"""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出异步上下文时自动调用 aclose() 传播取消并等待结算完成。"""
        await self.aclose()

    async def _await_task_done(self) -> None:
        if self._task.done():
            return

        # 区分“Turn 在首次调度前被取消”与“外部取消了当前等待协程”两种 CancelledError
        try:
            await asyncio.shield(self._task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
            if not self._task.cancelled():
                raise

    def _raise_undelivered_error(self) -> None:
        error: BaseException | None = self._terminal_error
        self._terminal_error = None
        if error is not None:
            raise error

    def _cancel_on_loop(self) -> None:
        # 对同一 Turn 至多发起一次 task.cancel()，防止二次取消打断 finally 异步结算
        self._pending.cancel_all()
        if self._cancel_requested:
            return
        self._cancel_requested = True
        if not self._task.done():
            self._task.cancel()

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        # 完成即显式摘除追踪引用，彻底避免强引用滞留
        table = _LOOP_STREAMS.get(self._loop)
        if table is not None:
            table.pop(task, None)

        if not task.cancelled():
            exc: BaseException | None = task.exception()
            if exc is not None:
                if self._terminal_error is None:
                    self._terminal_error = exc
                else:
                    _attach_secondary_error(self._terminal_error, exc)

        self._pending.cancel_all()
        if not self._closed_producer:
            self._closed_producer = True
            self._queue.put_nowait(None)

    async def _run_turn(self, runner: TurnRunner) -> None:
        try:
            await runner(self.emit, self._pending)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            self._terminal_error = exc


class SyncEventStream:
    """面向同步脚本与桌面端的可关闭事件流桥接器。"""

    def __init__(
        self,
        runtime: "AsyncRuntime",
        stream: EventStream,
        *,
        close_timeout: float = 5.0,
    ) -> None:
        """校验参数并在目标事件循环上启动单层异步拉取泵。"""
        if not isinstance(stream, EventStream):
            raise TypeError(
                f"SyncEventStream 仅接收 EventStream，实际为 {type(stream).__name__}"
            )
        if close_timeout <= 0:
            raise ValueError("close_timeout 必须大于 0")

        self._loop: asyncio.AbstractEventLoop = stream._loop
        self._stream: EventStream = stream
        self._close_timeout: float = close_timeout

        self._queue: queue.SimpleQueue[AgentEvent | None] = queue.SimpleQueue()
        self._closing: threading.Event = threading.Event()
        self._exhausted: bool = False
        self._state_lock: threading.Lock = threading.Lock()
        self._close_started: bool = False
        self._error: BaseException | None = None

        self._pump_future: concurrent.futures.Future[None] = runtime.submit(self._pump())

    def __iter__(self) -> Self:
        """返回同步事件迭代器自身。"""
        return self

    def __next__(self) -> AgentEvent:
        """阻塞等待并取出下一条事件；流关闭或到达终态时抛出 StopIteration。"""
        self._reject_loop_thread("__next__")
        if self._closing.is_set() or self._exhausted:
            raise StopIteration

        item: AgentEvent | None = self._queue.get()
        if self._closing.is_set():
            raise StopIteration
        if item is None:
            self._exhausted = True
            self._raise_undelivered_error()
            raise StopIteration

        return item

    def __enter__(self) -> Self:
        """进入同步上下文管理器并返回当前同步事件流。"""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出同步上下文时自动调用 close() 取消上游并等待结算完成。"""
        self.close()

    def cancel(self) -> None:
        """通过独立控制通道幂等取消上游 Turn（允许消费端收完终态事件）。"""
        self._stream.cancel()

    def close(self) -> None:
        """关闭同步流、立即唤醒阻塞消费线程并等待上游异步结算完成。"""
        self._reject_loop_thread("close")

        first_close: bool = self._mark_closing()
        if first_close:
            self._stream.cancel()

        if self._loop.is_closed() and not self._pump_future.done():
            raise RuntimeError("底层事件循环已关闭，无法等待同步事件流结算完成")

        self._pump_future.result(timeout=self._close_timeout)
        self._drain_queue()
        self._raise_undelivered_error()

    def _mark_closing(self) -> bool:
        with self._state_lock:
            if self._close_started:
                return False
            self._close_started = True
            self._closing.set()
        self._queue.put(None)
        return True

    def _reject_loop_thread(self, method: str) -> None:
        try:
            on_loop: bool = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            raise RuntimeError(
                f"禁止在事件循环线程内调用 SyncEventStream.{method}()"
            )

    def _record_error(self, exc: BaseException) -> None:
        with self._state_lock:
            if self._error is None:
                self._error = exc
            else:
                _attach_secondary_error(self._error, exc)

    def _raise_undelivered_error(self) -> None:
        with self._state_lock:
            error = self._error
            self._error = None
        if error is not None:
            raise error

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    async def _pump(self) -> None:
        task = asyncio.current_task()
        pumps = _get_loop_pumps(self._loop)
        if task is not None:
            pumps[task] = self

        # 单层拉取并定期让出事件循环，防止大积压事件流饿死控制回调
        try:
            if not self._closing.is_set():
                count: int = 0
                async for event in self._stream:
                    if self._closing.is_set():
                        break
                    self._queue.put(event)
                    count += 1
                    if count % _PUMP_YIELD_BATCH == 0:
                        await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._record_error(exc)
        finally:
            if task is not None:
                pumps.pop(task, None)
            try:
                await self._stream.aclose()
            except BaseException as exc:
                self._record_error(exc)
            finally:
                self._queue.put(None)


class AsyncRuntime:
    """支持托管后台线程与绑定宿主循环两种模式的异步运行时管理器。"""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        is_background: bool,
        thread: threading.Thread | None = None,
    ) -> None:
        """封装目标事件循环与运行模式元信息（推荐通过 background()/attach() 构造）。"""
        self._loop: asyncio.AbstractEventLoop = loop
        self._is_background: bool = is_background
        self._thread: threading.Thread | None = thread
        self._lock: threading.Lock = threading.Lock()
        self._closed: bool = False

    @classmethod
    def background(cls, *, thread_name: str = "vnag-runtime") -> Self:
        """启动托管单后台事件循环线程并返回运行时实例。"""
        ready = threading.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []
        startup_error: list[BaseException] = []

        # 后台线程内创建并运行独立事件循环，退出时回收异步生成器与默认线程池
        def _thread_main() -> None:
            loop: asyncio.AbstractEventLoop | None = None
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop_holder.append(loop)
                loop.call_soon(ready.set)
                loop.run_forever()
            except BaseException as exc:
                startup_error.append(exc)
            finally:
                ready.set()
                if loop is not None:
                    try:
                        loop.run_until_complete(loop.shutdown_asyncgens())
                        loop.run_until_complete(loop.shutdown_default_executor())
                    finally:
                        loop.close()

        thread = threading.Thread(target=_thread_main, name=thread_name, daemon=True)
        thread.start()
        ready.wait()

        if startup_error or not loop_holder:
            raise RuntimeError("启动后台事件循环失败") from (
                startup_error[0] if startup_error else None
            )
        return cls(loop_holder[0], is_background=True, thread=thread)

    @classmethod
    def attach(cls, loop: asyncio.AbstractEventLoop | None = None) -> Self:
        """绑定已有事件循环（默认取当前运行中的循环），不创建额外线程。"""
        return cls(loop or asyncio.get_running_loop(), is_background=False)

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """返回底层绑定的事件循环对象。"""
        return self._loop

    @property
    def is_background(self) -> bool:
        """返回当前是否处于托管后台线程模式。"""
        return self._is_background

    @property
    def is_closed(self) -> bool:
        """返回运行时是否已关闭。"""
        return self._closed

    def is_on_loop_thread(self) -> bool:
        """判断当前调用是否正在目标事件循环线程中执行。"""
        if self._thread is not None and threading.current_thread() is self._thread:
            return True
        try:
            return asyncio.get_running_loop() is self._loop
        except RuntimeError:
            return False

    def call_soon(self, callback: Callable[..., Any], *args: Any) -> asyncio.Handle:
        """线程安全地向事件循环投递即时回调。"""
        self._ensure_open()
        return self._loop.call_soon_threadsafe(callback, *args)

    def submit[T](self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        """跨线程提交协程到目标事件循环并返回 concurrent.futures.Future。"""
        self._ensure_open()
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def run[T](self, coro: Coroutine[Any, Any, T], *, timeout: float | None = None) -> T:
        """在外部同步线程阻塞运行协程并获取结果（循环线程内调用立即报错防自锁）。"""
        if self.is_on_loop_thread():
            coro.close()
            raise RuntimeError("禁止在事件循环线程内同步调用 AsyncRuntime.run()")
        self._ensure_open()
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def iterate(
        self,
        stream: EventStream,
        *,
        close_timeout: float = 5.0,
    ) -> SyncEventStream:
        """将 EventStream 桥接为可关闭同步迭代器（禁止在事件循环线程内调用）。"""
        if self.is_on_loop_thread():
            raise RuntimeError(
                "禁止在事件循环线程内调用 AsyncRuntime.iterate()，请直接使用 async for"
            )
        self._ensure_open()
        return SyncEventStream(self, stream, close_timeout=close_timeout)

    def close(self, *, timeout: float = 5.0) -> None:
        """关闭运行时（幂等）；background 模式分阶段等待结算并回收线程，attach 模式不停宿主循环。"""
        if self._is_background and self.is_on_loop_thread():
            raise RuntimeError("禁止在后台事件循环线程内同步调用 AsyncRuntime.close()")

        with self._lock:
            if self._closed:
                return
            self._closed = True

        if not self._is_background:
            return

        # 托管后台模式：分阶段停止 Turn、等待同步桥退出并取消其余后台任务，最后回收线程
        drain_timed_out: bool = False
        if not self._loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(
                    self._shutdown_tasks(), self._loop
                ).result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                drain_timed_out = True
            except RuntimeError:
                pass
            finally:
                if not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None:
            self._thread.join(timeout=timeout)

        if drain_timed_out:
            raise TimeoutError(f"关闭后台 AsyncRuntime 等待任务结算超时（{timeout}s）")

    def __enter__(self) -> Self:
        """进入同步上下文管理器并返回当前运行时实例。"""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出同步上下文时自动关闭运行时。"""
        self.close()

    def _ensure_open(self) -> None:
        if self._closed or self._loop.is_closed():
            raise RuntimeError("AsyncRuntime 已关闭")

    async def _shutdown_tasks(self) -> None:
        current = asyncio.current_task()

        # 1. 通知全部活动同步桥进入关闭态，并向全部活动 Turn 发出幂等单次取消
        pumps = list((_LOOP_PUMPS.get(self._loop) or {}).items())
        for _, sync_stream in pumps:
            sync_stream._mark_closing()

        streams = list((_LOOP_STREAMS.get(self._loop) or {}).items())
        turn_tasks: list[asyncio.Task[None]] = []
        for task, stream in streams:
            if not task.done():
                stream._cancel_on_loop()
                turn_tasks.append(task)

        # 2. 等待所有 Turn 完成受保护的异步结算
        if turn_tasks:
            await asyncio.gather(*turn_tasks, return_exceptions=True)

        # 3. 等待活动同步桥泵自然退出（不直接 cancel 泵，确保上游 aclose 与 EOF 投递完成）
        pump_tasks: list[asyncio.Task[None]] = [
            task for task, _ in pumps if task is not current and not task.done()
        ]
        if pump_tasks:
            await asyncio.gather(*pump_tasks, return_exceptions=True)

        # 4. 取消并回收其余普通后台任务
        other_tasks = [
            t for t in asyncio.all_tasks() if t is not current and not t.done()
        ]
        for task in other_tasks:
            task.cancel()
        if other_tasks:
            await asyncio.gather(*other_tasks, return_exceptions=True)
