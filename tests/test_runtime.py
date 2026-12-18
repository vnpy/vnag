import asyncio
import threading
import time
from typing import Any

import pytest

from vnag.constant import StopReason
from vnag.event import (
    AgentEvent,
    ApprovalRequested,
    PermissionOption,
    QuestionAsked,
    QuestionItem,
    TextDelta,
    TurnEnded,
)
from vnag.runtime import (
    _LOOP_PUMPS,
    _LOOP_STREAMS,
    AsyncRuntime,
    EventEmitter,
    EventStream,
    PendingRequests,
    SyncEventStream,
)


def test_async_runtime_background_and_attach_modes() -> None:
    # 1. background 模式：独立后台线程运行协程，并在 loop 线程内拒绝 run/close 自锁
    with AsyncRuntime.background(thread_name="vnag-test-bg") as bg:
        assert bg.is_background is True
        assert bg.is_closed is False
        assert bg.is_on_loop_thread() is False

        async def _add(a: int, b: int) -> int:
            return a + b

        assert bg.run(_add(2, 3)) == 5

        async def _self_deadlock_probe() -> None:
            assert bg.is_on_loop_thread() is True
            with pytest.raises(RuntimeError, match="禁止在事件循环线程内"):
                bg.run(_add(1, 1))
            with pytest.raises(RuntimeError, match="禁止在后台事件循环线程内"):
                bg.close()

        bg.run(_self_deadlock_probe())

    assert bg.is_closed is True
    with pytest.raises(RuntimeError, match="已关闭"):
        bg.call_soon(lambda: None)

    # 2. attach 模式：复用宿主 loop，close() 绝不停止宿主 loop，且既有同步流仍可正常关闭
    async def _attach_scenario() -> None:
        host_loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        attached: AsyncRuntime = AsyncRuntime.attach()
        assert attached.is_background is False
        assert attached.loop is host_loop
        assert attached.is_on_loop_thread() is True

        async def _noop() -> int:
            return 1

        with pytest.raises(RuntimeError, match="禁止在事件循环线程内"):
            attached.run(_noop())

        cleanup_finished = threading.Event()
        in_wait = asyncio.Event()

        async def _turn(emit: EventEmitter, pending: PendingRequests) -> None:
            try:
                emit(
                    ApprovalRequested(
                        session_id="s_att", request_id="r_att", tool_name="read"
                    )
                )
                in_wait.set()
                await pending.wait_approval("r_att")
            finally:
                await asyncio.sleep(0)
                cleanup_finished.set()

        stream = EventStream(_turn)
        await in_wait.wait()
        await asyncio.sleep(0)

        sync_holder: list[SyncEventStream] = []
        created = threading.Event()

        def _open_from_worker() -> None:
            sync_holder.append(attached.iterate(stream, close_timeout=2.0))
            created.set()

        t_open = threading.Thread(target=_open_from_worker)
        t_open.start()
        await asyncio.to_thread(created.wait, 2.0)
        t_open.join(timeout=2.0)

        attached.close()
        attached.close()
        assert attached.is_closed is True
        await asyncio.to_thread(sync_holder[0].close)

        assert cleanup_finished.is_set() is True
        assert stream.done is True
        assert stream.pending_count == 0
        assert host_loop.is_running() is True
        assert len(_LOOP_STREAMS.get(host_loop) or {}) == 0
        assert len(_LOOP_PUMPS.get(host_loop) or {}) == 0

    asyncio.run(_attach_scenario())


def test_heavy_backlog_slow_consumer_and_blocked_next_close_safely() -> None:
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()
    all_emitted = threading.Event()

    async def _burst_turn(emit: EventEmitter, pending: PendingRequests) -> None:
        try:
            # 推送超过单批让步阈值（64）的积压事件，验证泵不会饿死事件循环
            for idx in range(200):
                emit(TextDelta(session_id="s_burst", text=f"chunk-{idx}"))
            all_emitted.set()
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await asyncio.sleep(0.02)
            emit(TurnEnded(session_id="s_burst", stop_reason=StopReason.CANCELLED))
            cleanup_finished.set()

    with AsyncRuntime.background() as runtime:
        stream: EventStream = runtime.run(_start_stream(_burst_turn))
        sync_stream: SyncEventStream = runtime.iterate(stream, close_timeout=3.0)

        assert all_emitted.wait(timeout=2.0)

        # 大量积压未被消费时，事件循环线程仍保持完全响应
        async def _ping() -> str:
            await asyncio.sleep(0)
            return "pong"

        assert runtime.run(_ping(), timeout=1.0) == "pong"

        # 模拟 GUI 关窗直接 close()，验证异步结算完整执行且无残留任务
        t0: float = time.monotonic()
        sync_stream.close()
        elapsed: float = time.monotonic() - t0

        assert elapsed < 2.0
        assert cleanup_started.is_set() is True
        assert cleanup_finished.is_set() is True
        assert stream.done is True
        assert runtime.run(_count_other_tasks()) == 0

        # 消费线程正阻塞在 next() 上时，外部线程 close() 必须立即唤醒并干净退出
        waiting_turn = threading.Event()

        async def _silent_turn(emit: EventEmitter, pending: PendingRequests) -> None:
            waiting_turn.set()
            await asyncio.Event().wait()

        stream2 = runtime.run(_start_stream(_silent_turn))
        sync2 = runtime.iterate(stream2, close_timeout=3.0)
        assert waiting_turn.wait(timeout=2.0)

        consumer_exited = threading.Event()
        consumer_errors: list[BaseException] = []

        def _blocked_consumer() -> None:
            try:
                for _ in sync2:
                    pass
            except BaseException as exc:
                consumer_errors.append(exc)
            finally:
                consumer_exited.set()

        t_consumer = threading.Thread(target=_blocked_consumer)
        t_consumer.start()
        time.sleep(0.02)
        sync2.close()
        assert consumer_exited.wait(timeout=2.0) is True
        t_consumer.join(timeout=2.0)
        assert consumer_errors == []
        assert stream2.done is True


def test_approval_and_cancel_concurrent_race() -> None:
    with AsyncRuntime.background() as runtime:
        for round_idx in range(20):
            req_id: str = f"req_race_{round_idx}"
            waiting = threading.Event()
            cleanup_started = threading.Event()
            cleanup_finished = threading.Event()
            outcome: dict[str, Any] = {}

            async def _approval_turn(
                emit: EventEmitter,
                pending: PendingRequests,
                _req_id: str = req_id,
                _waiting: threading.Event = waiting,
                _started: threading.Event = cleanup_started,
                _finished: threading.Event = cleanup_finished,
                _outcome: dict[str, Any] = outcome,
            ) -> None:
                try:
                    emit(
                        ApprovalRequested(
                            session_id="s_race",
                            request_id=_req_id,
                            tool_name="bash",
                            options=[PermissionOption(id="allow_once", label="允许")],
                        )
                    )
                    _waiting.set()
                    decision: str = await pending.wait_approval(_req_id)
                    _outcome["decision"] = decision
                except asyncio.CancelledError:
                    _outcome["cancelled"] = True
                    raise
                finally:
                    _started.set()
                    await asyncio.sleep(0)
                    _finished.set()

            stream: EventStream = runtime.run(_start_stream(_approval_turn))
            sync_stream = runtime.iterate(stream, close_timeout=3.0)
            first_event: AgentEvent = next(sync_stream)
            assert isinstance(first_event, ApprovalRequested)
            assert waiting.wait(timeout=2.0)

            barrier = threading.Barrier(2)
            respond_results: list[bool] = []
            errors: list[BaseException] = []

            def _do_respond(
                _barrier: threading.Barrier = barrier,
                _stream: EventStream = stream,
                _req_id: str = req_id,
                _results: list[bool] = respond_results,
                _errors: list[BaseException] = errors,
            ) -> None:
                try:
                    _barrier.wait(timeout=2.0)
                    _results.append(
                        runtime.run(_respond_approval(_stream, _req_id, "allow_once"))
                    )
                except BaseException as exc:
                    _errors.append(exc)

            def _do_cancel(
                _barrier: threading.Barrier = barrier,
                _sync: SyncEventStream = sync_stream,
                _errors: list[BaseException] = errors,
            ) -> None:
                try:
                    _barrier.wait(timeout=2.0)
                    _sync.cancel()
                except BaseException as exc:
                    _errors.append(exc)

            t1 = threading.Thread(target=_do_respond)
            t2 = threading.Thread(target=_do_cancel)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            sync_stream.close()

            assert not t1.is_alive()
            assert not t2.is_alive()
            assert errors == []
            assert len(respond_results) == 1
            assert cleanup_started.is_set() is True
            assert cleanup_finished.is_set() is True
            assert ("decision" in outcome) ^ ("cancelled" in outcome)
            if not respond_results[0]:
                assert outcome.get("cancelled") is True
            assert runtime.run(_respond_approval(stream, req_id, "allow_once")) is False
            assert stream.pending_count == 0
            assert stream.done is True

        assert runtime.run(_count_other_tasks()) == 0


def test_duplicate_expired_mismatched_and_rapid_reused_request_ids() -> None:
    async def _scenario() -> None:
        # 1. 验证重复、过期、错类型 request_id 拒绝
        approval_ready = asyncio.Event()
        question_ready = asyncio.Event()
        results: dict[str, Any] = {}

        async def _turn(emit: EventEmitter, pending: PendingRequests) -> None:
            emit(
                ApprovalRequested(
                    session_id="s_dup",
                    request_id="req_app",
                    tool_name="write",
                )
            )
            approval_task = asyncio.create_task(pending.wait_approval("req_app"))
            await asyncio.sleep(0)
            approval_ready.set()
            results["approval"] = await approval_task

            emit(
                QuestionAsked(
                    session_id="s_dup",
                    request_id="req_q",
                    questions=[QuestionItem(id="q1", question="继续？")],
                )
            )
            question_task = asyncio.create_task(pending.wait_question("req_q"))
            await asyncio.sleep(0)
            question_ready.set()
            results["question"] = await question_task
            emit(TurnEnded(session_id="s_dup", stop_reason=StopReason.END_TURN))

        async with EventStream(_turn) as stream:
            ev1 = await anext(stream)
            assert isinstance(ev1, ApprovalRequested)
            await approval_ready.wait()

            assert stream.respond_approval("nonexistent", "allow_once") is False
            assert stream.respond_question("req_app", {"q1": "yes"}) is False
            assert stream.pending_count == 1

            assert stream.respond_approval("req_app", "allow_once") is True
            assert stream.respond_approval("req_app", "deny") is False

            ev2 = await anext(stream)
            assert isinstance(ev2, QuestionAsked)
            await question_ready.wait()

            assert stream.respond_approval("req_q", "allow_once") is False
            assert stream.respond_question("req_q", {"q1": "ok"}) is True
            assert stream.respond_question("req_q", {"q1": "again"}) is False

            ev3 = await anext(stream)
            assert isinstance(ev3, TurnEnded)

        assert results == {"approval": "allow_once", "question": {"q1": "ok"}}
        assert stream.pending_count == 0
        assert stream.respond_approval("req_app", "allow_once") is False
        assert stream.respond_question("req_q", {"q1": "late"}) is False

        # 2. 回归验证：旧 waiter 在 respond 之后尚未执行 finally 时复用同 ID，绝不误删新 waiter
        pending = PendingRequests()
        old_waiter = asyncio.create_task(pending.wait_approval("same_id"))
        await asyncio.sleep(0)
        assert pending.respond_approval("same_id", "first") is True

        # 此时 old_waiter 已被唤醒但尚未运行 finally，立刻以相同 ID 登记新 waiter
        new_waiter = asyncio.create_task(pending.wait_approval("same_id"))
        await asyncio.sleep(0)
        assert await old_waiter == "first"
        assert pending.pending_count == 1
        assert pending.respond_approval("same_id", "second") is True
        assert await new_waiter == "second"
        assert pending.pending_count == 0

    asyncio.run(_scenario())


def test_cancel_during_approval_and_pre_start_close_leave_zero_leaks() -> None:
    async def _scenario() -> None:
        loop = asyncio.get_running_loop()

        async def _never_runs(emit: EventEmitter, pending: PendingRequests) -> None:
            await asyncio.Event().wait()

        early_stream = EventStream(_never_runs)
        await early_stream.aclose()
        assert early_stream.done is True
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(early_stream), timeout=1.0)

        early_cancel = EventStream(_never_runs)
        early_cancel.cancel()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(early_cancel), timeout=1.0)

        in_wait = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_finished = asyncio.Event()

        async def _turn(emit: EventEmitter, pending: PendingRequests) -> None:
            try:
                emit(
                    ApprovalRequested(
                        session_id="s_cancel",
                        request_id="req_hang",
                        tool_name="pwsh",
                    )
                )
                in_wait.set()
                await pending.wait_approval("req_hang")
            finally:
                cleanup_started.set()
                await asyncio.sleep(0.02)
                cleanup_finished.set()

        stream = EventStream(_turn)
        ev = await anext(stream)
        assert isinstance(ev, ApprovalRequested)
        await in_wait.wait()
        await asyncio.sleep(0)
        assert stream.pending_count == 1

        stream.cancel()
        await cleanup_started.wait()
        stream.cancel()
        await stream.aclose()

        assert cleanup_finished.is_set() is True
        assert stream.done is True
        assert stream.pending_count == 0
        assert stream.respond_approval("req_hang", "allow_once") is False
        assert len(_LOOP_STREAMS.get(loop) or {}) == 0

        current = asyncio.current_task()
        others = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
        assert others == []

    asyncio.run(_scenario())


def test_settlement_exception_surfaces_once_and_background_shutdown_protects_cleanup() -> None:
    # 1. Turn 清理阶段抛出 OSError 时，aclose() 必须上报且仅上报一次
    async def _async_close_error_scenario() -> None:
        in_wait = asyncio.Event()

        async def _failing_cleanup_turn(
            emit: EventEmitter, pending: PendingRequests
        ) -> None:
            try:
                emit(TextDelta(session_id="s_err", text="hi"))
                in_wait.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                raise OSError("persist failed")

        stream = EventStream(_failing_cleanup_turn)
        await in_wait.wait()
        with pytest.raises(OSError, match="persist failed"):
            await stream.aclose()
        await stream.aclose()

    asyncio.run(_async_close_error_scenario())

    # 2. 同步桥接 close() 必须上报上游结算异常
    in_wait_sync = threading.Event()

    async def _sync_failing_cleanup(
        emit: EventEmitter, pending: PendingRequests
    ) -> None:
        try:
            emit(TextDelta(session_id="s_err2", text="hi"))
            in_wait_sync.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            raise OSError("sync persist failed")

    with AsyncRuntime.background() as runtime:
        stream = runtime.run(_start_stream(_sync_failing_cleanup))
        sync_stream = runtime.iterate(stream, close_timeout=3.0)
        assert in_wait_sync.wait(timeout=2.0)
        with pytest.raises(OSError, match="sync persist failed"):
            sync_stream.close()
        sync_stream.close()

    # 3. 后台运行时分阶段关闭：不二次取消 Turn，且同步桥泵和平退出
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()

    async def _slow_cleanup(emit: EventEmitter, pending: PendingRequests) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await asyncio.sleep(0.03)
            cleanup_finished.set()

    bg = AsyncRuntime.background()
    stream_bg = bg.run(_start_stream(_slow_cleanup))
    sync_bg = bg.iterate(stream_bg, close_timeout=3.0)
    stream_bg.cancel()
    assert cleanup_started.wait(timeout=2.0)
    bg.close(timeout=3.0)
    assert cleanup_finished.is_set() is True
    sync_bg.close()


async def _start_stream(runner: Any) -> EventStream:
    return EventStream(runner)


async def _respond_approval(
    stream: EventStream, request_id: str, option_id: str
) -> bool:
    return stream.respond_approval(request_id, option_id)


async def _count_other_tasks() -> int:
    current = asyncio.current_task()
    return sum(1 for t in asyncio.all_tasks() if t is not current and not t.done())
