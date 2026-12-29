from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import ContextVar
import inspect
import json
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from typing import cast

import pytest

from vnag import engine
from vnag.object import ToolError
from vnag.task import TaskManager, TaskReport


def test_engine_exports_task_types() -> None:
    assert engine.TaskManager is TaskManager
    assert engine.TaskReport is TaskReport


def test_session_listeners_can_unsubscribe_without_disrupting_other_callbacks(tmp_path: Path) -> None:
    all_reports: Queue[TaskReport] = Queue()
    session_reports: Queue[TaskReport] = Queue()
    seen: list[TaskReport] = []

    def broken(report: TaskReport) -> None:
        raise ValueError("订阅者异常")

    def once(report: TaskReport) -> None:
        unsubscribe()
        assert manager.list_tasks("a")[0] == report
        session_reports.put(report)

    with closing(TaskManager(max_workers=1, on_complete=all_reports.put)) as manager:
        manager.subscribe("a", broken)
        unsubscribe = manager.subscribe("a", once)
        manager.subscribe("a", seen.append)
        other = manager.submit("b", lambda _: "b", workspace=tmp_path, writable=False)
        assert all_reports.get(timeout=5).task_id == other.task_id
        for i in range(2):
            task = manager.submit("a", lambda _: "ok", workspace=tmp_path, writable=False, target="demo")
            report = all_reports.get(timeout=5)
            assert report.task_id == task.task_id and report.target == "demo"
            if not i:
                assert session_reports.get(timeout=5) == report
                unsubscribe()
            else:
                assert manager.list_tasks("a")[0] == report

    assert session_reports.empty()
    assert seen == list(reversed(manager.list_tasks("a")))
    with pytest.raises(ToolError, match="关闭"):
        manager.subscribe("a", seen.append)


@pytest.mark.parametrize(("evict", "discard"), [(False, True), (True, True), (True, False)])
def test_completion_delivery_respects_discard_even_after_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, evict: bool, discard: bool,
) -> None:
    entered, release = Event(), Event()
    notices: list[TaskReport] = []
    monkeypatch.setattr("vnag.task._COMPLETED_CAPACITY", 1)

    def on_complete(report: TaskReport) -> None:
        if report.session_id == "owner":
            entered.set()
            assert release.wait(5)

    with closing(TaskManager(on_complete=on_complete)) as manager:
        manager.subscribe("owner", notices.append)
        task = manager.submit("owner", lambda _: "结果", workspace=tmp_path, writable=False)
        try:
            assert entered.wait(5)
            assert manager.status("owner", task.task_id).status == "completed"
            if evict:
                other = manager.submit("other", lambda _: "新结果", workspace=tmp_path, writable=False)
                assert manager.wait("other", other.task_id, timeout=5).status == "completed"
                assert not manager.list_tasks("owner")

            if discard:
                manager.discard_session("owner")
        finally:
            release.set()

    assert not manager.list_tasks("owner")
    assert [report.task_id for report in notices] == ([] if discard else [task.task_id])


def test_task_submission_uses_clean_context_and_session_ownership(tmp_path: Path) -> None:
    ambient = ContextVar("ambient", default="default")
    notices: Queue[TaskReport] = Queue()
    release = Event()

    def run(cancelled: Event) -> str:
        assert release.wait(5)
        assert not cancelled.is_set()
        return ambient.get()

    with closing(TaskManager(max_workers=1, on_complete=notices.put)) as manager:
        token = ambient.set("caller")
        try:
            accepted = manager.submit("first", run, workspace=tmp_path, writable=False)
            assert json.loads(accepted.as_json()) == {"task_id": accepted.task_id, "status": "running"}
            assert manager.wait("first", accepted.task_id, timeout=0) == accepted
            with pytest.raises(ToolError, match="尚未结束"):
                manager.claim_report("first", accepted.task_id)
            with pytest.raises(ToolError, match="名额已满"):
                manager.submit("second", run, workspace=tmp_path, writable=False)
            for operation in (manager.status, manager.cancel, manager.wait, manager.claim_report):
                with pytest.raises(ToolError, match="任务不存在"):
                    operation("second", accepted.task_id)
        finally:
            release.set()
            ambient.reset(token)

        finished = manager.wait("first", accepted.task_id, timeout=5)
        assert finished.status == "completed" and finished.output == "default"
        assert notices.get(timeout=5) == finished
        assert manager.cancel("first", accepted.task_id) == finished


def test_task_written_workspace_remains_reserved_until_cancelled_task_exits(tmp_path: Path) -> None:
    release = Event()
    started = Event()
    stopped = Event()
    (tmp_path / "workspace").mkdir()

    def writer(cancelled: Event) -> str:
        started.set()
        assert cancelled.wait(5)
        stopped.set()
        assert release.wait(5)
        return "迟到结果"

    with closing(TaskManager(max_workers=3)) as manager:
        task = manager.submit("first", writer, workspace=tmp_path, writable=True)
        try:
            assert started.wait(5)
            assert manager.cancel("first", task.task_id).status == "cancelling"
            assert stopped.wait(5)
            assert manager.wait("first", task.task_id, timeout=0).status == "cancelling"
            with pytest.raises(ToolError, match="已有后台写任务"):
                manager.submit("second", lambda _: "", workspace=tmp_path / "workspace" / "..", writable=True)
            reader = manager.submit("second", lambda _: "只读", workspace=tmp_path, writable=False)
            assert manager.wait("second", reader.task_id, timeout=5).output == "只读"
            other = manager.submit("second", lambda _: "独立", workspace=tmp_path / "workspace", writable=True)
            assert manager.wait("second", other.task_id, timeout=5).output == "独立"
        finally:
            release.set()

        report = manager.wait("first", task.task_id, timeout=5)
        assert report.status == "cancelled" and report.output == ""
        replacement = manager.submit("second", lambda _: "继任", workspace=tmp_path, writable=True)
        assert manager.wait("second", replacement.task_id, timeout=5).output == "继任"


def test_abort_wait_leaves_background_task_running(tmp_path: Path) -> None:
    entered_wait = Event()
    aborted = Event()
    release = Event()

    def background(cancelled: Event) -> str:
        assert release.wait(5)
        assert not cancelled.is_set()
        return "保留"

    def aborted_check() -> bool:
        entered_wait.set()
        return aborted.is_set()

    with closing(TaskManager(max_workers=1)) as manager:
        task = manager.submit("owner", background, workspace=tmp_path, writable=False)
        try:
            with ThreadPoolExecutor(max_workers=1) as waiter:
                wait = waiter.submit(manager.wait, "owner", task.task_id, timeout=5, aborted_check=aborted_check)
                assert entered_wait.wait(5)
                aborted.set()
                with pytest.raises(ToolError, match="等待后台任务已中止"):
                    wait.result(timeout=5)
            assert manager.status("owner", task.task_id).status == "running"
        finally:
            release.set()
        assert manager.wait("owner", task.task_id, timeout=5).output == "保留"


def test_failed_task_redacts_credentials_and_contains_callback_exception(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    notices: Queue[TaskReport] = Queue()

    def fail(_cancelled: Event) -> str:
        raise ToolError("请求出错 api_key=credential-value")

    def report_failure(report: TaskReport) -> None:
        assert manager.status(report.session_id, report.task_id) == report
        notices.put(report)
        raise RuntimeError("回调私密信息")

    with closing(TaskManager(max_workers=1, on_complete=report_failure)) as manager:
        task = manager.submit("owner", fail, workspace=tmp_path, writable=False)
        finished = notices.get(timeout=5)
        assert finished.status == "failed"
        assert "credential-value" not in finished.output
        assert "api_key=***" in finished.output
        assert manager.claim_report("owner", task.task_id) == finished
        with pytest.raises(ToolError, match="已汇报"):
            manager.claim_report("owner", task.task_id)
        manager.release_report("owner", task.task_id)
        assert manager.claim_report("owner", task.task_id) == finished
        assert manager.status("owner", task.task_id) == finished

    assert "后台任务完成回调异常 (RuntimeError)" in caplog.text
    assert "回调私密信息" not in caplog.text
    assert notices.empty()


def test_discarded_session_suppresses_late_notification_and_releases_work_slot(tmp_path: Path) -> None:
    notified: list[TaskReport] = []
    started = Event()
    cancelled_writer = Event()

    def writer(cancelled: Event) -> str:
        started.set()
        assert cancelled.wait(5)
        cancelled_writer.set()
        return "迟到结果"

    with closing(TaskManager(max_workers=1, on_complete=notified.append)) as manager:
        task = manager.submit("discarded", writer, workspace=tmp_path, writable=True)
        assert started.wait(5)
        manager.discard_session("discarded")
        assert cancelled_writer.wait(5)
        with pytest.raises(ToolError, match="任务不存在"):
            manager.status("discarded", task.task_id)

    assert notified == []
    with pytest.raises(ToolError, match="调度器已关闭"):
        manager.submit("next", writer, workspace=tmp_path, writable=True)
    manager.close()


def test_completed_reports_expire_in_completion_order(tmp_path: Path) -> None:
    with closing(TaskManager(max_workers=1)) as manager:
        def finish() -> TaskReport:
            report = manager.submit("owner", lambda _: "", workspace=tmp_path, writable=False)
            return manager.wait("owner", report.task_id, timeout=5)

        first = finish()
        for _ in range(127):
            last = finish()
        assert manager.status("owner", first.task_id) == first
        finish()
        with pytest.raises(ToolError, match="任务不存在"):
            manager.status("owner", first.task_id)
        assert manager.status("owner", last.task_id) == last
        manager.discard_session("owner")
        with pytest.raises(ToolError, match="任务不存在"):
            manager.status("owner", last.task_id)


def test_worker_start_failure_cannot_run_rejected_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran_rejected_task = Event()
    start = Thread.start
    fail = True

    def start_thread(thread: Thread) -> None:
        nonlocal fail
        if fail and thread.name.startswith("vnag-task"):
            fail = False
            raise RuntimeError("模拟本地线程资源不足")
        start(thread)

    def rejected(_cancelled: Event) -> str:
        ran_rejected_task.set()
        return "意外执行"

    monkeypatch.setattr(Thread, "start", start_thread)
    with closing(TaskManager(max_workers=1)) as manager:
        with pytest.raises(ToolError, match="任务提交失败"):
            manager.submit("owner", rejected, workspace=tmp_path, writable=True)
        accepted = manager.submit("owner", lambda _: "有效执行", workspace=tmp_path, writable=True)
        assert manager.wait("owner", accepted.task_id, timeout=5).output == "有效执行"
        assert not ran_rejected_task.is_set()


def test_unprintable_exception_finalizes_task(tmp_path: Path) -> None:
    class UnprintableError(RuntimeError):
        def __str__(self) -> str:
            raise RuntimeError("无法转换为正文")

    def fail(_cancelled: Event) -> str:
        raise UnprintableError()

    with closing(TaskManager(max_workers=1)) as manager:
        task = manager.submit("owner", fail, workspace=tmp_path, writable=False)
        report = manager.wait("owner", task.task_id, timeout=5)
        assert report.status == "failed" and report.output == "UnprintableError"
        accepted = manager.submit("owner", lambda _: "下一项", workspace=tmp_path, writable=False)
        assert manager.wait("owner", accepted.task_id, timeout=5).output == "下一项"


def test_async_task_is_rejected_and_unexpected_coroutine_is_closed(tmp_path: Path) -> None:
    async def invalid(cancelled: Event) -> str:
        raise AssertionError

    with closing(TaskManager(max_workers=1)) as manager:
        with pytest.raises(TypeError, match="同步"):
            manager.submit("owner", cast(Callable[[Event], str], invalid), workspace=tmp_path, writable=False)
        coroutine = invalid(Event())
        try:
            report = manager.submit("owner", lambda _: cast(str, coroutine), workspace=tmp_path, writable=True)
            assert manager.wait("owner", report.task_id, timeout=5).status == "failed"
            assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
        finally:
            coroutine.close()


def test_async_completion_callback_is_rejected() -> None:
    async def report(_result: TaskReport) -> None:
        raise AssertionError

    with pytest.raises(TypeError, match="必须是同步回调"):
        TaskManager(on_complete=report)  # type: ignore[arg-type]  # 直接验证异步回调的运行期守卫
    with closing(TaskManager()) as manager, pytest.raises(TypeError, match="必须是同步回调"):
        manager.subscribe("owner", cast(Callable[[TaskReport], None], report))


def test_completion_callback_returning_coroutine_is_closed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def deferred() -> None:
        raise AssertionError

    coroutine = deferred()

    def callback(_result: TaskReport) -> None:
        return cast(None, coroutine)

    try:
        with closing(TaskManager(on_complete=callback)) as manager:
            task = manager.submit("owner", lambda _: "结果", workspace=tmp_path, writable=False)
            assert manager.wait("owner", task.task_id, timeout=5).status == "completed"
        assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
        assert "后台任务完成回调异常 (TypeError)" in caplog.text
    finally:
        coroutine.close()


@pytest.mark.parametrize("timeout", [-1.0, 60.1, float("inf"), float("nan"), True])
def test_invalid_wait_timeout(tmp_path: Path, timeout: float) -> None:
    with closing(TaskManager()) as manager:
        report = manager.submit("owner", lambda _: "", workspace=tmp_path, writable=False)
        with pytest.raises(ToolError, match="等待时间"):
            manager.wait("owner", report.task_id, timeout=timeout)


@pytest.mark.parametrize("max_workers", [0, 9, True])
def test_invalid_capacity(max_workers: int) -> None:
    with pytest.raises(ValueError, match="max_workers"):
        TaskManager(max_workers=max_workers)
