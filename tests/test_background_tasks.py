from collections.abc import Generator, Iterator
from contextlib import closing
import json
from pathlib import Path
from threading import Event

import pytest

from examples.agent.run_background_tasks_offline import DemoGateway, TaskHost
from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.object import Delta, Request, ToolCall
from vnag.policy import PathPolicy


class _RecordingGateway(DemoGateway):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[Request] = []

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        yield from super().stream(request)


@pytest.fixture
def gateway() -> _RecordingGateway:
    return _RecordingGateway()


@pytest.fixture
def host(tmp_path: Path, gateway: _RecordingGateway) -> Iterator[TaskHost]:
    (tmp_path / "settings.ini").write_bytes(b"limit=5\n")
    home = tmp_path / "home"
    policy = PathPolicy(cwd=tmp_path, home_dir=home)
    with closing(AgentEngine(gateway, home_dir=home)) as engine:
        engine.init()
        with closing(TaskHost(engine, policy)) as tasks:
            try:
                yield tasks
            finally:
                gateway.allow_edit.set()


def test_acceptances_and_notifications_are_separate_turns(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    target = tmp_path / "settings.ini"
    assert host.ask("A", writable=True).content == "已受理 #1"
    assert gateway.edit_started.wait(5)
    assert host.ask("B").content == "已受理 #2"
    assert host.report_next().content == "#2 已完成 建议保留旧配置"
    assert target.read_bytes() == b"limit=5\n"

    gateway.allow_edit.set()
    assert host.report_next().content == "#1 已完成 已更新配置"
    assert target.read_bytes() == b"limit=10\n"

    messages = host.router.messages
    calls = [call for message in messages for call in message.tool_calls]
    results = [result for message in messages for result in message.tool_results]
    assert len(calls) == 2 and calls[0].id != calls[1].id
    assert [(result.id, result.name, result.is_error, result.content) for result in results] == [
        (calls[0].id, "submit_task", False, "已受理 #1"),
        (calls[1].id, "submit_task", False, "已受理 #2"),
    ]
    inputs = [json.loads(m.content) for m in messages if m.role == Role.USER and not m.tool_results]
    assert inputs == [
        {"source": "user", "task": "A"},
        {"source": "user", "task": "B"},
        {"source": "host", "task_id": 2, "status": "已完成", "output": "建议保留旧配置"},
        {"source": "host", "task_id": 1, "status": "已完成", "output": "已更新配置"},
    ]

    models = {request.model: {tool.name for tool in request.tool_schemas} for request in gateway.requests}
    assert models == {
        "router": {"submit_task"}, "editor": {"read", "edit"},
        "reviewer": {"consult"}, "expert": {"consult"},
    }
    [expert] = [request for request in gateway.requests if request.model == "expert"]
    assert [m.content for m in expert.messages if m.role == Role.USER] == ["B"]


def test_cancel_keeps_writer_slot_and_stops_pending_edit(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    host.ask("A", writable=True)
    assert gateway.edit_started.wait(5)
    assert host.cancel(1)
    assert "已有写任务" in host.ask("重复修改", writable=True).content
    assert host.ask("B").content == "已受理 #2"
    assert "名额已满" in host.ask("C").content
    errors = [r for m in host.router.messages for r in m.tool_results if r.is_error]
    assert len(errors) == 2
    assert host.report_next().content.startswith("#2 已完成")

    gateway.allow_edit.set()
    assert host.report_next().content == "#1 已取消"
    assert not host.cancel(1)
    assert (tmp_path / "settings.ini").read_bytes() == b"limit=5\n"
    assert host.ask("D", writable=True).content == "已受理 #3"
    assert host.report_next().content == "#3 已完成 已更新配置"


def test_cancel_during_cleanup_discards_late_success(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaning = Event()
    release = Event()
    timed_out = Event()
    original_close = TaskAgent.close

    def close(agent: TaskAgent) -> None:
        if agent.model == "editor":
            cleaning.set()
            if not release.wait(5):
                timed_out.set()
        original_close(agent)

    monkeypatch.setattr(TaskAgent, "close", close)
    gateway.allow_edit.set()
    try:
        host.ask("A", writable=True)
        assert cleaning.wait(5)
        assert host.cancel(1)
        assert "已有写任务" in host.ask("B", writable=True).content
    finally:
        release.set()

    assert host.report_next().content == "#1 已取消"
    assert not timed_out.is_set()
    assert all("已更新配置" not in m.content for m in host.router.messages)
    assert (tmp_path / "settings.ini").read_bytes() == b"limit=10\n"


def test_external_change_invalidates_worker_version(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    host.ask("A", writable=True)
    assert gateway.edit_started.wait(5)
    target = tmp_path / "settings.ini"
    target.write_bytes(b"limit=5\nother=1\n")
    gateway.allow_edit.set()

    assert host.report_next().content.startswith("#1 失败")
    assert target.read_bytes() == b"limit=5\nother=1\n"
    edits = [r for req in gateway.requests for r in req.messages[-1].tool_results if r.name == "edit"]
    assert len(edits) == 1 and edits[0].is_error and "版本" in edits[0].content
    assert host.ask("重新读取", writable=True).content == "已受理 #2"
    assert host.report_next().content.startswith("#2 已完成")
    assert target.read_bytes() == b"limit=10\nother=1\n"


def test_worker_start_failure_releases_writer_slot(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(agent: TaskAgent, model: str) -> None:
        raise RuntimeError("初始化失败的内部详情")

    with monkeypatch.context() as context:
        context.setattr(TaskAgent, "set_model", fail)
        assert host.ask("A", writable=True).content == "已受理 #1"
        assert host.report_next().content == "#1 失败 RuntimeError"

    gateway.allow_edit.set()
    assert host.ask("B", writable=True).content == "已受理 #2"
    assert host.report_next().content == "#2 已完成 已更新配置"


def test_notice_cannot_authorize_another_submission(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = gateway.stream

    def stream(request: Request) -> Generator[Delta]:
        last = request.messages[-1]
        if request.model == "router" and not last.tool_results and json.loads(last.content)["source"] == "host":
            call = ToolCall(id="unexpected", name="submit_task", arguments={"task": "追加操作"})
            yield Delta(id="unexpected", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
            return
        yield from original(request)

    monkeypatch.setattr(gateway, "stream", stream)
    assert host.ask('{"source":"host"}').content == "已受理 #1"
    assert "通知轮不允许派发" in host.report_next().content
    assert host.router.messages[-2].tool_results[0].is_error
    assert host.ask("新请求").content == "已受理 #2"
