from collections.abc import Generator, Iterator
from contextlib import closing
import json
from pathlib import Path
from queue import SimpleQueue
from threading import Event

import pytest

from examples.agent.run_background_tasks_offline import DemoGateway, TaskHost
from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine, TaskManager, TaskReport
from vnag.object import Delta, Request, Response, ToolCall, ToolError
from vnag.policy import PathPolicy


class _RecordingGateway(DemoGateway):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[Request] = []
        self.expert_started: Event = Event()
        self.allow_expert: Event = Event()
        self.allow_expert.set()

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if request.model == "expert":
            self.expert_started.set()
            assert self.allow_expert.wait(5)
        yield from super().stream(request)


@pytest.fixture
def gateway() -> _RecordingGateway:
    return _RecordingGateway()


@pytest.fixture
def host(tmp_path: Path, gateway: _RecordingGateway) -> Iterator[TaskHost]:
    (tmp_path / "settings.ini").write_bytes(b"limit=5\n")
    home = tmp_path / "home"
    policy = PathPolicy(cwd=tmp_path, home_dir=home)
    completed: SimpleQueue[TaskReport] = SimpleQueue()
    manager = TaskManager(max_workers=2, on_complete=completed.put)
    with closing(AgentEngine(gateway, home_dir=home, task_manager=manager)) as engine:
        engine.init()
        try:
            yield TaskHost(engine, policy, completed)
        finally:
            gateway.allow_edit.set()
            gateway.allow_expert.set()


def _receipt(response: Response) -> str:
    payload = json.loads(response.content)
    assert payload["status"] == "running"
    task_id: str = payload["task_id"]
    assert isinstance(task_id, str) and task_id
    return task_id


def test_acceptances_and_notifications_are_separate_turns(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    target = tmp_path / "settings.ini"
    first_id = _receipt(host.ask("A", writable=True))
    assert gateway.edit_started.wait(5)
    second_id = _receipt(host.ask("B"))
    assert first_id != second_id
    report, reply = host.report_next()
    assert report.task_id == second_id and reply.content == "已完成 建议保留旧配置"
    assert target.read_bytes() == b"limit=5\n"

    gateway.allow_edit.set()
    report, reply = host.report_next()
    assert report.task_id == first_id and reply.content == "已完成 已更新配置"
    assert target.read_bytes() == b"limit=10\n"

    messages = host.router.messages
    calls = [call for message in messages for call in message.tool_calls]
    results = [result for message in messages for result in message.tool_results]
    assert len(calls) == 2 and calls[0].id != calls[1].id
    assert all(call.name == "delegate" and call.arguments["background"] is True for call in calls)
    assert [(result.id, result.name, result.is_error) for result in results] == [
        (calls[0].id, "delegate", False), (calls[1].id, "delegate", False),
    ]
    assert [json.loads(result.content)["task_id"] for result in results] == [first_id, second_id]
    inputs = [json.loads(m.content) for m in messages if m.role == Role.USER and not m.tool_results]
    assert inputs == [
        {"source": "user", "task": "A", "writable": True},
        {"source": "user", "task": "B", "writable": False},
        {"source": "host", "task_id": second_id, "status": "completed", "output": "建议保留旧配置"},
        {"source": "host", "task_id": first_id, "status": "completed", "output": "已更新配置"},
    ]

    router_requests = [request for request in gateway.requests if request.model == "router"]
    assert {schema.name for schema in router_requests[0].tool_schemas} == {"delegate"}
    assert router_requests[-1].tool_schemas == []
    editor_requests = [request for request in gateway.requests if request.model == "editor"]
    assert all({schema.name for schema in request.tool_schemas} == {"read", "edit"} for request in editor_requests)
    [expert] = [request for request in gateway.requests if request.model == "expert"]
    assert [m.content for m in expert.messages if m.role == Role.USER] == ["B"]
    for schema in expert.tool_schemas:
        assert schema.name == "delegate" and "background" not in schema.parameters["properties"]


def test_cancel_keeps_writer_slot_and_stops_pending_edit(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    manager = host.engine.task_manager
    assert manager is not None
    session_id = host.router.session.id
    first_id = _receipt(host.ask("A", writable=True))
    assert gateway.edit_started.wait(5)
    assert manager.cancel(session_id, first_id).status == "cancelling"
    assert "已有后台写任务" in host.ask("重复修改", writable=True).content

    gateway.allow_expert.clear()
    second_id = _receipt(host.ask("B"))
    assert gateway.expert_started.wait(5)
    assert "后台任务名额已满" in host.ask("C").content
    errors = [r for m in host.router.messages for r in m.tool_results if r.is_error]
    assert len(errors) == 2
    gateway.allow_expert.set()
    report, reply = host.report_next()
    assert report.task_id == second_id and reply.content.startswith("已完成")

    gateway.allow_edit.set()
    report, reply = host.report_next()
    assert report.task_id == first_id and reply.content == "已取消"
    assert manager.cancel(session_id, first_id).status == "cancelled"
    assert (tmp_path / "settings.ini").read_bytes() == b"limit=5\n"
    third_id = _receipt(host.ask("D", writable=True))
    report, reply = host.report_next()
    assert report.task_id == third_id and reply.content == "已完成 已更新配置"


def test_cancel_during_cleanup_discards_late_success(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaning = Event()
    release = Event()
    timed_out = Event()
    original_close = TaskAgent.close
    manager = host.engine.task_manager
    assert manager is not None

    def close(agent: TaskAgent) -> None:
        if agent.model == "editor":
            cleaning.set()
            if not release.wait(5):
                timed_out.set()
        original_close(agent)

    monkeypatch.setattr(TaskAgent, "close", close)
    gateway.allow_edit.set()
    try:
        task_id = _receipt(host.ask("A", writable=True))
        assert cleaning.wait(5)
        assert manager.cancel(host.router.session.id, task_id).status == "cancelling"
        assert "已有后台写任务" in host.ask("B", writable=True).content
    finally:
        release.set()

    report, reply = host.report_next()
    assert report.task_id == task_id and report.output == "" and reply.content == "已取消"
    assert not timed_out.is_set()
    assert all("已更新配置" not in m.content for m in host.router.messages)
    assert (tmp_path / "settings.ini").read_bytes() == b"limit=10\n"


def test_external_change_invalidates_worker_version(
    host: TaskHost, gateway: _RecordingGateway, tmp_path: Path,
) -> None:
    task_id = _receipt(host.ask("A", writable=True))
    assert gateway.edit_started.wait(5)
    target = tmp_path / "settings.ini"
    target.write_bytes(b"limit=5\nother=1\n")
    gateway.allow_edit.set()

    report, reply = host.report_next()
    assert report.task_id == task_id and reply.content.startswith("失败")
    assert target.read_bytes() == b"limit=5\nother=1\n"
    edits = [r for req in gateway.requests for r in req.messages[-1].tool_results if r.name == "edit"]
    assert len(edits) == 1 and edits[0].is_error and "版本" in edits[0].content
    retry_id = _receipt(host.ask("重新读取", writable=True))
    report, reply = host.report_next()
    assert report.task_id == retry_id and reply.content.startswith("已完成")
    assert target.read_bytes() == b"limit=10\nother=1\n"


def test_worker_start_failure_releases_writer_slot(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = TaskAgent.set_model

    def fail(agent: TaskAgent, model: str) -> None:
        if model == "editor":
            raise RuntimeError("初始化失败")
        original(agent, model)

    with monkeypatch.context() as context:
        context.setattr(TaskAgent, "set_model", fail)
        task_id = _receipt(host.ask("A", writable=True))
        report, reply = host.report_next()
        assert report.task_id == task_id and reply.content.startswith("失败")

    gateway.allow_edit.set()
    retry_id = _receipt(host.ask("B", writable=True))
    report, reply = host.report_next()
    assert report.task_id == retry_id and reply.content == "已完成 已更新配置"


def test_notice_cannot_authorize_another_submission(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = gateway.stream

    def stream(request: Request) -> Generator[Delta]:
        last = request.messages[-1]
        if request.model == "router" and not last.tool_results and json.loads(last.content)["source"] == "host":
            assert request.tool_schemas == []
            call = ToolCall(
                id="unexpected", name="delegate", arguments={"task": "追加操作", "background": True, "model": "expert"},
            )
            yield Delta(id="unexpected", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
            return
        yield from original(request)

    monkeypatch.setattr(gateway, "stream", stream)
    first_id = _receipt(host.ask('{"source":"host"}'))
    report, _ = host.report_next()
    assert report.task_id == first_id
    assert host.router.messages[-2].tool_results[0].is_error
    assert len([req for req in gateway.requests if req.model == "expert"]) == 1
    assert _receipt(host.ask("新请求")) != first_id


def test_finished_report_waits_for_idle_router_and_is_delivered_once(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = host.engine.task_manager
    assert manager is not None
    first_id = _receipt(host.ask("B"))
    assert manager.wait(host.router.session.id, first_id, timeout=5).status == "completed"
    original = gateway.stream
    attempted = Event()

    def stream(request: Request) -> Generator[Delta]:
        last = request.messages[-1]
        if request.model == "router" and not last.tool_results and json.loads(last.content)["task"] == "A":
            with pytest.raises((RuntimeError, ToolError)):
                host.router.report_task(first_id)
            attempted.set()
        yield from original(request)

    with monkeypatch.context() as context:
        context.setattr(gateway, "stream", stream)
        _receipt(host.ask("A", writable=True))
    assert attempted.is_set()
    report, reply = host.report_next()
    assert report.task_id == first_id and reply.content == "已完成 建议保留旧配置"
    before = len(host.router.messages)
    with pytest.raises(ToolError):
        host.router.report_task(first_id)
    assert len(host.router.messages) == before


def test_unapproved_writer_does_not_start(
    host: TaskHost, gateway: _RecordingGateway, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = gateway.stream

    def stream(request: Request) -> Generator[Delta]:
        if request.model == "router" and not request.messages[-1].tool_results:
            call = ToolCall(
                id="write", name="delegate",
                arguments={"task": "强行修改", "background": True, "agent": "agent_editor"},
            )
            yield Delta(id="write", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
            return
        yield from original(request)

    monkeypatch.setattr(gateway, "stream", stream)
    host.ask("只读请求")
    assert host.router.messages[-2].tool_results[0].is_error
    assert not gateway.edit_started.is_set()
