from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from queue import Queue
from threading import Event, Lock
from typing import Any, Final, cast
from uuid import UUID

import pytest

from vnag.agent import AgentTool, TaskAgent, ToolApproveCallback
from vnag.host.tasks import background_approval, handle_task_command, task_notice_text
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine, TaskManager, TaskReport
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, ToolError, ToolResult
from vnag.policy import PathPolicy
from vnag.profile import SHELL_TOOL


_WAIT_SECONDS: Final[int] = 5
_TASK_TOOLS: Final[tuple[str, ...]] = ("task_status", "task_cancel", "task_wait")


class _Gateway(BaseGateway):
    default_name = "offline"

    def __init__(self, **handlers: Callable[[Request], Delta]) -> None:
        self.handlers = handlers
        self.requests: list[Request] = []
        self.lock = Lock()

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def list_models(self) -> list[ModelInfo]:
        return []

    def stream(self, request: Request) -> Generator[Delta]:
        with self.lock:
            self.requests.append(request.model_copy(deep=True))
        yield self.handlers[request.model](request)

    def write_log(self, text: str) -> None:
        pass


def _call(name: str, *, call_id: str | None = None, **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id or name, name=name, arguments=arguments)


def _calls(*calls: ToolCall) -> Delta:
    return Delta(id="calls", tool_calls=list(calls), finish_reason=FinishReason.TOOL_CALLS)


def _done(content: str = "本轮完成") -> Delta:
    return Delta(id="stop", content=content, finish_reason=FinishReason.STOP)


def _last_results(agent: TaskAgent) -> list[ToolResult]:
    return next(message.tool_results for message in reversed(agent.messages) if message.tool_results)


def _result_json(result: ToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    data: dict[str, Any] = json.loads(result.content)
    return data


def test_host_task_commands_require_an_unambiguous_session_local_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = iter(UUID(hex="abcd1234" + str(i) * 24) for i in range(3))
    monkeypatch.setattr("vnag.task.uuid4", lambda: next(ids))
    manager = TaskManager()
    release = Event()

    def blocked(cancelled: Event) -> str:
        assert release.wait(_WAIT_SECONDS)
        return "迟到结果"

    with closing(AgentEngine(_Gateway(), home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        agent = engine.create_agent(Profile(name="test", prompt="test", tools=[]))
        assert "暂无" in (handle_task_command(agent, "/tasks") or "")
        assert handle_task_command(agent, "/tasks-more") is None
        assert handle_task_command(agent, "/cancel\nabcd1234") is None
        assert "请输入" in (handle_task_command(agent, "/cancel") or "")
        assert "请输入" in (handle_task_command(agent, "/tasks abcd123") or "")
        manager.submit("other", lambda _: "other", workspace=tmp_path, writable=False)
        first = manager.submit(
            agent.id, lambda _: "正文\x1b token=hidden " + "x" * 5000,
            workspace=tmp_path, writable=False, target="audit\nmodel",
        )
        report = manager.wait(agent.id, first.task_id, timeout=_WAIT_SECONDS)
        assert "正文" not in task_notice_text(report)
        assert "audit model" in (handle_task_command(agent, "/tasks") or "")
        output = handle_task_command(agent, "/tasks ABCD1234") or ""
        assert "正文" in output and "hidden" not in output and "\x1b" not in output
        assert len(output.split("\n", 1)[1]) == 4096 and output.endswith("...")
        second = manager.submit(agent.id, blocked, workspace=tmp_path, writable=False)
        try:
            listing = handle_task_command(agent, "/tasks") or ""
            assert listing.index(second.task_id) < listing.index(first.task_id)
            assert "正文" not in listing and "other" not in listing
            assert "多个" in (handle_task_command(agent, "/cancel abcd1234") or "")
            assert manager.status(agent.id, second.task_id).status == "running"
            assert "取消中" in (handle_task_command(agent, f"/cancel {second.task_id}") or "")
        finally:
            release.set()
        assert manager.wait(agent.id, second.task_id, timeout=_WAIT_SECONDS).status == "cancelled"


def test_host_background_approval_honours_workspace_and_denials_without_interaction(tmp_path: Path) -> None:
    with closing(AgentEngine(_Gateway(), home_dir=tmp_path / "home", mcp_configs={})) as engine:
        engine.init()
        agent = engine.create_agent(Profile(name="test", prompt="test", tools=[]), path_policy=PathPolicy(tmp_path))
        assert handle_task_command(agent, "/tasks") is None
        edits = background_approval(agent, permission_mode="auto_edits", cwd=tmp_path)
        assert edits(_call("write"))
        with pytest.raises(ToolError, match="交互审批"):
            edits(_call(SHELL_TOOL))
        other = background_approval(agent, permission_mode="auto_edits", cwd=tmp_path / "home")
        with pytest.raises(ToolError, match="交互审批"):
            other(_call("write"))
        full = background_approval(agent, permission_mode="full_auto", cwd=tmp_path, denied_tools=frozenset({"write"}))
        assert not full(_call("write")) and full(_call(SHELL_TOOL))
        with pytest.raises(ToolError, match="提问"):
            full(_call("ask_user"))


def test_invalid_background_approval_rejected_before_task_submission(tmp_path: Path) -> None:
    async def approval(call: ToolCall) -> bool:
        raise AssertionError

    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        return _calls(_call("delegate", task="测试审批", model="worker", background=True))

    manager = TaskManager()
    gateway = _Gateway(router=router)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate"]))
        parent.set_model("router")
        parent.background_approval = lambda: cast(ToolApproveCallback, approval)
        parent.invoke("测试")
        result, = _last_results(parent)
        assert result.is_error and "同步回调" in result.content
        assert not manager.list_tasks(parent.id)


def test_background_consultation_allows_new_turn_and_separate_notice(tmp_path: Path) -> None:
    worker_started, release_worker = Event(), Event()
    parent_busy, release_parent = Event(), Event()
    notices: Queue[TaskReport] = Queue()

    def router(request: Request) -> Delta:
        message = request.messages[-1]
        if message.content == "先启动后台分析":
            return _calls(_call("delegate", call_id="original", task="独立分析", model="worker", background=True))
        if message.content == "繁忙的主会话":
            parent_busy.set()
            assert release_parent.wait(_WAIT_SECONDS)
        if message.content.startswith("{"):
            assert not request.tool_schemas
            return _done("已收到通知")
        return _done()

    def worker(request: Request) -> Delta:
        worker_started.set()
        assert release_worker.wait(_WAIT_SECONDS)
        return _done("后台结果")

    manager = TaskManager(on_complete=notices.put)
    gateway = _Gateway(router=router, worker=worker)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate", "write", *_TASK_TOOLS]))
        parent.set_model("router")
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                parent.invoke("先记录主会话私有内容")
                parent.invoke("先启动后台分析")
                receipt, = _last_results(parent)
                submitted = _result_json(receipt)
                task_id = submitted["task_id"]
                assert (receipt.id, receipt.name) == ("original", "delegate")
                assert submitted == {"task_id": task_id, "status": "running"}
                assert worker_started.wait(_WAIT_SECONDS)
                pending = pool.submit(parent.invoke, "繁忙的主会话")
                assert parent_busy.wait(_WAIT_SECONDS)
                release_worker.set()
                completed = notices.get(timeout=_WAIT_SECONDS)
                assert (completed.session_id, completed.task_id, completed.status, completed.output) == (
                    parent.id, task_id, "completed", "后台结果",
                )
                with pytest.raises(RuntimeError):
                    parent.report_task(task_id)
            finally:
                release_worker.set()
                release_parent.set()
        assert pending.result().content == "本轮完成"

        assert parent.report_task(task_id).content == "已收到通知"
        notice_request = gateway.requests[-1]
        assert json.loads(notice_request.messages[-1].content) == {
            "source": "host", "task_id": task_id, "status": "completed", "output": "后台结果",
        }
        with pytest.raises(ToolError):
            parent.report_task(task_id)
        assert gateway.requests[-1] is notice_request
        assert _last_results(parent) == [receipt]

    [worker_request] = [request for request in gateway.requests if request.model == "worker"]
    assert [message.content for message in worker_request.messages if message.role == Role.USER] == ["独立分析"]
    assert {schema.name for schema in worker_request.tool_schemas} == {"delegate"}
    assert "background" not in worker_request.tool_schemas[0].parameters["properties"]


@pytest.mark.parametrize(
    ("use_manager", "flags", "should_run"),
    [(False, {"background": True}, False), (True, {}, True), (True, {"background": False}, True)],
    ids=["disabled", "foreground-default", "foreground-explicit"],
)
def test_background_is_opt_in_and_foreground_returns_result(
    tmp_path: Path, *, use_manager: bool, flags: dict[str, bool], should_run: bool,
) -> None:
    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        arguments = {"task": "分析", "model": "worker", **flags}
        return _calls(ToolCall(id="delegate", name="delegate", arguments=arguments))

    notices: Queue[TaskReport] = Queue()
    manager = TaskManager(on_complete=notices.put) if use_manager else None
    gateway = _Gateway(router=router, worker=lambda _: _done("前台任务结果"))
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate", *_TASK_TOOLS]))
        parent.set_model("router")
        parent.invoke("委派")
        [result] = _last_results(parent)
    schemas = {schema.name: schema for schema in gateway.requests[0].tool_schemas}
    assert ("background" in schemas["delegate"].parameters["properties"]) is use_manager
    assert set(schemas) == ({"delegate", *_TASK_TOOLS} if use_manager else {"delegate"})
    assert any(request.model == "worker" for request in gateway.requests) is should_run
    assert result.is_error is not should_run
    if should_run:
        assert result.content == "前台任务结果"
    assert notices.empty()


def test_background_fixed_role_validates_target_and_uses_actual_target_approval(tmp_path: Path) -> None:
    def router(request: Request) -> Delta:
        message = request.messages[-1]
        if message.tool_results:
            return _done()
        if message.content.startswith("{"):
            return _calls(ToolCall.model_validate_json(message.content))
        return _calls(
            _call("delegate", call_id="unauthorized", task="未知角色", agent="agent_unknown", background=True),
            _call("delegate", call_id="free", task="无咨询权", background=True),
            _call("delegate", call_id="override", task="改路由", agent="agent_worker", model="other", background=True),
            _call("delegate", call_id="type", task="字符串", agent="agent_worker", background="true"),
            _call("delegate", call_id="deny", task="拒绝", agent="agent_worker", background=True),
            _call("delegate", call_id="allow", task="授权", agent="agent_worker", background=True),
        )

    approvals: list[ToolCall] = []
    notices: Queue[TaskReport] = Queue()

    def approve(call: ToolCall) -> bool:
        approvals.append(call)
        return call.id != "deny"

    manager = TaskManager(on_complete=notices.put)
    gateway = _Gateway(router=router, worker=lambda _: _done("固定角色结果"))
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        worker = AgentTool(engine, Profile(name="角色", prompt="角色上下文", tools=[]), model="worker", name="worker")
        engine.register_tool(worker)
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=[worker.name]), approve=approve)
        parent.set_model("router")
        parent.invoke("按角色委派")
        results = _last_results(parent)
        submitted = _result_json(results[-1])
        terminal = notices.get(timeout=_WAIT_SECONDS)
        assert (terminal.task_id, terminal.output) == (submitted["task_id"], "固定角色结果")
        # 拥有任务不等于拥有由模型调用的管理工具权限。
        parent.invoke(_call("task_status", task_id=terminal.task_id).model_dump_json())
        assert _last_results(parent)[0].is_error

    assert [(result.id, result.name, result.is_error) for result in results] == [
        (call_id, "delegate", call_id != "allow")
        for call_id in ("unauthorized", "free", "override", "type", "deny", "allow")
    ]
    assert [(call.id, call.name, call.arguments) for call in approvals] == [
        ("deny", worker.name, {"task": "拒绝", "background": True}),
        ("allow", worker.name, {"task": "授权", "background": True}),
    ]
    [schema] = gateway.requests[0].tool_schemas
    assert schema.name == "delegate"
    assert set(schema.parameters["properties"]) == {"agent", "task", "background"}
    [worker_request] = [request for request in gateway.requests if request.model == "worker"]
    assert worker_request.messages[-1].content == "授权"
    assert notices.empty()


def test_task_management_is_session_scoped_and_wait_cancellation_is_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_started, release_worker = Event(), Event()
    notices: Queue[TaskReport] = Queue()

    def router(request: Request) -> Delta:
        message = request.messages[-1]
        if message.tool_results:
            return _done()
        if message.content == "提交":
            return _calls(_call("delegate", task="后台", model="worker", background=True))
        return _calls(ToolCall.model_validate_json(message.content))

    def worker(request: Request) -> Delta:
        worker_started.set()
        assert release_worker.wait(_WAIT_SECONDS)
        return _done("迟到结果")

    manager = TaskManager(on_complete=notices.put)
    gateway = _Gateway(router=router, worker=worker)
    wait_started = Event()
    wait = manager.wait

    def observe_wait(
        session_id: str, task_id: str, *, timeout: float = 30, aborted_check: Callable[[], bool] | None = None,
    ) -> TaskReport:
        if timeout == 60:
            wait_started.set()
        return wait(session_id, task_id, timeout=timeout, aborted_check=aborted_check)

    monkeypatch.setattr(manager, "wait", observe_wait)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate", *_TASK_TOOLS]))
        parent.set_model("router")
        try:
            parent.invoke("提交")
            task_id = _result_json(_last_results(parent)[0])["task_id"]
            assert worker_started.wait(_WAIT_SECONDS)
            fork = parent.fork(save=False)
            fork.invoke(_call("task_status", task_id=task_id).model_dump_json())
            assert _last_results(fork)[0].is_error
            fork.invoke(_call("task_cancel", task_id=task_id).model_dump_json())
            assert _last_results(fork)[0].is_error

            parent.invoke(_call("task_wait", task_id=task_id, timeout=0).model_dump_json())
            assert _result_json(_last_results(parent)[0])["status"] == "running"
            for timeout in (True, "0", -1, 61):
                parent.invoke(_call("task_wait", task_id=task_id, timeout=timeout).model_dump_json())
                assert _last_results(parent)[0].is_error
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(parent.invoke, _call("task_wait", task_id=task_id, timeout=60).model_dump_json())
                assert wait_started.wait(_WAIT_SECONDS)
                parent.abort_stream()
                waiting.result(timeout=_WAIT_SECONDS)
            assert manager.status(parent.id, task_id).status == "running"
            parent.invoke(_call("task_cancel", task_id=task_id).model_dump_json())
            assert _result_json(_last_results(parent)[0])["status"] == "cancelling"
        finally:
            release_worker.set()
        report = notices.get(timeout=_WAIT_SECONDS)
        assert (report.task_id, report.status, report.output) == (task_id, "cancelled", "")
        parent.invoke(_call("task_status", task_id=task_id).model_dump_json())
        assert _result_json(_last_results(parent)[0])["status"] == "cancelled"


def test_background_child_cannot_create_background_tasks_or_use_management_tools(tmp_path: Path) -> None:
    notices: Queue[TaskReport] = Queue()

    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        return _calls(_call("delegate", task="交给角色", agent="agent_worker", background=True))

    def worker(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done("子会话完成")
        return _calls(
            _call("delegate", task="越权后台", background=True),
            _call("task_status", task_id="other-task"),
        )

    manager = TaskManager(on_complete=notices.put)
    gateway = _Gateway(router=router, worker=worker)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        role = AgentTool(
            engine, Profile(name="角色", prompt="系统", tools=["delegate", *_TASK_TOOLS]), model="worker", name="worker",
        )
        engine.register_tool(role)
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=[role.name, *_TASK_TOOLS]))
        parent.set_model("router")
        parent.invoke("启动")
        assert notices.get(timeout=_WAIT_SECONDS).output == "子会话完成"

    first, second = [request for request in gateway.requests if request.model == "worker"]
    [schema] = first.tool_schemas
    assert schema.name == "delegate" and "background" not in schema.parameters["properties"]
    assert [result.is_error for result in second.messages[-1].tool_results] == [True, True]
    assert notices.empty()


def test_background_model_failure_is_a_terminal_task_result(tmp_path: Path) -> None:
    notices: Queue[TaskReport] = Queue()

    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        return _calls(_call("delegate", task="模拟失败", model="worker", background=True))

    manager = TaskManager(on_complete=notices.put)
    gateway = _Gateway(router=router, worker=lambda _: Delta(id="failure", finish_reason=FinishReason.ERROR))
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate"]))
        parent.set_model("router")
        assert parent.invoke("后台任务失败时主会话照常完成").content == "本轮完成"
        receipt, = _last_results(parent)
        task_id = _result_json(receipt)["task_id"]
        report = notices.get(timeout=_WAIT_SECONDS)
        assert (report.task_id, report.status) == (task_id, "failed")
        assert report.output and manager.status(parent.id, task_id) == report


def test_cancelled_writer_keeps_workspace_until_parallel_tools_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = [Event(), Event()]
    release = Event()
    cleanup: Queue[bool] = Queue()
    original = ThreadPoolExecutor.shutdown

    def shutdown(pool: ThreadPoolExecutor, wait: bool = True, *, cancel_futures: bool = False) -> None:
        if cancel_futures:
            cleanup.put(wait)
        original(pool, wait=wait, cancel_futures=cancel_futures)

    def writer(index: int) -> str:
        entered[index].set()
        assert release.wait(_WAIT_SECONDS)
        return "写入完成"

    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        return _calls(_call("delegate", task="并行写入", agent="agent_writer", background=True))

    def worker(request: Request) -> Delta:
        return _calls(_call("writer", index=0), _call("writer", index=1))

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", shutdown)
    manager = TaskManager()
    gateway = _Gateway(router=router, worker=worker)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()
        engine.register_tool(LocalTool(writer, concurrency_safe=True))
        engine.register_tool(AgentTool(engine, Profile(name="writer", prompt="角色", tools=["writer"]), "worker"))
        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["agent_writer"]))
        parent.set_model("router")
        try:
            parent.invoke("首次")
            task_id = _result_json(_last_results(parent)[0])["task_id"]
            assert all(event.wait(_WAIT_SECONDS) for event in entered)
            manager.cancel(parent.id, task_id)
            assert cleanup.get(timeout=_WAIT_SECONDS) is True
            parent.invoke("再次")
            denied, = _last_results(parent)
            assert denied.is_error and "已有后台写任务" in denied.content
            assert manager.status(parent.id, task_id).status == "cancelling"
        finally:
            release.set()
        assert manager.wait(parent.id, task_id, timeout=_WAIT_SECONDS).status == "cancelled"


def test_agent_released_during_approval_cannot_submit_afterwards(tmp_path: Path) -> None:
    def router(request: Request) -> Delta:
        if request.messages[-1].tool_results:
            return _done()
        return _calls(_call("delegate", task="旧任务", model="worker", background=True))

    notifications: Queue[TaskReport] = Queue()
    gateway = _Gateway(router=router, worker=lambda _: _done())
    manager = TaskManager(on_complete=notifications.put)
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={}, task_manager=manager)) as engine:
        engine.init()

        def approve(call: ToolCall) -> bool:
            return engine.release_agent(parent.id)

        parent = engine.create_agent(Profile(name="主任务", prompt="系统", tools=["delegate"]), approve=approve)
        parent.set_model("router")
        parent.invoke("关闭会话")
        assert _last_results(parent)[0].is_error
    assert notifications.empty()
    assert [request.model for request in gateway.requests] == ["router", "router"]
