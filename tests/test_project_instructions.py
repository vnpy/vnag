from collections.abc import Generator
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine, TaskManager
from vnag.gateway import BaseGateway
from vnag.instructions import ProjectInstructions
from vnag.object import Delta, ModelInfo, Profile, Request, Response, Session, ToolCall, Usage
from vnag.policy import PathPolicy
from vnag.window import WindowEngine


class _Gateway(BaseGateway):
    default_name: str = "project"
    default_setting: dict[str, Any] = {}

    def __init__(self) -> None:
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise AssertionError("预期使用流式请求")

    def list_models(self) -> list[ModelInfo]:
        return []

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        yield Delta(id="reply", content="ok", usage=Usage(input_tokens=150), finish_reason=FinishReason.STOP)


def _profile() -> Profile:
    return Profile(name="workspace", prompt="base", tools=[], compaction_threshold=100, compaction_turns=1)


@pytest.fixture
def agent(tmp_path: Path) -> Generator[TaskAgent]:
    with closing(AgentEngine(_Gateway(), home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path))) as engine:
        yield engine.create_agent(_profile())


def test_load_bytes_and_default_off(agent: TaskAgent, tmp_path: Path) -> None:
    data = "\ufeff项目约定\r\n".encode()
    path = tmp_path / "AGENTS.md"
    path.write_bytes(data)

    list(agent.stream("hello"))
    assert agent.session.project_source is None
    assert [m.content for m in agent.engine.gateway.requests[0].messages] == ["base", "hello"]

    snapshot = ProjectInstructions.load(agent, max_bytes=len(data))
    assert snapshot.text == "项目约定\r\n"
    assert "项目约定" not in repr(snapshot)
    assert snapshot.source.sha256 == hashlib.sha256(data).hexdigest()
    assert snapshot.source.size == len(data)
    assert agent.project_instructions is None

    for limit in (0, -1, True, len(data) - 1):
        with pytest.raises(ValueError):
            ProjectInstructions.load(agent, max_bytes=limit)

    assert Session(id="old", profile="p", name="n").project_source is None


@pytest.mark.parametrize(
    "data", [b"", b" \r\n", b"\xff", b"x" * 32_769],
    ids=["empty", "whitespace", "invalid-utf8", "over-limit"],
)
def test_invalid_project_file(agent: TaskAgent, tmp_path: Path, data: bytes) -> None:
    (tmp_path / "AGENTS.md").write_bytes(data)
    with pytest.raises(ValueError, match="AGENTS.md"):
        ProjectInstructions.load(agent)


def test_explicit_root_only(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("parent")
    root = tmp_path / "project"
    root.mkdir()
    home = root / "runtime"
    with closing(AgentEngine(_Gateway(), home_dir=home)) as engine:
        with pytest.raises(ValueError, match="PathPolicy"):
            ProjectInstructions.load(engine.create_agent(_profile()))
        agent = engine.create_agent(_profile(), path_policy=PathPolicy(root))
        with pytest.raises(FileNotFoundError):
            ProjectInstructions.load(agent)

        home.mkdir(exist_ok=True)
        (home / "AGENTS.md").write_text("private")
        with pytest.raises(PermissionError):
            ProjectInstructions.load(engine.create_agent(_profile(), path_policy=PathPolicy(home)))

        path = root / "AGENTS.md"
        path.mkdir()
        with pytest.raises(ValueError):
            ProjectInstructions.load(agent)
        path.rmdir()

        if hasattr(os, "mkfifo"):
            os.mkfifo(path)
            with pytest.raises(ValueError):
                ProjectInstructions.load(agent)


def test_project_symlink_even_with_read_allowlist(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    policy = PathPolicy(root, read_allowlist=[tmp_path])
    with closing(AgentEngine(_Gateway(), home_dir=tmp_path / "home", path_policy=policy)) as engine:
        agent = engine.create_agent(_profile())
        link = root / "AGENTS.md"
        for target in (tmp_path / "outside", root / "inside"):
            target.write_text("deny")
            try:
                link.symlink_to(target)
            except OSError:
                pytest.skip("当前系统禁止创建符号链接")
            assert policy.resolve(link) == target.resolve()
            with pytest.raises(ValueError):
                ProjectInstructions.load(agent)
            link.unlink()


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
def test_snapshot_survives_compaction_fork_and_restore(tmp_path: Path, engine_type: type[AgentEngine]) -> None:
    work = tmp_path / "work"
    work.mkdir()
    path = work / "AGENTS.md"
    path.write_text("first-marker")
    home = tmp_path / "runtime"
    policy = PathPolicy(work)
    gateway = _Gateway()
    with closing(engine_type(gateway, home_dir=home, path_policy=policy)) as engine:
        engine.init()
        profile = _profile()
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True)
        agent.set_model("mock")

        initial_epoch = agent.session.history_epoch
        tracer = agent.tracer
        snapshot = ProjectInstructions.load(agent)
        agent.bind_project_instructions(snapshot)
        revision = agent.storage_revision
        agent.bind_project_instructions(snapshot)
        assert agent.session.history_epoch == initial_epoch + 1
        assert agent.storage_revision == revision
        assert agent.project_instructions is snapshot
        assert not tracer.include_content and not agent.log_content

        # 文件被修改后，首轮、压缩和标题生成仍使用各自原有的消息边界。
        path.write_text("second-marker")
        with closing(agent.stream("one")) as stream:
            next(stream)
            with pytest.raises(RuntimeError, match="忙"):
                agent.bind_project_instructions(None)
            list(stream)
        agent.invoke("two")
        assert agent.generate_title() == "ok"
        assert [r.model_dump_json().count("first-marker") for r in gateway.requests] == [1, 0, 1, 0]
        assert all("second-marker" not in r.model_dump_json() for r in gateway.requests)
        main = gateway.requests[2].messages
        assert [m.role for m in main] == [Role.SYSTEM, Role.USER, Role.USER, Role.USER]
        assert main[0].content == profile.prompt == "base" and "first-marker" in main[1].content
        assert main[2].content.startswith("[vnag:session_summary]") and main[3].content == "two"
        assert agent.round_prompt == "two"

        exported = engine.export_session(agent.id)
        assert exported.project_source == snapshot.source
        assert len(exported.messages) == 5 and exported.offset == 3
        assert "first-marker" not in exported.model_dump_json()
        assert engine.get_agent(agent.id) is agent

        assert agent.fork().project_instructions is snapshot
        other = agent.fork(path_policy=PathPolicy(tmp_path))
        assert other.session.project_source is other.project_instructions is None
        with pytest.raises(ValueError, match="工作目录"):
            other.bind_project_instructions(snapshot, replace=True)
        other.invoke("independent")
        assert "first-marker" not in gateway.requests[-1].model_dump_json()
        session_id = agent.id

    logs = list((home / "log").rglob("*.log"))
    assert logs and all(b"first-marker" not in log.read_bytes() for log in logs)

    with closing(engine_type(gateway, home_dir=home, path_policy=policy)) as engine:
        engine.init()
        restored = engine.get_agent(session_id)
        assert restored and restored.project_instructions is None

        request_count = len(gateway.requests)
        with pytest.raises(ValueError, match="AGENTS.md"):
            restored.invoke("no grant")
        with pytest.raises(ValueError, match="AGENTS.md"):
            restored.compact()
        assert len(gateway.requests) == request_count
        assert restored.fork().session.project_source == snapshot.source
        assert restored.message_count == 5

        updated = ProjectInstructions.load(restored)
        with pytest.raises(ValueError, match="变更"):
            restored.bind_project_instructions(updated)

        epoch = restored.session.history_epoch
        restored.bind_project_instructions(snapshot)
        assert restored.session.history_epoch == epoch
        assert restored.fork().project_instructions is snapshot

        restored.bind_project_instructions(updated, replace=True)
        assert restored.session.history_epoch == epoch + 1
        restored.invoke("updated")
        assert gateway.requests[-1].model_dump_json().count("second-marker") == 1

        restored.bind_project_instructions(None)
        restored.invoke("off")
        assert "second-marker" not in gateway.requests[-1].model_dump_json()
        assert engine.export_session(session_id).project_source is None


def test_bind_rollback(agent: TaskAgent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("approved")
    old = ProjectInstructions.load(agent)
    agent.bind_project_instructions(old)
    agent.invoke("one")
    epoch = agent.session.history_epoch
    path.write_text("changed")

    def fail() -> None:
        raise RuntimeError("conflict")

    monkeypatch.setattr(agent, "save_session", fail)
    with pytest.raises(RuntimeError, match="conflict"):
        agent.bind_project_instructions(ProjectInstructions.load(agent), replace=True)
    assert agent.project_instructions is old and agent.session.project_source == old.source
    assert agent.session.history_epoch == epoch and agent._last_input_tokens() == 150

    # 保存失败后必须释放会话锁，同一快照可以重新授权且不必写库。
    agent.bind_project_instructions(old)
    assert agent.session.history_epoch == epoch


def test_retry_uses_frozen_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("approved")
    gateway = _Gateway()
    stream = gateway.stream

    def retry(request: Request) -> Generator[Delta]:
        if not gateway.requests:
            gateway.requests.append(request.model_copy(deep=True))
            path.write_text("changed")
            raise TimeoutError("upstream timeout")
        yield from stream(request)

    monkeypatch.setattr("vnag.agent.compute_retry_delay", lambda *args, **kwargs: 0)
    monkeypatch.setattr(gateway, "stream", retry)
    with closing(AgentEngine(gateway, home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path))) as engine:
        agent = engine.create_agent(_profile())
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        agent.invoke("go")
        first, retry_request = gateway.requests
        assert first == retry_request and first.model_dump_json().count("approved") == 1


def test_project_budget_and_ratio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("m" * 2000)
    gateway = _Gateway()
    info = ModelInfo(id="mock", context_window=2000)
    monkeypatch.setattr(gateway, "get_model_info", lambda model: info)
    with closing(AgentEngine(gateway, home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path))) as engine:
        profile = _profile()
        profile.max_tokens = 100
        profile.compaction_threshold = 0
        profile.compaction_ratio = 0.40
        engine.init()
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True)
        agent.set_model("mock")
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        agent.invoke("first")
        # 第二轮本身达到尾部保留预算，只有计入项目块才会跨过 800 token 触发线。
        agent.invoke("n" * 1300)
        assert agent.session.summary == "ok" and len(gateway.requests) == 3
        info.context_window = 500
        before = agent.session.model_dump_json()
        with pytest.raises(ValueError, match="模型窗口"):
            agent.invoke("too small")
        assert agent.session.model_dump_json() == engine.export_session(agent.id).model_dump_json() == before
        assert len(gateway.requests) == 3


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("switch", [False, True])
def test_delegate_snapshot_and_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, background: bool, switch: bool,
) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("parent-marker")
    gateway = _Gateway()
    manager = TaskManager()

    def dispatch(request: Request) -> Generator[Delta]:
        gateway.requests.append(request)
        if request.messages[-1].content == "/ask-all delegate please":
            path.write_text("changed-on-disk")
            arguments: dict[str, object] = {"task": "/dev-flow child"}
            if switch:
                arguments["model"] = "other"
            if background:
                arguments["background"] = True
            call = ToolCall(id="call", name="delegate", arguments=arguments)
            yield Delta(id="delegate", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
        else:
            yield Delta(id="reply", content="done", finish_reason=FinishReason.STOP)

    monkeypatch.setattr(gateway, "stream", dispatch)
    with closing(AgentEngine(
        gateway, home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path), task_manager=manager,
    )) as engine:
        engine.init()
        profile = Profile(name="test", prompt="base", tools=["delegate", "write"], use_skills=True)
        agent = engine.create_agent(profile)
        agent.set_model("parent")
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        agent.invoke("/ask-all delegate please", user_input=True)
        assert "# 技能: ask-all" in gateway.requests[0].messages[2].content
        result, = next(m.tool_results for m in agent.messages if m.tool_results)
        if switch:
            assert result.is_error and "AGENTS.md" in result.content
            assert not manager.list_tasks(agent.id)
        else:
            assert not result.is_error
            if background:
                assert manager.wait(agent.id, json.loads(result.content)["task_id"], timeout=5).output == "done"
            child, = [r for r in gateway.requests if r.messages[-1].content == "/dev-flow child"]
            assert "# 技能:" not in child.model_dump_json()
            assert "write" not in {tool.name for tool in child.tool_schemas}
        assert len(gateway.requests) == (2 if switch else 3)
        for request in gateway.requests:
            assert request.model == "parent"
            assert request.model_dump_json().count("parent-marker") == 1
            assert "changed-on-disk" not in request.model_dump_json()


def test_source_and_text_cannot_be_recombined(agent: TaskAgent, tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_bytes(b"\xef\xbb\xbfversion-one")
    snapshot = ProjectInstructions.load(agent)
    with pytest.raises(TypeError):
        replace(snapshot, text="unapproved")
    with pytest.raises(TypeError):
        ProjectInstructions(snapshot.source, "unapproved")
    assert snapshot.text == "version-one"


def test_cold_fork_without_policy_and_usage_after_replace(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("old")
    home = tmp_path / "runtime"
    with closing(AgentEngine(_Gateway(), home_dir=home)) as engine:
        engine.init()
        profile = _profile()
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(tmp_path))
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        agent.invoke("first")
        path.write_text("new")
        agent.bind_project_instructions(ProjectInstructions.load(agent), replace=True)
        session_id = agent.id

    gateway = _Gateway()
    with closing(AgentEngine(gateway, home_dir=home)) as engine:
        engine.init()
        child = engine.fork_agent(session_id)
        assert child.session.project_source is not None
        with pytest.raises(ValueError, match="AGENTS.md"):
            child.invoke("no trust")
        assert not gateway.requests

    with closing(AgentEngine(gateway, home_dir=home, path_policy=PathPolicy(tmp_path))) as engine:
        engine.init()
        restored = engine.get_agent(session_id)
        assert restored
        restored.bind_project_instructions(ProjectInstructions.load(restored))
        restored.invoke("second")
        assert len(gateway.requests) == 1 and not restored.session.summary


def test_revoke_waits_for_background_work(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("trusted")
    manager = TaskManager()
    release = Event()

    def blocked(cancel: Event) -> str:
        assert release.wait(timeout=5)
        return "done"

    with closing(AgentEngine(
        _Gateway(), home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path), task_manager=manager,
    )) as engine:
        agent = engine.create_agent(_profile())
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        job = manager.submit(agent.id, blocked, workspace=tmp_path, writable=False)
        try:
            with pytest.raises(RuntimeError, match="后台任务"):
                agent.bind_project_instructions(None)
            assert agent.project_instructions is not None
        finally:
            release.set()
        assert manager.wait(agent.id, job.task_id, timeout=5).status == "completed"
        agent.bind_project_instructions(None)
        assert agent.project_instructions is None


def test_marker_and_steer_survive_overflow_and_manual_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "AGENTS.md").write_text("stable-marker")
    gateway = _Gateway()
    stream = gateway.stream

    def overflow_once(request: Request) -> Generator[Delta]:
        if len(gateway.requests) == 1:
            gateway.requests.append(request.model_copy(deep=True))
            raise RuntimeError("context_length_exceeded")
        yield from stream(request)

    monkeypatch.setattr(gateway, "stream", overflow_once)
    with closing(AgentEngine(gateway, home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path))) as engine:
        profile = _profile()
        profile.compaction_threshold = 0
        agent = engine.create_agent(profile)
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        agent.invoke("first")
        with closing(agent.stream("second")) as output:
            for delta in output:
                if delta.content and len(gateway.requests) == 4:
                    assert agent.steer("redirect")
        assert [r.model_dump_json().count("stable-marker") for r in gateway.requests] == [1, 1, 0, 1, 1]
        assert gateway.requests[-1].messages[-1].content == "redirect"
        assert agent.compact() == (True, None)
        assert "stable-marker" not in gateway.requests[-1].model_dump_json()
        agent.invoke("after")
        assert gateway.requests[-1].model_dump_json().count("stable-marker") == 1


@pytest.mark.parametrize("free,roles", [(True, False), (False, True), (True, True), (False, False)])
def test_project_delegate_directory(tmp_path: Path, *, free: bool, roles: bool) -> None:
    from vnag.agent import AgentTool

    (tmp_path / "AGENTS.md").write_text("rule")
    gateway = _Gateway()
    with closing(AgentEngine(
        gateway, home_dir=tmp_path / "home", path_policy=PathPolicy(tmp_path), task_manager=TaskManager(),
    )) as engine:
        engine.init()
        other = _Gateway()
        engine.add_gateway("other", other)
        tools = ["list_models", "agent_default", "agent_wrong"]
        if free:
            tools.append("delegate")
        if roles:
            tools.append("agent_same")
        for name, model, route in (("default", "m", None), ("wrong", "x", "other"), ("same", "m", "other")):
            engine.register_tool(AgentTool(engine, _profile(), model, name=name, gateway_name=route))

        profile = Profile(name="parent", prompt="test", tools=tools)
        parent = engine.create_agent(profile, gateway_name="other", save=False)
        parent.set_model("m")
        parent.invoke("before")
        baseline = other.requests[-1].tool_schemas
        original = next(item for item in baseline if item.name == "delegate")
        assert "agent_default" in original.parameters["properties"]["agent"]["enum"]
        assert ({"gateway", "model"} <= original.parameters["properties"].keys()) == free
        parent.bind_project_instructions(ProjectInstructions.load(parent))
        parent.invoke("bound")
        schemas = other.requests[-1].tool_schemas
        expected = ["list_models", "delegate"] if roles or free else ["list_models"]
        assert [item.name for item in schemas] == expected
        if roles or free:
            schema = schemas[-1]
            assert "AGENTS.md" in schema.description
            properties = schema.parameters["properties"]
            assert not properties.keys() & {"gateway", "model"}
            assert "background" in properties
            assert ("reasoning_effort" in properties) == free
            assert properties.get("agent", {}).get("enum", []) == (["agent_same"] if roles else [])

        parent.bind_project_instructions(None)
        parent.invoke("after")
        assert [s.model_dump_json() for s in other.requests[-1].tool_schemas] == [s.model_dump_json() for s in baseline]


def test_project_model_discovery_and_execution_guard(agent: TaskAgent, tmp_path: Path) -> None:
    from vnag.object import ToolError
    from vnag.tools.subagent_tools import SubagentContext, list_models, use_subagent_context

    (tmp_path / "AGENTS.md").write_text("rule")
    route = (agent.engine.default_gateway_name, "m")
    context = SubagentContext(agent.engine, agent.profile, *route)
    with use_subagent_context(context):
        assert "AGENTS.md" not in str(list_models.execute({}))

    bound = replace(context, project=ProjectInstructions.load(agent), project_route=route)
    with use_subagent_context(bound):
        assert "AGENTS.md" in str(list_models.execute({}))
        assert "AGENTS.md" in str(list_models.execute({"gateway": route[0]}))

    bound.check_project_target()
    with pytest.raises(ToolError, match="未授权"):
        replace(bound, parent_model="different").check_project_target()
    with pytest.raises(ToolError, match="未授权"):
        replace(bound, parent_gateway_name="different").check_project_target()
    with pytest.raises(ToolError, match="工作目录"):
        replace(bound, parent_path_policy=PathPolicy(tmp_path.parent)).check_project_target()
