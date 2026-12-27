from collections.abc import Generator
from pathlib import Path
import threading
from typing import Any

import pytest

from vnag import tracer as tracer_mod
from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import (
    AskPayload,
    get_ask_handler,
    set_ask_handler,
    use_ask_handler,
)
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    SessionMeta,
    ToolCall,
    Usage,
)
from vnag.storage import SESSION_INDEX_FILENAME
from vnag.tools import interaction_tools
from vnag.utility import write_text_atomic


class _ScriptGateway(BaseGateway):
    default_name: str = "Script"
    default_setting: dict[str, Any] = {}

    def __init__(self, handler: Any = None) -> None:
        super().__init__()
        self._handler: Any = handler
        self.logs: list[str] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def write_log(self, msg: str) -> None:
        self.logs.append(msg)

    def invoke(self, request: Request) -> Response:
        return Response(
            id="resp",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        if callable(self._handler):
            yield from self._handler(request)
            return
        yield Delta(id="resp", content="ok")
        yield Delta(
            id="resp",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="mock-model", provider="script", name="Mock")]


def _sinks_under(log_dir: Path) -> set[Path]:
    resolved_dir: Path = log_dir.resolve()
    with tracer_mod._tracer_lock:
        return {
            path
            for _, path in tracer_mod._file_sink_map
            if path.parent == resolved_dir
        }


def test_write_text_atomic_preserves_old_file_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target: Path = tmp_path / "data.json"
    write_text_atomic(target, '{"ok": true}')
    assert target.read_text(encoding="utf-8") == '{"ok": true}'

    def _boom(src: Any, dst: Any) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("vnag.utility.os.replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        write_text_atomic(target, '{"ok": false}')

    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]


def test_session_index_lazy_loading_rebuilds_and_handles_orphans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = tmp_path / "vnag_home"
    gw1 = _ScriptGateway()
    engine1 = AgentEngine(gw1, home_dir=home_dir)
    engine1.init()
    assert not (home_dir / "session").exists()

    profile = Profile(name="量化助手", prompt="系统提示词", tools=[])
    assert engine1.add_profile(profile) is True

    agent_a: TaskAgent = engine1.create_agent(profile, save=True)
    agent_a.rename("会话甲")
    agent_a.set_model("mock-model")
    assert agent_a.invoke("你好甲").content == "ok"

    agent_b: TaskAgent = engine1.create_agent(profile, save=True)
    agent_b.rename("会话乙")
    assert agent_b.invoke("你好乙").content == "ok"
    engine1.close()

    index_file: Path = home_dir / "session" / SESSION_INDEX_FILENAME
    assert index_file.is_file()

    # 额外塞入一个孤儿会话与一个损坏 JSON，不应阻断新引擎初始化
    orphan_session = Session(
        id="20200101_000000_000001",
        profile="已删除配置",
        name="孤儿会话",
        messages=[Message(role=Role.SYSTEM, content="sys")],
    )
    (home_dir / "session" / f"{orphan_session.id}.json").write_text(
        orphan_session.model_dump_json(indent=4),
        encoding="utf-8",
    )
    (home_dir / "session" / "broken.json").write_text("{not-json", encoding="utf-8")

    # 首次冷启动：只解析新增的孤儿与损坏文件，已索引且未变更的 agent_a / agent_b 零正文解析
    parsed_calls: list[bytes] = []
    orig_validate = Session.model_validate_json

    def _counting_validate(raw: Any, *args: Any, **kwargs: Any) -> Session:
        parsed_calls.append(raw)
        return orig_validate(raw, *args, **kwargs)

    monkeypatch.setattr(Session, "model_validate_json", staticmethod(_counting_validate))

    gw2 = _ScriptGateway()
    engine2 = AgentEngine(gw2, home_dir=home_dir)
    engine2.init()
    try:
        # 仅解析了新增的 orphan 与 broken，未解析已命中缓存的 agent_a / agent_b
        assert len(parsed_calls) == 2
        assert any("孤儿会话" in msg for msg in gw2.logs)
        assert any("损坏的会话文件" in msg for msg in gw2.logs)
        assert engine2._agents == {}
        assert _sinks_under(engine2.log_dir) == set()

        metas: list[SessionMeta] = engine2.list_session_metas()
        assert [m.id for m in metas] == sorted([agent_a.id, agent_b.id], reverse=True)
        persisted = engine2.list_persisted_sessions()
        assert {meta.id: stamp for meta, stamp in persisted} == {
            sid: (home_dir / "session" / f"{sid}.json").stat().st_mtime_ns for sid in (agent_a.id, agent_b.id)
        }
        for meta, _ in persisted:
            meta.name = "只修改快照"
        assert len(parsed_calls) == 2
        assert engine2.get_session_meta(agent_a.id) == SessionMeta(
            id=agent_a.id,
            profile="量化助手",
            name="会话甲",
            gateway_name="",
            model="mock-model",
            parent_id=None,
        )
        assert engine2.get_session_meta(orphan_session.id) is None

        # 按需加载单个会话：只解析目标 JSON 一次，且未发言不建日志 sink
        parsed_calls.clear()
        loaded_a: TaskAgent | None = engine2.get_agent(agent_a.id)
        assert loaded_a is not None
        assert len(parsed_calls) == 1
        assert agent_a.id in engine2._agents
        assert agent_b.id not in engine2._agents
        assert _sinks_under(engine2.log_dir) == set()

        # 删除尚未物化的会话 agent_b：无需解析正文即删除文件与索引
        parsed_calls.clear()
        assert engine2.delete_agent(agent_b.id) is True
        assert parsed_calls == []
        assert not (home_dir / "session" / f"{agent_b.id}.json").exists()
        assert [m.id for m in engine2.list_session_metas()] == [agent_a.id]

        # 再次重启：损坏 _index.json 时应自动全量重建并恢复剩余合法会话
        index_file.write_text("{corrupt", encoding="utf-8")
        gw3 = _ScriptGateway()
        engine3 = AgentEngine(gw3, home_dir=home_dir)
        engine3.init()
        try:
            assert [m.id for m in engine3.list_session_metas()] == [agent_a.id]
            all_agents: list[TaskAgent] = engine3.get_all_agents()
            assert [a.id for a in all_agents] == [agent_a.id]
        finally:
            engine3.close()
    finally:
        engine2.close()


def test_delete_last_session_removes_index_file(tmp_path: Path) -> None:
    home_dir: Path = tmp_path / "vnag_home"
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None

    agent: TaskAgent = engine.create_agent(profile, save=True)
    index_file: Path = home_dir / "session" / SESSION_INDEX_FILENAME
    assert index_file.is_file()

    assert engine.delete_agent(agent.id) is True
    assert not index_file.exists()
    engine.close()


def test_generate_title_strips_ascii_and_chinese_quotes(tmp_path: Path) -> None:
    replies: list[str] = ["“策略回测分析”", "‘实盘监控’", '"英文双引号"', "'单引号'"]
    idx: int = 0

    def _handler(request: Request) -> Generator[Delta]:
        nonlocal idx
        text: str = replies[idx]
        idx += 1
        yield Delta(id=f"t-{idx}", content=text)
        yield Delta(id=f"t-{idx}", finish_reason=FinishReason.STOP)

    engine = AgentEngine(_ScriptGateway(_handler), home_dir=tmp_path / "home")
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None
    agent: TaskAgent = engine.create_agent(profile, save=False)
    try:
        assert agent.generate_title() == "策略回测分析"
        assert agent.generate_title() == "实盘监控"
        assert agent.generate_title() == "英文双引号"
        assert agent.generate_title() == "单引号"
    finally:
        engine.close()


def test_use_ask_handler_context_isolation_and_precedence() -> None:
    old = get_ask_handler()
    try:
        set_ask_handler(lambda p: f"global:{p.question}")
        assert interaction_tools.ask_user("Q0") == "global:Q0"

        with use_ask_handler(lambda p: f"ctx1:{p.question}"):
            assert interaction_tools.ask_user("Q1") == "ctx1:Q1"
            with use_ask_handler(None):
                assert interaction_tools.ask_user("Q2") == "ask_user 在当前环境不可用：未配置交互处理器"
            assert interaction_tools.ask_user("Q3") == "ctx1:Q3"

        assert interaction_tools.ask_user("Q4") == "global:Q4"
    finally:
        set_ask_handler(old)


def test_task_agent_ask_handler_validation_fork_and_concurrent_isolation(
    tmp_path: Path,
) -> None:
    barrier = threading.Barrier(2)

    def _make_gateway() -> _ScriptGateway:
        def _handler(request: Request) -> Generator[Delta]:
            last_msg: Message = request.messages[-1]
            if last_msg.tool_results:
                answer: str = last_msg.tool_results[0].content
                yield Delta(id="r2", content=f"收到:{answer}")
                yield Delta(id="r2", finish_reason=FinishReason.STOP)
                return
            yield Delta(
                id="r1",
                tool_calls=[
                    ToolCall(
                        id="call_ask",
                        name="ask_user",
                        arguments={"question": f"问题:{last_msg.content}"},
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )

        return _ScriptGateway(_handler)

    engine = AgentEngine(_make_gateway(), home_dir=tmp_path / "home")
    engine.init()
    profile = Profile(
        name="交互助手",
        prompt="提问测试",
        tools=["ask_user"],
    )
    engine.add_profile(profile)

    # 非法或异步 ask_handler 在构造期 Fail-Loud
    async def _async_ask(payload: AskPayload) -> str:
        return payload.question

    with pytest.raises(TypeError, match="ask_handler"):
        engine.create_agent(profile, ask_handler="not-callable")  # type: ignore[arg-type]  # 故意传入非可调用值验证构造期类型校验
    with pytest.raises(TypeError, match="ask_handler"):
        engine.create_agent(profile, ask_handler=_async_ask)  # type: ignore[arg-type]  # 故意传入协程函数验证构造期拒绝异步回调

    def _ask_a(payload: AskPayload) -> str:
        barrier.wait(timeout=2.0)
        return f"A答:{payload.question}"

    def _ask_b(payload: AskPayload) -> str:
        barrier.wait(timeout=2.0)
        return f"B答:{payload.question}"

    old_global = get_ask_handler()
    set_ask_handler(lambda p: "GLOBAL_SHOULD_NOT_BE_CALLED")
    try:
        agent_a: TaskAgent = engine.create_agent(profile, save=True, ask_handler=_ask_a)
        agent_b: TaskAgent = engine.create_agent(profile, save=True, ask_handler=_ask_b)

        # fork() 继承会话级 ask_handler
        forked_a: TaskAgent = agent_a.fork(name="分支A")
        assert forked_a.ask_handler is _ask_a

        results: dict[str, str] = {}

        def _run(key: str, ag: TaskAgent, prompt: str) -> None:
            results[key] = ag.invoke(prompt).content

        t1 = threading.Thread(target=_run, args=("a", agent_a, "甲"))
        t2 = threading.Thread(target=_run, args=("b", agent_b, "乙"))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert results == {
            "a": "收到:A答:问题:甲",
            "b": "收到:B答:问题:乙",
        }
    finally:
        set_ask_handler(old_global)
        engine.close()


def test_tui_turn_runner_uses_session_ask_handler_without_mutating_global_handler(
    tmp_path: Path,
) -> None:
    from vnag.tui.worker import (
        AskUserRequested,
        InteractionGate,
        TuiTurnTracer,
        TurnFinished,
        TurnRunner,
    )

    def _handler(request: Request) -> Generator[Delta]:
        if request.messages[-1].tool_results:
            yield Delta(id="c2", content=f"TUI:{request.messages[-1].tool_results[0].content}")
            yield Delta(id="c2", finish_reason=FinishReason.STOP)
            return
        yield Delta(
            id="c1",
            tool_calls=[
                ToolCall(
                    id="ask1",
                    name="ask_user",
                    arguments={"question": "继续执行吗"},
                )
            ],
            finish_reason=FinishReason.TOOL_CALLS,
        )

    engine = AgentEngine(_ScriptGateway(_handler), home_dir=tmp_path / "cli_home")
    engine.init()
    profile = Profile(name="CLI助手", prompt="sys", tools=["ask_user"])
    agent = engine.create_agent(profile, save=False)

    sentinel_handler = lambda payload: "sentinel"  # noqa: E731
    old = get_ask_handler()
    set_ask_handler(sentinel_handler)
    try:
        ask_ready = threading.Event()
        ask_id_holder: list[str] = []
        done = threading.Event()

        def _post(event: Any) -> None:
            if isinstance(event, AskUserRequested):
                ask_id_holder.append(event.request_id)
                ask_ready.set()
            elif isinstance(event, TurnFinished):
                done.set()

        gate = InteractionGate(cwd=tmp_path, permission_mode="ask", post_event=_post)
        tracer = TuiTurnTracer(
            session_id=agent.id,
            profile_name=agent.profile.name,
            cwd=tmp_path,
            log_dir=engine.log_dir,
            post_event=_post,
        )
        agent.tracer = tracer
        agent.approve = gate.create_approve_callback(agent)
        agent.ask_handler = gate.ask_user

        runner = TurnRunner(_post)
        runner.start_chat_turn(agent, "开始", tracer=tracer, gate=gate)
        assert ask_ready.wait(timeout=3.0) is True
        # 主线程在工具线程挂起 ask_user 期间，进程级全局 handler 未被篡改
        assert get_ask_handler() is sentinel_handler
        gate.resolve_ask(ask_id_holder[0], "确认")
        assert done.wait(timeout=3.0) is True
        assert runner.wait_idle(timeout=2.0) is True

        assert get_ask_handler() is sentinel_handler
        assert agent.messages[-1].content == "TUI:确认"
    finally:
        set_ask_handler(old)
        engine.close()


def test_delete_agent_safety_failure_recovery_and_save_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = tmp_path / "delete_safety_home"
    gw = _ScriptGateway()
    engine = AgentEngine(gw, home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None

    # 1. 未知 ID、路径穿越 ID 与孤儿会话均不得触发磁盘删除
    (home_dir / "session").mkdir(parents=True, exist_ok=True)
    outside_file: Path = home_dir / "outside.json"
    outside_file.write_text('{"keep": true}', encoding="utf-8")
    untracked_file: Path = home_dir / "session" / "ghost.json"
    untracked_file.write_text('{"keep": true}', encoding="utf-8")
    orphan_file: Path = home_dir / "session" / "orphan_01.json"
    orphan_file.write_text(
        Session(id="orphan_01", profile="缺失配置", name="孤儿").model_dump_json(),
        encoding="utf-8",
    )
    engine.init()

    assert engine.delete_agent("ghost") is False
    assert engine.delete_agent("../outside") is False
    assert engine.delete_agent("orphan_01") is False
    assert outside_file.is_file()
    assert untracked_file.is_file()
    assert orphan_file.is_file()

    # 2. unlink 抛 PermissionError 时保留内存注册与元数据，允许后续重试删除并释放日志 sink
    agent: TaskAgent = engine.create_agent(profile, save=True)
    _ = agent.tracer
    session_file: Path = home_dir / "session" / f"{agent.id}.json"
    assert session_file.is_file()

    orig_unlink = Path.unlink

    def _deny_session_unlink(self_path: Path, *args: Any, **kwargs: Any) -> None:
        if self_path == session_file:
            raise PermissionError("file in use")
        orig_unlink(self_path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _deny_session_unlink)
    with pytest.raises(PermissionError, match="file in use"):
        engine.delete_agent(agent.id)
    monkeypatch.undo()

    assert engine.get_agent(agent.id) is agent
    assert engine.get_session_meta(agent.id) is not None
    assert len(_sinks_under(engine.log_dir)) == 1

    # 3. 重试删除成功后，旧引用继续调用 rename / _save_session 不得复活文件或索引
    assert engine.delete_agent(agent.id) is True
    assert not session_file.exists()
    assert engine.get_agent(agent.id) is None
    assert engine.get_session_meta(agent.id) is None
    assert _sinks_under(engine.log_dir) == set()

    agent.rename("删除后的迟到保存")
    assert not session_file.exists()
    assert engine.get_session_meta(agent.id) is None
    assert engine.list_session_metas() == []

    # 4. 并发在途保存与删除交错：删除完成后已删会话绝不复活
    agent2: TaskAgent = engine.create_agent(profile, save=True)
    file2: Path = home_dir / "session" / f"{agent2.id}.json"
    entered_write = threading.Event()
    allow_write_finish = threading.Event()

    def _slow_write(path: str | Path, content: str) -> None:
        if Path(path) == file2:
            entered_write.set()
            allow_write_finish.wait(timeout=2.0)
        write_text_atomic(path, content)

    monkeypatch.setattr("vnag.engine.write_text_atomic", _slow_write)
    save_thread = threading.Thread(target=agent2.rename, args=("并发改名",))
    save_thread.start()
    assert entered_write.wait(timeout=2.0)

    del_result: list[bool] = []
    del_thread = threading.Thread(target=lambda: del_result.append(engine.delete_agent(agent2.id)))
    del_thread.start()
    allow_write_finish.set()
    save_thread.join(timeout=3.0)
    del_thread.join(timeout=3.0)

    assert del_result == [True]
    assert not file2.exists()
    assert engine.get_agent(agent2.id) is None
    assert engine.list_session_metas() == []
    engine.close()


def test_lazy_load_handles_deleted_profile_corrupt_body_and_redacts_logs(
    tmp_path: Path,
) -> None:
    home_dir: Path = tmp_path / "lazy_resilience_home"
    gw1 = _ScriptGateway()
    engine1 = AgentEngine(gw1, home_dir=home_dir)
    engine1.init()
    p_drop = Profile(name="临时配置", prompt="sys", tools=[])
    p_keep = Profile(name="常驻配置", prompt="sys", tools=[])
    engine1.add_profile(p_drop)
    engine1.add_profile(p_keep)

    a_drop = engine1.create_agent(p_drop, save=True)
    a_bad = engine1.create_agent(p_keep, save=True)
    a_ok = engine1.create_agent(p_keep, save=True)
    engine1.close()

    gw2 = _ScriptGateway()
    engine2 = AgentEngine(gw2, home_dir=home_dir)
    engine2.init()
    try:
        # 运行期删除 Profile 立即隐藏未物化孤儿会话，不阻断 get_all_agents
        assert engine2.delete_profile("临时配置") is True
        assert engine2.get_session_meta(a_drop.id) is None
        assert engine2.get_agent(a_drop.id) is None

        # 索引校准后磁盘正文被改成带敏感对话的非法字段类型：告警严禁回显原始对话片段
        secret_text: str = "TOP_SECRET_USER_CONVERSATION_9981"
        bad_file: Path = home_dir / "session" / f"{a_bad.id}.json"
        bad_file.write_text(
            f'{{"id":"{a_bad.id}","profile":"常驻配置","name":"坏会话","messages":[{{"role":"user","content":["{secret_text}"]}}]}}',
            encoding="utf-8",
        )

        assert engine2.get_agent(a_bad.id) is None
        assert engine2.get_session_meta(a_bad.id) is None
        assert bad_file.is_file()
        assert any("ValidationError" in msg for msg in gw2.logs)
        assert all(secret_text not in msg for msg in gw2.logs)

        # 其余健康会话不受影响，可正常物化
        loaded: list[TaskAgent] = engine2.get_all_agents()
        assert [a.id for a in loaded] == [a_ok.id]
    finally:
        engine2.close()


def test_register_false_with_save_true_does_not_leak_second_instance(
    tmp_path: Path,
) -> None:
    home_dir: Path = tmp_path / "ephemeral_save_home"
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None

    def _ask(payload: AskPayload) -> str:
        return payload.question

    temp: TaskAgent = engine.create_agent(
        profile,
        save=True,
        register=False,
        ask_handler=_ask,
    )
    try:
        assert engine.get_session_meta(temp.id) is None
        assert engine.list_session_metas() == []
        assert engine.get_agent(temp.id) is None
        assert engine.get_all_agents() == []
        assert (home_dir / "session" / f"{temp.id}.json").is_file()
        assert temp.ask_handler is _ask
    finally:
        temp.close()
        engine.close()
