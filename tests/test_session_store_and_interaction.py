from collections.abc import Generator
from contextlib import closing
from pathlib import Path
import sqlite3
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
from vnag.storage import SessionStore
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


def test_session_list_and_delete_do_not_load_message_bodies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = tmp_path / "vnag_home"
    database = home_dir / "sessions.db"
    engine1 = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine1.init()
    profile = Profile(name="量化助手", prompt="系统提示词", tools=[])
    try:
        assert engine1.add_profile(profile) is True

        agent_a = engine1.create_agent(profile, save=True)
        agent_a.rename("会话甲")
        agent_a.set_model("mock-model")
        assert agent_a.invoke("你好甲").content == "ok"

        agent_b = engine1.create_agent(profile, save=True)
        agent_b.rename("会话乙")
        assert agent_b.invoke("你好乙").content == "ok"
    finally:
        engine1.close()

    connect = sqlite3.connect
    with closing(connect(database)) as conn:
        stamps: dict[str, int] = dict(conn.execute("SELECT id, updated_ns FROM sessions"))
        assert set(stamps) == {agent_a.id, agent_b.id}
        assert all(stamp > 0 for stamp in stamps.values())
    assert not list(home_dir.glob("session/*.json"))

    message_reads: list[str] = []

    def authorize(
        action: int, table: str | None, column: str | None, database_name: str | None, source: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_READ and table == "messages" and column is not None:
            message_reads.append(column)
        return sqlite3.SQLITE_OK

    def track_connection(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.set_authorizer(authorize)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    engine2 = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine2.init()
    try:
        engine2.sync_sessions()
        assert engine2._agents == {}
        assert _sinks_under(engine2.log_dir) == set()
        assert [m.id for m in engine2.list_session_metas()] == sorted([agent_a.id, agent_b.id], reverse=True)
        persisted = engine2.list_persisted_sessions()
        assert {meta.id: stamp for meta, stamp in persisted} == stamps
        for meta, _ in persisted:
            meta.name = "只修改快照"
        assert engine2.get_session_meta(agent_a.id) == SessionMeta(
            id=agent_a.id,
            profile="量化助手",
            name="会话甲",
            gateway_name="",
            model="mock-model",
            parent_id=None,
        )
        assert message_reads == []

        loaded_a = engine2.get_agent(agent_a.id)
        assert loaded_a is not None
        assert loaded_a.session == agent_a.session
        assert "body" in message_reads
        assert list(engine2._agents) == [agent_a.id]
        assert _sinks_under(engine2.log_dir) == set()

        message_reads.clear()
        assert engine2.delete_agent(agent_b.id) is True
        assert "body" not in message_reads
        assert [m.id for m in engine2.list_session_metas()] == [agent_a.id]
    finally:
        engine2.close()

    engine3 = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine3.init()
    try:
        assert [m.id for m in engine3.list_session_metas()] == [agent_a.id]
        assert [a.id for a in engine3.get_all_agents()] == [agent_a.id]
    finally:
        engine3.close()


def test_session_json_import_and_export_require_explicit_actions(tmp_path: Path) -> None:
    home_dir = tmp_path / "vnag_home"
    legacy_dir = home_dir / "session"
    legacy_dir.mkdir(parents=True)
    source = legacy_dir / "old.json"
    original = Session(
        id="old",
        profile="开发助手",
        name="旧会话",
        messages=[
            Message(role=Role.SYSTEM, content="原始提示"),
            Message(role=Role.USER, content="用户输入"),
            Message(role=Role.ASSISTANT, content="已有回复", usage=Usage(input_tokens=4, output_tokens=2)),
        ],
        summary="旧摘要",
        offset=2,
        history_epoch=3,
    )
    source_text = original.model_dump_json()
    source.write_text(source_text, encoding="utf-8")
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    try:
        assert engine.get_agent(original.id) is None
        with pytest.raises(ValueError):
            engine.export_session(original.id)
        assert engine.import_session(source, dry_run=True) is True
        assert not (home_dir / "sessions.db").exists()
        assert engine.import_session(source) is True
        assert engine.import_session(str(source)) is False

        exported = engine.export_session(original.id)
        assert exported == original
        exported.messages[-1].content = "未保存的改动"
        assert engine.export_session(original.id) == original

        agent = engine.get_agent(original.id)
        assert agent is not None
        agent.messages[1].content = "原地修改"
        assert engine.export_session(original.id) == original
        agent.save_session()
        assert engine.export_session(original.id).messages[1].content == "原地修改"
        with pytest.raises(ValueError):
            engine.import_session(source)
        assert engine.export_session(original.id).messages[1].content == "原地修改"
        assert source.read_text(encoding="utf-8") == source_text
        assert list(legacy_dir.iterdir()) == [source]

        orphan = tmp_path / "orphan.json"
        orphan.write_text(original.model_copy(update={"id": "orphan", "profile": "缺失配置"}).model_dump_json(), encoding="utf-8")
        with pytest.raises(ValueError):
            engine.import_session(orphan)
        assert engine.get_session_meta("orphan") is None
    finally:
        engine.close()


def test_session_import_checks_parents_boundaries_and_tool_pairs_before_writing(tmp_path: Path) -> None:
    parent = Session(id="parent", profile="开发助手", name="原件", messages=[Message(role=Role.SYSTEM)])
    child = parent.model_copy(update={"id": "child", "parent_id": parent.id})
    source = tmp_path / "session.json"
    call = Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="pending", name="read", arguments={})])
    with closing(AgentEngine(_ScriptGateway(), home_dir=tmp_path)) as engine:
        engine.init()
        for invalid in (
            child, parent.model_copy(update={"parent_id": "parent"}),
            parent.model_copy(update={"id": "../outside"}),
            parent.model_copy(update={"messages": []}),
            parent.model_copy(update={"offset": 2, "summary": "越界"}),
            parent.model_copy(update={"messages": [*parent.messages, call]}),
        ):
            source.write_text(invalid.model_dump_json(), encoding="utf-8")
            with pytest.raises(ValueError):
                engine.import_session(source, dry_run=True)
            with pytest.raises(ValueError):
                engine.import_session(source)
        with pytest.raises(ValueError):
            engine.import_session(tmp_path / "_index.json")
        assert not (tmp_path / "sessions.db").exists()

        for session in (parent, child):
            source.write_text(session.model_dump_json(), encoding="utf-8")
            assert engine.import_session(source, dry_run=True)
            assert engine.import_session(source)
            assert engine.export_session(session.id) == session
        assert engine.get_agent(child.id) is not None


def test_session_schema_does_not_upgrade_a_reader_or_overwrite_a_newer_database(tmp_path: Path) -> None:
    with closing(AgentEngine(_ScriptGateway(), home_dir=tmp_path)) as engine:
        database = tmp_path / "sessions.db"
        with closing(sqlite3.connect(database)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("CREATE TABLE future(id INTEGER)")
            writer.execute("PRAGMA user_version=9")
            engine.init()
            assert engine.list_session_metas() == []
            writer.commit()

        with pytest.raises(ValueError, match="版本"):
            engine.sync_sessions()
        with closing(sqlite3.connect(database)) as reader:
            assert reader.execute("PRAGMA user_version").fetchone() == (9,)
            assert reader.execute("SELECT name FROM sqlite_schema").fetchall() == [("future",)]


def test_session_pages_use_exclusive_cursor_and_never_recycle_removed_tail(tmp_path: Path) -> None:
    with closing(AgentEngine(_ScriptGateway(), home_dir=tmp_path)) as engine:
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        for text in ("首次", "撤回"):
            agent.invoke(text)
        page = engine.read_session_page(agent.id, limit=2)
        assert [seq for seq, _ in page] == [3, 4]
        assert [msg for _, msg in engine.read_session_page(agent.id, before=3)] == agent.messages[:3]
        assert engine.read_session_page(agent.id, before=0) == []
        for size in (-1, 0, True, 1001):
            with pytest.raises(ValueError):
                engine.read_session_page(agent.id, limit=size)
        for cursor in (-1, False, 2**63):
            with pytest.raises(ValueError):
                engine.read_session_page(agent.id, before=cursor)

        del agent.messages[-2:]
        agent.save_session()
        agent.invoke("新的问题")
        assert [seq for seq, _ in engine.read_session_page(agent.id)] == [0, 1, 2, 5, 6]
        assert engine.export_session(agent.id) == agent.session


def test_session_save_only_changes_edited_rows_and_new_tail(tmp_path: Path) -> None:
    with closing(AgentEngine(_ScriptGateway(), home_dir=tmp_path)) as engine:
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        agent.invoke("以前的输入")
        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db, db:
            db.execute("CREATE TABLE edits(seq INTEGER)")
            db.execute("CREATE TRIGGER edits_updated AFTER UPDATE ON messages BEGIN INSERT INTO edits VALUES (new.seq); END")
            db.execute("CREATE TRIGGER edits_inserted AFTER INSERT ON messages BEGIN INSERT INTO edits VALUES (new.seq); END")
            agent.rename("只改标题")
            assert db.execute("SELECT * FROM edits").fetchall() == []
            agent.messages[0].content = "新的系统消息"
            agent.messages.append(Message(role=Role.USER, content="追加"))
            agent.save_session()
            assert db.execute("SELECT * FROM edits").fetchall() == [(0,), (3,)]
        assert engine.export_session(agent.id) == agent.session


def test_deleted_session_reimport_rejects_old_writer(tmp_path: Path) -> None:
    with closing(AgentEngine(_ScriptGateway(), home_dir=tmp_path)) as engine:
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        snapshot = tmp_path / "copy.json"
        snapshot.write_text(agent.session.model_dump_json(), encoding="utf-8")
        assert engine.release_agent(agent.id)
        assert engine.delete_agent(agent.id)
        assert engine.import_session(snapshot)
        with pytest.raises(RuntimeError, match="重新加载"):
            agent.rename("迟到的提交")
        assert engine.export_session(agent.id).name != agent.name


def test_delete_last_session_removes_metadata_and_messages(tmp_path: Path) -> None:
    home_dir = tmp_path / "vnag_home"
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("开发助手")
    assert profile is not None
    try:
        agent = engine.create_agent(profile, save=True)
        assert engine.export_session(agent.id) == agent.session
        assert engine.delete_agent(agent.id) is True
        with pytest.raises(ValueError):
            engine.export_session(agent.id)
    finally:
        engine.close()

    with closing(sqlite3.connect(home_dir / "sessions.db")) as conn:
        assert list(conn.execute("SELECT id FROM sessions")) == []
        assert list(conn.execute("SELECT id FROM messages")) == []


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
    profile = engine.get_profile("开发助手")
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


def test_session_save_and_delete_failures_keep_committed_state(tmp_path: Path) -> None:
    home_dir = tmp_path / "delete_safety_home"
    database = home_dir / "sessions.db"
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("开发助手")
    assert profile is not None

    try:
        home_dir.mkdir(exist_ok=True)
        outside_file = home_dir / "outside.json"
        outside_file.write_text('{"keep": true}', encoding="utf-8")
        assert engine.delete_agent("ghost") is False
        assert engine.delete_agent("../outside") is False
        assert outside_file.read_text(encoding="utf-8") == '{"keep": true}'

        agent = engine.create_agent(profile, save=True)
        original = engine.export_session(agent.id)
        _ = agent.tracer
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute(
                "CREATE TRIGGER reject_message BEFORE INSERT ON messages "
                "BEGIN SELECT RAISE(ABORT, 'message rejected'); END"
            )
            previous_revision = conn.execute("SELECT revision FROM sessions WHERE id = ?", (agent.id,)).fetchone()
        with pytest.raises(sqlite3.IntegrityError, match="message rejected"):
            agent.invoke("保存失败")
        assert agent.session == original
        assert engine.export_session(agent.id) == original

        with closing(sqlite3.connect(database)) as conn, conn:
            assert conn.execute("SELECT revision FROM sessions WHERE id = ?", (agent.id,)).fetchone() == previous_revision
            conn.execute("DROP TRIGGER reject_message")
            conn.execute(
                "CREATE TRIGGER reject_deletion BEFORE DELETE ON sessions "
                "BEGIN SELECT RAISE(ABORT, 'deletion rejected'); END"
            )
        assert agent.invoke("重试").content == "ok"
        before_delete = engine.export_session(agent.id)
        with pytest.raises(sqlite3.IntegrityError, match="deletion rejected"):
            engine.delete_agent(agent.id)

        assert engine.get_agent(agent.id) is agent
        assert engine.export_session(agent.id) == before_delete
        assert engine.get_session_meta(agent.id) is not None
        assert len(_sinks_under(engine.log_dir)) == 1

        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("DROP TRIGGER reject_deletion")
        assert engine.delete_agent(agent.id) is True
        assert engine.get_agent(agent.id) is None
        assert engine.get_session_meta(agent.id) is None
        assert _sinks_under(engine.log_dir) == set()

        agent.rename("删除后的迟到保存")
        assert engine.get_session_meta(agent.id) is None
        assert engine.list_session_metas() == []
    finally:
        engine.close()


def test_save_and_delete_race_cannot_resurrect_a_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_dir = tmp_path / "delete_race_home"
    engine = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine.init()
    profile = engine.get_profile("开发助手")
    assert profile is not None
    agent = engine.create_agent(profile, save=True)

    entered_write = threading.Event()
    entered_delete = threading.Event()
    allow_write_finish = threading.Event()
    save = SessionStore.save

    def slow_write(store: SessionStore, session: Session, revision: str | None = None) -> str:
        entered_write.set()
        assert allow_write_finish.wait(timeout=3.0)
        return save(store, session, revision=revision)

    monkeypatch.setattr(SessionStore, "save", slow_write)

    failures: list[BaseException] = []
    deleted: list[bool] = []

    def rename() -> None:
        try:
            agent.rename("并发改名")
        except BaseException as exc:
            failures.append(exc)

    def delete() -> None:
        entered_delete.set()
        try:
            deleted.append(engine.delete_agent(agent.id))
        except BaseException as exc:
            failures.append(exc)

    save_thread = threading.Thread(target=rename)
    delete_thread = threading.Thread(target=delete)
    save_thread.start()
    try:
        assert entered_write.wait(timeout=2.0)
        delete_thread.start()
        assert entered_delete.wait(timeout=2.0)
    finally:
        allow_write_finish.set()
        save_thread.join(timeout=3.0)
        if delete_thread.ident is not None:
            delete_thread.join(timeout=3.0)

    try:
        assert not save_thread.is_alive()
        assert not delete_thread.is_alive()
        assert failures == []
        assert deleted == [True]
        assert engine.get_agent(agent.id) is None
        assert engine.list_session_metas() == []
        with pytest.raises(ValueError):
            engine.export_session(agent.id)
    finally:
        engine.close()


def test_stale_sessions_cannot_overwrite_or_resurrect_other_writers(tmp_path: Path) -> None:
    home_dir = tmp_path / "revision_home"
    engine1 = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine1.init()
    profile = engine1.get_profile("开发助手")
    assert profile is not None
    agent = engine1.create_agent(profile, save=True)
    engine2 = AgentEngine(_ScriptGateway(), home_dir=home_dir)
    engine2.init()
    try:
        stale = engine2.get_agent(agent.id)
        assert stale is not None
        agent.rename("已提交")
        with pytest.raises(RuntimeError):
            stale.rename("过期标题")
        assert engine2.export_session(agent.id).name == "已提交"

        assert engine1.delete_agent(agent.id) is True
        with pytest.raises(RuntimeError):
            stale.rename("已删除")
        with pytest.raises(ValueError):
            engine2.export_session(agent.id)
    finally:
        engine2.close()
        engine1.close()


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

        # 将会话正文改成带敏感文本的非法字段类型，校验告警不回显内容。
        secret_text = "TOP_SECRET_USER_CONVERSATION_9981"
        defective_body = f'{{"role":"user","content":["{secret_text}"]}}'
        with closing(sqlite3.connect(home_dir / "sessions.db")) as conn, conn:
            assert conn.execute("UPDATE messages SET body = ? WHERE id = ?", (defective_body, a_bad.id)).rowcount == 1

        with pytest.raises(ValueError) as damaged:
            engine2.read_session_page(a_bad.id)
        assert secret_text not in str(damaged.value)
        assert engine2.get_agent(a_bad.id) is None
        assert engine2.get_session_meta(a_bad.id) is None
        backup = tmp_path / "recover.json"
        backup.write_text(a_bad.session.model_dump_json(), encoding="utf-8")
        with pytest.raises(ValueError, match="损坏"):
            engine2.import_session(backup, dry_run=True)
        with closing(sqlite3.connect(home_dir / "sessions.db")) as conn:
            assert conn.execute("SELECT body FROM messages WHERE id = ?", (a_bad.id,)).fetchone() == (defective_body,)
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
    profile = engine.get_profile("开发助手")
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
        for _ in range(2):
            assert engine.get_session_meta(temp.id) is None
            assert engine.list_session_metas() == []
            assert engine.list_persisted_sessions() == []
            assert engine.get_agent(temp.id) is None
            assert engine.get_all_agents() == []
            engine.sync_sessions()
        with closing(sqlite3.connect(home_dir / "sessions.db")) as conn:
            assert conn.execute("SELECT count(*) FROM messages WHERE id = ?", (temp.id,)).fetchone() == (1,)
        assert temp.ask_handler is _ask
        temp.close()
        assert engine.get_session_meta(temp.id) is not None
        assert engine.export_session(temp.id) == temp.session
    finally:
        temp.close()
        engine.close()
