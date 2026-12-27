from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
import sqlite3
from threading import Event
from unittest.mock import patch

import pytest

from vnag.agent import TaskAgent
from vnag.compaction import LENGTH_CONTINUATION_PROMPT
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, ToolCall
from vnag.policy import PathPolicy
from vnag.window import WindowAgent, WindowEngine


class _Gateway(BaseGateway):
    default_name: str = "offline"

    def __init__(self, *, tool_call: bool = False) -> None:
        super().__init__()
        self.tool_call = tool_call
        self.requests = 0

    def init(self, setting: dict[str, object]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise AssertionError("本用例应使用流式请求")

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests += 1
        if self.tool_call and self.requests == 1:
            yield Delta(
                id="dispatch",
                tool_calls=[ToolCall(id="call-1", name="apply_change", arguments={})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            return

        yield Delta(id="answer", content="完成")
        yield Delta(id="answer", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return []


@contextmanager
def _open(home: Path, gateway: _Gateway) -> Iterator[WindowEngine]:
    with closing(WindowEngine(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        yield engine


def _create(engine: AgentEngine) -> TaskAgent:
    profile = Profile(name="会话回归", prompt="离线测试", tools=["apply_change"])
    assert engine.add_profile(profile)
    return engine.create_agent(profile, save=True)


def _get(engine: AgentEngine, session_id: str) -> TaskAgent:
    agent = engine.get_agent(session_id)
    assert agent is not None
    return agent


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
def test_failed_compaction_keeps_committed_history(tmp_path: Path, engine_type: type[AgentEngine]) -> None:
    with closing(engine_type(_Gateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _create(engine)
        agent.profile.compaction_turns = 1
        agent.session.history_epoch = 2
        for i in range(4):
            agent.invoke(f"第 {i} 轮")

        # 旧摘要切在首轮内。保留区的签名代际、目标锚点和旧水位必须一起回滚。
        agent.session.summary = "旧摘要"
        agent.session.offset = 2
        anchor = agent._infer_summary_anchor()
        assert anchor is not None
        agent._summary_anchor = anchor
        last = agent.messages[-1]
        last.thinking = "保留区思考"
        agent._pruned_until_index = 3
        agent._pruned_attachments_until_index = 5
        agent._usage_valid_from = 2
        agent.save_session()
        before = engine.export_session(agent.id)
        revision = agent.storage_revision

        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db:
            db.execute(
                "CREATE TRIGGER reject_summary BEFORE UPDATE ON sessions "
                "BEGIN SELECT RAISE(ABORT, 'summary write failure'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="summary write failure"):
                agent.compact()
            db.execute("DROP TRIGGER reject_summary")

        assert agent.storage_revision == revision
        assert engine.export_session(agent.id) == before
        assert agent.session == before
        assert agent._summary_anchor is anchor
        assert agent.messages[-1] is last
        assert last.history_epoch == before.history_epoch
        assert (agent._pruned_until_index, agent._pruned_attachments_until_index, agent._usage_valid_from) == (3, 5, 2)
        with closing(engine_type(_Gateway(), home_dir=tmp_path, mcp_configs={})) as reader:
            reader.init()
            restored = _get(reader, agent.id)
            assert agent._get_request_messages() == restored._get_request_messages()

        assert agent.compact() == (True, None)
        assert agent.session.history_epoch == last.history_epoch == before.history_epoch + 1
        assert engine.export_session(agent.id) == agent.session


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
def test_failed_first_write_preserves_continuation(tmp_path: Path, engine_type: type[AgentEngine]) -> None:
    gateway = _Gateway()
    with closing(engine_type(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _create(engine)
        agent.invoke("旧问题")
        tail = Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT)
        agent.messages.append(tail)
        limit = len(agent.messages)
        if engine_type is AgentEngine:
            # 完整 SDK 可持有摘要刚好覆盖旧占位的历史，移除占位时偏移会收缩。
            agent.session.summary = "旧轮摘要"
            agent.session.offset = limit
        agent._pruned_until_index = agent._pruned_attachments_until_index = agent._usage_valid_from = limit
        agent.save_session()
        revision = agent.storage_revision
        previous_round = agent.round_prompt, agent.round_start
        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db:
            db.execute(
                "CREATE TRIGGER reject_first BEFORE UPDATE ON sessions "
                "BEGIN SELECT RAISE(ABORT, 'first write failure'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="first write failure"):
                agent.invoke("新问题")
            db.execute("DROP TRIGGER reject_first")

        assert gateway.requests == 1
        assert agent.storage_revision == revision
        assert agent.messages[-1] is tail
        assert agent.session == engine.export_session(agent.id)
        assert (agent.round_prompt, agent.round_start) == previous_round
        assert (agent._pruned_until_index, agent._pruned_attachments_until_index, agent._usage_valid_from) == (limit,) * 3
        assert agent.invoke("重试").content == "完成"
        assert [m.content for m in engine.export_session(agent.id).messages[-3:]] == ["完成", "重试", "完成"]


@contextmanager
def _reject_steer(home: Path) -> Iterator[None]:
    with closing(sqlite3.connect(home / "sessions.db")) as db:
        db.execute(
            "CREATE TRIGGER reject_steer BEFORE INSERT ON messages WHEN NEW.body LIKE '%steer-only%' "
            "BEGIN SELECT RAISE(ABORT, 'steer write failure'); END"
        )
        try:
            yield
        finally:
            db.execute("DROP TRIGGER reject_steer")


def _receive_steer(stream: Generator[Delta]) -> Delta:
    for delta in stream:
        if delta.event == DeltaEvent.STEER:
            return delta
    pytest.fail("未收到转向事件")


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
@pytest.mark.parametrize("tool_call", [False, True], ids=["stop", "tools"])
@pytest.mark.parametrize("failure", ["write", "event", "close"])
def test_steer_commit_boundary(
    tmp_path: Path, engine_type: type[AgentEngine], tool_call: bool, failure: str,
) -> None:
    gateway = _Gateway(tool_call=tool_call)
    with closing(engine_type(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _create(engine)
        executions: list[str] = []

        def apply_change() -> str:
            executions.append("已执行")
            return "应用成功"

        engine.register_tool(LocalTool(apply_change))
        agent.approve = lambda call: True
        with closing(agent.stream("当前轮次")) as stream:
            next(stream)
            assert agent.steer("steer-only")
            if failure == "write":
                with _reject_steer(tmp_path), pytest.raises(sqlite3.IntegrityError, match="steer write failure"):
                    _receive_steer(stream)
            elif failure == "event":
                with patch.object(agent, "_steer_delta", side_effect=ValueError("event failure")), pytest.raises(
                    ValueError, match="event failure"
                ):
                    _receive_steer(stream)
            else:
                assert _receive_steer(stream).payload["content"] == "steer-only"

        assert gateway.requests == 1
        assert agent.pending_steers == 0
        committed = int(failure != "write")
        assert sum(m.content == "steer-only" for m in agent.messages) == committed
        assert sum(m.content == "steer-only" for m in engine.export_session(agent.id).messages) == committed
        assert agent.invoke("继续").content == "完成"
        assert sum(m.content == "steer-only" for m in engine.export_session(agent.id).messages) == committed
        assert executions == (["已执行"] if tool_call else [])


def test_window_trim_preserves_unsaved_answer_after_steer_rejection(tmp_path: Path) -> None:
    with _open(tmp_path, _Gateway()) as engine:
        agent = _create(engine)
        assert isinstance(agent, WindowAgent)
        for i in range(3):
            agent.invoke(f"旧问题{i}")

        agent.profile.compaction_threshold = 1
        agent.profile.compaction_turns = 1
        agent.messages[-1].usage.input_tokens = 10
        with _reject_steer(tmp_path), closing(agent.stream("压缩后提问")) as stream:
            next(stream)
            assert agent.steer("steer-only")
            with pytest.raises(sqlite3.IntegrityError, match="steer write failure"):
                _receive_steer(stream)

        saved = engine.export_session(agent.id)
        assert saved.offset > 1 and saved.messages[-1].content == "压缩后提问"
        answer = agent.messages[-1]
        assert answer.role == Role.ASSISTANT and answer.content == "完成"
        assert agent.invoke("继续").content == "完成"
        assert agent.messages[-3] is answer
        assert agent.history_offset == saved.offset
        updated = engine.export_session(agent.id)
        assert updated.messages[:-3] == saved.messages
        assert [m.content for m in updated.messages[-3:]] == ["完成", "继续", "完成"]
        assert agent.message_count == len(updated.messages) > len(agent.messages)


def test_active_turn_blocks_other_writers_until_generator_closes(tmp_path: Path) -> None:
    with _open(tmp_path, _Gateway()) as first:
        active = _create(first)
        gateway = _Gateway()
        with _open(tmp_path, gateway) as second:
            contender = _get(second, active.id)
            with closing(active.stream("当前轮次")) as stream:
                assert next(stream).content == "完成"
                committed = first.export_session(active.id)
                assert committed.messages[-1].content == "当前轮次"

                with pytest.raises(RuntimeError):
                    contender.save_session()
                with pytest.raises(RuntimeError):
                    contender.invoke("竞争轮次")
                with pytest.raises(RuntimeError):
                    second.delete_agent(active.id)

                assert gateway.requests == 0
                assert second.export_session(active.id) == committed
                separate = second.create_agent(contender.profile, save=True)
                assert separate.invoke("独立会话").content == "完成"

            assert second.release_agent(active.id, disable_save=True)
            recovered = _get(second, active.id)
            assert recovered.invoke("关闭后续聊").content == "完成"


@pytest.mark.parametrize(
    ("approved", "read_only", "expected_pending"),
    [(False, False, []), (True, False, [("call-1", "apply_change")]), (True, True, [])],
)
def test_dispatch_tracks_only_approved_effectful_calls(
    tmp_path: Path, approved: bool, read_only: bool, expected_pending: list[tuple[str, str]],
) -> None:
    with _open(tmp_path, _Gateway(tool_call=True)) as engine:
        agent = _create(engine)
        seen: list[tuple[str, list[tuple[str, str]]]] = []

        def approve(call: ToolCall) -> bool:
            seen.append((call.id, engine.pending_calls(agent.id)))
            return approved

        def apply_change() -> str:
            seen.append(("工具执行", engine.pending_calls(agent.id)))
            return "应用成功"

        agent.approve = approve
        engine.register_tool(LocalTool(apply_change, read_only=read_only))
        assert agent.invoke("检查工具派发").content == "完成"
        assert seen[0] == ("call-1", [])
        assert seen[1:] == ([("工具执行", expected_pending)] if approved else [])
        assert not engine.pending_calls(agent.id)
        (result,) = [item for message in engine.export_session(agent.id).messages for item in message.tool_results]
        assert result.id == "call-1"
        assert result.is_error is not approved


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
@pytest.mark.parametrize("fail_first", [False, True], ids=["sqlite_twice", "os_then_sqlite"])
def test_result_write_failure_keeps_effectful_call_pending(
    tmp_path: Path, engine_type: type[AgentEngine], fail_first: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with closing(engine_type(_Gateway(tool_call=True), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _create(engine)
        executions: list[str] = []

        def apply_change() -> str:
            executions.append("已执行")
            return "synthetic_result"

        agent.approve = lambda call: True
        engine.register_tool(LocalTool(apply_change))
        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db, db:
            db.execute(
                "CREATE TRIGGER reject_tool_result BEFORE INSERT ON messages "
                "WHEN NEW.body LIKE '%synthetic_result%' "
                "BEGIN SELECT RAISE(ABORT, 'result write failure'); END"
            )

        first_error = OSError("first write failure")
        if fail_first:
            save = agent.save_session
            attempts: list[str] = []

            def reject_first_result() -> None:
                if agent.messages[-1].tool_results:
                    attempts.append(agent.messages[-1].tool_results[0].id)
                    if len(attempts) == 1:
                        raise first_error
                save()

            monkeypatch.setattr(agent, "save_session", reject_first_result)

        with pytest.raises(sqlite3.IntegrityError, match="result write failure") as failure:
            agent.invoke("验证工具结果写入失败")
        first = failure.value.__context__
        if fail_first:
            assert attempts == ["call-1", "call-1"]
            assert first is first_error
        else:
            assert isinstance(first, sqlite3.IntegrityError)
            assert str(first) == "result write failure"
        assert executions == ["已执行"]
        assert engine.pending_calls(agent.id) == [("call-1", "apply_change")]
        assert all(not message.tool_results for message in engine.export_session(agent.id).messages)


def _note_effect(home: Path) -> str:
    with (home / "effect.txt").open("a", encoding="utf-8") as file:
        file.write("执行一次\n")
    return "已执行"


def _dispatch_until_terminated(home: Path, session_id: str, channel: Connection) -> None:
    with channel, _open(home, _Gateway(tool_call=True)) as engine:
        agent = _get(engine, session_id)

        def approve(call: ToolCall) -> bool:
            channel.send(call.id)
            return channel.poll(30) and channel.recv() is True

        def apply_change() -> str:
            result = _note_effect(home)
            channel.send("已进入工具")
            Event().wait(45)
            return result

        agent.approve = approve
        engine.register_tool(LocalTool(apply_change))
        agent.invoke("执行副作用工具")


def test_terminated_tool_requires_acknowledgement_before_resume(tmp_path: Path) -> None:
    with _open(tmp_path, _Gateway()) as engine:
        session_id = _create(engine).id

    context = get_context("spawn")
    observer, worker = context.Pipe()
    process = context.Process(target=_dispatch_until_terminated, args=(tmp_path, session_id, worker))
    with observer, worker, closing(process):
        process.start()
        try:
            worker.close()
            assert observer.poll(30), "子进程没有进入审批"
            assert observer.recv() == "call-1"
            with _open(tmp_path, _Gateway()) as engine:
                # 此时审批暂停，已提交的版本可读，未决调用还没有写入。
                assert not engine.pending_calls(session_id)
                assert _get(engine, session_id).storage_revision is not None
                with pytest.raises(RuntimeError):
                    engine.delete_agent(session_id)
            observer.send(True)
            assert observer.poll(30), "子进程没有进入工具函数"
            assert observer.recv() == "已进入工具"
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
        assert process.exitcode not in (0, None)

    gateway = _Gateway()
    with _open(tmp_path, gateway) as engine:
        def apply_change() -> str:
            return _note_effect(tmp_path)

        engine.register_tool(LocalTool(apply_change))
        assert engine.pending_calls(session_id) == [("call-1", "apply_change")]
        agent = _get(engine, session_id)
        snapshot = engine.export_session(session_id)
        with pytest.raises(RuntimeError):
            agent.invoke("恢复前核对执行结果")
        assert gateway.requests == 0
        assert engine.export_session(session_id) == snapshot

        with pytest.raises(RuntimeError):
            engine.acknowledge_pending(session_id, revision="stale")
        assert engine.pending_calls(session_id) == [("call-1", "apply_change")]
        revision = agent.storage_revision
        assert revision is not None
        engine.acknowledge_pending(session_id, revision=revision)
        assert not engine.pending_calls(session_id)
        engine.release_agent(session_id, disable_save=True)
        assert _get(engine, session_id).invoke("确认后续聊").content == "完成"
        assert (tmp_path / "effect.txt").read_text(encoding="utf-8").splitlines() == ["执行一次"]


def test_workspace_restore_pagination_logging_and_file_policy(tmp_path: Path) -> None:
    home = tmp_path / "shared"
    first, second = tmp_path / "A", tmp_path / "B"
    first.mkdir()
    second.mkdir()
    policy = PathPolicy(first, home_dir=home)
    wrong = PathPolicy(second, home_dir=home)
    with _open(home, _Gateway()) as engine:
        profile = Profile(name="窗口测试", prompt="离线", tools=[])
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True, path_policy=policy)
        assert engine.export_session(agent.id).cwd == str(first.resolve())
        agent.invoke("synthetic-history-content")
        version = agent.storage_revision
        assert version
        assert engine.release_agent(agent.id)
        log = (engine.log_dir / f"{agent.id}.log").read_text(encoding="utf-8")
        assert "请求已发送" in log and "synthetic-history-content" not in log

    with _open(home, _Gateway()) as engine:
        with pytest.raises(ValueError, match="目录"):
            engine.get_agent(agent.id, path_policy=wrong)
        current = engine.get_agent(agent.id, path_policy=policy)
        assert isinstance(current, WindowAgent)
        assert current.storage_revision == version
        assert list(engine.iter_history(agent.id, revision=version)) == current.messages
        rows = engine.read_history_page(agent.id, revision=version, after=0, limit=1)
        assert rows == [(1, current.messages[1])]
        with pytest.raises(ValueError):
            engine.read_history_page(agent.id, revision=version, before=2, after=0)
        current.rename("改名")
        with pytest.raises(RuntimeError, match="重新加载"):
            engine.read_history_page(agent.id, revision=version)

    broad = PathPolicy(tmp_path, home_dir=home, read_allowlist=[home])
    for name in ("sessions.db", "sessions.db-journal", "sessions.db-shm", "sessions.db-wal", "log/session.log"):
        assert not broad.is_allowed(home / name)
        assert not broad.is_allowed(home / name, "write")
