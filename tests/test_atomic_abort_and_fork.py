from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from datetime import datetime, tzinfo
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from vnag.agent import SUMMARY_PREFIX, TaskAgent
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.storage import SessionStore
from vnag.tracer import _file_sink_map
from vnag.utility import load_json, save_json, write_json_atomic

type StreamSource = Iterable[Delta] | Callable[[Request], Iterable[Delta]]


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"

    def __init__(self, streams: list[StreamSource] | None = None) -> None:
        self.streams: list[StreamSource] = list(streams or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="", content="", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        source: StreamSource = self.streams.pop(0)
        if callable(source):
            yield from source(request)
        else:
            yield from source

    def list_models(self) -> list[ModelInfo]:
        return []


def test_write_json_atomic_writes_replaces_calls_fsync_and_leaves_no_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)

    target: Path = tmp_path / "nested" / "state.json"
    write_json_atomic(target, {"版本": 1, "items": ["甲"]})
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "版本": 1,
        "items": ["甲"],
    }
    assert len(fsync_calls) == 1
    assert list(target.parent.glob("*.tmp")) == []

    write_json_atomic(target, {"版本": 2, "items": ["乙"]})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "版本": 2,
        "items": ["乙"],
    }
    assert len(fsync_calls) == 2
    assert list(target.parent.glob("*.tmp")) == []

    # save_json 同样经 write_json_atomic 落盘
    save_json("config.json", {"名称": "测试"}, home_dir=tmp_path)
    assert load_json("config.json", home_dir=tmp_path) == {"名称": "测试"}
    assert len(fsync_calls) == 3
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_json_atomic_preserves_existing_file_on_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target: Path = tmp_path / "data.json"
    original: dict[str, Any] = {"ok": True, "step": "initial"}
    write_json_atomic(target, original)

    # 1. 不可序列化载荷：先在内存失败，不触碰原文件、不产生临时文件
    with pytest.raises(TypeError):
        write_json_atomic(target, {"bad": object()})
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert list(tmp_path.glob("*.tmp")) == []

    # 2. fsync 失败：清理临时文件，原文件保持完整
    def _fail_fsync(fd: int) -> None:
        raise OSError("simulated fsync error")

    monkeypatch.setattr(os, "fsync", _fail_fsync)
    with pytest.raises(OSError, match="simulated fsync error"):
        write_json_atomic(target, {"step": "fsync-fail"})
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert list(tmp_path.glob("*.tmp")) == []
    monkeypatch.undo()

    # 3. os.replace 失败：清理临时文件，原文件保持完整
    def _fail_replace(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
    ) -> None:
        raise OSError("simulated replace error")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace error"):
        write_json_atomic(target, {"step": "replace-fail"})
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_profile_and_session_saves_use_atomic_write_and_protect_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()

    profile: Profile = Profile(name="原子配置", prompt="初始提示", tools=[])
    assert engine.add_profile(profile) is True
    profile_file: Path = engine.profile_dir / "原子配置.json"
    assert json.loads(profile_file.read_text(encoding="utf-8"))["prompt"] == "初始提示"

    agent: TaskAgent = engine.create_agent(profile, save=True)
    agent.rename("初始名称")
    committed: Session = engine.export_session(agent.id)
    assert committed.name == "初始名称"

    def _fail_replace(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
    ) -> None:
        raise OSError("disk replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)

    with pytest.raises(OSError, match="disk replace failure"):
        engine.update_profile(Profile(name="原子配置", prompt="坏写入", tools=[]))
    assert json.loads(profile_file.read_text(encoding="utf-8"))["prompt"] == "初始提示"
    # 落盘失败后内存配置也应保持旧值
    current_profile: Profile | None = engine.get_profile("原子配置")
    assert current_profile is not None and current_profile.prompt == "初始提示"
    assert list(engine.profile_dir.glob("*.tmp")) == []

    with closing(sqlite3.connect(engine.home_dir / "sessions.db")) as db, db:
        db.execute(
            "CREATE TRIGGER reject_rename BEFORE UPDATE ON sessions "
            "BEGIN SELECT RAISE(ABORT, 'session write failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="session write failure"):
        agent.rename("坏会话名")
    assert engine.export_session(agent.id) == committed


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        " leading",
        "trailing ",
        "dot.",
        ".",
        "..",
        "../session/evil",
        "sub/name",
        "sub\\name",
        "C:evil",
        "bad:ads",
        "bad*name",
        "NUL",
        "con.txt",
        "COM1",
        "LPT9.json",
    ],
)
def test_engine_rejects_unsafe_profile_names_before_writing(
    tmp_path: Path,
    bad_name: str,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()

    with pytest.raises(ValueError):
        engine.add_profile(Profile(name=bad_name, prompt="恶意提示", tools=[]))

    assert engine.get_profile(bad_name) is None
    assert engine.list_persisted_sessions() == []
    assert not engine.profile_dir.exists()


def test_abort_during_tool_batch_preserves_settled_and_closes_remaining_in_order(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    def _run_step(tag: str) -> str:
        executed.append(tag)
        return f"done:{tag}"

    tool: LocalTool = LocalTool(_run_step, name="run-step")
    reasoning_blocks: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "先执行三个步骤", "signature": "sig-1"}
    ]
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="r-1",
                    content="开始执行工具。",
                    thinking="先执行三个步骤",
                    reasoning=reasoning_blocks,
                    tool_calls=[
                        ToolCall(id="c1", name=tool.name, arguments={"tag": "first"}),
                        ToolCall(id="c2", name=tool.name, arguments={"tag": "second"}),
                        ToolCall(id="c3", name=tool.name, arguments={"tag": "third"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=20, output_tokens=10),
                )
            ],
            [
                Delta(
                    id="r-2",
                    content="收到，已按中止后的状态继续。",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)

    profile: Profile = Profile(
        name="工具中止闭合",
        prompt="系统提示",
        tools=[tool.name],
        max_iterations=4,
    )
    assert engine.add_profile(profile) is True
    agent: TaskAgent = engine.create_agent(profile, save=True)
    agent.set_model("mock-model")

    events: list[DeltaEvent] = []
    for delta in agent.stream("连续执行三步"):
        if delta.event is not None:
            events.append(delta.event)
        if delta.event == DeltaEvent.TOOL_END:
            agent.abort_stream()

    assert executed == ["first"]
    assert events == [DeltaEvent.TOOL_START, DeltaEvent.TOOL_END]
    assert len(gw.requests) == 1

    # 助手消息与工具调用完整保留，紧随按原序闭合的 3 条 tool_results
    assert len(agent.messages) == 4
    assistant_msg: Message = agent.messages[2]
    assert assistant_msg.role == Role.ASSISTANT
    assert assistant_msg.content == "开始执行工具。"
    assert assistant_msg.reasoning == reasoning_blocks
    assert [tc.id for tc in assistant_msg.tool_calls] == ["c1", "c2", "c3"]

    tool_msg: Message = agent.messages[3]
    assert tool_msg.role == Role.USER
    assert [tr.id for tr in tool_msg.tool_results] == ["c1", "c2", "c3"]
    assert [tr.name for tr in tool_msg.tool_results] == [tool.name] * 3
    assert tool_msg.tool_results[0].is_error is False
    assert tool_msg.tool_results[0].content == "done:first"
    assert tool_msg.tool_results[1].is_error is True
    assert "未执行" in tool_msg.tool_results[1].content
    assert tool_msg.tool_results[2].is_error is True
    assert "未执行" in tool_msg.tool_results[2].content

    # 磁盘持久化与内存一致
    saved: Session = engine.export_session(agent.id)
    assert saved == agent.session

    # 工具已配对闭合：可以正常 fork，也可以继续发起新一轮对话
    forked: TaskAgent = agent.fork(save=False)
    assert len(forked.messages) == 4

    list(agent.stream("请总结已发生的结果"))
    assert len(gw.requests) == 2
    assert len(gw.requests[1].messages) == 5
    assert agent.messages[-1].content == "收到，已按中止后的状态继续。"


def test_abort_on_tool_start_skips_execution_and_closes_all_tool_calls(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    def _side_effect(label: str) -> str:
        executed.append(label)
        return label

    tool: LocalTool = LocalTool(_side_effect, name="side-effect")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="ts-1",
                    tool_calls=[
                        ToolCall(id="k1", name=tool.name, arguments={"label": "a"}),
                        ToolCall(id="k2", name=tool.name, arguments={"label": "b"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)

    agent: TaskAgent = engine.create_agent(
        Profile(name="启动前中止", prompt="系统", tools=[tool.name]),
        save=False,
    )
    agent.set_model("mock")

    for delta in agent.stream("执行"):
        if delta.event == DeltaEvent.TOOL_START:
            agent.abort_stream()

    assert executed == []
    assert len(agent.messages) == 4
    assert [tc.id for tc in agent.messages[2].tool_calls] == ["k1", "k2"]
    results: list[ToolResult] = agent.messages[3].tool_results
    assert [r.id for r in results] == ["k1", "k2"]
    assert all(r.is_error is True and "未执行" in r.content for r in results)


def test_abort_via_explicit_generator_close_closes_pending_tools(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    def _worker(mode: str) -> str:
        executed.append(mode)
        return f"val:{mode}"

    tool: LocalTool = LocalTool(_worker, name="worker-tool")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="g1",
                    tool_calls=[
                        ToolCall(id="b1", name=tool.name, arguments={"mode": "ok"}),
                        ToolCall(id="b2", name=tool.name, arguments={"mode": "skip"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)
    agent: TaskAgent = engine.create_agent(
        Profile(name="close测试", prompt="系统", tools=[tool.name]),
        save=False,
    )
    agent.set_model("mock")

    # 显式持有生成器引用并在中断循环后调用 close()，确保确定性触发 GeneratorExit
    gen: Generator[Delta] = agent.stream("开始")
    for delta in gen:
        if delta.event == DeltaEvent.TOOL_END:
            break
    gen.close()

    assert executed == ["ok"]
    assert len(agent.messages) == 4
    assert [r.id for r in agent.messages[3].tool_results] == ["b1", "b2"]
    assert agent.messages[3].tool_results[0].is_error is False
    assert agent.messages[3].tool_results[0].content == "val:ok"
    assert agent.messages[3].tool_results[1].is_error is True
    assert "未执行" in agent.messages[3].tool_results[1].content


def test_abort_via_keyboard_interrupt_closes_in_flight_and_persists_to_disk(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    def _worker(mode: str) -> str:
        executed.append(mode)
        if mode == "interrupt":
            raise KeyboardInterrupt("user ctrl-c")
        return f"val:{mode}"

    tool: LocalTool = LocalTool(_worker, name="worker-tool")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="g2",
                    tool_calls=[
                        ToolCall(id="i1", name=tool.name, arguments={"mode": "ok"}),
                        ToolCall(id="i2", name=tool.name, arguments={"mode": "interrupt"}),
                        ToolCall(id="i3", name=tool.name, arguments={"mode": "later"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)
    profile: Profile = Profile(name="中断测试", prompt="系统", tools=[tool.name])
    assert engine.add_profile(profile) is True
    agent: TaskAgent = engine.create_agent(profile, save=True)
    agent.set_model("mock")

    with pytest.raises(KeyboardInterrupt, match="user ctrl-c"):
        list(agent.stream("执行三个任务"))

    assert executed == ["ok", "interrupt"]
    assert len(agent.messages) == 4
    res: list[ToolResult] = agent.messages[3].tool_results
    assert [r.id for r in res] == ["i1", "i2", "i3"]
    assert res[0].is_error is False and res[0].content == "val:ok"
    assert res[1].is_error is True and "执行结果未知" in res[1].content
    assert res[2].is_error is True and "未执行" in res[2].content

    # 重新从磁盘解析并核对中断闭合结果已真实写盘
    disk_session: Session = engine.export_session(agent.id)
    assert disk_session == agent.session
    assert len(disk_session.messages) == 4
    assert [r.id for r in disk_session.messages[3].tool_results] == ["i1", "i2", "i3"]
    assert disk_session.messages[3].tool_results[1].is_error is True
    assert "执行结果未知" in disk_session.messages[3].tool_results[1].content
    assert disk_session.messages[3].tool_results[2].is_error is True
    assert "未执行" in disk_session.messages[3].tool_results[2].content


def test_abort_after_single_tool_end_keeps_real_result_without_next_llm_call(
    tmp_path: Path,
) -> None:
    def _worker(mode: str) -> str:
        return f"val:{mode}"

    tool: LocalTool = LocalTool(_worker, name="worker-tool")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="g3",
                    tool_calls=[
                        ToolCall(id="s1", name=tool.name, arguments={"mode": "single"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="g3-next", content="不应被调用", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)
    agent: TaskAgent = engine.create_agent(
        Profile(name="单工具中止", prompt="系统", tools=[tool.name]),
        save=False,
    )
    agent.set_model("mock")

    for delta in agent.stream("只跑一个"):
        if delta.event == DeltaEvent.TOOL_END:
            agent.abort_stream()

    assert len(gw.requests) == 1
    assert len(agent.messages) == 4
    assert len(agent.messages[3].tool_results) == 1
    assert agent.messages[3].tool_results[0].is_error is False
    assert agent.messages[3].tool_results[0].content == "val:single"


def test_close_on_trailing_warning_preserves_committed_assistant_message(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="g4",
                    content="被截断但已提交的正文",
                    finish_reason=FinishReason.LENGTH,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    agent: TaskAgent = engine.create_agent(
        Profile(name="警告中断", prompt="系统", tools=[], max_iterations=1),
        save=False,
    )
    agent.set_model("mock")

    gen: Generator[Delta] = agent.stream("长回复")
    for delta in gen:
        if delta.event == DeltaEvent.WARNING:
            break
    gen.close()

    assert len(agent.messages) == 3
    assert agent.messages[-1].role == Role.ASSISTANT
    assert agent.messages[-1].content == "被截断但已提交的正文"


def test_abort_between_iterations_does_not_duplicate_previous_assistant_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _ping() -> str:
        return "pong"

    tool: LocalTool = LocalTool(_ping, name="ping")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="it-1",
                    content="第一轮附带正文",
                    tool_calls=[ToolCall(id="p1", name=tool.name, arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)
    agent: TaskAgent = engine.create_agent(
        Profile(name="跨迭代中止", prompt="系统", tools=[tool.name], max_iterations=3),
        save=False,
    )
    agent.set_model("mock")

    # 在第二次 on_llm_start（位于第二轮新 StepResult 赋值之前）触发受控异常，
    # 若第一轮助手入历史后未清空 current_step，_finalize_stream 会重复追加第一轮正文
    llm_starts: int = 0
    real_on_llm_start = agent.tracer.on_llm_start

    def _fail_on_second_llm_start(request: Request) -> None:
        nonlocal llm_starts
        llm_starts += 1
        if llm_starts == 2:
            assert agent.current_step is None
            raise RuntimeError("interrupted before second step")
        real_on_llm_start(request)

    monkeypatch.setattr(agent.tracer, "on_llm_start", _fail_on_second_llm_start)

    with pytest.raises(RuntimeError, match="interrupted before second step"):
        list(agent.stream("测试两轮"))

    assert llm_starts == 2
    assert agent.current_step is None
    assert len(agent.messages) == 4
    assert agent.messages[2].role == Role.ASSISTANT
    assert agent.messages[2].content == "第一轮附带正文"
    assert agent.messages[3].role == Role.USER
    assert agent.messages[3].tool_results[0].content == "pong"


def test_session_parent_id_is_backward_compatible_with_legacy_json(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.profile_dir.mkdir(parents=True, exist_ok=True)

    legacy_profile: dict[str, Any] = {
        "name": "老配置",
        "prompt": "系统",
        "tools": [],
    }
    (engine.profile_dir / "老配置.json").write_text(
        json.dumps(legacy_profile, ensure_ascii=False),
        encoding="utf-8",
    )

    legacy_session: dict[str, Any] = {
        "id": "20260101_000000_000001",
        "profile": "老配置",
        "name": "旧版会话",
        "model": "legacy-model",
        "messages": [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
        ],
    }
    legacy_file: Path = tmp_path / "20260101_000000_000001.json"
    legacy_file.write_text(json.dumps(legacy_session, ensure_ascii=False), encoding="utf-8")

    engine.init()
    assert engine.get_agent("20260101_000000_000001") is None
    assert engine.import_session(legacy_file) is True
    assert engine.import_session(legacy_file) is False
    loaded: TaskAgent | None = engine.get_agent("20260101_000000_000001")
    assert loaded is not None
    assert loaded.parent_id is None
    assert loaded.session.parent_id is None
    assert loaded.session.history_epoch == 0
    assert loaded.session.reasoning_effort is None


def test_fork_deep_copies_prefix_increments_epoch_and_persists_parent_id(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="f-1",
                    content="分支的新回复",
                    finish_reason=FinishReason.STOP,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()

    profile: Profile = Profile(
        name="分叉配置",
        prompt="系统提示",
        tools=[],
        reasoning_effort="low",
    )
    assert engine.add_profile(profile) is True

    parent: TaskAgent = engine.create_agent(profile, save=True)
    parent.rename("主线研究")
    parent.set_model("claude-test")
    parent.set_reasoning_effort("high")
    parent.session.messages.extend(
        [
            Message(
                role=Role.USER,
                content="第一轮",
                attachments=[
                    Attachment(
                        kind=AttachmentKind.FILE,
                        name="a.txt",
                        path="/tmp/a.txt",
                    )
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content="调用工具",
                thinking="思考一",
                reasoning=[
                    {"index": 0, "type": "thinking", "thinking": "思考一", "signature": "sig-p"}
                ],
                tool_calls=[
                    ToolCall(id="tc-1", name="demo", arguments={"k": "v"})
                ],
                source_gateway="Scripted",
                source_model="claude-test",
                history_epoch=0,
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="tc-1", name="demo", content="结果一")
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content="第一轮结论",
                source_gateway="Scripted",
                source_model="claude-test",
                history_epoch=0,
            ),
            Message(role=Role.USER, content="第二轮"),
            Message(role=Role.ASSISTANT, content="第二轮结论"),
        ]
    )
    parent.save_session()

    # 从完整末尾分叉
    full_child: TaskAgent = parent.fork()
    assert full_child.id != parent.id
    assert full_child.parent_id == parent.id
    assert full_child.name == "主线研究 (分支)"
    assert full_child.model == "claude-test"
    assert full_child.reasoning_effort == "high"
    assert full_child.session.history_epoch == parent.session.history_epoch + 1
    assert len(full_child.messages) == len(parent.messages)
    assert engine.get_agent(full_child.id) is full_child
    assert engine.export_session(full_child.id) == full_child.session

    # 从工具闭合点（message_count=4）部分分叉并自定义名称
    mid_child: TaskAgent = engine.fork_agent(
        parent.id,
        message_count=4,
        name="工具后分支",
    )
    assert mid_child.parent_id == parent.id
    assert mid_child.name == "工具后分支"
    assert len(mid_child.messages) == 4
    assert mid_child.messages[-1].tool_results[0].id == "tc-1"

    # 验证深拷贝隔离：篡改子分支嵌套对象不影响父会话
    full_child.messages[1].attachments[0].name = "mutated.txt"
    full_child.messages[2].reasoning[0]["signature"] = "mutated-sig"
    full_child.messages[2].tool_calls[0].arguments["k"] = "mutated"
    assert parent.messages[1].attachments[0].name == "a.txt"
    assert parent.messages[2].reasoning[0]["signature"] == "sig-p"
    assert parent.messages[2].tool_calls[0].arguments["k"] == "v"

    # 验证子分支因 history_epoch 递增，出站请求剥离父会话旧签名，但持久化历史保持完整
    list(full_child.stream("在分支中继续"))
    assert len(gw.requests) == 1
    assert gw.requests[0].messages[2].reasoning == []
    assert gw.requests[0].messages[2].thinking == ""
    assert full_child.messages[2].reasoning[0]["signature"] == "mutated-sig"

    # 重启新引擎验证父子会话及 parent_id 无损恢复
    reloaded: AgentEngine = AgentEngine(_ScriptedGateway(), home_dir=tmp_path)
    reloaded.init()
    reloaded_parent: TaskAgent | None = reloaded.get_agent(parent.id)
    reloaded_full: TaskAgent | None = reloaded.get_agent(full_child.id)
    reloaded_mid: TaskAgent | None = reloaded.get_agent(mid_child.id)
    assert reloaded_parent is not None and reloaded_parent.parent_id is None
    assert reloaded_full is not None and reloaded_full.parent_id == parent.id
    assert reloaded_mid is not None and reloaded_mid.parent_id == parent.id
    assert len(reloaded_parent.messages) == 7
    assert len(reloaded_mid.messages) == 4
    assert reloaded_full.session.history_epoch == 1


def test_fork_blocks_persisting_unregistered_profile_and_allows_after_registration(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()

    temp_profile: Profile = Profile(name="临时配置", prompt="系统", tools=[])
    parent: TaskAgent = engine.create_agent(temp_profile, save=False)

    # 非持久化分叉允许使用临时 Profile
    mem_child: TaskAgent = parent.fork(save=False)
    assert mem_child.parent_id == parent.id
    with pytest.raises(ValueError):
        engine.export_session(mem_child.id)
    assert engine.list_persisted_sessions() == []

    # 持久化分叉必须拒绝未注册 Profile，且不残留引擎条目或日志 sink
    before_agents: set[str] = set(engine._agents.keys())
    before_sinks: set[tuple[str, Path]] = set(_file_sink_map.keys())
    with pytest.raises(ValueError, match="未注册到引擎"):
        parent.fork(save=True)
    assert set(engine._agents.keys()) == before_agents
    assert set(_file_sink_map.keys()) == before_sinks
    assert engine.list_persisted_sessions() == []

    # 注册该 Profile 后，持久化分叉成功且重启引擎可完整恢复
    assert engine.add_profile(temp_profile) is True
    saved_child: TaskAgent = parent.fork(save=True, name="已注册持久化分支")
    assert engine.export_session(saved_child.id) == saved_child.session

    reloaded: AgentEngine = AgentEngine(_ScriptedGateway(), home_dir=tmp_path)
    reloaded.init()
    restored: TaskAgent | None = reloaded.get_agent(saved_child.id)
    assert restored is not None
    assert restored.parent_id == parent.id
    assert restored.name == "已注册持久化分支"


def test_fork_maintains_summary_and_offset_according_to_boundary(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    profile: Profile = Profile(name="摘要分叉", prompt="系统", tools=[])
    parent: TaskAgent = engine.create_agent(profile, save=False)
    parent.session.messages = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="问题1"),
        Message(role=Role.ASSISTANT, content="回答1"),
        Message(role=Role.USER, content="问题2"),
        Message(role=Role.ASSISTANT, content="回答2"),
        Message(role=Role.USER, content="问题3"),
        Message(role=Role.ASSISTANT, content="回答3"),
    ]
    parent.session.summary = "覆盖问题1与问题2的摘要"
    parent.session.offset = 5

    # 1. 分叉点在 offset 之后：保留 summary 与 offset
    after_fork: TaskAgent = parent.fork(message_count=7)
    assert after_fork.session.summary == "覆盖问题1与问题2的摘要"
    assert after_fork.session.offset == 5
    assert [m.content for m in after_fork._get_request_messages()] == [
        "系统",
        f"{SUMMARY_PREFIX}\n覆盖问题1与问题2的摘要",
        "问题3",
        "回答3",
    ]

    # 2. 分叉点恰好等于 offset：保留 summary 与 offset
    exact_fork: TaskAgent = parent.fork(message_count=5)
    assert exact_fork.session.summary == "覆盖问题1与问题2的摘要"
    assert exact_fork.session.offset == 5
    assert [m.content for m in exact_fork._get_request_messages()] == [
        "系统",
        f"{SUMMARY_PREFIX}\n覆盖问题1与问题2的摘要",
    ]

    # 3. 分叉点回退到 offset 之前：必须清空摘要并回归 offset=1，杜绝未来内容污染
    before_fork: TaskAgent = parent.fork(message_count=3)
    assert before_fork.session.summary == ""
    assert before_fork.session.offset == 1
    assert [m.content for m in before_fork._get_request_messages()] == [
        "系统",
        "问题1",
        "回答1",
    ]


def test_fork_rejects_unbalanced_tool_boundaries_and_invalid_counts(
    tmp_path: Path,
) -> None:
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    profile: Profile = Profile(name="边界校验", prompt="系统", tools=[])

    # 正常带双工具调用（分两条返回结果）的会话
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.session.messages = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="查询"),
        Message(
            role=Role.ASSISTANT,
            content="同时查两项",
            tool_calls=[
                ToolCall(id="c1", name="t1", arguments={}),
                ToolCall(id="c2", name="t2", arguments={}),
            ],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c1", name="t1", content="r1")],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c2", name="t2", content="r2")],
        ),
        Message(role=Role.ASSISTANT, content="完成"),
    ]

    # 非法边界数量
    for bad_count in (0, -1, 7, True):
        with pytest.raises(ValueError):
            agent.fork(message_count=bad_count)

    # 未闭合工具边界（切在 assistant 后或只还了 c1 缺 c2）
    with pytest.raises(ValueError, match="未闭合的工具调用"):
        agent.fork(message_count=3)
    with pytest.raises(ValueError, match="未闭合的工具调用"):
        agent.fork(message_count=4)

    # 合法边界：仅 system、用户后、全部工具闭合后、完整末尾
    assert len(agent.fork(message_count=1).messages) == 1
    assert len(agent.fork(message_count=2).messages) == 2
    assert len(agent.fork(message_count=5).messages) == 5
    assert len(agent.fork(message_count=6).messages) == 6

    # 畸形历史 1：孤立 tool_results
    orphan_agent: TaskAgent = engine.create_agent(profile, save=False)
    orphan_agent.session.messages = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="ghost", name="t", content="x")],
        ),
    ]
    with pytest.raises(ValueError, match="未配对的工具结果"):
        orphan_agent.fork()

    # 畸形历史 2：tool_calls 后直接接普通用户输入
    broken_agent: TaskAgent = engine.create_agent(profile, save=False)
    broken_agent.session.messages = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[ToolCall(id="c1", name="t", arguments={})],
        ),
        Message(role=Role.USER, content="打断"),
    ]
    with pytest.raises(ValueError, match="未闭合的工具调用"):
        broken_agent.fork()

    # 畸形历史 3：重复归还同一 id 漏掉另一 id
    dup_agent: TaskAgent = engine.create_agent(profile, save=False)
    dup_agent.session.messages = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ToolCall(id="c1", name="t", arguments={}),
                ToolCall(id="c2", name="t", arguments={}),
            ],
        ),
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(id="c1", name="t", content="a"),
                ToolResult(id="c1", name="t", content="b"),
            ],
        ),
    ]
    with pytest.raises(ValueError, match="不匹配"):
        dup_agent.fork()


def test_engine_fork_agent_collisions_rollback_and_delete_round_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.engine as engine_mod

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "_FrozenDateTime":
            return cls(2026, 12, 19, 20, 30, 0, 123456)

    monkeypatch.setattr(engine_mod, "datetime", _FrozenDateTime)

    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    profile: Profile = Profile(name="碰撞与删轮", prompt="系统", tools=[])
    assert engine.add_profile(profile) is True

    with pytest.raises(ValueError, match="不存在"):
        engine.fork_agent("missing-session-id")

    parent: TaskAgent = engine.create_agent(profile, save=True)
    parent.session.messages.extend(
        [
            Message(role=Role.USER, content="第一轮"),
            Message(role=Role.ASSISTANT, content="第一轮答复"),
            Message(role=Role.USER, content="第二轮"),
            Message(role=Role.ASSISTANT, content="第二轮答复"),
        ]
    )
    parent._init_round()
    parent.save_session()

    # 固定时钟下连续分叉两次，均不应碰撞或覆盖父会话
    child1: TaskAgent = engine.fork_agent(parent.id)
    child2: TaskAgent = engine.fork_agent(parent.id)
    assert len({parent.id, child1.id, child2.id}) == 3
    assert engine.export_session(parent.id) == parent.session
    assert engine.export_session(child1.id) == child1.session
    assert engine.export_session(child2.id) == child2.session

    # 从更早前缀再分叉互不影响父会话与兄弟分支
    child_early: TaskAgent = engine.fork_agent(child1.id, message_count=3)
    assert len(child_early.messages) == 3
    assert len(child1.messages) == 5
    assert len(parent.messages) == 5
    assert len(child2.messages) == 5

    # 落盘失败时不应把失败分支注册进 engine._agents 或残留日志 sink
    before_agents: set[str] = set(engine._agents.keys())
    before_sinks: set[tuple[str, Path]] = set(_file_sink_map.keys())

    def _fail_save(_store: SessionStore, _session: Session, *args: object, **kwargs: object) -> None:
        raise OSError("write denied")

    monkeypatch.setattr(SessionStore, "save", _fail_save)
    with pytest.raises(OSError, match="write denied"):
        engine.fork_agent(parent.id, save=True)

    assert set(engine._agents.keys()) == before_agents
    assert set(_file_sink_map.keys()) == before_sinks
