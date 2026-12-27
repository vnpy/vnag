"""连续工具调用硬熔断、用户输入即时落盘、溢出降级压缩、MCP 协作取消与 AgentTool 继承回归测试。"""

import asyncio
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from vnag.agent import (
    MAX_REPEAT_TOOL_CALLS,
    AgentTool,
    TaskAgent,
)
from vnag.compaction import validate_fork_prefix
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role, WarningCode
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool, tool
from vnag.mcp import McpSdk, McpServerConfig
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
    ToolError,
    ToolResult,
    Usage,
)
from vnag.tools.subagent_tools import DELEGATE_TOOL_NAME, FATAL_WARNING_CODES, delegate


class _ScriptedGateway(BaseGateway):
    """按预设步骤脚本返回流式响应或触发回调的离线测试网关。"""

    default_name: str = "MockBatchD"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | Exception | Callable[[Request], Generator[Delta]]],
        *,
        models: list[ModelInfo] | None = None,
    ) -> None:
        super().__init__()
        self._steps = list(steps)
        self._models = models or [ModelInfo(id="mock", context_window=128_000, max_output_tokens=8_192)]
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        if not self._steps:
            yield Delta(id="end", content="done", finish_reason=FinishReason.STOP)
            return
        action = self._steps.pop(0)
        if isinstance(action, Exception):
            raise action
        if callable(action):
            yield from action(request)
            return
        yield from action

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)


def _stop_deltas(text: str, *, resp_id: str = "r", input_tokens: int = 10, output_tokens: int = 5) -> list[Delta]:
    return [
        Delta(id=resp_id, content=text),
        Delta(id=resp_id, usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens), finish_reason=FinishReason.STOP),
    ]


def _tool_deltas(call: ToolCall, *, resp_id: str = "tc") -> list[Delta]:
    return [
        Delta(id=resp_id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS),
    ]


# ---------------------------------------------------------------------------
# 1. 同一工具连调硬熔断（repeat_call_limit）
# ---------------------------------------------------------------------------


def test_repeat_call_hard_limit_trips_at_12_and_invoke_returns_error(tmp_path: Path) -> None:
    assert MAX_REPEAT_TOOL_CALLS == 12
    assert "repeat_call_limit" in FATAL_WARNING_CODES

    call_count: int = 0

    @tool(name="probe", concurrency_safe=True)
    def probe(a: int, b: int) -> str:
        nonlocal call_count
        call_count += 1
        return f"v={a + b}"

    # 连续 15 步（键序交替，验证 canonical_json 等价归一）应在第 12 次即硬熔断
    steps: list[list[Delta] | Exception | Callable[[Request], Generator[Delta]]] = [
        _tool_deltas(
            ToolCall(
                id=f"c{i}",
                name="probe",
                arguments={"a": 1, "b": 2} if i % 2 == 0 else {"b": 2, "a": 1},
            ),
            resp_id=f"s{i}",
        )
        for i in range(1, 16)
    ]
    gw = _ScriptedGateway(steps=steps)
    engine = AgentEngine(gw, home_dir=tmp_path)
    engine.register_tool(probe)
    profile = Profile(name="repeat", prompt="sys", tools=["probe"], max_iterations=50)
    agent = engine.create_agent(profile, save=True)
    agent.set_model("mock")
    try:
        deltas = list(agent.stream("执行探测"))
        assert call_count == 12
        assert len(gw.requests) == 12

        warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
        assert len(warnings) == 1
        assert warnings[0]["code"] == "repeat_call_limit"
        assert warnings[0]["tool"] == "probe"
        assert warnings[0]["count"] == 12

        # 工具结果应已成对闭合并可合法分叉
        validate_fork_prefix(agent.messages, len(agent.messages))
        assert agent.messages[-1].tool_results
        assert agent.messages[-1].tool_results[0].id == "c12"
    finally:
        engine.close()

    # invoke() 对 repeat_call_limit 终态返回 FinishReason.ERROR
    gw2 = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id=f"i{i}", name="probe", arguments={"a": 1, "b": 2}), resp_id=f"i{i}")
            for i in range(1, 15)
        ]
    )
    engine2 = AgentEngine(gw2, home_dir=tmp_path / "inv")
    engine2.register_tool(probe)
    agent2 = engine2.create_agent(profile, save=False)
    agent2.set_model("mock")
    try:
        resp = agent2.invoke("重复测试")
        assert resp.finish_reason == FinishReason.ERROR
        assert len(gw2.requests) == 12
    finally:
        engine2.close()


@pytest.mark.parametrize("mutator", ["tool", "on_tool_start", "on_llm_end"])
def test_repeat_limit_ignores_nested_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutator: str
) -> None:
    calls: list[int] = []
    traced: list[str] = []

    def probe(values: list[int]) -> str:
        calls.append(len(values))
        if mutator == "tool":
            values.append(len(calls))
        return "ok"

    def mutate(call: ToolCall) -> None:
        traced.append(call.id)
        call.arguments["values"].append(int(call.id))

    def mutate_message(message: Message) -> None:
        for call in message.tool_calls:
            mutate(call)

    gateway = _ScriptedGateway(steps=[
        _tool_deltas(ToolCall(id=str(i), name="probe", arguments={"values": []}))
        for i in range(MAX_REPEAT_TOOL_CALLS + 1)
    ])
    engine = AgentEngine(gateway, home_dir=tmp_path)
    parameters = {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "integer"}}}}
    engine.register_tool(LocalTool(probe, parameters=parameters))
    agent = engine.create_agent(Profile(name="p", prompt="s", tools=["probe"], max_iterations=25), save=False)
    agent.set_model("mock")
    if mutator != "tool":
        monkeypatch.setattr(agent.tracer, mutator, mutate_message if mutator == "on_llm_end" else mutate)
    try:
        deltas = list(agent.stream("重复测试"))
        assert len(gateway.requests) == MAX_REPEAT_TOOL_CALLS
        assert calls == [0] * MAX_REPEAT_TOOL_CALLS
        if mutator != "tool":
            assert traced == [str(i) for i in range(MAX_REPEAT_TOOL_CALLS)]
        assert any(d.event == DeltaEvent.WARNING and d.payload["code"] == "repeat_call_limit" for d in deltas)
        assert all(call.arguments == {"values": []} for msg in agent.messages for call in msg.tool_calls)
        validate_fork_prefix(agent.messages, len(agent.messages))
    finally:
        engine.close()


@pytest.mark.parametrize("fail_at", ["start", "end", "cleanup"])
def test_tracer_failure_only_closes_started_calls_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    events: list[str] = []

    @tool(concurrency_safe=True)
    def probe() -> str:
        return "ok"

    def on_start(call: ToolCall) -> None:
        events.append(f"start:{call.id}")
        if fail_at == "start":
            raise RuntimeError("start failed")

    def on_end(result: ToolResult) -> None:
        events.append(f"end:{result.id}")
        if fail_at != "start" and result.id == "a":
            raise RuntimeError(f"{fail_at} failed")

    calls = [ToolCall(id=name, name="probe", arguments={}) for name in ("a", "b")]
    gateway = _ScriptedGateway(steps=[[Delta(id="step", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)]])
    engine = AgentEngine(gateway, home_dir=tmp_path)
    try:
        engine.register_tool(probe)
        agent = engine.create_agent(Profile(name="p", prompt="s", tools=["probe"]), save=True)
        agent.set_model("mock")
        monkeypatch.setattr(agent.tracer, "on_tool_start", on_start)
        monkeypatch.setattr(agent.tracer, "on_tool_end", on_end)
        with pytest.raises(RuntimeError, match=f"{fail_at} failed"):
            for delta in agent.stream("追踪回调异常"):
                if fail_at == "cleanup" and delta.event == DeltaEvent.TOOL_START and events:
                    agent.abort_stream()

        if fail_at == "end":
            assert events == ["start:a", "start:b", "end:a", "end:b"]
        else:
            assert events == ["start:a", "end:a"]
        results = agent.messages[-1].tool_results
        assert [result.id for result in results] == ["a", "b"]
        assert all(result.is_error == (fail_at != "end") for result in results)
        validate_fork_prefix(agent.messages, len(agent.messages))
        saved = Session.model_validate_json((engine.session_dir / f"{agent.id}.json").read_bytes())
        assert saved.messages == agent.messages
    finally:
        engine.close()


def test_repeat_call_streak_resets_on_different_args_or_parse_error(tmp_path: Path) -> None:
    @tool(name="ping", concurrency_safe=True)
    def ping(x: int) -> str:
        return f"pong:{x}"

    # 1. 11 次相同调用 + 1 次不同参数 + 1 次恢复相同调用 + STOP -> 不触发硬熔断
    steps: list[list[Delta] | Exception | Callable[[Request], Generator[Delta]]] = [
        *[_tool_deltas(ToolCall(id=f"c{i}", name="ping", arguments={"x": 1})) for i in range(11)],
        _tool_deltas(ToolCall(id="diff", name="ping", arguments={"x": 2})),
        _tool_deltas(ToolCall(id="after", name="ping", arguments={"x": 1})),
        _stop_deltas("全部完成"),
    ]
    gw = _ScriptedGateway(steps=steps)
    engine = AgentEngine(gw, home_dir=tmp_path / "diff")
    engine.register_tool(ping)
    agent = engine.create_agent(Profile(name="reset", prompt="sys", tools=["ping"], max_iterations=30), save=False)
    agent.set_model("mock")
    try:
        resp = agent.invoke("不断重连")
        assert resp.finish_reason == FinishReason.STOP
        assert resp.content == "全部完成"
    finally:
        engine.close()

    # 2. 11 次相同调用 + 1 次坏 JSON parse_error 断链 + 1 次相同调用 -> 不触发硬熔断
    steps_bad = [
        *[_tool_deltas(ToolCall(id=f"p{i}", name="ping", arguments={"x": 1})) for i in range(11)],
        _tool_deltas(ToolCall(id="bad", name="ping", arguments={}, parse_error="invalid json")),
        _tool_deltas(ToolCall(id="p12", name="ping", arguments={"x": 1})),
        _stop_deltas("坏JSON断链完成"),
    ]
    gw_bad = _ScriptedGateway(steps=steps_bad)
    eng_bad = AgentEngine(gw_bad, home_dir=tmp_path / "badjson")
    eng_bad.register_tool(ping)
    ag_bad = eng_bad.create_agent(Profile(name="bad", prompt="sys", tools=["ping"], max_iterations=30), save=False)
    ag_bad.set_model("mock")
    try:
        resp_bad = ag_bad.invoke("断链验证")
        assert resp_bad.finish_reason == FinishReason.STOP
        assert resp_bad.content == "坏JSON断链完成"
    finally:
        eng_bad.close()


def test_repeat_call_hard_limit_enforced_within_and_across_batches_without_extra_execution(tmp_path: Path) -> None:
    executed: list[str] = []

    def _side_effect(tag: str) -> str:
        executed.append(tag)
        return f"ok:{tag}"

    side_tool = LocalTool(_side_effect, name="side", concurrency_safe=False)
    profile = Profile(name="batch-limit", prompt="sys", tools=["side"], max_iterations=30)

    # 场景 1：单批 15 次 A -> 仅执行 12 次，第 13–15 次未执行但成对闭合，触发 count=12 告警
    executed.clear()
    gw1 = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="b1",
                    tool_calls=[ToolCall(id=f"a{i}", name="side", arguments={"tag": "A"}) for i in range(15)],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    eng1 = AgentEngine(gw1, home_dir=tmp_path / "b15")
    eng1.register_tool(side_tool)
    ag1 = eng1.create_agent(profile, save=False)
    ag1.set_model("mock")
    try:
        deltas1 = list(ag1.stream("单批15次"))
        assert len(executed) == 12
        warns1 = [d.payload for d in deltas1 if d.event == DeltaEvent.WARNING]
        assert len(warns1) == 1 and warns1[0]["code"] == "repeat_call_limit" and warns1[0]["count"] == 12
        validate_fork_prefix(ag1.messages, len(ag1.messages))
        assert len(ag1.messages[-1].tool_results) == 15
        assert all(r.is_error and "未执行" in r.content for r in ag1.messages[-1].tool_results[12:])
    finally:
        eng1.close()

    # 场景 2：单批 12 次 A + B -> B 绝不执行，仍触发 repeat_call_limit(tool="side", count=12)
    executed.clear()
    gw2 = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="b2",
                    tool_calls=[
                        *[ToolCall(id=f"a{i}", name="side", arguments={"tag": "A"}) for i in range(12)],
                        ToolCall(id="b_tail", name="side", arguments={"tag": "B"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    eng2 = AgentEngine(gw2, home_dir=tmp_path / "b12plus1")
    eng2.register_tool(side_tool)
    ag2 = eng2.create_agent(profile, save=False)
    ag2.set_model("mock")
    try:
        deltas2 = list(ag2.stream("单批12A加B"))
        assert executed == ["A"] * 12
        assert [d.payload["code"] for d in deltas2 if d.event == DeltaEvent.WARNING] == ["repeat_call_limit"]
        assert ag2.messages[-1].tool_results[-1].is_error is True
    finally:
        eng2.close()

    # 场景 3：前 11 步 A，下一步 [A, A, B]，只有第 12 次 A 进入审批与执行。
    executed.clear()
    approved: list[str] = []

    def approve(tool_call: ToolCall) -> bool:
        approved.append(tool_call.id)
        return True

    gw3 = _ScriptedGateway(
        steps=[
            *[_tool_deltas(ToolCall(id=f"s{i}", name="side", arguments={"tag": "A"})) for i in range(11)],
            [
                Delta(
                    id="cross",
                    tool_calls=[
                        ToolCall(id="a12", name="side", arguments={"tag": "A"}),
                        ToolCall(id="a13", name="side", arguments={"tag": "A"}),
                        ToolCall(id="b_after", name="other", arguments={"tag": "B"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
        ]
    )
    eng3 = AgentEngine(gw3, home_dir=tmp_path / "cross")
    eng3.register_tool(side_tool)
    eng3.register_tool(LocalTool(_side_effect, name="other", concurrency_safe=False))
    ag3 = eng3.create_agent(profile.model_copy(update={"tools": ["side", "other"]}), save=False, approve=approve)
    ag3.set_model("mock")
    try:
        deltas3 = list(ag3.stream("跨批命中"))
        assert executed == ["A"] * 12
        assert approved == [f"s{i}" for i in range(11)] + ["a12"]
        assert len(gw3.requests) == 12

        cross_index = next(i for i, d in enumerate(deltas3) if d.id == "cross")
        tool_events = deltas3[cross_index + 1:-1]
        assert [(d.event, d.payload["id"], d.payload.get("success")) for d in tool_events] == [
            (DeltaEvent.TOOL_START, "a12", None),
            (DeltaEvent.TOOL_END, "a12", True),
            (DeltaEvent.TOOL_START, "a13", None),
            (DeltaEvent.TOOL_END, "a13", False),
            (DeltaEvent.TOOL_START, "b_after", None),
            (DeltaEvent.TOOL_END, "b_after", False),
        ]
        assert [d for d in deltas3 if d.event == DeltaEvent.WARNING] == [deltas3[-1]]
        warning = deltas3[-1].payload
        assert (warning["code"], warning["tool"], warning["count"]) == (WarningCode.REPEAT_CALL_LIMIT.value, "side", 12)

        validate_fork_prefix(ag3.messages, len(ag3.messages))
        results = ag3.messages[-1].tool_results
        assert [(r.id, r.name, r.is_error) for r in results] == [
            ("a12", "side", False), ("a13", "side", True), ("b_after", "other", True),
        ]
        assert all("达到上限" in r.content and "未执行" in r.content for r in results[1:])
    finally:
        eng3.close()


def test_repeat_call_limit_propagates_as_fatal_error_in_subagent_and_agent_tool(tmp_path: Path) -> None:
    @tool(name="tick", concurrency_safe=True, read_only=True)
    def tick() -> str:
        return "ok"

    child_steps = [
        _tool_deltas(ToolCall(id=f"sub{i}", name="tick", arguments={}), resp_id=f"sub{i}")
        for i in range(12)
    ]

    # 1. AgentTool 传播 repeat_call_limit 为 ToolError
    gw_at = _ScriptedGateway(steps=list(child_steps))
    eng_at = AgentEngine(gw_at, home_dir=tmp_path / "at")
    eng_at.register_tool(tick)
    at = AgentTool(eng_at, Profile(name="sub", prompt="sys", tools=["tick"], max_iterations=30), model="mock", name="looper")
    try:
        with pytest.raises(ToolError, match="连续 12 次重复调用"):
            at.run("循环")
    finally:
        eng_at.close()

    # 2. delegate 工具传播 repeat_call_limit 为 is_error=True
    gw_sub = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p1", name=DELEGATE_TOOL_NAME, arguments={"task": "跑子任务"})),
            *child_steps,
            _stop_deltas("父级收尾"),
        ]
    )
    eng_sub = AgentEngine(gw_sub, home_dir=tmp_path / "sub")
    eng_sub.register_tool(tick)
    eng_sub.register_tool(delegate)
    parent = eng_sub.create_agent(
        Profile(name="parent", prompt="sys", tools=["tick", DELEGATE_TOOL_NAME], max_iterations=30),
        save=False,
    )
    parent.set_model("mock")
    try:
        resp = parent.invoke("派发")
        assert resp.finish_reason == FinishReason.STOP
        sub_result = parent.messages[3].tool_results[0]
        assert sub_result.is_error is True
        assert "连续 12 次重复调用" in sub_result.content
    finally:
        eng_sub.close()


# ---------------------------------------------------------------------------
# 2. 用户输入即时落盘与 _busy_lock 安全释放
# ---------------------------------------------------------------------------


def test_user_input_persisted_immediately_before_first_llm_step_and_survives_crash(tmp_path: Path) -> None:
    session_file_seen_mid_step: dict[str, Any] = {}

    def _failing_first_step(_request: Request) -> Generator[Delta]:
        # 在首步 LLM 推理尚未产出任何帧、且即将抛错崩溃时，核查磁盘 JSON 已含用户输入
        path = engine.session_dir / f"{agent.id}.json"
        assert path.is_file()
        loaded = Session.model_validate_json(path.read_text(encoding="utf-8"))
        session_file_seen_mid_step["messages"] = loaded.messages
        raise RuntimeError("模拟首步推理期崩退")
        yield  # pragma: no cover

    gw = _ScriptedGateway(steps=[_failing_first_step])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="persist", prompt="sys", tools=[]), save=True)
    agent.set_model("mock")
    try:
        att = Attachment(kind=AttachmentKind.FILE, name="spec.md", path=str(tmp_path / "spec.md"))
        with pytest.raises(RuntimeError, match="模拟首步推理期崩退"):
            list(agent.stream("不能丢失的超长用户需求", attachments=[att]))

        mid_msgs: list[Message] = session_file_seen_mid_step["messages"]
        assert mid_msgs[-1].role == Role.USER
        assert mid_msgs[-1].content == "不能丢失的超长用户需求"
        assert len(mid_msgs[-1].attachments) == 1

        reloaded = Session.model_validate_json((engine.session_dir / f"{agent.id}.json").read_text(encoding="utf-8"))
        assert reloaded.messages[-1].role == Role.USER
        assert reloaded.messages[-1].content == "不能丢失的超长用户需求"
    finally:
        engine.close()


def test_initial_save_failure_releases_busy_lock_without_masking_error_or_leaking_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gw = _ScriptedGateway(steps=[_stop_deltas("第二次成功")])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="diskerr", prompt="sys", tools=[]), save=True)
    agent.set_model("mock")
    try:
        save_calls: int = 0
        errors_to_raise: list[OSError] = [OSError("first-disk-error"), OSError("second-disk-error")]
        orig_save = agent.save_session

        def _flaky_save() -> None:
            nonlocal save_calls
            save_calls += 1
            if errors_to_raise:
                raise errors_to_raise.pop(0)
            orig_save()

        monkeypatch.setattr(agent, "save_session", _flaky_save)
        with pytest.raises(OSError, match="first-disk-error"):
            list(agent.stream("第一次写盘失败"))

        # 首次写盘失败必须仅调用一次 save_session、不掩盖原始异常、回滚未落盘消息并释放 _busy_lock
        assert save_calls == 1
        assert len(agent.messages) == 1
        assert agent.round_prompt == ""

        errors_to_raise.clear()
        resp = agent.invoke("第二次正常")
        assert resp.finish_reason == FinishReason.STOP
        assert resp.content == "第二次成功"
        assert all(m.content != "第一次写盘失败" for m in gw.requests[-1].messages)
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 3. 被动溢出摘要失败显式报错（不执行确定性跳段降级）
# ---------------------------------------------------------------------------


def test_passive_overflow_summary_failure_without_pruning_emits_warning_and_reraises(
    tmp_path: Path,
) -> None:
    # 场景：已有旧摘要 -> 新轮请求触发上下文溢出 -> 摘要请求失败且无可剪枝超长工具 ->
    # 发 WARNING(code="compaction_failed") 并重抛原溢出异常，保持既有 summary/offset/epoch 原状
    gw = _ScriptedGateway(
        steps=[
            RuntimeError("This model's maximum context length is 128000 tokens"),
            [Delta(id="sum-err", event=DeltaEvent.ERROR, payload={"message": "摘要服务不可用"}, finish_reason=FinishReason.ERROR)],
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    profile = Profile(name="overflow-fail-loud", prompt="sys", tools=[])
    agent = engine.create_agent(profile, save=True)
    agent.set_model("mock")

    agent.session.summary = "既有旧摘要：已完成模块 A 设计。"
    agent.session.messages.extend([
        Message(role=Role.USER, content="历史任务1：请记住关键参数 ALPHA_MAGIC_42。" + "背景说明与约束细节。" * 40),
        Message(
            role=Role.ASSISTANT,
            content="好的，已记录 ALPHA_MAGIC_42。" + "已完整核对全部配置与边界条件。" * 40,
            usage=Usage(input_tokens=90_000, output_tokens=50),
        ),
    ])
    agent.session.offset = 1
    old_epoch = agent.session.history_epoch
    try:
        collected: list[Delta] = []
        with pytest.raises(RuntimeError, match="maximum context length"):
            for delta in agent.stream("请确认早先提到的参数"):
                collected.append(delta)

        warnings = [d.payload for d in collected if d.event == DeltaEvent.WARNING]
        assert len(warnings) == 1
        assert warnings[0]["code"] == WarningCode.COMPACTION_FAILED
        assert agent.session.summary == "既有旧摘要：已完成模块 A 设计。"
        assert agent.session.offset == 1
        assert agent.session.history_epoch == old_epoch
    finally:
        engine.close()


def test_active_compaction_failure_never_degrades(tmp_path: Path) -> None:
    # 1. 手动 compact() 摘要失败 -> 保持 summary/offset 原状，绝不降级
    gw1 = _ScriptedGateway(
        steps=[
            [Delta(id="s1", event=DeltaEvent.ERROR, payload={"message": "摘要报错"}, finish_reason=FinishReason.ERROR)],
        ]
    )
    eng1 = AgentEngine(gw1, home_dir=tmp_path / "manual")
    ag1 = eng1.create_agent(Profile(name="m", prompt="sys", tools=[]), save=False)
    ag1.set_model("mock")
    ag1.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答"),
        Message(role=Role.USER, content="新问"),
        Message(role=Role.ASSISTANT, content="新答"),
    ])
    try:
        compacted, warning = ag1.compact()
        assert compacted is False
        assert warning is not None
        assert ag1.session.summary == ""
        assert ag1.session.offset == 1
    finally:
        eng1.close()

    # 2. 主动轮前压缩摘要失败 -> 发 compaction_failed，绝不降级
    gw2 = _ScriptedGateway(
        steps=[
            [Delta(id="s2", event=DeltaEvent.ERROR, payload={"message": "主动摘要失败"}, finish_reason=FinishReason.ERROR)],
            _stop_deltas("照常回答"),
        ]
    )
    eng2 = AgentEngine(gw2, home_dir=tmp_path / "proactive")
    ag2 = eng2.create_agent(
        Profile(name="p", prompt="sys", tools=[], compaction_threshold=5, compaction_turns=1),
        save=False,
    )
    ag2.set_model("mock")
    ag2.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=100, output_tokens=5)),
    ])
    try:
        deltas = list(ag2.stream("新问"))
        warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
        assert [w["code"] for w in warnings] == ["compaction_failed"]
        assert ag2.session.summary == ""
        assert ag2.session.offset == 1
    finally:
        eng2.close()


def test_passive_overflow_does_not_degrade_when_pruning_sufficiently_relieves(tmp_path: Path) -> None:
    # 存在足够大的可剪枝旧工具输出（>= 15% token 降幅）时，即使摘要失败也不执行确定性降级
    gw = _ScriptedGateway(
        steps=[
            RuntimeError("prompt is too long: exceeds maximum context window"),
            [Delta(id="s-fail", event=DeltaEvent.ERROR, payload={"message": "摘要报错"}, finish_reason=FinishReason.ERROR)],
            _stop_deltas("剪枝已足够缓解"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="prune-ok", prompt="sys", tools=[]), save=False)
    agent.set_model("mock")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="t1", name="read", arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="t1", name="read", content="A" * 40_000)]),
        Message(role=Role.ASSISTANT, content="旧答"),
    ])
    try:
        deltas = list(agent.stream("新问"))
        warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
        assert [w["code"] for w in warnings] == ["compaction_failed"]
        assert agent.session.summary == ""
        assert agent.session.offset == 1
        assert "".join(d.content or "" for d in deltas) == "剪枝已足够缓解"
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 4a. MCP _submit 协作取消（慢工具秒级取消，不苦等 60s）
# ---------------------------------------------------------------------------


def _make_slow_mcp_sdk(
    started_event: threading.Event,
    cancelled_event: threading.Event,
    *,
    sleep_seconds: float = 30.0,
) -> McpSdk:
    class _FakeTool:
        def __init__(self, name: str) -> None:
            self.name = name
            self.description = "slow tool"
            self.inputSchema = {"type": "object", "properties": {}}

    class _FakeListResult:
        def __init__(self) -> None:
            self.tools = [_FakeTool("slow_op")]
            self.nextCursor = None

    class _FakeSession:
        def __init__(self, _r: Any, _w: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def initialize(self) -> None:
            return None

        async def list_tools(self, **_kwargs: Any) -> _FakeListResult:
            return _FakeListResult()

        async def call_tool(self, _name: str, _args: dict[str, Any], **_kwargs: Any) -> str:
            started_event.set()
            try:
                await asyncio.sleep(sleep_seconds)
            except asyncio.CancelledError:
                cancelled_event.set()
                raise
            return "never-reached"

    @asynccontextmanager
    async def _stdio_client(_params: Any) -> AsyncGenerator[tuple[object, object]]:
        yield object(), object()

    return McpSdk(
        client_session=_FakeSession,
        stdio_server_parameters=lambda **kw: kw,
        stdio_client=_stdio_client,
        sse_client=_stdio_client,
        streamable_http_client=_stdio_client,
    )


def test_mcp_submit_cooperative_cancel_aborts_slow_tool_within_subsecond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    cancelled = threading.Event()
    sdk = _make_slow_mcp_sdk(started, cancelled, sleep_seconds=30.0)
    monkeypatch.setattr("vnag.mcp.import_mcp_sdk", lambda: sdk)

    cfg = {"slow": McpServerConfig(name="slow", transport="stdio", command="fake")}
    gw = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="m1", name="slow_slow_op", arguments={})),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path, mcp_configs=cfg)
    engine.init()
    agent = engine.create_agent(Profile(name="mcp-cancel", prompt="sys", tools=["slow_slow_op"]), save=False)
    agent.set_model("mock")
    try:
        assert engine._mcp_manager.wait_until_ready(timeout=5.0)

        # 1. 直接 execute_tool 预取消：不进入后台调用
        with pytest.raises(ToolError, match="已中止，未执行"):
            engine._mcp_manager.execute_tool("slow_slow_op", {}, timeout=30.0, cancel_check=lambda: True)
        assert not started.is_set()

        # 2. 在 TaskAgent.stream() 执行慢 MCP 工具期间调用 abort_stream()，应在 < 1.5s 内返回（远小于 30s/60s）
        def _abort_once_started() -> None:
            assert started.wait(timeout=5.0)
            agent.abort_stream()

        aborter = threading.Thread(target=_abort_once_started)
        aborter.start()
        t0 = time.monotonic()
        list(agent.stream("执行慢 MCP"))
        elapsed = time.monotonic() - t0
        aborter.join(timeout=2.0)

        assert elapsed < 1.5, f"MCP 慢工具取消耗时过长: {elapsed:.2f}s"
        assert cancelled.wait(timeout=2.0), "后台 MCP asyncio Task 应收到取消信号"
        assert agent.aborted is True
        # 历史已成对闭合，且标注执行结果未知
        validate_fork_prefix(agent.messages, len(agent.messages))
        tr = agent.messages[-1].tool_results[0]
        assert tr.is_error is True
        assert "执行结果未知" in tr.content
        # 等待后台任务退出清理后再断言 in_flight 归零，消除调度竞态
        runtime = engine._mcp_manager._runtimes["slow"]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and runtime.in_flight != 0:
            time.sleep(0.01)
        assert runtime.in_flight == 0

        # 3. cancel_check 在任务已完成瞬间命中 -> 返回已知完成结果而非误报未知；cancel_check 抛错时清理协程
        async def _instant_ok() -> str:
            return "completed-known"

        assert (
            engine._mcp_manager._submit(
                _instant_ok(),
                timeout=5.0,
                cancel_check=lambda: False,
            )
            == "completed-known"
        )

        class _DoneFuture:
            def cancel(self) -> bool:
                return False

            def done(self) -> bool:
                return True

            def cancelled(self) -> bool:
                return False

            def result(self, timeout: float | None = None) -> str:
                return "already-finished"

        async def _noop() -> str:
            return "unused"

        orig_run = asyncio.run_coroutine_threadsafe
        coro_inner = _noop()

        def _fake_submit(coro: Any, _loop: Any) -> Any:
            coro.close()
            coro_inner.close()
            return _DoneFuture()

        monkeypatch.setattr("vnag.mcp.asyncio.run_coroutine_threadsafe", _fake_submit)
        cancel_calls = iter([False, True])
        assert (
            engine._mcp_manager._submit(
                coro_inner,
                timeout=5.0,
                cancel_check=lambda: next(cancel_calls),
            )
            == "already-finished"
        )
        monkeypatch.setattr("vnag.mcp.asyncio.run_coroutine_threadsafe", orig_run)

        def _boom() -> bool:
            raise ValueError("cancel-hook-error")

        coro_unstarted = _noop()
        with pytest.raises(ValueError, match="cancel-hook-error"):
            engine._mcp_manager._submit(coro_unstarted, timeout=5.0, cancel_check=_boom)
        import inspect

        assert inspect.getcoroutinestate(coro_unstarted) == inspect.CORO_CLOSED
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 4b. AgentTool 继承活跃 SubagentContext（parent_approve & aborted_check）
# ---------------------------------------------------------------------------


def test_agent_tool_inherits_parent_approve_and_fail_closed_on_legacy_engine(tmp_path: Path) -> None:
    executed: list[str] = []

    def _danger(action: str) -> str:
        executed.append(action)
        return f"ran:{action}"

    danger_tool = LocalTool(_danger, name="danger", concurrency_safe=False)

    # 1. 父会话 approve 拒绝子工具 -> AgentTool 子会话写工具被拦截，绝不执行
    gw_deny = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p1", name="delegate", arguments={"task": "请执行危险操作", "agent": "agent_worker"})),
            _tool_deltas(ToolCall(id="c1", name="danger", arguments={"action": "drop"})),
            _stop_deltas("子代理报告被拒"),
            _stop_deltas("父代理结束"),
        ]
    )
    eng = AgentEngine(gw_deny, home_dir=tmp_path / "deny")
    eng.register_tool(danger_tool)
    sub_profile = Profile(name="worker", prompt="sys", tools=["danger"])
    agent_tool = AgentTool(eng, sub_profile, model="mock", name="worker")
    eng.register_tool(agent_tool)

    approved_calls: list[str] = []

    def _approve(tc: ToolCall) -> bool:
        approved_calls.append(tc.name)
        return tc.name != "danger"

    parent = eng.create_agent(
        Profile(name="parent", prompt="sys", tools=[agent_tool.name]),
        save=False,
        approve=_approve,
    )
    parent.set_model("mock")
    try:
        resp = parent.invoke("触发子工具")
        assert resp.finish_reason == FinishReason.STOP
        assert executed == []
        assert approved_calls == [agent_tool.name, "danger"]
        # 子代理收到审批拒绝结果
        child_result_req = gw_deny.requests[2]
        assert child_result_req.messages[-1].tool_results[0].is_error is True
        assert "未通过审批" in child_result_req.messages[-1].tool_results[0].content
    finally:
        eng.close()

    # 2. 父会话 approve 放行子工具 -> 正常执行
    gw_allow = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p2", name="delegate", arguments={"task": "请执行", "agent": "agent_worker"})),
            _tool_deltas(ToolCall(id="c2", name="danger", arguments={"action": "safe"})),
            _stop_deltas("子代理完成"),
            _stop_deltas("父代理完成"),
        ]
    )
    eng2 = AgentEngine(gw_allow, home_dir=tmp_path / "allow")
    eng2.register_tool(danger_tool)
    at2 = AgentTool(eng2, sub_profile, model="mock", name="worker")
    eng2.register_tool(at2)
    parent2 = eng2.create_agent(
        Profile(name="parent", prompt="sys", tools=[at2.name]),
        save=False,
        approve=lambda _tc: True,
    )
    parent2.set_model("mock")
    try:
        resp2 = parent2.invoke("放行子工具")
        assert resp2.finish_reason == FinishReason.STOP
        assert executed == ["safe"]
    finally:
        eng2.close()

    # 3. 旧版两参数引擎子类在父会话存在 approve 时 fail-closed 报错（不静默丢失审批）
    class _LegacyEngine(AgentEngine):
        def create_agent(self, profile: Profile, save: bool = False) -> TaskAgent:  # type: ignore[override]
            return super().create_agent(profile, save=save)

    gw_leg = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p3", name="delegate", arguments={"task": "hi", "agent": "agent_leg"})),
            _stop_deltas("父兜底"),
        ]
    )
    leg_eng = _LegacyEngine(gw_leg, home_dir=tmp_path / "legacy")
    leg_tool = AgentTool(leg_eng, Profile(name="s", prompt="sys", tools=[]), model="mock", name="leg")
    leg_eng.register_tool(leg_tool)
    leg_parent = TaskAgent(
        leg_eng,
        Profile(name="p", prompt="sys", tools=[leg_tool.name]),
        Session(id="leg-parent", profile="p", name="p", model="mock"),
        save=False,
        approve=lambda _tc: True,
    )
    try:
        leg_parent.invoke("旧引擎审批")
        tr = leg_parent.messages[3].tool_results[0]
        assert tr.is_error is True
        assert "TypeError" in tr.content
    finally:
        leg_eng.close()


def test_agent_tool_inherits_parent_abort_signal_mid_stream(tmp_path: Path) -> None:
    child_started = threading.Event()
    proceed = threading.Event()

    def _child_stream(_request: Request) -> Generator[Delta]:
        child_started.set()
        yield Delta(id="c-1", content="部分输出")
        proceed.wait(timeout=5.0)
        yield Delta(id="c-2", content="不应继续", finish_reason=FinishReason.STOP)

    gw = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p1", name="delegate", arguments={"task": "慢子代理", "agent": "agent_slow"})),
            _child_stream,
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    at = AgentTool(engine, Profile(name="slow", prompt="sys", tools=[]), model="mock", name="slow")
    engine.register_tool(at)
    parent = engine.create_agent(Profile(name="parent", prompt="sys", tools=[at.name]), save=False)
    parent.set_model("mock")
    try:
        def _abort_parent() -> None:
            assert child_started.wait(timeout=5.0)
            parent.abort_stream()
            proceed.set()

        t = threading.Thread(target=_abort_parent)
        t.start()
        list(parent.stream("启动慢子代理"))
        t.join(timeout=2.0)

        assert parent.aborted is True
        validate_fork_prefix(parent.messages, len(parent.messages))
        tr = parent.messages[-1].tool_results[0]
        assert tr.is_error is True
        assert "已随父会话中止" in tr.content
        # 临时子代理已彻底清理，engine._agents 仅剩父会话
        assert list(engine._agents.keys()) == [parent.id]
    finally:
        engine.close()


@pytest.mark.parametrize("call", [
    ToolCall(id="p1", name="delegate", arguments={"task": "写文件", "agent": "agent_worker"}),
    ToolCall(id="p1", name=DELEGATE_TOOL_NAME, arguments={"task": "读取数据"}),
])
def test_parent_abort_during_child_approve_blocks_tool_execution(tmp_path: Path, call: ToolCall) -> None:
    probe_calls: int = 0

    def _probe() -> str:
        nonlocal probe_calls
        probe_calls += 1
        return "completed"

    grant = "agent_worker" if "agent" in call.arguments else DELEGATE_TOOL_NAME
    probe_tool = LocalTool(_probe, name="probe", read_only=grant == DELEGATE_TOOL_NAME)
    gw = _ScriptedGateway(
        steps=[
            _tool_deltas(call),
            _tool_deltas(ToolCall(id="c1", name="probe", arguments={})),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    engine.register_tool(probe_tool)
    at = AgentTool(engine, Profile(name="worker", prompt="sys", tools=["probe"]), model="mock", name="worker")
    engine.register_tool(at)
    engine.register_tool(delegate)

    def _approve(tc: ToolCall) -> bool:
        if tc.name == "probe":
            # 即使子工具审批返回 True，期间触发的父会话取消也会拦截执行。
            parent.abort_stream()
        return True

    parent = engine.create_agent(
        Profile(name="parent", prompt="sys", tools=[grant, "probe"]),
        save=False,
        approve=_approve,
    )
    parent.set_model("mock")
    try:
        list(parent.stream("测试父审批期间中止"))
        assert parent.aborted is True
        assert probe_calls == 0
        validate_fork_prefix(parent.messages, len(parent.messages))
    finally:
        engine.close()


def test_stale_concurrent_tool_thread_cannot_abort_subsequent_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 复现并守卫 P0-1：旧轮并发只读线程滞留在 _evaluate_tool_access()，在第二轮活跃运行且排队转向时恢复，
    # 绝不能调用 abort_stream() 污染第二轮的 aborted、_cancel_event 或转向队列。
    turn1_eval_entered = threading.Event()
    turn1_eval_release = threading.Event()
    turn2_step_entered = threading.Event()
    turn2_step_release = threading.Event()
    executed_ids: list[str] = []

    @tool(name="ro_probe", concurrency_safe=True)
    def ro_probe(tag: str) -> str:
        executed_ids.append(tag)
        return f"ok:{tag}"

    def _turn2_step(_req: Request) -> Generator[Delta]:
        turn2_step_entered.set()
        turn2_step_release.wait(timeout=5.0)
        yield Delta(id="t2-1", content="第二轮第一段", finish_reason=FinishReason.STOP)

    gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="t1",
                    tool_calls=[
                        ToolCall(id="c1", name="ro_probe", arguments={"tag": "old-1"}),
                        ToolCall(id="c2", name="ro_probe", arguments={"tag": "old-2"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _turn2_step,
            _stop_deltas("第二轮响应转向完成", resp_id="t2-2"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    engine.register_tool(ro_probe)
    agent = engine.create_agent(Profile(name="cross-turn", prompt="sys", tools=["ro_probe"]), save=False)
    agent.set_model("mock")

    orig_eval = agent._evaluate_tool_access
    c1_eval_count = 0

    def _delayed_eval(tool_call: ToolCall, allowed_tools: tuple[str, ...] | None = None) -> tuple[ToolResult | None, str]:
        nonlocal c1_eval_count
        if tool_call.id == "c1":
            c1_eval_count += 1
            # 第 1 次在 stream() 主线程预检直接放行，第 2 次在并发工作线程 _execute_tool() 内卡住以复现跨轮残留
            if c1_eval_count == 2:
                turn1_eval_entered.set()
                turn1_eval_release.wait(timeout=5.0)
        return orig_eval(tool_call, allowed_tools)

    monkeypatch.setattr(agent, "_evaluate_tool_access", _delayed_eval)
    try:
        # 1. 第一轮并发只读工具进入 _evaluate_tool_access 后立即中止第一轮
        turn1_done = threading.Event()

        def _run_turn1() -> None:
            list(agent.stream("第一轮"))
            turn1_done.set()

        t1 = threading.Thread(target=_run_turn1)
        t1.start()
        assert turn1_eval_entered.wait(timeout=5.0)
        agent.abort_stream()
        assert turn1_done.wait(timeout=5.0)
        t1.join(timeout=2.0)

        # 2. 启动第二轮并排队转向，在第二轮活跃期放行第一轮残留线程
        turn2_deltas: list[Delta] = []
        turn2_done = threading.Event()

        def _run_turn2() -> None:
            turn2_deltas.extend(agent.stream("第二轮"))
            turn2_done.set()

        t2 = threading.Thread(target=_run_turn2)
        t2.start()
        assert turn2_step_entered.wait(timeout=5.0)
        turn2_cancel = agent._cancel_event
        assert agent.steer("第二轮转向不被污染") is True

        # 放行第一轮残留线程并稍等其穿过 _execute_tool() 检查点
        turn1_eval_release.set()
        time.sleep(0.15)
        assert agent.aborted is False
        assert turn2_cancel.is_set() is False
        assert agent.pending_steers == 1

        turn2_step_release.set()
        assert turn2_done.wait(timeout=5.0)
        t2.join(timeout=2.0)

        assert agent.aborted is False
        assert any(d.event == DeltaEvent.STEER for d in turn2_deltas)
        assert any("第二轮响应转向完成" in (d.content or "") for d in turn2_deltas)
        assert "old-1" not in executed_ids
    finally:
        turn1_eval_release.set()
        turn2_step_release.set()
        engine.close()


def test_parent_abort_stops_child_summary_and_concurrent_wait(tmp_path: Path) -> None:
    # 1. 父会话中止贯穿子代理内部滚动摘要循环，不再发起后续摘要分片也不提交摘要
    summary_entered = threading.Event()
    summary_release = threading.Event()
    summary_calls = 0

    def _slow_summary(_req: Request) -> Generator[Delta]:
        nonlocal summary_calls
        summary_calls += 1
        summary_entered.set()
        yield Delta(id="sum-1", content="半段摘要")
        summary_release.wait(timeout=5.0)
        yield Delta(id="sum-1", content="尾段", finish_reason=FinishReason.STOP)

    gw_sum = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p1", name="delegate", arguments={"task": "触发摘要", "agent": "agent_worker"})),
            RuntimeError("This model's maximum context length is 2000 tokens"),
            _slow_summary,
        ]
    )
    eng_sum = AgentEngine(gw_sum, home_dir=tmp_path / "child_sum")
    at_sum = AgentTool(eng_sum, Profile(name="worker", prompt="sys", tools=[]), model="mock", name="worker")
    eng_sum.register_tool(at_sum)
    parent_sum = eng_sum.create_agent(Profile(name="parent", prompt="sys", tools=[at_sum.name]), save=False)
    parent_sum.set_model("mock")
    try:
        done = threading.Event()

        def _run() -> None:
            list(parent_sum.stream("父任务"))
            done.set()

        t = threading.Thread(target=_run)
        t.start()
        assert summary_entered.wait(timeout=5.0)
        parent_sum.abort_stream()
        summary_release.set()
        assert done.wait(timeout=5.0)
        t.join(timeout=2.0)
        assert summary_calls == 1
        assert parent_sum.aborted is True
    finally:
        summary_release.set()
        eng_sum.close()

    # 2. 父会话中止贯穿子代理已全部启动的并发只读等待循环，无需等待慢工具自然结束
    slow_started = threading.Event()
    slow_release = threading.Event()

    @tool(name="slow_ro", concurrency_safe=True)
    def slow_ro(slot: int) -> str:
        slow_started.set()
        slow_release.wait(timeout=10.0)
        return f"slot-{slot}"

    gw_conc = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="p1", name="delegate", arguments={"task": "并发等待", "agent": "agent_conc"})),
            [
                Delta(
                    id="c1",
                    tool_calls=[
                        ToolCall(id="r1", name="slow_ro", arguments={"slot": 1}),
                        ToolCall(id="r2", name="slow_ro", arguments={"slot": 2}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
        ]
    )
    eng_conc = AgentEngine(gw_conc, home_dir=tmp_path / "child_conc")
    eng_conc.register_tool(slow_ro)
    at_conc = AgentTool(eng_conc, Profile(name="conc", prompt="sys", tools=["slow_ro"]), model="mock", name="conc")
    eng_conc.register_tool(at_conc)
    parent_conc = eng_conc.create_agent(Profile(name="parent2", prompt="sys", tools=[at_conc.name]), save=False)
    parent_conc.set_model("mock")
    try:
        done2 = threading.Event()

        def _run2() -> None:
            list(parent_conc.stream("父并发"))
            done2.set()

        t2 = threading.Thread(target=_run2)
        t2.start()
        assert slow_started.wait(timeout=5.0)
        t_abort = time.monotonic()
        parent_conc.abort_stream()
        assert done2.wait(timeout=2.0)
        assert time.monotonic() - t_abort < 1.5
        t2.join(timeout=2.0)
    finally:
        slow_release.set()
        eng_conc.close()
