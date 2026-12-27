"""轻量内存 steer() 轮中转向与 GUI / TUI / ACP 三端联动离线单元测试。"""

import asyncio
from collections.abc import Callable, Generator
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from vnag.agent import MAX_PROTOCOL_ERROR_STREAK
from vnag.compaction import MAX_REPEAT_TOOL_CALLS, has_user_input, validate_fork_prefix
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role, WarningCode
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.local import tool
from vnag.object import (
    Attachment,
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    Usage,
)
from vnag.storage import SessionStore
from vnag.tui.worker import InteractionGate, SteerInjected, TuiTurnTracer, TurnFinished, TurnNotice, TurnRunner, WorkerEvent
from vnag.utility import use_home_dir


class _ScriptedGateway(BaseGateway):
    """支持同步步骤回调与事件屏障的离线测试网关。"""

    default_name: str = "MockSteer"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | Exception | Callable[[Request], Generator[Delta]]],
        *,
        models: list[ModelInfo] | None = None,
    ) -> None:
        super().__init__()
        self._steps = list(steps)
        self._models = models or [
            ModelInfo(
                id="steer-model",
                provider="mock",
                name="Steer Model",
                context_window=100_000,
                max_output_tokens=8_192,
                reasoning_efforts=["low", "high"],
            )
        ]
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


def _stop_deltas(text: str, *, resp_id: str = "r") -> list[Delta]:
    return [
        Delta(id=resp_id, content=text),
        Delta(id=resp_id, usage=Usage(input_tokens=10, output_tokens=5), finish_reason=FinishReason.STOP),
    ]


def _tool_deltas(call: ToolCall, *, resp_id: str = "tc") -> list[Delta]:
    return [Delta(id=resp_id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)]


# ---------------------------------------------------------------------------
# 1. 核心 TaskAgent.steer() 契约测试
# ---------------------------------------------------------------------------


def test_steer_rejected_when_idle_or_empty(tmp_path: Path) -> None:
    gw = _ScriptedGateway(steps=[])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="idle", prompt="sys", tools=[]), save=False)
    agent.set_model("steer-model")
    try:
        assert agent.pending_steers == 0
        assert agent.steer("空闲期不应入队") is False
        assert agent.steer("   ") is False
        assert agent.pending_steers == 0
        assert agent.clear_steers() == 0
    finally:
        engine.close()


def test_steer_mid_tool_and_pre_stop_injection_as_independent_user_messages_and_gateway_conversion(
    tmp_path: Path,
) -> None:
    # 验证：
    # 1) 工具执行期排队两条转向 -> 工具闭合后先消费第 1 条（独立 Role.USER，绝不并入 tool_results）；
    # 2) CompletionGateway._convert_messages 完整保留 role="tool" 与紧邻的 role="user" 正文；
    # 3) 第 2 步返回 STOP 前继续消费第 2 条转向；
    # 4) round_prompt / round_start 始终保持原始任务不漂移；has_user_input / fork / reload 语义一致。
    init_file = tmp_path / "init.txt"
    init_file.write_text("init-content", encoding="utf-8")
    extra_file = tmp_path / "extra.txt"
    extra_file.write_text("extra-content", encoding="utf-8")
    steer_att = Attachment(kind=AttachmentKind.FILE, name="extra.txt", path=str(extra_file))
    queued_in_tool = False

    @tool(name="work", concurrency_safe=True)
    def work(step: int) -> str:
        nonlocal queued_in_tool
        if not queued_in_tool:
            queued_in_tool = True
            assert agent.steer("转向1：改测模块 B", attachments=[steer_att]) is True
            assert agent.steer("转向2：顺便输出总结") is True
            assert agent.pending_steers == 2
        return f"step-{step}-ok"

    gw = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="c1", name="work", arguments={"step": 1}), resp_id="s1"),
            _stop_deltas("按转向1执行完成", resp_id="s2"),
            _stop_deltas("已按转向2输出总结", resp_id="s3"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    engine.register_tool(work)
    profile = Profile(name="steer", prompt="sys", tools=["work"])
    engine.add_profile(profile)
    agent = engine.create_agent(profile, save=True)
    agent.set_model("steer-model")
    orig_att = Attachment(kind=AttachmentKind.FILE, name="init.txt", path=str(tmp_path / "init.txt"))
    try:
        deltas = list(agent.stream("原始任务：重构模块 A", attachments=[orig_att]))
        steer_events = [d for d in deltas if d.event == DeltaEvent.STEER]
        assert len(steer_events) == 2
        assert steer_events[0].payload["content"] == "转向1：改测模块 B"
        assert steer_events[0].payload["remaining"] == 1
        assert steer_events[0].payload["attachment_count"] == 1
        assert steer_events[1].payload["content"] == "转向2：顺便输出总结"
        assert steer_events[1].payload["remaining"] == 0
        assert agent.pending_steers == 0

        # 验证第 2 次请求（工具闭合 + 转向1）历史结构：tool_results 消息与转向消息严格分离！
        req2_msgs = gw.requests[1].messages
        assert req2_msgs[-2].role == Role.USER
        assert req2_msgs[-2].tool_results and req2_msgs[-2].content == ""
        assert req2_msgs[-1].role == Role.USER
        assert not req2_msgs[-1].tool_results
        assert req2_msgs[-1].content == "转向1：改测模块 B"
        assert has_user_input(req2_msgs[-1]) is True
        assert has_user_input(req2_msgs[-2]) is False

        # 验证 CompletionGateway._convert_messages 不会丢弃转向消息正文
        cg = CompletionGateway()
        converted = cg._convert_messages(req2_msgs)
        assert converted[-2]["role"] == "tool"
        assert converted[-2]["content"] == "step-1-ok"
        assert converted[-1]["role"] == "user"
        assert "转向1：改测模块 B" in str(converted[-1]["content"])

        # 验证第 3 次请求包含转向2
        req3_msgs = gw.requests[2].messages
        assert req3_msgs[-1].role == Role.USER
        assert req3_msgs[-1].content == "转向2：顺便输出总结"

        # 验证 round_prompt / round_start 始终锚定原始任务不漂移，且原始附件保留在首条用户消息中
        assert agent.round_prompt == "原始任务：重构模块 A"
        assert len(agent.messages[1].attachments) == 1
        assert agent.messages[1].attachments[0].name == "init.txt"
        assert agent.round_start == 1
        validate_fork_prefix(agent.messages, len(agent.messages))

        # 从磁盘冷加载后，已持久化的转向消息被 _init_round 识别为有效用户输入
        eng_reload = AgentEngine(gw, home_dir=tmp_path)
        eng_reload.init()
        try:
            reloaded = eng_reload.get_agent(agent.id)
            assert reloaded is not None
            assert reloaded.round_prompt == "转向2：顺便输出总结"
            validate_fork_prefix(reloaded.messages, len(reloaded.messages))
        finally:
            eng_reload.close()

        # fork() 可从首轮转向前的合法平衡前缀分叉，不影响当前会话历史
        forked = agent.fork(message_count=4, save=False)
        try:
            assert forked.round_prompt == "原始任务：重构模块 A"
            assert len(forked.messages) == 4
            assert len(agent.messages) == 8
        finally:
            forked.close()
    finally:
        engine.close()


@pytest.mark.parametrize("steer_after", ["tools", "stop"])
@pytest.mark.parametrize("counter", ["repeat", "protocol_error"])
def test_steer_resets_tool_counters(tmp_path: Path, steer_after: str, counter: str) -> None:
    @tool
    def work() -> str:
        return "完成"

    # 转向前离熔断只差一次。重复按调用计数，协议错误按整批计数。
    steps: list[list[Delta] | Exception | Callable[[Request], Generator[Delta]]] = []
    if counter == "repeat":
        calls = [ToolCall(id=str(i), name="work", arguments={}) for i in range(MAX_REPEAT_TOOL_CALLS)]
        steps.append([Delta(id="tools", tool_calls=calls[:-1], finish_reason=FinishReason.TOOL_CALLS)])
    else:
        calls = [ToolCall(id=str(i), name="missing", arguments={}) for i in range(MAX_PROTOCOL_ERROR_STREAK)]
        for call in calls[:-2]:
            steps.append(_tool_deltas(call))
        steps.append(_tool_deltas(calls[-2], resp_id="tools"))

    if steer_after == "stop":
        steps.append(_stop_deltas("准备结束", resp_id="stop"))
    steps.extend([_tool_deltas(calls[-1]), _stop_deltas("已完成")])
    gateway = _ScriptedGateway(steps)
    engine = AgentEngine(gateway, home_dir=tmp_path)
    engine.register_tool(work)
    agent = engine.create_agent(Profile(name="转向", prompt="系统", tools=["work"]), save=False)
    agent.set_model("steer-model")
    try:
        events: list[DeltaEvent] = []
        for delta in agent.stream("任务"):
            if delta.id == steer_after and delta.finish_reason is not None:
                assert agent.steer("继续")
            if delta.event in (DeltaEvent.STEER, DeltaEvent.WARNING):
                events.append(delta.event)
        assert events == [DeltaEvent.STEER]
        assert len(gateway.requests) == len(steps)
        assert agent.messages[-1].content == "已完成"
        last_result = agent.messages[-2].tool_results[0]
        assert last_result.id == calls[-1].id
        assert last_result.is_error == (counter == "protocol_error")
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("failed_write", "expected_writes"),
    [
        ("results", ["task", "results", "results"]),  # 结果写入失败，收尾再试一次
        ("steer", ["task", "results", "steer"]),  # 转向写入失败，撤回转向后不再写盘
    ],
)
def test_tool_results_survive_session_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_write: str, expected_writes: list[str]
) -> None:
    @tool
    def work() -> str:
        return "已完成"

    call = ToolCall(id="c1", name="work", arguments={})
    gateway = _ScriptedGateway(steps=[_tool_deltas(call)])
    engine = AgentEngine(gateway, home_dir=tmp_path)
    engine.register_tool(work)
    agent = engine.create_agent(Profile(name="steer", prompt="系统", tools=["work"]), save=True)
    agent.set_model("steer-model")
    writes: list[str] = []
    save = SessionStore.save

    def fail_once(store: SessionStore, session: Session, *args: Any, **kwargs: Any) -> str:
        if session.id == agent.id:
            last = session.messages[-1]
            stage = "results" if last.tool_results else last.content
            writes.append(stage)
            if stage == failed_write and writes.count(stage) == 1:
                raise OSError("会话正文写入失败")
        return save(store, session, *args, **kwargs)

    monkeypatch.setattr(SessionStore, "save", fail_once)
    events: list[DeltaEvent] = []
    try:
        with pytest.raises(OSError, match="会话正文写入失败"):
            for delta in agent.stream("task"):
                if delta.event is not None:
                    events.append(delta.event)
                if delta.event == DeltaEvent.TOOL_START:
                    assert agent.steer("steer")

        assert writes == expected_writes
        assert events == [DeltaEvent.TOOL_START, DeltaEvent.TOOL_END]
        assert len(gateway.requests) == 1
        assert agent.messages[-2].tool_calls == [call]
        results = agent.messages[-1].tool_results
        assert [(result.id, result.content, result.is_error) for result in results] == [("c1", "已完成", False)]
        assert engine.export_session(agent.id).messages == agent.messages
    finally:
        engine.close()


def test_steer_queue_cleared_on_abort_and_max_iterations(tmp_path: Path) -> None:
    # 1. abort_stream() 立即清空队列，且中止后不再受理新 steer()
    entered = threading.Event()
    release = threading.Event()
    driver_errors: list[BaseException] = []

    def _blocking_step(_req: Request) -> Generator[Delta]:
        entered.set()
        release.wait(timeout=5.0)
        yield Delta(id="b1", content="partial", finish_reason=FinishReason.STOP)

    gw = _ScriptedGateway(steps=[_blocking_step])
    engine = AgentEngine(gw, home_dir=tmp_path / "abort")
    agent = engine.create_agent(Profile(name="a", prompt="sys", tools=[]), save=False)
    agent.set_model("steer-model")
    try:
        def _driver() -> None:
            try:
                assert entered.wait(timeout=5.0)
                assert agent.steer("中止前排队") is True
                assert agent.pending_steers == 1
                agent.abort_stream()
                assert agent.pending_steers == 0
                assert agent.steer("中止后拒收") is False
            except BaseException as exc:
                driver_errors.append(exc)
            finally:
                release.set()

        t = threading.Thread(target=_driver)
        t.start()
        deltas = list(agent.stream("首轮"))
        t.join(timeout=2.0)
        assert not driver_errors, f"驱动线程断言失败: {driver_errors!r}"

        assert all(d.event != DeltaEvent.STEER for d in deltas)
        assert agent.pending_steers == 0
        assert all(m.content != "中止前排队" for m in agent.messages)
    finally:
        engine.close()

    # 2. 最后一步（max_iterations=1，剩余转向预算为 0）直接拒收新 steer()，绝不假装成功再静默丢弃
    steer_results: list[bool] = []

    def _step_enqueuing(_req: Request) -> Generator[Delta]:
        steer_results.append(agent2.steer("超上限不应注入"))
        yield Delta(id="m1", content="已到上限", finish_reason=FinishReason.STOP)

    gw2 = _ScriptedGateway(steps=[_step_enqueuing])
    engine2 = AgentEngine(gw2, home_dir=tmp_path / "maxiter")
    agent2 = engine2.create_agent(Profile(name="m", prompt="sys", tools=[], max_iterations=1), save=False)
    agent2.set_model("steer-model")
    try:
        deltas2 = list(agent2.stream("单步上限"))
        assert steer_results == [False]
        assert all(d.event != DeltaEvent.STEER for d in deltas2)
        assert agent2.pending_steers == 0
        assert all(m.content != "超上限不应注入" for m in agent2.messages)
    finally:
        engine2.close()

    # 3. 剩余预算上限：max_iterations=3 最多接受 2 条未消费转向，第 3 条立即拒收
    budget_results: list[bool] = []

    def _step_budget(_req: Request) -> Generator[Delta]:
        if not budget_results:
            budget_results.append(agent3.steer("转向1"))
            budget_results.append(agent3.steer("转向2"))
            budget_results.append(agent3.steer("超预算转向3"))
        yield Delta(id="b3", content="ok", finish_reason=FinishReason.STOP)

    gw3 = _ScriptedGateway(
        steps=[
            _step_budget,
            _stop_deltas("处理转向1", resp_id="b3-2"),
            _stop_deltas("处理转向2", resp_id="b3-3"),
        ]
    )
    engine3 = AgentEngine(gw3, home_dir=tmp_path / "budget")
    agent3 = engine3.create_agent(Profile(name="b", prompt="sys", tools=[], max_iterations=3), save=False)
    agent3.set_model("steer-model")
    try:
        deltas3 = list(agent3.stream("三步上限"))
        assert budget_results == [True, True, False]
        injected = [d.payload["content"] for d in deltas3 if d.event == DeltaEvent.STEER]
        assert injected == ["转向1", "转向2"]
        assert agent3.pending_steers == 0
    finally:
        engine3.close()

    # 4. 异常/致命错误终结时若队列仍有未消费转向，应显式发出 steer_dropped 告警并清空队列
    def _step_then_error(_req: Request) -> Generator[Delta]:
        assert agent4.steer("异常时未消费的转向") is True
        yield Delta(id="err1", content="中途出错", finish_reason=FinishReason.ERROR)

    gw4 = _ScriptedGateway(steps=[_step_then_error])
    engine4 = AgentEngine(gw4, home_dir=tmp_path / "drop_warn")
    agent4 = engine4.create_agent(Profile(name="dw", prompt="sys", tools=[], max_iterations=5), save=False)
    agent4.set_model("steer-model")
    try:
        deltas4 = list(agent4.stream("触发异常"))
        drop_warnings = [
            d for d in deltas4
            if d.event == DeltaEvent.WARNING and d.payload.get("code") == "steer_dropped"
        ]
        assert len(drop_warnings) == 1
        assert drop_warnings[0].payload.get("count") == 1
        assert agent4.pending_steers == 0
    finally:
        engine4.close()

    # 5. 出队同步扣减剩余预算：max_iterations=2 消费第 1 条转向的 yield 期间再调用 steer() 必须立即拒收
    def _step_queue_a(_req: Request) -> Generator[Delta]:
        assert agent5.steer("转向A") is True
        yield Delta(id="b5-1", content="第一段", finish_reason=FinishReason.STOP)

    gw5 = _ScriptedGateway(steps=[_step_queue_a, _stop_deltas("按转向A完成", resp_id="b5-2")])
    engine5 = AgentEngine(gw5, home_dir=tmp_path / "pop_budget")
    agent5 = engine5.create_agent(Profile(name="pb", prompt="sys", tools=[], max_iterations=2), save=False)
    agent5.set_model("steer-model")
    try:
        mid_steer_result: list[bool] = []
        deltas5: list[Delta] = []
        for delta in agent5.stream("两步上限"):
            deltas5.append(delta)
            if delta.event == DeltaEvent.STEER:
                mid_steer_result.append(agent5.steer("超额转向B"))
        assert mid_steer_result == [False]
        assert not any(
            d.event == DeltaEvent.WARNING and d.payload.get("code") == "steer_dropped"
            for d in deltas5
        )
        assert agent5.pending_steers == 0
    finally:
        engine5.close()

    # 6. 网关直接抛出异常时，原异常保持类型/传播时点不变并附加丢弃转向说明（GUI/TUI 亦同步透出）
    def _step_raise(_req: Request) -> Generator[Delta]:
        assert agent6.steer("异常期间未消费转向") is True
        yield Delta(id="r6", content="局部输出")
        raise RuntimeError("gateway exploded")

    gw6 = _ScriptedGateway(steps=[_step_raise])
    engine6 = AgentEngine(gw6, home_dir=tmp_path / "raise_drop")
    agent6 = engine6.create_agent(Profile(name="rd", prompt="sys", tools=[], max_iterations=5), save=False)
    agent6.set_model("steer-model")
    try:
        with pytest.raises(RuntimeError, match="gateway exploded") as exc_info:
            list(agent6.stream("触发直接抛错"))
        notes = getattr(exc_info.value, "__notes__", [])
        assert any("已丢弃 1 条尚未注入的轮中转向消息" in note for note in notes)
        assert agent6.pending_steers == 0
    finally:
        engine6.close()


def test_overflow_summary_compaction_preserves_active_round_steer_and_fails_loudly_on_summary_error(
    tmp_path: Path,
) -> None:
    # 1. 活跃轮内发生“初始目标 -> 工具1 -> 轮中转向 -> 工具2 -> 溢出且摘要成功”：
    #    验证最新轮中转向要求绝不丢失（保留在尾部或摘要的最高优先级转向节中）。
    steered_once = False
    medium_payload = "DATA-" + ("x" * 2_400)

    @tool(name="big_step", concurrency_safe=True)
    def big_step(seq: int) -> str:
        nonlocal steered_once
        if seq == 1 and not steered_once:
            steered_once = True
            assert agent.steer("改变要求，仅允许阅读，禁止修改代码") is True
        return f"seq={seq}:" + medium_payload

    summary_models = [
        ModelInfo(
            id="tiny-steer",
            provider="mock",
            name="Tiny Steer",
            context_window=20_000,
            max_output_tokens=512,
        )
    ]

    gw = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="c1", name="big_step", arguments={"seq": 1}), resp_id="s1"),
            _tool_deltas(ToolCall(id="c2", name="big_step", arguments={"seq": 2}), resp_id="s2"),
            RuntimeError("This model's maximum context length is 20000 tokens"),
            _stop_deltas("早期步骤已完成初步扫描", resp_id="sum-1"),
            _stop_deltas("已按最新转向仅做只读分析", resp_id="s3"),
        ],
        models=summary_models,
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "steer_summary")
    engine.register_tool(big_step)
    agent = engine.create_agent(Profile(name="sd", prompt="sys", tools=["big_step"]), save=True)
    agent.set_model("tiny-steer")
    try:
        deltas = list(agent.stream("原始任务：重写代码"))
        assert "".join(d.content or "" for d in deltas) == "已按最新转向仅做只读分析"
        assert agent.session.summary == "早期步骤已完成初步扫描"

        retry_req = gw.requests[-1]
        retry_texts = [m.content for m in retry_req.messages]
        assert any("改变要求，仅允许阅读，禁止修改代码" in t for t in retry_texts)
        if agent.session.offset > 4:
            assert any("最新轮中转向要求（优先级高于原始目标）" in t for t in retry_texts)
    finally:
        engine.close()

    # 2. 活跃轮带附件转向遇溢出且摘要失败、无可剪枝工具输出时：绝不静默跳段丢附件，发 compaction_failed 并重抛原溢出异常
    att_file = tmp_path / "spec.txt"
    att_file.write_text("strict spec", encoding="utf-8")
    att = Attachment(kind=AttachmentKind.FILE, name="spec.txt", path=str(att_file))
    steered_att = False

    @tool(name="big_step_att", concurrency_safe=True)
    def big_step_att(seq: int) -> str:
        nonlocal steered_att
        if seq == 1 and not steered_att:
            steered_att = True
            assert agent2.steer("按附件规范执行", attachments=[att]) is True
        return f"seq={seq}:" + medium_payload

    gw2 = _ScriptedGateway(
        steps=[
            _tool_deltas(ToolCall(id="a1", name="big_step_att", arguments={"seq": 1}), resp_id="a1"),
            _tool_deltas(ToolCall(id="a2", name="big_step_att", arguments={"seq": 2}), resp_id="a2"),
            RuntimeError("This model's maximum context length is 2000 tokens"),
            RuntimeError("summary llm unavailable"),
        ],
        models=summary_models,
    )
    engine2 = AgentEngine(gw2, home_dir=tmp_path / "steer_fail_att")
    engine2.register_tool(big_step_att)
    agent2 = engine2.create_agent(Profile(name="sda", prompt="sys", tools=["big_step_att"]), save=True)
    agent2.set_model("tiny-steer")
    try:
        deltas2: list[Delta] = []
        with pytest.raises(RuntimeError, match="maximum context length"):
            for delta in agent2.stream("原始任务：分析"):
                deltas2.append(delta)
        assert any(
            d.event == DeltaEvent.WARNING and d.payload.get("code") == WarningCode.COMPACTION_FAILED
            for d in deltas2
        )
        assert agent2.session.summary == ""
        assert agent2.session.offset == 1
        assert any(
            m.role == Role.USER and any(a.name == "spec.txt" for a in m.attachments)
            for m in agent2.session.messages
        )
    finally:
        engine2.close()


# ---------------------------------------------------------------------------
# 2. PySide6 GUI 轮中转向、停止与切换会话清理离线回归
# ---------------------------------------------------------------------------


def _ensure_qapp() -> Any:
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from vnag.gui.qt import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _wait_until(predicate: Callable[[], bool], *, timeout_ms: int = 5000) -> None:
    from vnag.gui.qt import QtWidgets

    app = QtWidgets.QApplication.instance()
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    if app is not None:
        app.processEvents()
    assert predicate()


def test_gui_steer_during_stream_and_cleanup_on_stop_and_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from vnag.gui.qt import QtCore
    from vnag.gui.setting import save_favorite_models, save_gateway_type
    from vnag.gui.widget import AgentWidget
    from vnag.gui.window import MainWindow

    home_dir = tmp_path / "gui_home"
    with use_home_dir(home_dir):
        save_gateway_type("MockSteer")
        save_favorite_models(["steer-model"])

        step1_entered = threading.Event()
        step1_release = threading.Event()

        def _slow_first(_req: Request) -> Generator[Delta]:
            step1_entered.set()
            step1_release.wait(timeout=5.0)
            yield Delta(id="g1", content="第一段回复", finish_reason=FinishReason.STOP)

        gw = _ScriptedGateway(
            steps=[
                _slow_first,
                _stop_deltas("收到GUI转向后的回复", resp_id="g2"),
            ]
        )
        engine = AgentEngine(gw, home_dir=home_dir)
        engine.init()
        agent = engine.create_agent(Profile(name="gui-steer", prompt="sys", tools=[]), save=False)
        agent.set_model("steer-model")
        pool = QtCore.QThreadPool()
        widget = AgentWidget(engine, agent, lambda: None, thread_pool=pool)
        try:
            executed_js: list[str] = []
            widget.history_widget.page_loaded = True
            monkeypatch.setattr(
                widget.history_widget.page(),
                "runJavaScript",
                lambda script: executed_js.append(script),
            )

            # 1. 发送首轮消息 -> 进入流式态，输入框保持可编辑且发送/停止按钮同时可见
            widget.input_widget.setPlainText("初始问题")
            widget.send_message()
            assert step1_entered.wait(timeout=5.0)
            _wait_until(lambda: widget.is_busy)
            assert widget.input_widget.isReadOnly() is False
            assert not widget.send_button.isHidden()
            assert not widget.stop_button.isHidden()

            # 2. 运行态输入并发送 -> 调用 steer() 排队并展示排队胶囊
            widget.input_widget.setPlainText("GUI中途插话")
            widget.send_message()
            assert widget.input_widget.toPlainText() == ""
            assert agent.pending_steers == 1
            assert not widget.tool_label.isHidden()
            assert "已排队 1 条转向消息" in widget.tool_label.text()

            # 3. 放行第 1 步 -> 自动注入转向消息、刷新对话视图并完成第 2 步
            finish_stream_calls: list[int] = []
            orig_finish_stream = widget.history_widget.finish_stream

            def _record_finish_stream(
                fork_prefix_len: int = 0,
                elapsed_seconds: float = 0.0,
            ) -> None:
                finish_stream_calls.append(fork_prefix_len)
                orig_finish_stream(fork_prefix_len=fork_prefix_len, elapsed_seconds=elapsed_seconds)

            monkeypatch.setattr(widget.history_widget, "finish_stream", _record_finish_stream)

            step1_release.set()
            _wait_until(lambda: not widget.is_busy)
            assert agent.pending_steers == 0
            assert any("GUI中途插话" in m.content for m in agent.messages)
            expected_js_arg = json.dumps("GUI中途插话")
            assert any("appendUserMessage(" in js and expected_js_arg in js for js in executed_js)
            # 转向注入切段与最终收尾均应传入有效的安全分叉前缀长度（非 0）
            assert len(finish_stream_calls) >= 2
            assert finish_stream_calls[0] > 0
            assert finish_stream_calls[-1] > finish_stream_calls[0]

            # 3b. 验证迟到的 steer_injected(remaining=0) 事件在运行中不会覆盖实时排队计数，中止后不会恢复胶囊
            widget.worker = object()  # type: ignore[assignment]  # 模拟运行态以单测槽函数边界
            agent._streaming = True
            agent._remaining_steer_budget = 5
            assert agent.steer("新并发入队") is True
            widget._queued_steer_count = 1
            widget.on_steer_injected("旧转向", [], 0, 0)
            assert widget._queued_steer_count == 1
            assert "已排队 1 条转向消息" in widget.tool_label.text()
            agent.abort_stream()
            widget._queued_steer_count = 0
            widget._update_tool_label()
            widget.on_steer_injected("中止后迟到事件", [], 0, 0)
            assert widget.tool_label.isHidden()
            widget.worker = None
            agent._streaming = False
        finally:
            widget.stop_stream()
            pool.waitForDone(3000)
            widget.cleanup()
            engine.close()

    # 4. 切换会话与停止均同步清理未消费的转向队列
    home_dir2 = tmp_path / "gui_switch_home"
    with use_home_dir(home_dir2):
        save_gateway_type("MockSteer")
        save_favorite_models(["steer-model"])

        entered2 = threading.Event()
        release2 = threading.Event()

        def _hold(_req: Request) -> Generator[Delta]:
            entered2.set()
            release2.wait(timeout=5.0)
            yield Delta(id="h1", content="ok", finish_reason=FinishReason.STOP)

        gw2 = _ScriptedGateway(steps=[_hold])
        eng2 = AgentEngine(gw2, home_dir=home_dir2)
        eng2.init()
        win = MainWindow(eng2)
        try:
            first_id = win.current_id
            w1 = win.agent_widgets[first_id]
            w1.input_widget.setPlainText("会话1首轮")
            w1.send_message()
            assert entered2.wait(timeout=5.0)

            w1.input_widget.setPlainText("待清理转向")
            w1.send_message()
            assert w1.agent.pending_steers == 1

            # 切换到新建的会话2 -> 会话1的未消费转向被同步清理，且不回填输入框草稿
            win.new_agent_widget()
            assert win.current_id != first_id
            assert w1.agent.pending_steers == 0
            assert w1._queued_steer_count == 0
            assert w1.input_widget.toPlainText() == ""
        finally:
            release2.set()
            for w in list(win.agent_widgets.values()):
                w.stop_stream()
            win.thread_pool.waitForDone(3000)
            win.close()
            eng2.close()

    # 5. GUI 点击停止（stop_stream）时回填未被消费的排队转向文本与附件，不覆盖新草稿且不自动重发
    home_dir3 = tmp_path / "gui_restore_home"
    with use_home_dir(home_dir3):
        save_gateway_type("MockSteer")
        save_favorite_models(["steer-model"])

        entered3 = threading.Event()
        release3 = threading.Event()

        def _hold_for_stop(_req: Request) -> Generator[Delta]:
            entered3.set()
            release3.wait(timeout=5.0)
            yield Delta(id="hs1", content="ok", finish_reason=FinishReason.STOP)

        gw3 = _ScriptedGateway(steps=[_hold_for_stop])
        eng3 = AgentEngine(gw3, home_dir=home_dir3)
        eng3.init()
        ag3 = eng3.create_agent(Profile(name="gui-restore", prompt="sys", tools=[]), save=False)
        ag3.set_model("steer-model")
        pool3 = QtCore.QThreadPool()
        w3 = AgentWidget(eng3, ag3, lambda: None, thread_pool=pool3)
        try:
            att_a = tmp_path / "steer_a.txt"
            att_b = tmp_path / "steer_b.txt"
            att_c = tmp_path / "draft_c.txt"
            att_a.write_text("a", encoding="utf-8")
            att_b.write_text("b", encoding="utf-8")
            att_c.write_text("c", encoding="utf-8")

            w3.input_widget.setPlainText("首轮长请求")
            w3.send_message()
            assert entered3.wait(timeout=5.0)
            _wait_until(lambda: w3.is_busy)

            # 连续排队 2 条转向（含附件），并模拟第一条已被消费，只剩第二条未消费
            w3.input_widget.setPlainText("第一条转向")
            w3.pending_attachments = [Attachment(kind=AttachmentKind.FILE, name="steer_a.txt", path=str(att_a))]
            w3.send_message()

            w3.input_widget.setPlainText("第二条未消费转向")
            w3.pending_attachments = [Attachment(kind=AttachmentKind.FILE, name="steer_b.txt", path=str(att_b))]
            w3.send_message()
            assert ag3.pending_steers == 2
            assert len(w3._pending_steer_drafts) == 2
            assert w3.pending_attachments == []

            # 消费第一条转向，并让用户在输入框里已输入半截新草稿及新附件（含一条与待回填转向重复的路径）
            consumed = ag3._pop_steer()
            assert consumed is not None and consumed[0].content == "第一条转向"
            w3.input_widget.setPlainText("刚打的新草稿")
            w3.pending_attachments = [
                Attachment(kind=AttachmentKind.FILE, name="steer_b.txt", path=str(att_b)),
                Attachment(kind=AttachmentKind.FILE, name="draft_c.txt", path=str(att_c)),
            ]

            # 点击停止 -> 仅回填未消费的第二条转向并置于当前草稿之前，附件按路径去重合并且不丢新草稿附件
            w3.stop_stream()
            assert ag3.pending_steers == 0
            assert w3._pending_steer_drafts == []
            assert w3.input_widget.toPlainText() == "第二条未消费转向\n\n刚打的新草稿"
            assert [a.path for a in w3.pending_attachments] == [str(att_b), str(att_c)]

            # 队列为空时（cleared == 0）再次停止不得误把旧草稿全部回填（防 [-0:] 越界）
            w3._pending_steer_drafts = [("残留假草稿", [])]
            w3.clear_pending_steers(restore_draft=True)
            assert w3._pending_steer_drafts == []
            assert "残留假草稿" not in w3.input_widget.toPlainText()
        finally:
            release3.set()
            w3.stop_stream()
            pool3.waitForDone(3000)
            w3.cleanup()
            eng3.close()


def test_gui_and_tui_workers_mark_fatal_repeat_call_limit_as_failed(tmp_path: Path) -> None:
    # 1. TUI TurnRunner 在 repeat_call_limit 熔断时必须上报 TurnFinished(failed=True)
    @tool(name="stuck_tool", concurrency_safe=True)
    def stuck_tool(arg: str) -> str:
        return f"same:{arg}"

    repeat_steps = [
        _tool_deltas(ToolCall(id=f"r{i}", name="stuck_tool", arguments={"arg": "x"}), resp_id=f"s{i}")
        for i in range(13)
    ]
    gw_tui = _ScriptedGateway(steps=repeat_steps)
    eng_tui = AgentEngine(gw_tui, home_dir=tmp_path / "tui_fatal")
    eng_tui.register_tool(stuck_tool)
    eng_tui.init()
    agent_tui = eng_tui.create_agent(Profile(name="tf", prompt="sys", tools=["stuck_tool"]), save=False)
    agent_tui.set_model("steer-model")

    tui_events: list[WorkerEvent] = []
    done = threading.Event()

    def _post(event: WorkerEvent) -> None:
        tui_events.append(event)
        if isinstance(event, TurnFinished):
            done.set()

    runner = TurnRunner(_post)
    tracer = TuiTurnTracer(session_id=agent_tui.id, profile_name="tf", cwd=tmp_path, log_dir=None, post_event=_post)
    gate = InteractionGate(cwd=tmp_path, permission_mode="full_auto", post_event=_post)
    try:
        runner.start_chat_turn(agent_tui, "触发重复熔断", tracer=tracer, gate=gate)
        assert done.wait(timeout=5.0)
        assert runner.wait_idle(timeout=3.0)
        finished_events = [e for e in tui_events if isinstance(e, TurnFinished)]
        assert len(finished_events) == 1
        assert finished_events[0].failed is True
        notice_codes = [e.code for e in tui_events if isinstance(e, TurnNotice)]
        assert "repeat_call_limit" in notice_codes
    finally:
        eng_tui.close()

    # 2. GUI StreamWorker 在 repeat_call_limit 熔断时必须置位 had_error=True 且不触发自动标题生成
    _ensure_qapp()
    from vnag.gui.worker import StreamWorker

    gw_gui = _ScriptedGateway(steps=list(repeat_steps))
    eng_gui = AgentEngine(gw_gui, home_dir=tmp_path / "gui_fatal")
    eng_gui.register_tool(stuck_tool)
    eng_gui.init()
    agent_gui = eng_gui.create_agent(Profile(name="gf", prompt="sys", tools=["stuck_tool"]), save=False)
    agent_gui.set_model("steer-model")
    titles: list[str] = []
    warnings: list[str] = []
    try:
        worker = StreamWorker(agent_gui, "触发重复熔断")
        worker.signals.title.connect(titles.append)
        worker.signals.warning.connect(warnings.append)
        worker.run()
        assert worker.had_error is True
        assert titles == []
        assert any("重复调用" in w for w in warnings)
    finally:
        eng_gui.close()

    # 3. GUI 转向注入后立即抛错（或中止前信号延迟到达）：on_stream_finished 必须重绘历史补齐已落盘转向气泡
    from vnag.gui.qt import QtCore
    from vnag.gui.setting import save_favorite_models, save_gateway_type
    from vnag.gui.widget import AgentWidget

    home_err = tmp_path / "gui_steer_fast_err"
    with use_home_dir(home_err):
        save_gateway_type("MockSteer")
        save_favorite_models(["steer-model"])

        def _first_then_steer(_req: Request) -> Generator[Delta]:
            assert err_agent.steer("已落盘转向气泡") is True
            yield Delta(id="fe1", content="第一段", usage=Usage(input_tokens=11, output_tokens=7), finish_reason=FinishReason.STOP)

        gw_err = _ScriptedGateway(steps=[_first_then_steer, RuntimeError("step2 immediate failure")])
        eng_err = AgentEngine(gw_err, home_dir=home_err)
        eng_err.init()
        err_agent = eng_err.create_agent(Profile(name="fe", prompt="sys", tools=[]), save=True)
        err_agent.set_model("steer-model")
        pool_err = QtCore.QThreadPool()
        err_widget = AgentWidget(eng_err, err_agent, lambda: None, thread_pool=pool_err)
        try:
            err_js: list[str] = []
            err_widget.history_widget.page_loaded = True
            monkeypatch_ref = pytest.MonkeyPatch()
            monkeypatch_ref.setattr(err_widget.history_widget.page(), "runJavaScript", err_js.append)
            monkeypatch_ref.setattr(err_widget, "on_stream_error", lambda _msg: None)

            err_widget.input_widget.setPlainText("首轮触发快速失败")
            err_widget.send_message()
            _wait_until(lambda: not err_widget.is_busy)

            assert any("已落盘转向气泡" in m.content for m in err_agent.messages)
            expected_err_arg = json.dumps("已落盘转向气泡")
            assert any("appendUserMessage(" in js and expected_err_arg in js for js in err_js)
        finally:
            monkeypatch_ref.undo()
            err_widget.stop_stream()
            pool_err.waitForDone(3000)
            err_widget.cleanup()
            eng_err.close()


# ---------------------------------------------------------------------------
# 3. Textual TUI Worker & App 轮中转向与 Esc/Ctrl+C 中断协同离线回归
# ---------------------------------------------------------------------------


def test_tui_turn_runner_steer_and_abort_without_textual_runtime(tmp_path: Path) -> None:
    events: list[WorkerEvent] = []
    done = threading.Event()
    step1_entered = threading.Event()
    step1_release = threading.Event()

    def _post(event: WorkerEvent) -> None:
        events.append(event)
        if isinstance(event, TurnFinished):
            done.set()

    def _slow_first(_req: Request) -> Generator[Delta]:
        step1_entered.set()
        step1_release.wait(timeout=5.0)
        yield Delta(id="w1", content="第一段", finish_reason=FinishReason.STOP)

    gw = _ScriptedGateway(steps=[_slow_first, _stop_deltas("TUI worker转向后回复", resp_id="w2")])
    engine = AgentEngine(gw, home_dir=tmp_path / "tui_worker")
    engine.init()
    agent = engine.create_agent(Profile(name="tw", prompt="sys", tools=[]), save=False)
    agent.set_model("steer-model")
    runner = TurnRunner(_post)
    tracer = TuiTurnTracer(session_id=agent.id, profile_name="tw", cwd=tmp_path, log_dir=None, post_event=_post)
    gate = InteractionGate(cwd=tmp_path, permission_mode="full_auto", post_event=_post)
    try:
        # 1. 空闲态 is_chat_running 为 False，steer_current 拒收
        assert runner.is_chat_running is False
        assert runner.steer_current("空闲拒收") == (False, 0)

        # 2. 对话运行中 steer_current 入队并最终产出 SteerInjected 事件
        runner.start_chat_turn(agent, "首轮问题", tracer=tracer, gate=gate)
        assert step1_entered.wait(timeout=5.0)
        assert runner.is_chat_running is True
        assert runner.steer_current("Worker中途转向") == (True, 1)

        step1_release.set()
        assert done.wait(timeout=5.0)
        assert runner.wait_idle(timeout=3.0)

        steered_events = [e for e in events if isinstance(e, SteerInjected)]
        assert len(steered_events) == 1
        assert steered_events[0].content == "Worker中途转向"
        assert steered_events[0].remaining == 0
        assert any("Worker中途转向" in m.content for m in agent.messages)

        # 3. abort_current 清空排队转向且不注入
        done.clear()
        hold_entered = threading.Event()
        hold_release = threading.Event()

        def _hold(_req: Request) -> Generator[Delta]:
            hold_entered.set()
            hold_release.wait(timeout=5.0)
            yield Delta(id="w3", content="ok", finish_reason=FinishReason.STOP)

        gw._steps = [_hold]
        runner.start_chat_turn(agent, "二轮", tracer=tracer, gate=gate)
        assert hold_entered.wait(timeout=5.0)
        assert runner.steer_current("取消前排队") == (True, 1)
        runner.abort_current()
        hold_release.set()
        assert done.wait(timeout=5.0)
        assert runner.wait_idle(timeout=3.0)
        assert agent.pending_steers == 0
        assert all(m.content != "取消前排队" for m in agent.messages)
    finally:
        engine.close()


def test_tui_steer_mid_turn_and_escape_clears_queue(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.status import ActivityBar
    from vnag.tui.widgets import ComposerArea, UserMessageWidget

    async def _run() -> None:
        # 场景 1：运行态直接发送转向 -> ActivityBar 显示排队 -> 注入后挂载 UserMessageWidget 并完成
        step1_entered = threading.Event()
        step1_release = threading.Event()

        def _slow_step(_req: Request) -> Generator[Delta]:
            step1_entered.set()
            step1_release.wait(timeout=5.0)
            yield Delta(id="t1", content="第一段", finish_reason=FinishReason.STOP)

        gw = _ScriptedGateway(
            steps=[
                _slow_step,
                _stop_deltas("TUI转向后回复", resp_id="t2"),
            ]
        )
        engine = AgentEngine(gw, home_dir=tmp_path / "tui_home")
        engine.init()
        agent = engine.create_agent(Profile(name="tui", prompt="sys", tools=[]), save=False)
        agent.set_model("steer-model")
        app = VnagApp(engine=engine, agent=agent, home_dir=tmp_path / "tui_home", cwd=tmp_path, owns_engine=False)
        try:
            async with app.run_test(size=(100, 30)) as pilot:
                composer = app.query_one("#composer", ComposerArea)
                composer.load_text("TUI初始问题")
                composer.post_message(ComposerArea.Submitted("TUI初始问题"))
                await pilot.pause(0.05)
                assert await asyncio.to_thread(step1_entered.wait, 5.0)

                # 运行态直接提交转向
                composer.load_text("TUI中途插话")
                composer.post_message(ComposerArea.Submitted("TUI中途插话"))
                await pilot.pause(0.05)

                assert composer.text == ""
                assert agent.pending_steers == 1
                activity = app.query_one("#activity-bar", ActivityBar)
                assert "排队转向 1" in str(activity.render())

                step1_release.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and (app._runner.is_running or app._turn_ui_pending):
                    await pilot.pause(0.05)

                assert not app._runner.is_running
                assert not app._turn_ui_pending
                assert agent.pending_steers == 0
                assert any("TUI中途插话" in m.content for m in agent.messages)
                user_widgets = list(app.query(UserMessageWidget))
                rendered_users = [str(w.render()) for w in user_widgets]
                assert len(rendered_users) == 2
                assert "TUI初始问题" in rendered_users[0]
                assert "TUI中途插话" in rendered_users[1]
        finally:
            engine.close()

        # 场景 2：排队转向期间按 Esc 中止 -> 转向队列被立即清空且无竞态残留
        step2_entered = threading.Event()
        step2_release = threading.Event()

        def _hold_step(_req: Request) -> Generator[Delta]:
            step2_entered.set()
            step2_release.wait(timeout=5.0)
            yield Delta(id="t3", content="ok", finish_reason=FinishReason.STOP)

        gw2 = _ScriptedGateway(steps=[_hold_step])
        engine2 = AgentEngine(gw2, home_dir=tmp_path / "tui_esc")
        engine2.init()
        agent2 = engine2.create_agent(Profile(name="tui2", prompt="sys", tools=[]), save=False)
        agent2.set_model("steer-model")
        app2 = VnagApp(engine=engine2, agent=agent2, home_dir=tmp_path / "tui_esc", cwd=tmp_path, owns_engine=False)
        try:
            async with app2.run_test(size=(100, 30)) as pilot:
                composer = app2.query_one("#composer", ComposerArea)
                composer.load_text("长任务")
                composer.post_message(ComposerArea.Submitted("长任务"))
                await pilot.pause(0.05)
                assert await asyncio.to_thread(step2_entered.wait, 5.0)

                composer.load_text("将被取消的转向")
                composer.post_message(ComposerArea.Submitted("将被取消的转向"))
                await pilot.pause(0.05)
                assert agent2.pending_steers == 1

                await pilot.press("escape")
                step2_release.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and (app2._runner.is_running or app2._turn_ui_pending):
                    await pilot.pause(0.05)

                assert not app2._runner.is_running
                assert not app2._turn_ui_pending
                assert agent2.pending_steers == 0
                assert app2._queued_steer_count == 0
                assert all(m.content != "将被取消的转向" for m in agent2.messages)
        finally:
            engine2.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. ACP 协议边界回归：并发 session/prompt 保持单轮互斥（不破坏 ACP v1 / T3 Code）
# ---------------------------------------------------------------------------


def test_acp_keeps_single_inflight_prompt_mutual_exclusion(tmp_path: Path) -> None:
    from vnag.acp.protocol import INVALID_PARAMS, AcpRpcError
    from vnag.acp.session import AcpSession
    from vnag.acp.transport import StdioJsonRpcTransport

    ws = (tmp_path / "ws").resolve()
    ws.mkdir()

    gw = _ScriptedGateway(steps=[_stop_deltas("ok")])
    engine = AgentEngine(gw, home_dir=tmp_path / "acp_home", mcp_configs={})
    engine.init()
    transport = StdioJsonRpcTransport(io.BytesIO(), io.BytesIO())
    try:
        session = AcpSession.create_new(
            base_engine=engine,
            cwd=ws,
            raw_mcp_servers=[],
            base_profile=Profile(name="acp", prompt="sys", tools=[]),
            gateway_name="",
            model_name="steer-model",
            transport=transport,
            permission_mode="full_auto",
            supports_elicitation_form=False,
            allow_image_prompts=False,
            model_cache={},
        )
        try:
            cancel_ev = session.reserve_turn("req-1")
            with pytest.raises(AcpRpcError) as exc_info:
                session.reserve_turn("req-2")
            assert exc_info.value.code == INVALID_PARAMS
            assert "不支持同会话并发执行" in exc_info.value.message
            session.cancel()
            assert session.agent.pending_steers == 0
            # 执行已取消的占位轮次以释放 _turn_done，避免 session.close() 阻塞等待并验证后续可正常开启新轮
            cancelled_resp = session.execute_reserved_turn([], cancel_ev)
            assert cancelled_resp == {"stopReason": "cancelled"}

            cancel_ev2 = session.reserve_turn("req-3")
            session.cancel()
            assert session.execute_reserved_turn([], cancel_ev2) == {"stopReason": "cancelled"}
        finally:
            session.close()
    finally:
        transport.close()
        engine.close()
