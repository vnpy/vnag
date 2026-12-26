import ast
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from pydantic import ValidationError
import pytest

from vnag.agent import SUMMARY_PREFIX, TaskAgent
from vnag.cli.bootstrap import is_valid_reasoning_effort
from vnag.constant import DeltaEvent, FinishReason, Role, WarningCode
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.gateways.openrouter_gateway import OpenrouterGateway
from vnag.local import LocalTool
from vnag.object import (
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
from vnag.compaction import (
    COMPACTION_PROMPT,
    KEEP_RECENT_TOOLS,
    LENGTH_CONTINUATION_PREFIX,
    LENGTH_CONTINUATION_PROMPT,
    PRUNE_MARKER,
    PRUNE_THRESHOLD_CHARS,
    TRUNCATED_ASSISTANT_PLACEHOLDER,
    is_continuation_message,
    resolve_model_info,
    select_round_cutoff,
    select_text_cutoff,
)
from vnag.profile import CODING_SYSTEM_PROMPT, build_coding_profile

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | BaseException],
        *,
        static_models: dict[str, ModelInfo] | None = None,
        models: list[ModelInfo] | None = None,
        on_step: Callable[[int, Request], None] | None = None,
    ) -> None:
        self.steps: list[list[Delta] | BaseException] = list(steps)
        self.static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.models: list[ModelInfo] = list(models or [])
        self.on_step: Callable[[int, Request], None] | None = on_step
        self.requests: list[Request] = []
        self.list_models_calls: int = 0

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        req_idx: int = len(self.requests)
        self.requests.append(request.model_copy(deep=True))
        if self.on_step is not None:
            self.on_step(req_idx, request)
        if not self.steps:
            raise AssertionError("没有更多测试剧本")
        item: list[Delta] | BaseException = self.steps.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield from item

    def list_models(self) -> list[ModelInfo]:
        self.list_models_calls += 1
        return list(self.models)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        if model_id in self.static_models:
            return self.static_models[model_id].model_copy(deep=True)
        return super().get_model_info(model_id)

    def write_log(self, text: str) -> None:
        return


def _stop_deltas(text: str, *, input_tokens: int = 0) -> list[Delta]:
    deltas: list[Delta] = [Delta(id="resp", content=text)]
    if input_tokens > 0:
        deltas.append(
            Delta(id="resp", usage=Usage(input_tokens=input_tokens, output_tokens=5))
        )
    deltas.append(Delta(id="resp", finish_reason=FinishReason.STOP))
    return deltas


def _make_emit_tool() -> tuple[LocalTool, str, str]:
    huge_payload: str = "HEAD-" + ("Z" * (PRUNE_THRESHOLD_CHARS + 6_000)) + "-TAIL"
    medium_payload: str = "M" * 4_000

    def _emit_tool(mode: str, step: int) -> str:
        if mode == "huge":
            return f"{step}:{huge_payload}"
        if mode == "medium":
            return f"step-{step}:{medium_payload}"
        return f"small-{step}"

    return LocalTool(_emit_tool, name="emit-data", concurrency_safe=True), huge_payload, medium_payload


def test_profile_and_coding_preset_defaults_legacy_json_and_ui_spin_range(
    tmp_path: Path,
) -> None:
    fresh = Profile(name="默认", prompt="系统", tools=[])
    assert fresh.max_iterations == 200
    assert fresh.compaction_ratio is None

    for explicit in (10, 50):
        legacy = Profile.model_validate({
            "name": f"legacy-{explicit}",
            "prompt": "旧提示",
            "tools": [],
            "max_iterations": explicit,
        })
        assert legacy.max_iterations == explicit
        assert legacy.compaction_ratio is None

    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    coding = build_coding_profile(ws)
    assert coding.max_iterations == 200
    assert coding.compaction_ratio == 0.8
    assert build_coding_profile(ws, compaction_ratio=None).compaction_ratio is None
    with pytest.raises(ValidationError):
        build_coding_profile(ws, compaction_ratio=0.0)

    assert len(CODING_SYSTEM_PROMPT) <= 500
    assert "read" in CODING_SYSTEM_PROMPT and "grep" in CODING_SYSTEM_PROMPT
    assert "针对性测试" in CODING_SYSTEM_PROMPT

    widget_src: str = (_REPO_ROOT / "vnag" / "gui" / "dialog" / "profile.py").read_text(encoding="utf-8")
    tree: ast.AST = ast.parse(widget_src)
    spin_ranges: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setRange"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "iterations_spin"
            and len(node.args) == 2
            and all(isinstance(arg, ast.Constant) and isinstance(arg.value, int) for arg in node.args)
        ):
            low = node.args[0]
            high = node.args[1]
            assert isinstance(low, ast.Constant) and isinstance(high, ast.Constant)
            assert isinstance(low.value, int) and isinstance(high.value, int)
            spin_ranges.append((low.value, high.value))

    assert len(spin_ranges) == 1
    assert spin_ranges[0][0] == 1
    assert spin_ranges[0][1] >= 1000


def test_iteration_loop_has_no_soft_reminder_and_trips_hard_max_iterations(tmp_path: Path) -> None:
    def _ping(step: int) -> str:
        return f"step-{step}"

    ping_tool = LocalTool(_ping, name="ping-step", concurrency_safe=True)

    # max_iterations=10，连续调工具 7 步后自然完成 -> 绝不注入 <system-reminder>
    steps_10: list[list[Delta] | BaseException] = [
        [
            Delta(
                id=f"s-{i}",
                tool_calls=[
                    ToolCall(id=f"c-{i}-a", name=ping_tool.name, arguments={"step": i}),
                    ToolCall(id=f"c-{i}-b", name=ping_tool.name, arguments={"step": i + 100}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ]
        for i in range(1, 8)
    ]
    steps_10.append(_stop_deltas("第 8 步收尾完成"))

    gw1 = _ScriptedGateway(steps=steps_10)
    engine1 = AgentEngine(gw1, home_dir=tmp_path / "h1")
    engine1.init()
    engine1.register_tool(ping_tool)
    agent1 = engine1.create_agent(
        Profile(
            name="十步无软提醒",
            prompt="系统",
            tools=[ping_tool.name],
            max_iterations=10,
        ),
        save=False,
    )
    agent1.set_model("mock")
    try:
        resp = agent1.invoke("执行多步任务")
    finally:
        agent1.close()

    assert resp.content == "第 8 步收尾完成"
    assert all(
        "<system-reminder>" not in tr.content
        for m in agent1.session.messages
        for tr in m.tool_results
    )

    # 耗尽 max_iterations 硬上限时发出 WarningCode.MAX_ITERATIONS
    steps_hit: list[list[Delta] | BaseException] = [
        [
            Delta(
                id=f"n-{i}",
                tool_calls=[ToolCall(id=f"nc-{i}", name=ping_tool.name, arguments={"step": i})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ]
        for i in range(1, 4)
    ]
    gw2 = _ScriptedGateway(steps=steps_hit)
    engine2 = AgentEngine(gw2, home_dir=tmp_path / "h2")
    engine2.init()
    engine2.register_tool(ping_tool)
    agent2 = engine2.create_agent(
        Profile(name="三步硬上限", prompt="系统", tools=[ping_tool.name], max_iterations=3),
        save=False,
    )
    agent2.set_model("mock")
    try:
        deltas2 = list(agent2.stream("触碰上限"))
    finally:
        agent2.close()
    warnings2 = [d.payload for d in deltas2 if d.event == DeltaEvent.WARNING]
    assert len(warnings2) == 1
    assert warnings2[0]["code"] == WarningCode.MAX_ITERATIONS


def test_length_truncation_emits_warning_and_keeps_legacy_continuation_readonly_compat(
    tmp_path: Path,
) -> None:
    # 1. 纯思考 LENGTH 截断：不自动续写，直接发 length_truncation 告警，并在下一轮出站投影补占位保角色交替
    gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="len-1",
                    content="",
                    thinking="长思考耗尽输出预算",
                    reasoning=[{"index": 0, "type": "thinking", "thinking": "长思考耗尽输出预算"}],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            _stop_deltas("已解释该前缀标记"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "h1")
    engine.init()
    profile = Profile(name="长度截断", prompt="系统", tools=[], max_iterations=10)
    assert engine.add_profile(profile) is True
    agent = engine.create_agent(profile, save=True)
    agent.set_model("mock-model")

    deltas: list[Delta] = list(agent.stream("请检查 app"))
    warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
    assert len(gw.requests) == 1
    assert len(warnings) == 1
    assert warnings[0]["code"] == WarningCode.LENGTH_TRUNCATION
    assert agent.session.messages[2].content == ""

    # 真实用户输入以 [vnag:continue] 开头绝不误判为内部续写；次轮请求中前一条纯思考助手被投影为占位符
    user_with_prefix: str = f"{LENGTH_CONTINUATION_PREFIX} 请解释这个标记"
    assert agent.invoke(user_with_prefix).content == "已解释该前缀标记"
    assert not is_continuation_message(agent.session.messages[-2])

    req2_msgs: list[Message] = gw.requests[1].messages
    assert [m.role for m in req2_msgs] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.USER]
    assert req2_msgs[2].content == TRUNCATED_ASSISTANT_PLACEHOLDER
    assert req2_msgs[2].thinking == ""
    assert req2_msgs[2].reasoning == []

    session_file: Path = tmp_path / "h1" / "session" / f"{agent.id}.json"
    reloaded = TaskAgent(
        engine,
        profile,
        Session.model_validate_json(session_file.read_text(encoding="utf-8")),
        save=False,
    )
    assert reloaded.round_prompt == user_with_prefix
    before_second_fork: TaskAgent = reloaded.fork(message_count=len(reloaded.session.messages) - 2, save=False)
    assert before_second_fork.round_prompt == "请检查 app"
    assert before_second_fork.round_start == 1
    before_second_fork.close()

    # 2. 兼容旧会话只读过滤：fork 拒绝停在旧 [vnag:continue] 消息上，build_plaintext_messages 跳过并合并相邻助手消息
    legacy_agent = TaskAgent(
        engine,
        profile,
        Session(
            id="legacy-cont-session",
            profile=profile.name,
            name="旧会话",
            model="mock-model",
            messages=[
                Message(role=Role.SYSTEM, content="系统"),
                Message(role=Role.USER, content="请检查 app"),
                Message(role=Role.ASSISTANT, content="前半"),
                Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
                Message(role=Role.ASSISTANT, content="后半"),
            ],
        ),
        save=False,
    )
    with pytest.raises(ValueError, match="内部自动续写提示消息"):
        legacy_agent.fork(message_count=4, save=False)
    forked: TaskAgent = legacy_agent.fork(save=False)
    assert forked.round_start == 1
    assert forked.round_prompt == "请检查 app"
    forked.close()
    legacy_agent.close()

    plain = reloaded._build_plaintext_messages([
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.USER, content="q"),
        Message(role=Role.ASSISTANT, content="前半"),
        Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
        Message(role=Role.ASSISTANT, content="后半"),
    ])
    assert [(m.role, m.content) for m in plain] == [
        (Role.SYSTEM, "sys"),
        (Role.USER, "q"),
        (Role.ASSISTANT, "前半后半"),
    ]
    reloaded.close()
    agent.close()


def test_length_truncation_partial_text_cross_turn_alternation_and_legacy_stale_cleanup(
    tmp_path: Path,
) -> None:
    # 1. 非空正文 LENGTH 截断保留有效正文与签名并直接发 length_truncation 告警，不自动续写
    valid_sig: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "有效思考", "signature": "sig-ok"}
    ]
    gw_text = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="c0",
                    content="第一段",
                    thinking="有效思考",
                    reasoning=valid_sig,
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            _stop_deltas("续问回复"),
        ]
    )
    eng_text = AgentEngine(gw_text, home_dir=tmp_path / "t1")
    eng_text.init()
    ag_text = eng_text.create_agent(
        Profile(name="正文截断告警", prompt="系统", tools=[], max_iterations=10),
        save=False,
    )
    ag_text.set_model("mock-model")
    deltas_text: list[Delta] = list(ag_text.stream("写长报告"))
    warnings_text: list[dict[str, Any]] = [
        d.payload for d in deltas_text if d.event == DeltaEvent.WARNING
    ]
    assert len(gw_text.requests) == 1
    assert "".join(d.content or "" for d in deltas_text) == "第一段"
    assert [w["code"] for w in warnings_text] == [WarningCode.LENGTH_TRUNCATION]
    assert ag_text.session.messages[-1].reasoning == valid_sig
    assert not is_continuation_message(ag_text.session.messages[-1])
    assert ag_text.invoke("继续").content == "续问回复"
    assert gw_text.requests[1].messages[2].reasoning == valid_sig
    ag_text.close()

    # 2. 纯思考 LENGTH 截断后开启下一轮，各网关出站角色依然严格交替
    gw_think = _ScriptedGateway(
        steps=[
            [Delta(id="k0", content="", thinking="思考0", finish_reason=FinishReason.LENGTH)],
            _stop_deltas("下一轮正常回答"),
        ]
    )
    eng_think = AgentEngine(gw_think, home_dir=tmp_path / "t2")
    eng_think.init()
    ag_think = eng_think.create_agent(
        Profile(name="纯思考截断跨轮", prompt="系统", tools=[], max_iterations=10),
        save=False,
    )
    ag_think.set_model("mock-model")
    list(ag_think.stream("第一轮纯思考"))
    assert ag_think.invoke("第二轮追问").content == "下一轮正常回答"
    turn2_req: Request = gw_think.requests[-1]
    cmpl_roles: list[str] = [m["role"] for m in CompletionGateway()._convert_messages(turn2_req.messages)]
    assert cmpl_roles == ["system", "user", "assistant", "user"]
    oai_items, _ = OpenaiGateway()._convert_input(turn2_req.messages)
    assert [item["role"] for item in oai_items] == ["user", "assistant", "user"]
    ag_think.close()

    # 3. 旧版会话重载后末尾残留悬挂内部续写提示 -> 新轮 stream() 自动清理不产生连续 USER
    gw_stale = _ScriptedGateway(steps=[_stop_deltas("清理后正常回答")])
    eng_stale = AgentEngine(gw_stale, home_dir=tmp_path / "t5")
    eng_stale.init()
    ag_stale = TaskAgent(
        eng_stale,
        Profile(name="悬挂恢复", prompt="系统", tools=[]),
        Session(
            id="stale-cont",
            profile="悬挂恢复",
            name="崩溃会话",
            model="mock",
            messages=[
                Message(role=Role.SYSTEM, content="系统"),
                Message(role=Role.USER, content="旧问题"),
                Message(role=Role.ASSISTANT, content="半截"),
                Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
            ],
        ),
        save=False,
    )
    assert ag_stale.invoke("新问题").content == "清理后正常回答"
    assert [m["role"] for m in CompletionGateway()._convert_messages(gw_stale.requests[0].messages)] == [
        "system", "user", "assistant", "user",
    ]
    ag_stale.close()


def test_single_round_low_pressure_zero_perturbation_and_unknown_model_budget_cache(
    tmp_path: Path,
) -> None:
    emit_tool, _, _ = _make_emit_tool()

    # 1. 低压力单轮（含 3 条均超过 PRUNE_THRESHOLD_CHARS 的可剪枝大输出，但总占用 < 80% 大窗口）：
    #    若错误触发 Stage 1 会立即剪枝第 1 条；严证低压力零剪枝、零摘要、水位不动、前缀字节一致
    gw_low = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="l1",
                    tool_calls=[ToolCall(id="lc1", name=emit_tool.name, arguments={"mode": "huge", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=1_000, output_tokens=20),
                )
            ],
            [
                Delta(
                    id="l2",
                    tool_calls=[ToolCall(id="lc2", name=emit_tool.name, arguments={"mode": "huge", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=5_000, output_tokens=20),
                )
            ],
            [
                Delta(
                    id="l3",
                    tool_calls=[ToolCall(id="lc3", name=emit_tool.name, arguments={"mode": "huge", "step": 3})],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=9_000, output_tokens=20),
                )
            ],
            _stop_deltas("低压力大输出完成", input_tokens=13_000),
        ],
        static_models={
            "big-win": ModelInfo(id="big-win", provider="scripted", context_window=200_000, max_output_tokens=8_000)
        },
    )
    eng_low = AgentEngine(gw_low, home_dir=tmp_path / "low")
    eng_low.init()
    eng_low.register_tool(emit_tool)
    ag_low = eng_low.create_agent(
        Profile(name="低压力大输出", prompt="系统", tools=[emit_tool.name], compaction_ratio=0.8),
        save=False,
    )
    ag_low.set_model("big-win")
    assert ag_low.invoke("低压力三连大输出").content == "低压力大输出完成"
    assert len(gw_low.requests) == 4
    assert ag_low.session.summary == ""
    assert ag_low.session.offset == 1
    assert ag_low.session.history_epoch == 0
    assert ag_low._pruned_until_index == 0
    assert ag_low._pruned_attachments_until_index == 0
    for idx in range(1, len(gw_low.requests)):
        prev_len: int = len(gw_low.requests[idx - 1].messages)
        assert [m.model_dump() for m in gw_low.requests[idx].messages[:prev_len]] == [
            m.model_dump() for m in gw_low.requests[idx - 1].messages
        ]
    ag_low.close()

    # 2. P1-7 回归：未知模型窗口且 list_models() 返回空列表时，单次 stream() 仅查询一次模型列表
    gw_unk = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="u1",
                    tool_calls=[ToolCall(id="uc1", name=emit_tool.name, arguments={"mode": "small", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="u2",
                    tool_calls=[ToolCall(id="uc2", name=emit_tool.name, arguments={"mode": "small", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("未知窗口完成"),
        ],
        models=[],
    )
    eng_unk = AgentEngine(gw_unk, home_dir=tmp_path / "unk")
    eng_unk.init()
    eng_unk.register_tool(emit_tool)
    ag_unk = eng_unk.create_agent(
        Profile(name="未知窗口缓存", prompt="系统", tools=[emit_tool.name], compaction_ratio=0.8),
        save=False,
    )
    ag_unk.set_model("custom-unknown-endpoint-model")
    assert ag_unk.invoke("三步未知模型").content == "未知窗口完成"
    assert gw_unk.list_models_calls == 1
    assert ag_unk.session.summary == ""
    ag_unk.close()


def test_single_round_interstep_pruning_protects_recent_and_preserves_history(
    tmp_path: Path,
) -> None:
    emit_tool, huge_payload, _ = _make_emit_tool()
    gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="s1-1",
                    tool_calls=[ToolCall(id="h1", name=emit_tool.name, arguments={"mode": "huge", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s1-2",
                    tool_calls=[ToolCall(id="h2", name=emit_tool.name, arguments={"mode": "huge", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s1-3",
                    tool_calls=[ToolCall(id="h3", name=emit_tool.name, arguments={"mode": "huge", "step": 3})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("Stage1单轮降压完成"),
        ],
        static_models={
            # threshold = floor(min(16000 * 0.8, (16000 - 1500) - 4000)) = 10500
            "s1-win": ModelInfo(id="s1-win", provider="scripted", context_window=16_000, max_output_tokens=1_500)
        },
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "s1")
    engine.init()
    engine.register_tool(emit_tool)
    agent = engine.create_agent(
        Profile(name="步间Stage1", prompt="系统", tools=[emit_tool.name], compaction_ratio=0.8),
        save=False,
    )
    agent.set_model("s1-win")
    assert agent.invoke("连续读三个大文件").content == "Stage1单轮降压完成"
    assert len(gw.requests) == 4
    assert agent.session.summary == ""
    assert agent.session.history_epoch == 0

    final_tool_msgs: list[Message] = [m for m in gw.requests[-1].messages if m.tool_results]
    assert len(final_tool_msgs) == 3
    assert PRUNE_MARKER in final_tool_msgs[0].tool_results[0].content
    assert PRUNE_MARKER not in final_tool_msgs[1].tool_results[0].content
    assert PRUNE_MARKER not in final_tool_msgs[2].tool_results[0].content
    assert agent.session.messages[3].tool_results[0].content == f"1:{huge_payload}"

    msgs: list[Message] = [
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.USER, content="goal"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="a", name="t", arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="a", name="t", content="x")]),
    ]
    assert select_text_cutoff(msgs, offset=1, keep_recent_tools=KEEP_RECENT_TOOLS) == 1
    assert select_round_cutoff(msgs, offset=1, retain_tokens=0) is None
    agent.close()


def test_single_round_interstep_summary_preserves_goal_signatures_and_delete_round(
    tmp_path: Path,
) -> None:
    emit_tool, _, _ = _make_emit_tool()
    kept_sig: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "最新步思考", "signature": "sig-keep-tail"}
    ]
    gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="m1",
                    tool_calls=[ToolCall(id="mc1", name=emit_tool.name, arguments={"mode": "medium", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="m2",
                    tool_calls=[ToolCall(id="mc2", name=emit_tool.name, arguments={"mode": "medium", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="m3",
                    thinking="最新步思考",
                    reasoning=kept_sig,
                    tool_calls=[ToolCall(id="mc3", name=emit_tool.name, arguments={"mode": "medium", "step": 3})],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=4_500, output_tokens=20),
                )
            ],
            # 即便摘要正文没有复述原始目标，摘要投影仍结构化保留原始用户目标
            _stop_deltas("仅简述前两步工具结果"),
            _stop_deltas("Stage2单轮压缩后完成", input_tokens=1_800),
        ],
        static_models={
            "s2-win": ModelInfo(id="s2-win", provider="scripted", context_window=6_000, max_output_tokens=500)
        },
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "s2")
    engine.init()
    engine.register_tool(emit_tool)
    agent = engine.create_agent(
        Profile(name="步间Stage2", prompt="系统", tools=[emit_tool.name], compaction_ratio=0.8),
        save=False,
    )
    agent.set_model("s2-win")
    assert agent.invoke("原始目标：修复单轮长任务").content == "Stage2单轮压缩后完成"
    assert len(gw.requests) == 5
    assert agent.session.summary == "仅简述前两步工具结果"
    assert agent.session.offset > 1
    assert agent.session.history_epoch == 1

    post_req: Request = gw.requests[4]
    assert post_req.messages[1].role == Role.USER
    assert post_req.messages[1].content.startswith(SUMMARY_PREFIX)
    assert "原始目标：修复单轮长任务" in post_req.messages[1].content
    assert "仅简述前两步工具结果" in post_req.messages[1].content
    assert post_req.messages[2].role == Role.ASSISTANT
    assert post_req.messages[2].tool_calls[0].id == "mc3"
    assert post_req.messages[2].reasoning == kept_sig
    assert post_req.messages[3].tool_results[0].id == "mc3"
    assert len(agent.session.messages) == 9

    # 回退到摘要偏移之前分叉会清空旧摘要并归位 offset
    pre_fork: TaskAgent = agent.fork(message_count=1, save=False)
    assert pre_fork.session.summary == ""
    assert pre_fork.session.offset == 1
    assert len(pre_fork.session.messages) == 1
    pre_fork.close()
    agent.close()


def test_rolling_summary_failure_truncation_and_abort_guards(tmp_path: Path) -> None:
    emit_tool, _, _ = _make_emit_tool()

    # 1. 摘要返回 FinishReason.LENGTH（被截断）-> 拒绝提交不完整摘要并发告警，保持原状态继续完成
    gw_trunc = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="t1",
                    tool_calls=[ToolCall(id="tc1", name=emit_tool.name, arguments={"mode": "medium", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="t2",
                    tool_calls=[ToolCall(id="tc2", name=emit_tool.name, arguments={"mode": "medium", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="t3",
                    tool_calls=[ToolCall(id="tc3", name=emit_tool.name, arguments={"mode": "medium", "step": 3})],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(input_tokens=4_500, output_tokens=20),
                )
            ],
            [Delta(id="sum-cut", content="半截摘要", finish_reason=FinishReason.LENGTH)],
            _stop_deltas("截断摘要跳过后继续完成"),
        ],
        static_models={
            "s2-win": ModelInfo(id="s2-win", provider="scripted", context_window=6_000, max_output_tokens=500)
        },
    )
    eng_trunc = AgentEngine(gw_trunc, home_dir=tmp_path / "trunc")
    eng_trunc.init()
    eng_trunc.register_tool(emit_tool)
    ag_trunc = eng_trunc.create_agent(
        Profile(name="截断摘要拒绝", prompt="系统", tools=[emit_tool.name], compaction_ratio=0.8),
        save=False,
    )
    ag_trunc.set_model("s2-win")
    trunc_deltas: list[Delta] = list(ag_trunc.stream("截断摘要测试"))
    trunc_warnings: list[str] = [
        str(d.payload.get("message", "")) for d in trunc_deltas if d.event == DeltaEvent.WARNING
    ]
    assert "".join(d.content or "" for d in trunc_deltas) == "截断摘要跳过后继续完成"
    assert len(trunc_warnings) == 1
    assert "长度限制被截断" in trunc_warnings[0]
    assert ag_trunc.session.summary == ""
    assert ag_trunc.session.offset == 1
    assert ag_trunc.session.history_epoch == 0
    ag_trunc.close()

    # 2. P1-5 回归：多分批滚动摘要期间调用 abort_stream() -> 立即停止后续分批且不提交 summary/offset
    abort_target: list[TaskAgent] = []

    def _abort_on_first_summary(req_idx: int, _req: Request) -> None:
        if req_idx == 0 and abort_target:
            abort_target[0].abort_stream()

    gw_abort = _ScriptedGateway(
        steps=[
            _stop_deltas("第1批摘要"),
            _stop_deltas("第2批摘要（不应被请求）"),
            _stop_deltas("主回答（不应被请求）"),
        ],
        static_models={
            "chunk-win": ModelInfo(id="chunk-win", provider="scripted", context_window=2_800, max_output_tokens=200)
        },
        on_step=_abort_on_first_summary,
    )
    eng_abort = AgentEngine(gw_abort, home_dir=tmp_path / "sum_abort")
    eng_abort.init()
    ag_abort = eng_abort.create_agent(
        Profile(name="摘要中止", prompt="系统", tools=[], compaction_ratio=0.75, compaction_turns=1),
        save=False,
    )
    ag_abort.set_model("chunk-win")
    for idx in range(4):
        ag_abort.session.messages.append(Message(role=Role.USER, content=f"旧问-{idx} " + ("背景" * 200)))
        ag_abort.session.messages.append(Message(role=Role.ASSISTANT, content=f"旧答-{idx} " + ("结论" * 200)))
    abort_target.append(ag_abort)

    list(ag_abort.stream("新问题"))
    assert len(gw_abort.requests) == 1
    assert ag_abort.session.summary == ""
    assert ag_abort.session.offset == 1
    assert ag_abort.session.history_epoch == 0
    ag_abort.close()


def test_resolve_model_info_requires_opt_in_for_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partial = ModelInfo(id="partial", context_window=32_768)
    static_only = ModelInfo(id="static-only", context_window=16_384)
    static = ModelInfo(id="conflict", name="静态模型", context_window=32_768, default_reasoning_effort="high")
    cached = ModelInfo(id=static.id, context_window=65_536, default_reasoning_effort="")
    gateway = _ScriptedGateway(
        steps=[],
        static_models={partial.id: partial, static.id: static, static_only.id: static_only},
        models=[ModelInfo(id=partial.id, max_output_tokens=4096), cached],
    )
    engine = AgentEngine(gateway, home_dir=tmp_path)
    list_models = Mock(wraps=engine.list_models)
    monkeypatch.setattr(engine, "list_models", list_models)

    try:
        assert resolve_model_info(engine, "", "unknown-model") is None
        assert resolve_model_info(engine, "", partial.id) == partial
        assert is_valid_reasoning_effort(engine, "", partial.id, "high")
        list_models.assert_not_called()
        assert gateway.list_models_calls == 0

        merged = resolve_model_info(engine, "", partial.id, allow_list_models=True)
        assert merged == partial.model_copy(update={"max_output_tokens": 4096})
        assert resolve_model_info(engine, "", partial.id) == merged
        assert resolve_model_info(engine, "", partial.id, allow_list_models=True) == merged

        # 缓存提供窗口和显式空档位，静态目录补上名称。
        expected = cached.model_copy(update={"name": static.name})
        assert resolve_model_info(engine, "", static.id) == expected
        list_models.assert_called_once_with(None)
        assert gateway.list_models_calls == 1

        # 缺少输出上限或目标模型时，允许查列表也只会读到引擎已缓存的整张表。
        for model_id, info in ((static.id, expected), (static_only.id, static_only), ("unknown-model", None)):
            list_models.reset_mock()
            assert resolve_model_info(engine, "", model_id, allow_list_models=True) == info
            list_models.assert_called_once_with(None)
            assert gateway.list_models_calls == 1
    finally:
        engine.close()


def test_overflow_summarizes_early_steps_even_after_pruning(tmp_path: Path) -> None:
    emit_tool, huge_payload, medium_payload = _make_emit_tool()

    def reject_oversized_request(_index: int, request: Request) -> None:
        # 剪枝后两步工具输出合计仍超窗，只有摘要早期步才能重试成功。
        size = sum(len(result.content) for message in request.messages for result in message.tool_results)
        if size > PRUNE_THRESHOLD_CHARS:
            raise RuntimeError("prompt is too long: exceeds context window")

    gateway = _ScriptedGateway(
        steps=[
            [Delta(
                id="first",
                tool_calls=[ToolCall(id="c1", name=emit_tool.name, arguments={"mode": "medium", "step": 1})],
                finish_reason=FinishReason.TOOL_CALLS,
            )],
            [Delta(
                id="last",
                tool_calls=[ToolCall(id="c2", name=emit_tool.name, arguments={"mode": "huge", "step": 2})],
                finish_reason=FinishReason.TOOL_CALLS,
            )],
            _stop_deltas("第一步摘要"),
            _stop_deltas("自愈成功"),
        ],
        on_step=reject_oversized_request,
    )
    engine = AgentEngine(gateway, home_dir=tmp_path)
    engine.init()
    engine.register_tool(emit_tool)
    agent = engine.create_agent(Profile(name="剪枝与摘要", prompt="系统", tools=[emit_tool.name]), save=False)
    agent.set_model("unknown-model")
    try:
        assert agent.invoke("检查两步输出").content == "自愈成功"
        assert len(gateway.requests) == 6
        original, pruned, summary, final = gateway.requests[2:]
        assert original.messages[-1].tool_results[0].content == f"2:{huge_payload}"
        assert pruned.messages[-3].tool_results[0].content == f"step-1:{medium_payload}"
        assert PRUNE_MARKER in pruned.messages[-1].tool_results[0].content
        assert summary.messages[-1].content == COMPACTION_PROMPT
        assert any(medium_payload in message.content for message in summary.messages)
        assert agent.session.summary == "第一步摘要"
        retry = final.messages
        assert "第一步摘要" in retry[1].content
        assert retry[2].tool_calls[0].id == "c2"
        assert PRUNE_MARKER in retry[3].tool_results[0].content
        assert agent.session.messages[-2].tool_results[0].content == f"2:{huge_payload}"
    finally:
        engine.close()


def test_overflow_recovery_single_round_escalation_and_mixed_tiny_history_huge_tool(
    tmp_path: Path,
) -> None:
    emit_tool, huge_payload, _ = _make_emit_tool()

    # 1. 单轮多步溢出自愈：压缩早期工具步、保留原始目标与最新步有效签名并重试成功
    ov_sig: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "溢出步思考", "signature": "sig-ov-tail"}
    ]
    gw_ov = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="o1",
                    tool_calls=[ToolCall(id="oc1", name=emit_tool.name, arguments={"mode": "small", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="o2",
                    thinking="溢出步思考",
                    reasoning=ov_sig,
                    tool_calls=[ToolCall(id="oc2", name=emit_tool.name, arguments={"mode": "small", "step": 2})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("This model's maximum context length is 128000 tokens"),
            _stop_deltas("单轮溢出早期步摘要"),
            _stop_deltas("单轮溢出自愈重试成功"),
        ]
    )
    eng_ov = AgentEngine(gw_ov, home_dir=tmp_path / "ov")
    eng_ov.init()
    eng_ov.register_tool(emit_tool)
    ag_ov = eng_ov.create_agent(
        Profile(name="单轮溢出自愈", prompt="系统", tools=[emit_tool.name]),
        save=False,
    )
    ag_ov.set_model("unknown-model")
    assert ag_ov.invoke("单轮多步溢出任务").content == "单轮溢出自愈重试成功"
    assert len(gw_ov.requests) == 5
    retry_req: Request = gw_ov.requests[-1]
    assert "单轮多步溢出任务" in retry_req.messages[1].content
    assert "单轮溢出早期步摘要" in retry_req.messages[1].content
    assert retry_req.messages[2].tool_calls[0].id == "oc2"
    assert retry_req.messages[2].reasoning == ov_sig
    assert retry_req.messages[3].tool_results[0].id == "oc2"
    ag_ov.close()

    # 2. 单步超大输出溢出兜底：Stage 1 回退剪枝当前超大工具结果并重试成功
    gw_ov1 = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="u1",
                    tool_calls=[ToolCall(id="uc1", name=emit_tool.name, arguments={"mode": "huge", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("prompt is too long: exceeds limit"),
            _stop_deltas("单步大输出剪枝自愈成功"),
        ]
    )
    eng_ov1 = AgentEngine(gw_ov1, home_dir=tmp_path / "ov1")
    eng_ov1.init()
    eng_ov1.register_tool(emit_tool)
    ag_ov1 = eng_ov1.create_agent(
        Profile(name="单步大输出溢出", prompt="系统", tools=[emit_tool.name]),
        save=False,
    )
    ag_ov1.set_model("unknown-model")
    assert ag_ov1.invoke("单步大输出").content == "单步大输出剪枝自愈成功"
    assert PRUNE_MARKER in gw_ov1.requests[-1].messages[-1].tool_results[0].content
    assert ag_ov1.session.messages[3].tool_results[0].content == f"1:{huge_payload}"
    ag_ov1.close()

    # 3. P1-6 回归：极短旧历史 + 本轮单步超大输出溢出 -> 摘要旧轮降压不足时追加剪枝最新超大工具输出
    gw_mix = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="mx1",
                    tool_calls=[ToolCall(id="mxc1", name=emit_tool.name, arguments={"mode": "huge", "step": 1})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("This model's maximum context length is 128000 tokens"),
            _stop_deltas("极短旧轮摘要"),
            _stop_deltas("混合历史追加剪枝后重试成功"),
        ]
    )
    eng_mix = AgentEngine(gw_mix, home_dir=tmp_path / "mix")
    eng_mix.init()
    eng_mix.register_tool(emit_tool)
    ag_mix = eng_mix.create_agent(
        Profile(name="极短旧历史加大输出", prompt="系统", tools=[emit_tool.name]),
        save=False,
    )
    ag_mix.set_model("unknown-model")
    ag_mix.session.messages.extend([
        Message(role=Role.USER, content="hi"),
        Message(role=Role.ASSISTANT, content="ok"),
    ])
    assert ag_mix.invoke("读取巨型日志").content == "混合历史追加剪枝后重试成功"
    assert PRUNE_MARKER in gw_mix.requests[-1].messages[-1].tool_results[0].content
    assert ag_mix.session.messages[-2].tool_results[0].content == f"1:{huge_payload}"
    ag_mix.close()


@pytest.mark.parametrize(
    "gateway_kind",
    ["completion", "openrouter", "openai", "anthropic", "deepseek_anthropic"],
)
def test_cross_gateway_wire_alternation_for_truncation_and_active_round_summary(
    gateway_kind: str,
) -> None:
    trunc_messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="首轮任务"),
        Message(role=Role.ASSISTANT, content=TRUNCATED_ASSISTANT_PLACEHOLDER),
        Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
        Message(
            role=Role.ASSISTANT,
            content="前半截正文",
            thinking="有效推理",
            reasoning=[{"index": 0, "type": "thinking", "thinking": "有效推理", "signature": "sig-gw"}],
        ),
        Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
    ]
    summary_messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n[当前任务原始目标]\n修复问题\n\n[历史进展摘要]\n已完成步1"),
        Message(
            role=Role.ASSISTANT,
            content="",
            thinking="步2推理",
            reasoning=[{"index": 0, "type": "thinking", "thinking": "步2推理", "signature": "sig-step2"}],
            tool_calls=[ToolCall(id="c2", name="read", arguments={"path": "a.py"})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c2", name="read", content="file body")],
        ),
    ]

    if gateway_kind in {"completion", "openrouter"}:
        gw: CompletionGateway = OpenrouterGateway() if gateway_kind == "openrouter" else CompletionGateway()
        assert [m["role"] for m in gw._convert_messages(trunc_messages)] == [
            "system", "user", "assistant", "user", "assistant", "user",
        ]
        assert [m["role"] for m in gw._convert_messages(summary_messages)] == [
            "system", "user", "assistant", "tool",
        ]
        return

    if gateway_kind == "openai":
        oai = OpenaiGateway()
        t_items, _ = oai._convert_input(trunc_messages)
        assert [item["role"] for item in t_items] == ["user", "assistant", "user", "assistant", "user"]
        s_items, _ = oai._convert_input(summary_messages)
        assert [item.get("role") or item.get("type") for item in s_items] == [
            "user", "function_call", "function_call_output",
        ]
        return

    pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    anth = AnthropicGateway()
    anth.enable_cache = False
    if gateway_kind == "deepseek_anthropic":
        anth.base_url = "https://api.deepseek.com/anthropic"

    _, t_wire = anth._convert_messages(trunc_messages)
    assert [m["role"] for m in t_wire] == ["user", "assistant", "user", "assistant", "user"]
    assert t_wire[3]["content"][0]["signature"] == "sig-gw"

    _, s_wire = anth._convert_messages(summary_messages)
    assert [m["role"] for m in s_wire] == ["user", "assistant", "user"]
    assert s_wire[1]["content"][0]["signature"] == "sig-step2"
    assert s_wire[2]["content"][0]["type"] == "tool_result"


@pytest.mark.parametrize("gateway_kind", ["bedrock", "gemini", "ollama"])
def test_optional_native_gateways_wire_alternation_for_s25_messages(
    gateway_kind: str,
) -> None:
    trunc_messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="首轮任务"),
        Message(role=Role.ASSISTANT, content=TRUNCATED_ASSISTANT_PLACEHOLDER),
        Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
    ]
    summary_messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n摘要内容"),
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="c2", name="read", arguments={"path": "a.py"})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c2", name="read", content="body")],
        ),
    ]

    if gateway_kind == "bedrock":
        pytest.importorskip("boto3")
        from vnag.gateways.bedrock_gateway import BedrockGateway

        br = BedrockGateway()
        _, t_br = br._convert_messages(trunc_messages)
        _, s_br = br._convert_messages(summary_messages)
        assert [m["role"] for m in t_br] == ["user", "assistant", "user"]
        assert [m["role"] for m in s_br] == ["user", "assistant", "user"]
        return

    if gateway_kind == "gemini":
        pytest.importorskip("google.genai")
        from vnag.gateways.gemini_gateway import GeminiGateway

        gem = GeminiGateway()
        _, t_gem = gem._convert_messages(trunc_messages)
        _, s_gem = gem._convert_messages(summary_messages)
        assert [c.role for c in t_gem] == ["user", "model", "user"]
        assert [c.role for c in s_gem] == ["user", "model", "user"]
        return

    pytest.importorskip("ollama")
    from vnag.gateways.ollama_gateway import OllamaGateway

    ol = OllamaGateway()
    assert [m["role"] for m in ol._convert_messages(trunc_messages)] == ["system", "user", "assistant", "user"]
    assert [m["role"] for m in ol._convert_messages(summary_messages)] == ["system", "user", "assistant", "tool"]
