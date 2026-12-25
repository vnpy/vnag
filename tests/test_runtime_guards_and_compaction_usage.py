from collections.abc import Callable, Generator, Iterable
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.agent import (
    COMPACTION_MAX_TOKENS,
    COMPACTION_PROMPT,
    MAX_PROTOCOL_ERROR_STREAK,
    TOOL_ARG_LENGTH_HINT,
    TaskAgent,
)
from vnag.compaction import TRUNCATED_ASSISTANT_PLACEHOLDER
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, build_tool_call
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.local import LocalTool, tool
from vnag.object import (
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
    ToolSchema,
    Usage,
)
from vnag.path_policy import PathPolicy, use_path_policy
from vnag.tools import terminal_tools
from vnag.tools.subagent_tools import SUBAGENT_TOOL_NAME, _collect_subagent_output

type StreamStep = Iterable[Delta] | Callable[[Request], Iterable[Delta]] | BaseException


class _TrackedStream:
    def __init__(self, events: list[Any]) -> None:
        self._events: list[Any] = list(events)
        self.closed: bool = False

    def __enter__(self) -> "_TrackedStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.closed = True
        return False

    def __iter__(self) -> Generator[Any]:
        yield from self._events


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[StreamStep] | None = None,
        *,
        gateway_name: str = "",
        static_models: dict[str, ModelInfo] | None = None,
    ) -> None:
        self.gateway_name: str = gateway_name or self.default_name
        self._steps: list[StreamStep] = list(steps or [])
        self._static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        if not self._steps:
            raise AssertionError("测试剧本已耗尽")
        step: StreamStep = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            yield from step(request)
        else:
            yield from step

    def list_models(self) -> list[ModelInfo]:
        return list(self._static_models.values())

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        info: ModelInfo | None = self._static_models.get(model_id)
        return info.model_copy(deep=True) if info is not None else None

    def write_log(self, text: str) -> None:
        return


def _stop_deltas(
    text: str,
    *,
    rid: str = "r-stop",
    usage: Usage | None = None,
) -> list[Delta]:
    deltas: list[Delta] = [Delta(id=rid, content=text)]
    if usage is not None:
        deltas.append(Delta(id=rid, usage=usage))
    deltas.append(Delta(id=rid, finish_reason=FinishReason.STOP))
    return deltas


_MISSING_DETAILS = object()


@pytest.mark.parametrize(
    ("incomplete_details", "expected"),
    [
        (_MISSING_DETAILS, FinishReason.LENGTH),
        (None, FinishReason.LENGTH),
        (SimpleNamespace(reason="max_output_tokens"), FinishReason.LENGTH),
        ({"reason": "max_output_tokens"}, FinishReason.LENGTH),
        (SimpleNamespace(reason=" MAX_OUTPUT_TOKENS "), FinishReason.LENGTH),
        (SimpleNamespace(reason=None), FinishReason.UNKNOWN),
        ({"reason": None}, FinishReason.UNKNOWN),
        ({"reason": ""}, FinishReason.UNKNOWN),
        ({"reason": "   "}, FinishReason.UNKNOWN),
        ({}, FinishReason.UNKNOWN),
        (SimpleNamespace(), FinishReason.UNKNOWN),
        (SimpleNamespace(reason="content_filter"), FinishReason.UNKNOWN),
        ({"reason": "content_filter"}, FinishReason.UNKNOWN),
        (SimpleNamespace(reason="max_messages"), FinishReason.UNKNOWN),
        (SimpleNamespace(reason="steered"), FinishReason.UNKNOWN),
        (SimpleNamespace(reason="reasoning_deadline_exceeded"), FinishReason.UNKNOWN),
    ],
)
def test_openai_gateway_incomplete_reason_routing_in_stream_and_invoke(
    monkeypatch: pytest.MonkeyPatch,
    incomplete_details: Any,
    expected: FinishReason,
) -> None:
    gateway = OpenaiGateway()
    resp_kwargs: dict[str, Any] = {
        "id": "resp-inc",
        "status": "incomplete",
        "output": [
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="部分输出")],
            )
        ],
        "usage": SimpleNamespace(input_tokens=15, output_tokens=6),
    }
    if incomplete_details is not _MISSING_DETAILS:
        resp_kwargs["incomplete_details"] = incomplete_details
    oai_resp = SimpleNamespace(**resp_kwargs)

    def _create(**params: Any) -> Any:
        if params.get("stream"):
            return _TrackedStream([
                SimpleNamespace(type="response.created", response=oai_resp),
                SimpleNamespace(type="response.output_text.delta", delta="部分输出"),
                SimpleNamespace(type="response.incomplete", response=oai_resp),
            ])
        return oai_resp

    monkeypatch.setattr(gateway, "client", SimpleNamespace(responses=SimpleNamespace(create=_create)))
    req = Request(model="gpt-5.4", messages=[Message(role=Role.USER, content="hi")])

    invoked: Response = gateway.invoke(req)
    assert invoked.finish_reason == expected
    assert invoked.content == "部分输出"

    deltas: list[Delta] = list(gateway.stream(req))
    assert "".join(d.content or "" for d in deltas) == "部分输出"
    assert [d.finish_reason for d in deltas if d.finish_reason is not None] == [expected]


@pytest.mark.parametrize(
    ("incomplete_reason", "expected_finish", "expect_length_hint"),
    [
        ("max_output_tokens", FinishReason.LENGTH, True),
        ("content_filter", FinishReason.UNKNOWN, False),
    ],
)
def test_openai_gateway_incomplete_function_call_blocked_and_completed_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    incomplete_reason: str,
    expected_finish: FinishReason,
    expect_length_hint: bool,
) -> None:
    executed: list[int] = []

    @tool(name="side_effect", concurrency_safe=False)
    def side_effect(x: int) -> str:
        executed.append(x)
        return f"ran:{x}"

    # 1. status="incomplete" 即使参数 JSON 语法完整也必须标 parse_error，绝不执行副作用
    incomplete_item = SimpleNamespace(
        type="function_call",
        call_id="fc-inc",
        name="side_effect",
        arguments='{"x": 1}',
        status="incomplete",
    )
    completed_item = SimpleNamespace(
        type="function_call",
        call_id="fc-ok",
        name="side_effect",
        arguments='{"x": 2}',
        status="completed",
    )
    omitted_status_item = SimpleNamespace(
        type="function_call",
        call_id="fc-legacy",
        name="side_effect",
        arguments='{"x": 3}',
    )
    oai_resp_all = SimpleNamespace(
        id="resp-fc-all",
        status="incomplete",
        incomplete_details=SimpleNamespace(reason=incomplete_reason),
        output=[incomplete_item, completed_item, omitted_status_item],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )

    gw = OpenaiGateway()
    monkeypatch.setattr(
        gw,
        "client",
        SimpleNamespace(responses=SimpleNamespace(create=lambda **_kw: oai_resp_all)),
    )
    inv = gw.invoke(Request(model="gpt-5.4", messages=[Message(role=Role.USER, content="hi")]))
    assert inv.finish_reason == expected_finish
    assert inv.message is not None
    tcs: list[ToolCall] = inv.message.tool_calls
    assert len(tcs) == 3
    assert tcs[0].parse_error is not None and "status=incomplete" in tcs[0].parse_error
    assert tcs[0].arguments == {}
    assert tcs[1].parse_error is None and tcs[1].arguments == {"x": 2}
    assert tcs[2].parse_error is None and tcs[2].arguments == {"x": 3}

    # 2. stream() 驱动 TaskAgent：status="incomplete" 项零副作用；完整项正常执行
    turn: int = 0
    captured_inputs: list[list[dict[str, Any]]] = []

    def _stream_create(**params: Any) -> _TrackedStream:
        nonlocal turn
        turn += 1
        captured_inputs.append(params["input"])
        if turn == 1:
            return _TrackedStream([
                SimpleNamespace(type="response.created", response=SimpleNamespace(id="r-1")),
                SimpleNamespace(type="response.output_item.done", item=incomplete_item),
                SimpleNamespace(type="response.output_item.done", item=completed_item),
                SimpleNamespace(type="response.incomplete", response=oai_resp_all),
            ])
        done_resp = SimpleNamespace(
            id="r-2",
            status="completed",
            output=[],
            usage=SimpleNamespace(input_tokens=12, output_tokens=4),
        )
        return _TrackedStream([
            SimpleNamespace(type="response.created", response=done_resp),
            SimpleNamespace(type="response.output_text.delta", delta="已收尾"),
            SimpleNamespace(type="response.completed", response=done_resp),
        ])

    monkeypatch.setattr(
        gw,
        "client",
        SimpleNamespace(responses=SimpleNamespace(create=_stream_create)),
    )
    engine = AgentEngine(gw, home_dir=tmp_path / f"fc-{incomplete_reason}")
    engine.init()
    engine.register_tool(side_effect)
    agent = engine.create_agent(
        Profile(name="未完成函数项", prompt="系统", tools=["side_effect"], max_iterations=4),
        save=False,
    )
    agent.set_model("gpt-5.4")
    try:
        assert agent.invoke("执行").content == "已收尾"
        tool_results: list[ToolResult] = agent.session.messages[3].tool_results
        assert "status=incomplete" in tool_results[0].content
        assert (TOOL_ARG_LENGTH_HINT in tool_results[0].content) is expect_length_hint
        if expected_finish == FinishReason.LENGTH:
            # FinishReason.LENGTH 整批 fail-closed：连同已完成的写工具亦跳过执行
            assert executed == []
            assert [r.is_error for r in tool_results] == [True, True]
            assert TOOL_ARG_LENGTH_HINT in tool_results[1].content
        else:
            # 非 LENGTH 终态下仅 incomplete 项拦截，completed 项正常执行
            assert executed == [2]
            assert [r.is_error for r in tool_results] == [True, False]
            assert tool_results[1].content == "ran:2"
    finally:
        agent.close()


def test_openai_gateway_content_filter_does_not_trigger_auto_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: int = 0
    gateway = OpenaiGateway()

    def _create(**params: Any) -> Any:
        nonlocal calls
        calls += 1
        oai_resp = SimpleNamespace(
            id=f"resp-cf-{calls}",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="content_filter"),
            output=[],
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )
        return _TrackedStream([
            SimpleNamespace(type="response.created", response=oai_resp),
            SimpleNamespace(type="response.output_text.delta", delta="被过滤前内容"),
            SimpleNamespace(type="response.incomplete", response=oai_resp),
        ])

    monkeypatch.setattr(gateway, "client", SimpleNamespace(responses=SimpleNamespace(create=_create)))
    engine = AgentEngine(gateway, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="过滤检查", prompt="系统", tools=[]), save=False)
    agent.set_model("gpt-5.4")
    try:
        deltas: list[Delta] = list(agent.stream("测试过滤"))
    finally:
        agent.close()

    assert calls == 1
    assert "".join(d.content or "" for d in deltas) == "被过滤前内容"
    warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
    assert len(warnings) == 1
    assert warnings[0]["code"] == "unexpected_finish_reason"


def test_run_shell_injects_non_interactive_env_without_mutating_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    workspace.mkdir()

    monkeypatch.setenv("PAGER", "less")
    monkeypatch.setenv("GIT_PAGER", "delta")
    monkeypatch.setenv("MANPAGER", "more")
    monkeypatch.setenv("LESS", "-FRX")
    monkeypatch.setenv("PIP_PROGRESS_BAR", "on")
    monkeypatch.setenv("TQDM_DISABLE", "0")

    built: dict[str, str] = terminal_tools._build_shell_env()
    assert built is not os.environ
    assert built["PAGER"] == "cat"
    assert built["GIT_PAGER"] == "cat"
    assert built["MANPAGER"] == "cat"
    assert built["LESS"] == "-R"
    assert built["PIP_PROGRESS_BAR"] == "off"
    assert built["TQDM_DISABLE"] == "1"
    assert os.environ["PAGER"] == "less"
    assert os.environ["GIT_PAGER"] == "delta"

    probe_script: Path = workspace / "probe_env.py"
    probe_script.write_text(
        "import json, os\n"
        "keys = ['PAGER', 'GIT_PAGER', 'MANPAGER', 'LESS', 'PIP_PROGRESS_BAR', 'TQDM_DISABLE']\n"
        "print(json.dumps({k: os.environ.get(k) for k in keys}, sort_keys=True))\n",
        encoding="utf-8",
    )
    cmd: str = (
        f'& "{sys.executable}" "{probe_script}"'
        if sys.platform == "win32"
        else f'"{sys.executable}" "{probe_script}"'
    )

    with use_path_policy(PathPolicy(cwd=workspace)):
        output: str = terminal_tools.run_shell(cmd)

    assert output.endswith("[exit code: 0]")
    payload_line: str = output.splitlines()[0]
    assert json.loads(payload_line) == {
        "GIT_PAGER": "cat",
        "LESS": "-R",
        "MANPAGER": "cat",
        "PAGER": "cat",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
    }
    assert os.environ["PAGER"] == "less"
    assert os.environ["GIT_PAGER"] == "delta"
    assert os.environ["MANPAGER"] == "more"
    assert os.environ["LESS"] == "-FRX"
    assert os.environ["PIP_PROGRESS_BAR"] == "on"
    assert os.environ["TQDM_DISABLE"] == "0"


def test_consecutive_protocol_error_breaker_triggers_and_resets_precisely(
    tmp_path: Path,
) -> None:
    @tool(name="calc", concurrency_safe=True)
    def calc(n: int) -> str:
        if n < 0:
            raise ToolError("n 不能为负")
        return f"val={n}"

    assert MAX_PROTOCOL_ERROR_STREAK == 3

    # 1. 连续 3 步全部为 parse_error 或未授权工具拒绝 -> 熔断并发 code="protocol_error_limit"，不发第 4 次请求
    gw_trip = _ScriptedGateway(
        steps=[
            [Delta(id="p1", tool_calls=[build_tool_call("c1", "calc", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="p2", tool_calls=[ToolCall(id="c2", name="ghost_tool", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [
                Delta(
                    id="p3",
                    tool_calls=[
                        build_tool_call("c3", "calc", "{still_bad"),
                        ToolCall(id="c4", name="unlisted_tool", arguments={}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("不应到达第4步"),
        ]
    )
    eng_trip = AgentEngine(gw_trip, home_dir=tmp_path / "trip")
    eng_trip.init()
    eng_trip.register_tool(calc)
    ag_trip = eng_trip.create_agent(
        Profile(name="熔断测试", prompt="系统", tools=["calc"], max_iterations=10),
        save=False,
    )
    ag_trip.set_model("mock")
    try:
        deltas_trip: list[Delta] = list(ag_trip.stream("开始"))
        warnings_trip = [d.payload for d in deltas_trip if d.event == DeltaEvent.WARNING]
        assert len(gw_trip.requests) == 3
        assert len(warnings_trip) == 1
        assert warnings_trip[0]["code"] == "protocol_error_limit"
        assert warnings_trip[0]["message"]
        # 会话历史配对完整，可直接 fork
        forked = ag_trip.fork(save=False)
        forked.close()
    finally:
        ag_trip.close()

    # 2. 刚好 max_iterations == 3 且第 3 步触发熔断时，只发 protocol_error_limit，不叠加 max_iterations
    gw_exact = _ScriptedGateway(
        steps=[
            [Delta(id="e1", tool_calls=[ToolCall(id="ec1", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="e2", tool_calls=[ToolCall(id="ec2", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="e3", tool_calls=[ToolCall(id="ec3", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
        ]
    )
    eng_exact = AgentEngine(gw_exact, home_dir=tmp_path / "exact")
    eng_exact.init()
    ag_exact = eng_exact.create_agent(
        Profile(name="边界熔断", prompt="系统", tools=[], max_iterations=3),
        save=False,
    )
    ag_exact.set_model("mock")
    try:
        deltas_exact: list[Delta] = list(ag_exact.stream("边界"))
        assert [d.payload["code"] for d in deltas_exact if d.event == DeltaEvent.WARNING] == [
            "protocol_error_limit"
        ]
    finally:
        ag_exact.close()

    # 3. 业务 ToolError、审批拒绝、混合有效批、LENGTH 自动续写均立即清零连续协议错误计数
    reject_once: list[bool] = [True]
    approve_calls: list[tuple[str, dict[str, Any]]] = []

    def _approve(tc: ToolCall) -> bool:
        approve_calls.append((tc.name, dict(tc.arguments)))
        if tc.arguments.get("n") == 99 and reject_once:
            reject_once.pop()
            return False
        return True

    gw_reset = _ScriptedGateway(
        steps=[
            # 连续 2 次协议错误
            [Delta(id="r1", tool_calls=[build_tool_call("rc1", "calc", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r2", tool_calls=[ToolCall(id="rc2", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            # 第 3 步为普通业务异常 -> 清零
            [Delta(id="r3", tool_calls=[ToolCall(id="rc3", name="calc", arguments={"n": -1})], finish_reason=FinishReason.TOOL_CALLS)],
            # 再连续 2 次协议错误
            [Delta(id="r4", tool_calls=[build_tool_call("rc4", "calc", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r5", tool_calls=[ToolCall(id="rc5", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            # 第 6 步为审批拒绝 -> 清零
            [Delta(id="r6", tool_calls=[ToolCall(id="rc6", name="calc", arguments={"n": 99})], finish_reason=FinishReason.TOOL_CALLS)],
            # 再连续 2 次协议错误
            [Delta(id="r7", tool_calls=[build_tool_call("rc7", "calc", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r8", tool_calls=[ToolCall(id="rc8", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            # 第 9 步同批混有 1 个有效授权调用与 1 个未授权调用 -> 清零
            [
                Delta(
                    id="r9",
                    tool_calls=[
                        ToolCall(id="rc9a", name="ghost", arguments={}),
                        ToolCall(id="rc9b", name="calc", arguments={"n": 7}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            # 再连续 2 次协议错误 + 1 次无工具 LENGTH 续写 -> 清零
            [Delta(id="r10", tool_calls=[ToolCall(id="rc10", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r11", tool_calls=[build_tool_call("rc11", "calc", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r12", content="半截", finish_reason=FinishReason.LENGTH)],
            [Delta(id="r13", tool_calls=[ToolCall(id="rc13", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            _stop_deltas("全部复位并正常完成"),
        ]
    )
    eng_reset = AgentEngine(gw_reset, home_dir=tmp_path / "reset")
    eng_reset.init()
    eng_reset.register_tool(calc)
    ag_reset = eng_reset.create_agent(
        Profile(name="计数清零", prompt="系统", tools=["calc"], max_iterations=20),
        save=False,
        approve=_approve,
    )
    ag_reset.set_model("mock")
    try:
        deltas_reset: list[Delta] = list(ag_reset.stream("连续测试"))
        assert len(gw_reset.requests) == 14
        assert not any(d.event == DeltaEvent.WARNING for d in deltas_reset)
        assert "".join(d.content or "" for d in deltas_reset) == "半截全部复位并正常完成"
        assert approve_calls == [
            ("calc", {"n": -1}),
            ("calc", {"n": 99}),
            ("calc", {"n": 7}),
        ]
        # 显式验证第 3 步业务错误、第 6 步审批拒绝、第 9 步混合批的真实 ToolResult
        step3_res = gw_reset.requests[3].messages[-1].tool_results
        assert len(step3_res) == 1 and step3_res[0].is_error is True and "n 不能为负" in step3_res[0].content
        step6_res = gw_reset.requests[6].messages[-1].tool_results
        assert len(step6_res) == 1 and step6_res[0].is_error is True and "未通过审批" in step6_res[0].content
        step9_res = gw_reset.requests[9].messages[-1].tool_results
        assert [r.is_error for r in step9_res] == [True, False]
        assert "未被当前会话授权" in step9_res[0].content
        assert step9_res[1].content == "val=7"
    finally:
        ag_reset.close()

    # 4. MCP 工具在轮初已授权、运行期从目录移除（下线）不计入协议错误，且清零连续协议错误计数
    eng_mcp_holder: list[AgentEngine] = []

    def _drop_mcp_then_call(_req: Request) -> Generator[Delta]:
        eng_mcp_holder[0]._mcp_schemas.clear()
        yield Delta(
            id="m-off-1",
            tool_calls=[ToolCall(id="mc-1", name="mcp_demo", arguments={})],
            finish_reason=FinishReason.TOOL_CALLS,
        )

    gw_mcp = _ScriptedGateway(
        steps=[
            [Delta(id="mp-1", tool_calls=[build_tool_call("mp-c1", "mcp_demo", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="mp-2", tool_calls=[ToolCall(id="mp-c2", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            # 第 3-5 步：mcp_demo 运行期下线连续 3 次，既清零前 2 次协议错误，自身也不触发熔断
            _drop_mcp_then_call,
            [Delta(id="m-off-2", tool_calls=[ToolCall(id="mc-2", name="mcp_demo", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="m-off-3", tool_calls=[ToolCall(id="mc-3", name="mcp_demo", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            # 后续再错 2 次仍未达 3 次上限，最终正常完成
            [Delta(id="mp-3", tool_calls=[ToolCall(id="mp-c3", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="mp-4", tool_calls=[build_tool_call("mp-c4", "mcp_demo", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            _stop_deltas("MCP下线未误熔断"),
        ]
    )
    eng_mcp = AgentEngine(gw_mcp, home_dir=tmp_path / "mcp_offline")
    eng_mcp.init()
    eng_mcp._mcp_schemas["mcp_demo"] = ToolSchema(
        name="mcp_demo",
        description="演示 MCP 工具",
        parameters={"type": "object", "properties": {}},
    )
    eng_mcp_holder.append(eng_mcp)
    ag_mcp = eng_mcp.create_agent(
        Profile(name="MCP下线回归", prompt="系统", tools=["mcp_demo"], max_iterations=12),
        save=False,
    )
    ag_mcp.set_model("mock")
    try:
        mcp_deltas: list[Delta] = list(ag_mcp.stream("调用 MCP"))
        assert len(gw_mcp.requests) == 8
        assert not any(d.event == DeltaEvent.WARNING for d in mcp_deltas)
        assert "".join(d.content or "" for d in mcp_deltas) == "MCP下线未误熔断"
        for req_idx in (3, 4, 5):
            offline_res = gw_mcp.requests[req_idx].messages[-1].tool_results[0]
            assert offline_res.is_error is True
            assert "当前已不可用或已从目录移除" in offline_res.content
    finally:
        ag_mcp.close()


def test_empty_tool_calls_finish_reason_emits_structured_warning_and_recovers(
    tmp_path: Path,
) -> None:
    gw = _ScriptedGateway(
        steps=[
            [Delta(id="empty-1", content="", finish_reason=FinishReason.TOOL_CALLS)],
            _stop_deltas("下一轮正常回复"),
            [Delta(id="empty-2", content="准备调用工具", finish_reason=FinishReason.TOOL_CALLS)],
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(
        Profile(name="空工具终态", prompt="系统", tools=[], max_iterations=5),
        save=False,
    )
    agent.set_model("mock")
    try:
        deltas1: list[Delta] = list(agent.stream("第一问"))
        warnings1 = [d.payload for d in deltas1 if d.event == DeltaEvent.WARNING]
        assert len(gw.requests) == 1
        assert len(warnings1) == 1
        assert warnings1[0]["code"] == "empty_tool_calls"
        assert warnings1[0]["message"]

        # 下一轮出站消息自动补占位以维持角色交替
        assert agent.invoke("第二问").content == "下一轮正常回复"
        assert gw.requests[1].messages[2].content == TRUNCATED_ASSISTANT_PLACEHOLDER

        deltas3: list[Delta] = list(agent.stream("第三问"))
        assert "".join(d.content or "" for d in deltas3) == "准备调用工具"
        assert [d.payload["code"] for d in deltas3 if d.event == DeltaEvent.WARNING] == [
            "empty_tool_calls"
        ]
        assert agent.session.messages[-1].content == "准备调用工具"
    finally:
        agent.close()


def test_compaction_prompt_sections_and_summary_usage_aggregation(
    tmp_path: Path,
) -> None:
    # 1. 验证续作型 COMPACTION_PROMPT 兼容既有开头并覆盖五大工程段落与预算约束
    assert "请将以上对话压缩为一段供后续继续对话使用的上下文摘要。" in COMPACTION_PROMPT
    assert str(COMPACTION_MAX_TOKENS) in COMPACTION_PROMPT
    for marker in (
        "目标与约束",
        "关键文件与符号",
        "命令与测试结果",
        "未决错误与阻塞点",
        "当前状态与下一步",
    ):
        assert marker in COMPACTION_PROMPT

    # 2. 多分批滚动摘要四桶用量归集到 stream/invoke，且绝不污染 assistant_msg.usage / _last_input_tokens
    gw_ok = _ScriptedGateway(
        steps=[
            _stop_deltas(
                "批次1摘要",
                rid="sum-1",
                usage=Usage(input_tokens=300, output_tokens=40, cache_read_tokens=50, cache_write_tokens=10),
            ),
            _stop_deltas(
                "合并后摘要",
                rid="sum-2",
                usage=Usage(input_tokens=200, output_tokens=30, cache_read_tokens=25, cache_write_tokens=5),
            ),
            _stop_deltas(
                "主回答",
                rid="main-1",
                usage=Usage(input_tokens=150, output_tokens=20, cache_read_tokens=10, cache_write_tokens=0),
            ),
        ],
        static_models={
            "tiny-win": ModelInfo(id="tiny-win", provider="scripted", context_window=3_000, max_output_tokens=200)
        },
    )
    eng_ok = AgentEngine(gw_ok, home_dir=tmp_path / "ok")
    eng_ok.init()
    ag_ok = eng_ok.create_agent(
        Profile(name="摘要用量", prompt="系统", tools=[], compaction_ratio=0.75, compaction_turns=1),
        save=False,
    )
    ag_ok.set_model("tiny-win")
    for idx in range(4):
        ag_ok.session.messages.append(Message(role=Role.USER, content=f"旧问-{idx} " + ("内容" * 200)))
        ag_ok.session.messages.append(Message(role=Role.ASSISTANT, content=f"旧答-{idx} " + ("结论" * 200)))
    try:
        resp: Response = ag_ok.invoke("新问题")
        assert resp.content == "主回答"
        assert resp.id == "main-1"
        assert resp.usage == Usage(
            input_tokens=650,
            output_tokens=90,
            cache_read_tokens=85,
            cache_write_tokens=15,
        )
        # 末条助手消息仅记录主请求用量，避免下次 _last_input_tokens 被摘要输入虚高触发误压缩
        assert ag_ok.session.messages[-1].usage == Usage(
            input_tokens=150,
            output_tokens=20,
            cache_read_tokens=10,
            cache_write_tokens=0,
        )
        assert ag_ok._last_input_tokens() == 160
    finally:
        ag_ok.close()

    # 3. 摘要失败时仍归集已消耗用量并发 code="compaction_failed"，不篡改 summary/offset
    gw_fail = _ScriptedGateway(
        steps=[
            [
                Delta(id="sf-1", content="半截摘要"),
                Delta(id="sf-1", usage=Usage(input_tokens=180, output_tokens=25)),
                Delta(id="sf-1", finish_reason=FinishReason.LENGTH),
            ],
            _stop_deltas("跳过失败摘要后完成", rid="main-2", usage=Usage(input_tokens=120, output_tokens=15)),
        ],
        static_models={
            "fail-win": ModelInfo(id="fail-win", provider="scripted", context_window=4_000, max_output_tokens=200)
        },
    )
    eng_fail = AgentEngine(gw_fail, home_dir=tmp_path / "fail")
    eng_fail.init()
    ag_fail = eng_fail.create_agent(
        Profile(name="失败摘要用量", prompt="系统", tools=[], compaction_threshold=5, compaction_turns=1),
        save=False,
    )
    ag_fail.set_model("fail-win")
    ag_fail.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=10, output_tokens=2)),
    ])
    try:
        fail_deltas: list[Delta] = list(ag_fail.stream("继续"))
        fail_warnings = [d.payload for d in fail_deltas if d.event == DeltaEvent.WARNING]
        assert len(fail_warnings) == 1
        assert fail_warnings[0]["code"] == "compaction_failed"
        assert ag_fail.session.summary == ""
        assert ag_fail.session.offset == 1
        total_in = sum(d.usage.total_input_tokens for d in fail_deltas if d.usage)
        total_out = sum(d.usage.output_tokens for d in fail_deltas if d.usage)
        assert total_in == 300
        assert total_out == 40
    finally:
        ag_fail.close()

    # 3b. 摘要返回非空半截正文 + FinishReason.UNKNOWN（如 content_filter）：拒绝覆盖原摘要并保留已计费 Usage
    gw_unk_sum = _ScriptedGateway(
        steps=[
            [
                Delta(id="su-1", content="半截被过滤摘要"),
                Delta(id="su-1", usage=Usage(input_tokens=160, output_tokens=22)),
                Delta(id="su-1", finish_reason=FinishReason.UNKNOWN),
            ],
            _stop_deltas("保留旧摘要后完成", rid="main-unk", usage=Usage(input_tokens=90, output_tokens=12)),
        ],
    )
    eng_unk_sum = AgentEngine(gw_unk_sum, home_dir=tmp_path / "unk_sum")
    eng_unk_sum.init()
    ag_unk_sum = eng_unk_sum.create_agent(
        Profile(name="未知终态摘要", prompt="系统", tools=[], compaction_threshold=5, compaction_turns=1),
        save=False,
    )
    ag_unk_sum.set_model("mock")
    ag_unk_sum.session.messages.extend([
        Message(role=Role.USER, content="更早问"),
        Message(role=Role.ASSISTANT, content="更早答"),
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=10, output_tokens=2)),
    ])
    ag_unk_sum.session.summary = "既有有效摘要"
    ag_unk_sum.session.offset = 3
    ag_unk_sum.session.history_epoch = 2
    try:
        unk_deltas: list[Delta] = list(ag_unk_sum.stream("继续追问"))
        unk_warnings = [d.payload for d in unk_deltas if d.event == DeltaEvent.WARNING]
        assert len(unk_warnings) == 1
        assert unk_warnings[0]["code"] == "compaction_failed"
        assert ag_unk_sum.session.summary == "既有有效摘要"
        assert ag_unk_sum.session.offset == 3
        assert ag_unk_sum.session.history_epoch == 2
        assert sum(d.usage.total_input_tokens for d in unk_deltas if d.usage) == 250
        assert sum(d.usage.output_tokens for d in unk_deltas if d.usage) == 34
        assert ag_unk_sum._last_input_tokens() == 90
    finally:
        ag_unk_sum.close()

    # 4. 溢出恢复路径的摘要用量也完整归集，不重复累加
    gw_ov = _ScriptedGateway(
        steps=[
            RuntimeError("This model's maximum context length is 128000 tokens"),
            _stop_deltas("溢出摘要", rid="ov-sum", usage=Usage(input_tokens=400, output_tokens=60)),
            _stop_deltas("溢出重试成功", rid="ov-main", usage=Usage(input_tokens=100, output_tokens=20)),
        ]
    )
    eng_ov = AgentEngine(gw_ov, home_dir=tmp_path / "ov")
    eng_ov.init()
    ag_ov = eng_ov.create_agent(Profile(name="溢出用量", prompt="系统", tools=[]), save=False)
    ag_ov.set_model("mock")
    ag_ov.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答"),
    ])
    try:
        ov_resp: Response = ag_ov.invoke("新问题")
        assert ov_resp.content == "溢出重试成功"
        assert ov_resp.usage == Usage(input_tokens=500, output_tokens=80)
        assert ag_ov._last_input_tokens() == 100
    finally:
        ag_ov.close()

    # 5. 摘要期间中止：不产出额外 Delta，不提交 summary/offset
    abort_holder: list[TaskAgent] = []

    def _abort_during_summary(_req: Request) -> Generator[Delta]:
        yield Delta(id="ab-sum", content="半截", usage=Usage(input_tokens=90, output_tokens=10))
        abort_holder[0].abort_stream()
        yield Delta(id="ab-sum", finish_reason=FinishReason.STOP)

    gw_ab = _ScriptedGateway(steps=[_abort_during_summary, _stop_deltas("不应执行")])
    eng_ab = AgentEngine(gw_ab, home_dir=tmp_path / "ab")
    eng_ab.init()
    ag_ab = eng_ab.create_agent(
        Profile(name="中止摘要", prompt="系统", tools=[], compaction_threshold=5, compaction_turns=1),
        save=False,
    )
    ag_ab.set_model("mock")
    ag_ab.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=10, output_tokens=2)),
    ])
    abort_holder.append(ag_ab)
    try:
        ab_deltas: list[Delta] = list(ag_ab.stream("中止测试"))
        assert ab_deltas == []
        assert ag_ab.session.summary == ""
        assert ag_ab.session.offset == 1
    finally:
        ag_ab.close()


def test_warning_codes_subagent_code_matching_and_incremental_tool_save(
    tmp_path: Path,
) -> None:
    # 1. 验证全部 WARNING 事件携带稳定 code
    ping_calls: list[int] = []

    def _ping() -> str:
        ping_calls.append(1)
        return "pong"

    ping_tool = LocalTool(_ping, name="ping", concurrency_safe=True)

    def _run_warning_codes(
        sub: str,
        steps: list[StreamStep],
        *,
        max_iterations: int = 1,
        tools: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        gw = _ScriptedGateway(steps=steps)
        eng = AgentEngine(gw, home_dir=tmp_path / sub)
        eng.init()
        if tools:
            eng.register_tool(ping_tool)
        ag = eng.create_agent(
            Profile(name=sub, prompt="系统", tools=tools or [], max_iterations=max_iterations),
            save=False,
        )
        ag.set_model("mock")
        try:
            return [d.payload for d in ag.stream("测试") if d.event == DeltaEvent.WARNING]
        finally:
            ag.close()

    assert [w["code"] for w in _run_warning_codes("w-len", [[Delta(id="l", content="截", finish_reason=FinishReason.LENGTH)]])] == [
        "length_truncation"
    ]
    assert [w["code"] for w in _run_warning_codes("w-unk", [[Delta(id="u", content="异", finish_reason=FinishReason.UNKNOWN)]])] == [
        "unexpected_finish_reason"
    ]
    assert [
        w["code"]
        for w in _run_warning_codes(
            "w-max",
            [[Delta(id="m", tool_calls=[ToolCall(id="t1", name="ping", arguments={})], finish_reason=FinishReason.TOOL_CALLS)]],
            max_iterations=1,
            tools=["ping"],
        )
    ] == ["max_iterations"]

    # 2. subagent 仅按结构化致命告警码（max_iterations/protocol_error_limit/empty_tool_calls）判定失败，不再匹配中文文案
    class _FakeChild:
        def __init__(self, deltas: list[Delta]) -> None:
            self._deltas = deltas

        def stream(self, _task: str) -> Generator[Delta]:
            yield from self._deltas

        def abort_stream(self) -> None:
            return

    for fatal_code, msg in (
        ("max_iterations", "iteration budget reached"),
        ("protocol_error_limit", "too many malformed tool calls"),
        ("empty_tool_calls", "tool_calls finish reason without calls"),
    ):
        fake_fatal = _FakeChild([
            Delta(id="cf", content="partial"),
            Delta(id="cf", event=DeltaEvent.WARNING, payload={"code": fatal_code, "message": msg}),
        ])
        with pytest.raises(ToolError, match=msg):
            _collect_subagent_output(fake_fatal, "do work", None)  # type: ignore[arg-type]  # 测试替身仅实现 _collect_subagent_output 所需的 stream/abort_stream 接口

    # 非致命码及无 code 的旧中文文案均不再被硬匹配为致命失败
    for payload in (
        {"code": "length_truncation", "message": "接近最大迭代次数但已输出结论"},
        {"code": "compaction_failed", "message": "摘要压缩失败已跳过"},
        {"message": "达到最大迭代次数限制"},
    ):
        fake_non_fatal = _FakeChild([
            Delta(id="cn", content="可用结论"),
            Delta(id="cn", event=DeltaEvent.WARNING, payload=payload),
        ])
        non_fatal_out: str = _collect_subagent_output(fake_non_fatal, "do work", None)  # type: ignore[arg-type]  # 测试替身仅实现 _collect_subagent_output 所需的 stream/abort_stream 接口
        assert "可用结论" in non_fatal_out
        assert "[子代理告警:" in non_fatal_out

    # 端到端 subagent 依次命中 max_iterations（真实执行只读工具）、protocol_error_limit 与 empty_tool_calls -> 均返回 is_error=True
    ping_calls.clear()
    sub_gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="p-sub-max",
                    tool_calls=[
                        ToolCall(id="s-max", name=SUBAGENT_TOOL_NAME, arguments={"task": "跑满步数", "profile": "限步子档"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ch-max", tool_calls=[ToolCall(id="ch-t1", name="ping", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [
                Delta(
                    id="p-sub-proto",
                    tool_calls=[
                        ToolCall(id="s-proto", name=SUBAGENT_TOOL_NAME, arguments={"task": "触发协议熔断", "profile": "多步子档"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ch-p1", tool_calls=[ToolCall(id="cp1", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="ch-p2", tool_calls=[ToolCall(id="cp2", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="ch-p3", tool_calls=[ToolCall(id="cp3", name="ghost", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            [
                Delta(
                    id="p-sub-empty",
                    tool_calls=[
                        ToolCall(id="s-empty", name=SUBAGENT_TOOL_NAME, arguments={"task": "空工具终态", "profile": "多步子档"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ch-empty", content="准备调用", finish_reason=FinishReason.TOOL_CALLS)],
            _stop_deltas("主流程收尾"),
        ]
    )
    eng_sub = AgentEngine(sub_gw, home_dir=tmp_path / "sub_max")
    eng_sub.init()
    eng_sub.register_tool(ping_tool)
    assert eng_sub.add_profile(
        Profile(name="限步子档", prompt="系统", tools=["ping"], max_iterations=1)
    ) is True
    assert eng_sub.add_profile(
        Profile(name="多步子档", prompt="系统", tools=["ping"], max_iterations=5)
    ) is True
    parent_ag = eng_sub.create_agent(
        Profile(name="父档", prompt="系统", tools=[SUBAGENT_TOOL_NAME, "ping"], max_iterations=6),
        save=False,
    )
    parent_ag.set_model("mock")
    try:
        assert parent_ag.invoke("派发子代理").content == "主流程收尾"
        assert ping_calls == [1]
        assert "ping" in {s.name for s in sub_gw.requests[1].tool_schemas}
        for req_idx in (2, 6, 8):
            sub_res: ToolResult = sub_gw.requests[req_idx].messages[-1].tool_results[0]
            assert sub_res.is_error is True
            assert "子代理异常未完成" in sub_res.content
    finally:
        parent_ag.close()

    # 3. save=True 在工具批次闭合后立即增量原子落盘；save=False 全程零落盘
    mid_stream_snapshots: list[int] = []
    session_file_holder: list[Path] = []

    def _inspect_disk_on_step2(_req: Request) -> Generator[Delta]:
        path: Path = session_file_holder[0]
        assert path.is_file()
        persisted = Session.model_validate_json(path.read_text(encoding="utf-8"))
        mid_stream_snapshots.append(len(persisted.messages))
        assert persisted.messages[-2].role == Role.ASSISTANT
        assert persisted.messages[-2].tool_calls[0].id == "save-t1"
        assert persisted.messages[-1].role == Role.USER
        assert persisted.messages[-1].tool_results[0].content == "pong"
        yield from _stop_deltas("落盘后完成")

    gw_save = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="sv-1",
                    tool_calls=[ToolCall(id="save-t1", name="ping", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _inspect_disk_on_step2,
        ]
    )
    eng_save = AgentEngine(gw_save, home_dir=tmp_path / "inc_save")
    eng_save.init()
    eng_save.register_tool(ping_tool)
    save_profile = Profile(name="增量落盘", prompt="系统", tools=["ping"], max_iterations=5)
    assert eng_save.add_profile(save_profile) is True
    ag_save = eng_save.create_agent(save_profile, save=True)
    ag_save.set_model("mock")
    session_file_holder.append(eng_save.session_dir / f"{ag_save.id}.json")
    try:
        assert ag_save.invoke("测试增量落盘").content == "落盘后完成"
        assert mid_stream_snapshots == [4]
    finally:
        ag_save.close()

    gw_nosave = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="ns-1",
                    tool_calls=[ToolCall(id="ns-t1", name="ping", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("无落盘完成"),
        ]
    )
    eng_nosave = AgentEngine(gw_nosave, home_dir=tmp_path / "no_save")
    eng_nosave.init()
    eng_nosave.register_tool(ping_tool)
    ag_nosave = eng_nosave.create_agent(save_profile, save=False)
    ag_nosave.set_model("mock")
    try:
        assert ag_nosave.invoke("测试不落盘").content == "无落盘完成"
        assert not (eng_nosave.session_dir / f"{ag_nosave.id}.json").exists()
    finally:
        ag_nosave.close()
