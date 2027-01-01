import base64
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace
from typing import Any
import zlib

from pydantic import ValidationError
import pytest

from vnag import image as _image
from vnag.agent import (
    MAX_ALLOWED_TOOLS_HINT,
    MAX_DENIED_TOOL_HINT_CHARS,
    TOOL_ARG_LENGTH_HINT,
    AgentTool,
    TaskAgent,
)
from vnag.compaction import (
    resolve_compaction_budget,
    resolve_max_tokens,
    resolve_model_info,
    resolve_summary_budget,
)
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, build_tool_call
from vnag.catalog import get_model_info
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.local import LocalTool, tool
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
from vnag.policy import FileSandboxMode, PathPolicy, get_active_path_policy, use_path_policy
from vnag.profile import SHELL_TOOL
from vnag.tools import terminal_tools
from vnag.tools.subagent_tools import DELEGATE_TOOL_NAME, SubagentContext, use_subagent_context

type StreamSource = Iterable[Delta] | Callable[[Request], Iterable[Delta]]


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        streams: list[StreamSource] | None = None,
        *,
        gateway_name: str = "",
        models: list[ModelInfo] | None = None,
        static_models: dict[str, ModelInfo] | None = None,
        on_invoke: Callable[[Request], Response] | None = None,
    ) -> None:
        self.gateway_name: str = gateway_name or self.default_name
        self._streams: list[StreamSource] = list(streams or [])
        self._models: list[ModelInfo] = list(models or [])
        self._static_models: dict[str, ModelInfo] = dict(static_models or {})
        self._on_invoke = on_invoke
        self.requests: list[Request] = []
        self.list_models_calls: int = 0
        self._lock: threading.Lock = threading.Lock()

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        with self._lock:
            self.requests.append(request.model_copy(deep=True))
        if self._on_invoke is not None:
            return self._on_invoke(request)
        return Response(id="inv-1", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        with self._lock:
            self.requests.append(request.model_copy(deep=True))
            if not self._streams:
                raise AssertionError("测试剧本已耗尽")
            source: StreamSource = self._streams.pop(0)
        if callable(source):
            yield from source(request)
        else:
            yield from source

    def list_models(self) -> list[ModelInfo]:
        self.list_models_calls += 1
        return list(self._models)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        if model_id in self._static_models:
            return self._static_models[model_id].model_copy(deep=True)
        return super().get_model_info(model_id)

    def write_log(self, text: str) -> None:
        return


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc: int = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def _make_png(width: int = 8, height: int = 6, color: bytes = b"\x10\x20\x30") -> bytes:
    ihdr: bytes = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows: bytes = b"".join(b"\x00" + (color * width) for _ in range(height))
    idat: bytes = zlib.compress(raw_rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _stop_deltas(text: str, *, rid: str = "r-stop") -> list[Delta]:
    return [Delta(id=rid, content=text, finish_reason=FinishReason.STOP)]


def test_profile_tool_whitelist_enforced_in_stream_and_direct_execute(
    tmp_path: Path,
) -> None:
    executed: list[str] = []
    approved: list[str] = []

    @tool(name="allowed_a", concurrency_safe=True)
    def allowed_a() -> str:
        executed.append("allowed_a")
        return "ok-a"

    @tool(name="allowed_b", concurrency_safe=True)
    def allowed_b() -> str:
        executed.append("allowed_b")
        return "ok-b"

    @tool(name="blocked_secret", concurrency_safe=True)
    def blocked_secret() -> str:
        executed.append("blocked_secret")
        return "SHOULD_NOT_RUN"

    def _approve(tc: ToolCall) -> bool:
        approved.append(tc.name)
        return True

    # 准备演示技能用于核验 use_skills=True 时 get_skill 进入白名单
    home_dir: Path = tmp_path / "home"
    skill_dir: Path = home_dir / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: 演示技能\n---\n技能正文\n",
        encoding="utf-8",
    )

    # 1. 空工具 Profile (tools=[], use_skills=False) 严拒一切工具调用，绝不进审批或执行
    empty_profile = Profile(name="纯对话", prompt="仅纯文本回答。", tools=[])
    gw_default = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="d1",
                    tool_calls=[
                        ToolCall(id="c1", name="allowed_a", arguments={}),
                        build_tool_call("c2", "blocked_secret", "{broken"),
                        ToolCall(id="c3", name="get_skill", arguments={"skill_name": "demo-skill"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("纯文本完成"),
        ]
    )
    engine_default = AgentEngine(gw_default, home_dir=home_dir)
    engine_default.init()
    for t in (allowed_a, allowed_b, blocked_secret):
        engine_default.register_tool(t)

    agent_default = engine_default.create_agent(empty_profile, save=False, approve=_approve)
    agent_default.set_model("mock")
    try:
        assert agent_default.invoke("尝试调用工具").content == "纯文本完成"
        direct_denied: ToolResult = agent_default._execute_tool(
            ToolCall(id="c-direct", name="allowed_a", arguments={})
        )
    finally:
        agent_default.close()

    assert executed == []
    assert approved == []
    default_results: list[ToolResult] = gw_default.requests[1].messages[-1].tool_results
    assert len(default_results) == 3
    for res in (*default_results, direct_denied):
        assert res.is_error is True
        assert "未启用任何工具" in res.content

    # 2. 部分授权 Profile（含 use_skills=True）：仅放行授权工具与 get_skill，拒绝越权/未知并附清单
    gw_partial = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="p1",
                    tool_calls=[
                        ToolCall(id="p-ok1", name="allowed_a", arguments={}),
                        ToolCall(id="p-deny1", name="blocked_secret", arguments={}),
                        ToolCall(id="p-deny2", name="ghost_tool\x07", arguments={}),
                        ToolCall(id="p-skill", name="get_skill", arguments={"skill_name": "demo-skill"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("部分授权完成"),
        ]
    )
    engine_partial = AgentEngine(gw_partial, home_dir=home_dir)
    engine_partial.init()
    for t in (allowed_a, allowed_b, blocked_secret):
        engine_partial.register_tool(t)

    partial_profile = Profile(
        name="部分授权",
        prompt="系统",
        tools=["allowed_a", "allowed_b"],
        use_skills=True,
    )
    agent_partial = engine_partial.create_agent(partial_profile, save=False, approve=_approve)
    agent_partial.set_model("mock")
    try:
        assert agent_partial.invoke("混合调用").content == "部分授权完成"
        direct_unauth: ToolResult = agent_partial._execute_tool(
            ToolCall(id="p-direct", name="blocked_secret", arguments={})
        )
    finally:
        agent_partial.close()

    assert executed == ["allowed_a"]
    assert approved == ["allowed_a", "get_skill"]
    partial_results: list[ToolResult] = gw_partial.requests[1].messages[-1].tool_results
    assert [r.is_error for r in partial_results] == [False, True, True, False]
    assert "技能正文" in partial_results[3].content
    for denied in (partial_results[1], partial_results[2], direct_unauth):
        assert denied.is_error is True
        assert "allowed_a" in denied.content
        assert "allowed_b" in denied.content
        assert "get_skill" in denied.content
        assert "blocked_secret" not in denied.content.split("当前可用工具", 1)[-1]
    assert "\x07" not in partial_results[2].content

    # 3. 超过 MAX_ALLOWED_TOOLS_HINT (20) 个工具时截断提示并标注总数与省略数
    many_names: list[str] = [f"custom_tool_{idx:02d}" for idx in range(MAX_ALLOWED_TOOLS_HINT + 5)]
    gw_many = _ScriptedGateway(streams=[])
    engine_many = AgentEngine(gw_many, home_dir=tmp_path / "home_many")
    engine_many.init()
    for name in many_names:
        engine_many.register_tool(LocalTool(lambda: "ok", name=name))

    agent_many = engine_many.create_agent(
        Profile(name="多工具截断", prompt="系统", tools=many_names),
        save=False,
    )
    try:
        capped_res: ToolResult = agent_many._execute_tool(
            ToolCall(id="m1", name="nonexistent_xyz", arguments={})
        )
    finally:
        agent_many.close()

    assert capped_res.is_error is True
    assert f"共 {len(many_names)} 个" in capped_res.content
    assert f"展示前 {MAX_ALLOWED_TOOLS_HINT} 个" in capped_res.content
    assert "另有 5 个已省略" in capped_res.content
    assert many_names[0] in capped_res.content
    assert many_names[MAX_ALLOWED_TOOLS_HINT - 1] in capped_res.content
    assert many_names[MAX_ALLOWED_TOOLS_HINT] not in capped_res.content


def test_anthropic_gateway_missing_or_nonpositive_max_tokens_fails_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    sdk_calls: list[dict[str, Any]] = []

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **params: Any) -> Any:
            sdk_calls.append(params)
            if params.get("stream"):
                return [
                    SimpleNamespace(
                        type="message_start",
                        message=SimpleNamespace(id="m-1", usage=SimpleNamespace(input_tokens=10)),
                    ),
                    SimpleNamespace(
                        type="content_block_delta",
                        index=0,
                        delta=SimpleNamespace(type="text_delta", text="默认预算成功"),
                    ),
                    SimpleNamespace(
                        type="message_delta",
                        delta=SimpleNamespace(stop_reason="end_turn"),
                        usage=SimpleNamespace(output_tokens=5),
                    ),
                ]
            return SimpleNamespace(
                id="m-inv",
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                content=[SimpleNamespace(type="text", text="ok")],
            )

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropic)

    gw = mod.AnthropicGateway()
    assert gw.init({"api_key": "sk-ant-test"}) is True

    bad_requests: list[Request] = [
        Request(model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="hi")], max_tokens=None),
        Request.model_construct(
            model="claude-sonnet-4-6",
            messages=[Message(role=Role.USER, content="hi")],
            max_tokens=0,
        ),
        Request.model_construct(
            model="claude-sonnet-4-6",
            messages=[Message(role=Role.USER, content="hi")],
            max_tokens=-128,
        ),
    ]
    for bad_req in bad_requests:
        with pytest.raises(ValueError, match="max_tokens"):
            gw.invoke(bad_req)
        with pytest.raises(ValueError, match="max_tokens"):
            gw.stream(bad_req)
        with pytest.raises(ValueError, match="max_tokens"):
            gw._build_create_params(bad_req, stream=True)
    assert sdk_calls == []

    # TaskAgent 使用无 max_tokens 覆盖的 Profile 通过统一预算解析自动向 AnthropicGateway 传合法 max_tokens
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="纯对话", prompt="纯对话", tools=[]), save=False)
    try:
        agent.set_model("claude-sonnet-4-6")
        assert agent.invoke("你好").content == "默认预算成功"
        assert sdk_calls[-1]["max_tokens"] == 128_000

        assert agent.generate_title() == "默认预算成功"
        assert sdk_calls[-1]["max_tokens"] == 128_000

        agent.set_model("custom-unlisted-claude")
        assert agent.invoke("未知模型").content == "默认预算成功"
        assert sdk_calls[-1]["max_tokens"] == 65_536
    finally:
        agent.close()


@pytest.mark.parametrize(
    ("window", "output_limit", "expected"),
    [
        (32_768, 0, 16_384),
        (65_536, 0, 32_768),
        (65_537, 65_536, 32_769),
        (65_536, 8_192, 8_192),
        (128_000, 0, 65_536),
        (128_000, 128_000, 65_536),
        (200_000, 100_000, 100_000),
        (200_000, 200_000, 100_000),
        (400_000, 128_000, 128_000),
        (400_000, 400_000, 200_000),
        (1_000_000, 128_000, 128_000),
        (1_000_000, 384_000, 384_000),
        (1_000_000, 1_000_000, 384_000),
        (2_000_000, 512_000, 384_000),
    ],
)
def test_auto_output_preserves_input_and_compaction_budget(
    tmp_path: Path, window: int, output_limit: int, expected: int,
) -> None:
    profile = Profile(name="自动预算", prompt="系统", tools=[], compaction_ratio=0.8)
    info = ModelInfo(id="test", context_window=window, max_output_tokens=output_limit)
    engine = AgentEngine(_ScriptedGateway(streams=[]), home_dir=tmp_path / "home")
    assert resolve_max_tokens(profile, info) == expected
    budget = resolve_compaction_budget(engine, profile, "", info.id, model_info=info)
    assert budget is not None and budget.reserved_output == expected
    assert 0 < budget.threshold <= window - expected
    assert resolve_summary_budget(engine, profile, "", info.id, model_info=info) == window - expected


def test_resolve_max_tokens_unified_across_request_and_compaction_budget(
    tmp_path: Path,
) -> None:
    profile_none = Profile(name="无显式上限", prompt="系统", tools=[], compaction_ratio=0.8)
    profile_explicit = Profile(
        name="显式上限", prompt="系统", tools=[], max_tokens=72_000, compaction_ratio=0.8
    )
    profile_nonpositive = Profile(name="非法零上限", prompt="系统", tools=[], max_tokens=0)

    small_info = ModelInfo(id="small-m", context_window=128_000, max_output_tokens=8_192)
    medium_info = ModelInfo(id="medium-m", context_window=1_000_000, max_output_tokens=128_000)
    large_info = ModelInfo(id="large-m", context_window=1_000_000, max_output_tokens=384_000)
    huge_info = ModelInfo(id="huge-m", context_window=1_000_000, max_output_tokens=500_000)
    zero_out_info = ModelInfo(id="zero-out", context_window=128_000, max_output_tokens=0)
    out_only_info = ModelInfo(id="out-only", context_window=0, max_output_tokens=6_000)
    out_only_huge = ModelInfo(id="out-only-huge", context_window=0, max_output_tokens=512_000)

    assert resolve_max_tokens(profile_explicit, small_info) == 72_000
    assert resolve_max_tokens(profile_explicit, None) == 72_000
    assert resolve_max_tokens(profile_none, small_info) == 8_192
    assert resolve_max_tokens(profile_none, medium_info) == 128_000
    assert resolve_max_tokens(profile_none, large_info) == 384_000
    assert resolve_max_tokens(profile_none, huge_info) == 384_000
    assert resolve_max_tokens(profile_none, zero_out_info) == 65_536
    assert resolve_max_tokens(profile_none, out_only_info) == 6_000
    assert resolve_max_tokens(profile_none, out_only_huge) == 384_000
    assert resolve_max_tokens(profile_none, None) == 65_536
    assert resolve_max_tokens(profile_nonpositive, small_info) == 8_192
    assert resolve_max_tokens(profile_nonpositive, None) == 65_536
    assert resolve_max_tokens(profile_none, zero_out_info, thinking_budget=65_536) == 73_728
    assert resolve_max_tokens(profile_none, large_info, thinking_budget=65_536) == 384_000
    assert resolve_max_tokens(profile_none, huge_info, thinking_budget=384_000) == 392_192
    thinking_info = ModelInfo(id="fixed-thinking", context_window=65_536)
    assert 32_768 < resolve_max_tokens(profile_none, thinking_info, thinking_budget=32_768) < 65_536

    # 验证 TaskAgent 请求构造与 compaction 预算解析使用完全相同的输出预算规则
    gw = _ScriptedGateway(
        streams=[
            _stop_deltas("答复1"),
            _stop_deltas("答复2"),
            _stop_deltas("答复3"),
            _stop_deltas("答复4"),
        ],
        static_models={
            "deepseek-v4-pro": large_info,
            "claude-opus-4-7": medium_info,
            "deepseek-chat": small_info,
            "out-only-model": out_only_info,
        },
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()

    budget_large = resolve_compaction_budget(engine, profile_none, "", "deepseek-v4-pro")
    assert budget_large is not None
    assert budget_large.reserved_output == 384_000
    assert budget_large.threshold == 616_000
    assert resolve_summary_budget(engine, profile_none, "", "deepseek-v4-pro") == (
        1_000_000 - 384_000
    )

    budget_medium = resolve_compaction_budget(engine, profile_none, "", "claude-opus-4-7")
    assert budget_medium is not None
    assert budget_medium.reserved_output == 128_000
    assert budget_medium.threshold == 800_000
    assert resolve_summary_budget(engine, profile_none, "", "claude-opus-4-7") == (
        1_000_000 - 128_000
    )

    budget_explicit = resolve_compaction_budget(engine, profile_explicit, "", "deepseek-v4-pro")
    assert budget_explicit is not None
    assert budget_explicit.reserved_output == 72_000
    assert resolve_summary_budget(engine, profile_explicit, "", "deepseek-v4-pro") == (
        1_000_000 - 72_000
    )

    assert resolve_compaction_budget(engine, profile_none, "", "out-only-model") is None

    agent = engine.create_agent(profile_none, save=False)
    try:
        agent.set_model("deepseek-v4-pro")
        agent.invoke("q1")
        agent.set_model("deepseek-chat")
        agent.invoke("q2")
        agent.set_model("out-only-model")
        agent.invoke("q3")
        agent.set_model("totally-unknown-model")
        agent.invoke("q4")
    finally:
        agent.close()

    assert [req.max_tokens for req in gw.requests] == [
        384_000,
        8_192,
        6_000,
        65_536,
    ]


def test_length_truncated_tool_parse_error_hint_and_shell_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []
    approved: list[str] = []

    def _write_stub(path: str, content: str) -> str:
        executed.append(f"write:{path}")
        return f"wrote:{path}:{len(content)}"

    @tool(name="read_stub", concurrency_safe=True)
    def read_stub(path: str) -> str:
        executed.append(f"read:{path}")
        return f"read:{path}"

    def _fail_stub() -> str:
        executed.append("fail")
        raise ToolError("普通业务失败")

    write_stub = LocalTool(_write_stub, name="write_stub")
    fail_stub = LocalTool(_fail_stub, name="fail_stub")

    # 1. LENGTH 截断轮整批 fail-closed：合法写调用、合法只读调用、普通工具与坏 JSON 均零审批零执行，
    #    按原序闭合为带 TOOL_ARG_LENGTH_HINT 的 is_error=True；非 LENGTH 轮坏 JSON 不误加截断提示
    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="len-step",
                    tool_calls=[
                        ToolCall(id="tc-valid-write", name=write_stub.name, arguments={"path": "a.py", "content": "ok"}),
                        ToolCall(id="tc-valid-read", name=read_stub.name, arguments={"path": "b.py"}),
                        build_tool_call("tc-trunc", write_stub.name, '{"path": "big.py", "content": "unterminated'),
                        ToolCall(id="tc-biz", name=fail_stub.name, arguments={}),
                    ],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            [
                Delta(
                    id="normal-step",
                    tool_calls=[
                        build_tool_call("tc-bad-normal", write_stub.name, "{not valid json"),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("已按提示修复"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(write_stub)
    engine.register_tool(read_stub)
    engine.register_tool(fail_stub)

    agent = engine.create_agent(
        Profile(name="截断归因", prompt="系统", tools=[write_stub.name, read_stub.name, fail_stub.name]),
        save=False,
        approve=lambda tc: (approved.append(tc.id), True)[1],
    )
    agent.set_model("mock")
    traced_results: list[ToolResult] = []
    orig_on_tool_end = agent.tracer.on_tool_end

    def _spy_end(res: ToolResult) -> None:
        traced_results.append(res)
        orig_on_tool_end(res)

    monkeypatch.setattr(agent.tracer, "on_tool_end", _spy_end)
    try:
        assert agent.invoke("写入大文件").content == "已按提示修复"
    finally:
        agent.close()

    assert executed == []
    assert approved == []

    step1_results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [r.id for r in step1_results] == ["tc-valid-write", "tc-valid-read", "tc-trunc", "tc-biz"]
    assert all(r.is_error is True and TOOL_ARG_LENGTH_HINT in r.content for r in step1_results)
    assert "未执行" in step1_results[0].content
    assert "未执行" in step1_results[1].content
    assert "JSON 解析失败" in step1_results[2].content
    assert "edit" in step1_results[2].content and "apply_patch" in step1_results[2].content
    assert [r.content for r in traced_results[:4]] == [r.content for r in step1_results]

    step2_results: list[ToolResult] = gw.requests[2].messages[-1].tool_results
    assert step2_results[0].is_error is True
    assert "JSON 解析失败" in step2_results[0].content
    assert TOOL_ARG_LENGTH_HINT not in step2_results[0].content

    # 2. 未接入作业注册表的 Shell 调用超时后终止命令，保留超时前输出。
    ws: Path = (tmp_path / "shell_ws").resolve()
    ws.mkdir()
    sleep_cmd: str = (
        f'& "{sys.executable}" -c "import time; print(\'BEFORE_TO\', flush=True); time.sleep(10)"'
        if sys.platform == "win32"
        else f'"{sys.executable}" -c "import time; print(\'BEFORE_TO\', flush=True); time.sleep(10)"'
    )
    ok_cmd: str = (
        f'& "{sys.executable}" -c "print(\'QUICK_OK\')"'
        if sys.platform == "win32"
        else f'"{sys.executable}" -c "print(\'QUICK_OK\')"'
    )
    with use_path_policy(PathPolicy(cwd=ws, sandbox_mode="danger-full-access")):
        timeout_out = terminal_tools.shell_tool.execute({"command": sleep_cmd, "timeoutMs": 1000})
        ok_out = terminal_tools.shell_tool.execute({"command": ok_cmd, "timeoutMs": 5000})

    assert isinstance(timeout_out, str) and isinstance(ok_out, str)
    assert "BEFORE_TO" in timeout_out
    assert "[timed out after 1000ms]" in timeout_out.splitlines()
    assert ok_out.splitlines() == ["QUICK_OK"]


def test_session_path_policy_binding_property_fallback_fork_and_engine_apis(
    tmp_path: Path,
) -> None:
    ws_default: Path = (tmp_path / "ws_default").resolve()
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    engine_home: Path = (ws_a / "runtime_home").resolve()
    for d in (ws_default, ws_a, ws_b, engine_home):
        d.mkdir(parents=True)

    (ws_default / "who.txt").write_text("from-default", encoding="utf-8")
    (ws_a / "who.txt").write_text("from-a", encoding="utf-8")
    (ws_b / "who.txt").write_text("from-b", encoding="utf-8")
    (engine_home / "secret.json").write_text('{"k": "secret"}', encoding="utf-8")

    policy_default = PathPolicy(cwd=ws_default, home_dir=engine_home)
    # 刻意不给 policy_a 传 home_dir，验证引擎仍强制保护位于 ws_a 内部的 engine_home
    policy_a = PathPolicy(cwd=ws_a)
    policy_b = PathPolicy(cwd=ws_b, home_dir=engine_home)

    seen_invoke_cwds: list[Path | None] = []
    seen_stream_cwds: list[tuple[str, Path | None]] = []

    def _on_invoke(req: Request) -> Response:
        active = get_active_path_policy()
        seen_invoke_cwds.append(active.cwd if active is not None else None)
        return Response(id="inv", content=req.model, usage=Usage(), finish_reason=FinishReason.STOP)

    def _make_two_step_stream(tag: str) -> Callable[[Request], Generator[Delta]]:
        def _gen(req: Request) -> Generator[Delta]:
            try:
                p1 = get_active_path_policy()
                seen_stream_cwds.append((f"{tag}:1", p1.cwd if p1 is not None else None))
                yield Delta(id=tag, content=f"{tag}-1")
                p2 = get_active_path_policy()
                seen_stream_cwds.append((f"{tag}:2", p2.cwd if p2 is not None else None))
                yield Delta(id=tag, content=f"{tag}-2", finish_reason=FinishReason.STOP)
            finally:
                pf = get_active_path_policy()
                seen_stream_cwds.append((f"{tag}:close", pf.cwd if pf is not None else None))

        return _gen

    gw = _ScriptedGateway(
        streams=[_make_two_step_stream("A"), _make_two_step_stream("B")],
        on_invoke=_on_invoke,
    )
    engine = AgentEngine(gw, home_dir=engine_home, path_policy=policy_default)
    engine.init()
    profile = Profile(name="会话策略", prompt="系统", tools=["read"])

    # 1. 类型校验 Fail-Loud（非法类型绝不注册或写盘）
    bad_policy: Any = "not-a-policy"
    with pytest.raises(TypeError, match="PathPolicy"):
        engine.create_agent(profile, save=False, path_policy=bad_policy)
    with pytest.raises(TypeError, match="PathPolicy"):
        TaskAgent(engine, profile, Session(id="bad", profile=profile.name, name="x"), path_policy=bad_policy)
    with pytest.raises(TypeError, match="PathPolicy"):
        engine.execute_tool(ToolCall(id="x", name="read", arguments={"file_path": "who.txt"}), path_policy=bad_policy)
    with pytest.raises(TypeError, match="PathPolicy"):
        engine.invoke(Request(model="m", messages=[]), path_policy=bad_policy)
    with pytest.raises(TypeError, match="PathPolicy"):
        engine.stream(Request(model="m", messages=[]), path_policy=bad_policy)
    assert engine.get_all_agents() == []

    # 2. 只读 path_policy 属性、回退 engine.path_policy、fork 继承与覆盖
    agent_default = engine.create_agent(profile, save=False)
    agent_a = engine.create_agent(profile, save=False, path_policy=policy_a)
    assert agent_default.path_policy is policy_default
    assert agent_a.path_policy is policy_a
    with pytest.raises(AttributeError):
        agent_a.path_policy = policy_b  # type: ignore[misc]  # 验证只读属性不可赋值

    with pytest.raises(TypeError, match="PathPolicy"):
        agent_a.fork(save=False, path_policy=bad_policy)

    fork_inherit = agent_a.fork(save=False)
    fork_override = engine.fork_agent(agent_a.id, save=False, path_policy=policy_b)
    assert fork_inherit.path_policy is policy_a
    assert fork_override.path_policy is policy_b
    assert agent_a.path_policy is policy_a

    # 3. execute_tool / invoke / stream(交错 + 非逆序关闭) 严格隔离且保护 engine_home
    res_a = engine.execute_tool(
        ToolCall(id="r1", name="read", arguments={"file_path": "who.txt"}),
        path_policy=policy_a,
    )
    res_b = engine.execute_tool(
        ToolCall(id="r2", name="read", arguments={"file_path": "who.txt"}),
        path_policy=policy_b,
    )
    res_def = engine.execute_tool(ToolCall(id="r3", name="read", arguments={"file_path": "who.txt"}))
    res_home_deny = engine.execute_tool(
        ToolCall(id="r4", name="read", arguments={"file_path": str(engine_home / "secret.json")}),
        path_policy=policy_a,
    )
    assert "from-a" in res_a.content
    assert "from-b" in res_b.content
    assert "from-default" in res_def.content
    assert res_home_deny.is_error is True and "运行目录" in res_home_deny.content

    assert get_active_path_policy() is None
    engine.invoke(Request(model="m-a", messages=[]), path_policy=policy_a)
    engine.invoke(Request(model="m-b", messages=[]), path_policy=policy_b)
    engine.invoke(Request(model="m-def", messages=[]))
    assert seen_invoke_cwds == [ws_a, ws_b, ws_default]
    assert get_active_path_policy() is None

    # 同线程交错推进两路 stream 且非逆序关闭（先关 A 再关 B），跨 yield 无泄漏
    gen_a = engine.stream(Request(model="m-a", messages=[]), path_policy=policy_a)
    gen_b = engine.stream(Request(model="m-b", messages=[]), path_policy=policy_b)
    assert next(gen_a).content == "A-1"
    assert get_active_path_policy() is None
    assert next(gen_b).content == "B-1"
    assert get_active_path_policy() is None
    gen_a.close()
    assert get_active_path_policy() is None
    assert next(gen_b).content == "B-2"
    gen_b.close()
    assert get_active_path_policy() is None

    assert seen_stream_cwds == [
        ("A:1", ws_a),
        ("B:1", ws_b),
        ("A:close", ws_a),
        ("B:2", ws_b),
        ("B:close", ws_b),
    ]

    for ag in (agent_default, agent_a, fork_inherit, fork_override):
        ag.close()


def test_multi_session_concurrent_and_interleaved_path_policy_isolation_with_subagent_and_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_default: Path = (tmp_path / "ws_default").resolve()
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    engine_home: Path = (tmp_path / "home").resolve()
    for d in (ws_default, ws_a, ws_b, engine_home):
        d.mkdir(parents=True)

    (ws_default / "marker.txt").write_text("DEFAULT_ONLY", encoding="utf-8")
    (ws_a / "marker.txt").write_text("ALPHA_ONLY", encoding="utf-8")
    (ws_b / "marker.txt").write_text("BETA_ONLY", encoding="utf-8")

    img_a_bytes: bytes = _make_png(10, 8, b"\xaa\x11\x22")
    img_b_bytes: bytes = _make_png(14, 12, b"\x33\x44\xbb")
    img_a_b64: str = base64.b64encode(img_a_bytes).decode("ascii")
    img_b_b64: str = base64.b64encode(img_b_bytes).decode("ascii")
    (ws_a / "chart.png").write_bytes(img_a_bytes)
    (ws_b / "chart.png").write_bytes(img_b_bytes)

    sandbox_mode: FileSandboxMode = "danger-full-access" if SHELL_TOOL == "pwsh" else "workspace-write"
    policy_default = PathPolicy(cwd=ws_default, home_dir=engine_home, sandbox_mode=sandbox_mode)
    policy_a = (
        PathPolicy(cwd=ws_a, home_dir=engine_home, sandbox_mode=sandbox_mode)
        .with_denied_root(ws_b).with_denied_root(ws_default)
    )
    policy_b = (
        PathPolicy(cwd=ws_b, home_dir=engine_home, sandbox_mode=sandbox_mode)
        .with_denied_root(ws_a).with_denied_root(ws_default)
    )

    # 1. 同一引擎上双会话真并发：文件读写/检索/Shell/read_image/delegate 互不越界、互不串台
    overlap_barrier = threading.Barrier(2, timeout=5.0)
    sub_barrier = threading.Barrier(2, timeout=5.0)
    py_pwd_cmd: str = (
        f'& "{sys.executable}" -c "import pathlib; print(pathlib.Path.cwd().resolve())"'
        if sys.platform == "win32"
        else f'"{sys.executable}" -c "import pathlib; print(pathlib.Path.cwd().resolve())"'
    )

    def _make_worker_gateway(
        name: str,
        own_ws: Path,
        other_ws: Path,
    ) -> _ScriptedGateway:
        def _step1(req: Request) -> Generator[Delta]:
            overlap_barrier.wait()
            yield Delta(
                id=f"{name}-1",
                tool_calls=[
                    ToolCall(id=f"{name}-r-own", name="read", arguments={"file_path": "marker.txt"}),
                    ToolCall(id=f"{name}-r-other", name="read", arguments={"file_path": str(other_ws / "marker.txt")}),
                    ToolCall(id=f"{name}-grep", name="grep", arguments={"pattern": "ONLY", "path": "."}),
                    ToolCall(id=f"{name}-img", name="read_image", arguments={"file_path": "chart.png"}),
                    ToolCall(id=f"{name}-write", name="write", arguments={"file_path": "out.txt", "content": f"written-by-{name}"}),
                    ToolCall(id=f"{name}-shell", name=SHELL_TOOL, arguments={"command": py_pwd_cmd}),
                    ToolCall(
                        id=f"{name}-sub",
                        name=DELEGATE_TOOL_NAME,
                        arguments={"task": f"子代理检查 {name}", "gateway": f"sub-{name}", "model": "sub-m"},
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )

        return _ScriptedGateway(streams=[_step1, _stop_deltas(f"{name}-done")], gateway_name=name)

    def _make_sub_gateway(name: str, other_ws: Path) -> _ScriptedGateway:
        def _sub_step1(req: Request) -> Generator[Delta]:
            sub_barrier.wait()
            yield Delta(
                id=f"sub-{name}-1",
                tool_calls=[
                    ToolCall(id=f"s-{name}-ok", name="read", arguments={"file_path": "marker.txt"}),
                    ToolCall(id=f"s-{name}-deny", name="read", arguments={"file_path": str(other_ws / "marker.txt")}),
                    ToolCall(id=f"s-{name}-def", name="read", arguments={"file_path": str(ws_default / "marker.txt")}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )

        def _sub_step2(req: Request) -> Generator[Delta]:
            trs: list[ToolResult] = req.messages[-1].tool_results
            summary: str = f"ok={trs[0].content.strip()}|deny={trs[1].is_error}|def={trs[2].is_error}"
            yield from _stop_deltas(summary, rid=f"sub-{name}-2")

        return _ScriptedGateway(streams=[_sub_step1, _sub_step2], gateway_name=f"sub-{name}")

    gw_default = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="def-1",
                    tool_calls=[ToolCall(id="d-r", name="read", arguments={"file_path": "marker.txt"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("default-done"),
        ],
        gateway_name="default",
    )
    gw_a = _make_worker_gateway("A", ws_a, ws_b)
    gw_b = _make_worker_gateway("B", ws_b, ws_a)
    gw_sub_a = _make_sub_gateway("A", ws_b)
    gw_sub_b = _make_sub_gateway("B", ws_a)

    engine = AgentEngine(gw_default, gateway_name="default", home_dir=engine_home, path_policy=policy_default)
    for gw_name, gw_obj in (("A", gw_a), ("B", gw_b), ("sub-A", gw_sub_a), ("sub-B", gw_sub_b)):
        engine.add_gateway(gw_name, gw_obj)
    engine.init()

    work_profile = Profile(
        name="多工作区并发",
        prompt="系统",
        tools=["read", "write", "grep", "read_image", SHELL_TOOL, DELEGATE_TOOL_NAME],
    )
    agent_a = engine.create_agent(work_profile, save=False, gateway_name="A", path_policy=policy_a)
    agent_b = engine.create_agent(work_profile, save=False, gateway_name="B", path_policy=policy_b)
    agent_def = engine.create_agent(work_profile, save=False)
    for ag in (agent_a, agent_b, agent_def):
        ag.set_model("mock-m")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(agent_a.invoke, "执行 A")
            fut_b = pool.submit(agent_b.invoke, "执行 B")
            assert fut_a.result().content == "A-done"
            assert fut_b.result().content == "B-done"
        assert agent_def.invoke("执行默认").content == "default-done"
    finally:
        for ag in (agent_a, agent_b, agent_def):
            ag.close()

    # 校验双会话工具结果与落盘文件严格隔离
    res_a: list[ToolResult] = gw_a.requests[1].messages[-1].tool_results
    res_b: list[ToolResult] = gw_b.requests[1].messages[-1].tool_results
    assert "ALPHA_ONLY" in res_a[0].content and res_a[1].is_error is True
    assert "ALPHA_ONLY" in res_a[2].content and "BETA_ONLY" not in res_a[2].content
    assert res_a[3].attachments[0].path == str(ws_a / "chart.png")
    assert str(ws_a) in res_a[5].content
    assert "ALPHA_ONLY" in res_a[6].content and "deny=True" in res_a[6].content and "def=True" in res_a[6].content

    assert "BETA_ONLY" in res_b[0].content and res_b[1].is_error is True
    assert "BETA_ONLY" in res_b[2].content and "ALPHA_ONLY" not in res_b[2].content
    assert res_b[3].attachments[0].path == str(ws_b / "chart.png")
    assert str(ws_b) in res_b[5].content
    assert "BETA_ONLY" in res_b[6].content and "deny=True" in res_b[6].content and "def=True" in res_b[6].content

    assert (ws_a / "out.txt").read_text(encoding="utf-8") == "written-by-A"
    assert (ws_b / "out.txt").read_text(encoding="utf-8") == "written-by-B"
    assert not (ws_default / "out.txt").exists()
    assert "DEFAULT_ONLY" in gw_default.requests[1].messages[-1].tool_results[0].content
    assert engine.path_policy is policy_default

    # 2. 交错流式 + 真实 OpenaiGateway 出站重放 read_image 附件：按各自会话 PathPolicy 鉴权，零跨会话泄露
    captured_oai_payloads: list[dict[str, Any]] = []

    class _FakeOaiStream:
        def __init__(self, events: list[Any]) -> None:
            self._events = events

        def __enter__(self) -> "_FakeOaiStream":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self) -> Any:
            return iter(self._events)

    oai_scripts: list[list[Any]] = [
        [
            SimpleNamespace(type="response.created", response=SimpleNamespace(id="oa-1")),
            SimpleNamespace(type="response.output_text.delta", delta="A-part1"),
            SimpleNamespace(type="response.output_text.delta", delta="A-part2"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[], usage=None)),
        ],
        [
            SimpleNamespace(type="response.created", response=SimpleNamespace(id="ob-1")),
            SimpleNamespace(type="response.output_text.delta", delta="B-part1"),
            SimpleNamespace(type="response.output_text.delta", delta="B-part2"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[], usage=None)),
        ],
    ]

    oai_gw = OpenaiGateway()
    monkeypatch.setattr(
        oai_gw,
        "client",
        SimpleNamespace(
            responses=SimpleNamespace(
                create=lambda **kw: (captured_oai_payloads.append(kw), _FakeOaiStream(oai_scripts.pop(0)))[1]
            )
        ),
    )

    img_engine = AgentEngine(oai_gw, home_dir=tmp_path / "img_home", path_policy=policy_default)
    img_engine.init()
    img_profile = Profile(name="多模态会话隔离", prompt="系统", tools=["read_image"])
    img_agent_a = img_engine.create_agent(img_profile, save=False, path_policy=policy_a)
    img_agent_b = img_engine.create_agent(img_profile, save=False, path_policy=policy_b)
    img_agent_a.set_model("gpt-4o")
    img_agent_b.set_model("gpt-4o")

    # 预先通过各自会话执行 read_image（使快照进入进程缓存），再向会话 A 历史注入指向 ws_b 的跨区附件验证出站拦截
    res_img_a = img_agent_a._execute_tool(ToolCall(id="ia", name="read_image", arguments={"file_path": "chart.png"}))
    res_img_b = img_agent_b._execute_tool(ToolCall(id="ib", name="read_image", arguments={"file_path": "chart.png"}))
    cross_att: Attachment = res_img_b.attachments[0].model_copy(deep=True)

    img_agent_a.session.messages.extend([
        Message(role=Role.USER, content="看图A"),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ToolCall(id="ia", name="read_image", arguments={"file_path": "chart.png"}),
                ToolCall(id="ia-cross", name="read_image", arguments={"file_path": str(ws_b / "chart.png")}),
            ],
        ),
        Message(
            role=Role.USER,
            tool_results=[
                res_img_a,
                ToolResult(id="ia-cross", name="read_image", content="跨区图", attachments=[cross_att]),
            ],
        ),
    ])
    img_agent_b.session.messages.extend([
        Message(role=Role.USER, content="看图B"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="ib", name="read_image", arguments={"file_path": "chart.png"})]),
        Message(role=Role.USER, tool_results=[res_img_b]),
    ])

    try:
        stream_a = img_agent_a.stream("总结A")
        stream_b = img_agent_b.stream("总结B")
        assert next(stream_a).content == "A-part1"
        assert next(stream_b).content == "B-part1"
        assert next(stream_a).content == "A-part2"
        assert next(stream_b).content == "B-part2"
        list(stream_a)
        list(stream_b)
    finally:
        img_agent_a.close()
        img_agent_b.close()

    wire_a = json.dumps(captured_oai_payloads[0])
    wire_b = json.dumps(captured_oai_payloads[1])
    assert img_a_b64 in wire_a
    assert img_b_b64 not in wire_a
    assert _image.UNAVAILABLE_IMAGE_MARKER in wire_a
    assert img_b_b64 in wire_b
    assert img_a_b64 not in wire_b
    assert get_active_path_policy() is None


def test_agent_tool_inherits_session_path_policy(tmp_path: Path) -> None:
    ws_default: Path = (tmp_path / "ws_default").resolve()
    ws_session: Path = (tmp_path / "ws_session").resolve()
    ws_default.mkdir()
    ws_session.mkdir()
    (ws_default / "note.txt").write_text("DEFAULT_NOTE", encoding="utf-8")
    (ws_session / "note.txt").write_text("SESSION_NOTE", encoding="utf-8")

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="p1",
                    tool_calls=[ToolCall(id="call-sub", name="delegate", arguments={"task": "读 note.txt", "agent": "agent_reader"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s1",
                    tool_calls=[ToolCall(id="sub-r", name="read", arguments={"file_path": "note.txt"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            lambda req: _stop_deltas(req.messages[-1].tool_results[0].content, rid="s2"),
            _stop_deltas("主会话完成", rid="p2"),
        ]
    )
    engine = AgentEngine(
        gw,
        home_dir=tmp_path / "home",
        path_policy=PathPolicy(cwd=ws_default, home_dir=tmp_path / "home"),
    )
    engine.init()

    sub_profile = Profile(name="子读者", prompt="系统", tools=["read"])
    sub_tool = AgentTool(engine, sub_profile, model="mock-sub", name="reader")
    engine.register_tool(sub_tool)

    parent = engine.create_agent(
        Profile(name="父会话", prompt="系统", tools=[sub_tool.name]),
        save=False,
        path_policy=PathPolicy(cwd=ws_session, home_dir=tmp_path / "home"),
    )
    parent.set_model("mock-root")
    try:
        assert parent.invoke("委托读取").content == "主会话完成"
    finally:
        parent.close()

    parent_tool_res: ToolResult = gw.requests[-1].messages[-1].tool_results[0]
    assert parent_tool_res.is_error is False
    assert "SESSION_NOTE" in parent_tool_res.content
    assert "DEFAULT_NOTE" not in parent_tool_res.content


def test_custom_spill_dir_isolation_across_parent_fork_subagent_and_agent_tool(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    engine_home: Path = (tmp_path / "home").resolve()
    parent_spill: Path = (tmp_path / "parent_custom_spill").resolve()
    engine_spill: Path = (tmp_path / "engine_custom_spill").resolve()
    for folder in (ws, engine_home, parent_spill, engine_spill):
        folder.mkdir(parents=True)

    parent_secret: Path = parent_spill / "secret.txt"
    parent_secret.write_text("PARENT_SPILL_SECRET", encoding="utf-8")
    engine_shared: Path = engine_spill / "shared.txt"
    engine_shared.write_text("ENGINE_SPILL_SHARED", encoding="utf-8")

    huge_payload: str = "S" * 60_000

    @tool(name="emit_huge", concurrency_safe=True, read_only=True)
    def emit_huge() -> str:
        return huge_payload

    gw = _ScriptedGateway(
        streams=[
            # 1. parent 触发大输出 -> 落盘 parent_spill
            [
                Delta(
                    id="p-spill",
                    tool_calls=[ToolCall(id="c-ps", name="emit_huge", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("parent-ok"),
            # 2. fork 触发大输出并尝试偷读 parent_spill -> 各自落盘 fork 私有目录，偷读被拒
            [
                Delta(
                    id="f-1",
                    tool_calls=[
                        ToolCall(id="c-fs", name="emit_huge", arguments={}),
                        ToolCall(id="c-fr", name="read", arguments={"file_path": str(parent_secret)}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("fork-ok"),
            # 3. 咨询会话溢写大输出后尝试读取父会话溢写。
            [
                Delta(
                    id="p-sub",
                    tool_calls=[
                        ToolCall(
                            id="c-sub",
                            name=DELEGATE_TOOL_NAME,
                            arguments={"task": "检查溢写隔离"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="sub-1",
                    tool_calls=[
                        ToolCall(id="c-ss", name="emit_huge", arguments={}),
                        ToolCall(id="c-sr", name="read", arguments={"file_path": str(parent_secret)}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            lambda req: _stop_deltas(
                f"spill={req.messages[-1].tool_results[0].content.splitlines()[-1]}|deny={req.messages[-1].tool_results[1].is_error}",
                rid="sub-2",
            ),
            _stop_deltas("parent-sub-ok"),
            # 4. parent 调用 AgentTool -> AgentTool 子会话触发大输出并偷读 parent_spill
            [
                Delta(
                    id="p-at",
                    tool_calls=[
                        ToolCall(id="c-at", name="delegate", arguments={"task": "子代理溢写", "agent": "agent_spiller"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="at-1",
                    tool_calls=[
                        ToolCall(id="c-as", name="emit_huge", arguments={}),
                        ToolCall(id="c-ar", name="read", arguments={"file_path": str(parent_secret)}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            lambda req: _stop_deltas(
                f"spill={req.messages[-1].tool_results[0].content.splitlines()[-1]}|deny={req.messages[-1].tool_results[1].is_error}",
                rid="at-2",
            ),
            _stop_deltas("parent-at-ok"),
        ]
    )
    engine = AgentEngine(gw, home_dir=engine_home)
    engine.init()
    engine.register_tool(emit_huge)

    sub_profile = Profile(name="溢写子助手", prompt="系统", tools=["emit_huge", "read"])
    agent_tool = AgentTool(engine, sub_profile, model="mock", name="spiller")
    engine.register_tool(agent_tool)

    parent_profile = Profile(
        name="溢写父助手",
        prompt="系统",
        tools=["emit_huge", "read", DELEGATE_TOOL_NAME, agent_tool.name],
    )
    parent = engine.create_agent(
        parent_profile,
        save=False,
        path_policy=PathPolicy(cwd=ws, home_dir=engine_home, spill_dir=parent_spill),
    )
    parent.set_model("mock")
    forked: TaskAgent | None = None
    try:
        assert parent.invoke("父会话溢写").content == "parent-ok"
        assert str(parent_spill) in gw.requests[1].messages[-1].tool_results[0].content

        forked = parent.fork(save=False)
        assert forked.path_policy is not None and forked.path_policy.spill_dir is None
        assert forked.invoke("分叉溢写").content == "fork-ok"
        fork_trs: list[ToolResult] = gw.requests[3].messages[-1].tool_results
        assert str(parent_spill) not in fork_trs[0].content
        assert forked.id in fork_trs[0].content
        assert fork_trs[1].is_error is True

        assert parent.invoke("子代理溢写").content == "parent-sub-ok"
        sub_out: str = gw.requests[7].messages[-1].tool_results[0].content
        assert "Full output stored at:" in sub_out
        assert str(parent_spill) not in sub_out
        assert "deny=True" in sub_out

        assert parent.invoke("AgentTool溢写").content == "parent-at-ok"
        at_out: str = gw.requests[11].messages[-1].tool_results[0].content
        assert "Full output stored at:" in at_out
        assert str(parent_spill) not in at_out
        assert "deny=True" in at_out
    finally:
        if forked is not None:
            forked.close()
        parent.close()

    # 引擎级 engine.path_policy 显式配置的 spill_dir 保持既有向后兼容
    gw_eng = _ScriptedGateway(streams=[])
    eng_compat = AgentEngine(
        gw_eng,
        home_dir=tmp_path / "compat_home",
        path_policy=PathPolicy(cwd=ws, home_dir=tmp_path / "compat_home", spill_dir=engine_spill),
    )
    eng_compat.init()
    compat_parent = eng_compat.create_agent(Profile(name="兼容", prompt="系统", tools=["read"]), save=False)
    compat_fork = compat_parent.fork(save=False)
    try:
        res_p = compat_parent._execute_tool(ToolCall(id="e1", name="read", arguments={"file_path": str(engine_shared)}))
        res_f = compat_fork._execute_tool(ToolCall(id="e2", name="read", arguments={"file_path": str(engine_shared)}))
        assert res_p.is_error is False and "ENGINE_SPILL_SHARED" in res_p.content
        assert res_f.is_error is False and "ENGINE_SPILL_SHARED" in res_f.content
    finally:
        compat_fork.close()
        compat_parent.close()


def test_get_agent_persisted_cold_reload_path_policy_and_conflict_rejection(
    tmp_path: Path,
) -> None:
    ws_def: Path = (tmp_path / "ws_def").resolve()
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    for folder in (ws_def, ws_a, ws_b, home_dir):
        folder.mkdir(parents=True)

    (ws_def / "flag.txt").write_text("DEF", encoding="utf-8")
    (ws_a / "flag.txt").write_text("WS_A", encoding="utf-8")
    (ws_b / "flag.txt").write_text("WS_B", encoding="utf-8")

    policy_def = PathPolicy(cwd=ws_def, home_dir=home_dir)
    policy_a = PathPolicy(cwd=ws_a, home_dir=home_dir)
    policy_a_equiv = PathPolicy(cwd=ws_a, home_dir=home_dir)
    policy_b = PathPolicy(cwd=ws_b, home_dir=home_dir)
    profile = Profile(name="持久化", prompt="系统", tools=["read"])

    eng1 = AgentEngine(_ScriptedGateway(streams=[_stop_deltas("ok")]), home_dir=home_dir, path_policy=policy_def)
    eng1.init()
    eng1.add_profile(profile)
    ag1 = eng1.create_agent(profile, save=True, path_policy=policy_a)
    ag1.set_model("m")
    sid: str = ag1.id
    ag1.invoke("保存")
    eng1.close()

    # 新引擎冷加载：未传 path_policy 时回退引擎默认策略；传入 path_policy 时绑定目标工作区
    eng2 = AgentEngine(_ScriptedGateway(streams=[]), home_dir=home_dir, path_policy=policy_def)
    eng2.init()
    try:
        bad: Any = "bad-policy"
        with pytest.raises(TypeError, match="PathPolicy"):
            eng2.get_agent(sid, path_policy=bad)

        reloaded = eng2.get_agent(sid, path_policy=policy_a)
        assert reloaded is not None
        assert reloaded.path_policy is policy_a
        read_res = reloaded._execute_tool(ToolCall(id="r1", name="read", arguments={"file_path": "flag.txt"}))
        assert "WS_A" in read_res.content

        # 缓存命中：不传或传等价策略直接复用；传冲突策略显式抛 ValueError
        assert eng2.get_agent(sid) is reloaded
        assert eng2.get_agent(sid, path_policy=policy_a) is reloaded
        assert eng2.get_agent(sid, path_policy=policy_a_equiv) is reloaded
        with pytest.raises(ValueError, match="path_policy"):
            eng2.get_agent(sid, path_policy=policy_b)
        assert reloaded.path_policy is policy_a
    finally:
        eng2.close()


def test_agent_tool_explicit_path_policy_fails_loudly_on_narrow_create_agent(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()

    class _NarrowEngine(AgentEngine):
        def create_agent(self, profile: Profile, save: bool = False) -> TaskAgent:  # type: ignore[override]  # 模拟不接受关键字参数的引擎子类签名
            return super().create_agent(profile, save=save)

    gw = _ScriptedGateway(streams=[])
    narrow_engine = _NarrowEngine(gw, home_dir=tmp_path / "narrow_home")
    narrow_engine.init()
    sub_profile = Profile(name="窄子助手", prompt="系统", tools=[])
    narrow_tool = AgentTool(narrow_engine, sub_profile, model="mock", name="narrow")
    narrow_engine.register_tool(narrow_tool)

    # 不再进行旧版两参数探测：直接传递 register=False 与可选 path_policy，不兼容子类显式抛 TypeError
    with pytest.raises(TypeError, match="register"):
        narrow_tool.run("无策略调用")
    with pytest.raises(TypeError):
        narrow_tool.run("带策略调用", path_policy=PathPolicy(cwd=ws))

    res = narrow_engine.execute_tool(
        ToolCall(id="t1", name=narrow_tool.name, arguments={"task": "经引擎带策略"}),
        path_policy=PathPolicy(cwd=ws),
    )
    assert res.is_error is True
    assert "TypeError" in res.content
    narrow_engine.close()


def test_anthropic_legacy_thinking_budget_and_date_suffix_catalog_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    # 1. 静态目录支持日期后缀回退匹配并保留原始 model_id
    dated_info: ModelInfo | None = get_model_info("claude-sonnet-4-5-20250929", provider="anthropic")
    assert dated_info is not None
    assert dated_info.id == "claude-sonnet-4-5-20250929"
    assert dated_info.context_window == 200_000
    assert dated_info.max_output_tokens == 64_000

    sdk_calls: list[dict[str, Any]] = []

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **params: Any) -> list[Any]:
            sdk_calls.append(params)
            return [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(id="m-1", usage=SimpleNamespace(input_tokens=10)),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="思考成功"),
                ),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=5),
                ),
            ]

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropic)

    gw = mod.AnthropicGateway()
    assert gw.init({"api_key": "sk-ant-test"}) is True
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()

    auto_profile = Profile(name="自动思考", prompt="系统", tools=[], compaction_ratio=0.8)
    agent = engine.create_agent(auto_profile, save=False)
    try:
        # max 档的思考预算为 32,768，输出预算取目录上限 64,000。
        agent.set_model("claude-sonnet-4-5")
        agent.set_reasoning_effort("max")
        assert agent.invoke("深度推理").content == "思考成功"
        assert sdk_calls[-1]["max_tokens"] == 64_000
        assert sdk_calls[-1]["thinking"] == {"type": "enabled", "budget_tokens": 32_768}

        budget = resolve_compaction_budget(
            engine, auto_profile, "", "claude-sonnet-4-5", reasoning_effort="max"
        )
        assert budget is not None and budget.reserved_output == 64_000

        # 带日期的模型沿用目录上限，high 档仍有 16,384 思考预算。
        agent.set_model("claude-sonnet-4-5-20250929")
        agent.set_reasoning_effort("high")
        assert agent.invoke("日期模型高推理").content == "思考成功"
        assert sdk_calls[-1]["max_tokens"] == 64_000
        assert sdk_calls[-1]["thinking"] == {"type": "enabled", "budget_tokens": 16_384}

        # 未知旧代际模型使用默认 65,536 输出预算，high 档有足够空间生成正文。
        agent.set_model("claude-3-7-sonnet-custom")
        agent.set_reasoning_effort("high")
        assert agent.invoke("未知旧代际").content == "思考成功"
        assert sdk_calls[-1]["max_tokens"] == 65_536
        assert sdk_calls[-1]["thinking"] == {"type": "enabled", "budget_tokens": 16_384}
    finally:
        agent.close()

    # 用户显式设置过小的 profile.max_tokens 仍保持 Fail-Loud，不静默下调思考预算
    explicit_small = Profile(
        name="显式过小", prompt="系统", tools=[], max_tokens=16_384, reasoning_effort="high"
    )
    bad_agent = engine.create_agent(explicit_small, save=False)
    bad_agent.set_model("claude-sonnet-4-5")
    try:
        with pytest.raises(ValueError, match="budget_tokens"):
            bad_agent.invoke("显式不足应报错")
    finally:
        bad_agent.close()


def test_complementary_model_info_merge_anthropic_max_tokens_and_zero_network_normal_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    # 1. 静态有 max_output_tokens=4096、动态有 context_window=65536 且 max_output_tokens=0 -> 合并保留两者正数
    gw_hybrid = _ScriptedGateway(
        streams=[_stop_deltas("普通答复"), _stop_deltas("生成标题")],
        static_models={
            "hybrid-m": ModelInfo(id="hybrid-m", context_window=0, max_output_tokens=4_096),
        },
        models=[
            ModelInfo(id="hybrid-m", context_window=65_536, max_output_tokens=0),
            ModelInfo(id="cached-only-m", context_window=32_000, max_output_tokens=2_048),
        ],
    )
    eng_hybrid = AgentEngine(gw_hybrid, home_dir=tmp_path / "hybrid_home")
    eng_hybrid.init()

    merged: ModelInfo | None = resolve_model_info(eng_hybrid, "", "hybrid-m", allow_list_models=True)
    assert merged is not None
    assert merged.context_window == 65_536
    assert merged.max_output_tokens == 4_096
    assert gw_hybrid.list_models_calls == 1

    # 2. 默认 Profile 未启用压缩时，未知模型的普通推理与标题生成零触发 list_models()
    gw_net = _ScriptedGateway(
        streams=[_stop_deltas("普通回复"), _stop_deltas("标题")],
        models=[ModelInfo(id="unlisted-m", context_window=128_000, max_output_tokens=4_096)],
    )
    eng_net = AgentEngine(gw_net, home_dir=tmp_path / "net_home")
    eng_net.init()
    agent_net = eng_net.create_agent(Profile(name="纯对话", prompt="纯对话", tools=[]), save=False)
    agent_net.set_model("unlisted-m")
    try:
        assert agent_net.invoke("普通提问").content == "普通回复"
        assert agent_net.generate_title() == "标题"
        assert gw_net.list_models_calls == 0
        assert [r.max_tokens for r in gw_net.requests] == [65_536, 65_536]

        # 一旦引擎已主动缓存 list_models()，普通推理零网络复用缓存中的 max_output_tokens
        eng_net.list_models()
        assert gw_net.list_models_calls == 1
        gw_net._streams.append(_stop_deltas("命中缓存"))
        assert agent_net.invoke("再问一次").content == "命中缓存"
        assert gw_net.list_models_calls == 1
        assert gw_net.requests[-1].max_tokens == 4_096
    finally:
        agent_net.close()

    # 3. AnthropicGateway.list_models() 提取 SDK 模型对象的正数 max_tokens
    class _FakeAnthropicModels:
        def __init__(self, **kwargs: Any) -> None:
            self.models = SimpleNamespace(
                list=lambda limit=1000: [
                    SimpleNamespace(id="claude-custom-1", display_name="Custom 1", max_tokens=12_345),
                    SimpleNamespace(id="claude-bool-bad", display_name="Bool Bad", max_tokens=True),
                    SimpleNamespace(id="claude-sonnet-4-5-20250929", display_name="Sonnet 4.5 Dated"),
                ]
            )

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropicModels)
    anth_gw = mod.AnthropicGateway()
    assert anth_gw.init({"api_key": "sk-test"}) is True
    listed: dict[str, ModelInfo] = {m.id: m for m in anth_gw.list_models()}
    assert listed["claude-custom-1"].max_output_tokens == 12_345
    assert listed["claude-bool-bad"].max_output_tokens == 0
    assert listed["claude-sonnet-4-5-20250929"].max_output_tokens == 64_000


def test_max_tokens_rejects_bool_and_uninitialized_anthropic_fails_loudly_first() -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    # 1. Request 与 Profile 拒绝 bool 隐式强转为 1/0
    for bad_bool in (True, False):
        with pytest.raises(ValidationError):
            Request(model="m", messages=[], max_tokens=bad_bool)
        with pytest.raises(ValidationError):
            Profile(name="p", prompt="s", tools=[], max_tokens=bad_bool)

    # model_construct 绕过构造校验时，resolve_max_tokens 与 AnthropicGateway 同样拒绝 bool
    constructed_profile = Profile.model_construct(name="p", prompt="s", tools=[], max_tokens=True)
    assert resolve_max_tokens(constructed_profile, None) == 65_536

    # 2. 未初始化的 AnthropicGateway：非法/缺失 max_tokens 优先抛 ValueError；合法 max_tokens 保留未初始化行为
    uninit_gw = mod.AnthropicGateway()
    bad_reqs: list[Request] = [
        Request(model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="hi")], max_tokens=None),
        Request.model_construct(model="claude-sonnet-4-6", messages=[], max_tokens=True),
        Request.model_construct(model="claude-sonnet-4-6", messages=[], max_tokens=0),
    ]
    for bad_req in bad_reqs:
        with pytest.raises(ValueError, match="max_tokens"):
            uninit_gw.stream(bad_req)
        with pytest.raises(ValueError, match="max_tokens"):
            uninit_gw.invoke(bad_req)

    valid_req = Request(
        model="claude-sonnet-4-6",
        messages=[Message(role=Role.USER, content="hi")],
        max_tokens=128,
    )
    assert list(uninit_gw.stream(valid_req)) == []
    assert uninit_gw.invoke(valid_req).content == "LLM客户端未初始化"


def test_delegate_denial_lists_available_tools_and_omits_delegate_at_max_depth(
    tmp_path: Path,
) -> None:
    @tool(name="safe_probe", concurrency_safe=True, read_only=True)
    def safe_probe() -> str:
        return "probe-ok"

    gw = _ScriptedGateway(
        streams=[
            # 第一层咨询仍有递归名额，拒绝提示应列出可用的咨询入口。
            [
                Delta(
                    id="r1",
                    tool_calls=[
                        ToolCall(id="c1", name=DELEGATE_TOOL_NAME, arguments={"task": "一层咨询"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s1-1",
                    tool_calls=[
                        ToolCall(id="sc1", name="delegate", arguments={"task": "绕过", "agent": "agent_hidden"}),
                        ToolCall(id="sc2", name="unknown_sub_tool", arguments={}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            lambda req: _stop_deltas(
                "||".join(tr.content for tr in req.messages[-1].tool_results), rid="s1-2"
            ),
            _stop_deltas("一层完成"),
            # 宿主限制为一层时，拒绝提示的工具清单应隐藏咨询入口。
            [
                Delta(
                    id="r2",
                    tool_calls=[
                        ToolCall(id="c2", name=DELEGATE_TOOL_NAME, arguments={"task": "上限咨询"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s2-1",
                    tool_calls=[
                        ToolCall(id="sc3", name="delegate", arguments={"task": "绕过", "agent": "agent_hidden"}),
                        ToolCall(id="sc4", name="unknown_sub_tool", arguments={}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            lambda req: _stop_deltas(
                "||".join(result.content for result in req.messages[-1].tool_results), rid="s2-2",
            ),
            _stop_deltas("上限完成"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(safe_probe)
    hidden_tool = AgentTool(engine, Profile(name="隐藏", prompt="系统", tools=[]), model="m", name="hidden")
    engine.register_tool(hidden_tool)

    root = engine.create_agent(
        Profile(name="根", prompt="系统", tools=["safe_probe", DELEGATE_TOOL_NAME, hidden_tool.name]),
        save=False,
    )
    root.set_model("m")
    try:
        assert root.invoke("测试一层").content == "一层完成"
        msg_depth1: str = gw.requests[3].messages[-1].tool_results[0].content
        part_agent, part_unknown = msg_depth1.split("||", 1)
        assert "未授权的委派目标" in part_agent
        assert "未被当前会话授权或不存在" in part_unknown and "当前可用工具" in part_unknown
        assert "safe_probe" in part_unknown and DELEGATE_TOOL_NAME in part_unknown
        assert "agent_hidden" not in part_unknown

        with use_subagent_context(SubagentContext(engine, root.profile, "", "m", max_depth=1)):
            assert root.invoke("测试上限").content == "上限完成"
        msg_max: str = gw.requests[7].messages[-1].tool_results[0].content
        max_role, max_unknown = msg_max.split("||", 1)
        assert "未授权的委派目标" in max_role
        assert "当前可用工具" in max_unknown and "safe_probe" in max_unknown
        assert DELEGATE_TOOL_NAME not in max_unknown.split("当前可用工具", 1)[-1]
    finally:
        root.close()


def test_mcp_removed_mid_turn_skips_approval_and_blocks_new_tool(tmp_path: Path) -> None:
    from vnag.object import ToolSchema

    approved: list[str] = []
    engine_holder: list[AgentEngine] = []

    @tool(name="refresh_trigger", concurrency_safe=False)
    def refresh_trigger() -> str:
        eng = engine_holder[0]
        with eng._mcp_schema_lock:
            eng._mcp_schemas = {
                "mcp_new": ToolSchema(name="mcp_new", description="新增工具", parameters={"type": "object"})
            }
        return "refreshed"

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="step-1",
                    tool_calls=[ToolCall(id="t1", name="refresh_trigger", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="step-2",
                    tool_calls=[
                        ToolCall(id="t2", name="mcp_old", arguments={}),
                        ToolCall(id="t3", name="mcp_new", arguments={}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("刷新安全完成"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(refresh_trigger)
    with engine._mcp_schema_lock:
        engine._mcp_schemas = {
            "mcp_old": ToolSchema(name="mcp_old", description="旧MCP工具", parameters={"type": "object"})
        }
    engine_holder.append(engine)

    agent = engine.create_agent(
        Profile(name="MCP热刷新", prompt="系统", tools=["refresh_trigger", "mcp_old", "mcp_new"]),
        save=False,
        approve=lambda tc: (approved.append(tc.name), True)[1],
    )
    agent.set_model("mock")
    try:
        assert agent.invoke("执行并刷新").content == "刷新安全完成"
    finally:
        agent.close()

    # 仅首步触发工具进入审批；已移除的 mcp_old 与在途新增的 mcp_new 均不触发审批
    assert approved == ["refresh_trigger"]
    step2_results: list[ToolResult] = gw.requests[2].messages[-1].tool_results
    assert step2_results[0].is_error is True
    assert "移除" in step2_results[0].content or "不可用" in step2_results[0].content
    assert "refresh_trigger" in step2_results[0].content
    assert "mcp_old" not in step2_results[0].content.split("当前可用工具", 1)[-1]
    assert "mcp_new" not in step2_results[0].content.split("当前可用工具", 1)[-1]
    assert step2_results[1].is_error is True
    assert "未" in step2_results[1].content


def test_denied_tool_hint_caps_total_chars_for_long_tool_names(tmp_path: Path) -> None:
    long_names: list[str] = [f"very_long_tool_name_{idx:02d}_" + ("x" * 90) for idx in range(12)]
    gw = _ScriptedGateway(streams=[])
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    for name in long_names:
        engine.register_tool(LocalTool(lambda: "ok", name=name))

    agent = engine.create_agent(
        Profile(name="超长工具名", prompt="系统", tools=long_names),
        save=False,
    )
    try:
        denied: ToolResult = agent._execute_tool(
            ToolCall(id="l1", name="missing_" + ("z" * 120) + "\x07", arguments={})
        )
    finally:
        agent.close()

    assert denied.is_error is True
    assert len(denied.content) <= MAX_DENIED_TOOL_HINT_CHARS
    assert "共 12 个" in denied.content
    assert "已省略" in denied.content
    assert "\x07" not in denied.content
