from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from enum import StrEnum
import importlib
from pathlib import Path
import sys
import threading
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import Any

import pytest

from vnag.agent import AgentTool, TOOL_ARG_LENGTH_HINT, TaskAgent
from vnag.compaction import COMPACTION_PROMPT, SUMMARY_PREFIX
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, build_tool_call
from vnag.gateways.anthropic_gateway import AnthropicGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.local import tool
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.profile import coding_profile
from vnag.tools.subagent_tools import _collect_subagent_output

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


@contextmanager
def _import_with_stubs(
    monkeypatch: pytest.MonkeyPatch,
    target_module: str,
    stubs: dict[str, dict[str, Any]],
    cleanup_prefixes: tuple[str, ...],
) -> Iterator[Any]:
    """优先使用已安装真依赖；缺失时注入最小 stub 以实跑真实生产模块并在退出后彻底清理。"""
    injected: bool = False
    for pkg, attrs in stubs.items():
        try:
            importlib.import_module(pkg)
        except ImportError:
            injected = True
            mod: Any = ModuleType(pkg)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, pkg, mod)
            if "." in pkg:
                parent_name, child_name = pkg.rsplit(".", 1)
                parent_mod = sys.modules.get(parent_name)
                if parent_mod is not None:
                    setattr(parent_mod, child_name, mod)

    before_mods: set[str] = {
        k for k in sys.modules if any(k == p or k.startswith(f"{p}.") for p in cleanup_prefixes)
    }
    try:
        yield importlib.import_module(target_module)
    finally:
        if injected:
            for mod_name in list(sys.modules):
                if (
                    any(mod_name == p or mod_name.startswith(f"{p}.") for p in cleanup_prefixes)
                    and mod_name not in before_mods
                ):
                    sys.modules.pop(mod_name, None)


def _bedrock_stubs() -> dict[str, dict[str, Any]]:
    class _StubConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    return {
        "boto3": {"client": lambda **_kw: SimpleNamespace()},
        "botocore": {},
        "botocore.config": {"Config": _StubConfig},
    }


def _ollama_stubs() -> dict[str, dict[str, Any]]:
    class _StubClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    return {"ollama": {"Client": _StubClient}}


def _gemini_stubs() -> dict[str, dict[str, Any]]:
    class _StubPart:
        def __init__(
            self,
            *,
            text: str | None = None,
            function_response: Any = None,
            function_call: Any = None,
            inline_data: Any = None,
            thought: bool = False,
            thought_signature: bytes | None = None,
        ) -> None:
            self.text = text
            self.function_response = function_response
            self.function_call = function_call
            self.inline_data = inline_data
            self.thought = thought
            self.thought_signature = thought_signature

        @classmethod
        def from_text(cls, *, text: str) -> "_StubPart":
            return cls(text=text)

        @classmethod
        def from_function_response(cls, *, name: str, response: dict[str, Any]) -> "_StubPart":
            return cls(function_response=SimpleNamespace(name=name, response=response))

        @classmethod
        def from_function_call(cls, *, name: str, args: dict[str, Any]) -> "_StubPart":
            return cls(function_call=SimpleNamespace(id="", name=name, args=args))

        @classmethod
        def from_bytes(cls, *, data: bytes, mime_type: str) -> "_StubPart":
            return cls(inline_data=SimpleNamespace(data=data, mime_type=mime_type))

    class _StubContent:
        def __init__(self, *, role: str, parts: list[Any]) -> None:
            self.role = role
            self.parts = list(parts)

    class _StubBox:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _StubGenerateContentConfig(_StubBox):
        def __init__(self, **kwargs: Any) -> None:
            self.thinking_config = kwargs.get("thinking_config")
            super().__init__(**kwargs)

    class _StubFinishReason(StrEnum):
        STOP = "STOP"
        MAX_TOKENS = "MAX_TOKENS"
        SAFETY = "SAFETY"
        RECITATION = "RECITATION"

    types_attrs: dict[str, Any] = {
        "Part": _StubPart,
        "Content": _StubContent,
        "ThinkingConfig": _StubBox,
        "GenerateContentConfig": _StubGenerateContentConfig,
        "AutomaticFunctionCallingConfig": _StubBox,
        "FunctionDeclaration": _StubBox,
        "Tool": _StubBox,
        "HttpOptions": _StubBox,
        "GenerateContentResponse": Any,
        "Candidate": Any,
        "FinishReason": _StubFinishReason,
    }
    return {
        "google": {},
        "google.genai": {"Client": lambda **_kw: SimpleNamespace(), "types": SimpleNamespace(**types_attrs)},
        "google.genai.types": types_attrs,
    }


def _qt_stubs() -> dict[str, dict[str, Any]]:
    class _SignalInstance:
        def __init__(self) -> None:
            self._slots: list[Callable[..., Any]] = []

        def connect(self, fn: Callable[..., Any]) -> None:
            self._slots.append(fn)

        def emit(self, *args: Any) -> None:
            for fn in list(self._slots):
                fn(*args)

    class _SignalDescriptor:
        def __init__(self, *_types: Any) -> None:
            self._name: str = ""

        def __set_name__(self, _owner: Any, name: str) -> None:
            self._name = f"_sig_{name}"

        def __get__(self, obj: Any, _objtype: Any = None) -> Any:
            if obj is None:
                return self
            inst = obj.__dict__.get(self._name)
            if inst is None:
                inst = _SignalInstance()
                obj.__dict__[self._name] = inst
            return inst

    class _QObject:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            return

    class _QRunnable:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            return

    qt_core = SimpleNamespace(
        QObject=_QObject,
        QRunnable=_QRunnable,
        Signal=_SignalDescriptor,
        SignalInstance=_SignalInstance,
    )
    return {
        "PySide6": {
            "QtCore": qt_core,
            "QtGui": SimpleNamespace(QFont=object, QIcon=object),
            "QtWidgets": SimpleNamespace(QApplication=object),
            "QtWebEngineWidgets": SimpleNamespace(),
            "QtWebEngineCore": SimpleNamespace(),
        },
        "PySide6.QtCore": {
            "QObject": _QObject,
            "QRunnable": _QRunnable,
            "Signal": _SignalDescriptor,
            "SignalInstance": _SignalInstance,
        },
        "PySide6.QtGui": {"QFont": object, "QIcon": object},
        "PySide6.QtWidgets": {"QApplication": object},
        "PySide6.QtWebEngineWidgets": {},
        "PySide6.QtWebEngineCore": {},
        "qdarkstyle": {"load_stylesheet": lambda **_kw: ""},
    }


def test_constant_enums_use_strenum_and_agent_drops_redundant_generate_summary() -> None:
    for enum_cls in (Role, FinishReason, DeltaEvent, AttachmentKind):
        assert issubclass(enum_cls, StrEnum)
    assert str(FinishReason.ERROR) == "error"
    assert str(Role.USER) == "user"
    assert not hasattr(TaskAgent, "_generate_summary")


def test_bedrock_gateway_bad_json_length_truncation_sort_and_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.bedrock_gateway",
        _bedrock_stubs(),
        ("vnag.gateways.bedrock_gateway",),
    ) as br_mod:
        gw = br_mod.BedrockGateway()
        gw.thinking_mode = "enabled"
        gw.thinking_budget_tokens = 20_000

        # 1. resolve_thinking_budget 覆盖旧 Claude / off / disabled / adaptive / 非 Anthropic
        assert gw.resolve_thinking_budget("anthropic.claude-3-7-sonnet") == 20_000
        assert gw.resolve_thinking_budget("us.anthropic.claude-opus-4-5", "high") == 20_000
        assert gw.resolve_thinking_budget("us.anthropic.claude-opus-4-5", "off") is None
        assert gw.resolve_thinking_budget("us.anthropic.claude-opus-4-6", "high") is None
        assert gw.resolve_thinking_budget("global.anthropic.claude-fable-5-1", "high") is None
        assert gw.resolve_thinking_budget("amazon.nova-pro-v1:0", "high") is None
        gw.thinking_mode = "disabled"
        assert gw.resolve_thinking_budget("us.anthropic.claude-opus-4-5") is None
        assert gw.resolve_thinking_budget("us.anthropic.claude-opus-4-5", "medium") == 20_000
        gw.thinking_mode = "enabled"

        # 未知输出上限的旧 Claude 在 TaskAgent 中自动抬升 max_tokens（20000 + 8192 = 28192）
        eng_budget = AgentEngine(gw, home_dir=tmp_path / "br_budget")
        eng_budget.init()
        ag_budget = eng_budget.create_agent(Profile(name="br", prompt="系统", tools=[]), save=False)
        ag_budget.set_model("us.anthropic.claude-3-7-custom")
        try:
            assert ag_budget._resolve_max_tokens() == 28_192
        finally:
            ag_budget.close()

        # 2. invoke() 走 build_tool_call()，拒绝非对象或含 NaN 的坏载荷
        gw.client = SimpleNamespace(
            converse=lambda **_kw: {
                "ResponseMetadata": {"RequestId": "br-inv"},
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "content": [
                            {"toolUse": {"toolUseId": "t-bad", "name": "write", "input": "{broken"}},
                            {"toolUse": {"toolUseId": "t-nan", "name": "write", "input": {"x": float("nan")}}},
                            {"toolUse": {"toolUseId": "t-ok", "name": "ping", "input": {}}},
                        ]
                    }
                },
                "usage": {"inputTokens": 5, "outputTokens": 3},
            }
        )
        inv: Response = gw.invoke(Request(model="us.anthropic.claude-opus-4-5", messages=[Message(role=Role.USER, content="hi")]))
        assert inv.message is not None
        assert inv.message.tool_calls[0].parse_error is not None
        assert inv.message.tool_calls[1].parse_error is not None
        assert inv.message.tool_calls[2].parse_error is None
        assert inv.message.tool_calls[2].arguments == {}

        # 3. stream() 乱序 block_index 排序、零参空串正常解析、坏 JSON 不静默吞错
        stream_events_tool = [
            {"contentBlockStart": {"contentBlockIndex": 3, "start": {"toolUse": {"toolUseId": "t-bad", "name": "write"}}}},
            {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t-zero", "name": "ping"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 3, "delta": {"toolUse": {"input": '{"path": "a.py"'}}}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
        gw.client = SimpleNamespace(
            converse_stream=lambda **_kw: {"ResponseMetadata": {"RequestId": "br-s1"}, "stream": stream_events_tool}
        )
        deltas1 = list(gw.stream(Request(model="us.anthropic.claude-opus-4-5", messages=[Message(role=Role.USER, content="hi")])))
        assert deltas1[-1].finish_reason == FinishReason.TOOL_CALLS
        tcs1 = deltas1[-1].tool_calls or []
        assert [tc.id for tc in tcs1] == ["t-zero", "t-bad"]
        assert tcs1[0].parse_error is None and tcs1[0].arguments == {}
        assert tcs1[1].parse_error is not None and tcs1[1].arguments == {}

        # 4. stream() LENGTH 截断仍按 block_index 输出带 parse_error 的 ToolCall，保留 FinishReason.LENGTH 并联动提示
        executed: list[str] = []

        @tool(name="write_note", concurrency_safe=False)
        def write_note(path: str = "", text: str = "") -> str:
            executed.append(path)
            return "written"

        turn_idx: int = 0

        def _converse_stream(**_kw: Any) -> dict[str, Any]:
            nonlocal turn_idx
            turn_idx += 1
            if turn_idx == 1:
                return {
                    "ResponseMetadata": {"RequestId": "br-len"},
                    "stream": [
                        {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t-trunc", "name": "write_note"}}}},
                        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"path": "a.txt", "text": "cut'}}}},
                        {"messageStop": {"stopReason": "max_tokens"}},
                    ],
                }
            return {
                "ResponseMetadata": {"RequestId": "br-done"},
                "stream": [
                    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "改用分段"}}},
                    {"messageStop": {"stopReason": "end_turn"}},
                ],
            }

        gw.client = SimpleNamespace(converse_stream=_converse_stream)
        eng_len = AgentEngine(gw, home_dir=tmp_path / "br_len")
        eng_len.init()
        eng_len.register_tool(write_note)
        ag_len = eng_len.create_agent(Profile(name="br_len", prompt="系统", tools=["write_note"], max_iterations=4), save=False)
        ag_len.set_model("us.anthropic.claude-opus-4-5")
        try:
            resp = ag_len.invoke("写入长文本")
            assert resp.content == "改用分段"
            assert resp.finish_reason == FinishReason.STOP
            assert executed == []
            tr: ToolResult = ag_len.session.messages[3].tool_results[0]
            assert tr.is_error is True
            assert TOOL_ARG_LENGTH_HINT in tr.content
        finally:
            ag_len.close()


def test_ollama_gateway_bad_args_multi_chunk_accumulation_and_stream_exception_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.ollama_gateway",
        _ollama_stubs(),
        ("vnag.gateways.ollama_gateway",),
    ) as ol_mod:
        gw = ol_mod.OllamaGateway()

        # 1. 多 chunk 工具调用累积不覆盖 + 唯一索引 + 坏参数产生 parse_error（Mapping 正常转换）
        chunks = [
            SimpleNamespace(
                message=SimpleNamespace(
                    thinking="",
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(name="ok_tool", arguments=MappingProxyType({"k": 1}))
                        )
                    ],
                ),
                done=False,
            ),
            SimpleNamespace(
                message=SimpleNamespace(
                    thinking="",
                    content="",
                    tool_calls=[
                        SimpleNamespace(function=SimpleNamespace(name="bad_json", arguments="{broken")),
                        SimpleNamespace(function=SimpleNamespace(name="bad_type", arguments=[1, 2])),
                    ],
                ),
                done=True,
                done_reason="stop",
                prompt_eval_count=10,
                eval_count=5,
            ),
        ]
        gw.client = SimpleNamespace(chat=lambda **_kw: iter(chunks))
        deltas = list(gw.stream(Request(model="qwen3:8b", messages=[Message(role=Role.USER, content="hi")])))
        final_tcs = deltas[-1].tool_calls or []
        assert len(final_tcs) == 3
        assert len({tc.id for tc in final_tcs}) == 3
        assert final_tcs[0].id.endswith("-0") and final_tcs[0].arguments == {"k": 1} and final_tcs[0].parse_error is None
        assert final_tcs[1].id.endswith("-1") and final_tcs[1].parse_error is not None
        assert final_tcs[2].id.endswith("-2") and final_tcs[2].parse_error is not None

        # 2. stream() 异常直接冒泡，联动 TaskAgent 触发上下文溢出被动自愈
        call_count: int = 0

        def _chat_overflow_then_recover(**_params: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("This model's maximum context length is 4096 tokens")
            if call_count == 2:
                return iter([
                    SimpleNamespace(
                        message=SimpleNamespace(thinking="", content="压缩后摘要", tool_calls=None),
                        done=True,
                        done_reason="stop",
                        prompt_eval_count=20,
                        eval_count=8,
                    )
                ])
            return iter([
                SimpleNamespace(
                    message=SimpleNamespace(thinking="", content="溢出恢复成功", tool_calls=None),
                    done=True,
                    done_reason="stop",
                    prompt_eval_count=15,
                    eval_count=6,
                )
            ])

        gw.client = SimpleNamespace(chat=_chat_overflow_then_recover)
        engine = AgentEngine(gw, home_dir=tmp_path / "ol_ov")
        engine.init()
        agent = engine.create_agent(Profile(name="ol", prompt="系统", tools=[]), save=False)
        agent.set_model("qwen3:8b")
        agent.session.messages.extend([
            Message(role=Role.USER, content="旧问"),
            Message(role=Role.ASSISTANT, content="旧答"),
        ])
        try:
            resp = agent.invoke("新问题")
            assert resp.content == "溢出恢复成功"
            assert resp.finish_reason == FinishReason.STOP
            assert call_count == 3
        finally:
            agent.close()


def test_strict_alternation_gateways_merge_adjacent_user_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 工具结果后紧跟用户追问（模拟 P1.6 熔断或崩溃恢复续问）
    post_tool_msgs: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="初始任务"),
        Message(
            role=Role.ASSISTANT,
            content="调用工具",
            tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "a.py"})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c1", name="read", content="工具报错", is_error=True)],
        ),
        Message(role=Role.USER, content="换个方法继续"),
    ]
    # 2. 跨轮压缩 USER(summary) + USER(prompt)
    compacted_msgs: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n历史摘要"),
        Message(role=Role.USER, content="新的问题"),
    ]
    # 3. 摘要请求（含连续纯文本 user）
    summary_req_msgs: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n更早摘要"),
        Message(role=Role.USER, content="旧问题"),
        Message(role=Role.ASSISTANT, content="旧回复"),
        Message(role=Role.USER, content="[工具结果:read] 内容"),
        Message(role=Role.USER, content=COMPACTION_PROMPT),
    ]
    snapshot_before = [m.model_dump() for m in post_tool_msgs]

    # Anthropic
    anth = AnthropicGateway()
    _, anth_post = anth._convert_messages(post_tool_msgs)
    assert [m["role"] for m in anth_post] == ["user", "assistant", "user"]
    assert anth_post[-1]["content"][0]["type"] == "tool_result"
    assert anth_post[-1]["content"][1] == {"type": "text", "text": "换个方法继续"}

    _, anth_comp = anth._convert_messages(compacted_msgs)
    assert [m["role"] for m in anth_comp] == ["user"]
    assert anth_comp[0]["content"] == [
        {"type": "text", "text": f"{SUMMARY_PREFIX}\n历史摘要"},
        {"type": "text", "text": "新的问题"},
    ]

    _, anth_sum = anth._convert_messages(summary_req_msgs)
    assert [m["role"] for m in anth_sum] == ["user", "assistant", "user"]
    assert len(anth_sum[0]["content"]) == 2
    assert len(anth_sum[2]["content"]) == 2

    # Bedrock
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.bedrock_gateway",
        _bedrock_stubs(),
        ("vnag.gateways.bedrock_gateway",),
    ) as br_mod:
        br = br_mod.BedrockGateway()
        _, br_post = br._convert_messages(post_tool_msgs)
        assert [m["role"] for m in br_post] == ["user", "assistant", "user"]
        assert "toolResult" in br_post[-1]["content"][0]
        assert br_post[-1]["content"][1] == {"text": "换个方法继续"}

        _, br_comp = br._convert_messages(compacted_msgs)
        assert [m["role"] for m in br_comp] == ["user"]
        assert br_comp[0]["content"] == [
            {"text": f"{SUMMARY_PREFIX}\n历史摘要"},
            {"text": "新的问题"},
        ]

        _, br_sum = br._convert_messages(summary_req_msgs)
        assert [m["role"] for m in br_sum] == ["user", "assistant", "user"]
        assert len(br_sum[0]["content"]) == 2
        assert len(br_sum[2]["content"]) == 2

    # Gemini
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.gemini_gateway",
        _gemini_stubs(),
        ("vnag.gateways.gemini_gateway",),
    ) as gem_mod:
        gem = gem_mod.GeminiGateway()
        _, gem_post = gem._convert_messages(post_tool_msgs)
        assert [c.role for c in gem_post] == ["user", "model", "user"]
        assert gem_post[-1].parts[0].function_response is not None
        assert gem_post[-1].parts[1].text == "换个方法继续"

        _, gem_comp = gem._convert_messages(compacted_msgs)
        assert [c.role for c in gem_comp] == ["user"]
        assert [p.text for p in gem_comp[0].parts] == [f"{SUMMARY_PREFIX}\n历史摘要", "新的问题"]

        _, gem_sum = gem._convert_messages(summary_req_msgs)
        assert [c.role for c in gem_sum] == ["user", "model", "user"]
        assert len(gem_sum[0].parts) == 2
        assert len(gem_sum[2].parts) == 2

    # 持久化 Session.messages 绝不被原地修改
    assert [m.model_dump() for m in post_tool_msgs] == snapshot_before


def test_openai_response_failed_and_agent_does_not_dispatch_half_tool_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[int] = []

    @tool(name="side_op", concurrency_safe=False)
    def side_op(x: int) -> str:
        executed.append(x)
        return f"op:{x}"

    gw = OpenaiGateway()
    failed_resp = SimpleNamespace(
        id="resp-fail-1",
        status="failed",
        error=SimpleNamespace(
            code="server_error",
            message="upstream failed with Authorization: Bearer secret-bearer-token and sk-abcdef123456",
        ),
        output=[
            SimpleNamespace(type="function_call", call_id="fc-half", name="side_op", arguments='{"x": 1}')
        ],
        usage=SimpleNamespace(input_tokens=12, output_tokens=3),
    )

    # 1. invoke() 对 status="failed" 映射 FinishReason.ERROR（即便已有 function_call）
    monkeypatch.setattr(gw, "client", SimpleNamespace(responses=SimpleNamespace(create=lambda **_kw: failed_resp)))
    inv = gw.invoke(Request(model="gpt-5.4", messages=[Message(role=Role.USER, content="hi")]))
    assert inv.finish_reason == FinishReason.ERROR

    # 2. stream() 发出脱敏 DeltaEvent.ERROR + FinishReason.ERROR；TaskAgent 不调度半截工具调用且历史可 fork/续问
    turn: int = 0

    def _stream_create(**_kw: Any) -> _TrackedStream:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _TrackedStream([
                SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp-fail-1")),
                SimpleNamespace(type="response.output_text.delta", delta="部分文本"),
                SimpleNamespace(
                    type="response.output_item.done",
                    item=SimpleNamespace(
                        type="function_call",
                        call_id="fc-half",
                        name="side_op",
                        arguments='{"x": 1}',
                    ),
                ),
                SimpleNamespace(type="response.failed", response=failed_resp),
            ])
        ok_resp = SimpleNamespace(
            id="resp-ok-2",
            status="completed",
            output=[],
            usage=SimpleNamespace(input_tokens=20, output_tokens=5),
        )
        return _TrackedStream([
            SimpleNamespace(type="response.created", response=ok_resp),
            SimpleNamespace(type="response.output_text.delta", delta="恢复完成"),
            SimpleNamespace(type="response.completed", response=ok_resp),
        ])

    monkeypatch.setattr(gw, "client", SimpleNamespace(responses=SimpleNamespace(create=_stream_create)))
    engine = AgentEngine(gw, home_dir=tmp_path / "oai_fail")
    engine.init()
    engine.register_tool(side_op)
    agent = engine.create_agent(Profile(name="失败拦截", prompt="系统", tools=["side_op"]), save=False)
    agent.set_model("gpt-5.4")
    try:
        deltas = list(agent.stream("执行副作用"))
        err_deltas = [d for d in deltas if d.event == DeltaEvent.ERROR]
        assert len(err_deltas) == 1
        assert err_deltas[0].finish_reason == FinishReason.ERROR
        msg = err_deltas[0].payload["message"]
        assert "server_error" in msg
        assert "secret-bearer-token" not in msg
        assert "sk-abcdef123456" not in msg
        assert executed == []
        # 不留下悬空 tool_calls，可直接 fork 与续问
        assert all(not m.tool_calls for m in agent.session.messages)
        forked = agent.fork(save=False)
        forked.close()
        follow = agent.invoke("继续回答")
        assert follow.content == "恢复完成"
        assert follow.finish_reason == FinishReason.STOP
    finally:
        agent.close()


def test_gemini_safety_empty_finish_reason_and_thinking_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.gemini_gateway",
        _gemini_stubs(),
        ("vnag.gateways.gemini_gateway",),
    ) as gem_mod:
        gw = gem_mod.GeminiGateway()

        # 1. resolve_thinking_budget 与未知新 Gemini 型号 max_tokens 抬升（24576 + 8192 = 32768）
        assert gw.resolve_thinking_budget("gemini-3.5-pro-preview", "low") == 1024
        assert gw.resolve_thinking_budget("gemini-3.5-pro-preview", "medium") == 8192
        assert gw.resolve_thinking_budget("gemini-3.5-pro-preview", "high") == 24576
        assert gw.resolve_thinking_budget("gemini-3.5-pro-preview", "off") is None
        assert gw.resolve_thinking_budget("gemini-3.5-pro-preview", None) is None

        engine = AgentEngine(gw, home_dir=tmp_path / "gem_budget")
        engine.init()
        agent = engine.create_agent(Profile(name="gem", prompt="系统", tools=[]), save=False)
        agent.set_model("gemini-3.5-pro-preview")
        agent.set_reasoning_effort("high")
        try:
            assert agent._resolve_max_tokens() == 32_768
        finally:
            agent.close()

        # 2. SAFETY / RECITATION 映射 UNKNOWN，流式无有效 finish_reason 回退 UNKNOWN（绝不伪造 STOP）
        def _mk_chunk(text: str, finish_reason: Any) -> SimpleNamespace:
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(parts=[SimpleNamespace(text=text, thought=False, function_call=None)]),
                        finish_reason=finish_reason,
                    )
                ],
                usage_metadata=None,
            )

        req = Request(model="gemini-2.5-pro", messages=[Message(role=Role.USER, content="hi")])
        finish_enum = gem_mod.types.FinishReason
        for raw_reason in (finish_enum.SAFETY, finish_enum.RECITATION, None):
            chunk = _mk_chunk("截断", raw_reason)
            gw.client = SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=lambda _c=chunk, **_kw: _c,
                    generate_content_stream=lambda _c=chunk, **_kw: iter([_c]),
                )
            )
            assert gw.invoke(req).finish_reason == FinishReason.UNKNOWN
            stream_deltas = list(gw.stream(req))
            assert stream_deltas[-1].finish_reason == FinishReason.UNKNOWN


def test_summary_rejects_non_stop_finish_reasons_and_keeps_usage(tmp_path: Path) -> None:
    for bad_reason in (FinishReason.TOOL_CALLS, None):
        gw = _ScriptedGateway(
            steps=[
                [
                    Delta(id="s-bad", content="残缺摘要"),
                    Delta(id="s-bad", usage=Usage(input_tokens=111, output_tokens=22)),
                    *(
                        [Delta(id="s-bad", finish_reason=bad_reason)]
                        if bad_reason is not None
                        else []
                    ),
                ],
                [
                    Delta(id="m-ok", content="主回答", usage=Usage(input_tokens=40, output_tokens=10)),
                    Delta(id="m-ok", finish_reason=FinishReason.STOP),
                ],
            ]
        )
        engine = AgentEngine(gw, home_dir=tmp_path / f"sum_{bad_reason}")
        engine.init()
        agent = engine.create_agent(
            Profile(name="严格摘要", prompt="系统", tools=[], compaction_threshold=5, compaction_turns=1),
            save=False,
        )
        agent.set_model("mock")
        agent.session.messages.extend([
            Message(role=Role.USER, content="旧问"),
            Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=10, output_tokens=2)),
        ])
        try:
            deltas = list(agent.stream("新问"))
            warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
            assert [w["code"] for w in warnings] == ["compaction_failed"]
            assert agent.session.summary == ""
            assert agent.session.offset == 1
            assert sum(d.usage.total_input_tokens for d in deltas if d.usage) == 151
            assert sum(d.usage.output_tokens for d in deltas if d.usage) == 32
        finally:
            agent.close()


def test_invoke_agent_tool_and_subagent_fatal_finish_propagation(tmp_path: Path) -> None:
    @tool(name="noop", concurrency_safe=True)
    def noop() -> str:
        return "ok"

    # 1a. 轮前摘要失败发出合成 uuid usage/warning 后，主响应（含 STOP 或 DeltaEvent.ERROR）仍保留真实响应 ID
    gw_comp_id = _ScriptedGateway(
        steps=[
            [Delta(id="sum-bad", content="截断", usage=Usage(input_tokens=50, output_tokens=5), finish_reason=FinishReason.LENGTH)],
            [Delta(id="real-main-id", content="主回答", usage=Usage(input_tokens=20, output_tokens=8), finish_reason=FinishReason.STOP)],
            [Delta(id="sum-bad2", content="截断", usage=Usage(input_tokens=10, output_tokens=2), finish_reason=FinishReason.LENGTH)],
            [Delta(id="real-err-after-sum", event=DeltaEvent.ERROR, payload={"message": "上游报错"}, finish_reason=FinishReason.ERROR)],
        ]
    )
    eng_comp_id = AgentEngine(gw_comp_id, home_dir=tmp_path / "inv_comp_id")
    eng_comp_id.init()
    ag_comp_id = eng_comp_id.create_agent(
        Profile(name="摘要ID", prompt="系统", tools=[], compaction_threshold=5, compaction_turns=1),
        save=False,
    )
    ag_comp_id.set_model("mock")
    ag_comp_id.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答", usage=Usage(input_tokens=10, output_tokens=1)),
    ])
    try:
        r_ok = ag_comp_id.invoke("问1")
        assert r_ok.id == "real-main-id"
        assert r_ok.finish_reason == FinishReason.STOP
        assert r_ok.usage == Usage(input_tokens=70, output_tokens=13)

        r_err = ag_comp_id.invoke("问2")
        assert r_err.id == "real-err-after-sum"
        assert r_err.finish_reason == FinishReason.ERROR
    finally:
        ag_comp_id.close()

    # 1b. TaskAgent.invoke() 覆盖 unexpected_finish_reason / empty_tool_calls / length_truncation
    gw_inv = _ScriptedGateway(
        steps=[
            [Delta(id="real-unk-id", content="被过滤", finish_reason=FinishReason.UNKNOWN)],
            [Delta(id="real-empty-id", content="", finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="real-len-1", content="a", finish_reason=FinishReason.LENGTH)],
            [Delta(id="real-len-2", content="b", finish_reason=FinishReason.LENGTH)],
            [Delta(id="real-len-3", content="c", finish_reason=FinishReason.LENGTH)],
        ]
    )
    eng_inv = AgentEngine(gw_inv, home_dir=tmp_path / "inv_check")
    eng_inv.init()
    ag_inv = eng_inv.create_agent(
        Profile(name="invoke检查", prompt="系统", tools=[], max_iterations=6),
        save=False,
    )
    ag_inv.set_model("mock")
    try:
        r2 = ag_inv.invoke("问未知")
        assert r2.id == "real-unk-id"
        assert r2.finish_reason == FinishReason.ERROR

        r4 = ag_inv.invoke("问空工具")
        assert r4.id == "real-empty-id"
        assert r4.finish_reason == FinishReason.ERROR

        r5 = ag_inv.invoke("问截断")
        assert r5.id == "real-len-3"
        assert r5.finish_reason == FinishReason.LENGTH
        assert r5.content == "abc"
    finally:
        ag_inv.close()

    # 2. AgentTool.execute() 对致命终态抛 ToolError，对 length_truncation 保持非致命兼容
    fatal_cases: list[tuple[str, list[StreamStep], int]] = [
        ("delta_error", [[Delta(id="e", event=DeltaEvent.ERROR, payload={"message": "boom"}, finish_reason=FinishReason.ERROR)]], 4),
        ("finish_unknown", [[Delta(id="u", content="过滤", finish_reason=FinishReason.UNKNOWN)]], 4),
        ("empty_tc", [[Delta(id="et", content="", finish_reason=FinishReason.TOOL_CALLS)]], 4),
        ("max_iter", [[Delta(id="mi", tool_calls=[ToolCall(id="c1", name="noop", arguments={})], finish_reason=FinishReason.TOOL_CALLS)]], 1),
        (
            "proto_limit",
            [
                [Delta(id="p1", tool_calls=[build_tool_call("c1", "noop", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
                [Delta(id="p2", tool_calls=[build_tool_call("c2", "noop", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
                [Delta(id="p3", tool_calls=[build_tool_call("c3", "noop", "{bad")], finish_reason=FinishReason.TOOL_CALLS)],
            ],
            5,
        ),
    ]
    for case_name, steps, max_iter in fatal_cases:
        gw_at = _ScriptedGateway(steps=steps)
        eng_at = AgentEngine(gw_at, home_dir=tmp_path / f"at_{case_name}")
        eng_at.init()
        eng_at.register_tool(noop)
        child_profile = Profile(name=f"child_{case_name}", prompt="系统", tools=["noop"], max_iterations=max_iter)
        at = AgentTool(eng_at, child_profile, model="mock", name=case_name)
        eng_at.register_tool(at)
        res: ToolResult = eng_at.execute_tool(ToolCall(id="tc-at", name=at.name, arguments={"prompt": "run"}))
        assert res.is_error is True, f"{case_name} should fail as is_error=True"
        assert "执行异常" in res.content
        eng_at.close()

    # 非致命 length_truncation 在 AgentTool 下仍正常返回文本
    gw_at_len = _ScriptedGateway(steps=[[Delta(id="l1", content="可用半文", finish_reason=FinishReason.LENGTH)]])
    eng_at_len = AgentEngine(gw_at_len, home_dir=tmp_path / "at_len")
    eng_at_len.init()
    at_len = AgentTool(eng_at_len, Profile(name="len_child", prompt="系统", tools=[], max_iterations=1), model="mock", name="len_child")
    eng_at_len.register_tool(at_len)
    res_len = eng_at_len.execute_tool(ToolCall(id="tc-len", name=at_len.name, arguments={"prompt": "run"}))
    assert res_len.is_error is False
    assert res_len.content == "可用半文"
    eng_at_len.close()

    # 3. subagent 将 unexpected_finish_reason 与 FinishReason.UNKNOWN 归入致命失败，保留 length_truncation 非致命
    class _FakeChild:
        def __init__(self, deltas: list[Delta]) -> None:
            self._deltas = deltas

        def stream(self, _task: str) -> Generator[Delta]:
            yield from self._deltas

        def abort_stream(self) -> None:
            return

    with pytest.raises(Exception, match="子代理异常未完成"):
        _collect_subagent_output(
            _FakeChild([
                Delta(id="u1", content="partial"),
                Delta(id="u1", event=DeltaEvent.WARNING, payload={"code": "unexpected_finish_reason", "message": "非预期终态"}),
            ]),  # type: ignore[arg-type]
            "task",
            None,
        )
    with pytest.raises(Exception, match="unknown"):
        _collect_subagent_output(
            _FakeChild([Delta(id="u2", content="partial", finish_reason=FinishReason.UNKNOWN)]),  # type: ignore[arg-type]
            "task",
            None,
        )
    len_out: str = _collect_subagent_output(
        _FakeChild([
            Delta(id="l", content="截断结论", finish_reason=FinishReason.LENGTH),
            Delta(id="l", event=DeltaEvent.WARNING, payload={"code": "length_truncation", "message": "已截断"}),
        ]),  # type: ignore[arg-type]
        "task",
        None,
    )
    assert "截断结论" in len_out and "[子代理告警:" in len_out


def test_native_gateways_and_ui_worker_sanitize_diagnostic_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_msg: str = "upstream fail Authorization: Bearer tok-secret-999 api_key=my-secret-val sk-leak123456"

    def _assert_sanitized(logs: list[str]) -> None:
        assert logs
        joined = "\n".join(logs)
        assert "tok-secret-999" not in joined
        assert "my-secret-val" not in joined
        assert "sk-leak123456" not in joined
        assert "***" in joined

    # 1. Anthropic list_models
    anth_logs: list[str] = []
    anth = AnthropicGateway()
    anth.write_log = anth_logs.append  # type: ignore[method-assign]
    anth.client = SimpleNamespace(models=SimpleNamespace(list=lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg))))  # type: ignore[assignment]
    assert anth.list_models() == []
    _assert_sanitized(anth_logs)

    # 2. Bedrock init + list_models
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.bedrock_gateway",
        _bedrock_stubs(),
        ("vnag.gateways.bedrock_gateway",),
    ) as br_mod:
        br_logs: list[str] = []
        br = br_mod.BedrockGateway()
        br.write_log = br_logs.append
        monkeypatch.setattr(br_mod.boto3, "client", lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg)))
        assert br.init({"region_name": "us-east-1"}) is False
        _assert_sanitized(br_logs)
        br_logs.clear()
        br.meta_client = SimpleNamespace(list_foundation_models=lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg)))
        assert br.list_models() == []
        _assert_sanitized(br_logs)

    # 3. Gemini init + list_models
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.gemini_gateway",
        _gemini_stubs(),
        ("vnag.gateways.gemini_gateway",),
    ) as gem_mod:
        gem_logs: list[str] = []
        gem = gem_mod.GeminiGateway()
        gem.write_log = gem_logs.append
        monkeypatch.setattr(gem_mod.genai, "Client", lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg)))
        assert gem.init({"api_key": "k"}) is False
        _assert_sanitized(gem_logs)
        gem_logs.clear()
        gem.client = SimpleNamespace(models=SimpleNamespace(list=lambda: (_ for _ in ()).throw(RuntimeError(secret_msg))))
        assert gem.list_models() == []
        _assert_sanitized(gem_logs)

    # 4. Ollama init + invoke + list_models
    with _import_with_stubs(
        monkeypatch,
        "vnag.gateways.ollama_gateway",
        _ollama_stubs(),
        ("vnag.gateways.ollama_gateway",),
    ) as ol_mod:
        ol_logs: list[str] = []
        ol = ol_mod.OllamaGateway()
        ol.write_log = ol_logs.append
        monkeypatch.setattr(ol_mod, "Client", lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg)))
        assert ol.init({"host": "http://localhost:11434"}) is False
        _assert_sanitized(ol_logs)
        ol_logs.clear()
        ol.client = SimpleNamespace(
            chat=lambda **_kw: (_ for _ in ()).throw(RuntimeError(secret_msg)),
            list=lambda: (_ for _ in ()).throw(RuntimeError(secret_msg)),
        )
        ol_resp = ol.invoke(Request(model="qwen3:8b", messages=[Message(role=Role.USER, content="hi")]))
        assert ol_resp.finish_reason == FinishReason.ERROR
        _assert_sanitized(ol_logs)
        ol_logs.clear()
        assert ol.list_models() == []
        _assert_sanitized(ol_logs)

    # 5. UI StreamWorker：DeltaEvent.ERROR 与异常出口均脱敏、无 Traceback、且阻止自动生成标题
    with _import_with_stubs(
        monkeypatch,
        "vnag.ui.worker",
        _qt_stubs(),
        ("vnag.ui",),
    ) as worker_mod:
        title_called: list[int] = []
        gw_w1 = _ScriptedGateway(
            steps=[
                [
                    Delta(id="w1", content="半截"),
                    Delta(id="w1", event=DeltaEvent.ERROR, payload={"message": secret_msg}, finish_reason=FinishReason.ERROR),
                ]
            ]
        )
        eng_w1 = AgentEngine(gw_w1, home_dir=tmp_path / "w1")
        eng_w1.init()
        ag_w1 = eng_w1.create_agent(Profile(name="聊天助手", prompt="系统", tools=[]), save=False)
        ag_w1.set_model("mock")
        monkeypatch.setattr(ag_w1, "generate_title", lambda **_kw: (title_called.append(1), "不应生成")[1])
        w1_errors: list[str] = []
        w1 = worker_mod.StreamWorker(ag_w1, "hi")
        w1.signals.error.connect(w1_errors.append)
        w1.run()
        _assert_sanitized(w1_errors)
        assert title_called == []
        eng_w1.close()

        gw_w2 = _ScriptedGateway(steps=[RuntimeError(secret_msg)])
        eng_w2 = AgentEngine(gw_w2, home_dir=tmp_path / "w2")
        eng_w2.init()
        ag_w2 = eng_w2.create_agent(Profile(name="聊天助手", prompt="系统", tools=[]), save=False)
        ag_w2.set_model("mock")
        monkeypatch.setattr(ag_w2, "generate_title", lambda **_kw: (title_called.append(1), "不应生成")[1])
        w2_errors: list[str] = []
        w2 = worker_mod.StreamWorker(ag_w2, "hi")
        w2.signals.error.connect(w2_errors.append)
        w2.run()
        _assert_sanitized(w2_errors)
        assert "Traceback" not in w2_errors[0]
        assert w2_errors[0].startswith("RuntimeError:")
        assert title_called == []
        eng_w2.close()


def test_cold_reload_without_path_policy_syncs_cwd_and_recovers_closed_tool_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_a: Path = (tmp_path / "work_a").resolve()
    work_b: Path = (tmp_path / "work_b").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    work_a.mkdir()
    work_b.mkdir()
    (work_a / "note.txt").write_text("alpha-payload", encoding="utf-8")

    # 1. 引擎 A 在 work_a 使用内置 coding_profile 真实执行 read 工具闭合落盘后第 2 步崩溃，随后关闭引擎 A
    monkeypatch.chdir(work_a)
    gw_a = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="s1",
                    tool_calls=[ToolCall(id="tc-1", name="read", arguments={"path": "note.txt"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("simulated crash after tool commit"),
        ]
    )
    engine_a = AgentEngine(gw_a, home_dir=home_dir)
    engine_a.init()
    agent_a = engine_a.create_agent(coding_profile, save=True)
    agent_a.set_model("mock")
    session_id: str = agent_a.id
    original_system_prompt: str = agent_a.messages[0].content
    assert f"- cwd: {work_a}" in original_system_prompt

    with pytest.raises(RuntimeError, match="simulated crash"):
        list(agent_a.stream("先读取 note.txt"))
    engine_a.close()

    # 2. 同目录独立新引擎 B 冷恢复：首条 system 提示词逐字节不变，且工具闭合快照完整可 fork
    gw_b = _ScriptedGateway(steps=[])
    engine_b = AgentEngine(gw_b, home_dir=home_dir)
    engine_b.init()
    reloaded_same = engine_b.get_agent(session_id)
    assert reloaded_same is not None
    assert reloaded_same.messages[0].content == original_system_prompt
    assert len(reloaded_same.messages) == 4
    assert reloaded_same.messages[2].tool_calls[0].id == "tc-1"
    assert reloaded_same.messages[3].tool_results[0].is_error is False
    assert "alpha-payload" in reloaded_same.messages[3].tool_results[0].content
    forked_b = reloaded_same.fork(save=False)
    forked_b.close()
    engine_b.close()

    # 3. 切换到 work_b 后由独立新引擎 C 冷恢复（无显式 PathPolicy）：自动同步新 cwd 且可无缝续跑
    monkeypatch.chdir(work_b)
    gw_c = _ScriptedGateway(
        steps=[
            [Delta(id="s3", content="冷重启续跑完成", finish_reason=FinishReason.STOP)],
        ]
    )
    engine_c = AgentEngine(gw_c, home_dir=home_dir)
    engine_c.init()
    reloaded_moved = engine_c.get_agent(session_id)
    assert reloaded_moved is not None
    assert f"- cwd: {work_b}" in reloaded_moved.messages[0].content
    assert f"- cwd: {work_a}" not in reloaded_moved.messages[0].content
    follow = reloaded_moved.invoke("继续执行")
    assert follow.content == "冷重启续跑完成"
    assert follow.finish_reason == FinishReason.STOP
    engine_c.close()


def test_cli_non_interactive_task_eof_cancel_sanitization_and_profile_route_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_stubs: dict[str, dict[str, Any]] = {
        "prompt_toolkit": {"PromptSession": object},
        "prompt_toolkit.formatted_text": {"HTML": lambda s: s},
        "prompt_toolkit.history": {"FileHistory": object},
        "prompt_toolkit.completion": {"CompleteEvent": object, "Completer": object, "Completion": object},
        "prompt_toolkit.document": {"Document": object},
        "rich": {},
        "rich.console": {"Console": object},
        "rich.rule": {"Rule": object},
    }
    with _import_with_stubs(monkeypatch, "vnag.cli.app", cli_stubs, ("vnag.cli",)) as cli_app:
        cli_bridge: Any = importlib.import_module("vnag.cli.bridge")
        cli_commands: Any = importlib.import_module("vnag.cli.commands")

        # 1. --task 非交互模式：不初始化 PromptSession、ask_user 返回受控错误不阻塞、退出必调 engine.close()
        closed_flags: list[bool] = []
        gw_task = _ScriptedGateway(
            steps=[
                [
                    Delta(
                        id="t1",
                        tool_calls=[ToolCall(id="ask-1", name="ask_user", arguments={"question": "请确认"})],
                        finish_reason=FinishReason.TOOL_CALLS,
                    )
                ],
                [Delta(id="t2", content="已处理非交互提问", finish_reason=FinishReason.STOP)],
            ]
        )

        class _TrackedEngine(AgentEngine):
            def __init__(self, gateway: BaseGateway) -> None:
                super().__init__(gateway, home_dir=tmp_path / "cli_task_home")

            def close(self) -> None:
                closed_flags.append(True)
                super().close()

        class _CaptureRenderer:
            def __init__(self) -> None:
                self.deltas: list[Delta] = []
                self.infos: list[str] = []
                self.errors: list[str] = []

            def start_stream(self) -> None:
                return

            def render_delta(self, delta: Delta) -> None:
                self.deltas.append(delta)

            def render_ask_prompt(self, payload: dict[str, Any]) -> None:
                raise AssertionError("非交互模式不应渲染交互提问")

            def finish_stream(self) -> None:
                return

            def show_info(self, text: str) -> None:
                self.infos.append(text)

            def show_error(self, text: str) -> None:
                self.errors.append(text)

            def show_welcome(self, _ag: Any) -> None:
                return

        renderer_holder: list[_CaptureRenderer] = []

        def _make_renderer() -> _CaptureRenderer:
            r = _CaptureRenderer()
            renderer_holder.append(r)
            return r

        def _forbid_prompt_session(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("--task 非交互模式不得初始化 PromptSession")

        monkeypatch.setattr(cli_app, "setup_logging", lambda **_kw: None)
        monkeypatch.setattr(cli_app, "_parse_args", lambda: SimpleNamespace(task="自动任务"))
        monkeypatch.setattr(cli_app, "create_gateway", lambda: gw_task)
        monkeypatch.setattr(cli_app, "AgentEngine", _TrackedEngine)
        monkeypatch.setattr(cli_app, "Renderer", _make_renderer)
        monkeypatch.setattr(cli_app, "PromptSession", _forbid_prompt_session)
        monkeypatch.setattr(cli_app, "get_cli_value", lambda k, default="": "全能助手" if k == "profile_name" else "mock-model")

        cli_app.main()
        assert closed_flags == [True]
        assert len(gw_task.requests) == 2
        ask_result: ToolResult = gw_task.requests[1].messages[-1].tool_results[0]
        assert ask_result.is_error is True
        assert "非交互" in ask_result.content
        assert "".join(d.content or "" for d in renderer_holder[0].deltas) == "已处理非交互提问"

        # 2. 交互模式 EOFError 取消挂起提问不死锁 + StreamBridge 异常脱敏
        gw_eof = _ScriptedGateway(
            steps=[
                [
                    Delta(
                        id="e1",
                        tool_calls=[ToolCall(id="ask-eof", name="ask_user", arguments={"question": "继续吗"})],
                        finish_reason=FinishReason.TOOL_CALLS,
                    )
                ],
                [Delta(id="e2", content="不应到达", finish_reason=FinishReason.STOP)],
            ]
        )
        eng_eof = AgentEngine(gw_eof, home_dir=tmp_path / "cli_eof_home")
        eng_eof.init()
        ag_eof = eng_eof.create_agent(Profile(name="eof测试", prompt="系统", tools=["ask_user"]), save=False)
        ag_eof.set_model("mock")
        eof_renderer = _CaptureRenderer()
        eof_prompts: list[str] = []
        eof_renderer.render_ask_prompt = lambda payload: eof_prompts.append(payload["question"])  # type: ignore[method-assign]
        eof_session: Any = SimpleNamespace(prompt=lambda *_a, **_kw: (_ for _ in ()).throw(EOFError()))
        bridge_eof = cli_bridge.StreamBridge(ag_eof, eof_renderer)
        done_evt = threading.Event()

        def _run_eof() -> None:
            bridge_eof.run("触发提问", eof_session)
            done_evt.set()

        th = threading.Thread(target=_run_eof)
        th.start()
        assert done_evt.wait(timeout=3.0) is True
        th.join(timeout=1.0)
        assert eof_prompts == ["继续吗"]
        assert any("已中止" in msg for msg in eof_renderer.infos)
        eng_eof.close()

        # StreamBridge 异常脱敏
        gw_secret = _ScriptedGateway(steps=[RuntimeError("bridge fail sk-cli987654 Bearer secret-cli-tok")])
        eng_sec = AgentEngine(gw_secret, home_dir=tmp_path / "cli_sec")
        eng_sec.init()
        ag_sec = eng_sec.create_agent(Profile(name="sec", prompt="系统", tools=[]), save=False)
        ag_sec.set_model("mock")
        sec_renderer = _CaptureRenderer()
        cli_bridge.StreamBridge(ag_sec, sec_renderer).run("触发报错", None)
        err_deltas = [d for d in sec_renderer.deltas if d.event == DeltaEvent.ERROR]
        assert len(err_deltas) == 1
        assert "sk-cli987654" not in err_deltas[0].payload["message"]
        assert "secret-cli-tok" not in err_deltas[0].payload["message"]
        eng_sec.close()

        # 3. /profile 切换保留 gateway_name / model / 有效 reasoning_effort，过滤无效档位；/title 报错脱敏
        gw_main = _ScriptedGateway(gateway_name="MainGW")
        gw_alt = _ScriptedGateway(
            gateway_name="AltGW",
            static_models={
                "alt-reasoner": ModelInfo(
                    id="alt-reasoner",
                    provider="alt",
                    reasoning_efforts=["off", "low", "high"],
                )
            },
        )
        eng_cmd = AgentEngine(gw_main, gateway_name="MainGW", home_dir=tmp_path / "cli_cmd")
        eng_cmd.add_gateway("AltGW", gw_alt)
        eng_cmd.init()
        ag_cmd = eng_cmd.create_agent(Profile(name="聊天助手", prompt="系统", tools=[]), save=True, gateway_name="AltGW")
        ag_cmd.set_model("alt-reasoner")
        ag_cmd.set_reasoning_effort("high")

        cmd_renderer = _CaptureRenderer()
        saved_cli: dict[str, str] = {}
        monkeypatch.setattr(cli_commands, "set_cli_value", lambda k, v: saved_cli.__setitem__(k, v))
        bridge_cmd: Any = SimpleNamespace(agent=ag_cmd)

        ag_next, bridge_cmd = cli_commands.handle_command(
            "/profile 开发助手", eng_cmd, ag_cmd, bridge_cmd, cmd_renderer, object()
        )
        assert ag_next.gateway_name == "AltGW"
        assert ag_next.model == "alt-reasoner"
        assert ag_next.session.reasoning_effort == "high"
        assert bridge_cmd.agent is ag_next

        # 无效 reasoning_effort 不应被保留到新会话
        ag_next.set_reasoning_effort("ultra")
        ag_next2, bridge_cmd = cli_commands.handle_command(
            "/profile 全能助手", eng_cmd, ag_next, bridge_cmd, cmd_renderer, object()
        )
        assert ag_next2.gateway_name == "AltGW"
        assert ag_next2.model == "alt-reasoner"
        assert ag_next2.session.reasoning_effort is None

        # /title 异常脱敏
        monkeypatch.setattr(
            ag_next2,
            "generate_title",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("title err api_key=raw-title-key sk-title123456")),
        )
        cli_commands.handle_command("/title", eng_cmd, ag_next2, bridge_cmd, cmd_renderer, object())
        assert cmd_renderer.errors
        assert "raw-title-key" not in cmd_renderer.errors[-1]
        assert "sk-title123456" not in cmd_renderer.errors[-1]
        eng_cmd.close()
