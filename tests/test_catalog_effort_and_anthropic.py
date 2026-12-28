from collections.abc import Generator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, coerce_non_negative_int
from vnag.gateways.bailian_gateway import BailianGateway
from vnag.catalog import (
    get_model_info,
    list_static_models,
    merge_model_infos,
)
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.deepseek_gateway import DeepseekGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.gateways.openrouter_gateway import OpenrouterGateway
from vnag.gateways.volcengine_gateway import VolcengineGateway
from vnag.gateways.zhipu_gateway import ZhipuGateway
from vnag.local import LocalTool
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


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        streams: list[list[Delta]] | None = None,
        gateway_name: str = "",
    ) -> None:
        self.gateway_name: str = gateway_name or self.default_name
        self._streams: list[list[Delta]] = list(streams or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(id="inv-1", content="ok", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        deltas: list[Delta] = self._streams.pop(0) if self._streams else []
        yield from deltas

    def list_models(self) -> list[ModelInfo]:
        return []


class _TrackedStream:
    def __init__(self, items: list[Any]) -> None:
        self._items: list[Any] = items
        self.closed: bool = False

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __enter__(self) -> "_TrackedStream":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True


def test_coerce_non_negative_int_and_static_catalog_lookup_aliases_immutability_and_merge() -> None:
    assert coerce_non_negative_int(42) == 42
    assert coerce_non_negative_int(0) == 0
    assert coerce_non_negative_int(-5) == 0
    assert coerce_non_negative_int(True) == 0
    assert coerce_non_negative_int(None) == 0
    assert coerce_non_negative_int("10") == 0

    ds_info: ModelInfo | None = get_model_info("deepseek-v4-pro")
    assert ds_info is not None
    assert ds_info.provider == "deepseek"
    assert ds_info.context_window == 1_000_000
    assert ds_info.max_output_tokens == 384_000
    assert ds_info.default_reasoning_effort == "high"
    assert "max" in ds_info.reasoning_efforts

    ds_info.reasoning_efforts.append("mutated")
    ds_again: ModelInfo | None = get_model_info("deepseek-v4-pro")
    assert ds_again is not None
    assert "mutated" not in ds_again.reasoning_efforts

    claude_47: ModelInfo | None = get_model_info("claude-opus-4-7")
    assert claude_47 is not None
    assert claude_47.context_window == 1_000_000
    assert claude_47.max_output_tokens == 128_000
    assert "xhigh" in claude_47.reasoning_efforts

    # 未实现推理档位控制的厂商模型不虚报 reasoning_efforts
    mm_info: ModelInfo | None = get_model_info("MiniMax-M2.5")
    assert mm_info is not None and mm_info.reasoning_efforts == []
    kimi_info: ModelInfo | None = get_model_info("kimi-k2.5", provider="moonshot")
    assert kimi_info is not None and kimi_info.reasoning_efforts == []

    qwen_info: ModelInfo | None = get_model_info("qwen3-max", provider="qwen")
    assert qwen_info is not None and qwen_info.reasoning_efforts == ["off", "on"]
    assert get_model_info("gemini-2.5-pro", provider="google") is not None
    assert get_model_info("non-existent-model-xyz") is None

    google_models: list[ModelInfo] = list_static_models("google")
    assert {m.id for m in google_models} >= {"gemini-2.5-pro", "gemini-2.5-flash"}
    assert len(list_static_models()) > len(google_models)

    dynamic_item: ModelInfo = ModelInfo(
        id="claude-sonnet-4-6",
        provider="anthropic",
        name="Claude Sonnet 4.6 Live",
    )
    override_item: ModelInfo = ModelInfo(
        id="gpt-5",
        provider="openai",
        name="GPT-5 Custom",
        context_window=999_999,
    )
    unknown_item: ModelInfo = ModelInfo(
        id="local-custom",
        provider="custom",
        name="Local Custom",
    )
    merged: list[ModelInfo] = merge_model_infos([dynamic_item, override_item, unknown_item])

    assert dynamic_item.context_window == 0
    assert merged[0].name == "Claude Sonnet 4.6 Live"
    assert merged[0].context_window == 1_000_000
    assert merged[0].max_output_tokens == 128_000
    assert merged[0].default_reasoning_effort == "high"
    assert merged[1].context_window == 999_999
    assert merged[1].max_output_tokens == 128_000
    assert merged[2].id == "local-custom"
    assert merged[2].context_window == 0

    gw = _ScriptedGateway()
    gw_info: ModelInfo | None = gw.get_model_info("gpt-5.4")
    assert gw_info is not None
    assert gw_info.context_window == 1_050_000


def test_usage_four_buckets_compaction_and_tool_loop_safety() -> None:
    usage = Usage(
        input_tokens=20,
        output_tokens=15,
        cache_read_tokens=150,
        cache_write_tokens=30,
    )
    assert usage.total_input_tokens == 200

    legacy = Usage.model_validate({"input_tokens": 12, "output_tokens": 5})
    assert legacy.cache_read_tokens == 0
    assert legacy.cache_write_tokens == 0
    assert legacy.total_input_tokens == 12

    def _echo(val: str) -> str:
        return f"ok:{val}"

    echo_tool = LocalTool(_echo, name="echo")
    active_reasoning: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "工具思考", "signature": "sig-tool"}
    ]

    # 1. 第 1 轮先完成普通问答（用量未超阈值）；第 2 轮工具调用首步用量超阈值，
    #    续轮（迭代 2）不得在中途触发压缩或剥离刚产出的签名；直到第 3 轮新用户提问才触发压缩。
    gw = _ScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [
                Delta(
                    id="t1",
                    content="第一轮回答",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=10, output_tokens=5),
                )
            ],
            [
                Delta(
                    id="t2-step1",
                    thinking="工具思考",
                    reasoning=active_reasoning,
                    tool_calls=[
                        ToolCall(id="c1", name=echo_tool.name, arguments={"val": "x"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(
                        input_tokens=10,
                        output_tokens=5,
                        cache_read_tokens=180,
                        cache_write_tokens=10,
                    ),
                )
            ],
            [
                Delta(
                    id="t2-step2",
                    content="第二轮工具答复",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=20, output_tokens=6, cache_read_tokens=190),
                )
            ],
            [
                Delta(
                    id="sum",
                    content="高缓存命中摘要",
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="t3",
                    content="第三轮答复",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=30, output_tokens=6),
                )
            ],
            [
                Delta(
                    id="title",
                    content="会话标题",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ],
    )
    engine = AgentEngine(gw)
    engine.register_tool(echo_tool)
    profile = Profile(
        name="缓存压缩",
        prompt="系统提示",
        tools=[echo_tool.name],
        compaction_threshold=100,
        compaction_turns=1,
        reasoning_effort="off",
    )
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("claude-sonnet-4-5")

    list(agent.stream("问题 1"))
    list(agent.stream("问题 2"))

    # 工具续轮请求（index 2）未触发中途压缩，且完整保留本步 thinking 与 signature
    assert agent.session.summary == ""
    assert agent.session.history_epoch == 0
    tool_continuation_req: Request = gw.requests[2]
    assert tool_continuation_req.messages[-2].reasoning == active_reasoning
    assert tool_continuation_req.messages[-2].thinking == "工具思考"

    # 新用户轮次开始前才按 total_input_tokens=210 > 100 触发压缩并透传 reasoning_effort
    list(agent.stream("问题 3"))
    assert agent.session.summary == "高缓存命中摘要"
    assert agent.session.history_epoch == 1
    assert gw.requests[3].reasoning_effort == "off"

    # generate_title 也同步透传当前会话/Profile 的 reasoning_effort
    title: str = agent.generate_title()
    assert title == "会话标题"
    assert gw.requests[5].reasoning_effort == "off"


def test_reasoning_effort_precedence_and_multi_session_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.gateways.completion_gateway as comp_mod

    captured_bodies: list[dict[str, Any] | None] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **params: Any) -> _TrackedStream:
            captured_bodies.append(params.get("extra_body"))
            return _TrackedStream(
                [
                    SimpleNamespace(
                        id="ds-1",
                        usage=SimpleNamespace(
                            prompt_tokens=100,
                            completion_tokens=12,
                            prompt_cache_hit_tokens=80,
                        ),
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="ok", tool_calls=None),
                                finish_reason="stop",
                            )
                        ],
                    )
                ]
            )

    monkeypatch.setattr(comp_mod, "OpenAI", _FakeOpenAI)

    gw = DeepseekGateway()
    assert gw.init(
        {
            "base_url": "https://api.deepseek.com",
            "api_key": "test-key",
            "reasoning_effort": "max",
        }
    )

    engine = AgentEngine(gw)
    profile_default = Profile(name="默认继承", prompt="系统", tools=[])
    profile_low = Profile(
        name="低推理配置",
        prompt="系统",
        tools=[],
        reasoning_effort="low",
    )

    agent_a: TaskAgent = engine.create_agent(profile_default, save=False)
    agent_b: TaskAgent = engine.create_agent(profile_low, save=False)
    agent_a.set_model("deepseek-v4-pro")
    agent_b.set_model("deepseek-v4-pro")

    assert agent_a.reasoning_effort is None
    assert agent_b.reasoning_effort == "low"

    resp_a: Response = agent_a.invoke("请求 A")
    resp_b: Response = agent_b.invoke("请求 B")

    assert resp_a.usage.input_tokens == 20
    assert resp_a.usage.cache_read_tokens == 80
    assert resp_a.usage.total_input_tokens == 100
    assert resp_b.usage.cache_read_tokens == 80

    # 会话级覆盖优先于 Profile 与网关默认值，互不污染共享网关实例
    agent_b.set_reasoning_effort("off")
    assert agent_b.reasoning_effort == "off"
    agent_b.invoke("请求 B2")

    agent_b.set_reasoning_effort(None)
    assert agent_b.reasoning_effort == "low"
    agent_b.invoke("请求 B3")

    assert captured_bodies == [
        {"thinking": {"type": "enabled"}, "reasoning_effort": "max"},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
    ]
    assert gw.reasoning_effort == "max"


def test_provenance_snapshot_mid_stream_and_epoch_projection() -> None:
    reasoning_a: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "模型A思考", "signature": "sig-A"}
    ]
    gw = _ScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [
                Delta(id="m1", thinking="模型A思考", reasoning=reasoning_a),
                Delta(id="m1", content="答复1", finish_reason=FinishReason.STOP),
            ],
            [
                Delta(id="m2", content="答复2", finish_reason=FinishReason.STOP),
            ],
            [
                Delta(id="m3", content="答复3", finish_reason=FinishReason.STOP),
            ],
            [
                Delta(id="m4", content="答复4", finish_reason=FinishReason.STOP),
            ],
        ],
    )
    engine = AgentEngine(gw)
    profile = Profile(name="溯源投影", prompt="系统", tools=[])
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("claude-sonnet-4-6")

    # 在生成器暂停期间切换模型，来源必须按发包时快照记录为旧模型与旧 epoch
    stream_gen = agent.stream("第 1 问")
    first_delta: Delta = next(stream_gen)
    assert first_delta.thinking == "模型A思考"
    agent.set_model("claude-opus-4-6")
    assert agent.session.history_epoch == 1
    list(stream_gen)

    first_assistant: Message = agent.messages[2]
    assert first_assistant.source_gateway == "Anthropic"
    assert first_assistant.source_model == "claude-sonnet-4-6"
    assert first_assistant.history_epoch == 0

    # 第 2 轮发给 claude-opus-4-6：出站请求安全剥离模型 A 的签名，持久化历史保持完好
    list(agent.stream("第 2 问"))
    assert gw.requests[1].messages[2].reasoning == []
    assert gw.requests[1].messages[2].thinking == ""
    assert gw.requests[1].messages[2].content == "答复1"
    assert agent.messages[2].reasoning == reasoning_a
    assert agent.messages[2].thinking == "模型A思考"

    # 切回原模型 A：epoch 已变更为 2，epoch=0 的旧签名不会错误复活
    agent.set_model("claude-sonnet-4-6")
    assert agent.session.history_epoch == 2
    list(agent.stream("第 3 问"))
    assert gw.requests[2].messages[2].reasoning == []

    # fork 同样递增 history_epoch 并剥离旧轮推理
    forked = agent.fork(save=False)
    try:
        assert forked.session.history_epoch == 3
        list(forked.stream("第 4 问"))
        assert all(
            m.reasoning == [] and m.thinking == ""
            for m in gw.requests[3].messages
            if m.role == Role.ASSISTANT
        )
    finally:
        forked.close()

    # 跨网关加载同一 session（同模型同 epoch）也必须剥离不兼容原生签名
    other_gw = _ScriptedGateway(
        gateway_name="Bedrock",
        streams=[[Delta(id="m5", content="跨网关答复", finish_reason=FinishReason.STOP)]],
    )
    other_engine = AgentEngine(other_gw)
    agent.session.messages.append(
        Message(
            role=Role.ASSISTANT,
            content="来自Anthropic",
            thinking="原思考",
            reasoning=reasoning_a,
            source_gateway="Anthropic",
            source_model="claude-sonnet-4-6",
            history_epoch=agent.session.history_epoch,
        )
    )
    reloaded = TaskAgent(other_engine, profile, agent.session, save=False)
    list(reloaded.stream("跨网关提问"))

    assert other_gw.requests[0].messages[-2].reasoning == []
    assert other_gw.requests[0].messages[-2].thinking == ""
    assert agent.session.messages[-3].reasoning == reasoning_a


def test_anthropic_gateway_thinking_signature_redacted_cache_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    captured_calls: list[dict[str, Any]] = []
    created_streams: list[_TrackedStream] = []

    round1_events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                id="msg_r1",
                usage=SimpleNamespace(
                    input_tokens=50,
                    output_tokens=0,
                    cache_read_input_tokens=200,
                    cache_creation_input_tokens=40,
                ),
            ),
        ),
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking", thinking="", signature=""),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="先分析"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="再调用工具"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig_part1_"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig_part2"),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="redacted_thinking", data="CIPHER_DATA"),
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(
            type="content_block_start",
            index=2,
            content_block=SimpleNamespace(type="tool_use", id="tu_1", name="echo", input={}),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=2,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"x": 1}'),
        ),
        SimpleNamespace(type="content_block_stop", index=2),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=33),
        ),
    ]
    round2_events = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                id="msg_r2",
                usage=SimpleNamespace(
                    input_tokens=15,
                    output_tokens=0,
                    cache_read_input_tokens=290,
                    cache_creation_input_tokens=0,
                ),
            ),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="完成"),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=10),
        ),
    ]
    scripted_streams: list[list[Any]] = [round1_events, round2_events]

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.messages = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(
                list=lambda limit=1000: [
                    SimpleNamespace(
                        id="claude-sonnet-4-6",
                        display_name="Claude Sonnet 4.6",
                    )
                ]
            )

        def _create(self, **params: Any) -> _TrackedStream:
            captured_calls.append(params)
            stream = _TrackedStream(scripted_streams.pop(0))
            created_streams.append(stream)
            return stream

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropic)

    gw = mod.AnthropicGateway()
    assert gw.init({"api_key": "sk-ant-test", "enable_cache": "auto"}) is True
    assert gw.enable_cache is True

    engine = AgentEngine(gw)

    def _echo(x: int) -> str:
        return f"val={x}"

    echo_tool = LocalTool(_echo, name="echo")
    engine.register_tool(echo_tool)

    profile = Profile(
        name="Claude 推理",
        prompt="你是量化助手",
        tools=[echo_tool.name],
        temperature=0.3,
        max_tokens=4096,
        reasoning_effort="high",
    )
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("claude-sonnet-4-6")

    resp: Response = agent.invoke("执行 echo")
    assert resp.content == "完成"
    assert len(captured_calls) == 2
    assert all(s.closed for s in created_streams)

    # 第 1 轮：adaptive 模式、省略 temperature、3 处 ephemeral 缓存断点
    first_call: dict[str, Any] = captured_calls[0]
    assert "temperature" not in first_call
    assert "thinking" not in first_call
    assert first_call["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert first_call["system"] == [
        {
            "type": "text",
            "text": "你是量化助手",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert first_call["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert first_call["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral"
    }

    # 确认 signature_delta 多片段在适配器内完整拼装，未被 _merge_reasoning 覆盖
    assistant_step1: Message = agent.messages[2]
    assert assistant_step1.thinking == "先分析再调用工具"
    assert assistant_step1.usage.input_tokens == 50
    assert assistant_step1.usage.cache_read_tokens == 200
    assert assistant_step1.usage.cache_write_tokens == 40
    assert assistant_step1.usage.output_tokens == 33
    assert assistant_step1.usage.total_input_tokens == 290
    assert assistant_step1.reasoning == [
        {
            "index": 0,
            "type": "thinking",
            "thinking": "先分析再调用工具",
            "signature": "sig_part1_sig_part2",
        },
        {
            "index": 1,
            "type": "redacted_thinking",
            "data": "CIPHER_DATA",
        },
    ]

    # 第 2 轮出站按块序回放 thinking（含完整签名）与 redacted_thinking，并位于 tool_use 之前
    second_call: dict[str, Any] = captured_calls[1]
    assistant_wire = second_call["messages"][1]
    assert assistant_wire["role"] == "assistant"
    assert assistant_wire["content"] == [
        {
            "type": "thinking",
            "thinking": "先分析再调用工具",
            "signature": "sig_part1_sig_part2",
        },
        {"type": "redacted_thinking", "data": "CIPHER_DATA"},
        {"type": "tool_use", "id": "tu_1", "name": "echo", "input": {"x": 1}},
    ]

    # list_models 合并静态目录元数据
    models: list[ModelInfo] = gw.list_models()
    assert len(models) == 1
    assert models[0].id == "claude-sonnet-4-6"
    assert models[0].context_window == 1_000_000
    assert models[0].max_output_tokens == 128_000


def test_anthropic_gateway_settings_47_temperature_and_deepseek_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod

    captured_calls: list[dict[str, Any]] = []

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(list=self._list_models)

        def _create(self, **params: Any) -> Any:
            captured_calls.append(params)
            return SimpleNamespace(
                id="msg_inv",
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=4,
                    cache_read_input_tokens=5,
                    cache_creation_input_tokens=0,
                ),
                content=[
                    SimpleNamespace(type="thinking", thinking="链", signature=""),
                    SimpleNamespace(type="text", text="结果"),
                ],
            )

        def _list_models(self, limit: int = 1000) -> list[Any]:
            raise RuntimeError("404 not found")

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropic)

    # 1. 字符串 "False" 与 "auto" 解析（兼容 UI 保存的字符串配置），以及 4.7+ 禁用 temperature
    gw_claude = mod.AnthropicGateway()
    assert gw_claude.init(
        {
            "api_key": "k",
            "reasoning_effort": "auto",
            "enable_cache": "False",
        }
    )
    assert gw_claude.enable_cache is False
    assert gw_claude.reasoning_effort == ""

    gw_claude.invoke(
        Request(
            model="claude-opus-4-7",
            messages=[Message(role=Role.USER, content="hi")],
            max_tokens=1024,
            temperature=0.5,
            reasoning_effort="off",
        )
    )
    assert "temperature" not in captured_calls[-1]
    assert "temperature" not in captured_calls[-1].get("extra_body", {})
    assert "thinking" not in captured_calls[-1]

    gw_claude.invoke(
        Request(
            model="claude-sonnet-4-5",
            messages=[Message(role=Role.USER, content="hi")],
            max_tokens=1024,
            temperature=0.0,
            reasoning_effort="off",
        )
    )
    assert captured_calls[-1]["extra_body"] == {"temperature": 0.0}

    # 2. 旧代际 budget 校验与无签名 thinking 跳过
    with pytest.raises(ValueError, match="max_tokens"):
        gw_claude.invoke(
            Request(
                model="claude-sonnet-4-5",
                messages=[Message(role=Role.USER, content="hi")],
                max_tokens=2048,
                reasoning_effort="low",
            )
        )

    gw_claude.thinking_budget_tokens = 512
    with pytest.raises(ValueError, match="1024"):
        gw_claude.invoke(
            Request(
                model="claude-sonnet-4-5",
                messages=[Message(role=Role.USER, content="hi")],
                max_tokens=4096,
                reasoning_effort="custom",
            )
        )

    gw_claude.invoke(
        Request(
            model="claude-sonnet-4-5",
            messages=[
                Message(role=Role.SYSTEM, content="sys"),
                Message(role=Role.ASSISTANT, content="", thinking="仅思考中止"),
                Message(
                    role=Role.ASSISTANT,
                    content="无签名思考回复",
                    reasoning=[{"index": 0, "type": "thinking", "thinking": "无签名"}],
                ),
                Message(role=Role.USER, content="hi"),
            ],
            max_tokens=4096,
            temperature=0.5,
            reasoning_effort="low",
        )
    )
    claude_call = captured_calls[-1]
    assert claude_call["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert "temperature" not in claude_call
    assert "temperature" not in claude_call.get("extra_body", {})
    assert claude_call["system"] == "sys"
    assert claude_call["messages"] == [
        {"role": "assistant", "content": "无签名思考回复"},
        {"role": "user", "content": "hi"},
    ]

    # 3. DeepSeek `/anthropic` 原生端点自动适配（UI 默认 "auto" 不覆盖服务端默认思考）
    gw_ds = mod.AnthropicGateway()
    assert gw_ds.init(
        {
            "base_url": "https://api.deepseek.com/anthropic",
            "api_key": "sk-ds-test",
            "reasoning_effort": "auto",
            "enable_cache": "auto",
        }
    )
    assert gw_ds.enable_cache is False
    assert gw_ds.reasoning_effort == ""

    gw_ds.invoke(
        Request(
            model="deepseek-reasoner",
            messages=[Message(role=Role.USER, content="hi")],
            max_tokens=1024,
            temperature=0.6,
        )
    )
    assert "thinking" not in captured_calls[-1]
    assert captured_calls[-1]["extra_body"] == {"temperature": 0.6}

    gw_ds.invoke(
        Request(
            model="deepseek-v4-pro",
            messages=[
                Message(
                    role=Role.ASSISTANT,
                    content="上轮",
                    reasoning=[{"index": 0, "type": "thinking", "thinking": "无签名链"}],
                ),
                Message(role=Role.USER, content="继续"),
            ],
            max_tokens=2048,
            temperature=0.7,
            reasoning_effort="high",
        )
    )
    ds_high = captured_calls[-1]
    assert ds_high["thinking"] == {"type": "enabled"}
    assert ds_high["extra_body"] == {"output_config": {"effort": "high"}, "temperature": 0.7}
    assert ds_high["messages"][0]["content"][0] == {
        "type": "thinking",
        "thinking": "无签名链",
    }

    gw_ds.invoke(
        Request(
            model="deepseek-v4-pro",
            messages=[Message(role=Role.USER, content="关闭思考")],
            max_tokens=1024,
            reasoning_effort="off",
        )
    )
    assert captured_calls[-1]["thinking"] == {"type": "disabled"}
    assert "extra_body" not in captured_calls[-1]

    ds_models: list[ModelInfo] = gw_ds.list_models()
    assert {m.id for m in ds_models} >= {"deepseek-v4-pro", "deepseek-chat"}
    ds_meta: ModelInfo | None = gw_ds.get_model_info("deepseek-v4-pro")
    assert ds_meta is not None
    assert ds_meta.provider == "deepseek"


@pytest.mark.parametrize("call_ids", [["a"], ["a", "b"]])
def test_responses_text_precedes_tool_calls(call_ids: list[str]) -> None:
    messages = [
        Message(
            role=Role.ASSISTANT,
            content="正在查询",
            tool_calls=[ToolCall(id=call_id, name="lookup", arguments={}) for call_id in call_ids],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id=call_id, name="lookup", content="完成") for call_id in call_ids],
        ),
    ]

    items, _ = OpenaiGateway()._convert_input(messages)
    assert items[0] == {"role": "assistant", "content": "正在查询"}
    assert [(item["type"], item["call_id"]) for item in items[1:]] == [
        (kind, call_id) for kind in ("function_call", "function_call_output") for call_id in call_ids
    ]


@pytest.mark.parametrize("content", ["", "部分正文"])
def test_responses_incomplete_stream(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    gateway = OpenaiGateway()
    response = SimpleNamespace(
        id="resp-1", status="incomplete", output=[],
        usage=SimpleNamespace(input_tokens=12, output_tokens=4),
    )
    events = [SimpleNamespace(type="response.created", response=response)]
    if content:
        events.append(SimpleNamespace(type="response.output_text.delta", delta=content))
    events.append(SimpleNamespace(type="response.incomplete", response=response))
    events.append(SimpleNamespace(type="response.completed", response=response))
    stream = _TrackedStream(events)
    monkeypatch.setattr(gateway, "client", SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: stream)))

    deltas = list(gateway.stream(Request(model="deepseek-flash", messages=[])))
    assert "".join(d.content or "" for d in deltas) == content
    assert [d.finish_reason for d in deltas if d.finish_reason] == [FinishReason.LENGTH]
    assert [d.usage for d in deltas if d.usage] == [Usage(input_tokens=12, output_tokens=4)]
    assert stream.closed


def test_responses_reasoning_text(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = OpenaiGateway()
    item = SimpleNamespace(type="reasoning", summary=[], content=[SimpleNamespace(type="reasoning_text", text="推理")])
    response = SimpleNamespace(id="resp-1", status="completed", output=[item], usage=None)
    events = [
        SimpleNamespace(type="response.reasoning_summary_text.delta", item_id="r1", delta=""),
        SimpleNamespace(type="response.reasoning_text.delta", item_id="r1", delta="推"),
        SimpleNamespace(type="response.reasoning_text.delta", item_id="r1", delta="理"),
        SimpleNamespace(type="response.reasoning_summary_text.delta", item_id="r1", delta="摘要"),
        SimpleNamespace(type="response.reasoning_summary_text.delta", item_id="r2", delta="后续"),
        SimpleNamespace(type="response.completed", response=response),
    ]

    def create(**params: Any) -> Any:
        return _TrackedStream(events) if params.get("stream") else response

    monkeypatch.setattr(gateway, "client", SimpleNamespace(responses=SimpleNamespace(create=create)))
    request = Request(model="deepseek-flash", messages=[])
    assert gateway.invoke(request).thinking == "推理"
    item.summary = [SimpleNamespace(text="摘要")]
    assert gateway.invoke(request).thinking == "摘要"
    assert "".join(d.thinking or "" for d in gateway.stream(request)) == "推理后续"


def test_openai_completion_and_openrouter_effort_projection_and_cache_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.gateways.openai_gateway as oai_mod

    oai_calls: list[dict[str, Any]] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = SimpleNamespace(create=self._create)
            self.models = SimpleNamespace(
                list=lambda: [SimpleNamespace(id="gpt-5.4", owned_by="openai")]
            )

        def _create(self, **params: Any) -> Any:
            oai_calls.append(params)
            return SimpleNamespace(
                id="resp-1",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="done")],
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=120,
                    output_tokens=15,
                    input_tokens_details=SimpleNamespace(cached_tokens=90),
                ),
            )

    monkeypatch.setattr(oai_mod, "OpenAI", _FakeOpenAI)
    oai = OpenaiGateway()
    assert oai.init(
        {
            "base_url": "https://api.openai.com/v1",
            "api_key": "k",
            "reasoning_effort": "medium",
        }
    )
    resp = oai.invoke(
        Request(
            model="gpt-5.4",
            messages=[
                Message(role=Role.ASSISTANT, content="", thinking="仅思考中止"),
                Message(role=Role.USER, content="hi"),
            ],
            reasoning_effort="off",
        )
    )
    assert "reasoning" not in oai_calls[-1]
    assert len(oai_calls[-1]["input"]) == 1
    assert resp.usage.input_tokens == 30
    assert resp.usage.cache_read_tokens == 90
    assert resp.usage.total_input_tokens == 120
    assert oai.list_models()[0].context_window == 1_050_000

    assert oai.init({"base_url": "https://api.deepseek.com/v1", "api_key": "k"})
    oai.invoke(Request(model="deepseek-flash", messages=[], reasoning_effort="off"))
    assert oai_calls[-1]["reasoning"] == {"effort": "none"}

    # Completion 派生子类 reasoning_effort="off" 与 OpenRouter 投影后不造空 thinking 块
    req_off = Request(model="m", messages=[], reasoning_effort="off")
    req_high = Request(model="m", messages=[], reasoning_effort="high")

    or_gw = OpenrouterGateway()
    or_gw.reasoning_effort = "medium"
    assert or_gw._get_request_extra_body(req_off) is None
    assert or_gw._get_request_extra_body(req_high) == {"reasoning": {"effort": "high"}}

    or_converted = or_gw._convert_messages(
        [
            Message(role=Role.ASSISTANT, content="", thinking=""),
            Message(role=Role.ASSISTANT, content="普通回复", thinking=""),
            Message(role=Role.ASSISTANT, content="含思考回复", thinking="推理文本"),
        ]
    )
    assert or_converted == [
        {"role": "assistant", "content": "普通回复"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "推理文本"},
                {"type": "text", "text": "含思考回复"},
            ],
        },
    ]

    assert BailianGateway()._get_request_extra_body(req_off) == {"enable_thinking": False}
    assert VolcengineGateway()._get_request_extra_body(req_off) == {
        "thinking": {"type": "disabled"}
    }
    assert ZhipuGateway()._get_request_extra_body(req_off) == {
        "thinking": {"type": "disabled"}
    }

    # CompletionGateway 同时解析 cached_tokens 与 OpenRouter cache_write_tokens
    comp_gw = CompletionGateway()
    comp_gw.client = SimpleNamespace(  # type: ignore[assignment]  # 测试替身仅提供 chat.completions.create
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    id="c1",
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content="ok", tool_calls=None),
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=200,
                        completion_tokens=10,
                        prompt_tokens_details=SimpleNamespace(
                            cached_tokens=110,
                            cache_write_tokens=30,
                        ),
                    ),
                )
            )
        )
    )
    comp_resp = comp_gw.invoke(
        Request(model="gpt-4o", messages=[Message(role=Role.USER, content="hi")])
    )
    assert comp_resp.usage.input_tokens == 60
    assert comp_resp.usage.cache_read_tokens == 110
    assert comp_resp.usage.cache_write_tokens == 30
    assert comp_resp.usage.total_input_tokens == 200


def test_bedrock_effort_and_usage() -> None:
    pytest.importorskip("boto3")
    from vnag.gateways.bedrock_gateway import BedrockGateway

    br = BedrockGateway()
    br.thinking_mode = "adaptive"
    br.thinking_effort = "medium"
    assert br._get_additional_model_request_fields(
        "us.anthropic.claude-opus-5", reasoning_effort="high"
    ) == {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
    assert br._get_additional_model_request_fields(
        "us.anthropic.claude-opus-5", reasoning_effort="off"
    ) == {"thinking": {"type": "disabled"}}
    assert br._get_additional_model_request_fields(
        "us.anthropic.claude-fable-5-1", reasoning_effort="off"
    ) == {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}
    assert (
        br._get_additional_model_request_fields(
            "anthropic.claude-3-7-sonnet", reasoning_effort="off"
        )
        is None
    )

    br.client = SimpleNamespace(
        converse=lambda **kw: {
            "ResponseMetadata": {"RequestId": "br-1"},
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {
                "inputTokens": 40,
                "outputTokens": 12,
                "cacheReadInputTokens": 300,
                "cacheWriteInputTokens": 50,
            },
        }
    )
    br_resp = br.invoke(
        Request(
            model="us.anthropic.claude-opus-5",
            messages=[Message(role=Role.USER, content="hi")],
            reasoning_effort="low",
        )
    )
    assert br_resp.usage.input_tokens == 40
    assert br_resp.usage.cache_read_tokens == 300
    assert br_resp.usage.cache_write_tokens == 50
    assert br_resp.usage.total_input_tokens == 390

    # usage=None 或含非法负数/布尔值时安全归零不抛异常
    br.client = SimpleNamespace(
        converse=lambda **kw: {
            "ResponseMetadata": {"RequestId": "br-2"},
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": None,
        }
    )
    none_resp = br.invoke(
        Request(model="us.anthropic.claude-opus-5", messages=[Message(role=Role.USER, content="hi")])
    )
    assert none_resp.usage == Usage()


def test_ollama_effort_resolution() -> None:
    pytest.importorskip("ollama")
    from vnag.gateways.ollama_gateway import OllamaGateway

    ol = OllamaGateway()
    ol.thinking_level = "medium"
    assert ol._resolve_think("qwen3:8b", reasoning_effort="off") is False
    assert ol._resolve_think("gpt-oss:20b", reasoning_effort="high") == "high"
    assert ol._resolve_think("gpt-oss:20b", reasoning_effort="off") is False


def test_gemini_effort_budgets_and_stream_usage_dedup() -> None:
    pytest.importorskip("google.genai")
    from vnag.gateways.gemini_gateway import GeminiGateway

    gem = GeminiGateway()
    gem_calls: list[dict[str, Any]] = []
    stream_chunks = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="上半", thought=False, function_call=None)]
                    ),
                    finish_reason=None,
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=150,
                candidates_token_count=5,
                thoughts_token_count=10,
                cached_content_token_count=100,
            ),
        ),
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="下半", thought=False, function_call=None)]
                    ),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=150,
                candidates_token_count=20,
                thoughts_token_count=15,
                cached_content_token_count=100,
            ),
        ),
    ]
    gem.client = SimpleNamespace(  # type: ignore[assignment]  # 测试替身仅提供 models.generate_content 与 stream
        models=SimpleNamespace(
            generate_content=lambda **kw: (
                gem_calls.append(kw)
                or SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(text="ok", thought=False, function_call=None)]
                            ),
                            finish_reason="STOP",
                        )
                    ],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=150,
                        candidates_token_count=20,
                        thoughts_token_count=15,
                        cached_content_token_count=100,
                    ),
                )
            ),
            generate_content_stream=lambda **kw: (
                gem_calls.append(kw) or list(stream_chunks)
            ),
        )
    )

    # Flash off -> thinking_budget=0；Pro off -> 省略 thinking_config；high -> budget=24576
    gem_resp = gem.invoke(
        Request(
            model="gemini-2.5-flash",
            messages=[Message(role=Role.USER, content="hi")],
            reasoning_effort="off",
        )
    )
    assert gem_calls[-1]["config"].thinking_config.thinking_budget == 0
    assert gem_calls[-1]["config"].thinking_config.include_thoughts is False
    assert gem_resp.usage.input_tokens == 50
    assert gem_resp.usage.cache_read_tokens == 100
    assert gem_resp.usage.output_tokens == 35
    assert gem_resp.usage.total_input_tokens == 150

    gem.invoke(
        Request(
            model="gemini-2.5-pro",
            messages=[Message(role=Role.USER, content="hi")],
            reasoning_effort="off",
        )
    )
    assert gem_calls[-1]["config"].thinking_config is None

    # 流式多 chunk 均携带累计 usage_metadata，但只应在尾事件产出一次最终快照且不重复处理首块
    deltas: list[Delta] = list(
        gem.stream(
            Request(
                model="gemini-2.5-pro",
                messages=[Message(role=Role.USER, content="hi")],
                reasoning_effort="high",
            )
        )
    )
    assert gem_calls[-1]["config"].thinking_config.thinking_budget == 24576
    assert "".join(d.content for d in deltas if d.content) == "上半下半"
    usage_deltas: list[Usage] = [d.usage for d in deltas if d.usage is not None]
    assert len(usage_deltas) == 1
    assert usage_deltas[0].input_tokens == 50
    assert usage_deltas[0].cache_read_tokens == 100
    assert usage_deltas[0].output_tokens == 35
