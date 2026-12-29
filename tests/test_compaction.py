from collections.abc import Generator
from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Any

from pydantic import ValidationError
import pytest

from vnag.agent import (
    COMPACTION_MAX_TOKENS,
    MAX_REPEAT_TOOL_CALLS,
    SUMMARY_PREFIX,
    TaskAgent,
)
from vnag.constant import DeltaEvent, FinishReason, Role, WarningCode
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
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
    PRUNE_MARKER,
    PRUNE_THRESHOLD_CHARS,
    compute_compaction_budget,
    estimate_request_tokens,
    select_compaction_cutoff,
)
from vnag.retry import is_context_overflow_error
from vnag.window import WindowEngine


class _CompactionGateway(BaseGateway):
    default_name: str = "CompactionMock"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        fail_summary: bool = False,
        usage_values: list[int | None] | None = None,
        summary_text: str = "历史摘要",
    ) -> None:
        self.fail_summary: bool = fail_summary
        self.requests: list[Request] = []
        self.usage_values: list[int | None] = list(usage_values or [])
        self.summary_text: str = summary_text

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(id="resp", content="最终回答", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)

        # 根据摘要提示词识别压缩请求，避免将普通对话和摘要对话混淆。
        if (
            request.messages
            and "请将以上对话压缩为一段供后续继续对话使用的上下文摘要。"
            in request.messages[-1].content
        ):
            if self.fail_summary:
                raise RuntimeError("summary failed")
            text: str = self.summary_text
            usage_tokens: int | None = None
        else:
            text = "最终回答"
            usage_tokens = self.usage_values.pop(0) if self.usage_values else None

        yield Delta(id="resp", content=text)
        if usage_tokens is not None:
            yield Delta(
                id="resp",
                usage=Usage(input_tokens=usage_tokens, output_tokens=1),
            )
        yield Delta(id="resp", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return []


def _create_compaction_engine(
    fail_summary: bool = False,
    usage_values: list[int | None] | None = None,
    summary_text: str = "历史摘要",
) -> tuple[AgentEngine, _CompactionGateway]:
    gw = _CompactionGateway(
        fail_summary=fail_summary,
        usage_values=usage_values,
        summary_text=summary_text,
    )
    return AgentEngine(gw), gw


def test_profile_and_session_defaults_are_backward_compatible() -> None:
    profile = Profile.model_validate({
        "name": "助手",
        "prompt": "系统提示词",
        "tools": [],
    })
    session = Session.model_validate({
        "id": "session-1",
        "profile": "助手",
        "name": "默认会话",
        "messages": [],
    })

    assert profile.compaction_threshold == 0
    assert profile.compaction_turns == 3
    assert profile.compaction_ratio is None
    assert profile.max_iterations == 200
    assert session.summary == ""
    assert session.offset == 1


def test_saved_legacy_profile_json_preserves_explicit_max_iterations() -> None:
    legacy = Profile.model_validate({
        "name": "旧配置",
        "prompt": "旧系统提示",
        "tools": [],
        "max_iterations": 10,
        "compaction_threshold": 0,
    })

    assert legacy.max_iterations == 10
    assert legacy.compaction_threshold == 0
    assert legacy.compaction_ratio is None


@pytest.mark.parametrize("bad_ratio", [0.0, -0.2, 1.01, float("nan"), float("inf")])
def test_profile_rejects_invalid_compaction_ratio(bad_ratio: float) -> None:
    with pytest.raises(ValidationError):
        Profile(
            name="非法比例",
            prompt="系统提示词",
            tools=[],
            compaction_ratio=bad_ratio,
        )


def test_agent_inserts_system_message_when_session_is_malformed() -> None:
    engine, _ = _create_compaction_engine()
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    session = Session(
        id="session-0",
        profile="助手",
        name="默认会话",
        messages=[Message(role=Role.USER, content="缺少 system")],
    )

    agent = TaskAgent(engine, profile, session, save=False)

    assert agent.session.messages[0].role == Role.SYSTEM
    assert agent.session.messages[0].content == "系统提示词"
    assert agent.session.offset == 1


def test_stream_keeps_original_behavior_when_compaction_disabled() -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
    )
    session = Session(
        id="session-1",
        profile="助手",
        name="默认会话",
        messages=[Message(role=Role.SYSTEM, content="系统提示词")],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("你好"))

    assert agent.session.summary == ""
    assert agent.session.offset == 1
    assert len(gw.requests) == 1
    assert [message.content for message in gw.requests[0].messages] == [
        "系统提示词",
        "你好",
    ]


@pytest.mark.parametrize("max_tokens", [None, 2_048])
def test_compaction_summarizes_old_messages_and_injects_summary(max_tokens: int | None) -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=5,
        compaction_turns=1,
        max_tokens=max_tokens,
    )
    session = Session(
        id="session-2",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题一"),
            Message(role=Role.ASSISTANT, content="旧回答一"),
            Message(role=Role.USER, content="旧问题二"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答二",
                usage=Usage(input_tokens=6, output_tokens=1),
            ),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("最新问题"))

    assert agent.session.summary == "历史摘要"
    assert agent.session.offset == 5
    assert len(gw.requests) == 2

    actual_request = gw.requests[-1]
    assert actual_request.messages[1].role == Role.USER
    assert actual_request.messages[1].content.startswith(SUMMARY_PREFIX)
    assert [message.content for message in agent.session.messages] == [
        "系统提示词",
        "旧问题一",
        "旧回答一",
        "旧问题二",
        "旧回答二",
        "最新问题",
        "最终回答",
    ]
    assert [message.content for message in actual_request.messages] == [
        "系统提示词",
        f"{SUMMARY_PREFIX}\n历史摘要",
        "最新问题",
    ]
    assert str(COMPACTION_MAX_TOKENS) in gw.requests[0].messages[-1].content
    expected_max_tokens = 65_536 if max_tokens is None else max_tokens
    assert [request.max_tokens for request in gw.requests] == [expected_max_tokens, expected_max_tokens]


def test_tool_result_message_is_compacted_with_previous_turn() -> None:
    engine, _ = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_turns=1,
    )
    session = Session(
        id="session-3",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="第一轮"),
            Message(role=Role.ASSISTANT, content="执行工具"),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="1", name="tool", content="工具结果")
                ],
            ),
            Message(role=Role.USER, content="第二轮"),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    compaction_target = agent._get_compaction_target()

    assert compaction_target is not None
    messages_to_compact, preserve_start = compaction_target
    assert preserve_start == 4
    assert len(messages_to_compact) == 3
    assert messages_to_compact[-1].content == ""
    assert messages_to_compact[-1].tool_results[0].content == "工具结果"


def test_request_messages_only_include_tail_after_offset() -> None:
    engine, _ = _create_compaction_engine()
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    session = Session(
        id="session-5",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题一"),
            Message(role=Role.ASSISTANT, content="旧回答一"),
            Message(role=Role.USER, content="旧问题二"),
            Message(role=Role.ASSISTANT, content="旧回答二"),
            Message(role=Role.USER, content="最近问题"),
        ],
        summary="历史摘要",
        offset=5,
    )
    agent = TaskAgent(engine, profile, session, save=False)

    request_messages = agent._get_request_messages()

    assert [message.content for message in request_messages] == [
        "系统提示词",
        f"{SUMMARY_PREFIX}\n历史摘要",
        "最近问题",
    ]


def test_compaction_can_trigger_again_with_new_usage() -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=10,
        compaction_turns=1,
    )
    session = Session(
        id="session-7",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题一"),
            Message(role=Role.ASSISTANT, content="旧回答一"),
            Message(role=Role.USER, content="旧问题二"),
            Message(role=Role.ASSISTANT, content="旧回答二"),
            Message(role=Role.USER, content="旧问题三"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答三",
                usage=Usage(input_tokens=12, output_tokens=1),
            ),
        ],
        summary="历史摘要",
        offset=3,
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("最新问题"))

    assert agent.session.summary == "历史摘要"
    assert agent.session.offset == 7
    assert len(gw.requests) == 2
    assert [message.content for message in gw.requests[-1].messages] == [
        "系统提示词",
        f"{SUMMARY_PREFIX}\n历史摘要",
        "最新问题",
    ]


def test_compaction_does_not_trigger_without_usage() -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=1,
        compaction_turns=1,
    )
    session = Session(
        id="session-8",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(role=Role.ASSISTANT, content="旧回答"),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("新问题"))

    assert agent.session.summary == ""
    assert agent.session.offset == 1
    assert len(gw.requests) == 1


def test_compaction_requires_input_tokens_strictly_above_threshold() -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=10,
        compaction_turns=1,
    )
    session = Session(
        id="session-9",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答",
                usage=Usage(input_tokens=10, output_tokens=1),
            ),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("新问题"))

    assert agent.session.summary == ""
    assert agent.session.offset == 1
    assert len(gw.requests) == 1


def test_summary_failure_does_not_modify_session() -> None:
    engine, gw = _create_compaction_engine(fail_summary=True)
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=5,
        compaction_turns=1,
    )
    session = Session(
        id="session-4",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答",
                usage=Usage(input_tokens=6, output_tokens=1),
            ),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    deltas: list[Delta] = list(agent.stream("新问题"))
    warnings: list[str] = [
        str(d.payload.get("message", ""))
        for d in deltas
        if d.event == DeltaEvent.WARNING
    ]

    assert agent.session.summary == ""
    assert agent.session.offset == 1
    assert len(gw.requests) == 2
    assert len(warnings) == 1
    assert "summary failed" in warnings[0]
    assert [message.content for message in agent.session.messages] == [
        "系统提示词",
        "旧问题",
        "旧回答",
        "新问题",
        "最终回答",
    ]
    assert gw.requests[-1].messages[1].content == "旧问题"


def test_summary_text_is_written_back_even_if_prompt_mentions_soft_cap() -> None:
    engine, gw = _create_compaction_engine(summary_text="较长历史摘要")
    profile = Profile(
        name="助手",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=5,
        compaction_turns=1,
    )
    session = Session(
        id="session-10",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答",
                usage=Usage(input_tokens=6, output_tokens=1),
            ),
        ],
        summary="已有摘要",
        offset=1,
    )
    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("新问题"))

    assert agent.session.summary == "较长历史摘要"
    assert agent.session.offset == 3
    assert len(gw.requests) == 2
    assert [message.content for message in gw.requests[-1].messages] == [
        "系统提示词",
        f"{SUMMARY_PREFIX}\n较长历史摘要",
        "新问题",
    ]


def test_generate_title_strips_tool_blocks_from_history() -> None:
    engine, gw = _create_compaction_engine()
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    session = Session(
        id="session-11",
        profile="助手",
        name="默认会话",
        model="test-model",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="请帮我分析报错"),
            Message(
                role=Role.ASSISTANT,
                content="我先查看配置",
                tool_calls=[
                    ToolCall(
                        id="tool-call-1",
                        name="read_config",
                        arguments={"path": "config.yaml"},
                    )
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(
                        id="tool-call-1",
                        name="read_config",
                        content="配置缺少 region_name",
                    )
                ],
            ),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    title: str = agent.generate_title(max_length=10)

    assert title == "最终回答"
    assert len(gw.requests) == 1
    assert all(
        not message.tool_calls and not message.tool_results
        for message in gw.requests[0].messages
    )
    assert [message.content for message in gw.requests[0].messages[:-1]] == [
        "系统提示词",
        "请帮我分析报错",
        "我先查看配置",
    ]


def test_generate_title_uses_lowest_reasoning_effort_and_skips_tool_results() -> None:
    gw = _ScriptedGateway(
        steps=[_stop_deltas("标题A"), _stop_deltas("标题B")],
        static_models={
            "claude-sonnet-4-6": ModelInfo(
                id="claude-sonnet-4-6",
                provider="anthropic",
                context_window=200_000,
                max_output_tokens=64_000,
                reasoning_efforts=("off", "low", "medium", "high"),
            ),
        },
    )
    engine = AgentEngine(gw)
    profile = Profile(name="标题降档", prompt="系统提示词", tools=[], reasoning_effort="high")

    # 1. 目录已知模型：标题请求降到最低推理档位并保持有效 max_tokens，且跳过 tool_results
    agent = engine.create_agent(profile, save=False)
    agent.set_model("claude-sonnet-4-6")
    agent.session.messages.extend([
        Message(role=Role.USER, content="分析回测收益"),
        Message(role=Role.ASSISTANT, content="", tool_calls=[ToolCall(id="c1", name="read", arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="c1", name="read", content="超大日志" * 500)]),
        Message(role=Role.ASSISTANT, content="回测年化 18%"),
    ])
    assert agent.generate_title(max_length=12) == "标题A"
    req_known: Request = gw.requests[0]
    assert req_known.reasoning_effort == "off"
    assert req_known.max_tokens == 64_000
    assert all("超大日志" not in msg.content for msg in req_known.messages)
    assert [msg.content for msg in req_known.messages[:-1]] == ["系统提示词", "分析回测收益", "回测年化 18%"]

    # 2. 未知模型：无法查明支持的档位列表时沿用当前会话档位，不盲传不兼容值
    agent_unknown = engine.create_agent(profile, save=False)
    agent_unknown.set_model("unknown-custom-model")
    agent_unknown.session.messages.extend([
        Message(role=Role.USER, content="简单提问"),
        Message(role=Role.ASSISTANT, content="简单回答"),
    ])
    assert agent_unknown.generate_title(max_length=12) == "标题B"
    assert gw.requests[1].reasoning_effort == "high"


def test_summarize_context_strips_tool_blocks_from_compacted_history() -> None:
    engine, gw = _create_compaction_engine(summary_text="新的历史摘要")
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    history_messages: list[Message] = [
        Message(role=Role.USER, content="用户先提了一个问题"),
        Message(
            role=Role.ASSISTANT,
            content="我调用工具查看",
            tool_calls=[
                ToolCall(
                    id="tool-call-2",
                    name="search_docs",
                    arguments={"query": "Bedrock toolConfig"},
                )
            ],
        ),
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(
                    id="tool-call-2",
                    name="search_docs",
                    content="文档说明必须配置 toolConfig",
                )
            ],
        ),
    ]
    session = Session(
        id="session-12",
        profile="助手",
        name="默认会话",
        model="test-model",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            *history_messages,
            Message(role=Role.USER, content="当前新问题"),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    compacted, warning = agent._summarize_context(history_messages, preserve_start=4)

    assert compacted is True
    assert warning is None
    assert agent.session.summary == "新的历史摘要"
    assert agent.session.offset == 4
    assert len(gw.requests) == 1
    assert all(
        not message.tool_calls and not message.tool_results
        for message in gw.requests[0].messages
    )
    assert [message.content for message in gw.requests[0].messages[:-1]] == [
        "系统提示词",
        "用户先提了一个问题",
        "我调用工具查看",
        "[工具结果:search_docs] 文档说明必须配置 toolConfig",
    ]


def test_session_roundtrip_preserves_summary_and_offset() -> None:
    session = Session(
        id="session-6",
        profile="助手",
        name="默认会话",
        model="",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(role=Role.ASSISTANT, content="旧回答"),
            Message(role=Role.USER, content="新问题"),
        ],
        summary="历史摘要",
        offset=3,
    )

    restored = Session.model_validate(session.model_dump())

    assert restored.summary == "历史摘要"
    assert restored.offset == 3
    assert len(restored.messages) == 4


class _ScriptedGateway(BaseGateway):
    default_name: str = "scripted"

    def __init__(
        self,
        steps: list[list[Delta] | BaseException],
        *,
        models: list[ModelInfo] | None = None,
        static_models: dict[str, ModelInfo] | None = None,
    ) -> None:
        self.steps: list[list[Delta] | BaseException] = list(steps)
        self.models: list[ModelInfo] = list(models or [])
        self.static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.requests: list[Request] = []
        self.list_models_calls: int = 0

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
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


@pytest.mark.parametrize("engine_type", [AgentEngine, WindowEngine])
@pytest.mark.parametrize("stage", ["before_turn", "between_steps", "overflow"])
def test_summary_write_failure_during_stream(
    tmp_path: Path, engine_type: type[AgentEngine], stage: str,
) -> None:
    def read_report() -> str:
        return "报告" * 1500

    steps: list[list[Delta] | BaseException] = []
    if stage == "between_steps":
        steps.append([Delta(
            id="read", tool_calls=[ToolCall(id="call", name="read_report", arguments={})],
            finish_reason=FinishReason.TOOL_CALLS, usage=Usage(input_tokens=3200),
        )])
    elif stage == "overflow":
        steps.append(RuntimeError("This model's maximum context length is 128000 tokens"))
    steps.append(_stop_deltas("synthetic-summary"))
    model = ModelInfo(id="offline", provider="scripted", context_window=3000, max_output_tokens=200)
    gateway = _ScriptedGateway(steps, models=[model])
    with closing(engine_type(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        engine.register_tool(LocalTool(read_report, read_only=True))
        profile = Profile(
            name="轮内拒写", prompt="离线测试", tools=["read_report"], compaction_turns=1,
            compaction_ratio=0.8 if stage == "between_steps" else None,
            compaction_threshold=1 if stage == "before_turn" else 0,
        )
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True)
        agent.set_model(model.id)
        for i in range(3):
            agent.messages.extend([
                Message(role=Role.USER, content=f"问题{i}"),
                Message(role=Role.ASSISTANT, content=f"回答{i}", usage=Usage(input_tokens=10)),
            ])
        epoch = agent.session.history_epoch
        # 允许首存、结果和收尾写入，只拒绝带新摘要的会话头。
        with closing(sqlite3.connect(tmp_path / "sessions.db")) as db:
            db.execute(
                "CREATE TRIGGER reject_summary BEFORE UPDATE ON sessions "
                "WHEN NEW.header LIKE '%synthetic-summary%' "
                "BEGIN SELECT RAISE(ABORT, 'summary write failure'); END"
            )
        events: list[DeltaEvent] = []
        with pytest.raises(sqlite3.IntegrityError, match="summary write failure"):
            for delta in agent.stream("本轮"):
                if delta.event is not None:
                    events.append(delta.event)

        assert len(gateway.requests) == len(steps)
        assert events == ([DeltaEvent.TOOL_START, DeltaEvent.TOOL_END] if stage == "between_steps" else [])
        assert (agent.session.summary, agent.session.offset, agent.session.history_epoch) == ("", 1, epoch)
        assert engine.export_session(agent.id) == agent.session
        if stage == "between_steps":
            assert agent.messages[-1].tool_results[0].content == read_report()
        else:
            assert agent.messages[-1].content == "本轮"

        # 重开后关闭主动压缩，只比较下一次请求的历史投影。
        projected = agent._get_request_messages()
        assert engine.release_agent(agent.id, disable_save=True)
        restored = engine.get_agent(agent.id)
        assert restored is not None
        restored.profile.compaction_threshold = 0
        restored.profile.compaction_ratio = None
        gateway.steps.append(_stop_deltas("已恢复"))
        assert restored.invoke("继续").content == "已恢复"
        assert gateway.requests[-1].messages[:-1] == projected


def test_compute_compaction_budget_guardrails() -> None:
    assert compute_compaction_budget(0, 1000, threshold_ratio=0.8) is None
    assert compute_compaction_budget(8_000, 8_000, threshold_ratio=0.8) is None
    assert compute_compaction_budget(10_000, 10_000, threshold_ratio=0.8) is None
    assert compute_compaction_budget(100_000, 4_000, threshold_ratio=0.0) is None

    # 预留与安全余量取较大者（不再双重扣减），且上限封顶 32,768
    budget = compute_compaction_budget(200_000, 16_000, threshold_ratio=0.8)
    assert budget is not None
    assert budget.context_window == 200_000
    assert budget.reserved_output == 16_000
    assert budget.headroom == 32_768
    assert budget.threshold == 160_000
    assert 0 < budget.retain_tokens < budget.threshold

    budget_128k = compute_compaction_budget(128_000, 32_768, threshold_ratio=0.8)
    assert budget_128k is not None
    assert budget_128k.headroom == 32_768
    assert budget_128k.threshold == 95_232

    budget_64k = compute_compaction_budget(64_000, 32_768, threshold_ratio=0.8)
    assert budget_64k is not None
    assert budget_64k.headroom == 32_768
    assert budget_64k.threshold == 31_232

    # 大输出上限场景保证 threshold + reserved_output <= context_window
    budget_big_out = compute_compaction_budget(128_000, 64_000, threshold_ratio=0.8)
    assert budget_big_out is not None
    assert budget_big_out.headroom == 64_000
    assert budget_big_out.threshold == 64_000
    assert budget_big_out.threshold + budget_big_out.reserved_output <= budget_big_out.context_window

    budget_tight = compute_compaction_budget(10_000, 8_000, threshold_ratio=0.8)
    assert budget_tight is not None
    assert budget_tight.headroom == 8_000
    assert budget_tight.threshold == 2_000

    # 合法的低比例（<= 0.16）与 1.0 比例均应计算有效预算而非静默返回 None
    for ratio in (0.10, 0.16, 1.0):
        low_budget = compute_compaction_budget(8_000, 1_000, threshold_ratio=ratio)
        assert low_budget is not None
        assert 0 < low_budget.threshold < 8_000
        assert 0 <= low_budget.retain_tokens < low_budget.threshold


def test_select_compaction_cutoff_never_splits_tool_call_pair() -> None:
    messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="第一轮"),
        Message(
            role=Role.ASSISTANT,
            content="查文件",
            tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "a.py"})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c1", name="read", content="x" * 200)],
        ),
        Message(
            role=Role.ASSISTANT,
            content="再查文件",
            tool_calls=[ToolCall(id="c2", name="read", arguments={"path": "b.py"})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c2", name="read", content="y" * 200)],
        ),
        Message(role=Role.USER, content="当前新问题"),
    ]

    # retain_tokens 恰好落在第二组 tool_calls 与 tool_results 之间时，必须回退到第一组闭合后
    cutoff = select_compaction_cutoff(messages, offset=1, retain_tokens=60)
    assert cutoff is not None
    compacted, preserve_start = cutoff
    assert preserve_start == 4
    assert compacted[-1].tool_results[0].id == "c1"
    assert not messages[preserve_start].tool_results

    # retain_tokens=0 时不得吞掉末尾未回答的用户输入，亦受 max_preserve_start 硬上界保护
    overflow_cutoff = select_compaction_cutoff(
        messages, offset=1, retain_tokens=0, max_preserve_start=6
    )
    assert overflow_cutoff is not None
    _, overflow_start = overflow_cutoff
    assert overflow_start == 6
    assert messages[overflow_start].content == "当前新问题"


def test_empty_summary_emits_warning_without_mutating_session() -> None:
    engine, _ = _create_compaction_engine(summary_text="   ")
    profile = Profile(
        name="空摘要告警",
        prompt="系统提示词",
        tools=[],
        compaction_threshold=5,
        compaction_turns=1,
    )
    session = Session(
        id="session-empty-summary",
        profile="空摘要告警",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(role=Role.USER, content="旧问题"),
            Message(
                role=Role.ASSISTANT,
                content="旧回答",
                usage=Usage(input_tokens=6, output_tokens=1),
            ),
        ],
    )
    agent = TaskAgent(engine, profile, session, save=False)

    deltas: list[Delta] = list(agent.stream("新问题"))
    warnings: list[str] = [
        str(d.payload.get("message", ""))
        for d in deltas
        if d.event == DeltaEvent.WARNING
    ]

    assert len(warnings) == 1
    assert "空内容" in warnings[0]
    assert agent.session.summary == ""
    assert agent.session.offset == 1
    assert agent.session.history_epoch == 0


def test_proactive_pressure_summarizes_directly_and_overflow_prunes_safely() -> None:
    huge_output: str = "HEAD-" + ("A" * (PRUNE_THRESHOLD_CHARS + 10_000)) + "-TAIL"

    # 1. 主动压力线直接进入滚动摘要（不在压力期改写前缀剪枝），持久化历史原文完整保留
    gw = _ScriptedGateway(
        steps=[
            _stop_deltas("压力期滚动摘要"),
            _stop_deltas("摘要后正常完成"),
        ],
        static_models={
            "small-win": ModelInfo(
                id="small-win",
                provider="scripted",
                context_window=8_000,
                max_output_tokens=1_000,
            )
        },
    )
    engine = AgentEngine(gw)
    profile = Profile(
        name="主动压力直达摘要",
        prompt="系统提示词",
        tools=[],
        compaction_ratio=0.75,
        compaction_turns=1,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("small-win")
    agent.session.messages.extend([
        Message(role=Role.USER, content="先读日志"),
        Message(
            role=Role.ASSISTANT,
            content="调用工具",
            tool_calls=[ToolCall(id="c1", name="dump", arguments={})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c1", name="dump", content=huge_output)],
        ),
        Message(
            role=Role.ASSISTANT,
            content="日志已读取",
            usage=Usage(input_tokens=6_500, output_tokens=20),
        ),
    ])

    deltas: list[Delta] = list(agent.stream("继续分析"))
    assert len(gw.requests) == 2
    assert gw.list_models_calls == 0
    assert agent.session.summary == "压力期滚动摘要"
    assert agent.session.offset > 1
    assert agent.session.history_epoch == 1
    assert not any(d.event == DeltaEvent.WARNING for d in deltas)
    assert agent.session.messages[3].tool_results[0].content == huge_output

    # 2. 溢出恢复路径仍执行出站剪枝，仅改写出站副本，不篡改 session.messages 原文
    dump_tool = LocalTool(lambda: huge_output, name="dump", description="返回大日志")
    gw_ov = _ScriptedGateway(
        steps=[
            [Delta(id="ov-1", tool_calls=[ToolCall(id="c1", name="dump", arguments={})], finish_reason=FinishReason.TOOL_CALLS)],
            RuntimeError("This model's maximum context length is 8000 tokens"),
            _stop_deltas("溢出剪枝后完成"),
        ],
    )
    eng_ov = AgentEngine(gw_ov)
    eng_ov.register_tool(dump_tool)
    ag_ov = eng_ov.create_agent(Profile(name="溢出剪枝", prompt="系统提示词", tools=["dump"], compaction_ratio=None), save=False)
    ag_ov.set_model("small-win")
    assert ag_ov.invoke("读取大日志").content == "溢出剪枝后完成"
    assert len(gw_ov.requests) == 3
    assert ag_ov.session.summary == ""
    outbound_result: str = gw_ov.requests[-1].messages[3].tool_results[0].content
    assert PRUNE_MARKER in outbound_result
    assert outbound_result.startswith("HEAD-")
    assert outbound_result.endswith("-TAIL")
    assert len(outbound_result) < len(huge_output)
    assert ag_ov.session.messages[3].tool_results[0].content == huge_output


def test_compaction_ratio_falls_back_to_list_models_and_runs_stage2_within_budget() -> None:
    window_limit: int = 3_000
    gw = _ScriptedGateway(
        steps=[
            _stop_deltas("第一批滚动摘要"),
            _stop_deltas("合并后的滚动摘要"),
            _stop_deltas("最终回复"),
        ],
        models=[
            ModelInfo(
                id="custom-listed-model",
                provider="scripted",
                context_window=window_limit,
                max_output_tokens=200,
            )
        ],
    )
    engine = AgentEngine(gw)
    profile = Profile(
        name="窗口比例Stage2",
        prompt="系统提示词",
        tools=[],
        compaction_ratio=0.75,
        compaction_turns=1,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("custom-listed-model")
    for idx in range(4):
        agent.session.messages.append(
            Message(role=Role.USER, content=f"历史问题-{idx} " + ("背景" * 220))
        )
        agent.session.messages.append(
            Message(role=Role.ASSISTANT, content=f"历史回答-{idx} " + ("结论" * 220))
        )

    list(agent.stream("最新问题"))

    assert gw.list_models_calls == 1
    # 待压缩历史超出单次摘要输入预算，自动拆为 2 批滚动摘要，每批请求均严格不超窗
    assert len(gw.requests) == 3
    for summary_req in gw.requests[:2]:
        assert estimate_request_tokens(summary_req.messages) < window_limit
    assert agent.session.summary == "合并后的滚动摘要"
    assert agent.session.offset > 1
    assert agent.session.history_epoch == 1
    assert gw.requests[-1].messages[1].content == f"{SUMMARY_PREFIX}\n合并后的滚动摘要"
    assert gw.requests[-1].messages[-1].content == "最新问题"


def test_compaction_ratio_safely_falls_back_when_model_info_missing() -> None:
    gw = _ScriptedGateway(steps=[_stop_deltas("正常回答")], models=[])
    engine = AgentEngine(gw)
    profile = Profile(
        name="无元数据安全回退",
        prompt="系统提示词",
        tools=[],
        compaction_ratio=0.8,
        compaction_threshold=0,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("unknown-model-xyz")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问题 " * 500),
        Message(role=Role.ASSISTANT, content="旧回答 " * 500, usage=Usage(input_tokens=99_999, output_tokens=10)),
    ])

    list(agent.stream("新问题"))

    assert len(gw.requests) == 1
    assert agent.session.summary == ""
    assert agent.session.offset == 1


def test_is_context_overflow_error_recognition_and_rate_limit_exclusion() -> None:
    class _FakeSdkError(RuntimeError):
        def __init__(
            self,
            message: str,
            *,
            code: str = "",
            status_code: int | None = None,
            body: dict[str, Any] | None = None,
        ) -> None:
            super().__init__(message)
            self.code = code
            self.status_code = status_code
            self.body = body

    assert is_context_overflow_error(
        _FakeSdkError("Error code: 400", code="context_length_exceeded", status_code=400)
    )
    assert is_context_overflow_error(
        RuntimeError("This model's maximum context length is 128000 tokens.")
    )
    assert is_context_overflow_error(
        RuntimeError("prompt is too long: 210000 tokens > 200000 maximum")
    )
    assert is_context_overflow_error(
        RuntimeError("ValidationException: Input is too long for requested model.")
    )
    assert is_context_overflow_error(
        RuntimeError("The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).")
    )
    # Moonshot / 智谱 / 百炼 / Anthropic 413 溢出报错覆盖
    assert is_context_overflow_error(
        RuntimeError("Invalid request: your request exceeded model token limit: 131072")
    )
    assert is_context_overflow_error(RuntimeError("Prompt exceeds max length"))
    assert is_context_overflow_error(RuntimeError("Prompt too long for current model"))
    assert is_context_overflow_error(
        RuntimeError("Range of input length should be [1, 129024]")
    )
    assert is_context_overflow_error(
        _FakeSdkError("Error code: 413 - {'type': 'error', 'error': {'type': 'request_too_large'}}", status_code=413)
    )

    # HTTP 429、rate_limit_exceeded、配额不足、鉴权与普通网络错误绝不能误判为上下文溢出
    assert not is_context_overflow_error(
        _FakeSdkError("too many tokens for model x", status_code=429)
    )
    assert not is_context_overflow_error(
        RuntimeError("rate_limit_exceeded: too many tokens for model x")
    )
    assert not is_context_overflow_error(
        RuntimeError("Rate limit exceeded: tokens per minute limit exceeded for model")
    )
    assert not is_context_overflow_error(
        RuntimeError("insufficient_quota: prompt exceeds billing tier")
    )
    assert not is_context_overflow_error(RuntimeError("401 Invalid API key"))
    assert not is_context_overflow_error(ConnectionError("connection reset by peer"))


def test_overflow_during_tool_continuation_preserves_active_round_and_pop_round() -> None:
    def _step_tool() -> str:
        return "工具短输出"

    step_tool = LocalTool(_step_tool, name="step-tool")

    # 场景 1：有旧轮次，在当前轮工具续轮时溢出 -> 仅压缩旧轮次，完整保留当前用户要求与工具结果
    gw = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="r1",
                    tool_calls=[ToolCall(id="c1", name=step_tool.name, arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("This model's maximum context length is 128000 tokens"),
            _stop_deltas("仅含旧轮次的摘要"),
            _stop_deltas("保留当前任务后完成回答"),
        ]
    )
    engine = AgentEngine(gw)
    engine.register_tool(step_tool)
    profile = Profile(name="续轮保护", prompt="系统提示词", tools=[step_tool.name])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    agent.session.messages.extend([
        Message(role=Role.USER, content="历史旧任务"),
        Message(role=Role.ASSISTANT, content="历史旧回复"),
    ])

    deltas: list[Delta] = list(agent.stream("当前必须保留的任务约束"))
    assert "".join(d.content or "" for d in deltas) == "保留当前任务后完成回答"
    assert agent.session.summary == "仅含旧轮次的摘要"
    assert agent.session.offset == 3

    retry_messages: list[Message] = gw.requests[-1].messages
    assert retry_messages[1].content == f"{SUMMARY_PREFIX}\n仅含旧轮次的摘要"
    assert retry_messages[2].content == "当前必须保留的任务约束"
    assert retry_messages[4].tool_results[0].content == "工具短输出"

    # fork 回退至上一轮末尾（摘要偏移处）保留旧摘要且不包含被截去的当前任务
    prev_fork = agent.fork(message_count=3, save=False)
    try:
        assert "当前必须保留的任务约束" not in prev_fork.session.summary
        assert len(prev_fork.session.messages) == 3
    finally:
        prev_fork.close()

    # 场景 2：无旧轮次且无超长工具结果时，工具续轮溢出不吞当前轮，直接重抛异常
    gw_single = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="s1",
                    tool_calls=[ToolCall(id="c2", name=step_tool.name, arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("prompt is too long: exceeds limit"),
        ]
    )
    engine2 = AgentEngine(gw_single)
    engine2.register_tool(step_tool)
    agent2 = engine2.create_agent(profile, save=False)
    agent2.set_model("mock-model")

    with pytest.raises(RuntimeError, match="prompt is too long"):
        list(agent2.stream("首轮任务"))

    assert agent2.session.summary == ""
    assert agent2.session.offset == 1


def test_overflow_recovery_compacts_and_retries_once_preserving_last_user() -> None:
    gw = _ScriptedGateway(
        steps=[
            RuntimeError("This model's maximum context length is 128000 tokens"),
            _stop_deltas("溢出自愈摘要"),
            _stop_deltas("自愈重试成功"),
        ]
    )
    engine = AgentEngine(gw)
    profile = Profile(name="溢出自愈", prompt="系统提示词", tools=[])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问题一"),
        Message(
            role=Role.ASSISTANT,
            content="旧工具调用",
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"x": 1})],
        ),
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c1", name="echo", content="旧工具结果")],
        ),
        Message(role=Role.ASSISTANT, content="旧回答一"),
    ])

    deltas: list[Delta] = list(agent.stream("请总结当前进展"))
    text: str = "".join(d.content or "" for d in deltas)

    assert text == "自愈重试成功"
    assert len(gw.requests) == 3
    assert agent.session.summary == "溢出自愈摘要"
    assert agent.session.offset == 5
    assert agent.session.history_epoch == 1
    assert gw.requests[2].messages[-1].content == "请总结当前进展"
    assert agent.session.messages[-1].content == "自愈重试成功"


def test_overflow_recovery_retries_at_most_once_and_reraises_on_second_overflow() -> None:
    gw = _ScriptedGateway(
        steps=[
            RuntimeError("prompt is too long: 210000 tokens > 200000 maximum"),
            _stop_deltas("压缩后摘要"),
            RuntimeError("prompt is too long: still exceeds limit"),
        ]
    )
    engine = AgentEngine(gw)
    profile = Profile(name="最多重试一次", prompt="系统提示词", tools=[])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问题"),
        Message(role=Role.ASSISTANT, content="旧回答"),
    ])

    with pytest.raises(RuntimeError, match="still exceeds limit"):
        list(agent.stream("新问题"))

    assert len(gw.requests) == 3
    assert agent.session.summary == "压缩后摘要"


def test_overflow_after_stream_yielded_content_does_not_retry() -> None:
    class _MidStreamOverflowGateway(_ScriptedGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            self.requests.append(request.model_copy(deep=True))
            yield Delta(id="mid", content="已输出半句")
            raise RuntimeError("context_length_exceeded mid stream")

    gw = _MidStreamOverflowGateway(steps=[])
    engine = AgentEngine(gw)
    profile = Profile(name="流中溢出不重试", prompt="系统提示词", tools=[])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问题"),
        Message(role=Role.ASSISTANT, content="旧回答"),
    ])

    received: list[str] = []
    with pytest.raises(RuntimeError, match="context_length_exceeded"):
        for delta in agent.stream("新问题"):
            if delta.content:
                received.append(delta.content)

    assert received == ["已输出半句"]
    assert len(gw.requests) == 1
    assert agent.session.summary == ""


def test_repeat_tool_call_tracking_no_soft_reminder_and_hard_limit() -> None:
    def _echo_pair(a: int, api_key: str) -> str:
        return f"ok:{a}"

    secret_val: str = "sk-secret1234567890"
    echo_tool = LocalTool(_echo_pair, name="echo-pair", concurrency_safe=True)
    # 连续 8 次相同调用（不同键序）不注入软 <system-reminder>，换参数与跨轮重置，达硬上限 12 熔断
    steps: list[list[Delta] | BaseException] = [
        [
            Delta(
                id="r1",
                tool_calls=[
                    ToolCall(id="c1", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                    ToolCall(id="c2", name=echo_tool.name, arguments={"api_key": secret_val, "a": 1}),
                    ToolCall(id="c3", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="r2",
                tool_calls=[
                    ToolCall(id="c4", name=echo_tool.name, arguments={"api_key": secret_val, "a": 1}),
                    ToolCall(id="c5", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                    ToolCall(id="c6", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                    ToolCall(id="c7", name=echo_tool.name, arguments={"api_key": secret_val, "a": 1}),
                    ToolCall(id="c8", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="r3",
                tool_calls=[
                    ToolCall(id="c9", name=echo_tool.name, arguments={"a": 9, "api_key": secret_val}),
                    ToolCall(id="c10", name=echo_tool.name, arguments={"a": 1, "api_key": secret_val}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        _stop_deltas("第一轮完成"),
        # 第二次新用户轮次：连续 12 次相同调用触发硬熔断
        [
            Delta(
                id="r4",
                tool_calls=[
                    ToolCall(
                        id=f"h-{idx}",
                        name=echo_tool.name,
                        arguments={"a": 1, "api_key": secret_val} if idx % 2 == 0 else {"api_key": secret_val, "a": 1},
                    )
                    for idx in range(MAX_REPEAT_TOOL_CALLS)
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
    ]
    gw = _ScriptedGateway(steps=steps)
    engine = AgentEngine(gw)
    engine.register_tool(echo_tool)
    profile = Profile(
        name="重复调用硬熔断",
        prompt="系统提示词",
        tools=[echo_tool.name],
        max_iterations=10,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")

    deltas1 = list(agent.stream("执行工具"))
    assert not any(d.event == DeltaEvent.WARNING for d in deltas1)
    assert all(
        "<system-reminder>" not in tr.content
        for msg in agent.session.messages
        for tr in msg.tool_results
    )

    deltas2 = list(agent.stream("新一轮硬熔断"))
    warnings2 = [d.payload for d in deltas2 if d.event == DeltaEvent.WARNING]
    assert len(warnings2) == 1
    assert warnings2[0]["code"] == WarningCode.REPEAT_CALL_LIMIT
    assert warnings2[0]["count"] == MAX_REPEAT_TOOL_CALLS
    assert all(
        "<system-reminder>" not in tr.content
        for msg in agent.session.messages
        for tr in msg.tool_results
    )


def test_repeat_reminder_skipped_on_abort_and_parse_error_resets_chain() -> None:
    def _ping_empty() -> str:
        return "pong"

    ping_tool = LocalTool(_ping_empty, name="ping-empty")
    # 故意使用空字典 `{}` 合法参数与同样 `arguments={}` 的 parse_error 交替，确保只有显式 parse_error 断链逻辑生效时才重置
    steps: list[list[Delta] | BaseException] = [
        [
            Delta(
                id="r1",
                tool_calls=[
                    ToolCall(id="c1", name=ping_tool.name, arguments={}),
                    ToolCall(id="c2", name=ping_tool.name, arguments={}),
                    ToolCall(
                        id="c-bad",
                        name=ping_tool.name,
                        arguments={},
                        parse_error="参数 JSON 解析失败",
                    ),
                    ToolCall(id="c3", name=ping_tool.name, arguments={}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        _stop_deltas("结束"),
    ]
    gw = _ScriptedGateway(steps=steps)
    engine = AgentEngine(gw)
    engine.register_tool(ping_tool)
    profile = Profile(name="坏JSON断链", prompt="系统", tools=[ping_tool.name])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")

    list(agent.stream("测试断链"))
    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert results[0].is_error is False
    assert results[2].is_error is True
    assert results[3].is_error is False
    assert all("<system-reminder>" not in r.content for r in results)

    # 中止路径进入 _close_pending_tool_calls()，不应注入重复提醒
    abort_steps: list[list[Delta] | BaseException] = [
        [
            Delta(
                id="r-abort",
                tool_calls=[
                    ToolCall(id="a1", name=ping_tool.name, arguments={}),
                    ToolCall(id="a2", name=ping_tool.name, arguments={}),
                    ToolCall(id="a3", name=ping_tool.name, arguments={}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ]
    ]
    gw2 = _ScriptedGateway(steps=abort_steps)
    engine2 = AgentEngine(gw2)
    engine2.register_tool(ping_tool)
    agent2 = engine2.create_agent(profile, save=False)
    agent2.set_model("mock-model")

    end_count: int = 0
    for delta in agent2.stream("测试中止"):
        if delta.event == DeltaEvent.TOOL_END:
            end_count += 1
            if end_count == 2:
                agent2.abort_stream()

    closed_results: list[ToolResult] = agent2.session.messages[-1].tool_results
    assert len(closed_results) == 3
    assert closed_results[2].is_error is True
    assert all("<system-reminder>" not in r.content for r in closed_results)
