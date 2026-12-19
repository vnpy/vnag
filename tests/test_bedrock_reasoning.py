import base64
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from vnag.agent import TaskAgent
from vnag.constant import Role
from vnag.local import LocalTool
from vnag.object import Message, Profile, Request, Session, ToolCall, ToolResult, ToolSchema

pytest.importorskip("boto3")
BotocoreSession = pytest.importorskip("botocore.session").Session
ParamValidator = pytest.importorskip("botocore.validate").ParamValidator
BedrockGateway = pytest.importorskip("vnag.gateways.bedrock_gateway").BedrockGateway


def _converse_stream_shape() -> Any:
    service = BotocoreSession().get_service_model("bedrock-runtime")
    return service.operation_model("ConverseStream").input_shape


def _validation_report(params: dict[str, Any]) -> str:
    errors = ParamValidator().validate(params, _converse_stream_shape())
    if not errors.has_errors():
        return ""
    return str(errors.generate_report())


class TargetSink:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def set_targets(self, targets: dict[str, dict[str, Any]]) -> str:
        """Update trading targets."""
        self.calls.append(targets)
        return f"Trading targets updated: {targets}"


class ScriptedBedrockClient:
    def __init__(self, streams: list[list[dict[str, Any]]]) -> None:
        self._streams: list[list[dict[str, Any]]] = list(streams)
        self.calls: list[dict[str, Any]] = []

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        events: list[dict[str, Any]] = self._streams.pop(0)
        return {
            "ResponseMetadata": {"RequestId": f"req-{len(self.calls)}"},
            "stream": events,
        }


class GatewayEngine:
    def __init__(
        self,
        gateway: BedrockGateway,
        tool: LocalTool,
        *,
        session_dir: Path | None = None,
    ) -> None:
        self.gateway: BedrockGateway = gateway
        self.tool: LocalTool = tool
        self.session_dir: Path | None = session_dir

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[ToolSchema]:
        schema: ToolSchema = self.tool.get_schema()
        if tools is not None and schema.name not in tools:
            return []
        return [schema]

    def get_skill_schema(self) -> None:
        return None

    def execute_tool(self, tool_call: ToolCall) -> ToolResult:
        try:
            content: str = str(self.tool.function(**tool_call.arguments))
            is_error = False
        except Exception as exc:
            content = f"{type(exc).__name__}: {exc}"
            is_error = True
        return ToolResult(
            id=tool_call.id,
            name=tool_call.name,
            content=content,
            is_error=is_error,
        )

    def stream(self, request: Request) -> Any:
        return self.gateway.stream(request)


def _reasoning_deltas(
    chunks: list[tuple[int, dict[str, Any]]]
) -> list[dict[str, Any]]:
    return [
        {
            "contentBlockDelta": {
                "contentBlockIndex": index,
                "delta": {"reasoningContent": payload},
            }
        }
        for index, payload in chunks
    ]


def _closed_reasoning_events(
    chunks: list[tuple[int, dict[str, Any]]]
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    last_index: int | None = None
    for index, payload in chunks:
        if last_index is not None and index != last_index:
            events.append({"contentBlockStop": {"contentBlockIndex": last_index}})
        events.extend(_reasoning_deltas([(index, payload)]))
        last_index = index
    if last_index is not None:
        events.append({"contentBlockStop": {"contentBlockIndex": last_index}})
    return events


def _tool_round_events(
    tool_name: str,
    reasoning_chunks: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    tool_input: str = json.dumps({"targets": {"BTC-PERP": {"direction": 1}}})
    return [
        *_closed_reasoning_events(reasoning_chunks),
        {
            "contentBlockStart": {
                "contentBlockIndex": 2,
                "start": {
                    "toolUse": {
                        "toolUseId": "tool-1",
                        "name": tool_name,
                    }
                },
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 2,
                "delta": {"toolUse": {"input": tool_input}},
            }
        },
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 8}}},
    ]


def _final_events() -> list[dict[str, Any]]:
    return [
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {"text": "done"},
            }
        },
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 30, "outputTokens": 4}}},
    ]


def _signature_streams(tool_name: str) -> list[list[dict[str, Any]]]:
    return [
        _tool_round_events(
            tool_name,
            [
                (0, {"text": "check positions"}),
                (0, {"signature": "sig-text-block"}),
                (1, {"signature": "sig-only-block"}),
            ],
        ),
        _final_events(),
    ]


def _redacted_streams(tool_name: str) -> list[list[dict[str, Any]]]:
    return [
        _tool_round_events(
            tool_name,
            [
                (0, {"redactedContent": b"chunk-a"}),
                (0, {"redactedContent": b"chunk-b"}),
            ],
        ),
        _final_events(),
    ]


def _invoke(
    model_id: str,
    stream_factory: Any,
    thinking_mode: str = "adaptive",
) -> tuple[ScriptedBedrockClient, TargetSink, Any]:
    sink = TargetSink()
    tool = LocalTool(sink.set_targets)
    gateway = BedrockGateway()
    gateway.thinking_mode = thinking_mode
    gateway.thinking_effort = "medium"
    client = ScriptedBedrockClient(stream_factory(tool.name))
    gateway.client = client

    profile = Profile(
        name="AI Trader",
        prompt="trade",
        tools=[tool.name],
        max_iterations=4,
    )
    session = Session(
        id=uuid4().hex,
        profile=profile.name,
        name="decision",
    )
    agent = TaskAgent(
        GatewayEngine(gateway, tool),  # type: ignore[arg-type]
        profile,
        session,
        save=False,
    )
    agent.set_model(model_id)
    response = agent.invoke("set targets")
    return client, sink, response


def _assert_valid(params: dict[str, Any]) -> None:
    assert _validation_report(params) == ""


def _assert_signature_replay(call: dict[str, Any]) -> None:
    assistant = next(
        message for message in call["messages"] if message["role"] == "assistant"
    )
    blocks: list[dict[str, Any]] = assistant["content"]
    reasoning_blocks: list[dict[str, Any]] = [
        block["reasoningContent"] for block in blocks if "reasoningContent" in block
    ]

    assert reasoning_blocks[0]["reasoningText"] == {
        "text": "check positions",
        "signature": "sig-text-block",
    }
    assert reasoning_blocks[1]["reasoningText"] == {
        "text": "",
        "signature": "sig-only-block",
    }
    assert blocks[-1]["toolUse"]["toolUseId"] == "tool-1"

    tool_result_message = call["messages"][-1]
    assert tool_result_message["role"] == "user"
    tool_result: dict[str, Any] = tool_result_message["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "tool-1"
    assert "Trading targets updated" in tool_result["content"][0]["text"]
    _assert_valid(call)


def _assert_adaptive_fields(call: dict[str, Any]) -> None:
    fields: dict[str, Any] = call["additionalModelRequestFields"]
    assert fields["thinking"] == {"type": "adaptive"}
    assert fields["output_config"] == {"effort": "medium"}
    assert "budget_tokens" not in fields["thinking"]


def test_validator_rejects_signature_without_text() -> None:
    params: dict[str, Any] = {
        "modelId": "anthropic.claude-opus-5",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "reasoningContent": {
                            "reasoningText": {"signature": "sig-only"}
                        }
                    }
                ],
            }
        ],
    }
    report: str = _validation_report(params)
    assert 'reasoningContent.reasoningText: "text"' in report


def test_signature_only_block_replays_empty_text() -> None:
    gateway = BedrockGateway()
    message = Message(
        role=Role.ASSISTANT,
        reasoning=[
            {"index": 0, "type": "reasoning", "signature": "sig-only"},
            {
                "index": 1,
                "type": "reasoning",
                "text": "",
                "signature": "sig-empty",
            },
        ],
    )

    _, converted = gateway._convert_messages([message])
    blocks: list[dict[str, Any]] = converted[0]["content"]

    assert blocks[0]["reasoningContent"]["reasoningText"] == {
        "text": "",
        "signature": "sig-only",
    }
    assert blocks[1]["reasoningContent"]["reasoningText"] == {
        "text": "",
        "signature": "sig-empty",
    }
    _assert_valid({
        "modelId": "anthropic.claude-opus-5",
        "messages": converted,
    })


def test_nonempty_reasoning_text_and_signature_round_trip() -> None:
    gateway = BedrockGateway()
    message = Message(
        role=Role.ASSISTANT,
        content="answer",
        reasoning=[
            {
                "index": 0,
                "type": "reasoning",
                "text": "think hard",
                "signature": "sig-full",
            }
        ],
        tool_calls=[
            ToolCall(
                id="tool-1",
                name="set-targets",
                arguments={"targets": {"BTC-PERP": {"direction": 1}}},
            )
        ],
    )

    _, converted = gateway._convert_messages([message])
    blocks: list[dict[str, Any]] = converted[0]["content"]

    assert blocks[0]["reasoningContent"]["reasoningText"] == {
        "text": "think hard",
        "signature": "sig-full",
    }
    assert blocks[1] == {"text": "answer"}
    assert blocks[2]["toolUse"]["toolUseId"] == "tool-1"
    assert "redactedContent" not in blocks[0]["reasoningContent"]
    _assert_valid({
        "modelId": "anthropic.claude-opus-4-5",
        "messages": converted,
    })


def test_redacted_content_replays_without_reasoning_text() -> None:
    gateway = BedrockGateway()
    message = Message(
        role=Role.ASSISTANT,
        reasoning=[{"index": 0, "type": "reasoning", "redacted_content": b"cipher"}],
    )

    _, converted = gateway._convert_messages([message])
    reasoning: dict[str, Any] = converted[0]["content"][0]["reasoningContent"]

    assert reasoning == {"redactedContent": b"cipher"}
    assert "reasoningText" not in reasoning
    _assert_valid({
        "modelId": "openai.gpt-5.6-sol",
        "messages": converted,
    })


def test_opus_5_multiturn_set_targets_replays_empty_reasoning_text() -> None:
    client, sink, response = _invoke(
        "us.anthropic.claude-opus-5",
        _signature_streams,
    )

    assert response.content == "done"
    assert len(client.calls) == 2
    assert sink.calls == [{"BTC-PERP": {"direction": 1}}]
    _assert_adaptive_fields(client.calls[0])
    _assert_adaptive_fields(client.calls[1])
    _assert_signature_replay(client.calls[1])
    _assert_valid(client.calls[0])


@pytest.mark.parametrize(
    "model_id",
    [
        "global.anthropic.claude-opus-5-5",
        "global.anthropic.claude-fable-5-1",
    ],
)
def test_opus_5_5_and_fable_5_1_complete_tool_round(model_id: str) -> None:
    client, sink, response = _invoke(model_id, _signature_streams)

    assert response.content == "done"
    assert sink.calls == [{"BTC-PERP": {"direction": 1}}]
    assert len(client.calls) == 2
    for call in client.calls:
        _assert_adaptive_fields(call)
        _assert_valid(call)
    _assert_signature_replay(client.calls[1])


def test_fable_5_1_disabled_mode_still_sends_adaptive() -> None:
    client, sink, response = _invoke(
        "us.anthropic.claude-fable-5-1",
        _signature_streams,
        thinking_mode="disabled",
    )

    assert response.content == "done"
    assert len(sink.calls) == 1
    for call in client.calls:
        _assert_adaptive_fields(call)
        _assert_valid(call)
    _assert_signature_replay(client.calls[1])


def test_opus_5_5_disabled_thinking_stays_disabled() -> None:
    gateway = BedrockGateway()
    gateway.thinking_mode = "disabled"
    gateway.thinking_effort = "medium"

    fields = gateway._get_additional_model_request_fields(
        "us.anthropic.claude-opus-5-5"
    )

    assert fields is not None
    assert fields["thinking"] == {"type": "disabled"}
    assert fields["output_config"] == {"effort": "medium"}


@pytest.mark.parametrize(
    "model_id",
    [
        "global.openai.gpt-5.6-sol",
        "global.xai.grok-4.7",
    ],
)
def test_gpt_5_6_and_grok_replay_concatenated_redacted_content(model_id: str) -> None:
    client, sink, response = _invoke(model_id, _redacted_streams)

    assert response.content == "done"
    assert sink.calls == [{"BTC-PERP": {"direction": 1}}]
    assert len(client.calls) == 2
    for call in client.calls:
        assert "additionalModelRequestFields" not in call
        _assert_valid(call)

    assistant = next(
        message
        for message in client.calls[1]["messages"]
        if message["role"] == "assistant"
    )
    reasoning: dict[str, Any] = assistant["content"][0]["reasoningContent"]
    assert reasoning == {"redactedContent": b"chunk-achunk-b"}
    assert "reasoningText" not in reasoning


def test_opus_4_5_keeps_budget_tokens() -> None:
    gateway = BedrockGateway()
    fields = gateway._get_additional_model_request_fields(
        "us.anthropic.claude-opus-4-5"
    )

    assert fields is not None
    assert fields["thinking"]["type"] == "enabled"
    assert fields["thinking"]["budget_tokens"] == 2000
    assert "output_config" not in fields

    client, sink, response = _invoke(
        "us.anthropic.claude-opus-4-5",
        lambda tool_name: [_final_events()],
    )

    assert response.content == "done"
    assert sink.calls == []
    assert len(client.calls) == 1
    thinking: dict[str, Any] = client.calls[0]["additionalModelRequestFields"]["thinking"]
    assert thinking["type"] == "enabled"
    assert thinking["budget_tokens"] == 2000
    _assert_valid(client.calls[0])


def test_saved_session_roundtrips_redacted_content(tmp_path: Path) -> None:
    sink = TargetSink()
    tool = LocalTool(sink.set_targets)
    gateway = BedrockGateway()
    gateway.client = ScriptedBedrockClient(_redacted_streams(tool.name))
    profile = Profile(
        name="AI Trader",
        prompt="trade",
        tools=[tool.name],
        max_iterations=4,
    )
    session = Session(
        id="redacted-save",
        profile=profile.name,
        name="decision",
    )

    agent = TaskAgent(
        GatewayEngine(gateway, tool, session_dir=tmp_path),  # type: ignore[arg-type]  # 测试替身仅实现 TaskAgent 所需引擎接口
        profile,
        session,
        save=True,
    )
    agent.set_model("global.openai.gpt-5.6-sol")
    agent.invoke("set targets")
    saved_path: Path = tmp_path.joinpath("redacted-save.json")
    saved: dict[str, Any] = json.loads(saved_path.read_text(encoding="utf-8"))

    redacted_values: list[str] = []
    for message in saved["messages"]:
        if message["role"] != Role.ASSISTANT.value:
            continue
        for item in message["reasoning"]:
            if "redacted_content" in item:
                redacted_values.append(item["redacted_content"])

    assert redacted_values == [base64.b64encode(b"chunk-achunk-b").decode("ascii")]
    restored = Session.model_validate(saved)
    _, converted = gateway._convert_messages(restored.messages)
    assistant = next(message for message in converted if message["role"] == "assistant")
    assert assistant["content"][0]["reasoningContent"] == {
        "redactedContent": b"chunk-achunk-b"
    }


def test_unclosed_reasoning_block_is_not_replayed() -> None:
    events: list[dict[str, Any]] = [
        *_reasoning_deltas([
            (0, {"text": "check positions"}),
            (0, {"signature": "sig-only-block"}),
        ]),
        {"messageStop": {"stopReason": "end_turn"}},
    ]
    gateway = BedrockGateway()
    gateway.client = ScriptedBedrockClient([events])
    deltas = list(gateway.stream(Request(
        model="us.anthropic.claude-opus-5",
        messages=[Message(role=Role.USER, content="decide")],
    )))
    assert any(delta.thinking for delta in deltas)
    assert not any(delta.reasoning for delta in deltas)

    sink = TargetSink()
    tool = LocalTool(sink.set_targets)
    gateway.client = ScriptedBedrockClient([events])
    profile = Profile(
        name="AI Trader",
        prompt="trade",
        tools=[tool.name],
        max_iterations=2,
    )
    session = Session(id=uuid4().hex, profile=profile.name, name="partial")
    agent = TaskAgent(
        GatewayEngine(gateway, tool),  # type: ignore[arg-type]
        profile,
        session,
        save=False,
    )
    agent.set_model("us.anthropic.claude-opus-5")
    generator = agent.stream("decide")
    next(generator)
    agent.abort_stream()
    generator.close()

    assert not any(message.reasoning for message in agent.messages)
    _, converted = gateway._convert_messages(agent.messages)
    for message in converted:
        for block in message["content"]:
            assert "reasoningContent" not in block
