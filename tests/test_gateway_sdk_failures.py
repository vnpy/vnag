from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from importlib import import_module
import json
from pathlib import Path
from types import ModuleType
from typing import Any, TYPE_CHECKING

import httpx
import openai
import pytest

from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.local import LocalTool
from vnag.object import Message, Profile, Request, ToolSchema, Usage

if TYPE_CHECKING:
    import httpx2

    from vnag.gateways.gemini_gateway import GeminiGateway


class _SseStream(httpx.SyncByteStream):
    read_error_type: type[Exception] = httpx.ReadError

    def __init__(
        self, events: list[dict[str, Any]], *, disconnect: bool = False, named_events: bool = False,
    ) -> None:
        self.events = events
        self.disconnect = disconnect
        self.named_events = named_events
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for event in self.events:
            if self.named_events:
                yield f"event: {event['type']}\r\n".encode()
            yield f"data: {json.dumps(event)}\r\n\r\n".encode()
        if self.disconnect:
            raise self.read_error_type("合成连接中断")

    def close(self) -> None:
        self.closed = True


def _anthropic_transport(anthropic: ModuleType) -> tuple[ModuleType, type[_SseStream]]:
    if issubclass(anthropic.DefaultHttpxClient, httpx.Client):
        return httpx, _SseStream

    http = import_module("httpx2")

    class _Httpx2SseStream(_SseStream, http.SyncByteStream):
        read_error_type = http.ReadError

    return http, _Httpx2SseStream


@pytest.mark.parametrize("disposition", [
    "failed", "incomplete", "disconnect", "missing_terminal", "completed",
])
def test_responses_sdk_does_not_dispatch_tools_after_failed_stream(
    tmp_path: Path, disposition: str,
) -> None:
    executed: list[int] = []

    def store_value(value: int) -> str:
        executed.append(value)
        return "已保存"

    response: dict[str, Any] = {
        "id": "resp-one", "model": "o4-mini", "object": "response",
        "created_at": 1, "status": "in_progress", "output": [],
    }
    call = {
        "type": "function_call", "id": "item-one", "call_id": "call-one",
        "name": "store_value", "arguments": '{"value":42}', "status": "completed",
    }
    events = [
        {"type": "response.created", "sequence_number": 0, "response": response},
        {"type": "response.output_text.delta", "sequence_number": 1,
         "item_id": "message-one", "output_index": 0, "content_index": 0, "delta": "部分正文", "logprobs": []},
        {"type": "response.output_item.done", "sequence_number": 2, "output_index": 1, "item": call},
    ]
    if disposition == "failed":
        failure = {**response, "status": "failed", "output": [call], "usage": None,
                   "error": {"code": "server_error", "message": "合成服务错误"}}
        events.append({"type": "response.failed", "sequence_number": 3, "response": failure})
    elif disposition == "incomplete":
        partial = {**response, "status": "incomplete", "output": [call],
                   "incomplete_details": {"reason": "max_output_tokens"},
                   "usage": {"input_tokens": 17, "output_tokens": 5, "total_tokens": 22}}
        # 部分兼容端点只在响应体标记不完整，SSE 事件名仍是 completed。
        events.append({"type": "response.completed", "sequence_number": 3, "response": partial})
    elif disposition == "completed":
        done = {**response, "status": "completed", "output": [call],
                "usage": {"input_tokens": 17, "output_tokens": 5, "total_tokens": 22}}
        events.append({"type": "response.completed", "sequence_number": 3, "response": done})
    wire = _SseStream(events, disconnect=disposition == "disconnect")
    requests: list[dict[str, Any]] = []

    def serve(outbound: httpx.Request) -> httpx.Response:
        assert outbound.url.host == "vnag.invalid" and outbound.url.path == "/v1/responses"
        requests.append(json.loads(outbound.content))
        return httpx.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    gateway = OpenaiGateway()
    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as transport:
        gateway.client = openai.OpenAI(
            base_url="https://vnag.invalid/v1", api_key="fixture-only", http_client=transport, max_retries=0,
        )
        with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
            engine.init()
            engine.register_tool(LocalTool(store_value))
            profile = Profile(name="任务", prompt="只执行给定工具", tools=["store_value"], max_iterations=1, max_tokens=50)
            assert engine.add_profile(profile)
            agent = engine.create_agent(profile, save=True)
            agent.set_model("o4-mini")
            with closing(agent.stream("保存结果")) as frames:
                if disposition == "disconnect":
                    assert next(frames).content == "部分正文"
                    # 部分 OpenAI SDK 会将流中断包装为 APIConnectionError。
                    with pytest.raises((httpx.ReadError, openai.APIConnectionError)) as caught:
                        list(frames)
                    error = caught.value
                    cause = error.__cause__ if isinstance(error, openai.APIConnectionError) else error
                    assert isinstance(cause, httpx.ReadError) and str(cause) == "合成连接中断"
                else:
                    deltas = list(frames)
                    call_delta, = [d for d in deltas if d.tool_calls]
                    tool, = call_delta.tool_calls or []
                    assert (tool.id, tool.name, tool.arguments) == ("call-one", "store_value", {"value": 42})
                    if disposition in {"failed", "missing_terminal"}:
                        error, = [d for d in deltas if d.event == DeltaEvent.ERROR]
                        assert error.finish_reason == FinishReason.ERROR and error.usage is None
                        expected_error = "server_error" if disposition == "failed" else "终态"
                        assert expected_error in error.payload["message"]
                    else:
                        terminal, = [d for d in deltas if d.usage is not None]
                        expected_reason = FinishReason.LENGTH if disposition == "incomplete" else FinishReason.TOOL_CALLS
                        assert terminal.finish_reason == expected_reason
                        assert terminal.usage == Usage(input_tokens=17, output_tokens=5)
            saved = engine.export_session(agent.id)
            assert [m.content for m in saved.messages if m.role == Role.ASSISTANT] == ["部分正文"]
            calls = [c.id for m in saved.messages for c in m.tool_calls]
            results = [r for m in saved.messages for r in m.tool_results]
            if disposition == "incomplete":
                assert calls == ["call-one"]
                result, = results
                assert result.id == "call-one" and result.is_error and "截断" in result.content
            elif disposition == "completed":
                assert calls == ["call-one"]
                result, = results
                assert result.id == "call-one" and not result.is_error and result.content == "已保存"
            else:
                assert calls == [] and results == []
            assert not engine.pending_calls(agent.id)
    expected_executed = [42] if disposition == "completed" else []
    assert wire.closed and executed == expected_executed and len(requests) == 1
    assert requests[0]["stream"] and requests[0]["tools"][0]["name"] == "store_value"


@pytest.fixture
def make_gemini(monkeypatch: pytest.MonkeyPatch) -> Callable[[httpx.Client], "GeminiGateway"]:
    def create(transport: httpx.Client) -> "GeminiGateway":
        genai = pytest.importorskip("google.genai")
        from vnag.gateways import gemini_gateway

        client_type = genai.Client
        def make_client(*, api_key: str, http_options: Any) -> Any:
            options = http_options.model_copy(update={"httpx_client": transport, "base_url": "https://vnag.invalid"})
            return client_type(api_key=api_key, http_options=options)

        monkeypatch.setattr(gemini_gateway.genai, "Client", make_client)
        gateway = gemini_gateway.GeminiGateway()
        assert gateway.init({"api_key": "fixture-only"})
        return gateway

    return create


def test_gemini_sdk_fallback_drops_thinking_config_and_counts_usage_once(
    make_gemini: Callable[[httpx.Client], "GeminiGateway"],
) -> None:
    requests: list[dict[str, Any]] = []
    wire = _SseStream([
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "合成"}]}}],
         "usageMetadata": {"promptTokenCount": 17, "candidatesTokenCount": 2}},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "正文"}]}, "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": 17, "cachedContentTokenCount": 5, "candidatesTokenCount": 4}},
    ])

    def serve(outbound: httpx.Request) -> httpx.Response:
        assert outbound.url.host == "vnag.invalid"
        assert outbound.url.path == "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
        requests.append(json.loads(outbound.content))
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {
                "code": 400, "status": "INVALID_ARGUMENT", "message": "unsupported thinking config",
            }})
        assert len(requests) == 2
        return httpx.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as transport:
        gateway = make_gemini(transport)
        frames = list(gateway.stream(Request(
            model="gemini-2.5-pro", messages=[Message(role=Role.USER, content="返回正文")],
            max_tokens=50, reasoning_effort="high",
        )))
    first, second = requests
    initial = first["generationConfig"].pop("thinkingConfig")
    assert initial["thinking_budget"] == 24576
    assert second == first
    assert "".join(frame.content or "" for frame in frames) == "合成正文"
    assert [frame.finish_reason for frame in frames if frame.finish_reason] == [FinishReason.STOP]
    assert [frame.usage for frame in frames if frame.usage] == [Usage(
        input_tokens=12, cache_read_tokens=5, output_tokens=4,
    )]
    assert wire.closed


def test_gemini_sdk_read_error_after_first_text_is_not_replayed(
    make_gemini: Callable[[httpx.Client], "GeminiGateway"],
) -> None:
    requests: list[httpx.Request] = []
    wire = _SseStream([
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "已交付正文"}]}}]},
    ], disconnect=True)

    def serve(outbound: httpx.Request) -> httpx.Response:
        assert outbound.url.host == "vnag.invalid"
        requests.append(outbound)
        assert len(requests) == 1
        return httpx.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as transport:
        gateway = make_gemini(transport)
        with closing(gateway.stream(Request(
            model="gemini-2.5-pro", messages=[Message(role=Role.USER, content="返回正文")],
            max_tokens=50, reasoning_effort="high",
        ))) as frames:
            first = next(frames)
            assert first.content == "已交付正文" and first.finish_reason is None
            with pytest.raises(httpx.ReadError, match="合成连接中断"):
                next(frames)
    assert "thinkingConfig" in json.loads(requests[0].content)["generationConfig"]


def test_gemini_sdk_without_thinking_config_preserves_service_error(
    make_gemini: Callable[[httpx.Client], "GeminiGateway"],
) -> None:
    genai = pytest.importorskip("google.genai")
    requests: list[dict[str, Any]] = []

    def serve(outbound: httpx.Request) -> httpx.Response:
        assert outbound.url.host == "vnag.invalid"
        requests.append(json.loads(outbound.content))
        return httpx.Response(400, json={"error": {
            "code": 400, "status": "INVALID_ARGUMENT", "message": "invalid synthetic request",
        }})

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as transport:
        gateway = make_gemini(transport)
        with pytest.raises(genai.errors.ClientError, match="invalid synthetic request"):
            list(gateway.stream(Request(
                model="gemini-2.5-pro", messages=[Message(role=Role.USER, content="返回正文")],
                max_tokens=50, reasoning_effort="off",
            )))
    sent, = requests
    assert sent["generationConfig"] == {"maxOutputTokens": 50}


def test_anthropic_sdk_usage_and_reasoning_survive_interleaved_blocks() -> None:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    http, sse_stream = _anthropic_transport(anthropic)
    wire = sse_stream([
        {"type": "message_start", "message": {
            "type": "message", "id": "test-message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 13, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9,
                      "output_tokens": 1},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "thinking", "thinking": "前段", "signature": "初始签名",
        }},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "正文"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "后段"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "尾部"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 11}},
        {"type": "message_stop"},
    ], named_events=True)

    def serve(outbound: "httpx.Request | httpx2.Request") -> "httpx.Response | httpx2.Response":
        assert outbound.url.host == "vnag.invalid" and outbound.url.path == "/v1/messages"
        return http.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    gateway = AnthropicGateway()
    with anthropic.DefaultHttpxClient(transport=http.MockTransport(serve), trust_env=False) as transport:
        gateway.client = anthropic.Anthropic(
            base_url="https://vnag.invalid", api_key="fixture-only", http_client=transport, max_retries=0,
        )
        frames = list(gateway.stream(Request(
            model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="返回正文")],
            max_tokens=128, reasoning_effort="off",
        )))
    assert wire.closed
    assert "".join(frame.content or "" for frame in frames) == "正文"
    assert "".join(frame.thinking or "" for frame in frames) == "前段后段"
    assert [item for frame in frames for item in frame.reasoning or []] == [
        {"index": 0, "type": "thinking", "thinking": "前段后段", "signature": "初始签名尾部"},
    ]
    assert [frame.finish_reason for frame in frames if frame.finish_reason] == [FinishReason.STOP]
    assert [frame.usage for frame in frames if frame.usage] == [Usage(
        input_tokens=13, cache_read_tokens=7, cache_write_tokens=9, output_tokens=11,
    )]


@pytest.mark.parametrize("provider", ["gemini", "ollama"])
@pytest.mark.parametrize("ending", ["stop", "length", "separate_length"])
def test_sdk_tool_dispatch_respects_length_limit(
    tmp_path: Path, provider: str, ending: str, make_gemini: Callable[[httpx.Client], "GeminiGateway"],
) -> None:
    executed: list[int] = []
    requests: list[httpx.Request] = []

    def store_value(value: int) -> str:
        executed.append(value)
        return "已保存"

    def serve(outbound: httpx.Request) -> httpx.Response:
        requests.append(outbound)
        assert outbound.url.host == "vnag.invalid"
        if provider == "gemini":
            call = {"id": "test-call", "name": "store_value", "args": {"value": 42}}
            candidate = {"content": {"role": "model", "parts": [{"functionCall": call}]}}
            terminal = {"finishReason": "STOP" if ending == "stop" else "MAX_TOKENS"}
            usage = {"promptTokenCount": 17, "candidatesTokenCount": 5}
            if "streamGenerateContent" in outbound.url.path:
                candidates = [candidate, terminal] if ending == "separate_length" else [{**candidate, **terminal}]
                stream = _SseStream([{"candidates": [item], "usageMetadata": usage} for item in candidates])
                return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})
            assert outbound.url.path.endswith(":generateContent")
            return httpx.Response(200, json={"candidates": [{**candidate, **terminal}], "usageMetadata": usage})

        assert outbound.url.path == "/api/chat"
        payload = json.loads(outbound.content)
        message = {"role": "assistant", "content": ""}
        function = {"name": "store_value", "arguments": {"value": 42}}
        head = {"model": "gpt-oss:20b", "message": {**message, "tool_calls": [{"function": function}]}}
        tail = {
            "done": True, "done_reason": "stop" if ending == "stop" else "length",
            "prompt_eval_count": 17, "eval_count": 5,
        }
        if not payload["stream"]:
            return httpx.Response(200, json={**head, **tail})
        chunks = (
            [{**head, "done": False}, {"model": "gpt-oss:20b", "message": message, **tail}]
            if ending == "separate_length" else [{**head, **tail}]
        )
        return httpx.Response(200, content="".join(json.dumps(chunk) + "\n" for chunk in chunks))

    gateway: BaseGateway
    with ExitStack() as stack:
        mock = httpx.MockTransport(serve)
        if provider == "gemini":
            transport = stack.enter_context(httpx.Client(transport=mock, trust_env=False))
            gateway = make_gemini(transport)
            model = "gemini-2.5-pro"
        else:
            ollama = pytest.importorskip("ollama")
            from vnag.gateways.ollama_gateway import OllamaGateway

            gateway = OllamaGateway()
            gateway.client = stack.enter_context(ollama.Client(host="https://vnag.invalid", transport=mock, trust_env=False))
            model = "gpt-oss:20b"
        with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
            engine.init()
            engine.register_tool(LocalTool(store_value))
            profile = Profile(name="任务", prompt="保存一条记录", tools=["store_value"], max_iterations=1, max_tokens=50)
            assert engine.add_profile(profile)
            agent = engine.create_agent(profile, save=True)
            agent.set_model(model)
            deltas = list(agent.stream("保存结果"))
            saved = engine.export_session(agent.id)
            invoked = gateway.invoke(Request(
                model=model, messages=[Message(role=Role.USER, content="保存结果")],
                tool_schemas=[ToolSchema(name="store_value", description="保存", parameters={"type": "object"})],
                max_tokens=50, reasoning_effort="off",
            ))
    streamed, direct = requests
    if provider == "gemini":
        assert streamed.url.path.endswith(":streamGenerateContent")
        assert direct.url.path.endswith(":generateContent")
    else:
        assert json.loads(streamed.content)["stream"] is True
        assert json.loads(direct.content)["stream"] is False
    reasons = [delta.finish_reason for delta in deltas if delta.finish_reason]
    calls = [c for m in saved.messages for c in m.tool_calls]
    results = [r for m in saved.messages for r in m.tool_results]
    assert invoked.message is not None
    direct_call, = invoked.message.tool_calls
    streamed_call, = calls
    result, = results
    assert (direct_call.name, direct_call.arguments) == (streamed_call.name, streamed_call.arguments) == (
        "store_value", {"value": 42},
    )
    assert result.id == streamed_call.id and result.name == streamed_call.name
    assert invoked.usage == Usage(input_tokens=17, output_tokens=5)
    assert [delta.usage for delta in deltas if delta.usage] == [invoked.usage]
    if ending == "stop":
        assert executed == [42] and not result.is_error
        assert reasons == [invoked.finish_reason] == [FinishReason.TOOL_CALLS]
    else:
        assert not executed and result.is_error and "截断" in result.content
        assert reasons == [invoked.finish_reason] == [FinishReason.LENGTH]


def _bedrock_event(event_type: str, payload: dict[str, Any], *, exception: bool = False) -> bytes:
    from struct import pack
    from zlib import crc32

    header_values = {
        ":message-type": "exception" if exception else "event",
        ":exception-type" if exception else ":event-type": event_type,
        ":content-type": "application/json",
    }
    headers = b"".join(
        pack(">B", len(name)) + name.encode("ascii") + pack(">BH", 7, len(value)) + value.encode("ascii")
        for name, value in header_values.items()
    )
    body = json.dumps(payload).encode("utf-8")
    prelude = pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + pack(">I", crc32(prelude)) + headers + body
    return message + pack(">I", crc32(message))


class _BedrockEventBody:
    def __init__(self, packets: list[bytes]) -> None:
        self.body = b"".join(packets)

    def stream(self) -> Iterator[bytes]:
        # HTTP 块边界与事件边界独立，验证真实 SDK 能从多个块拼出事件。
        for start in range(0, len(self.body), 37):
            yield self.body[start : start + 37]

    def close(self) -> None:
        self.body = b""


def _bedrock_test_packets(ending: str) -> list[bytes]:
    packets = [
        _bedrock_event("messageStart", {"role": "assistant"}),
        _bedrock_event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "已交付正文"}}),
        _bedrock_event("contentBlockStop", {"contentBlockIndex": 0}),
    ]

    def start(index: int, call_id: str, name: str) -> bytes:
        return _bedrock_event("contentBlockStart", {"contentBlockIndex": index, "start": {
            "toolUse": {"toolUseId": call_id, "name": name},
        }})

    def argument(part: str) -> bytes:
        return _bedrock_event("contentBlockDelta", {"contentBlockIndex": 1, "delta": {
            "toolUse": {"input": part},
        }})

    packets.extend([start(2, "call-empty", "mark"), start(1, "call-number", "store_value"), argument('{"value":')])
    if ending == "service_error":
        return [*packets, _bedrock_event("throttlingException", {"message": "合成服务限流"}, exception=True)]
    if ending == "tool_use":
        packets.extend([argument("42}"), _bedrock_event("contentBlockStop", {"contentBlockIndex": 1})])
    return [
        *packets,
        _bedrock_event("contentBlockStop", {"contentBlockIndex": 2}),
        _bedrock_event("messageStop", {"stopReason": ending}),
        _bedrock_event("metadata", {
            "usage": {"inputTokens": 13, "outputTokens": 11, "totalTokens": 24,
                      "cacheReadInputTokens": 7, "cacheWriteInputTokens": 9},
            "metrics": {"latencyMs": 1},
        }),
    ]


@pytest.mark.parametrize("ending", ["tool_use", "max_tokens", "service_error"])
def test_bedrock_sdk_binary_events_keep_batch_terminal_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    boto3 = pytest.importorskip("boto3")
    awsrequest = pytest.importorskip("botocore.awsrequest")
    config_mod = pytest.importorskip("botocore.config")
    exceptions = pytest.importorskip("botocore.exceptions")
    from vnag.gateways.bedrock_gateway import BedrockGateway

    for key in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_DATA_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    session = boto3.Session(aws_access_key_id="fixture-only", aws_secret_access_key="fixture-only")
    requests: list[dict[str, Any]] = []

    def serve(request: Any, **kwargs: Any) -> Any:
        assert request.url.endswith("/model/anthropic.claude-sonnet-4-6/converse-stream")
        requests.append(json.loads(request.body))
        return awsrequest.AWSResponse(request.url, 200, {
            "content-type": "application/vnd.amazon.eventstream", "x-amzn-requestid": "test-request",
        }, _BedrockEventBody(_bedrock_test_packets(ending)))

    def reject_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Bedrock 测试仅接受本地模拟的 Event Stream 响应")

    with closing(session.client(
        "bedrock-runtime", region_name="us-east-1", endpoint_url="https://vnag.invalid",
        config=config_mod.Config(proxies={}, retries={"total_max_attempts": 1}),
    )) as client:
        client.meta.events.register("before-send.bedrock-runtime.ConverseStream", serve)
        monkeypatch.setattr(client._endpoint.http_session, "send", reject_network)
        gateway = BedrockGateway()
        gateway.client = client
        executed: list[int | str] = []

        def store_value(value: int) -> str:
            executed.append(value)
            return "数值已记录"

        def mark() -> str:
            executed.append("mark")
            return "标记已记录"

        with closing(AgentEngine(gateway, home_dir=tmp_path / "engine", mcp_configs={})) as engine:
            engine.init()
            for fn in (store_value, mark):
                engine.register_tool(LocalTool(fn, description="记录测试值"))
            profile = Profile(name="合成任务", prompt="保存数据", tools=["store_value", "mark"], max_iterations=1, max_tokens=50)
            assert engine.add_profile(profile)
            agent = engine.create_agent(profile, save=True)
            agent.set_model("anthropic.claude-sonnet-4-6")
            with closing(agent.stream("保存结果")) as frames:
                first = next(frames)
                assert first.id == "test-request" and first.content == "已交付正文"
                if ending == "service_error":
                    with pytest.raises(exceptions.EventStreamError, match="合成服务限流") as error:
                        list(frames)
                    assert error.value.response["Error"]["Code"] == "throttlingException"
                    assert error.value.operation_name == "ConverseStream"
                    deltas = []
                else:
                    deltas = list(frames)
            saved = engine.export_session(agent.id)
            assert [m.content for m in saved.messages if m.role == Role.ASSISTANT] == ["已交付正文"]
            calls = [c for m in saved.messages for c in m.tool_calls]
            results = [r for m in saved.messages for r in m.tool_results]
            assert not engine.pending_calls(agent.id)

    sent, = requests
    assert sent["inferenceConfig"]["maxTokens"] == 50
    assert {t["toolSpec"]["name"] for t in sent["toolConfig"]["tools"]} == {"mark", "store_value"}
    if ending == "service_error":
        assert not calls and not results and not executed
        return
    assert [c.id for c in calls] == [r.id for r in results] == ["call-number", "call-empty"]
    assert [d.usage for d in deltas if d.usage] == [Usage(
        input_tokens=13, cache_read_tokens=7, cache_write_tokens=9, output_tokens=11,
    )]
    if ending == "max_tokens":
        assert [d.finish_reason for d in deltas if d.finish_reason] == [FinishReason.LENGTH]
        assert all(r.is_error and "截断" in r.content for r in results)
        assert not executed
    else:
        assert [d.finish_reason for d in deltas if d.finish_reason] == [FinishReason.TOOL_CALLS]
        assert [c.arguments for c in calls] == [{"value": 42}, {}]
        assert not any(r.is_error for r in results)
        assert executed == [42, "mark"]


@pytest.mark.parametrize("stop_reason", ["tool_use", "end_turn", "max_tokens"])
def test_anthropic_sdk_tool_fragments_preserve_pairing_and_raw_terminal(
    stop_reason: str,
) -> None:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    http, sse_stream = _anthropic_transport(anthropic)

    def start(index: int, call_id: str) -> dict[str, Any]:
        return {"type": "content_block_start", "index": index, "content_block": {
            "type": "tool_use", "id": call_id, "name": "store_value", "input": {},
        }}

    def argument(index: int, chunk: str) -> dict[str, Any]:
        return {"type": "content_block_delta", "index": index, "delta": {
            "type": "input_json_delta", "partial_json": chunk,
        }}

    stream = sse_stream([
        {"type": "message_start", "message": {
            "type": "message", "id": "test-message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 13, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9,
                      "output_tokens": 1},
        }},
        start(1, "call-one"),
        argument(1, '{"value":'),
        start(2, "call-two"),
        argument(2, '{"value":42}'),
        {"type": "content_block_stop", "index": 2},
        argument(99, "未知内容块的孤立分片"),
        argument(1, "17}" if stop_reason != "max_tokens" else "17"),
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 11}},
        {"type": "message_stop"},
    ], named_events=True)

    def serve(outbound: "httpx.Request | httpx2.Request") -> "httpx.Response | httpx2.Response":
        assert outbound.url.host == "vnag.invalid" and outbound.url.path == "/v1/messages"
        return http.Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    gateway = AnthropicGateway()
    with anthropic.DefaultHttpxClient(transport=http.MockTransport(serve), trust_env=False) as transport:
        gateway.client = anthropic.Anthropic(
            base_url="https://vnag.invalid", api_key="fixture-only", http_client=transport, max_retries=0,
        )
        final, = gateway.stream(Request(
            model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="记录合成数据")],
            max_tokens=50, reasoning_effort="off",
        ))
    assert stream.closed and final.id == "test-message"
    assert final.usage == Usage(input_tokens=13, cache_read_tokens=7, cache_write_tokens=9, output_tokens=11)
    assert final.tool_calls is not None
    first, second = final.tool_calls
    assert (first.id, first.name) == ("call-one", "store_value")
    assert (second.id, second.name, second.arguments, second.parse_error) == (
        "call-two", "store_value", {"value": 42}, None,
    )
    if stop_reason == "max_tokens":
        assert final.finish_reason == FinishReason.LENGTH
        assert first.arguments == {} and first.raw_arguments == '{"value":17' and first.parse_error
    else:
        assert final.finish_reason == FinishReason.TOOL_CALLS
        assert first.arguments == {"value": 17} and first.parse_error is None


@pytest.mark.parametrize("ending", ["cumulative", "single", "natural_end"])
def test_anthropic_cumulative_usage_matches_final_sdk_message(tmp_path: Path, ending: str) -> None:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    http, sse_stream = _anthropic_transport(anthropic)
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {
            "type": "message", "id": "test-message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 13, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9,
                      "output_tokens": 1},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "合成正文"}},
        {"type": "content_block_stop", "index": 0},
    ]
    if ending == "cumulative":
        events.extend([
            {"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"output_tokens": 3}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 11}},
            {"type": "message_stop"},
        ])
    else:
        events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 11}})
        if ending == "single":
            events.append({"type": "message_stop"})
    requests: list[httpx.Request | httpx2.Request] = []
    expected = Usage(input_tokens=13, cache_read_tokens=7, cache_write_tokens=9, output_tokens=11)

    def serve(outbound: "httpx.Request | httpx2.Request") -> "httpx.Response | httpx2.Response":
        assert outbound.url.host == "vnag.invalid" and outbound.url.path == "/v1/messages"
        requests.append(outbound)
        body = json.loads(outbound.content)
        if body.get("stream"):
            return http.Response(
                200, stream=sse_stream(events, named_events=True), headers={"content-type": "text/event-stream"},
            )
        return http.Response(200, json={
            "id": "test-message", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "合成正文"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 13, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9,
                      "output_tokens": 11},
        })

    gateway = AnthropicGateway()
    with anthropic.DefaultHttpxClient(transport=http.MockTransport(serve), trust_env=False) as transport:
        client = anthropic.Anthropic(
            base_url="https://vnag.invalid", api_key="fixture-only", http_client=transport, max_retries=0,
        )
        with client.messages.stream(
            model="claude-sonnet-4-6", max_tokens=50, messages=[{"role": "user", "content": "返回正文"}],
        ) as stream:
            sdk = stream.get_final_message().usage
        assert (sdk.input_tokens, sdk.cache_read_input_tokens, sdk.cache_creation_input_tokens, sdk.output_tokens) == (
            13, 7, 9, 11,
        )

        gateway.client = client
        frames = list(gateway.stream(Request(
            model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="返回正文")],
            max_tokens=50, reasoning_effort="off",
        )))
        invoked = gateway.invoke(Request(
            model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="返回正文")],
            max_tokens=50, reasoning_effort="off",
        ))
        with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
            engine.init()
            agent = engine.create_agent(Profile(name="任务", prompt="返回正文", tools=[]), save=True)
            agent.set_model("claude-sonnet-4-6")
            response = agent.invoke("返回正文")
            saved = engine.export_session(agent.id).messages[-1]

    assert len(requests) == 4 and response.finish_reason == FinishReason.STOP
    assert response.content == saved.content == invoked.content == "合成正文"
    assert saved.usage == response.usage == expected
    assert invoked.usage == expected and invoked.finish_reason == FinishReason.STOP
    assert [frame.usage for frame in frames if frame.usage] == [expected]
    assert [frame.finish_reason for frame in frames if frame.finish_reason] == [FinishReason.STOP]


def test_anthropic_cumulative_message_delta_keeps_final_tools() -> None:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    http, sse_stream = _anthropic_transport(anthropic)
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {
            "type": "message", "id": "test-message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 13, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9,
                      "output_tokens": 1},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "call-one", "name": "store_value", "input": {},
        }},
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": '{"value":42}',
        }},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"output_tokens": 3}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 11}},
        {"type": "message_stop"},
    ]

    # 完整终止事件之后的传输层断开不能推翻已完成的响应。
    wire = sse_stream(events, named_events=True, disconnect=True)

    def serve(outbound: "httpx.Request | httpx2.Request") -> "httpx.Response | httpx2.Response":
        assert outbound.url.host == "vnag.invalid" and outbound.url.path == "/v1/messages"
        return http.Response(200, stream=wire, headers={"content-type": "text/event-stream"})

    gateway = AnthropicGateway()
    with anthropic.DefaultHttpxClient(transport=http.MockTransport(serve), trust_env=False) as transport:
        gateway.client = anthropic.Anthropic(
            base_url="https://vnag.invalid", api_key="fixture-only", http_client=transport, max_retries=0,
        )
        final, = gateway.stream(Request(
            model="claude-sonnet-4-6", messages=[Message(role=Role.USER, content="记录合成数据")],
            max_tokens=50, reasoning_effort="off",
        ))
    assert wire.closed
    assert final.finish_reason == FinishReason.TOOL_CALLS
    assert final.usage == Usage(input_tokens=13, cache_read_tokens=7, cache_write_tokens=9, output_tokens=11)
    call, = final.tool_calls or []
    assert (call.id, call.name, call.arguments) == ("call-one", "store_value", {"value": 42})
