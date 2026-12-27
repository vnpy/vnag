import base64
import json
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from vnag.constant import FinishReason, Role
from vnag.gateways import openai_gateway
from vnag.object import Message, Request, ToolResult, ToolSchema


def _wire_cases() -> tuple[list[Message], list[ToolSchema]]:
    return [
        Message(role=Role.SYSTEM, content="只执行 echo"),
        Message(role=Role.USER, content="合成测试"),
    ], [ToolSchema(name="echo", description="回声", parameters={"type": "object"})]


def test_responses_sdk_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    response: dict[str, Any] = {
        "id": "resp-test",
        "model": "o4-mini",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
        "output": [],
    }
    function_call = {
        "id": "fc-test", "type": "function_call", "status": "completed",
        "call_id": "call-test", "name": "echo", "arguments": '{"number":42}',
    }

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "vnag.invalid"
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            model = {"id": "o4-mini", "object": "model", "created": 1, "owned_by": "fixture"}
            return httpx.Response(200, json={"object": "list", "data": [model]})
        assert request.method == "POST"
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        seen.append(body)
        if body.get("stream"):
            events = [
                {"type": "response.created", "response": {**response, "status": "in_progress"}},
                {"type": "response.reasoning_summary_text.delta", "item_id": "rs-test", "delta": "合成"},
                {"type": "response.reasoning_text.delta", "item_id": "rs-test", "delta": "忽略"},
                {"type": "response.output_item.done", "item": function_call},
                {"type": "response.completed", "response": {**response, "output": [function_call]}},
            ]
            wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)
        return httpx.Response(200, json={**response, "output": [
            {"id": "msg-test", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "annotations": [], "text": "完成"}]},
        ]})

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http_client:
        def make_client(**settings: Any) -> openai.OpenAI:
            settings["http_client"] = http_client
            return openai.OpenAI(**settings)

        monkeypatch.setattr(openai_gateway, "OpenAI", make_client)
        gateway = openai_gateway.OpenaiGateway()
        assert gateway.init({"base_url": "https://vnag.invalid/v1", "api_key": "test-only"})
        assert any(model.id == "o4-mini" for model in gateway.list_models())
        messages, schemas = _wire_cases()
        request = Request(model="o4-mini", messages=messages, tool_schemas=schemas, reasoning_effort="high")
        frames = list(gateway.stream(request))
        (call,) = [call for frame in frames for call in (frame.tool_calls or [])]
        assert (call.id, call.arguments) == ("call-test", {"number": 42})
        assert "".join(frame.thinking or "" for frame in frames) == "合成"
        assert frames[-1].finish_reason == FinishReason.TOOL_CALLS
        assert frames[-1].usage and frames[-1].usage.total_input_tokens == 10

        messages.extend([
            Message(role=Role.ASSISTANT, thinking="合成", tool_calls=[call]),
            Message(role=Role.USER, tool_results=[ToolResult(id=call.id, name=call.name, content="42")]),
        ])
        answer = gateway.invoke(request.model_copy(update={"messages": messages, "reasoning_effort": "off"}))
        assert (answer.content, answer.finish_reason, answer.usage.output_tokens) == ("完成", FinishReason.STOP, 4)
    request_stream, request_invoke = seen
    assert request_stream["instructions"] == "只执行 echo"
    assert request_stream["reasoning"] == {"effort": "high", "summary": "detailed"}
    assert "reasoning" not in request_invoke
    replay = request_invoke["input"][-2]
    assert (replay["type"], replay["call_id"], replay["name"]) == ("function_call", "call-test", "echo")
    assert json.loads(replay["arguments"]) == {"number": 42}
    assert request_invoke["input"][-1] == {"type": "function_call_output", "call_id": "call-test", "output": "42"}


def test_ollama_sdk_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = pytest.importorskip("ollama")
    from vnag.gateways import ollama_gateway

    seen: list[dict[str, Any]] = []
    model = "gpt-oss:20b"

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "vnag.invalid"
        if request.method == "GET":
            assert request.url.path == "/api/tags"
            return httpx.Response(200, json={"models": [{"model": model}]})
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        seen.append(body)
        end = {"model": model, "done": True, "done_reason": "stop", "eval_count": 4, "prompt_eval_count": 10}
        if body["stream"]:
            chunks = [
                {"model": model, "done": False, "message": {"role": "assistant", "thinking": "合成", "content": ""}},
                {**end, "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "echo", "arguments": {"number": 42}}},
                ]}},
            ]
            return httpx.Response(200, content="".join(f"{json.dumps(chunk)}\n" for chunk in chunks))
        return httpx.Response(200, json={**end, "message": {"role": "assistant", "content": "完成"}})

    def make_client(**settings: Any) -> Any:
        return ollama.Client(**settings, transport=httpx.MockTransport(serve), trust_env=False)

    monkeypatch.setattr(ollama_gateway, "Client", make_client)
    gateway = ollama_gateway.OllamaGateway()
    assert gateway.init({"host": "http://vnag.invalid:11434"})
    assert [entry.id for entry in gateway.list_models()] == [model]
    messages, schemas = _wire_cases()
    request = Request(model=model, messages=messages, tool_schemas=schemas, reasoning_effort="high")
    frames = list(gateway.stream(request))
    assert frames[0].thinking == "合成"
    (call,) = frames[-1].tool_calls or []
    assert call.arguments == {"number": 42}
    assert frames[-1].finish_reason == FinishReason.TOOL_CALLS
    assert frames[-1].usage and frames[-1].usage.total_input_tokens == 10
    messages.extend([
        Message(role=Role.ASSISTANT, thinking="合成", tool_calls=[call]),
        Message(role=Role.USER, tool_results=[ToolResult(id=call.id, name=call.name, content="42")]),
    ])
    answer = gateway.invoke(request.model_copy(update={"messages": messages, "reasoning_effort": "off"}))
    assert (answer.content, answer.finish_reason, answer.usage.output_tokens) == ("完成", FinishReason.STOP, 4)
    request_stream, request_invoke = seen
    assert request_stream["think"] == "high"
    assert request_invoke["think"] is False
    assistant = request_invoke["messages"][-2]
    assert (assistant["role"], assistant["thinking"]) == ("assistant", "合成")
    (replay,) = assistant["tool_calls"]
    assert replay["function"] == {"name": "echo", "arguments": {"number": 42}}
    assert request_invoke["messages"][-1] == {"role": "tool", "content": "42", "tool_name": "echo"}


def test_gemini_sdk_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    genai = pytest.importorskip("google.genai")
    from vnag.gateways import gemini_gateway

    seen: list[dict[str, Any]] = []
    model = "gemini-2.5-pro"
    signature = base64.b64encode(b"fixture-signature").decode("ascii")
    usage = {"promptTokenCount": 13, "candidatesTokenCount": 4, "totalTokenCount": 17}
    function_part = {
        "functionCall": {"id": "test-call", "name": "echo", "args": {"number": 42}},
        "thoughtSignature": signature,
    }

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "vnag.invalid"
        if request.method == "GET":
            assert request.url.path == "/v1beta/models"
            return httpx.Response(200, json={"models": [
                {"name": f"models/{model}", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/test-embedding", "supportedGenerationMethods": ["embedContent"]},
            ]})
        assert request.method == "POST"
        seen.append(json.loads(request.content))
        if request.url.path == f"/v1beta/models/{model}:streamGenerateContent":
            chunks = [
                {"candidates": [{"content": {"role": "model", "parts": [{"text": "合成", "thought": True}]}}]},
                {"candidates": [{"content": {"role": "model", "parts": [function_part]}, "finishReason": "STOP"}],
                 "usageMetadata": usage},
            ]
            wire = "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)
        assert request.url.path == f"/v1beta/models/{model}:generateContent"
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "完成"}]}, "finishReason": "STOP"}],
            "usageMetadata": usage,
        })

    original_client = genai.Client
    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http_client:
        def make_client(*, api_key: str, http_options: Any) -> Any:
            options = http_options.model_copy(update={"httpx_client": http_client, "base_url": "https://vnag.invalid"})
            return original_client(api_key=api_key, http_options=options)

        monkeypatch.setattr(gemini_gateway.genai, "Client", make_client)
        gateway = gemini_gateway.GeminiGateway()
        assert gateway.init({"api_key": "test-only"})
        assert [entry.id for entry in gateway.list_models()] == [model]
        request = Request(
            model=model,
            messages=[Message(role=Role.USER, content="合成测试")],
            tool_schemas=[ToolSchema(name="echo", description="回声", parameters={"type": "object"})],
            reasoning_effort="high",
        )
        frames = list(gateway.stream(request))
        (call,) = [call for frame in frames for call in (frame.tool_calls or [])]
        assert (call.id, call.arguments) == ("test-call", {"number": 42})
        assert "".join(frame.thinking or "" for frame in frames) == "合成"
        assert frames[-1].finish_reason == FinishReason.TOOL_CALLS
        assistant = Message(
            role=Role.ASSISTANT, thinking="合成", tool_calls=[call],
            reasoning=[detail for frame in frames for detail in (frame.reasoning or [])],
        )
        result = Message(role=Role.USER, tool_results=[ToolResult(id=call.id, name=call.name, content="42")])
        answer = gateway.invoke(request.model_copy(update={"messages": [*request.messages, assistant, result]}))
        assert (answer.content, answer.finish_reason, answer.usage.output_tokens) == ("完成", FinishReason.STOP, 4)
    request_stream, request_invoke = seen
    assert request_stream["generationConfig"]["thinkingConfig"] == {"include_thoughts": True, "thinking_budget": 24576}
    assert request_invoke["contents"][-2]["parts"] == [function_part]
    response = request_invoke["contents"][-1]["parts"][0]["functionResponse"]
    assert (response["name"], response["response"]) == ("echo", {"result": "42"})


def test_bedrock_real_sdk_catalog_and_converse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    boto3 = pytest.importorskip("boto3")
    stubber = pytest.importorskip("botocore.stub").Stubber
    from vnag.gateways.bedrock_gateway import BedrockGateway

    # 独立会话禁用真实凭据发现与实例元数据请求。
    session = boto3.Session(aws_access_key_id="offline", aws_secret_access_key="offline")
    monkeypatch.setattr(boto3, "client", session.client)
    gateway = BedrockGateway()
    assert gateway.init({"region_name": "us-east-1"})
    model_id = "anthropic.claude-sonnet-4-6"
    active = {
        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6",
        "modelId": model_id,
        "providerName": "Anthropic",
        "modelLifecycle": {"status": "ACTIVE"},
    }
    retired = {
        **active,
        "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/synthetic.legacy",
        "modelId": "synthetic.legacy",
        "modelLifecycle": {"status": "LEGACY"},
    }
    with stubber(gateway.meta_client) as listing:
        listing.add_response("list_foundation_models", {"modelSummaries": [active, retired]}, {"byOutputModality": "TEXT"})
        listing.add_client_error("list_foundation_models", service_error_code="AccessDeniedException")
        assert [(entry.id, entry.provider) for entry in gateway.list_models()] == [(model_id, "anthropic")]
        assert gateway.list_models() == []
        listing.assert_no_pending_responses()

    schema = ToolSchema(name="echo", description="回声", parameters={"type": "object"})
    user = Message(role=Role.USER, content="合成测试")
    request = Request(model=model_id, messages=[user], tool_schemas=[schema], reasoning_effort="high")
    usage = {"inputTokens": 10, "outputTokens": 4, "totalTokens": 14}
    first: dict[str, Any] = {
        "output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"reasoningText": {"text": "合成", "signature": "fixture-signature"}}},
            {"toolUse": {"toolUseId": "test-call", "name": "echo", "input": {"number": 42}}},
        ]}},
        "stopReason": "tool_use",
        "usage": usage,
        "metrics": {"latencyMs": 1},
    }
    final = {
        "output": {"message": {"role": "assistant", "content": [{"text": "完成"}]}},
        "stopReason": "end_turn",
        "usage": usage,
        "metrics": {"latencyMs": 1},
    }
    expected: dict[str, Any] = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": "合成测试"}]}],
        "toolConfig": {"tools": [{"toolSpec": {
            "name": "echo", "description": "回声", "inputSchema": {"json": {"type": "object"}},
        }}]},
        "additionalModelRequestFields": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
    }

    with stubber(gateway.client) as runtime:
        runtime.add_response("converse", first, expected)
        reply = gateway.invoke(request)
        assert reply.finish_reason == FinishReason.TOOL_CALLS
        assert reply.thinking == "合成"
        assert reply.message is not None
        (call,) = reply.message.tool_calls
        assert (call.id, call.arguments) == ("test-call", {"number": 42})
        result = Message(role=Role.USER, tool_results=[ToolResult(id=call.id, name=call.name, content="42", is_error=True)])
        expected_second = {
            **expected,
            "messages": [
                *expected["messages"],
                first["output"]["message"],
                {"role": "user", "content": [{"toolResult": {
                    "toolUseId": "test-call", "content": [{"text": "42"}], "status": "error",
                }}]},
            ],
        }
        runtime.add_response("converse", final, expected_second)
        reply = gateway.invoke(request.model_copy(update={"messages": [user, reply.message, result]}))
        assert (reply.content, reply.finish_reason, reply.usage.output_tokens) == ("完成", FinishReason.STOP, 4)
        runtime.assert_no_pending_responses()
