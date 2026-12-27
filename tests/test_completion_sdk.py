import json
from typing import Any

import httpx
import openai
import pytest

from vnag.constant import AttachmentKind, FinishReason, Role
from vnag.gateways import completion_gateway, get_gateway_class
from vnag.object import Attachment, Message, Request, ToolResult, ToolSchema, Usage


_MODEL = "synthetic-probe-model"
_BASE = {"id": "test-event", "model": _MODEL, "created": 1}
_RAW_USAGE = {
    "prompt_tokens": 15,
    "completion_tokens": 8,
    "total_tokens": 23,
    "prompt_tokens_details": {"cached_tokens": 6, "cache_write_tokens": 2},
}
_USAGE = Usage(input_tokens=7, output_tokens=8, cache_read_tokens=6, cache_write_tokens=2)
_REASONING = [{"type": "reasoning.text", "text": "合成思考", "signature": "fixture"}]
_REASONING_WIRE = {
    "reasoning_content": "合成思考",
    "reasoning_details": _REASONING,
}
_TOOL_ARGS = {"question": "测试"}
_CALL_ID = "test-call"
_TOOL_NAME = "echo"
_IMAGE_URL = "https://fixtures.invalid/probe.png"


def _sse_chunk(
    delta: dict[str, Any], finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        **_BASE,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


@pytest.mark.parametrize(
    ("name", "extra", "returned_field", "returned_thinking"),
    [
        ("Completion", {}, None, None),
        ("BaiLian", {"enable_thinking": False}, "reasoning_content", "合成思考"),
        ("DeepSeek", {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}, "reasoning_content", "合成思考"),
        ("MiniMax", {"reasoning_split": True}, "reasoning_details", [{"text": "合成思考"}]),
        ("Moonshot", {}, "reasoning_content", "合成思考"),
        ("OpenRouter", {"reasoning": {"effort": "high"}}, "reasoning_details", _REASONING),
        ("Volcengine", {"thinking": {"type": "disabled"}}, "reasoning_content", "合成思考"),
        ("ZhiPu", {"thinking": {"type": "disabled"}}, "reasoning_content", "合成思考"),
    ],
)
def test_completion_sdk_stream_and_tool_replay(
    name: str,
    extra: dict[str, Any],
    returned_field: str | None,
    returned_thinking: str | list[dict[str, Any]] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    # 只替换 HTTP 传输，保留 SDK 的请求序列化和流式解析。
    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "vnag.invalid"
        if request.method == "GET":
            assert request.url.path == "/v1/models"
            model = {"id": _MODEL, "object": "model", "created": 1, "owned_by": "fixture"}
            return httpx.Response(200, json={"object": "list", "data": [model]})

        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        seen.append(body)
        if not body.get("stream"):
            return httpx.Response(200, json={
                **_BASE,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "完成"}, "finish_reason": "stop"}],
                "usage": _RAW_USAGE,
            })

        argument_text = json.dumps(_TOOL_ARGS, ensure_ascii=False)
        split_at = argument_text.index("测试") + 1
        chunks = [
            _sse_chunk({
                "role": "assistant",
                **_REASONING_WIRE,
                "tool_calls": [{
                    "index": 0,
                    "id": _CALL_ID,
                    "type": "function",
                    "function": {"name": _TOOL_NAME, "arguments": argument_text[:split_at]},
                }],
            }),
            _sse_chunk({"tool_calls": [{"index": 0, "function": {"arguments": argument_text[split_at:]}}]}),
            _sse_chunk({}, "tool_calls"),
            {**_BASE, "object": "chat.completion.chunk", "choices": [], "usage": _RAW_USAGE},
        ]
        wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http_client:
        def make_client(**settings: Any) -> openai.OpenAI:
            settings["http_client"] = http_client
            return openai.OpenAI(**settings)

        monkeypatch.setattr(completion_gateway, "OpenAI", make_client)
        gateway = get_gateway_class(name)()
        assert isinstance(gateway, completion_gateway.CompletionGateway)
        assert gateway.init({"base_url": "https://vnag.invalid/v1", "api_key": "test-only"})
        assert isinstance(gateway.client, openai.OpenAI)
        assert any(model.id == _MODEL for model in gateway.list_models())

        user = Message(role=Role.USER, content="工具测试", attachments=[
            Attachment(kind=AttachmentKind.IMAGE, url=_IMAGE_URL),
        ])
        request = Request(
            model=_MODEL,
            messages=[user],
            tool_schemas=[ToolSchema(
                name=_TOOL_NAME, description="返回传入的文本", parameters={"type": "object"},
            )],
            reasoning_effort="off" if name in {"BaiLian", "Volcengine", "ZhiPu"} else "high",
        )
        frames = list(gateway.stream(request))
        calls = [call for frame in frames for call in (frame.tool_calls or [])]
        (call,) = calls
        assert (call.id, call.name, call.arguments, call.parse_error) == (_CALL_ID, _TOOL_NAME, _TOOL_ARGS, None)
        assert [frame.finish_reason for frame in frames if frame.finish_reason] == [FinishReason.TOOL_CALLS]
        assert [frame.usage for frame in frames if frame.usage] == [_USAGE]
        thinking = "".join(frame.thinking or "" for frame in frames)
        assert thinking == ("合成思考" if returned_field else "")
        message = Message(
            role=Role.ASSISTANT, thinking=thinking, tool_calls=calls,
            reasoning=[detail for frame in frames for detail in (frame.reasoning or [])],
        )
        result = Message(role=Role.USER, tool_results=[ToolResult(id=_CALL_ID, name=_TOOL_NAME, content="工具结果")])
        answer = gateway.invoke(request.model_copy(update={"messages": [user, message, result]}))
        assert (answer.content, answer.finish_reason, answer.usage) == ("完成", FinishReason.STOP, _USAGE)

        stream_body, invoke_body = seen
        assert stream_body["stream_options"] == {"include_usage": True}
        assert not invoke_body.get("stream", False)
        for body in seen:
            assert body["model"] == _MODEL
            assert body["tools"][0]["function"]["name"] == _TOOL_NAME
            assert body["messages"][0]["content"][-1] == {"type": "image_url", "image_url": {"url": _IMAGE_URL}}
            controls = {"thinking", "reasoning_effort", "enable_thinking", "reasoning", "reasoning_split"}
            assert {key: body[key] for key in controls if key in body} == extra
        tool_message = invoke_body["messages"][-2]
        assert tool_message["role"] == "assistant"
        (replay,) = tool_message["tool_calls"]
        assert (replay["id"], replay["type"], replay["function"]["name"]) == (_CALL_ID, "function", _TOOL_NAME)
        assert json.loads(replay["function"]["arguments"]) == _TOOL_ARGS
        if returned_field:
            assert tool_message[returned_field] == returned_thinking
        else:
            assert set(tool_message) == {"role", "tool_calls"}
        assert invoke_body["messages"][-1] == {"role": "tool", "tool_call_id": _CALL_ID, "content": "工具结果"}
