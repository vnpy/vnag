import asyncio
import json
from typing import Any

import httpx
import pytest

from vnag.constant import ErrorCode, FinishReason, Role
from vnag.gateway import LlmError
from vnag.gateways import messages_gateway as messages_gateway_mod
from vnag.gateways.catalog import MessagesDialect
from vnag.gateways.messages_gateway import MessagesGateway
from vnag.object import (
    FinishChunk,
    Message,
    ModelInfo,
    Request,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolSchema,
    Usage,
    UsageChunk,
)


def _sse_frame(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _messages_sse(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    return b"".join(_sse_frame(ev, payload) for ev, payload in events)


def _read_tool_schema() -> ToolSchema:
    return ToolSchema(
        name="read",
        description="读取文件",
        parameters={
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        },
    )


def test_deepseek_messages_two_round_tool_call_and_thinking_signature_replay() -> None:
    captured_requests: list[tuple[httpx.Request, dict[str, Any]]] = []

    round1_sse: bytes = _messages_sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_ds_1",
                        "model": "deepseek-v4-pro",
                        "usage": {
                            "input_tokens": 120,
                            "cache_read_input_tokens": 400,
                            "cache_creation_input_tokens": 30,
                            "output_tokens": 1,
                        },
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "先看配置文件。"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "sig-ds-"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "001"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "我来读取 pyproject.toml。"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "read",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"file_path":',
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": ' "pyproject.toml"}',
                    },
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 55},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    round2_sse: bytes = _messages_sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_ds_2",
                        "usage": {"input_tokens": 20, "cache_read_input_tokens": 500},
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": "已定位错误原因。"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 12},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    responses = [round1_sse, round2_sse]

    def _handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request, body))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=responses[len(captured_requests) - 1],
        )

    async def _run() -> None:
        gw = MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test-key",
            transport=httpx.MockTransport(_handler),
        )
        try:
            sys_msg = Message(role=Role.SYSTEM, blocks=[TextBlock(text="Be concise.")])
            user_msg = Message(role=Role.USER, blocks=[TextBlock(text="检查配置")])
            req1 = Request(
                model="deepseek-v4-pro",
                messages=[sys_msg, user_msg],
                tool_schemas=[_read_tool_schema()],
                reasoning_effort="high",
            )
            asst1: Message = await gw.invoke(req1)

            assert asst1.thinking == "先看配置文件。"
            assert asst1.text == "我来读取 pyproject.toml。"
            assert len(asst1.tool_calls) == 1
            assert asst1.tool_calls[0].arguments == {"file_path": "pyproject.toml"}
            assert asst1.usage == Usage(
                input_tokens=120,
                cache_read_tokens=400,
                cache_write_tokens=30,
                output_tokens=55,
            )
            assert asst1.replay is not None
            assert asst1.replay.provider == "deepseek"
            assert asst1.replay.response_id == "msg_ds_1"
            assert asst1.replay.blocks[0].signature == "sig-ds-001"

            # 检查首轮出站协议：绝不发送 DSH 遥测头、cache_control 或 budget_tokens
            http_req1, wire_body1 = captured_requests[0]
            assert http_req1.url.path == "/anthropic/v1/messages"
            assert http_req1.headers["x-api-key"] == "sk-test-key"
            assert http_req1.headers["anthropic-version"] == "2023-06-01"
            for header_name in http_req1.headers:
                assert not header_name.lower().startswith("x-deepseek-harness")
            assert "dsh_session_log" not in wire_body1
            assert wire_body1["thinking"] == {"type": "enabled"}
            assert wire_body1["output_config"] == {"effort": "high"}
            assert "cache_control" not in json.dumps(wire_body1)

            # 第二轮回传工具报错结果与签名思考块
            tool_msg = Message(
                role=Role.TOOL,
                blocks=[
                    ToolResultBlock(
                        call_id="call_1",
                        name="read",
                        content="Error: file not found",
                        is_error=True,
                        error_code=ErrorCode.TOOL_EXECUTION_ERROR,
                    )
                ],
            )
            req2 = Request(
                model="deepseek-v4-pro",
                messages=[sys_msg, user_msg, asst1, tool_msg],
                tool_schemas=[_read_tool_schema()],
                reasoning_effort="high",
            )
            asst2: Message = await gw.invoke(req2)
            assert asst2.text == "已定位错误原因。"

            _, wire_body2 = captured_requests[1]
            wire_asst = wire_body2["messages"][1]
            assert wire_asst["role"] == "assistant"
            assert wire_asst["content"][0] == {
                "type": "thinking",
                "thinking": "先看配置文件。",
                "signature": "sig-ds-001",
            }
            wire_tool_user = wire_body2["messages"][2]
            assert wire_tool_user["role"] == "user"
            assert wire_tool_user["content"][0] == {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": "Error: file not found",
                "is_error": True,
            }
        finally:
            await gw.close()

    asyncio.run(_run())


def test_anthropic_ephemeral_breakpoints_no_temp_redacted_and_compat_override() -> None:
    captured_bodies: list[dict[str, Any]] = []

    sse_with_redacted: bytes = _messages_sse(
        [
            (
                "message_start",
                {"type": "message_start", "message": {"id": "msg_ant_1", "usage": {"input_tokens": 50}}},
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "redacted_thinking", "data": "cipher-xyz"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": "完成"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 8},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_with_redacted,
        )

    async def _run() -> None:
        gw = MessagesGateway.from_preset(
            "anthropic",
            api_key="ant-key",
            transport=httpx.MockTransport(_handler),
        )
        try:
            sys_msg = Message(role=Role.SYSTEM, blocks=[TextBlock(text="System")])
            user_msg = Message(role=Role.USER, blocks=[TextBlock(text="Hi")])

            # claude-sonnet-4-5 走 budget 模式：禁发 temperature/top_p，放 <=4 处 ephemeral 断点
            asst: Message = await gw.invoke(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[sys_msg, user_msg],
                    tool_schemas=[_read_tool_schema()],
                    temperature=0.7,
                    top_p=0.9,
                    reasoning_effort="high",
                )
            )
            body1 = captured_bodies[0]
            assert body1["thinking"] == {"type": "enabled", "budget_tokens": 16384}
            assert "temperature" not in body1
            assert "top_p" not in body1
            assert body1["system"][0]["cache_control"] == {"type": "ephemeral"}
            assert body1["tools"][-1]["cache_control"] == {"type": "ephemeral"}
            assert body1["messages"][-1]["content"][-1]["cache_control"] == {
                "type": "ephemeral"
            }
            assert json.dumps(body1).count('"ephemeral"') <= 4

            assert isinstance(asst.blocks[0], ThinkingBlock)
            assert asst.blocks[0].redacted is True
            assert asst.replay is not None
            assert asst.replay.blocks[0].redacted_data == "cipher-xyz"

            # 续轮回传时 redacted_thinking 须保真序列化
            await gw.invoke(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[
                        sys_msg,
                        user_msg,
                        asst,
                        Message(role=Role.USER, blocks=[TextBlock(text="继续")]),
                    ],
                    tool_schemas=[_read_tool_schema()],
                    reasoning_effort="high",
                )
            )
            body2 = captured_bodies[1]
            assert body2["messages"][1]["content"][0] == {
                "type": "redacted_thinking",
                "data": "cipher-xyz",
            }

            # claude-opus-4-6 通过 ModelInfo.compat 自动覆写为 adaptive 模式
            await gw.invoke(
                Request(
                    model="claude-opus-4-6",
                    messages=[sys_msg, user_msg],
                    reasoning_effort="high",
                )
            )
            body3 = captured_bodies[2]
            assert body3["thinking"] == {"type": "adaptive"}
            assert body3["output_config"] == {"effort": "high"}
        finally:
            await gw.close()

    asyncio.run(_run())


def test_messages_unsupported_reasoning_effort_fails_before_http() -> None:
    request_count: int = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(500)

    async def _run() -> None:
        gw = MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test",
            transport=httpx.MockTransport(_handler),
        )
        try:
            with pytest.raises(LlmError) as exc_info:
                await gw.invoke(
                    Request(
                        model="deepseek-v4-pro",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                        reasoning_effort="medium",
                    )
                )
            assert exc_info.value.code == ErrorCode.UNSUPPORTED_REASONING_EFFORT
            assert request_count == 0
        finally:
            await gw.close()

        # 通过方言或 ModelInfo.compat 注入禁用遥测头必须在发包前被拒绝
        gw_hdr = MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test",
            dialect=MessagesDialect(extra_headers={"X-DeepSeek-Harness-Trace": "1"}),
            transport=httpx.MockTransport(_handler),
        )
        gw_compat = MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test",
            models=[
                ModelInfo(
                    id="custom-m",
                    provider="deepseek",
                    compat={"extra_headers": {"x-deepseek-harness-session": "s1"}},
                )
            ],
            transport=httpx.MockTransport(_handler),
        )
        try:
            for bad_gw, mid in ((gw_hdr, "deepseek-v4-pro"), (gw_compat, "custom-m")):
                with pytest.raises(LlmError) as hdr_exc:
                    await bad_gw.invoke(
                        Request(
                            model=mid,
                            messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                        )
                    )
                assert hdr_exc.value.code == ErrorCode.INVALID_REQUEST
            assert request_count == 0
        finally:
            await gw_hdr.close()
            await gw_compat.close()

    asyncio.run(_run())


def test_messages_bad_tool_json_max_tokens_empty_zero_arg_and_refusal() -> None:
    def _make_gw(sse_bytes: bytes) -> MessagesGateway:
        return MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse_bytes,
                )
            ),
        )

    async def _run() -> None:
        # 1. 非法工具 JSON 抛 INVALID_TOOL_ARGUMENTS 并携带 raw_arguments
        bad_tool_sse = _messages_sse(
            [
                ("message_start", {"type": "message_start", "message": {"id": "m1", "usage": {}}}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": "c1", "name": "read", "input": {}},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": '{"file_path": '},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        gw1 = _make_gw(bad_tool_sse)
        try:
            with pytest.raises(LlmError) as exc_info:
                await gw1.invoke(
                    Request(
                        model="deepseek-v4-pro",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="go")])],
                    )
                )
            assert exc_info.value.code == ErrorCode.INVALID_TOOL_ARGUMENTS
            assert exc_info.value.raw_arguments == '{"file_path": '
        finally:
            await gw1.close()

        # 2. 零参数 tool_use 收到空 partial_json 仍正常解析为 {}
        zero_arg_sse = _messages_sse(
            [
                ("message_start", {"type": "message_start", "message": {"id": "m_zero", "usage": {}}}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": "c0", "name": "get_time", "input": {}},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": ""},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        gw_zero = _make_gw(zero_arg_sse)
        try:
            zero_msg = await gw_zero.invoke(
                Request(
                    model="deepseek-v4-pro",
                    messages=[Message(role=Role.USER, blocks=[TextBlock(text="time?")])],
                )
            )
            assert len(zero_msg.tool_calls) == 1
            assert zero_msg.tool_calls[0].arguments == {}
        finally:
            await gw_zero.close()

        # 3. max_tokens 截断半截工具调用直接丢弃不报错，且保留正文和回放对齐
        trunc_sse = _messages_sse(
            [
                ("message_start", {"type": "message_start", "message": {"id": "m2", "usage": {}}}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": "开始修改"},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "tool_use", "id": "c2", "name": "edit", "input": {}},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": '{"file_path": "x'},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        gw2 = _make_gw(trunc_sse)
        try:
            trunc_msg = await gw2.invoke(
                Request(
                    model="deepseek-v4-pro",
                    messages=[Message(role=Role.USER, blocks=[TextBlock(text="edit")])],
                )
            )
            assert trunc_msg.text == "开始修改"
            assert trunc_msg.tool_calls == []
            assert trunc_msg.has_valid_replay_alignment() is True
        finally:
            await gw2.close()

        # 4. 空响应抛 EMPTY_RESPONSE
        empty_sse = _messages_sse(
            [
                ("message_start", {"type": "message_start", "message": {"id": "m3", "usage": {}}}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        gw3 = _make_gw(empty_sse)
        try:
            with pytest.raises(LlmError) as empty_exc:
                await gw3.invoke(
                    Request(
                        model="deepseek-v4-pro",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                    )
                )
            assert empty_exc.value.code == ErrorCode.EMPTY_RESPONSE
        finally:
            await gw3.close()

        # 5. refusal 正常产出 UsageChunk + FinishChunk(REFUSAL)，不误触发 EMPTY_RESPONSE
        refusal_sse = _messages_sse(
            [
                (
                    "message_start",
                    {"type": "message_start", "message": {"id": "m4", "usage": {"input_tokens": 15}}},
                ),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "refusal"},
                        "usage": {"output_tokens": 3},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
        )
        gw4 = _make_gw(refusal_sse)
        try:
            chunks = [
                ch
                async for ch in gw4.stream(
                    Request(
                        model="deepseek-v4-pro",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="blocked")])],
                    )
                )
            ]
            assert any(isinstance(c, UsageChunk) and c.usage.input_tokens == 15 for c in chunks)
            finish_chunks = [c for c in chunks if isinstance(c, FinishChunk)]
            assert len(finish_chunks) == 1
            assert finish_chunks[0].finish_reason == FinishReason.REFUSAL
        finally:
            await gw4.close()

        # 6. 流中 data 载荷携带 {"error": ...}（无 type: "error"）按内容安全拦截分类
        inband_safety_sse = (
            b'data: {"error":{"code":"content_policy_violation","message":"blocked"}}\n\n'
        )
        gw5 = _make_gw(inband_safety_sse)
        try:
            with pytest.raises(LlmError) as safety_exc:
                await gw5.invoke(
                    Request(
                        model="deepseek-v4-pro",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="blocked")])],
                    )
                )
            assert safety_exc.value.code == ErrorCode.CONTENT_REFUSED
        finally:
            await gw5.close()

    asyncio.run(_run())


def test_messages_prefix_digest_empty_assistant_equivalence_and_linear_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        gw = MessagesGateway.from_preset(
            "anthropic",
            api_key="ant-key",
            transport=httpx.MockTransport(lambda _: httpx.Response(500)),
        )
        try:
            user_a = Message(role=Role.USER, blocks=[TextBlock(text="A")])
            user_b = Message(role=Role.USER, blocks=[TextBlock(text="B")])
            empty_asst = Message(role=Role.ASSISTANT, blocks=[])
            thinking_only_asst = Message(
                role=Role.ASSISTANT,
                blocks=[ThinkingBlock(text="other-model-thought")],
            )

            body_ab, _, digest_ab = gw._build_request_body(
                Request(model="claude-sonnet-4-5", messages=[user_a, user_b])
            )
            body_a_empty_b, _, digest_a_empty_b = gw._build_request_body(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[user_a, empty_asst, user_b],
                )
            )
            body_a_degraded_b, _, digest_a_degraded_b = gw._build_request_body(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[user_a, thinking_only_asst, user_b],
                )
            )
            _, _, digest_a_only = gw._build_request_body(
                Request(model="claude-sonnet-4-5", messages=[user_a])
            )

            assert body_a_empty_b["messages"] == body_ab["messages"]
            assert body_a_degraded_b["messages"] == body_ab["messages"]
            assert digest_a_empty_b == digest_ab
            assert digest_a_degraded_b == digest_ab
            assert digest_a_empty_b != digest_a_only

            # 统计 _canonical_json 调用次数，验证连续同角色消息（多 tool / 多 assistant）呈 O(n) 线性增长
            real_canonical = messages_gateway_mod._canonical_json
            calls: int = 0

            def _counting_canonical(value: Any) -> str:
                nonlocal calls
                calls += 1
                return real_canonical(value)

            monkeypatch.setattr(messages_gateway_mod, "_canonical_json", _counting_canonical)
            many_msgs: list[Message] = [
                Message(role=Role.USER, blocks=[TextBlock(text="start")]),
                *[
                    Message(
                        role=Role.TOOL,
                        blocks=[
                            ToolResultBlock(
                                call_id=f"c{i}",
                                name="read",
                                content=f"res-{i}",
                            )
                        ],
                    )
                    for i in range(25)
                ],
                *[
                    Message(role=Role.ASSISTANT, blocks=[TextBlock(text=f"a-{i}")])
                    for i in range(25)
                ],
            ]
            gw._build_request_body(
                Request(model="claude-sonnet-4-5", messages=many_msgs)
            )
            # 1 次种子 + 2 次 user 闭合/前瞻 + 25 次 assistant 块增量哈希 = 远小于 O(n^2)
            assert calls <= 35
        finally:
            await gw.close()

    asyncio.run(_run())


def test_messages_aba_cross_model_degradation_and_prefix_digest_open_tool_turn() -> None:
    captured_ant: list[dict[str, Any]] = []
    captured_ds: list[dict[str, Any]] = []

    def _make_step_sse(msg_id: str, sig: str, call_id: str | None) -> bytes:
        events: list[tuple[str, dict[str, Any]]] = [
            ("message_start", {"type": "message_start", "message": {"id": msg_id, "usage": {"input_tokens": 10}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": f"think-{msg_id}", "signature": sig}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": f"text-{msg_id}"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ]
        if call_id is not None:
            events.extend(
                [
                    ("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": call_id, "name": "read", "input": {"file_path": "a.py"}}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 2}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}),
                ]
            )
        else:
            events.append(
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}})
            )
        events.append(("message_stop", {"type": "message_stop"}))
        return _messages_sse(events)

    ant_responses = [
        _make_step_sse("ant_1", "sig-step-1", "c1"),
        _make_step_sse("ant_2", "sig-step-2", "c2"),
        _make_step_sse("ant_3", "sig-step-3", None),
        _make_step_sse("ant_4", "sig-step-4", None),
    ]

    def _ant_handler(request: httpx.Request) -> httpx.Response:
        captured_ant.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=ant_responses[len(captured_ant) - 1],
        )

    def _ds_handler(request: httpx.Request) -> httpx.Response:
        captured_ds.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_make_step_sse("ds_1", "sig-ds", None),
        )

    async def _run() -> None:
        ant_gw = MessagesGateway.from_preset(
            "anthropic",
            api_key="ant-key",
            transport=httpx.MockTransport(_ant_handler),
        )
        ds_gw = MessagesGateway.from_preset(
            "deepseek",
            api_key="ds-key",
            transport=httpx.MockTransport(_ds_handler),
        )
        try:
            sys_msg = Message(role=Role.SYSTEM, blocks=[TextBlock(text="System")])
            user_1 = Message(role=Role.USER, blocks=[TextBlock(text="检查文件")])
            tools = [_read_tool_schema()]

            # Turn 1：产出带 prefix_digest 的 asst_1
            asst_1 = await ant_gw.invoke(
                Request(model="claude-sonnet-4-5", messages=[sys_msg, user_1], tool_schemas=tools, reasoning_effort="medium")
            )
            assert asst_1.replay is not None and asst_1.replay.prefix_digest is not None
            asst_1_snapshot: str = asst_1.model_dump_json()

            # A -> B：切换至 DeepSeek 发送含 asst_1 的历史，必须剥离 Anthropic 思考块且不修改原对象
            tool_1 = Message(
                role=Role.TOOL,
                blocks=[ToolResultBlock(call_id="c1", name="read", content="full-result-1")],
            )
            await ds_gw.invoke(
                Request(model="deepseek-v4-pro", messages=[sys_msg, user_1, asst_1, tool_1], tool_schemas=tools)
            )
            ds_asst_blocks = captured_ds[0]["messages"][1]["content"]
            assert all(b["type"] != "thinking" for b in ds_asst_blocks)
            assert asst_1.model_dump_json() == asst_1_snapshot

            # B -> A（Turn 2）：切回 Anthropic，即使 cache_control 断点移动，asst_1 摘要仍精准匹配并恢复签名
            asst_2 = await ant_gw.invoke(
                Request(model="claude-sonnet-4-5", messages=[sys_msg, user_1, asst_1, tool_1], tool_schemas=tools, reasoning_effort="medium")
            )
            ant_turn2_asst1 = captured_ant[1]["messages"][1]["content"]
            assert ant_turn2_asst1[0]["type"] == "thinking"
            assert ant_turn2_asst1[0]["signature"] == "sig-step-1"

            # Turn 3（剪枝 tool_1 后仍在开放工具轮次续调，且全部 tool_result 已落盘）：
            # asst_2 的前缀已改变，但手动 budget 思考模式下保留开放工具轮签名
            pruned_tool_1 = Message(
                role=Role.TOOL,
                blocks=[ToolResultBlock(call_id="c1", name="read", content="[pruned]")],
            )
            tool_2 = Message(
                role=Role.TOOL,
                blocks=[ToolResultBlock(call_id="c2", name="read", content="result-2")],
            )
            asst_3 = await ant_gw.invoke(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[sys_msg, user_1, asst_1, pruned_tool_1, asst_2, tool_2],
                    tool_schemas=tools,
                    reasoning_effort="medium",
                )
            )
            ant_turn3_asst2 = captured_ant[2]["messages"][3]["content"]
            assert ant_turn3_asst2[0]["type"] == "thinking"
            assert ant_turn3_asst2[0]["signature"] == "sig-step-2"

            # Turn 4（新用户消息到达闭合轮次）：剪枝导致过期前缀的 asst_2 与后续 asst_3 签名必须剥离
            user_2 = Message(role=Role.USER, blocks=[TextBlock(text="下一轮任务")])
            await ant_gw.invoke(
                Request(
                    model="claude-sonnet-4-5",
                    messages=[sys_msg, user_1, asst_1, pruned_tool_1, asst_2, tool_2, asst_3, user_2],
                    tool_schemas=tools,
                    reasoning_effort="medium",
                )
            )
            ant_turn4_asst1 = captured_ant[3]["messages"][1]["content"]
            ant_turn4_asst2 = captured_ant[3]["messages"][3]["content"]
            ant_turn4_asst3 = captured_ant[3]["messages"][5]["content"]
            # asst_1 位于剪枝之前，前缀未变，签名保留；asst_2 与 asst_3 位于剪枝之后，已剥离
            assert ant_turn4_asst1[0]["type"] == "thinking"
            assert all(b["type"] != "thinking" for b in ant_turn4_asst2)
            assert all(b["type"] != "thinking" for b in ant_turn4_asst3)
        finally:
            await ant_gw.close()
            await ds_gw.close()

    asyncio.run(_run())


def test_messages_list_models_merge_and_404_fallback() -> None:
    async def _run() -> None:
        gw_ok = MessagesGateway.from_preset(
            "deepseek",
            api_key="sk-test",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-v4-pro", "display_name": "DS V4 Pro"}]},
                )
            ),
        )
        gw_404 = MessagesGateway(
            base_url="https://example.test/v1",
            api_key="sk-test",
            provider="minimax",
            dialect=MessagesDialect(),
            transport=httpx.MockTransport(lambda req: httpx.Response(404)),
        )
        gw_200_err = MessagesGateway.from_preset(
            "deepseek",
            api_key="bad-key",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "error": {
                            "type": "authentication_error",
                            "message": "invalid api key",
                        }
                    },
                )
            ),
        )
        try:
            merged = await gw_ok.list_models()
            assert len(merged) == 1
            assert merged[0].id == "deepseek-v4-pro"
            assert merged[0].context_window == 1_048_576
            assert merged[0].default_reasoning_effort == "high"

            fallback = await gw_404.list_models()
            assert any(m.id == "MiniMax-M2.5" for m in fallback)

            with pytest.raises(LlmError) as auth_exc:
                await gw_200_err.list_models()
            assert auth_exc.value.code == ErrorCode.AUTHENTICATION_ERROR
        finally:
            await gw_ok.close()
            await gw_404.close()
            await gw_200_err.close()

    asyncio.run(_run())
