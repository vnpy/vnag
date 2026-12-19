import asyncio
import json
from typing import Any

import httpx
import pytest

from vnag.constant import ErrorCode, FinishReason, Role
from vnag.gateway import LlmError
from vnag.gateways.catalog import CompletionsDialect
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.object import (
    FinishChunk,
    Message,
    Request,
    TextBlock,
    ToolResultBlock,
    ToolSchema,
    Usage,
    UsageChunk,
)


def _comp_sse(chunks: list[dict[str, Any]], *, include_done: bool = True) -> bytes:
    lines: list[bytes] = [
        f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode()
        for item in chunks
    ]
    if include_done:
        lines.append(b"data: [DONE]\n\n")
    return b"".join(lines)


def _simple_ok_sse() -> bytes:
    return _comp_sse(
        [
            {
                "id": "chatcmpl_ok",
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl_ok",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
    )


@pytest.mark.parametrize(
    ("preset", "model", "effort", "expected_subset", "expected_role_dev"),
    [
        (
            "openai",
            "o3",
            "high",
            {"reasoning_effort": "high", "max_completion_tokens": 2048, "prompt_cache_key": "ck-1"},
            "developer",
        ),
        (
            "deepseek",
            "deepseek-reasoner",
            "high",
            {"thinking": {"type": "enabled", "effort": "high"}, "max_tokens": 2048},
            "system",
        ),
        (
            "zhipu",
            "glm-4.7",
            "on",
            {"thinking": {"type": "enabled", "clear_thinking": False}, "max_tokens": 2048},
            "system",
        ),
        (
            "bailian",
            "qwen3-max",
            "on",
            {"enable_thinking": True, "max_tokens": 2048},
            "system",
        ),
        (
            "volcengine",
            "doubao-seed-1-6",
            "on",
            {"thinking": {"type": "enabled"}, "max_tokens": 2048},
            "system",
        ),
        (
            "minimax",
            "MiniMax-M2.5",
            "on",
            {"reasoning_split": True, "max_tokens": 2048},
            "system",
        ),
        (
            "openrouter",
            "anthropic/claude-sonnet-4.5",
            "medium",
            {"reasoning": {"effort": "medium"}, "max_tokens": 2048},
            "system",
        ),
        (
            "kimi",
            "kimi-k2-thinking",
            None,
            {"max_tokens": 2048},
            "system",
        ),
    ],
)
def test_completions_dialect_presets_request_mapping(
    preset: str,
    model: str,
    effort: str | None,
    expected_subset: dict[str, Any],
    expected_role_dev: str,
) -> None:
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_simple_ok_sse(),
        )

    async def _run() -> None:
        gw = CompletionGateway.from_preset(
            preset,
            api_key="test-key",
            transport=httpx.MockTransport(_handler),
        )
        try:
            await gw.invoke(
                Request(
                    model=model,
                    messages=[
                        Message(role=Role.DEVELOPER, blocks=[TextBlock(text="dev rule")]),
                        Message(role=Role.USER, blocks=[TextBlock(text="hello")]),
                    ],
                    max_tokens=2048,
                    reasoning_effort=effort,
                    cache_key="ck-1",
                )
            )
            body = captured[0]
            assert body["stream"] is True
            assert body["stream_options"] == {"include_usage": True}
            for key, value in expected_subset.items():
                assert body[key] == value
            assert body["messages"][0]["role"] == expected_role_dev
        finally:
            await gw.close()

    asyncio.run(_run())


def test_completions_zero_reasoning_on_non_assistant_and_empty_assistant() -> None:
    captured_ds: list[dict[str, Any]] = []
    captured_or: list[dict[str, Any]] = []

    ds_sse = _comp_sse(
        [
            {
                "id": "ds_1",
                "choices": [{"index": 0, "delta": {"reasoning_content": "先查日志"}, "finish_reason": None}],
            },
            {
                "id": "ds_1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ds_1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": '{"file_path":'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "ds_1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": ' "app.log"}'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "ds_1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            },
            {
                "id": "ds_1",
                "choices": [],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 350},
                },
            },
        ]
    )

    or_sse = _comp_sse(
        [
            {
                "id": "or_1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": [
                                {"type": "reasoning.text", "index": 0, "text": "思路一"},
                                {"type": "reasoning.text", "index": 0, "text": "加思路二"},
                                {"type": "reasoning.encrypted", "index": 1, "data": "enc-blob"},
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "or_1",
                "choices": [{"index": 0, "delta": {"content": "结论"}, "finish_reason": "stop"}],
            },
        ]
    )

    def _ds_handler(request: httpx.Request) -> httpx.Response:
        captured_ds.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=ds_sse if len(captured_ds) == 1 else _simple_ok_sse(),
        )

    def _or_handler(request: httpx.Request) -> httpx.Response:
        captured_or.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=or_sse if len(captured_or) == 1 else _simple_ok_sse(),
        )

    async def _run() -> None:
        ds_gw = CompletionGateway.from_preset(
            "deepseek",
            api_key="ds-key",
            transport=httpx.MockTransport(_ds_handler),
        )
        or_gw = CompletionGateway.from_preset(
            "openrouter",
            api_key="or-key",
            transport=httpx.MockTransport(_or_handler),
        )
        try:
            sys_msg = Message(role=Role.SYSTEM, blocks=[TextBlock(text="sys")])
            dev_msg = Message(role=Role.DEVELOPER, blocks=[TextBlock(text="dev")])
            user_msg = Message(role=Role.USER, blocks=[TextBlock(text="查日志")])
            schema = ToolSchema(
                name="read",
                description="读文件",
                parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
            )

            asst1 = await ds_gw.invoke(
                Request(
                    model="deepseek-reasoner",
                    messages=[sys_msg, dev_msg, user_msg],
                    tool_schemas=[schema],
                )
            )
            assert asst1.thinking == "先查日志"
            assert asst1.tool_calls[0].arguments == {"file_path": "app.log"}
            assert asst1.usage == Usage(
                input_tokens=150,
                cache_read_tokens=350,
                cache_write_tokens=0,
                output_tokens=40,
            )

            # 第二轮附带无思考助手消息与多角色消息，严格断言非 assistant 与空思考助手零 reasoning_content
            tool_msg = Message(
                role=Role.TOOL,
                blocks=[ToolResultBlock(call_id="call_ds_1", name="read", content="log ok")],
            )
            plain_asst = Message(role=Role.ASSISTANT, blocks=[TextBlock(text="纯文本回复")])
            user2 = Message(role=Role.USER, blocks=[TextBlock(text="继续")])
            await ds_gw.invoke(
                Request(
                    model="deepseek-reasoner",
                    messages=[sys_msg, dev_msg, user_msg, asst1, tool_msg, plain_asst, user2],
                    tool_schemas=[schema],
                )
            )
            wire_msgs = captured_ds[1]["messages"]
            for wm in wire_msgs:
                if wm["role"] != "assistant":
                    assert "reasoning_content" not in wm
                    assert "reasoning_details" not in wm
            # 有思考的助手消息回传非空 reasoning_content；无思考的助手消息不注入空字段
            assert wire_msgs[3]["role"] == "assistant"
            assert wire_msgs[3]["reasoning_content"] == "先查日志"
            assert wire_msgs[5]["role"] == "assistant"
            assert "reasoning_content" not in wire_msgs[5]

            # 验证 reasoning_details 合并与加密明细无损回传
            or_asst = await or_gw.invoke(
                Request(
                    model="anthropic/claude-sonnet-4.5",
                    messages=[user_msg],
                )
            )
            assert or_asst.thinking == "思路一加思路二"
            assert or_asst.text == "结论"
            await or_gw.invoke(
                Request(
                    model="anthropic/claude-sonnet-4.5",
                    messages=[user_msg, or_asst, user2],
                )
            )
            or_wire_asst = captured_or[1]["messages"][1]
            assert or_wire_asst["reasoning_details"] == [
                {"type": "reasoning.text", "index": 0, "text": "思路一加思路二"},
                {"type": "reasoning.encrypted", "index": 1, "data": "enc-blob"},
            ]
        finally:
            await ds_gw.close()
            await or_gw.close()

    asyncio.run(_run())


def test_completions_bad_tool_json_truncation_empty_refusal_and_errors() -> None:
    def _make_gw(content: bytes, *, status: int = 200, content_type: str = "text/event-stream") -> CompletionGateway:
        return CompletionGateway.from_preset(
            "openai",
            api_key="oa-key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    status,
                    headers={"content-type": content_type},
                    content=content,
                )
            ),
        )

    async def _run() -> None:
        # 1. 空字符串或坏 JSON 工具参数一律抛 INVALID_TOOL_ARGUMENTS
        for bad_args in ("", "{invalid", "[1, 2]"):
            bad_sse = _comp_sse(
                [
                    {
                        "id": "c_bad",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "tc_1",
                                            "type": "function",
                                            "function": {"name": "read", "arguments": bad_args},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {"id": "c_bad", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
            gw_bad = _make_gw(bad_sse)
            try:
                with pytest.raises(LlmError) as exc_info:
                    await gw_bad.invoke(
                        Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])])
                    )
                assert exc_info.value.code == ErrorCode.INVALID_TOOL_ARGUMENTS
                assert exc_info.value.raw_arguments == bad_args
            finally:
                await gw_bad.close()

        # 2. finish_reason == "length" 截断半截工具调用直接丢弃不报错
        trunc_sse = _comp_sse(
            [
                {"id": "c_len", "choices": [{"index": 0, "delta": {"content": "前文"}, "finish_reason": None}]},
                {
                    "id": "c_len",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_len",
                                        "type": "function",
                                        "function": {"name": "edit", "arguments": '{"a": '},
                                    }
                                ]
                            },
                            "finish_reason": "length",
                        }
                    ],
                },
            ]
        )
        gw_len = _make_gw(trunc_sse)
        try:
            msg_len = await gw_len.invoke(
                Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])])
            )
            assert msg_len.text == "前文"
            assert msg_len.tool_calls == []
            assert msg_len.has_valid_replay_alignment() is True
        finally:
            await gw_len.close()

        # 3. 空响应抛 EMPTY_RESPONSE
        empty_sse = _comp_sse(
            [{"id": "c_empty", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
        )
        gw_empty = _make_gw(empty_sse)
        try:
            with pytest.raises(LlmError) as empty_exc:
                await gw_empty.invoke(
                    Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])])
                )
            assert empty_exc.value.code == ErrorCode.EMPTY_RESPONSE
        finally:
            await gw_empty.close()

        # 4. content_filter、纯 delta.refusal 与混合文本+refusal 均严格产出 UsageChunk 后接唯一 FinishChunk
        cf_sse = _comp_sse(
            [{"id": "c_cf", "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]}]
        )
        gw_cf = _make_gw(cf_sse)
        try:
            chunks_cf = [
                ch
                async for ch in gw_cf.stream(
                    Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="x")])])
                )
            ]
            assert isinstance(chunks_cf[-2], UsageChunk)
            assert isinstance(chunks_cf[-1], FinishChunk)
            assert chunks_cf[-1].finish_reason == FinishReason.CONTENT_FILTER
            assert sum(isinstance(c, FinishChunk) for c in chunks_cf) == 1
        finally:
            await gw_cf.close()

        refusal_sse = _comp_sse(
            [
                {"id": "c_ref", "choices": [{"index": 0, "delta": {"refusal": "无法协助该请求"}, "finish_reason": None}]},
                {"id": "c_ref", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
        )
        gw_ref = _make_gw(refusal_sse)
        try:
            chunks_ref = [
                ch
                async for ch in gw_ref.stream(
                    Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="x")])])
                )
            ]
            assert isinstance(chunks_ref[-2], UsageChunk)
            assert isinstance(chunks_ref[-1], FinishChunk)
            assert chunks_ref[-1].finish_reason == FinishReason.REFUSAL
            assert sum(isinstance(c, FinishChunk) for c in chunks_ref) == 1
        finally:
            await gw_ref.close()

        mixed_refusal_sse = _comp_sse(
            [
                {"id": "c_mix", "choices": [{"index": 0, "delta": {"content": "前缀文本。"}, "finish_reason": None}]},
                {"id": "c_mix", "choices": [{"index": 0, "delta": {"refusal": "后续被拒答"}, "finish_reason": None}]},
                {"id": "c_mix", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
        )
        gw_mix = _make_gw(mixed_refusal_sse)
        try:
            chunks_mix = [
                ch
                async for ch in gw_mix.stream(
                    Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="x")])])
                )
            ]
            assert isinstance(chunks_mix[-2], UsageChunk)
            assert isinstance(chunks_mix[-1], FinishChunk)
            assert chunks_mix[-1].finish_reason == FinishReason.REFUSAL
            msg_mix = await gw_mix.invoke(
                Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="x")])])
            )
            assert "前缀文本。" in msg_mix.text
            assert "后续被拒答" in msg_mix.text
            assert msg_mix.has_valid_replay_alignment() is True
        finally:
            await gw_mix.close()

        # 5. 交错块流（思考 -> 文本 -> 思考，以及 文本 -> 工具调用 -> 文本）均不丢内容且保持回放对齐
        interleaved_sse = _comp_sse(
            [
                {"id": "c_il", "choices": [{"index": 0, "delta": {"reasoning_content": "思1"}, "finish_reason": None}]},
                {"id": "c_il", "choices": [{"index": 0, "delta": {"content": "文1"}, "finish_reason": None}]},
                {"id": "c_il", "choices": [{"index": 0, "delta": {"reasoning_content": "思2"}, "finish_reason": None}]},
                {
                    "id": "c_il",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_il",
                                        "type": "function",
                                        "function": {"name": "read", "arguments": '{"file_path": "a.py"}'},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {"id": "c_il", "choices": [{"index": 0, "delta": {"content": "文2"}, "finish_reason": "tool_calls"}]},
            ]
        )
        gw_il = CompletionGateway.from_preset(
            "deepseek",
            api_key="ds-key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=interleaved_sse,
                )
            ),
        )
        try:
            msg_il = await gw_il.invoke(
                Request(model="deepseek-reasoner", messages=[Message(role=Role.USER, blocks=[TextBlock(text="go")])])
            )
            assert msg_il.thinking == "思1思2"
            assert msg_il.text == "文1文2"
            assert len(msg_il.tool_calls) == 1
            assert msg_il.has_valid_replay_alignment() is True
        finally:
            await gw_il.close()

        # 6. 流中错误载荷
        err_sse = _comp_sse(
            [{"error": {"type": "server_error", "message": "upstream crash"}}],
            include_done=False,
        )
        gw_err = _make_gw(err_sse)
        try:
            with pytest.raises(LlmError) as err_exc:
                await gw_err.invoke(
                    Request(model="gpt-4o", messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])])
                )
            assert err_exc.value.code == ErrorCode.PROVIDER_ERROR
        finally:
            await gw_err.close()

        # 6. 不支持 reasoning_effort 发包前直接报错
        call_count: int = 0

        def _counting_handler(req: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(500)

        gw_effort = CompletionGateway.from_preset(
            "openai",
            api_key="oa-key",
            transport=httpx.MockTransport(_counting_handler),
        )
        gw_bad_hdr = CompletionGateway.from_preset(
            "openai",
            api_key="oa-key",
            dialect=CompletionsDialect(
                extra_headers={"X-DeepSeek-Harness-Flag": "1"}
            ),
            transport=httpx.MockTransport(_counting_handler),
        )
        try:
            with pytest.raises(LlmError) as e1:
                await gw_effort.invoke(
                    Request(
                        model="gpt-4o",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                        reasoning_effort="high",
                    )
                )
            assert e1.value.code == ErrorCode.UNSUPPORTED_REASONING_EFFORT

            with pytest.raises(LlmError) as e2:
                await gw_effort.invoke(
                    Request(
                        model="o3",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                        reasoning_effort="off",
                    )
                )
            assert e2.value.code == ErrorCode.UNSUPPORTED_REASONING_EFFORT

            with pytest.raises(LlmError) as e3:
                await gw_bad_hdr.invoke(
                    Request(
                        model="gpt-4o",
                        messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
                    )
                )
            assert e3.value.code == ErrorCode.INVALID_REQUEST
            assert call_count == 0
        finally:
            await gw_effort.close()
            await gw_bad_hdr.close()

    asyncio.run(_run())


def test_completions_aba_cross_model_degradation_and_list_models() -> None:
    captured_ds: list[dict[str, Any]] = []
    captured_zp: list[dict[str, Any]] = []

    ds_think_sse = _comp_sse(
        [
            {"id": "d1", "choices": [{"index": 0, "delta": {"reasoning_content": "私有思维链"}, "finish_reason": None}]},
            {"id": "d1", "choices": [{"index": 0, "delta": {"content": "回答"}, "finish_reason": "stop"}]},
        ]
    )
    zp_think_sse = _comp_sse(
        [
            {"id": "z1", "choices": [{"index": 0, "delta": {"reasoning_content": "智谱思考"}, "finish_reason": None}]},
            {"id": "z1", "choices": [{"index": 0, "delta": {"content": "智谱回答"}, "finish_reason": "stop"}]},
        ]
    )

    def _ds_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "deepseek-reasoner"}]})
        captured_ds.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=ds_think_sse if len(captured_ds) == 1 else _simple_ok_sse(),
        )

    def _zp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"error": {"type": "authentication_error", "message": "bad token"}},
            )
        captured_zp.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=zp_think_sse if len(captured_zp) == 1 else _simple_ok_sse(),
        )

    async def _run() -> None:
        ds_gw = CompletionGateway.from_preset(
            "deepseek",
            api_key="ds-key",
            transport=httpx.MockTransport(_ds_handler),
        )
        # 选用同样启用 requires_reasoning_content_on_assistant 的智谱作为 B 端，杜绝假通过
        zp_gw = CompletionGateway.from_preset(
            "zhipu",
            api_key="zp-key",
            transport=httpx.MockTransport(_zp_handler),
        )
        try:
            u1 = Message(role=Role.USER, blocks=[TextBlock(text="q1")])
            u2 = Message(role=Role.USER, blocks=[TextBlock(text="q2")])

            asst_a = await ds_gw.invoke(Request(model="deepseek-reasoner", messages=[u1]))
            snapshot: str = asst_a.model_dump_json()

            # 先验证 B 端对自身消息确实会回传 reasoning_content
            asst_b = await zp_gw.invoke(Request(model="glm-4.7", messages=[u1]))
            await zp_gw.invoke(Request(model="glm-4.7", messages=[u1, asst_b, u2]))
            assert captured_zp[1]["messages"][1]["reasoning_content"] == "智谱思考"

            # A -> B：DeepSeek 消息发往同样需要 reasoning_content 的智谱时必须跨信任域剥离，且不改原对象
            await zp_gw.invoke(Request(model="glm-4.7", messages=[u1, asst_a, u2]))
            assert "reasoning_content" not in captured_zp[2]["messages"][1]
            assert asst_a.model_dump_json() == snapshot

            # B -> A：切回 DeepSeek 无损恢复 reasoning_content 回传
            await ds_gw.invoke(Request(model="deepseek-reasoner", messages=[u1, asst_a, u2]))
            assert captured_ds[1]["messages"][1]["reasoning_content"] == "私有思维链"

            models = await ds_gw.list_models()
            assert len(models) == 1
            assert models[0].id == "deepseek-reasoner"
            assert models[0].context_window == 128_000

            with pytest.raises(LlmError) as auth_exc:
                await zp_gw.list_models()
            assert auth_exc.value.code == ErrorCode.AUTHENTICATION_ERROR
        finally:
            await ds_gw.close()
            await zp_gw.close()

    asyncio.run(_run())
