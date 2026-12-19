import ast
import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from vnag.constant import ErrorCode, FinishReason, Role
from vnag.gateway import (
    BaseGateway,
    BlockAssembler,
    LlmError,
    parse_tool_arguments,
)
from vnag.gateways._sse import (
    classify_http_error,
    iter_sse_events,
    parse_retry_after,
)
from vnag.gateways.catalog import (
    CompletionsDialect,
    MessagesDialect,
    get_model_info,
    get_preset,
    list_presets,
    list_static_models,
    merge_model_infos,
)
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.messages_gateway import MessagesGateway
from vnag.object import (
    BlockEndChunk,
    BlockStartChunk,
    Chunk,
    FinishChunk,
    Message,
    ModelInfo,
    ReplayBlockMeta,
    ReplayEnvelope,
    Request,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ToolArgsDeltaChunk,
    Usage,
    UsageChunk,
)

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


class _ChunkedAsyncStream(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[bytes],
        *,
        delay: float = 0.0,
        stall_after: int | None = None,
    ) -> None:
        self._chunks: list[bytes] = chunks
        self._delay: float = delay
        self._stall_after: int | None = stall_after
        self.closed: bool = False
        self.stalled_event: asyncio.Event = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            yield chunk
            if self._stall_after is not None and idx == self._stall_after:
                self.stalled_event.set()
                await asyncio.Future()

    async def aclose(self) -> None:
        self.closed = True


def _make_response(
    stream: httpx.AsyncByteStream,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    merged_headers: dict[str, str] = {"content-type": "text/event-stream"}
    if headers:
        merged_headers.update(headers)
    return httpx.Response(
        status_code=status_code,
        headers=merged_headers,
        stream=stream,
        request=httpx.Request("POST", "https://example.test/stream"),
    )


def test_sse_utf8_split_crlf_multiline_heartbeat_and_unterminated_tail() -> None:
    async def _run() -> None:
        # 构造跨包拆分的 UTF-8 BOM、多字节中文、CRLF 跨块折行、多行 data、注释与 ping 心跳、未闭合尾帧
        hello_bytes: bytes = "你好世界".encode()
        chunks: list[bytes] = [
            b"\xef\xbb",
            b"\xbf: heartbeat comment\r\n",
            b"event: ping\r\ndata: {}\r\n\r\n",
            b"id: 42\r\nevent: update\r\ndata: " + hello_bytes[:2],
            hello_bytes[2:6] + b"\r",
            b"\ndata: " + hello_bytes[6:8],
            hello_bytes[8:] + b"\r\n\r\n",
            b"data: trailing-without-blank-line",
        ]
        stream = _ChunkedAsyncStream(chunks)
        response = _make_response(stream)

        events = [event async for event in iter_sse_events(response, idle_timeout=5.0)]
        assert stream.closed is True
        assert len(events) == 1
        assert events[0].event == "update"
        assert events[0].event_id == "42"
        assert events[0].data == "你好\n世界"

    asyncio.run(_run())


def test_sse_disguised_http_200_json_and_inband_error_event() -> None:
    async def _run() -> None:
        # 情况 1：HTTP 200 + application/json 伪装限流错误体
        resp_json = _make_response(
            _ChunkedAsyncStream(
                [
                    json.dumps(
                        {
                            "error": {
                                "type": "rate_limit_error",
                                "message": "too many requests",
                            }
                        }
                    ).encode("utf-8")
                ]
            ),
            status_code=200,
            headers={
                "content-type": "application/json",
                "retry-after": "3.5",
                "x-request-id": "req-json-200",
            },
        )
        with pytest.raises(LlmError) as exc_info:
            _ = [event async for event in iter_sse_events(resp_json)]
        assert exc_info.value.code == ErrorCode.RATE_LIMITED
        assert exc_info.value.retry_after == pytest.approx(3.5)
        assert exc_info.value.request_id == "req-json-200"

        # 情况 2：HTTP 200 + 谎称 text/event-stream 但载荷为裸 JSON 上下文溢出错误（含跨包拆分的中文字符）
        zh_err: bytes = "中文上下文超限: This model maximum context length is 128000 tokens".encode()
        raw_json_err: bytes = b'{"error":{"type":"invalid_request_error","message":"' + zh_err + b'"}}'
        # 故意在首个中文字符的第 2 字节处截断，验证原始字节前缀不损坏 UTF-8
        split_at: int = len(b'{"error":{"type":"invalid_request_error","message":"') + 2
        resp_fake_sse = _make_response(
            _ChunkedAsyncStream(
                [
                    b"\xef\xbb",
                    b"\xbf" + raw_json_err[:split_at],
                    raw_json_err[split_at:],
                ]
            ),
            status_code=200,
            headers={"content-type": "text/event-stream"},
        )
        with pytest.raises(LlmError) as exc_info_2:
            _ = [event async for event in iter_sse_events(resp_fake_sse)]
        assert exc_info_2.value.code == ErrorCode.CONTEXT_WINDOW_EXCEEDED
        assert "中文上下文超限" in exc_info_2.value.message
        assert "\ufffd" not in exc_info_2.value.message

        # 情况 3：正常 SSE 流中途出现 event: error（JSON 与纯文本安全拦截）
        resp_inband = _make_response(
            _ChunkedAsyncStream(
                [
                    b'event: ok\ndata: {"x":1}\n\n',
                    b'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"server busy"}}\n\n',
                ]
            ),
            headers={"x-custom-request-id": "req-inband-1"},
        )
        collected = []
        with pytest.raises(LlmError) as exc_info_3:
            async for event in iter_sse_events(resp_inband):
                collected.append(event)
        assert len(collected) == 1
        assert exc_info_3.value.code == ErrorCode.PROVIDER_ERROR
        assert exc_info_3.value.request_id == "req-inband-1"

        resp_plain_safety = _make_response(
            _ChunkedAsyncStream([b"event: error\ndata: content_policy_violation\n\n"]),
        )
        with pytest.raises(LlmError) as exc_info_4:
            _ = [event async for event in iter_sse_events(resp_plain_safety)]
        assert exc_info_4.value.code == ErrorCode.CONTENT_REFUSED

        # 情况 4：超大 HTTP 500 错误体受 64 KiB 有界读取约束，到达上限后立即停止读取并关闭流
        pulled_chunks: int = 0

        class _HugeErrorStream(httpx.AsyncByteStream):
            def __init__(self) -> None:
                self.closed: bool = False

            async def __aiter__(self) -> AsyncIterator[bytes]:
                nonlocal pulled_chunks
                for _ in range(50):
                    pulled_chunks += 1
                    yield b"E" * 8192

            async def aclose(self) -> None:
                self.closed = True

        huge_stream = _HugeErrorStream()
        with pytest.raises(LlmError) as huge_exc:
            _ = [
                ev
                async for ev in iter_sse_events(
                    _make_response(huge_stream, status_code=500)
                )
            ]
        assert huge_exc.value.code == ErrorCode.PROVIDER_ERROR
        assert huge_stream.closed is True
        assert pulled_chunks <= 9

    asyncio.run(_run())


def test_sse_http_error_classification_secret_masking_and_retry_after() -> None:
    future_dt: datetime = datetime.now(UTC) + timedelta(seconds=120)
    date_header = httpx.Headers({"Retry-After": format_datetime(future_dt, usegmt=True)})
    parsed_date: float | None = parse_retry_after(date_header)
    assert parsed_date is not None and 60.0 < parsed_date <= 125.0
    assert parse_retry_after(httpx.Headers({"Retry-After": "0"})) is None
    assert parse_retry_after(httpx.Headers({"Retry-After": "not-a-date"})) is None

    auth_err = classify_http_error(
        401,
        '{"error": {"message": "Invalid Bearer tok-secret987654, key sk-proj-abc123456789xyz, \\"api_key\\": \\"my-super-secret-value\\""}}',
        httpx.Headers({"request-id": "req-401"}),
    )
    assert auth_err.code == ErrorCode.AUTHENTICATION_ERROR
    for leaked in (
        "tok-secret987654",
        "secret9876",
        "sk-proj-abc123456789xyz",
        "proj-abc123",
        "my-super-secret-value",
        "super-secret",
    ):
        assert leaked not in auth_err.message
    assert auth_err.request_id == "req-401"

    perm_err = classify_http_error(403, '{"error":{"message":"forbidden"}}', httpx.Headers())
    assert perm_err.code == ErrorCode.PERMISSION_DENIED

    refused_err = classify_http_error(
        400,
        '{"error":{"code":"content_policy_violation","message":"blocked by safety review"}}',
        httpx.Headers(),
    )
    assert refused_err.code == ErrorCode.CONTENT_REFUSED

    bad_req = classify_http_error(
        400,
        '{"error":{"type":"invalid_request_error","message":"missing model"}}',
        httpx.Headers(),
    )
    assert bad_req.code == ErrorCode.INVALID_REQUEST

    srv_err = classify_http_error(503, "Service Unavailable", httpx.Headers())
    assert srv_err.code == ErrorCode.PROVIDER_ERROR


def test_sse_idle_timeout_heartbeat_reset_and_cancel_closes_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        # 确定性验证每块读取（含注释与 ping 心跳）均独立开启新的 asyncio.timeout(idle_timeout)
        real_timeout = asyncio.timeout
        recorded_timeouts: list[float | None] = []

        def _spy_timeout(delay: float | None) -> asyncio.Timeout:
            recorded_timeouts.append(delay)
            return real_timeout(delay)

        monkeypatch.setattr(asyncio, "timeout", _spy_timeout)
        hb_stream = _ChunkedAsyncStream(
            [
                b": keep-alive\n\n",
                b": keep-alive\n\n",
                b"event: ping\ndata: {}\n\n",
                b"data: ok\n\n",
            ]
        )
        hb_events = [
            ev
            async for ev in iter_sse_events(
                _make_response(hb_stream),
                idle_timeout=12.5,
            )
        ]
        monkeypatch.setattr(asyncio, "timeout", real_timeout)
        assert [ev.data for ev in hb_events] == ["ok"]
        assert hb_stream.closed is True
        # 4 个字节块 + 1 次 EOF 探测，共刷新 5 次独立空闲超时窗口
        assert recorded_timeouts == [12.5] * 5

        # 卡死流触发逐块空闲超时并立即关闭底层流
        stall_stream = _ChunkedAsyncStream([b"data: first\n\n"], stall_after=0)
        seen: list[str] = []
        with pytest.raises(LlmError) as exc_info:
            async for ev in iter_sse_events(
                _make_response(stall_stream),
                idle_timeout=0.05,
            ):
                seen.append(ev.data)
        assert seen == ["first"]
        assert exc_info.value.code == ErrorCode.TIMEOUT
        assert stall_stream.closed is True

        # 取消任务时立即调用底层流 aclose()
        cancel_stream = _ChunkedAsyncStream([b"data: one\n\n"], stall_after=0)

        async def _consume() -> None:
            async for _ in iter_sse_events(
                _make_response(cancel_stream),
                idle_timeout=10.0,
            ):
                pass

        task: asyncio.Task[None] = asyncio.create_task(_consume())
        await cancel_stream.stalled_event.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancel_stream.closed is True

    asyncio.run(_run())


def test_block_assembler_and_base_gateway_invoke() -> None:
    assert parse_tool_arguments("read", '{"file_path": "a.py"}') == {"file_path": "a.py"}
    huge_int_json: str = '{"n": ' + ("9" * 5000) + "}"
    for bad_raw in (
        "",
        "{broken",
        "[1, 2]",
        '"str"',
        "null",
        "123",
        '{"x": NaN}',
        '{"x": [Infinity]}',
        '{"x": -Infinity}',
        huge_int_json,
    ):
        with pytest.raises(LlmError) as exc_info:
            parse_tool_arguments("read", bad_raw)
        assert exc_info.value.code == ErrorCode.INVALID_TOOL_ARGUMENTS
        assert exc_info.value.raw_arguments == bad_raw

    # 验证 FinishReason.LENGTH 丢弃半截工具调用并同步对齐 ReplayEnvelope
    assembler = BlockAssembler()
    assembler.push(BlockStartChunk(index=0, block_type="thinking"))
    assembler.push(ThinkingDeltaChunk(index=0, text="思考中"))
    assembler.push(
        BlockEndChunk(
            index=0,
            block=ThinkingBlock(text="思考中"),
            replay_meta=ReplayBlockMeta(kind="thinking", signature="sig-1"),
        )
    )
    assembler.push(BlockStartChunk(index=1, block_type="text"))
    assembler.push(TextDeltaChunk(index=1, text="部分正文"))
    assembler.push(
        BlockEndChunk(
            index=1,
            block=TextBlock(text="部分正文"),
            replay_meta=ReplayBlockMeta(kind="text"),
        )
    )
    assembler.push(
        BlockStartChunk(index=2, block_type="tool_call", call_id="c1", tool_name="edit")
    )
    assembler.push(ToolArgsDeltaChunk(index=2, arguments_delta='{"file_path": "a.p'))
    assembler.push(UsageChunk(usage=Usage(input_tokens=10, output_tokens=20)))
    assembler.push(
        FinishChunk(
            finish_reason=FinishReason.LENGTH,
            replay=ReplayEnvelope(
                protocol="messages",
                provider="deepseek",
                model="deepseek-v4-pro",
                blocks=[
                    ReplayBlockMeta(kind="thinking", signature="sig-1"),
                    ReplayBlockMeta(kind="text"),
                    ReplayBlockMeta(kind="tool_call"),
                ],
            ),
        )
    )

    msg: Message = assembler.to_message()
    assert msg.role == Role.ASSISTANT
    assert msg.thinking == "思考中"
    assert msg.text == "部分正文"
    assert msg.tool_calls == []
    assert msg.has_valid_replay_alignment() is True
    assert msg.replay is not None and len(msg.replay.blocks) == 2
    assert msg.source is not None and msg.source.provider == "deepseek"
    assert [b.type for b in assembler.interrupted_blocks()] == ["thinking", "text"]

    # 验证 BaseGateway.invoke() 聚合单次 stream()
    class _FakeGateway(BaseGateway):
        async def stream(self, request: Request) -> AsyncIterator[Chunk]:
            yield BlockStartChunk(index=0, block_type="text")
            yield TextDeltaChunk(index=0, text="hello ")
            yield TextDeltaChunk(index=0, text="world")
            yield BlockEndChunk(
                index=0,
                block=TextBlock(text="hello world"),
                replay_meta=ReplayBlockMeta(kind="text"),
            )
            yield UsageChunk(usage=Usage(input_tokens=5, output_tokens=2))
            yield FinishChunk(
                finish_reason=FinishReason.STOP,
                replay=ReplayEnvelope(
                    protocol="completions",
                    provider="fake",
                    model=request.model,
                    blocks=[ReplayBlockMeta(kind="text")],
                ),
            )

        async def list_models(self) -> list[ModelInfo]:
            return []

    async def _invoke_run() -> None:
        gw = _FakeGateway()
        result: Message = await gw.invoke(
            Request(
                model="m1",
                messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
            )
        )
        assert result.text == "hello world"
        assert result.usage == Usage(input_tokens=5, output_tokens=2)
        assert result.source is not None and result.source.model == "m1"

    asyncio.run(_invoke_run())


def test_catalog_presets_and_merge_model_infos() -> None:
    msg_presets = {p.name for p in list_presets(protocol="messages")}
    assert {"deepseek", "anthropic", "minimax", "zhipu", "kimi"}.issubset(msg_presets)

    comp_presets = {p.name for p in list_presets(protocol="completions")}
    assert {
        "openai",
        "deepseek",
        "minimax",
        "zhipu",
        "kimi",
        "bailian",
        "volcengine",
        "openrouter",
    }.issubset(comp_presets)

    assert isinstance(get_preset("deepseek", protocol="messages").dialect, MessagesDialect)
    assert isinstance(get_preset("openai", protocol="completions").dialect, CompletionsDialect)
    assert get_preset("moonshot", protocol="messages").provider == "kimi"
    assert get_preset("qwen", protocol="completions").provider == "bailian"

    with pytest.raises(KeyError):
        get_preset("unknown-vendor", protocol="messages")
    with pytest.raises(KeyError):
        get_preset("anthropic", protocol="completions")

    ds_info = get_model_info("deepseek", "deepseek-v4-pro")
    assert ds_info is not None
    assert ds_info.context_window == 1_048_576
    assert "medium" not in ds_info.reasoning_efforts

    dynamic = [
        ModelInfo(id="deepseek-v4-pro", provider="deepseek"),
        ModelInfo(id="custom-live-model", provider="deepseek", name="Custom"),
    ]
    static = list_static_models("deepseek")
    merged = merge_model_infos(dynamic, static)
    assert len(merged) == 2
    assert merged[0].context_window == 1_048_576
    assert merged[0].default_reasoning_effort == "high"
    assert merged[1].id == "custom-live-model"
    # 确保预设返回深拷贝，修改嵌套字典不污染后续查询
    preset_copy = get_preset("deepseek", protocol="messages")
    preset_copy.dialect.extra_headers["x-mutated"] = "bad"
    assert "x-mutated" not in get_preset("deepseek", protocol="messages").dialect.extra_headers
    assert all(
        "x-mutated" not in p.dialect.extra_headers
        for p in list_presets(protocol="messages")
    )

    # 遍历全部内置预设与对应静态型号，验证默认请求（未指定 reasoning_effort）均能正常构建且透传 read 超时
    async def _verify_all_presets() -> None:
        for preset in list_presets():
            static_list = list_static_models(preset.provider)
            assert static_list
            seen_timeouts: list[dict[str, Any]] = []

            def _ok_handler(
                req: httpx.Request,
                proto: str = preset.protocol,
                bag: list[dict[str, Any]] = seen_timeouts,
            ) -> httpx.Response:
                bag.append(dict(req.extensions.get("timeout", {})))
                if proto == "messages":
                    payload = (
                        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","usage":{}}}\n\n'
                        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"ok"}}\n\n'
                        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
                        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                    )
                else:
                    payload = (
                        b'data: {"id":"c","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=payload,
                )

            gw: BaseGateway
            if preset.protocol == "messages":
                gw = MessagesGateway.from_preset(
                    preset.name,
                    api_key="k",
                    idle_timeout=42.0,
                    transport=httpx.MockTransport(_ok_handler),
                )
            else:
                gw = CompletionGateway.from_preset(
                    preset.name,
                    api_key="k",
                    idle_timeout=42.0,
                    transport=httpx.MockTransport(_ok_handler),
                )
            try:
                for model in static_list:
                    msg = await gw.invoke(
                        Request(
                            model=model.id,
                            messages=[Message(role=Role.USER, blocks=[TextBlock(text="ping")])],
                        )
                    )
                    assert msg.text == "ok"
                assert all(t.get("read") == 42.0 for t in seen_timeouts)
            finally:
                await gw.close()

    asyncio.run(_verify_all_presets())


def test_gateways_architecture_guard_no_provider_branches_and_import_isolation() -> None:
    # AST 静态守卫：协议逻辑源码中绝不允许针对厂商名字符串做条件分支
    forbidden_vendors: set[str] = {
        "deepseek",
        "anthropic",
        "openai",
        "minimax",
        "zhipu",
        "kimi",
        "moonshot",
        "bailian",
        "qwen",
        "volcengine",
        "openrouter",
        "claude",
        "glm",
    }
    logic_files: list[Path] = [
        _REPO_ROOT / "vnag" / "gateways" / "_sse.py",
        _REPO_ROOT / "vnag" / "gateways" / "messages_gateway.py",
        _REPO_ROOT / "vnag" / "gateways" / "completion_gateway.py",
    ]
    for path in logic_files:
        tree: ast.AST = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Compare, ast.MatchValue)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        lowered: str = sub.value.lower()
                        assert lowered not in forbidden_vendors, (
                            f"{path.name}:{getattr(sub, 'lineno', 0)} 出现禁止的厂商名条件判断: {sub.value!r}"
                        )

    # 独立子进程守卫：import vnag 与 vnag.gateway 不加载 httpx
    probe = (
        "import json, sys\n"
        "import vnag\n"
        "import vnag.gateway\n"
        'print(json.dumps({"httpx_loaded": "httpx" in sys.modules}))\n'
    )
    env: dict[str, str] = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload: dict[str, Any] = json.loads(proc.stdout)
    assert payload["httpx_loaded"] is False
