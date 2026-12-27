"""请求前缀稳定性（最终出站载荷）离线回归测试。"""

import asyncio
from collections.abc import Generator
from contextlib import AsyncExitStack
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any
import zlib

import httpx
import pytest

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import AttachmentKind, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.gateways.anthropic_gateway import AnthropicGateway
from vnag.gateways.deepseek_gateway import DeepseekGateway
from vnag.local import LocalTool
import vnag.mcp as mcp_mod
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolOutput,
    ToolResult,
    Usage,
)
from vnag.policy import PathPolicy

_DUMMY_SDK: mcp_mod.McpSdk = mcp_mod.McpSdk(None, None, None, None, None)


# --- 离线 PNG 与出站 SSE / Wire 捕获夹具 ---


def _make_tiny_png() -> bytes:
    """构造最小合法 1x1 RGB PNG 字节，供 read_image 附件剥离测试使用。"""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc: int = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr: bytes = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat: bytes = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _completion_sse(
    *,
    response_id: str,
    content: str = "",
    thinking: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    usage: Usage | None = None,
) -> bytes:
    """构造 OpenAI / DeepSeek Chat Completions 离线 SSE 响应字节流。"""
    chunks: list[dict[str, Any]] = []
    if thinking:
        chunks.append({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "deepseek-chat",
            "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": thinking}, "finish_reason": None}],
        })
    if content:
        chunks.append({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "deepseek-chat",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        })
    if tool_calls:
        for idx, tc in enumerate(tool_calls):
            chunks.append({
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "deepseek-chat",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }]
                    },
                    "finish_reason": None,
                }],
            })
    chunks.append({
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "deepseek-chat",
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    })
    u: Usage = usage or Usage(input_tokens=100, output_tokens=20)
    chunks.append({
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "deepseek-chat",
        "choices": [],
        "usage": {
            "prompt_tokens": u.total_input_tokens,
            "completion_tokens": u.output_tokens,
            "prompt_cache_hit_tokens": u.cache_read_tokens,
            "prompt_tokens_details": {
                "cached_tokens": u.cache_read_tokens,
                "cache_write_tokens": u.cache_write_tokens,
            },
        },
    })
    return "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks).encode("utf-8") + b"data: [DONE]\n\n"


def _anthropic_sse(
    *,
    response_id: str,
    content: str = "",
    thinking: str = "",
    signature: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    stop_reason: str = "end_turn",
    usage: Usage | None = None,
) -> bytes:
    """构造 Anthropic / DeepSeek `/anthropic` Messages 离线 SSE 响应字节流。"""
    u: Usage = usage or Usage(input_tokens=100, output_tokens=20)
    events: list[tuple[str, dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": response_id,
                    "type": "message",
                    "role": "assistant",
                    "model": "deepseek-chat",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": u.input_tokens,
                        "output_tokens": 0,
                        "cache_read_input_tokens": u.cache_read_tokens,
                        "cache_creation_input_tokens": u.cache_write_tokens,
                    },
                },
            },
        )
    ]
    block_idx: int = 0
    if thinking:
        events.append((
            "content_block_start",
            {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}},
        ))
        events.append((
            "content_block_delta",
            {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": thinking}},
        ))
        if signature:
            events.append((
                "content_block_delta",
                {"type": "content_block_delta", "index": block_idx, "delta": {"type": "signature_delta", "signature": signature}},
            ))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
        block_idx += 1
    if content:
        events.append((
            "content_block_start",
            {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}},
        ))
        events.append((
            "content_block_delta",
            {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": content}},
        ))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
        block_idx += 1
    if tool_calls:
        for tc in tool_calls:
            events.append((
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": {}},
                },
            ))
            events.append((
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                },
            ))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
            block_idx += 1
    events.append((
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": u.output_tokens},
        },
    ))
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(
        f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        for event_name, payload in events
    ).encode("utf-8")


def _make_wire_gateway(
    protocol: str,
    responses: list[bytes],
    *,
    models: list[ModelInfo] | None = None,
    enable_cache: bool | None = None,
) -> tuple[BaseGateway, list[bytes]]:
    """构造绑定 httpx.MockTransport 的真实 DeepseekGateway / AnthropicGateway，捕获最终出站 HTTP JSON 字节。"""
    captured_bodies: list[bytes] = []
    queue: list[bytes] = list(responses)

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(request.content)
        if not queue:
            raise AssertionError(f"No scripted HTTP SSE response left (captured {len(captured_bodies)} requests)")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=queue.pop(0),
        )

    transport = httpx.MockTransport(_handler)
    mock_http_client = httpx.Client(transport=transport)
    model_list: list[ModelInfo] = models or [
        ModelInfo(id="deepseek-chat", provider="deepseek", name="deepseek-chat", context_window=128_000, max_output_tokens=8192)
    ]

    if protocol == "deepseek_completion":
        from openai import OpenAI

        gw: BaseGateway = DeepseekGateway("DeepSeek")
        assert isinstance(gw, DeepseekGateway)
        gw.reasoning_effort = "high"
        gw.client = OpenAI(api_key="test-key-never-logged", base_url="https://api.deepseek.com", http_client=mock_http_client)
        gw.list_models = lambda: list(model_list)  # type: ignore[method-assign]
        return gw, captured_bodies

    if protocol in {"deepseek_anthropic", "anthropic_cached"}:
        from anthropic import Anthropic

        gw_a = AnthropicGateway("Anthropic")
        gw_a.base_url = "https://api.deepseek.com/anthropic" if protocol == "deepseek_anthropic" else "https://api.anthropic.com"
        gw_a.reasoning_effort = "high" if protocol == "deepseek_anthropic" else "off"
        gw_a.enable_cache = (protocol == "anthropic_cached") if enable_cache is None else enable_cache
        gw_a.client = Anthropic(api_key="test-key-never-logged", base_url=gw_a.base_url, http_client=mock_http_client)
        gw_a.list_models = lambda: list(model_list)  # type: ignore[method-assign]
        return gw_a, captured_bodies

    raise ValueError(f"Unknown protocol: {protocol}")


def _wire_bytes(obj: Any) -> bytes:
    """保留字典键序编码为紧凑 UTF-8 JSON 字节，确保键序变化必被检出。"""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _first_wire_change(
    prev_raw: bytes,
    cur_raw: bytes,
    *,
    protocol: str,
) -> tuple[str | None, int | None, str]:
    """
    比较两次真实出站 HTTP JSON 载荷的公共前缀，定位首个变化区段与下标。

    返回 `(section, index, detail)`：
    - 公共前缀字节级一致（仅追加新消息）时返回 `(None, None, "")`；
    - 否则返回首个变化的区段 (`"system"` / `"tools"` / `"messages"`)、0-based 下标与简短定位信息。
    """
    prev: dict[str, Any] = json.loads(prev_raw.decode("utf-8"))
    cur: dict[str, Any] = json.loads(cur_raw.decode("utf-8"))

    # 1. 系统提示词区段
    if protocol == "deepseek_completion":
        prev_msgs: list[dict[str, Any]] = prev.get("messages", [])
        cur_msgs: list[dict[str, Any]] = cur.get("messages", [])
        prev_sys: Any = prev_msgs[0] if prev_msgs and prev_msgs[0].get("role") == "system" else None
        cur_sys: Any = cur_msgs[0] if cur_msgs and cur_msgs[0].get("role") == "system" else None
        msg_start: int = 1 if prev_sys is not None and cur_sys is not None else 0
    else:
        prev_sys = prev.get("system")
        cur_sys = cur.get("system")
        prev_msgs = prev.get("messages", [])
        cur_msgs = cur.get("messages", [])
        msg_start = 0

    if _wire_bytes(prev_sys) != _wire_bytes(cur_sys):
        return "system", 0, "system prompt bytes diverged"

    # 2. 工具定义区段（严格按实际发送顺序逐项字节比对）
    prev_tools: list[Any] = prev.get("tools", [])
    cur_tools: list[Any] = cur.get("tools", [])
    shared_tools: int = min(len(prev_tools), len(cur_tools))
    for idx in range(shared_tools):
        if _wire_bytes(prev_tools[idx]) != _wire_bytes(cur_tools[idx]):
            return "tools", idx, f"tools[{idx}] bytes diverged"
    if len(prev_tools) != len(cur_tools):
        return "tools", shared_tools, f"tools count changed {len(prev_tools)} -> {len(cur_tools)}"

    # 3. 历史消息区段（检查已有消息公共前缀是否保持字节级一致）
    shared_msgs: int = min(len(prev_msgs), len(cur_msgs))
    for idx in range(msg_start, shared_msgs):
        if _wire_bytes(prev_msgs[idx]) != _wire_bytes(cur_msgs[idx]):
            return "messages", idx, f"messages[{idx}] bytes diverged"
    if len(cur_msgs) < len(prev_msgs):
        return "messages", len(cur_msgs), f"messages shrunk {len(prev_msgs)} -> {len(cur_msgs)}"

    return None, None, ""


def _raw_json_field_bytes(raw: bytes, field_name: str) -> bytes | None:
    """从原始 HTTP JSON 字节中直接提取顶层字段的未经重编码原始切片，以捕获空白与转义漂移。"""
    text: str = raw.decode("utf-8")
    marker: str = f'"{field_name}":'
    pos: int = text.find(marker)
    if pos < 0:
        return None
    start: int = pos + len(marker)
    while start < len(text) and text[start] in " \t\r\n":
        start += 1
    decoder = json.JSONDecoder()
    _, end = decoder.raw_decode(text, start)
    return text[start:end].encode("utf-8")


def _assert_wire_prefix_stable(prev_raw: bytes, cur_raw: bytes, *, protocol: str, context: str = "") -> None:
    """断言两次出站载荷的系统提示、工具定义与已有消息公共前缀保持字节级一致（含原始 tools 字节核验）。"""
    section, idx, detail = _first_wire_change(prev_raw, cur_raw, protocol=protocol)
    assert section is None, f"[{protocol}] {context} 非预期前缀漂移: section={section}, index={idx}, {detail}"
    assert _raw_json_field_bytes(prev_raw, "tools") == _raw_json_field_bytes(cur_raw, "tools"), (
        f"[{protocol}] {context} 原始 HTTP tools JSON 字节（含空白/转义）发生漂移"
    )


def _assert_wire_first_change(
    prev_raw: bytes,
    cur_raw: bytes,
    *,
    protocol: str,
    expected_section: str,
    expected_index: int,
) -> None:
    """断言两次出站载荷的首个变化精确落在预期区段与下标。"""
    section, idx, detail = _first_wire_change(prev_raw, cur_raw, protocol=protocol)
    assert (section, idx) == (expected_section, expected_index), (
        f"[{protocol}] 预期首个变化 ({expected_section}, {expected_index})，"
        f"实际 ({section}, {idx}) ({detail})"
    )


def _write_mcp_config(home_dir: Path, servers: dict[str, Any]) -> None:
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / "mcp_config.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


# --- F-1：最终出站载荷前缀稳定性回归测试 ---


@pytest.mark.parametrize("protocol", ["deepseek_completion", "deepseek_anthropic"])
def test_f1_wire_append_only_multiturn_tools_and_session_reload(
    tmp_path: Path,
    protocol: str,
) -> None:
    """验证多轮对话追加、并发只读工具调用结果追加、以及 Session 保存重载后最终出站前缀严格字节级一致。"""
    def _echo_a(text: str, count: int = 1) -> str:
        return f"A:{text}*{count}"

    def _echo_b(keyword: str) -> str:
        return f"B:{keyword}"

    tool_a = LocalTool(_echo_a, name="probe_a", description="只读探测 A", concurrency_safe=True)
    tool_b = LocalTool(_echo_b, name="probe_b", description="只读探测 B", concurrency_safe=True)

    sse = _completion_sse if protocol == "deepseek_completion" else _anthropic_sse
    tool_stop = "tool_calls" if protocol == "deepseek_completion" else "tool_use"
    end_stop = "stop" if protocol == "deepseek_completion" else "end_turn"
    stop_kw = "finish_reason" if protocol == "deepseek_completion" else "stop_reason"

    responses: list[bytes] = [
        # Turn 1 step 1: 并发调用两个只读工具（含中文参数）
        sse(
            response_id="r1",
            thinking="先并行查两个工具",
            tool_calls=[
                {"id": "call_1", "name": "probe_a", "arguments": {"text": "中文参数", "count": 2}},
                {"id": "call_2", "name": "probe_b", "arguments": {"keyword": "关键指标"}},
            ],
            usage=Usage(input_tokens=500, output_tokens=40),
            **{stop_kw: tool_stop},
        ),
        # Turn 1 step 2: 正常收尾
        sse(
            response_id="r2",
            thinking="整理结论",
            content="第一轮完成。",
            usage=Usage(input_tokens=80, cache_read_tokens=500, output_tokens=30),
            **{stop_kw: end_stop},
        ),
        # Turn 2: 纯文本多轮追加
        sse(
            response_id="r3",
            thinking="继续回答",
            content="第二轮完成。",
            usage=Usage(input_tokens=60, cache_read_tokens=600, output_tokens=25),
            **{stop_kw: end_stop},
        ),
    ]

    gw, captured = _make_wire_gateway(protocol, responses)
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent: TaskAgent | None = None
    try:
        engine.init()
        engine.register_tool(tool_a)
        engine.register_tool(tool_b)
        profile = Profile(
            name="出站前缀稳定测试",
            prompt="你是稳定前缀测试助手。",
            tools=["probe_b", "probe_a"],
            max_tokens=1024,
        )
        assert engine.add_profile(profile) is True
        agent = engine.create_agent(profile, save=True)
        agent.set_model("deepseek-chat")

        assert agent.invoke("第一轮提问").content == "第一轮完成。"
        assert agent.invoke("第二轮提问").content == "第二轮完成。"
        assert len(captured) == 3

        # Turn 1 step 1 -> Turn 1 step 2（追加 assistant tool_calls + tool_results）必须严格字节级一致
        _assert_wire_prefix_stable(captured[0], captured[1], protocol=protocol, context="工具调用与结果追加")
        # Turn 1 step 2 -> Turn 2（追加 assistant 终答 + 新 user 消息）必须严格字节级一致
        _assert_wire_prefix_stable(captured[1], captured[2], protocol=protocol, context="多轮对话仅追加")
        session_id: str = agent.id
    finally:
        if agent is not None:
            agent.close()
        engine.close()

    # 全新引擎进程从磁盘 Session JSON 重载后继续第三轮：已有前缀必须与重载前最后一次请求字节级一致
    reload_resp: list[bytes] = [
        sse(
            response_id="r4",
            content="重载后第三轮完成。",
            usage=Usage(input_tokens=50, cache_read_tokens=700, output_tokens=20),
            **{stop_kw: end_stop},
        )
    ]
    gw2, captured2 = _make_wire_gateway(protocol, reload_resp)
    engine2 = AgentEngine(gw2, home_dir=tmp_path)
    reloaded: TaskAgent | None = None
    try:
        engine2.init()
        engine2.register_tool(tool_a)
        engine2.register_tool(tool_b)
        reloaded = engine2.get_agent(session_id)
        assert reloaded is not None
        assert reloaded.invoke("重载后第三轮提问").content == "重载后第三轮完成。"
        assert len(captured2) == 1
        _assert_wire_prefix_stable(captured[2], captured2[0], protocol=protocol, context="Session 保存与重载")
    finally:
        if reloaded is not None:
            reloaded.close()
        engine2.close()


@pytest.mark.parametrize("protocol", ["deepseek_completion", "deepseek_anthropic"])
def test_f1_wire_mcp_reconnect_key_order_registration_order_and_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    """验证 MCP 并发连接完成顺序、配置注册顺序、重连换序及 inputSchema 嵌套键序变化下，出站 tools 字节级一致。"""
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: _DUMMY_SDK)

    sse = _completion_sse if protocol == "deepseek_completion" else _anthropic_sse
    stop_kw = "finish_reason" if protocol == "deepseek_completion" else "stop_reason"
    end_stop = "stop" if protocol == "deepseek_completion" else "end_turn"

    # 两组等价但嵌套键序与 required 顺序完全相反的 inputSchema
    schema_v1: dict[str, Any] = {
        "type": "object",
        "properties": {
            "alpha": {"type": "string", "description": "字段 A"},
            "beta": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "boolean"}},
                "required": ["x", "y"],
            },
        },
        "required": ["alpha", "beta"],
    }
    schema_v2_reordered: dict[str, Any] = {
        "required": ["beta", "alpha"],
        "properties": {
            "beta": {
                "required": ["y", "x"],
                "properties": {"y": {"type": "boolean"}, "x": {"type": "integer"}},
                "type": "object",
            },
            "alpha": {"description": "字段 A", "type": "string"},
        },
        "type": "object",
    }

    state: dict[str, Any] = {
        "order": {"srv_a": ["z_op", "a_op"], "srv_b": ["m_op", "b_op"]},
        "schema_variant": "v1",
        "delay_server": "srv_a",
    }

    class _SchemaSession:
        def __init__(self, server_name: str) -> None:
            self._server_name = server_name

        async def list_tools(self, cursor: str | None = None) -> Any:
            raw_schema = schema_v1 if state["schema_variant"] == "v1" else schema_v2_reordered
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(name=t, description=f"{self._server_name}:{t}", inputSchema=raw_schema)
                    for t in state["order"][self._server_name]
                ],
                nextCursor=None,
            )

        async def call_tool(self, name: str, arguments: dict[str, Any], read_timeout_seconds: Any = None) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")])

    async def _open_session(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if config.name == state["delay_server"]:
            await asyncio.sleep(0.03)
        return _SchemaSession(config.name)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_session)

    # 引擎 1：mcp_config 顺序为 srv_b, srv_a，AgentTool 注册顺序为 helper_b, helper_a
    home1: Path = tmp_path / "run1"
    _write_mcp_config(home1, {"srv_b": {"command": "b"}, "srv_a": {"command": "a"}})
    gw1, cap1 = _make_wire_gateway(
        protocol,
        [
            sse(response_id="m1", content="ok1", **{stop_kw: end_stop}),
            sse(response_id="m2", content="ok2", **{stop_kw: end_stop}),
        ],
    )
    engine1 = AgentEngine(gw1, home_dir=home1)
    agent1: TaskAgent | None = None
    try:
        engine1.init()
        sub_profile = Profile(name="子代理", prompt="子提示", tools=[])
        engine1.register_tool(AgentTool(engine1, sub_profile, "deepseek-chat", name="helper_b", description="B"))
        engine1.register_tool(AgentTool(engine1, sub_profile, "deepseek-chat", name="helper_a", description="A"))
        profile = Profile(
            name="MCP前缀测试",
            prompt="你是测试助手。",
            tools=["srv_b_m_op", "srv_a_z_op", "srv_a_a_op", "srv_b_b_op", "agent_helper-b", "agent_helper-a"],
            max_tokens=1024,
        )
        agent1 = engine1.create_agent(profile, save=False)
        agent1.set_model("deepseek-chat")

        assert agent1.invoke("首轮").content == "ok1"

        # 重连 srv_a：服务端换序返回同类工具，且 inputSchema 内部字典键序与 required 顺序完全倒置
        state["order"]["srv_a"] = ["a_op", "z_op"]
        state["schema_variant"] = "v2"
        engine1.reconnect_mcp_server("srv_a")
        assert agent1.invoke("重连后第二轮").content == "ok2"

        _assert_wire_prefix_stable(cap1[0], cap1[1], protocol=protocol, context="MCP 重连换序与 inputSchema 键序变化")
        expected_tool_names: list[str] = [
            "srv_a_a_op", "srv_a_z_op", "srv_b_b_op", "srv_b_m_op", "delegate",
        ]
        wire_tools_1 = json.loads(cap1[0].decode("utf-8"))["tools"]
        actual_names_1 = [
            t["function"]["name"] if protocol == "deepseek_completion" else t["name"]
            for t in wire_tools_1
        ]
        assert actual_names_1 == expected_tool_names
        final_tool = wire_tools_1[-1]
        delegation = final_tool["function"]["parameters"] if protocol == "deepseek_completion" else final_tool["input_schema"]
        assert delegation["properties"]["agent"]["enum"] == ["agent_helper-a", "agent_helper-b"]
        first_params = wire_tools_1[0]["function"]["parameters"] if protocol == "deepseek_completion" else wire_tools_1[0]["input_schema"]
        assert list(first_params["properties"].keys()) == ["alpha", "beta"]
        assert first_params["required"] == ["alpha", "beta"]
        assert first_params["properties"]["beta"]["required"] == ["x", "y"]
    finally:
        if agent1 is not None:
            agent1.close()
        engine1.close()

    # 引擎 2：反序配置 srv_a, srv_b、反转并发完成竞态、反序注册 AgentTool，出站 tools 必须与引擎 1 字节级一致
    home2: Path = tmp_path / "run2"
    _write_mcp_config(home2, {"srv_a": {"command": "a"}, "srv_b": {"command": "b"}})
    state["delay_server"] = "srv_b"
    state["order"] = {"srv_a": ["a_op", "z_op"], "srv_b": ["b_op", "m_op"]}
    state["schema_variant"] = "v2"

    gw2, cap2 = _make_wire_gateway(protocol, [sse(response_id="m3", content="ok3", **{stop_kw: end_stop})])
    engine2 = AgentEngine(gw2, home_dir=home2)
    agent2: TaskAgent | None = None
    try:
        engine2.init()
        sub_profile = Profile(name="子代理", prompt="子提示", tools=[])
        engine2.register_tool(AgentTool(engine2, sub_profile, "deepseek-chat", name="helper_a", description="A"))
        engine2.register_tool(AgentTool(engine2, sub_profile, "deepseek-chat", name="helper_b", description="B"))
        profile = Profile(
            name="MCP前缀测试",
            prompt="你是测试助手。",
            tools=["srv_a_a_op", "srv_b_b_op", "srv_a_z_op", "srv_b_m_op", "agent_helper-a", "agent_helper-b"],
            max_tokens=1024,
        )
        agent2 = engine2.create_agent(profile, save=False)
        agent2.set_model("deepseek-chat")
        assert agent2.invoke("首轮").content == "ok3"

        _assert_wire_prefix_stable(cap1[0], cap2[0], protocol=protocol, context="不同 MCP 配置顺序/并发竞态/AgentTool 注册顺序")
    finally:
        if agent2 is not None:
            agent2.close()
        engine2.close()


@pytest.mark.parametrize("protocol", ["deepseek_completion", "deepseek_anthropic"])
def test_f1_wire_skill_refresh_stability_and_expected_change_boundary(
    tmp_path: Path,
    protocol: str,
) -> None:
    """验证技能正文修改保持零前缀漂移；技能增删或描述变更时 system 不变，首个变化精确位于 get_skill 工具槽位。"""
    skills_dir: Path = tmp_path / "skills"
    (skills_dir / "alpha").mkdir(parents=True)
    (skills_dir / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: 初版 Alpha\n---\n正文 v1。\n",
        encoding="utf-8",
    )

    sse = _completion_sse if protocol == "deepseek_completion" else _anthropic_sse
    stop_kw = "finish_reason" if protocol == "deepseek_completion" else "stop_reason"
    end_stop = "stop" if protocol == "deepseek_completion" else "end_turn"

    gw, captured = _make_wire_gateway(
        protocol,
        [
            sse(response_id="s1", content="r1", **{stop_kw: end_stop}),
            sse(response_id="s2", content="r2", **{stop_kw: end_stop}),
            sse(response_id="s3", content="r3", **{stop_kw: end_stop}),
            sse(response_id="s4", content="r4", **{stop_kw: end_stop}),
        ],
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent: TaskAgent | None = None
    try:
        engine.init()
        profile = Profile(name="技能前缀测试", prompt="你是技能助手。", tools=["read"], use_skills=True, max_tokens=1024)
        agent = engine.create_agent(profile, save=False)
        agent.set_model("deepseek-chat")

        # 1. 基线轮
        assert agent.invoke("轮 1").content == "r1"

        # 2. 仅修改技能 Level-2 正文并刷新：system、tools 与历史均必须保持字节级稳定
        (skills_dir / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: 初版 Alpha\n---\n正文 v2（大改但不改名称与简介）。\n",
            encoding="utf-8",
        )
        assert engine.reload_skills() == ["alpha"]
        assert agent.invoke("轮 2").content == "r2"
        _assert_wire_prefix_stable(captured[0], captured[1], protocol=protocol, context="仅改技能正文后刷新")

        # 3. 修改简介并新增技能 beta：system 必须保持不变，首个变化位于 tools[1]（即末尾 get_skill）
        (skills_dir / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: 升级 Alpha\n---\n正文 v2。\n",
            encoding="utf-8",
        )
        (skills_dir / "beta").mkdir(parents=True)
        (skills_dir / "beta" / "SKILL.md").write_text(
            "---\nname: beta\ndescription: 新增 Beta\n---\nBeta 正文。\n",
            encoding="utf-8",
        )
        assert engine.reload_skills() == ["alpha", "beta"]
        assert agent.invoke("轮 3").content == "r3"
        _assert_wire_first_change(captured[1], captured[2], protocol=protocol, expected_section="tools", expected_index=1)

        # 4. 删除技能 beta 后刷新：system 仍不变，首个变化仍精确位于 tools[1]（get_skill）
        (skills_dir / "beta" / "SKILL.md").unlink()
        assert engine.reload_skills() == ["alpha"]
        assert agent.invoke("轮 4").content == "r4"
        _assert_wire_first_change(captured[2], captured[3], protocol=protocol, expected_section="tools", expected_index=1)
    finally:
        if agent is not None:
            agent.close()
        engine.close()


@pytest.mark.parametrize("protocol", ["deepseek_completion", "deepseek_anthropic"])
def test_f1_wire_pruning_attachment_strip_and_compaction_boundaries(
    tmp_path: Path,
    protocol: str,
) -> None:
    """验证剪枝、附件剥离、摘要压缩的首个变化位置符合预期，且步间摘要跨轮及重载后不发生非预期摘要头改写。"""
    sse = _completion_sse if protocol == "deepseek_completion" else _anthropic_sse
    tool_stop = "tool_calls" if protocol == "deepseek_completion" else "tool_use"
    end_stop = "stop" if protocol == "deepseek_completion" else "end_turn"
    stop_kw = "finish_reason" if protocol == "deepseek_completion" else "stop_reason"

    big_text: str = "X" * 10_000
    img_path: Path = tmp_path / "sample.png"
    img_path.write_bytes(_make_tiny_png())

    def _big_tool(tag: str) -> str:
        return f"{tag}:{big_text}"

    def _img_tool(tag: str) -> ToolOutput:
        return ToolOutput(
            content=f"image:{tag}",
            attachments=[Attachment(kind=AttachmentKind.IMAGE, name=f"{tag}.png", mime="image/png", path=str(img_path))],
        )

    big_tool = LocalTool(_big_tool, name="big_tool", description="返回超长文本")
    img_tool = LocalTool(_img_tool, name="img_tool", description="返回图片附件")

    # 1. Stage 1 文本剪枝：system 与 tools 不变，首个变化精确落在被剪枝的 tool result 消息下标
    gw_prune, cap_prune = _make_wire_gateway(
        protocol,
        [
            sse(
                response_id="p1",
                tool_calls=[{"id": "c1", "name": "big_tool", "arguments": {"tag": "t1"}}],
                usage=Usage(input_tokens=300, output_tokens=20),
                **{stop_kw: tool_stop},
            ),
            sse(
                response_id="p2",
                content="已读取长输出",
                usage=Usage(input_tokens=2600, output_tokens=20),
                **{stop_kw: end_stop},
            ),
            sse(
                response_id="p3",
                content="剪枝后第二轮完成",
                usage=Usage(input_tokens=1500, output_tokens=20),
                **{stop_kw: end_stop},
            ),
        ],
    )
    eng_p = AgentEngine(gw_prune, home_dir=tmp_path / "prune", path_policy=PathPolicy(cwd=tmp_path, home_dir=tmp_path / "prune"))
    ag_p: TaskAgent | None = None
    try:
        eng_p.init()
        eng_p.register_tool(big_tool)
        profile_p = Profile(
            name="剪枝边界测试",
            prompt="你是测试助手。",
            tools=["big_tool"],
            max_tokens=512,
            compaction_threshold=2000,
            compaction_turns=2,
        )
        ag_p = eng_p.create_agent(profile_p, save=False)
        ag_p.set_model("deepseek-chat")
        assert ag_p.invoke("获取大日志").content == "已读取长输出"
        assert ag_p.invoke("请总结要点").content == "剪枝后第二轮完成"
        assert len(cap_prune) == 3
        # Chat Completions: [0=system, 1=user, 2=assistant(tool_call), 3=tool(big_tool)] -> index 3
        # Anthropic Messages: system 在顶层，messages=[0=user, 1=assistant(tool_use), 2=user(tool_result)] -> index 2
        expected_prune_idx: int = 3 if protocol == "deepseek_completion" else 2
        _assert_wire_first_change(
            cap_prune[1],
            cap_prune[2],
            protocol=protocol,
            expected_section="messages",
            expected_index=expected_prune_idx,
        )
    finally:
        if ag_p is not None:
            ag_p.close()
        eng_p.close()

    # 2. Stage 1 历史图片附件剥离（Anthropic Messages 原生支持工具图片附件）
    if protocol == "deepseek_anthropic":
        gw_img, cap_img = _make_wire_gateway(
            protocol,
            [
                sse(
                    response_id="i1",
                    tool_calls=[{"id": "ic1", "name": "img_tool", "arguments": {"tag": "img1"}}],
                    usage=Usage(input_tokens=200, output_tokens=20),
                    stop_reason="tool_use",
                ),
                sse(response_id="i2", content="图1完成", usage=Usage(input_tokens=1500, output_tokens=20), stop_reason="end_turn"),
                sse(
                    response_id="i3",
                    tool_calls=[{"id": "ic2", "name": "img_tool", "arguments": {"tag": "img2"}}],
                    usage=Usage(input_tokens=1500, output_tokens=20),
                    stop_reason="tool_use",
                ),
                sse(response_id="i4", content="图2完成", usage=Usage(input_tokens=2800, output_tokens=20), stop_reason="end_turn"),
                sse(
                    response_id="i5",
                    tool_calls=[{"id": "ic3", "name": "img_tool", "arguments": {"tag": "img3"}}],
                    usage=Usage(input_tokens=2800, output_tokens=20),
                    stop_reason="tool_use",
                ),
                sse(response_id="i6", content="图3完成", usage=Usage(input_tokens=4200, output_tokens=20), stop_reason="end_turn"),
                sse(response_id="i7", content="剥离旧图后完成", usage=Usage(input_tokens=3000, output_tokens=20), stop_reason="end_turn"),
            ],
        )
        eng_i = AgentEngine(gw_img, home_dir=tmp_path / "img", path_policy=PathPolicy(cwd=tmp_path, home_dir=tmp_path / "img"))
        ag_i: TaskAgent | None = None
        try:
            eng_i.init()
            eng_i.register_tool(img_tool)
            profile_i = Profile(
                name="附件剥离测试",
                prompt="你是图片测试助手。",
                tools=["img_tool"],
                max_tokens=512,
                compaction_threshold=3500,
                compaction_turns=3,
            )
            ag_i = eng_i.create_agent(profile_i, save=False)
            ag_i.set_model("deepseek-chat")
            assert ag_i.invoke("看图1").content == "图1完成"
            assert ag_i.invoke("看图2").content == "图2完成"
            assert ag_i.invoke("看图3").content == "图3完成"
            assert ag_i.invoke("基于三张图总结").content == "剥离旧图后完成"
            # 图 1 对应的 tool_result 位于 Anthropic messages[2]；触发剥离后首个变化精确在 messages[2]
            _assert_wire_first_change(
                cap_img[5],
                cap_img[6],
                protocol=protocol,
                expected_section="messages",
                expected_index=2,
            )
            body_after = json.loads(cap_img[6].decode("utf-8"))
            assert "historical tool attachments omitted" in json.dumps(body_after["messages"][2], ensure_ascii=False)
        finally:
            if ag_i is not None:
                ag_i.close()
            eng_i.close()

    # 3. Stage 2 步间摘要压缩 + 跨轮延续 + Session 重载稳定性（复现并验证摘要头不漂移）
    small_model = [ModelInfo(id="custom-small-model", provider="deepseek", name="custom-small-model", context_window=8_000, max_output_tokens=512)]
    gw_comp, cap_comp = _make_wire_gateway(
        protocol,
        [
            # Turn 1 step 1
            sse(
                response_id="c1",
                tool_calls=[{"id": "tc1", "name": "big_tool", "arguments": {"tag": "s1"}}],
                usage=Usage(input_tokens=500, output_tokens=20),
                **{stop_kw: tool_stop},
            ),
            # Turn 1 step 2
            sse(
                response_id="c2",
                tool_calls=[{"id": "tc2", "name": "big_tool", "arguments": {"tag": "s2"}}],
                usage=Usage(input_tokens=3000, output_tokens=20),
                **{stop_kw: tool_stop},
            ),
            # Turn 1 step 3（高输入超过 0.8 预算且仅靠剪枝无法缓解，触发步间 Stage 2 摘要）
            sse(
                response_id="c3",
                tool_calls=[{"id": "tc3", "name": "big_tool", "arguments": {"tag": "s3"}}],
                usage=Usage(input_tokens=7500, output_tokens=20),
                **{stop_kw: tool_stop},
            ),
            # 摘要模型调用（无工具）
            sse(
                response_id="csum",
                content="已完成步骤1与步骤2的压缩摘要。",
                usage=Usage(input_tokens=2000, output_tokens=50),
                **{stop_kw: end_stop},
            ),
            # Turn 1 step 4（摘要提交后首步）
            sse(
                response_id="c4",
                content="单轮压缩后结束。",
                usage=Usage(input_tokens=1500, output_tokens=30),
                **{stop_kw: end_stop},
            ),
            # Turn 2（用户追加新一轮消息：摘要消息不应被意外改写！）
            sse(
                response_id="c5",
                content="第二轮延续完成。",
                usage=Usage(input_tokens=100, cache_read_tokens=1500, output_tokens=25),
                **{stop_kw: end_stop},
            ),
        ],
        models=small_model,
    )
    comp_home: Path = tmp_path / "comp"
    eng_c = AgentEngine(gw_comp, home_dir=comp_home, path_policy=PathPolicy(cwd=tmp_path, home_dir=comp_home))
    ag_c: TaskAgent | None = None
    try:
        eng_c.init()
        eng_c.register_tool(big_tool)
        profile_c = Profile(
            name="步间摘要稳定性测试",
            prompt="你是摘要测试助手。",
            tools=["big_tool"],
            max_tokens=512,
            compaction_ratio=0.8,
        )
        assert eng_c.add_profile(profile_c) is True
        ag_c = eng_c.create_agent(profile_c, save=True)
        ag_c.set_model("custom-small-model")

        assert ag_c.invoke("原始大任务目标").content == "单轮压缩后结束。"
        assert ag_c.session.summary == "已完成步骤1与步骤2的压缩摘要。"
        assert len(cap_comp) == 5  # step1, step2, step3, summary_call, step4

        # 摘要生效前后（step3 -> step4）：system 与 tools 不变，首个变化精确位于摘要消息槽位（messages[1] / messages[0]）
        expected_summary_idx: int = 1 if protocol == "deepseek_completion" else 0
        _assert_wire_first_change(
            cap_comp[2],
            cap_comp[4],
            protocol=protocol,
            expected_section="messages",
            expected_index=expected_summary_idx,
        )

        # Turn 2 紧接 Turn 1（未触发新摘要）：摘要消息与后续保留前缀必须保持字节级一致，且包含完整原始目标与摘要正文
        assert ag_c.invoke("继续补测试").content == "第二轮延续完成。"
        assert len(cap_comp) == 6
        _assert_wire_prefix_stable(cap_comp[4], cap_comp[5], protocol=protocol, context="步间摘要后进入下一轮对话")
        summary_wire_t1 = json.loads(cap_comp[4].decode("utf-8"))["messages"][expected_summary_idx]
        summary_text_t1 = json.dumps(summary_wire_t1, ensure_ascii=False)
        assert "[当前任务原始目标]" in summary_text_t1
        assert "原始大任务目标" in summary_text_t1
        assert "[历史进展摘要]" in summary_text_t1
        assert "已完成步骤1与步骤2的压缩摘要。" in summary_text_t1
        saved_sid: str = ag_c.id
    finally:
        if ag_c is not None:
            ag_c.close()
        eng_c.close()

    # Session 重载后执行 Turn 3：摘要消息与已有历史仍必须保持字节级一致，且保留原始目标与摘要正文
    gw_c2, cap_c2 = _make_wire_gateway(
        protocol,
        [sse(response_id="c6", content="重载后第三轮完成。", usage=Usage(input_tokens=80, cache_read_tokens=1600, output_tokens=20), **{stop_kw: end_stop})],
        models=small_model,
    )
    eng_c2 = AgentEngine(gw_c2, home_dir=comp_home, path_policy=PathPolicy(cwd=tmp_path, home_dir=comp_home))
    ag_c2: TaskAgent | None = None
    try:
        eng_c2.init()
        eng_c2.register_tool(big_tool)
        ag_c2 = eng_c2.get_agent(saved_sid)
        assert ag_c2 is not None
        assert ag_c2.invoke("重载后第三轮").content == "重载后第三轮完成。"
        _assert_wire_prefix_stable(cap_comp[5], cap_c2[0], protocol=protocol, context="步间摘要跨轮后 Session 重载")
        summary_text_reloaded = json.dumps(json.loads(cap_c2[0].decode("utf-8"))["messages"][expected_summary_idx], ensure_ascii=False)
        assert "原始大任务目标" in summary_text_reloaded
        assert "已完成步骤1与步骤2的压缩摘要。" in summary_text_reloaded
    finally:
        if ag_c2 is not None:
            ag_c2.close()
        eng_c2.close()



def test_f1_wire_anthropic_native_cache_control_stability(tmp_path: Path) -> None:
    """验证原生 Anthropic（enable_cache=True）多轮追加时 system、tools 断点字节一致且旧消息不发生非预期改写。"""
    gw, captured = _make_wire_gateway(
        "anthropic_cached",
        [
            _anthropic_sse(response_id="ac1", content="第一轮答复", usage=Usage(input_tokens=400, cache_write_tokens=800, output_tokens=20)),
            _anthropic_sse(response_id="ac2", content="第二轮答复", usage=Usage(input_tokens=50, cache_read_tokens=1200, output_tokens=20)),
            _anthropic_sse(response_id="ac3", content="第三轮答复", usage=Usage(input_tokens=50, cache_read_tokens=1300, output_tokens=20)),
        ],
        enable_cache=True,
    )
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent: TaskAgent | None = None
    try:
        engine.init()
        profile = Profile(name="原生缓存断点测试", prompt="你是缓存断点测试助手。", tools=["read", "grep"], max_tokens=1024)
        agent = engine.create_agent(profile, save=False)
        agent.set_model("claude-sonnet-4-5")

        assert agent.invoke("轮 1").content == "第一轮答复"
        assert agent.invoke("轮 2").content == "第二轮答复"
        assert agent.invoke("轮 3").content == "第三轮答复"
        assert len(captured) == 3

        b1, b2, b3 = (json.loads(raw.decode("utf-8")) for raw in captured)
        # system（带 ephemeral 断点）、tools（末项带 ephemeral 断点）与移动末消息断点在三轮间均正确贴入且前缀稳定
        assert _wire_bytes(b1["system"]) == _wire_bytes(b2["system"]) == _wire_bytes(b3["system"])
        assert _wire_bytes(b1["tools"]) == _wire_bytes(b2["tools"]) == _wire_bytes(b3["tools"])
        assert b1["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert b1["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        for body in (b1, b2, b3):
            assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        # 轮 2 与轮 3 共享的早期历史 messages[0..1]（不含移动的末消息断点）严格字节级一致
        assert _wire_bytes(b2["messages"][0]) == _wire_bytes(b3["messages"][0])
        assert _wire_bytes(b2["messages"][1]) == _wire_bytes(b3["messages"][1])
    finally:
        if agent is not None:
            agent.close()
        engine.close()



def test_m1_canonicalize_schema_preserves_data_keywords_and_input_immutability() -> None:
    raw_input: dict[str, Any] = {
        "required": ["b", "a"],
        "type": "object",
        "properties": {
            "mode": {"const": {"required": ["z", "a"]}},
            "choices": {"enum": [{"required": ["z", "a"]}]},
            "fallback": {"default": {"required": ["z", "a"]}},
            "samples": {"examples": [{"required": ["z", "a"]}]},
            "nested": {
                "type": "object",
                "required": ["y", "x"],
                "properties": {"y": {"type": "integer"}, "x": {"type": "string"}},
            },
        },
        "dependentRequired": {"b": ["y", "x"]},
    }
    snapshot_before: str = json.dumps(raw_input, ensure_ascii=False)
    normalized: dict[str, Any] = mcp_mod._canonicalize_schema(raw_input)

    # 原始入参绝不被原地修改
    assert json.dumps(raw_input, ensure_ascii=False) == snapshot_before
    # Schema 关键字位置的 required 与 dependentRequired 被规范化排序
    assert normalized["required"] == ["a", "b"]
    assert normalized["properties"]["nested"]["required"] == ["x", "y"]
    assert normalized["dependentRequired"]["b"] == ["x", "y"]
    # 数据关键字（const/enum/default/examples）内部名为 required 的数组保持原序，不改变 Schema 语义
    assert normalized["properties"]["mode"]["const"]["required"] == ["z", "a"]
    assert normalized["properties"]["choices"]["enum"][0]["required"] == ["z", "a"]
    assert normalized["properties"]["fallback"]["default"]["required"] == ["z", "a"]
    assert normalized["properties"]["samples"]["examples"][0]["required"] == ["z", "a"]


class _CacheTestGateway(BaseGateway):
    default_name: str = "CacheTest"
    default_setting: dict[str, Any] = {}

    def __init__(self, steps: list[list[Delta] | Exception]) -> None:
        self._steps: list[list[Delta] | Exception] = list(steps)
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if not self._steps:
            raise AssertionError("No scripted step left")
        nxt = self._steps.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        yield from nxt

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="m1", provider="test", name="m1", context_window=8_000, max_output_tokens=512)]


def test_m2_m3_summary_anchor_with_steer_reload_fork_and_manual_override(tmp_path: Path) -> None:
    gw = _CacheTestGateway([])
    eng = AgentEngine(gw, home_dir=tmp_path)
    ag: TaskAgent | None = None
    reloaded: TaskAgent | None = None
    try:
        eng.init()
        profile = Profile(name="锚点边界测试", prompt="系统提示", tools=["read"])
        assert eng.add_profile(profile) is True
        ag = eng.create_agent(profile, save=True)
        ag.set_model("m1")
        # 构造 Turn 1: 原目标 A -> 工具1 -> steer B -> 工具2 -> 工具3；切点落于工具3（越过 B）
        ag.session.messages = [
            Message(role=Role.SYSTEM, content="系统提示"),
            Message(role=Role.USER, content="原始目标 A"),
            Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "a"})]),
            Message(role=Role.USER, tool_results=[ToolResult(id="c1", name="read", content="r1")]),
            Message(role=Role.USER, content="转向约束 B"),
            Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c2", name="read", arguments={"path": "b"})]),
            Message(role=Role.USER, tool_results=[ToolResult(id="c2", name="read", content="r2")]),
            Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c3", name="read", arguments={"path": "c"})]),
            Message(role=Role.USER, tool_results=[ToolResult(id="c3", name="read", content="r3")]),
            Message(role=Role.ASSISTANT, content="Turn 1 结束"),
        ]
        ag.round_start = 1
        ag.round_prompt = "原始目标 A"
        ag._commit_compaction("步间摘要正文", preserve_start=7)

        in_mem_summary: str = ag._get_request_messages()[1].content
        assert "[当前任务原始目标]\n原始目标 A" in in_mem_summary
        assert "[最新轮中转向要求（优先级高于原始目标）]\n转向约束 B" in in_mem_summary
        assert "步间摘要正文" in in_mem_summary

        # 下标 5 和 9 都是工具配对边界。下标 7 恰好等于摘要偏移，出站仅包含系统提示与摘要。
        f_before = ag.fork(message_count=5, save=False)
        f_exact = ag.fork(message_count=7, save=True)
        f_after = ag.fork(message_count=9, save=True)
        try:
            assert f_before.session.summary == ""
            assert f_exact._summary_anchor is None
            exact_messages = f_exact._get_request_messages()
            assert [(msg.role, msg.content) for msg in exact_messages] == [
                (Role.SYSTEM, "系统提示"),
                (Role.USER, "[vnag:session_summary]\n步间摘要正文"),
            ]
            assert f_after._get_request_messages()[1].content == in_mem_summary
            f_exact_id, f_after_id = f_exact.id, f_after.id
        finally:
            f_before.close()
            f_exact.close()
            f_after.close()

        # 如果当前轮起点已在保留窗口内，手改摘要后只发送摘要正文。
        ag.session.summary = "手工替换后的新摘要"
        ag.round_start = 9
        assert ag._get_request_messages()[1].content == "[vnag:session_summary]\n手工替换后的新摘要"
        sid: str = ag.id
    finally:
        if ag is not None:
            ag.close()
        eng.close()

    # 新引擎冷加载后：跳过工具后 steer B，准确恢复原始目标 A 与转向约束 B；且 fork(offset) 重载行为一致
    eng2 = AgentEngine(_CacheTestGateway([]), home_dir=tmp_path)
    try:
        eng2.init()
        reloaded = eng2.get_agent(sid)
        assert reloaded is not None
        assert reloaded._get_request_messages()[1].content == in_mem_summary

        r_exact = eng2.get_agent(f_exact_id)
        r_after = eng2.get_agent(f_after_id)
        assert r_exact is not None and r_after is not None
        try:
            assert r_exact._summary_anchor is None
            assert r_exact._get_request_messages() == exact_messages
            assert r_after._get_request_messages()[1].content == in_mem_summary
        finally:
            r_exact.close()
            r_after.close()

        # 分别改动摘要与偏移，出站都应回退到重载时识别的当前轮输入 B。
        reloaded.session.summary = "手工替换后的新摘要"
        assert reloaded._get_request_messages()[1].content == (
            "[vnag:session_summary]\n[当前任务原始目标]\n转向约束 B\n\n[历史进展摘要]\n手工替换后的新摘要"
        )

        reloaded.session.summary = "步间摘要正文"
        assert reloaded._get_request_messages()[1].content == in_mem_summary

        reloaded.session.offset = 5
        offset_messages = reloaded._get_request_messages()
        assert offset_messages[1].content == (
            "[vnag:session_summary]\n[当前任务原始目标]\n转向约束 B\n\n[历史进展摘要]\n步间摘要正文"
        )
        assert offset_messages[2].tool_calls[0].id == "c2"
    finally:
        if reloaded is not None:
            reloaded.close()
        eng2.close()


