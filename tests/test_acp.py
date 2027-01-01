# VNAG ACP v1 stdio 服务端离线 L1 单元测试

import base64
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, wait
from contextlib import closing
from functools import partial
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import IO, Any
from unittest.mock import Mock
import zlib

import pytest

from vnag.acp.config import (
    DEFAULT_PROFILE_NAME,
    MAX_CATALOG_MODELS,
    PermissionMode,
    build_config_options,
)
from vnag.acp.bridge import normalize_server_name, parse_acp_mcp_servers
from vnag.acp.protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    RESOURCE_NOT_FOUND,
    AcpRpcError,
)
from vnag.acp.server import AcpServer
from vnag.acp.transport import StdioJsonRpcTransport
from vnag.acp.updates import AcpTurnTracer, sanitize_tool_input
from vnag.agent import AgentTool
from vnag.compaction import CONTEXT_UPDATE_PREFIX, SUMMARY_PREFIX
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine, TaskManager
from vnag.gateway import BaseGateway
from vnag.mcp import McpManager
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    SessionMeta,
    ToolCall,
    ToolError,
    ToolResult,
    ToolSchema,
    Usage,
)
from vnag.policy import PathPolicy
from vnag.profile import SHELL_TOOL
from vnag.window import WindowAgent, WindowEngine


class _ScriptGateway(BaseGateway):
    def __init__(
        self,
        name: str,
        models: list[ModelInfo],
        scripts: list[list[Delta] | Callable[[Request], Generator[Delta]]] | None = None,
    ) -> None:
        self.default_name = name
        self.gateway_name = name
        self._models = list(models)
        self._scripts = list(scripts or [])
        self.requests: list[Request] = []
        self.logs: list[str] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if not self._scripts:
            yield Delta(
                id="d-default",
                content="done",
                finish_reason=FinishReason.STOP,
                usage=Usage(input_tokens=10, output_tokens=5),
            )
            return
        nxt = self._scripts.pop(0)
        if callable(nxt):
            yield from nxt(request)
        else:
            yield from nxt

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)

    def write_log(self, text: str) -> None:
        self.logs.append(text)


class _ByteQueueStream:
    def __init__(self) -> None:
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._buf: bytearray = bytearray()
        self._eof: bool = False

    def write(self, data: bytes) -> int:
        self._queue.put(bytes(data))
        return len(data)

    def flush(self) -> None:
        return None

    def close_write(self) -> None:
        self._queue.put(None)

    def readline(self, limit: int = -1) -> bytes:
        while True:
            nl_idx: int = self._buf.find(b"\n")
            if nl_idx != -1:
                end: int = nl_idx + 1
                if limit > 0:
                    end = min(end, limit)
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            if limit > 0 and len(self._buf) >= limit:
                out = bytes(self._buf[:limit])
                del self._buf[:limit]
                return out
            if self._eof:
                if self._buf:
                    out = bytes(self._buf)
                    self._buf.clear()
                    return out
                return b""
            item = self._queue.get()
            if item is None:
                self._eof = True
            else:
                self._buf.extend(item)


class _AcpTestHarness:
    def __init__(
        self,
        engine: AgentEngine,
        *,
        default_profile: str = DEFAULT_PROFILE_NAME,
        permission_mode: PermissionMode | None = "ask",
        enable_image: bool = False,
        list_page_size: int = 100,
        owns_engine: bool = False,
    ) -> None:
        self._c2s = _ByteQueueStream()
        self._s2c = _ByteQueueStream()
        # 内存测试流仅实现测试所需的 readline/write/flush 鸭子类型接口
        self._transport = StdioJsonRpcTransport(self._c2s, self._s2c)  # type: ignore[arg-type]
        server_kwargs: dict[str, Any] = {
            "default_profile": default_profile,
            "enable_image": enable_image,
            "list_page_size": list_page_size,
            "owns_engine": owns_engine,
        }
        if permission_mode is not None:
            server_kwargs["permission_mode"] = permission_mode
        self.server = AcpServer(engine, self._transport, **server_kwargs)
        self._req_seq: int = 0
        self.updates: list[dict[str, Any]] = []
        self.permission_requests: list[dict[str, Any]] = []
        self.elicitation_requests: list[dict[str, Any]] = []
        self.on_permission: Callable[[dict[str, Any]], dict[str, Any] | None] = lambda _p: {
            "outcome": {"outcome": "selected", "optionId": "allow_once"}
        }
        self.on_elicitation: Callable[[dict[str, Any]], dict[str, Any]] = lambda _p: {
            "action": "accept",
            "content": {"answer": "ok"},
        }
        self._responses: dict[int | str | None, dict[str, Any]] = {}
        self._resp_cond = threading.Condition()
        self._server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._server_thread.start()
        self._reader_thread.start()

    def _read_loop(self) -> None:
        while True:
            line = self._s2c.readline()
            if not line:
                with self._resp_cond:
                    self._resp_cond.notify_all()
                return
            frame: dict[str, Any] = json.loads(line.decode("utf-8"))
            if "method" in frame and "id" not in frame:
                if frame["method"] == "session/update":
                    with self._resp_cond:
                        self.updates.append(frame["params"])
                        self._resp_cond.notify_all()
                continue
            if "method" in frame and "id" in frame:
                req_id = frame["id"]
                method = frame["method"]
                params = frame.get("params", {})
                if method == "session/request_permission":
                    self.permission_requests.append(params)
                    reply = self.on_permission(params)
                elif method == "elicitation/create":
                    self.elicitation_requests.append(params)
                    reply = self.on_elicitation(params)
                else:
                    reply = {}
                # 回调返回 None 表示模拟客户端暂不回包（例如测试审批等待期间取消）
                if reply is None:
                    continue
                if "__error__" in reply:
                    self.send_raw({"jsonrpc": "2.0", "id": req_id, "error": reply["__error__"]})
                else:
                    self.send_raw({"jsonrpc": "2.0", "id": req_id, "result": reply})
                continue
            if "id" in frame:
                with self._resp_cond:
                    self._responses[frame["id"]] = frame
                    self._resp_cond.notify_all()

    def send_raw(self, payload: dict[str, Any]) -> None:
        self._c2s.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

    def send_bytes(self, data: bytes) -> None:
        self._c2s.write(data)

    def send_request_async(self, method: str, params: dict[str, Any] | None = None) -> int:
        self._req_seq += 1
        req_id = self._req_seq
        self.send_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        return req_id

    def wait_response(self, req_id: int | str | None, *, timeout: float = 10.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self._resp_cond:
            while req_id not in self._responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"等待 JSON-RPC 响应超时: id={req_id}")
                self._resp_cond.wait(timeout=remaining)
            return self._responses.pop(req_id)

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 10.0) -> dict[str, Any]:
        req_id = self.send_request_async(method, params)
        frame = self.wait_response(req_id, timeout=timeout)
        if "error" in frame:
            raise AssertionError(f"RPC {method} 返回错误: {frame['error']}")

        result: dict[str, Any] = frame["result"]
        return result

    def wait_update(
        self, session_id: str, event: str, *, tool_call_id: str | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + 5.0
        with self._resp_cond:
            while True:
                for params in self.updates:
                    update: dict[str, Any] = params["update"]
                    if params["sessionId"] == session_id and update["sessionUpdate"] == event and (
                        tool_call_id is None or update.get("toolCallId") == tool_call_id
                    ):
                        return update
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"等待 session/update 超时: {session_id}, {event}")
                self._resp_cond.wait(timeout=remaining)

    def request_expect_error(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self.send_request_async(method, params)
        frame = self.wait_response(req_id)
        assert "error" in frame, f"期望 {method} 报错，实际返回: {frame}"
        error: dict[str, Any] = frame["error"]
        return error

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.send_raw({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close_input(self) -> None:
        self._c2s.close_write()

    def wait_stopped(self, *, timeout: float = 5.0) -> None:
        self._server_thread.join(timeout=timeout)
        assert not self._server_thread.is_alive()

    def close(self) -> None:
        self._c2s.close_write()
        self._server_thread.join(timeout=5.0)
        self._s2c.close_write()
        self._reader_thread.join(timeout=2.0)


def _make_png_1x1(*, pixel: bytes = b"\xff\x00\x00") -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" + pixel)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_engine(
    tmp_path: Path,
    scripts_a: list[Any] | None = None,
    scripts_b: list[Any] | None = None,
    *,
    task_manager: TaskManager | None = None,
    engine_class: type[AgentEngine] = AgentEngine,
) -> tuple[AgentEngine, _ScriptGateway, _ScriptGateway]:
    gw_a = _ScriptGateway(
        "DeepSeek",
        [
            ModelInfo(
                id="deepseek-v4-pro",
                provider="deepseek",
                name="DeepSeek-V4-Pro",
                context_window=128_000,
                max_output_tokens=16_000,
                reasoning_efforts=["off", "low", "high", "max"],
                default_reasoning_effort="high",
            ),
            ModelInfo(
                id="plain-chat",
                provider="deepseek",
                name="Plain Chat",
                context_window=64_000,
                max_output_tokens=8_000,
                reasoning_efforts=[],
            ),
        ],
        scripts=scripts_a,
    )
    gw_b = _ScriptGateway(
        "Ollama",
        [
            ModelInfo(
                id="qwen3:32b",
                provider="ollama",
                name="Qwen3 32B",
                context_window=64_000,
                max_output_tokens=8_000,
                reasoning_efforts=["low", "high"],
            ),
        ],
        scripts=scripts_b,
    )
    home_dir = tmp_path / "vnag_home"
    engine = engine_class(
        gw_a, gateway_name="DeepSeek", home_dir=home_dir, mcp_configs={}, task_manager=task_manager,
    )
    engine.add_gateway("Ollama", gw_b)
    engine.init()
    return engine, gw_a, gw_b


# 1. T3 Code 混合握手、模型切换与探测期零残留
def test_initialize_v2_negotiation_and_probe_zero_pollution(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    engine, _, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    try:
        init_res = harness.request(
            "initialize",
            {
                "protocolVersion": 2,
                "clientCapabilities": {"elicitation": {"url": {}}},
                "extraV2Field": True,
            },
        )
        assert init_res["protocolVersion"] == PROTOCOL_VERSION
        assert "info" not in init_res
        assert init_res["agentInfo"]["name"] == "vnag"
        assert init_res["agentCapabilities"]["loadSession"] is True
        assert set(init_res["agentCapabilities"]["sessionCapabilities"]) >= {"list", "resume", "close", "delete"}
        assert harness.request("authenticate", {}) == {}

        # 模拟 T3 Code AcpRegistryProbe：new -> 切模型扫选项 -> close
        new_res = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})
        sid = new_res["sessionId"]
        opts = {opt["id"]: opt for opt in new_res["configOptions"]}
        assert opts["model"]["category"] == "model"
        assert opts["reasoning_effort"]["category"] == "thought_level"
        assert opts["mode"]["category"] == "mode"
        assert [o["value"] for o in opts["mode"]["options"]] == ["default", "plan"]
        assert "category" not in opts["permission"]
        assert opts["permission"]["currentValue"] == "ask"
        assert [o["value"] for o in opts["permission"]["options"]] == [
            "auto_edits",
            "ask",
            "read_only",
            "full_auto",
        ]
        assert opts["profile"]["currentValue"] == "开发助手"
        assert [item["value"] for item in opts["profile"]["options"]] == ["开发助手"]

        # 显式指定已移除的旧预设名必须报错，绝不静默升级为开发助手
        from vnag.acp.config import resolve_profile
        from vnag.acp.protocol import INVALID_PARAMS, AcpRpcError

        with pytest.raises(AcpRpcError) as missing_exc:
            resolve_profile(engine, "聊天助手")
        assert missing_exc.value.code == INVALID_PARAMS and "聊天助手" in missing_exc.value.message

        # 切换到含冒号的 Ollama/qwen3:32b 模型，并再切到无推理档位的 plain-chat
        set_ollama = harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "model", "value": "Ollama/qwen3:32b"},
        )
        opts_ollama = {opt["id"]: opt for opt in set_ollama["configOptions"]}
        assert opts_ollama["model"]["currentValue"] == "Ollama/qwen3:32b"
        assert "reasoning_effort" in opts_ollama

        set_plain = harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "model", "value": "DeepSeek/plain-chat"},
        )
        opts_plain = {opt["id"]: opt for opt in set_plain["configOptions"]}
        assert "reasoning_effort" not in opts_plain

        # 同值重设保持幂等；探测期切换 permission 同样不递增 history_epoch 且不产生磁盘残留
        agent = engine.get_agent(sid)
        assert agent is not None
        epoch_before = agent.session.history_epoch
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "model", "value": "DeepSeek/plain-chat"},
        )
        set_perm = harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "read_only"},
        )
        assert {o["id"]: o for o in set_perm["configOptions"]}["permission"]["currentValue"] == "read_only"
        assert agent.session.history_epoch == epoch_before

        # 探测期 list 不暴露未落盘会话，close 后也不创建数据库或日志
        assert harness.request("session/list", {})["sessions"] == []
        assert harness.request("session/close", {"sessionId": sid}) == {}
        assert not (engine.home_dir / "sessions.db").exists()
        assert not (engine.log_dir.exists() and list(engine.log_dir.glob("*.log")))
    finally:
        harness.close()
        engine.close()


def _acp_prompt(session_id: str, text: str) -> dict[str, Any]:
    return {"sessionId": session_id, "prompt": [{"type": "text", "text": text}]}


def _config_option(result: dict[str, Any], config_id: str) -> dict[str, Any]:
    options: list[dict[str, Any]] = result["configOptions"]
    return next(option for option in options if option["id"] == config_id)


def _new_config_session(harness: _AcpTestHarness, workspace: Path) -> str:
    harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
    result = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})
    return str(result["sessionId"])


def _config_params(session_id: str, config_id: str, value: str) -> dict[str, str]:
    return {"sessionId": session_id, "configId": config_id, "value": value}


@pytest.mark.parametrize("reset_value", ["default", ""])
def test_acp_reasoning_config_reaches_model_request(tmp_path: Path, reset_value: str) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    method = "session/set_config_option"
    try:
        session_id = _new_config_session(harness, tmp_path)
        agent = engine.get_agent(session_id)
        assert agent is not None
        high = _config_params(session_id, "reasoning_effort", "high")
        assert _config_option(harness.request(method, high), "reasoning_effort")["currentValue"] == "high"
        epoch = agent.session.history_epoch
        assert _config_option(harness.request(method, high), "reasoning_effort")["currentValue"] == "high"
        assert agent.session.history_epoch == epoch

        bad = _config_params(session_id, "reasoning_effort", "invalid-effort")
        assert harness.request_expect_error(method, bad)["code"] == INVALID_PARAMS
        assert agent.session.history_epoch == epoch
        assert harness.request("session/prompt", _acp_prompt(session_id, "本地配置验收"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].reasoning_effort == "high"

        reset = _config_params(session_id, "reasoning_effort", reset_value)
        assert _config_option(harness.request(method, reset), "reasoning_effort")["currentValue"] == "default"
        assert agent.session.reasoning_effort is None
        epoch = agent.session.history_epoch
        harness.request(method, reset)
        assert agent.session.history_epoch == epoch
        assert harness.request("session/prompt", _acp_prompt(session_id, "本地配置验收"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].reasoning_effort is None

        harness.request(method, high)
        switched = harness.request(method, _config_params(session_id, "model", "DeepSeek/plain-chat"))
        assert _config_option(switched, "model")["currentValue"] == "DeepSeek/plain-chat"
        assert "reasoning_effort" not in {option["id"] for option in switched["configOptions"]}
        epoch = agent.session.history_epoch
        assert harness.request_expect_error(method, high)["code"] == INVALID_PARAMS
        assert agent.session.history_epoch == epoch
        assert agent.session.reasoning_effort is None
        assert harness.request("session/prompt", _acp_prompt(session_id, "本地配置验收"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].model == "plain-chat"
        assert gateway.requests[-1].reasoning_effort is None
    finally:
        harness.close()
        engine.close()


def test_acp_profile_applies_prompt_and_tool_schema_then_locks(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    def hold_request(_request: Request) -> Generator[Delta]:
        entered.set()
        if not release.wait(5):
            raise TimeoutError("等待测试释放模型请求超时")
        yield Delta(id="config-probe", content="完成", finish_reason=FinishReason.STOP)

    engine, gateway, _ = _build_engine(tmp_path, scripts_a=[hold_request])
    target = Profile(name="只读验收", prompt="只用 read 核对本地文本", tools=["read"])
    initial = Profile(name="写入验收", prompt="按指示修改本地文本", tools=["write"])
    assert engine.add_profile(target)
    assert engine.add_profile(initial)
    harness = _AcpTestHarness(engine, default_profile=initial.name)
    method = "session/set_config_option"
    try:
        session_id = _new_config_session(harness, tmp_path)
        agent = engine.get_agent(session_id)
        assert agent is not None
        unknown = _config_params(session_id, "profile", "不存在")
        assert harness.request_expect_error(method, unknown)["code"] == INVALID_PARAMS
        assert agent.session.profile == initial.name

        selected = _config_params(session_id, "profile", target.name)
        assert _config_option(harness.request(method, selected), "profile")["currentValue"] == target.name
        assert agent.session.profile == target.name
        epoch = agent.session.history_epoch
        harness.request(method, selected)
        assert agent.session.history_epoch == epoch

        turn_id = harness.send_request_async("session/prompt", _acp_prompt(session_id, "本地配置验收"))
        assert entered.wait(5)
        old_profile = _config_params(session_id, "profile", initial.name)
        busy_error = harness.request_expect_error(method, old_profile)
        assert busy_error["code"] == INVALID_PARAMS
        assert "轮次执行期间" in busy_error["message"]
        release.set()
        assert harness.wait_response(turn_id)["result"]["stopReason"] == "end_turn"
        request = gateway.requests[-1]
        assert request.messages[0].content == target.prompt
        assert [schema.name for schema in request.tool_schemas] == ["read"]

        late_error = harness.request_expect_error(method, old_profile)
        assert late_error["code"] == INVALID_PARAMS
        assert "会话开始后" in late_error["message"]
        option = _config_option(harness.request(method, selected), "profile")
        assert option["currentValue"] == target.name
        assert [choice["value"] for choice in option["options"]] == [target.name]
        assert agent.session.profile == target.name
    finally:
        release.set()
        harness.close()
        engine.close()


def _call_delta(call_id: str, name: str, **arguments: Any) -> Delta:
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return Delta(id=f"response-{call_id}", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)


def _last_rpc_text(harness: _AcpTestHarness, session_id: str) -> str:
    reply = next(
        params["update"]["content"]["text"]
        for params in reversed(harness.updates)
        if params["sessionId"] == session_id and params["update"]["sessionUpdate"] == "agent_message_chunk"
    )
    assert isinstance(reply, str)
    return reply


def test_background_commands_and_completion_are_session_scoped(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()
    front_started, release_front = threading.Event(), threading.Event()
    next_started, release_next = threading.Event(), threading.Event()
    secret_result = "后台分析正文"

    def child(_request: Request) -> Generator[Delta]:
        started.set()
        assert release.wait(5)
        yield Delta(id="child", content=secret_result, finish_reason=FinishReason.STOP)

    def foreground(_request: Request, entered: threading.Event, unblocked: threading.Event) -> Generator[Delta]:
        entered.set()
        assert unblocked.wait(5)
        yield Delta(id="front", content="继续对话", finish_reason=FinishReason.STOP)

    def cancellable(request: Request) -> Generator[Delta]:
        yield from foreground(request, front_started, release_front)

    def next_prompt(request: Request) -> Generator[Delta]:
        yield from foreground(request, next_started, release_next)

    submission = _call_delta("analysis", "delegate", task="分析", gateway="Ollama", model="qwen3:32b", background=True)
    manager = TaskManager()
    engine, primary, peer = _build_engine(
        tmp_path, [[submission], [Delta(id="ack", content="已受理", finish_reason=FinishReason.STOP)],
                   cancellable, next_prompt], [child], task_manager=manager,
    )
    harness = _AcpTestHarness(engine)
    try:
        sid = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        other = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        commands = harness.wait_update(sid, "available_commands_update")["availableCommands"]
        assert {cmd["name"] for cmd in commands} == {"tasks", "cancel"}
        assert harness.request("session/prompt", _acp_prompt(sid, "/tasks"))["stopReason"] == "end_turn"
        assert "暂无后台任务" in _last_rpc_text(harness, sid)
        assert not engine.list_persisted_sessions() and not primary.requests

        assert harness.request("session/prompt", _acp_prompt(sid, "后台分析"))["stopReason"] == "end_turn"
        assert started.wait(5)
        task, = manager.list_tasks(sid)
        snapshot_agent = engine.get_agent(sid)
        assert snapshot_agent is not None
        snapshot = snapshot_agent.session.model_dump_json()
        short_id = task.task_id[:8]
        assert harness.request("session/prompt", _acp_prompt(sid, "/tasks"))["stopReason"] == "end_turn"
        assert short_id in _last_rpc_text(harness, sid) and "运行中" in _last_rpc_text(harness, sid)
        for command in ("/tasks", "/cancel"):
            harness.request("session/prompt", _acp_prompt(other, f"{command} {short_id}"))
            assert "不存在" in _last_rpc_text(harness, other)
        assert len(primary.requests) == 2 and len(peer.requests) == 1
        assert snapshot_agent.session.model_dump_json() == snapshot

        front = harness.send_request_async("session/prompt", _acp_prompt(sid, "前台轮"))
        assert front_started.wait(5)
        harness.notify("session/cancel", {"sessionId": sid})
        harness.request("session/list")
        release_front.set()
        assert harness.wait_response(front)["result"]["stopReason"] == "cancelled"
        assert manager.status(sid, task.task_id).status == "running"

        next_turn = harness.send_request_async("session/prompt", _acp_prompt(sid, "新的前台轮"))
        assert next_started.wait(5)
        release.set()
        card = harness.wait_update(sid, "tool_call", tool_call_id=f"background-{task.task_id}")
        assert card["status"] == "completed" and short_id in card["title"]
        assert secret_result not in json.dumps(card, ensure_ascii=False)
        assert all(
            not str(item["update"].get("toolCallId", "")).startswith("background-")
            for item in harness.updates if item["sessionId"] == other
        )
        release_next.set()
        assert harness.wait_response(next_turn)["result"]["stopReason"] == "end_turn"
        harness.request("session/prompt", _acp_prompt(sid, f"/tasks {short_id}"))
        assert secret_result in _last_rpc_text(harness, sid)
        assert len(primary.requests) == 4 and len(peer.requests) == 1
    finally:
        release.set()
        release_front.set()
        release_next.set()
        harness.close()
        engine.close()


@pytest.mark.parametrize("stage", ["role", "background", "submit"])
def test_cancel_during_background_workspace_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    checking, release = threading.Event(), threading.Event()

    def check_workspace(policy: object, cwd: Path) -> bool:
        checking.set()
        assert release.wait(5)
        return True

    if stage == "role":
        submission = _call_delta("edit", "delegate", task="编辑", agent="agent_editor", background=True)
    else:
        submission = _call_delta("analysis", "delegate", task="分析", gateway="Ollama", model="qwen3:32b", background=True)

    manager = TaskManager()
    engine, _, peer = _build_engine(tmp_path, [[submission]], task_manager=manager)
    editor = Profile(name="editor", prompt="编辑", tools=["write"])
    engine.register_tool(AgentTool(engine, editor, "qwen3:32b", gateway_name="Ollama"))
    assert engine.add_profile(Profile(name="router", prompt="路由", tools=["delegate", "agent_editor"]))
    harness = _AcpTestHarness(engine, default_profile="router")
    try:
        session_id = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        if stage == "submit":
            agent = engine.get_agent(session_id)
            assert agent is not None and agent.path_policy is not None
            workspace = agent.path_policy.cwd
            resolve = Path.resolve

            def resolve_workspace(path: Path, strict: bool = False) -> Path:
                if path is workspace:
                    checking.set()
                    assert release.wait(5)
                return resolve(path, strict=strict)

            monkeypatch.setattr(Path, "resolve", resolve_workspace)
        else:
            module = "vnag.acp.session" if stage == "role" else "vnag.host.tasks"
            monkeypatch.setattr(f"{module}.matches_workspace_policy", check_workspace)

        turn = harness.send_request_async("session/prompt", _acp_prompt(session_id, "后台分析"))
        assert checking.wait(5)

        # 下一帧能被处理，说明取消通知没有被工作区检查阻塞。
        harness.notify("session/cancel", {"sessionId": session_id})
        harness.request("session/list", timeout=2)
        release.set()
        assert harness.wait_response(turn)["result"]["stopReason"] == "cancelled"
        assert not manager.list_tasks(session_id) and not peer.requests and not harness.permission_requests
    finally:
        release.set()
        harness.close()
        engine.close()


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_background_lifecycle_on_cancel_command_or_session_close(tmp_path: Path, action: str) -> None:
    started, release = threading.Event(), threading.Event()

    def child(_request: Request) -> Generator[Delta]:
        started.set()
        assert release.wait(5)
        yield Delta(id="late", content="迟到正文", finish_reason=FinishReason.STOP)

    submission = _call_delta("analysis", "delegate", task="分析", gateway="Ollama", model="qwen3:32b", background=True)
    manager = TaskManager()
    engine, primary, _ = _build_engine(tmp_path, [[submission]], [child], task_manager=manager)
    harness = _AcpTestHarness(engine)
    try:
        sid = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        harness.request("session/prompt", _acp_prompt(sid, "后台分析"))
        assert started.wait(5)
        task, = manager.list_tasks(sid)
        card_id = f"background-{task.task_id}"
        if action == "cancel":
            prompt = _acp_prompt(sid, f"/cancel {task.task_id[:8]}")
            assert harness.request("session/prompt", prompt)["stopReason"] == "end_turn"
            assert "取消中" in _last_rpc_text(harness, sid)
            assert manager.status(sid, task.task_id).status == "cancelling"
            release.set()
            card = harness.wait_update(sid, "tool_call", tool_call_id=card_id)
            assert card["status"] == "failed" and "已取消" in card["title"]
            assert not manager.status(sid, task.task_id).output
        else:
            assert harness.request("session/close", {"sessionId": sid}) == {}
            with pytest.raises(ToolError, match="任务不存在"):
                manager.status(sid, task.task_id)
            release.set()
            manager.close()
            assert not any(params["update"].get("toolCallId") == card_id for params in harness.updates)
        assert len(primary.requests) == 2
    finally:
        release.set()
        harness.close()
        engine.close()


@pytest.mark.parametrize(
    ("permission_mode", "config_id", "value", "prompt_count"),
    [("auto_edits", "mode", "plan", 2), ("ask", "permission", "full_auto", 1)],
)
def test_background_approval_handles_plan_transition_and_permission_snapshot(
    tmp_path: Path, permission_mode: PermissionMode, config_id: str, value: str, prompt_count: int,
) -> None:
    started, release = threading.Event(), threading.Event()

    def child(_request: Request) -> Generator[Delta]:
        started.set()
        assert release.wait(5)
        yield _call_delta("write", "write", file_path="result.txt", content="越权后台写入")

    delegated_role = _call_delta("editor", "delegate", task="写文件", agent="agent_editor", background=True)
    forged_delegate = _call_delta("plan", "delegate", task="继续写", agent="agent_editor", background=True)
    completion = Delta(id="ack", content="已处理", finish_reason=FinishReason.STOP)
    manager = TaskManager()
    engine, primary, peer = _build_engine(
        tmp_path, [[delegated_role], [completion], [forged_delegate], [completion]],
        [child, [completion]], task_manager=manager,
    )
    editor = Profile(name="editor", prompt="编辑", tools=["write"])
    role = AgentTool(engine, editor, "qwen3:32b", gateway_name="Ollama")
    engine.register_tool(role)
    assert engine.add_profile(Profile(name="router", prompt="路由", tools=[role.name]))
    harness = _AcpTestHarness(engine, default_profile="router", permission_mode=permission_mode)
    try:
        sid = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid, "后台编辑"))["stopReason"] == "end_turn"
        assert started.wait(5)
        task, = manager.list_tasks(sid)
        harness.request("session/set_config_option", {"sessionId": sid, "configId": config_id, "value": value})
        if config_id == "mode":
            harness.request("session/prompt", _acp_prompt(sid, "Plan 中伪造写任务"))
            denied, = primary.requests[-1].messages[-1].tool_results
            assert denied.is_error and "plan" in denied.content
        release.set()
        harness.wait_update(sid, "tool_call", tool_call_id=f"background-{task.task_id}")
        rejected, = peer.requests[-1].messages[-1].tool_results
        assert rejected.name == "write" and rejected.is_error
        assert not (tmp_path / "result.txt").exists()
        assert len(harness.permission_requests) == 1
        assert len(primary.requests) == prompt_count * 2 and len(manager.list_tasks(sid)) == 1
    finally:
        release.set()
        harness.close()
        engine.close()


def test_task_command_text_with_image_is_a_regular_acp_prompt(tmp_path: Path) -> None:
    engine, primary, _ = _build_engine(tmp_path, task_manager=TaskManager())
    harness = _AcpTestHarness(engine, enable_image=True)
    try:
        sid = harness.request("session/new", {"cwd": str(tmp_path)})["sessionId"]
        prompt = _acp_prompt(sid, "/tasks")
        prompt["prompt"].append({
            "type": "image", "mimeType": "image/png", "data": base64.b64encode(_make_png_1x1()).decode(),
        })
        assert harness.request("session/prompt", prompt)["stopReason"] == "end_turn"
        request, = primary.requests
        message = request.messages[-1]
        assert message.content == "/tasks"
        assert message.attachments[0].kind == AttachmentKind.IMAGE
    finally:
        harness.close()
        engine.close()


# 2. 流式思考/正文、工具审批、空 toolCallId 保护、plan 与用量更新
def test_prompt_streaming_permissions_plan_and_empty_tool_id(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "hello.txt"

    scripts = [
        [
            Delta(id="s1", thinking="先规划并写入文件"),
            Delta(
                id="s1",
                tool_calls=[
                    ToolCall(id="", name="write", arguments={"file_path": "hello.txt", "content": "hi acp"}),
                    ToolCall(
                        id="todo-1",
                        name="write_todos",
                        arguments={"todos": [{"content": "写文件", "status": "completed"}]},
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(input_tokens=100, output_tokens=30),
            ),
        ],
        [
            Delta(
                id="s2",
                tool_calls=[
                    ToolCall(id="w-2", name="write", arguments={"file_path": "second.txt", "content": "ok"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(input_tokens=150, output_tokens=20),
            ),
        ],
        [
            Delta(
                id="s3",
                content="全部完成",
                finish_reason=FinishReason.STOP,
                usage=Usage(input_tokens=200, output_tokens=10),
            ),
        ],
    ]
    engine, _, _ = _build_engine(tmp_path, scripts_a=scripts)
    harness = _AcpTestHarness(engine, default_profile="开发助手")
    harness.on_permission = lambda _p: {"outcome": {"outcome": "selected", "optionId": "allow_always"}}
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        res = harness.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "创建文件"}]},
        )
        assert res["stopReason"] == "end_turn"
        assert res["usage"]["totalTokens"] == 510
        assert target.read_text(encoding="utf-8") == "hi acp"
        assert (workspace / "second.txt").read_text(encoding="utf-8") == "ok"

        # write 首次审批选 allow_always，第二次 write 免弹窗；write_todos 无副作用直接放行
        assert len(harness.permission_requests) == 1
        assert harness.permission_requests[0]["toolCall"]["kind"] == "edit"
        assert harness.permission_requests[0]["toolCall"]["toolCallId"] != ""
        assert harness.permission_requests[0]["toolCall"]["locations"] == [{"path": str(target.resolve())}]
        assert "副作用" in harness.permission_requests[0]["toolCall"]["title"]

        update_types = [u["update"]["sessionUpdate"] for u in harness.updates]
        assert "agent_thought_chunk" in update_types
        assert "tool_call" in update_types
        assert "tool_call_update" in update_types
        assert "plan" in update_types
        assert "agent_message_chunk" in update_types
        assert "usage_update" in update_types
    finally:
        harness.close()
        engine.close()


def test_delegate_remembers_approval_per_role_and_pairs_cards(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    scripts: list[list[Delta]] = []
    for index in range(2):
        scripts.extend([
            [Delta(id=f"call-{index}", tool_calls=[
                ToolCall(id="", name="delegate", arguments={"task": "甲执行", "agent": "agent_a"}),
                ToolCall(id="", name="delegate", arguments={"task": "乙执行", "agent": "agent_b"}),
            ], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id=f"role-{index}", content="甲已完成", finish_reason=FinishReason.STOP)],
            [Delta(id=f"root-{index}", content="完成", finish_reason=FinishReason.STOP)],
        ])
    engine, gateway, _ = _build_engine(tmp_path, scripts_a=scripts)
    role = Profile(name="执行者", prompt="角色", tools=["write"])
    for name in ("a", "b"):
        engine.register_tool(AgentTool(engine, role, "plain-chat", name=name))
    assert engine.add_profile(Profile(name="root", prompt="系统", tools=["agent_a", "agent_b"]))
    harness = _AcpTestHarness(engine, default_profile="root")

    def decide(params: dict[str, Any]) -> dict[str, Any]:
        choice = "allow_always" if "agent_a" in params["toolCall"]["title"] else "reject_always"
        return {"outcome": {"outcome": "selected", "optionId": choice}}

    harness.on_permission = decide
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        for _ in range(2):
            result = harness.request(
                "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "执行角色任务"}]},
            )
            assert result["stopReason"] == "end_turn"

        assert len(gateway.requests) == 6
        for request in gateway.requests[2::3]:
            allowed, denied = request.messages[-1].tool_results
            assert allowed.name == denied.name == "delegate"
            assert allowed.content == "甲已完成" and not allowed.is_error
            assert denied.is_error

        updates = [record["update"] for record in harness.updates]
        started = [update["toolCallId"] for update in updates if update["sessionUpdate"] == "tool_call"]
        finished = {
            update["toolCallId"]: update["status"]
            for update in updates
            if update["sessionUpdate"] == "tool_call_update" and update["status"] in {"completed", "failed"}
        }
        approvals = [params["toolCall"] for params in harness.permission_requests]
        assert len(approvals) == 2
        assert [item["toolCallId"] for item in approvals] == started[:2]
        assert all(name in item["title"] for item, name in zip(approvals, ("agent_a", "agent_b"), strict=True))
        assert len(finished) == len(set(started)) == 4
        assert [finished[call_id] for call_id in started] == ["completed", "failed"] * 2
    finally:
        harness.close()
        engine.close()


def test_acp_delegate_progress_updates_fast_card_before_batch_settles(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    slow_can_finish = threading.Event()

    def slow_stream(_request: Request) -> Generator[Delta]:
        assert slow_can_finish.wait(6.0)
        yield Delta(id="slow", content="慢任务结果", finish_reason=FinishReason.STOP)

    calls = [
        ToolCall(id="duplicate", name="delegate", arguments={"task": "慢任务", "gateway": "Ollama", "model": "qwen3:32b"}),
        ToolCall(id="duplicate", name="delegate", arguments={"task": "快任务", "gateway": "Review", "model": "review-model"}),
    ]
    engine, gateway, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [Delta(id="dispatch", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="answer", content="汇总完成", finish_reason=FinishReason.STOP)],
        ],
        scripts_b=[slow_stream],
    )
    engine.add_gateway(
        "Review",
        _ScriptGateway("Review", [], [[Delta(id="fast", content="快任务结果", finish_reason=FinishReason.STOP)]]),
    )
    assert engine.add_profile(Profile(name="review", prompt="系统", tools=["delegate"]))
    harness = _AcpTestHarness(engine, default_profile="review")
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        req_id = harness.send_request_async(
            "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "执行审查"}]},
        )
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if any("子任务已完成" in record["update"].get("title", "") for record in harness.updates):
                break
            time.sleep(0.01)

        updates = [record["update"] for record in harness.updates]
        cards = [update["toolCallId"] for update in updates if update["sessionUpdate"] == "tool_call"]
        assert len(cards) == 2 and cards[0] != cards[1]
        fast, = [update for update in updates if "子任务已完成" in update.get("title", "")]
        assert fast["toolCallId"] == cards[1] and fast["status"] == "in_progress"
        assert "Review/review-model" in fast["title"]
        assert "快任务" not in fast["title"]
        assert not any(update.get("status") in {"completed", "failed"} for update in updates)
        assert len(gateway.requests) == 1

        slow_can_finish.set()
        assert harness.wait_response(req_id)["result"]["stopReason"] == "end_turn"
        settled = [
            record["update"]["toolCallId"]
            for record in harness.updates
            if record["update"].get("status") == "completed"
        ]
        assert settled == cards
        assert [result.content for result in gateway.requests[1].messages[-1].tool_results] == ["慢任务结果", "快任务结果"]
    finally:
        slow_can_finish.set()
        harness.close()
        engine.close()


# 3. 审批四档选项与 Fail-Closed 参数化矩阵
@pytest.mark.parametrize(
    ("reply", "expect_written", "expect_second_prompt"),
    [
        ({"outcome": {"outcome": "selected", "optionId": "allow_once"}}, True, True),
        ({"outcome": {"outcome": "selected", "optionId": "allow_always"}}, True, False),
        ({"outcome": {"outcome": "selected", "optionId": "reject_once"}}, False, True),
        ({"outcome": {"outcome": "selected", "optionId": "reject_always"}}, False, False),
        ({"outcome": {"outcome": "cancelled"}}, False, True),
        ({"outcome": {"outcome": "selected", "optionId": "unknown_opt"}}, False, True),
        ({"unexpected": True}, False, True),
    ],
)
def test_permission_options_matrix_and_fail_closed(
    tmp_path: Path,
    reply: dict[str, Any],
    expect_written: bool,
    expect_second_prompt: bool,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    scripts = [
        [
            Delta(
                id="m1",
                tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "f1.txt", "content": "v1"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="m2",
                tool_calls=[ToolCall(id="w2", name="write", arguments={"file_path": "f2.txt", "content": "v2"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="m3", content="done", finish_reason=FinishReason.STOP)],
    ]
    engine, _, _ = _build_engine(tmp_path, scripts_a=scripts)
    harness = _AcpTestHarness(engine)
    harness.on_permission = lambda _p: reply
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        res = harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "写两次"}]})
        assert res["stopReason"] == "end_turn"
        assert (workspace / "f1.txt").exists() is expect_written
        assert (workspace / "f2.txt").exists() is expect_written
        expected_calls = 2 if expect_second_prompt else 1
        assert len(harness.permission_requests) == expected_calls
    finally:
        harness.close()
        engine.close()


# 4. ask_user elicitation.form 桥接、mode=form 校验、拒答/越界与能力剔除
def test_ask_user_elicitation_form_and_capability_gating(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # 1. 支持 elicitation.form（传空对象 {} 必须被识别为 True）
    scripts_form = [
        [
            Delta(
                id="a1",
                tool_calls=[
                    ToolCall(
                        id="ask-1",
                        name="ask_user",
                        arguments={"question": "选择方案？", "choices": ["方案A", "方案B"], "allow_other": True},
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="a2", content="已按自定义方案继续", finish_reason=FinishReason.STOP)],
    ]
    engine1, gw1, _ = _build_engine(tmp_path / "e1", scripts_a=scripts_form)
    h1 = _AcpTestHarness(engine1, default_profile="开发助手")
    h1.on_elicitation = lambda _p: {"action": "accept", "content": {"answer_other": "方案C"}}
    try:
        h1.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"form": {}}}})
        sid = h1.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        res = h1.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "开始"}]})
        assert res["stopReason"] == "end_turn"
        assert "ask_user" in {s.name for s in gw1.requests[0].tool_schemas}
        assert "`ask_user`" in gw1.requests[0].messages[0].content
        assert h1.permission_requests == []
        assert len(h1.elicitation_requests) == 1
        assert h1.elicitation_requests[0]["mode"] == "form"
        req_schema = h1.elicitation_requests[0]["requestedSchema"]
        assert "answer_other" in req_schema["properties"]
        assert "required" not in req_schema
        last_tool_res = gw1.requests[-1].messages[-1].tool_results[0]
        assert not last_tool_res.is_error
        assert last_tool_res.content == "方案C"
    finally:
        h1.close()
        engine1.close()

    # 2. 不支持 elicitation.form（如 T3 探针仅声明 url 或布尔值假对象）-> 剔除 ask_user
    engine2, gw2, _ = _build_engine(tmp_path / "e2")
    h2 = _AcpTestHarness(engine2, default_profile="开发助手")
    try:
        h2.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"url": {}}}})
        sid2 = h2.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        h2.request("session/prompt", {"sessionId": sid2, "prompt": [{"type": "text", "text": "你好"}]})
        sent_req = gw2.requests[0]
        tool_names = [s.name for s in sent_req.tool_schemas]
        assert "ask_user" not in tool_names
        assert "`ask_user`" not in sent_req.messages[0].content
    finally:
        h2.close()
        engine2.close()

    # 3. decline / cancel 与 allow_other=False 越界选项必须回传 ToolError
    scripts_neg = [
        [
            Delta(
                id="n1",
                tool_calls=[
                    ToolCall(
                        id="ask-decline",
                        name="ask_user",
                        arguments={"question": "确认？", "choices": ["是", "否"], "allow_other": False},
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="n2",
                tool_calls=[
                    ToolCall(
                        id="ask-bad-choice",
                        name="ask_user",
                        arguments={"question": "选择？", "choices": ["是", "否"], "allow_other": False},
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="n3", content="已处理", finish_reason=FinishReason.STOP)],
    ]
    replies: list[dict[str, Any]] = [
        {"action": "decline"},
        {"action": "accept", "content": {"answer": "越界答案"}},
    ]
    engine3, gw3, _ = _build_engine(tmp_path / "e3", scripts_a=scripts_neg)
    h3 = _AcpTestHarness(engine3, default_profile="开发助手")
    h3.on_elicitation = lambda _p: replies.pop(0)
    try:
        h3.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"form": {}}}})
        sid3 = h3.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        res3 = h3.request("session/prompt", {"sessionId": sid3, "prompt": [{"type": "text", "text": "测试"}]})
        assert res3["stopReason"] == "end_turn"
        res_decline = gw3.requests[1].messages[-1].tool_results[0]
        res_bad = gw3.requests[2].messages[-1].tool_results[0]
        assert res_decline.is_error is True
        assert res_bad.is_error is True
        assert "不在允许列表" in res_bad.content
    finally:
        h3.close()
        engine3.close()


# Plan 模式允许模型发现，禁止派发咨询，并保留对话前缀。
def test_plan_mode_enforces_readonly_execution_and_prompt_sync(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "note.txt").write_text("hello", encoding="utf-8")

    scripts = [
        [Delta(id="t0", content="首轮默认回复", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="p1",
                tool_calls=[
                    ToolCall(id="c1", name="read", arguments={"file_path": "note.txt"}),
                    ToolCall(
                        id="c-todo",
                        name="write_todos",
                        arguments={"todos": [{"content": "调研模块", "status": "in_progress"}]},
                    ),
                    ToolCall(id="c2", name="write", arguments={"file_path": "hack.txt", "content": "bad"}),
                    ToolCall(id="c-models", name="list_models", arguments={}),
                    ToolCall(id="c-delegate", name="delegate", arguments={"task": "分析改动"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="p2", content="已制定计划", finish_reason=FinishReason.STOP)],
        [Delta(id="t3", content="回到默认模式", finish_reason=FinishReason.STOP)],
    ]
    engine, gw, _ = _build_engine(tmp_path, scripts_a=scripts)
    harness = _AcpTestHarness(engine, default_profile="开发助手")
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        # 首轮 default 模式
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "先聊聊"}]})
        initial_sys = gw.requests[0].messages[0].content
        initial_tools = [s.name for s in gw.requests[0].tool_schemas]
        assert "[Plan 只读规划模式]" not in initial_sys
        assert {"delegate", "list_models"} <= set(initial_tools)

        # 对话后切入 plan 模式：messages[0] 与 tool_schemas 保持完全稳定（保护前缀缓存），改为尾部追加模式覆盖消息
        harness.request("session/set_config_option", {"sessionId": sid, "configId": "mode", "value": "plan"})
        res = harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "做计划"}]})
        assert res["stopReason"] == "end_turn"
        assert not (workspace / "hack.txt").exists()
        assert gw.requests[1].messages[0].content == initial_sys
        assert [s.name for s in gw.requests[1].tool_schemas] == initial_tools
        assert "[vnag:context_update]" in gw.requests[1].messages[-2].content
        assert "[Plan 只读规划模式]" in gw.requests[1].messages[-2].content
        tool_results = gw.requests[2].messages[-1].tool_results
        by_name = {r.name: r for r in tool_results}
        assert by_name["read"].is_error is False
        assert by_name["write_todos"].is_error is False
        assert by_name["write"].is_error is True
        models, delegate = by_name["list_models"], by_name["delegate"]
        assert not models.is_error and "已注册网关" in models.content
        assert delegate.is_error and "plan 只读规划模式" in delegate.content
        assert any(u["update"]["sessionUpdate"] == "plan" for u in harness.updates)

        # 切回 default 模式：messages[0] 与 tool_schemas 仍保持不变，尾部追加退出 Plan 模式覆盖消息
        harness.request("session/set_config_option", {"sessionId": sid, "configId": "mode", "value": "default"})
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "继续实施"}]})
        assert gw.requests[3].messages[0].content == initial_sys
        assert [s.name for s in gw.requests[3].tool_schemas] == initial_tools
        assert "[退出 Plan 只读规划模式]" in gw.requests[3].messages[-2].content
    finally:
        harness.close()
        engine.close()


def _use_temporary_windows_shell_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    # 进程生命周期测试使用隔离工作目录，Windows ACL 适配由专用测试覆盖。
    if SHELL_TOOL == "pwsh":
        monkeypatch.setattr("vnag.acp.session.PathPolicy", partial(PathPolicy, sandbox_mode="danger-full-access"))


# 6. session/cancel 中断长耗时 Shell 进程树及阻塞中的 ask 审批请求
def test_cancel_aborts_long_shell_command_and_blocked_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_temporary_windows_shell_policy(monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    ready_file = workspace / "shell_ready.flag"
    script = workspace / "long_command.py"
    script.write_text(
        f"from pathlib import Path\nimport time\nPath({str(ready_file)!r}).write_text('1')\ntime.sleep(15)\n",
        encoding="utf-8",
    )
    sleep_cmd = f'"{sys.executable}" "{script}"'
    if SHELL_TOOL == "pwsh":
        sleep_cmd = "& " + sleep_cmd

    # 场景 A：真正启动后的长命令被 session/cancel 迅速终止
    engine_a, _, _ = _build_engine(
        tmp_path / "a",
        scripts_a=[
            [
                Delta(
                    id="sh1",
                    tool_calls=[ToolCall(id="sh-call", name=SHELL_TOOL, arguments={"command": sleep_cmd})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ],
    )
    h_a = _AcpTestHarness(engine_a, permission_mode="full_auto")
    try:
        h_a.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid_a = h_a.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        req_id = h_a.send_request_async(
            "session/prompt",
            {"sessionId": sid_a, "prompt": [{"type": "text", "text": "跑一个慢命令"}]},
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.02)
        assert ready_file.exists(), "子进程未在预期时间内启动"

        t_cancel = time.monotonic()
        h_a.notify("session/cancel", {"sessionId": sid_a})
        resp = h_a.wait_response(req_id, timeout=5.0)
        assert resp["result"]["stopReason"] == "cancelled"
        assert time.monotonic() - t_cancel < 4.0
    finally:
        h_a.close()
        engine_a.close()

    # 场景 B：ask 模式下阻塞在 session/request_permission 时通过 $/cancel_request 立即取消
    perm_seen = threading.Event()
    engine_b, _, _ = _build_engine(
        tmp_path / "b",
        scripts_a=[
            [
                Delta(
                    id="perm1",
                    tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "x.txt", "content": "x"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ],
    )
    h_b = _AcpTestHarness(engine_b, permission_mode="ask")

    def _hold_permission(_p: dict[str, Any]) -> None:
        perm_seen.set()
        return  # 不回包，模拟客户端一直等待用户点击

    h_b.on_permission = _hold_permission
    try:
        h_b.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid_b = h_b.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        req_b = h_b.send_request_async(
            "session/prompt",
            {"sessionId": sid_b, "prompt": [{"type": "text", "text": "写文件"}]},
        )
        assert perm_seen.wait(timeout=5.0)
        h_b.notify("$/cancel_request", {"requestId": req_b})
        resp_b = h_b.wait_response(req_b, timeout=5.0)
        assert resp_b["result"]["stopReason"] == "cancelled"
        assert not (workspace / "x.txt").exists()
    finally:
        h_b.close()
        engine_b.close()


# 7. session/delete 在阻塞 prompt 期间调用后，即使轮次稍后解除阻塞也绝不复活已删会话
def test_delete_while_prompt_blocked_never_resurrects_session(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    started = threading.Event()
    release = threading.Event()

    def _blocking_stream(_req: Request) -> Generator[Delta]:
        started.set()
        release.wait(timeout=5.0)
        yield Delta(id="late", content="late text", finish_reason=FinishReason.STOP)

    engine, _, _ = _build_engine(tmp_path, scripts_a=[_blocking_stream])
    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        req_id = harness.send_request_async(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "长任务"}]},
        )
        assert started.wait(timeout=5.0)

        # 发起 session/delete；稍微晚一点释放阻塞流模拟超时或迟到收尾
        def _release_soon() -> None:
            time.sleep(0.15)
            release.set()

        threading.Thread(target=_release_soon, daemon=True).start()
        assert harness.request("session/delete", {"sessionId": sid}) == {}
        harness.wait_response(req_id, timeout=5.0)
        time.sleep(0.1)

        with pytest.raises(ValueError):
            engine.export_session(sid)
        assert harness.request("session/list", {})["sessions"] == []
    finally:
        release.set()
        harness.close()
        engine.close()


# 8. P0-2：轮次执行期间拒绝并发修改会话配置，防中途切换 mode/model 产生竞态
def test_mid_turn_config_change_rejected_while_turn_active(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    perm_entered = threading.Event()
    perm_release = threading.Event()

    engine, _, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [
                Delta(
                    id="c1",
                    tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "ok.txt", "content": "v"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="c2", content="done", finish_reason=FinishReason.STOP)],
        ],
    )
    harness = _AcpTestHarness(engine)

    def _pause_permission(_p: dict[str, Any]) -> dict[str, Any]:
        perm_entered.set()
        perm_release.wait(timeout=5.0)
        return {"outcome": {"outcome": "selected", "optionId": "allow_once"}}

    harness.on_permission = _pause_permission
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        prompt_req = harness.send_request_async(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "写文件"}]},
        )
        assert perm_entered.wait(timeout=5.0)

        err = harness.request_expect_error(
            "session/set_config_option",
            {"sessionId": sid, "configId": "mode", "value": "plan"},
        )
        assert err["code"] == INVALID_PARAMS

        err_perm = harness.request_expect_error(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "full_auto"},
        )
        assert err_perm["code"] == INVALID_PARAMS

        perm_release.set()
        resp = harness.wait_response(prompt_req, timeout=5.0)
        assert resp["result"]["stopReason"] == "end_turn"
    finally:
        perm_release.set()
        harness.close()
        engine.close()


# 9. P1-1：网关异常与致命告警码必须返回 INTERNAL_ERROR，不得伪装为 cancelled 或 end_turn
def test_gateway_exception_and_fatal_warning_return_internal_error(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()

    def _boom_stream(_req: Request) -> Generator[Delta]:
        if False:
            yield
        raise RuntimeError("upstream 502 bad gateway")

    engine, _, _ = _build_engine(
        tmp_path,
        scripts_a=[
            _boom_stream,
            [
                Delta(
                    id="warn-fatal",
                    event=DeltaEvent.WARNING,
                    payload={"code": "protocol_error_limit", "message": "连续协议错误熔断"},
                )
            ],
        ],
    )
    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        err1 = harness.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "触发异常"}]},
        )
        assert err1["code"] == INTERNAL_ERROR

        err2 = harness.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "触发熔断"}]},
        )
        assert err2["code"] == INTERNAL_ERROR
        assert "熔断" in err2["message"]
    finally:
        harness.close()
        engine.close()


# 10. 会话生命周期：close 保留、list 过滤分页、load 回放与冷审批、resume 静默、delete 删盘
def test_session_lifecycle_list_load_resume_delete_and_cold_approval(tmp_path: Path) -> None:
    ws_a = tmp_path / "worktree_a"
    ws_b = tmp_path / "worktree_b"
    ws_a.mkdir()
    ws_b.mkdir()

    engine, _, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [Delta(id="m1", thinking="思考A", content="回答A", finish_reason=FinishReason.STOP)],
            [Delta(id="m2", content="回答B", finish_reason=FinishReason.STOP)],
            [
                Delta(
                    id="m3",
                    tool_calls=[ToolCall(id="w-cold", name="write", arguments={"file_path": "cold.txt", "content": "x"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="m4", content="拒绝后结束", finish_reason=FinishReason.STOP)],
        ],
    )
    harness = _AcpTestHarness(engine, list_page_size=1)
    harness.on_permission = lambda _p: {"outcome": {"outcome": "selected", "optionId": "reject_once"}}
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid_a = harness.request("session/new", {"cwd": str(ws_a), "mcpServers": []})["sessionId"]
        sid_b = harness.request("session/new", {"cwd": str(ws_b), "mcpServers": []})["sessionId"]

        harness.request(
            "session/prompt",
            {
                "sessionId": sid_a,
                "prompt": [
                    {
                        "type": "text",
                        "text": "<t3_code_instructions>meta</t3_code_instructions>\n\n<user_request>问题A</user_request>",
                    }
                ],
            },
        )
        harness.request("session/prompt", {"sessionId": sid_b, "prompt": [{"type": "text", "text": "问题B"}]})

        harness.request("session/close", {"sessionId": sid_a})
        harness.request("session/close", {"sessionId": sid_b})
        assert engine.export_session(sid_a).cwd == str(ws_a.resolve())

        page1 = harness.request("session/list", {})
        assert len(page1["sessions"]) == 1
        assert "nextCursor" in page1
        page2 = harness.request("session/list", {"cursor": page1["nextCursor"]})
        assert len(page2["sessions"]) == 1
        assert {page1["sessions"][0]["sessionId"], page2["sessions"][0]["sessionId"]} == {sid_a, sid_b}

        only_a = harness.request("session/list", {"cwd": str(ws_a)})
        assert [s["sessionId"] for s in only_a["sessions"]] == [sid_a]
        assert only_a["sessions"][0]["title"] == "问题A"

        err = harness.request_expect_error("session/load", {"sessionId": sid_a, "cwd": str(ws_b), "mcpServers": []})
        assert err["code"] == INVALID_PARAMS

        harness.updates.clear()
        harness.permission_requests.clear()
        harness.request("session/load", {"sessionId": sid_a, "cwd": str(ws_a), "mcpServers": []})
        replayed = [u["update"]["sessionUpdate"] for u in harness.updates]
        assert "user_message_chunk" in replayed
        assert "agent_thought_chunk" in replayed
        assert "agent_message_chunk" in replayed

        harness.request("session/prompt", {"sessionId": sid_a, "prompt": [{"type": "text", "text": "写文件"}]})
        assert len(harness.permission_requests) == 1
        assert not (ws_a / "cold.txt").exists()

        harness.updates.clear()
        harness.request("session/resume", {"sessionId": sid_b, "cwd": str(ws_b), "mcpServers": []})
        resumed_types = [u["update"]["sessionUpdate"] for u in harness.updates]
        assert "user_message_chunk" not in resumed_types
        assert "agent_message_chunk" not in resumed_types

        harness.request("session/delete", {"sessionId": sid_b})
        with pytest.raises(ValueError):
            engine.export_session(sid_b)
        not_found = harness.request_expect_error("session/load", {"sessionId": sid_b, "cwd": str(ws_b), "mcpServers": []})
        assert not_found["code"] == RESOURCE_NOT_FOUND
    finally:
        harness.close()
        engine.close()


def test_window_resume_and_load_preserve_compacted_plan_and_cross_page_tool_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine, gateway, _ = _build_engine(tmp_path, engine_class=WindowEngine)
    profile = engine.get_profile(DEFAULT_PROFILE_NAME)
    assert profile is not None
    agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(cwd=workspace, home_dir=engine.home_dir))
    assert isinstance(agent, WindowAgent)
    agent.set_model("deepseek-v4-pro")
    for index in range(48):
        agent.messages.extend([
            Message(role=Role.USER, content=f"归档输入 {index}"),
            Message(role=Role.ASSISTANT, content=f"归档回复 {index}"),
        ])

    # 首个 100 条的 SQL 页以工具调用收尾，工具结果是下一页首条。
    agent.messages.extend([
        Message(role=Role.USER, content=f"{CONTEXT_UPDATE_PREFIX}\n内部环境通知"),
        Message(role=Role.USER, content="清点任务"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(
            id="plan-1", name="write_todos", arguments={"todos": [{"content": "回放检查", "status": "completed"}]},
        )]),
        Message(role=Role.USER, tool_results=[ToolResult(id="plan-1", name="write_todos", content="已更新")]),
        Message(role=Role.ASSISTANT, content="完成清点"),
        Message(role=Role.USER, content="尾部问题"),
        Message(role=Role.ASSISTANT, content="尾部回答", usage=Usage(input_tokens=42)),
    ])
    agent._commit_compaction("历史已归档", 102)
    session_id = agent.id
    assert engine.release_agent(session_id)
    unbound_id = engine.create_agent(profile, save=True).id

    decoded = 0
    decode = Message.model_validate_json

    def decode_message(*args: Any, **kwargs: Any) -> Message:
        nonlocal decoded
        decoded += 1
        return decode(*args, **kwargs)

    monkeypatch.setattr(Message, "model_validate_json", decode_message)
    harness = _AcpTestHarness(engine)
    params = {"sessionId": session_id, "cwd": str(workspace), "mcpServers": []}
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        other_workspace = tmp_path / "other"
        other_workspace.mkdir()
        err = harness.request_expect_error("session/load", {**params, "cwd": str(other_workspace)})
        assert err["code"] == INVALID_PARAMS
        err = harness.request_expect_error("session/resume", {**params, "sessionId": unbound_id})
        assert err["code"] == INVALID_PARAMS
        assert "未绑定" in err["message"]
        assert decoded == 0

        harness.request("session/resume", params)
        assert decoded == 6
        updates = [frame["update"] for frame in harness.updates]
        assert all(update["sessionUpdate"] not in {"user_message_chunk", "agent_message_chunk"} for update in updates)
        assert [update["entries"] for update in updates if update["sessionUpdate"] == "plan"] == [
            [{"content": "回放检查", "priority": "medium", "status": "completed"}],
        ]
        harness.request("session/close", {"sessionId": session_id})

        harness.updates.clear()
        decoded = 0
        harness.request("session/load", params)
        updates = [frame["update"] for frame in harness.updates]
        assert decoded == 104 + 6
        assert updates[0]["content"]["text"] == "归档输入 0"
        assert updates[1]["content"]["text"] == "归档回复 0"
        calls = [update for update in updates if update["sessionUpdate"].startswith("tool_call")]
        assert [(update["toolCallId"], update["status"]) for update in calls] == [
            ("replay-1", "in_progress"), ("replay-1", "completed"),
        ]
        assert any(
            update["sessionUpdate"] == "agent_thought_chunk"
            and "历史已归档" in update["content"]["text"]
            and "待办进度: 1/1 已完成" in update["content"]["text"]
            for update in updates
        )
        assert all("内部环境通知" not in update.get("content", {}).get("text", "")
                   for update in updates if isinstance(update.get("content"), dict))

        prompt = "不会进入日志正文的输入"
        harness.request("session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]})
        assert len(gateway.requests) == 1
        assert [message.content for message in gateway.requests[0].messages[1:]] == [
            f"{SUMMARY_PREFIX}\n历史已归档", "尾部问题", "尾部回答", prompt,
        ]
        assert prompt not in (engine.log_dir / f"{session_id}.log").read_text(encoding="utf-8")
    finally:
        harness.close()
        engine.close()


def test_window_load_rejects_version_change_between_history_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine, gateway, _ = _build_engine(tmp_path, engine_class=WindowEngine)
    profile = engine.get_profile(DEFAULT_PROFILE_NAME)
    assert profile is not None
    agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(cwd=workspace, home_dir=engine.home_dir))
    for index in range(60):
        agent.messages.extend([
            Message(role=Role.USER, content=f"归档输入 {index}"),
            Message(role=Role.ASSISTANT, content=f"归档回复 {index}"),
        ])
    agent._commit_compaction("已压缩历史", 119)
    session_id = agent.id
    assert engine.release_agent(session_id)

    iter_history = WindowEngine.iter_history

    def replay_with_concurrent_update(
        window: WindowEngine, session_id: str, *, revision: str,
    ) -> Iterator[Message]:
        for index, message in enumerate(iter_history(window, session_id, revision=revision), 1):
            yield message
            if index == 100:
                # 在第二页读取前用另一个引擎提交新版本。
                with closing(WindowEngine(gateway, home_dir=window.home_dir, mcp_configs={})) as writer:
                    writer.init()
                    loaded = writer.get_agent(session_id)
                    assert loaded is not None
                    loaded.rename("并发改名")

    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        params = {"sessionId": session_id, "cwd": str(workspace), "mcpServers": []}
        with monkeypatch.context() as patch:
            patch.setattr(WindowEngine, "iter_history", replay_with_concurrent_update)
            err = harness.request_expect_error("session/load", params)
        assert err["code"] == INTERNAL_ERROR
        assert "重新加载" in err["message"]
        replayed = [frame["update"].get("content", {}).get("text") for frame in harness.updates]
        assert "归档输入 0" in replayed
        assert "归档回复 59" not in replayed

        # 首次失败时不可发布会话，重试可读取完整新版本。
        harness.updates.clear()
        harness.request("session/load", params)
        replayed = [frame["update"].get("content", {}).get("text") for frame in harness.updates]
        assert "归档回复 59" in replayed
        meta = engine.get_session_meta(session_id)
        assert meta is not None
        assert meta.name == "并发改名"
    finally:
        harness.close()
        engine.close()


def test_window_acp_delete_rejects_stale_active_revision(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine, gateway, _ = _build_engine(tmp_path, engine_class=WindowEngine)
    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        directory = {"cwd": str(workspace), "mcpServers": []}
        session_id = harness.request("session/new", directory)["sessionId"]
        harness.request("session/prompt", {
            "sessionId": session_id, "prompt": [{"type": "text", "text": "对话已开始"}],
        })
        with closing(WindowEngine(gateway, home_dir=engine.home_dir, mcp_configs={})) as writer:
            writer.init()
            loaded = writer.get_agent(session_id)
            assert loaded is not None
            loaded.rename("第二个引擎的新版本")

        err = harness.request_expect_error("session/delete", {"sessionId": session_id})
        assert err["code"] == INTERNAL_ERROR
        assert "重新加载" in err["message"]
        assert engine.export_session(session_id).name == "第二个引擎的新版本"

        harness.request("session/resume", {**directory, "sessionId": session_id})
        assert harness.request("session/delete", {"sessionId": session_id}) == {}
        assert engine.get_session_meta(session_id) is None
    finally:
        harness.close()
        engine.close()


# 11. P1-8 & P1-13：子代理内部审批分配独立 ID 且敏感参数键脱敏为 ***
def test_nested_consult_tool_call_id_and_secret_redaction(tmp_path: Path) -> None:
    updates: list[dict[str, Any]] = []
    tracer = AcpTurnTracer(
        session_id="s-sub",
        profile_name="开发助手",
        cwd=tmp_path,
        log_dir=tmp_path / "logs",
        emit_update=updates.append,
        context_window_getter=lambda: 0,
        on_transport_error=lambda: None,
    )
    tracer.begin_turn()
    parent_call = ToolCall(id="parent-1", name="delegate", arguments={"task": "分析改动"})
    tracer.on_tool_start(parent_call)
    assert updates[-1]["kind"] == "think"
    assert updates[-1]["title"] == "只读咨询: 分析改动"
    parent_id = tracer.current_tool_call_id(parent_call)

    # 子会话里的新调用获得独立 ID。
    child_read = ToolCall(id="child-r1", name="read", arguments={"file_path": "a.py"})
    child_id = tracer.current_tool_call_id(child_read)
    assert child_id != parent_id
    assert "-sub" in child_id

    # 同名空 ID 咨询在嵌套上下文中也要获得独立 ID。
    from vnag.tools.subagent_tools import SubagentContext, use_subagent_context

    empty_parent = ToolCall(id="", name="delegate", arguments={"task": "outer"})
    tracer.on_tool_start(empty_parent)
    empty_parent_id = tracer.current_tool_call_id(empty_parent)
    engine, _, _ = _build_engine(tmp_path / "sub_iso")
    try:
        profile = engine.get_all_profiles()[0]
        nested_ctx = SubagentContext(
            engine=engine,
            parent_profile=profile,
            parent_gateway_name="DeepSeek",
            parent_model="deepseek-v4-pro",
            depth=1,
        )
        with use_subagent_context(nested_ctx):
            empty_child = ToolCall(id="", name="delegate", arguments={"task": "inner"})
            empty_child_id = tracer.current_tool_call_id(empty_child)
        assert empty_child_id != empty_parent_id
        assert "-sub" in empty_child_id
    finally:
        engine.close()

    redacted = sanitize_tool_input({
        "url": "https://api.example.com",
        "headers": {"Authorization": "Bearer raw-jwt", "X-Api-Key": "k-123"},
        "nested": {"db_password": "p@ss", "access_token": "tok-xyz", "safe": "ok"},
    })
    assert redacted["headers"]["Authorization"] == "***"
    assert redacted["headers"]["X-Api-Key"] == "***"
    assert redacted["nested"]["db_password"] == "***"
    assert redacted["nested"]["access_token"] == "***"
    assert redacted["nested"]["safe"] == "ok"


# 12. P1-9 & P1-10：session/load 回放空 ID 多工具配对、跳过内部上下文通知、回放图片附件与跨能力恢复
def test_session_load_replay_empty_tool_ids_internal_notice_and_image_attachments(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    engine, gw, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine, default_profile="开发助手", enable_image=True)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"form": {}}}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        png_b64 = base64.b64encode(_make_png_1x1()).decode("ascii")
        harness.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {"type": "text", "text": "带图消息"},
                    {"type": "image", "mimeType": "image/png", "data": png_b64},
                ],
            },
        )
        # 注入空 ID 工具调用、旧委派记录、内部上下文通知和失效附件。
        agent = engine.get_agent(sid)
        assert agent is not None
        agent.session.messages.extend([
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(id="", name="read", arguments={"file_path": "a.txt"}),
                    ToolCall(id="", name="read", arguments={"file_path": "b.txt"}),
                    ToolCall(id="", name="delegate", arguments={"task": "分析"}),
                    ToolCall(id="", name="delegate", arguments={"task": "修订", "agent": "agent_editor"}),
                    ToolCall(id="legacy", name="subagent", arguments={"task": "旧分析", "read_only": True}),
                ],
            ),
            Message(
                role=Role.USER,
                content="",
                tool_results=[
                    ToolResult(id="", name="read", content="content A"),
                    ToolResult(id="", name="read", content="content B"),
                    ToolResult(id="", name="delegate", content="分析结果"),
                    ToolResult(id="", name="delegate", content="修订结果"),
                    ToolResult(id="legacy", name="subagent", content="旧分析结果"),
                ],
            ),
            Message(role=Role.USER, content=f"{CONTEXT_UPDATE_PREFIX}\n内部上下文更新"),
            Message(role=Role.USER, content="background job bash-finished", job_notice=True),
            Message(
                role=Role.USER,
                content="缺图消息",
                attachments=[
                    Attachment(
                        kind=AttachmentKind.IMAGE,
                        name="gone.png",
                        mime="image/png",
                        path=str(tmp_path / "outside.png"),
                    )
                ],
            ),
        ])
        agent.save_session()
        harness.request("session/close", {"sessionId": sid})
    finally:
        harness.close()

    # 换用不支持 elicitation.form 的新连接恢复会话
    harness2 = _AcpTestHarness(engine, default_profile="开发助手", enable_image=True)
    try:
        harness2.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        requests_before_load = len(gw.requests)
        harness2.request("session/load", {"sessionId": sid, "cwd": str(workspace), "mcpServers": []})
        assert len(gw.requests) == requests_before_load

        tool_starts = [u["update"] for u in harness2.updates if u["update"]["sessionUpdate"] == "tool_call"]
        tool_ends = [u["update"] for u in harness2.updates if u["update"]["sessionUpdate"] == "tool_call_update"]
        assert len(tool_starts) == len(tool_ends) == 5
        assert [e["toolCallId"] for e in tool_ends] == [s["toolCallId"] for s in tool_starts]
        assert "只读咨询" in tool_starts[2]["title"] and tool_starts[2]["kind"] == "think"
        assert "agent_editor" in tool_starts[3]["title"] and tool_starts[3]["kind"] == "other"
        assert "subagent" in tool_starts[-1]["title"]
        assert tool_starts[-1]["rawInput"] == {"task": "旧分析", "read_only": True}
        assert tool_ends[-1]["content"][0]["content"]["text"] == "旧分析结果"

        user_chunks = [u["update"]["content"] for u in harness2.updates if u["update"]["sessionUpdate"] == "user_message_chunk"]
        texts = [c["text"] for c in user_chunks if c.get("type") == "text"]
        images = [c for c in user_chunks if c.get("type") == "image"]
        assert not any(CONTEXT_UPDATE_PREFIX in t for t in texts)
        assert "background job bash-finished" not in texts
        assert len(images) == 1 and images[0]["data"] == png_b64
        assert any("图片附件不可用" in t for t in texts)

        # 跨客户端恢复后，工具集同步去掉 ask_user，但已有历史的 messages[0] 保持不可变以保护前缀缓存
        harness2.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "继续"}]})
        sent = gw.requests[-1]
        assert "ask_user" not in [s.name for s in sent.tool_schemas]
        assert any(message.job_notice and message.content == "background job bash-finished" for message in sent.messages)
        assert sent.messages[0].role == Role.SYSTEM
    finally:
        harness2.close()
        engine.close()


# 13. P1-11：短写传输循环与 BrokenPipe 自动触发取消
def test_short_write_transport_and_broken_pipe_triggers_cancel() -> None:
    class _ShortWriter:
        def __init__(self, fail: bool = False) -> None:
            self.chunks: list[bytes] = []
            self.fail = fail

        def write(self, data: bytes | memoryview) -> int:
            if self.fail:
                raise BrokenPipeError("broken pipe")
            raw = bytes(data)
            n = min(3, len(raw))
            self.chunks.append(raw[:n])
            return n

        def flush(self) -> None:
            return None

    short_writer = _ShortWriter(fail=False)
    # 模拟仅接收 3 字节短写的最小写出对象
    transport = StdioJsonRpcTransport(io.BytesIO(b""), short_writer)  # type: ignore[arg-type]
    assert transport.send_notification("session/update", {"hello": "world"}) is True
    full_line = b"".join(short_writer.chunks)
    assert full_line.endswith(b"\n")
    assert json.loads(full_line.decode("utf-8"))["params"] == {"hello": "world"}

    broken_writer = _ShortWriter(fail=True)
    # 模拟写出时抛出 BrokenPipeError 的最小写出对象
    broken_transport = StdioJsonRpcTransport(io.BytesIO(b""), broken_writer)  # type: ignore[arg-type]
    assert broken_transport.send_notification("session/update", {"x": 1}) is False


# 14. P1-14 & P1-12：模型目录严格 256 上限与真实子进程 SIGTERM 优雅退出
def test_catalog_cap_256_models_and_sigterm_clean_exit(tmp_path: Path) -> None:
    many_models = [
        ModelInfo(id=f"model-{i}", provider="deepseek", name=f"Model {i}")
        for i in range(300)
    ]
    gw = _ScriptGateway("DeepSeek", many_models)
    engine = AgentEngine(gw, gateway_name="DeepSeek", home_dir=tmp_path / "home", mcp_configs={})
    engine.init()
    try:
        options, choice_map, _ = build_config_options(
            engine=engine,
            current_gateway="DeepSeek",
            current_model="custom-unlisted-model",
            current_effort=None,
            current_mode="default",
            current_profile_name="开发助手",
            profile_locked=False,
        )
        model_opt = next(opt for opt in options if opt["id"] == "model")
        total = sum(len(group["options"]) for group in model_opt["options"])
        assert total == MAX_CATALOG_MODELS
        assert len(choice_map) == MAX_CATALOG_MODELS
        assert "DeepSeek/custom-unlisted-model" in choice_map
    finally:
        engine.close()

    if os.name == "posix":
        workspace = tmp_path / "ws"
        workspace.mkdir()
        iso_home = tmp_path / "sig_home"
        env = os.environ.copy()
        pkg_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(
            [sys.executable, "-m", "vnag.acp", "--home-dir", str(iso_home)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(workspace),
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(
                (json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}) + "\n").encode()
            )
            proc.stdin.flush()
            first_line = proc.stdout.readline()
            assert json.loads(first_line.decode("utf-8"))["id"] == 1
            # 保持 stdin 打开，直接发送 SIGTERM 验证主循环迅速优雅退出而非死锁
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5.0)
            assert rc == 0
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdin.close()
            proc.stdout.close()


# 15. MCP 解析校验、会话隔离、端到端 stub 挂载与启动失败回滚
def test_mcp_bridge_validation_and_session_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert normalize_server_name("My MCP Server (中文)") != ""
    parsed = parse_acp_mcp_servers(
        [
            {
                "name": "local-tool",
                "command": sys.executable,
                "args": ["-c", "pass"],
                "env": [{"name": "API_TOKEN", "value": "secret_val"}],
            },
            {
                "type": "http",
                "name": "remote-api",
                "url": "https://example.com/mcp",
                "headers": [{"name": "Authorization", "value": "Bearer tok"}],
            },
        ],
        session_cwd=str(tmp_path),
    )
    assert set(parsed) == {"local-tool", "remote-api"}
    assert parsed["local-tool"].env == {"API_TOKEN": "secret_val"}
    assert parsed["remote-api"].headers == {"Authorization": "Bearer tok"}

    with pytest.raises(AcpRpcError) as exc_info:
        parse_acp_mcp_servers([{"name": "bad", "command": "python"}], session_cwd=str(tmp_path))
    assert exc_info.value.code == INVALID_PARAMS

    with pytest.raises(AcpRpcError):
        parse_acp_mcp_servers(
            [
                {
                    "name": "dup",
                    "command": sys.executable,
                    "env": [{"name": "K", "value": "1"}, {"name": "K", "value": "2"}],
                }
            ],
            session_cwd=str(tmp_path),
        )

    # McpManager(configs={}) 绝不读取磁盘 mcp_config.json
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp_config.json").write_text('{"mcpServers": "INVALID"}', encoding="utf-8")
    empty_mgr = McpManager(home_dir=home, configs={})
    assert empty_mgr.list_servers() == []
    assert empty_mgr.list_tools() == []

    class _StubMcpManager(McpManager):
        def __init__(self, tool_name: str) -> None:
            super().__init__(configs={})
            self._schema = ToolSchema(
                name=tool_name,
                description="stub",
                parameters={"type": "object", "properties": {}},
            )
            self.closed = False

        def wait_until_ready(self, *, timeout: float | None = None) -> bool:
            return True

        def list_tools(self) -> list[ToolSchema]:
            return [self._schema]

        def execute_tool(
            self, tool_name: str, arguments: dict[str, Any], *, timeout: float | None = None,
            exact_only: bool = False, cancel_check: Callable[[], bool] | None = None,
        ) -> str:
            return f"ran:{tool_name}"

        def close(self, *, timeout: float | None = None) -> None:
            self.closed = True

    engine, gw, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [
                Delta(
                    id="mcp1",
                    tool_calls=[ToolCall(id="mc-1", name="srv_alpha", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="mcp2", content="mcp done", finish_reason=FinishReason.STOP)],
        ],
    )
    stub_mgr = _StubMcpManager("srv_alpha")

    def _fake_mount(
        base_engine: AgentEngine,
        raw_servers: Any,
        *,
        session_cwd: str,
    ) -> tuple[AgentEngine, McpManager | None, tuple[str, ...]]:
        if not raw_servers:
            return base_engine, None, ()
        view = base_engine.with_mcp(stub_mgr)
        return view, stub_mgr, ("srv_alpha",)

    import vnag.acp.session as session_mod

    monkeypatch.setattr(session_mod, "mount_session_mcp", _fake_mount)
    harness = _AcpTestHarness(engine, permission_mode="full_auto")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request(
            "session/new",
            {"cwd": str(workspace), "mcpServers": [{"name": "alpha", "command": sys.executable}]},
        )["sessionId"]
        res = harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "调 MCP"}]})
        assert res["stopReason"] == "end_turn"
        assert "srv_alpha" in [s.name for s in gw.requests[0].tool_schemas]
        assert gw.requests[1].messages[-1].tool_results[0].content == "ran:srv_alpha"
        assert not engine.has_tool("srv_alpha")

        harness.request("session/close", {"sessionId": sid})
        assert stub_mgr.closed is True
    finally:
        harness.close()
        engine.close()


# 16. 内联图片校验（正反例）与真实 python -m vnag.acp 子进程 stdout 绝对纯净
def test_inline_image_validation_and_subprocess_stdout_purity(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    png_b64 = base64.b64encode(_make_png_1x1()).decode("ascii")

    # 未开启 enable_image 时拒绝 image 块
    engine_off, _, _ = _build_engine(tmp_path / "off")
    h_off = _AcpTestHarness(engine_off, enable_image=False)
    try:
        h_off.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = h_off.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        err = h_off.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "image", "mimeType": "image/png", "data": png_b64}]},
        )
        assert err["code"] == INVALID_PARAMS
    finally:
        h_off.close()
        engine_off.close()

    # 开启 enable_image：正例落盘 + 魔数不符/非规范 base64 拒绝
    engine_on, gw_on, _ = _build_engine(tmp_path / "on")
    h_on = _AcpTestHarness(engine_on, enable_image=True)
    try:
        h_on.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = h_on.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]

        # 魔数与 mimeType 不符
        bad_mime = h_on.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "image", "mimeType": "image/jpeg", "data": png_b64}]},
        )
        assert bad_mime["code"] == INVALID_PARAMS

        # 非规范 base64
        bad_b64 = h_on.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "image", "mimeType": "image/png", "data": "not*valid*b64"}]},
        )
        assert bad_b64["code"] == INVALID_PARAMS

        res = h_on.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {"type": "text", "text": "看图"},
                    {"type": "image", "mimeType": "image/png", "data": png_b64},
                ],
            },
        )
        assert res["stopReason"] == "end_turn"
        user_msg = gw_on.requests[0].messages[1]
        assert len(user_msg.attachments) == 1
        assert Path(user_msg.attachments[0].path).is_file()
    finally:
        h_on.close()
        engine_on.close()

    # 真实子进程冒烟测试：stdout 仅包含严格 NDJSON 协议帧
    iso_home = tmp_path / "subproc_home"
    env = os.environ.copy()
    pkg_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "vnag.acp", "--home-dir", str(iso_home)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(workspace),
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 2, "clientCapabilities": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(workspace), "mcpServers": []}},
    ]
    payload = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
    stdout_bytes, _stderr_bytes = proc.communicate(payload, timeout=15)
    assert proc.returncode == 0
    lines = [line for line in stdout_bytes.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    parsed_frames = [json.loads(line) for line in lines]
    responses = {frame["id"]: frame["result"] for frame in parsed_frames if "id" in frame}
    assert responses[1]["protocolVersion"] == 1
    new_index = next(i for i, frame in enumerate(parsed_frames) if frame.get("id") == 2)
    notice_index, = (i for i, frame in enumerate(parsed_frames) if frame.get("method") == "session/update")
    assert new_index < notice_index
    notice = parsed_frames[notice_index]["params"]
    assert notice["sessionId"] == responses[2]["sessionId"]
    assert notice["update"]["sessionUpdate"] == "available_commands_update"
    assert {cmd["name"] for cmd in notice["update"]["availableCommands"]} == {"tasks", "cancel"}


# 17. session/delete 附件目录安全清理：拒绝路径穿越、符号链接别名与 Fail-Loud 删盘报错
def test_session_delete_cleans_attachments_and_rejects_symlink_or_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import session_attachment_dir

    workspace = tmp_path / "ws"
    workspace.mkdir()
    png_b64 = base64.b64encode(_make_png_1x1()).decode("ascii")

    # 校验 session_attachment_dir 拒绝越界、非法字符、符号链接根/会话别名
    iso_home = tmp_path / "iso_home"
    iso_home.mkdir()
    assert session_attachment_dir(iso_home, "../escape") is None
    assert session_attachment_dir(iso_home, "a/b") is None
    assert session_attachment_dir(iso_home, "a\\b") is None
    assert session_attachment_dir(iso_home, "bad:") is None
    assert session_attachment_dir(iso_home, "trailing.") is None
    assert session_attachment_dir(iso_home, "CON") is None

    att_root = iso_home / "acp_attachments"
    att_root.mkdir()
    victim = tmp_path / "victim_dir"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe", encoding="utf-8")
    alias_link = att_root / "alias_sid"
    alias_link.symlink_to(victim, target_is_directory=True)
    assert session_attachment_dir(iso_home, "alias_sid") is None

    # 正常会话传图后 delete 应同步清除附件目录；若 rmtree 失败则显式返回 INTERNAL_ERROR
    engine, _, _ = _build_engine(tmp_path / "att")
    harness = _AcpTestHarness(engine, enable_image=True)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request(
            "session/prompt",
            {
                "sessionId": sid,
                "prompt": [
                    {"type": "text", "text": "传图"},
                    {"type": "image", "mimeType": "image/png", "data": png_b64},
                ],
            },
        )
        attach_dir = engine.home_dir / "acp_attachments" / sid
        assert attach_dir.is_dir() and list(attach_dir.glob("*.png"))

        # 模拟删除失败必须 Fail-Loud，再恢复后可成功重试清理
        import vnag.acp.server as server_mod

        orig_rmtree = server_mod.shutil.rmtree

        def _fail_rmtree(_path: Any) -> None:
            raise PermissionError("busy attachment")

        monkeypatch.setattr(server_mod.shutil, "rmtree", _fail_rmtree)
        err = harness.request_expect_error("session/delete", {"sessionId": sid})
        assert err["code"] == INTERNAL_ERROR
        assert attach_dir.exists()

        monkeypatch.setattr(server_mod.shutil, "rmtree", orig_rmtree)
        assert harness.request("session/delete", {"sessionId": sid}) == {}
        assert not attach_dir.exists()
        assert (victim / "keep.txt").read_text(encoding="utf-8") == "safe"
    finally:
        harness.close()
        engine.close()


# 18. session/load 与 session/resume 在回放/同步期间保持 _busy_sessions 独占，失败时先关旧会话再释放
def test_restore_exclusivity_during_replay_and_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    workspace = tmp_path / "ws"
    workspace.mkdir()
    engine, _, _ = _build_engine(tmp_path / "res")
    harness = _AcpTestHarness(engine)
    replay_entered = threading.Event()
    replay_release = threading.Event()
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "首轮"}]})
        harness.request("session/close", {"sessionId": sid})

        orig_replay = AcpSession.replay_history

        def _paused_replay(self: AcpSession) -> None:
            replay_entered.set()
            assert replay_release.wait(timeout=5.0)
            orig_replay(self)

        monkeypatch.setattr(AcpSession, "replay_history", _paused_replay)
        load_req = harness.send_request_async(
            "session/load",
            {"sessionId": sid, "cwd": str(workspace), "mcpServers": []},
        )
        assert replay_entered.wait(timeout=5.0)

        err_del = harness.request_expect_error("session/delete", {"sessionId": sid})
        assert err_del["code"] == INVALID_PARAMS
        err_prompt = harness.request_expect_error(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "抢跑"}]},
        )
        assert err_prompt["code"] == RESOURCE_NOT_FOUND

        replay_release.set()
        load_resp = harness.wait_response(load_req, timeout=5.0)
        assert "result" in load_resp

        # 验证 session/resume 失败时：先关闭未发布会话并卸载引擎实例，再释放 _busy_sessions 使后续恢复成功
        harness.request("session/close", {"sessionId": sid})
        orig_sync = AcpSession.sync_resume_state

        def _boom_sync(_self: AcpSession) -> None:
            raise RuntimeError("sync failed")

        monkeypatch.setattr(AcpSession, "sync_resume_state", _boom_sync)
        err_resume = harness.request_expect_error(
            "session/resume",
            {"sessionId": sid, "cwd": str(workspace), "mcpServers": []},
        )
        assert err_resume["code"] == INTERNAL_ERROR

        monkeypatch.setattr(AcpSession, "sync_resume_state", orig_sync)
        resumed = harness.request("session/resume", {"sessionId": sid, "cwd": str(workspace), "mcpServers": []})
        assert "configOptions" in resumed
    finally:
        replay_release.set()
        harness.close()
        engine.close()


# 19. close 超时后迟到线程触发 tracer 收尾更新必须被 _silence_updates 静默，且 prompt 返回 cancelled
def test_close_timeout_silences_late_tracer_updates_and_returns_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool_started = threading.Event()
    tool_release = threading.Event()

    # 让工具执行阻塞，保证 close(wait_timeout=0.05) 超时时有一个已打开但未闭合的 tool_call 卡片；
    # 解除阻塞后 execute_reserved_turn.finally 会真实调用 flush_unclosed_as_cancelled() -> _emit_update()
    def _blocking_write(_self: AgentEngine, tool_call: ToolCall, **_kwargs: Any) -> ToolResult:
        tool_started.set()
        tool_release.wait(timeout=5.0)
        return ToolResult(id=tool_call.id, name=tool_call.name, content="late result", is_error=False)

    engine, _, _ = _build_engine(
        tmp_path / "late",
        scripts_a=[
            [
                Delta(
                    id="s1",
                    tool_calls=[ToolCall(id="tc-1", name="write", arguments={"file_path": "x.txt", "content": "x"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ],
    )
    monkeypatch.setattr(engine, "execute_tool", _blocking_write.__get__(engine, AgentEngine))

    orig_close = AcpSession.close

    def _short_close(self: AcpSession, *, wait_timeout: float = 5.0, disable_save: bool = False) -> None:
        orig_close(self, wait_timeout=min(wait_timeout, 0.05), disable_save=disable_save)

    monkeypatch.setattr(AcpSession, "close", _short_close)
    harness = _AcpTestHarness(engine, permission_mode="full_auto")
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        prompt_req = harness.send_request_async(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "阻塞工具"}]},
        )
        assert tool_started.wait(timeout=5.0)

        # 经标准 session/close 生命周期入口触发短超时关闭
        assert harness.request("session/close", {"sessionId": sid}) == {}
        harness.updates.clear()

        # 解除阻塞后，tracer.flush_unclosed_as_cancelled() 会触发 _emit_update，但必须被完全静默
        tool_release.set()
        prompt_resp = harness.wait_response(prompt_req, timeout=5.0)
        assert prompt_resp["result"]["stopReason"] == "cancelled"
        assert harness.updates == []
    finally:
        tool_release.set()
        harness.close()
        engine.close()


# 20. 默认 auto_edits、四档 permission configOption、get_skill 只读豁免与 Plan/PathPolicy/deny_always 边界
def test_acp_default_auto_edits_permission_config_and_get_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_temporary_windows_shell_policy(monkeypatch)
    from vnag.acp import cli as acp_cli

    assert acp_cli.parse_args([]).permission_mode == "auto_edits"

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "edit_me.txt").write_bytes(b"alpha\n")

    # 在隔离 home_dir 下放置一个测试 Skill，验证 get_skill 在各模式下免弹窗
    home_dir = tmp_path / "vnag_home"
    skill_dir = home_dir / "skills" / "perm-demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: perm-demo-skill\ndescription: demo skill for permission test\n---\nSKILL_BODY_OK\n",
        encoding="utf-8",
    )

    shell_command = f'"{sys.executable}" -c "print(\'SHELL_OK\')"'
    if SHELL_TOOL == "pwsh":
        shell_command = "& " + shell_command
    scripts = [
        # 第 1 轮（默认 auto_edits）：write + edit + get_skill 免弹窗；向运行目录 write 仍受 PathPolicy 阻断；Shell 仍弹窗
        [
            Delta(
                id="r1-1",
                tool_calls=[
                    ToolCall(id="w1", name="write", arguments={"file_path": "created.txt", "content": "ok"}),
                    ToolCall(
                        id="e1",
                        name="edit",
                        arguments={
                            "file_path": "edit_me.txt",
                            "old_string": "alpha",
                            "new_string": "beta",
                        },
                    ),
                    ToolCall(id="sk1", name="get_skill", arguments={"skill_name": "perm-demo-skill"}),
                    ToolCall(id="esc1", name="write", arguments={"file_path": ".vnag/escape.txt", "content": "bad"}),
                    ToolCall(id="sh1", name=SHELL_TOOL, arguments={"command": "echo hi"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r1-2", content="第一轮完成", finish_reason=FinishReason.STOP)],
        # 第 2 轮（切到 ask）：get_skill 免弹窗，write 弹窗并被 reject_always 永久拒绝
        [
            Delta(
                id="r2-1",
                tool_calls=[
                    ToolCall(id="sk2", name="get_skill", arguments={"skill_name": "perm-demo-skill"}),
                    ToolCall(id="w2", name="write", arguments={"file_path": "denied.txt", "content": "no"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r2-2", content="第二轮完成", finish_reason=FinishReason.STOP)],
        # 第 3 轮（切回 auto_edits）：已被 reject_always 的 write 仍须被拒绝，不绕过显式拒绝记忆
        [
            Delta(
                id="r3-1",
                tool_calls=[
                    ToolCall(id="w3", name="write", arguments={"file_path": "still_denied.txt", "content": "no"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r3-2", content="第三轮完成", finish_reason=FinishReason.STOP)],
        # 第 4 轮（切到 read_only）：get_skill 放行，edit 抛出 ToolError 且不弹窗
        [
            Delta(
                id="r4-1",
                tool_calls=[
                    ToolCall(id="sk4", name="get_skill", arguments={"skill_name": "perm-demo-skill"}),
                    ToolCall(
                        id="e4",
                        name="edit",
                        arguments={
                            "file_path": "edit_me.txt",
                            "old_string": "beta",
                            "new_string": "gamma",
                        },
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r4-2", content="第四轮完成", finish_reason=FinishReason.STOP)],
        # 第 5 轮（mode=default + permission=full_auto）：reject_always 永久拒绝仍高于 full_auto，未拒绝的 Shell 自动放行
        [
            Delta(
                id="r5-1",
                tool_calls=[
                    ToolCall(id="w5", name="write", arguments={"file_path": "full_auto_denied.txt", "content": "no"}),
                    ToolCall(
                        id="sh5",
                        name=SHELL_TOOL,
                        arguments={"command": shell_command},
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r5-2", content="第五轮完成", finish_reason=FinishReason.STOP)],
        # 第 6 轮（permission=auto_edits + mode=plan）：plan 仍为最高优先级硬拒 write，但放行 get_skill
        [
            Delta(
                id="r6-1",
                tool_calls=[
                    ToolCall(id="sk6", name="get_skill", arguments={"skill_name": "perm-demo-skill"}),
                    ToolCall(id="w6", name="write", arguments={"file_path": "plan_blocked.txt", "content": "no"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="r6-2", content="第六轮完成", finish_reason=FinishReason.STOP)],
    ]
    engine, gw, _ = _build_engine(tmp_path, scripts_a=scripts)
    # 传入 permission_mode=None 以真实测试 AcpServer 默认权限模式（auto_edits）
    harness = _AcpTestHarness(engine, default_profile="开发助手", permission_mode=None)
    perm_replies: list[dict[str, Any]] = [
        {"outcome": {"outcome": "selected", "optionId": "reject_once"}},  # r1 Shell
        {"outcome": {"outcome": "selected", "optionId": "reject_always"}},  # r2 write
    ]
    harness.on_permission = lambda _p: perm_replies.pop(0)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        new_res = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})
        sid = new_res["sessionId"]
        opts = {opt["id"]: opt for opt in new_res["configOptions"]}
        assert opts["permission"]["currentValue"] == "auto_edits"

        # 第 1 轮：仅 Shell 触发 1 次审批；write/edit/get_skill 全部免弹窗成功；.vnag/escape.txt 被 PathPolicy 拦截
        r1 = harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "/ask-all 第一轮"}]})
        assert r1["stopReason"] == "end_turn"
        assert gw.requests[0].messages[-1].content == "/ask-all 第一轮"
        assert "# 技能: ask-all" in gw.requests[0].messages[1].content
        assert (workspace / "created.txt").read_text(encoding="utf-8") == "ok"
        assert (workspace / "edit_me.txt").read_text(encoding="utf-8") == "beta\n"
        assert not (workspace / ".vnag/escape.txt").exists()
        assert len(harness.permission_requests) == 1
        assert harness.permission_requests[0]["toolCall"]["kind"] == "execute"
        r1_results = {r.id: r for r in gw.requests[1].messages[-1].tool_results}
        assert r1_results["sk1"].is_error is False and "SKILL_BODY_OK" in r1_results["sk1"].content
        assert r1_results["esc1"].is_error is True
        assert r1_results["sh1"].is_error is True

        # 第 2 轮：切换为 ask，仅 write 触发 1 次审批（选 reject_always），get_skill 不弹窗
        set_ask = harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "ask"},
        )
        assert {o["id"]: o for o in set_ask["configOptions"]}["permission"]["currentValue"] == "ask"
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "第二轮"}]})
        assert "# 技能: ask-all" not in gw.requests[2].model_dump_json()
        assert len(harness.permission_requests) == 2
        assert harness.permission_requests[1]["toolCall"]["kind"] == "edit"
        assert not (workspace / "denied.txt").exists()

        # 第 3 轮：切回 auto_edits，reject_always 记忆仍优先阻断 write（不弹窗也不写入）
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "auto_edits"},
        )
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "第三轮"}]})
        assert len(harness.permission_requests) == 2
        assert not (workspace / "still_denied.txt").exists()

        # 第 4 轮：切换为 read_only，get_skill 成功，edit 直接返回只读错误且不弹窗
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "read_only"},
        )
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "第四轮"}]})
        assert len(harness.permission_requests) == 2
        assert (workspace / "edit_me.txt").read_text(encoding="utf-8") == "beta\n"
        r4_results = {r.id: r for r in gw.requests[-1].messages[-1].tool_results}
        assert r4_results["sk4"].is_error is False
        assert r4_results["e4"].is_error is True and "只读权限模式" in r4_results["e4"].content

        # 第 5 轮：mode=default + permission=full_auto，已被 reject_always 的 write 仍须拒绝，Shell 自动放行
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "full_auto"},
        )
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "第五轮"}]})
        assert len(harness.permission_requests) == 2
        assert not (workspace / "full_auto_denied.txt").exists()
        r5_results = {r.id: r for r in gw.requests[-1].messages[-1].tool_results}
        assert r5_results["w5"].is_error is True
        assert r5_results["sh5"].is_error is False and "SHELL_OK" in r5_results["sh5"].content

        # 第 6 轮：切换为 permission=auto_edits + mode=plan，plan 硬守卫仍高于 auto_edits，且放行 get_skill
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "auto_edits"},
        )
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "mode", "value": "plan"},
        )
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "第六轮"}]})
        assert len(harness.permission_requests) == 2
        assert not (workspace / "plan_blocked.txt").exists()
        r6_results = {r.id: r for r in gw.requests[-1].messages[-1].tool_results}
        assert r6_results["sk6"].is_error is False and "SKILL_BODY_OK" in r6_results["sk6"].content
        assert r6_results["w6"].is_error is True and "plan" in r6_results["w6"].content

        # 非法 permission 值必须返回 INVALID_PARAMS
        bad_err = harness.request_expect_error(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "invalid_mode"},
        )
        assert bad_err["code"] == INVALID_PARAMS

        # close -> load 冷恢复后，运行期 permission 重置为服务端默认 auto_edits（不随会话 JSON 持久化）
        harness.request(
            "session/set_config_option",
            {"sessionId": sid, "configId": "permission", "value": "read_only"},
        )
        harness.request("session/close", {"sessionId": sid})
        loaded = harness.request("session/load", {"sessionId": sid, "cwd": str(workspace), "mcpServers": []})
        loaded_opts = {opt["id"]: opt for opt in loaded["configOptions"]}
        assert loaded_opts["permission"]["currentValue"] == "auto_edits"
    finally:
        harness.close()
        engine.close()


@pytest.mark.parametrize(
    ("declarations", "message"),
    [
        ([{"name": ""}], "非法的服务名称"),
        ([{"name": "sample", "type": "pipe"}], "不支持的传输类型"),
        ([{"name": "sample", "command": ""}], "缺少有效的 command"),
        ([{"name": "sample", "command": sys.executable, "args": "script"}], "args 必须为字符串列表"),
        ([{"name": "sample", "command": sys.executable, "env": [42]}], "条目必须包含 name 和 value"),
        ([{"name": "sample", "command": sys.executable, "env": {"SAMPLE": 42}}], "name 和 value 必须为字符串"),
        ([{"name": "sample", "command": sys.executable, "env": "SAMPLE=value"}], "必须为 name/value 列表"),
        ([{"name": "sample", "command": sys.executable, "env": {"A=B": "value"}}], "非法的环境变量条目"),
        ([{"name": "sample", "type": "sse"}], "缺少有效的 url"),
        ([{"name": "sample", "type": "http", "url": "file:///synthetic"}], "合法 http/https 地址"),
        (
            [{"name": "sample", "type": "http", "url": "https://sample.invalid", "headers": {"Bad:Name": "x"}}],
            "包含非法的 HTTP 头字段",
        ),
        (
            [{"name": "sample", "command": sys.executable}, {"name": "sample", "command": sys.executable}],
            "重复的服务名称",
        ),
    ],
)
def test_acp_invalid_mcp_declarations_do_not_mount_or_create_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declarations: list[dict[str, Any]], message: str,
) -> None:
    from vnag.acp import bridge

    engine, gateway, _ = _build_engine(tmp_path)
    nonempty_configs: list[dict[str, Any]] = []

    def forbidden_manager(*, configs: dict[str, Any]) -> McpManager:
        if configs:
            nonempty_configs.append(configs)
        return McpManager(configs={})

    monkeypatch.setattr(bridge, "McpManager", forbidden_manager)
    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1})
        error = harness.request_expect_error(
            "session/new", {"cwd": str(tmp_path), "mcpServers": declarations},
        )
        assert error["code"] == INVALID_PARAMS and message in error["message"]
        assert nonempty_configs == []
        assert harness.request("session/list")["sessions"] == []
        assert not (engine.home_dir / "sessions.db").exists()
        assert gateway.requests == []
        fresh = harness.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        assert harness.request("session/prompt", _acp_prompt(fresh["sessionId"], "正常会话"))["stopReason"] == "end_turn"
    finally:
        harness.close()
        engine.close()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("sdk_missing", "需要安装可选依赖"),
        ("not_ready", "启动超时"),
        ("remote_failure", "客户端 MCP 服务启动失败"),
        ("collision", "重复定义"),
        ("constructor", "挂载客户端 MCP 服务失败"),
    ],
)
def test_acp_failed_mcp_resume_preserves_history_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, message: str,
) -> None:
    from vnag.acp import bridge

    class _MountManager(McpManager):
        def __init__(self, mode: str) -> None:
            super().__init__(configs={})
            self.mode = mode
            self.close_count = 0

        def wait_until_ready(self, *, timeout: float | None = None) -> bool:
            return self.mode != "not_ready"

        def get_server_errors(self) -> dict[str, str]:
            if self.mode == "remote_failure":
                return {"sample": "Authorization: Bearer synthetic-mcp-secret"}
            return {}

        def list_tools(self) -> list[ToolSchema]:
            schema = ToolSchema(name="sample_read", description="读取合成样本", parameters={"type": "object"})
            return [schema, schema] if self.mode == "collision" else [schema]

        def close(self, *, timeout: float | None = None) -> None:
            self.close_count += 1
            super().close(timeout=timeout)

    created: list[_MountManager] = []
    mcp_connect = True

    def fake_manager(*, configs: dict[str, Any]) -> McpManager:
        if not configs:
            return McpManager(configs={})
        if failure == "constructor" and mcp_connect:
            raise OSError("启动失败")
        manager = _MountManager(failure if mcp_connect else "ready")
        created.append(manager)
        return manager

    engine, gateway, _ = _build_engine(tmp_path)
    monkeypatch.setattr(bridge, "McpManager", fake_manager)
    monkeypatch.setattr(bridge, "is_mcp_sdk_available", lambda: failure != "sdk_missing" or not mcp_connect)
    harness = _AcpTestHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1})
        base = {"cwd": str(tmp_path), "mcpServers": []}
        sid = harness.request("session/new", base)["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid, "保存合成历史"))["stopReason"] == "end_turn"
        harness.request("session/close", {"sessionId": sid})
        before = engine.export_session(sid)
        revision = engine.session_store.version(sid)
        assert revision is not None

        mount = {"name": "sample", "command": sys.executable}
        request = {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": [mount]}
        error = harness.request_expect_error("session/resume", request)
        assert error["code"] == INVALID_PARAMS and message in error["message"]
        assert "synthetic-mcp-secret" not in json.dumps(error)
        assert not engine.has_tool("sample_read")
        assert engine.export_session(sid) == before and engine.session_store.version(sid) == revision
        assert harness.request_expect_error("session/prompt", _acp_prompt(sid, "抢跑"))["code"] == RESOURCE_NOT_FOUND
        assert len(gateway.requests) == 1
        assert [manager.close_count for manager in created] == ([] if failure in {"sdk_missing", "constructor"} else [1])

        mcp_connect = False
        resumed = harness.request("session/resume", request)
        assert resumed["configOptions"]
        assert harness.request("session/prompt", _acp_prompt(sid, "恢复并继续"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].messages[:-1] == before.messages
        assert any(s.name == "sample_read" for s in gateway.requests[-1].tool_schemas)
        isolated = harness.request("session/new", base)["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(isolated, "其他会话"))["stopReason"] == "end_turn"
        assert not any(s.name == "sample_read" for s in gateway.requests[-1].tool_schemas)
        harness.request("session/close", {"sessionId": sid})
        assert created[-1].close_count == 1
    finally:
        harness.close()
        engine.close()


def test_acp_transport_drops_oversized_line_and_recovers_next_frame() -> None:
    from vnag.acp.protocol import PARSE_ERROR

    valid = {"jsonrpc": "2.0", "id": 8, "method": "initialize"}
    data = b"\n" + b"x" * 140_000 + b"\n  \r\n[]\n" + json.dumps(valid).encode() + b"\n"
    transport = StdioJsonRpcTransport(io.BytesIO(data), io.BytesIO(), max_frame_bytes=80)
    for expected in ("超过上限", "顶层必须为 JSON 对象"):
        with pytest.raises(AcpRpcError, match=expected) as exc_info:
            transport.read_message()
        assert exc_info.value.code == PARSE_ERROR
    assert transport.read_message() == valid
    assert transport.read_message() is None


class _ObservedAcpStream(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.written = threading.Event()

    def flush(self) -> None:
        self.written.set()


def test_acp_transport_timeout_and_late_reply_do_not_reuse_request_slot() -> None:
    from concurrent.futures import ThreadPoolExecutor

    output = _ObservedAcpStream()
    transport = StdioJsonRpcTransport(io.BytesIO(), output)
    with pytest.raises(AcpRpcError, match="等待客户端响应.*超时") as exc_info:
        transport.send_request("session/request_permission", {}, timeout=0.01)
    assert exc_info.value.code == INTERNAL_ERROR
    request = json.loads(output.getvalue())
    assert transport.resolve_response(request["id"], result={"approved": True}) is False
    output.written.clear()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(transport.send_request, "session/request_permission", {}, timeout=5.0)
        try:
            assert output.written.wait(3.0)
            second = json.loads(output.getvalue().splitlines()[-1])
            assert request["id"] != second["id"]
            assert transport.resolve_response(request["id"], result={"approved": True}) is False
            assert transport.resolve_response(second["id"], error={"code": -32000, "message": "客户端拒绝"})
            with pytest.raises(AcpRpcError, match="客户端拒绝") as rejection:
                future.result(timeout=3.0)
            assert rejection.value.code == -32000
        finally:
            transport.close()


def test_acp_transport_half_close_releases_pending_request_and_allows_final_response() -> None:
    from concurrent.futures import ThreadPoolExecutor

    output = _ObservedAcpStream()
    transport = StdioJsonRpcTransport(io.BytesIO(), output)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(transport.send_request, "elicitation/create", {}, timeout=5.0)
        try:
            assert output.written.wait(3.0)
            request = json.loads(output.getvalue())
            transport.cancel_all_pending("客户端输入已断开")
            with pytest.raises(AcpRpcError, match="客户端输入已断开"):
                future.result(timeout=3.0)
            assert transport.resolve_response(request["id"], result={"action": "accept"}) is False
            with pytest.raises(AcpRpcError, match="ACP 连接已关闭"):
                transport.send_request("elicitation/create", {})
            assert transport.send_response(12, {"stopReason": "cancelled"})
        finally:
            transport.close()
    assert transport.closed and not transport.send_response(13, {})
    assert json.loads(output.getvalue().splitlines()[-1]) == {
        "jsonrpc": "2.0", "id": 12, "result": {"stopReason": "cancelled"},
    }


@pytest.mark.parametrize(
    ("block", "diagnostic"),
    [
        ({"type": "text", "text": 1}, "缺少字符串 text"),
        ({"type": "resource_link", "name": "参考"}, "缺少 uri"),
        ({"type": "resource"}, "缺少 resource 对象"),
        ({"type": "resource", "resource": {"text": False}}, "仅支持文本类型"),
        ({"type": "audio"}, "不支持 audio"),
        ({"type": "video"}, "不支持的 prompt 内容块类型"),
        ({"type": "text", "text": "  "}, "内容不能为空"),
    ],
)
def test_acp_invalid_prompt_does_not_save_or_send_model_request(
    tmp_path: Path, block: dict[str, Any], diagnostic: str,
) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    with closing(engine), closing(_AcpTestHarness(engine)) as harness:
        sid = _new_config_session(harness, tmp_path)
        error = harness.request_expect_error("session/prompt", {"sessionId": sid, "prompt": [block]})
        assert error["code"] == INVALID_PARAMS and diagnostic in error["message"]
        assert not (engine.home_dir / "sessions.db").exists()
        assert gateway.requests == []
        assert harness.request("session/list")["sessions"] == []

        prompt = [
            {"type": "resource_link", "name": "资料", "uri": "urn:fixture:uri"},
            {"type": "resource", "resource": {"text": "正文", "uri": "urn:fixture:context"}},
            {"type": "resource", "resource": {"text": "补充文本"}},
            {"type": "text", "text": "请总结"},
        ]
        result = harness.request("session/prompt", {"sessionId": sid, "prompt": prompt})
        assert result["stopReason"] == "end_turn"
        request, = gateway.requests
        expected = (
            "\n[resource_link name='资料' uri='urn:fixture:uri']\n"
            "\n[resource uri='urn:fixture:context']\n正文\n"
            "\n[resource]\n补充文本\n请总结"
        )
        assert request.messages[-1].content == expected
        assert engine.export_session(sid).messages[1].content == expected


@pytest.mark.parametrize(
    ("response", "error", "text"),
    [
        ({"action": "accept", "content": {"answer": "  确认文本  "}}, False, "确认文本"),
        ({"action": "accept", "content": ["确认文本"]}, True, "未返回有效答案"),
        ({"action": "accept", "content": {"answer": "  "}}, True, "未提供有效答复"),
        ({"__error__": {"code": -32000, "message": "表单连接中断"}}, True, "表单连接中断"),
    ],
)
def test_acp_free_text_elicitation_preserves_answer_or_error(
    tmp_path: Path, response: dict[str, Any], error: bool, text: str,
) -> None:
    call = ToolCall(id="free-text", name="ask_user", arguments={"question": "请输入确认文字"})
    engine, gateway, _ = _build_engine(tmp_path, scripts_a=[[
        Delta(id="ask", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS),
    ]])
    with closing(engine), closing(_AcpTestHarness(engine, default_profile="开发助手")) as harness:
        harness.on_elicitation = lambda _params: response
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {"elicitation": {"form": {}}}})
        sid = harness.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid, "告知用户"))["stopReason"] == "end_turn"
        elicitation, = harness.elicitation_requests
        assert elicitation["sessionId"] == sid
        assert elicitation["requestedSchema"] == {
            "type": "object", "properties": {"answer": {"type": "string", "title": "请输入确认文字"}},
            "required": ["answer"],
        }
        assert len(gateway.requests) == 2
        tool_result, = gateway.requests[-1].messages[-1].tool_results
        assert (tool_result.id, tool_result.name, tool_result.is_error) == (call.id, call.name, error)
        if error:
            assert text in tool_result.content and "假定" in tool_result.content
        else:
            assert tool_result.content == text
        history = engine.export_session(sid).messages
        assert [result for message in history for result in message.tool_results] == [tool_result]


@pytest.mark.parametrize(
    ("case", "stop_reason"),
    [("length", "max_tokens"), ("iteration", "max_turn_requests"), ("error_event", ""), ("error_finish", "")],
)
def test_acp_prompt_terminal_states_keep_partial_history(
    tmp_path: Path, case: str, stop_reason: str,
) -> None:
    usage = Usage(input_tokens=6, output_tokens=5, cache_read_tokens=3, cache_write_tokens=1)
    first = Delta(id="reply", content="部分正文", usage=usage)
    match case:
        case "iteration":
            (tmp_path / "example.txt").write_text("合成数据", encoding="utf-8")
            terminal = _call_delta("once", "read", file_path="example.txt")
        case "length":
            terminal = Delta(id="reply", finish_reason=FinishReason.LENGTH)
        case "error_event":
            terminal = Delta(id="reply", event=DeltaEvent.ERROR, payload={"message": "同步失败"})
        case _:
            terminal = Delta(id="reply", finish_reason=FinishReason.ERROR)
    engine, gateway, _ = _build_engine(tmp_path, scripts_a=[[first, terminal]])
    profile = Profile(name="一轮验证", prompt="系统提示", tools=["read"], max_iterations=1)
    assert engine.add_profile(profile)
    with closing(engine), closing(_AcpTestHarness(engine, default_profile=profile.name, permission_mode="full_auto")) as harness:
        sid = _new_config_session(harness, tmp_path)
        payload = _acp_prompt(sid, "验收终态")
        if stop_reason:
            result = harness.request("session/prompt", payload)
            assert result == {
                "stopReason": stop_reason,
                "usage": {"inputTokens": 6, "outputTokens": 5, "cachedReadTokens": 3, "cachedWriteTokens": 1,
                          "totalTokens": 15},
            }
        else:
            error = harness.request_expect_error("session/prompt", payload)
            assert error["code"] == INTERNAL_ERROR
            assert ("同步失败" if case == "error_event" else "异常结束") in error["message"]
        assert len(gateway.requests) == 1
        snapshot = engine.export_session(sid)
        assert [message.content for message in snapshot.messages[1:3]] == ["验收终态", "部分正文"]
        if case == "iteration":
            tool_result, = snapshot.messages[-1].tool_results
            assert not tool_result.is_error and "合成数据" in tool_result.content
        assert harness.request("session/prompt", _acp_prompt(sid, "再试一次"))["stopReason"] == "end_turn"
        assert len(gateway.requests) == 2


def test_acp_legacy_replay_closes_only_matched_cards_and_limits_output(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    with closing(engine), closing(_AcpTestHarness(engine)) as harness:
        profile = engine.get_profile(DEFAULT_PROFILE_NAME)
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        agent.set_model("deepseek-v4-pro")
        result_body = "Authorization: Bearer synthetic-legacy-output\n" + "甲" * 16_200
        agent.messages.extend([
            Message(
                role=Role.USER, content="原始请求",
                attachments=[Attachment(kind=AttachmentKind.FILE, name="合成附件.txt")],
            ),
            Message(role=Role.ASSISTANT, tool_calls=[
                ToolCall(id="write-a", name="apply_patch", arguments={
                    "input": "*** Update File: a.txt\n*** Move to: b.txt\n*** Update File: a.txt\n",
                }),
                ToolCall(id="check-b", name="run_shell", arguments={"command": "python -m pytest -q"}),
                ToolCall(id="check-c", name=SHELL_TOOL, arguments={
                    "command": "build-sample", "workdir": "build", "description": "Check sample build",
                }),
            ]),
            Message(role=Role.USER, tool_results=[
                ToolResult(id="old-id", name="run_shell", content="[exit code: 0]"),
                ToolResult(id="write-a", name="apply_patch", content=result_body),
                ToolResult(id="check-c", name=SHELL_TOOL, content=result_body + "\n[exit code: 3]"),
                ToolResult(id="orphan", name="grep", content="orphan result"),
            ]),
            Message(role=Role.ASSISTANT, content="旧回复"),
        ])
        agent.save_session()
        before = engine.export_session(agent.id)
        assert engine.release_agent(agent.id)
        harness.request("initialize", {"protocolVersion": 1})
        harness.request("session/load", {"cwd": str(tmp_path), "sessionId": agent.id})
        assert gateway.requests == []
        updates = [item["update"] for item in harness.updates if item["sessionId"] == agent.id]
        starts = [item for item in updates if item["sessionUpdate"] == "tool_call"]
        assert [item["toolCallId"] for item in starts] == ["replay-1", "replay-2", "replay-3"]
        assert starts[0]["locations"] == [{"path": str(tmp_path / name)} for name in ("a.txt", "b.txt")]
        assert starts[2]["locations"] == [{"path": str(tmp_path / "build")}]
        assert starts[2]["kind"] == "execute" and "Check sample build" in starts[2]["title"]
        endings = [item for item in updates if item["sessionUpdate"] == "tool_call_update"]
        assert [(item["toolCallId"], item["status"]) for item in endings] == [
            ("replay-2", "completed"), ("replay-1", "completed"), ("replay-3", "completed"),
        ]
        shown = endings[1]["content"][0]["content"]["text"]
        assert "synthetic-legacy-output" not in shown and "输出已截断" in shown and len(shown) <= 16_000
        shell_shown = endings[2]["content"][0]["content"]["text"]
        assert "synthetic-legacy-output" not in shell_shown and len(shell_shown) <= 16_000
        assert shell_shown.endswith("\n[exit code: 3]")
        assert any(item.get("content") == {"type": "text", "text": "[附件: 合成附件.txt]"} for item in updates)
        recovery = next(item["content"]["text"] for item in updates if item["sessionUpdate"] == "agent_thought_chunk")
        assert "已修改文件 (2)" in recovery and "python -m pytest -q" in recovery and "exit=0" in recovery
        assert "`build-sample` (exit=3)" in recovery
        restored = engine.export_session(agent.id)
        assert restored.messages[:len(before.messages)] == before.messages
        notice, = restored.messages[len(before.messages):]
        assert notice.content.startswith(CONTEXT_UPDATE_PREFIX)
        assert str(tmp_path) in notice.content
        assert all(CONTEXT_UPDATE_PREFIX not in str(item.get("content")) for item in updates)


def test_acp_permission_grant_arriving_after_cancel_does_not_apply_to_next_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    decision_ready = threading.Event()
    release_decision = threading.Event()
    decisions: list[tuple[bool, bool, bool]] = []
    original = AcpSession._commit_permission_decision

    def pause_decision(
        session: AcpSession, tool_name: str, acp_call_id: str, cancel_event: threading.Event,
        response: Any, *, token: object, sub_aborted: Callable[[], bool] | None = None,
    ) -> bool:
        decision_ready.set()
        released = release_decision.wait(5)
        cancelled = cancel_event.is_set()
        allowed = original(
            session, tool_name, acp_call_id, cancel_event, response, token=token, sub_aborted=sub_aborted,
        )
        decisions.append((released, cancelled, allowed))
        return allowed

    monkeypatch.setattr(AcpSession, "_commit_permission_decision", pause_decision)
    engine, gateway, _ = _build_engine(tmp_path, scripts_a=[
        [_call_delta("before-cancel", "write", file_path="first.txt", content="不得写入")],
        [_call_delta("next-turn", "write", file_path="second.txt", content="未经确认")],
    ])
    with closing(engine), closing(_AcpTestHarness(engine, permission_mode="ask")) as harness:
        sid = _new_config_session(harness, tmp_path)
        replies = iter(["allow_always", "reject_once"])
        harness.on_permission = lambda _params: {
            "outcome": {"outcome": "selected", "optionId": next(replies)},
        }
        try:
            request_id = harness.send_request_async("session/prompt", _acp_prompt(sid, "准备写入"))
            assert decision_ready.wait(5)
            harness.notify("$/cancel_request", {"requestId": request_id})
            # 同一读线程已处理先到的取消帧，审批线程此刻才允许提交决定。
            assert harness.request("session/list")["sessions"][0]["sessionId"] == sid
        finally:
            release_decision.set()
        assert harness.wait_response(request_id)["result"]["stopReason"] == "cancelled"
        assert not (tmp_path / "first.txt").exists()
        assert harness.request("session/prompt", _acp_prompt(sid, "重新核对权限"))["stopReason"] == "end_turn"
        assert len(harness.permission_requests) == 2
        # 审批回调抛错也会被视为拒绝，必须在主线程核对两次实际提交结果。
        assert decisions == [(True, True, False), (True, False, False)]
        assert not (tmp_path / "second.txt").exists()
        assert len(gateway.requests) == 3
        history_results = [result for message in engine.export_session(sid).messages for result in message.tool_results]
        assert [(result.id, result.is_error) for result in history_results] == [("before-cancel", True), ("next-turn", True)]
        cards = [frame["update"] for frame in harness.updates if frame["sessionId"] == sid]
        started = [update["toolCallId"] for update in cards if update["sessionUpdate"] == "tool_call"]
        failed = [update["toolCallId"] for update in cards if update.get("status") == "failed"]
        assert len(started) == 2 and failed == started


def test_acp_invalid_first_prompt_leaves_no_attachment_after_close(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    with closing(engine), closing(_AcpTestHarness(engine, enable_image=True)) as harness:
        sid = _new_config_session(harness, tmp_path)
        png = _make_png_1x1()
        error = harness.request_expect_error("session/prompt", {
            "sessionId": sid, "prompt": [
                {"type": "image", "mimeType": "image/png", "data": base64.b64encode(png).decode("ascii")},
                {"type": "text", "text": 1},
            ],
        })
        assert error["code"] == INVALID_PARAMS and "缺少字符串 text" in error["message"]
        assert not (engine.home_dir / "sessions.db").exists() and gateway.requests == []
        directory = engine.home_dir / "acp_attachments" / sid
        assert not directory.exists()
        assert harness.request("session/close", {"sessionId": sid}) == {}
        assert harness.request("session/list")["sessions"] == []
        assert not directory.exists()


def test_acp_rejected_prompt_keeps_prior_attachments_and_allows_retry(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    with closing(engine), closing(_AcpTestHarness(engine, enable_image=True)) as harness:
        sid = _new_config_session(harness, tmp_path)
        first = _make_png_1x1()
        second = _make_png_1x1(pixel=b"\x00\x00\xff")
        first_b64 = base64.b64encode(first).decode("ascii")
        second_b64 = base64.b64encode(second).decode("ascii")
        directory = engine.home_dir / "acp_attachments" / sid

        assert harness.request("session/prompt", {
            "sessionId": sid, "prompt": [
                {"type": "text", "text": "首轮"},
                {"type": "image", "mimeType": "image/png", "data": first_b64},
            ],
        })["stopReason"] == "end_turn"
        first_files = {path.name: path.read_bytes() for path in directory.glob("*.png")}
        assert list(first_files.values()) == [first]
        requests_after_first = len(gateway.requests)

        second_image_error = harness.request_expect_error("session/prompt", {
            "sessionId": sid, "prompt": [
                {"type": "image", "mimeType": "image/png", "data": second_b64},
                {"type": "image", "mimeType": "image/png", "data": "not*valid*b64"},
            ],
        })
        assert second_image_error["code"] == INVALID_PARAMS
        assert {path.name: path.read_bytes() for path in directory.glob("*.png")} == first_files
        assert len(gateway.requests) == requests_after_first

        assert harness.request("session/prompt", {
            "sessionId": sid, "prompt": [
                {"type": "text", "text": "重试"},
                {"type": "image", "mimeType": "image/png", "data": second_b64},
                {"type": "image", "mimeType": "image/png", "data": second_b64},
            ],
        })["stopReason"] == "end_turn"
        retry_files = {path.name: path.read_bytes() for path in directory.glob("*.png")}
        assert retry_files[next(iter(first_files))] == first
        assert set(retry_files.values()) == {first, second}
        attachments = gateway.requests[-1].messages[-1].attachments
        assert len(attachments) == 2
        assert attachments[0].path == attachments[1].path
        assert attachments[0].sha256 == attachments[1].sha256
        assert Path(attachments[0].path).read_bytes() == second


def test_acp_failed_image_write_removes_only_new_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    with closing(engine), closing(_AcpTestHarness(engine, enable_image=True)) as harness:
        sid = _new_config_session(harness, tmp_path)
        directory = engine.home_dir / "acp_attachments" / sid
        directory.mkdir(parents=True)
        images = [_make_png_1x1(pixel=bytes([i, 0, 0])) for i in range(3)]
        old, fresh, blocked = [directory / f"{sha256(raw).hexdigest()}.png" for raw in images]
        old.write_bytes(images[0])
        # 最后一个目标被目录占用，第二张图已经写入。只能清理本次新建的文件。
        blocked.mkdir()
        prompt = [
            {"type": "image", "mimeType": "image/png", "data": base64.b64encode(raw).decode("ascii")}
            for raw in images
        ]
        original_open = Path.open
        written: list[bytes] = []

        def observe_open(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> IO[Any]:
            if path == blocked:
                written.append(fresh.read_bytes())
            return original_open(path, mode, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", observe_open)
            error = harness.request_expect_error("session/prompt", {"sessionId": sid, "prompt": prompt})
        assert error["code"] == INTERNAL_ERROR
        assert written == [images[1]]
        assert not fresh.exists() and blocked.is_dir() and old.read_bytes() == images[0]
        assert not gateway.requests and not (engine.home_dir / "sessions.db").exists()


def _expect_raw_error(
    harness: _AcpTestHarness, payload: dict[str, Any], req_id: int | str | None,
) -> dict[str, Any]:
    harness.send_raw(payload)
    frame = harness.wait_response(req_id)
    assert frame["id"] == req_id
    assert "error" in frame, f"期望报错，实际返回: {frame}"
    error: dict[str, Any] = frame["error"]
    return error


def test_acp_dispatch_rejects_malformed_frames_and_keeps_connection(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    try:
        # 非法 JSON 由主循环回 PARSE_ERROR，随后合法握手仍可继续。
        harness.send_bytes(b"{not-json\n")
        parse_error = harness.wait_response(None)
        assert parse_error["id"] is None
        assert parse_error["error"]["code"] == PARSE_ERROR

        # 仅有 id、没有 method 的帧会被当成反向响应；无匹配在途请求时直接丢弃。
        harness.send_raw({"jsonrpc": "2.0", "id": 41, "params": {}})
        empty_method = _expect_raw_error(
            harness, {"jsonrpc": "2.0", "id": "empty", "method": "", "params": {}}, "empty",
        )
        assert empty_method["code"] == INVALID_REQUEST
        non_string_method = _expect_raw_error(
            harness, {"jsonrpc": "2.0", "id": 43, "method": 1, "params": {}}, 43,
        )
        assert non_string_method["code"] == INVALID_REQUEST
        assert 41 not in harness._responses
        bad_params = _expect_raw_error(
            harness, {"jsonrpc": "2.0", "id": 42, "method": "initialize", "params": ["x"]}, 42,
        )
        assert bad_params["code"] == INVALID_PARAMS
        bool_id = _expect_raw_error(
            harness, {"jsonrpc": "2.0", "id": True, "method": "initialize", "params": {}}, None,
        )
        assert bool_id["code"] == INVALID_REQUEST
        float_id = _expect_raw_error(
            harness, {"jsonrpc": "2.0", "id": 1.5, "method": "initialize", "params": {}}, None,
        )
        assert float_id["code"] == INVALID_REQUEST

        # id 为 null 的帧按通知处理，不得占用后续请求的响应槽。
        harness.send_raw({"jsonrpc": "2.0", "id": None, "method": "initialize", "params": {}})
        harness.send_raw({"jsonrpc": "2.0", "id": "init-1", "method": "initialize", "params": None})
        init_frame = harness.wait_response("init-1")
        assert init_frame["id"] == "init-1"
        assert init_frame["result"]["protocolVersion"] == PROTOCOL_VERSION
        assert None not in harness._responses

        unknown = harness.request_expect_error("session/not_a_method", {})
        assert unknown["code"] == METHOD_NOT_FOUND
        sid = harness.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid, "分发后继续"))["stopReason"] == "end_turn"
        assert len(gateway.requests) == 1
    finally:
        harness.close()
        engine.close()


def test_acp_notifications_cancel_only_matching_inflight_prompt(tmp_path: Path) -> None:
    perm_seen = threading.Event()
    engine, gateway, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [_call_delta("hold-write", "write", file_path="hold.txt", content="不得写入")],
            [Delta(id="next", content="下一轮", finish_reason=FinishReason.STOP)],
        ],
    )
    harness = _AcpTestHarness(engine, permission_mode="ask")
    harness.on_permission = lambda _params: perm_seen.set()
    try:
        sid_a = _new_config_session(harness, tmp_path)
        sid_b = harness.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        session = harness.server._require_session(sid_a)
        prompt_id = harness.send_request_async("session/prompt", _acp_prompt(sid_a, "阻塞轮次"))
        assert perm_seen.wait(5)

        # 未知通知、缺参取消和指向其他会话的取消都不得打断当前轮。
        harness.notify("session/unknown_notice", {"sessionId": sid_a})
        harness.notify("session/cancel", {})
        harness.send_raw({"jsonrpc": "2.0", "method": "session/cancel", "params": ["bad"]})
        harness.notify("session/cancel", {"sessionId": sid_b})
        harness.notify("$/cancel_request", {"requestId": prompt_id + 99})
        harness.notify("$/cancel_request", {})
        listed = harness.request("session/list")
        assert [item["sessionId"] for item in listed["sessions"]] == [sid_a]

        # 带 id 的 session/cancel 会落到未知方法，在途 prompt 继续执行。
        cancel_as_request = harness.request_expect_error("session/cancel", {"sessionId": sid_a})
        assert cancel_as_request["code"] == METHOD_NOT_FOUND
        assert session.matches_inflight_request(prompt_id)
        assert not session.agent.aborted

        harness.notify("$/cancel_request", {"id": prompt_id})
        cancelled = harness.wait_response(prompt_id)
        assert cancelled["id"] == prompt_id
        assert cancelled["result"]["stopReason"] == "cancelled"
        assert not (tmp_path / "hold.txt").exists()
        assert harness.request("session/prompt", _acp_prompt(sid_a, "取消后继续"))["stopReason"] == "end_turn"
        assert len(gateway.requests) == 2
    finally:
        harness.close()
        engine.close()


def test_acp_overlapping_prompt_keeps_first_turn_and_allows_retry(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def hold_stream(_request: Request) -> Generator[Delta]:
        started.set()
        if not release.wait(5):
            raise TimeoutError("等待测试释放模型请求超时")
        yield Delta(id="held", content="首轮完成", finish_reason=FinishReason.STOP)

    engine, gateway, _ = _build_engine(
        tmp_path,
        scripts_a=[hold_stream, [Delta(id="retry", content="重试完成", finish_reason=FinishReason.STOP)]],
    )
    harness = _AcpTestHarness(engine)
    try:
        sid = _new_config_session(harness, tmp_path)
        first_id = harness.send_request_async("session/prompt", _acp_prompt(sid, "首轮"))
        assert started.wait(5)
        overlap = harness.request_expect_error("session/prompt", _acp_prompt(sid, "重叠"))
        assert overlap["code"] == INVALID_PARAMS
        assert "并发" in overlap["message"]
        release.set()
        first = harness.wait_response(first_id)
        assert first["id"] == first_id
        assert first["result"]["stopReason"] == "end_turn"
        assert harness.request("session/prompt", _acp_prompt(sid, "下一轮"))["stopReason"] == "end_turn"
        assert [request.messages[-1].content for request in gateway.requests] == ["首轮", "下一轮"]
    finally:
        release.set()
        harness.close()
        engine.close()


def test_acp_permission_error_reply_is_fail_closed_and_next_prompt_works(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(
        tmp_path,
        scripts_a=[
            [_call_delta("deny-write", "write", file_path="denied.txt", content="不得写入")],
            [Delta(id="after-deny", content="已拒绝", finish_reason=FinishReason.STOP)],
            [Delta(id="next", content="下一轮", finish_reason=FinishReason.STOP)],
        ],
    )
    harness = _AcpTestHarness(engine, permission_mode="ask")
    harness.on_permission = lambda _params: {
        "__error__": {"code": -32000, "message": "客户端拒绝审批"},
    }
    try:
        sid = _new_config_session(harness, tmp_path)
        prompt_id = harness.send_request_async("session/prompt", _acp_prompt(sid, "写文件"))
        prompt = harness.wait_response(prompt_id)
        assert prompt["id"] == prompt_id
        assert prompt["result"]["stopReason"] == "end_turn"
        assert len(harness.permission_requests) == 1
        assert not (tmp_path / "denied.txt").exists()
        history = engine.export_session(sid)
        tool_result, = [result for message in history.messages for result in message.tool_results]
        assert tool_result.is_error
        assert harness.request("session/prompt", _acp_prompt(sid, "继续"))["stopReason"] == "end_turn"
        assert len(gateway.requests) == 3
    finally:
        harness.close()
        engine.close()


def test_acp_eof_cancels_blocked_prompt_and_releases_session(tmp_path: Path) -> None:
    perm_seen = threading.Event()
    engine, _, _ = _build_engine(
        tmp_path,
        scripts_a=[[_call_delta("eof-write", "write", file_path="eof.txt", content="不得写入")]],
    )
    harness = _AcpTestHarness(engine, permission_mode="ask")
    harness.on_permission = lambda _params: perm_seen.set()
    try:
        sid = _new_config_session(harness, tmp_path)
        prompt_id = harness.send_request_async("session/prompt", _acp_prompt(sid, "等待审批"))
        assert perm_seen.wait(5)
        assert sid in engine._agents
        harness.close_input()
        cancelled = harness.wait_response(prompt_id, timeout=5.0)
        assert cancelled["id"] == prompt_id
        assert cancelled["result"]["stopReason"] == "cancelled"
        harness.wait_stopped()
        assert sid not in engine._agents
        harness.server.shutdown()
        assert not (tmp_path / "eof.txt").exists()
        snapshot = engine.export_session(sid)
        assert [msg.content for msg in snapshot.messages if msg.role == Role.USER and not msg.tool_results] == ["等待审批"]
        result, = [result for msg in snapshot.messages for result in msg.tool_results]
        assert result.id == "eof-write" and result.is_error
    finally:
        harness.close()
        engine.close()

    restored, gateway, _ = _build_engine(tmp_path)
    reload = _AcpTestHarness(restored)
    try:
        reload.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        reload.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert reload.request("session/prompt", _acp_prompt(sid, "关停后恢复"))["stopReason"] == "end_turn"
        messages = gateway.requests[-1].messages
        assert [msg.content for msg in messages if msg.role == Role.USER and not msg.tool_results] == [
            "等待审批", "关停后恢复",
        ]
        recovered, = [item for msg in messages for item in msg.tool_results]
        assert recovered.id == "eof-write" and recovered.is_error
    finally:
        reload.close()
        restored.close()


def test_acp_eof_during_restore_preserves_history_and_allows_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    engine, _, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    replay_entered = threading.Event()
    replay_release = threading.Event()
    orig_replay = AcpSession.replay_history
    try:
        sid = _new_config_session(harness, tmp_path)
        harness.request("session/prompt", _acp_prompt(sid, "待恢复历史"))
        harness.request("session/close", {"sessionId": sid})
        before = engine.export_session(sid)

        def paused_replay(session: AcpSession) -> None:
            replay_entered.set()
            assert replay_release.wait(5)
            orig_replay(session)

        # 仅在 EOF 触发控制任务排空后放行回放，避免把超时或任意内部错误当成成功。
        def drain(futures: list[Future[None]], timeout: float) -> None:
            replay_release.set()
            wait(futures, timeout=timeout)

        monkeypatch.setattr(AcpSession, "replay_history", paused_replay)
        monkeypatch.setattr("vnag.acp.server.wait", drain)
        load_id = harness.send_request_async(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert replay_entered.wait(5)
        assert sid in engine._agents
        harness.close_input()
        assert replay_release.wait(3)
        load_frame = harness.wait_response(load_id, timeout=5.0)
        assert load_frame["id"] == load_id
        harness.wait_stopped(timeout=8.0)
        assert sid not in engine._agents
        assert engine.export_session(sid) == before
        assert "configOptions" in load_frame["result"]
    finally:
        replay_release.set()
        harness.close()
        engine.close()

    restored, gateway, _ = _build_engine(tmp_path)
    reload = _AcpTestHarness(restored)
    try:
        reload.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        reload.request("session/resume", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert reload.request("session/prompt", _acp_prompt(sid, "恢复后继续"))["stopReason"] == "end_turn"
        assert [msg.content for msg in gateway.requests[-1].messages if msg.role != Role.SYSTEM] == [
            "待恢复历史", "done", "恢复后继续",
        ]
    finally:
        reload.close()
        restored.close()


def test_acp_shutdown_closes_owned_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _build_engine(tmp_path)
    original_close = engine.close
    close = Mock(wraps=original_close)
    monkeypatch.setattr(engine, "close", close)
    harness = _AcpTestHarness(engine, owns_engine=True)
    try:
        _new_config_session(harness, tmp_path)
        harness.close_input()
        harness.wait_stopped()
        close.assert_called_once_with()
        harness.server.shutdown()
        close.assert_called_once_with()
    finally:
        harness.close()
        original_close()


def test_acp_restore_exclusivity_and_failed_load_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    engine, gateway, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    replay_entered = threading.Event()
    replay_release = threading.Event()
    orig_replay = AcpSession.replay_history
    try:
        sid = _new_config_session(harness, tmp_path)
        harness.request("session/prompt", _acp_prompt(sid, "已保存历史"))
        active_load = harness.request_expect_error(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert active_load["code"] == INVALID_PARAMS
        active_resume = harness.request_expect_error(
            "session/resume", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert active_resume["code"] == INVALID_PARAMS
        assert harness.request("session/prompt", _acp_prompt(sid, "活跃会话仍可对话"))["stopReason"] == "end_turn"

        harness.request("session/close", {"sessionId": sid})
        before = engine.export_session(sid)
        missing = harness.request_expect_error(
            "session/load", {"sessionId": "missing-session", "cwd": str(tmp_path), "mcpServers": []},
        )
        assert missing["code"] == RESOURCE_NOT_FOUND
        assert harness.request("session/close", {"sessionId": "missing-session"}) == {}
        assert harness.request("session/delete", {"sessionId": "missing-session"}) == {}

        def paused_replay(session: AcpSession) -> None:
            replay_entered.set()
            assert replay_release.wait(5)
            orig_replay(session)

        monkeypatch.setattr(AcpSession, "replay_history", paused_replay)
        load_id = harness.send_request_async(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert replay_entered.wait(5)
        busy_load = harness.request_expect_error(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        busy_resume = harness.request_expect_error(
            "session/resume", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        busy_close = harness.request_expect_error("session/close", {"sessionId": sid})
        assert busy_load["code"] == busy_resume["code"] == busy_close["code"] == INVALID_PARAMS
        replay_release.set()
        loaded = harness.wait_response(load_id)
        assert loaded["id"] == load_id and "configOptions" in loaded["result"]
        harness.request("session/close", {"sessionId": sid})

        def boom_replay(_session: AcpSession) -> None:
            raise RuntimeError("replay failed")

        monkeypatch.setattr(AcpSession, "replay_history", boom_replay)
        failed = harness.request_expect_error(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert failed["code"] == INTERNAL_ERROR
        assert harness.request_expect_error("session/prompt", _acp_prompt(sid, "失败后抢跑"))["code"] == RESOURCE_NOT_FOUND
        assert engine.export_session(sid).messages == before.messages

        monkeypatch.setattr(AcpSession, "replay_history", orig_replay)
        harness.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert harness.request("session/prompt", _acp_prompt(sid, "失败后重载"))["stopReason"] == "end_turn"
        assert [msg.content for msg in gateway.requests[-1].messages if msg.role != Role.SYSTEM] == [
            "已保存历史", "done", "活跃会话仍可对话", "done", "失败后重载",
        ]
    finally:
        replay_release.set()
        harness.close()
        engine.close()


def test_acp_restore_releases_busy_when_session_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    meta_seen = threading.Event()
    resume_restore = threading.Event()
    original_meta = engine.get_session_meta
    try:
        sid = _new_config_session(harness, tmp_path)
        harness.request("session/prompt", _acp_prompt(sid, "即将消失"))
        harness.request("session/close", {"sessionId": sid})

        def paused_meta(session_id: str) -> SessionMeta | None:
            meta = original_meta(session_id)
            if session_id == sid:
                meta_seen.set()
                assert resume_restore.wait(5)
            return meta

        monkeypatch.setattr(engine, "get_session_meta", paused_meta)
        load_id = harness.send_request_async(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert meta_seen.wait(5)
        assert engine.delete_agent(sid)
        resume_restore.set()
        missing = harness.wait_response(load_id)
        assert missing["id"] == load_id
        assert missing["error"]["code"] == RESOURCE_NOT_FOUND
        assert "无法加载会话" in missing["error"]["message"]
        gone = harness.request_expect_error(
            "session/resume", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert gone["code"] == RESOURCE_NOT_FOUND
        fresh = harness.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(fresh, "新会话"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].messages[-1].content == "新会话"
    finally:
        resume_restore.set()
        harness.close()
        engine.close()


def test_acp_restore_hides_session_after_custom_profile_deleted(tmp_path: Path) -> None:
    engine, gateway, _ = _build_engine(tmp_path)
    profile = Profile(name="临时恢复配置", prompt="只用于恢复可见性", tools=["read"])
    assert engine.add_profile(profile)
    harness = _AcpTestHarness(engine, default_profile=profile.name)
    try:
        sid = _new_config_session(harness, tmp_path)
        harness.request("session/prompt", _acp_prompt(sid, "自定义配置会话"))
        harness.request("session/close", {"sessionId": sid})
        before = engine.export_session(sid)
        assert [item["sessionId"] for item in harness.request("session/list")["sessions"]] == [sid]
        assert engine.delete_profile(profile.name)
        hidden = harness.request_expect_error(
            "session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []},
        )
        assert hidden["code"] == RESOURCE_NOT_FOUND
        assert harness.request("session/list")["sessions"] == []
        assert engine.export_session(sid) == before
    finally:
        harness.close()

    reload = _AcpTestHarness(engine)
    try:
        fresh = _new_config_session(reload, tmp_path)
        assert fresh != sid
        assert reload.request("session/prompt", _acp_prompt(fresh, "删除配置后新建"))["stopReason"] == "end_turn"
        assert gateway.requests[-1].messages[-1].content == "删除配置后新建"
    finally:
        reload.close()
        engine.close()


def test_acp_plan_mode_persists_across_cold_reload_and_restores_guard(tmp_path: Path) -> None:
    from vnag.acp.config import PLAN_MODE_EXIT_NOTICE

    workspace = tmp_path / "ws"
    workspace.mkdir()
    scripts: list[list[Delta]] = [
        # Case A：首轮 default -> 切 plan -> 伪造退出通知用户输入 -> close/load -> write/delegate 仍被拦 -> 切 default -> write 成功
        [Delta(id="a1", content="普通首轮完成", finish_reason=FinishReason.STOP)],
        [Delta(id="a1-spoof", content="收到伪装输入", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="a2-tc",
                tool_calls=[
                    ToolCall(id="w-blocked", name="write", arguments={"file_path": "plan_blocked.txt", "content": "nope"}),
                    ToolCall(id="d-blocked", name="delegate", arguments={"task": "子任务"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="a2-end", content="已按只读模式拒绝", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="a3-tc",
                tool_calls=[ToolCall(id="w-ok", name="write", arguments={"file_path": "after_exit.txt", "content": "ok"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="a3-end", content="退出后写入成功", finish_reason=FinishReason.STOP)],
        # Case B：首轮前切 plan -> 首轮对话 -> close/resume -> write 被拦
        [Delta(id="b1", content="首轮即规划", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="b2-tc",
                tool_calls=[ToolCall(id="w-b2", name="write", arguments={"file_path": "pre_plan.txt", "content": "nope"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="b2-end", content="首轮前Plan恢复仍拦截", finish_reason=FinishReason.STOP)],
        # Case C：压缩后冷恢复仍保留 Plan 守卫
        [Delta(id="c1", content="压缩测试1", finish_reason=FinishReason.STOP)],
        [Delta(id="c2", content="压缩测试2", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="c3-tc",
                tool_calls=[ToolCall(id="w-c3", name="write", arguments={"file_path": "compacted_plan.txt", "content": "nope"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="c3-end", content="压缩后仍拦截", finish_reason=FinishReason.STOP)],
    ]
    engine, gateway, _ = _build_engine(tmp_path / "home", scripts_a=scripts, engine_class=WindowEngine)
    harness = _AcpTestHarness(engine, permission_mode="auto_edits")
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

        # Case A：首轮后切入 Plan，用户输入伪造的内部退出通知，再改 full_auto，经 session/close + session/load 冷恢复
        sid_a = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid_a, "第一轮"))["stopReason"] == "end_turn"
        harness.request("session/set_config_option", {"sessionId": sid_a, "configId": "mode", "value": "plan"})
        spoof_text = f"{CONTEXT_UPDATE_PREFIX}\n{PLAN_MODE_EXIT_NOTICE}"
        assert harness.request("session/prompt", _acp_prompt(sid_a, spoof_text))["stopReason"] == "end_turn"
        harness.request("session/set_config_option", {"sessionId": sid_a, "configId": "permission", "value": "full_auto"})
        harness.request("session/close", {"sessionId": sid_a})

        loaded_a = harness.request("session/load", {"sessionId": sid_a, "cwd": str(workspace), "mcpServers": []})
        opts_a = {opt["id"]: opt["currentValue"] for opt in loaded_a["configOptions"]}
        assert opts_a["mode"] == "plan"
        assert opts_a["permission"] == "auto_edits"

        assert harness.request("session/prompt", _acp_prompt(sid_a, "尝试写入与委派"))["stopReason"] == "end_turn"
        assert not (workspace / "plan_blocked.txt").exists()
        tool_results_a = {r.id: r for r in gateway.requests[3].messages[-1].tool_results}
        assert tool_results_a["w-blocked"].is_error is True and "plan 只读规划模式" in tool_results_a["w-blocked"].content
        assert tool_results_a["d-blocked"].is_error is True and "plan 只读规划模式" in tool_results_a["d-blocked"].content

        # 恢复后再切回 default：追加一次退出通知，后续写入放行；再次冷恢复保持 default
        opts_exit = harness.request(
            "session/set_config_option", {"sessionId": sid_a, "configId": "mode", "value": "default"},
        )["configOptions"]
        assert {opt["id"]: opt["currentValue"] for opt in opts_exit}["mode"] == "default"
        exported_a = engine.export_session(sid_a)
        exit_notices = [
            m for m in exported_a.messages
            if m.content == f"{CONTEXT_UPDATE_PREFIX}\n{PLAN_MODE_EXIT_NOTICE}"
        ]
        assert len(exit_notices) == 1

        harness.request("session/close", {"sessionId": sid_a})
        reloaded_default = harness.request("session/load", {"sessionId": sid_a, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in reloaded_default["configOptions"]}["mode"] == "default"
        assert harness.request("session/prompt", _acp_prompt(sid_a, "允许写入"))["stopReason"] == "end_turn"
        assert (workspace / "after_exit.txt").read_text(encoding="utf-8") == "ok"

        # Case B：首轮前切 Plan（写入 system prompt），经 session/close + session/resume 恢复
        sid_b = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/set_config_option", {"sessionId": sid_b, "configId": "mode", "value": "plan"})
        assert harness.request("session/prompt", _acp_prompt(sid_b, "开始规划"))["stopReason"] == "end_turn"
        harness.request("session/close", {"sessionId": sid_b})

        resumed_b = harness.request("session/resume", {"sessionId": sid_b, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_b["configOptions"]}["mode"] == "plan"
        assert harness.request("session/prompt", _acp_prompt(sid_b, "尝试写入"))["stopReason"] == "end_turn"
        assert not (workspace / "pre_plan.txt").exists()

        # Case C：WindowEngine 压缩历史后冷恢复仍保持 Plan 模式与守卫
        sid_c = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid_c, "旧轮1"))["stopReason"] == "end_turn"
        harness.request("session/set_config_option", {"sessionId": sid_c, "configId": "mode", "value": "plan"})
        assert harness.request("session/prompt", _acp_prompt(sid_c, "规划轮2"))["stopReason"] == "end_turn"
        agent_c = engine.get_agent(sid_c)
        assert isinstance(agent_c, WindowAgent)
        agent_c._commit_compaction("规划阶段摘要", len(agent_c.messages) - 2)
        harness.request("session/close", {"sessionId": sid_c})

        resumed_c = harness.request("session/resume", {"sessionId": sid_c, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_c["configOptions"]}["mode"] == "plan"
        assert harness.request("session/prompt", _acp_prompt(sid_c, "压缩后写入"))["stopReason"] == "end_turn"
        assert not (workspace / "compacted_plan.txt").exists()
    finally:
        harness.close()
        engine.close()


def test_acp_pushes_config_option_update_once_when_profile_locks_after_first_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.acp.session import AcpSession

    workspace = tmp_path / "ws"
    workspace.mkdir()
    manager = TaskManager()
    engine, _, _ = _build_engine(
        tmp_path / "home",
        scripts_a=[
            [Delta(id="t1", content="第一轮回复", finish_reason=FinishReason.STOP)],
            [Delta(id="t2", content="第二轮回复", finish_reason=FinishReason.STOP)],
        ],
    )
    engine.task_manager = manager
    assert engine.add_profile(Profile(name="评审助手", prompt="评审系统提示", tools=["read"]))
    harness = _AcpTestHarness(engine)
    notify_entered = threading.Event()
    notify_release = threading.Event()
    orig_emit = AcpSession._emit_update

    def _paused_config_emit(self: AcpSession, update: dict[str, Any], *, cancel_on_failure: bool = True) -> bool:
        if update.get("sessionUpdate") == "config_option_update":
            notify_entered.set()
            assert notify_release.wait(5.0)
        return orig_emit(self, update, cancel_on_failure=cancel_on_failure)

    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        created = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})
        sid = created["sessionId"]
        initial_profiles = next(opt for opt in created["configOptions"] if opt["id"] == "profile")
        assert len(initial_profiles["options"]) >= 2

        # 本地 /tasks 命令不触发用户轮次，不推 config_option_update，且 Profile 仍可切换
        harness.updates.clear()
        assert harness.request("session/prompt", _acp_prompt(sid, "/tasks"))["stopReason"] == "end_turn"
        assert not [u for u in harness.updates if u["update"]["sessionUpdate"] == "config_option_update"]
        switched = harness.request(
            "session/set_config_option", {"sessionId": sid, "configId": "profile", "value": "评审助手"},
        )
        assert {opt["id"]: opt["currentValue"] for opt in switched["configOptions"]}["profile"] == "评审助手"

        # 首轮推送 config_option_update 期间保持轮次互斥与 _turn_done 未置位，防新轮抢占交接
        harness.updates.clear()
        monkeypatch.setattr(AcpSession, "_emit_update", _paused_config_emit)
        turn1_req = harness.send_request_async("session/prompt", _acp_prompt(sid, "首轮正式提问"))
        assert notify_entered.wait(5.0)
        session_obj = harness.server._sessions[sid]
        assert session_obj._turn_done.is_set() is False
        overlap_err = harness.request_expect_error("session/prompt", _acp_prompt(sid, "抢占轮"))
        assert overlap_err["code"] == INVALID_PARAMS
        notify_release.set()
        turn1_resp = harness.wait_response(turn1_req, timeout=5.0)
        assert turn1_resp["result"]["stopReason"] == "end_turn"
        assert session_obj._turn_done.is_set() is True

        config_updates = [u["update"] for u in harness.updates if u["update"]["sessionUpdate"] == "config_option_update"]
        assert len(config_updates) == 1
        locked_profile = next(opt for opt in config_updates[0]["configOptions"] if opt["id"] == "profile")
        assert locked_profile["currentValue"] == "评审助手"
        assert [item["value"] for item in locked_profile["options"]] == ["评审助手"]

        # 后续尝试切换 Profile 仍返回 INVALID_PARAMS，第二轮不再重复推送 config_option_update
        monkeypatch.setattr(AcpSession, "_emit_update", orig_emit)
        err = harness.request_expect_error(
            "session/set_config_option", {"sessionId": sid, "configId": "profile", "value": DEFAULT_PROFILE_NAME},
        )
        assert err["code"] == INVALID_PARAMS
        harness.updates.clear()
        assert harness.request("session/prompt", _acp_prompt(sid, "第二轮提问"))["stopReason"] == "end_turn"
        assert not [u for u in harness.updates if u["update"]["sessionUpdate"] == "config_option_update"]
    finally:
        notify_release.set()
        harness.close()
        engine.close()


def test_acp_custom_profile_quoting_plan_suffix_restores_mode_accurately(tmp_path: Path) -> None:
    from vnag.acp.config import PLAN_MODE_SUFFIX

    workspace = tmp_path / "ws"
    workspace.mkdir()
    home_dir = tmp_path / "home"
    skill_dir = home_dir / "skills" / "plan-doc-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: plan-doc-skill\ndescription: skill for plan suffix test\n---\nBODY\n",
        encoding="utf-8",
    )

    quoted_prompt: str = f"你是规范评审助手，文档示例引用：{PLAN_MODE_SUFFIX}\n\n请按常规权限处理任务。"
    custom_profile = Profile(
        name="引用Plan文档助手",
        prompt=quoted_prompt,
        tools=["read", "write"],
        use_skills=True,
    )

    empty_profile = Profile(
        name="空提示自定义助手",
        prompt="",
        tools=["read", "write"],
        use_skills=True,
    )

    scripts: list[list[Delta]] = [
        # Case 1 (default): 首轮写入 -> load 后再写入 -> resume 后再写入
        [
            Delta(
                id="d1-tc",
                tool_calls=[ToolCall(id="dw1", name="write", arguments={"file_path": "d1.txt", "content": "one"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="d1-end", content="默认首轮写入成功", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="d2-tc",
                tool_calls=[ToolCall(id="dw2", name="write", arguments={"file_path": "d2.txt", "content": "two"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="d2-end", content="冷load后写入成功", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="d3-tc",
                tool_calls=[ToolCall(id="dw3", name="write", arguments={"file_path": "d3.txt", "content": "three"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="d3-end", content="冷resume后写入成功", finish_reason=FinishReason.STOP)],
        # Case 2 (pre-Turn-1 plan): 首轮规划 -> resume 拦截 write -> 修改磁盘 Profile 缩短前缀后仍 Fail-Closed 拦截
        [Delta(id="p1-end", content="自定义Plan首轮", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="p2-tc",
                tool_calls=[ToolCall(id="pw1", name="write", arguments={"file_path": "blocked1.txt", "content": "no"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="p2-end", content="Plan恢复拦截成功", finish_reason=FinishReason.STOP)],
        [
            Delta(
                id="p3-tc",
                tool_calls=[ToolCall(id="pw2", name="write", arguments={"file_path": "blocked2.txt", "content": "no"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="p3-end", content="修改Profile后仍Fail-Closed", finish_reason=FinishReason.STOP)],
        # Case 4 (empty prompt static profile): default 与 pre-Turn-1 plan 分别准确恢复
        [Delta(id="e1-end", content="空提示默认首轮", finish_reason=FinishReason.STOP)],
        [Delta(id="e2-end", content="空提示Plan首轮", finish_reason=FinishReason.STOP)],
    ]
    engine, gateway, _ = _build_engine(home_dir, scripts_a=scripts, engine_class=WindowEngine)
    assert engine.add_profile(custom_profile)
    assert engine.add_profile(empty_profile)
    harness = _AcpTestHarness(engine, default_profile=custom_profile.name, permission_mode="auto_edits")
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

        # Case 1: 保持 mode=default（且 use_skills=True 尾部拼接技能目录），load/resume 均须保持 default 并放行写入
        sid_def = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        assert harness.request("session/prompt", _acp_prompt(sid_def, "写 d1"))["stopReason"] == "end_turn"
        assert (workspace / "d1.txt").read_text(encoding="utf-8") == "one"
        harness.request("session/close", {"sessionId": sid_def})

        loaded_def = harness.request("session/load", {"sessionId": sid_def, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in loaded_def["configOptions"]}["mode"] == "default"
        assert harness.request("session/prompt", _acp_prompt(sid_def, "写 d2"))["stopReason"] == "end_turn"
        assert (workspace / "d2.txt").read_text(encoding="utf-8") == "two"
        harness.request("session/close", {"sessionId": sid_def})

        resumed_def = harness.request("session/resume", {"sessionId": sid_def, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_def["configOptions"]}["mode"] == "default"
        assert harness.request("session/prompt", _acp_prompt(sid_def, "写 d3"))["stopReason"] == "end_turn"
        assert (workspace / "d3.txt").read_text(encoding="utf-8") == "three"
        harness.request("session/close", {"sessionId": sid_def})

        # Case 2: 首轮前显式切入 plan，冷恢复须识别为 plan 并执行硬守卫
        sid_plan = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/set_config_option", {"sessionId": sid_plan, "configId": "mode", "value": "plan"})
        assert harness.request("session/prompt", _acp_prompt(sid_plan, "先规划"))["stopReason"] == "end_turn"
        harness.request("session/close", {"sessionId": sid_plan})

        resumed_plan = harness.request("session/resume", {"sessionId": sid_plan, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_plan["configOptions"]}["mode"] == "plan"
        assert harness.request("session/prompt", _acp_prompt(sid_plan, "尝试写入1"))["stopReason"] == "end_turn"
        assert not (workspace / "blocked1.txt").exists()
        tool_res_1 = {r.id: r for r in gateway.requests[-1].messages[-1].tool_results}
        assert tool_res_1["pw1"].is_error is True and "plan 只读规划模式" in tool_res_1["pw1"].content
        harness.request("session/close", {"sessionId": sid_plan})

        # Case 3: 事后将磁盘 Profile 截短为此前缀（不含 PLAN_MODE_SUFFIX），冷恢复仍须 Fail-Closed 保持 plan
        shortened = custom_profile.model_copy(update={"prompt": "你是规范评审助手，文档示例引用："})
        assert engine.update_profile(shortened)
        resumed_edited = harness.request("session/resume", {"sessionId": sid_plan, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_edited["configOptions"]}["mode"] == "plan"
        assert harness.request("session/prompt", _acp_prompt(sid_plan, "尝试写入2"))["stopReason"] == "end_turn"
        assert not (workspace / "blocked2.txt").exists()
        harness.request("session/close", {"sessionId": sid_plan})

        # Case 4: 空静态 prompt + use_skills=True，default 与 pre-Turn-1 plan 均可准确恢复
        sid_empty_def = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/set_config_option", {"sessionId": sid_empty_def, "configId": "profile", "value": empty_profile.name})
        assert harness.request("session/prompt", _acp_prompt(sid_empty_def, "空提示默认"))["stopReason"] == "end_turn"
        harness.request("session/close", {"sessionId": sid_empty_def})
        resumed_empty_def = harness.request("session/resume", {"sessionId": sid_empty_def, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_empty_def["configOptions"]}["mode"] == "default"
        harness.request("session/close", {"sessionId": sid_empty_def})

        sid_empty_plan = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/set_config_option", {"sessionId": sid_empty_plan, "configId": "profile", "value": empty_profile.name})
        harness.request("session/set_config_option", {"sessionId": sid_empty_plan, "configId": "mode", "value": "plan"})
        assert harness.request("session/prompt", _acp_prompt(sid_empty_plan, "空提示规划"))["stopReason"] == "end_turn"
        harness.request("session/close", {"sessionId": sid_empty_plan})
        resumed_empty_plan = harness.request("session/resume", {"sessionId": sid_empty_plan, "cwd": str(workspace), "mcpServers": []})
        assert {opt["id"]: opt["currentValue"] for opt in resumed_empty_plan["configOptions"]}["mode"] == "plan"
    finally:
        harness.close()
        engine.close()


def test_load_replays_stopped_patch_as_failed(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine, _, _ = _build_engine(tmp_path)
    harness = _AcpTestHarness(engine)
    try:
        profile = engine.get_profile(DEFAULT_PROFILE_NAME)
        assert profile is not None
        agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(cwd=workspace, home_dir=engine.home_dir))
        call = ToolCall(id="patch", name="apply_patch", arguments={"input": "*** Begin Patch\n*** End Patch"})
        result = ToolResult(id=call.id, name=call.name, content="Patch stopped after 1 of 2 operations.")
        agent.messages.extend([
            Message(role=Role.USER, content="修改文件"),
            Message(role=Role.ASSISTANT, tool_calls=[call]),
            Message(role=Role.USER, tool_results=[result]),
        ])
        agent.save_session()
        session_id = agent.id
        assert engine.release_agent(session_id)
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        harness.request("session/load", {"sessionId": session_id, "cwd": str(workspace), "mcpServers": []})
        updates = [frame["update"] for frame in harness.updates]
        assert [u["status"] for u in updates if u["sessionUpdate"] == "tool_call_update"] == ["failed"]
    finally:
        harness.close()
        engine.close()


def test_acp_file_escalation_is_always_one_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setattr("vnag.policy._temporary_roots", lambda: ())
    calls: list[ToolCall] = []
    for index in range(4):
        args = {"file_path": str(tmp_path / f"outside-{index}"), "content": str(index)}
        if index != 1:
            args.update(sandbox_permissions="danger-full-access", justification="导出文件")
        calls.append(ToolCall(id=f"write-{index}", name="write", arguments=args))
    engine, gateway, _ = _build_engine(tmp_path, scripts_a=[
        [Delta(id="m1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
        [Delta(id="m2", content="done", finish_reason=FinishReason.STOP)],
    ])
    harness = _AcpTestHarness(engine, permission_mode="auto_edits")
    replies = iter(["allow_once", "allow_always", "reject_once"])
    harness.on_permission = lambda _p: {"outcome": {"outcome": "selected", "optionId": next(replies)}}
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        harness.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "导出"}]})
        assert len(harness.permission_requests) == 3
        for request in harness.permission_requests:
            assert [option["optionId"] for option in request["options"]] == ["allow_once", "reject_once"]
            assert "danger-full-access" in request["toolCall"]["title"]
            assert "导出文件" in request["toolCall"]["title"]
        results = gateway.requests[-1].messages[-1].tool_results
        assert [result.is_error for result in results] == [False, True, True, True]
        assert (tmp_path / "outside-0").read_bytes() == b"0"
        assert not any((tmp_path / f"outside-{index}").exists() for index in (1, 2, 3))
    finally:
        harness.close()
        engine.close()
