import asyncio
from collections.abc import Callable, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
import json
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.acp.protocol import AcpRpcError
from vnag.acp.server import AcpServer
from vnag.acp.transport import StdioJsonRpcTransport
from vnag.agent import AgentTool
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
import vnag.mcp as mcp_mod
from vnag.mcp import McpManager
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, ToolError, Usage
from vnag.profile import SHELL_TOOL
from vnag.tools.subagent_tools import SubagentContext, use_subagent_context

_DUMMY_SDK: mcp_mod.McpSdk = mcp_mod.McpSdk(None, None, None, None, None)


class _ScriptGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        scripts: Sequence[list[Delta] | Callable[[Request], Generator[Delta]]] | None = None,
    ) -> None:
        self.gateway_name: str = self.default_name
        self._scripts: list[list[Delta] | Callable[[Request], Generator[Delta]]] = list(scripts or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        if not self._scripts:
            yield Delta(id="d-end", content="done", finish_reason=FinishReason.STOP)
            return
        nxt = self._scripts.pop(0)
        if callable(nxt):
            yield from nxt(request)
        else:
            yield from nxt

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="mock", provider="scripted", name="mock", context_window=64_000, max_output_tokens=8_000)]

    def write_log(self, text: str) -> None:
        return


class _ByteQueueStream:
    def __init__(self) -> None:
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._buf: bytearray = bytearray()
        self._eof: bool = False

    def write(self, data: bytes) -> int:
        self._queue.put(bytes(data))
        return len(data)

    def flush(self) -> None:
        return

    def close_write(self) -> None:
        self._queue.put(None)

    def readline(self, limit: int = -1) -> bytes:
        while True:
            nl_idx: int = self._buf.find(b"\n")
            if nl_idx != -1:
                end: int = nl_idx + 1 if limit <= 0 else min(nl_idx + 1, limit)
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


class _ManualAcpHarness:
    """支持手动控制反向请求回复顺序与重复回复的内存 ACP 联调桩。"""

    def __init__(self, engine: AgentEngine) -> None:
        self._c2s = _ByteQueueStream()
        self._s2c = _ByteQueueStream()
        self._transport = StdioJsonRpcTransport(self._c2s, self._s2c)  # type: ignore[arg-type]
        self.server = AcpServer(engine, self._transport, default_profile="开发助手", permission_mode="ask")
        self._req_seq: int = 0
        self.permission_frames: list[tuple[int | str, dict[str, Any]]] = []
        self.on_permission: Callable[[int | str, dict[str, Any]], dict[str, Any] | None] = (
            lambda _rid, _params: None
        )
        self._responses: dict[int | str, dict[str, Any]] = {}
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
                continue
            if "method" in frame and "id" in frame:
                req_id = frame["id"]
                params = frame.get("params", {})
                if frame["method"] == "session/request_permission":
                    self.permission_frames.append((req_id, params))
                    reply = self.on_permission(req_id, params)
                    if reply is not None:
                        self.send_permission_reply(req_id, reply)
                else:
                    self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": {}})
                continue
            if "id" in frame:
                with self._resp_cond:
                    self._responses[frame["id"]] = frame
                    self._resp_cond.notify_all()

    def _send_raw(self, payload: dict[str, Any]) -> None:
        self._c2s.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

    def send_permission_reply(self, req_id: int | str, result: dict[str, Any]) -> None:
        self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": result})

    def send_request_async(self, method: str, params: dict[str, Any] | None = None) -> int:
        self._req_seq += 1
        req_id = self._req_seq
        self._send_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        return req_id

    def wait_response(self, req_id: int, *, timeout: float = 10.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self._resp_cond:
            while req_id not in self._responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"等待 JSON-RPC 响应超时: id={req_id}")
                self._resp_cond.wait(timeout=remaining)
            return self._responses.pop(req_id)

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self.send_request_async(method, params)
        frame = self.wait_response(req_id)
        assert "error" not in frame, f"RPC {method} 报错: {frame}"
        result: dict[str, Any] = frame["result"]
        return result

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send_raw({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self) -> None:
        self._c2s.close_write()
        self._server_thread.join(timeout=5.0)
        self._s2c.close_write()
        self._reader_thread.join(timeout=2.0)


def _write_mcp_config(home_dir: Path, servers: dict[str, Any]) -> Path:
    home_dir.mkdir(parents=True, exist_ok=True)
    cfg_path: Path = home_dir / "mcp_config.json"
    cfg_path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return cfg_path


def _make_tool_obj(name: str, desc: str = "desc") -> Any:
    return SimpleNamespace(
        name=name,
        description=desc,
        inputSchema={"type": "object", "properties": {"value": {"type": "string"}}},
    )


# --- P0-6：ACP 取消与审批记忆事件屏障测试 ---


@pytest.mark.parametrize("late_option", ["allow_always", "reject_always"])
def test_acp_cancel_before_commit_blocks_permission_memory_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late_option: str,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    scripts = [
        [
            Delta(
                id="t1",
                tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "first.txt", "content": "v1"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="t2",
                tool_calls=[ToolCall(id="w2", name="write", arguments={"file_path": "second.txt", "content": "v2"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="t2-done", content="已拒绝写入", finish_reason=FinishReason.STOP)],
    ]
    engine = AgentEngine(_ScriptGateway(scripts), home_dir=tmp_path / "home", mcp_configs={})
    engine.init()
    harness = _ManualAcpHarness(engine)

    # 精准在 send_request 已收到回复、即将进入 _commit_permission_decision 前暂停，再发 cancel 验证提交锁拦截
    before_commit = threading.Event()
    release_commit = threading.Event()
    round_box: dict[str, int] = {"turn": 1}

    def _on_perm(_req_id: int | str, _params: dict[str, Any]) -> dict[str, Any]:
        opt: str = late_option if round_box["turn"] == 1 else "reject_once"
        return {"outcome": {"outcome": "selected", "optionId": opt}}

    harness.on_permission = _on_perm

    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        session = harness.server._sessions[sid]

        captured_cancel: list[threading.Event] = []
        orig_commit = session._commit_permission_decision

        def _pause_before_commit(
            tool_name: str,
            acp_call_id: str,
            cancel_event: threading.Event,
            response: Any,
            *,
            token: object,
            sub_aborted: Callable[[], bool] | None = None,
        ) -> bool:
            if round_box["turn"] == 1:
                captured_cancel.append(cancel_event)
                before_commit.set()
                assert release_commit.wait(timeout=5.0)
            return orig_commit(tool_name, acp_call_id, cancel_event, response, token=token, sub_aborted=sub_aborted)

        monkeypatch.setattr(session, "_commit_permission_decision", _pause_before_commit)

        prompt1_id = harness.send_request_async(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "写入第一个文件"}]},
        )
        assert before_commit.wait(timeout=5.0)

        # 精确捕获本轮 Event：cancel 先到达并置位后，再放行 _commit_permission_decision
        harness.notify("session/cancel", {"sessionId": sid})
        assert captured_cancel[0].wait(timeout=5.0)
        release_commit.set()

        resp1 = harness.wait_response(prompt1_id)
        assert resp1["result"]["stopReason"] == "cancelled"
        assert not (workspace / "first.txt").exists()
        assert session._approved_tools == set()
        assert session._denied_tools == set()

        # 第 2 轮必须重新询问，且按新回复 reject_once 拒绝，不写入第二个文件
        round_box["turn"] = 2
        resp2 = harness.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "写入第二个文件"}]},
        )
        assert resp2["stopReason"] == "end_turn"
        assert len(harness.permission_frames) == 2
        assert not (workspace / "second.txt").exists()
        assert session._approved_tools == set()
        assert session._denied_tools == set()
    finally:
        release_commit.set()
        harness.close()
        engine.close()


def test_acp_approve_first_preserves_committed_session_memory_when_cancelled_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    scripts = [
        [
            Delta(
                id="t1",
                tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "first.txt", "content": "v1"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [
            Delta(
                id="t2",
                tool_calls=[ToolCall(id="w2", name="write", arguments={"file_path": "second.txt", "content": "v2"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
        [Delta(id="t2-done", content="复用会话授权写入完成", finish_reason=FinishReason.STOP)],
    ]
    engine = AgentEngine(_ScriptGateway(scripts), home_dir=tmp_path / "home", mcp_configs={})
    engine.init()
    harness = _ManualAcpHarness(engine)

    approved_committed = threading.Event()
    release_after_commit = threading.Event()
    captured_cancel: list[threading.Event] = []

    harness.on_permission = lambda _rid, _p: {"outcome": {"outcome": "selected", "optionId": "allow_always"}}

    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        session = harness.server._sessions[sid]

        orig_commit = session._commit_permission_decision

        def _gated_commit(
            tool_name: str,
            acp_call_id: str,
            cancel_event: threading.Event,
            response: Any,
            *,
            token: object,
            sub_aborted: Callable[[], bool] | None = None,
        ) -> bool:
            allowed: bool = orig_commit(
                tool_name, acp_call_id, cancel_event, response, token=token, sub_aborted=sub_aborted
            )
            captured_cancel.append(cancel_event)
            approved_committed.set()
            assert release_after_commit.wait(timeout=5.0)
            return allowed

        monkeypatch.setattr(session, "_commit_permission_decision", _gated_commit)

        prompt1_id = harness.send_request_async(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "写入第一个文件"}]},
        )
        assert approved_committed.wait(timeout=5.0)
        assert "write" in session._approved_tools

        harness.notify("session/cancel", {"sessionId": sid})
        assert captured_cancel[0].wait(timeout=5.0)
        release_after_commit.set()

        resp1 = harness.wait_response(prompt1_id)
        assert resp1["result"]["stopReason"] == "cancelled"
        assert not (workspace / "first.txt").exists()
        assert "write" in session._approved_tools

        resp2 = harness.request(
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "写入第二个文件"}]},
        )
        assert resp2["stopReason"] == "end_turn"
        assert len(harness.permission_frames) == 1
        assert (workspace / "second.txt").read_text(encoding="utf-8") == "v2"
    finally:
        release_after_commit.set()
        harness.close()
        engine.close()


def test_acp_duplicate_replies_close_race_stale_subagent_and_conflicting_memory(
    tmp_path: Path,
) -> None:
    # 1. 传输层精确固定等待槽：首次 resolve_response 返回 True，重复回复返回 False 且绝不覆盖首条结果
    c2s = _ByteQueueStream()
    s2c = _ByteQueueStream()
    transport = StdioJsonRpcTransport(c2s, s2c)  # type: ignore[arg-type]
    cancel_ev = threading.Event()
    got_result: list[Any] = []
    got_err: list[BaseException] = []

    def _send_wait() -> None:
        try:
            got_result.append(
                transport.send_request("session/request_permission", {"sessionId": "s1"}, cancel_event=cancel_ev)
            )
        except BaseException as exc:
            got_err.append(exc)

    t = threading.Thread(target=_send_wait)
    t.start()
    sent_frame: dict[str, Any] = json.loads(s2c.readline().decode("utf-8"))
    req_id: str = sent_frame["id"]
    assert transport.resolve_response(req_id, result={"outcome": {"outcome": "selected", "optionId": "reject_once"}}) is True
    assert transport.resolve_response(req_id, result={"outcome": {"outcome": "selected", "optionId": "allow_always"}}) is False
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert got_err == []
    assert got_result == [{"outcome": {"outcome": "selected", "optionId": "reject_once"}}]

    # 1b. elicitation/create 收到回复同时 cancel_event 已置位 -> 阶段 4 复核拒绝
    cancel_ev2 = threading.Event()
    elicit_err: list[BaseException] = []

    def _send_elicit() -> None:
        try:
            transport.send_request("elicitation/create", {"sessionId": "s1"}, cancel_event=cancel_ev2)
        except BaseException as exc:
            elicit_err.append(exc)

    t2 = threading.Thread(target=_send_elicit)
    t2.start()
    elicit_frame: dict[str, Any] = json.loads(s2c.readline().decode("utf-8"))
    cancel_ev2.set()
    transport.resolve_response(elicit_frame["id"], result={"action": "accept", "content": {"answer": "late"}})
    t2.join(timeout=5.0)
    assert not t2.is_alive()
    assert len(elicit_err) == 1 and isinstance(elicit_err[0], AcpRpcError)
    transport.close()

    # 2. 会话层：同 token 重复提交、同类并发冲突（reject_always 压倒 allow_always）、旧轮子代理防劫持与 close() 竞争
    workspace = tmp_path / "ws"
    workspace.mkdir()
    engine = AgentEngine(_ScriptGateway([]), home_dir=tmp_path / "home", mcp_configs={})
    engine.init()
    harness = _ManualAcpHarness(engine)
    try:
        harness.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = harness.request("session/new", {"cwd": str(workspace), "mcpServers": []})["sessionId"]
        session = harness.server._sessions[sid]

        turn_cancel = session.reserve_turn("manual-req")
        try:
            # 2a. 同 token 重复提交
            tok_dup = object()
            with session._turn_lock:
                session._pending_permissions[tok_dup] = turn_cancel
            assert session._commit_permission_decision(
                "write", "c1", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "allow_once"}}, token=tok_dup
            ) is True
            assert session._commit_permission_decision(
                "write", "c1", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "allow_always"}}, token=tok_dup
            ) is False
            assert session._approved_tools == set()

            # 2b. 同名并发不同 token：先提交 reject_always，后到 allow_always 绝不能覆盖且两集合互斥
            tok_a, tok_b = object(), object()
            with session._turn_lock:
                session._pending_permissions[tok_a] = turn_cancel
                session._pending_permissions[tok_b] = turn_cancel
            assert session._commit_permission_decision(
                "write", "ca", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "reject_always"}}, token=tok_a
            ) is False
            assert session._commit_permission_decision(
                "write", "cb", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "allow_always"}}, token=tok_b
            ) is False
            assert "write" in session._denied_tools and "write" not in session._approved_tools

            # 2c. 反向：先 allow_always 再 reject_always -> 永久拒绝清理已批准集，维持互斥
            tok_c, tok_d = object(), object()
            with session._turn_lock:
                session._pending_permissions[tok_c] = turn_cancel
                session._pending_permissions[tok_d] = turn_cancel
            assert session._commit_permission_decision(
                SHELL_TOOL, "cc", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "allow_always"}}, token=tok_c
            ) is True
            assert session._commit_permission_decision(
                SHELL_TOOL, "cd", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "reject_always"}}, token=tok_d
            ) is False
            assert SHELL_TOOL in session._denied_tools and SHELL_TOOL not in session._approved_tools

            # 2d. 已取消旧轮的子代理上下文在活跃新轮调用 _approve_tool -> 直接拒绝，不发弹窗不写记忆
            stale_sub_ctx = SubagentContext(
                engine=engine,
                parent_profile=Profile(name="p", prompt="s", tools=[]),
                parent_gateway_name="",
                parent_model="mock",
                aborted_check=lambda: True,
            )
            with use_subagent_context(stale_sub_ctx):
                assert session._approve_tool(ToolCall(id="sub-late", name="edit", arguments={"path": "a.py"})) is False
            assert harness.permission_frames == []
            assert "edit" not in session._approved_tools

            # 2e. close() 后迟到提交不得写入记忆
            tok_close = object()
            with session._turn_lock:
                session._pending_permissions[tok_close] = turn_cancel
            session.close()
            assert session._commit_permission_decision(
                "edit", "ce", turn_cancel, {"outcome": {"outcome": "selected", "optionId": "allow_always"}}, token=tok_close
            ) is False
            assert "edit" not in session._approved_tools
        finally:
            with session._turn_lock:
                session._turn_active = False
                session._turn_cancel = None
                session._turn_request_id = None
                session._pending_permissions.clear()
                session._turn_done.set()
    finally:
        harness.close()
        engine.close()


# --- P0-8：MCP 重连前置校验、单胜者发布、防别名误派发与受保护清理测试 ---


@pytest.mark.parametrize(
    ("server_name", "initial_tool", "conflict_tool", "match_text"),
    [
        ("web", "ping", "search", "本地工具占用"),
        ("get", "ping", "skill", "保留工具名"),
        ("agent", "ping", "helper", "本地工具占用"),
    ],
)
def test_mcp_reconnect_cross_source_conflict_preserves_old_connection_and_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_name: str,
    initial_tool: str,
    conflict_tool: str,
    match_text: str,
) -> None:
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: _DUMMY_SDK)
    _write_mcp_config(tmp_path, {server_name: {"command": "fake-srv"}, "aux": {"command": "fake-aux"}})

    state: dict[str, Any] = {"ver": "v1", "tools": [initial_tool], "lifecycle": []}

    class _TrackedSession:
        def __init__(self, label: str, tools: list[str]) -> None:
            self.label: str = label
            self.tools: list[str] = list(tools)
            self.closed: bool = False

        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj(t) for t in self.tools], nextCursor=None)

        async def call_tool(self, name: str, arguments: dict[str, Any], read_timeout_seconds: Any = None) -> Any:
            if self.closed:
                raise RuntimeError(f"session {self.label} already closed")
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"mcp:{self.label}:{name}")])

    async def _open_session(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if cfg.name == "aux":
            return _TrackedSession("aux", ["echo"])
        label: str = state["ver"]
        sess = _TrackedSession(label, state["tools"])

        @asynccontextmanager
        async def _guard() -> Any:
            try:
                yield
            finally:
                sess.closed = True
                state["lifecycle"].append(f"{label}_closed")

        await stack.enter_async_context(_guard())
        return sess

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_session)
    engine = AgentEngine(_ScriptGateway([]), home_dir=tmp_path)
    full_initial: str = f"{server_name}_{initial_tool}"
    try:
        engine.init()
        engine.register_tool(AgentTool(engine, Profile(name="辅助", prompt="s", tools=[]), "mock", name="helper"))

        assert set(engine.get_mcp_schemas().keys()) == {full_initial, "aux_echo"}
        assert engine.execute_tool(ToolCall(id="c1", name=full_initial, arguments={})).content == f"mcp:v1:{initial_tool}"

        state["ver"] = "v2_conflict"
        state["tools"] = [conflict_tool]
        with pytest.raises(ValueError, match=match_text):
            engine.reconnect_mcp_server(server_name)

        assert "v2_conflict_closed" in state["lifecycle"]
        assert "v1_closed" not in state["lifecycle"]
        assert set(engine.get_mcp_schemas().keys()) == {full_initial, "aux_echo"}
        assert engine._mcp_manager.get_server_errors() == {}
        # 关键回归：重连失败后旧工具与旧连接仍可正常执行
        res = engine.execute_tool(ToolCall(id="c2", name=full_initial, arguments={}))
        assert res.is_error is False and res.content == f"mcp:v1:{initial_tool}"

        # 修复冲突后再次重连应正常原子切换至 v3 并退休旧 v1
        state["ver"] = "v3_ok"
        state["tools"] = ["ping2"]
        refreshed = engine.reconnect_mcp_server(server_name)
        assert [s.name for s in refreshed] == [f"{server_name}_ping2"]
        assert engine.execute_tool(ToolCall(id="c3", name=f"{server_name}_ping2", arguments={})).content == "mcp:v3_ok:ping2"
        assert engine.execute_tool(ToolCall(id="c4", name=full_initial, arguments={})).is_error is True
    finally:
        engine.close()

    assert "v1_closed" in state["lifecycle"] and "v3_ok_closed" in state["lifecycle"]


def test_mcp_engine_exact_route_prevents_cross_server_alias_hijack_after_reconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: _DUMMY_SDK)
    _write_mcp_config(tmp_path, {"srv": {"command": "fake-srv"}, "aux": {"command": "fake-aux"}})

    ver_box: dict[str, str] = {"ver": "v1"}
    called: list[tuple[str, str]] = []

    class _Session:
        def __init__(self, srv_name: str, tools: list[str]) -> None:
            self.srv_name: str = srv_name
            self.tools: list[str] = tools

        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj(t) for t in self.tools], nextCursor=None)

        async def call_tool(self, name: str, arguments: dict[str, Any], read_timeout_seconds: Any = None) -> Any:
            called.append((self.srv_name, name))
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"{self.srv_name}:{name}")])

    async def _open_multi(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if cfg.name == "aux":
            return _Session("aux", ["srv_alpha"])  # 原始工具名恰好等于 srv 之前的完整暴露名 srv_alpha
        return _Session("srv", ["alpha"] if ver_box["ver"] == "v1" else ["beta"])

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_multi)
    engine = AgentEngine(_ScriptGateway([]), home_dir=tmp_path)
    try:
        engine.init()
        mgr = engine._mcp_manager

        before_submit = threading.Event()
        allow_submit = threading.Event()
        orig_submit = mgr._submit

        def _gated_submit(coro: Any, timeout: float, **kwargs: Any) -> Any:
            if not before_submit.is_set():
                before_submit.set()
                assert allow_submit.wait(timeout=5.0)
            return orig_submit(coro, timeout, **kwargs)

        monkeypatch.setattr(mgr, "_submit", _gated_submit)
        results: list[Any] = []
        t = threading.Thread(target=lambda: results.append(engine.execute_tool(ToolCall(id="c1", name="srv_alpha", arguments={}))))
        t.start()
        assert before_submit.wait(timeout=5.0)

        # 在旧调用提交前完成重连：srv 改为仅暴露 beta，新快照中 srv_alpha 成为 aux 的短别名
        monkeypatch.setattr(mgr, "_submit", orig_submit)
        ver_box["ver"] = "v2"
        engine.reconnect_mcp_server("srv")

        allow_submit.set()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert len(results) == 1 and results[0].is_error is True
        assert "未找到 MCP 工具 [srv_alpha]" in results[0].content
        assert called == []  # 绝不能误派发给 aux:srv_alpha

        # 直接调用 McpManager.execute_tool() 仍兼容原有短别名语义
        assert mgr.execute_tool("srv_alpha", {}) == "aux:srv_alpha"
    finally:
        engine.close()


def test_mcp_reconnect_timeout_close_and_shielded_candidate_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: _DUMMY_SDK)

    # 1. 重连在 validate_schemas 阻塞至超时：单胜者机制保证超时后既不切管理器也不改引擎目录
    home_to = tmp_path / "timeout"
    _write_mcp_config(home_to, {"srv": {"command": "fake-srv"}})
    ver_to: dict[str, str] = {"ver": "v1"}
    closed_to: list[str] = []

    class _SimpleSession:
        def __init__(self, label: str, tool: str) -> None:
            self.label = label
            self.tool = tool

        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj(self.tool)], nextCursor=None)

        async def call_tool(self, name: str, arguments: dict[str, Any], read_timeout_seconds: Any = None) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"{self.label}:{name}")])

    async def _open_to(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        label = ver_to["ver"]
        tool = "alpha" if label == "v1" else "beta"

        @asynccontextmanager
        async def _g() -> Any:
            try:
                yield
            finally:
                closed_to.append(label)

        await stack.enter_async_context(_g())
        return _SimpleSession(label, tool)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_to)
    eng_to = AgentEngine(_ScriptGateway([]), home_dir=home_to)
    in_val = threading.Event()
    release_val = threading.Event()
    try:
        eng_to.init()
        orig_val = eng_to._validate_mcp_schemas

        def _slow_val(schemas: Any) -> None:
            in_val.set()
            assert release_val.wait(timeout=5.0)
            orig_val(schemas)

        monkeypatch.setattr(eng_to, "_validate_mcp_schemas", _slow_val)
        ver_to["ver"] = "v2_timeout"
        with pytest.raises(ToolError, match="超时"):
            eng_to.reconnect_mcp_server("srv", timeout=0.05)

        assert in_val.is_set()
        release_val.set()
        # 放行慢校验后，旧工具仍完全有效，绝不偷换为 srv_beta
        assert set(eng_to.get_mcp_schemas().keys()) == {"srv_alpha"}
        assert eng_to.execute_tool(ToolCall(id="t1", name="srv_alpha", arguments={})).content == "v1:alpha"
        assert "v2_timeout" in closed_to
        assert "v1" not in closed_to
    finally:
        release_val.set()
        eng_to.close()

    # 2. 校验期间触发 close()：关闭后不发布新目录，且受保护清理不被 close() 取消打断
    home_cl = tmp_path / "close_race"
    _write_mcp_config(home_cl, {"srv": {"command": "fake-srv"}})
    ver_cl: dict[str, str] = {"ver": "v1"}
    cleanup_entered = threading.Event()
    cleanup_allow = threading.Event()
    cleanup_done = threading.Event()
    cleanup_cancelled: list[bool] = []

    async def _open_cl(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        label = ver_cl["ver"]
        tool = "alpha" if label == "v1" else "new_tool"

        @asynccontextmanager
        async def _g() -> Any:
            try:
                yield
            finally:
                if label == "v2_cleanup":
                    cleanup_entered.set()
                    try:
                        await asyncio.sleep(0.05)
                        assert await asyncio.to_thread(cleanup_allow.wait, 5.0)
                        cleanup_done.set()
                    except asyncio.CancelledError:
                        cleanup_cancelled.append(True)
                        raise

        await stack.enter_async_context(_g())
        return _SimpleSession(label, tool)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_cl)
    eng_cl = AgentEngine(_ScriptGateway([]), home_dir=home_cl)
    in_cl_val = threading.Event()
    release_cl_val = threading.Event()
    try:
        eng_cl.init()
        def _slow_cl_val(_schemas: Any) -> None:
            in_cl_val.set()
            assert release_cl_val.wait(timeout=5.0)

        monkeypatch.setattr(eng_cl, "_validate_mcp_schemas", _slow_cl_val)
        ver_cl["ver"] = "v2_cleanup"
        reconn_err: list[BaseException] = []
        t_rec = threading.Thread(
            target=lambda: reconn_err.append(
                _capture_exc(lambda: eng_cl.reconnect_mcp_server("srv", timeout=5.0))
            )
        )
        t_rec.start()
        assert in_cl_val.wait(timeout=5.0)

        t_close = threading.Thread(target=eng_cl.close)
        t_close.start()
        # 等 close() 将 _closed 置位后释放慢校验，触发候选清理
        deadline = time.monotonic() + 5.0
        while not eng_cl._mcp_manager._closed and time.monotonic() < deadline:
            time.sleep(0.005)
        assert eng_cl._mcp_manager._closed is True
        release_cl_val.set()

        assert cleanup_entered.wait(timeout=5.0)
        cleanup_allow.set()
        t_rec.join(timeout=5.0)
        t_close.join(timeout=5.0)
        assert not t_rec.is_alive() and not t_close.is_alive()
        assert cleanup_cancelled == []
        assert cleanup_done.is_set()
        assert "srv_new_tool" not in eng_cl.get_mcp_schemas()
        assert isinstance(reconn_err[0], ToolError)
    finally:
        release_cl_val.set()
        cleanup_allow.set()
        eng_cl.close()

    # 3. 候选清理抛出非取消异常时保留原校验异常并通过 __notes__ 附带清理诊断；校验抛 CancelledError 也必回收候选
    home_note = tmp_path / "cleanup_note"
    _write_mcp_config(home_note, {"srv": {"command": "fake-srv"}})
    stage_note: dict[str, str] = {"stage": "v1"}
    closed_note: list[str] = []

    async def _open_note(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        stage = stage_note["stage"]

        @asynccontextmanager
        async def _g() -> Any:
            try:
                yield
            finally:
                closed_note.append(stage)
                if stage == "v2_boom_cleanup":
                    raise ValueError("candidate cleanup boom")

        await stack.enter_async_context(_g())
        return _SimpleSession(stage, "alpha" if stage == "v1" else "beta")

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_note)
    with McpManager(home_dir=home_note, start_timeout=5.0) as mgr_note:
        assert mgr_note.wait_until_ready() is True
        stage_note["stage"] = "v2_boom_cleanup"
        with pytest.raises(ValueError, match="schema rejected") as exc_info:
            mgr_note.reconnect_server("srv", validate_schemas=lambda _s: (_ for _ in ()).throw(ValueError("schema rejected")))
        assert any("candidate cleanup boom" in note for note in getattr(exc_info.value, "__notes__", []))
        assert mgr_note.get_server_errors() == {}
        assert mgr_note.execute_tool("srv_alpha", {}) == "v1:alpha"

        stage_note["stage"] = "v3_cancel_val"
        with pytest.raises(ToolError, match="取消"):
            mgr_note.reconnect_server(
                "srv",
                validate_schemas=lambda _s: (_ for _ in ()).throw(asyncio.CancelledError("validator cancelled")),
            )
        assert "v3_cancel_val" in closed_note
        assert mgr_note.execute_tool("srv_alpha", {}) == "v1:alpha"


def _capture_exc(fn: Callable[[], Any]) -> BaseException:
    try:
        fn()
    except BaseException as exc:
        return exc
    raise AssertionError("预期抛出异常但未抛出")
