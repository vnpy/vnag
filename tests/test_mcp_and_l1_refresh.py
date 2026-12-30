import asyncio
from collections.abc import Generator
from contextlib import AsyncExitStack, asynccontextmanager, closing
from itertools import permutations
import json
from pathlib import Path
import threading
import traceback
from types import SimpleNamespace
from typing import Any
from unittest.mock import call, patch

import pytest

from vnag.agent import AgentTool
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
import vnag.mcp as mcp_mod
from vnag.mcp import McpManager
from vnag.object import (
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolError,
    ToolSchema,
    Usage,
)
from vnag.skill import SkillManager, parse_skill_catalog

_DUMMY_SDK: mcp_mod.McpSdk = mcp_mod.McpSdk(None, None, None, None, None)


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


def _patch_stub_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: _DUMMY_SDK)


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(self, streams: list[list[Delta]]) -> None:
        self._streams: list[list[Delta]] = list(streams)
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if not self._streams:
            raise AssertionError("No scripted stream left")
        yield from self._streams.pop(0)

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="scripted-1", provider="scripted", name="scripted-1")]


def test_engine_calls_legacy_mcp_override_once(tmp_path: Path) -> None:
    class LegacyManager(McpManager):
        def list_tools(self) -> list[ToolSchema]:
            return [ToolSchema(name="demo_run", description="模拟旧版工具")]

        def execute_tool(self, tool_name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> str:
            if arguments.get("fail"):
                raise TypeError("工具内部错误")
            return "完成"

    engine = AgentEngine(_ScriptedGateway([]), home_dir=tmp_path, mcp_configs={})
    with closing(engine), LegacyManager(configs={}) as manager:
        view = engine.with_mcp(manager)
        # 在参数绑定前记录调用，传入旧签名不支持的关键字再重试也会被发现。
        with patch.object(manager, "execute_tool", wraps=manager.execute_tool) as execute:
            result = view.execute_tool(ToolCall(id="1", name="demo_run", arguments={}))
            assert not result.is_error and result.content == "完成"

            failure = view.execute_tool(ToolCall(id="2", name="demo_run", arguments={"fail": True}))
            assert failure.is_error and "工具内部错误" in failure.content
            assert execute.call_args_list == [call("demo_run", {}), call("demo_run", {"fail": True})]


def test_parse_mcp_config_transports_formatting_and_validation() -> None:
    parsed = mcp_mod.parse_mcp_config(
        {
            "mcpServers": {
                "local": {
                    "command": "python",
                    "args": ["-m", "demo"],
                    "env": {"FOO": "bar"},
                    "cwd": ".",
                },
                "remote_http": {
                    "url": "https://example.com/mcp",
                    "headers": {"X-Test": "1"},
                    "timeout": 15,
                },
                "remote_sse_inferred": {
                    "url": "https://example.com/events/sse",
                },
                "remote_sse_explicit": {
                    "url": "https://example.com/custom",
                    "transport": "sse",
                    "sse_read_timeout": 120,
                },
            }
        }
    )

    assert parsed["local"].transport == "stdio"
    assert parsed["local"].args == ("-m", "demo")
    assert parsed["local"].env == {"FOO": "bar"}
    assert parsed["remote_http"].transport == "streamable_http"
    assert parsed["remote_http"].timeout == 15.0
    assert parsed["remote_sse_inferred"].transport == "sse"
    assert parsed["remote_sse_explicit"].transport == "sse"
    assert parsed["remote_sse_explicit"].sse_read_timeout == 120.0
    assert mcp_mod.parse_mcp_config({}) == {}
    assert mcp_mod.parse_mcp_config({"mcpServers": {}}) == {}

    # 非 dict 顶层载荷（含假值）不得静默视为空配置
    for bad_top in (None, [], False, 0, "text"):
        with pytest.raises(ValueError, match="JSON 对象"):
            mcp_mod.parse_mcp_config(bad_top)

    invalid_cases: list[dict[str, Any]] = [
        {"notMcpServers": {}},
        {"mcpServers": {"bad": {"transport": "grpc", "url": "https://example.com"}}},
        {"mcpServers": {"bad": {}}},
        {"mcpServers": {"bad": {"command": "python", "args": [123]}}},
        {"mcpServers": {"bad": {"command": "python", "env": {"K": 1}}}},
        {"mcpServers": {"bad": {"url": "ftp://example.com/mcp"}}},
        {"mcpServers": {"bad": {"url": "https://example.com/mcp", "timeout": True}}},
        {"mcpServers": {"bad": {"url": "https://example.com/mcp", "timeout": 0}}},
    ]
    for case in invalid_cases:
        with pytest.raises(ValueError):
            mcp_mod.parse_mcp_config(case)

    with pytest.raises(ValueError):
        McpManager(start_timeout=0)
    with pytest.raises(ValueError):
        McpManager(call_timeout=float("nan"))
    with pytest.raises(ValueError):
        McpManager(close_timeout=True)

    # 仅含图片占位符且携带 structuredContent 时必须保留结构化 JSON
    img_with_structured = SimpleNamespace(
        content=[SimpleNamespace(type="image", mimeType="image/png")],
        structuredContent={"price": 4200.5},
    )
    formatted_img = mcp_mod.format_mcp_tool_result(img_with_structured)
    assert "[image: image/png]" in formatted_img
    assert "4200.5" in formatted_img

    # Streamable HTTP 仅设置 headers 时仍保留 300s 读超时
    http_client = mcp_mod.build_http_client(
        mcp_mod.McpServerConfig(
            name="h",
            transport="streamable_http",
            url="https://example.com/mcp",
            headers={"Authorization": "Bearer x"},
        )
    )
    assert http_client is not None
    assert http_client.timeout.read == 300.0


def test_official_mcp_sdk_real_client_session_roundtrip_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anyio = pytest.importorskip("anyio")
    mcp_types = pytest.importorskip("mcp.types")
    server_mod = pytest.importorskip("mcp.server.lowlevel")

    _write_mcp_config(tmp_path, {"calc": {"command": "in-memory-mcp"}})

    server = server_mod.Server("offline-calc")

    @server.list_tools()
    async def _handle_list_tools() -> list[Any]:
        return [
            mcp_types.Tool(
                name="calc_add",
                description="add two numbers",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            ),
            mcp_types.Tool(
                name="fail_me",
                description="return isError",
                inputSchema={"type": "object", "properties": {}},
            ),
        ]

    @server.call_tool()
    async def _handle_call_tool(name: str, arguments: dict[str, Any]) -> Any:
        if name == "fail_me":
            return mcp_types.CallToolResult(
                content=[mcp_types.TextContent(type="text", text="bad_calc_input")],
                isError=True,
            )
        total: int = int(arguments["a"]) + int(arguments["b"])
        return [mcp_types.TextContent(type="text", text=f"sum={total}")]

    task_pairs: list[tuple[Any, Any]] = []
    close_errors: list[BaseException] = []

    @asynccontextmanager
    async def _memory_stdio_client(params: Any) -> Any:
        enter_task = asyncio.current_task()
        c2s_send, c2s_recv = anyio.create_memory_object_stream(16)
        s2c_send, s2c_recv = anyio.create_memory_object_stream(16)
        init_opts = server.create_initialization_options()

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(server.run, c2s_recv, s2c_send, init_opts)
                try:
                    yield s2c_recv, c2s_send
                finally:
                    tg.cancel_scope.cancel()
                    await c2s_send.aclose()
                    await s2c_send.aclose()
        except BaseException as exc:
            close_errors.append(exc)
            raise
        finally:
            task_pairs.append((enter_task, asyncio.current_task()))

    real_sdk = mcp_mod.import_mcp_sdk()
    patched_sdk = mcp_mod.McpSdk(
        client_session=real_sdk.client_session,
        stdio_server_parameters=real_sdk.stdio_server_parameters,
        stdio_client=_memory_stdio_client,
        sse_client=real_sdk.sse_client,
        streamable_http_client=real_sdk.streamable_http_client,
    )
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: patched_sdk)

    with McpManager(home_dir=tmp_path, start_timeout=5.0, call_timeout=5.0) as mgr:
        schemas = mgr.list_tools()
        assert {s.name for s in schemas} == {"calc_calc_add", "calc_fail_me"}
        addition = next(schema for schema in schemas if schema.name == "calc_calc_add")
        assert addition.parameters["required"] == ["a", "b"]
        assert set(addition.parameters["properties"]) == {"a", "b"}
        assert mgr.execute_tool("calc_calc_add", {"a": 19, "b": 23}) == "sum=42"
        assert mgr.execute_tool("calc_add", {"a": 2, "b": 3}) == "sum=5"
        with pytest.raises(ToolError, match="bad_calc_input"):
            mgr.execute_tool("calc_fail_me", {})
        refreshed = mgr.reconnect_server("calc")
        assert {s.name for s in refreshed} == {"calc_calc_add", "calc_fail_me"}

    assert close_errors == []
    assert len(task_pairs) == 2
    assert all(enter is exit_task for enter, exit_task in task_pairs)


def test_startup_partial_slow_cancel_and_loop_init_failure_never_deadlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(
        tmp_path,
        {
            "ok": {"command": "fake-ok"},
            "broken": {"command": "fake-broken"},
            "cancelled": {"command": "fake-cancel"},
            "duplicate": {"command": "fake-duplicate"},
        },
    )

    class _OkSession:
        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj("ping")], nextCursor=None)

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"pong:{name}")])

    class _DuplicateSession:
        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj("ping"), _make_tool_obj("ping")], nextCursor=None)

    async def _fake_open(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if config.name == "broken":
            raise RuntimeError("connect refused Authorization: Bearer super_secret_tok_999")
        if config.name == "cancelled":
            raise asyncio.CancelledError("upstream cancelled")
        if config.name == "duplicate":
            return _DuplicateSession()
        return _OkSession()

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _fake_open)

    with McpManager(home_dir=tmp_path, start_timeout=5.0) as mgr:
        assert mgr.started_event.wait(timeout=3.0) is True
        assert [s.name for s in mgr.list_tools()] == ["ok_ping"]
        errors = mgr.get_server_errors()
        assert "broken" in errors
        assert "cancelled" in errors
        assert "冲突" in errors["duplicate"]
        assert "super_secret_tok_999" not in errors["broken"]
        assert "Authorization: Bearer ***" in errors["broken"]

        assert mgr.execute_tool("ok_ping", {}) == "pong:ping"
        with pytest.raises(ToolError) as exc_info:
            mgr.execute_tool("broken_echo", {})
        assert "broken" in str(exc_info.value)
        assert "super_secret_tok_999" not in str(exc_info.value)

    # 慢服务阻塞时，健康服务已增量发布，list_tools() 不会静默固化空表
    slow_home: Path = tmp_path / "slow_sibling"
    _write_mcp_config(
        slow_home,
        {
            "healthy": {"command": "fake-healthy"},
            "hanging": {"command": "fake-hanging"},
        },
    )

    async def _open_healthy_and_hanging(
        stack: AsyncExitStack,
        config: mcp_mod.McpServerConfig,
        sdk: Any,
    ) -> Any:
        if config.name == "hanging":
            await asyncio.sleep(5.0)
        return _OkSession()

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_healthy_and_hanging)
    with McpManager(home_dir=slow_home, start_timeout=0.12, close_timeout=2.0) as mgr_slow:
        tools = mgr_slow.list_tools()
        assert [s.name for s in tools] == ["healthy_ping"]

    # 事件循环创建阶段抛异常时，started_event 仍必置位且记录 _startup_error
    def _boom_new_loop() -> asyncio.AbstractEventLoop:
        raise RuntimeError("loop init failed")

    monkeypatch.setattr(asyncio, "new_event_loop", _boom_new_loop)
    mgr_boom = McpManager(home_dir=tmp_path, start_timeout=2.0)
    assert mgr_boom.started_event.wait(timeout=2.0) is True
    assert isinstance(mgr_boom._startup_error, RuntimeError)
    assert mgr_boom.list_tools() == []
    mgr_boom.close()


def test_cross_thread_timeouts_and_close_during_inflight_reconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "__del__" not in McpManager.__dict__
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(tmp_path, {"slow": {"command": "fake-slow"}})
    release_call: threading.Event = threading.Event()
    preflight_entered: threading.Event = threading.Event()
    cleaned_up: list[str] = []
    mode: dict[str, str] = {"stage": "normal"}

    class _SlowSession:
        def __init__(self, label: str) -> None:
            self.label: str = label

        async def list_tools(self, cursor: str | None = None) -> Any:
            if self.label == "reconnecting":
                preflight_entered.set()
                await asyncio.sleep(5.0)
            return SimpleNamespace(tools=[_make_tool_obj("hang")], nextCursor=None)

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            while not release_call.is_set():
                await asyncio.sleep(0.02)
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text="late")])

    async def _open_slow(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        label: str = mode["stage"]

        @asynccontextmanager
        async def _guard() -> Any:
            try:
                yield
            finally:
                cleaned_up.append(label)

        await stack.enter_async_context(_guard())
        return _SlowSession(label)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_slow)

    mgr = McpManager(home_dir=tmp_path, start_timeout=3.0, call_timeout=0.08, close_timeout=2.0)
    try:
        assert [s.name for s in mgr.list_tools()] == ["slow_hang"]
        with pytest.raises(ToolError, match="超时"):
            mgr.execute_tool("slow_hang", {})

        # 重连处于预检阻塞期间，另一线程调用 close()，必须干净取消并回收新建 Owner Task
        mode["stage"] = "reconnecting"
        reconnect_exc: list[BaseException] = []

        def _do_reconnect() -> None:
            try:
                mgr.reconnect_server("slow", timeout=5.0)
            except BaseException as exc:
                reconnect_exc.append(exc)

        t = threading.Thread(target=_do_reconnect)
        t.start()
        assert preflight_entered.wait(timeout=3.0) is True
        mgr.close()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(reconnect_exc) == 1
        assert isinstance(reconnect_exc[0], ToolError)
    finally:
        release_call.set()
        mgr.close()
        mgr.close()

    assert mgr.thread is not None and not mgr.thread.is_alive()
    assert "normal" in cleaned_up
    assert "reconnecting" in cleaned_up
    assert mgr.list_tools() == []
    with pytest.raises(ToolError, match="已关闭"):
        mgr.execute_tool("slow_hang", {})
    with pytest.raises(ToolError, match="已关闭"):
        mgr.reconnect_server("slow")


def test_strict_removeprefix_collisions_aliases_and_pagination_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(
        tmp_path,
        {
            "db": {"command": "fake-db"},
            "db_admin": {"command": "fake-db-admin"},
        },
    )

    class _PaginatedSession:
        def __init__(self, server_name: str) -> None:
            self._server_name: str = server_name

        async def list_tools(self, cursor: str | None = None) -> Any:
            if self._server_name == "db":
                if cursor is None:
                    return SimpleNamespace(
                        tools=[
                            _make_tool_obj("db_read_db"),
                            _make_tool_obj("shared_ping"),
                            _make_tool_obj("db_ping"),
                        ],
                        nextCursor="page-2",
                    )
                if cursor == "page-2":
                    return SimpleNamespace(
                        tools=[_make_tool_obj("only_db")],
                        nextCursor="page-3",
                    )
                return SimpleNamespace(tools=[_make_tool_obj("page3_tool")], nextCursor=None)
            return SimpleNamespace(
                tools=[
                    _make_tool_obj("query"),
                    _make_tool_obj("shared_ping"),
                    _make_tool_obj("db_ping"),
                ],
                nextCursor=None,
            )

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"{self._server_name}:{name}")])

    async def _open_multi(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        return _PaginatedSession(config.name)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_multi)

    with McpManager(home_dir=tmp_path, start_timeout=5.0) as mgr:
        assert mgr.execute_tool("db_db_read_db", {}) == "db:db_read_db"
        assert mgr.execute_tool("db_read_db", {}) == "db:db_read_db"
        assert mgr.execute_tool("only_db", {}) == "db:only_db"
        assert mgr.execute_tool("db_admin_query", {}) == "db_admin:query"

        # 歧义原始名（即便形如 db_ping 带已连服务前缀）绝不误派发给 db:ping
        with pytest.raises(ToolError, match="歧义"):
            mgr.execute_tool("shared_ping", {})
        with pytest.raises(ToolError, match="歧义"):
            mgr.execute_tool("db_ping", {})
        assert mgr.execute_tool("db_db_ping", {}) == "db:db_ping"
        assert mgr.execute_tool("db_admin_db_ping", {}) == "db_admin:db_ping"

        # 已连接服务不存在的工具不得通过回退猜测派发
        with pytest.raises(ToolError, match="未找到"):
            mgr.execute_tool("db_nonexistent_tool", {})

    # 跨服务暴露名冲突必须显式拒绝（db + admin_query vs db_admin + query -> 同为 db_admin_query）
    collision_snapshot_err = None
    try:
        mcp_mod.build_tool_snapshot(
            {
                "db": mcp_mod.build_server_schemas("db", [_make_tool_obj("admin_query")]),
                "db_admin": mcp_mod.build_server_schemas("db_admin", [_make_tool_obj("query")]),
            }
        )
    except ValueError as exc:
        collision_snapshot_err = str(exc)
    assert collision_snapshot_err is not None and "冲突" in collision_snapshot_err

    # 循环 cursor 防护且不回显敏感原始游标文本
    home_cycle: Path = tmp_path / "cycle"
    _write_mcp_config(home_cycle, {"loop": {"command": "fake-loop"}})

    class _CycleSession:
        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj("t1")], nextCursor="opaque_secret_cursor_777")

    async def _open_cycle(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        return _CycleSession()

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_cycle)
    with McpManager(home_dir=home_cycle, start_timeout=5.0) as mgr_cycle:
        assert mgr_cycle.list_tools() == []
        err_text = mgr_cycle.get_server_errors()["loop"]
        assert "循环分页游标" in err_text
        assert "opaque_secret_cursor_777" not in err_text


def test_reconnect_server_atomic_swap_slow_close_and_keep_old_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(tmp_path, {"srv": {"command": "fake-v1"}, "other": {"command": "fake-other"}})

    state: dict[str, Any] = {
        "mode": "v1",
        "closed_versions": [],
        "opened_commands": [],
        "slow_close_delay": 0.0,
    }

    class _VersionedSession:
        def __init__(self, version: str, tools: list[str], cycle: bool = False) -> None:
            self.version: str = version
            self.tools: list[str] = tools
            self.cycle: bool = cycle

        async def list_tools(self, cursor: str | None = None) -> Any:
            if self.cycle:
                return SimpleNamespace(tools=[_make_tool_obj("bad")], nextCursor="dup")
            return SimpleNamespace(tools=[_make_tool_obj(t) for t in self.tools], nextCursor=None)

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text=f"{self.version}:{name}")],
            )

    async def _open_versioned(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if config.name == "other":
            return _VersionedSession("other", ["ping"])
        state["opened_commands"].append(config.command)
        mode: str = state["mode"]
        if mode == "fail_connect":
            raise RuntimeError("new server refused Authorization: Bearer secret_reconn_888")
        version = mode
        tools = ["alpha"] if mode == "v1" else ["beta"]
        cycle = mode == "fail_preflight"

        @asynccontextmanager
        async def _tracker() -> Any:
            try:
                yield
            finally:
                if version == "v1" and state["slow_close_delay"] > 0:
                    await asyncio.sleep(state["slow_close_delay"])
                state["closed_versions"].append(version)

        await stack.enter_async_context(_tracker())
        return _VersionedSession(version, tools, cycle=cycle)

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_versioned)

    with McpManager(home_dir=tmp_path, start_timeout=5.0) as mgr:
        assert mgr.execute_tool("srv_alpha", {}) == "v1:alpha"

        with pytest.raises(ValueError, match="未配置"):
            mgr.reconnect_server("nonexistent")

        # 1. 连接阶段失败：脱敏且异常链不泄露密文，旧连接保持可用
        state["mode"] = "fail_connect"
        with pytest.raises(ToolError) as exc_info:
            mgr.reconnect_server("srv")
        tb_text = "".join(traceback.format_exception(exc_info.value))
        assert "secret_reconn_888" not in str(exc_info.value)
        assert "secret_reconn_888" not in tb_text
        assert state["closed_versions"] == []
        assert mgr.execute_tool("srv_alpha", {}) == "v1:alpha"

        # 2. 工具目录预检失败（循环 cursor）：新建资源释放，旧连接仍可用
        state["mode"] = "fail_preflight"
        with pytest.raises(ToolError, match="重连失败"):
            mgr.reconnect_server("srv")
        assert state["closed_versions"] == ["fail_preflight"]
        assert mgr.execute_tool("srv_alpha", {}) == "v1:alpha"

        # 2.5. 磁盘配置被写成非对象假值（如 []）时必须报错保旧，不得静默回退
        (tmp_path / "mcp_config.json").write_text("[]", encoding="utf-8")
        with pytest.raises(ToolError, match="JSON 对象"):
            mgr.reconnect_server("srv")
        assert mgr.execute_tool("srv_alpha", {}) == "v1:alpha"

        # 3. 无关服务配置损坏不影响目标服务重连；旧连接慢关闭也不导致发布后误报超时
        _write_mcp_config(
            tmp_path,
            {
                "srv": {"command": "fake-v2"},
                "other": {"transport": "invalid_transport"},
            },
        )
        state["mode"] = "v2"
        state["slow_close_delay"] = 0.25
        refreshed = mgr.reconnect_server("srv", timeout=0.1)
        assert [s.name for s in refreshed] == ["srv_beta"]
        assert mgr.execute_tool("srv_beta", {}) == "v2:beta"
        # 移除的旧工具不再回退到 srv:alpha
        with pytest.raises(ToolError, match="未找到"):
            mgr.execute_tool("srv_alpha", {})
        assert state["opened_commands"][-1] == "fake-v2"

    assert "v1" in state["closed_versions"]


def test_skill_manager_reload_atomically_rebuilds_cache_and_updates_schema(tmp_path: Path) -> None:
    skills_dir: Path = tmp_path / "skills"
    (skills_dir / "alpha").mkdir(parents=True)
    (skills_dir / "alpha" / "SKILL.md").write_text(
        "\ufeff---\nname: alpha\ndescription: 初版 Alpha\n---\nAlpha 正文 v1。\n",
        encoding="utf-8",
    )
    (skills_dir / "broken").mkdir(parents=True)
    (skills_dir / "broken" / "SKILL.md").write_text(
        "---\n- not-a-mapping\n---\n无效技能。\n",
        encoding="utf-8",
    )

    mgr = SkillManager(skills_dir=skills_dir)
    mgr.load_skills()
    assert mgr.list_skills() == ["alpha", "ask-all", "dev-flow", "office", "vnag-doc"]
    schema1 = mgr.get_tool_schema()
    assert schema1 is not None
    assert schema1.parameters["properties"]["skill_name"]["enum"] == ["alpha", "office", "vnag-doc"]

    (skills_dir / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: 升级 Alpha\n---\nAlpha 正文 v2。\n",
        encoding="utf-8",
    )
    (skills_dir / "beta").mkdir(parents=True)
    (skills_dir / "beta" / "SKILL.md").write_text(
        "---\nname: beta\ndescription: 新增 Beta\n---\nBeta 正文。\n",
        encoding="utf-8",
    )

    reloaded: list[str] = mgr.reload()
    assert reloaded == ["alpha", "ask-all", "beta", "dev-flow", "office", "vnag-doc"]
    schema2 = mgr.get_tool_schema()
    assert schema2 is not None
    assert schema2.parameters["properties"]["skill_name"]["enum"] == ["alpha", "beta", "office", "vnag-doc"]
    # 默认 Schema 去重，不重复整份技能简介
    assert "升级 Alpha" not in schema2.description
    assert "新增 Beta" not in schema2.description
    # 传入旧目录时仅补充新增与改简介项
    delta_schema = mgr.get_tool_schema(known_descriptions={"alpha": "初版 Alpha"})
    assert delta_schema is not None
    assert "alpha(升级 Alpha)" in delta_schema.description
    assert "beta(新增 Beta)" in delta_schema.description
    assert "Alpha 正文 v2" in mgr.execute_tool("alpha")

    # 目录名与 frontmatter 名称顺序相反时仍按技能名稳定排序
    (skills_dir / "a_dir").mkdir(parents=True)
    (skills_dir / "a_dir" / "SKILL.md").write_text(
        "---\nname: zebra\ndescription: 末尾技能\n---\nZebra。\n",
        encoding="utf-8",
    )
    assert mgr.reload() == ["alpha", "ask-all", "beta", "dev-flow", "office", "vnag-doc", "zebra"]
    (skills_dir / "a_dir" / "SKILL.md").unlink()

    (skills_dir / "alpha" / "SKILL.md").unlink()
    assert mgr.reload() == ["ask-all", "beta", "dev-flow", "office", "vnag-doc"]
    schema3 = mgr.get_tool_schema()
    assert schema3 is not None
    assert schema3.parameters["properties"]["skill_name"]["enum"] == ["beta", "office", "vnag-doc"]
    assert mgr.get_skill("alpha") is None
    with pytest.raises(ToolError, match="不存在"):
        mgr.execute_tool("alpha")


def test_engine_l1_refresh_drains_inflight_call_and_syncs_next_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(tmp_path, {"srv": {"command": "fake-v1"}})
    skills_dir: Path = tmp_path / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    entered_tool: threading.Event = threading.Event()
    allow_finish_tool: threading.Event = threading.Event()
    version_box: dict[str, str] = {"ver": "v1"}
    close_order: list[str] = []

    class _TurnSession:
        def __init__(self, ver: str) -> None:
            self.ver: str = ver
            self.closed: bool = False

        async def list_tools(self, cursor: str | None = None) -> Any:
            tool_name = "tool_v1" if self.ver == "v1" else "tool_v2"
            return SimpleNamespace(tools=[_make_tool_obj(tool_name)], nextCursor=None)

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            if name == "tool_v1":
                entered_tool.set()
                assert await asyncio.to_thread(allow_finish_tool.wait, 5.0) is True
                if self.closed:
                    raise RuntimeError("session already closed before call finished")
                close_order.append("v1_call_finished")
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text=f"ok:{self.ver}:{name}")],
            )

    async def _open_turn(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        session = _TurnSession(version_box["ver"])

        @asynccontextmanager
        async def _closer() -> Any:
            try:
                yield
            finally:
                session.closed = True
                close_order.append(f"{session.ver}_closed")

        await stack.enter_async_context(_closer())
        return session

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_turn)

    gateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="r1",
                    tool_calls=[ToolCall(id="c1", name="srv_tool_v1", arguments={})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="r2",
                    content="turn1-done",
                    usage=Usage(input_tokens=20, output_tokens=5),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="r3",
                    tool_calls=[ToolCall(id="c2", name="srv_tool_v2", arguments={})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="r4",
                    content="turn2-done",
                    usage=Usage(input_tokens=20, output_tokens=5),
                    finish_reason=FinishReason.STOP,
                )
            ],
        ]
    )

    engine = AgentEngine(gateway, home_dir=tmp_path)
    agent = None
    try:
        engine.init()
        profile = Profile(
            name="刷新测试",
            prompt="你是刷新测试助手。",
            tools=["srv_tool_v1", "srv_tool_v2"],
            use_skills=True,
        )
        agent = engine.create_agent(profile, save=False)
        agent.set_model("scripted-1")

        turn1_out: list[str] = []
        turn1_error: list[BaseException] = []

        def _run_turn1() -> None:
            try:
                for delta in agent.stream("第一轮"):
                    if delta.content:
                        turn1_out.append(delta.content)
            except BaseException as exc:
                turn1_error.append(exc)

        worker = threading.Thread(target=_run_turn1)
        worker.start()

        assert entered_tool.wait(timeout=5.0) is True

        # 在第一轮工具执行期间执行 L1 刷新：旧连接必须等在途调用完成后再关闭
        version_box["ver"] = "v2"
        refreshed_mcp = engine.reconnect_mcp_server("srv")
        assert [s.name for s in refreshed_mcp] == ["srv_tool_v2"]
        assert "v1_closed" not in close_order

        (skills_dir / "fresh").mkdir(parents=True)
        (skills_dir / "fresh" / "SKILL.md").write_text(
            "---\nname: fresh-skill\ndescription: 动态新增技能\n---\n新技能指南。\n",
            encoding="utf-8",
        )
        assert engine.reload_skills() == ["ask-all", "dev-flow", "fresh-skill", "office", "vnag-doc"]

        allow_finish_tool.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert turn1_error == []
        assert "".join(turn1_out) == "turn1-done"

        # 核验第一轮真实工具结果成功返回 v1 内容，且在途两步工具表未被篡改
        req1_tools = [t.name for t in gateway.requests[0].tool_schemas]
        req2_tools = [t.name for t in gateway.requests[1].tool_schemas]
        assert req1_tools == ["srv_tool_v1", "get_skill"]
        assert req2_tools == ["srv_tool_v1", "get_skill"]
        for request in gateway.requests[:2]:
            assert request.tool_schemas[-1].parameters["properties"]["skill_name"]["enum"] == ["office", "vnag-doc"]
        turn1_results = gateway.requests[1].messages[-1].tool_results
        assert len(turn1_results) == 1
        assert turn1_results[0].is_error is False
        assert turn1_results[0].content == "ok:v1:tool_v1"

        # 第二轮自动同步最新 MCP 工具目录与携带动态 enum 及新增技能增量简介的 get_skill Schema
        turn2_deltas = list(agent.stream("第二轮"))
        assert any(d.content == "turn2-done" for d in turn2_deltas)
        req3_schemas = {t.name: t for t in gateway.requests[2].tool_schemas}
        assert list(req3_schemas.keys()) == ["srv_tool_v2", "get_skill"]
        assert req3_schemas["get_skill"].parameters["properties"]["skill_name"]["enum"] == ["fresh-skill", "office", "vnag-doc"]
        assert "fresh-skill(动态新增技能)" in req3_schemas["get_skill"].description
        turn2_results = gateway.requests[3].messages[-1].tool_results
        assert turn2_results[0].is_error is False
        assert turn2_results[0].content == "ok:v2:tool_v2"
    finally:
        if agent is not None:
            agent.close()
        engine.close()

    assert close_order.index("v1_call_finished") < close_order.index("v1_closed")


def test_engine_rejects_cross_source_tool_name_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)

    class _DynamicSession:
        def __init__(self, tools: list[str]) -> None:
            self._tools: list[str] = list(tools)

        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(
                tools=[_make_tool_obj(name) for name in self._tools],
                nextCursor=None,
            )

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"mcp:{name}")])

    # 1. 正常注册非冲突本地工具与 MCP 工具，并拒绝 LocalTool/AgentTool 与 MCP/本地/保留名冲突
    home_ok: Path = tmp_path / "ok"
    _write_mcp_config(home_ok, {"srv": {"command": "fake-srv"}})
    monkeypatch.setattr(
        mcp_mod,
        "_open_mcp_session",
        lambda stack, cfg, sdk: asyncio.sleep(0, result=_DynamicSession(["ping"])),
    )

    engine_ok = AgentEngine(_ScriptedGateway([]), home_dir=home_ok)
    try:
        engine_ok.init()
        custom_local = LocalTool(lambda text: text, name="custom_local")
        engine_ok.register_tool(custom_local)
        schema_names = [s.name for s in engine_ok.get_tool_schemas()]
        assert len(schema_names) == len(set(schema_names))
        assert "custom_local" in schema_names
        assert "srv_ping" in schema_names

        with pytest.raises(ValueError, match="保留工具名"):
            engine_ok.register_tool(LocalTool(lambda: "bad", name="get_skill"))

        with pytest.raises(ValueError, match="MCP 工具占用"):
            engine_ok.register_tool(LocalTool(lambda: "shadow", name="srv_ping"))
        assert engine_ok._local_manager.get_tool("srv_ping") is None
        assert "srv_ping" not in engine_ok.get_local_schemas()

        child_profile = Profile(name="子代理", prompt="提示", tools=[])
        engine_ok.register_tool(LocalTool(lambda: "local-agent", name="agent_helper"))
        with pytest.raises(ValueError, match="本地工具名称冲突"):
            engine_ok.register_tool(
                AgentTool(engine_ok, child_profile, "scripted-1", name="helper", description="dup")
            )

        for colliding in ("get_skill", "read", "srv_ping"):
            bad_agent_tool = AgentTool(
                engine_ok, child_profile, "scripted-1", name="tmp", description="dup"
            )
            bad_agent_tool.name = colliding
            with pytest.raises(ValueError, match="工具名称冲突"):
                engine_ok.register_tool(bad_agent_tool)
    finally:
        engine_ok.close()

    # 2. 启动期 MCP 工具与内置本地工具 (web_search) 或保留工具 (get_skill) 重名时显式拒载
    for server_name, raw_tool in (("web", "search"), ("get", "skill")):
        home_col: Path = tmp_path / f"col_{server_name}"
        _write_mcp_config(home_col, {server_name: {"command": f"fake-{server_name}"}})

        async def _open_col(
            stack: AsyncExitStack,
            cfg: mcp_mod.McpServerConfig,
            sdk: Any,
            tool_name: str = raw_tool,
        ) -> Any:
            return _DynamicSession([tool_name])

        monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_col)
        engine_col = AgentEngine(_ScriptedGateway([]), home_dir=home_col)
        try:
            with pytest.raises(ValueError, match="工具名称冲突"):
                engine_col.init()
            assert engine_col.get_mcp_schemas() == {}
        finally:
            engine_col.close()

    # 3. reconnect_mcp_server 引入与本地工具 (web_search) 重名的 MCP 工具时拒绝污染目录
    home_reconn: Path = tmp_path / "reconn_col"
    _write_mcp_config(home_reconn, {"web": {"command": "fake-web"}})
    tools_box: dict[str, list[str]] = {"tools": ["ping"]}

    async def _open_reconn(stack: AsyncExitStack, cfg: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        return _DynamicSession(tools_box["tools"])

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_reconn)
    engine_reconn = AgentEngine(_ScriptedGateway([]), home_dir=home_reconn)
    try:
        engine_reconn.init()
        assert set(engine_reconn.get_mcp_schemas().keys()) == {"web_ping"}

        tools_box["tools"] = ["search"]
        with pytest.raises(ValueError, match="本地工具占用"):
            engine_reconn.reconnect_mcp_server("web")

        assert "web_search" not in engine_reconn.get_mcp_schemas()
        all_names = [s.name for s in engine_reconn.get_tool_schemas()]
        assert all_names.count("web_search") == 1
    finally:
        engine_reconn.close()


def test_skill_catalog_dedup_and_request_prefix_stability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)
    _write_mcp_config(
        tmp_path,
        {
            "srv_b": {"command": "fake-b"},
            "srv_a": {"command": "fake-a"},
        },
    )

    skills_dir: Path = tmp_path / "skills"
    (skills_dir / "z_alpha").mkdir(parents=True)
    (skills_dir / "z_alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: |\n  初版 Alpha\n  多行简介\n---\nAlpha 正文。\n",
        encoding="utf-8",
    )
    (skills_dir / "a_gamma").mkdir(parents=True)
    (skills_dir / "a_gamma" / "SKILL.md").write_text(
        "---\nname: gamma\ndescription: 常驻 Gamma\n---\nGamma 正文。\n",
        encoding="utf-8",
    )

    # 非目录段的列表项不应被 parse_skill_catalog 误识别
    custom_text: str = "常规说明：\n- `fake`: 不应解析\n\n## 可用技能\n\n- `real`: 真实简介\n\n使用方式：\n- `tail`: 不应解析\n"
    assert parse_skill_catalog(custom_text) == {"real": "真实简介"}

    tool_order_box: dict[str, list[str]] = {
        "srv_a": ["z_tool", "a_tool"],
        "srv_b": ["m_tool", "b_tool"],
    }

    class _RaceSession:
        def __init__(self, server_name: str, tools: list[str], *, reverse_schema_keys: bool = False) -> None:
            self._server_name: str = server_name
            self._tools: list[str] = list(tools)
            self._reverse_schema_keys: bool = reverse_schema_keys

        async def list_tools(self, cursor: str | None = None) -> Any:
            schema_a: dict[str, Any] = {
                "type": "object",
                "properties": {"alpha": {"type": "string"}, "beta": {"type": "integer"}},
                "required": ["alpha", "beta"],
            }
            schema_b: dict[str, Any] = {
                "required": ["beta", "alpha"],
                "properties": {"beta": {"type": "integer"}, "alpha": {"type": "string"}},
                "type": "object",
            }
            schema = schema_b if self._reverse_schema_keys else schema_a
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(name=name, description=f"{self._server_name}:{name}", inputSchema=schema)
                    for name in self._tools
                ],
                nextCursor=None,
            )

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")])

    reverse_keys_box: dict[str, bool] = {"reverse": False}

    async def _open_race(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        # 让字典序靠前的 srv_a 故意晚于 srv_b 完成连接，验证快照顺序不受并发完成竞态影响
        if config.name == "srv_a":
            await asyncio.sleep(0.04)
        return _RaceSession(config.name, tool_order_box[config.name], reverse_schema_keys=reverse_keys_box["reverse"])

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_race)

    def _stop_turn(label: str) -> list[Delta]:
        return [
            Delta(
                id=label,
                content=label,
                usage=Usage(input_tokens=10, output_tokens=5),
                finish_reason=FinishReason.STOP,
            )
        ]

    def _dump_schemas(req: Request) -> str:
        return json.dumps([s.model_dump() for s in req.tool_schemas], ensure_ascii=False, separators=(",", ":"))

    gateway = _ScriptedGateway(
        streams=[
            _stop_turn("turn1"),
            _stop_turn("turn2"),
            _stop_turn("turn3"),
            _stop_turn("turn4"),
            _stop_turn("turn5"),
            _stop_turn("fresh1"),
        ]
    )

    engine = AgentEngine(gateway, home_dir=tmp_path)
    agent = None
    fresh_agent = None
    try:
        engine.init()
        profile = Profile(
            name="前缀稳定性测试",
            prompt="你是稳定前缀测试助手。",
            tools=["srv_b_m_tool", "srv_a_z_tool", "srv_a_a_tool", "srv_b_b_tool"],
            use_skills=True,
        )
        assert engine.add_profile(profile) is True
        agent = engine.create_agent(profile, save=True)
        agent.set_model("scripted-1")

        # 1. 配置不变连续两轮：系统提示词与序列化工具声明字节级一致，且 get_skill 不重复目录简介
        list(agent.stream("第一轮"))
        list(agent.stream("第二轮"))
        req1, req2 = gateway.requests[0], gateway.requests[1]
        assert req1.messages[0].content == req2.messages[0].content
        assert _dump_schemas(req1) == _dump_schemas(req2)
        assert [s.name for s in req1.tool_schemas] == [
            "srv_a_a_tool",
            "srv_a_z_tool",
            "srv_b_b_tool",
            "srv_b_m_tool",
            "get_skill",
        ]
        assert "- `alpha`: 初版 Alpha 多行简介" in req1.messages[0].content
        assert "- `gamma`: 常驻 Gamma" in req1.messages[0].content
        skill_s1 = req1.tool_schemas[-1]
        assert skill_s1.parameters["properties"]["skill_name"]["enum"] == ["alpha", "gamma", "office", "vnag-doc"]
        assert "初版 Alpha" not in skill_s1.description
        assert "常驻 Gamma" not in skill_s1.description

        # 2. MCP 单服务重连且服务端换序返回同类工具并倒置 inputSchema 键序：请求前缀工具声明保持字节级一致
        tool_order_box["srv_a"] = ["a_tool", "z_tool"]
        reverse_keys_box["reverse"] = True
        engine.reconnect_mcp_server("srv_a")
        list(agent.stream("第三轮"))
        req3 = gateway.requests[2]
        assert req3.messages[0].content == req1.messages[0].content
        assert _dump_schemas(req3) == _dump_schemas(req1)

        # 3. 技能刷新（同名改简介 + 新增 + 保留未变项）：系统消息不变，get_skill 仅补充变更项简介
        (skills_dir / "z_alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: 升级 Alpha\n---\nAlpha v2。\n",
            encoding="utf-8",
        )
        (skills_dir / "beta").mkdir(parents=True)
        (skills_dir / "beta" / "SKILL.md").write_text(
            "---\nname: beta\ndescription: 新增 Beta\n---\nBeta。\n",
            encoding="utf-8",
        )
        assert engine.reload_skills() == ["alpha", "ask-all", "beta", "dev-flow", "gamma", "office", "vnag-doc"]
        list(agent.stream("第四轮"))
        req4 = gateway.requests[3]
        assert req4.messages[0].content == req1.messages[0].content
        skill_s4 = req4.tool_schemas[-1]
        assert skill_s4.parameters["properties"]["skill_name"]["enum"] == ["alpha", "beta", "gamma", "office", "vnag-doc"]
        assert "alpha(升级 Alpha)" in skill_s4.description
        assert "beta(新增 Beta)" in skill_s4.description
        assert "常驻 Gamma" not in skill_s4.description

        # 4. 删除新增技能后再次刷新：enum 移除已删项，未变项仍不重复
        (skills_dir / "beta" / "SKILL.md").unlink()
        assert engine.reload_skills() == ["alpha", "ask-all", "dev-flow", "gamma", "office", "vnag-doc"]
        list(agent.stream("第五轮"))
        req5 = gateway.requests[4]
        skill_s5 = req5.tool_schemas[-1]
        assert skill_s5.parameters["properties"]["skill_name"]["enum"] == ["alpha", "gamma", "office", "vnag-doc"]
        assert "beta" not in skill_s5.description
        assert "alpha(升级 Alpha)" in skill_s5.description
        assert "常驻 Gamma" not in skill_s5.description

        # 5. 刷新后新开会话：系统消息携带最新目录，get_skill 回到极简短说明、零重复
        fresh_agent = engine.create_agent(profile, save=False)
        fresh_agent.set_model("scripted-1")
        list(fresh_agent.stream("新会话首轮"))
        req_fresh = gateway.requests[5]
        assert "- `alpha`: 升级 Alpha" in req_fresh.messages[0].content
        skill_fresh = req_fresh.tool_schemas[-1]
        assert skill_fresh.parameters["properties"]["skill_name"]["enum"] == ["alpha", "gamma", "office", "vnag-doc"]
        assert "升级 Alpha" not in skill_fresh.description
        assert "常驻 Gamma" not in skill_fresh.description
        saved_session_id: str = agent.id
    finally:
        if fresh_agent is not None:
            fresh_agent.close()
        if agent is not None:
            agent.close()
        engine.close()

    # 6. 持久化旧会话在全新引擎进程加载后，依然能基于持久化 system 消息精确计算技能增量
    reload_gateway = _ScriptedGateway(streams=[_stop_turn("reloaded1")])
    engine2 = AgentEngine(reload_gateway, home_dir=tmp_path)
    reloaded_agent = None
    try:
        engine2.init()
        reloaded_agent = engine2.get_agent(saved_session_id)
        assert reloaded_agent is not None
        list(reloaded_agent.stream("冷恢复首轮"))
        req_reloaded = reload_gateway.requests[0]
        skill_reloaded = req_reloaded.tool_schemas[-1]
        assert skill_reloaded.parameters["properties"]["skill_name"]["enum"] == ["alpha", "gamma", "office", "vnag-doc"]
        assert "alpha(升级 Alpha)" in skill_reloaded.description
        assert "常驻 Gamma" not in skill_reloaded.description
    finally:
        if reloaded_agent is not None:
            reloaded_agent.close()
        engine2.close()


def test_mcp_startup_collision_resolution_is_deterministic_across_completion_orders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_sdk(monkeypatch)

    class _CollideSession:
        def __init__(self, server_name: str, tool_name: str) -> None:
            self._server_name: str = server_name
            self._tool_name: str = tool_name

        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj(self._tool_name)], nextCursor=None)

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"{self._server_name}:{name}")])

    # 无论 db 先完成还是 db_admin 先完成，配置靠前的 db 始终确定性胜出，db_admin 记冲突错误
    for slow_server in ("db_admin", "db"):
        run_home: Path = tmp_path / f"slow_{slow_server}"
        _write_mcp_config(
            run_home,
            {
                "db": {"command": "fake-db"},
                "db_admin": {"command": "fake-db-admin"},
            },
        )

        async def _open_colliding(
            stack: AsyncExitStack,
            config: mcp_mod.McpServerConfig,
            sdk: Any,
            delayed: str = slow_server,
        ) -> Any:
            if config.name == delayed:
                await asyncio.sleep(0.04)
            raw_tool: str = "admin_query" if config.name == "db" else "query"
            return _CollideSession(config.name, raw_tool)

        monkeypatch.setattr(mcp_mod, "_open_mcp_session", _open_colliding)
        with McpManager(home_dir=run_home, start_timeout=5.0) as mgr:
            assert mgr.started_event.wait(timeout=3.0) is True
            assert [s.name for s in mgr.list_tools()] == ["db_admin_query"]
            assert mgr.execute_tool("db_admin_query", {}) == "db:admin_query"
            errors = mgr.get_server_errors()
            assert "db_admin" in errors and "冲突" in errors["db_admin"]
            assert "db" not in errors


@pytest.mark.parametrize("order", [*permutations(("a", "a_b", "a_b_c")), ("a_b", "a")])
def test_mcp_transitive_collision_and_cancel(order: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        # a 击败 a_b 后，a_b 的另一个工具不再与 a_b_c 争用暴露名。
        tools = {"a": ("b_x",), "a_b": ("x", "c_y"), "a_b_c": ("y",), "other": ("ok",)}
        manager = McpManager(configs={})
        manager._configs = {name: mcp_mod.McpServerConfig(name, "stdio") for name in tools}
        gates = {name: asyncio.Event() for name in tools}
        ready = {name: asyncio.Event() for name in tools}
        created: dict[str, mcp_mod._ServerRuntime] = {}

        async def connect(config: mcp_mod.McpServerConfig, timeout: float) -> mcp_mod._ServerRuntime:
            name = config.name
            await gates[name].wait()
            schemas, raw = mcp_mod.build_server_schemas(name, [_make_tool_obj(x) for x in tools[name]])
            stop = asyncio.Event()

            async def owner() -> None:
                await stop.wait()

            created[name] = mcp_mod._ServerRuntime(None, schemas, raw, stop, asyncio.create_task(owner()))
            ready[name].set()
            return created[name]

        monkeypatch.setattr(manager, "_connect_server", connect)
        startup = asyncio.create_task(manager._startup_servers())
        try:
            gates["other"].set()
            await ready["other"].wait()
            assert manager._snapshot.active_servers == {"other"}
            for name in order:
                gates[name].set()
                await ready[name].wait()
            if len(order) == 2:
                # a_b 已经落选，a_b_c 仍在连接时关闭。
                manager._closed = True
                startup.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await startup
                assert manager._snapshot.active_servers == {"other", "a"}
            else:
                await startup
                assert manager._snapshot.routes == {
                    "a_b_x": ("a", "b_x"), "a_b_c_y": ("a_b_c", "y"), "other_ok": ("other", "ok")
                }
                assert set(manager.get_server_errors()) == {"a_b"}
            await asyncio.gather(*manager._retiring_tasks)
            rejected = created["a_b"]
            assert rejected.stop_event.is_set()
            assert rejected.owner_task.done() and not rejected.owner_task.cancelled()
        finally:
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
            await asyncio.gather(*(runtime.aclose() for runtime in created.values()))

    asyncio.run(asyncio.wait_for(run(), timeout=3.0))


def test_mcp_prefix_timeout_keeps_healthy_engine_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_stub_sdk(monkeypatch)
    slow_closing = threading.Event()
    release = threading.Event()

    class Session:
        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(tools=[_make_tool_obj("query")], nextCursor=None)

    async def open_session(stack: AsyncExitStack, config: mcp_mod.McpServerConfig, sdk: Any) -> Any:
        if config.name == "db":
            try:
                await asyncio.Event().wait()
            finally:
                slow_closing.set()
                await asyncio.to_thread(release.wait, 5.0)
        return Session()

    monkeypatch.setattr(mcp_mod, "_open_mcp_session", open_session)
    engine = AgentEngine(_ScriptedGateway([]), home_dir=tmp_path)
    configs = {name: mcp_mod.McpServerConfig(name, "stdio") for name in ("db", "db_admin")}
    try:
        with McpManager(configs=configs, start_timeout=0.2) as manager:
            try:
                assert slow_closing.wait(3.0)
                view = engine.with_mcp(manager)
            finally:
                release.set()
            assert manager.started_event.wait(3.0)
            assert set(manager.get_server_errors()) == {"db"}
            assert set(view.get_mcp_schemas()) == {"db_admin_query"}
    finally:
        engine.close()
