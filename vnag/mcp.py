"""MCP 客户端桥接管理器，基于官方 mcp SDK 并在单一后台线程运行 asyncio 事件循环。"""

import asyncio
from collections.abc import Coroutine
from concurrent.futures import CancelledError as FutureCancelledError, Future, TimeoutError as FutureTimeoutError
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from typing import Any, Self

from .gateway import sanitize_diagnostic
from .object import ToolError, ToolSchema
from .tools import _mcp
from .utility import load_json

DEFAULT_START_TIMEOUT: float = 30.0
DEFAULT_CALL_TIMEOUT: float = 60.0
DEFAULT_CLOSE_TIMEOUT: float = 10.0
MAX_TOOL_LIST_PAGES: int = 100


@dataclass(slots=True)
class _ServerRuntime:
    """单个活跃 MCP 服务器的运行态会话、在途计数与专属生命周期任务。"""

    session: Any
    schemas: tuple[ToolSchema, ...]
    raw_names: tuple[str, ...]
    stop_event: asyncio.Event
    owner_task: asyncio.Task[None]
    in_flight: int = 0
    retired: bool = False
    drained_event: asyncio.Event = field(default_factory=asyncio.Event)

    async def aclose(self) -> str | None:
        """通知专属 Owner Task 在原任务内关闭 AsyncExitStack，返回非取消退出错误摘要。"""
        self.stop_event.set()
        try:
            await self.owner_task
            return None
        except asyncio.CancelledError:
            return None
        except Exception as exc:
            return sanitize_diagnostic(f"{type(exc).__name__}: {exc}")


async def _open_mcp_session(stack: AsyncExitStack, config: _mcp.McpServerConfig, sdk: _mcp.McpSdk) -> Any:
    """按配置协议打开传输通道、建立 ClientSession 并完成 initialize 握手。"""
    match config.transport:
        case "stdio":
            params = sdk.stdio_server_parameters(command=config.command, args=list(config.args), env=config.env, cwd=config.cwd)
            read_stream, write_stream = await stack.enter_async_context(sdk.stdio_client(params))
        case "streamable_http":
            http_client = _mcp.build_http_client(config)
            if http_client is not None:
                http_client = await stack.enter_async_context(http_client)
            read_stream, write_stream, _ = await stack.enter_async_context(sdk.streamable_http_client(config.url, http_client=http_client))
        case "sse":
            read_stream, write_stream = await stack.enter_async_context(sdk.sse_client(config.url, **_mcp.build_sse_kwargs(config)))

    session: Any = await stack.enter_async_context(sdk.client_session(read_stream, write_stream))
    await session.initialize()
    return session


async def _list_session_tools(session: Any, *, max_pages: int = MAX_TOOL_LIST_PAGES) -> list[Any]:
    """分页拉取 MCP 服务器工具列表，拦截非法游标、循环游标与超限分页。"""
    tools: list[Any] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None

    for _ in range(max_pages):
        page: Any = await session.list_tools() if cursor is None else await session.list_tools(cursor=cursor)
        if page_tools := getattr(page, "tools", page):
            tools.extend(page_tools)
        next_cursor: Any = getattr(page, "nextCursor", None)
        if next_cursor is None or next_cursor == "":
            return tools
        if not isinstance(next_cursor, str):
            raise RuntimeError(f"MCP tools/list 返回了非法分页游标类型: {type(next_cursor).__name__}")
        if next_cursor in seen_cursors:
            raise RuntimeError("MCP tools/list 检测到循环分页游标")
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    raise RuntimeError(f"MCP tools/list 分页超过上限 ({max_pages})")


class McpManager:
    """MCP 管理器：通过官方 mcp SDK 维护外部 MCP 会话并提供纯同步调用接口。"""

    config_path: str = "mcp_config.json"

    def __init__(
        self, *, home_dir: str | Path | None = None, start_timeout: float = DEFAULT_START_TIMEOUT,
        call_timeout: float = DEFAULT_CALL_TIMEOUT, close_timeout: float = DEFAULT_CLOSE_TIMEOUT,
    ) -> None:
        """初始化 MCP 管理器；仅当配置非空时延迟导入官方 mcp SDK 并启动后台循环线程。"""
        self._home_dir: str | Path | None = home_dir
        self._start_timeout: float = _mcp.validate_positive_timeout(start_timeout, "start_timeout")
        self._call_timeout: float = _mcp.validate_positive_timeout(call_timeout, "call_timeout")
        self._close_timeout: float = _mcp.validate_positive_timeout(close_timeout, "close_timeout")

        self._state_lock: Lock = Lock()
        self._closed, self._accepting = False, False
        self._sdk: _mcp.McpSdk | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: Thread | None = None
        self.shutdown_future: asyncio.Future[None] | None = None
        self.started_event: Event = Event()
        self._startup_error: BaseException | None = None

        self._configs: dict[str, _mcp.McpServerConfig] = _mcp.parse_mcp_config(load_json(self.config_path, home_dir=self._home_dir))
        self._runtimes: dict[str, _ServerRuntime] = {}
        self._server_errors: dict[str, str] = {}
        self._reconnect_locks: dict[str, asyncio.Lock] = {}
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._retiring_tasks: set[asyncio.Task[None]] = set()
        self._snapshot: _mcp.ToolSnapshot = _mcp.EMPTY_SNAPSHOT

        if self._configs:
            self._sdk = _mcp.import_mcp_sdk()
            self.thread = Thread(target=self._run_loop, name="vnag-mcp-loop", daemon=True)
            self.thread.start()
        else:
            self.started_event.set()

    def __enter__(self) -> Self:
        """进入上下文时返回自身。"""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """退出上下文时幂等关闭后台事件循环与所有 MCP 会话。"""
        self.close()

    def _run_loop(self) -> None:
        """在单一后台线程运行独立 asyncio 事件循环，确保初始化、运行与退场全路径安全收敛。"""
        try:
            loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            shutdown_future: asyncio.Future[None] = loop.create_future()
        except BaseException as exc:
            self._startup_error = exc
            self.started_event.set()
            return

        with self._state_lock:
            self.loop, self.shutdown_future = loop, shutdown_future
            already_closed: bool = self._closed
            self._accepting = not already_closed

        async def _main() -> None:
            try:
                if not already_closed:
                    await self._startup_servers()
            except BaseException as exc:
                self._startup_error = exc
            finally:
                self.started_event.set()

            if not self._closed and not shutdown_future.done():
                await shutdown_future

            with self._state_lock:
                self._accepting = False

            # 先取消并排空在途执行/重连任务，再回收活跃与退场中的 Owner Task
            if active := list(self._active_tasks):
                for task in active:
                    task.cancel()
                await asyncio.gather(*active, return_exceptions=True)

            runtimes, self._snapshot = list(self._runtimes.values()), _mcp.EMPTY_SNAPSHOT
            self._runtimes.clear()
            if runtimes:
                await asyncio.gather(*(rt.aclose() for rt in runtimes), return_exceptions=True)
            if retiring := list(self._retiring_tasks):
                await asyncio.gather(*retiring, return_exceptions=True)

        try:
            loop.run_until_complete(_main())
        finally:
            with suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            with self._state_lock:
                self._accepting, self.loop, self.shutdown_future = False, None, None

    async def _connect_server(self, config: _mcp.McpServerConfig, timeout: float) -> _ServerRuntime:
        """在专属 Owner Task 中建立单个 MCP 连接并预检工具目录，确保进入与退出同任务。"""
        if self._sdk is None:
            raise ToolError("官方 mcp SDK 未加载")
        sdk: _mcp.McpSdk = self._sdk
        ready: asyncio.Future[tuple[Any, tuple[ToolSchema, ...], tuple[str, ...]]] = asyncio.get_running_loop().create_future()
        stop_event: asyncio.Event = asyncio.Event()

        async def _owner() -> None:
            stack: AsyncExitStack = AsyncExitStack()
            try:
                session: Any = await _open_mcp_session(stack, config, sdk)
                schemas, raw_names = _mcp.build_server_schemas(config.name, await _list_session_tools(session))
            except BaseException as exc:
                with suppress(Exception):
                    await stack.aclose()
                if not ready.done():
                    ready.set_exception(exc)
                return

            if not ready.done():
                ready.set_result((session, schemas, raw_names))
            try:
                await stop_event.wait()
            finally:
                await stack.aclose()

        owner_task: asyncio.Task[None] = asyncio.create_task(_owner(), name=f"vnag-mcp-{config.name}")
        try:
            session, schemas, raw_names = await asyncio.wait_for(asyncio.shield(ready), timeout=timeout)
            return _ServerRuntime(session, schemas, raw_names, stop_event, owner_task)
        except BaseException:
            stop_event.set()
            if not ready.done():
                owner_task.cancel()
            with suppress(BaseException):
                await owner_task
            if ready.done() and not ready.cancelled():
                with suppress(BaseException):
                    ready.exception()
            else:
                ready.cancel()
            raise

    def _build_candidate_snapshot(self, overrides: dict[str, _ServerRuntime] | None = None) -> _mcp.ToolSnapshot:
        """基于当前运行态（可选覆盖项）构造候选工具快照并校验无暴露名冲突。"""
        merged: dict[str, _ServerRuntime] = {**self._runtimes, **(overrides or {})}
        return _mcp.build_tool_snapshot({n: (rt.schemas, rt.raw_names) for n, rt in merged.items()})

    def _schedule_retire(self, name: str, runtime: _ServerRuntime) -> None:
        """异步等待旧连接在途工具调用自然排空后关闭其 Owner Task，不阻塞重连提交点。"""
        runtime.retired = True

        async def _drain_and_close() -> None:
            if runtime.in_flight > 0:
                await runtime.drained_event.wait()
            if close_err := await runtime.aclose():
                self._server_errors.setdefault(name, f"旧连接关闭异常: {close_err}")

        task: asyncio.Task[None] = asyncio.create_task(_drain_and_close(), name=f"vnag-mcp-retire-{name}")
        self._retiring_tasks.add(task)
        task.add_done_callback(self._retiring_tasks.discard)

    async def _startup_servers(self) -> None:
        """并发连接全部配置的服务；每成功一个即增量发布快照，单服务失败或取消均隔离。"""
        async def _try_connect(name: str, cfg: _mcp.McpServerConfig) -> None:
            try:
                rt: _ServerRuntime = await self._connect_server(cfg, self._start_timeout)
            except asyncio.CancelledError as exc:
                if self._closed:
                    raise
                self._server_errors[name] = sanitize_diagnostic(f"CancelledError: {exc}")
                return
            except Exception as exc:
                self._server_errors[name] = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
                return

            if self._closed:
                await rt.aclose()
                return
            try:
                candidate = self._build_candidate_snapshot({name: rt})
            except ValueError as exc:
                await rt.aclose()
                self._server_errors[name] = sanitize_diagnostic(str(exc))
                return
            self._runtimes[name], self._snapshot = rt, candidate
            self._server_errors.pop(name, None)

        await asyncio.gather(*(_try_connect(n, c) for n, c in self._configs.items()))

    def _ensure_ready(self, action: str) -> None:
        """校验管理器处于已配置、未关闭且已完成启动的状态。"""
        if self._closed:
            raise ToolError(f"MCP 客户端已关闭，无法{action}")
        if not self._configs:
            raise ToolError(f"MCP 客户端未初始化，无法{action}")
        if not self.started_event.wait(timeout=self._start_timeout):
            raise ToolError(f"MCP 服务启动超时（>{self._start_timeout:g}s），无法{action}")

    def _submit[T](self, coro: Coroutine[Any, Any, T], timeout: float) -> T:
        """向后台事件循环提交受追踪协程并强制施加结果超时。"""
        async def _tracked() -> T:
            task = asyncio.current_task()
            if task is not None:
                self._active_tasks.add(task)
            try:
                return await coro
            finally:
                if task is not None:
                    self._active_tasks.discard(task)

        with self._state_lock:
            if self._closed or not self._accepting or self.loop is None:
                coro.close()
                raise ToolError("MCP 客户端未运行或已关闭")
            wrapped: Coroutine[Any, Any, T] = _tracked()
            try:
                future: Future[T] = asyncio.run_coroutine_threadsafe(wrapped, self.loop)
            except RuntimeError:
                wrapped.close()
                coro.close()
                raise ToolError("MCP 后台事件循环不可用") from None
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            future.cancel()
            raise ToolError(f"MCP 操作超时（>{timeout:g}s）") from None
        except (FutureCancelledError, asyncio.CancelledError):
            raise ToolError("MCP 操作因客户端关闭而取消") from None

    def list_servers(self) -> list[str]:
        """返回已配置的 MCP 服务器名称列表。"""
        return list(self._configs.keys())

    def get_server_errors(self) -> dict[str, str]:
        """返回各 MCP 服务器最近一次启动或连接错误摘要快照。"""
        return dict(self._server_errors)

    def list_tools(self) -> list[ToolSchema]:
        """返回当前所有已就绪 MCP 服务的工具 Schema 快照；慢服务超时时仍保留健康服务目录。"""
        if not self._configs or self._closed:
            return []
        self.started_event.wait(timeout=self._start_timeout)
        return [] if self._closed else [s.model_copy(deep=True) for s in self._snapshot.schemas.values()]

    def execute_tool(self, tool_name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> str:
        """执行指定 MCP 工具；未就绪、超时、服务端标错或调用异常时抛出脱敏 ToolError。"""
        self._ensure_ready(f"执行工具 [{tool_name}]")
        effective_timeout: float = _mcp.resolve_timeout(timeout, self._call_timeout)
        server_name, raw_tool_name = _mcp.resolve_tool_route(self._snapshot, list(self._configs.keys()), tool_name)

        async def _async_execute() -> str:
            runtime: _ServerRuntime | None = self._runtimes.get(server_name)
            if runtime is None:
                err: str = self._server_errors.get(server_name, "")
                raise ToolError(sanitize_diagnostic(f"MCP 服务 [{server_name}] 未连接{f': {err}' if err else ''}"))
            runtime.in_flight += 1
            try:
                result: Any = await asyncio.wait_for(
                    runtime.session.call_tool(raw_tool_name, arguments, read_timeout_seconds=timedelta(seconds=effective_timeout)),
                    timeout=effective_timeout,
                )
            except TimeoutError:
                raise ToolError(f"MCP 工具 [{tool_name}] 执行超时（>{effective_timeout:g}s）") from None
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(sanitize_diagnostic(f"MCP 工具 [{tool_name}] 执行失败: {type(exc).__name__}: {exc}")) from None
            finally:
                runtime.in_flight -= 1
                if runtime.retired and runtime.in_flight == 0:
                    runtime.drained_event.set()
            formatted: str = _mcp.format_mcp_tool_result(result)
            if _mcp.is_mcp_tool_error(result):
                raise ToolError(sanitize_diagnostic(f"MCP 工具 [{tool_name}] 执行失败: {formatted}"))
            return formatted

        return self._submit(_async_execute(), timeout=effective_timeout + 1.0)

    def reconnect_server(self, name: str, *, timeout: float | None = None) -> list[ToolSchema]:
        """重连单个已配置 MCP 服务并预检工具目录后原子替换；失败保持旧连接与旧工具目录不变。"""
        if self._closed:
            raise ToolError(f"MCP 客户端已关闭，无法重连服务 [{name}]")
        if name not in self._configs:
            raise ValueError(f"MCP 服务 [{name}] 未配置")
        self._ensure_ready(f"重连服务 [{name}]")
        effective_timeout: float = _mcp.resolve_timeout(timeout, self._start_timeout)

        async def _async_reconnect() -> list[ToolSchema]:
            async with self._reconnect_locks.setdefault(name, asyncio.Lock()):
                target_config: _mcp.McpServerConfig = await asyncio.to_thread(
                    _mcp.load_server_config_override, self.config_path, self._home_dir, name, self._configs[name]
                )
                try:
                    new_rt: _ServerRuntime = await self._connect_server(target_config, effective_timeout)
                except Exception as exc:
                    raise ToolError(sanitize_diagnostic(f"MCP 服务 [{name}] 重连失败: {type(exc).__name__}: {exc}")) from None
                try:
                    candidate = self._build_candidate_snapshot({name: new_rt})
                except ValueError as exc:
                    await new_rt.aclose()
                    raise ToolError(sanitize_diagnostic(f"MCP 服务 [{name}] 重连失败: {exc}")) from None

                old_rt: _ServerRuntime | None = self._runtimes.get(name)
                self._configs[name], self._runtimes[name], self._snapshot = target_config, new_rt, candidate
                self._server_errors.pop(name, None)
                if old_rt is not None:
                    self._schedule_retire(name, old_rt)
                return [s.model_copy(deep=True) for s in new_rt.schemas]

        return self._submit(_async_reconnect(), timeout=effective_timeout * 2.0 + 1.0)

    def close(self, *, timeout: float | None = None) -> None:
        """幂等关闭后台事件循环线程并释放全部 MCP 连接，避免阻塞 __del__。"""
        effective_timeout: float = _mcp.resolve_timeout(timeout, self._close_timeout)
        with self._state_lock:
            self._closed, self._accepting = True, False
            loop, shutdown_future, thread = self.loop, self.shutdown_future, self.thread
        if loop is not None and shutdown_future is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda: shutdown_future.set_result(None) if not shutdown_future.done() else None)
        if thread is not None and thread is not current_thread():
            thread.join(timeout=effective_timeout)
        self._snapshot = _mcp.EMPTY_SNAPSHOT
