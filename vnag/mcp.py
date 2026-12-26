"""
MCP 客户端桥接管理器，基于官方 mcp SDK 并在单一后台线程运行 asyncio 事件循环。

本模块是框架内唯一的 asyncio 异步岛，对外全部暴露纯同步接口；
初读建议先看 McpManager 公开方法与 ToolSnapshot 无锁快照，再看 _run_loop 与 _connect_server 生命周期管理。
"""

import asyncio
from collections.abc import Callable, Coroutine, Mapping, Sequence
from concurrent.futures import CancelledError as FutureCancelledError, Future, TimeoutError as FutureTimeoutError
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from datetime import timedelta
import json
import math
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
import time
from typing import Any, Final, Literal, Self
from urllib.parse import urlparse

from .gateway import sanitize_diagnostic
from .object import ToolError, ToolSchema
from .utility import load_json

# 默认超时、分页上限与传输协议别名
DEFAULT_START_TIMEOUT_SECONDS: Final[float] = 30.0  # 服务启动与重连默认超时
DEFAULT_CALL_TIMEOUT_SECONDS: Final[float] = 60.0  # 单次工具调用默认超时
DEFAULT_CLOSE_TIMEOUT_SECONDS: Final[float] = 10.0  # 关闭阶段等待后台线程退出超时
_SUBMIT_POLL_INTERVAL_SECONDS: Final[float] = 0.05  # 协作取消短超时轮询间隔
MAX_TOOL_LIST_PAGES: Final[int] = 100  # tools/list 最大分页次数上限

McpTransport = Literal["stdio", "streamable_http", "sse"]

_TRANSPORT_ALIASES: Final[dict[str, McpTransport]] = {
    "stdio": "stdio",
    "sse": "sse",
    "http": "streamable_http",
    "streamable-http": "streamable_http",
    "streamable_http": "streamable_http",
    "streamablehttp": "streamable_http",
}


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """单个 MCP 服务器的标准化连接配置。"""

    name: str
    transport: McpTransport

    # stdio 本地子进程传输配置
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] | None = None
    cwd: str | None = None

    # 远程 Streamable HTTP / SSE 传输配置
    url: str = ""
    headers: dict[str, str] | None = None
    timeout: float | None = None  # 连接/请求基础超时（秒）
    sse_read_timeout: float | None = None  # SSE/流式读超时（秒）


@dataclass(frozen=True, slots=True)
class McpSdk:
    """延迟导入的官方 MCP SDK 组件集合。"""

    client_session: Any
    stdio_server_parameters: Any
    stdio_client: Any
    sse_client: Any
    streamable_http_client: Any


@dataclass(frozen=True, slots=True)
class ToolSnapshot:
    """整表替换式 MCP 工具路由快照，供并发读线程无锁读取。"""

    schemas: dict[str, ToolSchema]  # 暴露名（server_tool）-> ToolSchema
    routes: dict[str, tuple[str, str]]  # 暴露名 -> (server_name, raw_tool_name)
    aliases: dict[str, tuple[str, str]]  # 无冲突原始工具名 -> (server_name, raw_tool_name)
    active_servers: frozenset[str]  # 当前已连接并纳入快照的服务名集合
    ambiguous_aliases: frozenset[str]  # 多服务重名而禁用的原始工具名集合


EMPTY_SNAPSHOT: Final[ToolSnapshot] = ToolSnapshot(
    schemas={}, routes={}, aliases={}, active_servers=frozenset(), ambiguous_aliases=frozenset()
)


@dataclass(slots=True)
class _ServerRuntime:
    """单个活跃 MCP 服务器的运行态会话、在途计数与专属生命周期任务。"""

    session: Any  # 官方 SDK ClientSession 实例
    schemas: tuple[ToolSchema, ...]  # 当前服务对外暴露的工具 Schema 元组
    raw_names: tuple[str, ...]  # 与 schemas 一一对应的原始工具名元组
    stop_event: asyncio.Event  # 通知 Owner Task 退出上下文栈的事件
    owner_task: asyncio.Task[None]  # 独占打开与关闭该连接上下文栈的任务

    in_flight: int = 0  # 当前在途工具调用计数（仅后台循环线程读写）
    retired: bool = False  # 重连替换后标记为待排空退场
    drained_event: asyncio.Event = field(default_factory=asyncio.Event)  # 退场连接在途调用归零时触发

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


class McpManager:
    """MCP 管理器：通过官方 mcp SDK 维护外部 MCP 会话并提供纯同步调用接口。"""

    config_path: str = "mcp_config.json"

    def __init__(
        self,
        *,
        home_dir: str | Path | None = None,
        configs: Mapping[str, McpServerConfig] | None = None,
        start_timeout: float = DEFAULT_START_TIMEOUT_SECONDS,
        call_timeout: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        close_timeout: float = DEFAULT_CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        """初始化 MCP 管理器；传入 configs 时直接内存注入（不读磁盘），仅配置非空时启动后台循环线程。"""
        # 1. 基础路径与超时配置
        self._home_dir: str | Path | None = home_dir
        self._in_memory_configs: bool = configs is not None
        self._start_timeout: float = _validate_timeout(start_timeout, "start_timeout")
        self._call_timeout: float = _validate_timeout(call_timeout, "call_timeout")
        self._close_timeout: float = _validate_timeout(close_timeout, "close_timeout")

        # 2. 跨线程生命周期状态（由 _state_lock 保护）
        self._state_lock: Lock = Lock()
        self._closed: bool = False
        self._accepting: bool = False
        self._sdk: McpSdk | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: Thread | None = None
        self.shutdown_future: asyncio.Future[None] | None = None
        self.started_event: Event = Event()
        self._startup_error: BaseException | None = None

        # 3. 后台事件循环独占运行态（_snapshot/_server_errors 整表替换供无锁读取）
        self._configs: dict[str, McpServerConfig] = (
            dict(configs)
            if configs is not None
            else parse_mcp_config(load_json(self.config_path, home_dir=self._home_dir))
        )
        self._runtimes: dict[str, _ServerRuntime] = {}
        self._server_errors: dict[str, str] = {}
        self._reconnect_locks: dict[str, asyncio.Lock] = {}
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._retiring_tasks: set[asyncio.Task[Any]] = set()
        self._snapshot: ToolSnapshot = EMPTY_SNAPSHOT

        # 4. 仅当存在配置项时按需加载 SDK 并启动后台循环线程
        if self._configs:
            self._sdk = import_mcp_sdk()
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

    def list_servers(self) -> list[str]:
        """返回已配置的 MCP 服务器名称列表。"""
        return list(self._configs.keys())

    def get_server_errors(self) -> dict[str, str]:
        """返回各 MCP 服务器最近一次启动或连接错误摘要快照。"""
        return dict(self._server_errors)

    def wait_until_ready(self, *, timeout: float | None = None) -> bool:
        """等待初始 MCP 连接阶段完成，返回是否在超时前就绪且无致命启动异常。"""
        if not self._configs:
            return not self._closed
        if self._closed:
            return False
        effective_timeout: float = _resolve_timeout(timeout, self._start_timeout)
        ready: bool = self.started_event.wait(timeout=effective_timeout)
        return ready and not self._closed and self._startup_error is None

    def list_tools(self) -> list[ToolSchema]:
        """返回当前所有已就绪 MCP 服务的工具 Schema 快照；慢服务超时时仍保留健康服务目录。"""
        if not self._configs or self._closed:
            return []
        self.started_event.wait(timeout=self._start_timeout)
        return [] if self._closed else [schema.model_copy(deep=True) for schema in self._snapshot.schemas.values()]

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
        exact_only: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> str:
        """执行指定 MCP 工具；未就绪、超时、中止、服务端标错或调用异常时抛出脱敏 ToolError。"""
        self._ensure_ready(f"执行工具 [{tool_name}]", cancel_check=cancel_check)
        effective_timeout: float = _resolve_timeout(timeout, self._call_timeout)

        async def _run() -> str:
            # 将路由解析、runtime 选取与在途计数置于同一无 await 临界区，消除与重连换表的竞态窗口
            server_name, raw_tool_name = resolve_tool_route(
                self._snapshot, list(self._configs.keys()), tool_name, exact_only=exact_only
            )
            runtime: _ServerRuntime | None = self._runtimes.get(server_name)
            if runtime is None:
                err: str = self._server_errors.get(server_name, "")
                raise ToolError(sanitize_diagnostic(f"MCP 服务 [{server_name}] 未连接{f': {err}' if err else ''}"))

            runtime.in_flight += 1
            try:
                result: Any = await asyncio.wait_for(
                    runtime.session.call_tool(
                        raw_tool_name,
                        arguments,
                        read_timeout_seconds=timedelta(seconds=effective_timeout),
                    ),
                    timeout=effective_timeout,
                )
            except TimeoutError:
                raise ToolError(f"MCP 工具 [{tool_name}] 执行超时（>{effective_timeout:g}s）") from None
            except ToolError:
                raise
            except Exception as exc:
                failure: str = sanitize_diagnostic(f"MCP 工具 [{tool_name}] 执行失败: {type(exc).__name__}: {exc}")
                raise ToolError(failure) from None
            finally:
                runtime.in_flight -= 1
                if runtime.retired and runtime.in_flight == 0:  # 旧连接最后一笔在途调用结束后通知排空完成
                    runtime.drained_event.set()

            formatted: str = format_mcp_tool_result(result)
            if is_mcp_tool_error(result):
                raise ToolError(sanitize_diagnostic(f"MCP 工具 [{tool_name}] 执行失败: {formatted}"))
            return formatted

        return self._submit(
            _run(),
            timeout=effective_timeout + 1.0,  # 外层多留 1s，让循环内优先返回精准超时诊断
            cancel_check=cancel_check,
            action=f"MCP 工具 [{tool_name}]",
        )

    def reconnect_server(
        self,
        name: str,
        *,
        timeout: float | None = None,
        validate_schemas: Callable[[Sequence[ToolSchema]], None] | None = None,
        on_commit: Callable[[Sequence[ToolSchema]], None] | None = None,
    ) -> list[ToolSchema]:
        """重连单个已配置 MCP 服务并在切换前执行目录校验后原子替换；失败保持旧连接与旧目录不变。"""
        if self._closed:
            raise ToolError(f"MCP 客户端已关闭，无法重连服务 [{name}]")
        if name not in self._configs:
            raise ValueError(f"MCP 服务 [{name}] 未配置")
        self._ensure_ready(f"重连服务 [{name}]")
        effective_timeout: float = _resolve_timeout(timeout, self._start_timeout)
        submit_timeout: float = effective_timeout * 2.0 + 1.0
        committed: bool = False
        timed_out: bool = False

        def _claim_timeout() -> bool:
            nonlocal timed_out
            with self._state_lock:
                if committed:
                    return False
                timed_out = True
                return True

        async def _run() -> list[ToolSchema]:
            nonlocal committed
            async with self._reconnect_locks.setdefault(name, asyncio.Lock()):
                target_config: McpServerConfig = (
                    self._configs[name]
                    if self._in_memory_configs
                    else await asyncio.to_thread(
                        _load_server_config, self.config_path, self._home_dir, name, self._configs[name]
                    )
                )
                try:
                    new_runtime: _ServerRuntime = await self._connect_server(target_config, effective_timeout)
                except Exception as exc:
                    raise ToolError(sanitize_diagnostic(f"MCP 服务 [{name}] 重连失败: {type(exc).__name__}: {exc}")) from None

                try:
                    try:
                        candidate: ToolSnapshot = self._build_candidate_snapshot({name: new_runtime})
                    except ValueError as exc:
                        raise ToolError(sanitize_diagnostic(f"MCP 服务 [{name}] 重连失败: {exc}")) from None

                    candidate_schemas = tuple(schema.model_copy(deep=True) for schema in candidate.schemas.values())
                    if validate_schemas is not None:
                        validate_schemas(candidate_schemas)

                    # 锁内单胜者提交门禁：确保关闭、超时与发布严格互斥，避免超时或关闭后迟到发布
                    with self._state_lock:
                        if self._closed or timed_out:
                            raise ToolError(
                                f"MCP 客户端已关闭，无法重连服务 [{name}]" if self._closed else f"MCP 操作超时（>{submit_timeout:g}s）"
                            )
                        if on_commit is not None:
                            on_commit(candidate_schemas)
                        committed = True
                        old_runtime: _ServerRuntime | None = self._runtimes.get(name)
                        self._configs[name], self._runtimes[name], self._snapshot = target_config, new_runtime, candidate
                        self._clear_server_error(name)
                except BaseException as exc:
                    if cleanup_err := await self._close_candidate(name, new_runtime):
                        exc.add_note(f"候选连接清理异常: {cleanup_err}")
                    raise

                if old_runtime is not None:
                    self._schedule_retire(name, old_runtime)
                return [schema.model_copy(deep=True) for schema in new_runtime.schemas]

        return self._submit(_run(), timeout=submit_timeout, on_timeout=_claim_timeout)

    def close(self, *, timeout: float | None = None) -> None:
        """幂等关闭后台事件循环线程并释放全部 MCP 连接，避免阻塞 __del__。"""
        effective_timeout: float = _resolve_timeout(timeout, self._close_timeout)
        with self._state_lock:
            self._closed, self._accepting = True, False
            loop, shutdown_future, thread = self.loop, self.shutdown_future, self.thread

        # 释放状态锁后再唤醒事件循环与等待后台线程退出，严禁持锁 join
        if loop is not None and shutdown_future is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    lambda: shutdown_future.set_result(None) if not shutdown_future.done() else None
                )
        if thread is not None and thread is not current_thread():
            thread.join(timeout=effective_timeout)
        self._snapshot = EMPTY_SNAPSHOT

    def _set_server_error(self, name: str, message: str) -> None:
        """整表替换错误摘要字典，确保跨线程无锁读取不触发迭代冲突。"""
        self._server_errors = {**self._server_errors, name: message}

    def _clear_server_error(self, name: str) -> None:
        """从错误摘要字典中移除已恢复的服务条目。"""
        if name in self._server_errors:
            self._server_errors = {key: value for key, value in self._server_errors.items() if key != name}

    def _run_loop(self) -> None:
        """在单一后台线程运行独立 asyncio 事件循环，确保初始化、运行与退场全路径安全收敛。"""
        # 1. 初始化后台线程专属事件循环与关闭信号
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
                    startup_task = asyncio.create_task(self._startup_servers(), name="vnag-mcp-startup")

                    def _cancel_startup(_: asyncio.Future[None]) -> None:
                        startup_task.cancel()

                    # 启动阶段遇外部 close() 时立即取消连接任务，避免 close() 苦等完整 start_timeout
                    shutdown_future.add_done_callback(_cancel_startup)
                    try:
                        if self._closed or shutdown_future.done():
                            startup_task.cancel()
                        await startup_task
                    finally:
                        shutdown_future.remove_done_callback(_cancel_startup)
            except asyncio.CancelledError:
                if not self._closed:
                    raise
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

            runtimes, self._snapshot = list(self._runtimes.values()), EMPTY_SNAPSHOT
            self._runtimes.clear()
            if runtimes:
                await asyncio.gather(*(runtime.aclose() for runtime in runtimes), return_exceptions=True)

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

    async def _connect_server(self, config: McpServerConfig, timeout: float) -> _ServerRuntime:
        """在专属 Owner Task 中建立单个 MCP 连接并预检工具目录，确保进入与退出同任务。"""
        if self._sdk is None:
            raise ToolError("官方 mcp SDK 未加载")

        sdk: McpSdk = self._sdk
        ready: asyncio.Future[tuple[Any, tuple[ToolSchema, ...], tuple[str, ...]]] = asyncio.get_running_loop().create_future()
        stop_event: asyncio.Event = asyncio.Event()
        cleaning_up: bool = False  # 进入清理阶段后不再重复 cancel，避免打断 stack.aclose()

        # anyio/mcp 传输上下文要求在同一 Task 内 enter 与 exit，故由专属 Owner Task 托管 AsyncExitStack
        async def _owner() -> None:
            nonlocal cleaning_up
            stack: AsyncExitStack = AsyncExitStack()
            try:
                session: Any = await _open_mcp_session(stack, config, sdk)
                schemas, raw_names = build_server_schemas(config.name, await _list_session_tools(session))
            except BaseException as exc:
                cleaning_up = True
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
                cleaning_up = True
                await stack.aclose()

        owner_task: asyncio.Task[None] = asyncio.create_task(_owner(), name=f"vnag-mcp-{config.name}")
        try:
            session, schemas, raw_names = await asyncio.wait_for(asyncio.shield(ready), timeout=timeout)
            return _ServerRuntime(session, schemas, raw_names, stop_event, owner_task)
        except BaseException:
            stop_event.set()
            if not ready.done() and not cleaning_up:
                owner_task.cancel()
            with suppress(BaseException):
                await owner_task
            # 显式消费已完成 Future 的异常，避免触发 asyncio 未检索异常告警
            if ready.done() and not ready.cancelled():
                with suppress(BaseException):
                    ready.exception()
            else:
                ready.cancel()
            raise

    def _build_candidate_snapshot(self, overrides: dict[str, _ServerRuntime] | None = None) -> ToolSnapshot:
        """基于当前运行态（可选覆盖项）构造候选工具快照并校验无暴露名冲突。"""
        merged: dict[str, _ServerRuntime] = {**self._runtimes, **(overrides or {})}
        return build_tool_snapshot({name: (runtime.schemas, runtime.raw_names) for name, runtime in merged.items()})

    async def _close_candidate(self, name: str, runtime: _ServerRuntime) -> str | None:
        """在受追踪的独立退场任务中关闭未提交的候选连接，隔离调用方取消以确保清理完成。"""
        task: asyncio.Task[str | None] = asyncio.create_task(runtime.aclose(), name=f"vnag-mcp-cleanup-{name}")
        self._retiring_tasks.add(task)
        task.add_done_callback(self._retiring_tasks.discard)
        return await asyncio.shield(task)

    def _schedule_retire(self, name: str, runtime: _ServerRuntime) -> None:
        """异步等待旧连接在途工具调用自然排空后关闭其 Owner Task，不阻塞重连提交点。"""
        runtime.retired = True

        async def _drain_and_close() -> None:
            if runtime.in_flight > 0:
                await runtime.drained_event.wait()
            if (close_err := await runtime.aclose()) and name not in self._server_errors:
                self._set_server_error(name, f"旧连接关闭异常: {close_err}")

        task: asyncio.Task[None] = asyncio.create_task(_drain_and_close(), name=f"vnag-mcp-retire-{name}")
        self._retiring_tasks.add(task)
        task.add_done_callback(self._retiring_tasks.discard)

    async def _startup_servers(self) -> None:  # noqa: C901
        """并发连接全部配置的服务；增量发布健康快照，暴露名冲突按配置顺序确定性裁决。"""
        config_order: dict[str, int] = {server_name: idx for idx, server_name in enumerate(self._configs)}

        async def _try_connect(name: str, config: McpServerConfig) -> None:
            try:
                runtime: _ServerRuntime = await self._connect_server(config, self._start_timeout)
            except asyncio.CancelledError as exc:
                if self._closed:  # 外部主动关闭触发的取消须向上传播以快速结束启动
                    raise
                self._set_server_error(name, sanitize_diagnostic(f"CancelledError: {exc}"))
                return
            except Exception as exc:
                self._set_server_error(name, sanitize_diagnostic(f"{type(exc).__name__}: {exc}"))
                return

            if self._closed:
                await runtime.aclose()
                return

            try:
                candidate: ToolSnapshot = self._build_candidate_snapshot({name: runtime})
            except ValueError as exc:
                # 暴露名冲突时按 mcp_config.json 配置顺序裁决，避免并发连接完成竞态改变最终路由
                incoming_names: set[str] = {schema.name for schema in runtime.schemas}
                colliding_servers: list[str] = [
                    other_name
                    for other_name, other_runtime in self._runtimes.items()
                    if any(schema.name in incoming_names for schema in other_runtime.schemas)
                ]
                my_rank: int = config_order.get(name, len(config_order))
                if not colliding_servers or any(config_order.get(other, -1) <= my_rank for other in colliding_servers):
                    await runtime.aclose()
                    self._set_server_error(name, sanitize_diagnostic(str(exc)))
                    return

                evicted: list[tuple[str, _ServerRuntime]] = [
                    (other_name, self._runtimes.pop(other_name)) for other_name in colliding_servers
                ]
                try:
                    candidate = self._build_candidate_snapshot({name: runtime})
                except ValueError as retry_exc:
                    for other_name, other_runtime in evicted:
                        self._runtimes[other_name] = other_runtime
                    await runtime.aclose()
                    self._set_server_error(name, sanitize_diagnostic(str(retry_exc)))
                    return

                self._runtimes[name], self._snapshot = runtime, candidate
                self._clear_server_error(name)
                for other_name, other_runtime in evicted:
                    self._set_server_error(other_name, sanitize_diagnostic(str(exc)))
                    self._schedule_retire(other_name, other_runtime)
                return

            self._runtimes[name], self._snapshot = runtime, candidate
            self._clear_server_error(name)

        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(_try_connect(server_name, server_config), name=f"vnag-mcp-start-{server_name}")
            for server_name, server_config in self._configs.items()
        ]
        if not tasks:
            return
        try:
            results: list[object] = await asyncio.gather(*tasks, return_exceptions=True)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for result in results:
            if isinstance(result, BaseException):
                raise result

    def _ensure_ready(self, action: str, *, cancel_check: Callable[[], bool] | None = None) -> None:
        """校验管理器处于已配置、未关闭且已完成启动的状态，启动等待期同步感知外部取消信号。"""
        if self._closed:
            raise ToolError(f"MCP 客户端已关闭，无法{action}")
        if not self._configs:
            raise ToolError(f"MCP 客户端未初始化，无法{action}")
        if cancel_check is None:
            if not self.started_event.wait(timeout=self._start_timeout):
                raise ToolError(f"MCP 服务启动超时（>{self._start_timeout:g}s），无法{action}")
            return

        deadline: float = time.monotonic() + self._start_timeout
        while not self.started_event.is_set():
            if cancel_check():
                raise ToolError(f"MCP {action}已中止，未执行")
            remaining: float = deadline - time.monotonic()
            if remaining <= 0.0:
                raise ToolError(f"MCP 服务启动超时（>{self._start_timeout:g}s），无法{action}")
            self.started_event.wait(timeout=min(remaining, _SUBMIT_POLL_INTERVAL_SECONDS))

    def _submit[T](  # noqa: C901
        self,
        coro: Coroutine[Any, Any, T],
        timeout: float,
        *,
        on_timeout: Callable[[], bool] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        action: str = "MCP 操作",
    ) -> T:
        """向后台事件循环提交受追踪协程；提供 cancel_check 时以短超时轮询实现协作取消。"""
        if cancel_check is not None:
            try:
                cancelled_before: bool = cancel_check()
            except BaseException:
                coro.close()
                raise
            if cancelled_before:
                coro.close()
                raise ToolError(f"{action}已中止，未执行")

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
                coro.close()  # 主动关闭未调度协程，避免触发 coroutine was never awaited 告警
                raise ToolError("MCP 客户端未运行或已关闭")
            wrapped: Coroutine[Any, Any, T] = _tracked()
            try:
                future: Future[T] = asyncio.run_coroutine_threadsafe(wrapped, self.loop)
            except RuntimeError:
                wrapped.close()
                coro.close()
                raise ToolError("MCP 后台事件循环不可用") from None

        try:
            if cancel_check is None:
                return future.result(timeout=timeout)
            deadline: float = time.monotonic() + timeout
            while True:
                try:
                    is_cancelled: bool = cancel_check()
                except BaseException:
                    future.cancel()
                    raise
                if is_cancelled:
                    # 若任务在检测到取消的瞬间已刚好完成，优先返回已知结果或原异常，避免误报结果未知
                    if not future.cancel() and future.done() and not future.cancelled():
                        return future.result()
                    raise ToolError(f"{action}在执行过程中被中止，执行结果未知")
                remaining: float = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise FutureTimeoutError()
                try:
                    return future.result(timeout=min(remaining, _SUBMIT_POLL_INTERVAL_SECONDS))
                except FutureTimeoutError:
                    continue
        except FutureTimeoutError:
            if on_timeout is not None and not on_timeout():
                return future.result(timeout=1.0)
            future.cancel()
            raise ToolError(f"{action}超时（>{timeout:g}s）") from None
        except (FutureCancelledError, asyncio.CancelledError):
            raise ToolError("MCP 操作因客户端关闭而取消") from None


def parse_mcp_config(config_data: Any) -> dict[str, McpServerConfig]:
    """解析标准 mcp_config.json 字典为标准化服务器配置映射；空字典返回空映射。"""
    if not isinstance(config_data, dict):
        raise ValueError("mcp_config.json 顶层必须为 JSON 对象")
    if not config_data:
        return {}

    raw_servers: Any = config_data.get("mcpServers")
    if raw_servers is None:
        raise ValueError("mcp_config.json 缺少 mcpServers 字段")
    if not isinstance(raw_servers, dict):
        raise ValueError("mcp_config.json 的 mcpServers 必须为 JSON 对象")

    configs: dict[str, McpServerConfig] = {}
    for raw_name, entry in raw_servers.items():
        config: McpServerConfig = _parse_server_config(raw_name, entry)
        configs[config.name] = config
    return configs


def import_mcp_sdk() -> McpSdk:
    """按需延迟导入官方 mcp SDK 客户端组件；缺失时给出明确安装指引。"""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamable_http_client
    except ModuleNotFoundError as exc:
        missing_root: str = (exc.name or "").split(".", 1)[0]
        if missing_root == "mcp":
            raise ImportError("使用 MCP 服务需要安装可选依赖 mcp，请运行: pip install vnag[mcp]") from exc
        raise

    return McpSdk(
        client_session=ClientSession,
        stdio_server_parameters=StdioServerParameters,
        stdio_client=stdio_client,
        sse_client=sse_client,
        streamable_http_client=streamable_http_client,
    )


def is_mcp_tool_error(result: Any) -> bool:
    """判断 MCP CallToolResult 是否标记了服务端执行错误。"""
    return bool(getattr(result, "isError", False) or getattr(result, "is_error", False))


def format_mcp_tool_result(result: Any) -> str:
    """将官方 MCP CallToolResult 或兼容结果对象格式化为可读文本，无文本时保留结构化结果。"""
    if isinstance(result, str):
        return result

    content: Any = getattr(result, "content", None)
    structured: Any = getattr(result, "structuredContent", None)
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        placeholder_parts: list[str] = []
        for item in content:
            text: Any = getattr(item, "text", None)
            if isinstance(text, str):
                text_parts.append(text)
                continue

            item_type: Any = getattr(item, "type", None)
            match item_type:
                case "resource":
                    resource: Any = getattr(item, "resource", None)
                    res_text: Any = getattr(resource, "text", None)
                    if isinstance(res_text, str):
                        text_parts.append(res_text)
                    else:
                        placeholder_parts.append(f"[resource: {getattr(resource, 'uri', '')}]")
                case "image" | "audio":
                    placeholder_parts.append(f"[{item_type}: {getattr(item, 'mimeType', '')}]")
                case "resource_link":
                    placeholder_parts.append(f"[resource_link: {getattr(item, 'uri', '')}]")
                case _:
                    text_parts.append(str(item))

        if text_parts:
            return "\n".join(text_parts + placeholder_parts)
        if structured is not None:
            structured_text: str = json.dumps(structured, ensure_ascii=False)
            return "\n".join([*placeholder_parts, structured_text]) if placeholder_parts else structured_text
        return "\n".join(placeholder_parts)

    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return sanitize_diagnostic(str(result))


_SCHEMA_VALUE_KEYS: Final[frozenset[str]] = frozenset({
    "items", "additionalProperties", "not", "if", "then", "else", "contains",
    "unevaluatedProperties", "unevaluatedItems", "propertyNames",
})
_SCHEMA_MAP_KEYS: Final[frozenset[str]] = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
_SCHEMA_LIST_KEYS: Final[frozenset[str]] = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})


def _canonicalize_schema(value: Any, *, in_schema: bool = True) -> Any:
    """递归按字典键序规整 MCP inputSchema；仅在 Schema 关键字位置排序字符串型 required，绝不改写 const/enum/default 数据数组。"""
    if isinstance(value, list):
        return [_canonicalize_schema(item, in_schema=False) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key in sorted(value, key=str):
        item: Any = value[key]
        if not in_schema:
            result[key] = _canonicalize_schema(item, in_schema=False)
        elif key == "required" and isinstance(item, list) and all(isinstance(x, str) for x in item):
            result[key] = sorted(item)
        elif key == "dependentRequired" and isinstance(item, dict):
            result[key] = {
                k: sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else _canonicalize_schema(v, in_schema=False)
                for k, v in sorted(item.items(), key=lambda pair: str(pair[0]))
            }
        elif key in _SCHEMA_MAP_KEYS and isinstance(item, dict):
            result[key] = {k: _canonicalize_schema(v, in_schema=True) for k, v in sorted(item.items(), key=lambda pair: str(pair[0]))}
        elif key in _SCHEMA_VALUE_KEYS:
            result[key] = _canonicalize_schema(item, in_schema=True)
        elif key in _SCHEMA_LIST_KEYS and isinstance(item, list):
            result[key] = [_canonicalize_schema(sub, in_schema=True) for sub in item]
        else:
            result[key] = _canonicalize_schema(item, in_schema=False)
    return result


def build_server_schemas(server_name: str, mcp_tools: list[Any]) -> tuple[tuple[ToolSchema, ...], tuple[str, ...]]:
    """将单个 MCP 服务返回的原始工具列表转换为按工具名排序、Schema 键序规整的带服务前缀 ToolSchema 与原始名元组。"""
    pairs: list[tuple[ToolSchema, str]] = []
    for mcp_tool in mcp_tools:
        raw_name: str = str(mcp_tool.name)
        raw_schema: Any = getattr(mcp_tool, "inputSchema", None) or {"type": "object", "properties": {}}
        pairs.append((
            ToolSchema(
                name=f"{server_name}_{raw_name}",
                description=mcp_tool.description or "",
                parameters=_canonicalize_schema(raw_schema),
            ),
            raw_name,
        ))
    pairs.sort(key=lambda item: item[0].name)
    return tuple(schema for schema, _ in pairs), tuple(raw_name for _, raw_name in pairs)


def build_tool_snapshot(server_tools: dict[str, tuple[tuple[ToolSchema, ...], tuple[str, ...]]]) -> ToolSnapshot:
    """根据活跃服务工具清单按确定顺序构建整表替换快照；发现重复暴露名时显式抛出 ValueError。"""
    schemas: dict[str, ToolSchema] = {}
    routes: dict[str, tuple[str, str]] = {}
    raw_candidates: dict[str, list[tuple[str, str]]] = {}

    for server_name in sorted(server_tools):
        server_schemas, raw_names = server_tools[server_name]
        for schema, raw_name in sorted(
            zip(server_schemas, raw_names, strict=True),
            key=lambda item: item[0].name,
        ):
            if schema.name in routes:
                prev_server, _ = routes[schema.name]
                raise ValueError(f"MCP 工具暴露名 [{schema.name}] 冲突：同时来自服务 [{prev_server}] 与 [{server_name}]")
            schemas[schema.name] = schema
            routes[schema.name] = (server_name, raw_name)
            raw_candidates.setdefault(raw_name, []).append((server_name, raw_name))

    aliases: dict[str, tuple[str, str]] = {}
    ambiguous: set[str] = set()
    for raw_name, targets in raw_candidates.items():
        if raw_name in routes:  # 原始名已与完整暴露名重名时不注册为短别名
            continue
        if len(targets) == 1:
            aliases[raw_name] = targets[0]
        else:
            ambiguous.add(raw_name)

    return ToolSnapshot(
        schemas=schemas,
        routes=routes,
        aliases=aliases,
        active_servers=frozenset(server_tools.keys()),
        ambiguous_aliases=frozenset(ambiguous),
    )


def resolve_tool_route(
    snapshot: ToolSnapshot, server_names: list[str], tool_name: str, *, exact_only: bool = False
) -> tuple[str, str]:
    """将调用工具名解析为 (server_name, raw_tool_name)；exact_only 仅允许精确命中完整暴露名。"""
    if tool_name in snapshot.routes:
        return snapshot.routes[tool_name]
    if exact_only:
        raise ToolError(f"未找到 MCP 工具 [{tool_name}]")
    if tool_name in snapshot.aliases:
        return snapshot.aliases[tool_name]

    if tool_name in snapshot.ambiguous_aliases:
        raise ToolError(f"MCP 工具别名 [{tool_name}] 存在多服务歧义，请使用带服务前缀的完整工具名")

    # 仅对当前未连接的配置服务按最长服务名严格 removeprefix 回退，以便输出明确未连接诊断
    disconnected: list[str] = [name for name in server_names if name not in snapshot.active_servers]
    for server_name in sorted(disconnected, key=len, reverse=True):
        prefix: str = f"{server_name}_"
        if tool_name.startswith(prefix) and (raw_name := tool_name.removeprefix(prefix)):
            return server_name, raw_name

    if len(server_names) == 1 and server_names[0] not in snapshot.active_servers:  # 单服务未连上时直接路由以输出断连诊断
        return server_names[0], tool_name

    raise ToolError(f"未找到 MCP 工具 [{tool_name}]")


def build_http_client(config: McpServerConfig) -> Any:
    """按需延迟导入 httpx 并构造 Streamable HTTP 客户端，保留 SDK 默认 300s 读超时语义。"""
    if config.headers is None and config.timeout is None and config.sse_read_timeout is None:
        return None
    import httpx

    base_timeout: float = config.timeout if config.timeout is not None else 30.0
    read_timeout: float = config.sse_read_timeout if config.sse_read_timeout is not None else 300.0
    return httpx.AsyncClient(
        headers=config.headers,
        timeout=httpx.Timeout(base_timeout, read=read_timeout),
        follow_redirects=True,
    )


def _validate_timeout(value: Any, name: str) -> float:
    """校验超时参数为有限正数并返回 float。"""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} 必须为正数，实际为 {type(value).__name__}")
    result: float = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} 必须为有限正数，实际为 {value!r}")
    return result


def _resolve_timeout(timeout: float | None, default: float) -> float:
    """解析可选超时参数：未指定时返回默认值，指定时校验为有限正数。"""
    return default if timeout is None else _validate_timeout(timeout, "timeout")


def _parse_optional_timeout(entry: dict[str, Any], field_name: str, server_name: str) -> float | None:
    """校验配置字典中的可选超时字段。"""
    raw: Any = entry.get(field_name)
    return None if raw is None else _validate_timeout(raw, f"MCP[{server_name}].{field_name}")


def _validate_str_dict(value: Any, field_name: str, server_name: str) -> dict[str, str] | None:
    """校验可选字符串字典字段并返回浅拷贝。"""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"MCP 服务 [{server_name}] 的 {field_name} 必须为对象")
    cleaned: dict[str, str] = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not isinstance(entry, str):
            raise ValueError(f"MCP 服务 [{server_name}] 的 {field_name} 键值必须为字符串")
        cleaned[key] = entry
    return cleaned


def _resolve_transport(server_name: str, entry: dict[str, Any]) -> McpTransport:
    """根据显式 transport/type 字段或 command/url 推导 MCP 传输协议。"""
    raw_transport: Any = entry.get("transport") if "transport" in entry else entry.get("type")
    if raw_transport is not None:
        if not isinstance(raw_transport, str):
            raise ValueError(f"MCP 服务 [{server_name}] 的 transport 必须为字符串")
        normalized: McpTransport | None = _TRANSPORT_ALIASES.get(raw_transport.strip().lower())
        if normalized is None:
            raise ValueError(f"MCP 服务 [{server_name}] 使用了不支持的传输协议: {raw_transport!r}")
        return normalized

    if entry.get("command") is not None:
        return "stdio"
    if entry.get("url") is not None:
        raw_url: Any = entry["url"]
        if isinstance(raw_url, str) and urlparse(raw_url).path.rstrip("/").endswith("/sse"):
            return "sse"
        return "streamable_http"

    raise ValueError(f"MCP 服务 [{server_name}] 缺少 command 或 url 配置")


def _parse_server_config(raw_name: Any, entry: Any) -> McpServerConfig:
    """解析并校验单个 MCP 服务器配置项。"""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("MCP 服务名称必须为非空字符串")
    server_name: str = raw_name.strip()
    if not isinstance(entry, dict):
        raise ValueError(f"MCP 服务 [{server_name}] 配置必须为 JSON 对象")

    transport: McpTransport = _resolve_transport(server_name, entry)
    if transport == "stdio":
        command: Any = entry.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"MCP stdio 服务 [{server_name}] 缺少有效的 command")

        raw_args: Any = entry.get("args", [])
        if not isinstance(raw_args, list) or not all(isinstance(arg, str) for arg in raw_args):
            raise ValueError(f"MCP stdio 服务 [{server_name}] 的 args 必须为字符串列表")
        env: dict[str, str] | None = _validate_str_dict(entry.get("env"), "env", server_name)
        cwd: Any = entry.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError(f"MCP stdio 服务 [{server_name}] 的 cwd 必须为字符串")

        return McpServerConfig(name=server_name, transport="stdio", command=command, args=tuple(raw_args), env=env, cwd=cwd)

    url: Any = entry.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"MCP 远程服务 [{server_name}] 缺少有效的 url")
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"MCP 远程服务 [{server_name}] 的 url 必须为合法 http/https 地址")

    return McpServerConfig(
        name=server_name,
        transport=transport,
        url=url,
        headers=_validate_str_dict(entry.get("headers"), "headers", server_name),
        timeout=_parse_optional_timeout(entry, "timeout", server_name),
        sse_read_timeout=_parse_optional_timeout(entry, "sse_read_timeout", server_name),
    )


def _load_server_config(
    config_path: str,
    home_dir: str | Path | None,
    server_name: str,
    fallback: McpServerConfig,
) -> McpServerConfig:
    """重连前仅解析磁盘 mcp_config.json 中目标服务条目；其他服务配置错误不阻断当前服务。"""
    try:
        disk_data: Any = load_json(config_path, home_dir=home_dir)
    except Exception as exc:
        raise ToolError(sanitize_diagnostic(f"读取 MCP 服务 [{server_name}] 配置失败: {type(exc).__name__}: {exc}")) from None

    if not isinstance(disk_data, dict):
        raise ToolError(f"读取 MCP 服务 [{server_name}] 配置失败: mcp_config.json 顶层必须为 JSON 对象")
    if not disk_data:
        return fallback

    raw_servers: Any = disk_data.get("mcpServers")
    if not isinstance(raw_servers, dict):
        raise ToolError(f"读取 MCP 服务 [{server_name}] 配置失败: mcp_config.json 缺少有效的 mcpServers")
    if server_name not in raw_servers:
        raise ToolError(f"MCP 服务 [{server_name}] 已从配置文件移除")

    try:
        return _parse_server_config(server_name, raw_servers[server_name])
    except Exception as exc:
        raise ToolError(sanitize_diagnostic(f"解析 MCP 服务 [{server_name}] 配置失败: {type(exc).__name__}: {exc}")) from None


async def _open_mcp_session(stack: AsyncExitStack, config: McpServerConfig, sdk: McpSdk) -> Any:
    """按配置协议打开传输通道、建立 ClientSession 并完成 initialize 握手。"""
    match config.transport:
        case "stdio":
            params = sdk.stdio_server_parameters(command=config.command, args=list(config.args), env=config.env, cwd=config.cwd)
            read_stream, write_stream = await stack.enter_async_context(sdk.stdio_client(params))
        case "streamable_http":
            http_client = build_http_client(config)
            if http_client is not None:
                http_client = await stack.enter_async_context(http_client)
            read_stream, write_stream, _ = await stack.enter_async_context(
                sdk.streamable_http_client(config.url, http_client=http_client)
            )
        case "sse":
            sse_kwargs: dict[str, Any] = {
                key: value
                for key, value in (("headers", config.headers), ("timeout", config.timeout), ("sse_read_timeout", config.sse_read_timeout))
                if value is not None
            }
            read_stream, write_stream = await stack.enter_async_context(sdk.sse_client(config.url, **sse_kwargs))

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
