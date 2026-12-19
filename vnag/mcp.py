"""MCP 客户端桥接管理器，在独立后台线程运行 asyncio 事件循环。"""

import asyncio
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any
from threading import Event, Thread

from .gateway import sanitize_diagnostic
from .utility import load_json
from .object import ToolError, ToolSchema

if TYPE_CHECKING:
    from fastmcp import Client
    from fastmcp.client.client import CallToolResult, MCPConfig
    from mcp.types import Tool as McpToolType


def _import_fastmcp() -> tuple[type["Client"], type["MCPConfig"]]:
    """按需导入 fastmcp 客户端组件；缺失可选依赖时给出明确安装指引。"""
    try:
        from fastmcp import Client
        from fastmcp.client.client import MCPConfig
    except ModuleNotFoundError as exc:
        missing_root: str = (exc.name or "").split(".", 1)[0]
        if missing_root in {"fastmcp", "mcp"}:
            raise ImportError(
                "使用 MCP 服务需要安装可选依赖 fastmcp，请运行: pip install vnag[mcp]"
            ) from exc
        raise
    return Client, MCPConfig


class McpManager:
    """MCP 管理器：负责 MCP 工具管理和执行"""

    config_path: str = "mcp_config.json"

    def __init__(self, *, home_dir: str | Path | None = None) -> None:
        """初始化 MCP 管理器；仅当存在非空配置时按需导入并启动客户端。"""
        self._home_dir: str | Path | None = home_dir
        self.client: Client | None = None

        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: Thread | None = None

        self.shutdown_future: asyncio.Future[Any] | None = None
        self.started_event: Event = Event()

        self.server_name: str = ""      # 当仅配置了一个MCP服务时，需要为工具拼接服务器名前缀

        config_data: dict[str, Any] = load_json(
            self.config_path,
            home_dir=self._home_dir,
        )

        if config_data:
            client_cls, config_cls = _import_fastmcp()
            mcp_config: MCPConfig = config_cls.from_dict(config_data)

            if len(mcp_config.mcpServers) == 1:
                self.server_name = list(mcp_config.mcpServers.keys())[0]

            self.client = client_cls(mcp_config)

            self.thread = Thread(target=self._run_loop, daemon=True)
            self.thread.start()
        else:
            self.started_event.set()

    def _run_loop(self) -> None:
        """在后台线程中运行事件循环"""
        # 创建新的事件循环
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        # 创建关闭事件循环的 future
        self.shutdown_future = self.loop.create_future()

        # 运行主循环
        async def main_loop() -> None:
            """主循环"""
            if not self.client:
                return

            # 启动MCP服务
            async with self.client:
                # 设置启动事件
                self.started_event.set()

                # 等待关闭事件
                if self.shutdown_future:
                    await self.shutdown_future

        self.loop.run_until_complete(main_loop())

    def __del__(self) -> None:
        """安全关闭后台线程和事件循环"""
        if self.loop and self.shutdown_future:
            self.loop.call_soon_threadsafe(self.shutdown_future.set_result, None)

        if self.thread:
            self.thread.join()

        if self.loop:
            self.loop.call_soon_threadsafe(self.loop.stop)

    def list_tools(self) -> list[ToolSchema]:
        """列出所有可用的 MCP 工具"""
        # 等待后台服务启动完成
        self.started_event.wait()

        # 如果客户端不存在（没有配置文件），则返回空列表
        if not self.client or not self.loop:
            return []

        # 在后台事件循环中执行任务
        async def _async_list_tools() -> list[ToolSchema]:
            """用于在事件循环中运行的异步函数"""
            try:
                assert self.client is not None

                # 列出所有MCP工具
                mcp_tools: list[McpToolType] = await self.client.list_tools()

                # 转换数据格式并返回
                tool_schemas: list[ToolSchema] = []

                for mcp_tool in mcp_tools:
                    if self.server_name:
                        name: str = f"{self.server_name}_{mcp_tool.name}"
                    else:
                        name = mcp_tool.name

                    tool_schema: ToolSchema = ToolSchema(
                        name=name,
                        description=mcp_tool.description or "",
                        parameters=mcp_tool.inputSchema
                    )
                    tool_schemas.append(tool_schema)

                return tool_schemas
            except Exception as e:
                print(f"Failed to list MCP tools: {e}")
                return []

        future: Future[list[ToolSchema]] = asyncio.run_coroutine_threadsafe(
            coro=_async_list_tools(),
            loop=self.loop
        )
        return future.result()

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """执行 MCP 工具；未初始化、服务端标错或调用异常时抛出 ToolError。"""
        client: Client | None = self.client
        loop: asyncio.AbstractEventLoop | None = self.loop
        if not client or not loop:
            raise ToolError(f"MCP 客户端未初始化，无法执行工具 [{tool_name}]")

        # 等待后台服务启动完成
        self.started_event.wait()

        # 如果工具名包含服务器名前缀，则去掉前缀
        if self.server_name:
            tool_name = tool_name.replace(self.server_name + "_", "")

        # 在后台事件循环中执行任务
        async def _async_execute_tool() -> str:
            """用于在事件循环中运行的异步函数"""
            try:
                result: CallToolResult = await client.call_tool(
                    tool_name, arguments
                )
                if getattr(result, "is_error", False) or getattr(
                    result, "isError", False
                ):
                    raise ToolError(
                        sanitize_diagnostic(
                            f"MCP 工具 [{tool_name}] 执行失败: {result}"
                        )
                    )

                return str(result)
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(
                    sanitize_diagnostic(
                        f"MCP 工具 [{tool_name}] 执行失败: {type(exc).__name__}: {exc}"
                    )
                ) from exc

        future: Future[str] = asyncio.run_coroutine_threadsafe(
            coro=_async_execute_tool(),
            loop=loop,
        )
        return future.result()
