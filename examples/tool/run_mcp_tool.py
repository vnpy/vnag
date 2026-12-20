"""演示通过官方 mcp SDK（McpManager）发现与调用 MCP 工具，并在退出时显式关闭连接。"""

from vnag.mcp import McpManager
from vnag.object import ToolSchema


def main() -> None:
    """列出并演示调用已配置的 MCP 工具。"""
    with McpManager() as manager:
        tools: list[ToolSchema] = manager.list_tools()
        print("列出所有 MCP 工具：")
        for schema in tools:
            print(schema.model_dump())

        print("\n" + "=" * 30 + "\n执行 MCP 工具：")
        target_name: str = "filesystem_list_directory"
        if any(schema.name == target_name for schema in tools):
            result: str = manager.execute_tool(target_name, {"path": "."})
            print(f"{target_name}: {result}")
        else:
            print(f"\n未找到名为 [{target_name}] 的 MCP 工具（请在 .vnag/mcp_config.json 中配置）。")


if __name__ == "__main__":
    main()
