# 工具调用示例

该目录下的脚本用于演示 `vnag` 中本地工具与 MCP 远程工具的注册与执行：

- `run_local_tool.py`：演示使用 `LocalManager` 列出和执行内置本地工具，以及使用 `@tool` 装饰器注册自定义只读并发安全工具（文件系统工具默认受 `PathPolicy` 当前工作目录边界保护）。
- `run_mcp_tool.py`：演示使用 `with McpManager() as manager:` 通过官方 `mcp` SDK 发现、调用外部 MCP 工具并安全释放连接。
