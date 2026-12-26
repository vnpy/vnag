# 工具契约与外部服务

## 离线零密钥可运行

第 4 章运行 `python examples/tool/run_local_tool_offline.py`。对照 `divide` 的类型标注、说明文字和生成的 JSON Schema。纯计算可标记为 `concurrency_safe=True`。当份数为零时，函数抛出异常，`AgentEngine.execute_tool` 将错误封装为 `is_error=True` 的工具结果。实现见 `vnag/local.py` 和 `vnag/engine.py`。

## 联网或需外部服务，无需模型 API Key

- `python examples/tool/run_local_tool.py` 使用 `LocalManager`，在当前工作区的临时子目录练习文件读写与检索，还会运行 `python --version` 和调用 `web_fetch` 访问网页。
- 第 9 章运行 `python examples/tool/run_mcp_tool.py`。先安装 `python -m pip install -e ".[mcp]"` 并配置 `.vnag/mcp_config.json`。脚本调用 `filesystem_list_directory`，退出上下文时关闭连接。

以下配置需要 Node.js 和 npx。请从专用测试目录启动，确认服务允许访问的根目录为该目录，首次运行可能下载依赖。

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```
