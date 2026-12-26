# 第 15 章 · ACP stdio

## 离线零密钥可运行

执行 `python examples/acp/run_acp_stdio_offline.py`。客户端通过匿名管道发送逐行 JSON，服务端通过内存流交回消息，无需启动外部编辑器或 MCP 服务。

1. `initialize` 协商协议版本。
2. `session/new` 指定临时工作区，返回会话 ID。
3. `session/prompt` 复用这个 ID。先读两条 `session/update` 的正文，再看最终响应中的 `stopReason`。
4. 客户端关闭管道写端，`vnag/acp/server.py` 的 `AcpServer.serve_forever` 读到 EOF 后释放会话。

这里打印的是客户端收到的内容。接入实网的 `vnag acp` 需要配置模型服务，服务端 stdout 专用于协议帧。
