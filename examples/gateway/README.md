# 第 3 章 · 模型网关

## 离线零密钥可运行

执行 `python examples/gateway/run_gateway_offline.py`。先读 `EchoGateway` 的四个方法，再看同一句问候如何拆成正文帧和停止帧。最后一行展示 `vnag/gateway.py` 的 `build_tool_call` 如何在 `ToolCall.parse_error` 中保留坏 JSON 的失败原因。

## 需 API Key 的实网示例

先把脚本中的模型名换成服务端支持的名称。两个脚本都会列举模型并打印工具请求，天气工具仅提供 Schema。

- `python examples/gateway/run_completion_gateway.py` 使用 Chat Completions 兼容接口，需在 `.vnag/connect_openai.json` 中配置 `base_url` 和 `api_key`。
- `python examples/gateway/run_anthropic_gateway.py` 使用 Messages 接口，需先安装 `python -m pip install -e ".[anthropic]"` 并配置 `.vnag/connect_anthropic.json`。
