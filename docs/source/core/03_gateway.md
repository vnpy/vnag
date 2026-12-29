# 第 3 章：底层模型接口 `BaseGateway`

## 学习目标

- 掌握所有厂商网关共用的 4 个抽象方法：`init()`、`invoke()`、`stream()`、`list_models()`。
- 能手写一个离线网关，并说清 `invoke()` 与 `stream()` 的产出差别。
- 理解“坏 JSON 绝不静默变空字典”（Fail-Loud）的工具参数解析规则。
- 知道接真实模型时，最简单的路径是 `CompletionGateway` 加一份 `connect_*.json`。

## 最小离线 Demo

```bash
python examples/gateway/run_gateway_offline.py
```

输出：

```text
invoke: 你好
Delta: 你
Delta: 好
Delta: stop
ToolCall.parse_error: 工具 [read] 参数 JSON 解析失败: Expecting value: line 1 column 9 (char 8)
```

示例网关把最后一条消息原样返回。`invoke()` 一次给出完整 `Response`，`stream()` 逐字产出 `Delta`，最后一帧只报告结束原因和用量：

```{literalinclude} ../../../examples/gateway/run_gateway_offline.py
:language: python
:pyobject: EchoGateway
```

`main()` 后半段模拟厂商发来一段残缺的参数 JSON `'{"path":'`：

```{literalinclude} ../../../examples/gateway/run_gateway_offline.py
:language: python
:pyobject: main
```

## 原理：网关只做协议翻译

网关的职责非常窄：把一个已经准备好的 `Request` 翻译成某家厂商的请求格式，再把厂商的响应翻译回 `Response` 或一串 `Delta`。它**不**管工具执行、不管历史、不管重试，这些都在上层 `TaskAgent` 里。

```{literalinclude} ../../../vnag/gateway.py
:language: python
:pyobject: BaseGateway
```

| 方法 | 调用方 | 约定 |
| :--- | :--- | :--- |
| `init(setting)` | 宿主或 `AgentEngine` 装配时 | 用 `connect_*.json` 里的字典创建 SDK 客户端，返回是否就绪 |
| `invoke(request)` | `AgentEngine.invoke()`，供外部直接发起单步阻塞请求 | 返回完整 `Response` |
| `stream(request)` | `AgentEngine.stream()`，ReAct 主循环每一步都走这里 | 同步生成器，逐帧产出 `Delta`；最后一帧带 `finish_reason` |
| `list_models()` | 设置界面、`/model` 命令、`list_models(gateway=...)` 工具 | 联网查询，返回 `ModelInfo` 列表 |

`TaskAgent` 的滚动摘要和标题生成也通过 `_stream_request()` → `AgentEngine.stream()` 逐帧收集正文。

`get_model_info()` 是带默认实现的非抽象方法，查 `vnag/catalog.py` 的静态能力表，不联网。`default_name` 是网关的默认注册名，`default_setting` 是配置模板，桌面设置窗口据此生成表单。

**同步而非异步。** `BaseGateway` 刻意只有同步接口。VNAG 的主干是纯同步生成器，宿主可以在任意线程里直接 `for delta in agent.stream(...)`。同步内核主干中唯一的 `asyncio` 异步岛是 `vnag/mcp.py` 的后台线程（第 9 章）。TUI 宿主自身的 Textual 事件循环封闭在 `vnag/tui/` 内。

### 坏 JSON 走 `parse_error`，不走空字典

模型偶尔会输出不完整或非法的工具参数。网关在解析厂商的参数字符串时一律调用 `build_tool_call()`：

```{literalinclude} ../../../vnag/gateway.py
:language: python
:pyobject: build_tool_call
```

参数合法时得到正常的 `ToolCall`。参数损坏时，`arguments` 暂用空字典，`parse_error` 写明原因，`raw_arguments` 保留脱敏限长的原文。普通工具通过权限检查后，`TaskAgent` 会跳过审批回调。`AgentEngine.execute_tool()` 在查找工具之前就返回 `is_error=True` 的结果。即使函数的所有参数都有默认值，也不会误执行它。

`parse_tool_arguments()` 还会拒绝 `NaN`、`Infinity`、非对象类型和过深嵌套。所有诊断文本都经过 `sanitize_diagnostic()` 脱敏限长，避免把请求头里的 API Key 打进日志。

## 接真实模型：`CompletionGateway`

13 家内置网关里，`CompletionGateway` 对接 OpenAI Chat Completions 兼容协议，是最通用的一个。只要服务商提供兼容接口，就可以直接用它：

```{literalinclude} ../../../vnag/gateways/completion_gateway.py
:language: python
:pyobject: CompletionGateway.init
```

读 `CompletionGateway.stream()` 时，可以把它和第 1 章的演示网关对照。演示网关一次给出完整的 `ToolCall`。真实模型可能交错返回多个调用的参数片段，`pending_calls` 按 `index` 分开收集。收到结束标志才按下标顺序调用 `to_tool_call()`，把拼好的参数交给 `build_tool_call()`。如果结束原因为 `LENGTH`，主循环会把这批调用标为截断，不执行工具。

配置文件放在运行目录下（第 18 章说明运行目录如何确定），文件名为 `connect_<网关名小写>.json`，例如 `.vnag/connect_completion.json`：

```json
{
    "base_url": "https://api.example.com/v1",
    "api_key": "sk-...",
    "proxy": ""
}
```

联网示例 `examples/gateway/run_completion_gateway.py` 和 `examples/gateway/run_anthropic_gateway.py` 会真实调用模型并可能产生费用，运行前请检查脚本里的模型名。13 家网关的完整对照见第 16 章与第 18 章。

:::{warning}
`connect_*.json` 保存的是真实 API 密钥。请把 `.vnag/` 加入 `.gitignore`，不要提交或分享这些文件。VNAG 的文件工具会硬拒绝读取任何 `connect_*.json`（第 8 章）。
:::

## 关键帧：一次流式请求的帧序列

以 Demo 的 `stream()` 为例：

| 帧 | `content` | `finish_reason` | `usage` | 上层如何处理 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `"你"` | `None` | `None` | `_apply_delta()` 追加到 `step.content`，原样 `yield` 给宿主 |
| 2 | `"好"` | `None` | `None` | 同上 |
| 3 | `None` | `STOP` | `Usage()` | 记录结束原因与用量；流结束后提交为一条 `ASSISTANT` 消息 |

网关遇到厂商侧错误（例如 OpenAI Responses 的 `response.failed`）时，产出一帧 `event=DeltaEvent.ERROR` 的 `Delta`，`TaskAgent` 据此终止本轮。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `BaseGateway` | `vnag/gateway.py` | 4 个抽象方法与 `get_model_info` |
| `build_tool_call`、`parse_tool_arguments` | `vnag/gateway.py` | 坏参数如何变成 `parse_error` |
| `sanitize_diagnostic`、`redact_diagnostic_text` | `vnag/gateway.py` | 诊断文本脱敏规则 |
| `CompletionGateway.init`、`invoke`、`stream` | `vnag/gateways/completion_gateway.py` | 第一个真实网关；流式工具参数分片如何拼接后交给 `build_tool_call` |
| `get_model_info` | `vnag/catalog.py` | 零网络静态能力表 |

## 断点观察点

- 在 `EchoGateway.stream` 里观察 `request.messages[-1].content`。
- 在 `CompletionGateway.stream` 里观察厂商原始 chunk 如何被转换成 `Delta`；这是排查“模型明明返回了，界面却没显示”的第一现场。

## 对应离线测试

- `tests/test_tool_errors_and_agent_loop.py`：参数解析失败的各种输入与 `parse_error` 回传。
- `tests/test_multi_gateway.py`：多网关注册与路由。
- `tests/test_gemini_stream.py`、`tests/test_bedrock_reasoning.py`：原生网关的流式解析。
