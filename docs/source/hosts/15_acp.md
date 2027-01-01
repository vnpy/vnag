# 第 15 章：ACP 集成（选读）

## 学习目标

- 理解 ACP（Agent Client Protocol）如何让编辑器或桌面客户端通过 stdio 驱动 VNAG。
- 能读懂一次“握手 → 新建会话 → 发送提示 → 收到增量通知 → 收到结束原因”的完整帧序列。
- 了解 `AcpSession` 的生命周期、审批与表单提问桥接，以及会话级 MCP 挂载。

ACP 是一个基于 JSON-RPC 2.0 的开放协议，客户端（如 T3 Code、Zed）启动 Agent 子进程，通过 stdin/stdout 逐行交换 JSON 消息。`vnag acp` 实现的是 ACP v1 服务端。

## 最小离线 Demo

```bash
python examples/acp/run_acp_stdio_offline.py
```

```text
initialize 1
session/new 20261226_104848_468006
session/update {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "你好，"}}
session/update {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ACP！"}}
session/prompt {"stopReason": "end_turn"}
```

示例在同一进程里用一根匿名管道模拟客户端到服务端的 stdin，用一个内存流收集服务端写出的帧。服务端在后台线程运行 `serve_forever()`：

```{literalinclude} ../../../examples/acp/run_acp_stdio_offline.py
:language: python
:pyobject: run_server
```

客户端串行发送三个请求，每个请求在收到对应 `id` 的响应前，先逐条打印期间到达的 `session/update` 通知：

```{literalinclude} ../../../examples/acp/run_acp_stdio_offline.py
:language: python
:pyobject: run_client
```

客户端关闭管道写端后，服务端读到 EOF，关闭全部会话后退出。

## 原理

### 进程与传输

```bash
python -m pip install -e ".[acp]"
vnag acp --permission-mode auto_edits     # 或 vnag-acp
```

| 参数 | 默认 | 含义 |
| :--- | :--- | :--- |
| `--home-dir` | `~/.vnag` | 运行目录，不受工作区 `.vnag/` 影响 |
| `--gateway`、`--model` | 按 `cli_setting.json` 与已配置网关解析 | 默认网关与模型 |
| `--profile` | 开发助手 | 默认 Profile |
| `--permission-mode` | `auto_edits` | 四档权限之一，客户端可在会话中切换 |
| `--enable-image` | 关闭 | 允许客户端在提示中内联图片（需模型支持多模态） |

stdout 是协议通道，任何杂项输出都会破坏 JSON-RPC 帧。`vnag/acp/cli.py` 的 `isolate_stdio()` 在启动时复制原始的 fd 0 与 fd 1 专供传输层使用，然后把进程的 fd 1 重定向到 stderr、fd 0 重定向到空设备，这样 `print()`、第三方 SDK 甚至 C 扩展的输出都只会落到 stderr。`StdioJsonRpcTransport` 按行读写 NDJSON，服务端主动发出的请求使用独立的字符串 ID 前缀，避免与客户端请求 ID 冲突。

### 方法

| 方向 | 方法 | 说明 |
| :--- | :--- | :--- |
| 客户端 → 服务端 | `initialize`、`authenticate` | 握手与能力协商，协议版本 `PROTOCOL_VERSION = 1` |
| 客户端 → 服务端 | `session/new`、`session/load`、`session/resume`、`session/list`、`session/close`、`session/delete` | 会话生命周期；`cwd` 必须是绝对路径 |
| 客户端 → 服务端 | `session/set_config_option` | 切换模型、推理强度、权限模式等 |
| 客户端 → 服务端 | `session/prompt`、`session/cancel` | 发送提示与取消。每个会话同时只接受一轮提示 |
| 服务端 → 客户端 | `session/update`（通知） | `agent_message_chunk`、`agent_thought_chunk`、`user_message_chunk`、`tool_call`、`tool_call_update`、`plan`、`usage_update` 等 |
| 服务端 → 客户端 | `session/request_permission` | 权限决策为 `ask` 时请求用户审批 |
| 服务端 → 客户端 | `elicitation/create` | `ask_user` 提问，按 `AskPayload` 生成表单 Schema |

VNAG 的 ACP v1 服务端拒绝同会话并发 `session/prompt`。上一轮仍在执行时，第二个请求会触发 `AcpRpcError(INVALID_PARAMS)`（错误码 `-32602`），不会转成 `steer()`。客户端应自行排队，或先发 `session/cancel`，等上一轮结束后再发送新提示。

客户端未声明 `elicitation.form` 能力时，`vnag/acp/config.py` 通常先从会话 Profile 的工具列表中移除 `ask_user`。如果仍然调用到提问回调，回调会报错，提示模型改在正文中提问。

在 `session/prompt` 的文本开头发送 `/vnag-doc 如何设置工作目录？` 即可[点名技能](../extend/09_mcp_skills.md#使用技能)。请将这里的文本作为用户指令处理，外部文档放入资源块。历史回放不会再次触发点名。

### 后台任务

`vnag acp` 默认开启[跨轮后台委派](../extend/10_multi_agent.md#跨轮后台委派)。会话新建、加载或恢复后，服务端通过 `session/update` 的 `available_commands_update` 通知客户端。让模型用 `delegate(background=true)` 提交任务后，在 `session/prompt` 的单个纯文本块里输入 `/tasks`、`/tasks <ID>` 或 `/cancel <ID>`。服务端直接返回 `agent_message_chunk`，不调用模型，也不写入会话历史。带附件或多个块的消息按普通提示处理。

同一会话仍须等上一轮结束才能发送命令。`session/cancel` 只中止当前前台轮，`/cancel <ID>` 单独取消指定后台任务。后台结束时，服务端向原会话发送独立的 `tool_call` 状态卡片，卡片标题含任务编号和状态，正文由用户主动查询。取消和执行失败都使用协议状态 `failed`，标题会区分两者。Plan 模式禁止新委派并拦截后台后续工具操作。关闭或删除会话时撤销订阅并取消该会话的后台任务。

### `AcpSession`

`AcpServer` 维护多个 `AcpSession`。每个会话持有一个 `TaskAgent`，并为它绑定：

- 基于会话 `cwd` 的 `PathPolicy`；
- 一个审批回调：用 `evaluate_tool_permission()` 判定，结果为 `ask` 时发送 `session/request_permission` 并等待客户端选择，“总是允许/拒绝”写入会话级集合；
- 一个提问回调：发送 `elicitation/create`；
- 一个 `AcpTurnTracer`：把工具起止转换成 `tool_call` / `tool_call_update` 通知，`write_todos` 成功后额外发送 `plan` 通知。

`session/new` 的 `mcpServers` 参数由 `vnag/acp/bridge.py` 解析，并为该会话单独挂载一个 `McpManager`，与全局 `mcp_config.json` 互不干扰。`execute_reserved_turn()` 是单轮执行的主编排函数，与 `TaskAgent.stream()` 一样被列为受保护的状态机，不为降低复杂度拆分。

`vnag/acp/session.py` 中的 `execute_reserved_turn()` 将 `WarningCode.MAX_ITERATIONS` 映射为 `stopReason="max_turn_requests"`，将 `WarningCode.LENGTH_TRUNCATION` 映射为 `stopReason="max_tokens"`。其余致命告警按错误处理。

`session/resume` 恢复活动窗口及状态。`session/load` 另按时间顺序分批回放所有已提交消息。回放途中如有其他端改写会话，请重新加载。

恢复旧会话时，`session/list` 只返回记录了绝对 `cwd` 的会话，0.9.1 创建的会话没有这个字段，不会出现在 ACP 列表里。

## 管理项目指令

客户端通过 `session/set_config_option` 操作会话配置 `project_instructions`。仅在用户信任当前工作目录并同意向所选模型发送根文件 `AGENTS.md` 时选择 `on`。恢复后若状态为 `pending`，用 `on` 核验原版，或用 `off` 解除绑定。核对新版后可选择 `replace` 授权采用当前文件。启用期间切换模型或网关需先关闭。

## 关键帧：Demo 的三次往返

| 序号 | 客户端发送 | 服务端回复 |
| :--- | :--- | :--- |
| 1 | `initialize`，`protocolVersion=1` | 响应：协议版本与能力 |
| 2 | `session/new`，`cwd` 为临时工作区 | 响应：`sessionId` |
| 3 | `session/prompt`，文本“你好” | 两条 `session/update`（`agent_message_chunk`），然后响应 `{"stopReason": "end_turn"}` |
| 4 | 关闭写端 | 服务端读到 EOF，关闭会话并退出 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `main`、`parse_args`、`isolate_stdio` | `vnag/acp/cli.py` | 进程入口与 stdout 隔离 |
| `AcpServer.serve_forever` | `vnag/acp/server.py` | 主读循环与分发 |
| `StdioJsonRpcTransport` | `vnag/acp/transport.py` | NDJSON 帧读写 |
| `AcpSession.create_new`、`restore_existing`、`execute_reserved_turn` | `vnag/acp/session.py` | 会话生命周期与单轮执行 |
| `AcpTurnTracer` | `vnag/acp/updates.py` | 工具与计划通知 |
| `mount_session_mcp`、`parse_acp_mcp_servers` | `vnag/acp/bridge.py` | 会话级 MCP |
| `PROTOCOL_VERSION`、`AcpRpcError` | `vnag/acp/protocol.py` | 协议常量与错误码 |
| `resolve_profile`、`resolve_default_model` | `vnag/acp/config.py` | 默认配置解析 |

## 断点观察点

- `AcpServer` 的请求分发处：观察每个 `method` 被路由到哪个处理函数。
- `AcpSession.execute_reserved_turn` 的事件循环：对照 Demo 输出观察 `session/update` 何时发出。

## 对应离线测试

- `tests/test_acp.py`：握手、会话生命周期、提示与取消、权限与提问桥接。
- `tests/test_batch_c_acp_and_mcp_reliability.py`：ACP 与会话级 MCP 的可靠性。
- `tests/test_offline_examples.py`：本章 Demo 冒烟。
