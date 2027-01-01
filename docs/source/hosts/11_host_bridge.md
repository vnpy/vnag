# 第 11 章：宿主统一桥接模型（必读）

## 学习目标

- 掌握任何宿主都要完成的 5 件事：装配引擎、创建或恢复会话、绑定回调、消费 `Delta` 流、收尾释放。
- 能说清 6 类 `DeltaEvent` 分别由谁产出、带什么载荷、四个宿主如何消费。
- 理解宿主为什么要在工作线程里跑 `stream()`，以及如何从界面线程转向与取消。

## 最小离线 Demo

本章与第 12 章共用 `examples/cli/run_headless_cli_offline.py`。它把框架自带的无头执行器当作一个最小宿主来用，`run_mode()` 就是“绑定回调、交给执行器”这两步：

```{literalinclude} ../../../examples/cli/run_headless_cli_offline.py
:language: python
:pyobject: run_mode
```

执行器内部消费事件流的循环如下，四种宿主的写法都与它同构：

```{literalinclude} ../../../vnag/cli/runner.py
:language: python
:pyobject: run_headless_agent
:start-at: "for delta in agent.stream(prompt, user_input=True):"
:end-before: "except Exception as exc:"
:dedent:
```

`user_input=True` 表示本轮来自用户，可识别开头的 [技能点名](../extend/09_mcp_skills.md)。宿主自动生成的内容、委派任务和历史重放应保留默认值。

## 原理：宿主的 5 件事

### 1. 装配引擎

CLI、TUI、ACP 共用 `vnag/host/bootstrap.py` 的 `bootstrap_engine()`：

- 运行目录取 `--home-dir` 参数，默认**固定为** `~/.vnag`，不受当前目录下 `.vnag/` 影响（`resolve_home_dir_arg()`）。
- 主网关按“显式 `--gateway` → `cli_setting.json` → `ui_setting.json` → 第一个存在 `connect_*.json` 的网关 → `OpenAI`”的顺序确定（`resolve_primary_gateway_name()`）。
- 其余已保存配置且初始化成功的网关一并注册，供 `/gateway` 切换和 `delegate` 跨模型使用。

GUI 在创建网关前绑定用户运行目录，与其他三个宿主共用网关创建、代理检查和附加网关注册逻辑。原有 `vnag.cli.bootstrap` 导入路径仍可使用。四个官方宿主默认共享 `~/.vnag/sessions.db`，用 `WindowEngine` 恢复会话，项目执行目录另行校验（第 6 章）。

### 2. 创建或恢复会话

`resolve_initial_profile()` 选 Profile（默认唯一内置的“开发助手”），`resolve_resumed_agent()` 处理 `--resume`/`--continue`，`apply_agent_overrides()` 应用命令行指定的网关、模型和推理强度。显式指定了不存在的会话 ID 或模型不支持的推理档位时直接报错退出。

### 3. 绑定回调

| 回调 | 作用 | 无头 CLI | TUI | GUI | ACP |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `approve` | 工具审批（第 8 章） | `create_headless_approve()` | 弹出审批卡片 | 未安装 | 发送 `session/request_permission` |
| `ask_handler` | `ask_user` 提问 | 隐藏工具并拒绝幻觉调用 | `InteractionGate` 模态框 | `AskDialogManager.create_handler()` | 发送 elicitation 请求 |
| `tracer` | `LogTracer` 子类，拿到完整 `ToolCall` / `ToolResult` | 默认 `LogTracer` | `TuiTurnTracer` | `StreamWorker` 内的追踪器 | `AcpTurnTracer` |
| `on_subagent_progress` | 接收子任务状态与耗时 | 未安装 | 更新工具卡片 | 未安装 | 更新工具卡片 |

`DeltaEvent.TOOL_START` 的载荷只有工具 ID 和名称。需要展示完整参数、Diff 或输出的宿主，通过覆写 `LogTracer.on_tool_start()` / `on_tool_end()` 拿到完整对象。 固定角色委派的审批和追踪使用实际角色 ID，例如 `agent_reviewer`。模型仍以 `delegate` 接收工具结果。

子任务进度由消费流的线程同步调用。TUI 将进度投递给界面线程，ACP 更新该调用的工具卡片。子任务先完成时可提前更新状态，卡片仍由常规工具结束事件闭合。回调示例见[多 Agent 协作](../extend/10_multi_agent.md)。

`vnag tui` 和 `vnag acp` 启动时创建 `TaskManager`。两者都按会话订阅终态，只显示任务编号、状态和查看方式。用户通过 `/tasks [ID]` 查询，或用 `/cancel <ID>` 请求取消。GUI、单次无头 CLI 和直接构造的 `AgentEngine` 默认仅在当前轮等待委派结果。

Python 宿主可在构造引擎时传入 `TaskManager(on_complete=queue.put)`。回调在工作线程运行。需要模型汇报时，宿主按 `TaskReport.session_id` 找到发起会话，空闲时调用 `agent.report_task(report.task_id)`。退出时可先调用 `manager.request_close()` 拒收新任务并发起取消，再由宿主线程调用 `engine.close()` 等待后台工作退出。详见[跨轮后台委派](../extend/10_multi_agent.md#跨轮后台委派)。

### 4. 消费 `Delta` 流

每一帧可能同时带正文、思考、用量和事件，宿主按字段分别处理：

- `delta.content` / `delta.thinking`：增量追加到界面；
- `delta.usage`：累加用量；
- `delta.event`：按下表分派。

| 事件 | 生产者 | 载荷 | 宿主消费 |
| :--- | :--- | :--- | :--- |
| `TOOL_START` | `TaskAgent.stream()`，工具执行前 | `{"id", "name"}` | CLI 打印到 stderr；GUI 转为 `tool_start` 信号；TUI、ACP 改由 tracer 渲染卡片；`TaskAgent.invoke()` 忽略 |
| `TOOL_END` | `TaskAgent.stream()`，工具结算后 | `{"id", "name", "success"}` | CLI 打印成功或失败标记；GUI 转为 `tool_end` 信号；TUI、ACP 由 tracer 闭合卡片 |
| `ASK_USER` | 当前内置代码不产出，保留枚举以兼容自定义桥接 | `AskPayload.to_dict()` | 四个宿主都不走事件流，而是通过 `ask_handler` 回调同步提问 |
| `WARNING` | `TaskAgent.stream()`，截断、压缩失败、熔断、迭代上限、重试、转向丢弃 | `{"code", "message", ...}` | 致命告警通常判为失败。ACP 将 `WarningCode.MAX_ITERATIONS` 映射为 `max_turn_requests` |
| `ERROR` | 网关错误帧（如 `OpenaiGateway` 的 `response.failed`） | `{"message"}`，已脱敏 | `TaskAgent` 终止本轮；CLI 退出码 1；TUI、GUI、ACP 展示错误 |
| `STEER` | `TaskAgent.stream()`，转向消息注入历史后 | `{"content", "attachments", "attachment_count", "remaining", "prefix_len"}` | TUI、GUI 刷新排队状态并显示转向消息。ACP 消费内部 `DeltaEvent.STEER`，将非空正文转为 `user_message_chunk` |

ACP v1 不允许通过并发 `session/prompt` 转向。同一会话已有提示执行时，新的 `session/prompt` 会被拒绝（`-32602`），客户端排队与取消方式见第 15 章。告警码的完整含义见第 18 章。

### 5. 线程、转向、取消与收尾

`stream()` 是同步生成器，会阻塞调用线程直到一轮结束。有界面的宿主都在工作线程里迭代它：GUI 用 `QThreadPool` 运行 `StreamWorker`，通过 Qt 信号把帧送回主线程；TUI 的 `TurnRunner` 为每轮启动一个工作线程，把事件包装成消息经 `post_message()` 交给 Textual 事件循环；ACP 为每个 `session/prompt` 启动独立线程，其余控制类请求走线程池；无头 CLI 用一个非守护线程，主线程只负责响应 `Ctrl+C`。

界面线程可以随时调用 `agent.steer(text)`（转向，第 6 章）和 `agent.abort_stream()`（取消，第 5 章），这两个方法都是线程安全的。宿主退出时必须调用 `engine.close()`，它会关闭 MCP 后台线程和所有会话的日志文件。

## 关键帧：一帧 `Delta` 在四个宿主中的去向

以 `TOOL_END` 为例：

| 宿主 | 线程 | 处理 |
| :--- | :--- | :--- |
| 无头 CLI | 工作线程 | 在 stderr 写一行 `✓ write` 或 `✗ write` |
| TUI | 工作线程 → 事件循环 | `TuiTurnTracer.on_tool_end()` 产出 `ToolCardFinished` 消息，事件循环更新卡片 |
| GUI | 线程池 → 主线程 | `StreamWorker` 发 `tool_end` 与 `tool_detail` 信号，`AgentWidget` 更新过程胶囊 |
| ACP | 本轮 prompt 线程 | `AcpTurnTracer.on_tool_end()` 发送 `tool_call_update` 通知 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `bootstrap_engine`、`resolve_home_dir_arg`、`resolve_primary_gateway_name` | `vnag/host/bootstrap.py` | 共享引导 |
| `resolve_initial_profile`、`resolve_resumed_agent`、`apply_agent_overrides` | `vnag/host/bootstrap.py` | 会话选择与覆盖 |
| `run_headless_agent` | `vnag/cli/runner.py` | 最小事件消费循环 |
| `LogTracer` | `vnag/tracer.py` | 宿主可覆写的 5 个钩子 |
| `main` | `vnag/cli/entry.py` | 统一命令分发 |

## 断点观察点

- 在 `run_headless_agent` 的事件分派处打断点，逐帧观察 `delta.event` 与 `delta.payload`。
- 在自定义 `LogTracer` 子类的 `on_tool_start` 中观察完整 `tool_call.arguments`。

## 对应离线测试

- `tests/test_cli_headless.py`：引导、事件消费与退出码。
- `tests/test_batch_e_steer_and_frontends.py`：转向事件在各前端的处理。
- `tests/test_offline_examples.py`：本章 Demo 冒烟。
