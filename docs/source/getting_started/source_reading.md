# 源码阅读路径：一次对话如何完成

本页为第一次阅读 VNAG 源码的开发者提供最短闭环导览：先零 API Key 跑通一次对话，再按 6 个核心文件打断点读通 ReAct 主干。

## 第一步：零 API Key 跑通最小示例

无需配置任何 API 密钥或网络，直接运行仓库自带的最小离线示例：

```bash
python examples/agent/run_minimal_offline.py
```

该脚本在临时目录内构造 `_DemoGateway`、`AgentEngine`、自定义 `@tool` 与 `TaskAgent`，完整走通 **用户提问 → 模型返回工具调用 → 本地执行工具 → 回填结果 → 流式输出最终答案**。

下表给出该示例运行一次 `agent.stream("请帮我计算 19 + 23")` 时的 5 步逐帧状态轨迹（便于单步调试时核对每个 `yield` 瞬间的历史提交边界）：

| 阶段 | 核心动作 | 本阶段 `yield` 帧 | `yield` 时的 `Session.messages` 与提交状态 |
| :--- | :--- | :--- | :--- |
| **1. 建链初始化** | `engine.init()` 初始化引擎目录，`engine.register_tool(add_numbers)` 显式注册工具，`create_agent()` 构造初始会话；进入 `stream()` 后追加用户消息并记录 `checkpoint = 2` | 无 | `[SYSTEM, USER]`；未落盘（`save=True` 时也尚未持久化本轮） |
| **2. 第 1 轮 Thought** | `TaskAgent` 组 `Request` 经 `AgentEngine.stream()` 调 `_DemoGateway.stream()`，模型返回工具调用 `add_numbers(19, 23)` | `Delta(id="demo-1", tool_calls=[...], finish_reason=TOOL_CALLS)` | **`yield` 时仅累积在 `current_step`，尚未写入 `Session.messages`**；流式结束后才追加 `ASSISTANT(tool_calls)`，`checkpoint` 仍为 `2` |
| **3. Action 调度** | `_partition_tool_batches()` 将 `concurrency_safe=True` 的 `add_numbers` 归入只读批次；因本批仅 1 个工具，直接串行调用 `engine.execute_tool()` 并返回 `"42"`（多工具才并发） | 依次产出 `Delta(event=TOOL_START, payload={"name": "add_numbers"})` 与 `Delta(event=TOOL_END, payload={"name": "add_numbers", "success": True})` | `TOOL_START` 时 `pending_tools` 结果槽仍为空，`TOOL_END` 时结果已暂存 `pending_tools`；两帧期间历史仍为 `[SYSTEM, USER, ASSISTANT(tool_calls)]`，`checkpoint` 未推进 |
| **4. Observation 回填** | `collect_tool_results()` 按原序汇总结果，追加 `USER(tool_results)`、推进 `checkpoint = 4` 并调用 `_save_session()`，随后 `continue` 进入第 2 轮 | 无 | `[SYSTEM, USER, ASSISTANT(tool_calls), USER(tool_results)]` 工具配对已闭合；`save=True` 时在此刻落盘 |
| **5. 第 2 轮 Thought & 落盘** | `_DemoGateway.stream()` 见到 `tool_results` 后流式返回最终文本与 `STOP`；无新工具调用后追加 `ASSISTANT(content)`、推进 `checkpoint = 5`，`finally` 由 `_finalize_stream()` 结算 | 依次透传正文 `Delta(id="demo-2", content=...)` 与收尾 `Delta(finish_reason=STOP, usage=...)` | `yield` 期间正文仅在 `current_step`；第 2 轮流结束后提交至 5 条消息，退出 `finally` 完成最终持久化（示例中 `save=False` 则跳过写盘） |

## 第一遍阅读顺序（核心 6 文件）

建议按从数据模型到执行编排的顺序通读：

1. `vnag/constant.py` 与 `vnag/object.py`
   - 认识核心数据结构：`Message`、`Request`、`Delta`、`ToolCall`、`ToolResult`、`Profile`、`Session`。
   - 重点区分 `Message.thinking`（展示文本）与 `Message.reasoning`（按网关/模型/代际隔离回放的厂商原生数据），以及 `Delta.event`（控制事件）与普通文本增量。
2. `vnag/gateway.py`
   - 理解所有厂商网关共享的唯一同步抽象 `BaseGateway`：`init()`、`invoke()`、`stream()`、`list_models()`。
3. `vnag/engine.py`
   - `AgentEngine` 是多网关注册表、工具目录（本地/MCP/智能体/技能）、`Profile` 与会话存储的总协调者。
   - 重点看 `init()`、`create_agent()`、`execute_tool()` 与 `stream()`。
4. `vnag/agent.py`
   - 先读 `TaskAgent.stream()`：它是唯一的 `yield` 源，清晰分为 **Thought（流式推理与溢出自愈）→ Action（并发只读/串行写分批调度）→ Observation（回填 `Role.USER` 工具结果与熔断判断）** 三阶段，并在 `finally` 中由 `_finalize_stream()` 闭合持久化与中止回滚。
   - 读到 `getattr(self.engine, ...)` 或 `AgentTool.execute()` 的 `inspect.signature` 时，留意它们是为兼容轻量测试桩与旧版引擎子类保留的防回归探测，并非引擎接口未定型。
5. `vnag/local.py`
   - 看 `LocalTool`、`@tool` 装饰器与 `LocalManager`：未显式传 `description=` 时，工具函数自身的 docstring 会直接生成发给模型的 JSON Schema 描述。
6. `vnag/gateways/completion_gateway.py`
   - 作为第一个具体网关实现来读：先看 `init()` / `invoke()` / `stream()`，再看下游厂商覆写的 `_extract_thinking*` / `_get_request_extra_body` 等钩子方法。
   - **13 个内置网关的继承拓扑与懒加载（`vnag/gateways/__init__.py`）**：
     - **6 个原生协议网关**（直接继承 `BaseGateway`）：`OpenaiGateway`（Responses API）、`CompletionGateway`（Chat Completions 兼容基类）、`AnthropicGateway`（Messages API）、`BedrockGateway`（AWS Converse）、`GeminiGateway`（`google-genai`）、`OllamaGateway`。
     - **7 个派生厂商网关**（继承 `CompletionGateway`，按需覆写思考字段解析与扩展请求体）：`DeepseekGateway`、`MinimaxGateway`、`BailianGateway`、`OpenrouterGateway`、`MoonshotGateway`、`ZhipuGateway`、`VolcengineGateway`。
     - **懒加载机制**：`GATEWAY_CLASSES` 由只读 `Mapping` 实现 `_LazyGatewayRegistry` 承载，遍历名称、查长度或调用 `get_gateway_names()` 仅读取静态 `_GATEWAY_SPECS`，不触发任何厂商子模块或可选 SDK 导入；仅在按名称或类名（经模块 `__getattr__`）首次取类时执行 `importlib.import_module()`，缺失可选依赖时抛出带 `pip install vnag[<extra>]` 提示的 `ImportError`。

> **第二遍再读的模块**：`vnag/compaction.py`（两级上下文压缩）、`vnag/path_policy.py`（路径与凭据边界）、`vnag/spill.py`（超长输出溢写）、`vnag/mcp.py`（唯一封闭在后台线程中的 `asyncio` 岛）以及其余原生厂商网关与 `vnag/tools/`。
> - **CLI / TUI 前端桥接路径**：`vnag/cli/entry.py`（零重依赖统一入口）→ `vnag/cli/bootstrap.py`（CLI/TUI/ACP 共享无头引导）→ `vnag/cli/runner.py`（纯标准库无头 `--task` / 管道执行器）或按需懒加载 `vnag/tui/app.py`（Textual 全屏 `VnagApp`）→ `vnag/tui/worker.py`（`TurnRunner`、`TuiTurnTracer` 与 `InteractionGate` Future 握手）。
> - **PySide6 GUI 前端桥接路径**：`vnag/ui/window.py`（惰性会话列表与退出清理）→ `vnag/ui/widget.py`（`AgentWidget` 与 WebEngine `HistoryWidget` 16ms 增量合并）→ `vnag/ui/worker.py`（`StreamWorker` 9 路 Qt 信号回传）与 `vnag/ui/ask.py`（非阻塞会话级弹窗协调器）。

## 四个最易卡壳的设计要点

### 1. 三层同名 `stream()` 与 `invoke()` 各自做什么？

一次流式调用依次穿过三层：

```text
TaskAgent.stream()        # ReAct 多轮循环、压缩、工具调度、告警与持久化
  └─ AgentEngine.stream() # 网关路由、仅在推进底层流时绑定 PathPolicy（yield 前退出）
       └─ BaseGateway.stream() # 具体厂商 SDK / 协议流式解析并产出 Delta
```

三层同时存在同名 `invoke()`，但职责边界与调用链和 `stream()` 不同（注意 `TaskAgent.invoke()` 并非直接调 `AgentEngine.invoke()`）：

| 方法 | 所在文件 | 实际调用目标 | 职责边界 |
| :--- | :--- | :--- | :--- |
| `TaskAgent.invoke()` | `vnag/agent.py` | 消费**自身的 `self.stream()`** | 执行完整 ReAct 多轮对话（工具调度、压缩、熔断与落盘），聚合全部 `Delta` 的正文、`Usage`、有效 ID 与最终 `FinishReason` 返回 `Response` |
| `AgentEngine.invoke()` | `vnag/engine.py` | 路由后调用 `gateway.invoke()` | 单次无状态阻塞请求转发，并在调用期间绑定 `PathPolicy`；主要用于摘要压缩、标题生成等单步辅助调用，不跑 ReAct 循环 |
| `BaseGateway.invoke()` | `vnag/gateway.py` 及各子类 | 具体厂商 SDK 同步接口 | 将标准化 `Request` 转为厂商非流式请求载荷并解析回单次 `Response` |

### 2. 本地工具如何拿到当前工作区与会话边界？

本地工具函数（如 `read`、`ask_user`、`subagent`）的参数面向大模型，不包含引擎内部对象。执行期由两处通过 Python `ContextVar` 隐式注入，并在退出 `with` 块时自动还原：

- `TaskAgent._execute_tool()`：绑定会话私有 `spill_dir`、`subagent_context` 与交互 `ask_handler`。
- `AgentEngine.execute_tool()`：绑定隔离 `home_dir`、合并引擎保护规则后的 `path_policy` 与生效 `spill_dir`。

### 3. 持久化历史与出站窗口是两套视图

- **持久化历史（`Session.messages`）**：完整保留原始对话，不被出站剪枝或摘要删除。
- **出站请求窗口（`TaskAgent._get_request_messages()`）**：按 `Session.offset` 拼装 `system` + `Session.summary` + 未纳入摘要的尾部消息，并仅在出站副本上裁剪超长旧工具输出与跨代推理签名。

### 4. `DeltaEvent` 全部 5 类事件是谁发、带什么、谁消费？

`Delta.event` 用于在纯文本/思考增量之外传递结构化控制信号，但并非所有前端交互都走事件流：

| 事件 | 生产者 | `payload` 载荷 | 消费者 |
| :--- | :--- | :--- | :--- |
| `TOOL_START` | `TaskAgent.stream()`（单工具执行前） | `{"name": str}` | 无头 CLI `runner` 打印 stderr 进度；TUI 通过 `TuiTurnTracer.on_tool_start()` 获取完整 `ToolCall` 渲染拟议 Diff 卡片；GUI `StreamWorker` 转 `tool_start` 信号刷新 `AgentWidget.tool_label`；`TaskAgent.invoke()` 忽略 |
| `TOOL_END` | `TaskAgent.stream()`（单工具结算后） | `{"name": str, "success": bool}` | 无头 CLI `runner` 打印 stderr 状态；TUI 通过 `TuiTurnTracer.on_tool_end()` 获取完整 `ToolResult` 闭合卡片；GUI `StreamWorker` 转 `tool_end` 信号更新提示条；`TaskAgent.invoke()` 忽略 |
| `ASK_USER` | 保留给自定义事件队列桥接的兼容枚举；**`TaskAgent.stream()` 本身不直接产出** | `AskPayload.to_dict()`（`question`、`choices`、`allow_other`） | 新版 TUI（`vnag/tui/worker.py` 的 `InteractionGate`）与 GUI（`vnag/ui/ask.py`）均不走 `DeltaEvent.ASK_USER`，而是直接绑定会话级 `ask_handler` 经 Future / Qt Signal 弹出非阻塞模态窗；无头 CLI 显式拒绝 `ask_user` 并返回受控 `ToolError` |
| `WARNING` | `TaskAgent.stream()`（截断、上下文压缩告警、协议熔断、迭代上限等） | `{"code": str, "message": str}` | 无头 CLI `runner`、TUI `TurnRunner` 与 GUI `AgentWidget.on_warning()` 展示告警；`TaskAgent.invoke()` 与 `subagent` 工具对 `FATAL_WARNING_CODES` 判定为失败 |
| `ERROR` | 原生网关错误帧（如 `OpenaiGateway` 的 `response.failed`）及桥接层异常兜底 | `{"message": str}`（脱敏限长诊断文本） | `TaskAgent.stream()` 终止本轮并保留已产出文本；`TaskAgent.invoke()` 标为 `FinishReason.ERROR`；无头 CLI 返回退出码 `1`；TUI 展示脱敏错误提示；GUI 弹窗展示 `ErrorDialog` |

## 延伸阅读：推荐先看的离线测试

VNAG 的核心契约均配有零网络 L1 单测（位于 `tests/`），适合对照源码单步调试：

- `tests/test_minimal_offline_example.py`：最小离线示例冒烟。
- `tests/test_tool_errors_and_agent_loop.py`：ReAct 工具循环、坏 JSON 自纠与异常传播。
- `tests/test_tool_concurrency_and_approval.py`：只读并发与写工具串行分批、审批回调。
- `tests/test_compaction.py`：出站剪枝与滚动摘要。
- `tests/test_path_policy.py`：路径越界与凭据保护边界。
