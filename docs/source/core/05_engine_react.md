# 第 5 章：引擎装配与 ReAct 主循环

## 学习目标

- 分清三层同名的 `stream()` / `invoke()` 各自负责什么。
- 知道 `AgentEngine` 装配了哪些部件，`create_agent()` 的每个参数影响什么。
- 沿着 `# Thought:`、`# Action:`、`# Observation:` 三段注释通读 `TaskAgent.stream()`，能回答“请求在哪发起、工具在哪执行、结果如何回到下一轮、在哪收尾、谁拥有会话”这 5 个问题。
- 认识主循环的硬护栏：迭代上限、重复调用熔断、协议错误熔断、长度截断与 fail-closed。

## 最小离线 Demo

继续使用第 1 章的 `examples/agent/run_minimal_offline.py`。本章的代码块全部截取自 `vnag/agent.py`，阅读时建议同时打开源码，在注释处打断点单步运行 Demo。

## 三层同名方法

一次流式调用依次穿过三层：

```text
TaskAgent.stream()          # ReAct 多步循环：压缩、工具调度、告警、持久化
  └─ AgentEngine.stream()   # 网关路由；推进底层流时绑定 PathPolicy，yield 前解除
       └─ BaseGateway.stream()  # 厂商协议翻译，产出 Delta
```

同名的 `invoke()` 调用链不同，`TaskAgent.invoke()` 并不调 `AgentEngine.invoke()`：

| 方法 | 位置 | 实际调用 | 职责 |
| :--- | :--- | :--- | :--- |
| `TaskAgent.invoke()` | `vnag/agent.py` | 自己的 `self.stream()` | 跑完整个 ReAct 循环，把全部 `Delta` 聚合成一个 `Response` |
| `AgentEngine.invoke()` | `vnag/engine.py` | 网关的 `invoke()` | 供外部直接使用的单步阻塞接口 |
| `BaseGateway.invoke()` | `vnag/gateway.py` 及子类 | 厂商 SDK 同步接口 | 协议翻译 |

`TaskAgent` 生成滚动摘要和会话标题时，分别由 `_stream_summary_text()` 和 `generate_title()` 通过 `_stream_request()` → `AgentEngine.stream()` 收集流式正文。

## 引擎装配：`AgentEngine`

`AgentEngine(gateway, *, gateway_name=None, home_dir=None, path_policy=None, mcp_configs=None)` 是总装配台，构造时不创建任何目录：

| 部件 | 内部对象 | 说明 |
| :--- | :--- | :--- |
| 多网关注册表 | `_gateways` | 第一个参数是默认主网关，`add_gateway()` 注册更多（第 16 章） |
| 运行目录 | `home_dir`、`profile_dir`、`session_dir`、`log_dir` | 由 `resolve_home_dir()` 解析，见第 18 章 |
| 本地工具 | `LocalManager` | 第 4 章 |
| MCP 工具 | `McpManager` | 第 9 章 |
| 技能 | `SkillManager` | 第 9 章 |
| 会话存储 | `SessionIndexStore` | 第 6 章 |

`engine.init()` 依次加载本地工具、MCP 工具、技能目录、Profile 与会话索引；`engine.close()` 释放会话日志句柄并关闭 MCP 后台线程。宿主应保证 `close()` 一定被调用，示例里用 `try/finally` 或 `contextlib.closing`。

`create_agent(profile, save=False, *, gateway_name=None, approve=None, ask_handler=None, path_policy=None, register=True)` 创建一个 `TaskAgent`：

- `save=True` 时每个关键节点都把会话原子写盘（第 6 章）。
- `approve` 是工具审批回调，签名为 `(ToolCall) -> bool`（第 8 章）。
- `ask_handler` 处理 `ask_user` 工具的提问（第 8 章）。
- `path_policy` 为这个会话单独指定路径边界，覆盖引擎级策略。
- `register=False` 创建不进入会话索引的临时会话，子代理用的就是这种。

## 主循环：`TaskAgent.stream()`

`stream()` 是全书最重要的函数，也是 `vnag/agent.py` 里**唯一**的 `yield` 来源，没有拆成子生成器。这样中途取消或抛异常时，回滚点 `checkpoint` 与 `finally` 清理都由同一个函数掌控。它的结构如下：

```text
占用会话独占锁 → 写入用户消息并落盘 → 轮前主动压缩
while iteration < max_iterations:
    步间主动压缩
    Thought      发起一步模型推理（首帧前溢出自愈 / 瞬态重试）
    Action       有工具调用 → 分批审批与执行
    Observation  回填结果、熔断判断、注入转向 → continue
    终态收尾     无工具调用 → 按结束原因告警 → break
except → 标记中止
finally → _finalize_stream() 回滚或补齐，释放锁
```

### Thought：发起一步推理

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Thought:"
:end-before: "# Action:"
:dedent:
```

- `_prepare_step()` 用 `_get_request_messages()` 组装出站窗口（第 7 章），连同工具 Schema、模型、`max_tokens`、推理强度打包成 `Request`。
- 每一帧 `Delta` 先由 `_apply_delta()` 归并进 `step`，再原样 `yield` 给宿主。
- **重试只发生在首帧之前**。一旦有帧交给了宿主，再重试就会产生重复输出，所以 `emitted_delta` 为真时直接抛出异常。首帧前的上下文溢出先剪枝再摘要（第 7 章），瞬态网络错误按 `vnag/retry.py` 的规则退避重试最多 2 次，并发出 `llm_retry` 告警（第 17 章）。
- 收到 `DeltaEvent.ERROR` 或结束原因为 `FinishReason.ERROR` 时，只保留已有的可见正文与思考，提前 `break` 结束本轮。正常完成时先把助手消息写入历史，再进入 Action。

### Action：调度工具

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Action:"
:end-before: "# Observation:"
:dedent:
```

控制流以 `step.tool_calls` 是否非空为准，而不是 `finish_reason`，这样能兼容把工具调用误标成 `STOP` 的网关。依次发生：

1. **先登记批次槽位**：`_PendingToolBatch` 为每个调用预留结果位置。之后任何阶段被中止，`finally` 都能按原顺序补齐结果，保证每个 `ToolCall` 都有配对的 `ToolResult`。
2. **长度截断 fail-closed**：响应因 `FinishReason.LENGTH` 被截断时，工具参数可能不完整，整批调用直接得到错误结果，不审批也不执行。
3. **重复调用预判**：连续相同的工具调用（工具名加参数）允许执行到第 12 次（`MAX_REPEAT_TOOL_CALLS`），超出部分跳过。
4. **分批**：`_partition_tool_batches()` 把连续的并发安全调用合成一批，其他调用各自成为一道串行屏障。
5. **逐个放行**：每个调用先发 `TOOL_START`，再经 `_evaluate_tool_access()`（白名单、子代理边界）和 `_check_approval()`（审批回调）。被拒绝的调用直接得到错误结果。
6. **执行**：`_execute_tool_batch()` 对单个调用直接执行，多个调用交给 `_run_concurrent_tools()` 在最多 8 个线程的线程池里并发执行（`MAX_TOOL_CONCURRENCY`），结果按原顺序写回。
7. **发 `TOOL_END`**，载荷带 `success`。

审批回调收到的是 `ToolCall` 的深拷贝。回调返回 `False`、返回非 `bool`、抛出异常都视为拒绝（fail-closed）；抛出 `ToolError` 时，其消息会作为拒绝原因交给模型。

### Observation：结果回到下一轮

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Observation:"
:end-before: "# 工具结果闭合落盘后"
:dedent:
```

`collect_tool_results()` 按原调用顺序收集结果并更新重复计数，结果作为一条 `Role.USER` 消息追加进历史，随后推进 `checkpoint` 并 `save_session()`。下一次循环时，`_get_request_messages()` 自然把这条消息带给模型。

这里有两道熔断：连续 3 批工具调用全部是协议错误（未授权工具、坏 JSON、连续截断）时发出 `protocol_error_limit`；重复调用达到上限时发出 `repeat_call_limit`。两者都会结束本轮。之后若宿主通过 `steer()` 排队了转向消息，会在这里注入，见第 6 章。

### 终态收尾：没有工具调用时

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# 终态收尾"
:end-before: "# 非主动中止退出主循环时"
:dedent:
```

| 结束原因 | 行为 |
| :--- | :--- |
| `STOP` | 正常结束；若有排队的转向消息则注入后继续循环 |
| `LENGTH` | 发出 `length_truncation` 告警并结束本轮，**不再自动续写** |
| `TOOL_CALLS` 但没有工具调用 | 发出 `empty_tool_calls` 致命告警 |
| `ERROR` | 在 Thought 段已提前结束，不触发 `unexpected_finish_reason` |
| `UNKNOWN`、`None` | 发出 `unexpected_finish_reason` 致命告警 |
| 循环耗尽 `Profile.max_iterations`（默认 200） | `while ... else` 分支发出 `max_iterations` 致命告警 |

1.0 早期开发快照遇到 `LENGTH` 时会注入一条 `[vnag:continue]` 伪用户消息让模型接着写，这一行为已经移除。旧会话里残留的这类消息只读兼容：历史末尾的那一条在新一轮开始时被移除（见 `stream()` 开头的 `is_continuation_message` 判断），界面回放时不显示，不会再生成新的。

### 异常与中止：`finally` 兜底

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "except BaseException as exc:"
:dedent:
```

宿主在任意线程调用 `agent.abort_stream()` 会置位本轮取消信号。主循环在每个 `yield` 前后、每个工具放行前都检查 `_is_turn_aborted()`，发现中止就退出循环。`_finalize_stream()` 统一收尾：

- 工具调用已入历史但未全部结算：按原顺序补齐错误结果（“已中止，未执行”或“执行结果未知”），保留已完成的结果。
- 模型回复还没入历史：把历史回滚到 `checkpoint`，只保留已产出的可展示正文与思考。

VNAG 采用协作取消：已经发出的 HTTP 请求和已经执行的工具副作用无法撤销，取消只保证历史一致、配对完整。

## 可讲解性 5 问

读完本章，你应该能对着源码回答：

1. **模型请求在哪里发起？** `# Thought:` 段：`_prepare_step()` 组装 `Request`，`_stream_request()` 经 `AgentEngine.stream()` 交给网关。
2. **工具调用在哪里变成执行？** `# Action:` 段：分批、放行后由 `_execute_tool_batch()` 执行，最终落到 `AgentEngine.execute_tool()`。
3. **执行结果如何回到下一轮？** `# Observation:` 段：追加 `Role.USER` 的 `tool_results` 消息并落盘，下一步 `_get_request_messages()` 带上它。
4. **正常结束、取消与异常在哪里收尾？** 正常结束在 `match step.finish_reason` 处 `break`；取消由 `_is_turn_aborted()` 检查点退出；异常在 `except BaseException` 标记中止；三者都经 `finally` 里的 `_finalize_stream()`。
5. **哪个对象拥有并保存会话？** `TaskAgent` 持有 `session`，`save_session()` 经引擎原子写盘。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `AgentEngine.__init__`、`init`、`close`、`create_agent` | `vnag/engine.py` | 装配与生命周期 |
| `AgentEngine.stream`、`invoke` | `vnag/engine.py` | 网关路由与 `PathPolicy` 绑定时机 |
| `TaskAgent.stream`、`invoke` | `vnag/agent.py` | 主循环 |
| `TaskAgent._prepare_step`、`_apply_delta`、`_partition_tool_batches`、`_check_approval`、`_execute_tool_batch`、`_run_concurrent_tools`、`_finalize_stream` | `vnag/agent.py` | 主循环调用的辅助方法，均不含 `yield` |
| `collect_tool_results`、`plan_repeat_limit`、`MAX_REPEAT_TOOL_CALLS` | `vnag/compaction.py` | 结果收集与重复调用判定 |
| `MAX_TOOL_CONCURRENCY`、`MAX_PROTOCOL_ERROR_STREAK` | `vnag/agent.py` | 并发与熔断阈值 |

## 断点观察点

- `# Action:` 下一行：观察 `step.tool_calls` 与 `step.finish_reason`。
- `_partition_tool_batches` 返回处：观察批次如何切分。
- `# Observation:` 下一行：观察 `pending_tools.results` 是否全部非空。
- `_finalize_stream` 入口：分别在正常结束与调用 `abort_stream()` 后观察 `self.aborted`、`checkpoint` 和 `pending_tools`。

## 对应离线测试

- `tests/test_tool_concurrency_and_approval.py`：只读并发、串行屏障与审批回调。
- `tests/test_agent_batch_a_reliability.py`：截断 fail-closed、协议熔断、重复调用硬上限。
- `tests/test_tool_errors_and_agent_loop.py`：工具错误回传与主循环异常传播。
- `tests/test_batch_d_reliability_and_cancel.py`：协作取消与中止收尾。
