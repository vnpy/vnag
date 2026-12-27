# 第 5 章：引擎装配与 ReAct 主循环

## 学习目标

- 分清三层同名的 `stream()` / `invoke()` 各自负责什么。
- 知道 `AgentEngine` 装配了哪些部件，`create_agent()` 的每个参数影响什么。
- 沿着 `# Thought:`、`# Action:`、`# Observation:` 三段注释通读 `TaskAgent.stream()`，能回答“请求在哪发起、工具在哪执行、结果如何回到下一轮、在哪收尾、谁拥有会话”这 5 个问题。
- 认识主循环的硬护栏：迭代上限、重复调用熔断、协议错误熔断、长度截断与 fail-closed。

## 最小离线 Demo

继续使用第 1 章的 `examples/agent/run_minimal_offline.py`。本章的 Python 片段直接取自 `vnag/agent.py`，阅读时建议同时打开源码，在注释处打断点单步运行 Demo。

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
| 会话存储 | `SessionStore` | 第 6 章 |

`engine.init()` 依次加载本地工具、MCP 工具、技能目录、Profile 并检查已有会话库；`engine.close()` 释放会话日志句柄并关闭 MCP 后台线程。宿主应保证 `close()` 一定被调用，示例里用 `try/finally` 或 `contextlib.closing`。

`create_agent(profile, save=False, *, gateway_name=None, approve=None, ask_handler=None, path_policy=None, register=True)` 创建一个 `TaskAgent`：

- `save=True` 时每个关键节点都把会话原子写盘（第 6 章）。
- `approve` 是工具审批回调，签名为 `(ToolCall) -> bool`（第 8 章）。
- `ask_handler` 处理 `ask_user` 工具的提问（第 8 章）。
- `path_policy` 为这个会话单独指定路径边界，覆盖引擎级策略。
- `register=False` 创建不常驻引擎的临时会话。若另设 `save=True`，记录会写入数据库，在本引擎释放临时实例后可见。

## 主循环：`TaskAgent.stream()`

读 `TaskAgent.stream()` 时，先分清**一轮对话**和**一步推理**。用户发来一条消息就开始一轮。模型要调用工具时，主循环执行工具，把结果交给模型，再走一步。`_stream_step()` 负责一步中的模型请求、重试和关流。`stream()` 持有整轮的历史回滚点 `checkpoint` 和待结算工具批次 `pending_tools`。

```text
占用会话独占锁 → 写入用户消息并按保存开关落盘 → 轮前主动压缩
while iteration < max_iterations:
    步间主动压缩
    Thought      逐帧转发 _stream_step() 的输出，处理本步结果
    有工具调用    Action 分组审批与执行 → Observation 回填结果，检查熔断
    无工具调用    STOP 以外的结束原因在这里收尾
    转向         有预算时最多注入一条。队列为空时，工具步继续，STOP 结束
except → 用户输入写入成功后标记中止，否则恢复原取消状态
finally → 仅在用户输入写入成功后调用 _finalize_stream()，始终释放锁
```

启用保存时，`_append_user_message()` 先提交本轮输入，随后 `stream()` 更新轮次起点。如果旧会话末尾还有续写占位，首存失败会恢复占位和原有窗口位置，本轮不会向模型发送请求。

### Thought：发起一步推理

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Thought:"
:end-before: "# Action:"
:dedent:
```

这里的 `yield from` 有两个作用。推理进行时，宿主仍能逐帧收到 `Delta`。推理结束后，`outcome` 接到子生成器的返回值，包含聚合结果和是否收到过错误帧。请求前或重试时中止会返回 `None`，主循环直接进入 `finally`。

顺着 `_stream_step()` 看一次请求的过程。

- `_prepare_step()` 用 `_get_request_messages()` 组装出站窗口（第 7 章），连同工具 Schema、模型、`max_tokens`、推理强度打包成 `Request`。
- **收到网关首帧就停止重试。** `_stream_step()` 先将 `received_gateway_delta` 置为真，再用 `_apply_delta()` 合并这帧，调用 `tracer.on_llm_delta()`，最后才 `yield` 给宿主。即使追踪器抛错、宿主尚未看到正文，也不会重发请求。
- 网关首帧到达前，上下文溢出可先剪枝再摘要（第 7 章）。瞬态错误按 `vnag/retry.py` 退避重试，最多 2 次。此时宿主可能先收到 `_stream_step()` 发出的 `llm_retry` 告警（第 17 章）。
- 收到 `DeltaEvent.ERROR` 或结束原因为 `FinishReason.ERROR` 时，只保留已有的可见正文与思考，提前 `break` 结束本轮。正常完成时先把助手消息写入历史，再进入 Action。

### Action：调度工具

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Action:"
:end-before: "# Observation:"
:dedent:
```

主循环看 `step.tool_calls` 决定是否调度工具。有调用时，即使网关误标了 `STOP`，主循环仍会处理。读这段代码时，先分清三个范围。

1. **整步调用**。`_PendingToolBatch` 为本次模型回复里的全部调用预留结果槽位。中止时也能按原始下标补齐结果。
2. **执行组**。未截断时，主循环按原始请求判重，解析整步的委派目标，再把允许执行的前缀交给 `_partition_tool_batches()` 分组。连续的并发安全调用组成一组。自由咨询可并发，固定角色单独成组。各组依次处理。
3. **组内待派发项**。主循环逐项发出 `TOOL_START`，检查权限并按需审批。拒绝结果写入原槽位。整组检查完毕并再次确认本轮未中止后，主循环只把结果槽仍为空的调用连同原下标交给 `_execute_tool_batch()`。全部拒绝时传入空列表。单项直接执行，多项交给最多 8 个线程（`MAX_TOOL_CONCURRENCY`）。组内按请求顺序发出 `TOOL_END`，即使后面的工具先完成。固定角色的审批和追踪使用实际目标名，模型收到的结果仍使用原始调用名 `delegate`。

例如，同组有 A、B、C，审批拒绝 B。A 和 C 可以并发，B 保留中间的结果槽位。正常消费时，三项的结束事件仍按 A、B、C 排列。

普通工具通过权限检查后，即使参数 JSON 解析失败，也会进入派发名单。此时跳过审批回调，由引擎返回解析错误，工具函数不会运行。如果目录解析时发现委派参数错误，或模型绕过 `delegate` 直接调用固定角色，主循环在审批前就写入错误结果。自由咨询的路由在派发后校验，例如切换网关时漏传 `model`。

`plan_repeat_limit()` 在审批前按模型原始请求的工具名和参数计数，忽略 JSON 对象的键顺序。参数解析失败或整步截断会打断连续计数。正常响应进入工具调度时，`on_llm_end` 和 `on_tool_start` 接收独立副本。即使工具或这两个追踪回调修改了嵌套参数，下一步仍沿用执行前的计数。

**哪些调用不参与分组？** 若模型因 `LENGTH` 截断，参数可能不完整，整步都预填失败结果。若工具 A 已连续收到 11 次相同参数的调用，下一步又收到两次相同的 A 和一次 B，首个 A 是第 12 次（`MAX_REPEAT_TOOL_CALLS`），仍可参与分组。第二个 A 和后面的 B 都会跳过。预填失败的调用无需审批或执行，正常消费时仍逐项发出 `TOOL_START` 和失败的 `TOOL_END`。

审批回调收到的是 `ToolCall` 的深拷贝。回调返回 `False`、返回非 `bool`、抛出异常都视为拒绝（fail-closed）；抛出 `ToolError` 时，其消息会作为拒绝原因交给模型。

### Observation：结果回到下一轮

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# Observation:"
:end-before: "# 终态收尾"
:dedent:
```

工具处理结束后，主循环按原始调用顺序收集结果，把它们作为一条 `Role.USER` 消息追加进历史，清空 `pending_tools`，推进 `checkpoint`，然后才调用 `save_session()`。`checkpoint` 标出中止时应保留的内存历史长度。即使这次保存失败，调用和结果仍在内存中成对保留。收尾时会再尝试保存一次，工具不会重新执行。

这里有两道熔断：连续 3 批工具调用全部是协议错误（未授权工具、坏 JSON、连续截断）时发出 `protocol_error_limit`；重复调用达到上限时发出 `repeat_call_limit`。两者都会结束本轮。未触发熔断且还有迭代预算时，主循环最多注入一条排队的转向消息。即使队列为空，下一步仍会把工具结果交给模型（第 6 章）。

### 终态收尾与转向

下面的第一个 `else` 对应 Action 里的 `if has_tools`。工具结果回填且未熔断，或模型以无工具调用的 `STOP` 结束时，主循环都会检查剩余迭代次数和取消信号。还有下一步且未中止时，才调用 `_commit_next_steer()`。转向写入成功后才构造 `STEER`。保存失败会撤回这条输入。若保存已成功，后续构造事件失败或宿主收到事件就关闭生成器，转向仍保留在历史中。正常交付前，主循环更新回滚点，清零重复调用和协议错误计数。

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "# 终态收尾"
:end-before: "# 非主动中止退出主循环时"
:dedent:
```

无工具调用时，按下表判断是否继续。最后一行适用于整个循环。

| 结束原因 | 行为 |
| :--- | :--- |
| `STOP` | 还有迭代预算时尝试注入一条转向消息。注入成功才继续，队列为空则在锁内关闭受理窗口并结束 |
| `LENGTH` | 发出 `length_truncation` 告警并结束本轮，**不再自动续写** |
| `TOOL_CALLS` 但没有工具调用 | 发出 `empty_tool_calls` 致命告警 |
| `ERROR` | 在 Thought 段已提前结束，不触发 `unexpected_finish_reason` |
| `UNKNOWN`、`None` | 发出 `unexpected_finish_reason` 致命告警 |
| 循环耗尽 `Profile.max_iterations`（默认 200） | `while ... else` 分支发出 `max_iterations` 致命告警 |

1.0 早期开发快照遇到 `LENGTH` 时会注入一条 `[vnag:continue]` 续写占位。现在只保留读取兼容，界面回放时隐藏占位。`_append_user_message()` 在轮首用 `is_continuation_message()` 识别旧占位，首存成功时替换它，失败时恢复原消息。

### 异常与中止：`finally` 兜底

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent.stream
:start-at: "except BaseException as exc:"
:dedent:
```

如果在收到部分正文后显式关闭生成器，`yield from` 会把关闭传递给 `_stream_step()`。它先在自己的 `finally` 中关闭底层流，外层 `stream()` 再处理历史并释放会话锁。

宿主收到 `TOOL_START` 就调用 `agent.abort_stream()` 时，主循环恢复后会在审批和执行前退出，该项不会再发 `TOOL_END`。

如果是追踪器在 `on_tool_start` 中请求中止，普通执行组会停止派发。截断或超限的调用已有失败结果，追踪回调正常返回后，当前项仍会发出失败的 `TOOL_END`。

`_finalize_stream()` 按中止时的状态处理历史。

- 有 `pending_tools` 时，保留助手的工具调用和已完成的结果，按原顺序为其余调用补齐错误结果（“已中止，未执行”或“执行结果未知”）。中止收尾时，若追踪器的 `on_tool_end` 抛错，仍会将整批结果追加到历史，按配置尝试保存，然后向调用方传播异常。
- 没有待结算工具时，回滚 `checkpoint` 之后的消息。若当前推理尚未入历史，保留已合并的正文与思考。

VNAG 采用协作取消：已经发出的 HTTP 请求和已经执行的工具副作用无法撤销，取消只保证历史一致、配对完整。

## 可讲解性 5 问

读完本章，你应该能对着源码回答：

1. **模型请求在哪里发起？** 从 `# Thought:` 进入 `_stream_step()`。`_prepare_step()` 组装 `Request`，`_stream_request()` 经 `AgentEngine.stream()` 交给网关。
2. **工具调用在哪里变成执行？** `# Action:` 段：分批、放行后由 `_execute_tool_batch()` 执行，最终落到 `AgentEngine.execute_tool()`。
3. **执行结果如何回到下一轮？** `# Observation:` 段把带 `tool_results` 的 `Role.USER` 消息追加到历史，下一步 `_get_request_messages()` 带上它。
4. **正常结束、取消与异常在哪里收尾？** 本轮用户输入成功写入后，正常结束、取消和异常都经 `finally` 里的 `_finalize_stream()` 收尾。若首存完成前抛出异常，外层恢复原取消状态并释放锁。
5. **哪个对象拥有并保存会话？** `TaskAgent` 持有 `session`，`save_session()` 经引擎原子写盘。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `AgentEngine.__init__`、`init`、`close`、`create_agent` | `vnag/engine.py` | 装配与生命周期 |
| `AgentEngine.stream`、`invoke` | `vnag/engine.py` | 网关路由与 `PathPolicy` 绑定时机 |
| `TaskAgent.stream`、`invoke` | `vnag/agent.py` | 主循环 |
| `TaskAgent._stream_step`、`_prepare_step`、`_apply_delta` | `vnag/agent.py` | 单步推理、请求构造与帧聚合 |
| `TaskAgent._partition_tool_batches`、`_check_approval`、`_execute_tool_batch`、`_run_concurrent_tools` | `vnag/agent.py` | 分组、审批与派发 |
| `TaskAgent._append_user_message`、`_commit_next_steer`、`_finalize_stream` | `vnag/agent.py` | 输入提交、转向与整轮清理 |
| `plan_repeat_limit`、`MAX_REPEAT_TOOL_CALLS` | `vnag/compaction.py` | 执行前的重复调用判定 |
| `MAX_TOOL_CONCURRENCY`、`MAX_PROTOCOL_ERROR_STREAK` | `vnag/agent.py` | 并发与熔断阈值 |

## 断点观察点

- 在 `_stream_step()` 的 `yield delta` 处看 `step` 已经收集了什么，再对照 `stream()` 内的 `outcome`。
- `# Action:` 下一行：观察 `step.tool_calls` 与 `step.finish_reason`。
- 在调用 `_partition_tool_batches()` 处看 `preset_indices`。整步截断时，`calls_to_group` 为空，预填范围包含全部调用。正常分组时，再看传给 `_execute_tool_batch` 的 `calls_to_run` 保留了哪些原始下标。
- `# Observation:` 下一行：观察 `pending_tools.results` 是否全部非空。
- `_finalize_stream` 入口：分别在正常结束与调用 `abort_stream()` 后观察 `self.aborted`、`checkpoint` 和 `pending_tools`。

## 对应离线测试

- `tests/test_agent_batch_b_retry.py` 验证首帧重试边界、关闭底层流和部分回复的保存顺序。
- `tests/test_batch_e_steer_and_frontends.py` 验证两条转向路径的计数复位与保存失败处理。
- `tests/test_tool_concurrency_and_approval.py`：只读并发、串行屏障与审批回调。
- `tests/test_agent_batch_a_reliability.py`：截断 fail-closed、协议熔断、重复调用硬上限。
- `tests/test_tool_errors_and_agent_loop.py`：工具错误回传与主循环异常传播。
- `tests/test_batch_d_reliability_and_cancel.py`：协作取消与中止收尾。
