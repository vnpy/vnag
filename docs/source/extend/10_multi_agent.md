# 第 10 章：多 Agent 协作

## 学习目标

- 用 `AgentTool` 理解“Agent 即工具”：把一个 Profile 包装成只有一个 `prompt` 参数的工具，主 Agent 像调用函数一样调用它。
- 掌握内置 `subagent` 工具：在一轮里并发派发多个只读子代理，每个子代理可以使用不同的网关、模型和推理强度。
- 知道子代理与父会话之间共享什么、隔离什么。

## 最小离线 Demo

```bash
python examples/agent/run_multi_model_subagent.py --offline
```

```text
已注册网关: ['primary', 'risk_model', 'exec_model']
综合多模型并行圆桌意见：
- [risk_model/deepseek-reasoner] 风控视角：能显著压缩震荡期尾部回撤。
- [exec_model/claude-sonnet] 执行视角：建议按收盘确认触发以减少盘中毛刺滑点。

裁决：采用 2.2x ATR 跟踪止损并加入波动率过滤。
```

引擎注册了 3 个离线网关，主 Agent 只开放 `list_subagent_models` 和 `subagent` 两个工具：

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: run_offline_demo
```

主控网关在第一步一次返回两个 `subagent` 调用，分别指向两个不同的网关和模型；第二步收到两份结果后汇总：

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: _OfflineDemoGateway.stream
```

不带 `--offline` 运行时，脚本读取运行目录中的 `connect_openai.json`（可选再加 `connect_deepseek.json`）调用真实模型，并配合 `skills/` 中的 `ask-all` 技能，会产生费用。

## 原理

### 第一种方式：`AgentTool`

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: AgentTool
```

`AgentTool(engine, profile, model, name="", description="", *, gateway_name=None)` 生成名为 `agent_<名称>` 的工具，参数只有 `prompt`。通过 `engine.register_tool(tool)` 注册后，把这个名字写进主 Agent 的 `Profile.tools` 即可。联网示例见 `examples/agent/run_agent_tool.py`。

每次调用 `execute()` 都会：

1. 用 `engine.create_agent(profile, save=False, register=False, ...)` 创建一个临时子会话，不进入会话索引；
2. 继承父会话的审批回调与中止信号，剥离父会话的溢写目录；
3. 跑完一整轮 ReAct，返回最终正文；
4. 子代理出现致命告警或以 `ERROR`/`UNKNOWN` 结束时抛 `ToolError`，父会话看到的是 `is_error=True`；
5. `finally` 中关闭子会话。

`AgentTool` 在第 5 章的调度中总是串行执行。

:::{note}
1.0 的 `AgentTool.execute()` 总是以关键字参数 `register=False` 调用 `engine.create_agent()`。如果你继承 `AgentEngine` 并把 `create_agent` 覆写成只接受 `(profile, save)` 两个参数，调用会抛 `TypeError` 并以 `is_error=True` 回传，不再像 1.0 早期开发快照那样探测签名后静默降级。见第 18 章迁移指南。
:::

### 第二种方式：`subagent` 工具

`subagent` 是 `vnag/tools/subagent_tools.py` 中的内置工具，模型可以在运行时自由决定派给谁、派几个：

| 参数 | 默认 | 含义 |
| :--- | :--- | :--- |
| `task` | 必填 | 自包含的任务说明。子代理从干净上下文启动，不继承父会话历史 |
| `gateway` | 继承父会话 | 目标网关注册名；跨网关时必须同时给出 `model` |
| `model` | 未换网关时继承 | 目标模型 ID |
| `reasoning_effort` | 未切换路由时继承父会话档位 | 未显式指定且切换了网关或模型时，清空继承的档位，采用目标模型默认值 |
| `profile` | 继承父会话 | 已注册的 Profile 名称 |
| `read_only` | `True` | 只读隔离：子代理只能使用只读工具 |
| `max_depth` | 3 | 最大嵌套深度，只能收紧，不能超过父级上限 |

**并发的前提是只读。** `subagent` 标了 `concurrency_safe=True`，但 `TaskAgent._is_concurrent_tool()` 会额外检查参数：只有 `read_only` 为 `True` 的调用才进入并发批次，最多 8 个同时运行。`read_only=False` 的调用串行执行，并在审批层被视为写操作。只读子代理里再派发可写子代理会被拒绝。

**按需发现模型。** 模型不知道引擎注册了哪些网关和模型。`list_subagent_models` 工具按需列出它们及推理档位，避免把整张模型表塞进系统提示词。

### 共享与隔离

| 项目 | 子代理 | 说明 |
| :--- | :--- | :--- |
| 对话历史 | 隔离 | 只收到 `task` 文本 |
| 会话文件 | 不保存 | 临时会话，结束后释放 |
| 审批回调 | 继承 | 父会话的权限档位同样约束子代理 |
| 中止信号 | 继承 | 父会话 `abort_stream()` 后子代理在下一个检查点退出 |
| 路径边界 | 继承并收紧 | 只读子代理的写操作被拒绝；溢写目录各自独立 |
| 网关与模型 | 可切换 | 必须是父引擎已注册的网关 |

父子之间通过 `ContextVar` 传递一个 `SubagentContext` 快照（父会话的引擎、网关、模型、Profile、审批回调、中止检查、嵌套深度），工具函数本身不需要任何引擎参数。

## 关键帧：一轮并发扇出

| 步骤 | 主会话 | 子代理 |
| :--- | :--- | :--- |
| 第 1 步 Thought | 主控模型返回两个 `subagent` 调用 | 尚未创建 |
| Action | 两个调用 `read_only=True`，合成一个并发批次 | 两个临时会话在线程池中同时运行，各自完成一轮 |
| Observation | 两份结果按原调用顺序回填为一条 `USER(tool_results)` | 已释放 |
| 第 2 步 Thought | 主控模型汇总并裁决 | 不存在 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `AgentTool` | `vnag/agent.py` | Agent 即工具的完整实现 |
| `run_subagent`、`list_subagent_models` | `vnag/tools/subagent_tools.py` | 模型可见的工具名为 `subagent`、`list_subagent_models` |
| `SubagentContext`、`use_subagent_context`、`validate_subagent_tool_call`、`collect_child_stream` | `vnag/tools/subagent_tools.py` | 父子上下文与只读校验 |
| `TaskAgent._build_subagent_context`、`_is_concurrent_tool` | `vnag/agent.py` | 父会话侧如何构造快照、何时允许并发 |
| `AgentEngine.add_gateway`、`list_gateways` | `vnag/engine.py` | 多网关注册 |

## 断点观察点

- `run_subagent` 入口：观察 `ctx.depth`、`ctx.force_read_only` 与解析后的目标网关。
- `TaskAgent._run_concurrent_tools`：观察两个子代理调用被同时提交。

## 对应离线测试

- `tests/test_subagent_and_skills.py`：子代理路由、只读隔离、嵌套深度。
- `tests/test_multi_gateway.py`：多网关注册与 `AgentTool` 指定网关。
- `tests/test_offline_examples.py`：本章 Demo 的冒烟测试（带 `--offline`）。
