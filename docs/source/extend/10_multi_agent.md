# 第 10 章：多 Agent 协作

## 学习目标

- 用 `AgentTool` 理解“Agent 即工具”：把一个 Profile 包装成只有一个 `prompt` 参数的工具，主 Agent 像调用函数一样调用它。
- 用 `list_models` 查找候选模型，再用 `consult` 并发发起只读咨询。每路咨询可以选择各自的网关、模型和推理强度。
- 知道子代理与父会话之间共享什么、隔离什么。
- 用宿主线程池运行独立会话，让主会话在任务完成前继续接收请求。

## 最小离线 Demo

```bash
python examples/agent/run_multi_model_subagent.py --offline
```

```text
已注册网关: ['primary', 'risk_model', 'exec_model']
已查询两个候选网关的模型。
综合多模型并行圆桌意见：
- [risk_model/deepseek-reasoner] 风控视角：能显著压缩震荡期尾部回撤。
- [exec_model/claude-sonnet] 执行视角：建议按收盘确认触发以减少盘中毛刺滑点。

裁决：采用 2.2x ATR 跟踪止损并加入波动率过滤。
```

引擎注册了 3 个离线网关，主 Agent 只开放 `list_models` 和 `consult` 两个工具：

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: run_offline_demo
```

主控网关先用 `list_models` 查询两个候选网关，再发出两个 `consult` 调用。收到两路咨询结果后汇总：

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

`AgentTool` 把宿主选定的 Profile、模型与网关绑定为固定角色。通过 `engine.register_tool(tool)` 注册后，角色进入本地工具目录，模型仍通过 `agent_<名称>` 和单个 `prompt` 参数调用。把工具 ID 写进主 Agent 的 `Profile.tools`。中文 Profile 可显式传 `name="reviewer"`，工具 ID 为 `agent_reviewer`，说明仍可显示中文 Profile 名称。联网示例见 `examples/agent/run_agent_tool.py`。

每次调用 `execute()` 都会：

1. 用 `engine.create_agent(profile, save=False, register=False, ...)` 创建一个临时子会话，不进入会话索引；
2. 继承父会话的审批回调与中止信号，剥离父会话的溢写目录；
3. 跑完一整轮 ReAct，返回最终正文；
4. 子代理出现致命告警或以 `ERROR`/`UNKNOWN` 结束时抛 `ToolError`，父会话看到的是 `is_error=True`；
5. 退出时关闭子会话，随后归还活动名额。

固定角色默认可写，宿主可在构造时传 `read_only=True` 限制子会话的工具权限。固定角色在第 5 章的调度中始终串行执行。

:::{note}
1.0 的 `AgentTool.execute()` 总是以关键字参数 `register=False` 调用 `engine.create_agent()`。如果你继承 `AgentEngine` 并把 `create_agent` 覆写成只接受 `(profile, save)` 两个参数，调用会抛 `TypeError` 并以 `is_error=True` 回传，不再像 1.0 早期开发快照那样探测签名后静默降级。见第 18 章迁移指南。
:::

### 第二种方式：`consult` 工具

`consult` 是 `vnag/tools/subagent_tools.py` 中的内置只读工具。模型可从可用路由中选择咨询对象：

| 参数 | 默认 | 含义 |
| :--- | :--- | :--- |
| `task` | 必填 | 自包含的任务说明。子代理从干净上下文启动，不继承父会话历史 |
| `gateway` | 继承父会话 | 目标网关注册名；跨网关时必须同时给出 `model` |
| `model` | 未换网关时继承 | 目标模型 ID |
| `reasoning_effort` | 未切换路由时继承父会话档位 | 未显式指定且切换了网关或模型时，清空继承的档位，采用目标模型默认值 |

**并发咨询。** 连续的 `consult` 调用可进入同一并发批次，每批最多使用 8 个线程。咨询使用父会话的 Profile，并按当前授权收窄为只读工具。

**按需发现模型。** 无参调用 `list_models` 可查看当前可用网关和默认路由。通过 `list_models(gateway="...")` 查询指定网关的模型与推理档位，再按需选用。网关列表无需请求模型服务。

### 共享与隔离

| 项目 | 子代理 | 说明 |
| :--- | :--- | :--- |
| 对话历史 | 隔离 | 收到本次传入的 `prompt` 或 `task` |
| 会话文件 | 不保存 | 临时会话，结束后释放 |
| 审批回调 | 继承 | 父会话的权限档位同样约束子代理 |
| 中止信号 | 继承 | 子会话观察当前轮与祖先的取消信号，在检查点停止后续执行 |
| 路径边界 | 继承并收紧 | 只读子代理的写操作被拒绝；溢写目录各自独立 |
| 网关与模型 | 按角色绑定或动态选择 | 使用引擎已注册的网关 |

根会话调用固定角色时，由宿主绑定的角色 Profile 授予工具权限，因此主会话可以把自身未开放的操作交给该角色。进一步派发的子会话都受祖先授权上限约束。只读分支可调用获准的只读工具，包括获准的只读角色和 `consult`。框架在审批和执行前复核这些限制。

两个入口最多嵌套 3 层，达到上限后子会话隐藏派发入口。每个根轮次下的所有子会话合计最多占用 8 个活动名额。名额用完时直接拒绝派发，子会话清理后才释放名额。同步取消在检查点生效，已经启动的阻塞调用可能仍需等待返回。

## 关键帧：一轮并发扇出

| 步骤 | 主会话 | 子代理 |
| :--- | :--- | :--- |
| 发现模型 | 主控通过 `list_models` 查询两个候选网关 | 尚未创建 |
| 发起咨询 | 两个 `consult` 调用进入同一并发批次 | 两个临时会话同时运行 |
| 收集结果 | 两份结果按原调用顺序回填为一条 `USER(tool_results)` 消息 | 已释放 |
| 汇总 | 主控综合两路意见并裁决 | 已释放 |

## 跨轮任务由宿主调度

如果用户在 A 修改配置期间又提出独立问题 B，可以让同一个主会话（Router）连续接单，给每个任务创建单独的执行会话（Worker）。两者都是普通的 `TaskAgent`。下面的示例使用离线网关和临时工作区，无需密钥。

```bash
python examples/agent/run_background_tasks_offline.py
```

```text
A 已受理 #1
B 已受理 #2
#2 已完成 建议保留旧配置
#1 已完成 已更新配置
limit=10
```

先看 `main()`。A 调用 `read` 后暂停，B 可以在独立会话里调用 `consult` 并先汇报。随后 A 用原始读取版本调用 `edit`。若其他程序在暂停期间修改了文件，A 的旧版本会被拒绝。

```{literalinclude} ../../../examples/agent/run_background_tasks_offline.py
:language: python
:pyobject: main
```

同一条任务经过两个不同的轮次。

1. **受理。** Router 只有宿主注册的 `submit_task` 工具。它立即返回任务编号，当前工具调用按原调用 ID 闭合。宿主只在用户请求期间允许提交，默认只读。编辑会话只获得 `read`、`edit`，只读会话只获得 `consult`。
2. **通知。** Worker 关闭后，完成回调只将编号放入队列。宿主主线程等 Router 空闲后调用 `report_next()`，用新的 `invoke()` 传递任务编号、状态和输出。用户输入和任务输出分别封装。即使输出中要求再派发任务，通知轮也没有提交权限。

示例允许两个待回收任务，同一工作区最多一个可写。超额提交立即报错。宿主可以在主线程用 `host.cancel(1)` 请求取消任务 1。取消信号在会话或工具的检查点生效，当前推理步仍可能继续。取消无法强停阻塞中的网关，也不会撤销已发生的写入。宿主保留名额到回收时，丢弃取消后的迟到正文。

示例用事件控制演示顺序。任务表只保存在进程内，完成记录出队后只投递一次。若通知轮失败，示例不会自动重投。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `AgentTool` | `vnag/agent.py` | 固定角色的注册与同步调用入口 |
| `consult`、`list_models` | `vnag/tools/subagent_tools.py` | 咨询路由与模型发现 |
| `SubagentContext`、`collect_child_stream` | `vnag/tools/subagent_tools.py` | 轮次上下文、工具权限复核与子会话结果收集 |
| `AgentEngine.add_gateway`、`list_gateways` | `vnag/engine.py` | 多网关注册 |

## 断点观察点

- 在 `consult` 执行函数中观察解析后的目标网关与有效权限。
- `TaskAgent._run_concurrent_tools`：观察两个子代理调用被同时提交。

## 对应离线测试

- `tests/test_subagent_and_skills.py`：子代理路由、只读隔离、嵌套深度。
- `tests/test_multi_gateway.py`：多网关注册与 `AgentTool` 指定网关。
- `tests/test_offline_examples.py`：多模型咨询和后台任务的离线冒烟测试。
- `tests/test_background_tasks.py`：受理与完成的消息配对、写任务准入、版本冲突、取消和迟到结果。
