# 第 10 章：多 Agent 协作

## 学习目标

- 用 `AgentTool` 绑定固定角色，了解如何用 `delegate` 调用获准的角色。
- 用 `list_models` 查找候选模型，再用 `delegate` 并发发起只读咨询。每路咨询可以选择各自的网关、模型和推理强度。
- 在宿主接收子任务进度，了解进度通知与结果回填的顺序。
- 知道子代理与父会话之间共享什么、隔离什么。
- 配置后台委派，让主会话在任务完成前继续接收请求。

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

引擎注册了 3 个离线网关，主 Agent 只开放 `list_models` 和 `delegate` 两个工具。

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: run_offline_demo
```

主控网关先用 `list_models` 查询两个候选网关，再发出两个 `delegate` 调用。收到两路咨询结果后汇总。

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: _OfflineDemoGateway.stream
```

不带 `--offline` 运行时，脚本读取运行目录中的 `connect_openai.json`（可选再加 `connect_deepseek.json`）调用真实模型，并通过 `/ask-all` 点名随包技能，会产生费用。

## 原理

### 自由咨询与固定角色

模型统一使用 `delegate` 派发任务。省略 `agent` 时，框架使用父会话的 Profile 并按授权收窄为只读工具。同一批中连续的自由咨询可并发执行，每批最多使用 8 个线程。

| 参数 | 默认 | 含义 |
| :--- | :--- | :--- |
| `task` | 必填 | 自包含的任务说明。子代理从干净的上下文启动 |
| `agent` | 省略时发起自由咨询 | 固定角色 ID，取自工具定义列出的获准角色 |
| `gateway` | 继承父会话 | 自由咨询的网关注册名，跨网关时须同时给出 `model` |
| `model` | 未换网关时继承 | 自由咨询的目标模型 ID |
| `reasoning_effort` | 未切换路由时继承 | 自由咨询的推理档位。切换网关或模型后省略此参数会采用目标模型默认值 |
| `background` | `false` | 配置了 `TaskManager` 的根会话可传 `true`，立即取得任务编号 |

无参调用 `list_models` 可查看当前可用网关和默认路由。通过 `list_models(gateway="...")` 查询指定网关的模型与推理档位。网关列表无需请求模型服务。

### 注册与授权固定角色

`AgentTool` 将固定角色的 Profile、模型和网关绑定为一个本地执行目标。用已经初始化的 `engine` 和模型名 `model_name` 注册角色，再将角色 ID 加入主会话的 `Profile.tools`。

```python
from vnag.agent import AgentTool
from vnag.object import Profile

reviewer = AgentTool(
    engine=engine,
    profile=Profile(name="审查助手", prompt="审查代码并列出依据。", tools=["read"]),
    model=model_name,
    name="reviewer",
    description="检查代码及测试覆盖",
    read_only=True,
)
engine.register_tool(reviewer)

main_profile = Profile(
    name="主助手",
    prompt="需要独立审查时，请委派给审查助手。",
    tools=[reviewer.name],
)
```

这份配置只授权 `agent_reviewer`。模型收到的工具名是 `delegate`，调用时传入 `{"task": "审查本次修改", "agent": "agent_reviewer"}`。若还需要自由咨询，在 `tools` 中另加 `"delegate"`。只有角色权限时 `agent` 必填，两类权限都具备时可以省略。没有派发权限时，模型清单会隐藏 `delegate`。

角色 ID 以 `agent_` 开头，构造时从 `name` 或 Profile 名称取值，再把其中的下划线换成连字符。名称只允许 ASCII 字母、数字、下划线和连字符。角色 Profile 和说明允许使用中文。模型选定固定角色时传 `task` 和 `agent`，启用后台委派时还可传 `background`。权限和路由均由宿主绑定，前台固定角色串行执行。宿主可用 `read_only=True` 收窄角色可执行的工具。

Python 宿主可直接调用 `reviewer.run("审查本次修改")`，也可传入 `path_policy` 单独指定路径边界。通过 `engine.get_tool_schemas()` 可以查看宿主工具目录，其中仍列出 `agent_reviewer`。低层调用直接使用这个名称与 `{"task": "..."}`，宿主负责授权。模型会话按角色审批和追踪，历史中的调用和结果使用模型看到的 `delegate` 名称。

每次委派创建一个临时 `TaskAgent` 跑完一轮，结束后关闭会话并归还活动名额。固定角色返回原始正文，自由咨询可附普通告警。致命告警或 `ERROR`、`UNKNOWN` 终态会生成错误结果。

### 共享与隔离

| 项目 | 子代理 | 说明 |
| :--- | :--- | :--- |
| 对话历史 | 隔离 | 收到本次传入的 `task` |
| 会话文件 | 不保存 | 临时会话，结束后释放 |
| 审批回调 | 继承 | 父会话的权限档位同样约束子代理 |
| 中止信号 | 按任务模式绑定 | 前台子会话观察当前轮与祖先的取消信号。后台任务绑定由任务编号管理的独立取消信号 |
| 路径边界 | 继承并收紧 | 只读子代理的写操作被拒绝；溢写目录各自独立 |
| 网关与模型 | 按角色绑定或动态选择 | 使用引擎已注册的网关 |

根会话调用固定角色时，由宿主绑定的角色 Profile 授予工具权限，因此主会话可以把自身未开放的操作交给该角色。进一步派发的子会话都受祖先授权上限约束。只读分支可以继续发起获准的自由咨询或委派给获准的只读角色。框架在审批和执行前复核这些限制。

两类委派共用最多 3 层的嵌套上限，达到上限后子会话隐藏派发入口。每个根轮次下的所有子会话合计最多占用 8 个活动名额。名额用完时直接拒绝派发，子会话清理后才释放名额。同步取消在检查点生效，已经启动的阻塞调用可能仍需等待返回。

## 关键帧：一轮并发扇出

| 步骤 | 主会话 | 子代理 |
| :--- | :--- | :--- |
| 发现模型 | 主控通过 `list_models` 查询两个候选网关 | 尚未创建 |
| 发起咨询 | 两个省略 `agent` 的 `delegate` 调用进入同一并发批次 | 两个临时会话同时运行 |
| 收集结果 | 两份结果按原调用顺序回填为一条 `USER(tool_results)` 消息 | 已释放 |
| 汇总 | 主控综合两路意见并裁决 | 已释放 |

## 接收子任务进度

运行离线演示时加上 `--show-progress`，可在 stderr 查看两个子任务的状态和耗时。主会话的回答仍写入 stdout。

```bash
python examples/agent/run_multi_model_subagent.py --offline --show-progress
```

用 Python 嵌入时，将同步回调传给 `engine.create_agent(profile, on_subagent_progress=handler)`，其中 `handler` 接收一个 `vnag.object.SubagentProgress` 对象。恢复会话后可给 `agent.on_subagent_progress` 赋值。该属性默认为 `None`，通过 `fork()` 创建的会话会继承当前回调。离线演示使用以下回调。

```{literalinclude} ../../../examples/agent/run_multi_model_subagent.py
:language: python
:pyobject: _print_subagent_progress
```

| 字段 | 用途 |
| :--- | :--- |
| `session_id`、`turn_id` | 标识父会话和当前轮。界面异步消费时可用它们过滤上一轮的通知 |
| `step`、`call_index` | 定位父轮的工具调用。步骤从 1 起，调用下标从 0 起，涵盖本步所有工具。用它们区分 `call_id` 为空或重复的调用 |
| `call_id`、`name`、`child_id` | 原始调用 ID、实际执行目标名和临时子会话 ID |
| `gateway`、`model` | 子会话解析后的网关和模型 |
| `status`、`elapsed_ms`、`usage` | 当前状态、以毫秒计的耗时、子会话自身流式输出中报告的用量（可能为 `None`） |

`on_subagent_progress` 只观察父会话直接派发且实际创建的前台子会话，生命周期从 `started` 到 `completed`、`failed` 或 `cancelled`。审批拒绝或网关路由校验失败时，请查看原工具结果。进度对象只包含运行元数据。

消费 `stream()` 或调用 `invoke()` 的线程串行执行回调。并发咨询中，快任务可以先报告完成，父会话仍等同批工具结算后才按原调用顺序回填结果。界面宿主可以在回调中把进度投递给自己的事件循环。若回调抛出普通异常，引擎记录含异常类型的警告并停用本轮回调，工具执行和后续轮次照常进行。

中止时，尚未结算的子会话可收到 `cancelled`。这表示父轮已经取消，阻塞中的同步调用仍可能需要等待返回。前一轮退出后，迟到的子任务进度会被丢弃。

## 跨轮后台委派

### 在 TUI 和 ACP 中使用

`vnag tui`、交互式 `vnag cli` 和 `vnag acp` 默认开启后台任务。对全能助手说“请在后台检查配置，先告诉我任务编号”。模型仍通过 `delegate` 发起委派，只有传入 `background=true` 才会立即取得编号。之后可以继续与主会话对话。

| 本地命令 | 作用 |
|---|---|
| `/tasks` | 列出本会话任务，先显示在途任务，再显示最近结束的任务 |
| `/tasks <ID>` | 查看状态、执行目标和最多 4096 字符的脱敏结果预览 |
| `/cancel <ID>` | 请求协作取消，任务退出前显示“取消中” |

可以输入完整编号，也可使用至少 8 位的唯一前缀。短编号重复时，`/tasks` 会显示完整编号。宿主只推送状态提示，命令和提示均不追加模型请求。TUI 生成期间也能执行命令，ACP 客户端须等前台 `session/prompt` 结束后再提交命令。

这两个宿主在提交时固定后台权限模式和拒绝记录。后台不会弹出审批框或发起 `ask_user`，也不会借用前台的“总是允许”。需要人工审批的工具会向子代理返回错误。`auto_edits` 只自动批准符合当前工作区策略的文件编辑。只读咨询始终不能写入。

### 接入 Python 宿主

在 Python 宿主中从 `vnag.engine` 导入 `TaskManager`，通过 `AgentEngine(..., task_manager=manager)` 启用后台委派。任务状态保存在本进程中。每个调度器可配置 1 到 8 个工作线程，按发起会话隔离状态与结果。启用后，根会话可以用 `delegate(task="审查配置", background=True)` 发起自由咨询，或用 `delegate(task="更新配置", agent="agent_editor", background=True)` 调用已授权的固定角色。工具立即返回含 `task_id` 和 `status` 的 JSON，当前工具调用按原 ID 闭合。主会话可以继续受理新输入。

宿主可用 `manager.list_tasks(session_id)` 获取当前快照，按会话 ID 和任务编号调用 `manager.status()`、`manager.cancel()` 和 `manager.wait()`。启用调度器后，`engine.get_profile("全能助手")` 返回的内置预设包含 `task_status`、`task_cancel` 和 `task_wait`。自定义 Profile（包括同名磁盘配置）仍需逐项授权。任务状态包括 `running`、`cancelling`、`completed`、`failed` 和 `cancelled`。等候超时时返回当时的任务状态，任务继续运行。等待上限为 60 秒，传入 0 可立即取得状态。父轮在受理前中止时，调度器会拒绝本次提交。受理后，单独中止前台轮不会取消后台任务。

`TaskManager(on_complete=handler)` 接收各会话的任务终态。卸载会话会停止后续投递，已经进入的回调仍可能完成。也可以调用 `unsubscribe = manager.subscribe(session_id, handler)` 订阅单个会话，离开时调用 `unsubscribe()`。两个通道可并存。同步回调在工作线程中接收 `TaskReport`，应迅速将通知入队。`target` 标识执行角色或网关和模型。退订时已经发出的通知仍可能抵达，界面显示前应核对当前会话绑定。

需要模型组织汇报时，宿主在原主会话空闲时调用 `router.report_task(task_id)`，另开一轮汇报该任务的结果，每个任务至多投递一次。通知轮的工具目录为空，任务输出作为待汇报的数据传入。

如果会话忙，`report_task()` 会抛出 `RuntimeError`。保留任务编号，空闲时重试。通知作为新输入提交后即视为已投递，随后模型生成失败也不会再次写入。任务结果仅在内存中保留，每个调度器保留最近 128 项终态记录。关闭或卸载会话会清理它的结果并请求取消在途任务，分支和重新加载的会话无法接管旧任务。已写入会话的工具回执和汇报内容仍按正常历史保存。

```python
from queue import SimpleQueue
from vnag.engine import AgentEngine, TaskManager, TaskReport

completed: SimpleQueue[TaskReport] = SimpleQueue()
manager = TaskManager(max_workers=2, on_complete=completed.put)
engine = AgentEngine(gateway, task_manager=manager)
engine.init()
```

每个引擎使用自己的调度器。把 `completed` 接入宿主的事件循环，完成回调只负责入队。宿主在会话空闲时投递结果，最后调用 `engine.close()` 等待任务退出。

自由咨询沿用只读权限。固定角色沿用宿主绑定的 Profile 和审批回调。后台审批在工作线程运行。自定义宿主可设置 `agent.background_approval`，通过这个无参数同步函数在受理时生成独立的审批回调。未设置时，后台沿用父会话的 `approve`，请确保它可以从工作线程安全调用。同一调度器按工作区的解析路径限制后台写任务，每个工作区至多同时执行一个。这个限制只涵盖该调度器的后台任务，前台编辑和外部进程也能修改文件，整篇覆盖前应协调写入顺序。写任务退出并完成清理后释放名额。取消在检查点生效，阻塞中的同步调用可能继续等待，已完成的写入会保留。

### 离线演示

离线示例使用一个临时工作区和两个后台执行名额。编辑任务 A 读取配置后暂停，只读任务 B 在独立会话中咨询并先汇报。A 恢复后会在最新文件中匹配 `limit=5`。其他行发生变化不会阻止此次替换。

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

示例将随机任务 ID 映射为显示编号 `#1`、`#2`。宿主在每轮用户输入时明确是否批准派发可写角色。该角色只获得 `read` 和 `edit`，咨询会话使用只读工具。

```{literalinclude} ../../../examples/agent/run_background_tasks_offline.py
:language: python
:pyobject: main
```

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `AgentTool` | `vnag/agent.py` | 固定角色的注册与同步调用入口 |
| `delegate`、`list_models` | `vnag/subagent.py`（`vnag/tools/subagent_tools.py` 兼容重导出） | 咨询路由与模型发现 |
| `SubagentContext`、`collect_child_stream` | `vnag/subagent.py` | 轮次上下文、工具权限复核与子会话结果收集 |
| `SubagentProgress` | `vnag/object.py` | 子任务进度对象 |
| `SubagentRun`、`SubagentReporter` | `vnag/progress.py` | 子会话计时与用量统计，父流按进度到达顺序通知宿主 |
| `TaskManager`、`TaskReport` | `vnag/task.py` | 后台任务准入、取消及完成通知，宿主仍从 `vnag.engine` 导入 |
| `AgentEngine.add_gateway`、`list_gateways` | `vnag/engine.py` | 多网关注册 |

## 断点观察点

- 在 `delegate` 执行函数中观察解析后的目标网关与有效权限。
- `TaskAgent._run_concurrent_tools`：观察两个子代理调用被同时提交。

## 对应离线测试

- `tests/test_subagent_and_skills.py`：子代理路由、只读隔离、嵌套深度。
- `tests/test_multi_gateway.py`：多网关注册与 `AgentTool` 指定网关。
- `tests/test_offline_examples.py`：多模型咨询和后台任务的离线冒烟测试。
- `tests/test_background_tasks.py`：后台委派受理、完成通知、写任务准入、外部改写和取消。
