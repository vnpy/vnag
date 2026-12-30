# 第 13 章：全屏 TUI（选读）

## 学习目标

- 了解 Textual 全屏终端界面 `VnagApp` 的文件组织。
- 理解 `TurnRunner` 如何把同步的 `stream()` 桥接到 Textual 的异步事件循环。
- 掌握斜杠命令与快捷键，知道它们分别落到内核的哪个方法。

## 运行

TUI 需要 Textual：

```bash
python -m pip install -e ".[tui]"
vnag cli          # 交互模式，等价于 vnag tui
```

它与无头 CLI 共用 `--home-dir`、`--cwd`、`--gateway`、`--model`、`--profile`、`--reasoning`、`--continue`、`--resume` 等参数（第 12 章），权限模式默认 `auto_edits`。未安装 Textual 时会提示 `pip install "vnag[tui]"` 并以退出码 2 退出。

TUI 需要真实模型配置，本章没有离线 Demo；界面行为由 `tests/test_tui_app.py` 用 Textual 的无头测试驱动覆盖。

## 原理

### 文件组织

| 文件 | 职责 |
| :--- | :--- |
| `vnag/tui/app.py` | `VnagApp` 主应用、布局、快捷键，以及启动入口 `run_tui()` |
| `vnag/tui/worker.py` | `TurnRunner`（工作线程）、`TuiTurnTracer`（工具卡片）、`InteractionGate`（审批与提问握手），以及线程到界面的消息类型 |
| `vnag/tui/handlers.py` | 斜杠命令的具体实现，入口 `dispatch_slash_command()` |
| `vnag/tui/commands.py` | 命令清单 `SlashCommandSpec`、命令补全与图片附件解析 |
| `vnag/tui/modals.py` | 审批、提问、选择器三种模态框 |
| `vnag/tui/widgets.py`、`status.py`、`banner.py` | 对话区控件、状态栏、欢迎头 |
| `vnag/tui/history.py`、`clipboard.py` | 输入历史与剪贴板 |
| `vnag/tui/theme.tcss` | Textual 样式表 |

整个包只在交互模式下才被导入，`vnag cli --task` 与核心模块不依赖 Textual。

### 同步内核与异步界面的桥

Textual 运行在 `asyncio` 事件循环上，`TaskAgent.stream()` 却是会阻塞的同步生成器。`TurnRunner.start_chat_turn()` 为每轮启动一个工作线程迭代 `stream()`，把每一帧转换成小型消息对象（`StreamTextChunk`、`ToolCardStarted`、`ToolCardFinished`、`TurnNotice`、`SteerInjected`、`TurnFinished` 等），经 `post_message()` 投递给事件循环。界面只在事件循环里更新，工作线程从不直接操作控件。

工具审批和 `ask_user` 提问需要反方向等待：工作线程里的回调把请求（`ApproveRequested`、`AskUserRequested`）投递给界面，再阻塞等待 `InteractionGate` 里对应的 Future；界面弹出模态框，用户作答后完成 Future，工作线程继续执行。审批框提供 `allow_once`、`allow_always`、`deny`、`deny_always` 四种选择，后两种“总是”会写入会话级的允许或拒绝集合（第 8 章的 `approved_tools`、`denied_tools`）。

`TuiTurnTracer` 继承 `LogTracer`，在 `on_tool_start()` 拿到完整 `ToolCall`，为 `write`、`edit`、`apply_patch` 渲染拟议 Diff，在 `on_tool_end()` 闭合卡片。

### 斜杠命令

| 命令 | 落到内核 |
| :--- | :--- |
| `/new`、`/sessions [id]` | `create_agent()`、`get_agent()` |
| `/model [id]`、`/gateway [name]`、`/reasoning [effort\|default]` | `set_model()`、`set_gateway()`、`set_reasoning_effort()` |
| `/permission [mode]` | 切换四档权限模式 |
| `/profile [name]` | 切换 Profile，新建会话 |
| `/fork [name]` | `TaskAgent.fork()` |
| `/compact` | `TaskAgent.compact()` |
| `/reload [mcp <server>]` | `reload_skills()` 或 `reconnect_mcp_server()` |
| `/export [path]` | 导出为工作区 Markdown 文件 |
| `/title` | `generate_title()` |
| `/stats` | 会话统计、Token 与窗口占用 |
| `/tasks [ID]`、`/cancel <ID>` | 列出本会话的后台任务、查看详情或请求取消，支持编号补全 |
| `/copy [n]`、`/clear`、`/help`、`/exit` | 界面操作 |

在输入框键入 `/` 还能查看当前 Profile 允许点名的[技能](../extend/09_mcp_skills.md#使用技能)。选中后补全名称，继续输入问题再发送。与宿主命令同名时优先执行命令。运行中提交技能会保留草稿，不会作为插话发送。

新增、移除或修改技能后，执行 `/reload`。刷新成功后，斜杠补全与当前欢迎页会同步显示可点名的技能。刷新通知统计所有加载成功的技能，因此数量可能更多。

### 后台任务

在 `vnag tui` 或交互式 `vnag cli` 中，可以要求全能助手“在后台审查配置，返回任务编号后继续讨论发布计划”。模型用 `delegate(background=true)` 提交任务。前台生成期间也可以输入 `/tasks` 查看列表，输入 `/tasks 1a2b3c4d` 查看状态和结果，或用 `/cancel 1a2b3c4d` 单独请求取消。请将示例编号换成列表中的编号。`Esc` 只中止当前前台轮。

界面只提示当前会话的任务终态。切换会话后原任务继续，切回可用 `/tasks` 查询。命令和完成提示均不触发模型请求。后台操作需要人工审批时会被拒绝，请在前台执行。退出自带 TUI 后，未完成任务会收到取消信号，任务列表随进程结束而清空。详见[跨轮后台委派](../extend/10_multi_agent.md#跨轮后台委派)。

### 恢复已压缩的会话

`/sessions` 只列出当前工作区的会话。重开长会话时，界面显示摘要和活动消息，并恢复最近的待办。`/stats` 显示包含归档历史的消息数和累计用量。`/export` 读取完整已提交记录，分叉也可复制归档历史，耗时会随会话长度增加。

`Ctrl+R` 搜索的是用户输入历史。模型回查会话正文需宿主单独注册并授权第 4 章的 `search_history`。

### 快捷键

| 快捷键 | 作用 |
| :--- | :--- |
| `Ctrl+C` | 有选中内容时复制；生成中时中止（`abort_stream()`）；否则清空输入 |
| `Esc` | 取消补全或中止当前轮 |
| `Shift+Tab` | 循环切换推理档位 |
| `Ctrl+R` | 搜索输入历史 |
| `Ctrl+O` / `Ctrl+T` | 折叠或展开工具卡片 / 思考块 |
| `Ctrl+L` | 清屏（不删除会话） |
| `Ctrl+Q` | 退出并释放引擎 |

生成过程中继续输入并发送，内容会通过 `steer()` 作为转向消息排队（第 6 章）。

## 管理项目指令

重开已绑定项目指令的会话后，首次发消息或执行 `/compact` 时，先选择核验原版、采用当前文件版本或解除绑定。按 Esc 可取消。弹窗不会清空草稿或自动发送，确认后请再次按回车提交。

在可信工作区用 `/agents on` 读取根目录的 `AGENTS.md` 并授权发送给当前模型。`/agents` 显示状态和已记录的指纹。检查过磁盘上的新版后，用 `/agents reload` 明确换版，或用 `/agents off` 解除。请先结束本轮与后台任务。切换网关或模型前先解除绑定。启动时也可以使用[无头 CLI 的两个项目指令参数](12_headless_cli.md)。

## 关键帧：一次需要审批的写入

| 线程 | 事件 |
| :--- | :--- |
| 工作线程 | `stream()` 进入 Action，`TuiTurnTracer.on_tool_start()` 发出 `ToolCardStarted`，界面画出 Diff 卡片 |
| 工作线程 | 审批回调判定为 `ask`，投递 `ApproveRequested` 后阻塞在 `InteractionGate` |
| 事件循环 | 弹出 `ApproveModal`，用户选择 `allow_once` |
| 工作线程 | Future 完成，工具执行，`on_tool_end()` 发出 `ToolCardFinished` |
| 事件循环 | 卡片显示结果；轮次结束后收到 `TurnFinished` |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `VnagApp`、`run_tui` | `vnag/tui/app.py` | 启动、绑定、消息处理 |
| `TurnRunner`、`TuiTurnTracer`、`InteractionGate` | `vnag/tui/worker.py` | 线程桥接 |
| `dispatch_slash_command` | `vnag/tui/handlers.py` | 命令分派 |
| `SlashCommandSpec` | `vnag/tui/commands.py` | 斜杠命令清单 |
| `extract_at_path_partial`、`match_workspace_paths` | `vnag/host/completion.py` | 与 GUI 共用的 `@` 工作区路径补全 |
| `ApproveModal`、`AskUserModal`、`PickerModal` | `vnag/tui/modals.py` | 模态框 |

## 断点观察点

- `TurnRunner._run_chat_worker`：在工作线程里逐帧观察 `delta`。
- `InteractionGate` 的等待处：观察工作线程如何阻塞、何时被唤醒。

## 对应离线测试

- `tests/test_tui_app.py`：应用启动、命令、审批与提问交互。
