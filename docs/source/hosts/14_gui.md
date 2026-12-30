# 第 14 章：桌面 GUI（选读）

## 学习目标

- 了解 PySide6 桌面界面 `vnag/gui/` 的文件组织与启动方式。
- 理解 `StreamWorker` 如何在线程池里跑 `stream()` 并用 Qt 信号回传，以及 `AskDialogManager` 如何在不阻塞主线程的前提下弹出提问框。
- 认识统一设置窗口 `gui/dialog/` 子包与仍在使用的兼容弹窗。

## 运行

```bash
python -m pip install -e ".[gui]"     # 旧写法 ".[ui]" 仍然有效
vnag gui                              # 兼容旧命令 vnag ui；也可以 python -m vnag
```

`vnag gui` 进入 `vnag/__main__.py`：先按 `ui_setting.json` 里保存的服务类型创建主网关；所选网关缺少可选 SDK 时，弹窗提示安装方法并打开网关配置对话框让你换一个；然后注册其余已配置的网关并打开主窗口。

如果想在自己的脚本里嵌入窗口，可以参考 `examples/gui/run_chat_gui.py`。它读取运行目录里的 `connect_openai.json`，需要真实 API Key：

```{literalinclude} ../../../examples/gui/run_chat_gui.py
:language: python
:pyobject: main
```

三个要点：先用 `vnag.gui.qt.create_qapp()` 创建 `QApplication`，再创建 `AgentEngine` 并 `init()`，最后用 `vnag.gui.window.MainWindow(engine)` 打开窗口，并把 `aboutToQuit` 连到 `window.cleanup`，保证退出时排空工作线程、关闭引擎与 MCP。

GUI 启动时默认使用 `~/.vnag/` 保存网关配置、界面偏好和 `sessions.db`。从不同项目启动都能看到同一份会话列表。项目选择只影响新会话，打开历史会话时仍绑定原工作目录。目录缺失或不可用时可只读查看原文。

多个会话同时加载同一网关的模型时，会共享最先查到的非空列表。某个会话先查空或查询失败，其他会话随后查到的列表也能补上空白的模型选择框。若设置页已刷新或清空列表，聊天栏会忽略迟到的旧结果。切换网关后若没有可用的常用模型，可以在设置中添加模型，或切回原网关再发送。草稿会保留。

长会话先显示最近一页，按“更早”和“更新”向前或向后翻页。分叉位置按完整历史计算，导出 Markdown 包含其他页面的对话。

输入 `/` 可以选择当前会话的[技能](../extend/09_mcp_skills.md#使用技能)。选中后补充问题、添加附件并发送，也可以直接输入 `/office 检查表格公式`。运行中或项目指令待确认时，技能草稿会保留到你再次发送。

### 离线查看 Mermaid 图表

桌面界面使用安装包内的 Mermaid 渲染对话中的 `mermaid` 代码块，无需访问 CDN。打开本地历史会话时也可以切换图表与源码、放大查看。图表语法有误时，界面会显示源码和错误提示。

随包提供的 [Mermaid 11.17.2](https://www.npmjs.com/package/mermaid/v/11.17.2) 脚本与 MIT 许可证位于 `vnag/gui/resources/` 下的 `mermaid.min.js` 和 `mermaid.LICENSE.txt`。

## 原理

### 文件组织

| 文件 | 职责 |
| :--- | :--- |
| `vnag/gui/qt.py` | PySide6 导入收口与 `create_qapp()` |
| `vnag/gui/window.py` | `MainWindow`：会话列表、会话切换、退出清理 |
| `vnag/gui/widget.py` | `AgentWidget`：单个会话的对话区、输入区与状态；同时重导出常用弹窗 |
| `vnag/gui/worker.py` | `StreamWorker`、`CompactWorker`、`ModelListWorker` 三个 `QRunnable` |
| `vnag/gui/ask.py` | `AskDialogManager`：`ask_user` 的非阻塞提问协调器 |
| `vnag/gui/chat.py` | `HistoryWidget`：基于 QtWebEngine 的 Markdown 对话渲染 |
| `vnag/gui/composer.py` | 输入框、附件芯片、斜杠与 `@` 补全 |
| `vnag/gui/sidebar.py` | 三态折叠侧栏与会话列表 |
| `vnag/gui/style.py` | 主题样式表与矢量图标 |
| `vnag/gui/factory.py` | `create_gateway()`、`register_configured_gateways()` |
| `vnag/gui/setting.py` | 读写 `ui_setting.json` |
| `vnag/gui/dialog/` | 统一设置窗口 `SettingsDialog` 与各分区页面 |

`vnag/gui/__init__.py` 与 `vnag/gui/dialog/__init__.py` 都不导入 Qt，`dialog/tree.py` 是可在无头环境测试的纯函数模块。

### `StreamWorker`：线程池与信号

`AgentWidget` 把每轮对话包装成一个 `StreamWorker` 提交到 `QThreadPool`。`StreamWorker.run()` 在池线程里迭代 `agent.stream()`，按字段与事件通过 `StreamSignals` 发信号：

| 信号 | 来源 |
| :--- | :--- |
| `content`、`thinking` | 正文与思考增量 |
| `usage` | 用量累计 |
| `tool_start`、`tool_end`、`tool_detail` | `TOOL_START`、`TOOL_END` 事件与工具参数摘要 |
| `warning` | `WARNING` 事件；致命告警码同时标记本轮失败 |
| `steer_injected` | `STEER` 事件 |
| `error` | `ERROR` 事件或执行异常 |
| `title`、`finished` | 标题生成与本轮结束 |

Qt 信号跨线程时自动排队到接收者所在线程，因此控件只在主线程被更新。用户点击停止时，主线程调用 `agent.abort_stream()`，并将尚未注入的排队转向文本与附件回填到输入框（不覆盖新草稿、不自动重发）；切换会话或关闭窗口时则直接丢弃未消费队列。在生成过程中继续发送，会通过 `agent.steer()` 排队为转向消息。

GUI 目前不为会话安装 `approve` 审批回调，新会话中的工具调用直接执行。需要逐次确认写入或命令时，请使用 TUI 或 ACP。

### `AskDialogManager`：反向等待

`ask_user` 在工具线程里同步调用 `ask_handler`，而对话框必须在主线程创建。`MainWindow` 为每个会话设置 `agent.ask_handler = ask_manager.create_handler(session_id, ...)`。处理器被调用时，向主线程发一个排队信号请求建框，然后在工具线程里等待用户作答；本轮已取消或窗口关闭时立即返回空字符串，不会弹出迟到的对话框。1.0 开发快照中该方法曾用另一个名称，对照见第 18 章迁移指南。

### 设置窗口与兼容弹窗

统一设置窗口是 `vnag.gui.dialog.settings.SettingsDialog`，分区页面分别在 `general`、`ai`、`gateway`、`model`、`profile`、`tool` 模块中，卡片控件在 `card`，工具树纯函数在 `tree`。

`vnag/gui/dialog/legacy.py` 收纳 5 个独立弹窗，并由 `vnag.gui.widget` 重导出，旧代码的 `from vnag.gui.widget import ErrorDialog` 等写法继续可用：

- `ErrorDialog` 是**当前在用**的错误弹窗，`AgentWidget` 在流式请求失败或上下文压缩失败时用它展示脱敏后的错误详情。
- `GatewayDialog`、`ModelDialog`、`ProfileDialog`、`ToolDialog` 是旧版设置对话框的薄外壳，保留原构造签名，内部复用统一设置窗口的分区页面。其中 `GatewayDialog` 仍用于启动时缺少网关 SDK 的回退流程。

## 管理项目指令

在会话顶栏的「更多」菜单中选择「项目指令（AGENTS.md）」。确认工作目录和接收模型，选择读取文件，核对字节数与指纹后确认启用。同一菜单可重新读取、确认新版或关闭项目指令。重启恢复后，首次发送前须重新确认或关闭。切换网关或模型前先关闭。

## 关键帧：一轮对话的线程切换

| 线程 | 事件 |
| :--- | :--- |
| 主线程 | 用户发送，`AgentWidget` 创建 `StreamWorker` 并提交到 `QThreadPool` |
| 池线程 | 迭代 `stream()`，每帧发出 `content` 等信号 |
| 主线程 | `HistoryWidget` 合并增量后刷新渲染 |
| 池线程 | 工具调用 `ask_user`，`AskDialogManager` 请求主线程建框并等待 |
| 主线程 | 用户作答，处理器返回答案，池线程继续 |
| 池线程 | 本轮结束发出 `finished`；主线程保存状态、更新会话列表 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `MainWindow`、`MainWindow.cleanup` | `vnag/gui/window.py` | 会话生命周期与退出清理 |
| `AgentWidget` | `vnag/gui/widget.py` | 发送、停止、转向、错误展示 |
| `StreamWorker`、`StreamSignals` | `vnag/gui/worker.py` | 线程与信号桥接 |
| `AskDialogManager.create_handler`、`request_answer` | `vnag/gui/ask.py` | 非阻塞提问 |
| `SettingsDialog` | `vnag/gui/dialog/settings.py` | 统一设置窗口 |
| `ErrorDialog`、`GatewayDialog` | `vnag/gui/dialog/legacy.py` | 在用的独立弹窗 |
| `create_qapp` | `vnag/gui/qt.py` | 应用创建 |

## 断点观察点

- `StreamWorker.run` 的事件分派处：观察每帧发出的信号。
- `AskDialogManager.request_answer`：观察当前线程与等待逻辑。

## 对应离线测试

- `tests/test_ui_phase4.py`：主窗口、设置窗口与工作线程（需要 PySide6，缺失时跳过）。
- `tests/test_ui_wave51b.py`：对话区与输入区的界面行为。
- `tests/test_offline_examples.py`：包含本章示例的静态导入检查。
