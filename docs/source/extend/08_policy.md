# 第 8 章：安全边界：`PathPolicy` 与四档审批

## 学习目标

- 理解 `PathPolicy` 如何用真实路径（`realpath`）判定一次文件访问能否放行，哪些路径永远被硬拒绝。
- 掌握四档权限模式 `auto_edits`、`ask`、`read_only`、`full_auto` 的决策矩阵，以及各宿主的默认档位。
- 会写 `approve` 审批回调与 `ask_handler` 交互回调。

Agent 会根据模型输出去读写文件、执行命令。模型可能出错，也可能被网页内容里的恶意指令诱导（提示注入）。VNAG 的安全边界分两层：**路径层**决定文件工具能碰哪些路径，与权限档位无关，任何档位都绕不过去；**审批层**决定每次工具调用是否需要人确认。

## 最小离线 Demo

```bash
python examples/agent/run_policy_and_approval_offline.py
```

第一部分只校验路径，不打开任何文件：

```{literalinclude} ../../../examples/agent/run_policy_and_approval_offline.py
:language: python
:pyobject: show_paths
```

```text
note.txt read=True write=True
../outside.txt read=False write=False
connect_demo.json read=False write=False
.vnag/mcp_config.json read=False write=False
```

第二部分让离线网关在同一步里请求 `write` 和 `ask_user`，再用四种权限模式各跑一次。审批回调直接复用框架的纯决策函数：

```{literalinclude} ../../../examples/agent/run_policy_and_approval_offline.py
:language: python
:pyobject: run_mode
```

`ask_user` 的回答由一个固定函数代替交互界面：

```{literalinclude} ../../../examples/agent/run_policy_and_approval_offline.py
:language: python
:pyobject: answer_question
```

```text
read_only write → deny
read_only ask_user → allow
read_only write.is_error=True 回答=中文 文件存在=False
ask write → ask
ask write.is_error=True 回答=中文 文件存在=False
auto_edits write → allow
auto_edits write.is_error=False 回答=中文 文件存在=True
full_auto write → allow
full_auto write.is_error=False 回答=中文 文件存在=True
```

`ask` 模式下决策为 `"ask"`，示例的回调代替人选择了拒绝，所以文件没有写入。真实宿主会在这里弹出确认框。

## 原理

### 路径层：`PathPolicy.resolve()` 的 6 步

```{literalinclude} ../../../vnag/policy.py
:language: python
:pyobject: PathPolicy.resolve
```

1. 展开 `~`，相对路径锚定到 `cwd`，再用 `realpath` 解析符号链接与 Windows junction，按解析后的真实位置判定。
2. 路径任意一层名为 `connect_*.json` 一律拒绝，解析前后各查一次，防止用符号链接改名绕过。
3. 写入 `.git/hooks` 一律拒绝，防止植入 Git 钩子。
4. 当前会话的溢写目录只读放行（第 7 章）。这一步必须在第 5 步之前，因为溢写目录本身位于受保护的运行目录内。
5. 用户的 `~/.vnag/`、工作区下的 `.vnag/`、引擎的 `home_dir` 一律拒绝，显式白名单也无法覆盖。
6. 写入必须落在 `cwd` 内；读取可以落在 `cwd` 或构造时传入的 `read_allowlist` 内。

在这 6 步之前，`_validate_raw_path()` 已经在接触文件系统前拦截了空路径、NUL 字节、UNC 共享路径、NTFS 备用数据流和 `CON`、`NUL` 等 Windows 保留设备名。

内置的 `read`、`write`、`edit`、`apply_patch`、`glob`、`grep`、`read_image` 都经过这道检查。`run_shell` 只校验命令的工作目录，子进程自身访问什么文件不在沙箱内，因此它在审批层被当作高风险工具。

引擎级策略在 `AgentEngine(..., path_policy=...)` 传入，会话级策略在 `create_agent(..., path_policy=...)` 传入。都没传时，`resolve_path_policy()` 用当前进程目录构造一个默认策略。

### 审批层：四档权限矩阵

`evaluate_tool_permission()` 是各宿主共用的纯决策函数，返回 `"allow"`、`"deny"` 或 `"ask"`：

```{literalinclude} ../../../vnag/policy.py
:language: python
:pyobject: evaluate_tool_permission
```

工具被分成三类（`vnag.host.bootstrap.is_read_only_tool_call` 与 `is_workspace_edit_tool_call`）：

- **只读工具**：CLI、TUI 和 ACP 按实际目标的 `read_only=True` 声明放行，例如 `list_models` 和 `delegate` 的自由咨询。固定角色按自身声明审批，各角色的审批记忆彼此独立。这些宿主也把 `write_todos` 和 `get_skill` 归为只读审批。
- **工作区编辑**：`write`、`edit`、`apply_patch` 这 3 个本地文件工具，且会话的 `PathPolicy` 工作区与宿主当前目录一致。
- **其他写入与执行**：其余全部，例如 `run_shell`、MCP 工具和默认可写的固定角色。

`ask_user` 无论哪一档都直接放行。ACP 的 Plan 模式另有工具白名单。模型发现 `list_models` 可用，自由咨询和固定角色委派都受 Plan 执行限制。

| 权限模式 | 只读工具 | 工作区编辑 | 其他写入与执行 | 默认用于 |
| :--- | :--- | :--- | :--- | :--- |
| `auto_edits` | `allow` | `allow` | `ask` | 交互 TUI、ACP 服务端 |
| `ask` | `allow` | `ask` | `ask` | 需要逐次确认时手动选择 |
| `read_only` | `allow` | `deny` | `deny` | 无头 CLI（`vnag cli --task`） |
| `full_auto` | `allow` | `allow` | `allow` | `-y` / `--yes` |

`evaluate_tool_permission()` 按以下顺序判断，命中即返回。

1. `ask_user` 和只读工具直接放行，即使在会话永久拒绝列表中也一样。
2. `read_only` 拒绝其余调用，会话永久允许也不能覆盖。
3. 命中会话永久拒绝列表 `denied_tools` 时拒绝，优先于 `full_auto` 和永久允许。
4. `full_auto` 或命中会话永久允许列表 `approved_tools` 时放行。`auto_edits` 还会放行与绑定工作区匹配的编辑调用。
5. 其他调用交给用户审批。

无头 CLI 没有人可以确认，只支持 `read_only`、`auto_edits`、`full_auto`，传 `--permission-mode ask` 会以退出码 2 拒绝启动；决策为 `"ask"` 时按拒绝处理并提示改用哪个参数。桌面 GUI 目前不安装审批回调，新会话里的工具调用直接执行。

### 回调契约

| 回调 | 签名 | 绑定方式 | 约定 |
| :--- | :--- | :--- | :--- |
| `approve` | `(ToolCall) -> bool` | `create_agent(..., approve=...)`，`fork()` 自动继承 | 收到深拷贝；返回非 `bool` 或抛异常都按拒绝处理；抛 `ToolError` 时其消息作为拒绝原因交给模型 |
| `ask_handler` | `(AskPayload) -> str` | `create_agent(..., ask_handler=...)` 或 `agent.ask_handler = ...` | `ask_user` 工具执行时在工具线程里同步调用，返回用户的回答文本 |

`AskPayload` 有 `question`、`choices`、`allow_other` 三个字段。`TaskAgent._execute_tool()` 通过 `use_ask_handler()` 把会话的处理器绑定到工具线程上下文，多个会话同时运行时互不串扰。没有任何处理器时，`ask_user` 返回一段“当前环境不可用”的说明文本；无头 CLI 则显式安装了一个拒绝回调，让这次调用以 `is_error=True` 结束。

## 关键帧：同一批调用在四档下的结局

| 模式 | `write` 决策 | `write` 结果 | `ask_user` 结果 | 文件 |
| :--- | :--- | :--- | :--- | :--- |
| `read_only` | `deny` | `is_error=True` | `中文` | 不存在 |
| `ask` | `ask`，回调拒绝 | `is_error=True` | `中文` | 不存在 |
| `auto_edits` | `allow` | 成功 | `中文` | 已写入 |
| `full_auto` | `allow` | 成功 | `中文` | 已写入 |

被拒绝的 `write` 仍然有配对的 `ToolResult`，模型能看到拒绝原因并据此调整回答。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `PathPolicy`、`PathAccessError`、`resolve_path_policy`、`use_path_policy` | `vnag/policy.py` | 路径判定与上下文绑定 |
| `evaluate_tool_permission`、`VALID_PERMISSION_MODES`、`WORKSPACE_EDIT_TOOLS`、`matches_workspace_policy` | `vnag/policy.py` | 四档权限纯决策 |
| `is_read_only_tool_call`、`is_workspace_edit_tool_call` | `vnag/host/bootstrap.py` | 工具分类 |
| `TaskAgent._check_approval` | `vnag/agent.py` | 审批回调的 fail-closed 处理 |
| `get_cancel_check` | `vnag/interaction.py` | MCP、终端和审批等待共用的当前轮及祖先取消检查 |
| `AskPayload`、`AskHandler`、`use_ask_handler`、`get_ask_handler` | `vnag/interaction.py` | 交互回调契约 |
| `ask_user` | `vnag/tools/interaction_tools.py` | 工具侧如何调用处理器 |
| `create_headless_approve` | `vnag/cli/runner.py` | 无头宿主的审批实现 |

## 断点观察点

- 在 `PathPolicy.resolve` 第 1 步之后观察 `candidate` 与 `resolved`，尤其是在工作区里建一个指向外部的符号链接时。
- 在 Demo 的 `approve` 内观察 `is_read_only`、`is_workspace_edit` 的取值。

## 对应离线测试

- `tests/test_path_policy.py`：路径越界、凭据文件、符号链接、保留设备名。
- `tests/test_tool_concurrency_and_approval.py`：审批回调与 fail-closed。
- `tests/test_interaction.py`：`ask_user` 回调绑定与隔离。
- `tests/test_cli_headless.py`：无头模式权限参数。
