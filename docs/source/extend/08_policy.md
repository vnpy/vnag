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

### 文本文件的读写权限

`read`、`write`、`edit` 和 `apply_patch` 使用 `PathPolicy.resolve_file()`。相对路径从会话的 `cwd` 起算。**三个模式均可读取工作区外的普通文本文件**。写入权限由宿主创建 `PathPolicy` 时指定。

| `sandbox_mode` | 允许写入的范围 |
|---|---|
| `read-only` | 禁止写入 |
| `workspace-write`（默认） | 工作区、系统临时目录和 `additional_writable_roots` 中授权的目录 |
| `danger-full-access` | 不限制写入根目录，仍受操作系统权限和下述保护约束 |

额外写入目录须为已存在的绝对物理目录。例如 `PathPolicy(cwd=project, additional_writable_roots=(output.resolve(),))`。工作区内的 `.git/hooks` 也在默认写入范围内。对不受信任的任务，请使用只读模式或要求逐次审批。

凭据文件 `connect_*.json`、用户和工作区的 `.vnag/`、引擎运行目录与额外禁用目录受保护。当前会话的溢写目录只读。禁止借工作区内的符号链接或 Windows junction 越界。补丁提交前会重新解析实际路径。工作区内的末级悬空链接指向区内缺失文件时，写入会将链接本身替换为普通文件。

### 一次性扩大文件写入范围

注册的 `write`、`edit` 和 `apply_patch` 可以用 `sandbox_permissions` 指定 `workspace-write` 或 `danger-full-access`。扩大范围时还要用 `justification` 说明本次需要访问哪些文件及原因。TUI 和 ACP 单独请求一次确认，用户同意后只对这一条工具调用生效，结束时恢复原策略。`auto_edits` 和工具级长期授权都不能代替这次确认。

自定义宿主可以为 `agent.approve_file_escalation` 设置同步回调。回调收到 `ToolCall` 副本，只有明确返回 `True` 才能扩大范围。无头运行或未接入该回调时，扩大范围的请求会被拒绝。凭据、运行目录以及越界链接的限制始终有效。

### 其他路径检查

`glob`、`grep` 用 `PathPolicy.resolve_search()` 检查路径，读取权限和 `read` 相同。指定工作区外的普通路径也能搜索。搜索路径相对于会话工作目录，开头的 `~` 按字面解释。

`read_image` 使用 `PathPolicy.resolve()`，读取范围限于工作区、`read_allowlist` 和本会话溢写目录。自定义审批回调应按工具选择路径校验接口。

### Shell 工作目录与文件沙箱

`bash` 和 `pwsh` 用 `PathPolicy.resolve_search()` 校验 `workdir`，相对路径从会话工作目录起算。命令继承会话的 `sandbox_mode`。在 `read-only` 和 `workspace-write` 下，VNAG 通过系统后端限制子进程的文件写入。Linux 优先使用可用的 Bubblewrap，其次使用 Landlock。较旧的 Landlock ABI 可能仅提供部分限制，执行器会在 stderr 提示。macOS 需要可用的 `sandbox-exec`。Windows 需要预先配置 ACL 执行器。

在 Windows，将 `@deepseek-ai/dsh-sandbox-windows-acl@0.4.0-rc.1` 和它的 npm 依赖安装在当前 Python 环境的 `sys.prefix/node_modules`。Node.js 可放在 `sys.prefix/node.exe`，也可使用注册表 `ProgramFilesDir` 下的 `nodejs/node.exe`。Python 环境必须位于工作区和 `additional_writable_roots` 之外。工具在组件不可用时拒绝受限执行。ACL 执行器按命令创建私有临时目录。正常退出时撤销该目录授权，工作区授权可能保留。强制停止执行器时无法保证临时授权已经清理。Windows 真机验收仍待完成。

`workspace-write` 向命令开放工作区。Linux 和 macOS 后端还支持授权的额外写入根。临时目录的实际范围取决于后端。工作目录校验和子进程的访问控制分别执行。`danger-full-access` 按调用进程自身的系统权限运行命令。

同样可以为一条命令申请更宽的沙箱权限，指定 `sandbox_permissions` 并提供 `justification`。宿主先经上述回调确认，批准的模式只适用于这条命令及其作业。

引擎级策略在 `AgentEngine(..., path_policy=...)` 传入，会话级策略在 `create_agent(..., path_policy=...)` 传入。都没传时，`resolve_path_policy()` 用当前进程目录构造一个默认策略。

### 审批层：四档权限矩阵

`evaluate_tool_permission()` 是各宿主共用的纯决策函数，返回 `"allow"`、`"deny"` 或 `"ask"`：

```{literalinclude} ../../../vnag/policy.py
:language: python
:pyobject: evaluate_tool_permission
```

工具被分成三类（`vnag.host.bootstrap.is_read_only_tool_call` 与 `is_workspace_edit_tool_call`）：

- **只读工具**：CLI、TUI 和 ACP 按实际目标的 `read_only=True` 声明放行，例如 `job_list`、`job_output`、`list_models` 和 `delegate` 的自由咨询。固定角色按自身声明审批，各角色的审批记忆彼此独立。这些宿主也把 `write_todos` 和 `get_skill` 归为只读审批。
- **工作区编辑**：`write`、`edit`、`apply_patch` 这 3 个本地文件工具，且会话的 `PathPolicy` 工作区与宿主当前目录一致。实际写入范围由路径策略决定，默认还包括系统临时目录。
- **其他写入与执行**：其余全部，例如 `bash`、`pwsh`、`job_kill`、MCP 工具和默认可写的固定角色。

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

`AskPayload` 有 `question`、`choices`、`allow_other` 三个字段。`TaskAgent._execute_tool()` 通过 `use_ask_handler()` 把会话的处理器绑定到工具线程上下文，多个会话同时运行时互不串扰。未绑定交互处理器（例如无头 CLI、子代理或普通脚本）时，`TaskAgent` 会自动从工具目录隐藏 `ask_user` 并拒绝幻觉调用（`is_error=True`）；直接调用 `ask_user()` 函数则返回一段“当前环境不可用”的说明文本。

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

- 在 `PathPolicy.resolve_file` 解析路径之后观察 `candidate` 与 `resolved`，尤其是在工作区里建一个指向外部的符号链接时。
- 在 Demo 的 `approve` 内观察 `is_read_only`、`is_workspace_edit` 的取值。

## 对应离线测试

- `tests/test_path_policy.py`：路径越界、凭据文件、符号链接、保留设备名。
- `tests/test_tool_concurrency_and_approval.py`：审批回调与 fail-closed。
- `tests/test_interaction.py`：`ask_user` 回调绑定与隔离。
- `tests/test_cli_headless.py`：无头模式权限参数。
