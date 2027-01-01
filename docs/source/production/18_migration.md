# 0.9 → 1.0 迁移指南

本页面向两类读者：

- 使用 **0.9.1 正式版**（PyPI 或 `0.9.1` 标签）的用户；
- 跟随过 **1.0 开发分支早期快照**（`dev` / `new` 分支）的用户。早期快照里出现过一批后来又被改名或移除的模块，本页单独列出，0.9.1 用户可以跳过这些条目。

1.0 尚未发布，`vnag.__version__` 仍为 `0.9.1`。以下内容按开发分支当前源码整理。

## 升级前先做三件事

1. **备份运行目录。** 退出所有正在使用该目录的程序，把整个 `.vnag/`（至少包括 `session/`、`profile/` 和会话引用的附件）复制一份。用独立目录试迁，勿同时运行两个版本写入同一份数据。
2. **准备 Python 3.13。** 1.0 要求 `requires-python >= 3.13`，0.9.1 支持 3.10 起的版本。
3. **按需重新安装可选依赖。** 0.9.1 把 PySide6 与全部厂商 SDK 都放在核心依赖里；1.0 核心安装包含 OpenAI 协议栈与本地检索使用的 ripgrep，其他厂商 SDK 按 extra 安装（首页有安装表）。

## 名称与路径对照表

下表列出全部需要修改代码或配置的旧名称。“来源”列为“0.9.1”表示正式版用户需要处理，“开发快照”表示只影响跟随过 1.0 开发分支的用户。

% parity:legacy-names:start

| 来源 | 旧名称 | 1.0 名称 | 说明 |
| :--- | :--- | :--- | :--- |
| 0.9.1 | `pip install vnag` 即带 PySide6、QDarkStyle 与全部厂商 SDK | `pip install vnag` 加按需 extra：`[gui]`、`[tui]`、`[mcp]`、`[acp]`、`[gateways]`、`[all]` | 核心安装不再拉起 GUI 与可选 SDK |
| 0.9.1 | 桌面界面包 `vnag.ui.*`（如 `vnag.ui.window.MainWindow`、`vnag.ui.qt.create_qapp`、`vnag.ui.factory`、`vnag.ui.setting`、`vnag.ui.widget`、`vnag.ui.worker`） | `vnag.gui.*`（`vnag.gui.window.MainWindow`、`vnag.gui.qt.create_qapp`、`vnag.gui.factory`、`vnag.gui.setting`、`vnag.gui.widget`、`vnag.gui.worker`） | 旧目录不再保留，导入必须改写 |
| 0.9.1 | QDarkStyle 深色主题 | `vnag/gui/style.py` 内置主题 | 无需安装第三方主题包 |
| 0.9.1 | 知识库界面 `vnag.ui.knowledge`、`vnag.ui.tools.knowledge_tools` | 已移除 | 随 RAG 一并移除 |
| 0.9.1 | 交互终端 `python -m vnag.cli`（基于 prompt_toolkit 与 rich） | `vnag cli` / `vnag tui`（基于 `textual>=8.0.0`），`vnag cli --task` 为无头模式 | 需安装 `vnag[tui]`；旧的 `vnag/cli/` 交互模块已重写 |
| 0.9.1 | RAG 模块 `vnag.segmenter`、`vnag.segmenters.*`、`vnag.embedder`、`vnag.embedders.*`、`vnag.vector`、`vnag.vectors.*`（ChromaDB、Qdrant、DuckDB），数据目录 `chroma_db/`、`qdrant_db/`，`[rag]` extra | 已移除，无内置替代 | 需要检索能力时，以本地工具或 MCP 服务的形式接入 |
| 0.9.1 | `DashscopeGateway`、`LitellmGateway` | 已移除 | 阿里云百炼改用 `BaiLian`，LiteLLM 代理改用 `Completion` |
| 0.9.1 | 本地工具自动命名 `<模块名>_<函数名>`（下划线转连字符，如 `file-tools_read-file`） | 默认取函数名，内置工具为扁平名称 `read`、`write`、`bash` 等 | 旧 Profile 的 `tools` 白名单不会自动映射，需要改写 |
| 0.9.1 | 内置工具模块 `code_tools`、`datetime_tools`、`network_tools`、`search_tools` | 已移除；联网搜索改为 `web_tools` 中的 `web_search` | 当前 17 个内置工具见第 18 章工具表 |
| 0.9.1 | MCP 客户端依赖 `fastmcp` | 官方 `mcp` SDK（`vnag[mcp]`） | `mcp_config.json` 的 `mcpServers` 格式不变 |
| 0.9.1 | 导入 `vnag.utility` 时自动创建 `.vnag/profile/`、`.vnag/session/` | 导入无副作用；`WORKING_DIR`、`TEMP_DIR`、`PROFILE_DIR`、`SESSION_DIR` 仍可导入，访问时才解析路径 | 目录在首次写入时创建 |
| 0.9.1 | `.vnag/tool_filesystem.json` 中的 `read_allowed`、`write_allowed` | `PathPolicy(cwd=..., read_allowlist=...)` | 不再读取旧配置，额外目录只可授权读取 |
| 0.9.1 | `TaskAgent.delete_round()`、`TaskAgent.pop_round()` | 已移除 | 如需从早先的历史继续，用 `fork(message_count=...)` 在完整轮次边界另起分支，原会话历史保留 |
| 0.9.1 | `Profile.max_iterations` 默认值为 `10` | 默认值为 `200` | 要保留原上限，请显式设置为 `10` |
| 0.9.1 | `TaskAgent._save_session()` | `TaskAgent.save_session()` | 已公开 |
| 开发快照 | `vnag.path_policy` | `vnag.policy` | 类名 `PathPolicy`、`PathAccessError` 与参数不变 |
| 开发快照 | `vnag.gateways.catalog` | `vnag.catalog` | `get_model_info`、`list_static_models` 等函数名不变 |
| 开发快照 | `vnag.compaction` 中的 `is_context_overflow_error`、`is_transient_error`、`parse_retry_after`、`compute_retry_delay` 及重试常量 | `vnag.retry`；常量改名为 `MAX_RETRY_DELAY_SECONDS`、`RETRY_BASE_DELAY_SECONDS`，`MAX_TRANSIENT_RETRIES` 也在此 | 剪枝与摘要仍在 `vnag.compaction` |
| 开发快照 | `vnag.gui.settings_dialog`、`vnag.gui.settings_widgets`、`vnag.gui._tool_tree` | `vnag.gui.dialog` 子包：`SettingsDialog` 在 `vnag.gui.dialog.settings`，卡片控件在 `card`，工具树在 `tree` | `vnag.gui.widget` 继续重导出 `SettingsDialog` |
| 开发快照 | `vnag.gui.chat_view` | `vnag.gui.chat` | |
| 开发快照 | `AskDialogManager.make_handler()` | `AskDialogManager.create_handler()` | 参数不变 |
| 开发快照 | `vnag.mcp` 的 `DEFAULT_START_TIMEOUT`、`DEFAULT_CALL_TIMEOUT`、`DEFAULT_CLOSE_TIMEOUT` | `DEFAULT_START_TIMEOUT_SECONDS`、`DEFAULT_CALL_TIMEOUT_SECONDS`、`DEFAULT_CLOSE_TIMEOUT_SECONDS` | 数值不变 |
| 开发快照 | `vnag.tui.slash_handlers`、`vnag.acp.mcp_bridge` | `vnag.tui.handlers`、`vnag.acp.bridge` | |
| 开发快照 | `vnag.tools._image`、`vnag.tools.helpers.file_image` | `vnag.image` | 共享图片校验与回放，工具 `read_image` 仍在 `vnag.tools.file_tools` |
| 开发快照 | `vnag.tools.helpers.task_manager`、`vnag.tools.helpers.subagent_progress` | `vnag.task`、`vnag.progress` | 宿主继续从 `vnag.engine` 导入 `TaskManager`、`TaskReport`，从 `vnag.object` 导入 `SubagentProgress` |
| 开发快照 | `vnag.tools._patch`、`_local_search`、`_search` | `vnag.tools.helpers.file_patch`、`file_search`、`web_search` | 内部辅助模块 |
| 开发快照 | `vnag.cli.bootstrap.discover_gateway_models`、`lookup_model_info`，`vnag.acp.config.find_profile`，`same_directory`，`vnag.gateway.non_neg_int` | `list_gateway_models`、`vnag.compaction.resolve_model_info`、`vnag.acp.config.resolve_profile`、`vnag.policy.is_same_directory`、`vnag.gateway.coerce_non_negative_int` | 按 1.0 命名词典统一动词 |

| 0.9.1 | 模型直接调用 `agent_<名称>(prompt=...)` | `delegate(task=..., agent="agent_<名称>")` | 白名单保留获准的角色 ID，角色绑定由宿主配置 |
| 0.9.1 | `AgentTool.execute(prompt, path_policy=...)` | `AgentTool.run(task, path_policy=...)` | `execute()` 现在使用 `LocalTool` 的参数字典接口 |
| 开发快照 | 自由咨询 `subagent` 或 `consult` | `delegate(task, gateway?, model?, reasoning_effort?)` | 省略 `agent` 时固定只读，由父会话授权收窄工具 |
| 开发快照 | `list_subagent_models(gateway?, model?)` | `list_models(gateway?)` | 按网关列出模型及推理档位，从结果中查找所需模型 |

% parity:legacy-names:end

## 保留的兼容入口

桌面界面包改名为 `vnag.gui` 时保留了三项兼容，已有脚本和本地设置不需要修改：

1. `pip install "vnag[ui]"` 仍然有效，等价于 `vnag[gui]`；
2. `vnag ui` 命令仍然有效，等价于 `vnag gui`；
3. 桌面界面继续读写 `.vnag/ui_setting.json`，不会丢失已保存的网关类型、常用模型和字体设置。

`AgentEngine.get_all_profiles()` 与 `get_all_agents()` 保持不变；`vnag.gui.widget` 继续重导出 `ErrorDialog`、`GatewayDialog`、`ModelDialog`、`ProfileDialog`、`ToolDialog`。

## 需要改代码的行为变化

### 用户工具改用包内相对导入

默认工具目录和显式指定的 `<home_dir>/tools/` 现在都按目录隔离加载。这样同一进程切换工作区时，不会复用上一个工作区的同名工具。目录位置和 Profile 中的工具名都不用改。

检查 `tools/*.py` 和 `tools/__init__.py` 中导入同目录模块的语句。假设 `tools/demo.py` 使用 `tools/_shared.py` 里的 `format_result`，请将 `from tools._shared import format_result` 改为以下写法。

```python
from ._shared import format_result
```

即使没有 `__init__.py`，相对导入也能工作。`_shared.py` 这类私有辅助文件不会被单独扫描。第三方库和 `vnag` 继续使用绝对导入。VNAG 不再向 `sys.path` 追加工作区，请勿依赖全局 `tools` 包，它可能指向其他目录。修改后重启宿主并试调工具。加载插件会执行 Python 代码，只加载可信来源的工具。

### 运行环境中的资源提示

新生成的运行环境块保留工作目录、操作系统、Shell、Python 和可选日期，移除了自动探测 CPU 和内存的 `resources` 行。已有会话保留原始历史。需要告知模型配额的宿主可在自定义 Profile 的提示词中写明实际可用额度。提示词只提供信息，资源限制仍由宿主或容器执行。

### 自定义 `AgentEngine.create_agent()` 的签名

0.9.1 的 `AgentTool.execute()` 以 `create_agent(profile, save=False)` 调用引擎。1.0 的委派会传入 `register=False`，还可能传入 `gateway_name`、`approve` 和 `path_policy`。如果你继承了 `AgentEngine`，请让覆写的 `create_agent()` 接受并转发 `**kwargs`。

### 固定角色注册与只读工具

Python 中直接执行角色改用 `AgentTool.run(task, path_policy=...)`。角色本身是 `LocalTool`，通过 `engine.register_tool(role)` 注册后与本地及 MCP 工具共用名称冲突检查。若原 Profile 名称含中文，构造角色时显式传入 ASCII 名称（如 `name="reviewer"`），调用方白名单填写 `agent_reviewer`。Profile 名称和角色说明仍可使用中文。

请在角色所属的引擎或其 `with_mcp()` 视图中注册角色。跨独立引擎注册会抛出 `ValueError`。视图创建时复制本地目录，后续注册只对执行注册的引擎或视图生效。

自定义本地工具需要显式声明 `read_only=True` 才会获得只读工具权限。`concurrency_safe` 继续控制调度。自定义委派流程应同时核对所选 Profile 与派发会话的工具权限，尤其是从固定角色继续派发的流程。嵌套委派受祖先授权上限约束。

### 更新自定义委派流程

把自定义 Profile 中用于自由咨询的 `subagent` 或 `consult` 手动改为 `delegate`。把 `list_subagent_models` 改为 `list_models`，并删除发现调用的 `model` 参数。同步修改自定义 Skill 与提示词。随包的 `ask-all` 和 `dev-flow` 已使用新协议。

原有固定角色白名单继续填写 `agent_<名称>`。模型调用改成 `delegate(task=..., agent="agent_<名称>")`。自由咨询省略 `agent`，只允许 `task`、`gateway`、`model` 和 `reasoning_effort`。原来通过 `read_only=False` 委派的写操作由主会话执行，或交给宿主注册并授权的可写角色。宿主调用 `engine.execute_tool()` 时，固定角色仍以真实工具名寻址，参数字典改用 `task`。

直接导入工具的 Python 代码改用 `from vnag.tools.subagent_tools import delegate, list_models`。旧工具名无内置别名，旧会话 JSON 显式导入后保留原调用名、参数、结果和 ID。已有对话保留创建时的系统提示。如果模型续聊时仍尝试 `consult`，请在完成重新授权后新建会话，以使用新的工具提示。

引擎加载缺少 `tool_contract` 标记的磁盘 Profile 时，会忽略其中的 `consult`、`subagent`、`list_subagent_models` 和 `delegate`，并通过网关日志提示重新授权。其他权限照常加载，磁盘文件保持原样。请核对实际注册的工具后重新授权并保存 Profile。新 Profile 的 `tool_contract` 默认为 `1`，可显式授权与这三个旧名同名的自定义工具。没有注册同名工具时，新白名单中的旧名会在发出模型请求前报错。

### 技能与旧提示

四个宿主可直接输入 `/ask-all`、`/dev-flow`、`/vnag-doc`、`/office`，前两项只接受用户点名。旧提示中的“调用 get_skill 加载 ask-all”需要改由用户直接发送。SDK 对用户原始输入显式传 `user_input=True`。用户目录同名版本优先，升级不会覆盖，若需恢复新版请先备份并移走旧副本，再刷新技能。旧会话目录可能仍列出原名称，实际执行以当前权限为准。

0.9.1 的 `search-then-read`、`answer-with-sources`、`clarify-before-action`、`environment-tool-check`、`mcp-tool-routing`、`plan-and-track` 保留原名，移到源码 `examples/skills/`。若深度研究助手等旧 Profile 的提示词仍点名这些技能，按需把对应子目录放入用户技能目录，或删去旧提示中的依赖。详见[第 9 章](../extend/09_mcp_skills.md)。

### 工具参数坏 JSON 不再静默变空字典

网关解析到非法的工具参数 JSON 时，`ToolCall.arguments` 为空字典，同时 `parse_error` 写明原因；引擎不执行该工具，回传 `is_error=True` 的结果让模型自纠。自定义网关请用 `vnag.gateway.build_tool_call()` 构造工具调用（第 3 章）。

### 文件工具的读写范围

文本文件默认采用 `workspace-write`，允许读取工作区外的普通文件，允许写入工作区与系统临时目录。`glob` 和 `grep` 现在也可显式搜索工作区外的普通路径。`read_allowlist` 仍用于附件读取，无法限制文本读取或检索。请检查应用的权限需求及 [PathPolicy 设置](../extend/08_policy.md)。命令进程使用平台文件沙箱，执行策略见[工具参考](18_reference.md)。

### 更新命令与后台作业

移除 `run_shell`。自定义 Profile、审批回调和技能改用 `vnag.profile.SHELL_TOOL` 指定的平台工具，或直接使用包含作业控制的 `CODING_CORE_TOOLS`。旧白名单不会自动增加权限。已有记录仍可在 TUI 和 ACP 中查看。

- `cwd` 改为 `workdir`，原 `timeout` 秒数乘以 1,000 后传给 `timeoutMs`，移除 `max_output`。成功回执不再追加退出码 0。
- 长命令到期后可能仍在运行。启用 `job_list`、`job_output`、`job_kill` 后，使用返回的 `job_id` 收取结果或请求停止，避免重复启动。作业控制与 `delegate` 返回的 `task_id` 互不通用。

### 更新文件工具调用

- `read`、`write`、`edit` 和 `read_image` 的路径字段由 `path` 改为 `file_path`，`apply_patch` 由 `patch` 改为 `input`。同步更新 Python 关键字参数、工具调用 JSON、审批回调与自定义技能。历史会话不会自动改写。已保存的图片调用仍可按原参数和附件回放。再次执行时请传入 `file_path`，只提供旧的 `path` 会报告缺少必填参数。
- 删除 `expected_version` 和补丁中的 `*** Expected Version:` 行。注册工具会忽略未声明的 JSON 字段，传入旧版本号无法阻止覆盖。补丁中的版本行属于语法错误。读取和写入回执不再提供文件摘要。整篇写入、补丁新增和移动目标都可直接覆盖已有文件。
- 补丁提交开始后不会自动回滚。请处理部分完成报告，示例见[工具参考](18_reference.md)。

搜索使用随 VNAG 安装的 ripgrep。升级后请重新安装依赖。以前若用 `path="inbox"` 配合 `live/*.evt`，请改成 `inbox/live/*.evt`。带目录的模式始终按会话工作目录匹配。省略 `path` 返回工作目录相对路径，显式传入 `path="."` 会保留 `./` 前缀。

### 工具白名单与内置 Profile

- 唯一内置 Profile “开发助手”是 GUI、CLI、TUI、ACP 的默认配置，启用 17 个内置工具与技能系统。
- 旧的“聊天助手”与“全能助手”内置预设已移除；如需恢复历史旧名称会话，可显式注册同名自定义 Profile。
- 原有以旧版“开发助手”（11 项工具、无技能）创建的历史会话按名称恢复后，将解析为当前统一的“开发助手”（17 项工具与技能）；如需固定为原先的较小工具集，可在 `<home_dir>/profile/开发助手.json` 覆盖配置。
- 自定义 Profile 中的旧工具名不会自动映射为新名称。实测白名单只含 `file-tools_read-file` 的旧 Profile 可以恢复会话，但下一轮发给模型的工具列表为空。请按第 18 章工具表改写 `tools` 字段。

### 运行目录的确定方式

直接使用 SDK 仍优先选择当前目录下已存在的 `.vnag/`。GUI、CLI、TUI 和 ACP 默认共享 `~/.vnag/`。请检查用户目录中的网关、工具、技能和 Profile。命令行可用 `--home-dir <项目>/.vnag` 指定独立库。旧 JSON 文件仍需显式导入。`--continue` 仅查找当前工作区，显式恢复其他项目的会话需要先切换到该目录。

## 会话数据

1.0 只向 `<home_dir>/sessions.db` 保存会话。旧目录里的 `session/*.json` 保持原样，启动时不会自动导入。`engine.session_dir` 仍指向旧目录。先在目标引擎中注册同名 Profile，核对网关和工作目录，再按父会话在先的顺序导入选定文件。跳过 `_index.json`。下例假设 `engine` 已初始化。

```python
from pathlib import Path
from vnag.object import Session

source = Path("backup/session/20260101_000000_000001.json")
if engine.import_session(source, dry_run=True):
    engine.import_session(source)

original = Session.model_validate_json(source.read_bytes())
saved = engine.export_session(original.id)
assert saved == original
with Path("verified-session.json").open("x", encoding="utf-8") as output:
    output.write(saved.model_dump_json(indent=2))
```

- **重试**。每个会话单独提交。相同 ID、相同内容返回 `False`，同 ID 内容不同则报错。预检不写库。损坏、缺少配置或工具配对不完整的文件应保留原件，核对后再试。
- **外部文件**。JSON 保留附件路径和溢写引用，文件本身需另行备份。核对原路径与工作区权限。空的 `gateway_name` 跟随当前主网关。
- **回退**。停止写入，备份数据库、Profile、附件及溢写文件。在独立目录恢复升级前的副本。已在新库续聊的会话应另存最新快照，0.9.1 重新保存会丢弃新字段。
- **ACP 列表**：ACP 只列出记录了绝对 `cwd` 的会话，0.9.1 创建的会话不会出现在 `session/list` 中。

## 1.0 开发快照中被移除的实验行为

以下行为只在 1.0 开发分支早期出现过，0.9.1 中不存在。它们在 1.0 收口阶段被删除，以保持核心源码可读：

| 行为 | 1.0 的处理 |
| :--- | :--- |
| 运行时缓存诊断模块 `cache_diag` 与引擎 `cache_diagnostics` 参数 | 移除；前缀稳定性由离线测试守护 |
| 会话历史回查工具原型 `search_history` | 移除 |
| `FinishReason.LENGTH` 后注入 `[vnag:continue]` 自动续写 | 移除；改为发出 `length_truncation` 告警并结束本轮，不再保留开发快照兼容分支 |
| 软性 `<system-reminder>` 提醒注入 | 移除；迭代上限、重复调用与协议错误熔断等硬护栏全部保留 |
| 溢出压缩的 85% 二次重算与确定性跳段降级 | 移除；保留单调剪枝水位与滚动摘要，摘要失败显式告警 |

## 检查清单

- [ ] Python 版本不低于 3.13，按需安装了 `[gui]`、`[tui]`、`[mcp]`、`[gateways]` 等 extra
- [ ] 代码中的 GUI 导入已改为 `vnag.gui.*`
- [ ] 不再使用已移除的 RAG 模块、DashScope 与 LiteLLM 网关
- [ ] 自定义 Profile 的 `tools` 白名单已改为新的工具名
- [ ] 自定义文件修改和补丁调用传入原始读取结果中的版本
- [ ] 继承 `AgentEngine` 时，覆写的 `create_agent` 接受 `**kwargs`
- [ ] 命令行宿主的运行目录符合预期（需要时传 `--home-dir`）
- [ ] 升级前的 `.vnag/` 备份已妥善保存
