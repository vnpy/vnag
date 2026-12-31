# 第 18 章：参考手册、0.9 → 1.0 迁移指南与 FAQ

本章是查阅用的参考资料。下面 5 张表（网关、内置工具、事件、告警码，以及第 8 章的权限矩阵）由 Harness 仓库的文档一致性测试逐行与源码核对：网关表对照 `vnag.gateways.get_gateway_names()`，工具表对照 `vnag.profile.AGENTIC_TOOLS` 与各工具的并发标记，事件表与告警码表对照 `vnag/constant.py`，源码一改、表格没跟上，测试就会失败。

```{toctree}
:maxdepth: 1

18_migration
18_faq
```

## 内置网关

13 家网关按 `vnag/gateways/__init__.py` 注册表顺序列出。配置文件统一为运行目录下的 `connect_<网关名小写>.json`，例如 `connect_deepseek.json`；“可选依赖”列为空表示核心安装已包含。

| 网关名 | 类名 | 模块 | 协议基类 | 可选依赖 | 配置字段 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `OpenAI` | `OpenaiGateway` | `vnag/gateways/openai_gateway.py` | `BaseGateway` | | `base_url`、`api_key`、`proxy`、`reasoning_effort` |
| `Completion` | `CompletionGateway` | `vnag/gateways/completion_gateway.py` | `BaseGateway` | | `base_url`、`api_key`、`proxy` |
| `Anthropic` | `AnthropicGateway` | `vnag/gateways/anthropic_gateway.py` | `BaseGateway` | `vnag[anthropic]` | `base_url`、`api_key`、`proxy`、`reasoning_effort`、`thinking_budget_tokens`、`enable_cache` |
| `DeepSeek` | `DeepseekGateway` | `vnag/gateways/deepseek_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy`、`reasoning_effort` |
| `MiniMax` | `MinimaxGateway` | `vnag/gateways/minimax_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy` |
| `BaiLian` | `BailianGateway` | `vnag/gateways/bailian_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy` |
| `Ollama` | `OllamaGateway` | `vnag/gateways/ollama_gateway.py` | `BaseGateway` | `vnag[ollama]` | `host`、`api_key`、`proxy`、`thinking_level`、`keep_alive` |
| `OpenRouter` | `OpenrouterGateway` | `vnag/gateways/openrouter_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy`、`reasoning_effort` |
| `Moonshot` | `MoonshotGateway` | `vnag/gateways/moonshot_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy` |
| `ZhiPu` | `ZhipuGateway` | `vnag/gateways/zhipu_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy` |
| `Volcengine` | `VolcengineGateway` | `vnag/gateways/volcengine_gateway.py` | `CompletionGateway` | | `base_url`、`api_key`、`proxy` |
| `Bedrock` | `BedrockGateway` | `vnag/gateways/bedrock_gateway.py` | `BaseGateway` | `vnag[bedrock]` | `region_name`、`api_key`、`proxy`、`thinking_mode`、`thinking_effort`、`thinking_budget_tokens` |
| `Gemini` | `GeminiGateway` | `vnag/gateways/gemini_gateway.py` | `BaseGateway` | `vnag[gemini]` | `api_key`、`proxy` |

配置字段即各网关类的 `default_setting` 键，桌面设置窗口据此生成表单。`vnag[gateways]` 一次安装全部 4 个可选 SDK。

## 内置工具

`AGENTIC_TOOLS` 是内置 Profile“全能助手”的工具白名单。`vnag/tools/` 中的 14 个内置工具里，12 个显式构造 `LocalTool` 或其子类，子代理入口 `delegate` 和模型发现工具 `list_models` 使用 `@tool` 装饰器。工具名与 docstring 是发给模型的契约。`run_shell` 在 Windows 上调用 PowerShell，工具 ID 同样为 `run_shell`。

| 工具名 | 模块 | 并发安全 | 路径约束 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `run_shell` | `vnag/tools/terminal_tools.py` | 否 | 仅校验工作目录 | 在工作区执行 Shell 命令，返回尾部输出和进程状态 |
| `read` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 1-based 行号分页读取 UTF-8 文本，每次最多 2000 行、50 KiB |
| `write` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 创建 UTF-8 文件或整篇覆盖已有文件 |
| `edit` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 精确替换字面片段，零命中或意外多处命中时报错 |
| `apply_patch` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 按 `*** Begin Patch` 格式执行多文件增删改移，整批预检后顺序提交，失败时保留先前的修改 |
| `glob` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 glob 模式查找文件 |
| `grep` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按正则搜索文件内容 |
| `read_image` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 读取 PNG、JPEG、GIF、WebP 图片并以附件回传，单图上限 5 MiB |
| `web_search` | `vnag/tools/web_tools.py` | 是 | 无 | 联网搜索，提供方在 `tool_search.json` 配置 |
| `web_fetch` | `vnag/tools/web_tools.py` | 是 | 无 | 经 Jina Reader 抓取网页并转为 Markdown |
| `write_todos` | `vnag/tools/todo_tools.py` | 否 | 无 | 声明式覆盖当前任务的待办列表 |
| `ask_user` | `vnag/tools/interaction_tools.py` | 否 | 无 | 向用户提问，需要宿主提供 `ask_handler` |
| `delegate` | `vnag/subagent.py`（`vnag/tools/subagent_tools.py` 兼容重导出） | 是 | 继承父会话 | 自由咨询可并发，固定角色按实际目标串行执行 |
| `list_models` | `vnag/subagent.py`（`vnag/tools/subagent_tools.py` 兼容重导出） | 是 | 无 | 查看可用网关或查询指定网关的模型与推理档位 |

表中的并发标记描述前台执行。`delegate` 选中固定角色时沿用角色的串行声明。配置 `TaskManager` 后，顶层会话可以传 `background=true` 提交独立任务，同一工作区的后台写任务互斥。

后台管理工具仅在启用 `TaskManager` 的引擎中注册。TUI 和 ACP 默认启用，内置全能助手自动获得这三项工具。自定义 Profile 仍按名称分别授权，子代理不能使用。三者仅接受本会话的任务编号，返回 JSON 状态和可用的结果。详见[跨轮后台委派](../extend/10_multi_agent.md#跨轮后台委派)。

- `task_status(task_id)` 立即查询任务状态。
- `task_wait(task_id, timeout=30)` 等待最多 60 秒，超时后任务继续运行。
- `task_cancel(task_id)` 请求协作取消，任务退出后才释放名额。

`Profile.use_skills=True` 且存在允许模型自主加载的技能时，引擎还会追加保留工具 `get_skill`，它不在上表中。用户点名直接提供本轮指南，详见[第 9 章](../extend/09_mcp_skills.md#使用技能)。

### Shell 输出与退出状态

`run_shell` 默认超时 300 秒。`timeout` 和 `max_output` 都须为正整数。启动前检测到取消时，工具会报错并跳过命令。stdout 和 stderr 分别保留尾部，共享 `max_output` 的 UTF-8 字节预算，默认 50,000 字节。短的一侧会让出剩余额度。有标准错误时优先保留 `[stderr]` 标记，预算不足 8 字节时省略正文。截断提示和状态行单独追加。

会话中，stdout 和 stderr 各自保留最近的 64,000 字节。若 `max_output` 更大，按该值保留。单条流超过这个范围时，工具从开头起保存该流的原始字节，并持续追加后续输出。若两条流都能放进各自的缓冲区，只有合并预览超限，通常保存一份文本。只有 stderr 非空时才添加 `[stderr]` 标记。

`full output` 后给出可回看的文件路径。带 `stdout` 或 `stderr` 前缀的路径只对应这一条流。可在同一会话中用 `read` 或 `grep` 查看文本。每条流最多保存 64 MiB。若转成文本会超出上限，工具会改为按流保存原始字节。原始字节超限或写入失败时，该流只保留尾部。未绑定会话溢写目录时不保存文件。

正常结束时，末行 `[exit code: N]` 给出外层 Shell 的退出码。非零退出码仍作为命令结果返回。管道末段成功可能掩盖前段失败，验收时可分开执行并核对每一步的输出。POSIX 下若外层 Shell 直接被信号终止，末行显示信号，如 `[killed by signal: SIGTERM]`。超时或取消时会尝试终止进程树并返回相应提示。

### 文件读取

四个注册文本工具仅提取声明过的 JSON 字段。缺少必填字段或类型不符时返回参数错误。写入类工具还可申请[一次性扩大文件写入范围](../extend/08_policy.md#一次性扩大文件写入范围)。

`read(file_path, offset=1, limit=2000)` 返回 `<path>`、`<type>` 和 `<content>`，正文按原文件行号编号，文件开头的 UTF-8 BOM 不显示。两个分页参数都须为正整数，单页最多 2000 行。续读使用页脚给出的 `offset`。

每页正文和行间换行合计最多 50 KiB，不包含行号、外层标记和页脚。单行超过 2000 个 UTF-16 码元时截断。读取仍扫描到文件末尾，统计总行数并校验编码。

### 搜索结果的范围

省略 `path` 时从工作目录开始搜索。显式传入空字符串或纯空白路径会报错。`glob` 排除版本控制目录，即使直接指定 `path=".git"` 也不会列出其中的文件。

已知目录时，用 `glob("src/lib/*.py")` 或 `grep("pattern", include="src/lib/*.py")` 限定范围。要包含更深的子目录，用 `src/lib/**/*.py`。指定目录 `path` 后，模式从该目录开始匹配。例如，要列出 `inbox/live/` 下的事件文件，用 `glob("live/*.evt", path="inbox")`。要在这些文件中搜索 `SAMPLE`，用 `grep("SAMPLE", path="inbox", include="live/*.evt")`。工作区内的文件仍显示为 `inbox/live/a.evt` 这样的相对路径。

`glob` 默认最多列出 100 条路径，`grep` 默认最多显示 250 条匹配行。若结果提示已保存，可用 `read` 打开同一会话中的结果文件。

`grep` 每行最多预览 2,000 个 UTF-8 字节的正文。首个匹配超出行首预览时，会尽量展示它及相邻文本。匹配本身过长时保留它的开头。`(truncated) ...` 和 `... (truncated)` 分别表示省略了前文和后文。为方便用 `read` 回看，行号、标记与预览合计不超过 2,000 个字符。保存的搜索结果也使用同一份预览。修改时请核对源文件和版本。

`glob` 和 `grep` 优先使用 ripgrep（`rg`）。如果部分目录无法访问，`rg` 以状态码 2 退出且已有命中，工具会保留这些命中并提示结果可能不完整。没有命中时，此类错误会直接报告。模式错误、匹配记录损坏或进程异常终止也会报错。

找不到 `rg` 时，`grep` 会跳过大于 2 MiB 的文件和超过 65,536 个字符的整行，继续搜索其他内容。即使只在行首匹配，超长行也会跳过。若看到 `results may be incomplete`，当前结果只覆盖已搜索的范围，不能据此断定没有匹配。可缩小搜索范围，或在装有 `rg` 的环境下重试。

### 修改已有文件

`write(file_path, content)` 自动创建父目录，已有文件会被整篇替换。覆盖之前请先读取并检查当前内容。局部替换用 `edit(file_path, old_string, new_string, *, replace_all=False)`。默认要求原文只出现一次，重复出现时可增加上下文或指定 `replace_all=True`。新字符串为空时删除命中的文字。

`edit` 在执行时匹配当前文件。之前读取之后发生的其他修改不会自动阻止写入。它和补丁更新都会拒绝非法 UTF-8 以及文件内任意位置的 NUL。读取只在前 8 KiB 检查 NUL。编辑和补丁更新会移除开头的 BOM，按 LF 匹配原文。若原文前 4096 个 UTF-16 码元内 CRLF 比单独的 LF 多，则按 CRLF 写回。

### 多文件补丁

`apply_patch(input)` 先按顺序推演整份补丁，语法或预检失败时没有文件会被修改。同一文件可以连续更新，也可先删除再创建。`Add File` 和 `Move to` 可以覆盖已有普通文件。删除和移动不接受末级符号链接作为源文件。普通写入在替换目标前检查取消。移动在发布目标前做最后一次取消检查，开始发布后会继续尝试删除源文件。

只有新增行的更新块始终追加到文件末尾。即使写了 `@@ 锚点`，工具也只核对锚点是否存在及其顺序。原文件末尾有尚未匹配的空行时，追加会复用最后一个空行。

要在中间插入，请在块内写一行以空格开头的上下文。例如，下面的块会把 `middle` 插在 `first` 后面。

```text
@@
 first
+middle
```

更新后非空文件会补齐尾换行。删除所有行后文件为空。使用宽松匹配时，块内上下文按补丁提交的文字写回，包含空格和缩进。

假设 `settings.ini` 有一行 `mode=off`，下例将它改为 `mode=on` 并移动到 `renamed.ini`。

```python
from vnag.tools.file_tools import apply_patch

result = apply_patch(input="""*** Begin Patch
*** Update File: settings.ini
*** Move to: renamed.ini
@@
-mode=off
+mode=on
*** End Patch""")
print(result)
```

**提交失败不会回滚。** 工具逐项复核写权限，首次失败或取消时停止。若第一项明确失败且未造成修改，会返回错误。部分写入或结果未知时，工具会返回以 `Patch stopped after` 开头的报告，列出已完成、失败、结果未知和未执行的操作。移动目标已写出但源文件删除失败时，两份文件都可能存在。调用者应检查报告和实际文件，再决定重试哪些操作。仅检查 `is_error` 无法确认整批成功。

## 流式事件

`vnag.constant.DeltaEvent` 的全部 6 个成员。各宿主的消费方式见第 11 章。

| 事件 | 值 | 生产者 | 载荷 |
| :--- | :--- | :--- | :--- |
| `TOOL_START` | `tool_start` | `TaskAgent.stream()`，工具执行前 | `{"id", "name"}` |
| `TOOL_END` | `tool_end` | `TaskAgent.stream()`，工具结算后 | `{"id", "name", "success"}` |
| `ASK_USER` | `ask_user` | 当前内置代码不产出，保留枚举以兼容自定义桥接 | `AskPayload.to_dict()` |
| `WARNING` | `warning` | `TaskAgent.stream()` | `{"code", "message", ...}`，`code` 见下表 |
| `ERROR` | `error` | 网关错误帧 | `{"message"}` |
| `STEER` | `steer` | `TaskAgent.stream()`，转向消息注入后 | `{"content", "attachments", "attachment_count", "remaining", "prefix_len"}` |

## 告警码

`vnag.constant.WarningCode` 的全部 9 个成员，即 `DeltaEvent.WARNING` 载荷中的 `payload["code"]`。“致命”列为“是”的成员组成 `FATAL_WARNING_CODES`：出现即判定本轮未正常完成，`TaskAgent.invoke()` 记为错误，无头 CLI 返回退出码 1，`delegate` 以 `is_error=True` 回传。ACP 对 `max_iterations` 单独处理，返回 `stopReason="max_turn_requests"`。

| 告警码 | 成员 | 致命 | 触发场景 |
| :--- | :--- | :--- | :--- |
| `max_iterations` | `MAX_ITERATIONS` | 是 | 循环耗尽 `Profile.max_iterations`（默认 200） |
| `protocol_error_limit` | `PROTOCOL_ERROR_LIMIT` | 是 | 连续 3 批工具调用全部是协议错误：未授权工具、坏 JSON、长度截断 |
| `repeat_call_limit` | `REPEAT_CALL_LIMIT` | 是 | 工具名与参数完全相同的调用连续达到 12 次 |
| `empty_tool_calls` | `EMPTY_TOOL_CALLS` | 是 | 结束原因为 `TOOL_CALLS` 却没有任何工具调用 |
| `unexpected_finish_reason` | `UNEXPECTED_FINISH_REASON` | 是 | 无工具调用且结束原因为 `UNKNOWN` 或 `None`。显式 `ERROR` 已提前结束本轮，不触发此告警 |
| `length_truncation` | `LENGTH_TRUNCATION` | 否 | 结束原因为 `LENGTH` 且没有工具调用；本轮到此结束，不再自动续写 |
| `compaction_failed` | `COMPACTION_FAILED` | 否 | 滚动摘要请求失败；本轮继续，连续失败 2 次后本轮暂停主动压缩 |
| `llm_retry` | `LLM_RETRY` | 否 | 首帧前瞬态故障触发退避重试，载荷含 `attempt`、`max_retries`、`delay` |
| `steer_dropped` | `STEER_DROPPED` | 否 | 本轮提前结束且有转向消息被丢弃，载荷含 `count`。主动取消时不发此告警 |

两条与长度截断相关的规则：

- **无工具调用的截断**：发出 `length_truncation` 后结束本轮。1.0 早期开发快照会注入 `[vnag:continue]` 伪用户消息自动续写，1.0 已彻底移除。
- **带工具调用的截断**：响应里的工具参数可能不完整，整批调用 fail-closed，不审批、不执行，各自得到说明截断原因的错误结果，模型在下一步看到这些结果；连续发生会累计到 `protocol_error_limit`。

## 权限模式

四档权限的决策矩阵见第 8 章，此处不重复。默认档位：交互 TUI 与 ACP 为 `auto_edits`，无头 CLI 为 `read_only`，`-y` 等价于 `full_auto`；桌面 GUI 不安装审批回调。

## 运行目录 `.vnag/`

### 目录如何确定

| 入口 | 规则 |
| :--- | :--- |
| 库调用 `AgentEngine(...)`、`load_json()` 等工具函数 | `vnag/utility.py` 的 `resolve_home_dir()`：显式传入的 `home_dir` → `use_home_dir()` 绑定的上下文目录 → 当前工作目录下**已存在**的 `.vnag/` → 用户主目录下的 `~/.vnag/` |
| 桌面 GUI | 默认 `~/.vnag/`，嵌入启动时可用 `use_home_dir()` 指定 |
| `vnag cli`、`vnag tui`、`vnag acp` | `vnag/host/bootstrap.py` 的 `resolve_home_dir_arg()`：`--home-dir` 参数，否则**固定**为 `~/.vnag/`，不受当前目录 `.vnag/` 影响 |

构造 `AgentEngine` 时**显式**传入 `home_dir`，用户工具和技能目录也会收口到 `<home_dir>/tools/`、`<home_dir>/skills/`；未传时它们位于 `get_working_dir()` 下（当前目录有 `.vnag/` 时为当前目录，否则为用户主目录）。导入 `vnag` 不会创建任何目录，目录在首次写入时才创建。

### 目录内容

| 路径 | 内容 | 写入者 |
| :--- | :--- | :--- |
| `connect_<网关名小写>.json` | 网关连接配置，含 API 密钥 | 用户、GUI 设置窗口 |
| `mcp_config.json` | MCP 服务配置（第 9 章） | 用户、GUI 设置窗口 |
| `tool_search.json` | `web_search` 提供方密钥：`bocha_key`、`tavily_key`、`serper_key`、`jina_key`、`proxy` | 用户 |
| `tool_web.json` | `web_fetch` 代理：`proxy` | 用户 |
| `cli_setting.json` | CLI / TUI 记住的 `gateway_name`、`model_name`、`profile_name` | CLI、TUI |
| `cli_history.txt` | TUI 输入历史 | TUI |
| `ui_setting.json` | GUI 偏好：网关类型、常用模型、字体、缩放、侧栏状态等 | GUI |
| `profile/` | 自定义 Profile，每个一份 JSON | 引擎 |
| `sessions.db` | SQLite 会话头与消息（第 6 章） | 引擎 |
| `locks/` | 每会话独立的本机执行锁，文件存在不表示正在执行 | 引擎 |
| `spill/<会话ID>/` | 超长工具输出溢写文件（第 7 章） | 引擎 |
| `log/<会话ID>.log` | 按会话分文件的调试日志（第 17 章） | 引擎 |
| `acp_attachments/` | ACP 会话的持久化附件 | ACP 服务端 |
| `tools/`、`skills/` | 显式 `home_dir` 时的用户工具与技能目录 | 用户 |

`.vnag/` 下的所有内容都被 `PathPolicy` 硬拒绝，内置文件工具无法读写（溢写目录只读例外）。`connect_*.json` 含真实密钥，请勿提交到版本库。

## 命令行入口

| 命令 | 作用 |
| :--- | :--- |
| `vnag --help`、`vnag --version` | 帮助与版本 |
| `vnag cli` / `vnag tui` | 交互 TUI；`vnag cli --task ...` 或管道输入为无头模式（第 12、13 章） |
| `vnag --task ...` | 无头模式的顶层快捷写法 |
| `vnag gui`、`vnag ui`、`python -m vnag` | 桌面 GUI（第 14 章） |
| `vnag acp`、`vnag-acp` | ACP stdio 服务端（第 15 章） |
