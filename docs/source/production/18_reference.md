# 第 18 章：参考手册、0.9 → 1.0 迁移指南与 FAQ

本章是查阅用的参考资料。下面 5 张表（网关、内置工具、事件、告警码，以及第 8 章的权限矩阵）由 Harness 仓库的文档一致性测试逐行与源码核对：网关表对照 `vnag.gateways.get_gateway_names()`，工具表对照 `vnag.profile.CODING_TOOLS` 与各工具的并发标记，事件表与告警码表对照 `vnag/constant.py`，源码一改、表格没跟上，测试就会失败。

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

`CODING_TOOLS` 是唯一内置 Profile“开发助手”的工具白名单。`vnag/tools/` 中的 17 个内置工具里，15 个显式构造 `LocalTool` 或其子类，子代理入口 `delegate` 和模型发现工具 `list_models` 使用 `@tool` 装饰器。模型收到工具名、说明和参数表。Linux 与 macOS 注册 `bash`，Windows 注册 `pwsh`，两者只启用其一。

| 工具名 | 模块 | 并发安全 | 路径约束 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `bash` / `pwsh` | `vnag/shell.py` | 否 | 平台文件沙箱 | 前台执行命令或启动后台作业 |
| `read` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 1-based 行号分页读取 UTF-8 文本，每次最多 2000 行、50 KiB |
| `write` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 创建 UTF-8 文件或整篇覆盖已有文件 |
| `edit` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 精确替换字面片段，零命中或意外多处命中时报错 |
| `apply_patch` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 按 `*** Begin Patch` 格式执行多文件增删改移，整批预检后顺序提交，失败时保留先前的修改 |
| `glob` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 glob 模式查找文件 |
| `grep` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按正则搜索文件内容 |
| `job_list` | `vnag/shell.py` | 是 | 当前会话 | 列出运行中和已结束的 Shell 作业 |
| `job_output` | `vnag/shell.py` | 否 | 当前会话 | 消费未读输出和查询状态，可等待结束 |
| `job_kill` | `vnag/shell.py` | 否 | 当前会话 | 请求停止后台作业 |
| `read_image` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 读取 PNG、JPEG、GIF、WebP 图片并以附件回传，单图上限 5 MiB |
| `web_search` | `vnag/tools/web_tools.py` | 是 | 无 | 联网搜索，提供方在 `tool_search.json` 配置 |
| `web_fetch` | `vnag/tools/web_tools.py` | 是 | 无 | 经 Jina Reader 抓取网页并转为 Markdown |
| `write_todos` | `vnag/tools/todo_tools.py` | 否 | 无 | 提交完整清单，去除首尾空白后内容不能重复，即使状态不同也会拒绝。传 `[]` 清空 |
| `ask_user` | `vnag/tools/interaction_tools.py` | 否 | 无 | 向用户提问。仅在绑定 `ask_handler` 时暴露给模型；无处理器时的幻觉调用、空问题或非法选项均返回 `is_error=True` |
| `delegate` | `vnag/subagent.py`（`vnag/tools/subagent_tools.py` 兼容重导出） | 是 | 继承父会话 | 自由咨询可并发，固定角色按实际目标串行执行 |
| `list_models` | `vnag/subagent.py`（`vnag/tools/subagent_tools.py` 兼容重导出） | 是 | 无 | 查看可用网关或查询指定网关的模型与推理档位 |

表中的并发标记描述前台执行。`delegate` 选中固定角色时沿用角色的串行声明。配置 `TaskManager` 后，顶层会话可以传 `background=true` 提交独立任务，同一工作区的后台写任务互斥。

后台委派的 `task_*` 管理工具仅在启用 `TaskManager` 的引擎中注册。TUI 和 ACP 默认启用，内置开发助手自动获得这三项工具。自定义 Profile 仍按名称分别授权，子代理不能使用。三者仅接受本会话的任务编号，返回 JSON 状态和可用的结果。详见[跨轮后台委派](../extend/10_multi_agent.md#跨轮后台委派)。

- `task_status(task_id)` 立即查询任务状态。
- `task_wait(task_id, timeout=30)` 等待最多 60 秒，超时后任务继续运行。
- `task_cancel(task_id)` 请求协作取消，任务退出后才释放名额。

`Profile.use_skills=True` 且存在允许模型自主加载的技能时，引擎还会追加保留工具 `get_skill`，它不在上表中。用户点名直接提供本轮指南，详见[第 9 章](../extend/09_mcp_skills.md#使用技能)。

### Shell 输出与后台作业

每次调用都启动新进程。模型按顺序提供 `description` 和 `command`，执行接口也接受仅含 `command` 的调用。`workdir` 默认使用会话工作目录，相对路径按该目录解释。在 Linux 和 macOS 上，`workdir` 中的每级目录都必须能进入。例如，`missing` 不存在时，使用 `missing/..` 会报告启动失败。受限模式要求平台沙箱可用，无法隔离时明确拒绝。可以通过 `sandbox_permissions` 和 `justification` 申请单次扩大权限，宿主须单独批准。Windows 受限执行依赖预装的 ACL 启动器，部署条件见[路径和权限](../extend/08_policy.md)。

子进程中的 `DSH_HOME`、`DSH_SHELL` 和会话标识 `DSH_SESSION_ID` 由宿主设置。若路径策略未指定运行目录，前后台命令都使用引擎实际选定的运行目录。宿主能找到 Node 时，`DSH_NODE_EXECUTABLE` 指向其可执行文件。Windows 受限模式使用 ACL 启动器选定的 Node。直接调用没有会话标识。

自定义 `Profile` 启用了内置 Shell 却没有授权内置 `job_output` 时，命令只在前台运行。模型看不到 `run_in_background` 参数，强行请求后台执行会在启动前报错，前台命令超时会被终止。要在会话中收取长任务的结果，请同时启用 `job_output`。

`timeoutMs` 为正数，单位毫秒，`bash` 默认 60,000，`pwsh` 默认 120,000，最多 600,000。启用后台作业后，到期仍在运行的命令会返回已有输出和作业编号。传入 `run_in_background=true` 可立即获得编号，不设执行时限。同一会话最多同时登记 10 个活动作业。达到上限时，显式后台请求会失败，新的前台命令到期后会终止。脱离引擎直接执行本地工具时也没有可移交的作业表。

- 用 `job_list` 查看作业，再用 `job_output(job_id=...)` 收取上次读取以来的新输出。移交时已返回的部分不会重复出现。状态为 `stopping` 时也可读取命令在清理期间写出的内容。设置 `wait=true` 可等候结束，`timeout_ms` 须为有限正数，默认 30,000，最多 600,000。等待超时或用户通过 `steer()` 转向时会返回当前状态，作业继续运行。在取走输出前取消等待，未读内容仍可在后续读取或完成通知中取得。
- `job_kill(job_id=..., reason=...)` 请求停止。作业停止期间再次调用时，最后一次显式传入的 `reason` 会写入终态。省略它会保留已有理由。作业完成后，可用 `job_output` 核实最终状态。模型调用该工具停止运行中的作业后，不再单独收到完成通知。宿主直接调用 `engine.shell_jobs.kill()` 停止会话作业时，默认保留带停止原因的完成通知。Shell 作业不依赖后台委派的 `TaskManager`。
- 作业结束后，已启用 `job_output` 的会话在后续推理前接收完成通知。可放入 2,048 字节通知的短输出会随通知一起交付。完成通知可以随会话记录保存。空闲时不会自动发起新的模型请求。宿主直接启动的无主作业仅宿主可见。会话启动的作业只在当前会话实例中有效，关闭会话或引擎会停止其仍在运行的命令。

启动准备超时会返回 `[timed out after …ms]` 和 `[exit code: null]`。取消或准备超时后，允许后台执行且已获作业名额的前台调用再等待最多一个 `timeoutMs`。若仍未停止，`job_list` 中会显示 `stopping`，可用 `job_output` 确认终态。

后台作业的两路未读输出共享 256 KiB，超限时先丢弃最早的整块，单块过大时从完整字符处保留尾部。前台 stdout、stderr 各保留最近的 64,000 字节。有标准错误时，返回内容用 `[stderr]` 分隔。会话中超长的流可分别保存原始字节，单流上限 64 MiB，超限或写入失败时提示 `(unavailable)`。结果文本仍受[通用溢写规则](../core/07_context.md)约束。可用同一会话的 `read` 分页查看溢写文件。

成功且无输出时返回 `(no output)`。进程正常退出时，仅非零退出码附加 `[exit code: N]`，它代表外层 Shell，管道末段可能掩盖前段失败。POSIX 信号退出用 `[killed by signal: SIGTERM]` 等标记。非零退出仍返回命令结果，启动失败或取消则报告工具错误。

### 文件读取

四个文本工具、`read_image` 和两个检索工具在派发前检查取消信号。已取消的调用跳过参数校验、提权申请和文件访问。文件、检索、Shell 和作业工具会拒绝非有限数值（如 `NaN` 和 `Infinity`）。正常派发仅提取声明过的 JSON 字段。缺少必填字段或类型不符时返回参数错误。写入类工具还可申请[一次性扩大文件写入范围](../extend/08_policy.md#一次性扩大文件写入范围)。

`read(file_path, offset=1, limit=2000)` 返回 `<path>`、`<type>` 和 `<content>`，正文按原文件行号编号，文件开头的 UTF-8 BOM 不显示。两个分页参数都须为正整数，单页最多 2000 行。续读使用页脚给出的 `offset`。

每页正文和行间换行合计最多 50 KiB，不包含行号、外层标记和页脚。单行超过 2000 个 UTF-16 码元时截断。读取仍扫描到文件末尾，统计总行数并校验编码。分块读取期间也会检查取消请求。

`read_image(file_path)` 支持 PNG、JPEG、WebP 和 GIF。可以省略扩展名，有扩展名时须与文件内容一致。若把 PNG 命名为 `.jpg`，请先改成 `.png` 或转换格式。

每张图片最多 5 MiB，宽、高各不超过 65,535 像素，宽乘高不超过 64,000,000 像素。超限时请先缩小图片，再读取缩小后的副本。网关还可能有更严格的限制。

工具用随 VNAG 安装的 Pillow 解码首帧。成功时返回原图附件和标有 `<type>image</type>` 的文本，列出格式、像素尺寸和字节数。工具不会自动缩放或转码。无法解码或超限时，工具返回错误，回执不含附件，可以在同一会话换图重试。若[当前网关](16_gateways.md#多模态附件)无法回传工具图片，工具在读取文件前报错。旧会话仍按原附件摘要回放。

### 搜索结果的范围

省略 `path` 时搜索会话工作目录。显式指定 `path="."` 时，结果路径会带有 `./` 前缀。显式传入空字符串或纯空白路径会报错。指定子目录只缩小搜索范围，带目录的模式仍以会话工作目录为基准。例如，列出 `inbox/live/` 下的事件文件用 `glob("inbox/live/*.evt", path="inbox")`，搜索其内容用 `grep("SAMPLE", path="inbox", include="inbox/live/*.evt")`。直接指定单个文件时，ripgrep 会搜索该文件，即使文件名与过滤条件不匹配。

`glob` 按修改时间从早到晚列出前 100 条文件路径，包含隐藏和被忽略的文件，排除版本控制目录。`grep` 使用 ripgrep 正则和默认忽略规则，按文件分组显示前 250 条匹配行。`include` 接受单个正向模式，如 `*.{js,ts}`，空字符串等同省略。

`grep` 仅显示每行开头最多 2,000 个 UTF-8 字节。看到 `(line truncated)` 时，匹配位置可能在截去的部分。超出路径数或匹配数上限时，可按提示用 `read` 或 `grep` 查看同一会话的结果文件。文件包含全部结果，长行仍只保存行首预览。

两个工具都使用随 VNAG 安装的 ripgrep。首次检索时查找程序，安装记录缺失也会缓存到进程退出。若因此无法启动，请修复安装并重启进程。定位程序、启动、等待和处理结果共用 30 秒。工具在检查点发现超时后停止检索，回收进程可能需要额外时间。原始标准输出超过 20,000,000 字节时需缩小范围重试。若部分路径无法访问，退出码为 2 且已有命中，工具会保留命中并标明结果不完整。模式错误、损坏的匹配记录或进程异常终止均会报错。

### 修改已有文件

`write(file_path, content)` 自动创建父目录，已有文件会被整篇替换。覆盖之前请先读取并检查当前内容。局部替换用 `edit(file_path, old_string, new_string, *, replace_all=False)`。原文不能为空，新旧文本必须不同。工具会先检查这两项，再发起单次提权申请。默认要求原文只出现一次，重复出现时可增加上下文或指定 `replace_all=True`。新字符串为空时删除命中的文字。

写入、编辑和应用补丁时，工具会在目标所在目录创建私有暂存目录，写完后再原子替换目标。暂存目录名包含完整文件名、进程号和随机标识。若文件名接近文件系统上限，可能需要先缩短名称。替换成功后，即使空暂存目录清理失败，已发布的内容依然有效。

若系统拒绝创建暂存目录、临时文件或替换原文件，错误提示会给出目标路径和 `permission denied`。请检查目标所在目录的写入权限。若提示 `temp cleanup failed`，该目录还可能留有临时文件。

`edit` 在执行时匹配当前文件。之前读取之后发生的其他修改不会自动阻止写入。它和补丁更新都会拒绝非法 UTF-8 以及文件内任意位置的 NUL。读取只在前 8 KiB 检查 NUL。编辑和补丁更新会移除开头的 BOM，按 LF 匹配原文。若原文前 4096 个 UTF-16 码元内 CRLF 比单独的 LF 多，则按 CRLF 写回。

### 多文件补丁

`apply_patch(input)` 先按顺序推演整份补丁，语法或预检失败时没有文件会被修改。同一文件可以连续更新，也可先删除再创建。`Add File` 和 `Move to` 可以覆盖已有普通文件。删除和移动不接受末级符号链接作为源文件。若 `link` 指向 `note`，同一补丁先删除 `note` 再通过 `link` 新建文件，会重建 `note` 并保留链接。若链接最初悬空，先创建目标再写链接也会保留链接。直接通过仍悬空的链接新建文件会替换链接本身。提交时会重新检查写权限，链接改指其他目标时停止。普通写入在替换目标前检查取消。移动在发布目标前做最后一次取消检查，开始发布后会继续尝试删除源文件。

预检中找不到锚点或原文时，错误会给出补丁行号和首行预览。若预检通过后文件又被改动，提交时匹配失败会报告行号和失败阶段。请重新读取相关文件后再修改。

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
