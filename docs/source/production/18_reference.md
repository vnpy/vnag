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

`AGENTIC_TOOLS` 是内置 Profile“全能助手”的工具白名单。`vnag/tools/` 中的 14 个内置工具里，12 个显式构造 `LocalTool`，另两个子代理工具 `subagent` 和 `list_subagent_models` 使用 `@tool` 装饰器。工具名与 docstring 是发给模型的契约，1.0 冻结不改（例如 `run_shell` 在 Windows 上实际调用 PowerShell，但名字保持不变）。

| 工具名 | 模块 | 并发安全 | 路径约束 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `run_shell` | `vnag/tools/terminal_tools.py` | 否 | 仅校验工作目录 | 在工作区执行 Shell 命令，返回尾部输出与 `[exit code: N]` |
| `read` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 1-based 行号分页读取 UTF-8 文本，默认最多 2000 行、50 KiB |
| `write` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 新建文件或整文件覆盖写入，原子落盘 |
| `edit` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 精确替换字面片段；0 处命中或意外多处命中显式报错 |
| `apply_patch` | `vnag/tools/file_tools.py` | 否 | `PathPolicy` 写 | 按 `*** Begin Patch` 格式一次完成多文件增删改移，全量预检后逐文件原子写入 |
| `glob` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按 glob 模式查找文件 |
| `grep` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 按正则搜索文件内容 |
| `read_image` | `vnag/tools/file_tools.py` | 是 | `PathPolicy` 读 | 读取 PNG、JPEG、GIF、WebP 图片并以附件回传，单图上限 5 MiB |
| `web_search` | `vnag/tools/web_tools.py` | 是 | 无 | 联网搜索，提供方在 `tool_search.json` 配置 |
| `web_fetch` | `vnag/tools/web_tools.py` | 是 | 无 | 经 Jina Reader 抓取网页并转为 Markdown |
| `write_todos` | `vnag/tools/todo_tools.py` | 否 | 无 | 声明式覆盖当前任务的待办列表 |
| `ask_user` | `vnag/tools/interaction_tools.py` | 否 | 无 | 向用户提问，需要宿主提供 `ask_handler` |
| `subagent` | `vnag/tools/subagent_tools.py` | 是 | 继承父会话 | 派发临时子代理；仅 `read_only=True` 的调用并发执行 |
| `list_subagent_models` | `vnag/tools/subagent_tools.py` | 是 | 无 | 列出已注册网关、模型与推理档位 |

使用 `read` 续读时，请用页脚给出的 `offset`。行号从 1 开始，路径、行号、换行和页脚也占用 50 KiB 的输出预算，所以一页可能少于 `limit` 行。单行超过 2000 个字符时只显示前 2000 个字符和截断提示，下一行仍按原文件行号计数。

即使只读第一页，工具也会扫描到文件末尾来统计总行数并校验 UTF-8。文件后半段编码无效时，本次读取也会报错。

`apply_patch` 保留在 1.0 的代码与核心工具集中，本书主线以 `write` / `edit` 讲解文件修改，不展开补丁格式。`Profile.use_skills=True` 时引擎还会追加保留工具 `get_skill`（第 9 章），它不在上表中。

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

`vnag.constant.WarningCode` 的全部 9 个成员，即 `DeltaEvent.WARNING` 载荷中的 `payload["code"]`。“致命”列为“是”的成员组成 `FATAL_WARNING_CODES`：出现即判定本轮未正常完成，`TaskAgent.invoke()` 记为错误，无头 CLI 返回退出码 1，`subagent` 与 `AgentTool` 以 `is_error=True` 回传。ACP 对 `max_iterations` 单独处理，返回 `stopReason="max_turn_requests"`。

| 告警码 | 成员 | 致命 | 触发场景 |
| :--- | :--- | :--- | :--- |
| `max_iterations` | `MAX_ITERATIONS` | 是 | 循环耗尽 `Profile.max_iterations`（默认 200） |
| `protocol_error_limit` | `PROTOCOL_ERROR_LIMIT` | 是 | 连续 3 批工具调用全部是协议错误：未授权工具、坏 JSON、长度截断 |
| `repeat_call_limit` | `REPEAT_CALL_LIMIT` | 是 | 工具名与参数完全相同的调用连续达到 12 次 |
| `empty_tool_calls` | `EMPTY_TOOL_CALLS` | 是 | 结束原因为 `TOOL_CALLS` 却没有任何工具调用 |
| `unexpected_finish_reason` | `UNEXPECTED_FINISH_REASON` | 是 | 无工具调用且结束原因为 `UNKNOWN` 或 `None`。显式 `ERROR` 已提前结束本轮，不触发此告警 |
| `length_truncation` | `LENGTH_TRUNCATION` | 否 | 结束原因为 `LENGTH` 且没有工具调用；本轮到此结束，不再自动续写 |
| `compaction_failed` | `COMPACTION_FAILED` | 否 | 滚动摘要请求失败；本轮继续，连续失败 2 次后本轮只剪枝 |
| `llm_retry` | `LLM_RETRY` | 否 | 首帧前瞬态故障触发退避重试，载荷含 `attempt`、`max_retries`、`delay` |
| `steer_dropped` | `STEER_DROPPED` | 否 | 本轮提前结束且有转向消息被丢弃，载荷含 `count`。主动取消时不发此告警 |

三条与长度截断相关的规则：

- **无工具调用的截断**：发出 `length_truncation` 后结束本轮。1.0 早期开发快照会注入 `[vnag:continue]` 伪用户消息自动续写，1.0 已移除。
- **带工具调用的截断**：响应里的工具参数可能不完整，整批调用 fail-closed，不审批、不执行，各自得到说明截断原因的错误结果，模型在下一步看到这些结果；连续发生会累计到 `protocol_error_limit`。
- **旧会话兼容**：旧会话中的 `[vnag:continue]` 消息只读兼容：位于历史末尾的那一条在开始新一轮时被移除，TUI、GUI、ACP 回放历史时不显示这类消息，分叉与摘要切点也会跳过它；1.0 不会再生成新的续写消息。

## 权限模式

四档权限的决策矩阵见第 8 章，此处不重复。默认档位：交互 TUI 与 ACP 为 `auto_edits`，无头 CLI 为 `read_only`，`-y` 等价于 `full_auto`；桌面 GUI 不安装审批回调。

## 运行目录 `.vnag/`

### 目录如何确定

| 入口 | 规则 |
| :--- | :--- |
| 库调用 `AgentEngine(...)`、桌面 GUI、`load_json()` 等工具函数 | `vnag/utility.py` 的 `resolve_home_dir()`：显式传入的 `home_dir` → `use_home_dir()` 绑定的上下文目录 → 当前工作目录下**已存在**的 `.vnag/` → 用户主目录下的 `~/.vnag/` |
| `vnag cli`、`vnag tui`、`vnag acp` | `vnag/cli/bootstrap.py` 的 `resolve_home_dir_arg()`：`--home-dir` 参数，否则**固定**为 `~/.vnag/`，不受当前目录 `.vnag/` 影响 |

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
| `session/<会话ID>.json`、`session/_index.json` | 会话正文与可重建的元数据索引（第 6 章） | 引擎 |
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
