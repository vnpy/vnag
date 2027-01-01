# 常见问题

## 入门

### 没有 API Key 能学吗？

能。第一篇 7 章和第二篇的 Demo 全部使用离线网关，不联网、不产生费用。`examples/README.md` 列出了全部离线入口与对应章节。

### 怎么接入一个 OpenAI 兼容的模型服务？

用 `Completion` 网关。在运行目录写 `connect_completion.json`，填入 `base_url`、`api_key`，需要时再填 `proxy`，然后在界面里选择 `Completion`，或启动命令行时加 `--gateway Completion`。`OpenAI` 网关对接的是 OpenAI 官方 Responses API，不是通用兼容协议。

### 运行目录到底在哪里？

四个官方宿主默认使用 `~/.vnag/`，命令行可以用 `--home-dir` 改。直接使用 SDK 时优先用当前目录下已存在的 `.vnag/`，没有时用 `~/.vnag/`。完整规则见第 18 章参考手册的“运行目录”一节。

### 必须用 `async` 吗？

不需要。VNAG 的公开接口全部是同步的。在异步程序里，用 `asyncio.to_thread()` 或线程池包一层 `agent.invoke()` / 迭代 `agent.stream()` 即可（第 17 章）。

## 运行行为

### 模型从来不调用我注册的工具？

依次检查：

1. 工具名是否写进了 `Profile.tools` 白名单。只注册不授权，工具 Schema 不会发给模型。
2. 所选模型是否支持工具调用（Function Calling）。
3. 检查 Profile 的工具授权和引擎的 `get_tool_schemas()` 返回值。普通 SDK 使用详细日志时，也可查看请求中的 `tool_schemas`。

### 工具返回“路径访问被拒绝”？

先检查[文件权限](../extend/08_policy.md)。文本写入默认限于工作区、临时目录和明确授权的额外目录。文本读取和检索可指定工作区外的普通路径。图片读取仍限于工作区、`read_allowlist` 和当前会话的溢写目录。运行目录、凭据和越界链接受保护。当前会话的溢写目录只读。

### 无头 CLI 为什么不写文件？

无头模式默认 `--permission-mode read_only`。允许在工作区内编辑文件用 `--permission-mode auto_edits`，允许执行命令等全部操作用 `-y`。stderr 中的拒绝提示会写明该加哪个参数。

### 回答说到一半就停了，还出现“模型输出因长度限制被截断”？

模型达到了 `max_tokens` 上限，本轮发出 `length_truncation` 告警后结束，1.0 不会自动续写。可以在 Profile 里调大 `max_tokens`，或直接在下一轮让模型继续。

### 长任务越跑越慢、费用越来越高？

在 Profile 中配置上下文压缩：`compaction_threshold`（按上一步输入 token 数触发）或 `compaction_ratio`（按模型窗口比例触发）。超长工具输出本身会自动溢写，只把首尾预览交给模型（第 7 章）。

### 怎么看模型实际收到和返回了什么？

官方宿主默认只记录调用信息。直接使用普通 SDK 时，详细请求与响应 JSON 写在 `<运行目录>/log/<会话ID>.log`（`DEBUG` 级别）。也可以继承 `LogTracer`，在 `on_llm_start()` 里打印 `Request`（第 17 章）。

### `ask_user` 没有弹出提问？

`ask_user` 需要宿主提供 `ask_handler`。TUI、GUI 与支持表单的 ACP 客户端都已接好；无头 CLI 与未绑定处理器的会话会自动隐藏 `ask_user`（若模型仍强行调用则以授权错误返回）；自己写宿主时请在 `create_agent(..., ask_handler=...)` 传入回调（第 8 章）。

### 可以让 GUI 和 CLI 同时打开同一个会话吗？

可以浏览。请只从一个宿主执行任务。SQLite 会拒绝过期版本的写入，但无法撤回工具已产生的外部操作。出现冲突时核对执行结果，再重新加载会话（第 6 章）。

## 安装与环境

### 启动 GUI 提示缺少 AI 服务依赖？

所选网关需要的 SDK 没有安装。按提示执行，例如 `pip install "vnag[anthropic]"`，或用 `pip install "vnag[gateways]"` 一次装全 4 个可选 SDK；也可以在弹出的配置窗口里切换到已安装依赖的服务。

### 怎么配置网络代理？

在对应的 `connect_*.json` 中填写 `proxy` 字段，例如 `"proxy": "http://127.0.0.1:7890"`。显式配置优先。留空时，宿主检查 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 及其小写形式。

使用 SOCKS 代理时，请先在运行 VNAG 的环境中执行 `pip install "httpx[socks]"`。CLI、TUI、ACP 和 GUI 会将 `socks://` 转换为 `socks5://`，也支持 `socks5h://`。若缺少 `socksio` 或使用 SOCKS4，主网关会提示错误并停止启动，避免绕过代理或切换厂商。请检查系统代理设置后重试。

联网搜索与网页抓取工具分别在 `tool_search.json`、`tool_web.json` 中配置 `proxy`。

### Windows 上可用的 Shell 工具是什么？

Windows 注册 `pwsh`，优先启动 PowerShell 7，找不到时尝试 Windows PowerShell。Linux 和 macOS 注册 `bash`。Python 调用方可从 `vnag.profile.SHELL_TOOL` 获取当前工具名。

Windows 的 `read-only` 和 `workspace-write` 需要 Node.js 与预装的 `@deepseek-ai/dsh-sandbox-windows-acl@0.4.0-rc.1`。后端不可用时，工具会拒绝命令并返回诊断。安装目录和权限要求见[Shell 工作目录与文件沙箱](../extend/08_policy.md#shell-工作目录与文件沙箱)。

### 自定义工具和技能放在哪里？

见第 4 章与第 9 章：显式传入 `home_dir` 时分别是 `<home_dir>/tools/` 和 `<home_dir>/skills/`（命令行宿主默认即 `~/.vnag/tools/`、`~/.vnag/skills/`）；未传时位于 `get_working_dir()` 下。也可以在代码里直接 `engine.register_tool(...)`。
