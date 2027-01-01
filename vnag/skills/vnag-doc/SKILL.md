---
name: vnag-doc
description: 查阅本版 VNAG 离线手册，解答安装、宿主使用、网关配置、工具权限、会话迁移与排障问题。
---

# VNAG 同版速查

回答时标明本指南显示的版本和所用小节，先给最短可用步骤，区分默认行为与用户设置。以下资料已随软件安装，无需联网或读取安装目录。不要把当前开发版行为套用到其他版本。若现场与指南不符，请用户提供脱敏的版本、命令和错误摘要。只咨询时不修改配置，不读取或索要密钥、令牌及私密对话。

## 安装和启动

- Python 3.13 起。核心包 `pip install vnag` 含无头命令、OpenAI 与兼容网关。按需选 `vnag[gui]`、`vnag[tui]`、`vnag[acp]`、`vnag[mcp]` 或 `vnag[gateways]`。在同一解释器里用 `python -m pip show vnag` 核对安装和版本，`vnag --help` 查看命令。下载依赖需网络或本地包源。阅读本手册不需要联网，调用远端模型仍需要连接且可能计费。
- GUI 用 `vnag gui`，在「设置 → AI 服务与模型」选择服务、填写连接信息并配置常用模型。TUI 用 `vnag tui`，用 `/help`、`/gateway`、`/model` 和 `/profile` 查看或切换。ACP 客户端可通过 `vnag acp` 启动标准输入输出服务。不要往协议标准输出写调试文本。
- 单次任务可用 `vnag cli --task "概括 README" --output json`，`--task -` 从标准输入读取，`--gateway`、`--model`、`--profile` 选择路由与配置。无头默认只读，需用户回答时不能弹窗。命令找不到先核对虚拟环境，缺少 PySide6 或 Textual 时核对对应可选依赖。

## 运行目录、会话与迁移

- 四个宿主默认共用用户目录 `~/.vnag/`。命令行的 `--home-dir` 选择独立运行库，`--cwd` 指定工作区。找不到配置或会话时先核对两者。SDK 未指定 home_dir 时优先使用当前目录已有的 .vnag。不要把运行目录或 connect_*.json 纳入版本库。
- CLI 用 `--continue` 续接当前工作区最近会话，`--resume ID` 指定会话，`--no-save` 让新会话不落库。TUI 用 `/sessions` 切换，`/fork` 分叉，`/compact` 压缩早期历史。旧 JSON 会话需显式导入，迁移前备份，不直接编辑数据库。
- 已绑定工作区 AGENTS.md 的会话恢复后需要重新确认。CLI 在同一工作区用 `--project-instructions` 核对原版；若内容已变，先在交互端核对或另开会话。启用会把正文随业务请求发给当前模型，委派不能改网关或模型。不要为排障自行解除绑定。

## 技能、工具与审批

- 「开发助手」默认开启技能。以 `/office 检查报表公式` 这样的完整名称开头，名称与任务之间留空格。office 和 vnag-doc 也可经 get_skill 按需读取；ask-all 与 dev-flow 只接受用户点名。关闭 Profile.use_skills 会关闭两种入口。旧会话第一条系统消息保留，当前可用项以刷新后的目录和权限为准。
- 添加技能时在运行库 skills/ 下建子目录，SKILL.md 的 YAML 头写 name 和 description。用户同名正文优先，不能放宽随包限制。TUI 用 `/reload`，GUI 用工具页「刷新技能」。旧提示引用 search-then-read 等通用技能时，从源码 examples/skills/ 按需部署或更新提示。
- 工具缺失先核对 Profile.tools、可选依赖和 MCP 服务状态。MCP 配置文件为运行库下的 mcp_config.json，TUI 用 `/reload mcp 服务名` 重连单个服务。加载技能不能开通工具。read_only、ask、auto_edits、full_auto 是不同审批模式，切换前核对具体副作用。文件工具受 PathPolicy 限制，终端工作目录检查无法隔离整个进程。
- 文本文件的 read、edit 和 write 接收 file_path，apply_patch 接收 input。覆盖前先读取，编辑失败后核对最新原文。旧版自由咨询工具 subagent、consult 改用 delegate，模型发现改用 list_models，检查自定义 Profile 和旧技能副本。

## Python 集成

先初始化网关，再构造 AgentEngine(gateway, home_dir=...) 并调用 engine.init()。用 engine.create_agent(profile) 建会话，agent.set_model(...) 选模型。agent.invoke(...) 返回聚合结果，agent.stream(...) 逐帧产生 Delta。仅对直接用户输入传 user_input=True；宿主自动任务保持默认值。退出时在 finally 中调用 engine.close()。排障可先用返回预设 Delta 的离线网关分开检查宿主、工具循环与真实连接。
