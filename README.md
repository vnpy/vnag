# VNAG - Your Agent, Your Data.

<p align="center">
    <img src ="https://img.shields.io/badge/version-0.9.1-blueviolet.svg"/>
    <img src ="https://img.shields.io/badge/platform-windows|linux|macos-yellow.svg"/>
    <img src ="https://img.shields.io/badge/python-3.13+-blue.svg" />
    <img src ="https://img.shields.io/github/license/vnpy/vnag.svg?color=orange"/>
</p>

<p align="center">
  <img src="https://vnag.oss-cn-shanghai.aliyuncs.com/vnag_0.2.0.png" width="800" alt="VNAG Screenshot">
</p>

VeighNa Agent (vnag) 是一款专为AI Agent开发而设计的Python框架，致力于为开发者提供简洁、强大且易于扩展的Agent构建工具。秉承"Your Agent, Your Data"的理念，vnag让您能够完全掌控自己的AI Agent和数据流程。

## 项目介绍

vnag是VeighNa团队推出的全新AI Agent开发框架，旨在降低AI Agent开发的门槛，让更多开发者能够快速构建属于自己的智能助手。

### 核心特点

- **🤖 可定制智能体与多模型协同**: 支持单引擎多 Gateway 注册表、会话级 `reasoning_effort` 动态切换、一等分支 `fork()`，可用 `delegate` 并发发起只读咨询或调用宿主授权的固定角色。
- **🔧 双核工具体系与路径安全**: 内置 17 个简洁扁平核心本地工具（含 `@tool` 装饰器、Pydantic 校验、只读工具线程池并行与 `PathPolicy` 路径/凭据边界），并基于官方 `mcp` SDK 支持 MCP 远程工具及单服务显式重连刷新。
- **🧠 技能系统**: 随包提供四份只读指南。用户可直接输入 `/ask-all`、`/dev-flow`、`/vnag-doc`、`/office`，后两项也可由模型按需加载。用户同名技能优先，`Profile.use_skills` 控制两种入口。详见[技能与刷新](docs/source/extend/09_mcp_skills.md)。
- **🔌 统一 API 接口**：内置 13 家主流大模型网关（支持流式输出、思考/推理签名安全回传与两级上下文压缩自愈）。
- **🎨 现代化 UI**：基于 PySide6 的图形化界面，支持会话惰性加载、增量 DOM 渲染、非阻塞会话级提问、多 Gateway / 推理强度切换与「从此处分叉」。
- **⌨️ 命令行界面**：使用 `vnag tui` 打开 Textual 全屏终端，或用 `vnag cli --task` 运行无头任务。
- **📝 智能对话**：支持Markdown渲染的聊天界面
- **💾 数据管控**：本地化的对话历史和配置管理
- **🧩 易于扩展**：清晰的模块化架构，便于二次开发

### 适用场景

- AI聊天机器人开发
- 智能客服系统
- 知识问答助手
- 个人AI助理
- 企业内部智能工具

## 环境准备与安装

### 1. 克隆项目

1.0 正式发布前，请从包含本书离线示例的开发分支源码目录运行。克隆后请确认当前分支包含 `examples/agent/run_minimal_offline.py`。

```bash
git clone https://github.com/vnpy/vnag.git
cd vnag
```

### 2. (推荐) 创建并激活虚拟环境

为了保持项目依赖的隔离，强烈建议您使用 Python 虚拟环境。

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境 (Windows)
.\venv\Scripts\activate

# 激活虚拟环境 (macOS/Linux)
source venv/bin/activate
```

### 3. 安装依赖

需要 **Python 3.13 及以上版本**。核心框架保持轻量，按需通过可选依赖组（extras）安装扩展模块：

```bash
# 仅安装核心框架与 OpenAI 兼容网关
pip install -e .

# 按需叠加可选依赖组：
# [gui] PySide6 桌面界面 | [tui] Textual 终端界面 | [mcp] 官方 MCP SDK
# [gateways] Anthropic/Bedrock/Gemini/Ollama | [all] 全部功能
pip install -e ".[gui,mcp,tui]"
```

## 快速开始

根据您的目标选择最快入口：

- **5 分钟零 API Key 离线体验（推荐首次上手 / 读源码）**：直接运行最小离线示例，无需任何密钥或网络，也不触碰 `~/.vnag/`：
  ```bash
  python examples/agent/run_minimal_offline.py
  ```
- **阅读核心源码**：推荐先跑通上述离线示例，再按 `object.py → gateway.py → engine.py → agent.py → local.py → gateways/completion_gateway.py` 顺序跟读（详见 [第 1 章：5 分钟离线闭环与阅读地图](docs/source/core/01_offline_loop.md)）。
- **启动桌面聊天 UI**：完成下方 3 步配置真实 API 密钥即可体验图形化对话与管理界面。

### 您的第一个桌面 Agent (3步搞定)

跟随以下三个步骤，您将在3分钟内启动一个功能完备的聊天机器人UI。

**第1步：安装依赖**

在仓库根目录运行 `python -m pip install -e ".[gui]"`。已安装 `gui` 或 `ui` 可选依赖的用户可跳过此步。

**第2步：配置API密钥**

vnag 需要 API 密钥来与大模型服务进行通信。

1.  请参考 "配置" 章节的说明，在 `.vnag` 目录下创建一个 `connect_xxx.json` 文件（如 `connect_openai.json`、`connect_deepseek.json` 等）。
2.  打开该文件，填入对应服务的 API Key 和 Base URL。
3.  也可以先启动 GUI，在统一设置窗口中配置 AI 服务和模型。

**第3步：运行聊天UI**

一切准备就绪！在项目根目录下运行以下命令：

```bash
vnag gui
```

现在，您应该能看到一个美观的聊天窗口了！恭喜您成功运行了第一个 Agent！

运行后，您将看到一个完整的 Agent 管理界面。在这里，您可以创建和配置自己的智能体（Agent），定义它的系统提示词（System Prompt）、选择需要使用的工具、并调整模型参数（如温度）等。

### 自定义您的 Agent

VNAG 自带一个 Profile「开发助手」，作为图形界面、命令行、终端界面和 ACP 的默认配置，提供 17 个核心工具和技能系统。您可以创建自定义 Profile 来调整系统提示词、可用工具和模型参数。

**核心概念:**

- **Agent (智能体)**: 一个独立的智能体实例，拥有自己的对话历史和配置。
- **Profile (配置)**: 定义了 Agent 行为的配置模板，包括：
  - **系统提示词 (Prompt)**: 设定 Agent 的角色和行为准则。
  - **工具集 (Tools)**: 从本地工具和MCP工具中选择 Agent 可以使用的工具。
  - **模型参数**: 如 `temperature`, `max_tokens` 等，用于控制模型的生成行为。需要注意的是，部分模型会固定使用 `1.0` 或忽略自定义温度。

**两种方式来自定义 Agent:**

1.  **通过UI界面（推荐）**:
    运行 `vnag gui` 启动图形化界面。在界面中，您可以直观地创建和管理 Profile，然后基于选定的 Profile 创建 Agent 实例进行对话。

2.  **通过代码**:
    `examples/agent/run_task_agent.py` 脚本详细演示了如何通过代码来创建 `Profile` 对象，并使用 `AgentEngine` 来创建一个 `TaskAgent` 实例。这为您提供了更大的灵活性，可以将 vnag 集成到您自己的应用程序中。

## 功能示例

`examples` 目录提供了丰富的示例脚本，帮助您快速了解和掌握 vnag 框架的各项功能。所有示例均可在项目根目录下直接运行。

| 功能模块 | 示例脚本 | 说明 |
|---------|---------|------|
| **Gateway<br/>网关** | `run_completion_gateway.py`<br/>`run_anthropic_gateway.py` | 测试与不同大模型提供商的 API 连接 |
| **Tool<br/>工具** | `run_local_tool.py`<br/>`run_mcp_tool.py` | 本地工具和 MCP 远程工具调用 |
| **Agent<br/>智能体** | `run_task_agent.py`<br/>`run_agent_tool.py`<br/>`run_multi_model_subagent.py`<br/>`run_fork_and_effort.py` | 创建配置 `TaskAgent`、主从 `AgentTool`、多网关并发只读咨询 `delegate` 与一等 `fork()` / `reasoning_effort` |
| **宿主调度** | `examples/agent/run_background_tasks_offline.py` | 离线演示 `delegate(background=True)`、后台写入互斥与跨轮汇报 |
| **UI<br/>界面** | `examples/gui/run_chat_gui.py` | 图形化智能体管理和调试界面 |

运行示例：

```bash
# 示例：测试 OpenAI Gateway
python examples/gateway/run_completion_gateway.py

# 示例：运行聊天 UI
python examples/gui/run_chat_gui.py

# 其他示例类似，将对应路径和文件名替换即可
```

## 配置

vnag 采用统一的配置文件管理机制，所有配置文件都存放在名为 `.vnag` 的隐藏目录中。

### 加载逻辑

- **库调用与 GUI** 默认优先使用当前工作目录下已存在的 `.vnag/`，否则使用 `~/.vnag/`。库调用可用 `home_dir` 或 `use_home_dir()` 显式指定目录。导入时不创建目录，首次写入时才按需创建。
- **CLI、TUI 与 ACP** 默认固定使用 `~/.vnag/`。要打开项目内的配置和会话，请传 `--home-dir <项目>/.vnag`。

### 配置文件示例

#### 网关连接配置

每个网关对应一个 `connect_{gateway_name}.json` 文件，存放在 `.vnag/` 目录下。

```json
// connect_openai.json（OpenAI 及兼容接口）
{
    "api_key": "sk-YourOpenAIKey",
    "base_url": "https://api.openai.com/v1"
}
```

```json
// connect_deepseek.json（DeepSeek，支持思维链推理）
{
    "api_key": "sk-YourDeepSeekKey",
    "base_url": "https://api.deepseek.com"
}
```

支持的网关：OpenAI、Completion、Anthropic、Ollama、DeepSeek、智谱、火山引擎、Moonshot、MiniMax、百炼、OpenRouter、Bedrock、Gemini，共 13 家。各网关的类名、可选依赖与配置字段请参考 [第 18 章参考手册](docs/source/production/18_reference.md)。

#### MCP 配置

MCP 工具通过 `.vnag/mcp_config.json` 配置，依赖本地 [Node.js](https://nodejs.org/) 环境：

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```

## 项目结构

```
vnag/
├── vnag/                # 核心框架
│   ├── agent.py         # 智能体（TaskAgent / AgentTool）
│   ├── engine.py        # 智能体引擎
│   ├── profile.py       # 内置配置预设与运行环境上下文
│   ├── compaction.py    # 出站剪枝与滚动摘要
│   ├── retry.py         # 上下文溢出识别与瞬态故障重试
│   ├── storage.py       # 会话元数据索引与持久化辅助
│   ├── spill.py         # 超长工具输出溢写
│   ├── policy.py        # 路径安全边界与四档权限决策
│   ├── local.py         # 本地工具管理器与 @tool 装饰器
│   ├── mcp.py           # MCP 客户端桥接管理器
│   ├── skill.py         # 技能系统
│   ├── skills/          # 四份只读随包指南
│   ├── gateways/        # 大模型网关（13 种）
│   ├── tools/           # 内置本地工具（17 个核心扁平工具，含 delegate）
│   ├── host/            # 宿主共用的引导、任务命令、代理检查与路径补全
│   ├── cli/             # 统一命令入口与无头 CLI
│   ├── tui/             # Textual 全屏终端界面
│   ├── gui/             # PySide6 桌面图形界面
│   └── acp/             # ACP stdio 服务端
├── examples/            # 功能示例脚本
└── docs/                # 项目文档
```

各模块的详细说明请参考 [官方文档](docs/source/index.md)，按四篇十八章从离线闭环读到宿主与生产进阶。

### 内置工具

VNAG 的 17 个内置工具覆盖文件与检索（`read`、`write`、`edit`、`apply_patch`、`glob`、`grep`、`read_image`）、终端执行与作业（`bash` 或 `pwsh`、`job_list`、`job_output`、`job_kill`）、联网搜索与抓取（`web_search`、`web_fetch`）、待办与交互（`write_todos`、`ask_user`），以及子代理委派与模型发现（`delegate`、`list_models`）。

文件与检索工具使用 `PathPolicy`，支持分页读取、精确编辑和随包安装的 ripgrep。凭据文件、运行目录和工作区越界链接受保护。终端命令以 `workdir` 指定目录，执行权限由宿主的 Shell 沙箱策略决定。Linux 和 macOS 使用 `bash`，Windows 使用 `pwsh`。系统后端无法提供受限沙箱时，工具会拒绝命令并返回诊断。

前台命令超过等待时间后可以转为后台作业。用 `job_output` 继续读取新输出，用 `job_kill` 停止作业。每条输出流在前台回执中保留自己的尾部，超过内联上限时尝试保存到会话溢写目录。详见[工具参考](docs/source/production/18_reference.md)和示例 `examples/tool/run_local_tool.py`。

`vnag tui` 和 `vnag acp` 还支持后台子代理任务。可以告诉开发助手“在后台审查配置，先返回任务编号”，然后继续当前对话。用 `/tasks` 查看任务列表，`/tasks <ID>` 查看结果，`/cancel <ID>` 请求取消。完成提示只显示状态，不会自动调用模型。

Python 宿主可在构造 `AgentEngine` 时传入 `task_manager=TaskManager()`。后台派发仍使用 `delegate`，默认等待结果，指定 `background=true` 时立即返回任务编号。自定义 Profile 需要分别授权管理工具。详见[多 Agent 协作](docs/source/extend/10_multi_agent.md#跨轮后台委派)。

## 功能概览

| 模块 | 说明 |
|------|------|
| **Agent 引擎** | 纯同步 ReAct 循环、多 Gateway 注册表、两级上下文压缩自愈、一等 `fork()`、Rust JSON 持久化与惰性元数据索引、技能与 MCP 极简 L1 刷新 |
| **LLM 网关** | 13 家网关（OpenAI、Anthropic、Ollama、DeepSeek、智谱、火山引擎、Moonshot、MiniMax、百炼、OpenRouter、Bedrock、Gemini 及通用 Completion），支持流式输出、动态 `reasoning_effort` 与思维链签名保护 |
| **工具系统** | `@tool` 装饰器 + Pydantic 校验、只读工具线程池并行、Spill 输出溢写、官方 `mcp` SDK 远程工具、17 个内置扁平核心工具与 `PathPolicy` 路径安全边界 |
| **图形界面** | 基于 PySide6 的聊天 UI，支持惰性会话加载、WebEngine 增量渲染、非阻塞会话级提问、多 Gateway / 推理强度切换与从此处分叉 |
| **命令行界面** | Textual 全屏 TUI 支持交互式提问，CLI 支持无头任务 |

详细的功能更新记录请参考 [CHANGELOG](CHANGELOG.md)。

## 贡献代码

我们欢迎所有形式的贡献！无论是bug报告、功能建议还是代码贡献。

### 开发流程

1. **Fork 本项目**：点击 GitHub 页面右上角的 Fork 按钮
2. **克隆到本地**：`git clone https://github.com/your-username/vnag.git`
3. **创建功能分支**：`git checkout -b feature/AmazingFeature`
4. **进行开发**：编写代码、添加测试、更新文档
5. **提交更改**：`git commit -m 'Add some AmazingFeature'`
6. **推送到远程**：`git push origin feature/AmazingFeature`
7. **提交 Pull Request**：在 GitHub 上创建 PR，详细描述您的更改

### 代码规范

项目使用以下工具确保代码质量：

- **Ruff**：代码格式化和 linting
- **MyPy**：静态类型检查

在提交代码前，请运行：

```bash
# 代码检查
ruff check .

# 类型检查
mypy vnag

# 运行测试
python -m pytest
```

### 问题反馈

如果您遇到任何问题或有建议，请通过以下方式联系我们：

- 在GitHub上提交[Issue](https://github.com/vnpy/vnag/issues)
- 发送邮件至：contact@mail.vnpy.com

## 版权说明

本项目采用MIT开源协议，详情请参阅[LICENSE](LICENSE)文件。

---

**立即开始您的AI Agent开发之旅！🚀**
