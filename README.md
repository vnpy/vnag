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

- **🤖 可定制智能体与多模型协同**: 支持单引擎多 Gateway 注册表、会话级 `reasoning_effort` 动态切换、一等分支 `fork()` 与并发只读 `subagent`（源码 `skills/` 目录提供 `ask-all` 与 `dev-flow` 多模型协同技能）。
- **🔧 双核工具体系与路径安全**: 内置 14 个简洁扁平核心本地工具（含 `@tool` 装饰器、Pydantic 校验、只读工具线程池并行与 `PathPolicy` 路径/凭据边界），并基于官方 `mcp` SDK 支持 MCP 远程工具及单服务显式重连刷新。
- **🧠 技能系统**: 两级加载机制与 `SkillManager.reload()` 热刷新，源码仓库内置 8 个标准运行时技能（位于 `skills/` 目录），按需加载避免上下文膨胀。
- **🔌 统一 API 接口**：内置 13 家主流大模型网关（支持流式输出、思考/推理签名安全回传与两级上下文压缩自愈）。
- **🎨 现代化 UI**：基于 PySide6 的图形化界面，支持会话惰性加载、增量 DOM 渲染、非阻塞会话级提问、多 Gateway / 推理强度切换与「从此处分叉」。
- **⌨️ 命令行界面**：基于Prompt Toolkit的CLI交互界面，适合终端环境下使用。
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
# [ui] PySide6 桌面界面 | [tui] CLI 终端界面 | [mcp] 官方 MCP SDK
# [gateways] Anthropic/Bedrock/Gemini/Ollama | [all] 全部功能
pip install -e ".[ui,mcp,tui]"
```

## 快速开始

根据您的目标选择最快入口：

- **5 分钟零 API Key 离线体验（推荐首次上手 / 读源码）**：直接运行最小离线示例，无需任何密钥或网络，也不触碰 `~/.vnag/`：
  ```bash
  python examples/agent/run_minimal_offline.py
  ```
- **阅读核心源码**：推荐先跑通上述离线示例，再按 `object.py → gateway.py → engine.py → agent.py → local.py → gateways/completion_gateway.py` 顺序跟读（详见 `docs/source/getting_started/source_reading.md`）。
- **启动桌面聊天 UI**：完成下方 3 步配置真实 API 密钥即可体验图形化对话与管理界面。

### 您的第一个桌面 Agent (3步搞定)

跟随以下三个步骤，您将在3分钟内启动一个功能完备的聊天机器人UI。

**第1步：安装依赖**

如果您已经完成了上一章节 "环境准备与安装" 的操作，那么依赖已经安装完毕，可以跳过此步。

**第2步：配置API密钥**

vnag 需要 API 密钥来与大模型服务进行通信。

1.  请参考 "配置" 章节的说明，在 `.vnag` 目录下创建一个 `connect_xxx.json` 文件（如 `connect_openai.json`、`connect_deepseek.json` 等）。
2.  打开该文件，填入对应服务的 API Key 和 Base URL。
3.  您也可以通过UI界面【菜单栏-功能-AI服务配置】可视化配置API服务。

**第3步：运行聊天UI**

一切准备就绪！在项目根目录下运行以下命令：

```bash
python examples/ui/run_chat_ui.py
```

现在，您应该能看到一个美观的聊天窗口了！恭喜您成功运行了第一个 Agent！

运行后，您将看到一个完整的 Agent 管理界面。在这里，您可以创建和配置自己的智能体（Agent），定义它的系统提示词（System Prompt）、选择需要使用的工具、并调整模型参数（如温度）等。

### 自定义您的 Agent

VNAG 自带一个 Profile「全能助手」，作为图形界面、命令行、终端界面和 ACP 的默认配置，提供 14 个核心工具和技能系统。您可以创建自定义 Profile 来调整系统提示词、可用工具和模型参数。

**核心概念:**

- **Agent (智能体)**: 一个独立的智能体实例，拥有自己的对话历史和配置。
- **Profile (配置)**: 定义了 Agent 行为的配置模板，包括：
  - **系统提示词 (Prompt)**: 设定 Agent 的角色和行为准则。
  - **工具集 (Tools)**: 从本地工具和MCP工具中选择 Agent 可以使用的工具。
  - **模型参数**: 如 `temperature`, `max_tokens` 等，用于控制模型的生成行为。需要注意的是，部分模型会固定使用 `1.0` 或忽略自定义温度。

**两种方式来自定义 Agent:**

1.  **通过UI界面（推荐）**:
    运行 `python examples/ui/run_chat_ui.py` 启动图形化界面。在界面中，您可以直观地创建和管理 Profile，然后基于选定的 Profile 创建 Agent 实例进行对话。

2.  **通过代码**:
    `examples/agent/run_task_agent.py` 脚本详细演示了如何通过代码来创建 `Profile` 对象，并使用 `AgentEngine` 来创建一个 `TaskAgent` 实例。这为您提供了更大的灵活性，可以将 vnag 集成到您自己的应用程序中。

## 功能示例

`examples` 目录提供了丰富的示例脚本，帮助您快速了解和掌握 vnag 框架的各项功能。所有示例均可在项目根目录下直接运行。

| 功能模块 | 示例脚本 | 说明 |
|---------|---------|------|
| **Gateway<br/>网关** | `run_completion_gateway.py`<br/>`run_anthropic_gateway.py` | 测试与不同大模型提供商的 API 连接 |
| **Tool<br/>工具** | `run_local_tool.py`<br/>`run_mcp_tool.py` | 本地工具和 MCP 远程工具调用 |
| **Agent<br/>智能体** | `run_task_agent.py`<br/>`run_agent_tool.py`<br/>`run_multi_model_subagent.py`<br/>`run_fork_and_effort.py` | 创建配置 `TaskAgent`、主从 `AgentTool`、多网关并发只读 `subagent` 与一等 `fork()` / `reasoning_effort` |
| **UI<br/>界面** | `run_chat_ui.py` | 图形化智能体管理和调试界面 |

运行示例：

```bash
# 示例：测试 OpenAI Gateway
python examples/gateway/run_completion_gateway.py

# 示例：运行聊天 UI
python examples/ui/run_chat_ui.py

# 其他示例类似，将对应路径和文件名替换即可
```

## 配置

vnag 采用统一的配置文件管理机制，所有配置文件都存放在名为 `.vnag` 的隐藏目录中。

### 加载逻辑

1.  **优先加载当前目录**：程序启动时，会首先检查当前工作路径下是否存在 `.vnag` 目录。如果存在，则会直接加载该目录下的所有配置文件。
2.  **备选用户主目录**：如果当前工作路径下没有 `.vnag` 目录，程序会自动在您的系统用户主目录（Home Directory）下寻找并使用 `.vnag` 目录。如果该目录不存在，程序会自动创建。

通过这种方式，您可以为不同的项目设置独立的本地配置，或者配置一个全局共享的配置。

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

支持的网关：OpenAI、Anthropic、Ollama、DeepSeek、智谱、火山引擎、Moonshot、MiniMax、百炼、OpenRouter、Bedrock、Gemini。各网关的完整配置示例请参考 [Gateway 文档](docs/source/components/gateway.md)。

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
│   ├── compaction.py    # 窗口安全上下文压缩与溢出自愈
│   ├── storage.py       # 会话元数据索引与持久化辅助
│   ├── spill.py         # 超长工具输出溢写
│   ├── path_policy.py   # 路径安全边界控制器
│   ├── local.py         # 本地工具管理器与 @tool 装饰器
│   ├── mcp.py           # MCP 客户端桥接管理器
│   ├── skill.py         # 技能系统
│   ├── gateways/        # 大模型网关（13 种）
│   ├── tools/           # 内置本地工具（14 个核心扁平工具，含 subagent）
│   ├── ui/              # GUI 图形界面
│   └── cli/             # CLI 命令行界面
├── examples/            # 功能示例脚本
├── skills/              # 技能文件目录
└── docs/                # 项目文档
```

各模块的详细说明请参考 [核心概念](docs/source/getting_started/key_concepts.md) 和 [核心组件](docs/source/components/index.md) 文档。

### 内置工具

vnag 内置了 14 个简洁扁平核心本地工具，覆盖文件与代码检索（`read`/`write`/`edit`/`apply_patch`/`glob`/`grep`/`read_image`）、终端执行（`run_shell`）、联网检索与抓取（`web_search`/`web_fetch`）、待办与交互（`write_todos`/`ask_user`）以及异构多模型子代理（`subagent`/`list_subagent_models`），开箱即用。文件系统与本地搜索工具受 `PathPolicy` 保护（默认锚定当前工作目录，硬拒绝 `~/.vnag`、工作区 `.vnag`、引擎运行目录、`connect_*.json` 凭据路径与越界符号链接；终端工具同时通过 `PathPolicy` 校验命令执行工作目录 `cwd`，但命令进程自身访问不处于文件系统沙箱内），支持窗口化读取、严格唯一编辑、`apply_patch` 与 `rg` 优先搜索；交互工具支持模型在 GUI 或 CLI 中主动向用户提问并等待回答。工具定义与使用示例见 `vnag/tools/` 与 `examples/tool/run_local_tool.py`。

## 功能概览

| 模块 | 说明 |
|------|------|
| **Agent 引擎** | 纯同步 ReAct 循环、多 Gateway 注册表、两级上下文压缩自愈、一等 `fork()`、Rust JSON 持久化与惰性元数据索引、技能与 MCP 极简 L1 刷新 |
| **LLM 网关** | 13 家网关（OpenAI、Anthropic、Ollama、DeepSeek、智谱、火山引擎、Moonshot、MiniMax、百炼、OpenRouter、Bedrock、Gemini 及通用 Completion），支持流式输出、动态 `reasoning_effort` 与思维链签名保护 |
| **工具系统** | `@tool` 装饰器 + Pydantic 校验、只读工具线程池并行、Spill 输出溢写、官方 `mcp` SDK 远程工具、14 个内置扁平核心工具与 `PathPolicy` 路径安全边界 |
| **图形界面** | 基于 PySide6 的聊天 UI，支持惰性会话加载、WebEngine 增量渲染、非阻塞会话级提问、多 Gateway / 推理强度切换与从此处分叉 |
| **命令行界面** | 基于 Prompt Toolkit 的 CLI，支持自动补全、Markdown 终端渲染与上下文隔离的交互式提问 |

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
