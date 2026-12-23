# VeighNa Agent 代码开发示例

该目录包含了 `vnag` 项目的各类功能代码示例，旨在帮助用户快速理解和使用 `vnag` 的核心组件。

每个子目录都聚焦于一个特定的功能模块，并提供了可直接运行的脚本。


## 快速开始

### 1. 安装依赖

运行示例前，请确保已安装 `vnag` 及其依赖：

部分示例需要额外的可选依赖（推荐通过 `pyproject.toml` 定义的 extras 按需安装）：

- **UI 示例**：`pip install -e ".[ui]"`（PySide6、PySide6-Addons、QDarkStyle）
- **CLI 示例**：`pip install -e ".[tui]"`（prompt_toolkit、rich）
- **MCP Tool 示例**：`pip install -e ".[mcp]"`（官方 `mcp` SDK）以及 Node.js 环境（用于 `npx` 类 MCP 服务）
- **其他厂商网关示例**：`pip install -e ".[gateways]"`（或单独安装 `[anthropic]`/`[bedrock]`/`[gemini]`/`[ollama]`）

如果遇到缺少依赖的错误，可以根据提示安装对应的包。


## 目录说明

- **agent**: 演示如何使用 `AgentEngine` 驱动大模型，并结合工具调用来完成复杂任务。
- **gateway**: 演示如何通过各类 `Gateway` 接口与不同的大模型服务（如 OpenAI、Anthropic、阿里云百炼）进行交互。
- **tool**: 演示如何使用 `LocalManager` 和 `McpManager` 来管理和执行本地或外部的工具。
- **ui**: 演示如何启动一个基于 `vnag` 的图形化聊天界面，用于与大模型进行交互。


## 示例说明

### Gateway 示例

- **run_completion_gateway**: 演示如何使用 `CompletionGateway` 调用 OpenAI Chat Completions 风格的 API 接口，例如 OpenAI 官方服务、OpenRouter 聚合路由服务等。

    - 使用时需要将 `connect_openai.json` 文件放置在用户目录下的 `.vnag` 文件夹中

- **run_anthropic_gateway**: 演示如何使用 `AnthropicGateway` 调用 Anthropic 风格的 API 接口，例如 Anthropic 官方服务、Kimi-K2 服务等。

    - 使用时需要将 `connect_anthropic.json` 文件放置在用户目录下的 `.vnag` 文件夹中

### Tool 示例

- **run_local_tool**: 演示如何使用 `LocalManager` 列出并执行 14 个扁平短名内置本地工具（含 `read`/`write`/`edit`/`apply_patch`/`glob`/`grep`/`read_image`/`run_shell`/`web_search`/`web_fetch`/`write_todos`/`ask_user`/`subagent`/`list_subagent_models`）及通过 `@tool` 装饰器注册自定义只读并发安全工具。

    - 文件与本地搜索工具默认受 `PathPolicy` 保护，读写边界自动锚定当前工作目录，硬拒绝 `~/.vnag`、工作区 `.vnag`、引擎运行目录、`connect_*.json` 凭据路径与越界符号链接（不再使用旧版 `tool_filesystem.json`）；终端工具 `run_shell` 同样校验工作目录 `cwd`

- **run_mcp_tool**: 演示如何使用 `with McpManager() as manager:` 通过官方 `mcp` SDK 发现和调用外部 MCP 工具，并在退出时显式关闭后台连接。

    - 使用时需要在用户目录下的 `.vnag` 文件夹中创建 `mcp_config.json` 文件
    - 配置格式示例：
    ```json
    {
      "mcpServers": {
        "filesystem": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
        },
        "sequential-thinking": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-sequential-thinking"]
        }
      }
    }
    ```
    - **server_name 说明**：`filesystem`、`sequential-thinking` 等是服务器的自定义名称，用于在配置中标识不同的 MCP 服务器。实际暴露给引擎的工具名称由 `<server_name>_<tool_name>` 构成，例如 `filesystem` 服务器提供的目录列举工具名为 `filesystem_list_directory`（区别于 VNAG 扁平短名内置本地工具如 `glob`/`read`）
    - **文件系统路径参数**：`filesystem` 服务器的 args 中最后一个参数 `"."` 指定了允许访问的根目录。`"."` 表示当前目录，也可以指定绝对路径如 `"D:/project"` 来限制访问范围
    - **重要提示（Windows）**：MCP filesystem 工具会严格比对路径大小写。在 Windows 上，请确保使用与实际文件夹名大小写一致的路径进入目录。例如，如果文件夹是 `D:\GitHub\vnag`，请使用 `cd D:\GitHub\vnag`（大写 GitHub）而不是 `cd D:\github\vnag`（小写 github），否则会导致 "Access denied" 错误。在 JSON 配置文件中，建议使用正斜杠如 `"D:/GitHub/vnag"`
    - 需要确保已安装 Node.js（MCP 工具通过 npx 命令执行）

### Agent 示例

- **run_minimal_offline**（推荐第一课）：零 API Key、零网络、隔离临时目录的最小可运行闭环，演示 `Profile → AgentEngine → TaskAgent.stream()` 与自定义 `@tool` 工具调用，不触碰 `~/.vnag/`。

- **run_task_agent**: 演示如何初始化 `AgentEngine`，创建智能体配置（Profile），并通过调用本地工具（`glob`/`read`/`run_shell`）和 MCP 工具（`filesystem_list_directory`）处理用户请求。

    - 使用时需要将 `connect_openai.json` 放置在 `.vnag/` 目录，并按需配置 `mcp_config.json`
    - 脚本演示使用 `list_session_metas()` 读取轻量元数据列表，并在退出时调用 `engine.close()`

- **run_agent_tool**: 演示如何将子智能体封装为 `AgentTool` 注册到主智能体，实现主从 Multi-Agent 协作。

- **run_multi_model_subagent**: 演示单引擎多 Gateway 注册表与并发只读 `subagent` 编排（`--offline` 免密钥直接运行离线多网关并行演示；实网模式配合 `--model` 与运行目录 `skills/` 中的 `ask-all` / `dev-flow` 技能使用）。

- **run_fork_and_effort**: 离线演示会话级 `reasoning_effort` 动态切换、一等分支 `fork_agent()`、跨网关切换与 `PathPolicy` 路径安全边界。

### UI 示例

- **run_chat_ui**: 演示如何初始化 `CompletionGateway` 并启动 `MainWindow`，从而运行一个可以与大模型进行交互的聊天应用。

    - 使用时需要将 `connect_openai.json` 文件放置在用户目录下的 `.vnag` 文件夹中
