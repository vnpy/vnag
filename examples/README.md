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
- **Vector / Segmenter / RAG 示例**：`pip install -e ".[rag]"`（`markdown-it-py`、`libclang`、`sentence-transformers`、`chromadb`、`qdrant-client`、`duckdb`、`numpy`）

如果遇到缺少依赖的错误，可以根据提示安装对应的包。


## 目录说明

- **agent**: 演示如何使用 `AgentEngine` 驱动大模型，并结合工具调用来完成复杂任务。
- **gateway**: 演示如何通过各类 `Gateway` 接口与不同的大模型服务（如 OpenAI、Anthropic、阿里云百炼）进行交互。
- **rag**: 演示如何构建一个完整的 RAG（Retrieval-Augmented Generation）应用，包括知识库的解析、向量化、检索和生成。
- **segmenter**: 演示 `vnag` 中提供的多种文本及代码分段器的使用方法，用于将非结构化数据处理成结构化的知识片段。
- **tool**: 演示如何使用 `LocalManager` 和 `McpManager` 来管理和执行本地或外部的工具。
- **ui**: 演示如何启动一个基于 `vnag` 的图形化聊天界面，用于与大模型进行交互。
- **vector**: 演示如何与向量数据库（ChromaDB 和 Qdrant）进行交互，包括数据的新增和检索。


## 示例说明

### Gateway 示例

- **run_completion_gateway**: 演示如何使用 `CompletionGateway` 调用 OpenAI Chat Completions 风格的 API 接口，例如 OpenAI 官方服务、OpenRouter 聚合路由服务等。

    - 使用时需要将 `connect_openai.json` 文件放置在用户目录下的 `.vnag` 文件夹中

- **run_anthropic_gateway**: 演示如何使用 `AnthropicGateway` 调用 Anthropic 风格的 API 接口，例如 Anthropic 官方服务、Kimi-K2 服务等。

    - 使用时需要将 `connect_anthropic.json` 文件放置在用户目录下的 `.vnag` 文件夹中

### Vector 示例

- **run_chromadb_demo**: 演示如何使用 `ChromadbVector` 将 Markdown 文件分段入库并检索（默认本地 `SentenceEmbedder`，可选 `DashscopeEmbedder`）。

- **run_duckdb_demo**: 演示如何使用基于 DuckDB 的 `DuckdbVector` 完成向量写入与检索。

- **run_qdrant_demo**: 演示如何使用 `QdrantVector` 完成向量写入与检索。

### RAG 示例

- **run_ctp_rag**: 演示一个针对 CTP API 的 RAG 应用，解析 knowledge 目录下的 C++ 头文件，将其向量化后存储，并根据用户提问检索相关信息以生成回答。

    - 请在 `examples/rag/` 目录下运行，以读取 `./knowledge/include/ctp` 头文件
    - 默认使用本地 `SentenceEmbedder`（无需 API Key，首次运行会自动下载模型）
    - 使用时需要将 `connect_openai.json` 文件放置在用户目录下的 `.vnag` 文件夹中（用于大模型回答）

### Segmenter 示例

- **run_cpp_segmenter**: 演示如何使用 `CppSegmenter` 解析 C++ 头文件。

    - 无需额外配置，脚本会自动解析示例头文件

- **run_markdown_segmenter**: 演示如何使用 `MarkdownSegmenter` 解析 Markdown 文件。

    - 无需额外配置，脚本会自动解析示例 Markdown 文件

- **run_python_segmenter**: 演示如何使用 `PythonSegmenter` 解析 Python 代码文件。

    - 无需额外配置，脚本会自动解析示例 Python 文件

- **run_simple_segmenter**: 演示如何使用 `SimpleSegmenter` 按固定长度对文本进行切分。

    - 无需额外配置，脚本会自动对示例文本进行分段

### Tool 示例

- **run_local_tool**: 演示如何使用 `LocalManager` 列出并执行内置本地工具（含 `datetime-tools_*`、`file-tools_*`、`network-tools_*`、`web-tools_*`、`code-tools_*`）及通过 `@tool` 装饰器注册自定义只读并发安全工具。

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
    - **server_name 说明**：`filesystem`、`sequential-thinking` 等是服务器的自定义名称，用于在配置中标识不同的 MCP 服务器。实际暴露给引擎的工具名称由 `<server_name>_<tool_name>` 构成，例如 `filesystem` 服务器提供的目录列举工具名为 `filesystem_list_directory`（区别于 VNAG 内置本地工具 `file-tools_list-directory`）
    - **文件系统路径参数**：`filesystem` 服务器的 args 中最后一个参数 `"."` 指定了允许访问的根目录。`"."` 表示当前目录，也可以指定绝对路径如 `"D:/project"` 来限制访问范围
    - **重要提示（Windows）**：MCP filesystem 工具会严格比对路径大小写。在 Windows 上，请确保使用与实际文件夹名大小写一致的路径进入目录。例如，如果文件夹是 `D:\GitHub\vnag`，请使用 `cd D:\GitHub\vnag`（大写 GitHub）而不是 `cd D:\github\vnag`（小写 github），否则会导致 "Access denied" 错误。在 JSON 配置文件中，建议使用正斜杠如 `"D:/GitHub/vnag"`
    - 需要确保已安装 Node.js（MCP 工具通过 npx 命令执行）

### Agent 示例

- **run_task_agent**: 演示如何初始化 `AgentEngine`，创建智能体配置（Profile），并通过调用本地工具（`datetime-tools_day-of-week`）和 MCP 工具（`filesystem_list_directory`）处理用户请求。

    - 使用时需要将 `connect_openai.json` 放置在 `.vnag/` 目录，并按需配置 `mcp_config.json`
    - 脚本演示使用 `list_session_metas()` 读取轻量元数据列表，并在退出时调用 `engine.close()`

- **run_agent_tool**: 演示如何将子智能体封装为 `AgentTool` 注册到主智能体，实现主从 Multi-Agent 协作。

- **run_multi_model_subagent**: 演示单引擎多 Gateway 注册表与并发只读 `subagent` 编排（`--offline` 免密钥直接运行离线多网关并行演示；实网模式配合 `--model` 与运行目录 `skills/` 中的 `ask-all` / `dev-flow` 技能使用）。

- **run_fork_and_effort**: 离线演示会话级 `reasoning_effort` 动态切换、一等分支 `fork_agent()`、跨网关切换与 `PathPolicy` 路径安全边界。

### UI 示例

- **run_chat_ui**: 演示如何初始化 `CompletionGateway` 并启动 `MainWindow`，从而运行一个可以与大模型进行交互的聊天应用。

    - 使用时需要将 `connect_openai.json` 文件放置在用户目录下的 `.vnag` 文件夹中
