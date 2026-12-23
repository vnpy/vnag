# 快速开始

本教程提供两种快速体验方式：**零 API Key 离线体验**（推荐首次上手与读源码）与 **真实大模型桌面/代码体验**。

## 方式一：零 API Key 离线体验（30 秒）

无需配置任何 API 密钥或网络，全部运行目录隔离在临时目录中，不触碰 `~/.vnag/`：

```bash
python examples/agent/run_minimal_offline.py
```

该脚本会走通一次完整的 `Profile → AgentEngine → TaskAgent.stream()` 与 `@tool` 调用闭环。如需进一步跟读源码，请查看 [源码阅读路径](source_reading.md)。

## 方式二：连接真实大模型

### 第一步：配置 API 密钥

VNAG 需要 API 密钥来与大模型服务进行通信。

1. 在项目根目录下创建 `.vnag` 目录（如果不存在）
2. 创建配置文件 `connect_openai.json`（或其他服务商）
3. 填入您的 API 配置

**示例配置文件**：

```json
{
    "api_key": "sk-YourAPIKey",
    "base_url": "https://api.openai.com/v1"
}
```

:::{tip}
您也可以通过 UI 界面配置：运行程序后，点击【菜单栏 → 功能 → AI服务配置】
:::

## 第二步：运行聊天 UI

在项目根目录下运行：

```bash
python examples/ui/run_chat_ui.py
```

恭喜！您现在应该能看到一个美观的聊天窗口了。

## 第三步：创建您的 Agent

在 UI 界面中：

1. **创建 Profile**：点击左侧面板的「+」按钮，定义 Agent 的系统提示词、工具集和模型参数
2. **新建会话**：基于 Profile 创建新的对话会话
3. **开始对话**：在输入框中输入消息，与 Agent 交互

## 通过代码创建 Agent

如果您希望通过代码控制 Agent，可以参考以下示例：

```python
from vnag.utility import load_json
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.engine import AgentEngine
from vnag.object import Profile

# 1. 加载配置并初始化网关
setting = load_json("connect_openai.json")
gateway = CompletionGateway()
gateway.init(setting)

# 2. 初始化引擎
engine = AgentEngine(gateway)
engine.init()

# 3. 创建 Profile（智能体配置）
profile = Profile(
    name="我的助手",
    prompt="你是一个乐于助人的 AI 助手。",
    tools=["glob", "read"],  # 工具列表，不需要工具时传空列表 []
    temperature=1.0
)

# 4. 创建 Agent 并对话
agent = engine.create_agent(profile)
agent.set_model("gpt-4o-mini")

# 流式输出
for delta in agent.stream("你好，请介绍一下你自己"):
    if delta.content:
        print(delta.content, end="", flush=True)
```

## 使用工具

VNAG 支持两种类型的工具：

### 本地工具

内置提供 14 个简洁扁平的核心本地工具（涵盖文件读写/编辑/搜索、终端执行、联网搜索/抓取、待办、交互提问与只读子代理）。在 Profile 中添加工具名称即可使用：

```python
profile = Profile(
    name="工具助手",
    prompt="你是一个能够使用工具的助手。",
    tools=[
        "glob",       # 按模式列出匹配文件
        "read",       # 分页读取文件内容
        "run_shell",  # 在工作目录内执行终端命令
    ]
)
```

### MCP 工具

MCP 工具需要在 `.vnag/mcp_config.json` 中配置：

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

配置后，MCP 工具会自动加载，可在 Profile 的工具列表中选择使用。

## 运行示例

`examples` 目录提供了丰富的示例脚本：

```bash
# 测试 Gateway
python examples/gateway/run_completion_gateway.py

# 测试本地工具
python examples/tool/run_local_tool.py

# 测试 MCP 工具
python examples/tool/run_mcp_tool.py

# 测试 TaskAgent
python examples/agent/run_task_agent.py
```

## 下一步

- [核心概念](key_concepts.md) - 深入理解 Agent、Profile、Tool 等概念
- [教程](../tutorial/index.md) - 更多详细的使用教程
- [API 参考](../api/index.rst) - 查看完整的 API 文档

