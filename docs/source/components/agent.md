# Agent 智能体

Agent 是 VNAG 的核心概念，代表一个具有特定能力和行为的 AI 智能体。

## TaskAgent

`TaskAgent` 是标准的任务型智能体，提供完整的对话和工具调用能力。

### 创建 Agent

```python
from vnag.engine import AgentEngine
from vnag.object import Profile

# 通过引擎创建 Agent
agent = engine.create_agent(profile, save=True)
```

参数说明：
- `profile`: Agent 配置对象
- `save`: 是否保存会话到本地文件

### 属性

```python
# 会话 ID
agent.id

# 会话名称
agent.name

# 使用的模型
agent.model

# 消息历史
agent.messages

# 关联的配置
agent.profile

# 关联的引擎
agent.engine
```

### 对话方法

#### stream() - 流式对话

```python
for delta in agent.stream("你好"):
    # delta.id - 响应 ID
    # delta.content - 文本内容
    # delta.thinking - 思考过程（如果有）
    # delta.tool_calls - 工具调用请求
    # delta.finish_reason - 结束原因
    # delta.usage - Token 使用量
    
    if delta.content:
        print(delta.content, end="", flush=True)
```

#### invoke() - 阻塞式对话

```python
response = agent.invoke("你好")

print(response.id)       # 响应 ID
print(response.content)  # 完整内容
print(response.usage)    # Token 使用量
```

### 会话管理

```python
# 重命名会话
agent.rename("新名称")

# 设置模型
agent.set_model("gpt-4o")

# 检查是否存在可操作的最后一轮
if agent.round_prompt:
    # 删除最后一轮对话
    agent.delete_round()

    # 删除最后一轮并返回用户 prompt 与附件列表（用于重发）
    prompt, attachments = agent.pop_round()

# 生成会话标题
title = agent.generate_title(max_length=20)
```

### 中止流式生成

```python
# 在流式生成过程中中止
agent.abort_stream()
```

这会保存已生成的部分内容到会话历史。

## AgentTool

`AgentTool` 将一个 Agent 封装为可被其他 Agent 调用的工具。

### 创建 AgentTool

```python
from vnag.agent import AgentTool

# 创建专门的 Profile
expert_profile = Profile(
    name="代码专家",
    prompt="你是一个代码专家...",
    tools=["glob", "read", "run_shell"]
)

# 封装为工具
expert_tool = AgentTool(
    engine=engine,
    profile=expert_profile,
    model="gpt-4o",
    name="code-expert",           # 可选：自定义工具名
    description="调用代码专家分析代码"  # 可选：自定义描述
)

# 注册到引擎
engine.register_tool(expert_tool)
```

### 使用场景

AgentTool 适用于：
- **多 Agent 协作**：让一个 Agent 调用另一个专门的 Agent
- **能力组合**：将不同能力的 Agent 组合使用
- **任务分解**：复杂任务分解给多个专门的 Agent

```python
# 主 Agent 可以调用代码专家
main_profile = Profile(
    name="主助手",
    prompt="你是一个通用助手，可以调用代码专家帮助分析代码。",
    tools=["agent_code-expert"]  # 使用 agent_ 前缀
)

main_agent = engine.create_agent(main_profile)
```

## AgentEngine

`AgentEngine` 是智能体引擎，负责管理 Agent 的生命周期和工具系统。

### 初始化

```python
from vnag.engine import AgentEngine

engine = AgentEngine(gateway)
engine.init()
```

### Profile 管理

```python
# 添加配置
engine.add_profile(profile)

# 更新配置
engine.update_profile(profile)

# 获取配置
profile = engine.get_profile("名称")

# 获取所有配置
profiles = engine.get_all_profiles()

# 删除配置
engine.delete_profile("名称")
```

### Agent 管理

```python
# 创建 Agent
agent = engine.create_agent(profile, save=True)

# 获取 Agent
agent = engine.get_agent(session_id)

# 获取所有 Agent
agents = engine.get_all_agents()

# 删除 Agent
engine.delete_agent(session_id)
```

### 工具管理

```python
# 注册工具
engine.register_tool(my_tool)

# 获取工具 Schema
all_schemas = engine.get_tool_schemas()
filtered_schemas = engine.get_tool_schemas(["tool1", "tool2"])

# 获取本地工具
local_schemas = engine.get_local_schemas()

# 获取 MCP 工具
mcp_schemas = engine.get_mcp_schemas()

# 查询可用模型（返回 ModelInfo，调用时使用 model.id）
models = engine.list_models()
for model in models:
    print(model.id)
```

### 工具执行

```python
from vnag.object import ToolCall

# 执行工具
tool_call = ToolCall(
    id="call_123",
    name="glob",
    arguments={"pattern": "*.py"}
)
result = engine.execute_tool(tool_call)
```

### 流式请求

```python
from vnag.object import Request

request = Request(
    model="gpt-4o",
    messages=messages,
    tool_schemas=schemas
)

for delta in engine.stream(request):
    print(delta.content, end="")
```

## Profile 配置

Profile 定义了 Agent 的行为特征。

```python
from vnag.object import Profile

profile = Profile(
    name="助手名称",           # 必填
    prompt="系统提示词",        # 必填
    tools=["tool1", "tool2"], # 可用工具
    use_skills=False,         # 是否启用技能
    temperature=1.0,          # 生成温度
    max_tokens=4096,          # 最大输出
    max_iterations=200,       # 最大工具调用轮次
    reasoning_effort=None,    # 可选推理强度（如 off/low/medium/high/max）
    compaction_threshold=0,   # 固定输入 token 阈值，0 表示关闭固定阈值触发
    compaction_ratio=None,    # 可选上下文窗口比例阈值，范围 (0, 1]
    compaction_turns=3        # 压缩后保留最近轮数
)
```

### 字段说明

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `name` | str | 必填 | 配置名称 |
| `prompt` | str | 必填 | 系统提示词 |
| `tools` | list[str] | 必填 | 可用工具名称列表（可传空列表 `[]`） |
| `use_skills` | bool | False | 是否启用技能系统 |
| `temperature` | float | None | 生成温度。部分模型支持 0-2 范围调节，部分模型会固定为 `1.0` 或忽略该参数 |
| `max_tokens` | int | None | 最大输出 token |
| `max_iterations` | int | 200 | 最大工具调用轮次 |
| `reasoning_effort` | str \| None | None | 可选推理强度档位（缺省继承网关配置） |
| `compaction_threshold` | int | 0 | 固定输入 token 阈值（按含缓存读写的 `usage.total_input_tokens` 比较，0 表示关闭固定阈值主动触发） |
| `compaction_ratio` | float \| None | None | 可选上下文窗口占比触发阈值，范围 `(0, 1]`（结合 `ModelInfo.context_window` 计算窗口安全预算） |
| `compaction_turns` | int | 3 | 压缩后保留最近完整轮次参与后续请求 |

## Session 会话

Session 保存了完整的对话历史。

```python
from vnag.object import Session

session = Session(
    id="session_id",
    profile="配置名称",
    name="会话名称",
    model="gpt-4o",
    messages=[]
)
```

调用 `engine.create_agent(profile, save=True)`（默认 `save=False`）时，`Session` 会以原子方式保存到 `.vnag/session/` 目录，并同步维护轻量可重建元数据索引 `.vnag/session/_index.json`（有效索引命中时冷启动仅加载元数据，按需加载单个会话正文；索引缺失或变更时自动读盘重建）。

支持会话级 `reasoning_effort`、多 Gateway 切换（`set_gateway()`）与一等分支 `fork()` / `engine.fork_agent()`（记录可选 `parent_id` 并在安全工具平衡边界复制前缀）。两级会话压缩既可由 `compaction_threshold` / `compaction_ratio` 主动触发，也可在请求遭遇上下文溢出时自动被动触发重试（均不删除 `Session` 原始消息历史，仅影响出站请求窗口）。

## 下一步

- [Gateway 网关](gateway.md) - 了解大模型 API 接口
- [Tool 工具系统](tool.md) - 了解工具系统

