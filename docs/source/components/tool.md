# Tool 工具系统

工具系统让 Agent 能够与外部世界交互。VNAG 支持本地工具和 MCP 工具两种类型。

## 工具类型

| 类型 | 说明 | 管理器 |
|------|------|--------|
| **本地工具** | Python 函数封装 | `LocalManager` |
| **MCP 工具** | 远程工具服务器 | `McpManager` |
| **Agent 工具** | Agent 封装的工具 | 直接注册到引擎 |

## LocalTool 本地工具

### 创建本地工具

```python
from vnag.local import LocalTool

def get_weather(city: str) -> str:
    """获取城市天气信息
    
    Args:
        city: 城市名称
    
    Returns:
        天气信息字符串
    """
    return f"{city}天气晴朗，温度25°C"

# 方式1：自动从函数提取信息
weather_tool = LocalTool(get_weather)

# 方式2：自定义名称和描述
weather_tool = LocalTool(
    function=get_weather,
    name="weather",                    # 自定义名称
    description="获取指定城市的天气",    # 自定义描述
    parameters={...}                   # 自定义参数 schema
)
```

### 工具命名规则

本地工具默认采用**扁平函数名**（可直接用 `@tool` 装饰或传入 `LocalTool(fn)`），不再添加模块前缀；若不同来源发生重名，引擎会在注册阶段显式报错拒绝：

```python
from vnag.local import tool

@tool(concurrency_safe=True)
def get_weather(city: str) -> str:
    """获取城市天气信息。"""
    return f"{city}天气晴朗"

# 工具名称为：get_weather
```

### 注册工具

```python
# 方式1：通过引擎注册
engine.register_tool(weather_tool)

# 方式2：放置在 tools 目录自动加载
# 文件：tools/my_tools.py
# 或：vnag/tools/my_tools.py（内置工具所在目录）
```

### 自动加载

工具管理器会自动加载以下位置的工具：

1. `vnag/tools/*.py` - 内置工具
2. `tools/*.py` - 用户自定义工具（工作目录）

**自动加载示例**：

```python
# 文件：tools/calculator_tools.py

from vnag.local import LocalTool

def add(a: float, b: float) -> str:
    """两数相加"""
    return str(a + b)

def multiply(a: float, b: float) -> str:
    """两数相乘"""
    return str(a * b)

# 必须是 LocalTool 实例才会被加载
add_tool = LocalTool(add)
multiply_tool = LocalTool(multiply)
```

## LocalManager 本地工具管理器

```python
from vnag.local import LocalManager

manager = LocalManager()

# 注册函数
manager.register_function(my_function)

# 注册工具
manager.register_tool(my_tool)

# 列出所有工具
schemas = manager.list_tools()
for schema in schemas:
    print(f"{schema.name}: {schema.description}")

# 执行工具
result = manager.execute_tool("tool-name", {"arg1": "value1"})
```

## ToolSchema 工具定义

```python
from vnag.object import ToolSchema

schema = ToolSchema(
    name="get_weather",
    description="获取城市天气信息",
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称"
            },
            "unit": {
                "type": "string",
                "description": "温度单位",
                "enum": ["celsius", "fahrenheit"]
            }
        },
        "required": ["city"]
    }
)
```

### 参数类型映射

| Python 类型 | JSON Schema 类型 |
|-------------|------------------|
| `str` | `string` |
| `int` | `integer` |
| `float` | `number` |
| `bool` | `boolean` |
| `list` | `array` |
| `dict` | `object` |

对于 `Optional[T]` 或 `T | None` 这类可选类型，VNAG 会自动生成对应的基础类型，并附带 `nullable: true`。例如：

```python
def replace_content(
    path: str,
    old_content: str,
    new_content: str,
    *,
    expected_occurrences: int | None = None,
) -> str:
    ...
```

生成的参数片段类似：

```python
{
    "expected_occurrences": {
        "type": "integer",
        "nullable": True
    }
}
```

## ToolCall 工具调用

当模型需要调用工具时，会返回 `ToolCall` 对象：

```python
from vnag.object import ToolCall

for delta in gateway.stream(request):
    if delta.tool_calls:
        for call in delta.tool_calls:
            print(f"ID: {call.id}")
            print(f"名称: {call.name}")
            print(f"参数: {call.arguments}")
```

## ToolResult 工具结果

工具执行后返回 `ToolResult`：

```python
from vnag.object import ToolResult

result = ToolResult(
    id="call_xxx",           # 关联的调用 ID
    name="get_weather",      # 工具名称
    content="北京天气晴朗",   # 执行结果
    is_error=False           # 是否出错
)
```

## McpManager MCP 工具管理器

### 配置 MCP 服务器

在 `.vnag/mcp_config.json` 中配置：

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

### 使用 MCP 管理器

```python
from vnag.mcp import McpManager

manager = McpManager()

# 列出工具
schemas = manager.list_tools()
for schema in schemas:
    print(f"{schema.name}: {schema.description}")

# 执行工具
result = manager.execute_tool("read_file", {"path": "test.txt"})
```

### MCP 工具命名

当 `mcp_config.json` **只配置了 1 个 MCP 服务**时，VNAG 会自动为工具名添加服务器名前缀，格式为 `{服务器名}_{工具名}`：

- `filesystem_read_file`
- `filesystem_write_file`
- `sequential-thinking_think`

当配置了**多个 MCP 服务**时，工具名以 MCP 服务器返回的原始名称为准（不添加前缀）。此时需要注意不同服务器之间可能存在的工具名冲突。

## 内置工具

VNAG 内置 **14 个简洁扁平的核心本地工具**（无模块前缀），只读工具支持有界线程池并发执行，写/副作用工具串行执行：

| 工具名称 | 类型 | 说明 |
|---|---|---|
| `read` | 只读并发 | 按行范围分页读取文本文件（带行号） |
| `write` | 串行写入 | 新建或覆写工作区内的文本文件 |
| `edit` | 串行写入 | 严格唯一片段替换（0 命中显式报错） |
| `apply_patch` | 串行写入 | 多文件统一补丁（全量预检、原子落盘与失败回滚） |
| `glob` | 只读并发 | 按通配符列出匹配文件（优先使用 `rg`） |
| `grep` | 只读并发 | 正则搜索文件内容（优先使用 `rg`） |
| `read_image` | 只读并发 | 读取本地图片为 `ToolOutput` 附件供多模态模型查看 |
| `run_shell` | 串行执行 | 在受 `PathPolicy` 保护的工作目录内执行本地终端命令 |
| `web_search` | 只读并发 | 统一联网搜索入口（按可用 provider 自动回退，配置位于 `.vnag/tool_search.json`） |
| `web_fetch` | 只读并发 | 抓取指定 URL 正文并转换为适合模型阅读的文本/Markdown |
| `write_todos` | 串行声明 | 声明式维护当前轮次的任务待办清单 |
| `ask_user` | 串行交互 | 向用户发起开放式/选项式提问并等待纯文本回答（依赖前端处理器） |
| `subagent` | 默认只读并发 | 派生受深度与白名单约束的同/异构模型子代理（默认 `read_only=True`） |
| `list_subagent_models` | 只读并发 | 查询当前引擎所有已注册网关的可用模型列表 |

## 工具权限与路径安全（`PathPolicy`）

文件系统、本地搜索与终端工作目录统一由 `vnag.path_policy.PathPolicy` 保护（不再读取旧版 `.vnag/tool_filesystem.json`）：

```python
from vnag.engine import AgentEngine
from vnag.path_policy import PathPolicy

policy = PathPolicy(cwd="/path/to/project", read_allowlist=["/path/to/docs"])
engine = AgentEngine(gateway, path_policy=policy)
```

安全边界说明：

- 基于 `realpath` 校验归属，写入严格限定在 `cwd`，读取限定在 `cwd`、`read_allowlist` 及当前会话只读 `spill_dir`；
- 硬拒绝 `~/.vnag`、工作区 `.vnag`、引擎 `home_dir`、任意位置的 `connect_*.json` 凭据文件、越界符号链接/Windows junction、UNC/ADS/保留设备名及 `.git/hooks` 写入；
- 内置文件工具采用扁平核心集：`read`、`write`、`edit`、`apply_patch`、`glob`、`grep`、`read_image`；
- 超长工具输出会自动溢写（Spill）到会话私有目录并返回首尾预览与只读回看路径；工具执行失败或坏参数会以 `is_error=True` 明确回传模型自纠。

## 最佳实践

### 1. 清晰的文档字符串

```python
def search_database(query: str, limit: int = 10) -> str:
    """在数据库中搜索信息
    
    根据查询条件搜索数据库，返回匹配的结果。
    
    Args:
        query: 搜索关键词或查询语句
        limit: 返回结果的最大数量，默认10条
    
    Returns:
        JSON 格式的搜索结果
    """
    ...
```

### 2. 返回字符串

```python
# 好：返回字符串
def get_count() -> str:
    return str(42)

# 不好：返回其他类型
def get_count() -> int:
    return 42
```

### 3. 处理异常

```python
def risky_operation(param: str) -> str:
    try:
        result = do_something(param)
        return str(result)
    except Exception as e:
        return f"错误: {str(e)}"
```

## 下一步

- [Message 消息](message.md) - 了解消息结构
- [教程 - 使用本地工具](../tutorial/local_tool.md) - 实践教程
- [教程 - 使用 MCP 工具](../tutorial/mcp_tool.md) - MCP 教程

