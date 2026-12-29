# 第 4 章：工具契约：把函数交给模型

## 学习目标

- 用 `@tool` 把一个普通同步函数注册成模型可调用的工具，知道它的 JSON Schema 从哪里来。
- 理解 `concurrency_safe` 和 `read_only` 分别如何影响调度与权限。
- 知道工具出错时为什么要抛异常，以及异常如何变成 `is_error=True` 回传给模型。
- 了解 `AgentEngine.execute_tool()` 的路由与工具目录发现规则。

本章放在 ReAct 主循环之前，是因为第 5 章的 Action 阶段几乎全部在调度工具。先把“工具是什么”讲清楚，主循环就好读了。

## 最小离线 Demo

```bash
python examples/tool/run_local_tool_offline.py
```

这个示例只用到引擎的工具路由，不需要请求模型。工具本身是一个带类型注解和 docstring 的函数：

```{literalinclude} ../../../examples/tool/run_local_tool_offline.py
:language: python
:pyobject: divide
```

注册后分别用合法参数和会触发异常的参数调用它：

```{literalinclude} ../../../examples/tool/run_local_tool_offline.py
:language: python
:pyobject: run_calls
```

输出（JSON Schema 部分已省略缩进）：

```text
JSON Schema: {"name": "divide", "description": "计算每份的平均值，份数必须大于零。",
  "parameters": {"additionalProperties": false,
                 "properties": {"total": {"type": "integer"}, "count": {"type": "integer"}},
                 "required": ["total", "count"], "type": "object"}}
concurrency_safe=True
count=2 is_error=False 42.0
count=0 is_error=True 工具 [divide] 执行失败: ValueError: 份数必须大于零
```

## 原理：函数签名就是工具说明书

模型看不到你的 Python 代码，它只能看到一份 JSON Schema：工具名、描述、参数类型。`@tool` 从函数本身推导出这三样东西：

| Schema 部分 | 来源 | 注意 |
| :--- | :--- | :--- |
| `name` | 函数名，或 `@tool(name=...)` | 只允许 ASCII 字母、数字、下划线和连字符 |
| `description` | 函数 docstring，或 `@tool(description=...)` | **docstring 会原样发给模型**，改文案等于改工具契约 |
| `parameters` | 参数类型注解，经 Pydantic `TypeAdapter` 生成 | 默认 `additionalProperties: false`；`bool`、`int`、`float` 严格区分；名字含 `KEY`、`TOKEN` 等敏感词的参数不导出默认值 |

```{literalinclude} ../../../vnag/local.py
:language: python
:pyobject: tool
```

上面截取的是 `@tool` 的实现（文件里它前面还有两个 `@overload` 类型声明）：它只是用参数构造一个 `LocalTool`。真正的推导与校验在 `LocalTool.__init__`、`validate_arguments()` 和 `execute()` 里：

- **调用前校验。** 自动推导 Schema 时，`validate_arguments()` 用对应的 Pydantic 校验器处理参数，校验失败会抛出 `ToolError`，函数体不会执行。显式传入 `parameters` 时，这一步只检查输入是否为字典并复制它，字段校验由工具负责。
- **只支持同步函数**：`async def` 会在注册时被拒绝。每批只有一个调用时，调度器在当前线程直接串行执行。只有同批多个并发安全调用才交给 `ThreadPoolExecutor`。
- **执行失败。** 工具抛出的 `ToolError` 和其他 `Exception` 都会经过脱敏，再由引擎转成 `ToolResult(is_error=True)`。

### 失败要显式

工具遇到问题时应该**抛异常**，而不是返回一段“出错了”的普通文本。差别在于 `is_error` 标志：Anthropic 等协议会把它原生透传给模型，模型据此判断这次调用失败了，需要换参数或换思路。返回普通文本时，模型可能把错误信息当成正常结果继续推理。

需要表达业务错误时，直接 `raise ToolError("具体原因")`（`vnag.object.ToolError`）。

### 并发安全与只读声明

`@tool(concurrency_safe=True)` 声明工具可与同组工具并发执行。第 5 章的调度器会把连续的并发安全调用放入同组，其他调用各自串行执行。内置工具的并发标记见第 18 章。

工具作者可用 `@tool(read_only=True)` 或 `LocalTool(..., read_only=True)` 显式声明工具仅查询数据或返回计算结果。宿主审批和子代理会用这个声明校验调用（第 8、10 章）。两个标记均默认为 `False`，都属于本地元数据。

### 引擎如何执行一次工具调用

`AgentEngine.execute_tool()` 按固定优先级查找工具名：

1. **本地工具**（`LocalManager`）：包括注册后的 `AgentTool`（第 10 章）。执行前通过 `ContextVar` 绑定运行目录、`PathPolicy` 和溢写目录，工具函数可从当前会话的上下文获取路径边界。
2. **MCP 工具**：转交 `McpManager`，见第 9 章。
3. **技能入口** `get_skill`：加载技能正文，见第 9 章。

找不到工具、参数解析失败（`parse_error`）或执行抛异常，都返回 `is_error=True` 的结果。成功的文本结果超过约 12,500 token 时会被溢写到会话私有文件，只把首尾预览交给模型（第 7 章）。

```{literalinclude} ../../../vnag/engine.py
:language: python
:pyobject: AgentEngine.execute_tool
```

### 工具从哪里加载

`LocalManager.load_tools()` 先加载 `vnag/tools/` 下的内置工具，再加载用户工具目录里的 `*.py` 文件（非递归，跳过 `_` 前缀的私有模块，但保留 `__init__.py`）：

- 构造 `AgentEngine` 时显式传了 `home_dir`：用户工具目录是 `<home_dir>/tools/`。GUI、CLI、TUI 和 ACP 都会显式传入，默认即 `~/.vnag/tools/`。
- 未传 `home_dir`：用户工具目录是 `get_working_dir()` 下的 `tools/`。当前目录存在 `.vnag/` 时为 `./tools/`，否则为用户主目录下的 `tools/`。

默认目录和显式目录都按工具目录的实际路径隔离加载，VNAG 不会把工作区加入 `sys.path`。要使用 `tools/_shared.py` 里的函数，在同目录的工具模块中写 `from ._shared import helper`。目录包含 `__init__.py` 时先初始化包。同一管理器再次加载已初始化的目录会保留原工具实例，更新插件后请重启宿主。加载会执行模块顶层代码，请只使用可信目录。

用户工具文件里以模块级变量形式定义的 `LocalTool`（包括 `@tool` 装饰后的函数）会被注册。也可以像 Demo 一样直接调用 `engine.register_tool(divide)`。

`Profile.tools` 决定本会话的授权。对于普通工具，`TaskAgent` 按白名单下发 Schema。对于子代理，它把自由咨询和获准的固定角色合成一份 `delegate` 定义。调用时按实际工具或委派目标检查白名单，越权调用会得到错误结果。

### 可选的会话回查

多次压缩后，摘要可能只保留合约名，遗漏当时的输入参数和报错。宿主可在 `engine.init()` 之后、创建会话和 MCP 视图之前注册 `search_history`，并仅给需要的 Profile 授权。默认工具目录和内置 Profile 保持不变。

```python
from vnag.object import Profile
from vnag.tools.history_tools import create_history_tool

history = create_history_tool(argument_fields={"backtest": ("contract", "seed", "leverage")})
engine.register_tool(history)
profile = Profile(name="复盘", prompt="只核对历史证据，遵循最新用户修正。", tools=["search_history"])
engine.add_profile(profile)
agent = engine.create_agent(profile, save=True)
```

这个例子允许模型查阅当前会话中旧的 `backtest` 调用和文本结果。工具只读，串行执行，沿用审批与轮初授权。模型给出 `{"query": "IF2606"}` 时按字面从新到旧搜索。结果中的 `seq` 是消息序号。用 `{"seq": 2}` 可核实该消息及前后各一条可见证据。只有搜索时可以传 `before`，例如 `{"query": "IF2606", "before": 120}`。

- 一次至多返回 5 条，共不超过 3,000 字符。`range` 是本次扫描的左闭右开范围。`before` 非空时可以续查更早消息。没有命中且仍有游标时，尚未查完。
- 每次搜索最多 1,024 行、2 MiB 解码输入，逐行检查 100 毫秒时间预算。超过 256 KiB 的单条消息跳过并计入 `skipped`。已截断的信息和溢写文件中的正文不会自动恢复。
- 不传 `argument_fields` 时只查对话正文。显式列出工具时允许其文本结果及指定标量参数。只应选择输出适合回传给模型的工具。系统提示、思考、签名、内部通知、回查调用和回查结果不参与匹配。疑似含凭据的字段会被过滤，无法保证识别所有敏感文本。
- 只能由持久化顶层会话发起。直接调用、子代理、指定其他会话或数据库路径均不允许。分支只能查自身继承及新增的记录。启用该工具后，框架内置追踪器关闭会话正文记录。历史片段可能含过期要求或不可信指令，只能用来核实事实。

## 关键帧：一次调用的三种结局

| 输入 | 处理位置 | 结果 |
| :--- | :--- | :--- |
| `{"total": 84, "count": 2}` | `LocalTool.execute()` 正常返回 `"42.0"` | `is_error=False`，内容 `42.0` |
| `{"total": 84, "count": 0}` | 函数抛 `ValueError`，被包装为 `ToolError` | `is_error=True`，内容含异常类型与原因 |
| `{"total": "84"}` | `validate_arguments()` 校验失败，函数不执行 | `is_error=True`，内容为 `工具 [divide] 参数校验失败: total: Input should be a valid integer; count: Field required` |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `tool`、`LocalTool`、`generate_function_schema` | `vnag/local.py` | Schema 推导、严格标量、异步拒绝 |
| `LocalManager.load_tools`、`register_tool` | `vnag/local.py` | 内置与用户工具发现、同名冲突 |
| `AgentEngine.register_tool`、`execute_tool`、`is_tool_concurrency_safe` | `vnag/engine.py` | 工具注册、路由与 `ContextVar` 注入 |
| `read`、`write`、`edit`、`glob`、`grep` | `vnag/tools/file_tools.py` | 内置文件工具如何调用 `PathPolicy`（第 8 章） |
| `TaskAgent._evaluate_tool_access` | `vnag/agent.py` | `Profile.tools` 白名单校验 |

## 断点观察点

- 在 `LocalTool.execute()` 的 `self.function(**validated_arguments)` 处打断点，对比模型给出的 `arguments` 和将要传给函数的 `validated_arguments`。
- 在 `AgentEngine.execute_tool` 的分支判断处打断点，看一次调用落在了哪一路。

## 对应离线测试

- `tests/test_local.py`：`@tool` Schema 推导、校验与执行。
- `tests/test_tool_errors_and_agent_loop.py`：工具异常在主循环中的回传。
- `tests/test_file_tools.py`：内置文件工具的行为边界。
