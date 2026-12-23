# 使用本地工具

本地工具让 Agent 能够调用 Python 函数来执行具体任务。本教程将介绍如何使用内置工具和创建自定义工具。

## 内置本地工具

VNAG 内置 **14 个简洁扁平的核心本地工具**（不再使用模块前缀）：

### 文件与搜索工具

| 工具名称 | 说明 |
|----------|------|
| `read` | 按行范围分页读取文件并返回带行号的内容 |
| `write` | 写入或新建工作区内的文件 |
| `edit` | 按唯一文本片段精确替换文件内容（0 命中显式报错） |
| `apply_patch` | 应用统一补丁修改一个或多个文件（全量预检、原子落盘） |
| `glob` | 按通配符模式匹配文件（优先使用 `rg`） |
| `grep` | 按正则搜索文件内容（优先使用 `rg`） |
| `read_image` | 读取本地图片为多模态附件 |

:::{note}
文件系统与本地搜索工具默认通过 `PathPolicy` 锚定当前工作目录，无需再配置旧版 `.vnag/tool_filesystem.json`；`~/.vnag`、工作区根下 `.vnag`、引擎 `home_dir` 与任意位置的 `connect_*.json` 凭据路径均会被硬拒绝。
:::

### 终端、联网、协同与交互工具

| 工具名称 | 说明 |
|----------|------|
| `run_shell` | 在工作目录内执行本地终端命令并返回输出 |
| `web_search` | 统一联网搜索入口（按 `.vnag/tool_search.json` 自动选择与回退 provider） |
| `web_fetch` | 抓取指定 URL 的网页正文并转换为适合模型阅读的文本 |
| `write_todos` | 声明式输出并更新当前轮次的任务待办清单 |
| `ask_user` | 向用户发起开放式/选项式提问并等待纯文本回答（依赖前端处理器） |
| `subagent` | 派生同/异构模型子代理（默认 `read_only=True` 只读并发） |
| `list_subagent_models` | 列出当前引擎所有已注册网关的可用模型 |

::::{warning}
`run_shell` 会直接执行本地命令，请仅在可信环境中使用；`ask_user` 依赖 GUI 或交互式 CLI 提供输入能力，不建议在无人值守脚本中启用。
::::

## 使用内置工具

### 示例：代码检索助手

```python
from vnag.utility import load_json
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.engine import AgentEngine
from vnag.object import Profile


def main():
    # 初始化
    setting = load_json("connect_openai.json")
    gateway = CompletionGateway()
    gateway.init(setting)

    engine = AgentEngine(gateway)
    engine.init()

    # 查看可用工具
    print("可用工具：")
    for tool in engine.get_tool_schemas():
        print(f"  - {tool.name}: {tool.description}")
    print()

    # 创建使用文件检索工具的 Agent
    profile = Profile(
        name="代码检索助手",
        prompt="你是一个代码检索助手，请使用 glob 和 read 查看当前目录文件。",
        tools=["glob", "read"],
    )

    agent = engine.create_agent(profile)
    agent.set_model("gpt-4o-mini")

    # 测试工具调用
    print("问：列出当前目录的 Python 文件。\n")
    for delta in agent.stream("列出当前目录的 Python 文件。"):
        if delta.content:
            print(delta.content, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    main()
```

## 创建自定义工具

### 方法一：使用 LocalTool 类

```python
from vnag.local import LocalTool


def calculate_bmi(weight: float, height: float) -> str:
    """计算身体质量指数 (BMI)
    
    Args:
        weight: 体重（千克）
        height: 身高（米）
    
    Returns:
        BMI 值和健康评估
    """
    bmi = weight / (height ** 2)
    
    if bmi < 18.5:
        category = "偏瘦"
    elif bmi < 24:
        category = "正常"
    elif bmi < 28:
        category = "偏胖"
    else:
        category = "肥胖"
    
    return f"BMI: {bmi:.1f}，体重状态：{category}"


# 创建工具
bmi_tool = LocalTool(calculate_bmi)

# 注册到引擎
engine.register_tool(bmi_tool)
```

### 方法二：自定义工具模块

在 `tools/` 目录下创建 Python 文件，工具会自动加载（用户自定义工具模块）。

**文件：`tools/health_tools.py`**

```python
from vnag.local import LocalTool


def calculate_bmi(weight: float, height: float) -> str:
    """计算身体质量指数 (BMI)"""
    bmi = weight / (height ** 2)
    if bmi < 18.5:
        return f"BMI: {bmi:.1f}，偏瘦"
    elif bmi < 24:
        return f"BMI: {bmi:.1f}，正常"
    elif bmi < 28:
        return f"BMI: {bmi:.1f}，偏胖"
    else:
        return f"BMI: {bmi:.1f}，肥胖"


def calculate_calories(weight: float, age: int, gender: str) -> str:
    """计算基础代谢率 (BMR)"""
    if gender.lower() in ["男", "male", "m"]:
        bmr = 88.362 + (13.397 * weight) + (4.799 * 170) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight) + (3.098 * 160) - (4.330 * age)
    return f"基础代谢率: {bmr:.0f} 千卡/天"


# 导出工具实例（必须是 LocalTool 实例才会被自动加载）
bmi_tool = LocalTool(calculate_bmi)
calories_tool = LocalTool(calculate_calories)
```

### 工具函数要求

1. **类型注解**：参数和返回值应有类型注解
2. **文档字符串**：描述工具功能，AI 会根据描述决定何时使用
3. **返回字符串**：返回值应为字符串类型

对于可选参数，`LocalTool` 会自动从类型注解生成 schema。例如 `int | None`、`Optional[int]` 会被识别为 `integer` 且带 `nullable` 标记。

```python
def example_tool(
    param1: str,        # 必需参数
    param2: int = 10    # 可选参数
) -> str:
    """工具功能描述（AI 会看到这个描述）
    
    Args:
        param1: 参数1的说明
        param2: 参数2的说明（默认值：10）
    
    Returns:
        返回结果的说明
    """
    return f"结果: {param1}, {param2}"
```

## 工具调用流程

当用户提问时，Agent 会：

1. 分析用户意图
2. 决定是否需要调用工具
3. 选择合适的工具并构造参数
4. 执行工具并获取结果
5. 基于结果生成回复

```
用户: "列出当前目录的 Python 文件"
     ↓
Agent: 需要检索文件 → 调用 glob(pattern="*.py")
     ↓
工具返回: "main.py\nutils.py"
     ↓
Agent: "当前目录下有 main.py 和 utils.py。"
```

## 文件系统工具权限（`PathPolicy`）

文件系统工具默认自动以当前工作目录为读写边界，并硬拒绝 `~/.vnag`、工作区根下 `.vnag`、引擎 `home_dir`、`connect_*.json` 凭据文件与越界符号链接。如需在代码中扩展只读白名单，请在创建 `AgentEngine` 时显式传入 `path_policy=PathPolicy(cwd=..., read_allowlist=[...])`。

## 下一步

- [使用 MCP 工具](mcp_tool.md) - 连接更强大的远程工具
- [核心组件 - 工具系统](../components/tool.md) - 深入了解工具系统

