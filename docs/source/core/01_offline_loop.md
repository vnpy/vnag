# 第 1 章：5 分钟离线闭环与阅读地图

## 学习目标

- 不配置任何 API Key，跑通一次“提问 → 模型要求调用工具 → 执行工具 → 回填结果 → 模型作答”的完整 Agent 对话。
- 看懂这次对话在 `TaskAgent.stream()` 里被拆成的 5 个阶段，以及每个阶段历史消息长什么样。
- 拿到一张 6 个核心文件的阅读地图，知道后面每一章在读哪一段源码。

## 什么是 Agent

大模型本身只会“根据输入文字生成输出文字”。Agent 框架在模型外面加了一个循环：模型可以在回复里声明“我要调用某个工具、参数是什么”，框架真的去执行这个函数，把结果作为新消息交还给模型，模型再决定是继续调用工具还是给出最终回答。这个“推理（Reasoning）→ 行动（Acting）→ 观察结果”的循环叫 **ReAct**，VNAG 的核心就是把它写成一个可以逐行单步调试的同步生成器。

## 最小离线 Demo

在仓库根目录运行：

```bash
python examples/agent/run_minimal_offline.py
```

除 `loguru` 打印的 `INFO` 日志外，你会看到：

```text
[工具开始] add_numbers
[工具结束] add_numbers (success=True)
工具 add_numbers 返回 42，所以答案是 42。
```

脚本由三部分组成。第一部分是一个普通的 Python 函数，`@tool` 把它变成模型可调用的工具：

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: add_numbers
```

第二部分是一个离线演示网关。它不连网，只根据最后一条消息里有没有工具结果，决定是“要求调用工具”还是“给出答案”，相当于一个写死剧本的模型：

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: _DemoGateway
```

第三部分把它们装配起来。注意 `PathPolicy` 和 `home_dir` 都指向临时目录，所以示例不会碰你的真实配置：

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: main
```

整条链路只有四个对象：`AgentEngine` 是总装配台（持有网关、工具和会话存储），`Profile` 描述 Agent 的提示词和允许使用的工具，`engine.create_agent(profile)` 产出一个 `TaskAgent`，`agent.stream(prompt)` 驱动一轮对话并逐帧产出 `Delta`。

## 原理与关键帧：一次对话的 5 个阶段

下表是 `agent.stream("请帮我计算 19 + 23")` 的逐帧轨迹，实测于本仓库当前源码。“历史”指 `agent.messages`（即 `Session.messages`），`current_step` 是正在接收的模型回复缓冲区。

| 阶段 | 发生了什么 | 本阶段 `yield` 的帧 | `yield` 时的历史 |
| :--- | :--- | :--- | :--- |
| 1. 建链 | `create_agent()` 写入系统消息；进入 `stream()` 后追加用户消息并立即 `save_session()`，`checkpoint = 2` | 无 | `[SYSTEM, USER]` |
| 2. 第 1 步 Thought | 组装 `Request`，经 `AgentEngine.stream()` 调到 `_DemoGateway.stream()`；模型返回 `add_numbers(19, 23)` 的工具调用 | `Delta(id="demo-1", tool_calls=[...], finish_reason=TOOL_CALLS)` | 仍是 `[SYSTEM, USER]`，回复只在 `current_step` 里；流结束后才追加 `ASSISTANT(tool_calls)` |
| 3. Action | `add_numbers` 标了 `concurrency_safe=True`，归入只读批次；本批只有 1 个调用，直接串行执行得到 `"42"` | `TOOL_START` 与 `TOOL_END` 两个事件帧 | `[SYSTEM, USER, ASSISTANT(tool_calls)]` |
| 4. Observation | 按原调用顺序收集结果，追加一条 `Role.USER` 的 `tool_results` 消息，推进 `checkpoint = 4` 并落盘，进入第 2 步 | 无 | `[SYSTEM, USER, ASSISTANT(tool_calls), USER(tool_results)]` |
| 5. 第 2 步 Thought 与收尾 | 网关看到工具结果，流式返回答案与 `STOP`；追加 `ASSISTANT(content)` 后循环结束，`finally` 里的 `_finalize_stream()` 做最终保存 | 正文帧与 `finish_reason=STOP` 帧 | `yield` 时正文仍在 `current_step`；退出后历史为 5 条 |

示例里 `create_agent()` 没有传 `save=True`，所以 `save_session()` 直接返回，不写磁盘。第 6 章会打开持久化。

两条规律值得现在就记住：

1. **模型的增量回复在 `yield` 时还没写进历史。** 只有一步完整结束后，`TaskAgent` 才把它作为一条 `ASSISTANT` 消息提交。中途取消时，`_finalize_stream()` 会把历史回滚到 `checkpoint`。
2. **工具结果挂在 `Role.USER` 消息上。** VNAG 没有单独的 `Role.TOOL`，第 2 章会解释原因。

## 源码阅读卡片：6 个核心文件

按“数据 → 接口 → 装配 → 循环 → 工具 → 真实网关”的顺序读，每个文件都在后面有专门的一章。

| 顺序 | 文件 | 先看的符号 | 详见 |
| :--- | :--- | :--- | :--- |
| 1 | `vnag/constant.py`、`vnag/object.py` | `Role`、`FinishReason`、`DeltaEvent`、`Message`、`Request`、`Delta`、`ToolCall`、`ToolResult` | 第 2 章 |
| 2 | `vnag/gateway.py` | `BaseGateway` 的 4 个抽象方法、`build_tool_call` | 第 3 章 |
| 3 | `vnag/local.py` | `tool`、`LocalTool`、`LocalManager` | 第 4 章 |
| 4 | `vnag/engine.py` | `AgentEngine.init`、`create_agent`、`execute_tool`、`stream` | 第 5 章 |
| 5 | `vnag/agent.py` | `TaskAgent.stream`（全书最重要的函数） | 第 5 章 |
| 6 | `vnag/gateways/completion_gateway.py` | `CompletionGateway.init`、`stream` | 第 3、16 章 |

`vnag/__init__.py` 的模块 docstring 也给出了 `object → gateway → engine → agent` 的建议顺序。

## 断点观察点

- 在 `_DemoGateway.stream` 的第一行打断点，看 `request.messages` 的条数和最后一条是否带 `tool_results`，这就是模型每一步“看到的全部世界”。
- 在 `TaskAgent.stream` 里 `# Action:` 注释的下一行打断点，看 `step.tool_calls`。
- 在 `AgentEngine.execute_tool` 打断点，看 `tool_call.arguments` 如何变成 `add_numbers(a=19, b=23)`。

## 对应离线测试

- `tests/test_minimal_offline_example.py`：运行本章脚本并检查输出。
- `tests/test_offline_examples.py`：全书 9 个离线入口的冒烟测试。
