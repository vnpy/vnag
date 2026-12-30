# 第 1 章：5 分钟离线闭环与阅读地图

## 学习目标

- 不配置任何 API Key，跑通一次“提问 → 模型要求调用工具 → 执行工具 → 回填结果 → 模型作答”的完整 Agent 对话。
- 看懂这次对话在 `TaskAgent.stream()` 里被拆成的 5 个阶段，以及每个阶段历史消息长什么样。
- 拿到一张 6 组源码的阅读地图，知道后面每一章在读哪一段源码。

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

第二部分是演示网关。脚本开头的两个加数同时用于提问和工具参数。网关按预设步骤发出调用，无需联网，也不会解析算式。

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:start-at: FIRST_NUMBER: int
:end-at: SECOND_NUMBER: int
```

第一次请求时，网关只给出工具名和参数。第二次请求时，它从最后一条消息的 `tool_results` 读取结果。如果工具被拒绝或执行失败，它只返回错误原文。

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: _DemoGateway
```

第三部分把它们装配起来。注意 `PathPolicy` 和 `home_dir` 都指向临时目录，所以示例不会碰你的真实配置：

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: main
```

**动手试一次。** 把 `FIRST_NUMBER` 从 19 改为 20，再运行脚本。工具开始和结束两行保持不变，最后一行应变成“工具 add_numbers 返回 43，所以答案是 43。”在 `add_numbers()` 和 `_DemoGateway.stream()` 的 `result = last_message.tool_results[0]` 两处设断点，观察字符串 `"43"` 如何从函数返回值进入下一次请求。

`engine.register_tool(add_numbers)` 让引擎能找到函数。权限分三层：`Profile.tools` 决定会话工具白名单，`create_agent(..., approve=...)` 提供可选同步审批回调，四档权限策略 `evaluate_tool_permission()` 则由 CLI/TUI/ACP 等宿主按需装配。`engine.create_agent(profile)` 创建持有会话历史的 `TaskAgent`，迭代 `agent.stream(prompt)` 才开始处理提问——三个同名 `stream()` 各司其职：`TaskAgent.stream()` 驱动整轮 ReAct 循环并在 `_prepare_step()` 构造 `Request`，再经 `AgentEngine.stream()` 转发给具体网关的 `BaseGateway.stream()`。

## 原理与关键帧：一次对话的 5 个阶段

以下使用默认的 19 和 23。一次提问会发出两次请求，宿主总共收到五帧。表里的“历史”指 `agent.messages`，即这次会话的消息列表。`current_step` 暂存还没写入历史的模型回复。

| 阶段 | 发生了什么 | 本阶段 `yield` 的帧 | `yield` 时的历史 |
| :--- | :--- | :--- | :--- |
| 1. 建链 | 创建会话时准备系统消息，进入 `stream()` 后追加提问，`checkpoint = 2` | 无 | `[SYSTEM, USER]` |
| 2. 第 1 步 Thought | 组装 `Request`，经 `AgentEngine.stream()` 调到 `_DemoGateway.stream()`；模型返回 `add_numbers(19, 23)` 的工具调用 | `Delta(id="demo-1", tool_calls=[...], finish_reason=TOOL_CALLS)` | 仍是 `[SYSTEM, USER]`，回复只在 `current_step` 里；流结束后才追加 `ASSISTANT(tool_calls)` |
| 3. Action | `concurrency_safe=True` 允许并发。本组只有一个调用，直接执行 `add_numbers(19, 23)` 得到 `"42"` | `TOOL_START` 与 `TOOL_END` 两个事件帧 | `[SYSTEM, USER, ASSISTANT(tool_calls)]` |
| 4. Observation | 按原调用顺序收集结果，追加一条 `Role.USER` 的 `tool_results` 消息，更新 `checkpoint = 4`，进入第 2 步 | 无 | `[SYSTEM, USER, ASSISTANT(tool_calls), USER(tool_results)]` |
| 5. 第 2 步 Thought 与收尾 | 网关看到工具结果，流式返回答案与 `STOP`；消费完这一步后追加 `ASSISTANT(content)`，由 `_finalize_stream()` 收尾 | 正文帧与 `finish_reason=STOP` 帧 | `yield` 时正文仍在 `current_step`；退出后历史为 5 条 |

示例里 `create_agent()` 没有传 `save=True`，所以 `save_session()` 直接返回，不会创建 `sessions.db` 会话库；但首次访问 `agent.tracer` 记录推理日志时，仍会在 `home_dir/log/` 下写出日志文件（本例把 `home_dir` 指向临时目录，不会触碰真实 `~/.vnag/`）。第 6 章会打开会话持久化。

两条规律值得现在就记住：

1. **模型的增量回复在 `yield` 时还没写进历史。** 只有一步完整结束后，`TaskAgent` 才把它作为一条 `ASSISTANT` 消息提交。中途关闭生成器时，收尾代码可以保留已收到的部分正文和思考。
2. **工具结果挂在 `Role.USER` 消息上。** 这条消息要和前一条助手消息里的工具调用配对。在 `TOOL_START` 处关闭流，框架会补上“未执行”的错误结果。在本例的 `TOOL_END` 处关闭流，历史保留真实的 `"42"`。两种情况都不会再发起第二次请求。

## 源码阅读地图

先认清消息和调用接口，再看工具注册、引擎装配和主循环。最后换到真实网关，对照厂商响应如何变成同样的 `Delta`。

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
- 在 `AgentEngine.execute_tool` 查看 `tool_call.arguments`，跟进 `_execute_local_tool()`，在 `LocalTool.execute()` 的 `self.function(**validated_arguments)` 处单步进入加法函数。

## 对应离线测试

- `tests/test_minimal_offline_example.py` 覆盖两组加数、第二次请求的工具结果、审批拒绝和运行目录隔离。
- `tests/test_offline_examples.py`：其他离线入口的冒烟测试。
