# 第 2 章：核心数据契约（Agent 的语言）

## 学习目标

- 认识网关、引擎、智能体和宿主之间传递的 8 个核心对象：`Message`、`Request`、`Response`、`Delta`、`ToolCall`、`ToolResult`、`Usage`、`ModelInfo`。
- 分清 3 组容易混淆的概念：`FinishReason` 与 `DeltaEvent`、`thinking` 与 `reasoning`、持久化字段与进程内字段。
- 理解为什么 VNAG 把工具结果挂在 `Role.USER` 消息上。

所有对象都是 Pydantic v2 `BaseModel`，定义集中在两个文件：枚举在 `vnag/constant.py`，数据模型在 `vnag/object.py`。下面的代码块直接截取自源码。

## 最小离线 Demo

本章复用第 1 章的 `examples/agent/run_minimal_offline.py`。重读它的网关 `stream()`，这次只关注用到了哪些数据对象：

```{literalinclude} ../../../examples/agent/run_minimal_offline.py
:language: python
:pyobject: _DemoGateway.stream
```

- 网关收到的是一个 `Request`，读取 `request.messages[-1]`，即一条 `Message`。
- 网关产出的是若干 `Delta`：第一步只有一帧，带 `tool_calls` 和 `finish_reason=TOOL_CALLS`；第二步先发正文帧，再发一帧只带 `finish_reason=STOP` 与 `usage` 的收尾帧。
- 工具执行结果以 `ToolResult` 的形式出现在 `last_message.tool_results` 里。

## 原理：五类对象各管一段

### 枚举：角色、结束原因与事件

```{literalinclude} ../../../vnag/constant.py
:language: python
:pyobject: Role
```

```{literalinclude} ../../../vnag/constant.py
:language: python
:pyobject: FinishReason
```

```{literalinclude} ../../../vnag/constant.py
:language: python
:pyobject: DeltaEvent
```

`FinishReason` 是**模型**告诉框架“这一步为什么停了”；`DeltaEvent` 是**框架**插在流里的控制信号（工具起止、告警、错误、转向），普通的正文和思考增量 `event` 为 `None`。6 类事件的生产者、载荷和消费者见第 11 章，完整表格见第 18 章。

### 消息：`Message`

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: Message
```

一条消息可以同时带正文、思考、工具调用、工具结果和附件。三组字段要分开理解：

| 字段 | 用途 | 会不会发回模型 |
| :--- | :--- | :--- |
| `content` | 用户输入或模型正文 | 会 |
| `thinking` | 展示给人看的纯文本思考过程 | 由网关决定，跨网关、跨模型时被剥离 |
| `reasoning` | 厂商原生的推理块或签名（如 Anthropic 的 `signature`） | `history_epoch` 必须一致，网关和模型须匹配。旧消息缺少某项来源时跳过该项比较，见第 16 章 |
| `tool_calls` | 助手消息里模型请求的工具调用 | 会 |
| `tool_results` | 用户消息里回填的工具执行结果 | 会，由网关转换成各家协议格式 |

**为什么工具结果挂在 `Role.USER` 上？** 各厂商协议不一样：OpenAI Chat Completions 用独立的 `role="tool"` 消息，Anthropic Messages API 则要求 `tool_result` 内容块放在 `user` 消息里。VNAG 选择一种中立的内部表示，即“一条 `USER` 消息携带一批 `tool_results`”，由各网关在出站时转换。例如 `CompletionGateway` 会把它拆成多条 `role="tool"` 消息，`AnthropicGateway` 则直接放进 `user` 消息的内容块。这样 `TaskAgent` 的主循环只需要处理三种角色。

### 请求与响应：`Request`、`Response`、`Delta`

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: Request
```

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: Delta
```

`Response` 是同步 `invoke()` 的整块结果，`Delta` 是流式 `stream()` 的一帧。流式时，`TaskAgent` 用 `_apply_delta()` 把一步内的所有帧归并成一个 `StepResult`，结束后再转成一条 `Message`。

### 工具：`ToolCall`、`ToolResult`、`ToolSchema`

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: ToolCall
```

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: ToolResult
```

`ToolCall.parse_error` 是本章最值得记住的字段：模型生成的参数 JSON 坏掉时，网关不会悄悄把参数变成空字典，而是把原因写进 `parse_error`，引擎跳过执行并以 `is_error=True` 告诉模型“你的参数格式错了”，让模型自己修正。第 3 章的 Demo 会演示这一点。

`raw_arguments` 标了 `exclude=True`，只在进程内保留原始坏参数供诊断，不会写进会话文件。

### 配置与会话：`Profile`、`Session`

`Profile` 描述一个 Agent“是谁、能用什么工具”，`Session` 是一次对话的完整历史。Profile 以 JSON 文件保存，持久化会话写入同一运行目录下的 `sessions.db`。两者都支持 JSON 序列化。字段说明见源码注释。

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: Profile
```

```{literalinclude} ../../../vnag/object.py
:language: python
:pyobject: Session
```

`Session.summary` 与 `Session.offset` 是第 7 章滚动摘要的落点；`history_epoch` 是第 16 章推理签名隔离的计数器；`parent_id` 记录第 6 章 `fork()` 的来源。

## 关键帧：一次工具调用在对象间的形态变化

| 位置 | 对象 | 关键字段 |
| :--- | :--- | :--- |
| 网关产出 | `Delta` | `tool_calls=[ToolCall(id="call-1", name="add_numbers", arguments={"a": 19, "b": 23})]`，`finish_reason=TOOL_CALLS` |
| 步结束后写入历史 | `Message(role=ASSISTANT)` | `tool_calls` 同上，`source_gateway`、`source_model` 记录来源 |
| 引擎执行工具 | `ToolResult` | `id="call-1"`（与调用配对），`content="42"`，`is_error=False` |
| 宿主收到 | `Delta(event=TOOL_END)` | `payload={"id": "call-1", "name": "add_numbers", "success": True}` |
| 随后写入历史 | `Message(role=USER)` | `tool_results=[ToolResult(...)]`，`content` 为空 |

`ToolCall.id` 与 `ToolResult.id` 必须一一配对，这是所有厂商协议共同的硬约束；`TaskAgent` 在中止、截断、拒绝等所有路径上都会补齐配对，第 5 章细讲。

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `Role`、`FinishReason`、`DeltaEvent`、`WarningCode`、`FATAL_WARNING_CODES` | `vnag/constant.py` | 每个成员行尾注释写明了谁产出、谁消费 |
| `Message`、`Usage`、`Request`、`Response`、`Delta` | `vnag/object.py` | 默认值与 `Field` 约束 |
| `ToolSchema`、`ToolCall`、`ToolResult`、`ToolOutput`、`ToolError` | `vnag/object.py` | 工具契约的数据部分 |
| `Profile`、`SessionMeta`、`Session`、`Attachment`、`ModelInfo` | `vnag/object.py` | 持久化字段 |
| `StepResult`、`_step_to_message` | `vnag/agent.py` | 流式帧如何归并为一条消息 |

## 断点观察点

- 在 `TaskAgent._apply_delta` 打断点，观察 `step.content` 如何随每帧增长。
- 在第 1 章 Demo 结束前执行 `agent.session.model_dump_json(indent=2)`，看完整会话序列化后的样子。

## 对应离线测试

- `tests/test_message_attachments.py`：附件字段与各网关的多模态转换。
- `tests/test_model_info.py`：`ModelInfo` 能力元数据。
- `tests/test_tool_errors_and_agent_loop.py`：`parse_error` 与工具错误回传。
