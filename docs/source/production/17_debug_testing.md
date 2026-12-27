# 第 17 章：调试、重试、离线测试与宿主嵌入

## 学习目标

- 会用 `LogTracer` 与按会话分文件的日志定位“模型到底收到了什么、返回了什么”。
- 理解首帧前瞬态故障重试的判定规则与退避算法。
- 会用假网关和临时目录给自己的 Agent 写零网络、零费用的离线测试。
- 知道把 VNAG 嵌入现有业务程序时需要注意的线程、生命周期与目录问题。

## 最小离线 Demo

本章没有单独的 Demo 脚本，前面 9 个离线示例本身就是离线测试的范本。`tests/test_minimal_offline_example.py` 演示了如何隔离用户目录后运行第 1 章的示例并断言输出：

```{literalinclude} ../../../tests/test_minimal_offline_example.py
:language: python
:pyobject: test_minimal_offline_example_runs_without_key_or_home_pollution
```

## 原理

### 日志与追踪

每个 `TaskAgent` 持有一个 `LogTracer`，在模型请求、模型响应、工具开始、工具结束时记录日志：

```{literalinclude} ../../../vnag/tracer.py
:language: python
:pyobject: LogTracer
```

- 日志写到 `<home_dir>/log/<会话ID>.log`。官方宿主记录模型和工具调用的开始、结束等信息，省略请求、回复、工具参数与结果正文。每个会话约 10 MB 轮换，保留最近 3 份归档。直接使用普通 SDK 默认保留详细的 `DEBUG` 追踪。
- 控制台默认输出 `INFO` 级别。无头进程、测试或自己的宿主不需要控制台日志时，调用 `setup_logging(enable_console=False)`。
- 宿主可以继承 `LogTracer`，覆写 5 个 `on_*` 钩子拿到完整的 `Request`、`Message`、`ToolCall`、`ToolResult`，再赋值给 `agent.tracer`。TUI、GUI、ACP 都是这么做的（第 11 章）。
- 日志里的诊断文本都经过 `sanitize_diagnostic()` 脱敏，但完整请求 JSON 仍可能包含你的业务数据，请妥善保管日志目录。

### 首帧前瞬态重试

```{literalinclude} ../../../vnag/retry.py
:language: python
:pyobject: is_transient_error
```

判定按异常链逐层检查：

- **不重试**：上下文溢出（交给第 7 章的溢出自愈）、TLS 与证书错误、余额或配额耗尽、计费问题、408 与 429 以外的 4xx。
- **重试**：429、5xx、超时、连接错误，以及各厂商 SDK 的限流、过载、服务不可用类异常。

```{literalinclude} ../../../vnag/retry.py
:language: python
:pyobject: compute_retry_delay
```

退避延迟优先采用服务端 `Retry-After` 头，否则按 1 秒起的指数退避乘以 0.75 到 1.25 的随机抖动，单次最多等 60 秒。每一步最多重试 2 次（`MAX_TRANSIENT_RETRIES`），每次重试前发出 `llm_retry` 告警，载荷带 `attempt`、`max_retries`、`delay`。等待期间可以被 `abort_stream()` 打断。

**重试以网关首帧到达为界。** 如果网关在首帧前超时，宿主可能先收到 `llm_retry` 告警。若 `on_llm_delta()` 处理首帧时抛出同样的超时异常，即使宿主还没收到这帧，异常也会直接向外抛出（第 5 章）。

### 排查会话写入失败

先用 `engine.export_session(session_id)` 查看最近一次成功提交的历史，再与当前实例对照。窗口引擎只保留活动消息，比较摘要边界时用 `history_offset`。

- 首存失败时，本轮没有发出模型请求。转向则可能已经保存，但宿主还没收到 `STEER`。重新提交前先核对历史，避免重复输入。
- 摘要模型失败时，主动压缩会发出告警。摘要写入被拒时，存储异常直接向外传播（第 7 章）。
- 工具结果写入与收尾补存都失败时，调用方收到第二次异常，第一次异常可沿 `__context__` 查看。用 `engine.pending_calls(session_id)` 查看未决项，核实外部操作是否已经生效后再处理（第 6 章）。

### 写离线测试

VNAG 仓库的 `tests/` 默认离线运行。可以沿用下面的做法。

1. **假网关**：继承 `BaseGateway`，`stream()` 根据 `request.messages[-1]` 决定返回什么，像各离线示例里的 `_DemoGateway`、`NoteGateway`、`WriteGateway` 那样写成一个小剧本。想测流式边界，就把正文拆成多帧；想测工具循环，就第一步返回 `tool_calls`，第二步检查 `tool_results`。
2. **隔离目录**：构造引擎时显式传 `home_dir=tmp_path / "home"` 和 `path_policy=PathPolicy(cwd=tmp_path, home_dir=...)`；同时用 `monkeypatch` 把 `HOME`（Windows 上还有 `USERPROFILE`）指向临时目录，确保没有任何代码路径碰到真实的 `~/.vnag/`。上游 `tests/conftest.py` 在 `pytest_configure` 中统一做了这件事。
3. **关闭控制台日志**：`setup_logging(enable_console=False)`。
4. **释放资源**：`with closing(AgentEngine(...)) as engine:` 或 `try/finally: engine.close()`。
5. **分开验证事件和执行次数**。用 `TOOL_END` 的 `success` 断言结果状态，用 `payload["code"]` 断言告警类型。截断、超限跳过或审批拒绝也会产生失败事件。要确认工具实际执行了几次，在测试工具里记录调用次数。

需要验证真实厂商行为的用例，用环境变量门控并默认跳过，例如 `tests/test_bedrock_live.py`。

### 嵌入业务应用

- **线程**：`stream()` 会阻塞，不要在界面线程或异步事件循环里直接迭代。放到工作线程，用你所在框架的线程安全方式把帧送回（第 11 章）。同一个 `TaskAgent` 同一时间只能跑一轮，重入会抛 `RuntimeError`。
- **异步程序**：用 `asyncio.to_thread()` 或线程池包一层即可，VNAG 不提供 `async` 接口，也不需要。
- **生命周期**：一个进程通常只需要一个 `AgentEngine`；退出前必须 `engine.close()`，否则 MCP 后台线程与日志文件句柄不会释放。
- **目录**：嵌入时最好显式传 `home_dir`，不要依赖“当前目录 `.vnag/` 优先”的默认规则，否则进程工作目录一变，读到的就是另一套配置。
- **权限**：为 `create_agent()` 传入 `path_policy` 和 `approve`，按第 8 章的矩阵决定哪些工具自动放行。

## 关键帧：一次瞬态失败与重试

| 时刻 | 事件 | 宿主看到 |
| :--- | :--- | :--- |
| 第 1 次请求 | 网关在首帧前抛出 `APIConnectionError` | 无 |
| 判定 | `is_transient_error()` 为真，`transient_retries = 1` | `WARNING`，`code=llm_retry`，`attempt=1` |
| 等待 | `turn_cancel.wait(delay)`，可被取消打断 | 无 |
| 第 2 次请求 | 成功，开始产出正文 | 正文帧 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `LogTracer`、`setup_logging`、`remove_file_sink` | `vnag/tracer.py` | 追踪钩子与日志落点 |
| `is_transient_error`、`is_context_overflow_error`、`parse_retry_after`、`compute_retry_delay`、`MAX_TRANSIENT_RETRIES` | `vnag/retry.py` | 故障分类与退避 |
| `TaskAgent._stream_step`、`_wait_retry_delay` | `vnag/agent.py` | 判断当前请求能否重试，等待时响应中止 |
| `sanitize_diagnostic` | `vnag/gateway.py` | 诊断脱敏 |
| `pytest_configure`、`pytest_unconfigure` | `tests/conftest.py` | 测试目录隔离 |

## 断点观察点

- 从 `TaskAgent.stream` 的 `# Thought:` 进入 `_stream_step()`，在 `except Exception as exc:` 分支先看 `received_gateway_delta`。若为真，请求已收到网关响应，直接抛出异常。若为假，再检查取消状态、溢出判断和 `is_transient_error(exc)`。
- 自定义 `LogTracer.on_llm_start`：观察完整 `Request`。

## 对应离线测试

- `tests/test_agent_batch_b_retry.py`：瞬态重试、`Retry-After`、取消打断。
- `tests/test_import_side_effects.py`：导入 `vnag` 不创建目录、不碰用户主目录。
- `tests/test_session_turns.py` 和 `tests/test_compaction.py` 用临时 SQLite 触发器验证写入失败后的历史和恢复行为。
- `tests/test_minimal_offline_example.py`：离线示例测试的写法。
