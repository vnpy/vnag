# 第 6 章：会话持久化、分支与转向

## 学习目标

- 知道会话以什么格式、在什么时刻、用什么方式写到磁盘。
- 会用 `fork()` 从一段历史分出新会话，并切换网关、模型和推理强度。
- 理解轮中转向 `steer()` 与中止 `abort_stream()` 在主循环中的生效时机。

## 最小离线 Demo

```bash
python examples/agent/run_fork_and_effort.py
```

输出（会话 ID 是时间戳，每次不同）：

```text
1) 主分支第 1 轮：
   [fast_gw | model=fast-model | effort=low | msgs=2] 已收到：先快速梳理均值回归策略框架

2) 分支会话 20261226_104846_506853（parent_id=20261226_104846_484583）：
   [deep_gw | model=deep-reasoner | effort=high | msgs=4] 已收到：在此基础上深度推导波动率自适应止损公式

3) 轻量会话元数据索引（无需加载正文）：
  - id=20261226_104846_506853 parent=20261226_104846_484583 gw=deep_gw model=deep-reasoner
  - id=20261226_104846_484583 parent=- gw=default model=fast-model

4) PathPolicy 安全边界检查：
  工作区内文件允许读取: /tmp/vnag_fork_demo_.../workspace/strategy.py
  凭据文件名规则已拦截: 禁止访问凭据配置文件 connect_*.json
```

分支会话发出的请求带了 4 条消息：继承的系统、用户、助手 3 条，加上新的提问。核心代码如下：

```{literalinclude} ../../../examples/agent/run_fork_and_effort.py
:language: python
:pyobject: run_demo
:start-at: profile = Profile
:end-before: PathPolicy 安全边界检查
:dedent:
```

## 原理

### JSON 会话与原子落盘

`create_agent(profile, save=True)` 创建的会话会写到 `<home_dir>/session/<会话ID>.json`，内容就是 `Session.model_dump_json(indent=4)`。会话 ID 由 `AgentEngine._generate_session_id()` 按 `年月日_时分秒_微秒` 生成。

会话写盘成功只说明会话文件已保存。重启后，`engine.get_agent()` 还要按名称找到对应的 Profile 才能恢复会话。示例先用 `engine.add_profile(profile)` 持久化自定义 Profile，再创建会话。仅把临时 Profile 传给 `create_agent()` 不会自动保存这份配置。

写盘使用 `vnag/utility.py` 的 `write_text_atomic()`：先在同一目录写临时文件，`flush` 加 `fsync` 后再 `os.replace` 替换。进程在写盘中途崩溃，磁盘上要么是旧文件，要么是新文件，不会出现半截 JSON。

`TaskAgent` 在这些时刻调用 `save_session()`：

| 时刻 | 位置 | 意义 |
| :--- | :--- | :--- |
| 用户消息写入后 | `stream()` 开头 | 即使模型请求失败，用户输入也不会丢 |
| 每批工具结果回填后 | `# Observation:` 段 | 工具调用与结果成对落盘 |
| 转向消息注入后 | `_commit_next_steer()` | 转向消息不会丢 |
| 本轮结束 | `_finalize_stream()` | 最终状态 |
| 改名、切模型、切网关、切推理强度 | `rename`、`set_model`、`set_gateway`、`set_reasoning_effort` | 会话属性变化 |

`session/_index.json` 是可重建的元数据索引。`engine.list_session_metas()` 只读索引就能列出全部会话（ID、名称、Profile、网关、模型、父会话），不必加载正文；`engine.get_agent(session_id)` 才真正读入完整历史。索引丢失或版本不匹配时会自动全量重建。

:::{warning}
原子写盘只保证单个文件完整，不提供跨进程互斥。两个引擎实例（例如同时打开的 GUI 和 CLI）基于各自的旧快照保存同一个会话时，后写的一方会覆盖先写的一方。请避免多个进程同时写同一个运行目录里的同一会话。
:::

### `fork()`：从平衡前缀分支

`TaskAgent.fork(*, message_count=None, name=None, save=None, path_policy=None)` 或 `engine.fork_agent(session_id, ...)` 基于当前历史创建一个新会话：

- **平衡前缀**：`validate_fork_prefix()` 要求截取点不能把一次工具调用和它的结果切开，否则拒绝分叉。
- **继承**：Profile、网关、模型、推理强度、审批与交互回调、摘要与偏移都被复制；`parent_id` 记录来源。
- **隔离**：`history_epoch` 加一，旧的推理签名不会被回放到新分支（第 16 章）；路径策略剥离父会话的溢写目录，新分支使用自己的溢写目录。
- 分叉点早于摘要偏移时，清空旧摘要并重置剪枝水位。

分支创建后可以像 Demo 一样独立调用 `set_gateway()`、`set_model()`、`set_reasoning_effort()`，互不影响。

### `steer()`：轮中转向

宿主在一轮还没结束时调用 `agent.steer("补充要求")`，消息会进入内存队列，返回值表示是否入队成功。轮次空闲、已中止或输入为空时返回 `False`。

转向消息不会打断正在进行的模型请求或工具执行。它在两个安全点之一被取出：

1. 一批工具结果闭合落盘后（`# Observation:` 段末尾）；
2. 模型准备以 `STOP` 自然结束前（终态收尾段）。

取出的消息作为一条独立的 `Role.USER` 消息写入历史并落盘，同时产出一帧 `DeltaEvent.STEER` 事件，载荷包括 `content`、`attachments`、`remaining` 和 `prefix_len`。宿主据此刷新排队状态。每次取一条，本轮剩余的迭代次数决定最多能排多少条。因熔断等原因提前结束且队列仍有消息时，主循环丢弃剩余消息并发出 `steer_dropped` 告警。主动取消时会清空队列，不发该告警。也可以调用 `clear_steers()` 主动清空队列。

### `abort_stream()`：协作取消

`abort_stream()` 可以在任意线程调用。它置位本轮取消信号并清空转向队列，主循环在下一个检查点退出，`_finalize_stream()` 负责回滚或补齐（第 5 章）。

## 关键帧：分支前后的会话

| 时刻 | 主会话历史 | 分支会话历史 | 分支 `history_epoch` |
| :--- | :--- | :--- | :--- |
| 主会话第 1 轮后 | `[SYSTEM, USER, ASSISTANT]` | 不存在 | 不存在 |
| `fork_agent()` 后 | 不变 | 复制前缀 3 条 | 主会话的值加一 |
| 分支切到 `deep_gw` 与 `deep-reasoner` 后提问 | 不变 | `[SYSTEM, USER, ASSISTANT, USER]` 发往 `deep_gw` | `set_gateway()` 与 `set_model()` 各加一 |
| 分支第 1 轮结束 | 不变 | 5 条 | 不变 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `TaskAgent.save_session`、`fork`、`steer`、`clear_steers`、`abort_stream` | `vnag/agent.py` | 持久化、分支、转向、取消 |
| `TaskAgent._commit_next_steer`、`_drain_unconsumed_steers_warning` | `vnag/agent.py` | 转向注入与丢弃告警 |
| `AgentEngine.fork_agent`、`get_agent`、`list_session_metas`、`list_persisted_sessions`、`delete_agent` | `vnag/engine.py` | 会话生命周期 |
| `SessionIndexStore`、`SESSION_INDEX_FILENAME` | `vnag/storage.py` | 索引与正文的读写 |
| `write_text_atomic`、`write_json_atomic` | `vnag/utility.py` | 原子写盘 |
| `validate_fork_prefix` | `vnag/compaction.py` | 平衡前缀校验 |

## 断点观察点

- 在 `SessionIndexStore.save_agent_session` 打断点，看 `file_path` 和写入内容。
- 在 `TaskAgent.fork` 里观察 `prefix_len`、`new_session.history_epoch` 与 `effective_path_policy.spill_dir`。
- 在另一个线程调用 `steer()` 后，在 `_commit_next_steer` 打断点，看 `prefix_len` 与 `remaining`。

## 对应离线测试

- `tests/test_atomic_abort_and_fork.py`：原子落盘、中止回滚、`fork()` 前缀校验。
- `tests/test_session_store_and_interaction.py`：会话索引与懒加载。
- `tests/test_batch_e_steer_and_frontends.py`：轮中转向与前端事件。
