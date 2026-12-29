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

### SQLite 会话与事务

`create_agent(profile, save=True)` 为会话开启保存。新会话在 `create_agent()` 返回前就会提交系统消息，首次写入时创建 `<home_dir>/sessions.db`。默认的 `save=False` 会话只保留在内存中。`AgentEngine._generate_session_id()` 以 `年月日_时分秒_微秒` 生成会话 ID。普通会话遇到重名时追加数字后缀，`register=False` 的临时会话总会追加 `_sub` 和序号。

会话与 Profile 分开保存。重启后，`engine.get_agent()` 还要按名称找到对应的 Profile 才能恢复会话。示例先用 `engine.add_profile(profile)` 持久化自定义 Profile，再创建会话。仅把临时 Profile 传给 `create_agent()` 不会自动保存这份配置。若引擎找不到对应的自定义 Profile，`read_session_page()` 会返回空列表。此时仍可用 `export_session()` 读取已经提交的快照。

`sessions` 表存放会话头和更新时间，`messages` 按会话和序号保存原文。每次保存都在一个事务内更新会话头、版本和变更的消息。Profile 继续使用独立 JSON 文件。

`TaskAgent` 在这些时刻调用 `save_session()`：

| 时刻 | 位置 | 意义 |
| :--- | :--- | :--- |
| 新建会话 | `_ensure_system_message()` | 写入系统消息，此时还没有用户输入 |
| 轮首输入 | `_append_user_message()` | 本轮输入提交成功才请求模型。模型请求失败仍保留用户输入 |
| 每批工具结果回填后 | `# Observation:` 段 | 工具调用与结果成对落盘 |
| 轮中转向 | `_commit_next_steer()` | 先保存，再交付 `STEER`。拒写时撤回该条转向 |
| 生成摘要后 | `_commit_compaction()` | 提交摘要、偏移和签名代际，拒写时恢复提交前的窗口 |
| 本轮结束 | `_finalize_stream()` | 本轮输入提交成功后按需保存，转向写入或构造事件失败时跳过 |
| 改名、切模型、切网关、切推理强度 | `rename`、`set_model`、`set_gateway`、`set_reasoning_effort` | 会话属性变化 |

浏览历史时，`engine.list_session_metas()` 仅读取元数据。`engine.get_agent(session_id)` 加载完整可变列表。为了支持 SDK 原地编辑，保存时仍需对照完整列表。只查看最近一页可调用下列接口。

```python
latest = engine.read_session_page(session_id, limit=100)
if latest:
    earlier = engine.read_session_page(session_id, before=latest[0][0], limit=100)
```

每项为 `(seq, Message)`，按时间正序返回。`before` 不含该序号，每页允许 1 至 1,000 条。分页可能切开工具批次。中间插入或删除历史后请从最新页重新读取。分叉仍按包含系统消息的前缀条数计算。

迁移旧 JSON 用 `engine.import_session(path)`。读取独立的已提交快照用 `engine.export_session(session_id)`。完整示例见迁移指南。

:::{warning}
持久会话在推理和压缩期间独占执行权。其他进程仍可读取已提交的快照，竞争执行、保存或删除会收到 `RuntimeError`。不同会话可以继续使用。请把运行目录放在支持文件锁的本机磁盘上。
:::

### 活动窗口与故障恢复

GUI、CLI、TUI 和 ACP 使用 `vnag.window.WindowEngine`。它的 `get_agent()` 返回活动窗口，`messages` 只含系统消息、必要锚点和摘要后的历史。查看全局位置请用 `agent.message_count` 和 `agent.history_offset`。窗口中的消息由引擎维护。需要任意编辑历史时请先关闭窗口实例，再用普通 `AgentEngine` 加载完整列表。

已有窗口记录通常只读取少量锚点和尾部。JSON 导入或完整列表编辑后的首次恢复需要重建窗口。未纳入摘要的消息超过 1,024 条时会停止恢复，请先在普通 SDK 中加载会话并调用 `agent.compact()`，确认压缩成功后再重开。压缩会调用模型。原文仍可以分页读取。

同一轮中若摘要已经保存，模型回答完成后转向写入被拒，最新回答可能只在内存中。原实例继续对话时，窗口裁剪会保留这条回答，下一次成功保存时一并写入。关闭实例再重开只能恢复已提交的内容。

若进程在工具调用期间退出，工具可能已经生效。宿主会阻止直接续聊，避免重复执行。可用同一运行目录下的引擎查询。

```python
pending = engine.pending_calls(session_id)
for call_id, name in pending:
    print(call_id, name)
```

**先核实工具是否已经生效。** 确认完成后，取当前会话的 `agent.storage_revision`，调用 `engine.acknowledge_pending(session_id, revision=agent.storage_revision)`，释放实例并重新加载。确认操作清除未决标记，不会重派工具或补造结果。下一轮请告诉模型核实结论。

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

取出的消息作为一条独立的 `Role.USER` 消息写入历史，按保存开关落盘后才产出一帧 `DeltaEvent.STEER` 事件，载荷包括 `content`、`attachments`、`remaining` 和 `prefix_len`。宿主据此刷新排队状态。每次取一条，本轮剩余的迭代次数决定最多能排多少条。因熔断等原因提前结束且队列仍有消息时，主循环丢弃剩余消息并发出 `steer_dropped` 告警。主动取消时会清空队列，不发该告警。也可以调用 `clear_steers()` 主动清空队列。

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
| `SessionStore` | `vnag/storage.py` | 索引与正文的读写 |
| `write_text_atomic`、`write_json_atomic` | `vnag/utility.py` | 原子写盘 |
| `validate_fork_prefix` | `vnag/compaction.py` | 平衡前缀校验 |

## 断点观察点

- 在 `SessionStore.save` 打断点，检查提交前的版本和变更消息。
- 在 `TaskAgent.fork` 里观察 `prefix_len`、`new_session.history_epoch` 与 `effective_path_policy.spill_dir`。
- 在另一个线程调用 `steer()` 后，在 `_commit_next_steer` 打断点，看 `prefix_len` 与 `remaining`。

## 对应离线测试

- `tests/test_atomic_abort_and_fork.py`：原子落盘、中止回滚、`fork()` 前缀校验。
- `tests/test_session_store_and_interaction.py`：会话索引与懒加载。
- `tests/test_batch_e_steer_and_frontends.py`：轮中转向与前端事件。
