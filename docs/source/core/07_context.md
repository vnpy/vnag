# 第 7 章：上下文治理：`Spill` 与 `Compaction`

## 学习目标

- 区分两套视图：磁盘上的完整历史 `Session.messages`，与每次真正发给模型的出站窗口。
- 理解超长工具输出如何被溢写（Spill）到会话私有文件，只把首尾预览交给模型。
- 理解出站剪枝为什么用“只前进的水位”，以及滚动摘要（Compaction）如何用 `summary` 与 `offset` 替换早期历史。

模型的上下文窗口是有限的，按 token 计费，而 Agent 每一步都要把整段历史重新发一遍。长任务里，一次 `grep` 或 Shell 命令就可能产生几万字的输出。本章的机制都在解决同一个问题：**历史一条都不丢，但发给模型的内容要可控。**

## 最小离线 Demo

```bash
python examples/agent/run_compaction_and_spill_offline.py
```

示例工具每次生成一份约 65 KB 的报告，远超内联预算：

```{literalinclude} ../../../examples/agent/run_compaction_and_spill_offline.py
:language: python
:pyobject: export_report
```

离线网关用一次首帧前溢出异常和固定的 `input_tokens` 分别演示溢出剪枝与主动滚动摘要，并把每次普通请求记录在 `self.window` 里，方便对照：

```{literalinclude} ../../../examples/agent/run_compaction_and_spill_offline.py
:language: python
:pyobject: ReportGateway
```

Profile 把压缩阈值设为 10,000 token、只保留最近 1 轮原文，连续对话 4 轮：

```{literalinclude} ../../../examples/agent/run_compaction_and_spill_offline.py
:language: python
:pyobject: run_demo
```

实测输出（路径已省略）：

```text
导出甲 → 已处理
首尾预览: 报告开头 ... 报告结尾
只读回看: (Omitted 15203 bytes. Full output stored at: .../spill/<会话ID>/5a060eccd132-export_report.txt. Use read or grep to inspect it.)
spill_dir=.../home/spill/<会话ID> 原文=65025 字节
报告权限 read=True write=False
持久化 agent.messages=5 条，报告数=1
出站窗口=4 条，已剪枝=['导出甲']
summary=无 offset=1

导出乙 → 已处理
持久化 agent.messages=9 条，报告数=2
出站窗口=8 条，已剪枝=['导出甲']
summary=无 offset=1

复核结果 → 已处理
持久化 agent.messages=11 条，报告数=2
出站窗口=3 条，已剪枝=[]
summary=已导出两份报告 offset=9

汇总进度 → 已处理
持久化 agent.messages=13 条，报告数=2
出站窗口=3 条，已剪枝=[]
summary=已复核两份报告 offset=11
```

持久化历史从 5 条一路增长到 13 条，一条没少；出站窗口在溢出恢复时先因剪枝变“瘦”，压力线命中后直接通过滚动摘要变“短”，不再在常规压力期提前改写前缀。

## 原理

### 两套视图

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent._get_request_messages
```

- 没有摘要时，出站窗口由 `_project_messages()` 投影完整历史得到。
- 有摘要时，出站窗口是 `[系统消息, 摘要消息, 从 offset 起的尾部历史]`。摘要消息以 `[vnag:session_summary]` 开头。

`offset` 是第一条保留消息的下标。假设你先要求“比较两份报告”，工具返回后又补充“只看费用”。如果切点落在这两条要求之后、任务尚未结束，摘要消息会在正文前列出原始目标和优先采用的转向要求。这样，模型仍能看见你的两条原话。切点如果正好落在普通新一轮的提问上，新问题直接出现在尾部。

`_project_messages()` 遇到需要剪枝的工具结果、不能回放的推理签名或需要占位的空回复时，只修改出站副本。生成窗口不会改写 `Session.messages`。

### 第一道闸：Spill 溢写

`AgentEngine.execute_tool()` 拿到成功的文本结果后调用 `spill_tool_output()`：

```{literalinclude} ../../../vnag/spill.py
:language: python
:pyobject: spill_tool_output
```

- 估算 token 数超过 `DEFAULT_MAX_INLINE_TOKENS`（12,500）才触发通用溢写。用于回读结果的 `read` 跳过这一步。
- 原文写入 `<home_dir>/spill/<会话ID>/` 下的文件，模型拿到首尾预览和一行提示，提示里写明完整文件路径和“用 `read` 或 `grep` 查看”。
- `PathPolicy.with_spill_dir()` 把这个目录加入**只读**白名单，所以 Demo 里 `read=True write=False`。溢写目录位于受保护的运行目录内，第 8 章会讲这个例外为什么安全。
- 通用溢写写盘失败时，工具返回原文。
- `bash` 和 `pwsh` 会先分别保留 stdout 与 stderr 各 64,000 字节的尾部。单条流跨过上限时尝试保存完整原始字节，文件上限为 64 MiB。随后，整条工具回执仍适用通用溢写预算。Shell 和作业回执每 4 个 UTF-16 码元估算 1 个 token，每个文本块另计 4 个 token。

### 第二道闸：溢出出站剪枝与单调水位

持久化历史里的工具结果仍是完整的（溢写后的预览也有约 5 万字节）。`TaskAgent` 维护两个出站水位 `_pruned_until_index`（文本）和 `_pruned_attachments_until_index`（附件）：在**首帧前上下文溢出恢复**路径推进水位后，水位之前超过 8,192 字符的旧工具结果在出站副本里只保留开头 4,096 和结尾 1,024 字符，中间替换为 `[... tool result middle pruned ...]`；更早的工具附件图片被省略。常规压力线不再提前剪枝，以免反复改写历史前缀。

```{literalinclude} ../../../vnag/compaction.py
:language: python
:pyobject: advance_prune_watermarks
```

**在同一段保留历史中，剪枝水位只向前推进。** 已经剪过的消息会继续使用相同的预览，有助于复用服务端的提示词缓存。提交摘要后，已被摘要覆盖的水位会清零。完整会话通过 `AgentEngine` 重载时，水位从零重新推进。`WindowEngine` 会从已提交的窗口记录恢复水位，并换算为活动窗口内的下标。

Demo 第 1 轮中，报告甲返回后网关先模拟一次首帧前上下文溢出，`_compact_for_overflow()` 推进文本水位并对报告甲执行中段剪枝，随后重试成功；第 2 轮因为单调水位持续生效，报告甲在出站窗口里保持已剪枝形态，而报告乙保持完整。

### 第三道闸：滚动摘要

达到压力阈值时，`TaskAgent` 直接让模型把早期历史压缩成一段摘要：

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent._maybe_compact_session
```

| 配置（`Profile` 字段） | 含义 |
| :--- | :--- |
| `compaction_threshold` | 单独使用时，仅在轮前检查上次有效输入用量，严格超过阈值才触发。0 表示关闭固定阈值 |
| `compaction_turns` | 固定阈值模式下保留最近几轮完整原文 |
| `compaction_ratio` | 能算出窗口预算时，轮前和工具步之间都检查。安全余量取“预留输出”与 `min(32,768, 窗口 / 4)` 中的较大值（不再双重扣减），上次有效输入用量与请求估算取较大值，达到预算阈值即触发。若同时设置正的固定阈值，取两个阈值中较小的一个 |

压缩和推理共用同一份输出预算。未知输出上限的模型默认按 65,536 个 token（64K）计算，已知高输出模型可按目录上限自动放宽至软上限 384,000 个 token，并受可用窗口约束。上表中的 32,768 只限制安全缓冲。例如 `compaction_ratio=0.8` 时，窗口 1,000,000、预留输出 128,000 的模型在输入达到 800,000 时触发压缩；预留输出 384,000 的模型则在输入达到 616,000（`1,000,000 - 384,000`）时触发压缩，保证单次请求输入与输出预留之和不超出窗口。

触发后直接按保留预算选择切点，优先在历史轮次间选取工具调用与结果配对完整的边界；步间如果没有可压缩的旧轮，再压缩本轮较早的工具步骤。模型根据旧摘要和待压缩的历史生成新摘要。`COMPACTION_PROMPT` 要求控制在 1,024 token 以内，实际请求的输出上限由 `_resolve_max_tokens()` 决定。

所有批次成功后才写入 `Session.summary`，把 `offset` 推进到切点，并将 `history_epoch` 加一。Demo 第 3 轮因上一步输入（20,000）超过固定阈值（10,000）生成了“已导出两份报告”，`offset` 从 1 推进到 9；第 4 轮在旧摘要基础上滚动更新。

主动压缩时，如果模型生成摘要失败，主循环发出 `compaction_failed` 告警，本轮继续。单轮连续失败 2 次后，本轮暂停后续主动压缩（`MAX_COMPACTION_FAIL_STREAK`），溢出恢复仍可介入。

如果摘要已生成，但数据库拒绝写入，调用方会收到存储异常。`_commit_compaction()` 恢复提交前的摘要、偏移、目标锚点、水位和签名代际。轮内发生这类错误会结束本轮。手动调用 `compact()` 遇到同样的拒写也会抛出异常，排除存储故障后可以重试。

### 上下文溢出自愈

如果在首帧前收到“上下文过长”的异常，`is_context_overflow_error()` 识别后，`_compact_for_overflow()` 会先执行出站剪枝（文本全区间剪枝、附件保留最近 1 轮与最近 1 张图），同一次处理也可以摘要旧轮。没有旧轮可压且本次剪枝没有新增效果时，才尝试摘要本轮早期步骤。每步最多因溢出重试两次（第 5 章）。

1.0 早期开发快照中的“按 85% 二次重算”和“确定性跳段降级”两条分支已移除，摘要失败会显式告警，不再静默丢弃历史。

## 给会话绑定工作目录的 AGENTS.md

SDK 默认不主动查找项目指令文件。若希望每次业务推理都能看到项目约定，先确认工作目录和接收模型可信，再绑定快照。下面假设已创建 `engine` 和 `profile`，并选好了模型 `model_id`。

```python
from pathlib import Path

from vnag.instructions import ProjectInstructions
from vnag.policy import PathPolicy

agent = engine.create_agent(profile, path_policy=PathPolicy(Path.cwd()))
agent.set_model(model_id)
snapshot = ProjectInstructions.load(agent)
agent.bind_project_instructions(snapshot)
```

只读显式指定的工作目录根部的普通文件，不向上查找，也不跟随链接。文件必须是非空 UTF-8 文本，可带 BOM。默认上限 32 KiB，可用 `max_bytes` 调整。文件缺失、超限或编码错误时加载失败，原绑定保持不变。每个业务请求都在 SYSTEM 后附带一个标明来源的 USER 块，占用上下文。标题、摘要和直接构造的 `Request` 不额外附带。项目内容不能授予工具权限。

编辑文件后，当前会话仍使用已确认的版本。要换版，先执行 `updated = ProjectInstructions.load(agent)`，核对 `updated.text` 和 `updated.source.sha256`，确认后调用 `agent.bind_project_instructions(updated, replace=True)`。传 `None` 解除绑定。请在会话空闲且后台任务结束后操作。切换接收网关或模型前，SDK 宿主应先解除并重新确认。

持久化会话的 `project_source` 只存根目录、文件名、原始字节数和 SHA-256。重启后用同一目录的 `PathPolicy` 恢复，重新加载并绑定，或明确解除。文件内容变更时须确认换版。同根分支继承快照后独立管理。自动委派只允许同一工作目录、网关和模型，其他目标会返回错误。

绑定期间，`delegate` 省略 `gateway` 和 `model` 参数，角色列表只保留同一网关和模型的角色。如果没有可用角色且未授权自由咨询，工具目录会隐藏 `delegate`。`list_models` 仍可查询其他网关，查询结果不代表委派权限。

启用后，该实例的内置追踪器不再记录消息正文。工具主动读回的内容和模型转述仍可能进入历史与摘要。自定义追踪器和服务端日志由宿主另行管理。

## 关键帧：Demo 的 4 轮

| 轮次 | 上一步输入 | 动作 | 文本水位覆盖 | `summary` / `offset` | 出站条数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 导出甲 | 无（工具后模拟溢出） | 报告溢写 + 溢出剪枝重试 | 报告甲 | 空 / 1 | 4 |
| 导出乙 | 6,000 | 低于阈值，保持单调水位 | 报告甲 | 空 / 1 | 8 |
| 复核结果 | 20,000 | 超过阈值，直接生成滚动摘要 | 被摘要覆盖 | 已导出两份报告 / 9 | 3 |
| 汇总进度 | 20,000 | 滚动更新摘要 | 被摘要覆盖 | 已复核两份报告 / 11 | 3 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `spill_tool_output`、`resolve_session_spill_dir`、`DEFAULT_MAX_INLINE_TOKENS` | `vnag/spill.py` | 溢写条件、目录与预览格式 |
| `TaskAgent._get_request_messages`、`_format_summary_window_message`、`_project_messages` | `vnag/agent.py` | 两套视图的分界 |
| `TaskAgent._prune_context`、`_maybe_compact_session`、`_summarize_context`、`_commit_compaction`、`_compact_for_overflow` | `vnag/agent.py` | 剪枝、摘要与溢出自愈 |
| `advance_prune_watermarks`、`prune_tool_results`、`select_compaction_cutoff`、`COMPACTION_PROMPT`、`SUMMARY_PREFIX` | `vnag/compaction.py` | 纯函数部分，可单独调用测试 |
| `is_context_overflow_error` | `vnag/retry.py` | 溢出识别 |

## 断点观察点

- `spill_tool_output` 返回前：对比 `content` 长度与返回的预览。
- `TaskAgent._maybe_compact_session` 内：观察 `last_input_tokens`、`effective_threshold` 与切点选择。
- `TaskAgent._compact_for_overflow` 内：观察 `_prune_context()` 的返回值与溢出恢复后的摘要切点。
- `TaskAgent._commit_compaction`：观察 `summary`、`offset` 与 `history_epoch` 的变化。

## 对应离线测试

- `tests/test_compaction.py`：剪枝、摘要切点与滚动摘要。
- `tests/test_prefix_stability_and_cache_diag.py`：出站前缀稳定性（单调水位的回归锁）。
- `tests/test_tools_wave33.py`：工具输出溢写与只读回看。
- `tests/test_runtime_guards_and_compaction_usage.py`：压缩用量与运行期护栏。
