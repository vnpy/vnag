# 第 7 章：上下文治理：`Spill` 与 `Compaction`

## 学习目标

- 区分两套视图：磁盘上的完整历史 `Session.messages`，与每次真正发给模型的出站窗口。
- 理解超长工具输出如何被溢写（Spill）到会话私有文件，只把首尾预览交给模型。
- 理解出站剪枝为什么用“只前进的水位”，以及滚动摘要（Compaction）如何用 `summary` 与 `offset` 替换早期历史。

模型的上下文窗口是有限的，按 token 计费，而 Agent 每一步都要把整段历史重新发一遍。长任务里，一次 `grep` 或 `run_shell` 就可能产生几万字的输出。本章的机制都在解决同一个问题：**历史一条都不丢，但发给模型的内容要可控。**

## 最小离线 Demo

```bash
python examples/agent/run_compaction_and_spill_offline.py
```

示例工具每次生成一份约 65 KB 的报告，远超内联预算：

```{literalinclude} ../../../examples/agent/run_compaction_and_spill_offline.py
:language: python
:pyobject: export_report
```

离线网关用固定的 `input_tokens` 模拟窗口压力，并把每次普通请求记录在 `self.window` 里，方便对照：

```{literalinclude} ../../../examples/agent/run_compaction_and_spill_offline.py
:language: python
:pyobject: ReportGateway
```

Profile 把压缩阈值设为 10,000 token、只保留最近 1 轮原文，连续对话 5 轮：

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
出站窗口=4 条，已剪枝=[]
summary=无 offset=1

导出乙 → 已处理
持久化 agent.messages=9 条，报告数=2
出站窗口=8 条，已剪枝=['导出甲']

核对报告 → 已处理
持久化 agent.messages=11 条，报告数=2
出站窗口=10 条，已剪枝=['导出甲', '导出乙']

复核结果 → 已处理
持久化 agent.messages=13 条，报告数=2
出站窗口=3 条，已剪枝=[]
summary=已导出两份报告 offset=11

汇总进度 → 已处理
持久化 agent.messages=15 条，报告数=2
出站窗口=3 条，已剪枝=[]
summary=已复核两份报告 offset=13
```

持久化历史从 5 条一路增长到 15 条，一条没少；出站窗口先因剪枝变“瘦”，再因摘要变“短”。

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

- 估算 token 数超过 `DEFAULT_MAX_INLINE_TOKENS`（12,500）才溢写。`read` 和 `run_shell` 不溢写：前者本身是读取溢写文件的工具，后者自带输出截断。
- 原文写入 `<home_dir>/spill/<会话ID>/` 下的文件，模型拿到首尾预览和一行提示，提示里写明完整文件路径和“用 `read` 或 `grep` 查看”。
- `PathPolicy.with_spill_dir()` 把这个目录加入**只读**白名单，所以 Demo 里 `read=True write=False`。溢写目录位于受保护的运行目录内，第 8 章会讲这个例外为什么安全。
- 写盘失败时降级为返回原文，不让工具调用失败。

### 第二道闸：出站剪枝与单调水位

持久化历史里的工具结果仍是完整的（溢写后的预览也有约 5 万字节）。`TaskAgent` 维护两个出站水位 `_pruned_until_index`（文本）和 `_pruned_attachments_until_index`（附件）：水位之前、超过 8,192 字符的旧工具结果，在出站副本里只保留开头 4,096 和结尾 1,024 字符，中间替换为 `[... tool result middle pruned ...]`；更早的工具附件图片被省略。

```{literalinclude} ../../../vnag/compaction.py
:language: python
:pyobject: advance_prune_watermarks
```

**在同一段保留历史中，剪枝水位只向前推进。** 已经剪过的消息会继续使用相同的预览，有助于复用服务端的提示词缓存。提交摘要后，已被摘要覆盖的水位会清零。完整会话通过 `AgentEngine` 重载时，水位从零重新推进。`WindowEngine` 会从已提交的窗口记录恢复水位，并换算为活动窗口内的下标。

Demo 第 2 轮检查时，上次输入为 13,000 token，超过 10,000 的固定阈值。剪掉第一份报告的中段后，从上次输入扣除估算节省量，结果已不超过阈值，因此跳过摘要。第 3 轮两份报告都经过了剪枝。

### 第三道闸：滚动摘要

剪枝不够时，`TaskAgent` 让模型把早期历史压缩成一段摘要：

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent._maybe_compact_session
```

| 配置（`Profile` 字段） | 含义 |
| :--- | :--- |
| `compaction_threshold` | 单独使用时，仅在轮前检查上次有效输入用量，严格超过阈值才触发。0 表示关闭固定阈值 |
| `compaction_turns` | 固定阈值模式下保留最近几轮完整原文 |
| `compaction_ratio` | 能算出窗口预算时，轮前和工具步之间都检查。上次有效输入用量与请求估算取较大值，达到预算阈值即触发。若同时设置正的固定阈值，取两个阈值中较小的一个 |

触发后先剪枝，再按估算节省的 token 调低上次输入用量。固定模式下，调整后不超过阈值就停止。窗口模式下，调整后的用量和新的请求估算都低于阈值才停止。

仍需压缩时，优先在历史轮次间选择工具调用与结果配对完整的切点。步间如果没有可压缩的旧轮，可以压缩本轮较早的工具步骤。模型根据旧摘要和待压缩的历史生成新摘要。`COMPACTION_PROMPT` 要求控制在 1,024 token 以内，实际请求的输出上限由 `_resolve_max_tokens()` 决定。

所有批次成功后才写入 `Session.summary`，把 `offset` 推进到切点，并将 `history_epoch` 加一。Demo 第 4 轮生成了“已导出两份报告”，`offset` 从 1 推进到 11。第 5 轮在旧摘要基础上滚动更新。

主动压缩时，如果模型生成摘要失败，主循环发出 `compaction_failed` 告警，本轮继续。单轮连续失败 2 次后，后续主动压缩只剪枝（`MAX_COMPACTION_FAIL_STREAK`）。

如果摘要已生成，但数据库拒绝写入，调用方会收到存储异常。`_commit_compaction()` 恢复提交前的摘要、偏移、目标锚点、水位和签名代际。此前已经完成的剪枝仍然生效。轮内发生这类错误会结束本轮。手动调用 `compact()` 遇到同样的拒写也会抛出异常，排除存储故障后可以重试。

### 上下文溢出自愈

如果在首帧前收到“上下文过长”的异常，`is_context_overflow_error()` 识别后，`_compact_for_overflow()` 会先加强剪枝，同一次处理也可以摘要旧轮。没有旧轮可压且本次剪枝没有新增效果时，才尝试摘要本轮早期步骤。每步最多因溢出重试两次（第 5 章）。

1.0 早期开发快照中的“按 85% 二次重算”和“确定性跳段降级”两条分支已移除，摘要失败会显式告警，不再静默丢弃历史。

## 关键帧：Demo 的 5 轮

| 轮次 | 上一步输入 | 动作 | 文本水位覆盖 | `summary` / `offset` | 出站条数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 导出甲 | 无 | 报告溢写 | 无 | 空 / 1 | 4 |
| 导出乙 | 13,000 | 剪枝即达标 | 报告甲 | 空 / 1 | 8 |
| 核对报告 | 13,000 | 剪枝即达标 | 报告甲、乙 | 空 / 1 | 10 |
| 复核结果 | 20,000 | 剪枝不够，生成摘要 | 被摘要覆盖 | 已导出两份报告 / 11 | 3 |
| 汇总进度 | 20,000 | 滚动更新摘要 | 被摘要覆盖 | 已复核两份报告 / 13 | 3 |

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
- `TaskAgent._maybe_compact_session` 内：观察 `last_input_tokens`、`effective_threshold` 与 `_prune_context()` 的返回值。
- `TaskAgent._commit_compaction`：观察 `summary`、`offset` 与 `history_epoch` 的变化。

## 对应离线测试

- `tests/test_compaction.py`：剪枝、摘要切点与滚动摘要。
- `tests/test_prefix_stability_and_cache_diag.py`：出站前缀稳定性（单调水位的回归锁）。
- `tests/test_tools_wave33.py`：工具输出溢写与只读回看。
- `tests/test_runtime_guards_and_compaction_usage.py`：压缩用量与运行期护栏。
