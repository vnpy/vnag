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

- 没有摘要时，出站窗口是完整历史经 `_project_messages()` 投影后的副本。
- 有摘要时，出站窗口是 `[系统消息, 摘要消息, 从 offset 起的尾部历史]`。摘要消息以 `[vnag:session_summary]` 开头。

`_project_messages()` 只修改副本：剪掉旧工具结果的中段、剥离跨网关或跨模型的推理签名（第 16 章）、为空的助手消息补占位文本。`Session.messages` 永远保持原样。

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

**水位只前进，不后退。** 服务端的提示词缓存（Prompt KV Cache）按请求前缀命中。如果每次请求都按“只保留最近 N 步”重新计算哪些消息要剪，每多一步工具调用，就会有一条旧消息从“完整”变成“剪过”，前缀随之改变，缓存每次都失效。单调水位保证一条消息一旦被剪，之后每次请求里它都是同一个样子。

Demo 第 2 轮输入达到 13,000 token，超过 10,000 的阈值，剪掉第一份报告后估算降到阈值以下，于是不再生成摘要；第 3 轮两份报告都被剪掉。

### 第三道闸：滚动摘要

剪枝不够时，`TaskAgent` 让模型把早期历史压缩成一段摘要：

```{literalinclude} ../../../vnag/agent.py
:language: python
:pyobject: TaskAgent._maybe_compact_session
```

| 配置（`Profile` 字段） | 含义 |
| :--- | :--- |
| `compaction_threshold` | 上一步输入 token 超过此值时触发；0 表示不按固定阈值触发 |
| `compaction_turns` | 固定阈值模式下保留最近几轮完整原文 |
| `compaction_ratio` | 按模型窗口比例触发（需要模型元数据里有 `context_window`），与固定阈值同时配置时取较小值；配置后还会在单轮的工具步之间检查 |

触发后先剪枝；剪枝能把估算降到阈值以下就停止。仍然超出时，在用户轮的平衡边界切一刀，把切点之前的历史连同旧摘要发给模型，提示词是 `COMPACTION_PROMPT`，输出上限 1,024 token。成功后写入 `Session.summary`，`offset` 推进到切点，`history_epoch` 加一。Demo 第 4 轮生成了“已导出两份报告”，`offset` 从 1 跳到 11；第 5 轮在旧摘要基础上滚动更新。

摘要请求失败时发出 `compaction_failed` 告警（非致命），本轮继续；单轮连续失败 2 次后，本轮只剪枝不再尝试摘要（`MAX_COMPACTION_FAIL_STREAK`）。

### 上下文溢出自愈

即使提前压缩，厂商仍可能返回“上下文过长”的错误。`vnag/retry.py` 的 `is_context_overflow_error()` 识别这类异常后，`_compact_for_overflow()` 先强力剪枝（只保留最近 1 轮），同一批消息重试仍溢出时才摘要本轮早期步骤；每步最多两次溢出重试。这一切只在首帧前发生（第 5 章）。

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
| `TaskAgent._get_request_messages`、`_project_messages` | `vnag/agent.py` | 两套视图的分界 |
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
