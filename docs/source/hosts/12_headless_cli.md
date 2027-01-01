# 第 12 章：无头 CLI（必读）

## 学习目标

- 会用 `vnag cli --task` 在脚本、CI 或管道里单次运行 Agent。
- 理解 stdout 只放回答、stderr 放诊断的输出约定，以及 4 个退出码的含义。
- 知道无头模式为什么默认 `read_only`，如何用参数放宽权限。

无头 CLI 只依赖标准库与核心模块，不需要安装 `vnag[tui]`，是最小、最完整的宿主实现。

## 最小离线 Demo

```bash
python examples/cli/run_headless_cli_offline.py
```

stderr 与 stdout 交错的实际输出：

```text
[vnag] ⟡ 执行工具: write
[vnag] 无头模式已拒绝工具 [write]：确认副作用后请追加 --permission-mode auto_edits（文件编辑，默认含系统临时目录）或 --permission-mode full_auto（或 -y）
[vnag] ✗ write
未能写入笔记。
read_only 文件存在=False status=completed exit_code=0
[vnag] ⟡ 执行工具: write
[vnag] ✓ write
已保存笔记。
auto_edits 文件存在=True status=completed exit_code=0
```

只有“未能写入笔记。”和“已保存笔记。”两行写入 stdout。示例网关在收到工具结果后总会给出回答：

```{literalinclude} ../../../examples/cli/run_headless_cli_offline.py
:language: python
:pyobject: WriteGateway
```

```{literalinclude} ../../../examples/cli/run_headless_cli_offline.py
:language: python
:pyobject: main
```

注意 `read_only` 一轮的退出码是 0：工具被拒绝是一次正常的 `is_error=True` 工具结果，模型据此作答，整轮正常完成。退出码反映的是**整轮**的执行状态，而不是某次工具调用。

## 原理

### 命令行

```bash
vnag cli --task "总结 README 的要点"         # 单次任务
vnag --task "总结 README 的要点"             # 顶层快捷写法
echo "总结 README 的要点" | vnag cli          # 管道：stdin 不是终端时自动进入无头模式
vnag cli --task - < prompt.txt               # 从 stdin 读取任务
vnag cli --task "继续" --continue            # 续接当前工作区最近的会话
vnag cli --task "..." --output json          # 输出一行 JSON
```

| 参数 | 含义 |
| :--- | :--- |
| `-t`, `--task` | 任务文本；`-` 表示从 stdin 读取 |
| `-c`, `--continue` | 只续接同一工作区最近的会话。没有匹配项时提示新建 |
| `-r`, `--resume` / `--session-id` | 按会话 ID 恢复 |
| `--home-dir` | 运行目录，默认固定为 `~/.vnag` |
| `--cwd` | 会话工作区，默认当前目录；`PathPolicy` 以它为边界 |
| `--gateway`、`--model`、`--profile`、`--reasoning` | 覆盖网关、模型、Profile 与推理强度 |
| `--permission-mode` | 权限模式，无头默认 `read_only` |
| `-y`, `--yes` | 等价于 `--permission-mode full_auto` |
| `--output` | `text`（默认）或 `json` |
| `--no-save` | 本轮新建会话不写入数据库 |

如果首轮失败，模型只返回了空白文本或没有应答，CLI 会清理新建的空会话。续接遇到同样的失败时，CLI 会恢复原来的模型设置。若会话完整回到续接前的状态，排序也会恢复，下次 `--continue` 仍能接上此前最近的会话。已经写入会话的有效助手输出会保留。

不带 `--task` 且 stdin 是终端时，`vnag cli` 进入交互 TUI（第 13 章）。

使用开启技能的 Profile 时，可直接运行 `vnag cli --task "/vnag-doc 如何恢复会话？"`。从标准输入读取任务也支持点名。调用技能不会改变无头审批模式，详见[技能调用与权限](../extend/09_mcp_skills.md#使用技能)。

### 输出约定

- **stdout**：`text` 模式只写模型正文，逐帧流式输出；`json` 模式在结束时写一行 JSON。
- **stderr**：工具进度、拒绝原因、告警和错误，均以 `[vnag]` 开头。
- 引导、执行和关闭期间，任何库代码误写到 stdout 的内容都被重定向到 stderr（`_isolated_stdout_channel()`），保证 `vnag cli --task ... > answer.txt` 得到的文件是干净的。

`--output json` 的字段由 `HeadlessResult.to_json_dict()` 定义：`ok`、`status`（`completed` / `error` / `aborted`）、`session_id`、`profile`、`gateway`、`model`、`content`、`thinking`、`usage`、`warnings`、`error`。

### 退出码

| 退出码 | 常量 | 含义 |
| :--- | :--- | :--- |
| 0 | `EXIT_OK` | 本轮正常完成 |
| 1 | `EXIT_ERROR` | 模型或网关报错、出现致命告警、执行异常 |
| 2 | `EXIT_USAGE` | 参数错误：任务为空、工作目录不存在、参数互相冲突、指定了无头不支持的 `ask` 模式 |
| 130 | `EXIT_INTERRUPTED` | 收到 `Ctrl+C` 或终止信号，会话在中止后正常落盘 |

### 权限

无头进程没有人可以确认，因此默认 `read_only`：只读工具放行，其余一律拒绝，拒绝信息里会提示该追加哪个参数。`auto_edits` 额外放行路径策略允许的 `write`、`edit`、`apply_patch`。默认允许写入工作区和系统临时目录，宿主还可以授权额外目录。`full_auto` 放行全部。`ask` 档在无头模式下没有意义，传入时以退出码 2 拒绝启动。无头模式下会自动从工具目录隐藏 `ask_user`，若模型仍幻觉调用则以授权错误返回，不会阻塞等待输入。完整矩阵见第 8 章。

## 在可信工作区使用项目指令

```bash
vnag cli --cwd . --project-instructions --task "列出本项目要求的测试步骤"
vnag cli --cwd . --continue --project-instructions --task "继续"
vnag cli --cwd . --continue --no-project-instructions --task "解除绑定后继续"
```

两个参数互斥。默认不加载工作区文件。`--project-instructions` 表示允许将当前目录的 `AGENTS.md` 随业务请求发送给所选模型。续接曾启用的会话时，必须用上述参数之一核验原版或解除绑定。文件已变更时，无头模式可以另开会话采用新版，或在交互端核对后换版。文件限制、日志和委派边界见[第 7 章](../core/07_context.md)。

## 关键帧：一次无头运行

| 阶段 | 函数 | 发生了什么 |
| :--- | :--- | :--- |
| 解析参数 | `vnag.cli.app.main` | 判定无头或交互，合并 `--yes` 与 `--permission-mode` |
| 校验与隔离 | `run_headless_cli` | 拒绝 `ask` 模式与空任务，构造 `PathPolicy(cwd, home_dir)` |
| 引导 | `bootstrap_engine` | 读取 `connect_*.json`，注册网关，加载 Profile 与会话 |
| 执行 | `run_headless_agent` | 工作线程迭代 `stream()`，主线程等待并响应信号 |
| 输出 | `run_headless_agent` 尾部 | 按状态决定退出码，`json` 模式写结果 |
| 释放 | `run_headless_cli` 的 `finally` | `engine.close()` |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `main` | `vnag/cli/entry.py` | `vnag <命令>` 的分发，所有重依赖都延迟导入 |
| `parse_args`、`main` | `vnag/cli/app.py` | 参数定义、无头与交互的分流 |
| `run_headless_cli`、`run_headless_agent`、`create_headless_approve`、`HeadlessResult` | `vnag/cli/runner.py` | 无头执行器 |
| `EXIT_OK`、`EXIT_ERROR`、`EXIT_USAGE`、`EXIT_INTERRUPTED` | `vnag/cli/runner.py` | 退出码 |

## 断点观察点

- `create_headless_approve` 内的 `_approve`：观察 `decision` 与拒绝提示。
- `run_headless_agent` 尾部：观察 `error_message`、`agent.aborted` 如何决定 `status`。

## 对应离线测试

- `tests/test_cli_headless.py`：参数、输出通道、退出码与权限。
- `tests/test_offline_examples.py`：本章 Demo 冒烟。
