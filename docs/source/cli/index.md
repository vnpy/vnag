# 命令行与现代终端界面（CLI / TUI）

VNAG 提供分层设计的命令行体系：

- **无头单次 / 管道 CLI（`vnag cli --task` / `vnag --task` / stdin 管道）**：纯标准库零重依赖，stdout 保持绝对纯净，适合脚本自动化与 CI 流水线。
- **现代全屏 TUI（`vnag cli` / `vnag tui`，需 `pip install "vnag[tui]"`）**：基于 Textual 8.x Alternate Screen，跨 Windows Terminal、Linux 与 macOS 提供一致体验。

## 启动方式

### 交互式现代 TUI

```bash
vnag cli
# 或显式进入 TUI
vnag tui
# 续接当前目录（或全局）最近一次会话 / 指定 ID 恢复
vnag tui --continue
vnag tui --resume <session_id>
# 或通过模块入口
python -m vnag.cli
```

### 无头单次与管道模式（零 TUI 依赖）

```bash
vnag --task "总结 README.md 的核心模块"
vnag cli --task "分析当前目录结构" --output json
echo "检查代码风格" | vnag cli --output text
vnag cli --task "继续分析" --continue
vnag cli --task "补充细节" --session-id <session_id>
vnag cli --task "重构 foo.py" --permission-mode full_auto   # 或使用 -y 别名
```

## 运行目录与配置

CLI / TUI 与 ACP 共用无头引导（`vnag/cli/bootstrap.py`），运行数据目录默认固定为 `~/.vnag`（可通过 `--home-dir` 显式覆盖），防止在任意代码仓库执行时被局部 `.vnag/` 劫持配置与自定义 `tools/`/`skills/`。

**文件**：`~/.vnag/cli_setting.json`

```json
{
    "gateway_name": "DeepSeek",
    "profile_name": "全能助手",
    "model_name": "deepseek-chat"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `gateway_name` | str | 默认主网关名称；未设时依次回退 `ui_setting.json`、首个已配置网关、`OpenAI` |
| `profile_name` | str | 启动时使用的 Profile 名称，未设置时使用唯一内置 Profile `全能助手` |
| `model_name` | str | 同网关下保存的默认模型；未设时按网关模型列表与静态目录首项解析 |

启动时可以通过 `--profile` 指定自定义配置。恢复历史会话时仍按会话关联的 Profile 解析。

## 现代 TUI 交互与快捷键

- **极简首屏欢迎头**：空会话顶部展示小巧清晰的 `24×10` 官方 VeighNa 骏马 Braille 剪影（深浅主题自适应微光渐变，`< 80` 列自动隐藏以保文字整洁）与纯文字 `VeighNa Agent` 标题、工作区/分支、Profile、模型、已加载技能及快捷提示，随对话自然滚走，零运行期图像库依赖。
- **底部双行状态栏与动态活动/待办条**：收起冗余顶栏，在底部集中展示 `StatusBar`（第 1 行为绿/黄/红阈值变色上下文进度条，第 2 行按语义分色展示模型/推理档位、`↑入 ↓出` 分桶 Token、Prompt 缓存命中率、工作区/分支/会话名、Profile 与权限模式）；输入框上方在生成/压缩/起名期间以 10Hz 渲染 `ActivityBar`（阶段、已耗时、实时 tok/s 与 `Esc 中止`），模型调用 `write_todos` 时自动渲染 `TodoBar`（全部完成后自动隐藏）。
- **结构化流式渲染与卡片细节**：流式 Markdown + Pygments 语法高亮；默认折叠的 `ThinkingCard`（含流式耗时）与 `ToolCard`（含耗时、`edit` `(+N -M)` 增删统计、拟议 Diff 高亮与 `run_shell` 退出码；工具执行失败时自动展开便于即时排障）。
- **无左右框极简输入区与 `@image` 附件**：仅保留上下横线的自适应多行输入区（带静默占位提示并按推理强度档位动态切换边框色）；光标在首行/末行按 `↑`/`↓` 翻阅持久化历史（`~/.vnag/cli_history.txt`）或按 `Ctrl+R` 模糊检索；输入 `/` 支持运行中不可用命令沉底置灰与 `/permission` `/reasoning` `/gateway` `/profile` 空格后二级参数补全；输入 `@` 补全工作区相对路径，提及工作区内图片路径（支持 `@chart.png` 与 `@"sub dir/pic 1.png"`）将经 `PathPolicy` 与魔数头校验后自动转为多模态图片附件。
- **非阻塞交互弹窗**：写文件、Shell、MCP 与可写子代理在 `ask` 模式下弹出审批窗（允许本次 / 本会话始终允许 / 拒绝 / 始终拒绝）；`ask_user` 弹出单选/自由输入窗。

| 快捷键 | 行为 |
|--------|------|
| `Enter` | 发送消息（补全面板展开时确认选中命令、参数或路径） |
| `Shift+Enter` / `Ctrl+J` / `Alt+Enter` | 输入框内换行 |
| `↑` / `↓` | 首行/末行翻阅持久化历史输入（并暂存/还原当前草稿） |
| `Ctrl+R` | 弹出可过滤历史输入检索窗并回填编辑区 |
| `?` / `Ctrl+D` | 输入框为空时：`?` 快速展示帮助，`Ctrl+D` 优雅退出（非空时保持常规字符输入/向右删字） |
| `/` 与 `@` | 输入 `/` 补全斜杠命令及固定枚举二级参数；输入 `@` 补全工作区相对路径或挂载图片附件 |
| `Shift+Tab` | 一键循环切换当前模型的推理强度档位（同步刷新输入框边框色） |
| `Ctrl+C` | 复制编辑区/屏幕选区 > 中止生成 > 清空输入框 > 1.5s 内连按退出 |
| `Esc` | 关闭模态弹窗 > 关闭补全面板 > 中止生成 > 清除选区 |
| `Ctrl+O` / `Ctrl+T` | 一键展开/折叠全部工具卡片 / 思考过程块 |
| `Ctrl+L` / `Ctrl+Q` | 清空屏幕视图 / 优雅退出 |

## 斜杠命令参考

在输入框键入 `/` 将弹出可过滤补全面板（`↑`/`↓` 选择，`Tab` 补全，`Enter` 执行）：

| 命令 | 说明 |
|------|------|
| `/new` | 新建会话（继承当前 Profile、网关、模型与推理档位） |
| `/sessions [id]` | 打开可搜索历史会话选择器或按 ID 切换并回放活跃历史 |
| `/model [id]` | 打开当前网关模型选择器或直接切换模型 |
| `/gateway [name]` | 切换已注册的多厂商网关并联动解析默认模型 |
| `/reasoning [effort\|default]` | 设置或重置当前会话的推理强度档位 |
| `/permission [mode]` | 实时切换权限模式（`ask` / `read_only` / `full_auto`） |
| `/profile [name]` | 切换内置或自定义 Profile |
| `/fork [name]` | 基于当前会话平衡前缀创建分支会话并切换 |
| `/compact` | 后台触发手动上下文滚动摘要压缩 |
| `/reload [mcp <server>]` | 热刷新 Skills 目录或重连单个 MCP 服务 |
| `/export [path]` | 经 `PathPolicy` 校验后将当前会话导出为工作区 Markdown 文件 |
| `/clear` | 清空当前屏幕对话视图（保留底层会话历史） |
| `/copy [n]` | 复制最近一条助手正文（传正整数复制第 `n` 个代码块） |
| `/title` | 后台自动生成并更新会话标题 |
| `/stats` | 查看会话 ID、Git 分支、消息数、压缩偏移、累计 Token、缓存命中率与窗口占用 |
| `/help` / `/exit` | 显示帮助 / 优雅退出 |

## 无头模式权限策略、输出与退出码

- **权限模式（`--permission-mode`）**：
  - 无头模式默认 `read_only`：仅自动放行本地只读并发安全工具（`read`/`glob`/`grep`/`read_image`/`web_search`/`web_fetch`/`list_subagent_models` 与只读 `subagent`）及 `write_todos`；写文件、执行 Shell、外部 MCP 与可写子代理将被拒绝并向 stderr 输出提示。
  - 确认风险后传入 `--permission-mode full_auto`（或 `-y`/`--yes`）放行全部 Profile 白名单工具（`PathPolicy` 仍硬拒绝越界路径与 `connect_*.json` 凭据）。
  - 无头模式不支持交互式 `ask`（显式传入将返回退出码 `2`），`ask_user` 工具也会返回受控 `ToolError` 而不阻塞。
- **输出与管道隔离**：stdout 仅写最终正文或单行 JSON（`--output json`），网关/工具进度与脱敏告警统一落入 stderr。
- **退出码**：`0` 成功、`1` 模型/运行错误、`2` 参数或环境错误、`130` 信号中断。
