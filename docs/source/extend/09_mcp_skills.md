# 第 9 章：MCP 与 `Skills`

## 学习目标

- 会写 `mcp_config.json` 接入外部 MCP 服务，知道 MCP 工具如何命名、如何被调用。
- 理解同步内核主干中唯一的 `asyncio` 异步岛 `vnag/mcp.py` 如何对外保持同步接口。TUI 宿主自身的 Textual 事件循环封闭在 `vnag/tui/` 内。
- 学会点名技能，区分用户直接调用和模型按需加载。
- 知道 1.0 的热更新边界：显式刷新技能目录、单个 MCP 服务重连，不做文件监听自动重载。

**MCP**（Model Context Protocol）是一个开放协议，让外部进程或远程服务以统一格式向 Agent 暴露工具。**Skill** 是 VNAG 内置的“操作手册”机制：一份 `SKILL.md` 描述完成某类任务的步骤，模型按需加载。前者扩展 Agent 能**做**什么，后者扩展 Agent **知道**怎么做。

## 示例

先安装 `pip install "vnag[mcp]"`。当前支持 MCP Python SDK 1.24 及以上的 1.x 版本，2.x 的工具参数和分页接口尚未适配。

MCP 需要真实的服务进程，本章没有离线 Demo。联网示例 `examples/tool/run_mcp_tool.py` 不需要模型 API Key，但需要 Node.js：

```bash
python -m pip install -e ".[mcp]"
python examples/tool/run_mcp_tool.py
```

运行前在运行目录写入 `mcp_config.json`（运行目录的确定规则见第 18 章）：

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```

请在专用测试目录中启动，确认服务允许访问的根目录就是该目录。

## 原理：MCP

### 配置格式

`mcp_config.json` 顶层必须有 `mcpServers` 对象，每个键是服务名，值被解析为一个 `McpServerConfig`：

```{literalinclude} ../../../vnag/mcp.py
:language: python
:pyobject: McpServerConfig
```

| 传输 | 判定方式 | 字段 |
| :--- | :--- | :--- |
| `stdio` | 显式 `transport`/`type` 为 `stdio`，或配置了 `command` | `command`、`args`、`env`、`cwd` |
| `sse` | 显式指定，或 `url` 路径以 `/sse` 结尾 | `url`、`headers`、`timeout`、`sse_read_timeout` |
| `streamable_http` | 显式指定 `http` / `streamable-http`，或其他 `url` | 同上 |

MCP 服务返回的每个工具以 `<服务名>_<工具名>` 注册，例如 `filesystem_list_directory`。要让 Agent 使用它，同样需要把这个名字写进 `Profile.tools` 白名单。不同服务可能生成同一个完整名称。例如，`db` 的 `admin_query` 与 `db_admin` 的 `query` 都叫 `db_admin_query`。

启动时各服务并发连接。每有一个服务就绪，管理器就按配置顺序从全部已连接服务中重新选择工具。某个服务内部重名，或与已选服务的完整名称冲突时，该服务的整批工具都会落选，且不会占用其他名称。启动结束后，可从 `get_server_errors()` 查看落选原因。`list_tools()` 等待超时时会返回当前快照，最终目录以启动结束时的结果为准。

### 唯一的异步岛

官方 `mcp` SDK 是异步的，而 VNAG 主干是同步的。`McpManager` 的做法是：在**一个**后台线程里运行**一个** `asyncio` 事件循环，所有 MCP 会话都在这个循环里；对外的 `list_tools()`、`execute_tool()`、`reconnect_server()`、`close()` 全部是同步方法，内部通过 `asyncio.run_coroutine_threadsafe()` 提交协程并等待结果。

这样做的好处是协程不会泄露：网关、本地工具、宿主代码都不需要 `async`，也不会去劫持 PySide6 或 Textual 的主事件循环。

| 超时常量 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `DEFAULT_START_TIMEOUT_SECONDS` | 30 秒 | 服务启动与重连 |
| `DEFAULT_CALL_TIMEOUT_SECONDS` | 60 秒 | 单次工具调用 |
| `DEFAULT_CLOSE_TIMEOUT_SECONDS` | 10 秒 | 关闭阶段等待后台线程退出 |

MCP 工具没有 `concurrency_safe` 标记，在第 5 章的调度中总是串行执行，在审批层属于“其他写入与执行”。调用期间若父会话中止，`execute_tool()` 通过 `cancel_check` 协作退出。

### 热重连

`AgentEngine.reconnect_mcp_server(name)` 重连单个服务并整表替换工具快照，正在执行的调用读到的是替换前的完整快照，不会看到半张表。TUI 的 `/reload mcp <服务名>` 调用的就是它。1.0 不监听配置文件变化，也不在运行中重新导入 Python 模块。

## 使用技能

「全能助手」默认开启技能。安装 VNAG 就有四份只读指南，无需复制或逐项启用。GUI、TUI 在输入框键入 `/` 可补全，选择后继续输入问题再发送。CLI 可以运行 `vnag cli --task "/vnag-doc 怎样续接会话？"`，ACP 在新一轮消息中发送相同文本。真实模型请求可能计费。

| 点名示例 | 模型可自主加载 | 用途 |
| :--- | :--- | :--- |
| `/ask-all 比较两个缓存方案` | 否 | 多方只读咨询，主会话核查分歧 |
| `/dev-flow 修复导入错误并验证` | 否 | 规划、实现、只读评审与验收 |
| `/vnag-doc 如何切换工作区？` | 是 | 使用随安装版本提供的离线速查手册 |
| `/office 检查明细表 B2 的公式` | 是 | Excel、Word、PowerPoint、PDF 操作与核验 |

点名必须是输入开头的完整 `/名称`，名称区分大小写，后面留空格或换行再写问题。同名时宿主命令优先。GUI、TUI 正忙或项目指令待确认时，保留技能草稿，待就绪后重新发送。

**指南只提供步骤。** Office 库、重算和渲染软件需在执行环境中另行提供。加载技能不会安装软件或放宽工具授权、审批与路径边界。多模型咨询需要可用的 `delegate` 自由咨询权限，会产生额外请求。绑定 `AGENTS.md` 时只能沿用当前网关和模型。

### 两种调用方式

- **用户点名**。宿主把直接用户输入交给 `agent.stream(text, user_input=True)` 或 `agent.invoke(text, user_input=True)`。首个业务请求就有本轮指南和原问题，附件不变。会话只记录原输入，下一轮不重新展开。集成方可以用 `agent.get_user_skills()` 获取候选。自动任务、历史重放、工具结果与委派文本请保留默认的 `user_input=False`。
- **模型按需加载**。新会话的系统提示只列出允许模型调用的名称与简介。模型可发起 `get_skill(skill_name="office")`，正文以工具结果进入历史。引擎执行前会核对权限，即使模型记得旧目录，仍不能用这个工具读取仅限点名的技能。
- **全部关闭**。设置 `Profile.use_skills=False` 后，点名不再注入指南，也不提供 `get_skill`。旧会话的系统消息和历史工具结果不会被删除。

### 添加和覆盖

在用户技能目录下创建子目录，写一份 UTF-8 的 `SKILL.md`。示例中的两个权限字段可以省略，默认允许两种调用。字段必须使用 YAML 布尔值，不给 `true`、`false` 加引号。技能名请使用不含空白的单个词。旧名称中含空白时，仍可按原权限用完整名称通过 `get_skill` 加载，无法用斜杠点名。

```markdown
---
name: review-notes
description: 从会议记录中提取决定、负责人和截止日期。
user-invocable: true
disable-model-invocation: true
---

逐项列出决定、负责人和截止日期。缺少的信息标为“待确认”，不要推测。
```

- 四个官方宿主默认使用 `~/.vnag/skills/`。显式传入 `home_dir` 时使用其下的 `skills/`。SDK 未指定时使用 `get_working_dir()` 下的 `skills/`，即当前目录已有 `.vnag/` 时用当前目录，否则用用户主目录。
- 引擎按 YAML 的 `name` 合并。用户同名文件优先，只能进一步收紧权限。旧版 `ask-all` 或 `dev-flow` 副本即使没有权限字段也仅限手动。升级软件包不会改写副本，移走副本并刷新即可恢复随包版。
- 只加载可信来源的技能。指向技能目录外的文件链接和格式错误的文件会被跳过。加载失败的诊断只给出路径与异常类型，不打印文件内容。
- 修改后在 GUI 工具页点击「刷新技能」、TUI 输入 `/reload`，或在 SDK 调用 `engine.reload_skills()`。下一轮使用新目录，旧系统消息保持原样。模型工具的名称枚举随之更新，说明只补充新增或变化的简介。

随包技能示例见 `vnag/skills/ask-all/SKILL.md`。

```{literalinclude} ../../../vnag/skills/ask-all/SKILL.md
:language: markdown
:end-before: "# 多模型只读圆桌"
```

## 关键帧：一次技能调用

| 步骤 | 发生了什么 | 历史中的形态 |
| :--- | :--- | :--- |
| 会话创建 | 目录只列出可供模型调用的技能 | 首条系统消息 |
| 用户输入 `/ask-all 比较方案` | 本轮业务请求附带只读指南，无需工具往返 | 用户原文和附件 |
| 另一轮请求核对表格 | 模型可请求 `get_skill(skill_name="office")` | `ASSISTANT(tool_calls)` |
| 引擎执行 | 返回正文或明确的错误 | `USER(tool_results)` |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `McpManager`、`McpServerConfig`、`parse_mcp_config` | `vnag/mcp.py` | 配置解析与同步外壳 |
| `McpManager.execute_tool`、`reconnect_server`、`build_tool_snapshot` | `vnag/mcp.py` | 调用、重连与整表快照 |
| `DEFAULT_START_TIMEOUT_SECONDS`、`DEFAULT_CALL_TIMEOUT_SECONDS`、`DEFAULT_CLOSE_TIMEOUT_SECONDS` | `vnag/mcp.py` | 超时 |
| `SkillManager.reload`、`get_skill_catalog`、`get_tool_schema`、`execute_tool` | `vnag/skill.py` | 扫描与两级加载 |
| `AgentEngine.reload_skills`、`reconnect_mcp_server`、`with_mcp` | `vnag/engine.py` | 引擎侧入口 |

## 断点观察点

- `McpManager.execute_tool` 入口：观察工具名如何拆回服务名与原始工具名（`resolve_tool_route`）。
- `SkillManager.execute_tool`：观察返回的正文与改写后的路径。

## 对应离线测试

- `tests/test_mcp_and_l1_refresh.py`：MCP 配置解析、快照替换与单服务重连。
- `tests/test_batch_c_acp_and_mcp_reliability.py`：MCP 超时、取消与关闭。
- `tests/test_subagent_and_skills.py`：技能目录与 `get_skill`。
