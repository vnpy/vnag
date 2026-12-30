# 第 9 章：MCP 与 `Skills`

## 学习目标

- 会写 `mcp_config.json` 接入外部 MCP 服务，知道 MCP 工具如何命名、如何被调用。
- 理解同步内核主干中唯一的 `asyncio` 异步岛 `vnag/mcp.py` 如何对外保持同步接口。TUI 宿主自身的 Textual 事件循环封闭在 `vnag/tui/` 内。
- 理解 Skills 的两级加载：系统提示词里只放目录，模型需要时再用 `get_skill` 读取正文。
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

## 原理：Skills

### 目录与格式

每个技能是一个包含 `SKILL.md` 的目录，文件开头用 YAML frontmatter 声明 `name` 和 `description`。以仓库自带的 `skills/ask-all/SKILL.md` 为例：

```{literalinclude} ../../../skills/ask-all/SKILL.md
:language: markdown
:end-before: "# 多模型并行"
```

`SkillManager` 递归扫描技能目录下的全部 `SKILL.md`：

- 构造引擎时显式传了 `home_dir`：扫描 `<home_dir>/skills/`。CLI、TUI、ACP 默认即 `~/.vnag/skills/`。
- 未传 `home_dir`：扫描 `get_working_dir()` 下的 `skills/`（当前目录存在 `.vnag/` 时为 `./skills/`，否则为用户主目录下的 `skills/`）。

仓库根目录的 `skills/` 下有 8 个内置技能（`answer-with-sources`、`ask-all`、`clarify-before-action`、`dev-flow`、`environment-tool-check`、`mcp-tool-routing`、`plan-and-track`、`search-then-read`），需要复制到上述目录才会被加载。升级软件包不会更新已复制的技能。使用项目指令时，请对照当前版本的 `ask-all` 和 `dev-flow` 更新本地副本，保留自己的修改。

### 两级加载

`Profile.use_skills=True` 时：

1. **目录级**：系统提示词里追加一个“## 可用技能”列表，每个技能只占一行（名称加描述）。这一步开销很小，每次请求都带。
2. **正文级**：`TaskAgent` 额外向模型暴露 `get_skill` 工具。模型判断某个技能适用时调用 `get_skill(skill_name=...)`，引擎返回完整正文，正文里的相对路径已改写为技能目录下的绝对路径。

```{literalinclude} ../../../vnag/skill.py
:language: python
:pyobject: SkillManager.get_tool_schema
```

`get_skill` 是引擎保留的工具名，用户无法注册同名工具。它在审批层被视为只读。`engine.reload_skills()`（TUI 的 `/reload`）显式重新扫描目录并整表替换缓存。

## 关键帧：一次技能调用

| 步骤 | 发生了什么 | 历史中的形态 |
| :--- | :--- | :--- |
| 会话创建 | 系统提示词包含技能目录 | `SYSTEM` 消息末尾有“## 可用技能”列表 |
| 模型决定使用 `ask-all` | 返回 `get_skill(skill_name="ask-all")` 工具调用 | `ASSISTANT(tool_calls)` |
| 引擎执行 | `AgentEngine.execute_tool()` 走技能入口分支 | `USER(tool_results)`，内容为 `Skill.to_prompt()` |
| 模型按手册行动 | 例如并发发出多个 `delegate` 调用（第 10 章） | 后续工具调用 |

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
