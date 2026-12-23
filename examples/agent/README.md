# Agent Engine 示例

该目录下的脚本用于演示 `AgentEngine` 与 `TaskAgent` 的核心能力：

- `run_minimal_offline.py`：零 API Key、零网络最小闭环示例（推荐第一课），在临时目录内演示 `Profile → AgentEngine → TaskAgent.stream()` 与自定义 `@tool`。
- `run_task_agent.py`：演示初始化 `AgentEngine`、创建 `Profile` 并结合本地与 MCP 工具对话。
- `run_agent_tool.py`：演示将子智能体封装为 `AgentTool` 供主智能体调用。
- `run_multi_model_subagent.py`：演示单引擎多 Gateway 注册表与并发只读 `subagent` 编排（`--offline` 免密钥运行离线并行演示；实网模式配合 `--model` 与运行目录 `skills/` 中的 `ask-all` / `dev-flow` 技能使用）。
- `run_fork_and_effort.py`：免密钥离线演示会话级 `reasoning_effort`、一等分支 `fork_agent()`、跨网关切换与 `PathPolicy` 路径安全边界。
