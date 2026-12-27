# 智能体与会话

## 离线零密钥可运行

在仓库根目录运行以下命令。每个脚本都使用临时目录。

```bash
python examples/agent/run_minimal_offline.py
python examples/agent/run_fork_and_effort.py
python examples/agent/run_compaction_and_spill_offline.py
python examples/agent/run_policy_and_approval_offline.py
python examples/agent/run_multi_model_subagent.py --offline
python examples/agent/run_background_tasks_offline.py
```

- 第 1、2、5 章沿着 `add_numbers` 看工具调用和结果如何配对，再读 `vnag/agent.py` 的 `TaskAgent.stream`。
- 第 6 章对照主分支和子分支的模型名、推理强度及历史条数。
- 第 7 章先看报告原文的只读路径，再观察首份报告触发溢出剪枝与后续两轮滚动摘要。会话历史保留每轮消息和工具预览，完整报告另存于会话目录。摘要更新后，对照 `offset` 和网关实际收到的消息数。
- 第 8 章先检查 `vnag/policy.py` 的路径边界。四种模式下都能回答 `ask_user`，示例在需要人工审批时选择拒绝写入。
- 第 10 章先用 `list_models` 查询两个网关的模型，再看主智能体如何汇总并发的 `delegate` 结果。加上 `--show-progress` 可在 stderr 查看各子任务的开始与完成。
- 在后台任务示例中，从 `main()` 看 A 读完后暂停，B 先汇报，再看 `delegate(background=True)` 如何立即返回任务编号，以及宿主如何通过 `report_task()` 另开一轮汇报。

## 需 API Key 的实网示例

准备 `.vnag/connect_openai.json`，按服务商修改模型名。建议在独立测试工作区运行，并先检查允许调用的工具。

- `python examples/agent/run_task_agent.py` 会列出模型、配置和会话，允许执行 Shell 命令。文件系统 MCP 工具还需配置 `.vnag/mcp_config.json`。
- `python examples/agent/run_agent_tool.py` 将翻译助手注册为 `agent_translator`，供主智能体调用。
- `python examples/agent/run_multi_model_subagent.py --model 模型名` 用支持工具调用的主模型向其他模型发起只读咨询。请将所需技能放入工作目录的 `skills/`，可另配 `connect_deepseek.json` 注册第二个网关。
