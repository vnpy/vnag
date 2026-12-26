# 从离线闭环开始学习 VNAG

使用 Python 3.13 或更高版本，在 vnag 仓库根目录执行以下命令。第一课会打印工具开始、工具结束和答案 42。

```bash
python -m pip install -e .
python examples/agent/run_minimal_offline.py
```

## 离线零密钥可运行

下表中的命令都从仓库根目录执行。离线网关给出确定的回复，需要保存会话或文件的示例会自行清理临时目录。多模型脚本请保留 `--offline`。

| 学习路线 | 命令 | 观察点 |
| --- | --- | --- |
| 第一篇 · 第 1、2、5 章 | `python examples/agent/run_minimal_offline.py` | 从消息到工具回填，再到最终回答 |
| 第 3 章 | `python examples/gateway/run_gateway_offline.py` | 完整回复、增量帧和参数解析错误 |
| 第 4 章 | `python examples/tool/run_local_tool_offline.py` | 函数签名生成的 JSON Schema、并发标记和错误回传 |
| 第 6 章 | `python examples/agent/run_fork_and_effort.py` | 分支继承历史后切换网关和推理强度 |
| 第 7 章 | `python examples/agent/run_compaction_and_spill_offline.py` | 报告溢写、剪枝水位和滚动摘要 |
| 第二篇 · 第 8 章 | `python examples/agent/run_policy_and_approval_offline.py` | 路径硬拒绝、四档审批和交互回答 |
| 第 10 章 | `python examples/agent/run_multi_model_subagent.py --offline` | 两个只读子代理并行提供意见 |
| 第 10 章 | `python examples/agent/run_background_tasks_offline.py` | 主会话连续接单，后台任务按完成顺序分轮汇报 |
| 第三篇 · 第 11、12 章 | `python examples/cli/run_headless_cli_offline.py` | 回答、诊断和退出码分离 |
| 第 15 章 | `python examples/acp/run_acp_stdio_offline.py` | 从握手到收到最终响应 |

第 9 章的 MCP 服务需单独配置，见[工具示例](tool/README.md)。第 13 章的交互终端使用 Textual，安装 `python -m pip install -e ".[tui]"` 后可阅读 `vnag/tui/app.py`。第 14 章见[桌面示例](gui/README.md)。

第四篇第 16–18 章可回看分支和多模型示例，对照 `vnag/catalog.py` 的模型能力、`vnag/retry.py` 的重试判断与 `vnag/constant.py` 的事件表。用 `python -m pytest tests/test_minimal_offline_example.py tests/test_offline_examples.py` 复查离线示例，需先安装 pytest。

## 需 API Key 的实网示例

[网关](gateway/README.md)、[智能体](agent/README.md)和 [GUI](gui/README.md) 中的实网脚本会访问模型服务，可能产生费用。先检查脚本里的模型名和工具权限。配置文件优先从当前工作目录下已有的 `.vnag/` 读取，否则使用用户主目录下的 `.vnag/`。请勿提交配置。

另有[本地工具与 MCP 示例](tool/README.md)会访问网页或调用外部服务，不要求模型 API Key。
