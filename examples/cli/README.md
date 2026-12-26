# 第 11–12 章 · 无头 CLI 宿主

## 离线零密钥可运行

在仓库根目录执行 `python examples/cli/run_headless_cli_offline.py`。示例用 `vnag/cli/runner.py` 的 `create_headless_approve` 构造审批回调，再由 `run_headless_agent` 消费增量帧。

- stdout 只有两行回答。用管道处理正文时，工具进度和每轮退出码仍从 stderr 输出。
- 默认的 `read_only` 拒绝写入，`auto_edits` 允许在绑定工作区内保存笔记。临时文件退出时清理。
- 两轮均能回答，故退出码均为 0。判断编辑是否成功还需查看工具结果和文件状态。

接入实网时，`vnag --task` 会按配置启动模型服务，需另备相应凭据。
