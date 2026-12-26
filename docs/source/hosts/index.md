# 第三篇 应用宿主层

前两篇讲的是内核：`AgentEngine` 加 `TaskAgent`。用户实际接触的是包在内核外面的“宿主”：一个命令行进程、一个终端界面、一个桌面窗口，或者一个被编辑器调用的 ACP 服务端。四种宿主共用同一个内核，彼此正交，没有谁依赖谁。

| 宿主 | 入口命令 | 依赖 | 章节 |
| :--- | :--- | :--- | :--- |
| 无头 CLI | `vnag cli --task "..."`、`vnag --task "..."`、管道输入 | 仅标准库 | 第 12 章（必读） |
| 全屏 TUI | `vnag cli`、`vnag tui` | `vnag[tui]`（Textual） | 第 13 章（选读） |
| 桌面 GUI | `vnag gui`（兼容 `vnag ui`）、`python -m vnag` | `vnag[gui]`（PySide6） | 第 14 章（选读） |
| ACP 服务端 | `vnag acp`、`vnag-acp` | `vnag[acp]` | 第 15 章（选读） |

先读第 11 章的统一桥接模型，再读第 12 章这个最小的完整宿主；之后按需要挑读其余三章。

```{toctree}
:maxdepth: 1

11_host_bridge
12_headless_cli
13_tui
14_gui
15_acp
```
