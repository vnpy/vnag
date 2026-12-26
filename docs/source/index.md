# VNAG 文档

<p align="center">
    <img src="https://img.shields.io/badge/version-0.9.1-blueviolet.svg"/>
    <img src="https://img.shields.io/badge/platform-windows|linux|macos-yellow.svg"/>
    <img src="https://img.shields.io/badge/python-3.13+-blue.svg" />
    <img src="https://img.shields.io/github/license/vnpy/vnag.svg?color=orange"/>
</p>

**Your Agent, Your Data.**

VNAG（VeighNa Agent）是一个面向 Python 开发者的 Agent 开发框架。内核是纯同步的生成器主循环，13 家厂商网关共用一个 `BaseGateway` 抽象，工具就是带类型注解的普通 Python 函数。同一个内核外面套了四种外壳：无头 CLI、Textual 全屏终端、PySide6 桌面窗口和 ACP stdio 服务端。

这份文档写给**没有 Agent 开发经验**的 Python 或量化开发者。全书从一个不需要 API Key 的离线示例出发，沿着源码主干一章一章往下读，读完能说清一次 Agent 对话里每一步发生在哪个文件、哪个函数。

:::{note}
徽章显示的是当前源码 `vnag.__version__`。1.0 仍在开发中，正文描述的是开发分支的实际行为；从 0.9.1 升级请先读 [0.9 → 1.0 迁移指南](production/18_migration.md)。
:::

## 5 分钟跑通第一个 Agent

需要 Python 3.13 或更高版本。1.0 正式发布前，请从包含本书离线示例的开发分支源码目录运行。克隆后先确认当前分支包含 `examples/agent/run_minimal_offline.py`，再安装并运行：

```bash
git clone https://github.com/vnpy/vnag.git
cd vnag
python -m pip install -e .
python examples/agent/run_minimal_offline.py
```

脚本用一个离线演示网关模拟模型，你会看到“工具开始、工具结束、答案 42”三段输出。这个脚本就是第 1 章的主角。

想接真实模型、使用桌面或终端界面时，再按需安装可选依赖：

| 安装命令 | 用途 |
| :--- | :--- |
| `pip install -e .` | 核心框架、OpenAI 与 Completion 网关及 7 家兼容派生网关、内置工具、无头 CLI |
| `pip install -e ".[tui]"` | Textual 全屏终端（`vnag cli` / `vnag tui`） |
| `pip install -e ".[gui]"` | PySide6 桌面窗口（`vnag gui`）；旧写法 `.[ui]` 仍然有效 |
| `pip install -e ".[mcp]"` / `".[acp]"` | MCP 工具接入 / ACP stdio 服务端 |
| `pip install -e ".[gateways]"` | Anthropic、Bedrock、Gemini、Ollama 四个原生 SDK 网关 |
| `pip install -e ".[all]"` | 以上全部 |

## 阅读地图

全书分四篇十八章。第一篇全程不需要 API Key，是理解 Agent 原理的主线；后三篇可以按需跳读。

| 篇章 | 章节 | 一句话 |
| :--- | :--- | :--- |
| 第一篇 核心原理主线 | 第 1–7 章 | 离线闭环 → 数据契约 → 网关 → 工具 → ReAct 主循环 → 会话 → 上下文治理 |
| 第二篇 安全、扩展与多智体 | 第 8–10 章 | 路径边界与四档审批、MCP 与 Skills、Agent 即工具与并发子代理 |
| 第三篇 应用宿主层 | 第 11–15 章 | 宿主统一桥接模型，以及无头 CLI、TUI、GUI、ACP 四种外壳 |
| 第四篇 生产进阶与参考 | 第 16–18 章 | 多网关与推理签名、调试与离线测试、参考手册与迁移指南 |

```{toctree}
:maxdepth: 2
:caption: 第一篇 核心原理主线

core/index
```

```{toctree}
:maxdepth: 2
:caption: 第二篇 安全、扩展与多智体

extend/index
```

```{toctree}
:maxdepth: 2
:caption: 第三篇 应用宿主层

hosts/index
```

```{toctree}
:maxdepth: 2
:caption: 第四篇 生产进阶与参考

production/index
```

```{toctree}
:maxdepth: 1
:caption: 参考

api/index
changelog
contributing
```

## 更多资源

- [GitHub 仓库](https://github.com/vnpy/vnag)
- [问题反馈](https://github.com/vnpy/vnag/issues)
- [VeighNa 社区](https://www.vnpy.com)
