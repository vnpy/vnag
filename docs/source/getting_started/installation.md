# 安装指南

本文档将指导您完成 VNAG 的安装过程。

## 系统要求

- **Python**: 3.13 及以上版本
- **操作系统**: Windows、Linux 或 macOS
- **Node.js**: 如需使用基于 `npx` 的 MCP 工具，请安装 Node.js LTS 版本

## 安装步骤

### 1. 克隆项目

```bash
git clone https://github.com/vnpy/vnag.git
cd vnag
```

### 2. 创建虚拟环境（推荐）

为了保持项目依赖的隔离，强烈建议您使用 Python 虚拟环境。

::::{tab-set}

:::{tab-item} Windows
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
.\venv\Scripts\activate
```
:::

:::{tab-item} macOS/Linux
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
source venv/bin/activate
```
:::

::::

### 3. 安装依赖

```bash
# 仅安装核心框架与 OpenAI 兼容网关
pip install -e .

# 按需安装功能扩展（如 GUI + CLI + MCP）
pip install -e ".[ui,tui,mcp]"
```

## 验证安装

安装完成后，您可以通过以下命令验证：

```bash
python -c "import vnag; print(vnag.__version__)"
```

如果输出当前版本号，则表示安装成功。

## 可选依赖

VNAG 按功能拆分了可选依赖组（extras），您可以按需组合安装：

| 依赖组 | 安装命令 | 包含能力 |
|---|---|---|
| `ui` | `pip install -e ".[ui]"` | PySide6 桌面图形界面（`PySide6`、`PySide6-Addons`、`QDarkStyle`） |
| `tui` | `pip install -e ".[tui]"` | Textual 现代全屏终端交互界面（无头 `--task` / 管道模式零额外依赖） |
| `mcp` | `pip install -e ".[mcp]"` | 官方 `mcp>=1.24` SDK 远程工具支持 |
| `gateways` | `pip install -e ".[gateways]"` | Anthropic、Bedrock、Gemini、Ollama 厂商 SDK（也可单独安装对应子项） |
| `all` | `pip install -e ".[all]"` | 以上全部可选依赖 |

### MCP 工具

MCP 工具通过 `npx` 命令执行，需要安装 [Node.js](https://nodejs.org/)：

1. 下载并安装 Node.js LTS 版本
2. 验证安装：`npx --version`

## 常见问题

### ModuleNotFoundError: No module named 'vnag'

请确保您已经：
1. 在项目根目录下执行安装命令
2. 已激活虚拟环境
3. 使用 `pip install -e .` 而不是直接运行脚本

### pip 安装速度慢

可以使用国内镜像源：

```bash
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 下一步

安装完成后，请继续阅读 [快速开始](quickstart.md) 来运行您的第一个 Agent。

