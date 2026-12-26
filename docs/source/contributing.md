# 贡献指南

我们欢迎所有形式的贡献！无论是 Bug 报告、功能建议、文档修正还是代码贡献。

## 开始之前

1. **阅读文档**：先读第一篇，了解核心主线与设计取舍。
2. **查看 Issue**：检查是否有相关的讨论或已知问题。
3. **创建 Issue**：对于新功能或重大更改，先创建 Issue 讨论。

## 开发流程

### 1. Fork 并克隆

点击 GitHub 页面右上角的 Fork 按钮，然后克隆到本地。日常开发基于 `dev` 分支，`main` 用于发布与文档部署。

```bash
git clone https://github.com/your-username/vnag.git
cd vnag
git checkout dev
```

### 2. 创建虚拟环境并安装依赖

需要 Python 3.13 或更高版本。

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -e ".[all]"
pip install ruff mypy complexipy pytest pytest-qt
```

### 3. 创建功能分支

```bash
git checkout -b feature/amazing-feature
```

### 4. 进行开发

编写代码、添加离线测试、同步更新文档与示例。改动 `TaskAgent.stream()` 的阶段注释、内置工具或公开接口时，请同时检查对应章节的 `literalinclude` 切片和第 18 章参考表。

### 5. 本地检查

与 GitHub Actions 保持一致：

```bash
ruff check .            # 风格与规范
complexipy              # 认知复杂度快照
mypy vnag               # 类型检查
python -m pytest        # 离线测试，默认零网络、零费用

# 修改了文档或 docstring 时
pip install -r docs/requirements.txt
sphinx-build -b html -W --keep-going docs/source docs/build/html
```

文档构建开启了 `-W`，任何警告都会导致失败。

### 6. 提交更改

提交说明沿用仓库既有风格：以 `[Add]`（新增）、`[Mod]`（修改）或 `[Fix]`（修复）开头，后接简体中文简述，只写本次改动本身。升版使用 `[Mod] 更新版本号到<版本号>`。

```bash
git add <改动的文件>
git commit -m "[Fix] 修复 MCP 重连后工具快照未刷新"
```

### 7. 推送并创建 Pull Request

```bash
git push origin feature/amazing-feature
```

在 GitHub 上向 `dev` 分支创建 PR，说明改动内容、动机、验证方式与关联 Issue。

## 代码规范

### Python 风格

- 最低支持 **Python 3.13**，使用内置泛型（`list[T]`、`dict[K, V]`）与联合类型（`X | Y`）。
- 遵循 PEP 8，以 `pyproject.toml` 中的 `ruff` 与 `mypy` 配置为准。
- 公开接口使用完整清晰的类型注解，命名使用完整英文单词。

```python
def example_function(param1: str, param2: int = 10) -> str:
    """按指定前缀格式化计数值。"""
    return f"{param1}: {param2}"
```

### 文档字符串

使用简体中文的 Google 风格 docstring：单句可写在一行，多行时起止 `"""` 各自独立成行。类型注解已表达清楚的参数与返回值无需重复罗列，重点说明职责、边界条件与不变量。

```python
class ExampleClass:
    """示例类：说明职责与生命周期边界。"""

    def method(self, arg: str) -> bool:
        """
        执行校验并返回结果。

        当输入为空白字符串时抛出 ValueError。
        """
        if not arg.strip():
            raise ValueError("arg 不能为空")
        return True
```

docstring 会被 Sphinx 作为 reStructuredText 解析。行内代码的反引号后面紧跟全角括号会产生构建警告，可改用逗号或在括号前补充文字。

:::{note}
未显式传入 `description=` 的 `@tool` / `LocalTool` 函数，其 docstring 会直接作为发给大模型的工具描述。内置工具的名称与 docstring 属于模型可见契约，修改前请确认影响。
:::

## PR 检查清单

- [ ] `ruff check .`、`complexipy`、`mypy vnag` 通过
- [ ] `python -m pytest` 通过，新行为有对应的离线测试
- [ ] 改动文档或 docstring 时，`sphinx-build -W` 零警告
- [ ] 相关章节、示例与 `changelog.md` 已同步

## 问题反馈

### 报告 Bug

在 [GitHub Issues](https://github.com/vnpy/vnag/issues) 提交 Bug 报告，包含：

1. **问题描述**：清晰描述问题
2. **复现步骤**：如何复现问题，最好附一个离线网关复现脚本
3. **预期行为**与**实际行为**
4. **环境信息**：Python 版本、VNAG 版本或提交号、操作系统

请勿在 Issue 中粘贴 `connect_*.json` 内容、API Key 或包含敏感信息的日志。

### 功能建议

提交功能建议时，说明想要的功能、使用场景，以及可能的实现思路。

## 联系方式

- GitHub Issues: https://github.com/vnpy/vnag/issues
- 邮箱: contact@mail.vnpy.com

## 致谢

感谢所有贡献者的付出！
