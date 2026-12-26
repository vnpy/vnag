"""演示 LocalManager 内置扁平核心工具调用、@tool 装饰器注册与 PathPolicy 工作目录边界。"""

from pathlib import Path
import tempfile
from typing import Any

from vnag.local import LocalManager, tool
from vnag.object import ToolOutput, ToolSchema


@tool(
    name="calc_sharpe",
    description="根据年化收益与波动率计算简化夏普比率",
    concurrency_safe=True,
)
def calc_sharpe(annual_return: float, volatility: float, risk_free: float = 0.02) -> str:
    """自定义只读本地工具示例（支持 Pydantic 自动校验与并发安全标记）。"""
    if volatility <= 0:
        raise ValueError("volatility 必须大于 0")
    sharpe: float = (annual_return - risk_free) / volatility
    return f"Sharpe = {sharpe:.2f}"


def _run_calls(
    manager: LocalManager,
    calls: tuple[tuple[str, dict[str, Any]], ...],
    *,
    preview_limit: int = 0,
) -> None:
    """顺序执行一组本地工具调用并打印结果。"""
    for tool_name, arguments in calls:
        print("-" * 30)
        raw: str | ToolOutput = manager.execute_tool(tool_name, arguments)
        result: str = raw.content if isinstance(raw, ToolOutput) else raw
        if preview_limit > 0 and len(result) > preview_limit:
            print(f"{tool_name} (前 {preview_limit} 字符): {result[:preview_limit]}...")
        else:
            print(f"{tool_name}: {result}")


def run_file_tools(manager: LocalManager) -> None:
    """演示文件与代码检索内置工具（限定在当前工作目录下的独立临时子目录，不覆盖用户文件）。"""
    with tempfile.TemporaryDirectory(prefix="_vnag_file_demo_", dir=Path.cwd()) as demo_dir:
        sample_file: str = str(Path(demo_dir) / "sample.txt")
        arguments = {"path": sample_file, "content": "Hello from local_tool!\nSecond line.\n"}
        print(manager.execute_tool("write", arguments))
        snapshot = manager.execute_tool("read", {"path": sample_file})
        if not isinstance(snapshot, str):
            raise TypeError("预期 read 返回文本")
        print(f"read: {snapshot}")
        version = snapshot.split("\n", 2)[1].removeprefix("version: ")
        _run_calls(
            manager,
            (
                ("glob", {"pattern": "*.txt", "path": demo_dir}),
                ("grep", {"pattern": "Hello from local_tool", "path": sample_file}),
                (
                    "edit",
                    {
                        "path": sample_file,
                        "old_string": "local_tool",
                        "new_string": "vnag",
                        "expected_version": version,
                    },
                ),
                ("read", {"path": sample_file}),
            ),
        )


def run_terminal_and_todo_tools(manager: LocalManager) -> None:
    """演示 run_shell 与 write_todos 内置工具。"""
    _run_calls(
        manager,
        (
            ("run_shell", {"command": "python --version"}),
            (
                "write_todos",
                {
                    "todos": [
                        {"content": "检查运行环境", "status": "completed"},
                        {"content": "验证核心工具面", "status": "in_progress"},
                        {"content": "输出汇总结论", "status": "pending"},
                    ]
                },
            ),
        ),
    )


def run_web_tools(manager: LocalManager) -> None:
    """演示 web_fetch 内置工具。"""
    _run_calls(
        manager,
        (
            ("web_fetch", {"url": "http://www.vnpy.com"}),
        ),
        preview_limit=120,
    )


def main() -> None:
    """列出并运行内置与自定义本地工具示例。"""
    manager = LocalManager()
    manager.register_tool(calc_sharpe)

    tools: list[ToolSchema] = manager.list_tools()
    print(f"本地工具总数：{len(tools)}")
    for schema in tools:
        print(f"  - {schema.name}: {schema.description}")

    print("\n自定义 @tool 执行结果：")
    print(manager.execute_tool(calc_sharpe.name, {"annual_return": 0.22, "volatility": 0.10}))

    print("\n" + "=" * 30 + "\n执行本地工具：")
    run_file_tools(manager)
    run_terminal_and_todo_tools(manager)
    run_web_tools(manager)


if __name__ == "__main__":
    main()
