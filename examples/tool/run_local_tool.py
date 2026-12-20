"""演示 LocalManager 内置工具调用、@tool 装饰器注册与 PathPolicy 工作目录边界。"""

from pathlib import Path
import tempfile
from typing import Any

from vnag.local import LocalManager, tool
from vnag.object import ToolSchema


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
        result: str = manager.execute_tool(tool_name, arguments)
        if preview_limit > 0 and len(result) > preview_limit:
            print(f"{tool_name} (前 {preview_limit} 字符): {result[:preview_limit]}...")
        else:
            print(f"{tool_name}: {result}")


def run_datetime_tools(manager: LocalManager) -> None:
    """演示 datetime_tools 内置工具。"""
    _run_calls(
        manager,
        (
            ("datetime-tools_current-date", {}),
            ("datetime-tools_current-time", {}),
            ("datetime-tools_current-datetime", {}),
            ("datetime-tools_day-of-week", {}),
        ),
    )


def run_file_tools(manager: LocalManager) -> None:
    """演示 file_tools 内置工具（限定在当前工作目录下的独立临时子目录，不覆盖用户文件）。"""
    with tempfile.TemporaryDirectory(prefix="_vnag_file_demo_", dir=Path.cwd()) as demo_dir:
        sample_file: str = str(Path(demo_dir) / "sample.txt")
        _run_calls(
            manager,
            (
                ("file-tools_list-directory", {"path": demo_dir}),
                (
                    "file-tools_write-file",
                    {"path": sample_file, "content": "Hello from local_tool!\nSecond line.\n"},
                ),
                ("file-tools_read", {"path": sample_file}),
                ("file-tools_glob", {"pattern": "*.txt", "path": demo_dir}),
                ("file-tools_grep", {"pattern": "Hello from local_tool", "path": sample_file}),
                (
                    "file-tools_edit",
                    {"path": sample_file, "old_string": "local_tool", "new_string": "vnag"},
                ),
                ("file-tools_read", {"path": sample_file}),
                ("file-tools_delete-file", {"path": sample_file}),
            ),
        )


def run_network_tools(manager: LocalManager) -> None:
    """演示 network_tools 内置工具。"""
    _run_calls(
        manager,
        (
            ("network-tools_get-local-ip", {}),
            ("network-tools_get-mac-address", {}),
            ("network-tools_ping", {"host": "www.baidu.com"}),
            ("network-tools_telnet", {"host": "www.baidu.com", "port": 80}),
            ("network-tools_get-public-ip", {}),
        ),
    )


def run_web_tools(manager: LocalManager) -> None:
    """演示 web_tools 内置工具。"""
    _run_calls(
        manager,
        (
            ("web-tools_fetch-html", {"url": "http://www.vnpy.com"}),
            ("web-tools_fetch-json", {"url": "https://api.vnpy.com/ip"}),
            ("web-tools_check-link", {"url": "http://www.vnpy.com"}),
        ),
        preview_limit=120,
    )


def run_code_tools(manager: LocalManager) -> None:
    """演示 code_tools 内置工具（脚本写入独立临时子目录，不覆盖工作区已有文件）。"""
    _run_calls(
        manager,
        (("code-tools_execute-code", {"code": 'print("Hello VNAG!")'}),),
    )

    with tempfile.TemporaryDirectory(prefix="_vnag_code_demo_", dir=Path.cwd()) as demo_dir:
        test_code_path: str = str(Path(demo_dir) / "demo_script.py")
        _run_calls(
            manager,
            (
                (
                    "file-tools_write-file",
                    {"path": test_code_path, "content": 'print("Hello from VNAG file!")\n'},
                ),
                ("code-tools_execute-file", {"path": test_code_path}),
                ("file-tools_delete-file", {"path": test_code_path}),
            ),
        )


def main() -> None:
    """列出并运行内置与自定义本地工具示例。"""
    manager = LocalManager()
    manager.register_tool(calc_sharpe)

    tools: list[ToolSchema] = manager.list_tools()
    print(f"本地工具总数：{len(tools)}")
    for schema in tools[:10]:
        print(f"  - {schema.name}: {schema.description}")

    print("\n自定义 @tool 执行结果：")
    print(manager.execute_tool(calc_sharpe.name, {"annual_return": 0.22, "volatility": 0.10}))

    print("\n" + "=" * 30 + "\n执行本地工具：")
    run_datetime_tools(manager)
    run_file_tools(manager)
    run_network_tools(manager)
    run_web_tools(manager)
    run_code_tools(manager)


if __name__ == "__main__":
    main()
