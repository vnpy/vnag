"""本地 Python 代码与脚本执行工具，统一退出码标记、超时报错与 PathPolicy 读边界校验。"""

import locale
from pathlib import Path
import platform
import subprocess
import sys

from vnag.local import LocalTool
from vnag.object import ToolError
from vnag.path_policy import PathPolicy, resolve_path_policy
from vnag.tools._patch import ensure_regular_file


def _decode_output(raw: bytes) -> str:
    """优先按 UTF-8 解码子进程字节流，失败时回退平台编码并规范化换行。"""
    if not raw:
        return ""
    try:
        text: str = raw.decode("utf-8")
    except UnicodeDecodeError:
        fallback: str = (
            locale.getpreferredencoding(False)
            if platform.system() == "Windows"
            else "utf-8"
        )
        text = raw.decode(fallback, errors="replace")
    return text.replace("\r\n", "\n")


def _validate_timeout(timeout: int) -> None:
    """校验执行超时为正整数，拒绝布尔值、非整数与非正数。"""
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ToolError("timeout 必须为大于 0 的整数。")


def _run_python(args: list[str], timeout: int, *, cwd: Path) -> str:
    """使用当前 VNAG 自身的 Python 解释器运行子进程并统一格式化输出与退出码。"""
    try:
        process: subprocess.CompletedProcess[bytes] = subprocess.run(
            [sys.executable, *args],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"Python 执行超时（超过 {timeout} 秒）。") from exc
    except OSError as exc:
        raise ToolError(f"启动 Python 进程失败: {exc}") from exc

    stdout: str = _decode_output(process.stdout)
    stderr: str = _decode_output(process.stderr)

    parts: list[str] = []
    if stdout:
        parts.append(stdout.rstrip("\n"))
    if stderr:
        parts.append(f"[stderr]\n{stderr.rstrip('\n')}")

    body: str = "\n".join(parts) if parts else "(no output)"
    return f"{body}\n[exit code: {process.returncode}]"


def execute_file(path: str, timeout: int = 30) -> str:
    """
    使用当前 VNAG 自身的 Python 解释器（`sys.executable`）在独立子进程中执行工作区内的 Python 文件。

    入口路径受工作区只读边界校验，拒绝越界路径、越界符号链接与凭据文件；以宿主权限直接执行，无系统沙箱，
    仅运行可信文件。正常结束时在末尾追加 `[exit code: N]`（非零退出码正常返回）；文件不存在、路径非法、
    超时（默认 30 秒）或进程启动失败时抛出工具错误。
    """
    _validate_timeout(timeout)
    policy: PathPolicy = resolve_path_policy()
    file_path: Path = policy.resolve(path, "read")
    ensure_regular_file(file_path, path)
    return _run_python([str(file_path)], timeout, cwd=policy.cwd)


def execute_code(code: str, timeout: int = 30) -> str:
    """
    使用当前 VNAG 自身的 Python 解释器（`sys.executable`）在独立子进程中执行 Python 代码字符串。

    适用于轻量脚本计算与数据处理；以宿主权限直接执行，无系统沙箱，仅运行可信代码。正常结束时在末尾追加
    `[exit code: N]`（非零退出码正常返回）；超时（默认 30 秒）或启动失败时抛出工具错误。若需项目虚拟环境、
    Shell 管道或长耗时构建测试，请使用 `terminal-tools_run-shell`。
    """
    _validate_timeout(timeout)
    policy: PathPolicy = resolve_path_policy()
    return _run_python(["-c", code], timeout, cwd=policy.cwd)


# 注册工具
execute_file_tool: LocalTool = LocalTool(execute_file)

execute_code_tool: LocalTool = LocalTool(execute_code)
