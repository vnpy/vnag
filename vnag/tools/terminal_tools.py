"""终端与系统级工具函数，支持显式 argv、PathPolicy 工作目录校验与进程树超时强杀。"""

from contextlib import suppress
import locale
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import IO, Any, Final

from vnag.local import LocalTool
from vnag.object import ToolError
from vnag.path_policy import PathPolicy, resolve_path_policy
from vnag.tools.spill import get_active_spill_dir, save_spill_text, slice_utf8_tail

_SENSITIVE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE)",
    re.IGNORECASE,
)

_MAX_OUTPUT_DEFAULT: Final[int] = 50_000
_MIN_CHANNEL_CAPTURE_BYTES: Final[int] = 2 * 1024 * 1024


class _TailPipeCapture:
    """线程安全的单管道有界尾部字节收集器，允许主线程在读线程未退出时无阻塞读取快照。"""

    def __init__(self, max_buffer_bytes: int) -> None:
        self._max_bytes: int = max_buffer_bytes
        self._buf: bytearray = bytearray()
        self._dropped: bool = False
        self._lock: threading.Lock = threading.Lock()

    def append(self, chunk: bytes) -> None:
        """追加最新字节块并在超过缓冲上限时滑动丢弃最旧头部。"""
        with self._lock:
            self._buf.extend(chunk)
            if len(self._buf) > self._max_bytes:
                del self._buf[: len(self._buf) - self._max_bytes]
                self._dropped = True

    def snapshot(self) -> tuple[bytes, bool]:
        """无阻塞返回当前已捕获尾部字节快照与是否发生过环形丢弃。"""
        with self._lock:
            return bytes(self._buf), self._dropped


def _get_shell_encoding() -> str:
    """根据平台返回 shell 输出最可能的兜底编码。"""
    if platform.system() == "Windows":
        return locale.getpreferredencoding(False)
    return "utf-8"


def _decode_shell_bytes(raw: bytes) -> str:
    """优先按 UTF-8 严格解码子进程输出，失败时回退平台编码并规范化换行。"""
    if not raw:
        return ""
    try:
        text: str = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode(_get_shell_encoding(), errors="replace")
    return text.replace("\r\n", "\n")


def _mask_value(value: str) -> str:
    """对敏感变量值脱敏：保留前 4 后 4 字符，中间用 **** 替代。"""
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}****{value[-4:]}"


def _resolve_shell_argv(command: str) -> list[str]:
    """按当前操作系统构造不依赖 shell=True 的显式可执行程序 argv 向量。"""
    if sys.platform == "win32":
        executable: str = (
            shutil.which("pwsh")
            or shutil.which("powershell")
            or "powershell"
        )
        return [
            executable,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command,
        ]

    executable = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
    return [executable, "-c", command]


def _drain_pipe(pipe: IO[bytes] | None, capture: _TailPipeCapture) -> None:
    """在后台 daemon 线程持续单次非凑整读取管道直至 EOF，确保超时前输出即时入缓冲。"""
    if pipe is None:
        return
    read_once = getattr(pipe, "read1", pipe.read)
    try:
        while True:
            chunk: bytes = read_once(65_536)
            if not chunk:
                break
            capture.append(chunk)
    except (OSError, ValueError):
        pass
    finally:
        with suppress(OSError):
            pipe.close()


def _posix_group_alive(pgid: int) -> bool:
    """探测 POSIX 进程组中是否仍有存活进程。"""
    if sys.platform == "win32":
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _signal_posix_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    """向 POSIX 进程组发送指定信号；权限受限时降级针对主进程发信号。"""
    if sys.platform == "win32":
        return
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        if proc.poll() is None:
            with suppress(OSError):
                if sig == signal.SIGKILL:
                    proc.kill()
                else:
                    proc.terminate()


def _terminate_process_tree(
    proc: subprocess.Popen[bytes],
    *,
    grace_seconds: float = 0.5,
) -> None:
    """跨平台终止子进程及其派生的整棵进程树并尽力回收进程句柄。"""
    pid: int = proc.pid
    if sys.platform == "win32":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        if proc.poll() is None:
            with suppress(OSError):
                proc.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        return

    _signal_posix_group(proc, signal.SIGTERM)

    deadline: float = time.monotonic() + max(0.05, grace_seconds)
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _posix_group_alive(pid):
            return
        time.sleep(0.05)

    if _posix_group_alive(pid):
        _signal_posix_group(proc, signal.SIGKILL)

    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=5)


def _append_line(body: str, suffix: str) -> str:
    """将状态尾标或提示行衔接在主体文本之后，避免空主体产生前导空行。"""
    if not body:
        return suffix
    sep: str = "" if body.endswith("\n") else "\n"
    return f"{body}{sep}{suffix}"


def _combine_streams(stdout: str, stderr: str) -> str:
    """按 stdout 在前、单个 [stderr] 区块在后的约定合并输出文本。"""
    if not stderr:
        return stdout
    return _append_line(stdout, f"[stderr]\n{stderr}")


def _format_tail_output(
    combined: str,
    *,
    max_output: int,
    ring_dropped: bool,
) -> str:
    """按 UTF-8 字节上限保留尾部截断；超限时按需落盘会话 spill_dir 并附加诚实提示。"""
    tail, truncated = slice_utf8_tail(combined, max_output)
    notices: list[str] = []

    if truncated:
        spilled_path: Path | None = None
        spill_dir: Path | None = get_active_spill_dir()
        if spill_dir is not None:
            with suppress(OSError):
                spilled_path, _ = save_spill_text(
                    spill_dir, "run-shell.txt", combined
                )
        if spilled_path is not None:
            label: str = (
                "captured tail saved at" if ring_dropped else "full output"
            )
            notices.append(f"[output truncated to tail; {label}: {spilled_path}]")
        else:
            notices.append(
                f"[output truncated to tail; kept last {max_output} bytes]"
            )

    if ring_dropped:
        notices.append("[earlier output exceeded memory capture buffer and was dropped]")

    if not notices:
        return tail
    return _append_line(tail, "\n".join(notices))


def _join_readers_until(
    threads: tuple[threading.Thread, ...],
    deadline: float,
) -> bool:
    """在统一截止时间内等待管道读线程收敛，全部退出返回 True。"""
    for thread in threads:
        remaining: float = deadline - time.monotonic()
        if remaining > 0:
            thread.join(timeout=remaining)
    return all(not thread.is_alive() for thread in threads)


def run_shell(
    command: str,
    cwd: str = "",
    timeout: int = 300,
    max_output: int = _MAX_OUTPUT_DEFAULT,
) -> str:
    """
    在工作区目录中执行 Shell 命令，返回尾部输出与末尾退出码 `[exit code: N]`。

    适用于构建、测试、运行脚本、环境检查与启动服务；文件读写、检索与编辑请优先使用专用文件工具。
    以宿主权限直接执行，无系统沙箱，仅运行可信命令。非零退出码正常返回而非工具异常；超时会终止进程树并
    返回已捕获输出。启动常驻后台服务时请重定向标准输入输出（如 `</dev/null >/tmp/out.log 2>&1 &`），
    避免子进程占管道而在命令结束后被清理。
    """
    # 参数校验与 PathPolicy 工作目录写入边界检查
    if not command or not command.strip():
        raise ToolError("command 不能为空。")
    if isinstance(timeout, bool) or timeout <= 0:
        raise ToolError("timeout 必须为大于 0 的整数。")
    if isinstance(max_output, bool) or max_output <= 0:
        raise ToolError("max_output 必须为大于 0 的整数。")

    policy: PathPolicy = resolve_path_policy()
    workdir: Path = policy.resolve(cwd or ".", "write")
    if not workdir.exists():
        raise ToolError(f"工作目录 '{workdir}' 不存在。")
    if not workdir.is_dir():
        raise ToolError(f"路径 '{workdir}' 不是一个目录。")

    # 启动独立进程组并拉起双后台线程并发排空 stdout/stderr 管道
    argv: list[str] = _resolve_shell_argv(command)
    popen_kwargs: dict[str, Any] = {
        "cwd": str(workdir),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc: subprocess.Popen[bytes] = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        raise ToolError(f"启动命令失败 ({argv[0]}): {exc}") from exc

    capture_cap: int = max(max_output * 4, _MIN_CHANNEL_CAPTURE_BYTES)
    stdout_cap: _TailPipeCapture = _TailPipeCapture(capture_cap)
    stderr_cap: _TailPipeCapture = _TailPipeCapture(capture_cap)
    t_out = threading.Thread(
        target=_drain_pipe, args=(proc.stdout, stdout_cap), daemon=True
    )
    t_err = threading.Thread(
        target=_drain_pipe, args=(proc.stderr, stderr_cap), daemon=True
    )
    t_out.start()
    t_err.start()
    readers: tuple[threading.Thread, threading.Thread] = (t_out, t_err)

    # 统一 deadline 下等待退出与管道收敛；超时或派生子进程占管道时强杀进程树
    deadline: float = time.monotonic() + timeout
    timed_out: bool = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)
    except BaseException:
        _terminate_process_tree(proc)
        raise

    bg_pipe_notice: str = ""
    if timed_out:
        # 强杀后仅短暂等待读线程收敛，不向仍阻塞读取的 BufferedReader 同步调用 close()
        _join_readers_until(readers, time.monotonic() + 0.5)
    else:
        # 主进程已退出但派生后台子进程仍占管道时，受同一 timeout 预算约束并清理进程组
        drain_deadline: float = min(deadline, time.monotonic() + 1.0)
        if not _join_readers_until(readers, drain_deadline):
            _terminate_process_tree(proc)
            pipes_closed: bool = _join_readers_until(readers, time.monotonic() + 0.5)
            if pipes_closed:
                bg_pipe_notice = (
                    "[terminated lingering background processes still holding stdout/stderr pipes; "
                    "to keep a background service running, redirect stdio (e.g., </dev/null >/tmp/out.log 2>&1 &)]"
                )
            else:
                bg_pipe_notice = (
                    "[attempted to terminate lingering background processes holding stdout/stderr pipes, "
                    "but pipes remained open; to keep a background service running, redirect stdio "
                    "(e.g., </dev/null >/tmp/out.log 2>&1 &)]"
                )

    # 读取尾部快照、按 max_output 截尾落盘并正交追加状态尾标
    stdout_raw, stdout_dropped = stdout_cap.snapshot()
    stderr_raw, stderr_dropped = stderr_cap.snapshot()
    combined: str = _combine_streams(
        _decode_shell_bytes(stdout_raw),
        _decode_shell_bytes(stderr_raw),
    )
    body: str = _format_tail_output(
        combined,
        max_output=max_output,
        ring_dropped=stdout_dropped or stderr_dropped,
    )

    if timed_out:
        return _append_line(
            body,
            f"[timed out after {timeout}s; process tree terminated]",
        )

    if bg_pipe_notice:
        body = _append_line(body, bg_pipe_notice)

    exit_code: int = 0 if proc.returncode is None else proc.returncode
    exit_marker: str = f"[exit code: {exit_code}]"
    return _append_line(body or "(no output)", exit_marker)


def get_system_info() -> str:
    """
    获取当前操作系统的基础信息。

    返回 OS 类型及版本、CPU 架构、Python 版本和当前工作目录。
    Agent 可据此判断应使用 Windows 还是 Linux/macOS 风格的命令。
    """
    info_lines: list[str] = [
        f"OS: {platform.system()} {platform.release()} ({platform.version()})",
        f"Architecture: {platform.machine()}",
        f"Python: {sys.version}",
        f"Python executable: {sys.executable}",
        f"Current working directory: {os.getcwd()}",
    ]
    return "\n".join(info_lines)


def get_env_variable(name: str) -> str:
    """
    读取指定的系统环境变量的值。

    比 run_shell 更可靠，无跨平台差异。对名称中包含 KEY、SECRET、TOKEN、PASSWORD
    等敏感词的变量自动脱敏显示（仅保留前 4 和后 4 字符）。
    """
    value: str | None = os.environ.get(name)
    if value is None:
        return f"环境变量 '{name}' 未设置。"

    if _SENSITIVE_PATTERN.search(name):
        return f"{name}={_mask_value(value)}"

    return f"{name}={value}"


def which_command(command: str) -> str:
    """
    查找可执行程序的完整路径。

    跨平台兼容，无需区分 where (Windows) 和 which (Linux/macOS)。
    """
    path: str | None = shutil.which(command)
    if path is None:
        return f"未找到可执行程序: '{command}'"
    return f"{command}: {path}"


# 注册工具
run_shell_tool: LocalTool = LocalTool(run_shell)

get_system_info_tool: LocalTool = LocalTool(get_system_info, concurrency_safe=True)

get_env_variable_tool: LocalTool = LocalTool(get_env_variable, concurrency_safe=True)

which_command_tool: LocalTool = LocalTool(which_command, concurrency_safe=True)
