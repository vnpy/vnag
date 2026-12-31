"""终端执行工具函数，支持显式 argv、PathPolicy 工作目录校验与进程树超时强杀。"""

from contextlib import suppress
import locale
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import IO, Any, Final

from ..interaction import get_cancel_check
from ..local import LocalTool
from ..object import ToolError
from ..policy import PathPolicy, resolve_path_policy
from ..spill import get_active_spill_dir, save_spill_text, slice_utf8_tail

# 输出截断与后台环形缓冲上限
_MAX_OUTPUT_DEFAULT: Final[int] = 50_000  # 单位：字节
_MIN_CAPTURE_BYTES: Final[int] = 2 * 1024 * 1024  # 单位：字节（2 MiB）
_STDERR_MARKER: Final[str] = "[stderr]"  # 来源标记与分隔换行计入输出预算

# 后台进程残留占管道时的恢复指引
_BACKGROUND_STDIO_HINT: Final[str] = (
    "to keep a background service running, redirect stdio (e.g., </dev/null >/tmp/out.log 2>&1 &)"
)

# 注入子进程的非交互默认环境变量，避免分页器或进度条阻塞管道
_NON_INTERACTIVE_ENV: Final[dict[str, str]] = {
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "MANPAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
}


def _build_shell_env() -> dict[str, str]:
    """构造子进程环境变量副本，注入非交互默认值且不修改父进程环境。"""
    env: dict[str, str] = os.environ.copy()
    env.update(_NON_INTERACTIVE_ENV)
    return env


class _TailPipeCapture:
    """线程安全的单管道有界尾部字节收集器，允许主线程在读线程未退出时无阻塞读取快照。"""

    def __init__(self, max_buffer_bytes: int) -> None:
        """初始化尾部缓冲上限与同步锁。"""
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
    # 优先使用 read1 单次底层读，避免 BufferedReader.read(n) 为凑满缓冲区而阻塞并丢失超时前的已产出输出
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
    # Windows：通过 taskkill /T 强制终止整棵进程树，失败时降级 kill 主进程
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

    # POSIX：向独立进程组先发 SIGTERM 优雅退出，宽限期后仍存活再发 SIGKILL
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

    separator: str = "\n" if stdout and not stdout.endswith("\n") else ""
    return "".join((stdout, separator, _STDERR_MARKER, "\n", stderr))


def _stream_tail(text: str, budget: int) -> str:
    """UTF-8 每个字符至少占一字节，只编码可能进入预览的后缀。"""
    tail, _ = slice_utf8_tail(text[-budget:], budget)
    return tail


def _select_output_tail(stdout: str, stderr: str, max_output: int) -> tuple[str, bool]:
    """在同一字节预算内截取两条流的尾部，返回预览及是否发生截断。"""
    if not stderr:
        tail: str = _stream_tail(stdout, max_output)
        return tail, len(tail) < len(stdout)

    # 预算不足时只显示完整标记，连标记都放不下时省略正文。
    if max_output < len(_STDERR_MARKER):
        return "", True

    available: int = max_output - len(_STDERR_MARKER) - 1
    stderr_min: int = len(stderr[-1].encode())
    if available < stderr_min:
        return _STDERR_MARKER, True

    # 两条流尽量各留一个完整字符，无法兼顾时优先 stderr。
    separator_bytes: int = int(bool(stdout) and not stdout.endswith("\n"))
    budget: int = available - separator_bytes
    stdout_min: int = len(stdout[-1:].encode())
    if not stdout or budget < stdout_min + stderr_min:
        stderr_tail: str = _stream_tail(stderr, available)
        return _combine_streams("", stderr_tail), bool(stdout) or len(stderr_tail) < len(stderr)

    # 先平分正文预算，再将短流和字符边界省下的字节让给另一条流。
    stderr_budget: int = min(max((budget + 1) // 2, stderr_min), budget - stdout_min)
    stderr_tail = _stream_tail(stderr, stderr_budget)
    stdout_tail: str = _stream_tail(stdout, budget - len(stderr_tail.encode()))
    remaining: int = budget - len(stdout_tail.encode())
    if remaining > stderr_budget and len(stderr_tail) < len(stderr):
        stderr_tail = _stream_tail(stderr, remaining)

    truncated: bool = len(stdout_tail) < len(stdout) or len(stderr_tail) < len(stderr)
    return _combine_streams(stdout_tail, stderr_tail), truncated


def _format_tail_output(
    stdout: str,
    stderr: str,
    *,
    max_output: int,
    ring_dropped: bool,
) -> str:
    """按 UTF-8 字节上限保留尾部截断；超限时按需落盘会话 spill_dir 并附加诚实提示。"""
    tail, truncated = _select_output_tail(stdout, stderr, max_output)
    notices: list[str] = []

    if truncated:
        spilled_path: Path | None = None
        spill_dir: Path | None = get_active_spill_dir()
        if spill_dir is not None:
            with suppress(OSError):
                spilled_path, _ = save_spill_text(
                    spill_dir, "run-shell.txt", _combine_streams(stdout, stderr)
                )

        if spilled_path is not None:
            label: str = (
                "captured tail saved at" if ring_dropped else "full output"
            )
            notices.append(f"[output truncated to tail; {label}: {spilled_path}]")
        else:
            notices.append(
                f"[output truncated to tail; kept {len(tail.encode())} bytes]"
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


def run_shell(  # noqa: C901
    command: str,
    cwd: str = "",
    timeout: int = 300,
    max_output: int = _MAX_OUTPUT_DEFAULT,
) -> str:
    """
    在工作区执行可信 Shell 命令，用于构建、测试或运行脚本。以宿主权限执行，无系统沙箱。

    stdout 和 stderr 分别保留尾部，共享 max_output 字节。有 stderr 时优先保留 `[stderr]`，不足 8 字节则省略正文。
    正常结束时末行 `[exit code: N]` 是外层 Shell 的退出码，非零也正常返回。管道可能只反映末段状态，需确认前段成功时请分开执行。
    超时会终止进程树并返回已捕获输出。启动常驻服务请重定向标准输入输出（如 `</dev/null >/tmp/out.log 2>&1 &`），避免服务占用管道被清理。
    文件操作请优先使用专用工具。
    """
    # 参数校验与 PathPolicy 工作目录写入边界检查
    if not command or not command.strip():
        raise ToolError("command 不能为空。")
    if isinstance(timeout, bool) or timeout <= 0:
        raise ToolError("timeout 必须为大于 0 的整数。")
    if isinstance(max_output, bool) or max_output <= 0:
        raise ToolError("max_output 必须为大于 0 的整数。")

    policy: PathPolicy = resolve_path_policy()
    # 命令可能产生写副作用，工作目录按 write 边界校验
    workdir: Path = policy.resolve(cwd or ".", "write")
    if not workdir.exists():
        raise ToolError(f"工作目录 '{workdir}' 不存在。")
    if not workdir.is_dir():
        raise ToolError(f"路径 '{workdir}' 不是一个目录。")

    # 启动独立进程组并拉起双后台线程并发排空 stdout/stderr 管道
    argv: list[str] = _resolve_shell_argv(command)
    popen_kwargs: dict[str, Any] = {
        "cwd": str(workdir),
        "env": _build_shell_env(),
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

    # 环形缓冲至少保留 4 倍返回上限（且不低于 2 MiB），减少超长输出过早丢失尾部
    capture_limit: int = max(max_output * 4, _MIN_CAPTURE_BYTES)
    stdout_capture: _TailPipeCapture = _TailPipeCapture(capture_limit)
    stderr_capture: _TailPipeCapture = _TailPipeCapture(capture_limit)

    stdout_thread = threading.Thread(
        target=_drain_pipe, args=(proc.stdout, stdout_capture), daemon=True
    )
    stderr_thread = threading.Thread(
        target=_drain_pipe, args=(proc.stderr, stderr_capture), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    readers: tuple[threading.Thread, threading.Thread] = (stdout_thread, stderr_thread)

    # 统一 deadline 下等待退出与管道收敛；超时、外部中止或派生子进程占管道时强杀进程树
    deadline: float = time.monotonic() + timeout
    timed_out: bool = False
    cancelled: bool = False
    aborted_check = get_cancel_check()
    try:
        while True:
            if aborted_check is not None and aborted_check():
                cancelled = True
                _terminate_process_tree(proc)
                break
            remaining: float = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                _terminate_process_tree(proc)
                break
            try:
                proc.wait(timeout=min(0.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        _terminate_process_tree(proc)
        raise

    lingering_pipe_notice: str = ""
    if timed_out or cancelled:
        # 强杀后仅短暂等待读线程收敛，不向仍阻塞读取的 BufferedReader 同步调用 close()
        _join_readers_until(readers, time.monotonic() + 0.5)
    else:
        # 主进程已退出但派生后台子进程仍占管道时，受同一 timeout 预算约束并清理进程组
        drain_deadline: float = min(deadline, time.monotonic() + 1.0)
        if not _join_readers_until(readers, drain_deadline):
            _terminate_process_tree(proc)
            pipes_closed: bool = _join_readers_until(readers, time.monotonic() + 0.5)
            status_prefix: str = (
                "terminated lingering background processes still holding stdout/stderr pipes"
                if pipes_closed
                else "attempted to terminate lingering background processes holding stdout/stderr pipes, but pipes remained open"
            )
            lingering_pipe_notice = f"[{status_prefix}; {_BACKGROUND_STDIO_HINT}]"

    # 两条流共享正文预算，截断提示和进程状态单独追加。
    stdout_raw, stdout_dropped = stdout_capture.snapshot()
    stderr_raw, stderr_dropped = stderr_capture.snapshot()
    body: str = _format_tail_output(
        _decode_shell_bytes(stdout_raw),
        _decode_shell_bytes(stderr_raw),
        max_output=max_output,
        ring_dropped=stdout_dropped or stderr_dropped,
    )

    if cancelled:
        return _append_line(body, "[cancelled; process tree terminated]")

    if timed_out:
        return _append_line(
            body,
            f"[timed out after {timeout}s; process tree terminated]\n"
            "[hint: for long-running commands, pass a larger timeout parameter or "
            "run in the background with stdin/stdout/stderr redirected to a log file]",
        )

    if lingering_pipe_notice:
        body = _append_line(body, lingering_pipe_notice)

    exit_code: int = 0 if proc.returncode is None else proc.returncode
    exit_marker: str = f"[exit code: {exit_code}]"
    return _append_line(body or "(no output)", exit_marker)


# 注册工具
run_shell_tool: LocalTool = LocalTool(run_shell)
