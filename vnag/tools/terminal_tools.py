"""终端执行工具函数，支持显式 argv、PathPolicy 工作目录校验与进程树超时强杀。"""


from contextlib import suppress
from dataclasses import dataclass
import locale
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Any, Final, Literal

from ..interaction import get_cancel_check
from ..local import LocalTool
from ..object import ToolError
from ..policy import PathPolicy, resolve_path_policy
from ..spill import get_active_spill_dir, slice_utf8_tail

# 两条流共享预览预算，各自保留原始字节尾部和完整文件。
_MAX_OUTPUT_DEFAULT: Final[int] = 50_000          # 默认预览字节数
_MIN_CAPTURE_BYTES: Final[int] = 64_000          # 每流最小尾部缓冲
_MAX_SPILL_BYTES: Final[int] = 64 * 1024 * 1024  # 每流最多保存 64 MiB
_STDERR_MARKER: Final[str] = "[stderr]"          # 标记及分隔换行计入预览预算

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


@dataclass(slots=True)
class _OutputSpill:
    """按需独占创建会话文件，写入或关闭失败后不再尝试补写。"""

    directory: Path | None
    name: str
    descriptor: int | None = None
    path: Path | None = None
    error: str = ""

    def write(self, chunk: bytes) -> None:
        """首次写入以 0600 独占创建随机文件，短写同样视为失败。"""
        if self.directory is None or self.error:
            return

        try:
            if self.descriptor is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                self.descriptor, filename = tempfile.mkstemp(dir=self.directory, suffix=f"-{self.name}")
                self.path = Path(filename)

            if os.write(self.descriptor, chunk) != len(chunk):
                self.finish(error="spill failed")
        except OSError:
            self.finish(error="spill failed")

    def finish(self, *, error: str = "") -> None:
        """关闭失败也不能保证输出完整，发生错误时一律撤下路径并尽力删除残件。"""
        if self.descriptor is not None:
            try:
                os.close(self.descriptor)
            except OSError:
                error = "spill failed"
            self.descriptor = None

        if error:
            self.error = error
            if self.path is not None:
                with suppress(OSError):
                    self.path.unlink()
                self.path = None


@dataclass(frozen=True, slots=True)
class _CapturedStream:
    """单条管道的尾部快照，路径仅指向已完整写出的文件。"""

    raw: bytes
    dropped: bool
    path: Path | None = None
    error: str = ""


class _TailPipeCapture:
    """每条管道由一个读线程排空，主线程只在取尾部快照时短暂持锁。"""

    def __init__(self, max_buffer_bytes: int, spill_dir: Path | None, name: str) -> None:
        """绑定调用线程的会话目录，读线程不继承调用方的上下文。"""
        self._max_bytes: int = max_buffer_bytes
        self._tail: bytearray = bytearray()
        self._total: int = 0
        self._spill: _OutputSpill = _OutputSpill(spill_dir, f"run-shell-{name}.txt")

        self._lock: threading.Lock = threading.Lock()
        # 读线程阻塞在管道上时，主线程可以接管闲置的溢写文件。
        self._state: Literal["reading", "writing", "finished", "abandoned"] = "reading"

    def append(self, chunk: bytes) -> None:
        """第一次溢出时保留即将移出的前缀，此后只追加新块。"""
        with self._lock:
            if self._state == "abandoned":
                return
            had_full_stream: bool = self._total <= self._max_bytes
            self._total += len(chunk)
            self._tail.extend(chunk)
            if self._total <= self._max_bytes:
                return

            # 此前未丢过字节时，缓冲恰好是包含当前块的完整前缀。
            can_spill = self._spill.directory is not None and not self._spill.error
            over_limit = self._total > _MAX_SPILL_BYTES
            pending = bytes(self._tail) if had_full_stream and can_spill and not over_limit else chunk
            del self._tail[:-self._max_bytes]
            if not can_spill:
                return
            self._state = "writing"

        if over_limit:
            self._spill.finish(error="spill limit exceeded")
        else:
            self._spill.write(pending)
        self._release_spill(finished=False)

    def finish(self, *, complete: bool) -> None:
        """仅读到 EOF 且关闭成功后才发布文件。"""
        with self._lock:
            if self._state == "abandoned":
                return
            self._state = "writing"

        self._spill.finish(error="" if complete else "read failed")
        self._release_spill(finished=True)

    def _release_spill(self, *, finished: bool) -> None:
        """磁盘操作期间若调用方停止等待，由读线程负责清理。"""
        with self._lock:
            if self._state != "abandoned":
                self._state = "finished" if finished else "reading"
                return

        self._spill.finish(error="capture incomplete")

    def abandon(self) -> None:
        """撤销回看路径，清理闲置文件，不等待管道或正在进行的写入。"""
        with self._lock:
            writing = self._state == "writing"
            self._state = "abandoned"
        if not writing:
            self._spill.finish(error="capture incomplete")

    def snapshot(self) -> _CapturedStream:
        """截止时间已到时只取内存快照，不与读线程争用文件句柄。"""
        with self._lock:
            dropped: bool = self._total > self._max_bytes
            raw = bytes(self._tail)
            if self._state == "finished":
                return _CapturedStream(raw, dropped, self._spill.path, self._spill.error)

        self.abandon()
        return _CapturedStream(raw, dropped, error="capture incomplete")


def _get_shell_encoding() -> str:
    """根据平台返回 shell 输出最可能的兜底编码。"""
    if platform.system() == "Windows":
        return locale.getpreferredencoding(False)
    return "utf-8"


def _decode_shell_bytes(stream: _CapturedStream) -> str:
    """优先按 UTF-8 严格解码子进程输出，失败时回退平台编码并规范化换行。"""
    raw: bytes = stream.raw
    start: int = 0
    if stream.dropped:
        # 尾部可能从 UTF-8 续字节开始，避免半个字符使整段文本回退到平台编码。
        while start < min(3, len(raw)) and 0x80 <= raw[start] <= 0xBF:
            start += 1

    try:
        text: str = raw[start:].decode("utf-8")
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


def _start_shell(command: str, cwd: str) -> subprocess.Popen[bytes]:
    """校验工作目录，启动可单独终止的进程组。"""
    policy: PathPolicy = resolve_path_policy()
    # 命令可能产生写副作用，工作目录按 write 边界校验
    workdir: Path = policy.resolve(cwd or ".", "write")
    if not workdir.exists():
        raise ToolError(f"工作目录 '{workdir}' 不存在。")
    if not workdir.is_dir():
        raise ToolError(f"路径 '{workdir}' 不是一个目录。")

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

    cancelled = get_cancel_check()
    if cancelled is not None and cancelled():
        raise ToolError("命令已取消，未启动子进程。")

    try:
        return subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        raise ToolError(f"启动命令失败 ({argv[0]}): {exc}") from exc


def _drain_pipe(pipe: IO[bytes] | None, capture: _TailPipeCapture) -> None:
    """在后台 daemon 线程持续单次非凑整读取管道直至 EOF，确保超时前输出即时入缓冲。"""
    if pipe is None:
        capture.finish(complete=False)
        return

    # read1 只做一次底层读取，避免等待凑满缓冲区时错过超时前的输出。
    read_once = getattr(pipe, "read1", pipe.read)
    try:
        with pipe:
            while chunk := read_once(65_536):
                capture.append(chunk)
    except (OSError, ValueError):
        capture.finish(complete=False)
    else:
        capture.finish(complete=True)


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


@dataclass(frozen=True, slots=True)
class _TailPreview:
    """保留两条流各自的截断状态，避免从正文反查来源标记。"""

    text: str
    stdout_truncated: bool
    stderr_truncated: bool


def _select_output_tail(stdout: str, stderr: str, max_output: int) -> _TailPreview:
    """按 UTF-8 字节在两条流之间分配共享预算。"""
    if not stderr:
        tail: str = _stream_tail(stdout, max_output)
        return _TailPreview(tail, len(tail) < len(stdout), False)

    # 预算不足时只显示完整标记，连标记都放不下时省略正文。
    if max_output < len(_STDERR_MARKER):
        return _TailPreview("", bool(stdout), True)

    available: int = max_output - len(_STDERR_MARKER) - 1
    stderr_min: int = len(stderr[-1].encode())
    if available < stderr_min:
        return _TailPreview(_STDERR_MARKER, bool(stdout), True)

    # 两条流尽量各留一个完整字符，无法兼顾时优先 stderr。
    separator_bytes: int = int(bool(stdout) and not stdout.endswith("\n"))
    budget: int = available - separator_bytes
    stdout_min: int = len(stdout[-1:].encode())
    if not stdout or budget < stdout_min + stderr_min:
        stderr_tail: str = _stream_tail(stderr, available)
        return _TailPreview(_combine_streams("", stderr_tail), bool(stdout), len(stderr_tail) < len(stderr))

    # 先平分正文预算，再将短流和字符边界省下的字节让给另一条流。
    stderr_budget: int = min(max((budget + 1) // 2, stderr_min), budget - stdout_min)
    stderr_tail = _stream_tail(stderr, stderr_budget)
    stdout_tail: str = _stream_tail(stdout, budget - len(stderr_tail.encode()))
    remaining: int = budget - len(stdout_tail.encode())
    if remaining > stderr_budget and len(stderr_tail) < len(stderr):
        stderr_tail = _stream_tail(stderr, remaining)

    return _TailPreview(
        _combine_streams(stdout_tail, stderr_tail),
        len(stdout_tail) < len(stdout),
        len(stderr_tail) < len(stderr),
    )


def _stream_notice(name: str, stream: _CapturedStream, spill_dir: Path | None) -> str:
    """已有溢写时复用其结果，短流被共享预览截断时才补存原始字节。"""
    path: Path | None = stream.path
    error: str = stream.error
    if not stream.dropped and not error and spill_dir is not None:
        if len(stream.raw) > _MAX_SPILL_BYTES:
            error = "spill limit exceeded"
        else:
            spill = _OutputSpill(spill_dir, f"run-shell-{name}.txt")
            spill.write(stream.raw)
            spill.finish()
            path = spill.path
            error = spill.error

    if path is not None:
        return f"[{name} truncated to tail; full output: {path}]"

    reason: str = f"; {error}" if error else ""
    return f"[{name} truncated to tail; kept tail only{reason}]"


def _can_merge_stream(stream: _CapturedStream, text: str) -> bool:
    """合并文本前逐流核对预算，替换无效字节或转换编码可能扩大输出。"""
    if stream.dropped or stream.error or len(stream.raw) > _MAX_SPILL_BYTES:
        return False
    return len(text) <= _MAX_SPILL_BYTES // 4 or len(text.encode()) <= _MAX_SPILL_BYTES


def _format_tail_output(
    stdout: _CapturedStream, stderr: _CapturedStream, max_output: int, spill_dir: Path | None,
) -> str:
    """内存中仍有全部输出时合并保存，否则按流报告各自的回看路径或缺失原因。"""
    stdout_text: str = _decode_shell_bytes(stdout)
    stderr_text: str = _decode_shell_bytes(stderr)
    preview = _select_output_tail(stdout_text, stderr_text, max_output)
    body = preview.text

    if not _can_merge_stream(stdout, stdout_text) or not _can_merge_stream(stderr, stderr_text):
        if stdout.dropped or stdout.error or preview.stdout_truncated:
            body = _append_line(body, _stream_notice("stdout", stdout, spill_dir))
        if stderr.dropped or stderr.error or preview.stderr_truncated:
            body = _append_line(body, _stream_notice("stderr", stderr, spill_dir))
        return body

    if not preview.stdout_truncated and not preview.stderr_truncated:
        return body

    spill = _OutputSpill(spill_dir, "run-shell.txt")
    if spill_dir is not None:
        spill.write(_combine_streams(stdout_text, stderr_text).encode())
    spill.finish()
    if spill.path is not None:
        return _append_line(body, f"[output truncated to tail; full output: {spill.path}]")

    reason: str = f"; {spill.error}" if spill.error else ""
    return _append_line(body, f"[output truncated to tail; kept {len(body.encode())} bytes{reason}]")


def _exit_marker(exit_code: int) -> str:
    """POSIX 仅负返回码表示外层进程被信号终止，普通退出码不推断信号。"""
    if os.name == "posix" and exit_code < 0:
        try:
            name: str = signal.Signals(-exit_code).name
        except ValueError:
            name = str(-exit_code)  # 部分实时信号没有枚举名。
        return f"[killed by signal: {name}]"
    return f"[exit code: {exit_code}]"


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
    在工作区执行可信 Shell 命令，用于构建、测试或运行脚本。以宿主权限执行，无系统沙箱。

    stdout 和 stderr 分别保留尾部，共享 max_output 字节。有 stderr 时优先保留 `[stderr]`，不足 8 字节则省略正文。
    正常结束时末行 `[exit code: N]` 是外层 Shell 的退出码，非零也正常返回。管道可能只反映末段状态，需确认前段成功时请分开执行。
    超时会终止进程树并返回已捕获输出。启动常驻服务请重定向标准输入输出（如 `</dev/null >/tmp/out.log 2>&1 &`），避免服务占用管道被清理。
    文件操作请优先使用专用工具。
    """
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command 不能为空。")

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ToolError("timeout 必须为大于 0 的整数。")

    if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output <= 0:
        raise ToolError("max_output 必须为大于 0 的整数。")

    proc = _start_shell(command, cwd)

    # 在调用线程取得会话目录，两条管道各自延迟到首次溢出才创建文件。
    capture_limit: int = max(max_output, _MIN_CAPTURE_BYTES)
    spill_dir: Path | None = get_active_spill_dir()
    stdout_capture = _TailPipeCapture(capture_limit, spill_dir, "stdout")
    stderr_capture = _TailPipeCapture(capture_limit, spill_dir, "stderr")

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
        stdout_capture.abandon()
        stderr_capture.abandon()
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
    body: str = _format_tail_output(stdout_capture.snapshot(), stderr_capture.snapshot(), max_output, spill_dir)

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
    return _append_line(body or "(no output)", _exit_marker(exit_code))


# 注册工具
run_shell_tool: LocalTool = LocalTool(run_shell)
