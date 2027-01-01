"""平台子进程、分流采集与会话内的后台作业。"""


from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
import errno
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Final, Literal
from uuid import uuid4

from .constant import ECMASCRIPT_WHITESPACE
from .gateway import sanitize_diagnostic
from .interaction import active_tool_context, get_cancel_check
from .object import ToolError
from .policy import PathPolicy
from .profile import SHELL_TOOL, shell_program
from .sandbox import sandbox_diagnostic, wrap_command
from .spill import get_active_spill_dir, slice_utf8_tail
from .task import TaskOwner
from .utility import get_active_home_dir, use_home_dir

_STREAM_BYTES: Final[int] = 64_000
_MAX_SPILL_BYTES: Final[int] = 64 * 1024 * 1024
_JOB_BUFFER_BYTES: Final[int] = 256 * 1024
_MAX_RUNNING: Final[int] = 10
_DEFAULT_TIMEOUT_MS: Final[int] = 120_000 if SHELL_TOOL == "pwsh" else 60_000  # 前台默认超时：Bash 60 秒，PowerShell 120 秒
_ENV_FILTER: Final[re.Pattern[str]] = re.compile(r"KEY|PASSWORD|SECRET|TOKEN|^DSH_", re.IGNORECASE)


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
        self._spill: _OutputSpill = _OutputSpill(spill_dir, f"{SHELL_TOOL}-{name}.txt")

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
        """收尾时只保留读到 EOF 且关闭成功的文件。"""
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

    def since(self, offset: int) -> tuple[bytes, int, Path | None]:
        """只取上次采集以后的字节，总量差超过可读长度表示发生了丢弃。"""
        with self._lock:
            # 首次溢写尚未完成时暂不推进游标，留到下一次采集再报告路径。
            if self._state == "writing":
                return b"", offset, None
            size = self._total - offset
            path = self._spill.path if self._state != "abandoned" else None
            return (bytes(self._tail[-size:]) if size else b""), self._total, path

    def snapshot(self) -> _CapturedStream:
        """截止时间已到时只取内存快照，不与读线程争用文件句柄。"""
        with self._lock:
            dropped: bool = self._total > self._max_bytes
            raw = bytes(self._tail)
            if self._state == "finished":
                return _CapturedStream(raw, dropped, self._spill.path, self._spill.error)

        self.abandon()
        return _CapturedStream(raw, dropped, error="capture incomplete")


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
    grace_seconds: float = 3.0,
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
    return "".join((stdout, separator, "[stderr]", "\n", stderr))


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


def _shell_env(policy: PathPolicy, owner: TaskOwner | None, program: str) -> dict[str, str]:
    """过滤父进程凭据和可能伪造的环境事实，再按本次调用写入受管字段。"""
    env = {key: value for key, value in os.environ.items() if not _ENV_FILTER.search(key)}
    env.update(NO_COLOR="1", PAGER="cat", GIT_PAGER="cat", DSH_SHELL="1")
    env["DSH_HOME"] = str(policy.home_dir or get_active_home_dir() or policy.default_home_dir)
    if SHELL_TOOL == "bash":
        env["TERM"] = "dumb"
    if SHELL_TOOL == "pwsh" and policy.sandbox_mode != "danger-full-access":
        # 受限命令由已验证的 Node 启动，禁止加载宿主注入的模块。
        env = {key: value for key, value in env.items() if key.upper() not in {"NODE_OPTIONS", "NODE_PATH"}}
        env["DSH_NODE_EXECUTABLE"] = program
    elif node := shutil.which("node"):
        env["DSH_NODE_EXECUTABLE"] = os.path.realpath(node)
    if owner is not None:
        env["DSH_SESSION_ID"] = owner.session_id
    return env


class _SpawnError(ToolError):
    """前台返回启动错误，后台通过 stderr 交付同一次系统调用的失败原因。"""

    def __init__(self, program: str, error: OSError) -> None:
        """保留可读的系统错误名称，避免将后台启动失败误报为普通退出。"""
        code = errno.errorcode.get(error.errno or 0, "UNKNOWN")
        self.diagnostic = f"spawn {program} {code}"
        if isinstance(error, FileNotFoundError):
            detail = f"the program or the working directory does not exist ({self.diagnostic})"
        else:
            detail = f"spawn {code}"
        super().__init__(f'cannot start "{SHELL_TOOL}": {detail}')


def _start_shell(
    command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: threading.Event,
) -> subprocess.Popen[bytes]:
    """在当前工作区解析工作目录，受限命令经平台沙箱启动。"""
    cwd = policy.resolve_search(workdir or ".")
    if SHELL_TOOL == "bash":
        argv = [shell_program(), "-c", command]
    else:
        encoding = "[System.Text.UTF8Encoding]::new($false)"
        preamble = f"[Console]::OutputEncoding = {encoding}; $OutputEncoding = {encoding}; "
        argv = [shell_program(), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", preamble + command]

    argv = wrap_command(argv, policy)
    try:
        env = _shell_env(policy, owner, argv[0])
        # 非严格解析可能折叠链接目标中的 missing/..，须确认原始路径可遍历。
        if workdir and os.name == "posix":
            (policy.cwd / workdir).stat()
        if stop.is_set():
            raise ToolError("tool call aborted")
        return subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=sys.platform != "win32",
        )
    except OSError as exc:
        raise _SpawnError(argv[0], exc) from exc


def _check_cancelled() -> None:
    if (cancelled := get_cancel_check()) and cancelled():
        raise ToolError("tool call aborted")


def _exit_detail(code: int) -> str:
    if code >= 0 or os.name != "posix":
        return f"exit code: {code}"
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = str(-code)
    return f"signal: {name}"


def _stream_text(stream: _CapturedStream) -> str:
    text = stream.raw.decode(errors="replace")
    if stream.dropped or stream.error:
        notice = f"[output truncated; full output: {stream.path or '(unavailable)'}]"
        return f"{text}\n{notice}" if text else notice
    return text


def _notice_label(command: str) -> str:
    """通知只显示首个非空行，省略号计入 120 个 UTF-16 码元的上限。"""
    first, newline, _ = command.lstrip(ECMASCRIPT_WHITESPACE).partition("\n")
    label = first + ("…" if newline else "")
    encoded = label.encode("utf-16-le")
    if len(encoded) <= 120 * 2:
        return label
    return encoded[:119 * 2].decode("utf-16-le", errors="replace") + "…"


class _JobOutput:
    """两个源各保留最近一次采集位置，后台未读块按到达顺序共享内存限额。"""

    def __init__(self) -> None:
        """输出仅保存在作业所属会话，终态读取后释放。"""
        self.offsets = [0, 0]
        self.chunks: deque[tuple[int, str, int]] = deque()
        self.size = 0
        self.dropped = False
        self.paths: list[str] = []

    def collect(self, streams: tuple[_TailPipeCapture, ...]) -> None:
        """调用方在同一把锁内采集并推进两个游标。"""
        self.paths.clear()
        for channel, stream in enumerate(streams):
            offset = self.offsets[channel]
            data, total, path = stream.since(offset)
            if path is not None:
                self.paths.append(str(path))
            if not data:
                continue
            self.offsets[channel] = total
            self.dropped |= total - offset > len(data)
            self.append(channel, data)

    def append(self, channel: int, data: bytes) -> None:
        """优先淘汰最旧的整块，单块超限时保留完整的 UTF-8 尾部。"""
        if not data:
            return

        # 每次采集独立解码，避免将丢失区间两侧的残字节拼成新字符。
        text = data.decode(errors="replace")
        size = len(text) if text.isascii() else len(text.encode())
        while self.chunks and self.size + size > _JOB_BUFFER_BYTES:
            _, _, removed = self.chunks.popleft()
            self.size -= removed
            self.dropped = True

        if size > _JOB_BUFFER_BYTES:
            text, _ = slice_utf8_tail(text, _JOB_BUFFER_BYTES)
            size = len(text.encode())
            self.dropped = True

        if text:
            self.chunks.append((channel, text, size))
            self.size += size

    def render(self, *, consume: bool) -> str:
        """各流按采集顺序拼接，短输出仅在消费后释放。"""
        buffers: tuple[list[str], list[str]] = ([], [])
        for channel, text, _ in self.chunks:
            buffers[channel].append(text)
        text = _combine_streams("".join(buffers[0]), "".join(buffers[1]))
        if self.dropped:
            paths = ", ".join(self.paths) or "(unavailable)"
            text = _append_line(text, f"[some output was dropped from memory; full output: {paths}]")
        if consume:
            self.chunks.clear()
            self.size = 0
            self.dropped = False
        return text


class _ShellJob:
    """前台和后台共用同一进程与管道，移交只改变等待者和输出的读取方式。"""

    def __init__(self, command: str, owner: TaskOwner | None, policy: PathPolicy) -> None:
        """先保留作业名额，再启动有副作用的进程。"""
        self.id: str = f"{SHELL_TOOL}-{uuid4().hex[:16]}"
        self.owner: TaskOwner | None = owner
        self.command: str = command
        self.policy: PathPolicy = policy
        self.lock = threading.Lock()
        self.started = threading.Event()
        self.done = threading.Event()
        self.stop = threading.Event()
        self.status: str = "running"
        self.detail: str = ""
        self.reason: str | None = None
        self.detached: bool = False
        self.notice_pending: bool = False
        self.output = _JobOutput()
        self.streams: tuple[_TailPipeCapture, ...] = ()
        self.result: str = ""
        self.error: str = ""

    def start(self, workdir: str) -> None:
        """后台作业的启动准备也归监控线程管理，不阻塞作业编号的交付。"""
        context = active_tool_context.get()
        home_dir = context.engine.home_dir if context else get_active_home_dir()
        worker = threading.Thread(
            target=self._run, args=(workdir, get_active_spill_dir(), home_dir), daemon=True,
        )
        worker.start()

    def _run(self, workdir: str, directory: Path | None, home_dir: Path | None) -> None:
        try:
            with use_home_dir(home_dir):
                proc = _start_shell(self.command, workdir, self.policy, self.owner, self.stop)
        except Exception as exc:
            self.fail(exc)
            return

        streams = tuple(_TailPipeCapture(_STREAM_BYTES, directory, name) for name in ("stdout", "stderr"))
        self.streams = streams
        self.started.set()
        readers = tuple(
            threading.Thread(target=_drain_pipe, args=(pipe, stream), daemon=True)
            for pipe, stream in zip((proc.stdout, proc.stderr), streams, strict=True)
        )
        try:
            for reader in readers:
                reader.start()
            self._monitor(proc, readers, streams)
        except Exception as exc:
            if proc.poll() is None:
                _terminate_process_tree(proc)
            started_readers = tuple(reader for reader in readers if reader.ident is not None)
            _join_readers_until(started_readers, time.monotonic() + 0.5)
            for reader, stream in zip(readers, streams, strict=True):
                if reader.is_alive():
                    stream.abandon()
            with self.lock:
                self.output.collect(streams)
            self.fail(exc, during_execution=True)
        finally:
            self.streams = ()

    def _monitor(
        self, proc: subprocess.Popen[bytes], readers: tuple[threading.Thread, ...],
        streams: tuple[_TailPipeCapture, ...],
    ) -> None:
        """定期搬运前台尾部，后台读取不会阻塞管道排空。"""
        while proc.poll() is None:
            if self.stop.is_set():
                try:
                    _terminate_process_tree(proc)
                except OSError:
                    # 终止请求失败时仍由作业持有进程，等真实退出后再交付失败。
                    proc.wait()
                    raise
                break
            try:
                proc.wait(timeout=0.15)
            except subprocess.TimeoutExpired:
                with self.lock:
                    self.output.collect(streams)

        # 派生进程可能仍持有管道，父进程已经退出时也要限制收尾等待时间。
        if not _join_readers_until(readers, time.monotonic() + 0.2):
            _terminate_process_tree(proc, grace_seconds=0.2)
            _join_readers_until(readers, time.monotonic() + 0.5)
        self._settle(proc.wait(), streams)

    def _settle(self, code: int, streams: tuple[_TailPipeCapture, ...]) -> None:
        """收齐管道后一次性发布终态和最后一批可消费输出。"""
        stdout, stderr = (stream.snapshot() for stream in streams)
        diagnostic = sandbox_diagnostic(stderr.raw.decode(errors="replace"), code, self.policy)
        with self.lock:
            if self.detached:
                self.output.collect(streams)
            else:
                self.result = _combine_streams(_stream_text(stdout), _stream_text(stderr)) or "(no output)"
                if diagnostic:
                    self.result = _append_line(self.result, diagnostic)
            self.detail = _exit_detail(code)
            self.status = "killed" if self.stop.is_set() or code < 0 else "completed"
            if self.detached and self.status == "killed" and code >= 0:
                self.detail = "killed before exit"
            if self.detached and diagnostic:
                self.detail += "; " + diagnostic.replace("\n", " ")
            if self.reason is not None:
                self.detail += f"; {self.reason}"
            self.done.set()

    def fail(self, error: BaseException, *, during_execution: bool = False) -> None:
        """启动故障区分准备期的停止请求，进程运行故障保留实际原因。"""
        with self.lock:
            self.error = sanitize_diagnostic(str(error))
            if not during_execution and (self.stop.is_set() or (self.detached and isinstance(error, _SpawnError))):
                self.status = "killed"
                self.detail = "killed before exit" if isinstance(error, _SpawnError) else self.error
                if self.reason is not None:
                    self.detail += f"; {self.reason}"
                if isinstance(error, _SpawnError):
                    message = f"subprocess failed before reporting an outcome: Error: {error.diagnostic}"
                    self.output.append(1, sanitize_diagnostic(message).encode())
            else:
                self.status = "failed"
                self.detail = self.error
            self.done.set()

    def cancel(self, reason: str | None = None, *, notify: bool = True) -> str:
        """发出停止信号后立即返回，不阻塞后续状态查询。"""
        with self.lock:
            if self.done.is_set():
                return f"job {self.id} had already finished {self._status_line()}"
            if not notify:
                self.notice_pending = False
            if reason is not None:
                self.reason = reason
            if not self.stop.is_set():
                self.status = "stopping"
                self.stop.set()
            return f"requested cancellation of job {self.id}"

    def wait(
        self, timeout_ms: float, *, steered: Callable[[], bool] | None = None,
    ) -> Literal["finished", "timeout", "steered"]:
        """仅停止本次等待，是否终止命令由调用方决定。"""
        if isinstance(timeout_ms, bool) or timeout_ms <= 0 or not math.isfinite(timeout_ms):
            value = timeout_ms if math.isfinite(timeout_ms) else "null"
            raise ToolError(f"invalid wait timeout: expected a positive number of milliseconds, got {value}")

        deadline = time.monotonic() + timeout_ms / 1000
        while True:
            _check_cancelled()
            if self.done.is_set():
                return "finished"
            if steered and steered():
                return "steered"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout"
            self.done.wait(min(0.05, remaining))

    def _status_line(self, *, steered: bool = False) -> str:
        text = "user steered" if steered and not self.done.is_set() else self.detail
        detail = f", {text}" if text else ""
        return f"[status: {self.status}{detail}]"

    def read(self, *, steered: bool = False) -> str:
        """读取且仅消费当前未读部分和终态通知。"""
        with self.lock:
            # 等待返回后仍可能取消；先检查，再消费游标与终态通知。
            _check_cancelled()
            if self.done.is_set():
                self.notice_pending = False
            elif self.streams:
                # 等待进程处理终止请求时，监控线程可能尚未搬运清理进度。
                self.output.collect(self.streams)
            return _append_line(self.output.render(consume=True) or "(no new output)", self._status_line(steered=steered))

    def notice(self) -> str:
        """小输出随完成通知送达，大输出继续留给显式读取。"""
        with self.lock:
            if not self.notice_pending or not self.done.is_set() or (self.owner is not None and self.owner.closed):
                return ""
            self.notice_pending = False
            label = _notice_label(self.command)
            head = f"background job {self.id} ({SHELL_TOOL}: {label}) finished {self._status_line()}."
            if sum(self.output.offsets) <= 2048:
                text = self.output.render(consume=False)
                notice = f"{head} Output:\n{text.removesuffix('\n')}" if text else f"{head} No new output."
                if len(notice.encode()) <= 2048:
                    self.output.render(consume=True)
                    return notice
            return f"{head} Read its output with job_output."

    def foreground(self, timeout_ms: float, *, promote: bool) -> str:
        """超时移交时一次性消费已有输出，没有名额时按原期限终止进程。"""
        try:
            expired = self.wait(timeout_ms) == "timeout"
        except ToolError as exc:
            # 无后台接手时本就要等启动收尾，保留取消期间返回的实际启动错误。
            if not promote and not self.started.is_set():
                self.stop_attached(None)
                if self.error:
                    raise ToolError(self.error) from exc
            raise
        if expired and not self.started.is_set():
            self.cancel("timed out during preparation")
            return f"(no output)\n[timed out after {timeout_ms}ms]\n[exit code: null]"
        if expired and promote:
            with self.lock:
                if not self.done.is_set():
                    # 管道可能已经读到输出，监控线程尚未推进作业游标。
                    self.output.collect(self.streams)
                    self.detached = self.notice_pending = True
                    return _append_line(
                        self.output.render(consume=True),
                        f"[still running after {timeout_ms}ms; moved to background job {self.id}]",
                    )
            expired = False
        if expired:
            self.cancel()
            self.done.wait()
        return self._foreground_result(timeout_ms if expired else None)

    def _foreground_result(self, expired_ms: float | None) -> str:
        """超时先于退出状态报告，命令捕获终止信号并正常退出也保留超时提示。"""
        if self.error:
            raise ToolError(self.error)
        body = self.result
        if expired_ms is not None:
            body = _append_line(body, f"[timed out after {expired_ms}ms]")
        if self.detail != "exit code: 0":
            prefix = "killed by " if self.detail.startswith("signal: ") else ""
            body = _append_line(body, f"[{prefix}{self.detail}]")
        return body

    def stop_attached(self, timeout_ms: float | None) -> bool:
        """等待停止结果。只有作业表预留了名额，等待到期后才转交后台收尾。"""
        # 准备超时已发出停止请求，清理时保留该原因。
        if not self.stop.is_set():
            self.cancel("tool call aborted")
        if self.done.wait(None if timeout_ms is None else timeout_ms / 1000):
            return False

        with self.lock:
            if self.done.is_set():
                return False
            self.detached = self.notice_pending = True
            return True


class ShellJobs:
    """引擎持有进程句柄，按会话实例隔离作业和输出游标。"""

    def __init__(self) -> None:
        """前台作业也计入并发名额，移交前不进入后台列表。"""
        self._lock = threading.Lock()
        self._jobs: dict[str, _ShellJob] = {}
        self._attached: set[str] = set()
        self._closed = False

    def _reserve(
        self, command: str, owner: TaskOwner | None, policy: PathPolicy, *, background: bool,
    ) -> tuple[_ShellJob, bool]:
        with self._lock:
            if self._closed or (owner is not None and owner.closed):
                raise ToolError("session is closed")
            active = sum(item.owner is owner and not item.done.is_set() for item in self._jobs.values())
            admitted = active < _MAX_RUNNING
            if background and not admitted:
                raise ToolError(
                    f"background job limit reached for this owner (limit: {_MAX_RUNNING}); "
                    "use job_kill to stop an unneeded job, wait for it to finish, then retry"
                )
            job = _ShellJob(command, owner, policy)
            while job.id in self._jobs:
                job.id = f"{SHELL_TOOL}-{uuid4().hex[:16]}"
            self._jobs[job.id] = job
            self._attached.add(job.id)
            return job, admitted

    def run(
        self, command: str, workdir: str, timeout_ms: float, policy: PathPolicy, owner: TaskOwner | None,
        *, background: bool, managed: bool = True,
    ) -> str:
        """启动前申请名额，前台调用退出时移交尚未停止的受管作业。"""
        if background and not managed:
            raise ToolError("background jobs unavailable: dispatch through AgentEngine.execute_tool() or an agent session")
        _check_cancelled()  # 权限审批期间调用方可能已经取消。
        job, admitted = self._reserve(command, owner, policy, background=background)
        job.detached = background
        detached = False
        try:
            try:
                job.start(workdir)
            except BaseException as exc:
                job.fail(exc)
                raise
            if background:
                _check_cancelled()
                job.notice_pending = True
                result = f"started background job {job.id}"
            else:
                result = job.foreground(timeout_ms, promote=managed and admitted)
            detached = job.detached
            return result
        finally:
            if not detached and not job.done.is_set():
                detached = job.stop_attached(timeout_ms if managed and admitted and not background else None)
            with self._lock:
                self._attached.discard(job.id)
                if not detached:
                    self._jobs.pop(job.id, None)

    def _visible(self, owner: TaskOwner | None) -> list[_ShellJob]:
        with self._lock:
            return [job for job in self._jobs.values() if job.owner is owner and job.id not in self._attached]

    def list_jobs(self, owner: TaskOwner | None) -> str:
        """运行和已结束的后台作业按创建顺序列出。"""
        rows = [f"{job.id} [{SHELL_TOOL}] {job.status} — {job.command}" for job in self._visible(owner)]
        return "\n".join(rows) or "(no background jobs)"

    def notices(self, owner: TaskOwner) -> list[str]:
        """完成结果随所属会话的下一次推理送达。"""
        return [notice for job in self._visible(owner) if (notice := job.notice())]

    def _find(self, job_id: str, owner: TaskOwner | None) -> _ShellJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job_id in self._attached:
                raise ToolError(f"unknown job {job_id}")
            if job.owner is not owner:
                raise ToolError(f"job {job_id} belongs to another session")
            return job

    def output(
        self, owner: TaskOwner | None, job_id: str, *, wait: bool = False, timeout_ms: float = 30_000,
        steered: Callable[[], bool] | None = None,
    ) -> str:
        """等待到期仍返回已有的增量，不影响作业运行。"""
        job = self._find(job_id, owner)
        released = wait and job.wait(timeout_ms, steered=steered) == "steered"
        return job.read(steered=released)

    def kill(self, owner: TaskOwner | None, job_id: str, reason: str | None = None, *, notify: bool = True) -> str:
        """停止指定的后台作业，保留最终状态。模型工具已有回执，可以抑制完成通知。"""
        return self._find(job_id, owner).cancel(reason, notify=notify)

    def discard(self, owner: TaskOwner | None) -> None:
        """先禁止新的派发，再同时停止本会话全部进程。"""
        with self._lock:
            if owner is not None:
                owner.closed = True
            jobs = [job for job in self._jobs.values() if job.owner is owner]
            for job in jobs:
                del self._jobs[job.id]
                self._attached.discard(job.id)
        for job in jobs:
            job.cancel(notify=False)
        for job in jobs:
            job.done.wait()

    def close(self) -> None:
        """引擎关闭时回收直接调用以及仍存活的会话作业。"""
        with self._lock:
            self._closed = True
            owners = {job.owner for job in self._jobs.values()}
        for owner in owners:
            self.discard(owner)


def run_shell(
    jobs: ShellJobs, owner: TaskOwner | None, *, command: str, policy: PathPolicy, managed: bool,
    timeout_ms: float = _DEFAULT_TIMEOUT_MS, workdir: str = "", run_in_background: bool = False,
) -> str:
    """在当前作业表中运行 Shell，只有允许后台执行时才能移交超时命令。"""
    return jobs.run(command, workdir, timeout_ms, policy, owner, background=run_in_background, managed=managed)
