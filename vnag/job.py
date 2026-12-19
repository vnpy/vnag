"""异步子进程执行、有界输出环、前台超时晋升与跨平台进程树终止。"""

import asyncio
import codecs
import os
import signal
import subprocess
import sys
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

JobStatus = Literal["running", "completed", "killed", "failed"]


class JobError(RuntimeError):
    """后台任务管理异常（如任务不存在或进程启动失败）。"""


@dataclass(frozen=True)
class JobSnapshot:
    """单个子进程任务在某一时刻的只读状态快照。"""

    job_id: str
    kind: str
    label: str
    status: JobStatus
    exit_code: int | None
    signal: str | None
    detail: str
    started_at: float
    finished_at: float | None = None


@dataclass(frozen=True)
class JobOutput:
    """对后台任务执行一次增量游标读取后的结果。"""

    snapshot: JobSnapshot
    stdout: str
    stderr: str
    stdout_lossy: bool = False
    stderr_lossy: bool = False
    timed_out: bool = False

    @property
    def lossy(self) -> bool:
        """返回任一输出通道是否因超过环形缓存容量而发生过丢弃。"""
        return self.stdout_lossy or self.stderr_lossy


@dataclass(frozen=True)
class ForegroundResult:
    """前台子进程执行结果（携带有界输出环保留文本及超时自动晋升信息）。"""

    job_id: str
    promoted: bool
    stdout: str
    stderr: str
    stdout_lossy: bool = False
    stderr_lossy: bool = False
    exit_code: int | None = None
    signal: str | None = None
    timeout_ms: int = 0

    @property
    def lossy(self) -> bool:
        """返回任一输出通道是否发生过环形缓存淘汰。"""
        return self.stdout_lossy or self.stderr_lossy


def slice_utf8_tail(text: str, max_bytes: int) -> tuple[str, bool]:
    """按 UTF-8 字节上限截取文本尾部，返回 `(保留文本, 是否发生截断)`。"""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    if max_bytes <= 0:
        return "", True

    tail_bytes: bytes = raw[-max_bytes:]
    # 跳过被截断在多字节 UTF-8 字符中间的续字节（0b10xxxxxx）
    start: int = 0
    while start < len(tail_bytes) and (tail_bytes[start] & 0xC0) == 0x80:
        start += 1
    return tail_bytes[start:].decode("utf-8", errors="ignore"), True


def _signal_name_from_returncode(returncode: int | None) -> str | None:
    """将 POSIX 负退出码解析为信号名；Windows 或正常退出返回 None。"""
    if returncode is None or returncode >= 0:
        return None
    sig_num: int = -returncode
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"SIG{sig_num}"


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


def _signal_proc(proc: asyncio.subprocess.Process, *, force: bool = False) -> None:
    """向尚未退出的单个进程发送终止或强杀信号，忽略已退出竞态。"""
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError):
        if force:
            proc.kill()
        else:
            proc.terminate()


async def _terminate_process_tree(
    proc: asyncio.subprocess.Process,
    *,
    grace_seconds: float = 2.0,
) -> None:
    """跨平台终止子进程及其派生的整个进程树（即便父进程已先退出但后代仍存活）。"""
    pid: int = proc.pid
    if sys.platform == "win32":
        # Windows 始终通过 taskkill /F /T 尝试清理进程树（兼容父退子存或后代持管道场景）
        with suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(pid),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        _signal_proc(proc, force=True)
        return

    # POSIX 按独立进程组终止：即使父进程已退出，也向整组发 SIGTERM 并在宽限后升级 SIGKILL
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        _signal_proc(proc)
        return
    except PermissionError:
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                return

    deadline: float = time.monotonic() + max(0.05, grace_seconds)
    while time.monotonic() < deadline:
        if proc.returncode is not None and not _posix_group_alive(pid):
            return
        await asyncio.sleep(0.05)

    if _posix_group_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            _signal_proc(proc, force=True)


@dataclass(frozen=True)
class _RingChunk:
    """单通道输出环中的字节定位片段。"""

    start_byte: int
    end_byte: int
    text: str


class _BoundedOutputRing:
    """单通道带单调消费游标的有界文本输出环，消费后即释放已读片段以控制内存。"""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes: int = max(1, max_bytes)
        self._chunks: deque[_RingChunk] = deque()
        self._total_bytes: int = 0
        self._retained_bytes: int = 0
        self._cursor: int = 0

    def append(self, text: str) -> None:
        """追加一段已解码文本并维护环形字节预算。"""
        if not text:
            return

        raw_len: int = len(text.encode("utf-8"))
        start: int = self._total_bytes
        end: int = start + raw_len
        self._total_bytes = end

        if raw_len > self._max_bytes:
            kept_text, _ = slice_utf8_tail(text, self._max_bytes)
            kept_len: int = len(kept_text.encode("utf-8"))
            self._chunks.clear()
            self._retained_bytes = 0
            if kept_text:
                kept_start: int = end - kept_len
                self._chunks.append(
                    _RingChunk(
                        start_byte=kept_start,
                        end_byte=end,
                        text=kept_text,
                    )
                )
                self._retained_bytes = kept_len
            return

        self._chunks.append(
            _RingChunk(start_byte=start, end_byte=end, text=text)
        )
        self._retained_bytes += raw_len

        while self._retained_bytes > self._max_bytes and self._chunks:
            dropped: _RingChunk = self._chunks.popleft()
            self._retained_bytes -= dropped.end_byte - dropped.start_byte

    def consume(self) -> tuple[str, bool]:
        """消费自上次游标以来的增量文本并释放已读内存，返回 `(text, lossy)`。"""
        oldest: int = self._chunks[0].start_byte if self._chunks else self._total_bytes
        lossy: bool = self._cursor < oldest
        text: str = "".join(chunk.text for chunk in self._chunks)
        self._chunks.clear()
        self._retained_bytes = 0
        self._cursor = self._total_bytes
        return text, lossy

    def clear(self) -> None:
        """丢弃当前缓存片段以释放内存。"""
        self._chunks.clear()
        self._retained_bytes = 0


class _ManagedJob:
    """受 JobManager 托管的单个异步子进程实例。"""

    def __init__(
        self,
        job_id: str,
        kind: str,
        label: str,
        proc: asyncio.subprocess.Process,
        max_ring_bytes: int,
    ) -> None:
        self.job_id: str = job_id
        self.kind: str = kind
        self.label: str = label
        self.proc: asyncio.subprocess.Process | None = proc
        self.stdout_ring: _BoundedOutputRing = _BoundedOutputRing(max_ring_bytes)
        self.stderr_ring: _BoundedOutputRing = _BoundedOutputRing(max_ring_bytes)
        self.started_at: float = time.time()
        self.finished_at: float | None = None
        self.status: JobStatus = "running"
        self.exit_code: int | None = None
        self.signal_name: str | None = None
        self.detail: str = ""
        self.kill_requested: bool = False
        self.kill_reason: str = ""
        self.done_event: asyncio.Event = asyncio.Event()
        self.reader_tasks: list[asyncio.Task[None]] = []
        self.wait_task: asyncio.Task[None] | None = None

    def mark_killed(self, *, suffix: str = "") -> None:
        """若任务尚未进入终态，则统一记录为 killed 状态与原因摘要。"""
        if self.done_event.is_set():
            return
        notes: list[str] = [part for part in (self.kill_reason, suffix) if part]
        self.status = "killed"
        self.detail = f"killed ({'; '.join(notes)})" if notes else "killed"
        self.finished_at = time.time()

    def release_runtime_handles(self) -> None:
        """任务结算并消费完输出后释放进程与任务对象引用，仅保留轻量状态快照。"""
        self.proc = None
        self.reader_tasks.clear()
        self.wait_task = None

    def snapshot(self) -> JobSnapshot:
        """构造当前任务状态的不可变快照。"""
        return JobSnapshot(
            job_id=self.job_id,
            kind=self.kind,
            label=self.label,
            status=self.status,
            exit_code=self.exit_code,
            signal=self.signal_name,
            detail=self.detail,
            started_at=self.started_at,
            finished_at=self.finished_at,
        )


class JobManager:
    """
    异步子进程与后台任务生命周期管理器。

    所有进程均通过 create_subprocess_exec 启动（禁止 shell=True），支持分通道有界输出环、
    增量游标读取、前台超时自动晋升后台任务与跨平台进程树强杀。
    """

    def __init__(
        self,
        *,
        max_ring_bytes: int = 256 * 1024,
        kill_grace_seconds: float = 2.0,
    ) -> None:
        """初始化任务管理器并校验缓冲与清理参数。"""
        if max_ring_bytes <= 0:
            raise ValueError("max_ring_bytes 必须大于 0")
        if kill_grace_seconds <= 0:
            raise ValueError("kill_grace_seconds 必须大于 0")

        self._max_ring_bytes: int = max_ring_bytes
        self._kill_grace_seconds: float = kill_grace_seconds
        self._jobs: dict[str, _ManagedJob] = {}
        self._closed: bool = False

    async def start_process(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        label: str,
        kind: str = "shell",
        env: Mapping[str, str] | None = None,
    ) -> str:
        """以独立进程组启动异步子进程并纳入托管，返回唯一 job_id。"""
        if self._closed:
            raise JobError("JobManager 已关闭，无法启动新任务")
        if not argv:
            raise ValueError("argv 不能为空")

        spawn_kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            spawn_kwargs["start_new_session"] = True

        try:
            proc: asyncio.subprocess.Process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(cwd),
                env=dict(env) if env is not None else None,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,  # type: ignore[arg-type]  # 平台特定子进程组参数由标准库按平台接收
            )
        except OSError as exc:
            raise JobError(f"启动子进程失败 ({argv[0]}): {exc}") from exc

        # 进程创建挂起期间若管理器已关闭，立即终止该进程并拒绝登记，避免遗留孤儿进程
        if self._closed:
            await asyncio.shield(
                _terminate_process_tree(proc, grace_seconds=self._kill_grace_seconds)
            )
            with suppress(TimeoutError):
                async with asyncio.timeout(max(1.0, self._kill_grace_seconds)):
                    await proc.wait()
            raise JobError("JobManager 已关闭，无法启动新任务")

        job_id: str = f"job-{uuid.uuid4().hex[:8]}"
        job = _ManagedJob(
            job_id=job_id,
            kind=kind,
            label=label,
            proc=proc,
            max_ring_bytes=self._max_ring_bytes,
        )
        self._jobs[job_id] = job

        # 启动独立 stdout/stderr 异步泵与退出监控任务，确保排空管道后再置位完成事件
        if proc.stdout is not None:
            job.reader_tasks.append(
                asyncio.create_task(
                    self._pump_stream(job.stdout_ring, proc.stdout),
                    name=f"vnag-job-stdout-{job_id}",
                )
            )
        if proc.stderr is not None:
            job.reader_tasks.append(
                asyncio.create_task(
                    self._pump_stream(job.stderr_ring, proc.stderr),
                    name=f"vnag-job-stderr-{job_id}",
                )
            )
        job.wait_task = asyncio.create_task(
            self._wait_job(job, proc),
            name=f"vnag-job-wait-{job_id}",
        )
        return job_id

    async def run_foreground(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        label: str,
        kind: str = "shell",
        timeout_ms: int = 120_000,
        env: Mapping[str, str] | None = None,
    ) -> ForegroundResult:
        """
        执行前台命令并在超时时自动晋升为后台任务。

        在 timeout_ms 内完成时消费并返回有界输出环保留的文本与退出码；超时未结束时不杀进程，
        执行一次增量消费读后返回 promoted=True 及对应 job_id；收到取消信号时强杀进程树。
        """
        if timeout_ms <= 0:
            raise ValueError("timeout_ms 必须大于 0")

        job_id: str = await self.start_process(
            argv,
            cwd=cwd,
            label=label,
            kind=kind,
            env=env,
        )
        job: _ManagedJob = self._jobs[job_id]
        promoted: bool = False

        try:
            async with asyncio.timeout(timeout_ms / 1000.0):
                await job.done_event.wait()
        except TimeoutError:
            promoted = True
        except asyncio.CancelledError:
            # 前台显式取消时立即清理整棵子进程树，避免产生孤儿进程
            await asyncio.shield(self.kill_job(job_id, reason="cancelled"))
            raise

        stdout, stdout_lossy = job.stdout_ring.consume()
        stderr, stderr_lossy = job.stderr_ring.consume()
        if not promoted:
            job.release_runtime_handles()

        return ForegroundResult(
            job_id=job_id,
            promoted=promoted,
            stdout=stdout,
            stderr=stderr,
            stdout_lossy=stdout_lossy,
            stderr_lossy=stderr_lossy,
            exit_code=None if promoted else job.exit_code,
            signal=None if promoted else job.signal_name,
            timeout_ms=timeout_ms,
        )

    async def read_output(
        self,
        job_id: str,
        *,
        wait: bool = False,
        timeout_ms: int = 30_000,
    ) -> JobOutput:
        """按增量游标读取任务输出；wait=True 时等待结束或超时，超时不会终止任务。"""
        job: _ManagedJob = self._require_job(job_id)
        if timeout_ms <= 0:
            raise ValueError("timeout_ms 必须大于 0")

        timed_out: bool = False
        if wait and not job.done_event.is_set():
            try:
                async with asyncio.timeout(timeout_ms / 1000.0):
                    await job.done_event.wait()
            except TimeoutError:
                timed_out = True

        stdout, stdout_lossy = job.stdout_ring.consume()
        stderr, stderr_lossy = job.stderr_ring.consume()
        if job.done_event.is_set():
            job.release_runtime_handles()

        return JobOutput(
            snapshot=job.snapshot(),
            stdout=stdout,
            stderr=stderr,
            stdout_lossy=stdout_lossy,
            stderr_lossy=stderr_lossy,
            timed_out=timed_out,
        )

    def get_job(self, job_id: str) -> JobSnapshot | None:
        """按 job_id 查询任务状态快照，不存在时返回 None。"""
        job: _ManagedJob | None = self._jobs.get(job_id)
        return job.snapshot() if job is not None else None

    def list_jobs(self) -> list[JobSnapshot]:
        """按启动时间先后返回全部托管任务的状态快照列表。"""
        return [job.snapshot() for job in self._jobs.values()]

    async def kill_job(self, job_id: str, *, reason: str = "") -> JobSnapshot:
        """幂等终止指定任务的整棵进程树并等待状态结算。"""
        job: _ManagedJob = self._require_job(job_id)
        if job.done_event.is_set():
            return job.snapshot()

        job.kill_requested = True
        if reason:
            job.kill_reason = reason

        if job.proc is not None:
            await _terminate_process_tree(
                job.proc,
                grace_seconds=self._kill_grace_seconds,
            )

        # 等待退出与管道排空；若孤立孙进程仍持有管道句柄，超时后同步取消读泵与等待任务
        try:
            async with asyncio.timeout(max(1.0, self._kill_grace_seconds + 1.0)):
                await job.done_event.wait()
        except TimeoutError:
            pending: list[asyncio.Task[None]] = list(job.reader_tasks)
            if job.wait_task is not None:
                pending.append(job.wait_task)
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if not job.done_event.is_set():
                job.mark_killed(suffix="cleanup timed out")
                job.done_event.set()

        job.release_runtime_handles()
        return job.snapshot()

    async def close(self) -> None:
        """关闭任务管理器，终止全部仍在运行的子进程树并有界回收后台任务。"""
        self._closed = True
        running_ids: list[str] = [
            job_id
            for job_id, job in self._jobs.items()
            if not job.done_event.is_set()
        ]
        for job_id in running_ids:
            with suppress(Exception):
                await self.kill_job(job_id, reason="manager_closed")

        wait_tasks: list[asyncio.Task[None]] = [
            job.wait_task
            for job in self._jobs.values()
            if job.wait_task is not None and not job.wait_task.done()
        ]
        if wait_tasks:
            for task in wait_tasks:
                task.cancel()
            with suppress(TimeoutError):
                async with asyncio.timeout(max(1.0, self._kill_grace_seconds)):
                    await asyncio.gather(*wait_tasks, return_exceptions=True)

        for job in self._jobs.values():
            job.stdout_ring.clear()
            job.stderr_ring.clear()
            job.release_runtime_handles()

    def _require_job(self, job_id: str) -> _ManagedJob:
        job: _ManagedJob | None = self._jobs.get(job_id)
        if job is None:
            raise JobError(f"未找到后台任务: {job_id}")
        return job

    async def _pump_stream(
        self,
        ring: _BoundedOutputRing,
        stream: asyncio.StreamReader,
    ) -> None:
        """增量解码子进程输出管道并写入对应输出环，防止多字节 UTF-8 跨块截断。"""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk: bytes = await stream.read(4096)
            if not chunk:
                break
            ring.append(decoder.decode(chunk, final=False).replace("\r\n", "\n"))
        tail: str = decoder.decode(b"", final=True).replace("\r\n", "\n")
        if tail:
            ring.append(tail)

    async def _wait_job(
        self,
        job: _ManagedJob,
        proc: asyncio.subprocess.Process,
    ) -> None:
        """等待进程退出与全部输出泵结束，统一结算最终状态与退出详情。"""
        try:
            returncode: int = await proc.wait()
            if job.reader_tasks:
                await asyncio.gather(*job.reader_tasks, return_exceptions=True)

            job.exit_code = returncode
            job.signal_name = _signal_name_from_returncode(returncode)
            job.finished_at = time.time()

            if job.kill_requested or job.signal_name is not None:
                job.status = "killed"
                if job.signal_name is not None:
                    job.detail = f"signal: {job.signal_name}"
                elif job.kill_reason:
                    job.detail = f"killed ({job.kill_reason})"
                else:
                    job.detail = f"exit code: {returncode}"
            else:
                job.status = "completed"
                job.detail = f"exit code: {returncode}"
        except asyncio.CancelledError:
            job.mark_killed()
        except BaseException as exc:
            job.status = "failed"
            job.detail = str(exc)
            job.finished_at = time.time()
        finally:
            job.done_event.set()
