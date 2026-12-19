import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from vnag.job import ForegroundResult, JobError, JobManager, JobOutput


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_job_manager_foreground_complete_and_nonzero_exit(tmp_path: Path) -> None:
    async def _run() -> None:
        manager = JobManager()
        try:
            res: ForegroundResult = await manager.run_foreground(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('hello stdout'); print('warn stderr', file=sys.stderr); sys.exit(7)",
                ],
                cwd=tmp_path,
                label="test exit 7",
                timeout_ms=10_000,
            )
            assert res.promoted is False
            assert res.exit_code == 7
            assert "hello stdout" in res.stdout
            assert "warn stderr" in res.stderr
            snap = manager.get_job(res.job_id)
            assert snap is not None
            assert snap.status == "completed"
            assert snap.exit_code == 7
        finally:
            await manager.close()

    asyncio.run(_run())


def test_job_manager_bounded_ring_lossy_and_utf8_tail_safety(tmp_path: Path) -> None:
    async def _run() -> None:
        manager = JobManager(max_ring_bytes=64)
        try:
            script: str = "print('中' * 80 + 'END_MARKER')"
            res: ForegroundResult = await manager.run_foreground(
                [sys.executable, "-X", "utf8", "-c", script],
                cwd=tmp_path,
                label="overflow output",
                timeout_ms=10_000,
            )
            assert res.promoted is False
            assert res.stdout_lossy is True
            assert res.stderr_lossy is False
            assert res.stderr == ""
            assert "END_MARKER" in res.stdout
            assert "\ufffd" not in res.stdout
        finally:
            await manager.close()

    asyncio.run(_run())


def test_job_manager_foreground_timeout_promotes_and_incremental_cursor(
    tmp_path: Path,
) -> None:
    gate_file: Path = tmp_path / "release.flag"
    ready_file: Path = tmp_path / "ready.flag"
    script: str = (
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('1', encoding='utf-8')\n"
        "print('phase-1', flush=True)\n"
        f"gate = pathlib.Path({str(gate_file)!r})\n"
        "while not gate.exists():\n"
        "    time.sleep(0.02)\n"
        "print('phase-2', flush=True)\n"
    )

    async def _run() -> None:
        manager = JobManager()
        try:
            res: ForegroundResult = await manager.run_foreground(
                [sys.executable, "-c", script],
                cwd=tmp_path,
                label="promote test",
                timeout_ms=250,
            )
            assert res.promoted is True
            assert res.exit_code is None

            snap = manager.get_job(res.job_id)
            assert snap is not None
            assert snap.status == "running"

            # 等子进程写入就绪标志并释放闸门，再经增量游标等待完成
            deadline: float = time.monotonic() + 5.0
            while not ready_file.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            gate_file.write_text("go", encoding="utf-8")

            out: JobOutput = await manager.read_output(
                res.job_id,
                wait=True,
                timeout_ms=10_000,
            )
            assert out.timed_out is False
            assert out.snapshot.status == "completed"
            assert out.snapshot.exit_code == 0
            combined: str = res.stdout + out.stdout
            assert combined.count("phase-1") == 1
            assert combined.count("phase-2") == 1

            # 二次读取增量游标应无重复输出
            second: JobOutput = await manager.read_output(res.job_id, wait=False)
            assert second.stdout == ""
            assert second.stderr == ""
        finally:
            await manager.close()

    asyncio.run(_run())


def test_job_manager_kills_entire_process_tree(tmp_path: Path) -> None:
    child_pid_file: Path = tmp_path / "grandchild.pid"
    parent_script: str = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )

    async def _run() -> None:
        manager = JobManager(kill_grace_seconds=0.3)
        try:
            job_id: str = await manager.start_process(
                [sys.executable, "-c", parent_script],
                cwd=tmp_path,
                label="tree kill test",
            )

            deadline: float = time.monotonic() + 10.0
            while not child_pid_file.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert child_pid_file.exists()
            grandchild_pid: int = int(
                child_pid_file.read_text(encoding="utf-8").strip()
            )
            assert _pid_is_alive(grandchild_pid) is True

            snap = await manager.kill_job(job_id, reason="stop tree")
            assert snap.status == "killed"

            # 给操作系统短暂回收时间，验证孙进程同样已终止
            kill_deadline: float = time.monotonic() + 5.0
            while _pid_is_alive(grandchild_pid) and time.monotonic() < kill_deadline:
                await asyncio.sleep(0.05)
            assert _pid_is_alive(grandchild_pid) is False
        finally:
            await manager.close()

    asyncio.run(_run())


def test_job_manager_unknown_job_and_close_rejects_new_start(tmp_path: Path) -> None:
    async def _run() -> None:
        manager = JobManager()
        with pytest.raises(JobError):
            await manager.read_output("job-missing")
        with pytest.raises(JobError):
            await manager.kill_job("job-missing")

        await manager.close()
        with pytest.raises(JobError):
            await manager.start_process(
                [sys.executable, "-c", "print(1)"],
                cwd=tmp_path,
                label="after close",
            )

    asyncio.run(_run())


def test_job_manager_start_racing_with_close_cleans_up_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn_entered = asyncio.Event()
    release_spawn = asyncio.Event()
    spawned_pids: list[int] = []
    real_exec = asyncio.create_subprocess_exec

    async def _gated_exec(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        proc = await real_exec(*args, **kwargs)  # type: ignore[arg-type]
        if args and args[0] == sys.executable:
            spawned_pids.append(proc.pid)
            spawn_entered.set()
            await release_spawn.wait()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _gated_exec)

    async def _run() -> None:
        manager = JobManager(kill_grace_seconds=0.3)
        start_task = asyncio.create_task(
            manager.start_process(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                label="racing start",
            )
        )
        await asyncio.wait_for(spawn_entered.wait(), timeout=5.0)
        await manager.close()
        release_spawn.set()

        with pytest.raises(JobError, match="已关闭"):
            await start_task

        assert manager.list_jobs() == []
        assert len(spawned_pids) == 1
        deadline: float = time.monotonic() + 5.0
        while _pid_is_alive(spawned_pids[0]) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert _pid_is_alive(spawned_pids[0]) is False

    asyncio.run(_run())


def test_job_manager_foreground_cancel_and_parent_exit_pipe_holder_close(
    tmp_path: Path,
) -> None:
    pid_file: Path = tmp_path / "fg_cancel.pid"
    fg_script: str = (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )

    child_pid_file: Path = tmp_path / "orphan_pipe.pid"
    parent_exit_script: str = (
        "import pathlib, subprocess, sys\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid), encoding='utf-8')\n"
    )

    async def _run() -> None:
        # 1. 前台取消必须终止子进程
        manager = JobManager(kill_grace_seconds=0.3)
        try:
            task = asyncio.create_task(
                manager.run_foreground(
                    [sys.executable, "-c", fg_script],
                    cwd=tmp_path,
                    label="fg cancel",
                    timeout_ms=30_000,
                )
            )
            deadline: float = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            fg_pid: int = int(pid_file.read_text(encoding="utf-8").strip())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            kill_deadline: float = time.monotonic() + 5.0
            while _pid_is_alive(fg_pid) and time.monotonic() < kill_deadline:
                await asyncio.sleep(0.05)
            assert _pid_is_alive(fg_pid) is False
        finally:
            await manager.close()

        # 2. 父进程先退出但孙进程仍持有管道句柄时，close() 必须在有限时间内完成不挂死
        manager2 = JobManager(kill_grace_seconds=0.2)
        job_id = await manager2.start_process(
            [sys.executable, "-c", parent_exit_script],
            cwd=tmp_path,
            label="parent exit early",
        )
        deadline2: float = time.monotonic() + 5.0
        while not child_pid_file.exists() and time.monotonic() < deadline2:
            await asyncio.sleep(0.02)
        orphan_pid: int = int(child_pid_file.read_text(encoding="utf-8").strip())

        await asyncio.wait_for(manager2.close(), timeout=5.0)
        snap = manager2.get_job(job_id)
        assert snap is not None
        assert snap.status in ("completed", "killed")

        # 测试进程自身确保不残留孤立子进程
        if _pid_is_alive(orphan_pid):
            if sys.platform == "win32":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(orphan_pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()
            else:
                os.kill(orphan_pid, 9)

    asyncio.run(_run())
