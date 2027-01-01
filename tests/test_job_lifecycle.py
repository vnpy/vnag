from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
import sys
from threading import Event
from typing import Literal
import time
from unittest.mock import Mock
from uuid import UUID

import pytest

from vnag import shell
from vnag.object import ToolError
from vnag.policy import PathPolicy
from vnag.profile import SHELL_TOOL
from vnag.shell import ShellJobs
from vnag.task import TaskOwner


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="使用 Bash 语法及 POSIX 进程信号")


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[tuple[ShellJobs, PathPolicy]]:
    with closing(ShellJobs()) as jobs:
        yield jobs, PathPolicy(tmp_path, sandbox_mode="danger-full-access")


def _start(jobs: ShellJobs, policy: PathPolicy, owner: TaskOwner | None, command: str) -> str:
    return jobs.run(command, "", 1, policy, owner, background=True).split()[-1]


def _wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_job_retries_uuid_collision_without_overwriting_live_job(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, policy = registry
    identifiers = iter(map(UUID, (
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "aaaaaaaa-aaaa-4aaa-8aaa-bbbbbbbbbbbb",
        "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
    )))
    monkeypatch.setattr(shell, "uuid4", lambda: next(identifiers))
    owner = TaskOwner("owner")
    live = _start(jobs, policy, owner, "exec sleep 3")
    finished = _start(jobs, policy, owner, "printf distinct")
    assert (live, finished) == (f"{SHELL_TOOL}-aaaaaaaaaaaa4aaa", f"{SHELL_TOOL}-bbbbbbbbbbbb4bbb")
    assert [row.split()[0] for row in jobs.list_jobs(owner).splitlines()] == [live, finished]
    assert jobs.output(owner, live) == "(no new output)\n[status: running]"
    assert jobs.output(owner, finished, wait=True) == "distinct\n[status: completed, exit code: 0]"


@pytest.mark.parametrize("steer_first", [False, True])
def test_job_output_abort_before_consuming_terminal_result(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch, *, steer_first: bool,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    command = "while [ ! -f release ]; do sleep 0.02; done; printf final"
    job_id = _start(jobs, policy, owner, command)
    aborted, entered, steered, released, commit = Event(), Event(), Event(), Event(), Event()
    original_wait = shell._ShellJob.wait

    def wait(
        job: shell._ShellJob, timeout_ms: float, *, steered: Callable[[], bool] | None = None,
    ) -> Literal["finished", "timeout", "steered"]:
        entered.set()
        result = original_wait(job, timeout_ms, steered=steered)
        released.set()
        assert commit.wait(5)
        return result

    monkeypatch.setattr(shell._ShellJob, "wait", wait)
    monkeypatch.setattr(shell, "get_cancel_check", lambda: aborted.is_set)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(jobs.output, owner, job_id, wait=True, steered=steered.is_set)
        try:
            assert entered.wait(5)
            if steer_first:
                steered.set()
                assert released.wait(5)
            (policy.cwd / "release").touch()
            assert released.wait(5)
            _wait_until(lambda: " completed " in jobs.list_jobs(owner))
            aborted.set()
        finally:
            commit.set()
        with pytest.raises(ToolError, match="tool call aborted"):
            result.result(timeout=5)

    [notice] = jobs.notices(owner)
    assert notice.endswith("finished [status: completed, exit code: 0]. Output:\nfinal")
    assert not jobs.notices(owner)


def test_job_output_records_the_steer_that_released_the_wait(registry: tuple[ShellJobs, PathPolicy]) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "exec sleep 30")
    steers = iter((True, False))
    result = jobs.output(owner, job_id, wait=True, steered=lambda: next(steers))
    assert result == "(no new output)\n[status: running, user steered]"


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_job_wait_rejects_invalid_timeout_without_consuming_output(
    registry: tuple[ShellJobs, PathPolicy], timeout: float,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "printf unconsumed")
    with pytest.raises(ToolError, match="invalid wait timeout: expected a positive number of milliseconds"):
        jobs.output(owner, job_id, wait=True, timeout_ms=timeout)

    assert jobs.output(owner, job_id, wait=True) == "unconsumed\n[status: completed, exit code: 0]"


def test_default_job_limit_is_ten_before_launch(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    allocate = Mock(wraps=shell.uuid4)
    monkeypatch.setattr(shell, "uuid4", allocate)
    ids = [_start(jobs, policy, owner, "exec sleep 30") for _ in range(10)]
    with pytest.raises(ToolError, match=r"background job limit reached for this owner \(limit: 10\)"):
        _start(jobs, policy, owner, "touch unexpected")

    assert allocate.call_count == 10
    assert [row.split()[0] for row in jobs.list_jobs(owner).splitlines()] == ids
    assert not (policy.cwd / "unexpected").exists()


def test_job_limit_counts_stopping_until_settlement(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    terminating, release = Event(), Event()
    terminate = shell._terminate_process_tree

    def hold_termination(process: subprocess.Popen[bytes], *, grace_seconds: float = 3.0) -> None:
        if not terminating.is_set():
            terminating.set()
            assert release.wait(5)
        terminate(process, grace_seconds=grace_seconds)

    monkeypatch.setattr(shell, "_MAX_RUNNING", 1)
    monkeypatch.setattr(shell, "_terminate_process_tree", hold_termination)
    job_id = _start(jobs, policy, owner, "touch ready; exec sleep 30")
    try:
        _wait_until((policy.cwd / "ready").is_file)
        assert jobs.kill(owner, job_id) == f"requested cancellation of job {job_id}"
        assert terminating.wait(5)
        assert " stopping " in jobs.list_jobs(owner)
        with pytest.raises(ToolError, match=r"\(limit: 1\)"):
            _start(jobs, policy, owner, "touch unexpected")
    finally:
        release.set()

    assert jobs.output(owner, job_id, wait=True).endswith("[status: killed, signal: SIGTERM]")
    _start(jobs, policy, owner, "printf replacement")
    assert not (policy.cwd / "unexpected").exists()


@pytest.mark.parametrize("terminal", ["completed", "killed", "failed"])
def test_job_limit_releases_every_terminal_status(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch, terminal: str,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    start_shell = shell._start_shell

    def start(
        command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: Event,
    ) -> subprocess.Popen[bytes]:
        if command == "fixture launch failure":
            raise ToolError("fixture launch failure")
        return start_shell(command, workdir, policy, owner, stop)

    commands = {
        "completed": "printf completed",
        "killed": "kill -TERM $$",
        "failed": "fixture launch failure",
    }
    monkeypatch.setattr(shell, "_MAX_RUNNING", 1)
    monkeypatch.setattr(shell, "_start_shell", start)
    finished = _start(jobs, policy, owner, commands[terminal])
    assert f"[status: {terminal}," in jobs.output(owner, finished, wait=True)
    replacement = _start(jobs, policy, owner, "printf replacement")
    assert jobs.output(owner, replacement, wait=True) == "replacement\n[status: completed, exit code: 0]"


def test_job_limits_are_per_owner_instance_and_host(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, policy = registry
    monkeypatch.setattr(shell, "_MAX_RUNNING", 1)
    owners = [TaskOwner("shared"), TaskOwner("shared"), TaskOwner("other"), None]
    for owner in owners:
        job_id = _start(jobs, policy, owner, "exec sleep 30")
        assert jobs.list_jobs(owner).split()[0] == job_id
        with pytest.raises(ToolError, match=r"\(limit: 1\)"):
            _start(jobs, policy, owner, "touch unexpected")

    assert not (policy.cwd / "unexpected").exists()


def test_timed_out_or_aborted_wait_leaves_job_and_later_notice(
    registry: tuple[ShellJobs, PathPolicy], monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    command = "while [ ! -f release ]; do sleep 0.02; done; printf final"
    job_id = _start(jobs, policy, owner, command)
    for _ in range(3):
        assert jobs.output(owner, job_id, wait=True, timeout_ms=5) == "(no new output)\n[status: running]"

    aborted, waiting = Event(), Event()

    def is_aborted() -> bool:
        waiting.set()
        return aborted.is_set()

    monkeypatch.setattr(shell, "get_cancel_check", lambda: is_aborted)
    with ThreadPoolExecutor(max_workers=1) as executor:
        wait = executor.submit(jobs.output, owner, job_id, wait=True)
        assert waiting.wait(5)
        aborted.set()
        with pytest.raises(ToolError, match="tool call aborted"):
            wait.result(timeout=5)
        with pytest.raises(ToolError, match="tool call aborted"):
            jobs.output(owner, job_id, wait=True)

    assert " running " in jobs.list_jobs(owner)
    assert not jobs.notices(owner)
    (policy.cwd / "release").touch()
    _wait_until(lambda: " completed " in jobs.list_jobs(owner))
    [notice] = jobs.notices(owner)
    assert notice.endswith("finished [status: completed, exit code: 0]. Output:\nfinal")
    assert not jobs.notices(owner)


def test_short_wait_does_not_remove_other_waits_terminal_receipt(
    registry: tuple[ShellJobs, PathPolicy],
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    command = "while [ ! -f release ]; do sleep 0.02; done; printf final"
    job_id = _start(jobs, policy, owner, command)
    entered = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        def patient() -> bool:
            entered.set()
            return False

        pending = executor.submit(jobs.output, owner, job_id, wait=True, steered=patient)
        assert entered.wait(5)
        assert jobs.output(owner, job_id, wait=True, timeout_ms=5) == "(no new output)\n[status: running]"
        assert not pending.done()
        (policy.cwd / "release").touch()
        assert pending.result(timeout=5) == "final\n[status: completed, exit code: 0]"

    assert not jobs.notices(owner)


def test_parallel_job_waits_release_for_steer_and_notify_once(
    registry: tuple[ShellJobs, PathPolicy],
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    command = "printf 'partial\\n'; while [ ! -f release ]; do sleep 0.02; done; printf final"
    job_id = _start(jobs, policy, owner, command)
    job = jobs._find(job_id, owner)

    def output_collected() -> bool:
        with job.lock:
            return job.output.offsets[0] == len(b"partial\n")

    _wait_until(output_collected)
    steered = Event()

    def read(entered: Event) -> str:
        def should_release() -> bool:
            entered.set()
            return steered.is_set()

        return jobs.output(owner, job_id, wait=True, steered=should_release)

    first_registered, second_registered = Event(), Event()
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(read, first_registered)
        second = executor.submit(read, second_registered)
        assert first_registered.wait(5) and second_registered.wait(5)
        steered.set()
        assert {first.result(timeout=5), second.result(timeout=5)} == {
            "partial\n[status: running, user steered]", "(no new output)\n[status: running, user steered]",
        }

    assert not jobs.notices(owner)
    (policy.cwd / "release").touch()
    _wait_until(lambda: " completed " in jobs.list_jobs(owner))
    [notice] = jobs.notices(owner)
    assert notice.endswith("finished [status: completed, exit code: 0]. Output:\nfinal")
    assert not jobs.notices(owner)


def test_job_collect_refreshes_both_spill_paths_without_new_bytes(tmp_path: Path) -> None:
    output = shell._JobOutput()
    stdout = shell._TailPipeCapture(4, tmp_path, "stdout")
    stderr = shell._TailPipeCapture(4, tmp_path, "stderr")
    streams = (stdout, stderr)
    try:
        stdout.append(b"abcdefgh")
        output.collect(streams)
        first, = tmp_path.iterdir()
        assert output.paths == [str(first)]

        stderr.append(b"123456")
        output.collect(streams)
        second, = set(tmp_path.iterdir()) - {first}
        assert output.render(consume=False) == (
            f"efgh\n[stderr]\n3456\n[some output was dropped from memory; full output: {first}, {second}]"
        )

        stdout.abandon()
        output.collect(streams)
        assert output.paths == [str(second)]
        stderr.abandon()
        output.collect(streams)
        assert not output.paths and not list(tmp_path.iterdir())
        assert output.render(consume=True) == (
            "efgh\n[stderr]\n3456\n[some output was dropped from memory; full output: (unavailable)]"
        )
    finally:
        for stream in streams:
            stream.abandon()


def test_job_wait_on_terminal_output_withdraws_only_its_notice(
    registry: tuple[ShellJobs, PathPolicy],
) -> None:
    jobs, policy = registry
    owner = TaskOwner("owner")
    first = _start(jobs, policy, owner, "printf 'out\\n'; printf warn >&2; exit 71")
    second = _start(jobs, policy, owner, "printf other")
    _wait_until(lambda: jobs.list_jobs(owner).count("] completed ") == 2)
    assert jobs.output(owner, first, wait=True) == "out\n[stderr]\nwarn\n[status: completed, exit code: 71]"
    assert jobs.output(owner, first) == "(no new output)\n[status: completed, exit code: 71]"
    assert jobs.notices(owner) == [
        f"background job {second} ({SHELL_TOOL}: printf other) finished [status: completed, exit code: 0]. Output:\nother"
    ]
    assert not jobs.notices(owner)
