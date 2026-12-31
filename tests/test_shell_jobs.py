from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
import re
import sys
from threading import Event
import time

import pytest

from vnag import shell
from vnag.object import ToolError
from vnag.policy import PathPolicy, use_path_policy
from vnag.profile import SHELL_TOOL
from vnag.shell import ShellJobs
from vnag.spill import spill_tool_output, use_spill_dir
from vnag.task import TaskOwner
from vnag.tools.terminal_tools import job_kill_tool, job_list_tool, job_output_tool, shell_tool


@pytest.fixture
def jobs() -> Iterator[ShellJobs]:
    with closing(ShellJobs()) as registry:
        yield registry


@pytest.fixture
def policy(tmp_path: Path) -> PathPolicy:
    return PathPolicy(tmp_path, sandbox_mode="danger-full-access")


def _start(jobs: ShellJobs, policy: PathPolicy, owner: TaskOwner, command: str) -> str:
    receipt = jobs.run(command, "", 1, policy, owner, background=True)
    assert re.fullmatch(rf"started background job {SHELL_TOOL}-[a-f0-9]{{16}}", receipt)
    return receipt.split()[-1]


def test_platform_schema_order_and_validation() -> None:
    assert shell_tool.name == ("pwsh" if sys.platform == "win32" else "bash")
    assert shell_tool.parameters["required"] == ["description", "command"]
    assert list(shell_tool.parameters["properties"]) == [
        "description", "command", "timeoutMs", "workdir", "run_in_background", "sandbox_permissions", "justification",
    ]
    assert job_output_tool.parameters["required"] == job_kill_tool.parameters["required"] == ["job_id"]
    assert job_list_tool.parameters == {"type": "object", "properties": {}}
    assert shell_tool.validate_arguments({"command": "echo ok", "unknown": 1}) == {"command": "echo ok"}
    assert shell_tool.validate_arguments({"command": "echo ok", "timeoutMs": 0.5})["timeout_ms"] == 0.5
    assert job_output_tool.validate_arguments({"job_id": "id", "timeout_ms": 800_000})["timeout_ms"] == 600_000
    assert shell_tool.validate_arguments({"command": "\u0085"}) == {"command": "\u0085"}
    assert job_list_tool.read_only and job_list_tool.concurrency_safe
    assert job_output_tool.read_only and not job_output_tool.concurrency_safe
    assert not job_kill_tool.read_only and not job_kill_tool.concurrency_safe


@pytest.mark.parametrize("arguments", [
    {}, {"command": "\ufeff"}, {"command": " "}, {"description": "", "command": "true"}, {"command": 1}, {"command": "true", "workdir": 0},
    {"command": "true", "timeoutMs": 0}, {"command": "true", "timeoutMs": float("inf")},
    {"command": "true", "timeoutMs": True}, {"command": "true", "run_in_background": 1},
])
def test_invalid_shell_input_does_not_start(arguments: dict[str, object]) -> None:
    with pytest.raises(ToolError, match="^Error: invalid arguments:"):
        shell_tool.execute(arguments)


def test_job_argument_and_registration_errors(policy: PathPolicy) -> None:
    with use_path_policy(policy), pytest.raises(ToolError, match="background jobs unavailable"):
        shell_tool.execute({"command": "echo no", "run_in_background": True})
    with pytest.raises(ToolError, match="invalid job_id"):
        job_kill_tool.execute({"job_id": ""})
    with pytest.raises(ToolError, match="positive number of milliseconds"):
        job_output_tool.execute({"job_id": "id", "timeout_ms": -1})
    with pytest.raises(ToolError, match="unknown job missing"):
        job_output_tool.execute({"job_id": "missing"})


def test_owner_identity_and_settlement(jobs: ShellJobs, policy: PathPolicy) -> None:
    owner = TaskOwner("same")
    other = TaskOwner("same")
    job_id = _start(jobs, policy, owner, "echo sample; exit 9")
    assert jobs.list_jobs(other) == "(no background jobs)"
    for operation in (jobs.output, jobs.kill):
        with pytest.raises(ToolError, match="another session"):
            operation(other, job_id)
    receipt = jobs.output(owner, job_id, wait=True)
    assert receipt.replace("\r\n", "\n") == "sample\n[status: completed, exit code: 9]"
    assert jobs.output(owner, job_id) == "(no new output)\n[status: completed, exit code: 9]"
    assert jobs.list_jobs(owner) == f"{job_id} [{SHELL_TOOL}] completed — echo sample; exit 9"
    assert jobs.kill(owner, job_id) == f"job {job_id} had already finished [status: completed, exit code: 9]"
    assert not jobs.notices(owner)
    jobs.discard(owner)
    assert jobs.list_jobs(owner) == "(no background jobs)"
    with pytest.raises(ToolError, match="closed"):
        _start(jobs, policy, owner, "echo no")


def _wait_for_file(path: Path) -> None:
    deadline = time.monotonic() + 5
    while not path.is_file():
        assert time.monotonic() < deadline, path
        time.sleep(0.01)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 信号与进程组")
def test_kill_wait_and_close(jobs: ShellJobs, policy: PathPolicy) -> None:
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "touch ready; exec sleep 30")
    _wait_for_file(policy.cwd / "ready")
    assert jobs.output(owner, job_id, wait=True, timeout_ms=10) == "(no new output)\n[status: running]"
    assert jobs.kill(owner, job_id, "stop fixture") == f"requested cancellation of job {job_id}"
    assert jobs.output(owner, job_id, wait=True) == "(no new output)\n[status: killed, signal: SIGTERM; stop fixture]"
    assert not jobs.notices(owner)
    _start(jobs, policy, owner, "exec sleep 30")
    jobs.close()
    assert jobs.list_jobs(owner) == "(no background jobs)"


@pytest.mark.skipif(sys.platform == "win32", reason="Bash 语法")
def test_limit_precedes_spawn_and_foreground_degrades(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = TaskOwner("owner")
    monkeypatch.setattr(shell, "_MAX_RUNNING", 1)
    _start(jobs, policy, owner, "exec sleep 30")
    with pytest.raises(ToolError, match="background job limit reached"):
        _start(jobs, policy, owner, "touch unexpected")
    assert not (policy.cwd / "unexpected").exists()
    result = jobs.run("exec sleep 30", "", 500, policy, owner, background=False)
    assert "[timed out after 500ms]" in result
    assert "moved to background" not in result
    assert len(jobs.list_jobs(owner).splitlines()) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Bash 语法")
def test_job_spill_and_incremental_read(jobs: ShellJobs, policy: PathPolicy, tmp_path: Path) -> None:
    owner = TaskOwner("owner")
    with use_spill_dir(tmp_path / "out"):
        job_id = _start(jobs, policy, owner, "printf '%070000d' 0; printf err >&2")
    text = jobs.output(owner, job_id, wait=True)
    path, = (tmp_path / "out").iterdir()
    assert text == (
        "0" * 64_000 + "\n[stderr]\nerr\n"
        f"[some output was dropped from memory; full output: {path}]\n[status: completed, exit code: 0]"
    )
    assert path.read_bytes() == b"0" * 70_000
    assert jobs.output(owner, job_id).startswith("(no new output)")


def test_shell_retention_counts_utf16_units_and_reports_dropped_bytes(tmp_path: Path) -> None:
    content = "界🙂" * 16_661
    assert spill_tool_output(content, tool_name=SHELL_TOOL, spill_dir=tmp_path) == content
    content += "🙂"
    result = spill_tool_output(content, tool_name=SHELL_TOOL, spill_dir=tmp_path)
    text, footer = result.rsplit("\n\n", 1)
    first, last = text.split("\n\n[...]\n\n")
    omitted = len(content.encode()) - len((first + last).encode())
    assert content.startswith(first) and content.endswith(last)
    assert f"Omitted {omitted} bytes. Full formatted result stored at:" in footer
    assert footer.endswith("Use read with offset/limit, or grep this path to search within it.)")
    path, = tmp_path.iterdir()
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 启动错误")
def test_background_spawn_failure_is_consumed_once(jobs: ShellJobs, policy: PathPolicy) -> None:
    owner = TaskOwner("owner")
    start = jobs.run("true", "missing", 500, policy, owner, background=True)
    job_id = start.split()[-1]
    assert jobs.output(owner, job_id, wait=True) == (
        "[stderr]\nsubprocess failed before reporting an outcome: Error: spawn bash ENOENT\n"
        "[status: killed, killed before exit]"
    )
    assert jobs.output(owner, job_id) == "(no new output)\n[status: killed, killed before exit]"
    assert jobs.kill(owner, job_id) == f"job {job_id} had already finished [status: killed, killed before exit]"
    with pytest.raises(ToolError, match="working directory does not exist"):
        jobs.run("true", "missing", 500, policy, owner, background=False)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 工作目录与系统错误")
@pytest.mark.parametrize(("workdir", "error"), [
    ("missing/..", "the program or the working directory does not exist (spawn bash ENOENT)"),
    ("plain/..", "spawn ENOTDIR"),
])
@pytest.mark.parametrize("via_link", [False, True], ids=["direct", "symlink"])
def test_shell_workdir_checks_intermediate_directories(
    policy: PathPolicy, workdir: str, error: str, *, via_link: bool,
) -> None:
    (policy.cwd / "plain").touch()
    if via_link:
        (policy.cwd / "link").symlink_to(workdir, target_is_directory=True)
        workdir = "link"
    with use_path_policy(policy), pytest.raises(ToolError) as caught:
        shell_tool.execute({"command": "printf reached > sentinel", "workdir": workdir})

    assert str(caught.value) == f'Error: cannot start "bash": {error}'
    assert not (policy.cwd / "sentinel").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 符号链接")
def test_shell_workdir_uses_physical_link_parent(policy: PathPolicy) -> None:
    parent = policy.cwd / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    (policy.cwd / "link").symlink_to(child, target_is_directory=True)

    with use_path_policy(policy):
        assert shell_tool.execute({"command": "pwd -P", "workdir": "link/.."}) == f"{parent}\n"


def test_cancel_during_prepare_never_starts_a_command(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()

    def prepare(argv: list[str], policy: PathPolicy) -> list[str]:
        entered.set()
        if not release.wait(5):
            raise TimeoutError("未收到测试取消信号")
        return argv

    monkeypatch.setattr(shell, "wrap_command", prepare)
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "echo unexpected > unexpected")
    try:
        assert entered.wait(5)
        jobs.kill(owner, job_id, "stop preparation")
    finally:
        release.set()
    result = jobs.output(owner, job_id, wait=True)
    assert "[status: killed," in result and "stop preparation" in result
    assert not (policy.cwd / "unexpected").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Bash 语法")
def test_live_job_reports_spill_before_finishing(jobs: ShellJobs, policy: PathPolicy, tmp_path: Path) -> None:
    command = "printf '%070000d' 0; touch ready; while [ ! -f finish ]; do sleep 0.02; done"
    owner = TaskOwner("live")
    with use_spill_dir(tmp_path / "out"):
        job_id = _start(jobs, policy, owner, command)
    _wait_for_file(tmp_path / "ready")
    deadline = time.monotonic() + 5
    while True:
        result = jobs.output(owner, job_id)
        if "(no new output)" not in result:
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
    path, = (tmp_path / "out").iterdir()
    assert f"full output: {path}]\n[status: running]" in result
    assert path.read_bytes() == b"0" * 70_000
    (tmp_path / "finish").touch()
    assert jobs.output(owner, job_id, wait=True) == "(no new output)\n[status: completed, exit code: 0]"


def test_foreground_preparation_deadline_does_not_publish_job(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wait_for_stop(command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: Event) -> None:
        assert stop.wait(5)
        raise ToolError("tool call aborted")

    monkeypatch.setattr(shell, "_start_shell", wait_for_stop)
    result = jobs.run("echo test", "", 50, policy, None, background=False)
    assert result == "(no output)\n[timed out after 50ms]"
    assert jobs.list_jobs(None) == "(no background jobs)"


@pytest.mark.parametrize(("command", "label"), [
    ("a" * 120, "a" * 120),
    ("a" * 121, "a" * 119 + "…"),
    ("  one\ntwo", "one…"),
    ("a" + "🙂" * 60, "a" + "🙂" * 59 + "…"),
])
def test_job_notice_bounds_first_line_in_utf16(command: str, label: str, policy: PathPolicy) -> None:
    job = shell._ShellJob(command, TaskOwner("notice"), policy)
    job.notice_pending = True
    job.status = "completed"
    job.done.set()
    job.output.append(0, b"output\n")
    assert job.notice() == f"background job {job.id} ({SHELL_TOOL}: {label}) finished [status: completed]. Output:\noutput"
    assert not job.notice()
