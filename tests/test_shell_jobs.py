from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from threading import Event, Thread
import time
from typing import Literal, cast
from unittest.mock import Mock

import pytest

from vnag import sandbox, shell
from vnag.engine import AgentEngine
from vnag.profile import coding_profile
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.interaction import ToolContext, use_tool_context
from vnag.local import LocalTool
from vnag.object import Profile, ToolCall, ToolError, ToolSchema
from vnag.policy import FileSandboxMode, PathPolicy, use_path_policy
from vnag.profile import CODING_CORE_TOOLS, SHELL_TOOL, build_tool_contracts
from vnag.shell import ShellJobs
from vnag.spill import spill_tool_output, use_spill_dir
from vnag.subagent import ToolDirectory
from vnag.task import TaskOwner
from vnag.tools.terminal_tools import job_kill_tool, job_list_tool, job_output_tool, shell_tool


@pytest.fixture
def jobs() -> Iterator[ShellJobs]:
    with closing(ShellJobs()) as registry:
        yield registry


@pytest.fixture
def policy(tmp_path: Path) -> PathPolicy:
    return PathPolicy(tmp_path, sandbox_mode="danger-full-access")


@pytest.fixture
def shell_engine(tmp_path: Path) -> Iterator[AgentEngine]:
    with closing(AgentEngine(OpenaiGateway(), home_dir=tmp_path / "runtime")) as engine:
        engine.init()
        yield engine


def _start(jobs: ShellJobs, policy: PathPolicy, owner: TaskOwner | None, command: str) -> str:
    receipt = jobs.run(command, "", 1, policy, owner, background=True)
    assert re.fullmatch(rf"started background job {SHELL_TOOL}-[a-f0-9]{{16}}", receipt)
    return receipt.split()[-1]


def test_platform_schema_order_and_validation() -> None:
    assert shell_tool.name == ("pwsh" if sys.platform == "win32" else "bash")
    assert ("$env:DSH_*" if SHELL_TOOL == "pwsh" else "$DSH_*") in shell_tool.description
    assert "moves to the background as a job instead of being killed" in shell_tool.parameters["properties"]["timeoutMs"]["description"]
    assert shell_tool.parameters["required"] == ["description", "command"]
    assert list(shell_tool.parameters["properties"]) == [
        "description", "command", "timeoutMs", "workdir", "run_in_background", "sandbox_permissions", "justification",
    ]
    assert job_output_tool.parameters["required"] == job_kill_tool.parameters["required"] == ["job_id"]
    assert job_list_tool.parameters == {"type": "object", "properties": {}}
    assert shell_tool.validate_arguments({"command": "echo ok", "unknown": 1}) == {"command": "echo ok"}
    assert shell_tool.validate_arguments({"command": "echo ok", "timeoutMs": 0.5})["timeout_ms"] == 0.5
    assert shell_tool.validate_arguments({"command": "echo ok", "timeoutMs": 800_000})["timeout_ms"] == 600_000
    assert job_output_tool.validate_arguments({"job_id": "id", "timeout_ms": 800_000})["timeout_ms"] == 600_000
    assert shell_tool.validate_arguments({"command": "\u0085"}) == {"command": "\u0085"}
    assert job_list_tool.read_only and job_list_tool.concurrency_safe
    assert job_output_tool.read_only and not job_output_tool.concurrency_safe
    assert not job_kill_tool.read_only and not job_kill_tool.concurrency_safe


@pytest.mark.parametrize("arguments", [
    {}, {"command": "\ufeff"}, {"command": " "}, {"description": "", "command": "true"}, {"command": 1}, {"command": "true", "workdir": 0},
    {"command": "true", "timeoutMs": 0},
    {"command": "true", "timeoutMs": True}, {"command": "true", "run_in_background": 1},
])
def test_invalid_shell_input_does_not_start(arguments: dict[str, object]) -> None:
    with pytest.raises(ToolError, match="^Error: invalid arguments:"):
        shell_tool.execute(arguments)


@pytest.mark.parametrize("timeout", [float("inf"), float("nan")])
def test_shell_rejects_nonfinite_timeout(timeout: float) -> None:
    with pytest.raises(ToolError, match="^Error: tool execution arguments must be losslessly JSON-serializable$"):
        shell_tool.execute({"command": "echo unexpected", "timeoutMs": timeout})


@pytest.mark.parametrize(("arguments", "message"), [
    ({}, 'missing required property "command"'),
    ({"description": "d"}, 'missing required property "command"'),
    ({"command": 42, "description": "d"}, '"command" must be a string'),
    ({"command": "x", "description": None}, '"description" must be a string'),
    ({"command": "x", "description": 7}, '"description" must be a string'),
    ({"command": "x", "description": "d", "timeoutMs": "soon"}, '"timeoutMs" must be a number'),
    ({"command": "x", "description": "d", "workdir": 7}, '"workdir" must be a string'),
    ({"command": "x", "description": "d", "run_in_background": "yes"}, '"run_in_background" must be a boolean'),
    ({"command": "  ", "description": "d"}, "invalid command: expected a non-empty string"),
    ({"command": "x", "description": "   "}, "invalid description: expected a non-empty string"),
    ({"command": "x", "description": "d", "timeoutMs": -1}, "invalid timeoutMs: expected a positive number, got -1"),
    ({"command": "x", "description": "d", "timeoutMs": float("nan")}, "tool execution arguments must be losslessly JSON-serializable"),
])
def test_registered_shell_rejects_invalid_arguments_before_preparation(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object], message: str,
) -> None:
    attempts: list[object] = []

    def unexpected_start(*args: object) -> None:
        attempts.extend(args)
        raise AssertionError("参数无效时不应进入启动准备")

    monkeypatch.setattr(shell, "_start_shell", unexpected_start)
    result = shell_engine.execute_tool(ToolCall(id="invalid", name=SHELL_TOOL, arguments=arguments), path_policy=policy)
    prefix = "" if "JSON-serializable" in message else "invalid arguments: "
    assert result.is_error and result.content == f"Error: {prefix}{message}"
    assert not attempts


def test_registered_shell_never_prepares_pre_cancelled_background(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[object] = []

    def unexpected_start(*args: object) -> None:
        attempts.extend(args)
        raise AssertionError("派发前已取消时不应进入准备")

    monkeypatch.setattr(shell, "_start_shell", unexpected_start)
    call = ToolCall(id="cancelled", name=SHELL_TOOL, arguments={"command": "echo unexpected", "run_in_background": True})
    with use_tool_context(ToolContext(shell_engine, policy, lambda: True)):
        result = shell_engine.execute_tool(call)
    assert result.is_error and result.content == "Error: tool call aborted before dispatch"
    assert shell_engine.shell_jobs.list_jobs(None) == "(no background jobs)"
    assert not attempts


def test_registered_shell_schema_describes_runtime(shell_engine: AgentEngine) -> None:
    names = [SHELL_TOOL, "job_output", "job_kill", "job_list"]
    schemas = shell_engine.get_tool_schemas(names)
    assert {schema.name for schema in schemas} == set(names)
    schema = next(schema for schema in schemas if schema.name == SHELL_TOOL)
    properties = schema.parameters["properties"]
    assert schema.parameters["type"] == "object"
    assert list(properties)[:2] == schema.parameters["required"] == ["description", "command"]
    assert "Provide `description` before `command` in the arguments." in schema.description
    assert ("$env:DSH_*" if SHELL_TOOL == "pwsh" else "$DSH_*") in schema.description
    assert {name: properties[name]["type"] for name in list(properties)[:5]} == {
        "description": "string", "command": "string", "timeoutMs": "number", "workdir": "string",
        "run_in_background": "boolean",
    }
    assert "moves to the background as a job instead of being killed" in properties["timeoutMs"]["description"]
    assert "job_output" in properties["run_in_background"]["description"]
    permissions = properties["sandbox_permissions"]
    assert permissions["enum"] == ["workspace-write", "danger-full-access"]
    assert "asks the user for approval" in permissions["description"]
    if SHELL_TOOL == "pwsh":
        for text in (
            "PowerShell command", "without a signal marker", "ConstrainedLanguage",
            "workspace-write stays in FullLanguage", "In both confined modes, programs cannot open named pipes",
            "fails with EPERM",
        ):
            assert text in schema.description


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="Bash 输出语法与 POSIX 信号")
@pytest.mark.parametrize(("command", "foreground", "background"), [
    ("printf 'hello\\n'", "hello\n", "hello\n[status: completed, exit code: 0]"),
    ("true", "(no output)", "(no new output)\n[status: completed, exit code: 0]"),
    ("printf 'out\\n'; printf 'err\\n' >&2", "out\n[stderr]\nerr\n", "out\n[stderr]\nerr\n[status: completed, exit code: 0]"),
    ("printf 'err\\n' >&2", "[stderr]\nerr\n", "[stderr]\nerr\n[status: completed, exit code: 0]"),
    ("printf out; printf err >&2", "out\n[stderr]\nerr", "out\n[stderr]\nerr\n[status: completed, exit code: 0]"),
    ("printf 'a\\n'; printf 'warn\\n' >&2; printf b", "a\nb\n[stderr]\nwarn\n", "a\nb\n[stderr]\nwarn\n[status: completed, exit code: 0]"),
    ("printf 'failing\\n'; exit 3", "failing\n[exit code: 3]", "failing\n[status: completed, exit code: 3]"),
    ("printf x; exit 7", "x\n[exit code: 7]", "x\n[status: completed, exit code: 7]"),
    ("kill -KILL $$", "(no output)\n[killed by signal: SIGKILL]", "(no new output)\n[status: killed, signal: SIGKILL]"),
])
def test_registered_bash_formats_foreground_and_background_results(
    shell_engine: AgentEngine, policy: PathPolicy, command: str, foreground: str, background: str,
) -> None:
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    result = agent._execute_tool(ToolCall(id="foreground", name=SHELL_TOOL, arguments={"command": command}))
    assert not result.is_error and result.content == foreground
    assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"
    started = agent._execute_tool(ToolCall(id="background", name=SHELL_TOOL, arguments={
        "command": command, "run_in_background": True,
    }))
    match = re.fullmatch(r"started background job (bash-[a-f0-9]{16})", started.content)
    assert not started.is_error and match is not None
    receipt = agent._execute_tool(ToolCall(id="output", name="job_output", arguments={"job_id": match[1], "wait": True}))
    assert not receipt.is_error and receipt.content == background
    final = agent._execute_tool(ToolCall(id="done", name="job_output", arguments={"job_id": match[1]}))
    assert not final.is_error and final.content == "(no new output)\n" + background.rsplit("\n", 1)[-1]


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="Bash 允许省略或提供空白理由的普通调用")
@pytest.mark.parametrize(("mode", "request_mode"), [
    ("workspace-write", None),
    ("workspace-write", "workspace-write"),
    ("danger-full-access", "danger-full-access"),
    ("danger-full-access", "workspace-write"),
])
def test_bash_same_or_weaker_mode_does_not_prompt(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    mode: FileSandboxMode, request_mode: FileSandboxMode | None,
) -> None:
    seen: list[FileSandboxMode] = []

    def record(argv: list[str], policy: PathPolicy) -> list[str]:
        seen.append(policy.sandbox_mode)
        return argv

    def unexpected_approval(call: ToolCall) -> bool:
        pytest.fail(f"不应打开审批: {call.id}")

    monkeypatch.setattr(shell, "wrap_command", record)
    agent = shell_engine.create_agent(coding_profile, path_policy=PathPolicy(tmp_path, sandbox_mode=mode))
    agent.approve_file_escalation = unexpected_approval
    justifications = ["for test"] if request_mode and request_mode != mode else [None, "", " \t\n"]
    for justification in justifications:
        arguments: dict[str, object] = {"command": "printf ok"}
        if request_mode:
            arguments["sandbox_permissions"] = request_mode
        if justification is not None:
            arguments["justification"] = justification
        result = agent._execute_tool(ToolCall(id="same-mode", name=SHELL_TOOL, arguments=arguments))
        assert not result.is_error and result.content == "ok"
    assert seen == [mode] * len(justifications)


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令")
@pytest.mark.parametrize("justification", ["", " \t\n"])
def test_bash_blank_escalation_reason_is_rejected_before_approval(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, justification: str,
) -> None:
    def unexpected_wrap(argv: list[str], policy: PathPolicy) -> list[str]:
        raise AssertionError(f"不应准备子进程: {argv[0]}")

    def unexpected_approval(call: ToolCall) -> bool:
        pytest.fail(f"不应打开审批: {call.id}")

    monkeypatch.setattr(shell, "wrap_command", unexpected_wrap)
    agent = shell_engine.create_agent(coding_profile, path_policy=PathPolicy(tmp_path, sandbox_mode="read-only"))
    agent.approve_file_escalation = unexpected_approval
    result = agent._execute_tool(ToolCall(id="invalid-escalation", name=SHELL_TOOL, arguments={
        "command": "printf unexpected",
        "sandbox_permissions": "workspace-write",
        "justification": justification,
    }))
    assert result.is_error
    assert "invalid justification: expected a non-empty sentence" in result.content


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="核对 Bash 权限参数的错误边界")
@pytest.mark.parametrize(("escalation", "expected"), [
    ({"sandbox_permissions": "workspace-write", "justification": "test"}, "no approval service is composed"),
    ({"sandbox_permissions": "workspace-write"}, "sandbox_permissions requires a justification"),
    ({"justification": "test"}, "justification is only valid together with sandbox_permissions"),
])
def test_bash_rejects_injected_permissions_without_approval_service(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, escalation: dict[str, str], expected: str,
) -> None:
    def unexpected_wrap(argv: list[str], policy: PathPolicy) -> list[str]:
        raise AssertionError(f"不应准备子进程: {argv[0]}")

    monkeypatch.setattr(shell, "wrap_command", unexpected_wrap)
    result = shell_engine.execute_tool(ToolCall(id="injected-permissions", name=SHELL_TOOL, arguments={
        "command": "printf unexpected", **escalation,
    }), path_policy=PathPolicy(tmp_path, sandbox_mode="read-only"))
    assert result.is_error and expected in result.content


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令")
@pytest.mark.parametrize(("session_mode", "requested_mode"), [
    ("read-only", "workspace-write"),
    ("workspace-write", "danger-full-access"),
])
def test_bash_session_mode_and_approved_widening(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    session_mode: FileSandboxMode, requested_mode: FileSandboxMode,
) -> None:
    shell_engine.path_policy = PathPolicy(tmp_path, sandbox_mode="read-only")
    seen: list[FileSandboxMode] = []
    approved: list[str] = []

    def record(argv: list[str], policy: PathPolicy) -> list[str]:
        seen.append(policy.sandbox_mode)
        return argv

    def approve(call: ToolCall) -> bool:
        approved.append(call.id)
        return True

    monkeypatch.setattr(shell, "wrap_command", record)
    agent = shell_engine.create_agent(coding_profile, path_policy=PathPolicy(tmp_path, sandbox_mode=session_mode))
    agent.approve_file_escalation = approve
    ordinary = ToolCall(id="ordinary", name=SHELL_TOOL, arguments={"command": "printf ok"})
    widened = ToolCall(id="widened", name=SHELL_TOOL, arguments={
        "command": "printf ok", "sandbox_permissions": requested_mode, "justification": "test widening",
    })
    for call in [ordinary, widened, ordinary]:
        result = agent._execute_tool(call)
        assert not result.is_error and result.content == "ok"
    assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"
    detached = agent._execute_tool(ToolCall(id="widened-bg", name=SHELL_TOOL, arguments={
        **widened.arguments, "run_in_background": True,
    }))
    match = re.fullmatch(r"started background job (bash-[a-f0-9]{16})", detached.content)
    assert not detached.is_error and match is not None
    receipt = agent._execute_tool(ToolCall(id="widened-read", name="job_output", arguments={
        "job_id": match[1], "wait": True,
    }))
    assert not receipt.is_error and receipt.content == "ok\n[status: completed, exit code: 0]"
    assert seen == [session_mode, requested_mode, session_mode, requested_mode]
    assert approved == ["widened", "widened-bg"]


def test_shell_cancelled_after_approval_does_not_publish_background(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = Event()
    approved: list[str] = []
    spawned = Event()

    def abort_and_approve(call: ToolCall) -> bool:
        approved.append(call.id)
        cancel.set()
        return True

    def unexpected_start(*args: object) -> None:
        spawned.set()
        raise AssertionError("提权审批过程中已取消，不应启动命令")

    monkeypatch.setattr(shell, "_start_shell", unexpected_start)
    agent = shell_engine.create_agent(coding_profile, path_policy=PathPolicy(tmp_path, sandbox_mode="read-only"))
    agent.approve_file_escalation = abort_and_approve
    result = agent._execute_tool(ToolCall(id="approved-after-cancel", name=SHELL_TOOL, arguments={
        "command": "echo unexpected", "run_in_background": True,
        "sandbox_permissions": "workspace-write", "justification": "Check cancellation at approval.",
    }), cancel_event=cancel)
    assert approved == ["approved-after-cancel"]
    assert result.is_error and result.content == "Error: tool call aborted"
    assert not spawned.is_set()
    assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"


def test_shell_unexpected_approval_outcome_refuses_to_run(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    approved: list[str] = []

    def unexpected_wrap(argv: list[str], policy: PathPolicy) -> list[str]:
        raise AssertionError(f"不应准备子进程: {argv[0]}")

    def approve(call: ToolCall) -> bool:
        approved.append(call.id)
        return cast(bool, "rogue")

    monkeypatch.setattr(shell, "wrap_command", unexpected_wrap)
    agent = shell_engine.create_agent(coding_profile, path_policy=PathPolicy(tmp_path, sandbox_mode="read-only"))
    agent.approve_file_escalation = approve
    result = agent._execute_tool(ToolCall(id="unexpected-approval", name=SHELL_TOOL, arguments={
        "command": "echo unexpected",
        "sandbox_permissions": "workspace-write",
        "justification": "test widening",
    }))
    assert result.is_error
    assert "unreachable variant" in result.content
    assert approved == ["unexpected-approval"]


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令")
def test_bash_without_session_uses_process_workdir(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shell, "wrap_command", lambda argv, policy: argv)
    result = shell_engine.execute_tool(ToolCall(id="pwd", name=SHELL_TOOL, arguments={"command": "pwd -P"}))
    assert not result.is_error
    assert result.content.splitlines()[0] == str(tmp_path.resolve())


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 信号语法")
def test_bash_self_signal_reported_by_job_output(shell_engine: AgentEngine, policy: PathPolicy) -> None:
    started = shell_engine.execute_tool(ToolCall(id="self-signal", name=SHELL_TOOL, arguments={
        "command": "kill -TERM $$", "run_in_background": True,
    }), path_policy=policy)
    assert not started.is_error
    job_id = started.content.removeprefix("started background job ")
    result = shell_engine.execute_tool(ToolCall(id="status", name="job_output", arguments={"job_id": job_id, "wait": True}))
    assert not result.is_error
    assert result.content == "(no new output)\n[status: killed, signal: SIGTERM]"


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 信号语法")
@pytest.mark.parametrize(("command", "expected"), [
    ("exec sleep 30", "(no output)\n[timed out after 1000ms]\n[killed by signal: SIGTERM]"),
    ("trap 'exit 0' TERM; printf 'armed\\n'; sleep 30", None),
])
def test_standalone_bash_timeout_reports_before_signal(
    policy: PathPolicy, command: str, expected: str | None,
) -> None:
    with use_path_policy(policy):
        output = shell_tool.execute({"command": command, "timeoutMs": 1000})
    assert isinstance(output, str)
    if expected is None:
        assert output.splitlines()[0] == "armed"
        assert output.splitlines()[-1] == "[timed out after 1000ms]"
        assert "[killed by signal:" not in output and "[exit code:" not in output
    else:
        assert output == expected


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="Bash 和 POSIX 进程组信号")
@pytest.mark.parametrize("close", [False, True], ids=["kill", "close"])
def test_bash_term_ignoring_job_is_force_killed(jobs: ShellJobs, policy: PathPolicy, *, close: bool) -> None:
    finished_id = _start(jobs, policy, None, "printf finished")
    settled = jobs._find(finished_id, None)
    assert settled.done.wait(5)
    job_id = _start(jobs, policy, None, "trap '' TERM; touch armed; exec sleep 30")
    _wait_for_file(policy.cwd / "armed")
    live = jobs._find(job_id, None)
    if close:
        jobs.close()
        assert live.done.is_set()
        assert jobs.list_jobs(None) == "(no background jobs)"
    else:
        assert jobs.kill(None, job_id) == f"requested cancellation of job {job_id}"
        assert live.done.wait(10)
    assert live.read() == "(no new output)\n[status: killed, signal: SIGKILL]"
    assert settled.read() == "finished\n[status: completed, exit code: 0]"


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="Bash 和 POSIX 进程组信号")
def test_bash_stop_reaps_process_published_after_cancel(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entering_spawn, finish_spawn = Event(), Event()
    processes: list[subprocess.Popen[bytes]] = []
    popen = shell.subprocess.Popen

    def late_spawn(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        entering_spawn.set()
        assert finish_spawn.wait(5)
        proc = popen(*args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(shell.subprocess, "Popen", late_spawn)
    job_id = _start(jobs, policy, None, "exec sleep 30")
    try:
        assert entering_spawn.wait(5)
        assert jobs.kill(None, job_id, "stop during spawn") == f"requested cancellation of job {job_id}"
        assert jobs.output(None, job_id) == "(no new output)\n[status: stopping]"
    finally:
        finish_spawn.set()
    assert jobs.output(None, job_id, wait=True) == "(no new output)\n[status: killed, signal: SIGTERM; stop during spawn]"
    proc, = processes
    assert proc.returncode == -15


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 POSIX 进程组")
def test_bash_failed_termination_waits_for_late_process_exit(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, publish, attempted = Event(), Event(), Event()
    launch = shell._start_shell
    release = policy.cwd / "release"

    def late_launch(
        command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: Event,
    ) -> subprocess.Popen[bytes]:
        proc = launch(command, workdir, policy, owner, stop)
        entered.set()
        assert publish.wait(5)
        return proc

    def cannot_terminate(proc: subprocess.Popen[bytes]) -> None:
        attempted.set()
        raise OSError("termination failed")

    monkeypatch.setattr(shell, "_start_shell", late_launch)
    monkeypatch.setattr(shell, "_terminate_process_tree", cannot_terminate)
    job_id = _start(jobs, policy, None, "while [ ! -f release ]; do sleep 0.01; done; printf 'last\\n'")
    job = jobs._find(job_id, None)
    try:
        assert entered.wait(5)
        jobs.kill(None, job_id)
        publish.set()
        assert attempted.wait(5)
        assert jobs.output(None, job_id, wait=True, timeout_ms=30) == "(no new output)\n[status: stopping]"
        release.touch()
        assert jobs.output(None, job_id, wait=True, timeout_ms=500) == "last\n[status: failed, termination failed]"
        assert jobs.output(None, job_id) == "(no new output)\n[status: failed, termination failed]"
    finally:
        publish.set()
        release.touch()
        # 断言失败时也允许测试注册表退出。旧实现未发布终态。
        job.done.set()


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="工作目录错误检查使用 POSIX 错误名")
def test_bash_missing_workdir_is_an_error_without_retaining_foreground_job(
    shell_engine: AgentEngine, policy: PathPolicy,
) -> None:
    result = shell_engine.execute_tool(ToolCall(id="missing-workdir", name=SHELL_TOOL, arguments={
        "command": "printf unexpected", "workdir": "missing-workdir",
    }), path_policy=policy)
    assert result.is_error
    assert result.content == 'Error: cannot start "bash": the program or the working directory does not exist (spawn bash ENOENT)'
    assert shell_engine.shell_jobs.list_jobs(None) == "(no background jobs)"


@pytest.mark.parametrize(("text", "path", "expected"), [
    (b"out\n", None, "out\n[some output was dropped from memory; full output: (unavailable)]"),
    (b"", "/spill/err.log", "[some output was dropped from memory; full output: /spill/err.log]"),
    (b"", r"C:\spill\err.log", r"[some output was dropped from memory; full output: C:\spill\err.log]"),
])
def test_job_loss_notice_with_missing_path_or_empty_delta(text: bytes, path: str | None, expected: str) -> None:
    output = shell._JobOutput()
    output.dropped = True
    output.append(0, text)
    if path is not None:
        output.paths.append(path)
    assert output.render(consume=True) == expected
    assert output.render(consume=True) == ""


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash printf")
@pytest.mark.parametrize("suffix", ["", "\n"])
def test_bash_job_loss_without_spill_path(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch, suffix: str,
) -> None:
    monkeypatch.setattr(shell, "_JOB_BUFFER_BYTES", 8)
    started = shell_engine.execute_tool(ToolCall(id="lossy-job", name=SHELL_TOOL, arguments={
        "command": (
            f"printf %s {shlex.quote('0' * 16 + suffix)}; while [ ! -f release ]; do sleep 0.02; done"
        ),
        "run_in_background": True,
    }), path_policy=policy)
    assert not started.is_error
    job_id = started.content.removeprefix("started background job ")
    read = ToolCall(id="read", name="job_output", arguments={"job_id": job_id})
    deadline = time.monotonic() + 5
    while True:
        result = shell_engine.execute_tool(read)
        assert not result.is_error
        if result.content != "(no new output)\n[status: running]":
            break
        assert time.monotonic() < deadline
        time.sleep(0.02)
    retained = "0" * (8 - len(suffix))
    assert result.content == (
        f"{retained}\n[some output was dropped from memory; full output: (unavailable)]\n[status: running]"
    )
    clean = shell_engine.execute_tool(read)
    assert not clean.is_error and clean.content == "(no new output)\n[status: running]"
    (policy.cwd / "release").touch()


@pytest.mark.skipif(sys.platform != "linux", reason="验证 Linux 沙箱拒绝和启动器故障")
def test_bash_job_separates_sandbox_denial_from_runner_failure(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not sandbox._linux_runner():
        pytest.skip("没有可用的文件沙箱")
    monkeypatch.setenv("LC_ALL", "C")

    def run_job(command: str, mode: FileSandboxMode) -> str:
        started = shell_engine.execute_tool(ToolCall(id="sandbox-job", name=SHELL_TOOL, arguments={
            "command": command, "run_in_background": True,
        }), path_policy=PathPolicy(tmp_path, sandbox_mode=mode))
        assert not started.is_error
        job_id = started.content.removeprefix("started background job ")
        result = shell_engine.execute_tool(ToolCall(id="job-result", name="job_output", arguments={"job_id": job_id, "wait": True}))
        assert not result.is_error
        return result.content

    denial = run_job("printf denied > read-only-marker", "read-only")
    assert not (tmp_path / "read-only-marker").exists()
    status = denial.splitlines()[-1]
    assert status.startswith("[status: completed, exit code: 1; [sandbox: file access denied under read-only mode]")
    assert "[sandbox: escalation available" in status
    assert denial.count("[sandbox: file access denied") == 1

    launcher = (sys.executable, "-I", "-c", "import sys; sys.stderr.write('landlock-run: fixture failure\\n'); sys.exit(125)")
    monkeypatch.setattr(sandbox, "_linux_runner", lambda: launcher)
    failed = run_job("printf unexpected > runner-marker", "workspace-write")
    assert not (tmp_path / "runner-marker").exists()
    assert "[status: failed," in failed and "Runner failure: landlock-run: fixture failure" in failed
    assert "[sandbox: file access denied" not in failed

    jobs_before = shell_engine.shell_jobs.list_jobs(None)
    foreground = shell_engine.execute_tool(ToolCall(id="failed-launch", name=SHELL_TOOL, arguments={
        "command": "printf unexpected > foreground-marker",
    }), path_policy=PathPolicy(tmp_path, sandbox_mode="workspace-write"))
    assert foreground.is_error
    assert "Runner failure: landlock-run: fixture failure" in foreground.content
    assert not (tmp_path / "foreground-marker").exists()
    assert shell_engine.shell_jobs.list_jobs(None) == jobs_before


@pytest.mark.skipif(sys.platform != "linux", reason="验证 Linux 文件沙箱回执")
def test_registered_bash_sandbox_denial_precedes_exit_status(
    shell_engine: AgentEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not sandbox._linux_runner():
        pytest.skip("没有可用的文件沙箱")
    monkeypatch.setenv("LC_ALL", "C")
    policy = PathPolicy(tmp_path, sandbox_mode="read-only")
    denied = shell_engine.execute_tool(ToolCall(id="denied", name=SHELL_TOOL, arguments={
        "command": "printf denied > marker",
    }), path_policy=policy)
    assert not denied.is_error
    assert denied.content.startswith("[stderr]\n")
    assert denied.content.splitlines()[-3:] == [
        "[sandbox: file access denied under read-only mode]",
        "[sandbox: escalation available — retry this exact command once with sandbox_permissions "
        "(the narrowest wider mode that suffices) + justification; the approval prompt asks the user]",
        "[exit code: 1]",
    ]
    assert not (tmp_path / "marker").exists()
    failed = shell_engine.execute_tool(ToolCall(id="nonzero", name=SHELL_TOOL, arguments={
        "command": "printf 'ordinary failure\\n' >&2; exit 1",
    }), path_policy=policy)
    assert not failed.is_error and failed.content.startswith("[stderr]\n")
    assert failed.content.endswith("ordinary failure\n[exit code: 1]")
    assert "[sandbox:" not in failed.content


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 的格式化输出")
def test_sandbox_diagnostic_reaches_status_even_when_output_is_not_inlined(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = "[sandbox: file access denied under read-only mode]"
    monkeypatch.setattr(shell, "sandbox_diagnostic", lambda *args: diagnostic)
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "printf '%4096s' large; exit 1")
    assert jobs._find(job_id, owner).done.wait(5)
    [notice] = jobs.notices(owner)
    status = f"[status: completed, exit code: 1; {diagnostic}]"
    assert notice.endswith(f"{status}. Read its output with job_output.")
    assert jobs.kill(owner, job_id).endswith(status)
    result = jobs.output(owner, job_id)
    assert result.endswith(f"large\n{status}") and result.count(diagnostic) == 1


def test_job_argument_and_registration_errors(policy: PathPolicy) -> None:
    with use_path_policy(policy), pytest.raises(ToolError, match="background jobs unavailable"):
        shell_tool.execute({"command": "echo no", "run_in_background": True})
    with pytest.raises(ToolError, match="invalid job_id"):
        job_kill_tool.execute({"job_id": ""})
    with pytest.raises(ToolError, match="positive number of milliseconds"):
        job_output_tool.execute({"job_id": "id", "timeout_ms": -1})
    with pytest.raises(ToolError, match="unknown job missing"):
        job_output_tool.execute({"job_id": "missing"})


def test_shell_env_uses_host_node_and_current_session(
    policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = policy.cwd / ("node.exe" if sys.platform == "win32" else "node")
    node.touch(mode=0o700)
    monkeypatch.chdir(policy.cwd.parent)
    monkeypatch.setenv("PATH", policy.cwd.name)
    monkeypatch.setenv("DSH_SESSION_ID", "stale")
    monkeypatch.setenv("DSH_NODE_EXECUTABLE", "spoofed")
    monkeypatch.setenv("DSH_OTHER", "inherited")

    for session in ("parent", "child"):
        env = shell._shell_env(policy, TaskOwner(session), SHELL_TOOL)
        assert {key: value for key, value in env.items() if key.startswith("DSH_")} == {
            "DSH_NODE_EXECUTABLE": str(node.resolve()),
            "DSH_SESSION_ID": session,
            "DSH_HOME": str(policy.default_home_dir),
            "DSH_SHELL": "1",
        }
    node.unlink()
    host_env = shell._shell_env(policy, None, SHELL_TOOL)
    assert "DSH_NODE_EXECUTABLE" not in host_env
    assert "DSH_SESSION_ID" not in host_env


def test_windows_shell_env_uses_sandbox_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shell, "SHELL_TOOL", "pwsh")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("NODE_OPTIONS", "--inspect")
    monkeypatch.setenv("NODE_PATH", "other")
    node = str(tmp_path / "node.exe")
    env = shell._shell_env(PathPolicy(tmp_path), None, node)
    assert env["DSH_NODE_EXECUTABLE"] == node
    assert "NODE_OPTIONS" not in env and "NODE_PATH" not in env


@pytest.mark.skipif(sys.platform == "win32", reason="使用 Bash 环境变量语法")
def test_shell_process_receives_environment_and_workdir(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = policy.cwd / "node"
    node.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(policy.cwd), prepend=os.pathsep)
    monkeypatch.setenv("DSH_SESSION_ID", "stale")
    monkeypatch.setenv("DSH_UNUSED", "inherited")
    command = 'printf "%s" "$PWD|$DSH_NODE_EXECUTABLE|$DSH_SESSION_ID|$DSH_SHELL|$DSH_UNUSED"'
    owner = TaskOwner("parent")
    child = TaskOwner("child")
    nested = policy.cwd / "nested"
    nested.mkdir()
    child_policy = PathPolicy(nested, sandbox_mode="danger-full-access")

    output = jobs.run(command, "", 10_000, policy, owner, background=False)
    assert output == f"{policy.cwd}|{node}|parent|1|"
    job_id = _start(jobs, child_policy, child, command)
    assert jobs.output(child, job_id, wait=True) == f"{nested}|{node}|child|1|\n[status: completed, exit code: 0]"
    output = jobs.run(command, str(nested), 10_000, policy, None, background=False)
    assert output == f"{nested}|{node}||1|"
    assert os.environ["DSH_SESSION_ID"] == "stale"


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 环境变量和标准输入语法")
def test_bash_dispatch_uses_each_session_environment_and_ignores_untrusted_fields(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = policy.cwd / "node"
    node.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(policy.cwd), prepend=os.pathsep)
    monkeypatch.setenv("DSH_SESSION_ID", "stale")
    monkeypatch.setenv("DSH_UNMANAGED_TEST", "inherited")
    nested = policy.cwd / "nested"
    nested.mkdir()
    parent = shell_engine.create_agent(coding_profile, path_policy=policy)
    child = shell_engine.fork_agent(
        parent.id, path_policy=PathPolicy(nested, sandbox_mode="danger-full-access"),
    )
    command = (
        "IFS= read -r injected || :; "
        'printf "%s\\n" "$PWD" "$DSH_HOME" "$DSH_NODE_EXECUTABLE" "$DSH_SESSION_ID" "$DSH_SHELL" '
        '"${DSH_UNMANAGED_TEST-unset}" "${VNAG_TEST_MODEL_ENV-unset}" "${injected:-unset}"'
    )
    for agent, workdir, resolved in (
        (parent, None, policy.cwd),
        (child, None, nested),
        (parent, "nested", nested),
        (child, str(policy.cwd), policy.cwd),
    ):
        for background in (False, True):
            arguments: dict[str, object] = {
                "command": command, "description": "Inspect environment and working directory", "run_in_background": background,
                "env": {"DSH_SESSION_ID": "spoofed", "VNAG_TEST_MODEL_ENV": "spoofed"}, "stdin": "injected\n",
                "stdoutMaxBytes": 2,
            }
            if workdir is not None:
                arguments["workdir"] = workdir
            result = agent._execute_tool(ToolCall(id="environment", name=SHELL_TOOL, arguments=arguments))
            expected = f"{resolved}\n{shell_engine.home_dir}\n{node}\n{agent.id}\n1\nunset\nunset\nunset\n"
            assert not result.is_error
            if background:
                match = re.fullmatch(r"started background job (bash-[a-f0-9]{16})", result.content)
                assert match is not None
                result = agent._execute_tool(ToolCall(id="environment-output", name="job_output", arguments={
                    "job_id": match[1], "wait": True,
                }))
                expected += "[status: completed, exit code: 0]"
            assert not result.is_error and result.content == expected
    assert os.environ["DSH_SESSION_ID"] == "stale"


def test_unowned_job_is_limited_to_host(jobs: ShellJobs, policy: PathPolicy) -> None:
    job_id = _start(jobs, policy, None, "echo host-only")
    owner = TaskOwner("session")
    assert jobs.list_jobs(owner) == "(no background jobs)"
    for operation in (jobs.output, jobs.kill):
        with pytest.raises(ToolError, match="belongs to another session"):
            operation(owner, job_id)
    assert job_id in jobs.list_jobs(None)
    assert "host-only" in jobs.output(None, job_id, wait=True)
    assert not jobs.notices(owner)
    assert "had already finished" in jobs.kill(None, job_id)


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


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令和 POSIX 信号")
@pytest.mark.parametrize("kill", [False, True], ids=["natural-exit", "kill"])
def test_registered_bash_job_output_consumes_live_increments_and_kill_settles(
    shell_engine: AgentEngine, policy: PathPolicy, *, kill: bool,
) -> None:
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    command = (
        "printf 'first\\n'; while [ ! -f next ]; do sleep 0.02; done; "
        "printf 'second\\n'; printf 'last warning\\n' >&2; touch ready"
    )
    if kill:
        command += "; exec sleep 30"
    started = agent._execute_tool(ToolCall(id="start", name=SHELL_TOOL, arguments={
        "command": command, "description": "Run command until cancellation", "run_in_background": True,
    }))
    match = re.fullmatch(r"started background job (bash-[a-f0-9]{16})", started.content)
    assert not started.is_error and match is not None
    job_id = match[1]
    args = {"job_id": job_id}
    deadline = time.monotonic() + 5
    while True:
        result = agent._execute_tool(ToolCall(id="read-first", name="job_output", arguments=args))
        assert not result.is_error
        if result.content == "first\n[status: running]":
            break
        assert result.content == "(no new output)\n[status: running]"
        assert time.monotonic() < deadline
        time.sleep(0.02)

    empty = agent._execute_tool(ToolCall(id="read-once", name="job_output", arguments=args))
    assert not empty.is_error and empty.content == "(no new output)\n[status: running]"
    (policy.cwd / "next").touch()
    _wait_for_file(policy.cwd / "ready")
    denied = shell_engine.execute_tool(ToolCall(id="host", name="job_output", arguments=args))
    assert denied.is_error and denied.content == f"Error: job {job_id} belongs to another session"
    other = shell_engine.create_agent(coding_profile, path_policy=policy)
    denied = other._execute_tool(ToolCall(id="other-owner", name="job_output", arguments=args))
    assert denied.is_error and denied.content == f"Error: job {job_id} belongs to another session"
    if kill:
        killed = agent._execute_tool(ToolCall(id="kill", name="job_kill", arguments={**args, "reason": "test cleanup"}))
        assert not killed.is_error and killed.content == f"requested cancellation of job {job_id}"
    status = "[status: killed, signal: SIGTERM; test cleanup]" if kill else "[status: completed, exit code: 0]"
    result = agent._execute_tool(ToolCall(id="read-final", name="job_output", arguments={**args, "wait": True}))
    assert not result.is_error and result.content == f"second\n[stderr]\nlast warning\n{status}"
    read_again = agent._execute_tool(ToolCall(id="read-again", name="job_output", arguments=args))
    assert not read_again.is_error and read_again.content == f"(no new output)\n{status}"
    assert not shell_engine.shell_jobs.notices(agent.task_owner)


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令和 POSIX 信号")
@pytest.mark.parametrize("reason", ["latest request", ""])
def test_registered_job_kill_uses_latest_supplied_reason_without_signalling_again(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch, reason: str,
) -> None:
    terminating, release = Event(), Event()
    signals: list[int] = []
    terminate = shell._terminate_process_tree

    def hold_termination(process: subprocess.Popen[bytes], *, grace_seconds: float = 3.0) -> None:
        signals.append(process.pid)
        terminating.set()
        assert release.wait(5)
        terminate(process, grace_seconds=grace_seconds)

    monkeypatch.setattr(shell, "_terminate_process_tree", hold_termination)
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    started = agent._execute_tool(ToolCall(id="start", name=SHELL_TOOL, arguments={
        "command": "touch ready; exec sleep 30", "run_in_background": True,
    }))
    assert not started.is_error
    job_id = started.content.removeprefix("started background job ")
    args = {"job_id": job_id}
    pending = f"requested cancellation of job {job_id}"
    try:
        _wait_for_file(policy.cwd / "ready")
        first = agent._execute_tool(ToolCall(id="first", name="job_kill", arguments={**args, "reason": "first request"}))
        assert not first.is_error and first.content == pending
        assert terminating.wait(5)
        revised = agent._execute_tool(ToolCall(id="revised", name="job_kill", arguments={**args, "reason": reason}))
        assert not revised.is_error and revised.content == pending
        repeated = agent._execute_tool(ToolCall(id="repeated", name="job_kill", arguments=args))
        assert not repeated.is_error and repeated.content == pending
        stopped = agent._execute_tool(ToolCall(id="stopping", name="job_output", arguments=args))
        assert not stopped.is_error and stopped.content == "(no new output)\n[status: stopping]"
    finally:
        release.set()
    status = f"[status: killed, signal: SIGTERM; {reason}]"
    settled = agent._execute_tool(ToolCall(id="settled", name="job_output", arguments={**args, "wait": True}))
    assert not settled.is_error and settled.content == f"(no new output)\n{status}"
    finished = agent._execute_tool(ToolCall(id="finished", name="job_kill", arguments={**args, "reason": "too late"}))
    assert not finished.is_error and finished.content == f"job {job_id} had already finished {status}"
    assert len(signals) == 1


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 命令")
@pytest.mark.parametrize(("before", "prefix", "kill"), [
    ("", "", False),
    ("partial", "partial\n", False),
    ("line\n", "line\n", False),
    ("line\n", "line\n", True),
])
def test_bash_promotion_collects_pipe_output_before_monitor_tick(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
    before: str, prefix: str, *, kill: bool,
) -> None:
    capture_ready = Event()
    resume_monitor = Event()
    append = shell._TailPipeCapture.append
    monitor = shell._ShellJob._monitor

    def observe(stream: shell._TailPipeCapture, chunk: bytes) -> None:
        append(stream, chunk)
        capture_ready.set()

    def expire(job: shell._ShellJob, timeout_ms: float) -> Literal["timeout"]:
        assert timeout_ms == 75
        if before:
            assert capture_ready.wait(5)
        else:
            _wait_for_file(policy.cwd / "ready")
        assert job.started.is_set()
        return "timeout"

    def delay_monitor(
        job: shell._ShellJob, proc: subprocess.Popen[bytes], readers: tuple[Thread, ...],
        streams: tuple[shell._TailPipeCapture, ...],
    ) -> None:
        assert resume_monitor.wait(5)
        monitor(job, proc, readers, streams)

    command = f"printf %s {shlex.quote(before)}; touch ready; while [ ! -f release ]; do sleep 0.02; done; printf 'after\\n'"
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(shell._TailPipeCapture, "append", observe)
            patch.setattr(shell._ShellJob, "wait", expire)
            patch.setattr(shell._ShellJob, "_monitor", delay_monitor)
            result = agent._execute_tool(ToolCall(id="promote", name=SHELL_TOOL, arguments={
                "command": command, "timeoutMs": 75,
            }))
        assert not result.is_error
        match = re.fullmatch(r"(.*)\[still running after 75ms; moved to background job (bash-[a-f0-9]{16})\]", result.content, re.DOTALL)
        assert match is not None and match[1] == prefix
        args = {"job_id": match[2]}
        empty = agent._execute_tool(ToolCall(id="read-live", name="job_output", arguments=args))
        assert not empty.is_error and empty.content == "(no new output)\n[status: running]"
        listed = agent._execute_tool(ToolCall(id="list", name="job_list", arguments={}))
        assert not listed.is_error and listed.content == f"{match[2]} [bash] running — {command}"
        denied = shell_engine.execute_tool(ToolCall(id="other-owner", name="job_output", arguments=args))
        assert denied.is_error and "belongs to another session" in denied.content
        if kill:
            stopped = agent._execute_tool(ToolCall(id="kill", name="job_kill", arguments={**args, "reason": "test cleanup"}))
            assert not stopped.is_error and stopped.content == f"requested cancellation of job {match[2]}"
            resume_monitor.set()
            final = agent._execute_tool(ToolCall(id="read-kill", name="job_output", arguments={**args, "wait": True}))
            assert not final.is_error and final.content == "(no new output)\n[status: killed, signal: SIGTERM; test cleanup]"
            return
    finally:
        (policy.cwd / "release").touch()
        resume_monitor.set()
    final = agent._execute_tool(ToolCall(id="read-exit", name="job_output", arguments={**args, "wait": True}))
    assert not final.is_error and final.content == "after\n[status: completed, exit code: 0]"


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
    shell_engine: AgentEngine, policy: PathPolicy,
) -> None:
    for index in range(10):
        started = shell_engine.execute_tool(ToolCall(id=f"start-{index}", name=SHELL_TOOL, arguments={
            "command": "exec sleep 30", "run_in_background": True,
        }), path_policy=policy)
        assert not started.is_error and started.content.startswith("started background job ")
    refused = shell_engine.execute_tool(ToolCall(id="refused", name=SHELL_TOOL, arguments={
        "command": "touch unexpected", "run_in_background": True,
    }), path_policy=policy)
    assert refused.is_error and "background job limit reached for this owner (limit: 10)" in refused.content
    assert not (policy.cwd / "unexpected").exists()
    foreground = shell_engine.execute_tool(ToolCall(id="foreground", name=SHELL_TOOL, arguments={
        "command": "exec sleep 30", "timeoutMs": 500,
    }), path_policy=policy)
    assert not foreground.is_error
    assert foreground.content == "(no output)\n[timed out after 500ms]\n[killed by signal: SIGTERM]"
    listed = shell_engine.execute_tool(ToolCall(id="list", name="job_list", arguments={}))
    assert not listed.is_error and len(listed.content.splitlines()) == 10


@pytest.mark.parametrize(("capacity", "chunks", "body", "dropped"), [
    (8, [(0, b"aaaa"), (0, b"bbbb"), (0, b"cc")], "bbbbcc", True),
    (3, [(0, "ééé".encode())], "é", True),
    (1, [(0, "é".encode())], "", True),
    (8, [(0, b"123456"), (1, b"e"), (0, "éz".encode())], "éz\n[stderr]\ne", True),
    (8, [(0, b"\xc3"), (1, b"e"), (0, b"\xa9z")], "��z\n[stderr]\ne", False),
])
def test_job_buffer_drops_whole_chunks_and_keeps_utf8_boundaries(
    monkeypatch: pytest.MonkeyPatch, capacity: int, chunks: list[tuple[int, bytes]], body: str, *, dropped: bool,
) -> None:
    monkeypatch.setattr(shell, "_JOB_BUFFER_BYTES", capacity)
    output = shell._JobOutput()
    for channel, chunk in chunks:
        output.append(channel, chunk)

    if dropped:
        notice = "[some output was dropped from memory; full output: (unavailable)]"
        body = f"{body}\n{notice}" if body else notice

    assert output.render(consume=False) == body
    assert output.render(consume=True) == body
    assert output.render(consume=True) == ""


def test_job_output_never_joins_utf8_bytes_across_a_capture_gap() -> None:
    source = shell._TailPipeCapture(2, None, "stdout")
    output = shell._JobOutput()
    source.append(b"\xc3")
    output.collect((source,))
    source.append(b"\xb1\xc2\xa9z")
    output.collect((source,))
    assert output.render(consume=True) == "��z\n[some output was dropped from memory; full output: (unavailable)]"


@pytest.mark.skipif(sys.platform == "win32", reason="Bash 命令行引用")
def test_job_output_preserves_tail_when_real_output_exceeds_buffer(
    jobs: ShellJobs, policy: PathPolicy, tmp_path: Path,
) -> None:
    script = tmp_path / "produce.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "from time import monotonic, sleep\n\n"
        "for index, text in enumerate(['a' * 60_000] * 4 + ['x' * 22_143, 'é']):\n"
        "    sys.stdout.buffer.write(text.encode())\n"
        "    sys.stdout.buffer.flush()\n"
        "    deadline = monotonic() + 5\n"
        "    while not Path(f'collected-{index}').exists():\n"
        "        assert monotonic() < deadline\n"
        "        sleep(0.01)\n",
        encoding="utf-8",
    )
    owner = TaskOwner("owner")
    with use_spill_dir(tmp_path / "out"):
        job_id = _start(jobs, policy, owner, shlex.join([sys.executable, "-I", str(script)]))
    job = jobs._find(job_id, owner)
    for index, offset in enumerate((60_000, 120_000, 180_000, 240_000, 262_143, 262_145)):
        # 收到这一批后才允许继续写，避免单流的 64,000 字节窗口先行截断。
        deadline = time.monotonic() + 5
        while True:
            with job.lock:
                if job.output.offsets[0] == offset:
                    break
            assert time.monotonic() < deadline
            time.sleep(0.01)
        (tmp_path / f"collected-{index}").touch()

    result = jobs.output(owner, job_id, wait=True)
    path, = (tmp_path / "out").iterdir()
    body, _, status = result.partition("\n")
    assert status == f"[some output was dropped from memory; full output: {path}]\n[status: completed, exit code: 0]"
    raw = ("a" * 240_000 + "x" * 22_143 + "é").encode()
    assert raw.endswith(body.encode())
    assert len(raw) - 60_000 <= len(body.encode()) <= 256 * 1024
    assert path.read_bytes() == raw
    assert jobs.output(owner, job_id) == "(no new output)\n[status: completed, exit code: 0]"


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


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 管道输出")
@pytest.mark.parametrize(("stdout", "stderr", "text"), [
    ("HEADtail", "", "tail"),
    ("", "HEADerr\n", "[stderr]\nerr\n"),
    ("HEADtail", "HEADerr\n", "tail\n[stderr]\nerr\n"),
])
def test_bash_job_output_reports_exact_spill_paths_for_each_stream(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
    stdout: str, stderr: str, text: str,
) -> None:
    monkeypatch.setattr(shell, "_STREAM_BYTES", 4)
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    command = f"printf %s {shlex.quote(stdout)}; printf %s {shlex.quote(stderr)} >&2"
    started = agent._execute_tool(ToolCall(id="spill-start", name=SHELL_TOOL, arguments={
        "command": command, "run_in_background": True,
    }))
    match = re.fullmatch(r"started background job (bash-[a-f0-9]{16})", started.content)
    assert not started.is_error and match is not None
    result = agent._execute_tool(ToolCall(id="spill-read", name="job_output", arguments={
        "job_id": match[1], "wait": True,
    }))
    assert not result.is_error
    lines = result.content.splitlines()
    assert lines[-1] == "[status: completed, exit code: 0]"
    loss = re.fullmatch(r"\[some output was dropped from memory; full output: (.+)\]", lines[-2])
    assert loss is not None
    paths = [Path(name) for name in loss[1].split(", ")]
    assert [path.read_text() for path in paths] == [stream for stream in (stdout, stderr) if stream]
    assert result.content == text + ("" if text.endswith("\n") else "\n") + "\n".join(lines[-2:])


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


def test_registered_background_preparation_failure_has_no_output(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_preparation(*args: object) -> None:
        raise ToolError("environment sandbox unavailable")

    monkeypatch.setattr(shell, "_start_shell", fail_preparation)
    started = shell_engine.execute_tool(ToolCall(id="prepare", name=SHELL_TOOL, arguments={
        "command": "echo unexpected", "run_in_background": True,
    }), path_policy=policy)
    match = re.fullmatch(rf"started background job ({SHELL_TOOL}-[a-f0-9]{{16}})", started.content)
    assert not started.is_error and match is not None
    for wait in [True, False]:
        output = shell_engine.execute_tool(ToolCall(id="read", name="job_output", arguments={
            "job_id": match[1], "wait": wait,
        }))
        assert not output.is_error and output.content == "(no new output)\n[status: failed, environment sandbox unavailable]"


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


def test_cancelled_preparation_preserves_late_failure_and_reason(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()

    def fail_prepare(argv: list[str], policy: PathPolicy) -> list[str]:
        entered.set()
        assert release.wait(5)
        raise ToolError("sandbox preparation failed")

    monkeypatch.setattr(shell, "wrap_command", fail_prepare)
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "echo ignored")
    try:
        assert entered.wait(5)
        jobs.kill(owner, job_id, "manual stop")
    finally:
        release.set()
    assert jobs._find(job_id, owner).done.wait(5)
    [notice] = jobs.notices(owner)
    status = "[status: killed, sandbox preparation failed; manual stop]"
    assert status in notice and jobs.output(owner, job_id).endswith(status)


def test_cancel_during_prepare_never_starts_a_command(
    jobs: ShellJobs, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()

    def prepare(policy: PathPolicy, owner: TaskOwner | None, program: str) -> dict[str, str]:
        entered.set()
        if not release.wait(5):
            raise TimeoutError("未收到测试取消信号")
        return {}

    spawned = Event()

    def unexpected_spawn(*args: object, **kwargs: object) -> None:
        spawned.set()
        raise AssertionError("取消后不应启动子进程")

    monkeypatch.setattr(shell, "_shell_env", prepare)
    monkeypatch.setattr(shell.subprocess, "Popen", unexpected_spawn)
    owner = TaskOwner("owner")
    job_id = _start(jobs, policy, owner, "echo unexpected > unexpected")
    try:
        assert entered.wait(5)
        jobs.kill(owner, job_id, "stop preparation")
    finally:
        release.set()
    result = jobs.output(owner, job_id, wait=True)
    assert "[status: killed," in result and "stop preparation" in result
    assert not spawned.is_set()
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
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = Event()

    def wait_for_stop(command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: Event) -> None:
        assert stop.wait(5)
        cancelled.set()
        raise ToolError("tool call aborted")

    monkeypatch.setattr(shell, "_start_shell", wait_for_stop)
    result = shell_engine.execute_tool(ToolCall(id="prepare", name=SHELL_TOOL, arguments={
        "command": "echo test", "timeoutMs": 250,
    }), path_policy=policy)
    assert not result.is_error and result.content == "(no output)\n[timed out after 250ms]\n[exit code: null]"
    assert cancelled.is_set()
    listed = shell_engine.execute_tool(ToolCall(id="list", name="job_list", arguments={}))
    assert not listed.is_error and listed.content == "(no background jobs)"


@pytest.mark.parametrize("cancelled", [True, False])
def test_slow_foreground_stop_remains_listed_until_settlement(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch, *, cancelled: bool,
) -> None:
    agent = shell_engine.create_agent(coding_profile, path_policy=policy)
    abort = Event()
    pending: list[shell._ShellJob] = []

    def hold(job: shell._ShellJob, workdir: str) -> None:
        pending.append(job)
        if cancelled:
            job.started.set()
            abort.set()

    monkeypatch.setattr(shell._ShellJob, "start", hold)
    try:
        result = agent._execute_tool(ToolCall(id="start", name=SHELL_TOOL, arguments={
            "command": "echo held", "timeoutMs": 20,
        }), cancel_event=abort)
        job, = pending
        if cancelled:
            assert result.is_error and result.content == "Error: tool call aborted"
        else:
            assert not result.is_error and result.content == "(no output)\n[timed out after 20ms]\n[exit code: null]"
        assert job.stop.is_set()
        listed = agent._execute_tool(ToolCall(id="list", name="job_list", arguments={}))
        assert not listed.is_error and listed.content == f"{job.id} [{SHELL_TOOL}] stopping — echo held"
        assert not shell_engine.shell_jobs.notices(agent.task_owner)
    finally:
        for job in pending:
            job.fail(ToolError("preparation failed"))

    notice, = shell_engine.shell_jobs.notices(agent.task_owner)
    reason = "tool call aborted" if cancelled else "timed out during preparation"
    assert notice == (
        f"background job {job.id} ({SHELL_TOOL}: echo held) finished "
        f"[status: killed, preparation failed; {reason}]. No new output."
    )
    assert not shell_engine.shell_jobs.notices(agent.task_owner)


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


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 Bash 环境变量")
@pytest.mark.parametrize("background", [False, True])
def test_shell_inherits_engine_local_home_when_policy_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, background: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    local = tmp_path / ".vnag"
    local.mkdir()
    policy = PathPolicy(tmp_path, sandbox_mode="danger-full-access")
    with closing(AgentEngine(OpenaiGateway(), path_policy=policy)) as engine:
        engine.init()
        assert engine.home_dir == local and policy.home_dir is None
        result = engine.execute_tool(ToolCall(id="env", name=SHELL_TOOL, arguments={
            "command": 'printf %s "$DSH_HOME"', "run_in_background": background,
        }))
        assert not result.is_error
        if background:
            result = engine.execute_tool(ToolCall(
                id="read", name="job_output", arguments={"job_id": result.content.split()[-1], "wait": True},
            ))
            assert not result.is_error
        assert result.content == str(local) + ("\n[status: completed, exit code: 0]" if background else "")


@pytest.mark.skipif(SHELL_TOOL != "bash", reason="使用 POSIX 进程信号")
def test_job_output_reads_term_cleanup_before_settlement(jobs: ShellJobs, policy: PathPolicy) -> None:
    # 等收到 TERM 后才写入清理进度，保证此前的监控采集看不到这段输出。
    command = (
        "trap 'printf stopping; while [ ! -f release ]; do sleep 0.01; done; printf final; exit 0' TERM; "
        "touch ready; while :; do sleep 0.02; done"
    )
    owner = TaskOwner("cleanup")
    job_id = _start(jobs, policy, owner, command)
    _wait_for_file(policy.cwd / "ready")
    try:
        jobs.kill(owner, job_id)
        deadline = time.monotonic() + 2
        while True:
            text = jobs.output(owner, job_id)
            if "stopping\n" in text:
                break
            assert time.monotonic() < deadline, text
            time.sleep(0.01)
        assert text.endswith("[status: stopping]")
    finally:
        (policy.cwd / "release").touch()

    final = jobs.output(owner, job_id, wait=True)
    assert final.startswith("final\n") and "stopping" not in final


def _session_shell_schema(engine: AgentEngine, tools: list[str]) -> ToolSchema:
    agent = engine.create_agent(Profile(name="命令回归", prompt="执行命令", tools=tools))
    directory = ToolDirectory(agent, agent._get_tool_schemas(), frozenset(engine.get_local_schemas()))
    return next(schema for schema in directory.schemas if schema.name == SHELL_TOOL)


def test_foreground_shell_schema_is_copied_without_job_output(shell_engine: AgentEngine) -> None:
    plain = _session_shell_schema(shell_engine, [SHELL_TOOL])
    properties = plain.parameters["properties"]
    assert list(properties) == [
        "description", "command", "timeoutMs", "workdir", "sandbox_permissions", "justification",
    ]
    assert "kills the command on expiry" in properties["timeoutMs"]["description"]
    assert "job_output" not in str(plain.parameters)
    assert _session_shell_schema(shell_engine, list(CODING_CORE_TOOLS)) == shell_tool.get_schema()
    assert "run_in_background" in shell_engine.get_local_schemas()[SHELL_TOOL].parameters["properties"]
    assert "作业编号" not in build_tool_contracts([SHELL_TOOL])
    assert "记下作业编号" in build_tool_contracts(CODING_CORE_TOOLS)


def test_custom_shell_schema_is_not_rewritten(shell_engine: AgentEngine) -> None:
    custom = LocalTool(
        lambda command: command, name=SHELL_TOOL, description="custom shell", parameters=shell_tool.parameters,
    )
    shell_engine._local_manager.register_tool(custom, overwrite=True)
    shell_engine._local_schemas[SHELL_TOOL] = custom.get_schema()
    assert _session_shell_schema(shell_engine, [SHELL_TOOL]) == custom.get_schema()


@pytest.mark.parametrize("tools", [[SHELL_TOOL], [SHELL_TOOL, "job_list", "job_kill"], [SHELL_TOOL, "job_output"]])
def test_session_without_job_output_rejects_background_before_start(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch, tools: list[str],
) -> None:
    if "job_output" in tools:
        # 同名自定义工具无法从引擎作业表取回结果。
        custom = LocalTool(lambda: "custom", name="job_output", description="custom output")
        shell_engine._local_manager.register_tool(custom, overwrite=True)
        shell_engine._local_schemas["job_output"] = custom.get_schema()

    schema = _session_shell_schema(shell_engine, tools)
    assert "run_in_background" not in schema.parameters["properties"]
    start = Mock(side_effect=AssertionError("缺少 job_output 时不应启动后台命令"))
    monkeypatch.setattr(shell, "_start_shell", start)
    agent = shell_engine.create_agent(Profile(name="仅命令", prompt="执行命令", tools=tools), path_policy=policy)
    result = agent._execute_tool(ToolCall(
        id="forced-background", name=SHELL_TOOL,
        arguments={"command": "echo unexpected", "run_in_background": True},
    ))
    assert result.is_error and "run_in_background" in result.content and "job_output" in result.content
    start.assert_not_called()
    assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"


def test_session_without_job_output_reaps_preparation_timeout(
    shell_engine: AgentEngine, policy: PathPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopping = Event()
    release = Event()

    def wait_for_stop(command: str, workdir: str, policy: PathPolicy, owner: TaskOwner | None, stop: Event) -> None:
        assert stop.wait(5)
        stopping.set()
        assert release.wait(5)
        raise ToolError("tool call aborted")

    monkeypatch.setattr(shell, "_start_shell", wait_for_stop)
    agent = shell_engine.create_agent(Profile(name="仅命令", prompt="执行命令", tools=[SHELL_TOOL]), path_policy=policy)
    call = ToolCall(id="prepare", name=SHELL_TOOL, arguments={"command": "echo test", "timeoutMs": 20})
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(agent._execute_tool, call)
        try:
            assert stopping.wait(5)
            # 超过受管作业的额外等待期后，前台调用仍须等候启动线程退出。
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.25)
            assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"
        finally:
            release.set()
        result = pending.result(timeout=5)

    assert not result.is_error and result.content == "(no output)\n[timed out after 20ms]\n[exit code: null]"
    assert shell_engine.shell_jobs.list_jobs(agent.task_owner) == "(no background jobs)"
    assert not shell_engine.shell_jobs.notices(agent.task_owner)
