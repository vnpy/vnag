"""内置 Shell（按平台注册 bash 或 pwsh）与后台任务控制工具（job_output/job_list/job_kill）。"""

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Any, Final

from ..job import (
    ForegroundResult,
    JobError,
    JobManager,
    JobOutput,
    JobSnapshot,
    slice_utf8_tail,
)
from ..path_policy import PathPolicy, resolve_path_policy
from ..policy import AgentContext, ToolCallContext
from ..tool import LocalTool, ToolError, ToolOutput, save_spill_text
from ._args import optional_bool, optional_ms, optional_str, require_str

DEFAULT_SHELL_TIMEOUT_MS: Final[int] = 120_000
MAX_SHELL_TIMEOUT_MS: Final[int] = 600_000
DEFAULT_SHELL_MAX_INLINE_BYTES: Final[int] = 64 * 1024
DEFAULT_JOB_WAIT_MS: Final[int] = 30_000
MAX_JOB_WAIT_MS: Final[int] = 300_000


def _build_shell_parameters(shell_label: str, third_example: str) -> dict[str, Any]:
    """构造 bash / pwsh 共享的严格顺序 JSON Schema。"""
    return {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": (
                    "Clear, concise description of what this command does in active voice, "
                    '5-10 words (shown in the UI). Examples: "ls" -> "List files in '
                    'current directory"; "git status" -> "Show working tree status"; '
                    f"{third_example}."
                ),
            },
            "command": {
                "type": "string",
                "description": f"The {shell_label} command to execute.",
            },
            "timeoutMs": {
                "type": "number",
                "description": (
                    "Timeout in milliseconds. The executor applies its configured "
                    "default and cap; on expiry the command moves to the background "
                    "as a job instead of being killed."
                ),
            },
            "workdir": {
                "type": "string",
                "description": (
                    "Working directory for this command. Defaults to the session "
                    "workspace; a relative path is resolved against it."
                ),
            },
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "Run in the background and return a job id immediately "
                    "(collect with job_output, stop with job_kill). No timeout applies."
                ),
            },
        },
        "required": ["description", "command"],
    }


BASH_PARAMETERS: Final[dict[str, Any]] = _build_shell_parameters(
    "bash", '"pytest" -> "Run unit test suite"'
)
PWSH_PARAMETERS: Final[dict[str, Any]] = _build_shell_parameters(
    "PowerShell", '"Get-Process" -> "List running processes"'
)

JOB_OUTPUT_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "job_id": {
            "type": "string",
            "description": "Job id returned by the tool that started the background work.",
        },
        "wait": {
            "type": "boolean",
            "description": (
                "Block until the job finishes or the timeout expires; "
                "a timed-out wait leaves the job running. Defaults to false."
            ),
        },
        "timeout_ms": {
            "type": "number",
            "description": (
                "Max wait in milliseconds with wait: true. "
                "Defaults to and is capped by configuration."
            ),
        },
    },
    "required": ["job_id"],
}

JOB_LIST_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {},
}

JOB_KILL_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "job_id": {
            "type": "string",
            "description": "Job id returned by the tool that started the background work.",
        },
        "reason": {
            "type": "string",
            "description": "Optional short reason, recorded in the log and forwarded to the job.",
        },
    },
    "required": ["job_id"],
}


def resolve_job_manager(
    agent: AgentContext,
    *,
    override: JobManager | None = None,
) -> JobManager:
    """获取当前会话生效的 JobManager（优先显式注入，否则在会话 state 中按需创建共享）。"""
    if override is not None:
        return override

    existing: object = agent.state.get("job_manager")
    if isinstance(existing, JobManager):
        return existing

    created = JobManager()
    agent.state["job_manager"] = created
    return created


def _resolve_shell_argv(shell_name: str, command: str) -> list[str]:
    """按目标 Shell 方言构造无 shell=True 的直接 argv 向量。"""
    if shell_name == "pwsh":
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
    executable = shutil.which("bash") or "bash"
    return [executable, "-c", command]


def _combine_streams(stdout: str, stderr: str) -> str:
    """按 stdout 在前、单个 [stderr] 区块在后的约定拼接输出文本。"""
    body: str = stdout
    if stderr:
        if body and not body.endswith("\n"):
            body += "\n"
        body += f"[stderr]\n{stderr}"
    return body


def _format_status_line(snapshot: JobSnapshot) -> str:
    if snapshot.detail:
        return f"[status: {snapshot.status}, {snapshot.detail}]"
    return f"[status: {snapshot.status}]"


async def _format_channel_with_tail_and_spill(
    text: str,
    *,
    channel: str,
    lossy: bool,
    max_inline_bytes: int,
    spill_dir: Path,
) -> tuple[str, str | None]:
    """按单通道独立执行内联尾截断与落盘，避免跨通道误报或丢弃环形缓存内完整内容。"""
    if not text and not lossy:
        return "", None

    tail, inline_truncated = slice_utf8_tail(text, max_inline_bytes)
    spilled_path: str | None = None
    if inline_truncated:
        try:
            saved, _ = await asyncio.to_thread(
                save_spill_text,
                spill_dir,
                f"shell-{channel}.txt",
                text,
            )
            spilled_path = str(saved)
        except OSError:
            spilled_path = None

    notices: list[str] = []
    if inline_truncated:
        if spilled_path is not None:
            notices.append(f"[output truncated to tail; full output: {spilled_path}]")
        else:
            notices.append("[output truncated to tail; full output: (unavailable)]")
    if lossy:
        notices.append("[some earlier output was dropped from memory ring]")

    if not notices:
        return tail, spilled_path
    notice_text: str = "\n".join(notices)
    if not tail:
        return notice_text, spilled_path
    sep: str = "" if tail.endswith("\n") else "\n"
    return f"{tail}{sep}{notice_text}", spilled_path


async def _render_foreground(
    result: ForegroundResult,
    *,
    max_inline_bytes: int,
    spill_dir: Path,
) -> tuple[str, dict[str, str]]:
    """统一渲染前台完成与超时晋升结果，双通道独立截尾落盘并附加正交状态尾标。"""
    out_text, out_spill = await _format_channel_with_tail_and_spill(
        result.stdout,
        channel="stdout",
        lossy=result.stdout_lossy,
        max_inline_bytes=max_inline_bytes,
        spill_dir=spill_dir,
    )
    err_text, err_spill = await _format_channel_with_tail_and_spill(
        result.stderr,
        channel="stderr",
        lossy=result.stderr_lossy,
        max_inline_bytes=max_inline_bytes,
        spill_dir=spill_dir,
    )
    spill_paths: dict[str, str] = {}
    if out_spill is not None:
        spill_paths["stdout"] = out_spill
    if err_spill is not None:
        spill_paths["stderr"] = err_spill

    body: str = _combine_streams(out_text, err_text)
    if result.promoted:
        if body and not body.endswith("\n"):
            body += "\n"
        return (
            f"{body}[still running after {result.timeout_ms}ms; "
            f"moved to background job {result.job_id}]",
            spill_paths,
        )

    if not body:
        body = "(no output)"

    markers: list[str] = []
    if result.signal is not None:
        markers.append(f"[killed by signal: {result.signal}]")
    elif result.exit_code is not None and result.exit_code != 0:
        markers.append(f"[exit code: {result.exit_code}]")

    if not markers:
        return body, spill_paths
    if not body.endswith("\n"):
        body += "\n"
    return body + "\n".join(markers), spill_paths


def create_shell_tools(
    *,
    jobs: JobManager | None = None,
    path_policy: PathPolicy | None = None,
    home_dir: Path | None = None,
    platform: str | None = None,
    default_timeout_ms: int = DEFAULT_SHELL_TIMEOUT_MS,
    max_timeout_ms: int = MAX_SHELL_TIMEOUT_MS,
    max_inline_bytes: int = DEFAULT_SHELL_MAX_INLINE_BYTES,
) -> list[LocalTool]:
    """按目标平台创建单个 Shell 工具（bash 或 pwsh）以及三个后台任务管理工具。"""
    target_platform: str = platform if platform is not None else sys.platform
    shell_name: str = "pwsh" if target_platform == "win32" else "bash"

    async def _shell_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        raw_desc: str = require_str(args, "description")
        raw_cmd: str = require_str(args, "command")
        raw_bg: bool = optional_bool(args, "run_in_background")
        timeout_ms: int = optional_ms(
            args,
            "timeoutMs",
            default_ms=default_timeout_ms,
            max_ms=max_timeout_ms,
        )

        # 统一按写权限校验工作目录，确保显式与默认路径均受工作区边界约束
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        raw_workdir: str | None = optional_str(args, "workdir")
        workdir: Path = policy.resolve(raw_workdir or ".", "write")
        if not workdir.is_dir():
            raise ToolError(f'Working directory does not exist: "{workdir}"')

        manager: JobManager = resolve_job_manager(ctx.agent, override=jobs)
        argv: list[str] = _resolve_shell_argv(shell_name, raw_cmd)

        try:
            if raw_bg:
                job_id: str = await manager.start_process(
                    argv,
                    cwd=workdir,
                    label=raw_desc.strip(),
                    kind=shell_name,
                )
                return ToolOutput(
                    content=(
                        f"Started background job {job_id} ({raw_desc.strip()}). "
                        "Use job_output to read output or job_kill to stop it."
                    ),
                    meta={"job_id": job_id, "background": True},
                )

            fg_result: ForegroundResult = await manager.run_foreground(
                argv,
                cwd=workdir,
                label=raw_desc.strip(),
                kind=shell_name,
                timeout_ms=timeout_ms,
            )
        except JobError as exc:
            raise ToolError(str(exc)) from exc

        rendered, spill_paths = await _render_foreground(
            fg_result,
            max_inline_bytes=max_inline_bytes,
            spill_dir=ctx.agent.spill_dir,
        )
        meta: dict[str, Any] = {
            "job_id": fg_result.job_id,
            "promoted": fg_result.promoted,
            "exit_code": fg_result.exit_code,
            "signal": fg_result.signal,
        }
        if spill_paths:
            meta["spill_paths"] = spill_paths

        # 命令非零退出码保持 is_error=False，以正交 [exit code: N] 尾标报告给模型决策
        return ToolOutput(content=rendered, is_error=False, meta=meta)

    async def _job_output_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        job_id: str = require_str(args, "job_id").strip()
        wait: bool = optional_bool(args, "wait")
        wait_ms: int = optional_ms(
            args,
            "timeout_ms",
            default_ms=DEFAULT_JOB_WAIT_MS,
            max_ms=MAX_JOB_WAIT_MS,
        )

        manager: JobManager = resolve_job_manager(ctx.agent, override=jobs)
        try:
            out: JobOutput = await manager.read_output(
                job_id, wait=wait, timeout_ms=wait_ms
            )
        except JobError as exc:
            raise ToolError(str(exc)) from exc

        body: str = _combine_streams(out.stdout, out.stderr)
        lines: list[str] = []
        if body:
            lines.append(body.rstrip("\n"))
        if out.lossy:
            lines.append("[some output was dropped from memory]")
        if out.timed_out:
            lines.append(f"[wait timed out after {wait_ms}ms; job is still running]")
        lines.append(_format_status_line(out.snapshot))

        return ToolOutput(
            content="\n".join(lines),
            meta={
                "job_id": out.snapshot.job_id,
                "status": out.snapshot.status,
                "exit_code": out.snapshot.exit_code,
                "timed_out": out.timed_out,
            },
        )

    async def _job_list_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        manager: JobManager = resolve_job_manager(ctx.agent, override=jobs)
        snapshots: list[JobSnapshot] = manager.list_jobs()
        if not snapshots:
            return ToolOutput(content="No background jobs.", meta={"jobs": []})

        lines: list[str] = []
        meta_items: list[dict[str, Any]] = []
        for snap in snapshots:
            detail_part: str = f" ({snap.detail})" if snap.detail else ""
            lines.append(
                f"- {snap.job_id} [{snap.kind}] {snap.status}{detail_part}: {snap.label}"
            )
            meta_items.append(
                {
                    "job_id": snap.job_id,
                    "kind": snap.kind,
                    "status": snap.status,
                    "detail": snap.detail,
                    "label": snap.label,
                }
            )
        return ToolOutput(content="\n".join(lines), meta={"jobs": meta_items})

    async def _job_kill_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        job_id: str = require_str(args, "job_id").strip()
        reason: str = optional_str(args, "reason", default="", allow_empty=True).strip()

        manager: JobManager = resolve_job_manager(ctx.agent, override=jobs)
        try:
            snap: JobSnapshot = await manager.kill_job(job_id, reason=reason)
        except JobError as exc:
            raise ToolError(str(exc)) from exc

        return ToolOutput(
            content=f"Stopped job {snap.job_id}.\n{_format_status_line(snap)}",
            meta={"job_id": snap.job_id, "status": snap.status},
        )

    common_desc: str = (
        "Long output is truncated to its tail. Provide `description` before `command` in the arguments. "
        "Non-zero exits are reported via `[exit code: N]` rather than tool errors; "
        "foreground timeouts promote the command to a background job. "
        "Execution runs in non-OS-sandboxed host approval mode: verify target paths before destructive commands."
    )
    if shell_name == "pwsh":
        shell_desc: str = (
            "Execute a PowerShell command (`pwsh -Command`) and return its stdout/stderr. "
            "Each call runs in a fresh process; pass `workdir` instead of using `cd`. "
            "Paths use native Windows form (`C:\\...`); read environment variables with `$env:NAME`. "
            + common_desc
        )
        shell_params: dict[str, Any] = PWSH_PARAMETERS
    else:
        shell_desc = (
            "Execute a bash command (`bash -c`) and return its stdout/stderr. "
            "Each call runs in a fresh shell; pass `workdir` instead of using `cd`. "
            + common_desc
        )
        shell_params = BASH_PARAMETERS

    shell_guidance: str = (
        f"Prefer read, write, edit, glob, and grep over {shell_name} for file operations. "
        "Commands run directly on the host without an OS filesystem sandbox."
    )

    return [
        LocalTool(
            name=shell_name,
            description=shell_desc,
            parameters=shell_params,
            handler=_shell_handler,
            concurrency_safe=False,
            guidance=shell_guidance,
            access="execute",
        ),
        LocalTool(
            name="job_output",
            description=(
                "Read a background job: output since the previous read for stream jobs, "
                "or the result of a finished final-output job."
            ),
            parameters=JOB_OUTPUT_PARAMETERS,
            handler=_job_output_handler,
            concurrency_safe=False,
            access="session",
        ),
        LocalTool(
            name="job_list",
            description=(
                "List your background jobs (running and finished) with their ids, "
                "kinds, and statuses."
            ),
            parameters=JOB_LIST_PARAMETERS,
            handler=_job_list_handler,
            concurrency_safe=True,
            access="read",
        ),
        LocalTool(
            name="job_kill",
            description="Request cancellation of a running background job.",
            parameters=JOB_KILL_PARAMETERS,
            handler=_job_kill_handler,
            concurrency_safe=False,
            access="session",
        ),
    ]
