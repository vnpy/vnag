"""提供平台 Shell 和三个会话后台作业工具。"""


import json
from typing import TYPE_CHECKING, Any, Final

from ..constant import ECMASCRIPT_WHITESPACE
from ..gateway import sanitize_diagnostic
from ..interaction import active_dispatching_call, active_tool_context, get_cancel_check
from ..local import LocalTool
from ..object import ToolError
from ..policy import resolve_tool_policy
from ..profile import SHELL_TOOL
from ..shell import ShellJobs, run_shell
from ..subagent import get_active_subagent_context

if TYPE_CHECKING:
    from ..agent import TaskAgent


_MAX_TIMEOUT_MS: Final[int] = 600_000


def _session_collects_jobs(agent: "TaskAgent") -> bool:
    """当前会话仍授权并绑定内置 job_output 时，才允许创建可查收的后台作业。"""
    if "job_output" not in agent.profile.tools:
        return False

    context = get_active_subagent_context()
    if context is not None and not context.permits("job_output"):
        return False

    bound = agent.engine.get_local_tool("job_output")
    return bound is not None and bound.function is ShellJobs.output


def _bind_shell_execution(
    arguments: dict[str, Any], values: dict[str, Any], *,
    managed: bool, agent: "TaskAgent | None",
) -> None:
    """单次提权审批结束后，按当前会话能否查收作业决定是否允许后台执行。"""
    values["policy"] = resolve_tool_policy(
        arguments, values, subject="command", strict_pair=SHELL_TOOL == "pwsh",
    )

    # 宿主直调没有会话归属，继续沿用引擎作业表。
    if agent is not None and not _session_collects_jobs(agent):
        if values.get("run_in_background") is True:
            raise ToolError("run_in_background is unavailable without job_output")

        managed = False

    values["managed"] = managed


def _check_timeout(values: dict[str, Any], field: str) -> None:
    if field not in values:
        return
    value = values.pop(field)
    if value <= 0:
        expected = "a positive number" if field == "timeoutMs" else "a positive number of milliseconds"
        raise ToolError(f"invalid arguments: invalid {field}: expected {expected}, got {json.dumps(value)}")
    value = min(value, _MAX_TIMEOUT_MS)
    values["timeout_ms"] = int(value) if isinstance(value, float) and value.is_integer() else value


class _ShellError(ToolError):
    """作业编号按原文回显，空格也是编号的一部分。"""

    strip_diagnostic = False


class _ShellTool(LocalTool):
    """模型提交说明在前、命令在后；执行时允许仅提供命令。"""

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """协议使用毫秒，Shell 和作业读取分别使用各自的字段拼写。"""
        values = self._parse_fields(arguments, optional=("description",))
        if self.name == SHELL_TOOL:
            for field in ("command", "description"):
                if field in values and not values[field].strip(ECMASCRIPT_WHITESPACE):
                    raise ToolError(f"invalid arguments: invalid {field}: expected a non-empty string")
            values.pop("description", None)
            _check_timeout(values, "timeoutMs")
        else:
            if values.get("job_id") == "":
                raise ToolError('invalid arguments: invalid job_id: expected a non-empty string, got ""')
            _check_timeout(values, "timeout_ms")
        return values

    def execute(self, arguments: dict[str, Any]) -> str:
        """仅绑定当前引擎派发的会话。脱离引擎的直接调用没有常驻作业表。"""
        try:
            if (cancelled := get_cancel_check()) and cancelled():
                raise ToolError("tool call aborted before dispatch")
            values = self.validate_arguments(arguments)
            context = active_tool_context.get()
            dispatch = active_dispatching_call.get()
            jobs = context.engine.shell_jobs if context else ShellJobs()
            agent = dispatch[1] if dispatch and dispatch[0].arguments is arguments else None
            owner = agent.task_owner if agent else None
            if self.name == SHELL_TOOL:
                _bind_shell_execution(arguments, values, managed=context is not None, agent=agent)
            elif self.name == "job_output" and agent is not None:
                values["steered"] = lambda: agent.pending_steers > 0
            elif self.name == "job_kill":
                values["notify"] = False  # 模型主动停止已有回执，宿主停止才另送通知。
            return str(self.function(jobs, owner, **values))
        except (ToolError, OSError, ValueError) as exc:
            raise _ShellError(sanitize_diagnostic(f"Error: {exc}", strip=False)) from exc


_BASH_DESCRIPTION: Final[str] = (
    "Execute a bash command (`bash -c`) and return its stdout/stderr. Each call runs in a fresh shell; "
    "pass `workdir` instead of using `cd`. Managed `$DSH_*` variables expose current harness environment "
    "facts. Long output is truncated to its tail; the full output is saved to a file whose path is "
    "reported when available. Provide `description` before `command` in the arguments. Before any delete "
    "or move, verify that the resolved absolute target path is the intended one; never run it against a "
    "computed path you have not checked. An unset variable expands to an empty string, so guard variables "
    "in such paths with `${VAR:?}`. Commands may run under a file sandbox; a blocked file operation is "
    "reported as `[sandbox: file access denied under <mode> mode]`, a policy denial: do not retry another "
    "way."
)
_PWSH_DESCRIPTION: Final[str] = (
    "Execute a PowerShell command (`pwsh -Command`) and return its stdout/stderr. Each call runs in a "
    "fresh pwsh process; pass `workdir` instead of using `cd`. Paths use native Windows form (`C:\\...`); "
    "read environment variables with `$env:NAME`. Managed `$env:DSH_*` variables expose current harness "
    "environment facts. Long output is truncated to its tail; the full output is saved to a file whose "
    "path is reported when available. On Windows a force-killed command settles as `[exit code: 1]` "
    "without a signal marker — treat it as an interruption, not a command failure. Provide `description` "
    "before `command` in the arguments. Before any delete or move, verify that the resolved absolute "
    "target path is the intended one; never run it against a computed path you have not checked. Do not "
    "assign to automatic variables such as `$HOME`; variable names are case-insensitive, so `$home` is "
    "the same read-only variable. Commands may run under a file sandbox; a blocked file operation is "
    "reported as `[sandbox: file access denied under <mode> mode]`, a policy denial: do not retry another "
    "way. Under the Windows sandbox, read-only pwsh runs in PowerShell ConstrainedLanguage mode, while "
    "workspace-write stays in FullLanguage unless host policy says otherwise. In read-only, prefer "
    "cmdlets and core types (`[string]`, `[datetime]`, `[regex]`, `[guid]`); .NET static calls "
    "(`[System.IO.*]::`, `[math]::`), `Add-Type`, COM objects, and reflection fail with \"only core types\" "
    "errors. `-f` formatting, property access, and core cmdlets work. In both confined modes, programs "
    "cannot open named pipes, so a command that captures another program's output through piped stdio "
    "(Node.js `child_process.spawn`/`exec` with the default `stdio: 'pipe'`) fails with EPERM, while "
    "`stdio: 'inherit'` and `stdio: 'ignore'` spawns work and PowerShell's own pipelines are unaffected. "
    "That EPERM is the documented boundary: do not retry the command another way — escalate the exact "
    "command once or restructure it to avoid capturing output."
)

shell_tool: LocalTool = _ShellTool(
    run_shell, name=SHELL_TOOL,
    description=_PWSH_DESCRIPTION if SHELL_TOOL == "pwsh" else _BASH_DESCRIPTION,
    parameters={
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": (
                    "Clear, concise description of what this command does in active voice, 5-10 words (shown in the UI). "
                    "Examples: \"ls\" → \"List files in current directory\"; \"git status\" → \"Show working tree status\"; "
                    + ('"Get-Process" → "List running processes".' if SHELL_TOOL == "pwsh"
                       else '"npm install" → "Install package dependencies".')
                ),
            },
            "command": {
                "type": "string",
                "description": "The PowerShell command to execute." if SHELL_TOOL == "pwsh" else "The bash command to execute.",
            },
            "timeoutMs": {
                "type": "number",
                "description": (
                    "Timeout in milliseconds. The executor applies its configured default and cap; on expiry the command "
                    "moves to the background as a job instead of being killed."
                ),
            },
            "workdir": {
                "type": "string",
                "description": (
                    "Working directory for this command. Defaults to the session workspace; a relative path is resolved "
                    "against it."
                ),
            },
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "Run in the background and return a job id immediately (collect with job_output, stop with job_kill). "
                    "No timeout applies."
                ),
            },
            "sandbox_permissions": {
                "type": "string",
                "enum": ["workspace-write", "danger-full-access"],
                "description": (
                    "The narrowest wider sandbox mode for a one-shot retry of the exact command the sandbox just denied; "
                    "the retry asks the user for approval."
                ),
            },
            "justification": {
                "type": "string",
                "description": (
                    "Required with sandbox_permissions: one sentence for the user explaining why this exact command needs "
                    "the wider access. Use the language of the user’s current request."
                ),
            },
        },
        "required": ["description", "command"],
    },
)

job_output_tool: LocalTool = _ShellTool(
    ShellJobs.output, name="job_output",
    description="Read a background job: output since the previous read for stream jobs, or the result of a finished final-output job.",
    parameters={
        "type": "object",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "Job id returned by the tool that started the background work.",
            },
            "wait": {
                "type": "boolean",
                "description": (
                    "Block until the job finishes or the timeout expires; a timed-out wait leaves the job running. "
                    "Defaults to false."
                ),
            },
            "timeout_ms": {
                "type": "number",
                "description": "Max wait in milliseconds with wait: true. Defaults to and is capped by configuration.",
            },
        },
        "required": ["job_id"],
    },
    read_only=True,
)

job_list_tool: LocalTool = _ShellTool(
    ShellJobs.list_jobs, name="job_list",
    description="List your background jobs (running and finished) with their ids, kinds, and statuses.",
    parameters={"type": "object", "properties": {}},
    concurrency_safe=True, read_only=True,
)

job_kill_tool: LocalTool = _ShellTool(
    ShellJobs.kill, name="job_kill",
    description="Request cancellation of a running background job.",
    parameters={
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
    },
)
