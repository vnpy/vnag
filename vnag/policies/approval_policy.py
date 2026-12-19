"""无状态权限判定与交互审批策略。"""

import uuid
from collections.abc import Callable, Sequence
from typing import Final, Literal

from ..constant import ErrorCode, PermissionMode
from ..event import ApprovalRequested, PermissionOption
from ..object import ToolResultBlock
from ..policy import BasePolicy, ToolCallContext, ToolNext
from ..tool import LocalTool, ToolAccess, ToolManager

Decision = Literal["allow", "ask", "deny"]

_SESSION_ALLOW_STATE_KEY: Final[str] = "_policy_approval_session"

_DEFAULT_TOOL_ACCESS: Final[dict[str, ToolAccess]] = {
    "read": "read",
    "glob": "read",
    "grep": "read",
    "job_list": "read",
    "skill": "read",
    "todo_write": "session",
    "ask_user_question": "session",
    "job_output": "session",
    "job_kill": "session",
    "web_search": "network",
    "web_fetch": "network",
    "write": "write",
    "edit": "write",
    "apply_patch": "write",
    "bash": "execute",
    "pwsh": "execute",
}

_DECISION_MATRIX: Final[dict[tuple[PermissionMode, ToolAccess], Decision]] = {
    # 只读模式：拒绝任何文件写入与命令执行
    (PermissionMode.READ_ONLY, "read"): "allow",
    (PermissionMode.READ_ONLY, "session"): "allow",
    (PermissionMode.READ_ONLY, "network"): "allow",
    (PermissionMode.READ_ONLY, "write"): "deny",
    (PermissionMode.READ_ONLY, "execute"): "deny",
    # 工作区可写模式：文件写入由 PathPolicy 锁在 cwd，命令执行触发审批
    (PermissionMode.WORKSPACE_WRITE, "read"): "allow",
    (PermissionMode.WORKSPACE_WRITE, "session"): "allow",
    (PermissionMode.WORKSPACE_WRITE, "network"): "allow",
    (PermissionMode.WORKSPACE_WRITE, "write"): "allow",
    (PermissionMode.WORKSPACE_WRITE, "execute"): "ask",
    # 完全访问模式：放行全部已注册工具
    (PermissionMode.FULL_ACCESS, "read"): "allow",
    (PermissionMode.FULL_ACCESS, "session"): "allow",
    (PermissionMode.FULL_ACCESS, "network"): "allow",
    (PermissionMode.FULL_ACCESS, "write"): "allow",
    (PermissionMode.FULL_ACCESS, "execute"): "allow",
    # 无人值守模式：放行工作区安全读写，禁止触发人工审批的操作
    (PermissionMode.UNATTENDED, "read"): "allow",
    (PermissionMode.UNATTENDED, "session"): "allow",
    (PermissionMode.UNATTENDED, "network"): "allow",
    (PermissionMode.UNATTENDED, "write"): "allow",
    (PermissionMode.UNATTENDED, "execute"): "deny",
}


def _deny_result(ctx: ToolCallContext, message: str) -> ToolResultBlock:
    """构造权限拒绝的失败工具结果。"""
    return ToolResultBlock(
        call_id=ctx.call_id,
        name=ctx.name,
        content=f"Error: {message}",
        is_error=True,
        error_code=ErrorCode.PERMISSION_DENIED,
    )


class ApprovalPolicy(BasePolicy):
    """
    基于 PermissionMode 的无状态工具权限判定与交互审批策略。

    审批结果按会话隔离缓存 allow_session 授权；未识别工具保守回退为 execute 类别；
    需要审批但未配置 ctx.agent.request_approval 时默认安全拒绝，避免无头会话或子代理挂起。
    """

    name: str = "approval"
    order: int = 10

    def __init__(
        self,
        *,
        tools: ToolManager | None = None,
        access_resolver: Callable[[str], ToolAccess] | None = None,
        allow_tools: Sequence[str] = (),
        ask_tools: Sequence[str] = (),
        deny_tools: Sequence[str] = (),
    ) -> None:
        """初始化工具访问分类解析器与显式放行/询问/拒绝覆写表。"""
        self._tools: ToolManager | None = tools
        self._access_resolver: Callable[[str], ToolAccess] | None = access_resolver
        self._allow_tools: Final[frozenset[str]] = frozenset(allow_tools)
        self._ask_tools: Final[frozenset[str]] = frozenset(ask_tools)
        self._deny_tools: Final[frozenset[str]] = frozenset(deny_tools)

    def _resolve_access(self, tool_name: str) -> ToolAccess:
        if self._access_resolver is not None:
            return self._access_resolver(tool_name)
        if self._tools is not None:
            found: LocalTool | None = self._tools.get_tool(tool_name)
            if found is not None:
                return found.access
        # 未知自定义工具在无工具表解析时采用最保守的 execute 类别（fail-closed）
        return _DEFAULT_TOOL_ACCESS.get(tool_name, "execute")

    def decide(self, mode: PermissionMode, tool_name: str) -> Decision:
        """根据权限模式、显式覆写表与工具访问类别返回 allow / ask / deny。"""
        if tool_name in self._deny_tools:
            return "deny"
        if tool_name in self._ask_tools:
            return "deny" if mode == PermissionMode.UNATTENDED else "ask"
        if tool_name in self._allow_tools:
            return "allow"

        access: ToolAccess = self._resolve_access(tool_name)
        return _DECISION_MATRIX.get((mode, access), "deny")

    async def on_tool_call(
        self,
        ctx: ToolCallContext,
        call_next: ToolNext,
    ) -> ToolResultBlock:
        """在工具派发前执行权限判定，按需挂起审批或短路返回拒绝结果。"""
        mode: PermissionMode = ctx.agent.permission_mode
        decision: Decision = self.decide(mode, ctx.name)

        if decision == "allow":
            return await call_next(ctx)

        if decision == "deny":
            return _deny_result(
                ctx,
                f"Tool '{ctx.name}' is not permitted under permission mode '{mode.value}'.",
            )

        # 命中本会话 allow_session 缓存时直接放行，无需重复弹窗
        approved_raw: object = ctx.agent.state.get(_SESSION_ALLOW_STATE_KEY)
        approved_set: set[str] = (
            approved_raw if isinstance(approved_raw, set) else set()
        )
        if ctx.name in approved_set:
            return await call_next(ctx)

        # 未配置审批回调时默认安全拒绝（fail-closed）
        if ctx.agent.request_approval is None:
            return _deny_result(
                ctx,
                (
                    f"Tool '{ctx.name}' requires user approval under permission "
                    f"mode '{mode.value}', but no approval handler is available."
                ),
            )

        reason: str = self._build_reason(ctx)
        options: list[PermissionOption] = [
            PermissionOption(id="allow_once", label="Allow once"),
            PermissionOption(
                id="allow_session",
                label=f"Allow all '{ctx.name}' calls for this session",
            ),
            PermissionOption(id="deny", label="Deny"),
        ]
        event = ApprovalRequested(
            session_id=ctx.agent.session_id,
            turn_id=ctx.agent.turn_id,
            request_id=f"apr-{uuid.uuid4().hex[:12]}",
            tool_name=ctx.name,
            reason=reason,
            options=options,
        )
        choice: str = await ctx.agent.request_approval(event)

        if choice == "allow_once":
            return await call_next(ctx)
        if choice == "allow_session":
            approved_set.add(ctx.name)
            ctx.agent.state[_SESSION_ALLOW_STATE_KEY] = approved_set
            return await call_next(ctx)

        return _deny_result(
            ctx,
            f"Tool '{ctx.name}' execution was denied (decision={choice or 'deny'}).",
        )

    def _build_reason(self, ctx: ToolCallContext) -> str:
        desc: object = ctx.arguments.get("description")
        cmd: object = ctx.arguments.get("command")
        workdir: object = ctx.arguments.get("workdir")

        if isinstance(cmd, str) and cmd.strip():
            # Shell 审批必须始终展示真实命令与工作目录，避免仅显示模型描述掩盖高危命令
            preview: str = cmd.strip()
            if len(preview) > 500:
                preview = preview[:497] + "..."
            parts: list[str] = [f"Execute {ctx.name}"]
            if isinstance(desc, str) and desc.strip():
                parts[0] = f"Execute {ctx.name} ({desc.strip()})"
            parts.append(f"command: {preview}")
            if isinstance(workdir, str) and workdir.strip():
                parts.append(f"workdir: {workdir.strip()}")
            else:
                parts.append(f"workdir: {ctx.agent.cwd}")
            return " | ".join(parts)

        if isinstance(desc, str) and desc.strip():
            return f"Approve {ctx.name}: {desc.strip()}"
        return f"Approve tool call '{ctx.name}'"
