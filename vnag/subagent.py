"""核心委派运行时：管理本轮工具目录、权限上下文、子会话执行、后台委派与内置委派工具。"""


from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
import inspect
import json
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING, Annotated, Any, Final, TypeIs

from .catalog import list_static_models
from .constant import (
    FATAL_WARNING_CODES as FATAL_WARNING_CODES,
    DeltaEvent,
    FinishReason,
)
from .gateway import BaseGateway, sanitize_diagnostic
from .interaction import ToolContext, active_tool_context, get_cancel_check, use_ask_handler, use_tool_context
from .local import LocalTool, is_async_callable, tool
from .object import ModelInfo, Profile, ToolCall, ToolError, ToolSchema
from .policy import PathPolicy, get_active_path_policy, use_path_policy
from .profile import SHELL_TOOL, build_system_prompt, is_dynamic_prompt_profile, mark_dynamic_profile
from .progress import SubagentRun
from .shell import ShellJobs, run_shell
from .skill import SkillManager
from .spill import get_active_spill_dir, use_spill_dir
from .task import TaskManager, TaskOwner
from .utility import use_home_dir

if TYPE_CHECKING:
    from .agent import AgentTool, TaskAgent, ToolApproveCallback
    from .engine import AgentEngine
    from .instructions import ProjectInstructions

# 子代理工具注册名
DELEGATE_TOOL_NAME: Final[str] = "delegate"
LIST_MODELS_TOOL_NAME: Final[str] = "list_models"

# 整棵委派树共享活动名额，各分支单独计算嵌套层数。
DEFAULT_MAX_SUBAGENT_DEPTH: Final[int] = 3
MAX_ACTIVE_SUBAGENTS: Final[int] = 8

# 提示词告知模型权限边界，实际授权由 SubagentContext.permits 复核。
_READ_ONLY_CONSTRAINT: Final[str] = (
    "\n\n[只读子代理约束] 你当前处于只读隔离模式，仅可读取与分析信息，"
    "严禁修改任何文件、执行写命令或触发外部状态变更。"
)


@dataclass(frozen=True, slots=True)
class SubagentContext:
    """固定本轮路由、授权上限与取消信号，保留父 Profile 以复核撤权。"""

    # 父会话引擎与默认模型路由
    engine: "AgentEngine"
    parent_profile: Profile
    parent_gateway_name: str
    parent_model: str
    parent_reasoning_effort: str | None = None

    # 父会话审批与路径/溢写隔离配置
    parent_approve: "ToolApproveCallback | None" = None
    parent_spill_dir: Path | None = None
    parent_path_policy: PathPolicy | None = None

    # 递归深度与只读/工具白名单边界
    depth: int = 0
    max_depth: int = DEFAULT_MAX_SUBAGENT_DEPTH
    force_read_only: bool = False
    allowed_tools: frozenset[str] | None = None

    # 并行任务共享取消检查和名额，关闭子会话后才归还名额。
    aborted_check: Callable[[], bool] | None = None
    slots: BoundedSemaphore = field(
        default_factory=lambda: BoundedSemaphore(MAX_ACTIVE_SUBAGENTS), repr=False, compare=False,
    )

    # 映射值为 None 表示轮初没有同名本地工具，审批不能转给后来注册的工具。
    bindings: dict[str, LocalTool | None] | None = field(default=None, repr=False, compare=False)

    progress: SubagentRun | None = field(default=None, repr=False, compare=False)

    # 只有顶层会话可以管理任务。后台子树继承独立取消信号，不持有父会话的管理权。
    owner: TaskOwner | None = None
    background: bool = False
    background_approval: Callable[[], "ToolApproveCallback"] | None = None

    # 子任务可改写目标模型。保留父轮授权时的 (网关名, 模型 ID)，委派前与实际目标比对。
    project: "ProjectInstructions | None" = field(default=None, repr=False)
    project_route: tuple[str, str] | None = None

    def check_project_target(self) -> None:
        """工具可指定模型，项目快照只能转给原接收方和同一工作区。"""
        if not self.project:
            return

        gateway = self.parent_gateway_name or self.engine.default_gateway_name
        if (gateway, self.parent_model) != self.project_route:
            raise ToolError("AGENTS.md 未授权发送到其他网关或模型")

        policy = self.parent_path_policy or self.engine.path_policy
        if not policy or policy.cwd != Path(self.project.source.root):
            raise ToolError("AGENTS.md 工作目录不匹配")

    def permits(self, name: str) -> bool:
        """生成目录与执行前共用授权规则，只读分支要求本地工具显式声明只读。"""
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return False

        local = self.engine.get_local_tool(name)
        if self.depth and local in TASK_TOOLS:
            return False
        if self.bindings is not None and self.bindings.get(name) is not local:
            return False

        if self.force_read_only and name != SkillManager.TOOL_NAME and not (local and local.read_only):
            return False

        return self.depth < self.max_depth or (name != DELEGATE_TOOL_NAME and not _is_role(local))


def _is_role(local: LocalTool | None) -> TypeIs["AgentTool"]:
    # AgentTool 依赖本模块的子会话执行逻辑，运行时再取类型。
    from .agent import AgentTool

    return isinstance(local, AgentTool)


class ToolDirectory:
    """按轮绑定实际工具，向模型仅展示一个委派入口。"""

    def __init__(
        self, agent: "TaskAgent", schemas: list[ToolSchema], local_names: frozenset[str],
    ) -> None:
        """绑定本轮的工具实例，防止后来注册的本地工具接手同名 MCP 调用。"""
        engine = agent.engine
        local_schemas = engine.get_local_schemas()
        self.bindings: dict[str, LocalTool | None] = {
            item.name: engine.get_local_tool(item.name)
            if item.name in local_names or local_schemas.get(item.name) is item else None
            for item in schemas
        }

        self.project_bound: bool = agent.project_instructions is not None
        self.roles: dict[str, str] = {}
        schemas = self._bind_roles(agent, schemas)
        self.allow_free: bool = self.bindings.get(DELEGATE_TOOL_NAME) is delegate
        parent = get_active_subagent_context()
        self.allow_background: bool = engine.task_manager is not None and not (parent and parent.depth)

        self.schemas: list[ToolSchema] = self._model_schemas(schemas) if self.roles else schemas
        if (self.roles or self.allow_free) and (self.project_bound or self.allow_background):
            self.schemas = [
                self._delegate_schema(item) if item.name == DELEGATE_TOOL_NAME else item for item in self.schemas
            ]
        self.schemas = self._restrict_shell_schema(self.schemas)

    def _bind_roles(self, agent: "TaskAgent", schemas: list[ToolSchema]) -> list[ToolSchema]:
        """固定角色未指定网关时使用引擎默认网关，跨路由角色同时移出目录和授权名单。"""
        default = agent.engine.default_gateway_name
        route = (agent.gateway_name or default, agent.model)
        for item in schemas:
            role = self.bindings[item.name]
            if not _is_role(role):
                continue

            if self.project_bound and (role.gateway_name or default, role.model) != route:
                del self.bindings[item.name]
            else:
                self.roles[item.name] = item.description

        if len(self.bindings) == len(schemas):
            return schemas
        return [item for item in schemas if item.name in self.bindings]

    def resolve(self, call: ToolCall) -> ToolCall:
        """分批前解析一次，协议错误与坏 JSON 一样在审批前结算。"""
        if call.parse_error:
            return call

        if call.name in self.roles:
            return call.model_copy(update={"parse_error": "请通过 delegate 指定角色"})

        if call.name != DELEGATE_TOOL_NAME:
            return call

        if self.project_bound and call.arguments.keys() & {"gateway", "model"}:
            return call.model_copy(update={"parse_error": "已绑定 AGENTS.md，请省略 gateway 和 model，沿用当前路由"})

        try:
            return self._resolve_delegate(call)
        except ToolError as exc:
            return call.model_copy(update={"parse_error": str(exc)})

    def _model_schemas(self, schemas: list[ToolSchema]) -> list[ToolSchema]:
        """将本轮授权的固定角色合并到 delegate 的候选列表中。"""
        schema = delegate.get_schema()
        if self.allow_free:
            schema.description = "省略 agent 时并行只读咨询。指定角色时由宿主绑定权限和路由，前台串行执行。"
        else:
            schema.description = "委派独立任务给指定角色，权限和模型由宿主绑定。"
            schema.parameters["properties"] = {"task": schema.parameters["properties"]["task"]}
            schema.parameters["required"] = ["task", "agent"]

        names = sorted(self.roles)
        schema.parameters["properties"]["agent"] = {
            "type": "string", "enum": names,
            "description": "；".join(f"{name}：{self.roles[name]}" for name in names),
        }

        # 在首个委派目标的位置合并目录，保持末尾的技能入口和其他工具顺序。
        visible: list[ToolSchema] = []
        inserted = False
        for item in schemas:
            if item.name != DELEGATE_TOOL_NAME and item.name not in self.roles:
                visible.append(item)
            elif not inserted:
                visible.append(schema)
                inserted = True

        return visible

    def _delegate_schema(self, schema: ToolSchema) -> ToolSchema:
        """仅修改本轮副本，避免影响同引擎中其他会话的工具目录。"""
        schema = schema.model_copy(deep=True)
        properties = schema.parameters["properties"]
        if self.project_bound:
            if self.allow_free:
                del properties["gateway"], properties["model"]
                properties["reasoning_effort"]["description"] = "自由咨询可选的推理强度档位，默认继承父会话。"
                if not self.roles:
                    schema.description = "并行咨询独立的只读子代理，不继承父会话历史。"
            schema.description += "已绑定 AGENTS.md，仅可委派给当前网关和模型。"

        if self.allow_background:
            properties["background"] = {
                "type": "boolean", "default": False,
                "description": "true 表示在后台独立执行，立即返回 task_id。默认等待最终结果。",
            }

        return schema

    def _restrict_shell_schema(self, schemas: list[ToolSchema]) -> list[ToolSchema]:
        """内置 Shell 在本轮无法查收作业时，只改出站副本，避免污染共享 Schema。"""
        shell = self.bindings.get(SHELL_TOOL)
        job_output = self.bindings.get("job_output")
        if shell is None or shell.function is not run_shell:
            return schemas

        if job_output is not None and job_output.function is ShellJobs.output:
            return schemas

        schema = shell.get_schema()
        properties = schema.parameters["properties"]
        del properties["run_in_background"]
        properties["timeoutMs"]["description"] = (
            "Timeout in milliseconds. The executor applies its configured default and cap, "
            "and kills the command on expiry."
        )
        return [schema if item.name == SHELL_TOOL else item for item in schemas]

    def _resolve_delegate(self, call: ToolCall) -> ToolCall:
        arguments = call.arguments.copy()
        background = arguments.pop("background", False)
        if not isinstance(background, bool):
            raise ToolError("background 必须为布尔值")
        if background and not self.allow_background:
            raise ToolError("当前会话未启用后台委派")

        task = arguments.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ToolError("delegate 需要非空字符串 task")

        # 固定角色的路由由宿主指定，只有自由咨询可由模型传入路由参数。
        if "agent" in arguments:
            name = arguments.pop("agent")
            if not isinstance(name, str) or name not in self.roles:
                raise ToolError("未授权的委派目标")
            if arguments.keys() != {"task"}:
                raise ToolError("固定角色仅接受 agent、task 和可选的 background")
        else:
            if not self.allow_free:
                raise ToolError("当前会话未授权自由咨询")
            delegate.validate_arguments(arguments)
            name = DELEGATE_TOOL_NAME

        if background:
            arguments["background"] = True

        return ToolCall(id=call.id, name=name, arguments=arguments)


@dataclass(slots=True)
class ChildStreamResult:
    """子智能体单轮流式消费后的聚合结果。"""

    content: str
    warnings: list[str]
    fatal_errors: list[str]
    finish_reason: FinishReason | None
    aborted: bool


_active_subagent_context: ContextVar[SubagentContext | None] = ContextVar(
    "vnag_active_subagent_context",
    default=None,
)


def get_active_subagent_context() -> SubagentContext | None:
    """返回当前线程上下文绑定的父代理快照；未绑定时返回 None。"""
    return _active_subagent_context.get()


@contextmanager
def use_subagent_context(ctx: SubagentContext | None) -> Iterator[None]:
    """在当前调用上下文绑定父代理快照，退出时自动恢复。"""
    token = _active_subagent_context.set(ctx)
    try:
        context = ToolContext(
            ctx.engine, ctx.parent_path_policy, ctx.aborted_check, ctx.permits,
        ) if ctx else None
        with use_tool_context(context):
            yield
    finally:
        _active_subagent_context.reset(token)


def progress_scope(run: SubagentRun) -> AbstractContextManager[None]:
    """只为实际委派的这一次调用附加观察记录，保留父轮的权限与取消信号。"""
    context = get_active_subagent_context()
    return use_subagent_context(replace(context, progress=run)) if context else nullcontext()


@tool(name=LIST_MODELS_TOOL_NAME, concurrency_safe=True, read_only=True)
def list_models(
    *,
    gateway: Annotated[
        str | None,
        "可选网关名称；留空时零网络列出已注册网关，传入网关名时查询该网关可用模型与能力元数据。",
    ] = None,
) -> str:
    """按需发现当前引擎已配置的网关与可用模型，避免向系统提示词静态倾倒全量模型表。"""
    ctx: SubagentContext = _require_context()
    engine = ctx.engine

    notice = "\n已绑定 AGENTS.md，模型列表仅供查询，委派只能使用当前网关和模型。" if ctx.project else ""
    gateway_name: str = (gateway or "").strip()
    if not gateway_name:
        default_gateway: str = engine.default_gateway_name
        parent_gateway: str = ctx.parent_gateway_name or default_gateway
        lines: list[str] = [
            "已注册网关列表（零网络查询）：",
            *(f"- {name}{' (default)' if name == default_gateway else ''}" for name in engine.list_gateways()),
            f"\n当前父会话路由: gateway={parent_gateway}, model={ctx.parent_model or '(未设置)'}",
            f"提示: 传入 gateway 参数调用 {LIST_MODELS_TOOL_NAME} 可查看该网关的可用模型与推理档位。",
        ]
        return "\n".join(lines) + notice

    instance = _require_registered_gateway(engine, gateway_name)
    models = engine.list_models(gateway_name)
    if not models:
        provider = getattr(instance, "gateway_name", "") or instance.default_name
        models = list_static_models(provider) if provider else []

    if not models:
        return f"网关 [{gateway_name}] 当前未返回可用模型列表。{notice}"

    lines = [f"网关 [{gateway_name}] 可用模型 ({len(models)}):"]
    lines.extend(_format_model_line(gateway_name, item) for item in models)
    return "\n".join(lines) + notice


@tool(name=DELEGATE_TOOL_NAME, concurrency_safe=True, read_only=True)
def delegate(
    task: Annotated[
        str,
        "发送给子代理的完整、自包含任务说明（子代理从干净上下文启动，不继承父对话历史）。",
    ],
    *,
    gateway: Annotated[
        str | None,
        "可选目标网关名称（留空继承父会话网关；跨网关切换时须同时提供 model）。",
    ] = None,
    model: Annotated[
        str | None,
        "可选目标模型 ID（留空时仅在未切换网关时继承父会话模型）。",
    ] = None,
    reasoning_effort: Annotated[
        str | None,
        "可选推理强度档位（如 off/low/medium/high/xhigh/max；跨模型切换省略时采用目标模型默认）。",
    ] = None,
) -> str:
    """向独立的只读子代理咨询，可并行选择不同网关和模型，不继承父会话历史。"""
    ctx = _require_context()
    if not (prompt := task.strip()):
        raise ToolError("delegate 的 task 参数不能为空")

    target = _resolve_child_route(ctx, gateway=gateway, model=model, reasoning_effort=reasoning_effort)
    return _run_child(target, prompt)


def collect_child_stream(
    child: "TaskAgent",
    prompt: str,
    *,
    aborted_check: Callable[[], bool] | None = None,
    error_fallback: str = "子代理流式响应报错",
    warning_prefix: str = "子代理触发告警",
    progress: SubagentRun | None = None,
) -> ChildStreamResult:
    """消费子智能体流式输出，传播父中止信号并分类收集正文、告警与致命错误。"""
    result = ChildStreamResult(content="", warnings=[], fatal_errors=[], finish_reason=None, aborted=False)
    content_parts: list[str] = []

    for delta in child.stream(prompt):
        if aborted_check is not None and aborted_check():
            result.aborted = True
            child.abort_stream()
            break

        if progress is not None and delta.usage is not None:
            progress.add_usage(delta.usage)
        if delta.content:
            content_parts.append(delta.content)
        if delta.finish_reason is not None:
            result.finish_reason = delta.finish_reason

        if delta.event == DeltaEvent.ERROR:
            result.fatal_errors.append(str(delta.payload.get("message") or error_fallback))
        if delta.event != DeltaEvent.WARNING:
            continue

        # 告警载荷可能来自自定义网关，致命告警缺失正文时仍须保留错误。
        code = delta.payload.get("code")
        message = delta.payload.get("message")
        text = message if isinstance(message, str) else str(message or "")
        if isinstance(code, str) and code in FATAL_WARNING_CODES:
            result.fatal_errors.append(text or f"{warning_prefix} {code}")
        elif text:
            result.warnings.append(text)

    result.content = "".join(content_parts)
    return result


def tool_scope(
    agent: "TaskAgent", policy: PathPolicy | None, cancel: Event, tools: tuple[str, ...] | None,
    *, bindings: dict[str, LocalTool | None] | None = None, owner: TaskOwner | None = None,
) -> Callable[[], AbstractContextManager[None]]:
    """每轮固定路由和授权上限，工作线程只引用本轮及祖先的取消信号。"""
    if tools == ():
        return nullcontext

    parent = get_active_subagent_context()
    ancestor_cancel = get_cancel_check()

    def cancelled() -> bool:
        return cancel.is_set() or (ancestor_cancel is not None and ancestor_cancel())

    allowed = frozenset(tools) if tools is not None else _profile_tools(agent.profile)
    if parent and parent.allowed_tools is not None:
        allowed &= parent.allowed_tools

    # 子轮沿用祖先的绑定，不能在目录刷新后用同名工具替换它。
    if parent and parent.bindings is not None:
        bindings = parent.bindings
    elif bindings is None:
        bindings = {name: agent.engine.get_local_tool(name) for name in allowed}

    context = SubagentContext(
        agent.engine, agent.profile, agent.session.gateway_name, agent.model,
        owner=owner, background=parent.background if parent else False,
        background_approval=agent.background_approval,
        project=agent.project_instructions,
        project_route=(agent.session.gateway_name or agent.engine.default_gateway_name, agent.model),
        parent_reasoning_effort=agent.reasoning_effort, parent_approve=agent.approve,
        parent_spill_dir=agent.get_spill_dir(), parent_path_policy=policy, aborted_check=cancelled,
        allowed_tools=allowed, bindings=bindings,
        force_read_only=parent.force_read_only if parent else False,
        depth=parent.depth if parent else 0,
        max_depth=parent.max_depth if parent else DEFAULT_MAX_SUBAGENT_DEPTH,
        slots=parent.slots if parent else BoundedSemaphore(MAX_ACTIVE_SUBAGENTS),
    )
    return partial(use_subagent_context, context)


def run_role(role: "AgentTool", prompt: str, policy: PathPolicy | None) -> str:
    """直接调用和本地工具调用共用固定角色绑定，继承当前链上的审批与取消。"""
    parent = get_active_subagent_context()
    if parent is None:
        # 从引擎视图直接调用时，沿用该视图的 MCP 目录。
        context = active_tool_context.get()
        engine = role.engine
        if context and context.engine.get_local_tool(role.name) is role:
            engine = context.engine

        target = SubagentContext(
            engine, role.profile, role.gateway_name, role.model, parent_path_policy=policy,
            parent_spill_dir=get_active_spill_dir(), aborted_check=get_cancel_check(),
        )
    else:
        if parent.depth and parent.engine.get_local_tool(role.name) is not role:
            raise ToolError(f"子代理未被授权调用角色 [{role.name}]")

        target = replace(
            parent, parent_gateway_name=role.gateway_name, parent_model=role.model,
            parent_reasoning_effort=None, parent_path_policy=policy or parent.parent_path_policy,
        )

    return _run_child(target, prompt, role=role)


def _run_child(ctx: SubagentContext, prompt: str, *, role: "AgentTool | None" = None) -> str:
    """按目标路由和祖先授权收窄子会话，所有目标共用深度、活动名额和回收路径。"""
    target = _child_context(ctx, role)
    return _execute_child(target, prompt, role.name if role else None, progress=ctx.progress)


def _execute_child(
    target: SubagentContext, prompt: str, agent_tool_name: str | None, *, progress: SubagentRun | None = None,
) -> str:
    """执行已确定权限和路由的临时子会话，后台执行不回传父轮进度。"""
    # 保留创建与关闭异常。只有咨询执行阶段的非业务异常才转换为 ToolError。
    with _temporary_child(target, agent_tool_name) as child:
        try:
            if progress is not None:
                gateway = target.parent_gateway_name or target.engine.default_gateway_name
                progress.start(child.id, gateway, target.parent_model)
                _check_child_cancelled(target, agent_tool_name)

            child.set_model(target.parent_model)
            if target.parent_reasoning_effort is not None:
                child.set_reasoning_effort(target.parent_reasoning_effort)

            prefix = "子智能体" if agent_tool_name else "子代理"
            with use_path_policy(_child_policy(target)), use_spill_dir(None), use_subagent_context(target):
                result = collect_child_stream(
                    child, prompt, aborted_check=target.aborted_check, progress=progress,
                    error_fallback=f"{prefix}流式响应报错", warning_prefix=f"{prefix}触发告警",
                )
                _check_child_cancelled(target, agent_tool_name, aborted=result.aborted)
                return _child_output(result, agent_tool_name)
        except ToolError:
            raise
        except Exception as exc:
            if agent_tool_name:
                raise
            raise ToolError(sanitize_diagnostic(f"子代理执行失败: {type(exc).__name__}: {exc}")) from exc


def _child_context(ctx: SubagentContext, role: "AgentTool | None") -> SubagentContext:
    """根角色由宿主单独授权，动态委派和更深层的角色都只能收窄。"""
    ctx.check_project_target()
    if ctx.depth >= ctx.max_depth:
        raise ToolError(f"已达到子代理最大递归深度限制 (depth={ctx.depth}, max_depth={ctx.max_depth})")

    read_only = role is None or role.read_only
    if ctx.force_read_only and not read_only:
        raise ToolError("当前处于只读子代理隔离环境，禁止派发可写子代理 (read_only=False)")

    entry = role.name if role else DELEGATE_TOOL_NAME
    if ctx.depth and not ctx.permits(entry):
        raise ToolError(f"子代理未被授权调用工具 [{entry}]")

    # 轮初上限不可扩大，审批期间从父 Profile 撤回的权限也不能转授。
    ceiling = None
    if role is None or ctx.depth:
        ceiling = _profile_tools(ctx.parent_profile)
        if ctx.allowed_tools is not None:
            ceiling &= ctx.allowed_tools

    target = replace(
        ctx, depth=ctx.depth + 1, force_read_only=read_only, allowed_tools=ceiling, progress=None,
        bindings=ctx.bindings if ceiling is not None else None,
        parent_path_policy=ctx.parent_path_policy.with_spill_dir(None) if ctx.parent_path_policy else None,
    )
    profile = _child_profile(target, role.profile if role else ctx.parent_profile)
    return replace(target, parent_profile=profile, allowed_tools=_profile_tools(profile))


def _child_profile(ctx: SubagentContext, base: Profile) -> Profile:
    """按同一组有效权限生成 Profile、技能入口与动态提示词。"""
    available = {schema.name for schema in ctx.engine.get_tool_schemas(base.tools)}
    tools = [
        name for name in base.tools
        if name in available and ctx.permits(name) and not ctx.engine.tool_requires_ask_handler(name)
    ]
    use_skills = (
        base.use_skills and ctx.permits(SkillManager.TOOL_NAME) and ctx.engine.has_tool(SkillManager.TOOL_NAME)
    )

    # 动态提示词按收窄后的目录重建，保留自定义 Profile 原有的正文。
    policy = ctx.parent_path_policy or ctx.engine.path_policy or get_active_path_policy()
    dynamic = is_dynamic_prompt_profile(base)
    prompt = (
        build_system_prompt(
            tools,
            cwd=policy.cwd if policy else None,
            sandbox_mode=policy.sandbox_mode if policy else None,
            additional_writable_roots=policy.additional_writable_roots if policy else (),
        )
        if dynamic
        else base.prompt
    )
    suffix = _READ_ONLY_CONSTRAINT if ctx.force_read_only and _READ_ONLY_CONSTRAINT.strip() not in prompt else ""
    profile = base.model_copy(update={"tools": tools, "use_skills": use_skills, "prompt": prompt + suffix}, deep=True)
    if dynamic:
        mark_dynamic_profile(profile, suffix=suffix)
    return profile


def _profile_tools(profile: Profile) -> frozenset[str]:
    """技能入口单独受 use_skills 控制，不接受 tools 中手写的保留名。"""
    names = frozenset(profile.tools)
    return names | {SkillManager.TOOL_NAME} if profile.use_skills else names - {SkillManager.TOOL_NAME}


@contextmanager
def _temporary_child(ctx: SubagentContext, agent_tool_name: str | None) -> Iterator["TaskAgent"]:
    """整棵委派树共享活动名额，满时立即拒绝，关闭完成或创建失败后才归还。"""
    options: dict[str, Any] = {
        "gateway_name": ctx.parent_gateway_name or None,
        "approve": ctx.parent_approve,
        "path_policy": ctx.parent_path_policy,
    }
    if agent_tool_name is not None:  # 兼容只接受部分可选关键字的引擎子类。
        options = {key: value for key, value in options.items() if value is not None}

    if not ctx.slots.acquire(blocking=False):
        raise ToolError("活动子代理名额已满")

    try:
        _check_child_cancelled(ctx, agent_tool_name)
        with closing(ctx.engine.create_agent(ctx.parent_profile, save=False, register=False, **options)) as child:
            if ctx.project:
                child.bind_project_instructions(ctx.project)

            yield child
    finally:
        ctx.slots.release()


def _child_policy(ctx: SubagentContext) -> PathPolicy | None:
    """从环境策略剥离父会话私有溢写目录，保留宿主指定的工作区。"""
    if policy := ctx.parent_path_policy or ctx.engine.path_policy:
        return policy

    policy = get_active_path_policy()
    spill = ctx.parent_spill_dir
    if policy and spill and policy.spill_dir == spill.expanduser().resolve():
        return policy.with_spill_dir(None)
    return policy


def _check_child_cancelled(ctx: SubagentContext, agent_tool_name: str | None, *, aborted: bool = False) -> None:
    """派发前和流结束后均检查父取消，覆盖没有产生任何帧的子会话。"""
    if aborted or (ctx.aborted_check is not None and ctx.aborted_check()):
        label = f"智能体工具 [{agent_tool_name}] " if agent_tool_name is not None else "子代理"
        raise ToolError(f"{label}任务已随父会话中止")


def _child_output(result: ChildStreamResult, agent_tool_name: str | None) -> str:
    """固定角色原样返回正文，动态委派附带告警或失败时的部分输出。"""
    if result.fatal_errors or result.finish_reason in (FinishReason.ERROR, FinishReason.UNKNOWN):
        reason = "; ".join(result.fatal_errors) or f"模型以 {result.finish_reason} 状态结束"
        if agent_tool_name is not None:
            raise ToolError(sanitize_diagnostic(f"智能体工具 [{agent_tool_name}] 执行异常: {reason}"))

        detail = f"子代理异常未完成: {reason}"
        if partial_text := result.content.strip():
            detail += f"\n部分输出: {sanitize_diagnostic(partial_text, max_len=256)}"
        raise ToolError(detail)

    if agent_tool_name is not None:
        return result.content

    text = result.content.strip()
    if warnings := "; ".join(result.warnings):
        return f"{text}\n\n[子代理告警: {warnings}]" if text else f"子代理未返回正文，告警: {warnings}"
    return text or "子代理已完成，但未返回正文内容。"


def _require_context() -> SubagentContext:
    """获取当前活跃子代理上下文，脱离 TaskAgent 执行时显式报错。"""
    ctx = get_active_subagent_context()
    if ctx is None:
        raise ToolError("当前不在智能体执行上下文中，无法调用子代理工具")
    return ctx


def wait_for_tool_cleanup(*, completed: bool) -> bool:
    """后台子树必须等在途工具实际退出，避免提前释放工作区写入名额。"""
    ctx = get_active_subagent_context()
    return completed or (ctx is not None and ctx.background)


def _task_owner(ctx: SubagentContext) -> tuple[TaskManager, TaskOwner]:
    """后台能力只授予启用调度器的顶层会话，归属由当前轮决定。"""
    manager = ctx.engine.task_manager
    if manager is None or ctx.depth or ctx.owner is None:
        raise ToolError("当前会话无权使用后台任务")

    return manager, ctx.owner


def _task_status(task_id: str) -> str:
    """查询本会话的后台任务状态，已结束时同时返回结果。"""
    manager, owner = _task_owner(_require_context())
    return manager.status(owner, task_id).as_json()


def _task_cancel(task_id: str) -> str:
    """请求取消本会话的后台任务。任务退出前仍占用名额。"""
    manager, owner = _task_owner(_require_context())
    return manager.cancel(owner, task_id).as_json()


def _task_wait(task_id: str, *, timeout: float = 30) -> str:
    """等待本会话的后台任务结束。timeout 为 0 到 60 秒，超时只返回当前状态。"""
    manager, owner = _task_owner(_require_context())
    return manager.wait(owner, task_id, timeout=timeout, aborted_check=get_cancel_check()).as_json()


# 仅在引擎启用后台任务时注册，具体工具仍需 Profile 逐项授权。
TASK_TOOLS: Final[tuple[LocalTool, ...]] = (
    LocalTool(_task_status, name="task_status", read_only=True),
    LocalTool(_task_wait, name="task_wait", read_only=True),
    LocalTool(_task_cancel, name="task_cancel"),
)


def try_submit_background(local: LocalTool | None, call: ToolCall, policy: PathPolicy) -> str | None:
    """只有委派工具解释调度标志，其他工具可以自行定义 background 参数。"""
    if local is delegate:
        return submit_background(call, policy, role=None)
    if _is_role(local):
        return submit_background(call, policy, role=local)
    return None


def submit_background(call: ToolCall, policy: PathPolicy, *, role: "AgentTool | None") -> str:
    """在受理前确定路由、权限、审批与工作区，任务退出独立于父轮。"""
    ctx = _require_context()
    manager, owner = _task_owner(ctx)

    # 调度标志已经由工具目录校验，目标工具只接收自己的参数。
    arguments = call.arguments.copy()
    del arguments["background"]
    if role is None:
        route = delegate.validate_arguments(arguments)
        prompt = route.pop("task").strip()
        ctx = _resolve_child_route(ctx, **route)
    else:
        prompt = role.validate_arguments(arguments)["task"]
        ctx = replace(
            ctx, parent_gateway_name=role.gateway_name, parent_model=role.model, parent_reasoning_effort=None,
        )

    ctx = replace(ctx, parent_path_policy=policy.with_spill_dir(None), parent_spill_dir=None)
    target = _child_context(ctx, role)
    role_name = role.name if role else None

    # 交互宿主可在提交时固定后台审批策略。构造回调期间父轮仍可能被取消。
    approval = target.parent_approve
    if ctx.background_approval is not None:
        approval = ctx.background_approval()
        if inspect.iscoroutine(approval):
            approval.close()
        if not callable(approval) or is_async_callable(approval):
            raise ToolError("后台审批工厂必须返回同步回调")

    _check_child_cancelled(ctx, role_name)
    target = replace(
        target, parent_approve=approval, aborted_check=None, owner=None, background=True, background_approval=None,
    )

    def run(cancelled: Event) -> str:
        child = replace(target, aborted_check=cancelled.is_set)
        with use_home_dir(child.engine.home_dir), use_path_policy(child.parent_path_policy), use_ask_handler(None):
            return _execute_child(child, prompt, role_name)

    gateway = target.parent_gateway_name or target.engine.default_gateway_name
    return manager.submit(
        owner, run, workspace=policy.cwd, writable=not target.force_read_only,
        target=role_name or f"{gateway}/{target.parent_model}",
    ).as_json()


@dataclass(slots=True)
class _TaskNotice:
    """记录通知是否已作为新一轮输入提交，避免异常重试重复写入。"""

    session_id: str
    committed: bool = False


_notice: ContextVar[_TaskNotice | None] = ContextVar("vnag_task_notice", default=None)


def is_task_notice(session_id: str) -> bool:
    """通知轮仅用于汇报，不允许任务输出触发工具调用。"""
    notice = _notice.get()
    return notice is not None and notice.session_id == session_id


def commit_task_notice(session_id: str) -> None:
    """首次保存成功后通知已消费，后续模型调用失败也不重新投递。"""
    notice = _notice.get()
    if notice is not None and notice.session_id == session_id:
        notice.committed = True


@contextmanager
def task_notice(manager: TaskManager | None, owner: TaskOwner, task_id: str) -> Iterator[str]:
    """原子领取通知，父会话忙或输入未能保存时允许宿主稍后重试。"""
    if manager is None:
        raise ToolError("当前会话未启用后台任务")
    report = manager.claim_report(owner, task_id)
    notice = _TaskNotice(owner.session_id)
    token = _notice.set(notice)
    try:
        yield json.dumps({
            "source": "host", "task_id": report.task_id, "status": report.status, "output": report.output,
        }, ensure_ascii=False)
    finally:
        _notice.reset(token)
        if not notice.committed:
            manager.release_report(owner, task_id)


def _resolve_child_route(
    ctx: SubagentContext, *, gateway: str | None, model: str | None, reasoning_effort: str | None,
) -> SubagentContext:
    """校验咨询路由，跨网关或模型时同时清除会话与 Profile 的默认推理档位。"""
    engine = ctx.engine
    requested_model: str = (model or "").strip()
    requested_effort: str | None = (reasoning_effort or "").strip() or None

    # 空网关名保留“跟随默认网关”的含义，比较和查询时才解析成实际名称。
    target_gateway = (gateway or "").strip() or ctx.parent_gateway_name
    gateway_name: str = target_gateway or engine.default_gateway_name
    gateway_instance: BaseGateway = _require_registered_gateway(engine, gateway_name)
    switched_gateway = gateway_name != (ctx.parent_gateway_name or engine.default_gateway_name)

    if switched_gateway and not requested_model:
        raise ToolError(
            f"切换到网关 [{gateway_name}] 时必须显式指定 model；"
            f"可先调用 {LIST_MODELS_TOOL_NAME}(gateway=\"{gateway_name}\") 查询可用模型。"
        )

    target_model: str = requested_model or ctx.parent_model
    if not target_model:
        raise ToolError("缺少目标模型 model，请显式指定 model 或先为父会话设置模型")

    # 厂商未提供档位列表时，显式参数交由目标网关处理。
    info = gateway_instance.get_model_info(target_model) if requested_effort is not None else None
    if info is not None and info.reasoning_efforts and requested_effort not in info.reasoning_efforts:
        supported = ", ".join(info.reasoning_efforts)
        raise ToolError(
            f"模型 [{gateway_name}/{target_model}] 不支持 reasoning_effort={requested_effort!r}，"
            f"支持档位: {supported}"
        )

    # 仅在路由不变时继承父档位，否则还需清除 Profile 的默认值。
    profile = ctx.parent_profile
    if switched_gateway or target_model != ctx.parent_model:
        profile = profile.model_copy(update={"reasoning_effort": None})
    elif requested_effort is None:
        requested_effort = ctx.parent_reasoning_effort

    return replace(
        ctx, parent_gateway_name=target_gateway, parent_model=target_model,
        parent_reasoning_effort=requested_effort, parent_profile=profile,
    )


def _require_registered_gateway(engine: "AgentEngine", gateway_name: str) -> BaseGateway:
    """校验网关已在引擎注册并返回实例，缺失时返回带发现提示的 ToolError。"""
    try:
        return engine.get_gateway(gateway_name)
    except ValueError as exc:
        available: str = ", ".join(engine.list_gateways())
        raise ToolError(
            f"{exc}。已注册网关: {available}。可先调用 {LIST_MODELS_TOOL_NAME} 查看可用配置。"
        ) from exc


def _format_model_line(gateway_name: str, info: ModelInfo) -> str:
    """将单个模型能力元数据格式化为紧凑单行摘要。"""
    parts: list[str] = []
    if info.name and info.name != info.id:
        parts.append(info.name)
    if info.context_window > 0:
        parts.append(f"context={info.context_window:,}")
    if info.max_output_tokens > 0:
        parts.append(f"max_out={info.max_output_tokens:,}")
    if info.reasoning_efforts:
        parts.append(f"efforts={','.join(info.reasoning_efforts)}")
    if info.default_reasoning_effort:
        parts.append(f"default_effort={info.default_reasoning_effort}")

    suffix: str = f" — {', '.join(parts)}" if parts else ""
    return f"- {gateway_name}/{info.id}{suffix}"
