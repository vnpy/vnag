"""提供只读工具 list_models 和 consult，与固定角色共用同步委派流程。"""


from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING, Annotated, Any, Final

from ..catalog import list_static_models
from ..constant import (
    FATAL_WARNING_CODES as FATAL_WARNING_CODES,
    DeltaEvent,
    FinishReason,
)
from ..gateway import BaseGateway, sanitize_diagnostic
from ..interaction import ToolContext, active_tool_context, get_cancel_check, use_tool_context
from ..local import LocalTool, tool
from ..object import ModelInfo, Profile, ToolError, ToolSchema
from ..policy import PathPolicy, get_active_path_policy, use_path_policy
from ..profile import build_system_prompt, is_dynamic_prompt_profile, mark_dynamic_profile
from ..skill import SkillManager
from ..spill import get_active_spill_dir, use_spill_dir

if TYPE_CHECKING:
    from ..agent import AgentTool, TaskAgent, ToolApproveCallback
    from ..engine import AgentEngine

# 子代理工具注册名
CONSULT_TOOL_NAME: Final[str] = "consult"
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

    def permits(self, name: str) -> bool:
        """生成目录与执行前共用授权规则，只读分支要求本地工具显式声明只读。"""
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return False

        local = self.engine.get_local_tool(name)
        if self.bindings is not None and self.bindings.get(name) is not local:
            return False

        if self.force_read_only and name != SkillManager.TOOL_NAME and not (local and local.read_only):
            return False

        return self.depth < self.max_depth or (name != CONSULT_TOOL_NAME and not isinstance(local, RoleTool))


class RoleTool(LocalTool):
    """固定角色的本地工具绑定，保留单参数协议和串行调度。"""

    def __init__(self, role: "AgentTool") -> None:
        """注册时沿用角色 Schema，路径策略只从执行上下文获取。"""
        self.role: AgentTool = role
        super().__init__(self._dispatch, role.name, role.description, role.parameters, read_only=role.read_only)

    def _dispatch(self, **arguments: Any) -> str:
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str):
            raise ToolError(f"工具 [{self.name}] 缺少有效的字符串参数 prompt")

        context = active_tool_context.get()
        return self.role.execute(prompt, path_policy=context.path_policy if context else None)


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
        return "\n".join(lines)

    instance = _require_registered_gateway(engine, gateway_name)
    models = engine.list_models(gateway_name)
    if not models:
        provider = getattr(instance, "gateway_name", "") or instance.default_name
        models = list_static_models(provider) if provider else []

    if not models:
        return f"网关 [{gateway_name}] 当前未返回可用模型列表。"

    lines = [f"网关 [{gateway_name}] 可用模型 ({len(models)}):"]
    lines.extend(_format_model_line(gateway_name, item) for item in models)
    return "\n".join(lines)


@tool(name=CONSULT_TOOL_NAME, concurrency_safe=True, read_only=True)
def consult(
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
        raise ToolError("consult 的 task 参数不能为空")

    target = _resolve_child_route(ctx, gateway=gateway, model=model, reasoning_effort=reasoning_effort)
    return _run_child(target, prompt)


def collect_child_stream(
    child: "TaskAgent",
    prompt: str,
    *,
    aborted_check: Callable[[], bool] | None = None,
    error_fallback: str = "子代理流式响应报错",
    warning_prefix: str = "子代理触发告警",
) -> ChildStreamResult:
    """消费子智能体流式输出，传播父中止信号并分类收集正文、告警与致命错误。"""
    result = ChildStreamResult(content="", warnings=[], fatal_errors=[], finish_reason=None, aborted=False)
    content_parts: list[str] = []

    for delta in child.stream(prompt):
        if aborted_check is not None and aborted_check():
            result.aborted = True
            child.abort_stream()
            break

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


def _tool_scope(
    agent: "TaskAgent", policy: PathPolicy | None, cancel: Event, tools: tuple[str, ...] | None,
    *, schemas: list[ToolSchema] | None = None, local_names: frozenset[str] = frozenset(),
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
    elif schemas is None:
        bindings = {name: agent.engine.get_local_tool(name) for name in allowed}
    else:
        # 已注册的本地实例不能被替换。新名称只有在本轮拿到它的本地 Schema 时才生效。
        local = agent.engine.get_local_schemas()
        bindings = dict.fromkeys(allowed)
        bindings.update(
            (schema.name, agent.engine.get_local_tool(schema.name))
            for schema in schemas if schema.name in local_names or local.get(schema.name) is schema
        )

    context = SubagentContext(
        agent.engine, agent.profile, agent.session.gateway_name, agent.model,
        parent_reasoning_effort=agent.reasoning_effort, parent_approve=agent.approve,
        parent_spill_dir=agent.get_spill_dir(), parent_path_policy=policy, aborted_check=cancelled,
        allowed_tools=allowed, bindings=bindings,
        force_read_only=parent.force_read_only if parent else False,
        depth=parent.depth if parent else 0,
        max_depth=parent.max_depth if parent else DEFAULT_MAX_SUBAGENT_DEPTH,
        slots=parent.slots if parent else BoundedSemaphore(MAX_ACTIVE_SUBAGENTS),
    )
    return partial(use_subagent_context, context)


def _run_role(role: "AgentTool", prompt: str, policy: PathPolicy | None) -> str:
    """直接调用和本地工具调用共用固定角色绑定，继承当前链上的审批与取消。"""
    parent = get_active_subagent_context()
    if parent is None:
        # 从引擎视图直接调用时，沿用该视图的 MCP 目录。
        context = active_tool_context.get()
        engine = role.engine
        if context and context.engine.get_local_tool(role.name) is role.local_tool:
            engine = context.engine

        target = SubagentContext(
            engine, role.profile, role.gateway_name, role.model, parent_path_policy=policy,
            parent_spill_dir=get_active_spill_dir(), aborted_check=get_cancel_check(),
        )
    else:
        if parent.depth and parent.engine.get_local_tool(role.name) is not role.local_tool:
            raise ToolError(f"子代理未被授权调用角色 [{role.name}]")

        target = replace(
            parent, parent_gateway_name=role.gateway_name, parent_model=role.model,
            parent_reasoning_effort=None, parent_path_policy=policy or parent.parent_path_policy,
        )

    return _run_child(target, prompt, role=role)


def _run_child(ctx: SubagentContext, prompt: str, *, role: "AgentTool | None" = None) -> str:
    """按目标路由和祖先授权收窄子会话，两个入口共用深度、活动名额和回收路径。"""
    target = _child_context(ctx, role)
    agent_tool_name = role.name if role else None

    # 保留创建与关闭异常。只有咨询执行阶段的非业务异常才转换为 ToolError。
    with _temporary_child(target, agent_tool_name) as child:
        try:
            child.set_model(target.parent_model)
            if target.parent_reasoning_effort is not None:
                child.set_reasoning_effort(target.parent_reasoning_effort)

            prefix = "子智能体" if role else "子代理"
            with use_path_policy(_child_policy(target)), use_spill_dir(None), use_subagent_context(target):
                result = collect_child_stream(
                    child, prompt, aborted_check=target.aborted_check,
                    error_fallback=f"{prefix}流式响应报错", warning_prefix=f"{prefix}触发告警",
                )
                _check_child_cancelled(target, agent_tool_name, aborted=result.aborted)
                return _child_output(result, agent_tool_name)
        except ToolError:
            raise
        except Exception as exc:
            if role:
                raise
            raise ToolError(sanitize_diagnostic(f"子代理执行失败: {type(exc).__name__}: {exc}")) from exc


def _child_context(ctx: SubagentContext, role: "AgentTool | None") -> SubagentContext:
    """根角色由宿主单独授权，动态委派和更深层的角色都只能收窄。"""
    if ctx.depth >= ctx.max_depth:
        raise ToolError(f"已达到子代理最大递归深度限制 (depth={ctx.depth}, max_depth={ctx.max_depth})")

    read_only = role is None or role.read_only
    if ctx.force_read_only and not read_only:
        raise ToolError("当前处于只读子代理隔离环境，禁止派发可写子代理 (read_only=False)")

    entry = role.name if role else CONSULT_TOOL_NAME
    if ctx.depth and not ctx.permits(entry):
        raise ToolError(f"子代理未被授权调用工具 [{entry}]")

    # 轮初上限不可扩大，审批期间从父 Profile 撤回的权限也不能转授。
    ceiling = None
    if role is None or ctx.depth:
        ceiling = _profile_tools(ctx.parent_profile)
        if ctx.allowed_tools is not None:
            ceiling &= ctx.allowed_tools

    target = replace(
        ctx, depth=ctx.depth + 1, force_read_only=read_only, allowed_tools=ceiling,
        bindings=ctx.bindings if ceiling is not None else None,
        parent_path_policy=ctx.parent_path_policy.with_spill_dir(None) if ctx.parent_path_policy else None,
    )
    profile = _child_profile(target, role.profile if role else ctx.parent_profile)
    return replace(target, parent_profile=profile, allowed_tools=_profile_tools(profile))


def _child_profile(ctx: SubagentContext, base: Profile) -> Profile:
    """按同一组有效权限生成 Profile、技能入口与动态提示词。"""
    available = {schema.name for schema in ctx.engine.get_tool_schemas(base.tools)}
    tools = [name for name in base.tools if name in available and ctx.permits(name)]
    use_skills = (
        base.use_skills and ctx.permits(SkillManager.TOOL_NAME) and ctx.engine.has_tool(SkillManager.TOOL_NAME)
    )

    # 动态提示词按收窄后的目录重建，保留自定义 Profile 原有的正文。
    policy = ctx.parent_path_policy or ctx.engine.path_policy or get_active_path_policy()
    dynamic = is_dynamic_prompt_profile(base)
    prompt = build_system_prompt(tools, cwd=policy.cwd if policy else None) if dynamic else base.prompt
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
