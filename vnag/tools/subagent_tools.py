"""纯同步并发异构多模型子代理工具集：subagent 与 list_subagent_models。"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

from ..constant import DeltaEvent, FinishReason
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways.catalog import list_static_models
from ..local import tool
from ..object import ModelInfo, Profile, ToolCall, ToolError
from ..path_policy import PathPolicy, get_active_path_policy, use_path_policy
from ..profile import build_system_prompt, is_dynamic_prompt_profile, mark_dynamic_profile
from ..skill import SkillManager
from ..spill import use_spill_dir

if TYPE_CHECKING:
    from ..agent import TaskAgent, ToolApproveCallback
    from ..engine import AgentEngine

# 子代理工具注册名
SUBAGENT_TOOL_NAME: Final[str] = "subagent"
LIST_SUBAGENT_MODELS_TOOL_NAME: Final[str] = "list_subagent_models"

# 递归派发默认最大深度
DEFAULT_MAX_SUBAGENT_DEPTH: Final[int] = 3  # 单位：嵌套层数

# 触发即判定子代理异常未完成的致命告警码
FATAL_WARNING_CODES: Final[frozenset[str]] = frozenset({
    "max_iterations",
    "protocol_error_limit",
    "repeat_call_limit",
    "empty_tool_calls",
    "unexpected_finish_reason",
})

# 只读隔离模式自动附加到子代理系统提示词末尾的硬约束
_READ_ONLY_CONSTRAINT: Final[str] = (
    "\n\n[只读子代理约束] 你当前处于只读隔离模式，仅可读取与分析信息，"
    "严禁修改任何文件、执行写命令或触发外部状态变更。"
)


@dataclass(frozen=True, slots=True)
class SubagentContext:
    """运行期通过 ContextVar 透传给子代理工具的父代理不可变快照。"""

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

    # 父会话中止信号探测回调
    aborted_check: Callable[[], bool] | None = None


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
    token: Token[SubagentContext | None] = _active_subagent_context.set(ctx)
    try:
        yield
    finally:
        _active_subagent_context.reset(token)


def validate_subagent_tool_call(
    engine: "AgentEngine",
    tool_call: ToolCall,
) -> str | None:
    """
    在子代理执行期校验工具调用是否在已授权白名单与只读边界内。

    仅对嵌套子代理生效（根代理 `allowed_tools is None` 且 `depth == 0` 直接放行返回 None）；
    拒绝未暴露给子代理的隐藏写工具、MCP、`agent_*` 旁路及只读环境下的非安全工具。
    """
    ctx: SubagentContext | None = _active_subagent_context.get()
    if ctx is None or ctx.allowed_tools is None:
        return None
    if tool_call.parse_error:
        return None

    name: str = tool_call.name
    # 阻断旧版 AgentTool（agent_*），防止子代理绕过深度与只读隔离
    if name.startswith("agent_"):
        if SUBAGENT_TOOL_NAME in ctx.allowed_tools:
            return f"子代理隔离环境禁止调用 AgentTool [{name}]，请使用 {SUBAGENT_TOOL_NAME}"
        return f"子代理隔离环境禁止调用 AgentTool [{name}]"

    # 工具白名单拦截：防止模型凭记忆硬调未授权的隐藏写工具或 MCP 工具
    if name not in ctx.allowed_tools:
        return f"子代理未被授权调用工具 [{name}]"

    # 只读隔离兜底：仅放行并发安全工具（Skill 读取按只读豁免），并禁止以 read_only=False 提权
    if ctx.force_read_only and name != SkillManager.TOOL_NAME:
        if not engine.is_tool_concurrency_safe(name):
            return f"只读子代理禁止执行非只读工具 [{name}]"
        if name == SUBAGENT_TOOL_NAME and tool_call.arguments.get("read_only", True) is not True:
            return "只读子代理禁止派发可写子代理 (read_only=False)"
    return None


def _require_context() -> SubagentContext:
    """获取当前活跃子代理上下文，脱离 TaskAgent 执行时显式报错。"""
    ctx: SubagentContext | None = _active_subagent_context.get()
    if ctx is None:
        raise ToolError("当前不在智能体执行上下文中，无法调用子代理工具")
    return ctx


def _require_registered_gateway(engine: "AgentEngine", gateway_name: str) -> BaseGateway:
    """校验网关已在引擎注册并返回实例，缺失时返回带发现提示的 ToolError。"""
    try:
        return engine.get_gateway(gateway_name)
    except ValueError as exc:
        available: str = ", ".join(engine.list_gateways())
        raise ToolError(
            f"{exc}。已注册网关: {available}。可先调用 {LIST_SUBAGENT_MODELS_TOOL_NAME} 查看可用配置。"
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


def _list_gateway_models(
    engine: "AgentEngine",
    gateway_name: str,
    gateway: BaseGateway,
) -> list[ModelInfo]:
    """优先读引擎按网关缓存的模型列表，空列表时回退静态能力目录。"""
    models: list[ModelInfo] = engine.list_models(gateway_name)
    if models:
        return models
    provider: str = getattr(gateway, "gateway_name", "") or gateway.default_name
    return list_static_models(provider) if provider else []


def _lookup_model_info(
    engine: "AgentEngine",
    gateway_name: str,
    gateway: BaseGateway,
    model_id: str,
) -> ModelInfo | None:
    """优先零网络查询静态元数据，缺失时回退该网关已缓存或在线模型列表。"""
    direct: ModelInfo | None = gateway.get_model_info(model_id)
    if direct is not None:
        return direct
    for item in engine.list_models(gateway_name):
        if item.id == model_id:
            return item
    return None


@tool(name="list_subagent_models", concurrency_safe=True)
def list_subagent_models(
    *,
    gateway: Annotated[
        str | None,
        "可选网关名称；留空时零网络列出已注册网关，传入网关名时查询该网关可用模型与能力元数据。",
    ] = None,
    model: Annotated[
        str | None,
        "可选具体模型 ID（需与 gateway 同时提供），返回该模型的上下文窗口与推理强度档位。",
    ] = None,
) -> str:
    """按需发现当前引擎已配置的网关与可用模型，避免向系统提示词静态倾倒全量模型表。"""
    ctx: SubagentContext = _require_context()
    engine: AgentEngine = ctx.engine

    gateway_name: str = (gateway or "").strip()
    model_id: str = (model or "").strip()

    if model_id and not gateway_name:
        raise ToolError("查询具体 model 详情时必须同时提供 gateway 参数")

    # 第 0 级：零网络列出已注册网关与当前父会话默认路由
    if not gateway_name:
        default_gateway: str = engine.default_gateway_name
        parent_gateway: str = ctx.parent_gateway_name or default_gateway
        lines: list[str] = [
            "已注册网关列表（零网络查询）：",
            *[
                f"- {name}{' (default)' if name == default_gateway else ''}"
                for name in engine.list_gateways()
            ],
            f"\n当前父会话路由: gateway={parent_gateway}, model={ctx.parent_model or '(未设置)'}",
            f"提示: 传入 gateway 参数调用 {LIST_SUBAGENT_MODELS_TOOL_NAME} 可查看该网关的可用模型与推理档位。",
        ]
        return "\n".join(lines)

    gateway_instance: BaseGateway = _require_registered_gateway(engine, gateway_name)

    # 第 2 级：按网关 + 模型 ID 查询单个模型详情
    if model_id:
        info: ModelInfo | None = _lookup_model_info(engine, gateway_name, gateway_instance, model_id)
        if info is None:
            return (
                f"网关 [{gateway_name}] 的静态目录与模型列表中未找到 [{model_id}]；"
                "若上游服务支持该自定义模型 ID，仍可显式传入 subagent 尝试调用。"
            )
        return f"模型能力详情:\n{_format_model_line(gateway_name, info)}"

    # 第 1 级：按需列出指定网关的模型清单
    models: list[ModelInfo] = _list_gateway_models(engine, gateway_name, gateway_instance)
    if not models:
        return f"网关 [{gateway_name}] 当前未返回可用模型列表。"

    lines = [f"网关 [{gateway_name}] 可用模型 ({len(models)}):"]
    lines.extend(_format_model_line(gateway_name, item) for item in models)
    return "\n".join(lines)


def _resolve_child_profile(
    ctx: SubagentContext,
    profile_name: str | None,
    *,
    read_only: bool,
    at_max_depth: bool,
    clear_inherited_effort: bool = False,
    child_cwd: Path | None = None,
) -> Profile:
    """解析子代理 Profile 副本，剔除旧版 agent_* 旁路并按只读与深度边界过滤工具。"""
    cleaned_name: str = (profile_name or "").strip()
    if cleaned_name:
        found: Profile | None = ctx.engine.get_profile(cleaned_name)
        if found is None:
            available: str = ", ".join(p.name for p in ctx.engine.get_all_profiles())
            raise ToolError(f"Profile [{cleaned_name}] 未注册。可用 Profile: {available}")
        base_profile: Profile = found
    else:
        base_profile = ctx.parent_profile

    # 子代理统一禁止通过旧版 AgentTool（agent_*）旁路绕过深度与审批约束
    filtered_tools: list[str] = [
        name for name in base_profile.tools if not name.startswith("agent_")
    ]
    if read_only:
        filtered_tools = [
            name for name in filtered_tools if ctx.engine.is_tool_concurrency_safe(name)
        ]
    # 触达最大递归深度时隐藏 subagent 工具，避免子代理继续无意义嵌套调用
    if at_max_depth:
        filtered_tools = [name for name in filtered_tools if name != SUBAGENT_TOOL_NAME]

    # 按过滤后工具集合重建或保留系统提示词，并在只读模式下幂等追加硬约束
    is_dynamic: bool = is_dynamic_prompt_profile(base_profile)
    base_prompt: str = (
        build_system_prompt(filtered_tools, cwd=child_cwd)
        if is_dynamic
        else base_profile.prompt
    )
    suffix: str = (
        _READ_ONLY_CONSTRAINT
        if read_only and _READ_ONLY_CONSTRAINT.strip() not in base_prompt
        else ""
    )
    child_prompt: str = f"{base_prompt}{suffix}"

    # 跨路由且沿用父 Profile 时清空继承的 reasoning_effort，避免跨模型档位错配
    updates: dict[str, Any] = {"tools": filtered_tools, "prompt": child_prompt}
    if clear_inherited_effort and not cleaned_name:
        updates["reasoning_effort"] = None
    child_profile: Profile = base_profile.model_copy(update=updates, deep=True)
    if is_dynamic:
        mark_dynamic_profile(child_profile, suffix=suffix)
    return child_profile


def _resolve_child_route(
    ctx: SubagentContext,
    gateway: str | None,
    model: str | None,
    reasoning_effort: str | None,
) -> tuple[str, str, str | None, bool]:
    """解析并校验子代理路由，返回 `(target_gateway, target_model, target_effort, switched_route)`。"""
    engine: AgentEngine = ctx.engine
    requested_gateway: str = (gateway or "").strip()
    requested_model: str = (model or "").strip()
    requested_effort: str | None = (reasoning_effort or "").strip() or None

    # 解析目标网关与模型：跨网关切换时必须显式提供 model，防止错用父网关模型 ID
    target_gateway: str = requested_gateway or ctx.parent_gateway_name
    effective_target_gateway: str = target_gateway or engine.default_gateway_name
    effective_parent_gateway: str = ctx.parent_gateway_name or engine.default_gateway_name

    gateway_instance: BaseGateway = _require_registered_gateway(engine, effective_target_gateway)
    switched_gateway: bool = effective_target_gateway != effective_parent_gateway

    if switched_gateway and not requested_model:
        raise ToolError(
            f"切换到网关 [{effective_target_gateway}] 时必须显式指定 model；"
            f"可先调用 {LIST_SUBAGENT_MODELS_TOOL_NAME}(gateway=\"{effective_target_gateway}\") 查询可用模型。"
        )

    target_model: str = requested_model or ctx.parent_model
    if not target_model:
        raise ToolError("缺少目标模型 model，请显式指定 model 或先为父会话设置模型")

    # 推理档位继承规则：显式传值先验支持列表；未切换路由继承父档位；跨路由清空以采用目标模型默认
    switched_route: bool = switched_gateway or target_model != ctx.parent_model
    if requested_effort is not None:
        info: ModelInfo | None = gateway_instance.get_model_info(target_model)
        if info is not None and info.reasoning_efforts and requested_effort not in info.reasoning_efforts:
            supported: str = ", ".join(info.reasoning_efforts)
            raise ToolError(
                f"模型 [{effective_target_gateway}/{target_model}] 不支持 reasoning_effort={requested_effort!r}，"
                f"支持档位: {supported}"
            )
        target_effort: str | None = requested_effort
    elif not switched_route:
        target_effort = ctx.parent_reasoning_effort
    else:
        target_effort = None

    return target_gateway, target_model, target_effort, switched_route


def _strip_parent_spill_dir(
    policy: PathPolicy | None,
    parent_spill_dir: Path | None,
) -> PathPolicy | None:
    """若策略挂载的 spill_dir 等于父会话私有目录，剥离该绑定以免父子共享。"""
    if (
        policy is not None
        and parent_spill_dir is not None
        and policy.spill_dir is not None
        and policy.spill_dir == parent_spill_dir.expanduser().resolve()
    ):
        return policy.with_spill_dir(None)
    return policy


def _isolate_child_policy(
    ctx: SubagentContext,
    child_policy: PathPolicy | None = None,
) -> AbstractContextManager[None]:
    """隔离父会话私有 spill_dir 绑定，保留会话级、引擎级或外层宿主 PathPolicy。"""
    if child_policy is not None:
        return use_path_policy(child_policy)
    if ctx.engine.path_policy is not None:
        return use_path_policy(ctx.engine.path_policy)

    active_policy: PathPolicy | None = get_active_path_policy()
    stripped: PathPolicy | None = _strip_parent_spill_dir(active_policy, ctx.parent_spill_dir)
    if stripped is not active_policy:
        return use_path_policy(stripped)
    return nullcontext()


@dataclass(slots=True)
class ChildStreamResult:
    """子智能体单轮流式消费后的聚合结果。"""

    content: str
    warnings: list[str]
    fatal_errors: list[str]
    finish_reason: FinishReason | None
    aborted: bool


def collect_child_stream(
    child: "TaskAgent",
    prompt: str,
    *,
    aborted_check: Callable[[], bool] | None = None,
    error_fallback: str = "子代理流式响应报错",
    warning_prefix: str = "子代理触发告警",
) -> ChildStreamResult:
    """消费子智能体流式输出，传播父中止信号并分类收集正文、告警与致命错误。"""
    content_parts: list[str] = []
    warnings: list[str] = []
    fatal_errors: list[str] = []
    last_finish_reason: FinishReason | None = None
    aborted_by_parent: bool = False

    for delta in child.stream(prompt):
        if aborted_check is not None and aborted_check():
            aborted_by_parent = True
            child.abort_stream()
            break

        if delta.content:
            content_parts.append(delta.content)
        if delta.finish_reason is not None:
            last_finish_reason = delta.finish_reason

        if delta.event == DeltaEvent.ERROR:
            fatal_errors.append(str(delta.payload.get("message") or error_fallback))
        elif delta.event == DeltaEvent.WARNING:
            warning_code: Any = delta.payload.get("code")
            warning_message: Any = delta.payload.get("message")
            message_text: str = (
                warning_message
                if isinstance(warning_message, str)
                else (str(warning_message) if warning_message else "")
            )
            if isinstance(warning_code, str) and warning_code in FATAL_WARNING_CODES:
                fatal_errors.append(message_text or f"{warning_prefix} {warning_code}")
            elif message_text:
                warnings.append(message_text)

    return ChildStreamResult(
        content="".join(content_parts),
        warnings=warnings,
        fatal_errors=fatal_errors,
        finish_reason=last_finish_reason,
        aborted=aborted_by_parent,
    )


def _collect_subagent_output(
    child: "TaskAgent",
    task: str,
    aborted_check: Callable[[], bool] | None,
) -> str:
    """消费子代理流式输出，传播父中止信号、转换错误终态并保留非致命告警。"""
    collected: ChildStreamResult = collect_child_stream(
        child, task, aborted_check=aborted_check
    )

    # 校验中止状态与错误终态，异常未完成时附带脱敏摘要报错
    if collected.aborted or (aborted_check is not None and aborted_check()):
        raise ToolError("子代理任务已随父会话中止")

    result_text: str = collected.content.strip()
    if collected.fatal_errors or collected.finish_reason in (FinishReason.ERROR, FinishReason.UNKNOWN):
        reason: str = (
            "; ".join(collected.fatal_errors)
            if collected.fatal_errors
            else f"模型以 {collected.finish_reason} 状态结束"
        )
        detail: str = f"子代理异常未完成: {reason}"
        if result_text:
            detail += f"\n部分输出: {sanitize_diagnostic(result_text, max_len=256)}"
        raise ToolError(detail)

    # 组装最终正文与非致命告警
    if result_text:
        return (
            f"{result_text}\n\n[子代理告警: {'; '.join(collected.warnings)}]"
            if collected.warnings
            else result_text
        )
    if collected.warnings:
        return f"子代理未返回正文，告警: {'; '.join(collected.warnings)}"
    return "子代理已完成，但未返回正文内容。"


@tool(name="subagent", concurrency_safe=True)
def run_subagent(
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
    profile: Annotated[
        str | None,
        "可选已注册 Profile 名称（留空继承父代理 Profile）。",
    ] = None,
    read_only: Annotated[
        bool,
        "是否以只读隔离模式运行（默认 True；开启时仅允许调用只读工具，支持单轮并发扇出多个异构模型）。",
    ] = True,
    max_depth: Annotated[
        int | None,
        "可选最大递归嵌套深度（仅允许收紧、不可超过父级上限，默认 3）。",
    ] = None,
) -> str:
    """启动临时子代理完成独立子任务，自动回收会话与日志句柄并支持异构多模型并行只读扇出。"""
    # 阶段 1：校验调用上下文、只读隔离边界与递归深度上限
    ctx: SubagentContext = _require_context()
    cleaned_task: str = task.strip()
    if not cleaned_task:
        raise ToolError("subagent 的 task 参数不能为空")
    if ctx.force_read_only and not read_only:
        raise ToolError("当前处于只读子代理隔离环境，禁止派发可写子代理 (read_only=False)")

    effective_max_depth: int = ctx.max_depth
    if max_depth is not None:
        if max_depth < 1:
            raise ToolError(f"max_depth 必须为 >= 1 的整数，实际为 {max_depth}")
        effective_max_depth = min(effective_max_depth, max_depth)

    next_depth: int = ctx.depth + 1
    if next_depth > effective_max_depth:
        raise ToolError(
            f"已达到子代理最大递归深度限制 (depth={ctx.depth}, max_depth={effective_max_depth})"
        )

    # 阶段 2：解析目标路由、剥离父溢写目录并构造子代理 Profile 与工具白名单
    target_gateway, target_model, target_effort, switched_route = _resolve_child_route(
        ctx, gateway, model, reasoning_effort
    )

    child_path_policy: PathPolicy | None = (
        ctx.parent_path_policy.with_spill_dir(None)
        if ctx.parent_path_policy is not None
        else None
    )
    effective_policy: PathPolicy | None = (
        child_path_policy or ctx.engine.path_policy or get_active_path_policy()
    )

    child_profile: Profile = _resolve_child_profile(
        ctx,
        profile,
        read_only=read_only,
        at_max_depth=next_depth >= effective_max_depth,
        clear_inherited_effort=switched_route and target_effort is None,
        child_cwd=effective_policy.cwd if effective_policy is not None else None,
    )

    allowed_tool_names: set[str] = set(child_profile.tools)
    if child_profile.use_skills:
        allowed_tool_names.add(SkillManager.TOOL_NAME)

    # 阶段 3：复核父会话中止状态并创建非持久化临时子代理实例
    if ctx.aborted_check is not None and ctx.aborted_check():
        raise ToolError("子代理任务已随父会话中止")

    child: TaskAgent = ctx.engine.create_agent(
        child_profile,
        save=False,
        gateway_name=target_gateway or None,
        approve=ctx.parent_approve,
        path_policy=child_path_policy,
        register=False,
    )

    # 阶段 4：构造子上下文、绑定隔离运行环境执行任务，并在退出时强制回收子代理句柄
    try:
        child_ctx: SubagentContext = replace(
            ctx,
            parent_profile=child_profile,
            parent_gateway_name=target_gateway,
            parent_model=target_model,
            parent_reasoning_effort=target_effort,
            parent_spill_dir=child._get_spill_dir(),
            parent_path_policy=child_path_policy,
            depth=next_depth,
            max_depth=effective_max_depth,
            force_read_only=read_only,
            allowed_tools=frozenset(allowed_tool_names),
        )

        child.set_model(target_model)
        if target_effort is not None:
            child.set_reasoning_effort(target_effort)

        # 清除从父会话继承的私有 spill_dir 绑定，防止父子/兄弟代理共享溢写白名单
        with (
            _isolate_child_policy(ctx, child_path_policy),
            use_spill_dir(None),
            use_subagent_context(child_ctx),
        ):
            return _collect_subagent_output(child, cleaned_task, ctx.aborted_check)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(
            sanitize_diagnostic(f"子代理执行失败: {type(exc).__name__}: {exc}")
        ) from exc
    finally:
        child.close()
