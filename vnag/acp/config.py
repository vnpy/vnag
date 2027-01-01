"""
ACP `configOptions` 模型目录映射、推理档位联动与会话 Profile 派生。

初读建议先看 `derive_session_profile`（能力与 plan 模式派生）与 `build_config_options`（会话配置选项组装）。
"""

from collections.abc import Sequence
import hashlib
from pathlib import Path
from typing import Any, Final, Literal

from ..agent import TaskAgent
from ..host.bootstrap import list_gateway_models
from ..compaction import resolve_model_info
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..instructions import ProjectInstructions
from ..object import ModelInfo, Profile
from ..policy import (
    VALID_PERMISSION_MODES as VALID_PERMISSION_MODES,
    PermissionMode as PermissionMode,
)
from ..profile import (
    build_system_prompt,
    coding_profile,
    is_dynamic_prompt_profile,
    mark_dynamic_profile,
    resolve_session_prompt,
)
from ..skill import SkillManager
from .protocol import INVALID_PARAMS, AcpRpcError

# ACP configOptions 标准配置项 ID
MODEL_CONFIG_ID: Final[str] = "model"
REASONING_CONFIG_ID: Final[str] = "reasoning_effort"
MODE_CONFIG_ID: Final[str] = "mode"
PERMISSION_CONFIG_ID: Final[str] = "permission"
PROFILE_CONFIG_ID: Final[str] = "profile"
PROJECT_INSTRUCTIONS_CONFIG_ID: Final[str] = "project_instructions"

DEFAULT_REASONING_VALUE: Final[str] = "default"  # 未指定推理强度档位时的哨兵值
DEFAULT_PROFILE_NAME: Final[str] = coding_profile.name

# T3 Code ACP 探测与 UI 兼容上限
MAX_CATALOG_MODELS: Final[int] = 256  # 单次返回的模型选项最大数量
MAX_OPTION_VALUE_CHARS: Final[int] = 128  # 单个选项 value 字符串最大长度

SessionMode = Literal["default", "plan"]

type _ConfigOption = dict[str, Any]
type _ModelChoiceMap = dict[str, tuple[str, str]]  # option value -> (gateway_name, model_id)

# Plan 只读规划模式下允许保留的本地只读、技能与规划工具集合
PLAN_READ_ONLY_TOOLS: Final[frozenset[str]] = frozenset({
    "read",
    "read_image",
    "glob",
    "grep",
    "web_search",
    "web_fetch",
    "list_models",
    SkillManager.TOOL_NAME,
    "write_todos",
})

PLAN_MODE_SUFFIX: Final[str] = (
    "\n\n[Plan 只读规划模式]\n"
    "当前处于只读规划模式，仅允许检索、阅读与分析。禁止修改工作区文件、执行 Shell 命令、调用外部写工具或派发子任务。"
    "请先形成清晰、可验证的实施计划并征求用户确认。"
)
PLAN_MODE_EXIT_NOTICE: Final[str] = (
    "[退出 Plan 只读规划模式]\n"
    "已切回默认执行模式，以下约束覆盖先前的只读规划模式："
    "可按当前权限策略修改工作区文件、执行 Shell 命令与调用外部工具。"
)


def encode_model_value(gateway_name: str, model_id: str) -> str:
    """生成不歧义且长度 ≤ 128 字符的模型选项值（网关不含斜杠且不超长时采用 `gateway/model`）。"""
    if "/" not in gateway_name:
        candidate: str = f"{gateway_name}/{model_id}"
        if len(candidate) <= MAX_OPTION_VALUE_CHARS:
            return candidate

    digest: str = hashlib.sha256(f"{gateway_name}\x00{model_id}".encode()).hexdigest()[:16]
    return f"m:{digest}"


def resolve_default_model(
    engine: AgentEngine,
    gateway_name: str,
    *,
    preferred_model: str = "",
    cache: dict[str, list[ModelInfo]] | None = None,
) -> str:
    """解析新建会话的初始模型 ID：显式指定优先，否则取该网关首个发现模型。"""
    if preferred_model.strip():
        return preferred_model.strip()

    models: list[ModelInfo] = list_gateway_models(engine, gateway_name, cache=cache)
    return models[0].id if models else ""


def derive_session_profile(
    base_profile: Profile,
    *,
    cwd: Path,
    allow_ask_user: bool,
    mcp_tool_names: Sequence[str],
    plan_mode: bool,
) -> Profile:
    """
    基于基础 Profile 派生当前 ACP 会话生效的独立 Profile 副本（绝不修改注册表或内置预设）。

    依次应用：① 无 `elicitation.form` 能力时剔除 `ask_user`；② 非空工具预设追加本会话客户端 MCP 工具；
    ③ `plan` 模式保持工具 Schema 与 `use_skills` 稳定以保护前缀 KV Cache（只读约束由执行层硬守卫与
    模式提示共同保障）；④ 动态预设同步重建工具契约与 cwd 环境块。
    """
    effective_tools: list[str] = list(base_profile.tools)

    if not allow_ask_user:
        effective_tools = [name for name in effective_tools if name != "ask_user"]

    # 仅对原本启用工具的 Profile 挂载会话 MCP，保持空工具自定义配置的零工具安全边界
    if base_profile.tools and mcp_tool_names:
        for tool_name in mcp_tool_names:
            if tool_name not in effective_tools:
                effective_tools.append(tool_name)

    # 动态预设重算完整提示词；静态自定义预设保留用户正文，plan 模式始终追加后缀以便冷恢复与正文引用精确区分
    is_dynamic: bool = is_dynamic_prompt_profile(base_profile)
    prompt_text: str = (
        build_system_prompt(effective_tools, cwd=cwd)
        if is_dynamic
        else resolve_session_prompt(base_profile, cwd)
    )
    if plan_mode:
        prompt_text += PLAN_MODE_SUFFIX

    derived: Profile = base_profile.model_copy(
        update={
            "tools": effective_tools,
            "prompt": prompt_text,
            "use_skills": base_profile.use_skills,
        },
        deep=True,
    )
    if is_dynamic:
        mark_dynamic_profile(derived, suffix=PLAN_MODE_SUFFIX if plan_mode else "")

    return derived


def build_config_options(
    *,
    engine: AgentEngine,
    current_gateway: str,
    current_model: str,
    current_effort: str | None,
    current_mode: SessionMode,
    current_permission: PermissionMode = "auto_edits",
    current_profile_name: str,
    profile_locked: bool,
    model_cache: dict[str, list[ModelInfo]] | None = None,
) -> tuple[list[_ConfigOption], _ModelChoiceMap, list[str]]:
    """
    构造完整标准 ACP `configOptions` 列表及模型选项路由反查表。

    返回 `(config_options, model_choice_map, valid_efforts)`：
    - `model` 按网关分组（`SessionConfigSelectGroup`），展示名包含网关信息且总数 ≤ 256；
    - `reasoning_effort` 按当前模型静态/缓存能力动态生成，不支持推理档位时省略；
    - `mode` 提供 `default` / `plan` 供 T3 Code 计划模式自动联动；
    - `permission` 提供 `auto_edits` / `ask` / `read_only` / `full_auto` 对齐宿主权限档位；
    - `profile` 在首轮对话前可切换，进入对话后锁定当前项以保持系统提示词一致。
    """
    options: list[_ConfigOption] = []

    model_option, choice_map = _build_model_option(
        engine=engine,
        current_gateway=current_gateway,
        current_model=current_model,
        model_cache=model_cache,
    )
    if model_option is not None:
        options.append(model_option)

    reasoning_option, valid_efforts = _build_reasoning_option(
        engine=engine,
        current_gateway=current_gateway,
        current_model=current_model,
        current_effort=current_effort,
    )
    if reasoning_option is not None:
        options.append(reasoning_option)

    options.append(_build_mode_option(current_mode))
    options.append(_build_permission_option(current_permission))
    options.append(
        _build_profile_option(engine, current_profile_name, profile_locked=profile_locked)
    )
    return options, choice_map, valid_efforts


def build_project_instructions_option(agent: TaskAgent) -> _ConfigOption:
    """提供工作区 AGENTS.md 的会话授权状态与显式变更操作。"""
    source = agent.session.project_source
    gateway = agent.gateway_name or agent.engine.default_gateway_name
    route = f"{gateway} / {agent.model or '默认模型'}"
    policy = agent.path_policy
    root = str(policy.cwd) if policy is not None else ""
    description = f"{root} · 启用后将 AGENTS.md 正文发送给 {route}"

    variants: list[dict[str, str]] = [
        {"value": "off", "name": "关闭"},
        {"value": "on", "name": "启用（恢复时核对原指纹）"},
    ]
    current = "off"
    if source is not None:
        description += f" · SHA-256 {source.sha256}"
        variants.append({"value": "replace", "name": "确认采用当前文件版本"})
        current = "pending" if agent.project_instructions is None else "on"
        if current == "pending":
            # 客户端可回传当前选项，待确认不等于已授权。
            variants.append({"value": "pending", "name": "待确认"})

    return {
        "id": PROJECT_INSTRUCTIONS_CONFIG_ID,
        "name": "项目指令（AGENTS.md）",
        "description": description,
        "type": "select",
        "currentValue": current,
        "options": variants,
    }


def apply_project_instructions_option(agent: TaskAgent, value: str) -> None:
    """仅响应宿主配置变更，校验已保存的快照或按授权替换。"""
    if value == "pending" and agent.session.project_source is not None and agent.project_instructions is None:
        return

    if value not in ("off", "on", "replace"):
        raise AcpRpcError(INVALID_PARAMS, "未知的项目指令配置")

    # 重复选择已启用的选项时沿用内存快照，只有 replace 可以切换版本。
    if value == "on" and agent.project_instructions is not None:
        return

    try:
        snapshot = None if value == "off" else ProjectInstructions.load(agent)
        agent.bind_project_instructions(snapshot, replace=value == "replace")
    except (OSError, RuntimeError, ValueError) as exc:
        raise AcpRpcError(INVALID_PARAMS, sanitize_diagnostic(str(exc))) from exc


def resolve_profile(engine: AgentEngine, preferred_name: str = "") -> Profile:
    """解析 ACP 默认 Profile：显式指定名称不存在时报错，未指定时使用默认开发助手。"""
    if name := preferred_name.strip():
        found: Profile | None = engine.get_profile(name)
        if found is not None:
            return found
        available: str = ", ".join(p.name for p in engine.get_all_profiles())
        raise AcpRpcError(INVALID_PARAMS, f"未找到 Profile [{name}]（可用: {available}）")

    default_profile: Profile | None = engine.get_profile(DEFAULT_PROFILE_NAME)
    if default_profile is not None:
        return default_profile

    profiles: list[Profile] = engine.get_all_profiles()
    if not profiles:
        raise RuntimeError("引擎未加载任何可用 Profile")

    return profiles[0]


# --- 私有选项构造辅助 ---


def _build_model_option(
    *,
    engine: AgentEngine,
    current_gateway: str,
    current_model: str,
    model_cache: dict[str, list[ModelInfo]] | None,
) -> tuple[_ConfigOption | None, _ModelChoiceMap]:
    """按网关分组收集可用模型并确保当前模型可见，总量严格截断至 `MAX_CATALOG_MODELS`。"""
    choice_map: _ModelChoiceMap = {}
    groups: list[dict[str, Any]] = []
    total_models: int = 0

    for gateway_name in engine.list_gateways():
        if total_models >= MAX_CATALOG_MODELS:
            break

        models: list[ModelInfo] = list_gateway_models(engine, gateway_name, cache=model_cache)
        entries: list[dict[str, Any]] = []
        for item in models:
            if total_models >= MAX_CATALOG_MODELS:
                break

            value: str = encode_model_value(gateway_name, item.id)
            if value in choice_map:
                continue

            choice_map[value] = (gateway_name, item.id)
            label: str = item.name or item.id
            entries.append({"value": value, "name": f"{gateway_name} / {label}"})
            total_models += 1

        if entries:
            groups.append({"group": gateway_name, "name": gateway_name, "options": entries})

    current_model_value: str = encode_model_value(current_gateway, current_model)
    if current_model and current_model_value not in choice_map:
        # 补入当前模型前先淘汰尾部一条，确保总条目数严格不超过 MAX_CATALOG_MODELS（256）
        if total_models >= MAX_CATALOG_MODELS and groups:
            for group in reversed(groups):
                if group["options"]:
                    evicted: dict[str, Any] = group["options"].pop()
                    choice_map.pop(evicted["value"], None)
                    total_models -= 1
                    break
            groups = [group for group in groups if group["options"]]

        choice_map[current_model_value] = (current_gateway, current_model)
        current_entry: dict[str, Any] = {
            "value": current_model_value,
            "name": f"{current_gateway} / {current_model}",
        }
        target_group: dict[str, Any] | None = next(
            (group for group in groups if group["group"] == current_gateway),
            None,
        )
        if target_group is None:
            groups.insert(0, {"group": current_gateway, "name": current_gateway, "options": [current_entry]})
        else:
            target_group["options"].insert(0, current_entry)

    if not groups:
        return None, choice_map

    return (
        {
            "id": MODEL_CONFIG_ID,
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": current_model_value,
            "options": groups,
        },
        choice_map,
    )


def _build_reasoning_option(
    *,
    engine: AgentEngine,
    current_gateway: str,
    current_model: str,
    current_effort: str | None,
) -> tuple[_ConfigOption | None, list[str]]:
    """按当前模型能力（零网络静态优先）动态构造 `reasoning_effort` 选项。"""
    model_info: ModelInfo | None = (
        resolve_model_info(engine, current_gateway, current_model, allow_list_models=False)
        if current_model
        else None
    )
    valid_efforts: list[str] = list(model_info.reasoning_efforts) if model_info else []
    if not valid_efforts:
        return None, []

    effort_options: list[dict[str, Any]] = [
        {"value": DEFAULT_REASONING_VALUE, "name": "Default"},
        *({"value": effort, "name": _format_effort_label(effort)} for effort in valid_efforts),
    ]
    effective_effort_value: str = (
        current_effort if current_effort in valid_efforts else DEFAULT_REASONING_VALUE
    )
    return (
        {
            "id": REASONING_CONFIG_ID,
            "name": "Reasoning Effort",
            "category": "thought_level",
            "type": "select",
            "currentValue": effective_effort_value,
            "options": effort_options,
        },
        valid_efforts,
    )


def _build_mode_option(current_mode: SessionMode) -> _ConfigOption:
    """构造 `mode` 选项（仅提供 `default` / `plan`，不放宽当前权限模式）。"""
    return {
        "id": MODE_CONFIG_ID,
        "name": "Mode",
        "category": "mode",
        "type": "select",
        "currentValue": current_mode,
        "options": [
            {
                "value": "default",
                "name": "Default",
                "description": "标准执行模式，工具审批按当前 permission 权限模式生效",
            },
            {
                "value": "plan",
                "name": "Plan",
                "description": "只读规划模式，执行层强制禁止写文件、Shell 与外部写操作",
            },
        ],
    }


def _build_permission_option(current_permission: PermissionMode) -> _ConfigOption:
    """构造 `permission` 选项（不设 category 避免与 mode 抢快捷键，对齐 T3 Code 四档权限）。"""
    return {
        "id": PERMISSION_CONFIG_ID,
        "name": "Permission",
        "type": "select",
        "currentValue": current_permission,
        "options": [
            {
                "value": "auto_edits",
                "name": "Auto-Accept Edits",
                "description": "文件编辑自动放行（默认含系统临时目录），Shell 与外部工具需审批",
            },
            {
                "value": "ask",
                "name": "Approval Required",
                "description": "写文件、Shell 与外部工具均需人工审批",
            },
            {
                "value": "read_only",
                "name": "Read-Only",
                "description": "仅放行只读、技能与待办工具，拒绝写文件与命令执行",
            },
            {
                "value": "full_auto",
                "name": "Full Access",
                "description": "自动放行当前会话允许的全部工具（本地文件受 PathPolicy 约束，Shell 按宿主权限执行）",
            },
        ],
    }


def _build_profile_option(
    engine: AgentEngine,
    current_profile_name: str,
    *,
    profile_locked: bool,
) -> _ConfigOption:
    """构造 `profile` 选项（不设 category 避免与 mode 抢快捷键，首轮后仅保留当前项）。"""
    profile_choices: list[dict[str, Any]] = [
        {"value": profile.name, "name": profile.name}
        for profile in engine.get_all_profiles()
        if not profile_locked or profile.name == current_profile_name
    ]
    if not any(item["value"] == current_profile_name for item in profile_choices):
        profile_choices.insert(0, {"value": current_profile_name, "name": current_profile_name})

    return {
        "id": PROFILE_CONFIG_ID,
        "name": "Profile",
        "type": "select",
        "currentValue": current_profile_name,
        "options": profile_choices,
    }


def _format_effort_label(effort: str) -> str:
    """将推理强度档位格式化为易读展示名。"""
    labels: dict[str, str] = {
        "off": "Off",
        "on": "On",
        "minimal": "Minimal",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "xhigh": "XHigh",
        "max": "Max",
    }
    return labels.get(effort, effort.capitalize())
