"""CLI / TUI / ACP 共享的无头引擎引导、配置持久化与只读权限判定（零 TUI/GUI 重依赖）。"""

from collections.abc import Callable, Mapping
from contextlib import suppress
import os
from pathlib import Path
from typing import Any, Final, Literal

from ..agent import TaskAgent
from ..engine import AgentEngine
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways import get_gateway_class, get_gateway_names
from ..gateways.catalog import list_static_models
from ..mcp import McpServerConfig
from ..object import ModelInfo, Profile, SessionMeta, ToolCall
from ..path_policy import PathPolicy
from ..profile import agentic_profile
from ..skill import SkillManager
from ..tools.subagent_tools import SUBAGENT_TOOL_NAME
from ..utility import get_default_home_dir, load_json, save_json

PermissionMode = Literal["ask", "auto_edits", "read_only", "full_auto"]
VALID_PERMISSION_MODES: Final[tuple[PermissionMode, ...]] = (
    "auto_edits",
    "ask",
    "read_only",
    "full_auto",
)

CLI_SETTING_FILENAME: Final[str] = "cli_setting.json"
DEFAULT_CLI_PROFILE_NAME: Final[str] = agentic_profile.name
WORKSPACE_EDIT_TOOLS: Final[frozenset[str]] = frozenset({"write", "edit", "apply_patch"})
_PROXY_ENV_KEYS: Final[tuple[str, ...]] = (
    "ALL_PROXY",
    "all_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
)


def _normalize_socks_proxy_env() -> None:
    """将 Ubuntu/GNOME 代理导出的 `socks://` 规范化为 `httpx` 支持的 `socks5://`。"""
    for key in _PROXY_ENV_KEYS:
        val: str | None = os.environ.get(key)
        if val and val.lower().startswith("socks://"):
            os.environ[key] = "socks5://" + val[len("socks://") :]


def resolve_home_dir_arg(raw_home_dir: str = "") -> Path:
    """解析运行数据目录：默认固定为 `~/.vnag`，避免被工作区局部 `.vnag/` 劫持。"""
    cleaned: str = raw_home_dir.strip()
    if cleaned:
        return Path(cleaned).expanduser().resolve()
    return get_default_home_dir().resolve()


def load_cli_setting(home_dir: Path | None = None) -> dict[str, str]:
    """从指定运行目录加载 `cli_setting.json` 字符串键值映射。"""
    resolved: Path = home_dir if home_dir is not None else get_default_home_dir().resolve()
    raw: Any = load_json(CLI_SETTING_FILENAME, home_dir=resolved)
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def save_cli_setting(setting: Mapping[str, str], home_dir: Path | None = None) -> None:
    """将 CLI/TUI 偏好配置持久化至指定运行目录的 `cli_setting.json`。"""
    resolved: Path = home_dir if home_dir is not None else get_default_home_dir().resolve()
    save_json(CLI_SETTING_FILENAME, dict(setting), home_dir=resolved)


def get_cli_value(key: str, default: str = "", *, home_dir: Path | None = None) -> str:
    """读取单个 `cli_setting.json` 配置项，缺失时返回默认值。"""
    return load_cli_setting(home_dir).get(key, default)


def set_cli_value(key: str, value: str, *, home_dir: Path | None = None) -> None:
    """写入单个 `cli_setting.json` 配置项并持久化。"""
    setting: dict[str, str] = load_cli_setting(home_dir)
    setting[key] = value
    save_cli_setting(setting, home_dir)


def canonical_gateway_name(raw: str) -> str:
    """按大小写无关匹配规范化网关名称，未匹配时原样返回。"""
    stripped: str = raw.strip()
    lowered: str = stripped.lower()
    for name in get_gateway_names():
        if name.lower() == lowered:
            return name
    return stripped


def resolve_primary_gateway_name(home_dir: Path, explicit_gateway: str = "") -> str:
    """按 显式参数 > cli_setting > ui_setting > 首个已配置网关 > OpenAI 解析主网关名。"""
    if explicit_gateway.strip():
        return canonical_gateway_name(explicit_gateway)

    with suppress(Exception):
        cli_setting = load_json(CLI_SETTING_FILENAME, home_dir=home_dir)
        gateway_name: Any = cli_setting.get("gateway_name")
        if isinstance(gateway_name, str) and gateway_name.strip():
            return canonical_gateway_name(gateway_name)

    with suppress(Exception):
        ui_setting = load_json("ui_setting.json", home_dir=home_dir)
        gateway_type: Any = ui_setting.get("gateway_type")
        if isinstance(gateway_type, str) and gateway_type.strip():
            return canonical_gateway_name(gateway_type)

    for candidate in get_gateway_names():
        with suppress(Exception):
            config = load_json(f"connect_{candidate.lower()}.json", home_dir=home_dir)
            if isinstance(config, dict) and config:
                return candidate

    return "OpenAI"


def load_saved_cli_model(
    home_dir: Path,
    *,
    explicit_gateway: str = "",
    primary_gateway: str = "",
) -> str:
    """从 `cli_setting.json` 读取保存的默认模型（仅当实际主网关与保存网关一致时采用）。"""
    with suppress(Exception):
        cli_setting = load_json(CLI_SETTING_FILENAME, home_dir=home_dir)
        saved_gateway: Any = cli_setting.get("gateway_name")
        saved_model: Any = cli_setting.get("model_name")
        has_saved_gw: bool = isinstance(saved_gateway, str) and bool(saved_gateway.strip())
        if has_saved_gw:
            gateway_matches: bool = (
                not primary_gateway or canonical_gateway_name(saved_gateway) == primary_gateway
            )
        else:
            gateway_matches = not explicit_gateway.strip()
        if gateway_matches and isinstance(saved_model, str) and saved_model.strip():
            return saved_model.strip()

    return ""


def discover_gateway_models(engine: AgentEngine, gateway_name: str) -> list[ModelInfo]:
    """查询单个网关的可用模型列表，在线发现为空时回退内置静态模型目录。"""
    models: list[ModelInfo] = engine.list_models(gateway_name)
    if models:
        return models

    gateway: BaseGateway = engine.get_gateway(gateway_name)
    provider: str = str(getattr(gateway, "gateway_name", "") or gateway.default_name or gateway_name)
    return list_static_models(provider=provider)


def resolve_initial_model(
    engine: AgentEngine,
    *,
    home_dir: Path,
    explicit_gateway: str = "",
    explicit_model: str = "",
    primary_gateway: str = "",
) -> str:
    """按 显式参数 > 同网关已保存模型 > 网关模型目录首项 解析初始模型 ID。"""
    if explicit_model.strip():
        return explicit_model.strip()

    effective_gateway: str = primary_gateway or engine.default_gateway_name
    saved: str = load_saved_cli_model(
        home_dir,
        explicit_gateway=explicit_gateway,
        primary_gateway=effective_gateway,
    )
    if saved:
        return saved

    models: list[ModelInfo] = discover_gateway_models(engine, effective_gateway)
    return models[0].id if models else ""


def resolve_initial_profile(
    engine: AgentEngine,
    *,
    home_dir: Path,
    explicit_profile: str = "",
    default_name: str = DEFAULT_CLI_PROFILE_NAME,
) -> Profile:
    """按 显式参数 > cli_setting > 默认预设 > 首个可用 Profile 解析初始配置。"""
    candidates: list[str] = []
    if explicit_profile.strip():
        candidates.append(explicit_profile.strip())
    else:
        saved_profile: str = get_cli_value("profile_name", home_dir=home_dir).strip()
        if saved_profile:
            candidates.append(saved_profile)
        candidates.append(default_name)

    for name in candidates:
        profile: Profile | None = engine.get_profile(name)
        if profile is not None:
            return profile

    if explicit_profile.strip():
        available: str = ", ".join(p.name for p in engine.get_all_profiles())
        raise ValueError(f"未找到 Profile [{explicit_profile.strip()}]（可用: {available}）")

    return engine.get_all_profiles()[0]


def same_directory(left: str, right: str) -> bool:
    """规范化符号链接与路径大小写后比较两个目录是否指向同一物理路径。"""
    with suppress(OSError, ValueError):
        return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))
    return left == right


def resolve_resumed_agent(
    engine: AgentEngine,
    *,
    session_id: str = "",
    continue_last: bool = False,
    path_policy: PathPolicy | None = None,
    cwd: Path | None = None,
) -> TaskAgent | None:
    """
    按 `--resume`/`--session-id` 或 `--continue` 恢复已有持久化会话。

    显式指定 `session_id` 但会话不存在时抛出 `ValueError`；`continue_last=True` 基于
    `list_persisted_sessions(sync=True)` 按最近更新时间倒序，优先匹配同 `cwd` 会话并保留全局回退候选。
    """
    cleaned_id: str = session_id.strip()
    if cleaned_id:
        resumed: TaskAgent | None = engine.get_agent(cleaned_id, path_policy=path_policy)
        if resumed is None:
            raise ValueError(f"未找到会话: {cleaned_id}")
        return resumed

    if not continue_last:
        return None

    persisted: list[tuple[SessionMeta, int]] = engine.list_persisted_sessions(sync=True)
    if not persisted:
        return None

    metas: list[SessionMeta] = [meta for meta, _ in persisted]
    ordered: list[SessionMeta] = metas
    if cwd is not None:
        target_cwd: str = str(cwd)
        same_cwd: list[SessionMeta] = [m for m in metas if m.cwd and same_directory(m.cwd, target_cwd)]
        if same_cwd:
            same_ids: set[str] = {m.id for m in same_cwd}
            ordered = [*same_cwd, *(m for m in metas if m.id not in same_ids)]

    for meta in ordered:
        loaded: TaskAgent | None = engine.get_agent(meta.id, path_policy=path_policy)
        if loaded is not None:
            return loaded
    return None


def apply_agent_overrides(
    engine: AgentEngine,
    agent: TaskAgent,
    *,
    home_dir: Path,
    explicit_gateway: str = "",
    explicit_model: str = "",
    explicit_reasoning: str = "",
    primary_gateway: str = "",
) -> None:
    """
    将显式 CLI/TUI 覆盖参数应用到会话：换网关时同步解析目标网关模型并清理不兼容推理档位，
    显式传入无效推理档位时直接抛 `ValueError`（Fail-Loud）。
    """
    current_gw: str = agent.gateway_name or engine.default_gateway_name
    gateway_changed: bool = False
    if explicit_gateway.strip():
        target_gw: str = primary_gateway or canonical_gateway_name(explicit_gateway)
        if target_gw != current_gw:
            agent.set_gateway(target_gw)
            current_gw = target_gw
            gateway_changed = True

    if explicit_model.strip():
        agent.set_model(explicit_model.strip())
    elif gateway_changed or not agent.model:
        fallback_model: str = resolve_initial_model(
            engine,
            home_dir=home_dir,
            explicit_gateway=explicit_gateway if gateway_changed else "",
            explicit_model="",
            primary_gateway=current_gw,
        )
        if fallback_model:
            agent.set_model(fallback_model)
        elif gateway_changed:
            agent.set_model("")

    if explicit_reasoning.strip():
        cleaned_effort: str = explicit_reasoning.strip()
        if cleaned_effort.lower() == "default":
            agent.set_reasoning_effort(None)
        else:
            if not is_valid_reasoning_effort(engine, current_gw, agent.model, cleaned_effort):
                raise ValueError(f"模型 [{agent.model or current_gw}] 不支持推理档位: {cleaned_effort}")
            agent.set_reasoning_effort(cleaned_effort)
    elif gateway_changed and agent.session.reasoning_effort:
        if not is_valid_reasoning_effort(engine, current_gw, agent.model, agent.session.reasoning_effort):
            agent.set_reasoning_effort(None)


def bootstrap_engine(
    *,
    home_dir: Path,
    gateway_name: str = "",
    mcp_configs: Mapping[str, McpServerConfig] | None = None,
    path_policy: PathPolicy | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> tuple[AgentEngine, str]:
    """
    以固定可信 `home_dir` 无头初始化 `AgentEngine` 并自动注册所有已配置厂商网关。

    `mcp_configs=None` 时加载 `home_dir` 下的全局 MCP 配置（CLI/TUI 使用）；
    传 `mcp_configs={}` 时跳过全局 MCP（ACP 按会话挂载客户端 MCP 时使用）。
    """
    _normalize_socks_proxy_env()
    primary_name: str = resolve_primary_gateway_name(home_dir, gateway_name)
    tried_gateways: set[str] = {primary_name}
    primary_gateway: BaseGateway | None = _try_init_gateway(
        primary_name,
        home_dir=home_dir,
        require_init=False,
        on_warning=on_warning,
    )
    if primary_gateway is None:
        fallback_cls: type[BaseGateway] = get_gateway_class("OpenAI")
        primary_gateway = fallback_cls()
        primary_gateway.init({})
        primary_name = "OpenAI"
        tried_gateways.add(primary_name)

    engine: AgentEngine = AgentEngine(
        primary_gateway,
        gateway_name=primary_name,
        home_dir=home_dir,
        path_policy=path_policy,
        mcp_configs=mcp_configs,
    )

    for candidate in get_gateway_names():
        if candidate in tried_gateways:
            continue

        extra_gateway: BaseGateway | None = _try_init_gateway(
            candidate,
            home_dir=home_dir,
            require_init=True,
            on_warning=on_warning,
        )
        if extra_gateway is not None:
            with suppress(Exception):
                engine.add_gateway(candidate, extra_gateway)

    engine.init()
    return engine, primary_name


def is_read_only_tool_call(engine: AgentEngine, tool_call: ToolCall) -> bool:
    """判断工具调用是否属于无工作区副作用的本地只读、技能读取或待办操作（与 ACP 只读规则对齐）。"""
    if tool_call.name in ("write_todos", SkillManager.TOOL_NAME):
        return True
    if tool_call.name == SUBAGENT_TOOL_NAME and tool_call.arguments.get("read_only", True) is not True:
        return False
    return engine.is_tool_concurrency_safe(tool_call.name)


def is_workspace_edit_tool_call(engine: AgentEngine, tool_call: ToolCall) -> bool:
    """判断工具调用是否属于受 PathPolicy 约束在当前工作区内的本地文件编辑操作。"""
    return (
        tool_call.name in WORKSPACE_EDIT_TOOLS
        and tool_call.name in engine.get_local_schemas()
    )


def lookup_model_info(
    engine: AgentEngine,
    gateway_name: str,
    model: str,
) -> ModelInfo | None:
    """查询目标网关与模型的元数据（优先静态/网关 `get_model_info`，缺失时回退已发现模型目录）。"""
    if not model:
        return None
    resolved_gw: str = gateway_name or engine.default_gateway_name
    with suppress(Exception):
        info: ModelInfo | None = engine.get_gateway(resolved_gw).get_model_info(model)
        if info is not None:
            return info
    with suppress(Exception):
        for item in discover_gateway_models(engine, resolved_gw):
            if item.id == model:
                return item
    return None


def is_valid_reasoning_effort(
    engine: AgentEngine,
    gateway_name: str,
    model: str,
    effort: str,
) -> bool:
    """
    校验推理强度档位在目标网关与模型下是否有效。

    仅当目标模型显式声明了受支持的 reasoning_efforts 时做集合校验；
    未指定模型、模型不在目录中或网关查询异常时宽松放行，避免误拦截自定义代理模型。
    """
    cleaned: str = effort.strip()
    if not cleaned:
        return False
    if not model:
        return True

    info: ModelInfo | None = lookup_model_info(engine, gateway_name, model)
    if info is not None and info.reasoning_efforts:
        return cleaned in info.reasoning_efforts
    return True


def _try_init_gateway(
    gateway_name: str,
    *,
    home_dir: Path,
    require_init: bool,
    on_warning: Callable[[str], None] | None = None,
) -> BaseGateway | None:
    """按指定运行目录加载 `connect_<gw>.json` 并初始化单个网关，失败返回 None 并可选回报脱敏告警。"""
    try:
        setting: dict[str, Any] = load_json(f"connect_{gateway_name.lower()}.json", home_dir=home_dir)
    except Exception as exc:
        _emit_warning(on_warning, f"读取网关 [{gateway_name}] 配置失败: {type(exc).__name__}: {exc}")
        return None

    if require_init and (not isinstance(setting, dict) or not setting):
        return None

    try:
        gateway_cls: type[BaseGateway] = get_gateway_class(gateway_name)
        gateway: BaseGateway = gateway_cls()
        initialized: bool = bool(gateway.init(setting if isinstance(setting, dict) else {}))
        if require_init and not initialized:
            return None
        return gateway
    except Exception as exc:
        _emit_warning(on_warning, f"跳过网关 [{gateway_name}]: {type(exc).__name__}: {exc}")
        return None


def _emit_warning(on_warning: Callable[[str], None] | None, message: str) -> None:
    """将脱敏后的启动告警转交给调用方回调。"""
    if on_warning is not None:
        with suppress(Exception):
            on_warning(sanitize_diagnostic(message))
