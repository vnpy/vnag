"""宿主共用的引擎引导、网关配置与权限判定。"""

from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Final

from ..agent import TaskAgent
from ..catalog import list_static_models
from ..compaction import resolve_model_info
from ..engine import AgentEngine, TaskManager
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways import get_gateway_class, get_gateway_names
from ..instructions import ProjectInstructions
from ..mcp import McpServerConfig
from ..object import ModelInfo, Profile, Session, SessionMeta, ToolCall
from ..policy import (
    VALID_PERMISSION_MODES as VALID_PERMISSION_MODES,
    WORKSPACE_EDIT_TOOLS as WORKSPACE_EDIT_TOOLS,
    PathPolicy,
    PermissionMode as PermissionMode,
    is_same_directory,
)
from ..profile import coding_profile
from ..skill import SkillManager
from ..utility import get_default_home_dir, load_json, save_json
from ..window import WindowEngine
from .proxy import ProxyError, prepare_gateway_proxy

EXIT_USAGE: Final[int] = 2

CLI_SETTING_FILENAME: Final[str] = "cli_setting.json"
DEFAULT_CLI_PROFILE_NAME: Final[str] = coding_profile.name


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
    return {key: value for key, value in raw.items() if isinstance(key, str) and isinstance(value, str)}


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

    # 偏好文件可能损坏或来自旧版本，一处读不到时继续检查下一处。
    for filename, key in ((CLI_SETTING_FILENAME, "gateway_name"), ("ui_setting.json", "gateway_type")):
        with suppress(Exception):
            setting = load_json(filename, home_dir=home_dir)
            if not isinstance(setting, dict):
                continue

            name = setting.get(key)
            if isinstance(name, str) and name.strip():
                return canonical_gateway_name(name)

    for candidate in get_gateway_names():
        with suppress(Exception):
            config = load_gateway_setting(candidate, home_dir=home_dir)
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
        has_saved_gateway: bool = isinstance(saved_gateway, str) and bool(saved_gateway.strip())
        if has_saved_gateway:
            gateway_matches: bool = (
                not primary_gateway or canonical_gateway_name(saved_gateway) == primary_gateway
            )
        else:
            gateway_matches = not explicit_gateway.strip()
        if gateway_matches and isinstance(saved_model, str) and saved_model.strip():
            return saved_model.strip()

    return ""


def list_gateway_models(
    engine: AgentEngine,
    gateway_name: str,
    *,
    cache: dict[str, list[ModelInfo]] | None = None,
) -> list[ModelInfo]:
    """查询单个网关的可用模型列表（可选复用缓存），在线发现为空时回退内置静态模型目录。"""
    if cache is not None and gateway_name in cache:
        return list(cache[gateway_name])

    models: list[ModelInfo] = engine.list_models(gateway_name)
    if not models:
        gateway: BaseGateway = engine.get_gateway(gateway_name)
        provider: str = str(getattr(gateway, "gateway_name", "") or gateway.default_name or gateway_name)
        models = list_static_models(provider=provider)

    if cache is not None:
        cache[gateway_name] = list(models)
    return list(models)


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

    models: list[ModelInfo] = list_gateway_models(engine, effective_gateway)
    return models[0].id if models else ""


def resolve_initial_profile(
    engine: AgentEngine,
    *,
    home_dir: Path,
    explicit_profile: str = "",
    default_name: str = DEFAULT_CLI_PROFILE_NAME,
    on_warning: Callable[[str], None] | None = None,
) -> Profile:
    """按 显式参数 > cli_setting > 默认预设 > 首个可用 Profile 解析初始配置。"""
    if explicit_name := explicit_profile.strip():
        if (found := engine.get_profile(explicit_name)) is not None:
            return found
        available: str = ", ".join(p.name for p in engine.get_all_profiles())
        raise ValueError(f"未找到 Profile [{explicit_name}]（可用: {available}）")

    saved_profile: str = get_cli_value("profile_name", home_dir=home_dir).strip()
    if saved_profile:
        if (found := engine.get_profile(saved_profile)) is not None:
            return found
        if on_warning is not None:
            on_warning(
                f"已保存的默认 Profile [{saved_profile}] 不存在，已回退到 [{default_name}]；"
                "如需保留原权限，请创建同名自定义 Profile。"
            )

    if (default_profile := engine.get_profile(default_name)) is not None:
        return default_profile
    return engine.get_all_profiles()[0]


def resolve_resumed_agent(
    engine: AgentEngine,
    *,
    session_id: str = "",
    continue_last: bool = False,
    path_policy: PathPolicy | None = None,
    cwd: Path | None = None,
    explicit_gateway: str = "",
    explicit_model: str = "",
    explicit_reasoning: str = "",
) -> TaskAgent | None:
    """按 ID 或最近更新时间恢复当前工作区的会话，在读取正文前校验显式推理档位。"""
    target_cwd = cwd or (path_policy.cwd if path_policy is not None else Path.cwd())

    candidates: Iterable[SessionMeta]
    if cleaned_id := session_id.strip():
        selected = engine.get_session_meta(cleaned_id)
        if selected is None:
            raise ValueError(f"未找到会话: {cleaned_id}")
        _check_session_workspace(selected.cwd, target_cwd)
        candidates = (selected,)
    elif continue_last:
        candidates = (
            meta for meta, _ in engine.list_persisted_sessions()
            if matches_session_workspace(meta.cwd, target_cwd)
        )
    else:
        return None

    effort = explicit_reasoning.strip()
    for meta in candidates:
        # 冷加载动态预设可能追加环境变更通知，必须先根据会话头拒绝非法档位。
        if effort.lower() not in ("", "default"):
            _resolve_override_target(
                engine, meta, home_dir=engine.home_dir, gateway=explicit_gateway,
                model=explicit_model, effort=effort,
            )
        agent = engine.get_agent(meta.id, path_policy=path_policy)
        if agent is not None:
            _check_session_workspace(agent.session.cwd, target_cwd)
            return agent

    if cleaned_id:
        raise ValueError(f"未找到会话: {cleaned_id}")
    raise ValueError("当前工作区没有可继续的会话，请省略 --continue 新建会话")


def matches_session_workspace(stored_cwd: str, current_cwd: Path) -> bool:
    """会话须绑定一个仍存在的物理目录，并与当前工作区相符。"""
    directory = Path(stored_cwd)
    return directory.is_absolute() and is_same_directory(directory, current_cwd) and current_cwd.is_dir()


def _check_session_workspace(stored_cwd: str, current_cwd: Path) -> None:
    if matches_session_workspace(stored_cwd, current_cwd):
        return

    directory = Path(stored_cwd)
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError("会话缺少有效工作目录，请导出历史并核对目录后再导入")
    raise ValueError(f"会话属于其他工作区，请将执行目录切换到 {directory}")


def _resolve_override_target(
    engine: AgentEngine,
    session: Session | SessionMeta,
    *,
    home_dir: Path,
    gateway: str,
    model: str,
    effort: str,
) -> tuple[str, str]:
    """从会话头或已加载的会话解析目标路由，校验通过前不改动会话。"""
    current_gateway = session.gateway_name or engine.default_gateway_name
    target_gateway = gateway or current_gateway
    gateway_changed = target_gateway != current_gateway
    target_model = model.strip() or ("" if gateway_changed else session.model)
    if not target_model:
        target_model = resolve_initial_model(
            engine, home_dir=home_dir, explicit_gateway=gateway if gateway_changed else "",
            primary_gateway=target_gateway,
        )
    if (
        effort and effort.lower() != "default"
        and not is_valid_reasoning_effort(engine, target_gateway, target_model, effort, allow_list_models=True)
    ):
        raise ValueError(f"模型 [{target_model or target_gateway}] 不支持推理档位: {effort}")
    return target_gateway, target_model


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
    """按目标网关和模型校验显式推理档位，通过后再应用 CLI 或 TUI 的会话覆盖参数。"""
    gateway = (primary_gateway or canonical_gateway_name(explicit_gateway)) if explicit_gateway.strip() else ""
    effort = explicit_reasoning.strip()
    # 列表与正文可能来自不同版本。设置网关和模型会立即保存，须按实际加载的会话复核。
    target_gateway, target_model = _resolve_override_target(
        engine, agent.session, home_dir=home_dir, gateway=gateway, model=explicit_model, effort=effort,
    )
    gateway_changed = target_gateway != (agent.gateway_name or engine.default_gateway_name)
    if gateway_changed:
        agent.set_gateway(target_gateway)
    if gateway_changed or explicit_model.strip() or target_model != agent.model:
        agent.set_model(target_model)
    if effort:
        agent.set_reasoning_effort(None if effort.lower() == "default" else effort)
    elif (
        gateway_changed
        and agent.session.reasoning_effort
        and not is_valid_reasoning_effort(engine, target_gateway, target_model, agent.session.reasoning_effort)
    ):
        agent.set_reasoning_effort(None)


def configure_project_instructions(
    agent: TaskAgent, enabled: bool | None, *, replace: bool = False,
) -> None:
    """按显式选择加载或解除快照。未指定时保留当前状态，不访问工作目录。"""
    if enabled is None:
        return

    try:
        snapshot = ProjectInstructions.load(agent) if enabled else None
    except OSError as exc:
        raise ValueError(f"无法载入工作区 AGENTS.md：{exc}") from exc

    agent.bind_project_instructions(snapshot, replace=replace)


def bootstrap_engine(
    *,
    home_dir: Path,
    gateway_name: str = "",
    mcp_configs: Mapping[str, McpServerConfig] | None = None,
    path_policy: PathPolicy | None = None,
    on_warning: Callable[[str], None] | None = None,
    background_tasks: bool = False,
) -> tuple[AgentEngine, str]:
    """
    为 CLI、TUI 和 ACP 创建使用活动窗口的 WindowEngine，返回引擎与实际主网关名。

    宿主负责在退出时关闭引擎。需要跨轮接收任务结果时可开启后台委派，单次命令默认关闭。
    `mcp_configs=None` 时加载 `home_dir` 下的全局 MCP 配置（CLI/TUI 使用）；
    传 `mcp_configs={}` 时跳过全局 MCP（ACP 按会话挂载客户端 MCP 时使用）。
    """
    requested_name = resolve_primary_gateway_name(home_dir, gateway_name)
    primary_gateway = _try_init_gateway(
        requested_name,
        home_dir=home_dir,
        require_init=False,
        on_warning=on_warning,
    )

    primary_name = requested_name
    if primary_gateway is None:
        primary_name = "OpenAI"
        primary_gateway = create_gateway_by_type(primary_name, {})

    engine = WindowEngine(
        primary_gateway,
        gateway_name=primary_name,
        home_dir=home_dir,
        path_policy=path_policy,
        mcp_configs=mcp_configs,
        task_manager=TaskManager() if background_tasks else None,
    )

    # 主网关失败并回退时，避免把同一份无效配置再加载一次。
    register_configured_gateways(
        engine, home_dir=home_dir, on_warning=on_warning,
        gateway_types=(name for name in get_gateway_names() if name != requested_name),
    )
    engine.init()
    return engine, primary_name


def is_read_only_tool_call(engine: AgentEngine, tool_call: ToolCall) -> bool:
    """判断工具调用是否属于无工作区副作用的本地只读、技能读取或待办操作（与 ACP 只读规则对齐）。"""
    if tool_call.name in ("write_todos", SkillManager.TOOL_NAME):
        return True
    local = engine.get_local_tool(tool_call.name)
    return local is not None and local.read_only


def is_workspace_edit_tool_call(engine: AgentEngine, tool_call: ToolCall) -> bool:
    """判断是否为已注册的本地文件编辑工具。可写范围由会话的 PathPolicy 决定。"""
    return (
        tool_call.name in WORKSPACE_EDIT_TOOLS
        and tool_call.name in engine.get_local_schemas()
    )


def is_valid_reasoning_effort(
    engine: AgentEngine,
    gateway_name: str,
    model: str,
    effort: str,
    *,
    allow_list_models: bool = False,
) -> bool:
    """
    校验目标模型的推理强度档位，默认只读静态目录和缓存，避免阻塞 TUI 事件循环。

    仅当目标模型显式声明了受支持的 reasoning_efforts 时做集合校验；
    未指定模型、模型不在目录中或网关查询异常时宽松放行，避免误拦截自定义代理模型。
    """
    cleaned: str = effort.strip()
    if not cleaned:
        return False
    if not model:
        return True

    info: ModelInfo | None = resolve_model_info(engine, gateway_name, model, allow_list_models=allow_list_models)
    if info is not None and info.reasoning_efforts:
        return cleaned in info.reasoning_efforts
    return True


def load_gateway_setting(gateway_type: str, *, home_dir: Path | None = None) -> dict[str, Any]:
    """从 connect_{gateway_type.lower()}.json 加载指定 gateway 的连接设置。"""
    filename: str = f"connect_{gateway_type.lower()}.json"
    return load_json(filename, home_dir=home_dir)


def create_gateway_by_type(
    gateway_type: str,
    setting: dict[str, Any] | None = None,
    *,
    require_init: bool = False,
) -> BaseGateway:
    """按指定厂商类型与连接配置实例化并初始化 Gateway；require_init=True 时初始化失败抛 ValueError。"""
    config = prepare_gateway_proxy(load_gateway_setting(gateway_type) if setting is None else dict(setting))
    gateway_cls: type[BaseGateway] = get_gateway_class(gateway_type)
    gateway: BaseGateway = gateway_cls()
    ok: bool = bool(gateway.init(config))
    if require_init and not ok:
        raise ValueError(f"网关 [{gateway_type}] 初始化未通过，请检查必填连接参数")
    return gateway


def register_configured_gateways(
    engine: AgentEngine,
    *,
    gateway_types: Iterable[str] | None = None,
    home_dir: Path | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> list[str]:
    """依次注册有有效配置的额外网关，单个厂商失败不影响其余网关。"""
    registered: list[str] = []
    existing = set(engine.list_gateways())
    candidates = get_gateway_names() if gateway_types is None else gateway_types
    for name in candidates:
        if name in existing:
            continue

        gateway = _try_init_gateway(name, home_dir=home_dir, require_init=True, on_warning=on_warning)
        if gateway is None:
            continue

        try:
            engine.add_gateway(name, gateway)
        except Exception as exc:
            _emit_warning(on_warning, f"跳过网关 [{name}]: {type(exc).__name__}: {exc}")
            continue

        existing.add(name)
        registered.append(name)

    return registered


def _try_init_gateway(
    gateway_name: str,
    *,
    home_dir: Path | None,
    require_init: bool,
    on_warning: Callable[[str], None] | None = None,
) -> BaseGateway | None:
    """初始化单个网关。主网关的代理错误须向宿主报告，其他失败返回 None 并可选回报脱敏告警。"""
    try:
        setting = load_gateway_setting(gateway_name, home_dir=home_dir)
    except Exception as exc:
        _emit_warning(on_warning, f"读取网关 [{gateway_name}] 配置失败: {type(exc).__name__}: {exc}")
        return None

    if not isinstance(setting, dict):
        setting = {}
    if require_init and not setting:
        return None

    try:
        return create_gateway_by_type(gateway_name, setting, require_init=require_init)
    except Exception as exc:
        if isinstance(exc, ProxyError) and not require_init:
            raise
        _emit_warning(on_warning, f"跳过网关 [{gateway_name}]: {type(exc).__name__}: {exc}")
        return None


def _emit_warning(on_warning: Callable[[str], None] | None, message: str) -> None:
    """将脱敏后的启动告警转交给调用方回调。"""
    if on_warning is not None:
        with suppress(Exception):
            on_warning(sanitize_diagnostic(message))
