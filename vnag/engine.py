"""智能体引擎：协调网关、工具、技能、配置与会话生命周期。"""

from contextlib import nullcontext
from pathlib import Path
from collections.abc import Generator, Iterator
from datetime import datetime
import threading
from typing import Any

from .gateway import BaseGateway, sanitize_diagnostic
from .interaction import AskHandler
from .object import (
    Attachment, Delta, ModelInfo, Request, Response, Session, SessionMeta,
    ToolCall, ToolError, ToolOutput, ToolResult, ToolSchema,
)
from .mcp import McpManager
from .local import RESERVED_TOOL_NAMES, LocalManager, LocalTool
from .agent import AgentTool, Profile, TaskAgent, ToolApproveCallback
from .path_policy import PathPolicy, get_active_path_policy, use_path_policy, validate_path_policy
from .profile import BUILTIN_PROFILES, default_profile as default_profile, is_builtin_profile
from .skill import SkillManager
from .spill import get_active_spill_dir, spill_tool_output, use_spill_dir
from .storage import (
    SESSION_INDEX_FILENAME as SESSION_INDEX_FILENAME,
    SessionIndexStore,
    session_to_meta,
    validate_profile_name,
)
from .tracer import remove_file_sink
from .utility import resolve_home_dir, use_home_dir, write_text_atomic


def _validate_gateway_instance(gateway: BaseGateway) -> BaseGateway:
    """校验传入对象为 BaseGateway 实例。"""
    if not isinstance(gateway, BaseGateway):
        raise TypeError(
            f"gateway 必须为 BaseGateway 实例，实际为 {type(gateway).__name__}"
        )
    return gateway


def _validate_gateway_name(name: str) -> str:
    """校验网关名称为非空且不含首尾空白的字符串。"""
    stripped: str = name.strip()
    if not stripped or stripped != name:
        raise ValueError(f"网关名称不合法: {name!r}")
    return name


def _default_gateway_name(gateway: BaseGateway) -> str:
    """推导主网关在注册表中的默认名称，全部缺失时回退为 'default'。"""
    for attr in ("gateway_name", "default_name"):
        raw_name: object = getattr(gateway, attr, "")
        if isinstance(raw_name, str) and raw_name.strip():
            return raw_name.strip()
    return "default"


def _same_path_policy(current: PathPolicy | None, requested: PathPolicy) -> bool:
    """判断已有策略与目标 PathPolicy 的生效路径边界配置是否等价。"""
    if current is requested:
        return True
    return current is not None and (
        current.cwd, current.spill_dir, current.home_dir, current.read_allowlist, current.denied_roots
    ) == (
        requested.cwd, requested.spill_dir, requested.home_dir, requested.read_allowlist, requested.denied_roots
    )


class AgentEngine:
    """
    智能体引擎：负责智能体类的发现和注册，并提供智能体实例创建的工厂方法。
    """

    def __init__(
        self,
        gateway: BaseGateway,
        *,
        gateway_name: str | None = None,
        home_dir: str | Path | None = None,
        path_policy: PathPolicy | None = None,
    ) -> None:
        """初始化引擎、注册默认主网关并配置隔离路径，不在构造期创建目录。"""
        _validate_gateway_instance(gateway)
        validate_path_policy(path_policy)

        self._default_gateway_name: str = (
            _validate_gateway_name(gateway_name)
            if gateway_name is not None
            else _default_gateway_name(gateway)
        )
        self._gateways: dict[str, BaseGateway] = {
            self._default_gateway_name: gateway
        }

        self.home_dir: Path = resolve_home_dir(home_dir)
        self.profile_dir: Path = self.home_dir / "profile"
        self.session_dir: Path = self.home_dir / "session"
        self.log_dir: Path = self.home_dir / "log"
        self._explicit_home_dir: bool = home_dir is not None
        self.path_policy: PathPolicy | None = path_policy

        # 显式传入 home_dir 时，全部子管理器目录统一收口到该路径；
        # 未传入时保持旧版探测规则（tools/ 与 skills/ 位于工作目录）。
        if self._explicit_home_dir:
            tools_dir: Path | None = self.home_dir / "tools"
            skills_dir: Path | None = self.home_dir / "skills"
        else:
            tools_dir = None
            skills_dir = None

        self._local_manager: LocalManager = LocalManager(tools_dir=tools_dir)
        self._mcp_manager: McpManager = McpManager(home_dir=self.home_dir)
        self._skill_manager: SkillManager = SkillManager(skills_dir=skills_dir)

        self._local_schemas: dict[str, ToolSchema] = {}
        self._mcp_schemas: dict[str, ToolSchema] = {}
        self._agent_tools: dict[str, AgentTool] = {}

        self._profiles: dict[str, Profile] = {}
        self._agents: dict[str, TaskAgent] = {}
        self._models_by_gateway: dict[str, list[ModelInfo]] = {}
        self._session_id_lock: threading.Lock = threading.Lock()
        self._session_lock: threading.RLock = threading.RLock()
        self._session_store: SessionIndexStore = SessionIndexStore(self.session_dir, lock=self._session_lock)
        self._mcp_schema_lock: threading.Lock = threading.Lock()
        self._session_seq: int = 0

    @property
    def gateway(self) -> BaseGateway:
        """默认主网关实例（与多网关注册表中的主网关槽位共用单一数据源）。"""
        return self._gateways[self._default_gateway_name]

    @gateway.setter
    def gateway(self, value: BaseGateway) -> None:
        """替换默认主网关实例并清理主网关模型缓存，保持旧属性赋值语义兼容。"""
        self._gateways[self._default_gateway_name] = _validate_gateway_instance(value)
        self._models_by_gateway.pop(self._default_gateway_name, None)

    @property
    def default_gateway_name(self) -> str:
        """默认主网关在引擎注册表中的名称。"""
        return self._default_gateway_name

    def _resolve_gateway_name(self, name: str | None) -> str:
        """将空串或 None 解析为默认主网关名，否则校验指定网关已注册。"""
        if not name:
            return self._default_gateway_name
        if name not in self._gateways:
            raise ValueError(f"网关 [{name}] 未注册")
        return name

    def add_gateway(self, name: str, gateway: BaseGateway) -> None:
        """向引擎注册额外网关；名称非法、类型不符或重名时抛出异常。"""
        valid_name: str = _validate_gateway_name(name)
        _validate_gateway_instance(gateway)
        if valid_name in self._gateways:
            raise ValueError(f"网关 [{valid_name}] 已注册")

        self._gateways[valid_name] = gateway

    def get_gateway(self, name: str | None = None) -> BaseGateway:
        """按名称获取已注册网关（缺省或空串返回默认主网关），未注册时抛出 ValueError。"""
        resolved_name: str = self._resolve_gateway_name(name)
        return self._gateways[resolved_name]

    def list_gateways(self) -> list[str]:
        """按注册顺序列出全部已注册网关名称（默认主网关位于首位）。"""
        return list(self._gateways.keys())

    def init(self) -> None:
        """初始化引擎"""
        self._load_local_schemas()
        self._load_mcp_schemas()

        self._skill_manager.load_skills()

        self._load_profiles()
        self._load_agents()

    def _check_tool_conflict(self, name: str, *, source: str) -> None:
        """校验工具名未与保留工具名或其他工具来源重名。"""
        if name in RESERVED_TOOL_NAMES:
            raise ValueError(
                f"工具名称冲突: [{name}] 为引擎内置保留工具名，不允许由 {source} 占用"
            )
        if source != "local" and (
            name in self._local_schemas or self._local_manager.get_tool(name) is not None
        ):
            raise ValueError(
                f"工具名称冲突: [{name}] 已被本地工具占用，不允许由 {source} 重复注册"
            )
        if source != "mcp" and name in self._mcp_schemas:
            raise ValueError(
                f"工具名称冲突: [{name}] 已被 MCP 工具占用，不允许由 {source} 重复注册"
            )
        if source != "agent" and name in self._agent_tools:
            raise ValueError(
                f"工具名称冲突: [{name}] 已被智能体工具占用，不允许由 {source} 重复注册"
            )

    def _load_local_schemas(self) -> None:
        """加载本地工具并校验不与保留名或其他来源重名。"""
        with self._mcp_schema_lock:
            loaded: dict[str, ToolSchema] = {}
            for schema in self._local_manager.list_tools():
                self._check_tool_conflict(schema.name, source="local")
                loaded[schema.name] = schema
            self._local_schemas = loaded

    def _load_mcp_schemas(self) -> None:
        """原子加载并替换 MCP 工具 Schema 目录，发现跨来源或保留名冲突时显式拒载。"""
        raw_schemas: list[ToolSchema] = self._mcp_manager.list_tools()
        with self._mcp_schema_lock:
            loaded: dict[str, ToolSchema] = {}
            for schema in raw_schemas:
                self._check_tool_conflict(schema.name, source="mcp")
                if schema.name in loaded:
                    raise ValueError(
                        f"工具名称冲突: MCP 工具 [{schema.name}] 存在重复定义"
                    )
                loaded[schema.name] = schema
            self._mcp_schemas = loaded

    def _load_profiles(self) -> None:
        """加载智能体配置（先注册内置预设，再加载用户磁盘配置以允许同名覆盖）。"""
        for builtin in BUILTIN_PROFILES:
            self._profiles[builtin.name] = builtin

        if not self.profile_dir.is_dir():
            return

        # 加载用户自定义配置
        for file_path in sorted(self.profile_dir.glob("*.json")):
            profile: Profile = Profile.model_validate_json(file_path.read_bytes())
            self._profiles[profile.name] = profile

    def _profile_path(self, name: str) -> Path:
        """校验配置名称并返回对应的 JSON 持久化路径。"""
        return self.profile_dir.joinpath(f"{validate_profile_name(name)}.json")

    def _save_profile(self, profile: Profile) -> None:
        """原子保存智能体配置到 JSON 文件。"""
        write_text_atomic(self._profile_path(profile.name), profile.model_dump_json(indent=4))

    def _save_agent_session(self, agent: TaskAgent, write_fn: Any) -> None:
        """在引擎会话锁内保存单个智能体会话并增量同步索引。"""
        self._session_store.save_agent_session(agent, write_fn=write_fn)

    def _register_agent(self, agent: TaskAgent) -> None:
        """持锁将智能体实例登记到引擎活跃会话表。"""
        with self._session_lock:
            self._session_store.clear_ephemeral(agent.session.id)
            self._agents[agent.session.id] = agent

    def _load_agents(self) -> None:
        """校准会话元数据索引而不预解析全部历史正文，跳过孤儿或损坏会话。"""
        self._session_store.sync(self._profiles, warn=self.gateway.write_log)

    def get_local_schemas(self) -> dict[str, ToolSchema]:
        """获取本地工具的Schema"""
        return self._local_schemas

    def get_mcp_schemas(self) -> dict[str, ToolSchema]:
        """获取 MCP 工具的 Schema 浅拷贝快照。"""
        with self._mcp_schema_lock:
            return dict(self._mcp_schemas)

    def get_skill_catalog(self) -> str:
        """获取技能目录文本（Level 1 元数据）"""
        return self._skill_manager.get_skill_catalog()

    def get_skill_schema(self) -> ToolSchema | None:
        """获取 get_skill 工具的 Schema"""
        return self._skill_manager.get_tool_schema()

    def reload_skills(self) -> list[str]:
        """显式原子重建技能缓存，下一轮开始生效，不影响在途轮次工具表。"""
        return self._skill_manager.reload()

    def reconnect_mcp_server(self, name: str, *, timeout: float | None = None) -> list[ToolSchema]:
        """重连单个 MCP 服务并原子替换引擎 MCP 工具目录；失败时保持旧连接与旧工具表不变。"""
        schemas: list[ToolSchema] = self._mcp_manager.reconnect_server(name, timeout=timeout)
        self._load_mcp_schemas()
        return schemas

    def close(self) -> None:
        """显式幂等释放已加载会话的日志句柄与外部 MCP 后台会话资源。"""
        with self._session_lock:
            agents: list[TaskAgent] = list(self._agents.values())
        for agent in agents:
            agent.close()
        self._mcp_manager.close()

    def add_profile(self, profile: Profile) -> bool:
        """添加智能体配置"""
        if profile.name in self._profiles:
            return False

        self._save_profile(profile)
        self._profiles[profile.name] = profile

        return True

    def update_profile(self, profile: Profile) -> bool:
        """更新智能体配置"""
        if profile.name not in self._profiles:
            return False

        self._save_profile(profile)
        self._profiles[profile.name] = profile

        return True

    def delete_profile(self, name: str) -> bool:
        """删除自定义配置或内置同名磁盘覆盖（删除同名覆盖后自动按原顺序恢复内置预设）。"""
        current: Profile | None = self._profiles.get(name)
        if current is None or is_builtin_profile(current):
            return False

        self._profile_path(name).unlink(missing_ok=True)
        builtin: Profile | None = next((p for p in BUILTIN_PROFILES if p.name == name), None)
        if builtin is not None:
            self._profiles[name] = builtin
            return True

        self._profiles.pop(name)
        self._session_store.hide_profile(name)
        return True

    def get_profile(self, name: str) -> Profile | None:
        """获取智能体配置"""
        return self._profiles.get(name)

    def get_all_profiles(self) -> list[Profile]:
        """获取所有智能体配置"""
        return list(self._profiles.values())

    def _session_id_exists(self, candidate: str) -> bool:
        """检查候选会话编号是否已被活跃实例、索引或磁盘文件占用。"""
        return (
            candidate in self._agents
            or self._session_store.contains(candidate)
            or self.session_dir.joinpath(f"{candidate}.json").exists()
        )

    def _generate_session_id(self, *, unique_suffix: bool = False) -> str:
        """线程安全生成进程内单调唯一且不与磁盘会话冲突的会话编号。"""
        with self._session_id_lock:
            base: str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if unique_suffix:
                while True:
                    self._session_seq += 1
                    candidate: str = f"{base}_sub{self._session_seq}"
                    if not self._session_id_exists(candidate):
                        return candidate

            candidate, suffix = base, 1
            while self._session_id_exists(candidate):
                candidate, suffix = f"{base}_{suffix}", suffix + 1
            return candidate

    def create_agent(
        self, profile: Profile, save: bool = False, *,
        gateway_name: str | None = None, approve: ToolApproveCallback | None = None,
        ask_handler: AskHandler | None = None, path_policy: PathPolicy | None = None,
        register: bool = True,
    ) -> TaskAgent:
        """新建智能体；可通过 gateway_name 路由、approve/ask_handler/path_policy 绑定会话配置、register=False 免常驻注册。"""
        validate_path_policy(path_policy)
        target_gateway: str = gateway_name or ""
        if target_gateway:
            self.get_gateway(target_gateway)

        session_id: str = self._generate_session_id(unique_suffix=not register)
        if not register:
            self._session_store.mark_ephemeral(session_id)

        session: Session = Session(id=session_id, profile=profile.name, name="默认会话", gateway_name=target_gateway)
        try:
            agent: TaskAgent = TaskAgent(
                self, profile, session, save=save,
                approve=approve, ask_handler=ask_handler, path_policy=path_policy,
            )
        except BaseException:
            if not register:
                self._session_store.clear_ephemeral(session_id)
            raise

        if register:
            self._register_agent(agent)
        return agent

    def fork_agent(
        self, session_id: str, *,
        message_count: int | None = None, name: str | None = None,
        save: bool | None = None, path_policy: PathPolicy | None = None,
    ) -> TaskAgent:
        """从指定会话的平衡前缀分叉创建新的智能体并注册到引擎。"""
        parent: TaskAgent | None = self.get_agent(session_id)
        if parent is None:
            raise ValueError(f"会话 [{session_id}] 不存在")
        return parent.fork(
            message_count=message_count, name=name, save=save, path_policy=path_policy
        )

    def delete_agent(self, session_id: str) -> bool:
        """删除已知智能体（兼容未物化索引会话）：先删磁盘文件再清理内存与日志句柄。"""
        with self._session_lock:
            agent: TaskAgent | None = self._agents.get(session_id)
            if not self._session_store.delete_known_session(session_id, registered_agent=agent):
                return False
            self._agents.pop(session_id, None)

        if agent is not None:
            agent.close()
        else:
            remove_file_sink(session_id, log_dir=self.log_dir)
        return True

    def get_session_meta(self, session_id: str) -> SessionMeta | None:
        """返回指定会话的轻量元数据（不触发未加载会话的磁盘正文反序列化）。"""
        with self._session_lock:
            agent: TaskAgent | None = self._agents.get(session_id)
            if agent is not None:
                return session_to_meta(agent.session)
        return self._session_store.get_meta(session_id)

    def list_session_metas(self) -> list[SessionMeta]:
        """按会话 ID 倒序返回全部会话的轻量元数据（合并活跃实例与惰性索引，零正文解析）。"""
        merged: dict[str, SessionMeta] = self._session_store.snapshot_metas()
        with self._session_lock:
            for sid, agent in self._agents.items():
                merged[sid] = session_to_meta(agent.session)
        return sorted(merged.values(), key=lambda m: m.id, reverse=True)

    def get_agent(self, session_id: str, *, path_policy: PathPolicy | None = None) -> TaskAgent | None:
        """获取智能体；冷加载时绑定 path_policy，缓存命中且显式策略冲突时显式抛 ValueError。"""
        validate_path_policy(path_policy)
        with self._session_lock:
            cached: TaskAgent | None = self._agents.get(session_id)
            if cached is not None:
                if path_policy is not None and not _same_path_policy(cached.path_policy, path_policy):
                    raise ValueError(f"会话 [{session_id}] 已加载且绑定了不同的 path_policy，禁止静默切换工作区")
                return cached

        loaded: tuple[Session, Profile] | None = self._session_store.load_session(
            session_id, profiles=self._profiles, warn=self.gateway.write_log
        )
        if loaded is None:
            return None

        session, profile = loaded
        agent: TaskAgent = TaskAgent(self, profile, session, save=True, path_policy=path_policy)
        with self._session_lock:
            existing: TaskAgent | None = self._agents.get(session.id)
            if existing is not None:
                agent.close()
                if path_policy is not None and not _same_path_policy(existing.path_policy, path_policy):
                    raise ValueError(f"会话 [{session_id}] 已加载且绑定了不同的 path_policy，禁止静默切换工作区")
                return existing
            if not self._session_store.contains(session_id):
                agent.close()
                return None
            self._agents[session.id] = agent
            return agent

    def get_all_agents(self) -> list[TaskAgent]:
        """获取所有智能体（按需物化全部未加载历史会话，保持向后兼容）。"""
        for sid in self._session_store.session_ids():
            self.get_agent(sid)
        with self._session_lock:
            return list(self._agents.values())

    def register_tool(self, tool: LocalTool | AgentTool) -> None:
        """注册本地工具或智能体工具，阻止与保留名或其他工具来源重名。"""
        with self._mcp_schema_lock:
            if isinstance(tool, LocalTool):
                self._check_tool_conflict(tool.name, source="local")
                self._local_manager.register_tool(tool)
                self._local_schemas[tool.name] = tool.get_schema()
            elif isinstance(tool, AgentTool):
                self._check_tool_conflict(tool.name, source="agent")
                existing_agent: AgentTool | None = self._agent_tools.get(tool.name)
                if existing_agent is not None and existing_agent is not tool:
                    raise ValueError(
                        f"智能体工具名称冲突: [{tool.name}] 已注册，不允许重复注册同名工具"
                    )
                self._agent_tools[tool.name] = tool

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[ToolSchema]:
        """获取所有工具的Schema"""
        with self._mcp_schema_lock:
            all_schemas: list[ToolSchema] = [
                *self._local_schemas.values(),
                *self._mcp_schemas.values(),
                *(t.get_schema() for t in self._agent_tools.values()),
            ]
        if tools is not None:
            return [s for s in all_schemas if s.name in tools]
        return all_schemas

    def list_models(self, gateway_name: str | None = None) -> list[ModelInfo]:
        """按网关查询并缓存可用模型列表（缺省或空串查询默认主网关）。"""
        resolved_name: str = self._resolve_gateway_name(gateway_name)
        cached: list[ModelInfo] | None = self._models_by_gateway.get(resolved_name)
        if cached:
            return list(cached)

        gateway: BaseGateway = self._gateways[resolved_name]
        try:
            models: list[ModelInfo] = list(gateway.list_models())
        except Exception as e:
            gateway.write_log(sanitize_diagnostic(f"查询模型列表失败: {e}"))
            return []

        if models:
            self._models_by_gateway[resolved_name] = models
        return list(models)

    def is_tool_concurrency_safe(self, tool_name: str) -> bool:
        """判断工具是否支持并发只读执行（仅已注册且声明 concurrency_safe=True 的本地工具返回 True）。"""
        if tool_name not in self._local_schemas:
            return False
        local_tool: LocalTool | None = self._local_manager.get_tool(tool_name)
        return local_tool is not None and local_tool.concurrency_safe

    def has_tool(self, tool_name: str) -> bool:
        """判断指定工具当前是否在引擎目录（含启用中的技能入口）中可用。"""
        if tool_name == SkillManager.TOOL_NAME:
            return self.get_skill_schema() is not None
        with self._mcp_schema_lock:
            return tool_name in self._local_schemas or tool_name in self._mcp_schemas or tool_name in self._agent_tools

    def _local_path_policy(self, *, path_policy: PathPolicy | None = None, spill_dir: Path | None = None) -> PathPolicy:
        """确定执行期生效的 PathPolicy（会话级 > 引擎默认 > 上下文绑定 > cwd），保护引擎 home_dir 并按需挂载 spill_dir。"""
        base: PathPolicy | None = path_policy or self.path_policy or get_active_path_policy()
        policy: PathPolicy = PathPolicy(cwd=Path.cwd(), home_dir=self.home_dir) if base is None else base.with_denied_root(self.home_dir)
        if spill_dir is not None and policy.spill_dir is None:
            policy = policy.with_spill_dir(spill_dir)
        return policy

    def execute_tool(self, tool_call: ToolCall, *, spill_dir: Path | None = None, path_policy: PathPolicy | None = None) -> ToolResult:
        """执行单个工具并返回结果，统一收口异常为 is_error=True 并按需仅对文本溢写。"""
        validated_policy: PathPolicy | None = validate_path_policy(path_policy)
        error_message: str | None = tool_call.parse_error or None
        result_content: str = ""
        result_attachments: list[Attachment] = []
        requested_spill: Path | None = spill_dir if spill_dir is not None else get_active_spill_dir()
        effective_spill: Path | None = requested_spill

        if error_message is None:
            try:
                local_policy: PathPolicy = self._local_path_policy(path_policy=validated_policy, spill_dir=requested_spill)
                effective_spill = local_policy.spill_dir

                mcp_schemas: dict[str, ToolSchema] = self._mcp_schemas
                if tool_call.name in self._local_schemas:
                    home_context = use_home_dir(self.home_dir) if self._explicit_home_dir else nullcontext()
                    with home_context, use_path_policy(local_policy), use_spill_dir(effective_spill):
                        raw_output: str | ToolOutput = self._local_manager.execute_tool(tool_call.name, tool_call.arguments)
                    if isinstance(raw_output, ToolOutput):
                        result_content, result_attachments = raw_output.content, list(raw_output.attachments)
                    else:
                        result_content = raw_output
                elif tool_call.name in mcp_schemas:
                    result_content = self._mcp_manager.execute_tool(tool_call.name, tool_call.arguments)
                elif tool_call.name in self._agent_tools:
                    agent_tool: AgentTool = self._agent_tools[tool_call.name]
                    prompt: Any = tool_call.arguments.get("prompt")
                    if not isinstance(prompt, str):
                        raise ToolError(f"工具 [{tool_call.name}] 缺少有效的字符串参数 prompt")
                    kwargs: dict[str, Any] = {"path_policy": validated_policy.with_spill_dir(None)} if validated_policy is not None else {}
                    result_content = agent_tool.execute(prompt, **kwargs)
                elif tool_call.name == SkillManager.TOOL_NAME:
                    skill_name: Any = tool_call.arguments.get("skill_name")
                    if not isinstance(skill_name, str):
                        raise ToolError("工具 [get_skill] 缺少有效的字符串参数 skill_name")
                    result_content = self._skill_manager.execute_tool(skill_name)
                else:
                    raise ToolError(f"工具 [{tool_call.name}] 未找到")
            except ToolError as exc:
                error_message = str(exc)
            except Exception as exc:
                error_message = f"工具 [{tool_call.name}] 执行失败: {type(exc).__name__}: {exc}"

        if error_message is not None:
            return ToolResult(id=tool_call.id, name=tool_call.name, content=sanitize_diagnostic(error_message), is_error=True)

        if effective_spill is not None:
            result_content = spill_tool_output(result_content, spill_dir=effective_spill, tool_name=tool_call.name)

        return ToolResult(id=tool_call.id, name=tool_call.name, content=result_content, is_error=False, attachments=result_attachments)

    def invoke(self, request: Request, *, gateway_name: str | None = None, path_policy: PathPolicy | None = None) -> Response:
        """按指定网关或默认主网关发起阻塞式对话，并在调用期间绑定生效 PathPolicy。"""
        gateway: BaseGateway = self.get_gateway(gateway_name)
        policy: PathPolicy = self._local_path_policy(path_policy=validate_path_policy(path_policy))
        with use_path_policy(policy):
            return gateway.invoke(request)

    def stream(self, request: Request, *, gateway_name: str | None = None, path_policy: PathPolicy | None = None) -> Generator[Delta]:
        """按指定网关或默认主网关发起流式对话，仅在推进或关闭底层流时绑定生效 PathPolicy。"""
        gateway: BaseGateway = self.get_gateway(gateway_name)
        policy: PathPolicy = self._local_path_policy(path_policy=validate_path_policy(path_policy))

        def _iter() -> Generator[Delta]:
            with use_path_policy(policy):
                inner: Iterator[Delta] = iter(gateway.stream(request))
            try:
                while True:
                    with use_path_policy(policy):
                        try:
                            delta: Delta = next(inner)
                        except StopIteration:
                            return
                    yield delta
            finally:
                close_fn: Any = getattr(inner, "close", None)
                if callable(close_fn):
                    with use_path_policy(policy):
                        close_fn()

        return _iter()
