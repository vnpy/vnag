"""智能体引擎：协调网关、工具、技能、配置与会话生命周期。"""

from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import nullcontext
import copy
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Self

from .agent import AgentTool, TaskAgent, ToolApproveCallback, _dispatching_call
from .gateway import BaseGateway, sanitize_diagnostic
from .interaction import AskHandler, ToolContext, active_tool_context, get_cancel_check, use_tool_context
from .local import RESERVED_TOOL_NAMES, LocalManager, LocalTool
from .mcp import McpManager, McpServerConfig
from .object import (
    Attachment, Delta, ModelInfo, Profile, Request, Response, Session, SessionMeta,
    SubagentProgressCallback, ToolCall, ToolError, ToolOutput, ToolResult, ToolSchema,
)
from .policy import PathPolicy, get_active_path_policy, use_path_policy, validate_path_policy
from .profile import (
    BUILTIN_PROFILES, LEGACY_DELEGATION_TOOLS, LEGACY_PROFILES,
    agentic_profile, background_profile, default_profile as default_profile, is_builtin_profile,
)
from .skill import SkillManager
from .spill import get_active_spill_dir, spill_tool_output, use_spill_dir
from .storage import (
    SESSION_INDEX_FILENAME as SESSION_INDEX_FILENAME,
    SessionIndexStore,
    session_to_meta,
    validate_profile_name,
)
from .tools.helpers.task_manager import TaskManager as TaskManager, TaskReport as TaskReport
from .tools.subagent_tools import TASK_TOOLS, delegate, submit_background
from .tracer import remove_file_sink
from .utility import resolve_home_dir, use_home_dir, write_text_atomic


class AgentEngine:
    """
    智能体运行时引擎：统一协调多网关注册、工具目录（本地/MCP/技能）、
    Profile 与会话存储，并负责创建、路由与调度 TaskAgent。
    """

    def __init__(
        self,
        gateway: BaseGateway,
        *,
        gateway_name: str | None = None,
        home_dir: str | Path | None = None,
        path_policy: PathPolicy | None = None,
        mcp_configs: Mapping[str, McpServerConfig] | None = None,
        task_manager: TaskManager | None = None,
    ) -> None:
        """注册主网关并配置隔离路径。显式传入的后台任务管理器由引擎负责关闭。"""
        _validate_gateway_instance(gateway)
        validate_path_policy(path_policy)

        # 多网关注册表与默认主网关
        self._default_gateway_name: str = (
            _validate_gateway_name(gateway_name)
            if gateway_name is not None
            else _default_gateway_name(gateway)
        )
        self._gateways: dict[str, BaseGateway] = {self._default_gateway_name: gateway}

        # 隔离运行目录与路径边界策略
        self.home_dir: Path = resolve_home_dir(home_dir)
        self.profile_dir: Path = self.home_dir / "profile"
        self.session_dir: Path = self.home_dir / "session"
        self.log_dir: Path = self.home_dir / "log"
        self._explicit_home_dir: bool = home_dir is not None
        self.path_policy: PathPolicy | None = path_policy

        # 显式传入 home_dir 时，全部子管理器目录统一收口到该路径；
        # 未传入时保持旧版探测规则（tools/ 与 skills/ 位于工作目录）。
        tools_dir: Path | None = self.home_dir / "tools" if self._explicit_home_dir else None
        skills_dir: Path | None = self.home_dir / "skills" if self._explicit_home_dir else None

        self._local_manager: LocalManager = LocalManager(tools_dir=tools_dir)
        self.task_manager: TaskManager | None = task_manager
        if task_manager is not None:
            for control in TASK_TOOLS:
                self._local_manager.register_tool(control)
        self._mcp_manager: McpManager = McpManager(home_dir=self.home_dir, configs=mcp_configs)
        self._skill_manager: SkillManager = SkillManager(skills_dir=skills_dir)

        # 工具 Schema、配置与会话缓存
        self._local_schemas: dict[str, ToolSchema] = {}
        self._mcp_schemas: dict[str, ToolSchema] = {}

        self._builtin_profiles: dict[str, Profile] = {profile.name: profile for profile in BUILTIN_PROFILES}
        if task_manager is not None:
            self._builtin_profiles[agentic_profile.name] = background_profile
        self._profiles: dict[str, Profile] = {}
        self._agents: dict[str, TaskAgent] = {}
        self._models_by_gateway: dict[str, list[ModelInfo]] = {}

        self._session_id_lock: threading.Lock = threading.Lock()  # 保护 _session_seq 递增；锁序严格先于 _session_lock
        self._session_lock: threading.RLock = threading.RLock()  # 保护 _agents 与会话索引；RLock 允许与 _session_store 共用重入
        self._session_store: SessionIndexStore = SessionIndexStore(self.session_dir, lock=self._session_lock)
        self._mcp_schema_lock: threading.Lock = threading.Lock()  # 串行化本地注册与 MCP 目录换表
        self._session_seq: int = 0  # 免注册临时会话进程内自增序号（受 _session_id_lock 保护）

    # --- 多网关注册与模型发现 ---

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

    def add_gateway(self, name: str, gateway: BaseGateway) -> None:
        """向引擎注册额外网关；名称非法、类型不符或重名时抛出异常。"""
        valid_name: str = _validate_gateway_name(name)
        _validate_gateway_instance(gateway)
        if valid_name in self._gateways:
            raise ValueError(f"网关 [{valid_name}] 已注册")
        self._gateways[valid_name] = gateway

    def get_gateway(self, name: str | None = None) -> BaseGateway:
        """按名称获取已注册网关（缺省或空串返回默认主网关），未注册时抛出 ValueError。"""
        return self._gateways[self._resolve_gateway_name(name)]

    def list_gateways(self) -> list[str]:
        """按注册顺序列出全部已注册网关名称（默认主网关位于首位）。"""
        return list(self._gateways.keys())

    def list_models(self, gateway_name: str | None = None) -> list[ModelInfo]:
        """按网关查询并缓存可用模型列表（缺省或空串查询默认主网关）。"""
        resolved_name: str = self._resolve_gateway_name(gateway_name)
        cached: list[ModelInfo] | None = self._models_by_gateway.get(resolved_name)
        if cached:
            return list(cached)

        gateway: BaseGateway = self._gateways[resolved_name]
        try:
            models: list[ModelInfo] = list(gateway.list_models())
        except Exception as exc:
            gateway.write_log(sanitize_diagnostic(f"查询模型列表失败: {exc}"))
            return []

        if models:
            self._models_by_gateway[resolved_name] = models
        return list(models)

    def get_cached_models(self, gateway_name: str | None = None) -> list[ModelInfo] | None:
        """返回指定网关已缓存的模型列表副本（零网络）；未缓存或未注册时返回 None。"""
        resolved_name: str = gateway_name or self._default_gateway_name
        cached: list[ModelInfo] | None = self._models_by_gateway.get(resolved_name)
        return list(cached) if cached else None

    # --- 引擎初始化、工具目录与显式刷新 ---

    def init(self) -> None:
        """初始化引擎：依次加载本地工具、MCP 工具、技能目录、配置预设与会话索引。"""
        self._load_local_schemas()
        self._load_mcp_schemas()
        self._skill_manager.load_skills()
        self._load_profiles()
        self._load_agents()

    def close(self) -> None:
        """先取消并等待后台任务退出，再幂等释放会话和 MCP 资源。"""
        if self.task_manager is not None:
            self.task_manager.close()
        with self._session_lock:
            agents: list[TaskAgent] = list(self._agents.values())
        for agent in agents:
            agent.close()
        self._mcp_manager.close()

    def get_local_schemas(self) -> dict[str, ToolSchema]:
        """获取本地工具的 Schema 映射。"""
        return self._local_schemas

    def get_mcp_schemas(self) -> dict[str, ToolSchema]:
        """获取 MCP 工具的 Schema 浅拷贝快照。"""
        with self._mcp_schema_lock:
            return dict(self._mcp_schemas)

    def get_skill_catalog(self) -> str:
        """获取技能目录文本（Level 1 元数据）。"""
        return self._skill_manager.get_skill_catalog()

    def get_skill_schema(self, *, known_descriptions: Mapping[str, str] | None = None) -> ToolSchema | None:
        """获取 get_skill 工具的 Schema；传入会话已知目录时仅补充新增或简介变更的技能。"""
        return self._skill_manager.get_tool_schema(known_descriptions=known_descriptions)

    def reload_skills(self) -> list[str]:
        """显式原子重建技能缓存，下一轮开始生效，不影响在途轮次工具表。"""
        return self._skill_manager.reload()

    def reconnect_mcp_server(self, name: str, *, timeout: float | None = None) -> list[ToolSchema]:
        """重连单个 MCP 服务并在切换连接前校验跨源冲突后原子发布；失败保持旧连接与旧工具表不变。"""
        return self._mcp_manager.reconnect_server(
            name,
            timeout=timeout,
            validate_schemas=self._validate_mcp_schemas,
            on_commit=self._apply_mcp_schemas,
        )

    def with_mcp(self, manager: McpManager) -> Self:
        """派生共享网关、配置与会话索引、但绑定独立 MCP 管理器与工具目录的轻量引擎视图。"""
        # 独立目录避免后续注册覆盖另一个视图的同名 MCP 工具。
        with self._mcp_schema_lock:
            view: Self = copy.copy(self)
            view._local_manager = copy.copy(self._local_manager)
            view._local_manager.tools = self._local_manager.tools.copy()
            view._local_schemas = self._local_schemas.copy()
        view._mcp_manager = manager
        view._mcp_schema_lock = threading.Lock()
        view._mcp_schemas = {}
        view._load_mcp_schemas()
        return view

    def register_tool(self, tool: LocalTool) -> None:
        """注册本地工具或智能体工具，阻止与保留名或其他工具来源重名。"""
        with self._mcp_schema_lock:
            if isinstance(tool, AgentTool) and tool.engine._gateways is not self._gateways:
                raise ValueError(f"智能体工具 [{tool.name}] 已绑定其他引擎")
            self._check_tool_conflict(tool.name, source="local")
            self._local_manager.register_tool(tool)
            self._local_schemas[tool.name] = tool.get_schema()

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[ToolSchema]:
        """按实际授权名列出本地工具、MCP 和固定角色，模型目录由 TaskAgent 统一生成。"""
        schemas: list[ToolSchema] = []
        roles: list[ToolSchema] = []
        with self._mcp_schema_lock:
            for name, schema in self._local_schemas.items():
                target = roles if isinstance(self._local_manager.get_tool(name), AgentTool) else schemas
                target.append(schema)
            schemas.extend(self._mcp_schemas.values())

        # 保持模型请求的稳定前缀，固定角色按名称排在 MCP 之后。
        schemas.extend(sorted(roles, key=lambda schema: schema.name))
        if tools is None:
            return schemas

        allowed = set(tools)
        missing = allowed.intersection(LEGACY_DELEGATION_TOOLS).difference(schema.name for schema in schemas)
        if missing:
            hints = [f"[{name}] 未注册，请检查是否应授权 {LEGACY_DELEGATION_TOOLS[name]}" for name in sorted(missing)]
            raise ValueError("请更新 Profile，工具 " + "。".join(hints))

        return [schema for schema in schemas if schema.name in allowed]

    def get_local_tool(self, name: str) -> LocalTool | None:
        """返回当前目录中已注册的本地工具，供调度与授权分别查询。"""
        return self._local_manager.get_tool(name) if name in self._local_schemas else None

    def is_tool_concurrency_safe(self, tool_name: str) -> bool:
        """判断本地工具是否允许并发执行，固定角色始终独占一个执行组。"""
        local = self.get_local_tool(tool_name)
        return local is not None and not isinstance(local, AgentTool) and local.concurrency_safe

    def has_tool(self, tool_name: str) -> bool:
        """判断指定工具当前是否在引擎目录（含启用中的技能入口）中可用。"""
        if tool_name == SkillManager.TOOL_NAME:
            return self.get_skill_schema() is not None
        with self._mcp_schema_lock:
            return tool_name in self._local_schemas or tool_name in self._mcp_schemas

    # --- Profile 配置管理 ---

    def add_profile(self, profile: Profile) -> bool:
        """新增智能体配置并持久化；同名配置已存在时返回 False。"""
        if profile.name in self._profiles:
            return False
        self._save_profile(profile)
        self._profiles[profile.name] = profile
        return True

    def update_profile(self, profile: Profile) -> bool:
        """更新已有智能体配置并持久化；配置不存在时返回 False。"""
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
        builtin: Profile | None = self._builtin_profiles.get(name)
        if builtin is not None:
            self._profiles[name] = builtin
            return True

        self._profiles.pop(name)
        if name not in LEGACY_PROFILES:
            self._session_store.hide_profile(name)
        return True

    def get_profile(self, name: str) -> Profile | None:
        """按名称获取智能体配置，未被用户覆盖的旧名称仍按原权限解析。"""
        return self._profiles.get(name) or LEGACY_PROFILES.get(name)

    def get_all_profiles(self) -> list[Profile]:
        """获取全部已加载智能体配置列表。"""
        return list(self._profiles.values())

    # --- 会话生命周期 ---

    def create_agent(
        self,
        profile: Profile,
        save: bool = False,
        *,
        gateway_name: str | None = None,
        approve: ToolApproveCallback | None = None,
        ask_handler: AskHandler | None = None,
        on_subagent_progress: SubagentProgressCallback | None = None,
        path_policy: PathPolicy | None = None,
        register: bool = True,
    ) -> TaskAgent:
        """创建会话，可绑定网关、审批、提问和子会话进度回调，register=False 时免常驻注册。"""
        validate_path_policy(path_policy)
        target_gateway: str = gateway_name or ""
        if target_gateway:
            self.get_gateway(target_gateway)

        session_id: str = self._generate_session_id(unique_suffix=not register)
        if not register:
            self._session_store.mark_ephemeral(session_id)  # 阻止免注册临时会话落入持久化索引

        session: Session = Session(id=session_id, profile=profile.name, name="默认会话", gateway_name=target_gateway)
        try:
            agent: TaskAgent = TaskAgent(
                self, profile, session, save=save,
                approve=approve, ask_handler=ask_handler, path_policy=path_policy,
                on_subagent_progress=on_subagent_progress,
            )
        except BaseException:
            if not register:
                self._session_store.clear_ephemeral(session_id)
            raise

        if register:
            self._register_agent(agent)
        return agent

    def fork_agent(
        self,
        session_id: str,
        *,
        message_count: int | None = None,
        name: str | None = None,
        save: bool | None = None,
        path_policy: PathPolicy | None = None,
    ) -> TaskAgent:
        """从指定会话的平衡前缀分叉创建新的智能体并注册到引擎。"""
        parent: TaskAgent | None = self.get_agent(session_id)
        if parent is None:
            raise ValueError(f"会话 [{session_id}] 不存在")
        return parent.fork(message_count=message_count, name=name, save=save, path_policy=path_policy)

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

    def release_agent(self, session_id: str, *, disable_save: bool = False) -> bool:
        """仅从内存活跃表卸载指定智能体并释放日志句柄，保留磁盘持久化会话文件。"""
        with self._session_lock:
            agent: TaskAgent | None = self._agents.pop(session_id, None)
            if agent is not None and disable_save:
                agent.save = False
        if agent is None:
            return False
        agent.close()
        return True

    def sync_sessions(self) -> None:
        """重新校准磁盘会话元数据索引，使多进程并发写入的新会话立即可见。"""
        self._load_agents()

    def list_persisted_sessions(self, *, sync: bool = False) -> list[tuple[SessionMeta, int]]:
        """返回已持久化到磁盘的可见会话 `(SessionMeta, mtime_ns)` 列表（排除未落盘内存会话）。"""
        if sync:
            self.sync_sessions()
        return sorted(
            self._session_store.snapshot_entries(),
            key=lambda item: (item[1], item[0].id),
            reverse=True,
        )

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
            for session_id, agent in self._agents.items():
                merged[session_id] = session_to_meta(agent.session)
        return sorted(merged.values(), key=lambda meta: meta.id, reverse=True)

    def get_agent(self, session_id: str, *, path_policy: PathPolicy | None = None) -> TaskAgent | None:
        """获取智能体；冷加载时绑定 path_policy，缓存命中且显式策略冲突时显式抛 ValueError。"""
        validate_path_policy(path_policy)
        with self._session_lock:
            cached: TaskAgent | None = self._agents.get(session_id)
            if cached is not None:
                _check_policy_compatible(session_id, cached, path_policy)
                return cached

        # 磁盘反序列化放在锁外执行，避免大历史加载阻塞其他会话的并发索引访问
        loaded: tuple[Session, Profile] | None = self._session_store.load_session(
            session_id, profiles=LEGACY_PROFILES | self._profiles, warn=self.gateway.write_log
        )
        if loaded is None:
            return None

        session, profile = loaded
        agent: TaskAgent = TaskAgent(self, profile, session, save=True, path_policy=path_policy)
        with self._session_lock:
            existing: TaskAgent | None = self._agents.get(session.id)
            if existing is not None:
                # 并发加载命中已有实例时直接丢弃临时对象，避免误关已有实例的日志句柄
                _check_policy_compatible(session_id, existing, path_policy)
                return existing
            # 复查索引确认加载期间未被 delete_agent 删除，防删后回填僵尸实例
            if self._session_store.contains(session_id):
                self._agents[session.id] = agent
                return agent

        agent.close()
        return None

    def get_all_agents(self) -> list[TaskAgent]:
        """获取所有智能体（按需物化全部未加载历史会话，保持向后兼容）。"""
        for session_id in self._session_store.session_ids():
            self.get_agent(session_id)
        with self._session_lock:
            return list(self._agents.values())

    # --- 工具执行与模型推理 ---

    def execute_tool(
        self,
        tool_call: ToolCall,
        *,
        spill_dir: Path | None = None,
        path_policy: PathPolicy | None = None,
    ) -> ToolResult:
        """执行单个工具并返回结果，统一收口异常为 is_error=True 并按需仅对文本溢写。"""
        validated_policy: PathPolicy | None = validate_path_policy(path_policy)
        requested_spill = spill_dir if spill_dir is not None else get_active_spill_dir()
        attachments: list[Attachment] = []

        try:
            if tool_call.parse_error:
                raise ToolError(tool_call.parse_error)

            policy = self._local_path_policy(path_policy=validated_policy, spill_dir=requested_spill)
            # MCP 重连整表替换。本次只查看同一版目录，执行期间不持锁。
            mcp_schemas = self._mcp_schemas
            if tool_call.name in self._local_schemas:
                content = self._execute_local_tool(tool_call, policy, explicit_policy=validated_policy)
                if isinstance(content, ToolOutput):
                    attachments, content = list(content.attachments), content.content

            elif tool_call.name in mcp_schemas:
                if type(self._mcp_manager).execute_tool is McpManager.execute_tool:
                    content = self._mcp_manager.execute_tool(
                        tool_call.name, tool_call.arguments, exact_only=True, cancel_check=get_cancel_check()
                    )
                else:
                    content = self._mcp_manager.execute_tool(tool_call.name, tool_call.arguments)

            elif tool_call.name == SkillManager.TOOL_NAME:
                skill_name = tool_call.arguments.get("skill_name")
                if not isinstance(skill_name, str):
                    raise ToolError("工具 [get_skill] 缺少有效的字符串参数 skill_name")

                content = self._skill_manager.execute_tool(skill_name)
            else:
                raise ToolError(f"工具 [{tool_call.name}] 未找到")
        except ToolError as exc:
            error_message = str(exc)
        except Exception as exc:
            error_message = f"工具 [{tool_call.name}] 执行失败: {type(exc).__name__}: {exc}"
        else:
            # 仅溢写成功结果的文本。附件保留原始结构，溢写异常仍由调用方处理。
            if policy.spill_dir is not None:
                content = spill_tool_output(content, spill_dir=policy.spill_dir, tool_name=tool_call.name)
            return ToolResult(id=tool_call.id, name=tool_call.name, content=content, is_error=False, attachments=attachments)

        return ToolResult(id=tool_call.id, name=tool_call.name, content=sanitize_diagnostic(error_message), is_error=True)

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
                    # 推进底层生成器期间绑定路径策略，在 yield 前退出，避免把策略泄露给上层消费逻辑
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

    # --- 内部加载、持久化与锁内辅助 ---

    def _execute_local_tool(
        self, call: ToolCall, policy: PathPolicy, *, explicit_policy: PathPolicy | None,
    ) -> str | ToolOutput:
        """复核本地绑定，并将显式策略与包含本会话溢写目录的执行策略分开传递。"""
        # 本地工具注册后不能换绑。在选定本地分支后核对，避免新工具接手旧 MCP 调用。
        turn = active_tool_context.get()
        if (
            _dispatching_call.get() is call and turn and turn.engine is self
            and turn.permits and not turn.permits(call.name)
        ):
            raise ToolError(f"工具 [{call.name}] 当前已不可用或未被授权")

        context = ToolContext(self, explicit_policy, get_cancel_check())
        with (
            use_home_dir(self.home_dir) if self._explicit_home_dir else nullcontext(),
            use_path_policy(policy), use_spill_dir(policy.spill_dir), use_tool_context(context),
        ):
            if _dispatching_call.get() is call and call.arguments.get("background") is True:
                local = self.get_local_tool(call.name)
                if local is delegate or isinstance(local, AgentTool):
                    return submit_background(call, policy, role=local if isinstance(local, AgentTool) else None)
            return self._local_manager.execute_tool(call.name, call.arguments)

    def _resolve_gateway_name(self, name: str | None) -> str:
        """将空串或 None 解析为默认主网关名，否则校验指定网关已注册。"""
        if not name:
            return self._default_gateway_name
        if name not in self._gateways:
            raise ValueError(f"网关 [{name}] 未注册")
        return name

    def _check_tool_conflict(self, name: str, *, source: str) -> None:
        """校验工具名未与保留工具名或其他工具来源重名。"""
        if name in RESERVED_TOOL_NAMES:
            raise ValueError(f"工具名称冲突: [{name}] 为引擎内置保留工具名，不允许由 {source} 占用")
        if source != "local" and (name in self._local_schemas or self._local_manager.get_tool(name) is not None):
            raise ValueError(f"工具名称冲突: [{name}] 已被本地工具占用，不允许由 {source} 重复注册")
        if source != "mcp" and name in self._mcp_schemas:
            raise ValueError(f"工具名称冲突: [{name}] 已被 MCP 工具占用，不允许由 {source} 重复注册")

    def _load_local_schemas(self) -> None:
        """加载本地工具并校验不与保留名或其他来源重名。"""
        with self._mcp_schema_lock:
            loaded: dict[str, ToolSchema] = {}
            for schema in self._local_manager.list_tools():
                self._check_tool_conflict(schema.name, source="local")
                loaded[schema.name] = schema
            self._local_schemas = loaded

    def _build_mcp_schema_map_locked(self, raw_schemas: Sequence[ToolSchema]) -> dict[str, ToolSchema]:
        """在已持 `_mcp_schema_lock` 状态下校验候选 MCP 目录无跨源与重复冲突，返回新映射。"""
        loaded: dict[str, ToolSchema] = {}
        for schema in raw_schemas:
            self._check_tool_conflict(schema.name, source="mcp")
            if schema.name in loaded:
                raise ValueError(f"工具名称冲突: MCP 工具 [{schema.name}] 存在重复定义")
            loaded[schema.name] = schema
        return loaded

    def _validate_mcp_schemas(self, raw_schemas: Sequence[ToolSchema]) -> None:
        """只读校验候选 MCP 工具目录无跨源与重复冲突，不修改引擎当前工具表。"""
        with self._mcp_schema_lock:
            self._build_mcp_schema_map_locked(raw_schemas)

    def _apply_mcp_schemas(self, raw_schemas: Sequence[ToolSchema]) -> None:
        """原子校验并替换引擎 MCP 工具 Schema 目录，发现跨来源或保留名冲突时显式拒载。"""
        with self._mcp_schema_lock:
            self._mcp_schemas = self._build_mcp_schema_map_locked(raw_schemas)

    def _load_mcp_schemas(self) -> None:
        """从 MCP 管理器加载并原子替换引擎 MCP 工具 Schema 目录。"""
        self._apply_mcp_schemas(self._mcp_manager.list_tools())

    def _load_profiles(self) -> None:
        """加载智能体配置（先注册内置预设，再加载用户磁盘配置以允许同名覆盖）。"""
        self._profiles.update(self._builtin_profiles)

        if not self.profile_dir.is_dir():
            return

        for file_path in sorted(self.profile_dir.glob("*.json")):
            profile: Profile = Profile.model_validate_json(file_path.read_bytes())
            # 旧白名单中的同名授权不能转交给新注册工具或新的内置委派入口。
            if "tool_contract" not in profile.model_fields_set:
                stale = set(profile.tools).intersection({*LEGACY_DELEGATION_TOOLS, "delegate"})
                if stale:
                    profile.tools = [name for name in profile.tools if name not in stale]
                    self.gateway.write_log(sanitize_diagnostic(
                        f"Profile [{profile.name}] 已忽略旧工具 {', '.join(sorted(stale))}，请重新授权",
                    ))
            self._profiles[profile.name] = profile

    def _profile_path(self, name: str) -> Path:
        """校验配置名称并返回对应的 JSON 持久化路径。"""
        return self.profile_dir / f"{validate_profile_name(name)}.json"

    def _save_profile(self, profile: Profile) -> None:
        """原子保存智能体配置到 JSON 文件。"""
        write_text_atomic(self._profile_path(profile.name), profile.model_dump_json(indent=4))

    def _save_agent_session(self, agent: TaskAgent) -> None:
        """在引擎会话锁内原子保存单个智能体会话并增量同步索引。"""
        self._session_store.save_agent_session(agent, write_fn=write_text_atomic)

    def _register_agent(self, agent: TaskAgent) -> None:
        """持锁将智能体实例登记到引擎活跃会话表。"""
        with self._session_lock:
            self._session_store.clear_ephemeral(agent.session.id)
            self._agents[agent.session.id] = agent

    def _clear_ephemeral_session(self, session_id: str) -> None:
        """清除指定免注册临时会话的隔离标记。"""
        self._session_store.clear_ephemeral(session_id)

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

    def _load_agents(self) -> None:
        """校准会话元数据索引而不预解析全部历史正文，跳过孤儿或损坏会话。"""
        self._session_store.sync(LEGACY_PROFILES | self._profiles, warn=self.gateway.write_log)

    def _session_id_exists(self, candidate: str) -> bool:
        """检查候选会话编号是否已被活跃实例、索引或磁盘文件占用。"""
        with self._session_lock:
            if candidate in self._agents or self._session_store.contains(candidate):
                return True
        return (self.session_dir / f"{candidate}.json").exists()

    def _local_path_policy(self, *, path_policy: PathPolicy | None = None, spill_dir: Path | None = None) -> PathPolicy:
        """确定执行期生效的 PathPolicy（会话级 > 引擎默认 > 上下文绑定 > cwd），保护引擎 home_dir 并按需挂载 spill_dir。"""
        base: PathPolicy | None = path_policy or self.path_policy or get_active_path_policy()
        policy: PathPolicy = PathPolicy(cwd=Path.cwd(), home_dir=self.home_dir) if base is None else base.with_denied_root(self.home_dir)
        if spill_dir is not None and policy.spill_dir is None:  # 仅在策略尚未绑定溢写目录时补充挂载，不覆写已有边界
            policy = policy.with_spill_dir(spill_dir)
        return policy


# --- 模块级校验与策略辅助 ---


def _validate_gateway_instance(gateway: BaseGateway) -> BaseGateway:
    """校验传入对象为 BaseGateway 实例。"""
    if not isinstance(gateway, BaseGateway):
        raise TypeError(f"gateway 必须为 BaseGateway 实例，实际为 {type(gateway).__name__}")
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


def _check_policy_compatible(session_id: str, agent: TaskAgent, path_policy: PathPolicy | None) -> None:
    """校验已加载会话绑定的 PathPolicy 与调用方显式请求的策略一致。"""
    if path_policy is not None and not _same_path_policy(agent.path_policy, path_policy):
        raise ValueError(f"会话 [{session_id}] 已加载且绑定了不同的 path_policy，禁止静默切换工作区")
