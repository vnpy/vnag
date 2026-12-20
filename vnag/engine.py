"""智能体引擎：协调网关、工具、技能、配置与会话生命周期。"""

from contextlib import nullcontext
import json
import os
from pathlib import Path
from collections.abc import Generator
from datetime import datetime
import threading
from typing import Any

from .gateway import BaseGateway, sanitize_diagnostic
from .object import (
    Request,
    Delta,
    ToolCall,
    ToolError,
    ToolResult,
    ToolSchema,
    Session,
    ModelInfo,
)
from .mcp import McpManager
from .local import LocalManager, LocalTool
from .agent import AgentTool, Profile, TaskAgent, ToolApproveCallback
from .path_policy import PathPolicy, get_active_path_policy, use_path_policy
from .skill import SkillManager
from .tools.spill import get_active_spill_dir, spill_tool_output, use_spill_dir
from .tracer import remove_file_sink
from .utility import resolve_home_dir, use_home_dir, write_json_atomic


# 默认智能体配置
default_profile: Profile = Profile(
    name="聊天助手",
    prompt="你是一个乐于助人的聊天助手，请根据用户的问题回答。",
    tools=[]
)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_ILLEGAL_NAME_CHARS: frozenset[str] = frozenset('<>:"/\\|?*')


def _validate_profile_name(name: str) -> str:
    """校验 Profile 名称为单一合法文件名，防路径穿越与 Windows 保留设备名。"""
    if not name or not name.strip():
        raise ValueError("Profile 名称不能为空")
    if name != name.strip() or name.endswith(".") or name in (".", ".."):
        raise ValueError(f"Profile 名称不合法: {name!r}")
    if any(ord(ch) < 32 or ch in _ILLEGAL_NAME_CHARS for ch in name):
        raise ValueError(f"Profile 名称包含非法路径字符: {name!r}")

    stem: str = name.split(".", 1)[0].upper()
    if os.path.isreserved(name) or stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Profile 名称不能使用系统保留设备名: {name!r}")
    return name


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


def _resolve_default_gateway_name(gateway: BaseGateway) -> str:
    """推导主网关在注册表中的默认名称，全部缺失时回退为 'default'。"""
    for attr in ("gateway_name", "default_name"):
        raw_name: object = getattr(gateway, attr, "")
        if isinstance(raw_name, str) and raw_name.strip():
            return raw_name.strip()
    return "default"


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
        if path_policy is not None and not isinstance(path_policy, PathPolicy):
            raise TypeError(
                f"path_policy 必须为 PathPolicy 实例，实际为 {type(path_policy).__name__}"
            )

        self._default_gateway_name: str = (
            _validate_gateway_name(gateway_name)
            if gateway_name is not None
            else _resolve_default_gateway_name(gateway)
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

    def _load_local_schemas(self) -> None:
        """加载本地工具"""
        for schema in self._local_manager.list_tools():
            self._local_schemas[schema.name] = schema

    def _load_mcp_schemas(self) -> None:
        """加载MCP工具"""
        for schema in self._mcp_manager.list_tools():
            self._mcp_schemas[schema.name] = schema

    def _load_profiles(self) -> None:
        """加载智能体配置"""
        # 添加默认智能体配置
        self._profiles[default_profile.name] = default_profile

        if not self.profile_dir.is_dir():
            return

        # 加载用户自定义配置
        for file_path in self.profile_dir.glob("*.json"):
            with open(file_path, encoding="UTF-8") as f:
                data: dict = json.load(f)
                profile: Profile = Profile.model_validate(data)
                self._profiles[profile.name] = profile

    def _profile_path(self, name: str) -> Path:
        """校验配置名称并返回对应的 JSON 持久化路径。"""
        safe_name: str = _validate_profile_name(name)
        return self.profile_dir.joinpath(f"{safe_name}.json")

    def _save_profile(self, profile: Profile) -> None:
        """原子保存智能体配置到 JSON 文件。"""
        profile_path: Path = self._profile_path(profile.name)
        write_json_atomic(profile_path, profile.model_dump())

    def _load_agents(self) -> None:
        """从JSON文件加载所有智能体"""
        if not self.session_dir.is_dir():
            return

        for file_path in self.session_dir.glob("*.json"):
            with open(file_path, encoding="UTF-8") as f:
                data: dict = json.load(f)
                session: Session = Session.model_validate(data)
                profile: Profile = self._profiles[session.profile]
                agent: TaskAgent = TaskAgent(self, profile, session, save=True)
                self._agents[session.id] = agent

    def get_local_schemas(self) -> dict[str, ToolSchema]:
        """获取本地工具的Schema"""
        return self._local_schemas

    def get_mcp_schemas(self) -> dict[str, ToolSchema]:
        """获取MCP工具的Schema"""
        return self._mcp_schemas

    def get_skill_catalog(self) -> str:
        """获取技能目录文本（Level 1 元数据）"""
        return self._skill_manager.get_skill_catalog()

    def get_skill_schema(self) -> ToolSchema | None:
        """获取 get_skill 工具的 Schema"""
        return self._skill_manager.get_tool_schema()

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
        """删除智能体配置"""
        if name not in self._profiles:
            return False

        profile_path: Path = self._profile_path(name)
        self._profiles.pop(name)
        profile_path.unlink(missing_ok=True)

        return True

    def get_profile(self, name: str) -> Profile | None:
        """获取智能体配置"""
        return self._profiles.get(name)

    def get_all_profiles(self) -> list[Profile]:
        """获取所有智能体配置"""
        return list(self._profiles.values())

    def _generate_session_id(self, *, unique_suffix: bool = False) -> str:
        """线程安全生成进程内单调唯一且不与磁盘会话冲突的会话编号。"""
        with self._session_id_lock:
            base: str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if unique_suffix:
                while True:
                    self._session_seq += 1
                    candidate: str = f"{base}_sub{self._session_seq}"
                    if (
                        candidate not in self._agents
                        and not self.session_dir.joinpath(f"{candidate}.json").exists()
                    ):
                        return candidate

            candidate = base
            suffix: int = 1
            while (
                candidate in self._agents
                or self.session_dir.joinpath(f"{candidate}.json").exists()
            ):
                candidate = f"{base}_{suffix}"
                suffix += 1
            return candidate

    def create_agent(
        self,
        profile: Profile,
        save: bool = False,
        *,
        gateway_name: str | None = None,
        approve: ToolApproveCallback | None = None,
        register: bool = True,
    ) -> TaskAgent:
        """新建智能体；可通过 gateway_name 路由、approve 审批、register=False 避免临时子代理常驻注册。"""
        target_gateway: str = gateway_name or ""
        if target_gateway:
            self.get_gateway(target_gateway)

        session_id: str = self._generate_session_id(unique_suffix=not register)

        session: Session = Session(
            id=session_id,
            profile=profile.name,
            name="默认会话",
            gateway_name=target_gateway,
        )
        agent: TaskAgent = TaskAgent(
            self,
            profile,
            session,
            save=save,
            approve=approve,
        )
        if register:
            self._agents[session.id] = agent
        return agent

    def fork_agent(
        self,
        session_id: str,
        *,
        message_count: int | None = None,
        name: str | None = None,
        save: bool | None = None,
    ) -> TaskAgent:
        """从指定会话的平衡前缀分叉创建新的智能体并注册到引擎。"""
        parent: TaskAgent | None = self.get_agent(session_id)
        if parent is None:
            raise ValueError(f"会话 [{session_id}] 不存在")

        return parent.fork(
            message_count=message_count,
            name=name,
            save=save,
        )

    def delete_agent(self, session_id: str) -> bool:
        """删除智能体并释放其文件日志 sink 与持久化会话文件。"""
        if session_id not in self._agents:
            return False

        self._agents.pop(session_id)
        remove_file_sink(session_id, log_dir=self.log_dir)

        session_path: Path = self.session_dir.joinpath(f"{session_id}.json")
        session_path.unlink(missing_ok=True)

        return True

    def get_agent(self, session_id: str) -> TaskAgent | None:
        """获取智能体"""
        return self._agents.get(session_id)

    def get_all_agents(self) -> list[TaskAgent]:
        """获取所有智能体"""
        return list(self._agents.values())

    def register_tool(self, tool: LocalTool | AgentTool) -> None:
        """注册工具"""
        if isinstance(tool, LocalTool):
            self._local_manager.register_tool(tool)
            self._local_schemas[tool.name] = tool.get_schema()
        elif isinstance(tool, AgentTool):
            self._agent_tools[tool.name] = tool

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[ToolSchema]:
        """获取所有工具的Schema"""
        local_schemas: list[ToolSchema] = list(self._local_schemas.values())
        mcp_schemas: list[ToolSchema] = list(self._mcp_schemas.values())
        agent_schemas: list[ToolSchema] = [t.get_schema() for t in self._agent_tools.values()]
        all_schemas: list[ToolSchema] = local_schemas + mcp_schemas + agent_schemas

        if tools is not None:
            tool_schemas: list[ToolSchema] = []
            for schema in all_schemas:
                if schema.name in tools:
                    tool_schemas.append(schema)
            return tool_schemas
        else:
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

    def _get_local_path_policy(
        self,
        *,
        spill_dir: Path | None = None,
    ) -> PathPolicy:
        """确定本地工具执行期生效的 PathPolicy，保护引擎 home_dir 并按需挂载会话 spill_dir。"""
        base: PathPolicy | None = (
            self.path_policy
            if self.path_policy is not None
            else get_active_path_policy()
        )
        policy: PathPolicy = (
            PathPolicy(cwd=Path.cwd(), home_dir=self.home_dir)
            if base is None
            else base.with_denied_root(self.home_dir)
        )
        if spill_dir is not None and policy.spill_dir is None:
            policy = policy.with_spill_dir(spill_dir)
        return policy

    def execute_tool(
        self,
        tool_call: ToolCall,
        *,
        spill_dir: Path | None = None,
    ) -> ToolResult:
        """执行单个工具并返回结果，统一收口异常为 is_error=True 并按需溢写超长输出。"""
        error_message: str | None = tool_call.parse_error or None
        result_content: str = ""
        requested_spill: Path | None = (
            spill_dir if spill_dir is not None else get_active_spill_dir()
        )
        effective_spill: Path | None = requested_spill

        if error_message is None:
            try:
                local_policy: PathPolicy = self._get_local_path_policy(
                    spill_dir=requested_spill
                )
                effective_spill = local_policy.spill_dir

                if tool_call.name in self._local_schemas:
                    home_context = (
                        use_home_dir(self.home_dir)
                        if self._explicit_home_dir
                        else nullcontext()
                    )
                    with (
                        home_context,
                        use_path_policy(local_policy),
                        use_spill_dir(effective_spill),
                    ):
                        result_content = self._local_manager.execute_tool(
                            tool_call.name,
                            tool_call.arguments,
                        )
                elif tool_call.name in self._mcp_schemas:
                    result_content = self._mcp_manager.execute_tool(
                        tool_call.name,
                        tool_call.arguments,
                    )
                elif tool_call.name in self._agent_tools:
                    agent_tool: AgentTool = self._agent_tools[tool_call.name]
                    prompt: Any = tool_call.arguments.get("prompt")
                    if not isinstance(prompt, str):
                        raise ToolError(
                            f"工具 [{tool_call.name}] 缺少有效的字符串参数 prompt"
                        )
                    result_content = agent_tool.execute(prompt)
                elif tool_call.name == SkillManager.TOOL_NAME:
                    skill_name: Any = tool_call.arguments.get("skill_name")
                    if not isinstance(skill_name, str):
                        raise ToolError(
                            "工具 [get_skill] 缺少有效的字符串参数 skill_name"
                        )
                    result_content = self._skill_manager.execute_tool(skill_name)
                else:
                    raise ToolError(f"工具 [{tool_call.name}] 未找到")
            except ToolError as exc:
                error_message = str(exc)
            except Exception as exc:
                error_message = (
                    f"工具 [{tool_call.name}] 执行失败: {type(exc).__name__}: {exc}"
                )

        if error_message is not None:
            return ToolResult(
                id=tool_call.id,
                name=tool_call.name,
                content=sanitize_diagnostic(error_message),
                is_error=True,
            )

        if effective_spill is not None:
            result_content = spill_tool_output(
                result_content,
                spill_dir=effective_spill,
                tool_name=tool_call.name,
            )

        return ToolResult(
            id=tool_call.id,
            name=tool_call.name,
            content=result_content,
            is_error=False,
        )

    def stream(
        self,
        request: Request,
        *,
        gateway_name: str | None = None,
    ) -> Generator[Delta]:
        """按指定网关或默认主网关发起流式对话，实时返回增量 Delta 生成器。"""
        gateway: BaseGateway = self.get_gateway(gateway_name)
        return gateway.stream(request)
