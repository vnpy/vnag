"""智能体引擎：协调网关、工具、技能、配置与会话生命周期。"""

from contextlib import nullcontext
import json
import os
from pathlib import Path
from collections.abc import Generator
from datetime import datetime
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
from .agent import Profile, TaskAgent, AgentTool
from .skill import SkillManager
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


class AgentEngine:
    """
    智能体引擎：负责智能体类的发现和注册，并提供智能体实例创建的工厂方法。
    """

    def __init__(
        self,
        gateway: BaseGateway,
        *,
        home_dir: str | Path | None = None,
    ) -> None:
        """初始化引擎并配置隔离路径，不在构造期创建目录。"""
        self.gateway: BaseGateway = gateway

        self.home_dir: Path = resolve_home_dir(home_dir)
        self.profile_dir: Path = self.home_dir / "profile"
        self.session_dir: Path = self.home_dir / "session"
        self.log_dir: Path = self.home_dir / "log"
        self._explicit_home_dir: bool = home_dir is not None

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
        self._models: list[ModelInfo] = []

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

    def _generate_session_id(self) -> str:
        """生成不与内存或磁盘已有会话冲突的会话编号。"""
        base: str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        candidate: str = base
        suffix: int = 1
        while (
            candidate in self._agents
            or self.session_dir.joinpath(f"{candidate}.json").exists()
        ):
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def create_agent(self, profile: Profile, save: bool = False) -> TaskAgent:
        """新建智能体"""
        session_id: str = self._generate_session_id()

        # 创建会话
        session: Session = Session(
            id=session_id,
            profile=profile.name,
            name="默认会话"
        )

        # 创建智能体
        agent: TaskAgent = TaskAgent(self, profile, session, save=save)

        # 保存会话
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
        """删除智能体"""
        if session_id not in self._agents:
            return False

        self._agents.pop(session_id)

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

    def list_models(self) -> list[ModelInfo]:
        """查询可用模型列表"""
        if not self._models:
            try:
                self._models = self.gateway.list_models()
            except Exception as e:
                self.gateway.write_log(f"查询模型列表失败: {e}")
                self._models = []

        return self._models

    def execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """执行单个工具并返回结果，统一将参数解析失败与执行异常标为 is_error=True。"""
        error_message: str | None = tool_call.parse_error or None
        result_content: str = ""

        if error_message is None:
            try:
                if tool_call.name in self._local_schemas:
                    context = (
                        use_home_dir(self.home_dir)
                        if self._explicit_home_dir
                        else nullcontext()
                    )
                    with context:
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

        return ToolResult(
            id=tool_call.id,
            name=tool_call.name,
            content=result_content,
            is_error=False,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """
        流式对话接口，通过生成器（Generator）实时返回 AI 的思考和回复。

        Args:
            request (Request): 请求对象。

        Yields:
            Generator[Delta]: 一个增量数据（Delta）的生成器。
        """
        return self.gateway.stream(request)
