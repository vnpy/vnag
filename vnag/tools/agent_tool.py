"""子智能体工具（AgentTool）：将 Profile 封装为单入参同步工具。"""

import inspect
from typing import TYPE_CHECKING, Any

from ..object import Profile, Response, ToolSchema

if TYPE_CHECKING:
    from ..agent import TaskAgent
    from ..engine import AgentEngine


class AgentTool:
    """智能体工具：将 Profile 封装为单入参可调用工具，每次调用使用独立临时会话。"""

    def __init__(
        self,
        engine: "AgentEngine",
        profile: Profile,
        model: str,
        name: str = "",
        description: str = "",
        *,
        gateway_name: str | None = None,
    ) -> None:
        """构造函数，可选通过 gateway_name 指定子智能体路由网关。"""
        resolved_name: str = (name or profile.name).replace("_", "-")
        self.name: str = f"agent_{resolved_name}"
        self.description: str = description or f"调用智能体 [{profile.name}] 处理任务"
        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.model: str = model
        self.gateway_name: str = gateway_name or ""
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "发送给智能体的提示词"}
            },
            "required": ["prompt"],
        }

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema。"""
        return ToolSchema(
            name=self.name, description=self.description, parameters=self.parameters
        )

    def execute(self, prompt: str) -> str:
        """执行子智能体任务，并在结束或异常时自动释放临时会话与日志句柄。"""
        params = inspect.signature(self.engine.create_agent).parameters
        accepts_register: bool = "register" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if self.gateway_name:
            kwargs["gateway_name"] = self.gateway_name
        if accepts_register:
            kwargs["register"] = False

        agent: TaskAgent = self.engine.create_agent(self.profile, save=False, **kwargs)
        try:
            agent.set_model(self.model)
            response: Response = agent.invoke(prompt)
            return response.content
        finally:
            if not accepts_register:
                agents_map: Any = getattr(self.engine, "_agents", None)
                if isinstance(agents_map, dict) and agents_map.get(agent.id) is agent:
                    agents_map.pop(agent.id, None)
            agent.close()
