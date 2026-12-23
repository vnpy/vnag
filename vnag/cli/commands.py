"""CLI 斜杠命令处理"""

from prompt_toolkit import PromptSession

from ..agent import TaskAgent
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..object import ModelInfo, Profile
from .bridge import StreamBridge
from .factory import set_cli_value
from .renderer import Renderer


def _is_valid_reasoning_effort(
    engine: AgentEngine,
    gateway_name: str,
    model: str,
    effort: str,
) -> bool:
    """校验推理强度档位在目标网关与模型下是否有效。"""
    cleaned: str = effort.strip()
    if not cleaned:
        return False
    if not model:
        return True
    try:
        info: ModelInfo | None = engine.get_gateway(gateway_name or None).get_model_info(model)
    except Exception:
        return True
    if info is not None and info.reasoning_efforts:
        return cleaned in info.reasoning_efforts
    return True


def handle_command(
    raw: str,
    engine: AgentEngine,
    agent: TaskAgent,
    bridge: StreamBridge,
    renderer: Renderer,
    session: PromptSession,
) -> tuple[TaskAgent, StreamBridge]:
    """
    处理斜杠命令，返回 (agent, bridge) 元组。

    /profile 等命令可能创建新的 agent，需要同步更新 bridge。
    """
    parts: list[str] = raw.split(maxsplit=1)
    cmd: str = parts[0].lower()
    arg: str = parts[1] if len(parts) > 1 else ""

    if cmd == "/help":
        renderer.console.print(
            "可用命令:\n"
            "  /help              显示帮助\n"
            "  /clear             清空屏幕\n"
            "  /model <name>      切换模型\n"
            "  /profile <name>    切换 Profile\n"
            "  /retry             重发上一轮\n"
            "  /sessions          列出会话\n"
            "  /title             生成标题\n"
            "  /stats             会话统计\n"
            "  /exit              退出"
        )

    elif cmd == "/clear":
        renderer.console.clear()

    elif cmd == "/model":
        if arg:
            agent.set_model(arg)
            set_cli_value("model_name", arg)
            renderer.show_info(f"模型已切换为: {arg}")
        else:
            renderer.show_info(f"当前模型: {agent.model}")

    elif cmd == "/profile":
        if not arg:
            available: str = ", ".join(p.name for p in engine.get_all_profiles())
            renderer.show_info(f"当前 Profile: {agent.profile.name}（可用: {available}）")
        else:
            profile: Profile | None = engine.get_profile(arg)
            if profile:
                current_gateway: str = agent.gateway_name
                current_model: str = agent.model
                current_effort: str | None = agent.session.reasoning_effort
                agent = engine.create_agent(
                    profile,
                    save=True,
                    gateway_name=current_gateway or None,
                )
                if current_model:
                    agent.set_model(current_model)
                if current_effort and _is_valid_reasoning_effort(
                    engine, current_gateway, current_model, current_effort
                ):
                    agent.set_reasoning_effort(current_effort)
                bridge = StreamBridge(agent, renderer)
                set_cli_value("profile_name", arg)
                renderer.show_info(f"已切换到 Profile: {arg}")
                renderer.show_welcome(agent)
            else:
                available = ", ".join(p.name for p in engine.get_all_profiles())
                renderer.show_error(f"未找到 Profile: {arg}（可用: {available}）")

    elif cmd == "/retry":
        prompt, attachments = agent.pop_round()
        if prompt:
            bridge.run(prompt, session, attachments)
        else:
            renderer.show_info("没有可重发的对话")

    elif cmd == "/sessions":
        for meta in engine.list_session_metas():
            marker: str = "→" if meta.id == agent.id else " "
            renderer.console.print(f"  {marker} {meta.id}  {meta.name}")

    elif cmd == "/title":
        try:
            title: str = agent.generate_title()
            if title:
                agent.rename(title)
                renderer.show_info(f"标题已更新: {title}")
        except Exception as e:
            renderer.show_error(sanitize_diagnostic(f"生成标题失败: {type(e).__name__}: {e}"))

    elif cmd == "/stats":
        msg_count: int = len(agent.messages)
        renderer.console.print(f"  消息数: {msg_count}  |  Session: {agent.id}")

    elif cmd == "/exit":
        raise EOFError

    else:
        renderer.show_info(f"未知命令: {cmd}，输入 /help 查看帮助")

    return agent, bridge
