"""CLI 斜杠命令分派与会话切换辅助。"""

from typing import Final

from prompt_toolkit import PromptSession

from ..agent import TaskAgent
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..object import ModelInfo, Profile
from .bridge import StreamBridge
from .factory import set_cli_value
from .renderer import Renderer

# 增删斜杠命令时需与 completer.COMMANDS 及 handle_command 分支保持同步
_HELP_TEXT: Final[str] = (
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


def _is_valid_reasoning_effort(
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
    try:
        info: ModelInfo | None = engine.get_gateway(gateway_name or None).get_model_info(model)
    except Exception:
        # 查询失败时宽松放行，由底层网关在发请求时自行处理或忽略
        return True
    if info is not None and info.reasoning_efforts:
        return cleaned in info.reasoning_efforts
    return True


def _switch_profile(
    arg: str,
    engine: AgentEngine,
    agent: TaskAgent,
    bridge: StreamBridge,
    renderer: Renderer,
) -> tuple[TaskAgent, StreamBridge]:
    """处理 /profile 命令：展示当前配置或切换到目标 Profile 并继承兼容的模型与推理档位。"""
    # 校验参数并查找目标 Profile
    if not arg:
        available: str = ", ".join(p.name for p in engine.get_all_profiles())
        renderer.show_info(f"当前 Profile: {agent.profile.name}（可用: {available}）")
        return agent, bridge

    profile: Profile | None = engine.get_profile(arg)
    if profile is None:
        available = ", ".join(p.name for p in engine.get_all_profiles())
        renderer.show_error(f"未找到 Profile: {arg}（可用: {available}）")
        return agent, bridge

    # 创建新会话并继承当前网关、模型与兼容的推理强度
    current_gateway: str = agent.gateway_name
    current_model: str = agent.model
    current_effort: str | None = agent.session.reasoning_effort

    next_agent: TaskAgent = engine.create_agent(
        profile,
        save=True,
        gateway_name=current_gateway or None,
    )
    if current_model:
        next_agent.set_model(current_model)
    if current_effort and _is_valid_reasoning_effort(
        engine, current_gateway, current_model, current_effort
    ):
        next_agent.set_reasoning_effort(current_effort)

    # 重建流式桥接并持久化默认 Profile
    next_bridge: StreamBridge = StreamBridge(next_agent, renderer)
    set_cli_value("profile_name", arg)
    renderer.show_info(f"已切换到 Profile: {arg}")
    renderer.show_welcome(next_agent)
    return next_agent, next_bridge


def handle_command(
    raw: str,
    engine: AgentEngine,
    agent: TaskAgent,
    bridge: StreamBridge,
    renderer: Renderer,
    session: PromptSession,
) -> tuple[TaskAgent, StreamBridge]:
    """
    分派斜杠命令并返回 `(agent, bridge)`。

    `/profile` 会创建新会话并同步返回更新后的 bridge；`/exit` 抛出 EOFError 退出主循环。
    """
    parts: list[str] = raw.split(maxsplit=1)
    cmd: str = parts[0].lower()
    arg: str = parts[1] if len(parts) > 1 else ""

    match cmd:
        case "/help":
            renderer.console.print(_HELP_TEXT)

        case "/clear":
            renderer.console.clear()

        case "/model":
            if arg:
                agent.set_model(arg)
                set_cli_value("model_name", arg)
                renderer.show_info(f"模型已切换为: {arg}")
            else:
                renderer.show_info(f"当前模型: {agent.model}")

        case "/profile":
            agent, bridge = _switch_profile(arg, engine, agent, bridge, renderer)

        case "/retry":
            prompt, attachments = agent.pop_round()
            if prompt:
                bridge.run(prompt, session, attachments)
            else:
                renderer.show_info("没有可重发的对话")

        case "/sessions":
            for meta in engine.list_session_metas():
                marker: str = "→" if meta.id == agent.id else " "
                renderer.console.print(f"  {marker} {meta.id}  {meta.name}")

        case "/title":
            try:
                title: str = agent.generate_title()
                if title:
                    agent.rename(title)
                    renderer.show_info(f"标题已更新: {title}")
            except Exception as exc:
                renderer.show_error(
                    sanitize_diagnostic(f"生成标题失败: {type(exc).__name__}: {exc}")
                )

        case "/stats":
            renderer.console.print(
                f"  消息数: {len(agent.messages)}  |  Session: {agent.id}"
            )

        case "/exit":
            # 依 REPL 主循环约定抛出 EOFError 优雅退出，避免直接中断进程跳过资源释放
            raise EOFError

        case _:
            renderer.show_info(f"未知命令: {cmd}，输入 /help 查看帮助")

    return agent, bridge
