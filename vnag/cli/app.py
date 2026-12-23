"""CLI 入口与交互/非交互主循环。"""

import argparse
from collections.abc import Callable
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory

from ..agent import TaskAgent
from ..engine import AgentEngine
from ..object import Profile
from ..tracer import setup_logging
from ..utility import TEMP_DIR
from .bridge import StreamBridge
from .commands import handle_command
from .completer import CliCompleter
from .factory import create_gateway, get_cli_value
from .renderer import Renderer

HISTORY_FILE: Path = TEMP_DIR / "cli_history.txt"


def _parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="vnag-cli",
        description="vnag CLI 终端交互界面",
    )
    parser.add_argument("--task", default="", help="执行单次任务后退出")
    return parser.parse_args()


def _create_agent(engine: AgentEngine) -> TaskAgent:
    """根据 cli_setting.json 创建 TaskAgent 实例；目标 Profile 缺失时回退首个可用配置。"""
    profile_name: str = get_cli_value("profile_name")
    model_name: str = get_cli_value("model_name")

    profile: Profile | None = engine.get_profile(profile_name) if profile_name else None
    if profile is None:
        profile = engine.get_all_profiles()[0]

    agent: TaskAgent = engine.create_agent(profile, save=True)
    if model_name:
        agent.set_model(model_name)
    return agent


def _make_toolbar(agent_ref: list[TaskAgent]) -> Callable[[], HTML]:
    """创建底部状态栏，通过单元素列表引用在切换会话后自动刷新显示。"""
    def toolbar() -> HTML:
        agent: TaskAgent = agent_ref[0]
        return HTML(
            f"  <b>{agent.profile.name}</b>"
            f"  │  {agent.model or '未设置'}"
            f"  │  msgs: {len(agent.messages)}"
        )

    return toolbar


def _run_interactive_loop(
    engine: AgentEngine,
    agent: TaskAgent,
    bridge: StreamBridge,
    renderer: Renderer,
) -> None:
    """运行交互式 REPL，支持斜杠命令与会话切换。"""
    agent_ref: list[TaskAgent] = [agent]

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    session: PromptSession[str] = PromptSession(
        history=FileHistory(str(HISTORY_FILE)),
        completer=CliCompleter(),
        bottom_toolbar=_make_toolbar(agent_ref),
    )

    renderer.show_welcome(agent)

    while True:
        try:
            user_input: str = session.prompt(
                HTML("<ansigreen><b>You › </b></ansigreen>")
            ).strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            try:
                agent, bridge = handle_command(
                    user_input, engine, agent, bridge, renderer, session,
                )
                # /profile 会创建新 TaskAgent，需同步更新状态栏闭包持有的引用槽位
                agent_ref[0] = agent
            except EOFError:
                # /exit 统一抛出 EOFError 复用循环退出路径，确保外层 finally 释放引擎资源
                break
            continue

        bridge.run(user_input, session)

    renderer.show_goodbye()


def main() -> None:
    """CLI 主入口：统一管理引擎生命周期并按 `--task` 分流非交互与交互模式。"""
    # 禁用控制台日志输出，避免后台日志打断 prompt_toolkit 提示符与 rich 流式渲染
    setup_logging(enable_console=False)
    args: argparse.Namespace = _parse_args()

    gateway = create_gateway()
    engine: AgentEngine = AgentEngine(gateway)

    try:
        engine.init()
        agent: TaskAgent = _create_agent(engine)
        renderer: Renderer = Renderer()
        bridge: StreamBridge = StreamBridge(agent, renderer)

        # 非交互模式：执行单次任务后直接退出，不初始化交互 PromptSession
        if args.task:
            bridge.run(args.task, None)
            return

        _run_interactive_loop(engine, agent, bridge, renderer)
    finally:
        engine.close()
