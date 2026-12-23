"""CLI 渲染器：将结构化 Delta 渲染为终端输出。"""

from typing import Any

from rich.console import Console
from rich.rule import Rule

from ..constant import DeltaEvent
from ..object import Delta
from ..agent import TaskAgent


class Renderer:
    """基于 rich.Console 的终端流式渲染器，负责格式化 Delta 增量与交互提示。"""

    def __init__(self) -> None:
        """初始化终端控制台实例与单轮流式内容缓冲。"""
        self.console: Console = Console()

        # 流式内容缓冲区（同时作为思考/正文阶段切换状态机，控制标题行与分隔空行）
        self._content_buffer: str = ""
        self._thinking_buffer: str = ""

    def show_welcome(self, agent: TaskAgent) -> None:
        """显示欢迎信息。"""
        self.console.print()
        self.console.print("  ✻ VeighNa Agent", style="bold blue")
        self.console.print(f"  Profile: {agent.profile.name}", style="dim")
        self.console.print(f"  Model:   {agent.model or '未设置'}", style="dim")
        self.console.print(f"  Session: {agent.name}", style="dim")
        self.console.print("  输入 /help 查看命令", style="dim")
        self.console.print()

    def start_stream(self) -> None:
        """流式输出开始，重置本轮内容与思考缓冲。"""
        self._content_buffer = ""
        self._thinking_buffer = ""

    def render_delta(self, delta: Delta) -> None:
        """渲染单个 Delta 增量或结构化控制事件。"""
        # 思考内容：标题 + dim 样式流式输出
        if delta.thinking:
            if not self._thinking_buffer:
                self.console.print("  ⏵ Thinking…", style="dim italic")
            self._thinking_buffer += delta.thinking
            # 显式关闭 highlight/markup，防止模型输出中的方括号（如代码索引、日志级别）被误解析为 rich 标签
            self.console.print(
                delta.thinking, style="dim", end="",
                highlight=False, markup=False,
            )

        # 正文内容
        if delta.content:
            if self._thinking_buffer and not self._content_buffer:
                self.console.print()
                self.console.print()
            self._content_buffer += delta.content
            self.console.print(
                delta.content, end="",
                highlight=False, markup=False,
            )

        # 结构化事件
        if delta.event == DeltaEvent.TOOL_START:
            name: str = delta.payload["name"]
            self.console.print(f"\n  ⟡ 执行工具: {name}", style="yellow")

        elif delta.event == DeltaEvent.TOOL_END:
            name = delta.payload["name"]
            success: bool = delta.payload["success"]
            style: str = "green" if success else "red"
            mark: str = "✓" if success else "✗"
            self.console.print(f"    {mark} {name}", style=style)

        elif delta.event == DeltaEvent.WARNING:
            msg: str = delta.payload["message"]
            self.console.print(f"\n  ⚠ {msg}", style="bold yellow")

        elif delta.event == DeltaEvent.ERROR:
            msg = delta.payload["message"]
            self.console.print(f"\n  ✗ {msg}", style="bold red")

    def render_ask_prompt(self, payload: dict[str, Any]) -> None:
        """渲染 ask_user 提问。"""
        question: str = payload["question"]
        choices: list[str] | None = payload.get("choices")
        allow_other: bool = bool(payload.get("allow_other", False))

        self.console.print()
        self.console.print("  模型提问:", style="bold cyan")
        self.console.print(f"  {question}")

        if choices:
            for index, choice in enumerate(choices, start=1):
                self.console.print(f"    {index}. {choice}", style="cyan")

        if allow_other:
            self.console.print(
                "  可输入编号、选项原文，或直接输入其他内容。",
                style="dim",
            )

    def finish_stream(self) -> None:
        """流式输出结束并打印分隔线。"""
        self.console.print()
        self.console.print(Rule(style="dim"))

    def show_info(self, text: str) -> None:
        """显示提示信息。"""
        self.console.print(text, style="dim")

    def show_error(self, text: str) -> None:
        """显示错误信息。"""
        self.console.print(text, style="bold red")

    def show_goodbye(self) -> None:
        """显示退出信息。"""
        self.console.print("\n再见。", style="dim")
