"""TUI 核心内容组件：折叠思考块、结构化工具/Diff 卡片、流式 Markdown 与多行 Composer。"""

from contextlib import suppress
import time
from typing import Final, Literal

from rich.syntax import Syntax
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Collapsible, Markdown, Static, TextArea
from textual.widgets._markdown import MarkdownStream

from .events import ToolCardFinished, ToolCardProgress
from .status import format_duration

# 提示块可附加的视觉级别 CSS 类集合
_NOTICE_LEVELS: Final[frozenset[str]] = frozenset({"warning", "error", "summary"})

# 工具卡片状态符号映射
_TOOL_STATUS_GLYPHS: Final[dict[str, str]] = {
    "running": "⟡",
    "completed": "✓",
    "failed": "✗",
}

# 跨终端一致的输入框换行快捷键集合
_NEWLINE_KEYS: Final[frozenset[str]] = frozenset({"shift+enter", "ctrl+j", "alt+enter"})


class UserMessageWidget(Static):
    """用户输入气泡块（纯文本，关闭 Rich markup 避免误解析方括号）。"""

    def __init__(self, text: str) -> None:
        """初始化用户消息展示块。"""
        super().__init__(f"You › {text}", markup=False)


class NoticeWidget(Static):
    """系统提示、警告、错误或历史压缩摘要提示块。"""

    def __init__(self, text: str, *, level: str = "info") -> None:
        """初始化对应视觉级别的提示块。"""
        super().__init__(text, markup=False)
        if level in _NOTICE_LEVELS:
            self.add_class(f"-{level}")


class ThinkingCard(Collapsible):
    """默认折叠的模型思考过程卡片，支持流式增量追加与思考耗时展示。"""

    def __init__(self, initial_text: str = "", *, streaming: bool = False) -> None:
        """初始化默认折叠的思考过程卡片。"""
        self._buffer: str = initial_text
        self._started_at: float | None = time.monotonic() if streaming else None
        self._body = Static(initial_text, markup=False, classes="thinking-body")

        title: str = (
            "思考中…"
            if streaming
            else f"思考过程 ({len(initial_text)} 字符)"
        )
        super().__init__(self._body, title=title, collapsed=True)

    def append_text(self, chunk: str) -> None:
        """增量追加思考文本并刷新标题长度。"""
        if not chunk:
            return

        self._buffer += chunk
        self._body.update(self._buffer)
        self.title = f"思考中… ({len(self._buffer)} 字符)"

    def finish(self) -> None:
        """思考流结束后更新标题为最终静默态并附耗时。"""
        if self._started_at is not None:
            elapsed: str = format_duration(time.monotonic() - self._started_at)
            self._started_at = None
            self.title = f"思考过程 · {elapsed} ({len(self._buffer)} 字符)"
            return

        self.title = f"思考过程 ({len(self._buffer)} 字符)"


class ToolCard(Collapsible):
    """默认折叠的结构化工具调用卡片，展示耗时与 Diff 增删行统计，失败时自动展开。"""

    def __init__(
        self,
        *,
        card_id: str,
        name: str,
        summary: str,
        input_preview: str,
        is_diff: bool = False,
        diff_stats: tuple[int, int] | None = None,
        output_preview: str = "",
        status: str = "running",
    ) -> None:
        """初始化工具调用卡片的标题与折叠内容区。"""
        self.card_id: str = card_id
        self.tool_name: str = name
        self._base_summary: str = summary
        self._diff_stats: tuple[int, int] | None = diff_stats

        input_label = Static(
            "输入 / 变更:" if is_diff else "输入:",
            markup=False,
            classes="tool-section-label",
        )
        input_widget: Static = self._build_code_static(input_preview, is_diff=is_diff)
        self._output_label = Static("输出:", markup=False, classes="tool-section-label")
        self._output_widget = Static(
            output_preview or "(执行中…)",
            markup=False,
            classes="tool-code-block",
        )

        super().__init__(
            input_label,
            input_widget,
            self._output_label,
            self._output_widget,
            title=self._format_title(status, "", 0.0),
            collapsed=status != "failed",
        )

        if status == "completed":
            self.add_class("-ok")
        elif status == "failed":
            self.add_class("-err")

    def mark_subagent_progress(self, summary: str, *, elapsed_seconds: float) -> None:
        """更新在途子任务状态，收到工具结果后才结束卡片。"""
        if elapsed_seconds > 0:
            summary += f" · {format_duration(elapsed_seconds)}"
        self.title = self._format_title("running", summary, 0.0)

    def mark_finished(
        self,
        *,
        success: bool,
        summary_suffix: str,
        output_preview: str,
        elapsed_seconds: float = 0.0,
    ) -> None:
        """更新卡片为最终成功或失败状态、填充脱敏输出预览与耗时；失败时自动展开便于即时排障。"""
        status: str = "completed" if success else "failed"
        self.title = self._format_title(status, summary_suffix, elapsed_seconds)

        self.remove_class("-ok", "-err")
        self.add_class("-ok" if success else "-err")
        self._output_widget.update(output_preview or "(无输出)")

        if not success:
            self.collapsed = False

    def _format_title(self, status: str, suffix: str, elapsed_seconds: float) -> str:
        """构造紧凑单行卡片标题（含状态符、摘要、Diff 增删统计与执行耗时）。"""
        glyph: str = _TOOL_STATUS_GLYPHS.get(status, "·")
        parts: list[str] = [glyph, self.tool_name]

        if self._base_summary:
            parts.append(self._base_summary)
        if self._diff_stats is not None:
            added, removed = self._diff_stats
            parts.append(f"(+{added} -{removed})")
        if suffix:
            parts.append(suffix)
        if status != "running" and elapsed_seconds > 0:
            parts.append(f"· {format_duration(elapsed_seconds)}")

        return " ".join(parts)

    @staticmethod
    def _build_code_static(content: str, *, is_diff: bool) -> Static:
        """对 Diff 内容使用 Pygments diff 语法高亮，普通参数按纯文本渲染。"""
        if is_diff and content.strip():
            renderable = Syntax(content, "diff", theme="ansi_dark", word_wrap=True)
            return Static(renderable, classes="tool-code-block")

        return Static(content or "(无参数)", markup=False, classes="tool-code-block")


def update_tool_card(card: ToolCard | None, event: ToolCardFinished | ToolCardProgress) -> None:
    """把后台状态应用到仍在当前视图中的工具卡片。"""
    if card is None:
        return
    if isinstance(event, ToolCardProgress):
        card.mark_subagent_progress(event.summary, elapsed_seconds=event.elapsed_seconds)
        return
    card.mark_finished(
        success=event.success,
        summary_suffix=event.summary_suffix,
        output_preview=event.output_preview,
        elapsed_seconds=event.elapsed_seconds,
    )


class AssistantMessageWidget(Vertical):
    """助手 Markdown 正文组件：直接复用 Textual 原生 `MarkdownStream` 背压合并增量渲染。"""

    def __init__(self, initial_markdown: str = "", *, streaming: bool = False) -> None:
        """初始化 Markdown 渲染容器与可选流式通道。"""
        super().__init__()
        self._markdown_widget = Markdown(initial_markdown)
        self._stream: MarkdownStream | None = None
        self._raw_text: str = initial_markdown
        self._streaming: bool = streaming

    @property
    def raw_text(self) -> str:
        """返回本条助手消息的完整原始 Markdown 文本（供 `/copy` 使用）。"""
        return self._raw_text

    def compose(self) -> ComposeResult:
        """挂载内部 `Markdown` 组件。"""
        yield self._markdown_widget

    def on_mount(self) -> None:
        """流式模式下启动 `Markdown.get_stream()` 后台合并器。"""
        if self._streaming:
            self._stream = Markdown.get_stream(self._markdown_widget)

    async def on_unmount(self) -> None:
        """组件卸载时停止流式合并器，避免直接移除视图时残留后台任务。"""
        await self.finish()

    async def append_chunk(self, chunk: str) -> None:
        """增量追加 Markdown 分片，由 Textual 原生 `MarkdownStream` 负责按帧合并。"""
        if not chunk:
            return

        self._raw_text += chunk
        if self._stream is None:
            self._stream = Markdown.get_stream(self._markdown_widget)
        await self._stream.write(chunk)

    async def finish(self) -> None:
        """停止 `MarkdownStream` 并刷出剩余缓冲，确保组件移除或轮末不残留后台任务。"""
        if self._stream is not None:
            with suppress(Exception):
                await self._stream.stop()
            self._stream = None
        self._streaming = False


class ComposerArea(TextArea):
    """多行对话输入框：Enter 发送，Shift+Enter / Ctrl+J / Alt+Enter 换行，支持补全与历史联动。"""

    class Submitted(Message):
        """用户按 Enter 提交输入文本时发出的消息。"""

        def __init__(self, text: str) -> None:
            """初始化已提交的用户文本消息。"""
            super().__init__()
            self.text: str = text

    class SlashNavigate(Message):
        """斜杠或路径补全面板可见时转发方向键/确认键控制。"""

        def __init__(self, action: str) -> None:
            """初始化补全面板导航动作消息。"""
            super().__init__()
            self.action: str = action

    class HistoryNavigate(Message):
        """光标位于首行/末行时按 `↑`/`↓` 触发输入历史翻阅。"""

        def __init__(self, direction: Literal["prev", "next"]) -> None:
            """初始化历史翻阅方向消息。"""
            super().__init__()
            self.direction: Literal["prev", "next"] = direction

    class QuickAction(Message):
        """空输入框时按 `?` 打开帮助或 `Ctrl+D` 优雅退出。"""

        def __init__(self, action: Literal["help", "exit"]) -> None:
            """初始化空输入快捷动作消息。"""
            super().__init__()
            self.action: Literal["help", "exit"] = action

    def __init__(self) -> None:
        """初始化多行 Composer 输入框。"""
        super().__init__(
            "",
            id="composer",
            placeholder="输入任务或问题，/ 唤起斜杠命令，@ 附带工作区文件或图片…",
            soft_wrap=True,
            show_line_numbers=False,
            tab_behavior="focus",
        )
        self.slash_popup_visible: bool = False

    async def _on_key(self, event: events.Key) -> None:
        """拦截发送键、跨终端换行键、补全面板导航键、历史翻阅键及空输入快捷动作。"""
        key: str = event.key

        # 补全面板可见时优先接管方向与确认键
        if self.slash_popup_visible:
            if key in ("up", "down", "tab"):
                self._consume_and_post(event, self.SlashNavigate(key))
                return
            if key == "enter":
                self._consume_and_post(event, self.SlashNavigate("select"))
                return

        # 空输入框下的快捷帮助与退出
        if not self.text:
            if key == "ctrl+d":
                self._consume_and_post(event, self.QuickAction("exit"))
                return
            if event.character == "?":
                self._consume_and_post(event, self.QuickAction("help"))
                return

        # 首行 ↑ / 末行 ↓ 翻阅输入历史
        if key == "up" and self.cursor_location[0] == 0:
            self._consume_and_post(event, self.HistoryNavigate("prev"))
            return
        if key == "down" and self.cursor_location[0] == self.document.line_count - 1:
            self._consume_and_post(event, self.HistoryNavigate("next"))
            return

        # 跨终端换行快捷键
        if key in _NEWLINE_KEYS:
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return

        # Enter 直接提交非空文本
        if key == "enter":
            event.prevent_default()
            event.stop()
            text: str = self.text.strip()
            if text:
                self.post_message(self.Submitted(text))
            return

        await super()._on_key(event)

    def _consume_and_post(self, event: events.Key, message: Message) -> None:
        """消费当前按键事件并向上投递自定义组件消息。"""
        event.prevent_default()
        event.stop()
        self.post_message(message)
