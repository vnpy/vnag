"""TUI 底部状态体系：1px 上下文占比进度条、双行状态栏、运行中动态活动条与实时待办进度条。"""

from contextlib import suppress
import time
from typing import Final

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.timer import Timer
from textual.widgets import Static

# 活动指示条动画帧与刷新节拍
_SPINNER_FRAMES: Final[tuple[str, ...]] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_ACTIVITY_TICK_INTERVAL_SECONDS: Final[float] = 0.1  # 10Hz 旋转动画与秒表刷新周期
_MIN_TPS_ELAPSED_SECONDS: Final[float] = 0.3  # 避免首帧极短耗时导致 TPS 读数抖动

# 上下文窗口占比变色预警阈值（百分比）
_WARN_THRESHOLD: Final[float] = 75.0
_DANGER_THRESHOLD: Final[float] = 90.0
_MIN_BAR_WIDTH_COLS: Final[int] = 4  # 低于该可用列宽时降级为纯数字读数

# 状态栏语义配色表
_STYLE_ACCENT: Final[str] = "#bd93f9"
_STYLE_ACCENT_BOLD: Final[str] = "bold #bd93f9"
_STYLE_WARN_BOLD: Final[str] = "bold #e5b567"
_STYLE_DANGER_BOLD: Final[str] = "bold #ff6b7a"
_STYLE_MUTED: Final[str] = "#7d85a3"
_STYLE_SEPARATOR: Final[str] = "#39405b"
_STYLE_MODEL_TEXT: Final[str] = "bold #e8eaf5"
_STYLE_EFFORT: Final[str] = "#b8a8f2"
_STYLE_TOKENS: Final[str] = "#7dcfff"
_STYLE_CACHE: Final[str] = "#5ec2a6"
_STYLE_BUSY: Final[str] = "bold #5ec2a6"
_STYLE_CWD: Final[str] = "#c6c9da"
_STYLE_SESSION: Final[str] = "#9aa0b8"
_STYLE_PROFILE: Final[str] = "#c5b2f7"

# 权限模式徽标配色映射
_PERMISSION_STYLES: Final[dict[str, str]] = {
    "full_auto": _STYLE_WARN_BOLD,
    "auto_edits": _STYLE_CACHE,
    "read_only": _STYLE_TOKENS,
    "ask": _STYLE_EFFORT,
}


def format_compact_tokens(count: int) -> str:
    """将 Token 数值格式化为紧凑人类可读单位（如 `840`、`12.4k`、`1.0M`）。"""
    if count < 1_000:
        return str(max(0, count))
    if count < 10_000:
        return f"{count / 1_000:.1f}k"
    if count < 1_000_000:
        return f"{round(count / 1_000)}k"
    if count < 10_000_000:
        return f"{count / 1_000_000:.1f}M"
    return f"{round(count / 1_000_000)}M"


def format_duration(seconds: float) -> str:
    """将耗时秒数格式化为紧凑文本（如 `0.4s`、`12.3s`、`1m05s`）。"""
    safe_seconds: float = max(0.0, seconds)
    if safe_seconds < 60.0:
        return f"{safe_seconds:.1f}s"

    minutes, remainder = divmod(int(safe_seconds), 60)
    return f"{minutes}m{remainder:02d}s"


class ActivityBar(Static):
    """
    输入框正上方的运行中呼吸条：由 UI 侧 10Hz 定时器驱动 Spinner、阶段、秒表与实时 TPS。

    空闲或卸载时自动停止定时器并隐藏，零后台轮询开销。
    """

    def __init__(self) -> None:
        """初始化默认隐藏的活动指示条。"""
        super().__init__("", markup=False, id="activity-bar")

        self._timer: Timer | None = None
        self._frame_index: int = 0
        self._started_at: float = 0.0
        self._phase: str = ""
        self._output_tokens: int = 0
        self._queued_steers: int = 0

    @property
    def active(self) -> bool:
        """判断当前活动条是否处于运行计时状态。"""
        return self._timer is not None

    def start(self, phase: str = "思考中…") -> None:
        """启动活动条并重置计时器、转向排队数与输出 Token 累计。"""
        self._started_at = time.monotonic()
        self._frame_index = 0
        self._phase = phase
        self._output_tokens = 0
        self._queued_steers = 0

        self.add_class("-visible")
        self._render_tick()

        if self._timer is None:
            self._timer = self.set_interval(_ACTIVITY_TICK_INTERVAL_SECONDS, self._on_tick)

    def set_phase(self, phase: str) -> None:
        """切换当前阶段文案（如 `生成中…`、`执行 edit…`、`压缩上下文中…`）。"""
        self._phase = phase
        if self.has_class("-visible"):
            self._render_tick()

    def set_queued_steers(self, count: int) -> None:
        """更新当前轮次排队中的轮中转向消息数量并立即重绘活动条。"""
        self._queued_steers = max(0, count)
        if self.has_class("-visible"):
            self._render_tick()

    def add_output_tokens(self, tokens: int) -> None:
        """累加本轮已知的输出 Token，用于计算可靠实时 TPS。"""
        if tokens > 0:
            self._output_tokens += tokens

    def stop(self) -> None:
        """停止定时器并隐藏活动条。"""
        if self._timer is not None:
            with suppress(Exception):
                self._timer.stop()
            self._timer = None

        self._queued_steers = 0
        self.remove_class("-visible")
        self.update("")

    def on_unmount(self) -> None:
        """组件卸载时确保清理定时器。"""
        self.stop()

    def _on_tick(self) -> None:
        """按固定节拍推进旋转帧并刷新秒表。"""
        self._frame_index = (self._frame_index + 1) % len(_SPINNER_FRAMES)
        self._render_tick()

    def _render_tick(self) -> None:
        """按当前阶段、耗时、排队转向数与实时 TPS 刷新单行提示。"""
        elapsed: float = max(0.0, time.monotonic() - self._started_at)
        glyph: str = _SPINNER_FRAMES[self._frame_index]
        parts: list[str] = [f"{glyph} {self._phase}", format_duration(elapsed)]

        if self._output_tokens > 0 and elapsed >= _MIN_TPS_ELAPSED_SECONDS:
            tokens_per_second: float = self._output_tokens / elapsed
            parts.append(f"{tokens_per_second:.0f} tok/s")

        if self._queued_steers > 0:
            parts.append(f"排队转向 {self._queued_steers}")

        parts.append("Esc 中止")
        self.update("  ·  ".join(parts))


class TodoBar(Static):
    """联动 VNAG 内置 `write_todos` 的紧凑实时任务进度条（全部完成或清空时自动隐藏）。"""

    def __init__(self) -> None:
        """初始化默认隐藏的待办进度条。"""
        super().__init__("", markup=False, id="todo-bar")
        self._items: tuple[tuple[str, str], ...] = ()  # ((content, status), ...)

    def set_todos(self, items: tuple[tuple[str, str], ...]) -> None:
        """声明式覆盖待办列表并按完成态决定显隐。"""
        self._items = items
        if not items:
            self.remove_class("-visible")
            self.update("")
            return

        done_count: int = sum(1 for _, status in items if status == "completed")
        total_count: int = len(items)
        if done_count >= total_count:
            self.remove_class("-visible")
            self.update("")
            return

        # 优先高亮进行中任务，否则回退到首个待处理任务
        active_content: str = next(
            (content for content, status in items if status == "in_progress"),
            "",
        )
        if not active_content:
            active_content = next(
                (content for content, status in items if status == "pending"),
                "",
            )

        summary: str = f"☑ {done_count}/{total_count}"
        if active_content:
            summary = f"{summary}  ·  ▸ {active_content}"

        self.update(summary)
        self.add_class("-visible")

    def clear(self) -> None:
        """清空并隐藏待办条（切换或新建会话时调用）。"""
        self.set_todos(())


class ContextBar(Static):
    """底部第 1 行 1px 字符格上下文占比进度条（≥75% 琥珀警告、≥90% 红色危险预警）。"""

    def __init__(self) -> None:
        """初始化上下文进度条。"""
        super().__init__("", id="context-bar")
        self._used: int = 0
        self._window: int = 0

    def update_usage(self, *, context_tokens: int, context_window: int) -> None:
        """更新占用读数并重绘进度条。"""
        self._used = max(0, context_tokens)
        self._window = max(0, context_window)
        self._redraw()

    def on_mount(self) -> None:
        """挂载完成后按当前真实列宽绘制进度条。"""
        self._redraw()

    def on_resize(self) -> None:
        """终端宽度改变时重算进度条格数。"""
        self._redraw()

    def _redraw(self) -> None:
        """根据当前可用列宽绘制实心占用段、细轨余量段与右对齐读数。"""
        if not self.is_mounted:
            return

        if self._window <= 0:
            self.remove_class("-visible", "-warn", "-danger")
            self.update("")
            return

        self.add_class("-visible")
        percent: float = (
            min(100.0, self._used * 100.0 / self._window)
            if self._used > 0
            else 0.0
        )
        self.set_class(_WARN_THRESHOLD <= percent < _DANGER_THRESHOLD, "-warn")
        self.set_class(percent >= _DANGER_THRESHOLD, "-danger")

        readout: str = (
            f" {format_compact_tokens(self._used)}"
            f"/{format_compact_tokens(self._window)} ({percent:.0f}%)"
        )
        available_width: int = self.size.width
        if available_width <= 0:
            # 首次布局前容器宽度可能仍为 0，回退到应用列宽减去左右 padding
            available_width = max(0, self.app.size.width - 4)

        fill_style: str = (
            _STYLE_DANGER_BOLD
            if percent >= _DANGER_THRESHOLD
            else (_STYLE_WARN_BOLD if percent >= _WARN_THRESHOLD else _STYLE_ACCENT)
        )

        bar_width: int = available_width - len(readout)
        if bar_width < _MIN_BAR_WIDTH_COLS:
            compact_text: str = readout.lstrip()
            text_style: str = fill_style if percent >= _WARN_THRESHOLD else _STYLE_MUTED
            self.update(Text(compact_text, style=text_style))
            return

        filled_cols: int = min(bar_width, round(bar_width * percent / 100.0))
        if self._used > 0 and filled_cols == 0:
            filled_cols = 1
        empty_cols: int = max(0, bar_width - filled_cols)

        line = Text()
        line.append("━" * filled_cols, style=fill_style)
        line.append("─" * empty_cols, style="dim")
        line.append(readout, style=fill_style if percent >= _WARN_THRESHOLD else "dim")
        self.update(line)


class StatusBar(Vertical):
    """
    输入框正下方的双行状态栏（视觉重心下沉，贴近输入区）。

    第 1 行为 `ContextBar` 上下文占比进度条；第 2 行为模型、推理、Token、缓存、工作区、Profile 与权限状态。
    """

    def __init__(self) -> None:
        """初始化双行底部状态容器。"""
        super().__init__(id="status-bar")
        self._context_bar = ContextBar()
        self._metrics = Static("", id="status-metrics")

    @property
    def metrics_text(self) -> str:
        """返回第 2 行指标渲染文本（便于测试与诊断读取）。"""
        return str(self._metrics.render())

    def compose(self) -> ComposeResult:
        """挂载上下文进度条与单行指标摘要。"""
        yield self._context_bar
        yield self._metrics

    def update_state(
        self,
        *,
        cwd_name: str,
        git_branch: str = "",
        session_name: str = "",
        profile_name: str,
        gateway_name: str,
        model_name: str,
        reasoning_effort: str | None,
        input_tokens: int,
        output_tokens: int,
        context_tokens: int,
        context_window: int,
        cache_hit_rate: float | None = None,
        permission_mode: str,
        busy: bool,
    ) -> None:
        """刷新上下文进度条与语义分色的单行遥测摘要。"""
        self._context_bar.update_usage(
            context_tokens=context_tokens,
            context_window=context_window,
        )

        line = Text()

        # 模型与推理强度档位
        line.append(" ◆ ", style=_STYLE_ACCENT_BOLD)
        line.append(f"{gateway_name}/{model_name or '未设模型'}", style=_STYLE_MODEL_TEXT)
        if reasoning_effort:
            line.append(f" [{reasoning_effort}]", style=_STYLE_EFFORT)

        # 分桶 Token 用量与 Prompt 缓存命中率
        line.append("  │  ", style=_STYLE_SEPARATOR)
        if input_tokens > 0 or output_tokens > 0:
            line.append(
                f"↑{format_compact_tokens(input_tokens)} ↓{format_compact_tokens(output_tokens)}",
                style=_STYLE_TOKENS,
            )
        else:
            line.append("0 tok", style=_STYLE_MUTED)
        if cache_hit_rate is not None:
            line.append(f" · cache {cache_hit_rate:.0f}%", style=_STYLE_CACHE)

        # 工作区、Git 分支与非默认会话名
        line.append("  │  ", style=_STYLE_SEPARATOR)
        line.append(cwd_name, style=_STYLE_CWD)
        if git_branch:
            line.append(f" ({git_branch})", style=_STYLE_EFFORT)
        if session_name and session_name != "默认会话":
            line.append(f" · {session_name}", style=_STYLE_SESSION)

        # 当前 Profile 与运行/权限状态
        line.append("  │  ", style=_STYLE_SEPARATOR)
        line.append(profile_name, style=_STYLE_PROFILE)
        line.append("  │  ", style=_STYLE_SEPARATOR)

        if busy:
            line.append("● 运行中", style=_STYLE_BUSY)
        else:
            permission_style: str = _PERMISSION_STYLES.get(permission_mode, _STYLE_EFFORT)
            line.append(f"● {permission_mode}", style=permission_style)

        self._metrics.update(line)
