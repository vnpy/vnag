"""VNAG 现代全屏 Textual 应用（VnagApp）与交互启动入口 `run_tui()`。"""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Final, Literal

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Collapsible, Input, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from ..agent import TaskAgent
from ..cli.bootstrap import (
    apply_agent_overrides,
    bootstrap_engine,
    resolve_home_dir_arg,
    resolve_initial_model,
    resolve_initial_profile,
    resolve_resumed_agent,
)
from ..cli.runner import EXIT_USAGE
from ..compaction import resolve_model_info
from ..engine import AgentEngine
from ..object import Attachment, ModelInfo, Profile
from ..policy import PathPolicy
from ..tracer import setup_logging
from .banner import WelcomeBanner, extract_loaded_skill_names
from .clipboard import copy_text
from .commands import (
    DEFAULT_REASONING_EFFORTS,
    LIVE_ALLOWED_COMMANDS,
    SlashCommandSpec,
    extract_at_path_partial,
    extract_image_attachments,
    match_command_arguments,
    match_slash_commands_ranked,
    match_workspace_paths,
    parse_slash_command,
    revalidate_image_attachments,
)
from .history import (
    PromptHistory,
    detect_git_branch,
    extract_latest_todos,
    project_session_history,
)
from .modals import (
    ApproveDecision,
    ApproveModal,
    AskUserModal,
    PickerModal,
    PickerOption,
)
from .handlers import dispatch_slash_command
from .status import ActivityBar, StatusBar, TodoBar
from .widgets import (
    AssistantMessageWidget,
    ComposerArea,
    NoticeWidget,
    ThinkingCard,
    ToolCard,
    UserMessageWidget,
)
from .worker import (
    ApproveRequested,
    AskUserRequested,
    CompactFinished,
    InteractionGate,
    SteerInjected,
    StepUsageReported,
    StreamTextChunk,
    TitleFinished,
    TodosUpdated,
    ToolCardFinished,
    ToolCardStarted,
    TuiPermissionMode,
    TuiTurnTracer,
    TurnFinished,
    TurnNotice,
    TurnRunner,
    TurnUsageDelta,
    WorkerEvent,
)

# 推理强度档位对应的输入框边框 CSS 类
_EFFORT_CSS_CLASSES: Final[tuple[str, ...]] = (
    "-effort-off",
    "-effort-low",
    "-effort-medium",
    "-effort-high",
    "-effort-max",
    "-effort-xhigh",
)

# 交互防抖、滚动贴底与退出排空阈值
_CTRL_C_EXIT_WINDOW_SECONDS: Final[float] = 1.5  # 空输入连按两次 Ctrl+C 退出的最大间隔（秒）
_NEAR_BOTTOM_TOLERANCE_ROWS: Final[float] = 2.0  # 距底不超过该行数时判定为处于跟随贴底态
_QUIT_WAIT_TIMEOUT_SECONDS: Final[float] = 3.0  # 单次等待后台线程排空的超时上限（秒；轮询、卸载与收尾各自适用）
_QUIT_POLL_INTERVAL_SECONDS: Final[float] = 0.05  # 非阻塞检查后台线程退出的轮询间隔（秒）
_MAX_HISTORY_LABEL_CHARS: Final[int] = 72  # Ctrl+R 历史检索候选条目的单行最大字符数


@dataclass(frozen=True, slots=True)
class _SavedAgentHooks:
    """挂载 TUI 回调前保存的外部 `TaskAgent` 原有钩子快照，供切会话或卸载时还原。"""

    agent: TaskAgent
    tracer: Any
    approve: Any
    ask_handler: Any


class _WorkerEventMessage(Message):
    """将后台同步工作线程产出的只读事件包装为线程安全的 Textual Message。"""

    def __init__(self, payload: WorkerEvent) -> None:
        """封装工作线程投递的事件载荷。"""
        super().__init__()
        self.payload: WorkerEvent = payload


class _SlashCommandSubmitted(Message):
    """统一通过消息队列串行分派斜杠补全与选择器触发的命令。"""

    def __init__(self, raw: str) -> None:
        """封装待串行执行的原始斜杠命令文本。"""
        super().__init__()
        self.raw: str = raw


class VnagApp(App[None]):
    """
    VNAG 现代全屏终端交互应用（Alternate Screen）。

    `asyncio` 事件循环严格封闭于本应用层，底层 `AgentEngine` 与 `TaskAgent` 始终在独立同步线程中串行运行。
    """

    CSS_PATH = "theme.tcss"
    ALLOW_SELECT = True

    BINDINGS = [
        Binding("ctrl+c", "smart_ctrl_c", "复制/中止/清空", priority=True),
        Binding("escape", "smart_escape", "取消/中止", priority=True),
        Binding("shift+tab", "cycle_reasoning", "切推理档位", priority=True),
        Binding("ctrl+r", "search_history", "搜索历史", priority=True),
        Binding("ctrl+o", "toggle_tools", "折展工具卡", priority=True),
        Binding("ctrl+t", "toggle_thinking", "折展思考块", priority=True),
        Binding("ctrl+l", "clear_view", "清屏", priority=True),
        Binding("ctrl+q", "quit_app", "退出", priority=True),
    ]

    def __init__(
        self,
        *,
        engine: AgentEngine,
        agent: TaskAgent,
        home_dir: Path,
        cwd: Path,
        permission_mode: TuiPermissionMode = "auto_edits",
        owns_engine: bool = False,
        startup_warnings: list[str] | None = None,
    ) -> None:
        """初始化 TUI 应用状态、工具追踪器、交互闸门与串行任务调度器。"""
        super().__init__()

        # 外部依赖、路径与权限配置
        self.engine: AgentEngine = engine
        self.agent: TaskAgent = agent
        self.home_dir: Path = home_dir
        self.cwd: Path = cwd
        self.permission_mode: TuiPermissionMode = permission_mode
        self._owns_engine: bool = owns_engine
        self._startup_warnings: list[str] = list(startup_warnings or [])

        # 后台同步线程调度、交互握手闸门与工具追踪器
        self._runner = TurnRunner(self._post_worker_event)
        self._gate = InteractionGate(
            cwd=cwd,
            permission_mode=permission_mode,
            post_event=self._post_worker_event,
        )
        self._saved_hooks: _SavedAgentHooks | None = None
        self._tracer: TuiTurnTracer = self._attach_agent_hooks(agent)

        # 当前轮次流式渲染状态与会话遥测统计
        self._active_turn_id: int = 0
        self._turn_ui_pending: bool = False  # 线程退出后至 UI 消费完终态事件前保持忙碌，防跨轮串写
        self._queued_steer_count: int = 0
        self._active_thinking: ThinkingCard | None = None
        self._active_assistant: AssistantMessageWidget | None = None
        self._tool_cards: dict[str, ToolCard] = {}
        self._last_assistant_text: str = ""
        self._input_tokens, self._output_tokens = self._sum_session_tokens(agent)
        self._context_tokens: int = self._latest_context_tokens(agent)
        self._context_window, self._model_efforts = self._resolve_model_caps()
        self._cache_hit_rate: float | None = self._latest_cache_hit_rate(agent)
        self._git_branch: str = detect_git_branch(cwd)

        # 输入历史与补全面板状态
        self._prompt_history = PromptHistory(home_dir)
        self._popup_mode: Literal["none", "slash", "arg", "path"] = "none"
        self._slash_matches: list[SlashCommandSpec] = []
        self._arg_cmd: str = ""
        self._arg_matches: list[tuple[str, str]] = []
        self._path_matches: list[str] = []

        # 交互防抖、自动滚底、命令互斥与优雅退出状态
        self._last_ctrl_c_time: float = 0.0
        self._auto_follow: bool = True
        self._command_busy: bool = False
        self._shutting_down: bool = False
        self._quit_timer: Timer | None = None
        self._quit_deadline: float = 0.0

    @property
    def _total_tokens(self) -> int:
        """返回当前会话累计输入与输出 Token 总和。"""
        return self._input_tokens + self._output_tokens

    # --- 生命周期与公开入口 ---

    def compose(self) -> ComposeResult:
        """构建主对话滚动区、回底条、实时待办/活动条、补全面板、输入区与底部双行状态栏。"""
        yield VerticalScroll(id="chat-scroll")
        yield Static("↓ 有新输出（点击或滚到底部恢复跟随）", id="jump-bottom", markup=False)
        yield TodoBar()
        yield ActivityBar()
        yield OptionList(id="slash-popup")
        with Vertical(id="composer-bar"):
            yield ComposerArea()
        yield StatusBar()

    async def on_mount(self) -> None:
        """挂载完成后监听滚动位置、渲染首屏封面或历史、恢复待办与启动告警并聚焦输入框。"""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        self.watch(scroll, "scroll_y", self._on_chat_scroll_y)
        self._refresh_hud()

        if len(self.agent.messages) > 1 or self.agent.session.summary:
            await self._replay_current_session()
        else:
            await self._mount_welcome()

        self.query_one("#todo-bar", TodoBar).set_todos(extract_latest_todos(self.agent.session))
        for warning in self._startup_warnings:
            await self._append_notice(f"⚠ {warning}", level="warning")

        self.query_one("#composer", ComposerArea).focus()

    def on_unmount(self) -> None:
        """应用卸载前停止活动定时器、无条件取消交互闸门并还原外部 Agent 钩子；仅确认空闲后关闭引擎。"""
        self._shutting_down = True
        self._turn_ui_pending = False
        self._stop_quit_timer()

        with suppress(Exception):
            self.query_one("#activity-bar", ActivityBar).stop()

        self._runner.abort_current()
        self._gate.cancel_all()
        idle: bool = self._runner.wait_idle(timeout=_QUIT_WAIT_TIMEOUT_SECONDS)
        if idle:
            self._restore_agent_hooks()
            if self._owns_engine:
                with suppress(Exception):
                    self.engine.close()

    def submit_slash_command(self, raw: str) -> None:
        """通过统一消息队列提交一条斜杠命令，供选择器弹窗回调串行分派。"""
        self.post_message(_SlashCommandSubmitted(raw))

    # --- 快捷键动作（priority=True） ---

    async def action_smart_ctrl_c(self) -> None:
        """智能 Ctrl+C：编辑区选区 > 屏幕选区 > 运行中中止 > 关闭弹窗 > 清空输入 > 1.5s 内连按退出。"""
        focused = self.focused
        if isinstance(focused, TextArea | Input) and focused.selected_text:
            _, detail = await asyncio.to_thread(copy_text, focused.selected_text, app=self)
            self.notify(detail, timeout=2.0)
            return

        selected: str | None = self.screen.get_selected_text()
        if selected:
            _, detail = await asyncio.to_thread(copy_text, selected, app=self)
            self.screen.clear_selection()
            self.notify(detail, timeout=2.0)
            return

        if self._runner.is_running:
            self._abort_active_turn()
            return

        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
            return

        composer = self.query_one("#composer", ComposerArea)
        if composer.text:
            composer.clear()
            self._prompt_history.reset_navigation()
            self._hide_slash_popup()
            self.notify("已清空输入", timeout=1.5)
            return

        now: float = time.monotonic()
        if now - self._last_ctrl_c_time <= _CTRL_C_EXIT_WINDOW_SECONDS:
            await self.action_quit_app()
            return

        self._last_ctrl_c_time = now
        self.notify("再按一次 Ctrl+C（或 Ctrl+Q）退出", timeout=1.5)

    def action_smart_escape(self) -> None:
        """智能 Esc：关闭模态弹窗 > 关闭补全面板 > 中止运行中轮次 > 清除选区 > 聚焦输入框。"""
        if isinstance(self.screen, ModalScreen):
            if isinstance(self.screen, ApproveModal):
                self.screen.dismiss("deny")
            else:
                self.screen.dismiss(None)
            return

        if self._popup_mode != "none":
            self._hide_slash_popup()
            return

        if self._runner.is_running:
            self._abort_active_turn()
            return

        if self.screen.selections:
            self.screen.clear_selection()
            return

        composer = self.query_one("#composer", ComposerArea)
        if self.focused is not composer:
            composer.focus()

    async def action_cycle_reasoning(self) -> None:
        """`Shift+Tab` 一键循环切换当前模型的推理强度档位（后台线程查元数据，不阻塞 UI）。"""
        if isinstance(self.screen, ModalScreen) or self._is_busy():
            return

        self._command_busy = True
        try:
            gateway_name: str = self.agent.gateway_name or self.engine.default_gateway_name
            model_name: str = self.agent.model
            info: ModelInfo | None = await asyncio.to_thread(
                resolve_model_info,
                self.engine,
                gateway_name,
                model_name,
                allow_list_models=True,
            )
            if self._shutting_down or self._runner.is_running:
                return

            efforts: list[str] = (
                list(info.reasoning_efforts)
                if info is not None and info.reasoning_efforts
                else list(DEFAULT_REASONING_EFFORTS)
            )
            cycle: list[str | None] = [None, *efforts]
            current: str | None = self.agent.session.reasoning_effort
            next_index: int = (cycle.index(current) + 1) % len(cycle) if current in cycle else 1
            next_effort: str | None = cycle[next_index]

            # 后台发现可能补齐了启动时未知的窗口和档位，同步更新状态栏与命令补全。
            self._context_window, self._model_efforts = self._resolve_model_caps()
            self.agent.set_reasoning_effort(next_effort)
            self._refresh_hud()
            self.notify(f"推理强度: {next_effort or '默认'}", timeout=2.0)
        finally:
            self._command_busy = False

    def action_search_history(self) -> None:
        """`Ctrl+R` 复用 `PickerModal` 对持久化输入历史执行模糊检索并回填输入框。"""
        if isinstance(self.screen, ModalScreen) or self._shutting_down:
            return

        entries: list[str] = self._prompt_history.entries
        if not entries:
            self.notify("当前没有可检索的输入历史", timeout=2.0)
            return

        # 按最新提交倒序去重，折叠多行展示
        seen: set[str] = set()
        options: list[PickerOption] = []
        for raw in reversed(entries):
            if raw in seen:
                continue
            seen.add(raw)
            one_line: str = " ↵ ".join(line.strip() for line in raw.splitlines() if line.strip())
            if len(one_line) > _MAX_HISTORY_LABEL_CHARS:
                one_line = one_line[: _MAX_HISTORY_LABEL_CHARS - 1] + "…"
            options.append(PickerOption(value=raw, label=one_line))

        modal = PickerModal(
            title="搜索输入历史 (Ctrl+R)",
            options=options,
            placeholder="输入关键词模糊过滤历史，Enter 回填输入框…",
        )
        self.push_screen(modal, self._on_history_picked)

    def action_toggle_tools(self) -> None:
        """一键展开或折叠所有工具调用卡片。"""
        self._toggle_collapsible_cards(ToolCard)

    def action_toggle_thinking(self) -> None:
        """一键展开或折叠所有思考过程块。"""
        self._toggle_collapsible_cards(ThinkingCard)

    async def action_clear_view(self) -> None:
        """清空屏幕对话视图并停止活跃流式渲染器（不删除底层会话历史）。"""
        if self._active_assistant is not None:
            await self._active_assistant.finish()

        self._active_thinking = None
        self._active_assistant = None
        self._tool_cards.clear()

        scroll = self.query_one("#chat-scroll", VerticalScroll)
        await scroll.remove_children()

    async def action_quit_app(self) -> None:
        """优雅退出：置关闭标记、发送取消信号并异步轮询工作线程排空，避免冻结 UI 事件循环。"""
        if self._shutting_down:
            return

        self._shutting_down = True
        self._runner.abort_current()
        self._dismiss_interaction_modals()

        if not self._runner.is_running:
            self.exit()
            return

        self.notify("正在等待后台任务收尾退出…", severity="warning", timeout=2.5)
        self._quit_deadline = time.monotonic() + _QUIT_WAIT_TIMEOUT_SECONDS
        self._quit_timer = self.set_interval(_QUIT_POLL_INTERVAL_SECONDS, self._poll_quit_ready)

    # --- 跨线程事件投递与消费 ---

    def _post_worker_event(self, payload: WorkerEvent) -> None:
        """供工作线程调用的线程安全事件投递入口；应用已关闭导致投递失败时立即结算交互 Future。"""
        delivered: bool = False
        with suppress(Exception):
            delivered = self.post_message(_WorkerEventMessage(payload))

        if not delivered:
            if isinstance(payload, ApproveRequested):
                self._gate.resolve_approve(payload.request_id, payload.tool_name, "deny")
            elif isinstance(payload, AskUserRequested):
                self._gate.resolve_ask(payload.request_id, None)

    async def on__worker_event_message(self, message: _WorkerEventMessage) -> None:
        """在 UI 事件循环线程内串行消费后台工作线程投递的只读事件。"""
        payload: WorkerEvent = message.payload

        # 统一前置校验活跃轮次序号，丢弃全部迟到事件（含 compact/title），防止串轮停表或污染视图
        if payload.turn_id != self._active_turn_id:
            return

        match payload:
            case CompactFinished():
                await self._handle_compact_finished(payload)
            case TitleFinished():
                await self._handle_title_finished(payload)
            case StreamTextChunk():
                await self._handle_stream_chunk(payload)
            case ToolCardStarted():
                await self._handle_tool_started(payload)
            case ToolCardFinished():
                self._handle_tool_finished(payload)
            case TodosUpdated():
                self.query_one("#todo-bar", TodoBar).set_todos(payload.items)
            case StepUsageReported():
                self._context_tokens = payload.context_tokens
                self._cache_hit_rate = self._compute_cache_hit_rate(
                    payload.context_tokens,
                    payload.cache_read_tokens,
                )
                self._refresh_hud()
            case TurnUsageDelta():
                self._input_tokens += payload.usage.total_input_tokens
                self._output_tokens += payload.usage.output_tokens
                self.query_one("#activity-bar", ActivityBar).add_output_tokens(
                    payload.usage.output_tokens
                )
                self._refresh_hud()
            case TurnNotice():
                await self._append_notice(payload.message, level=payload.level)
            case SteerInjected():
                await self._handle_steer_injected(payload)
            case ApproveRequested():
                self._open_approve_modal(payload)
            case AskUserRequested():
                self._open_ask_modal(payload)
            case TurnFinished():
                await self._handle_turn_finished(payload)

    async def _handle_stream_chunk(self, event: StreamTextChunk) -> None:
        """增量更新当前思考块或流式 Markdown 正文块，按更新前的贴底状态决定是否跟随滚动。"""
        should_follow: bool = self._capture_follow_intent()
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        activity = self.query_one("#activity-bar", ActivityBar)

        if event.kind == "thinking":
            activity.set_phase("思考中…")
            if self._active_assistant is not None:
                await self._active_assistant.finish()
                self._active_assistant = None
            if self._active_thinking is None:
                self._active_thinking = ThinkingCard(streaming=True)
                await scroll.mount(self._active_thinking)
            self._active_thinking.append_text(event.text)
        else:
            activity.set_phase("生成中…")
            if self._active_thinking is not None:
                self._active_thinking.finish()
                self._active_thinking = None
            if self._active_assistant is None:
                self._active_assistant = AssistantMessageWidget(streaming=True)
                await scroll.mount(self._active_assistant)
            await self._active_assistant.append_chunk(event.text)
            self._last_assistant_text = self._active_assistant.raw_text

        self._apply_follow_scroll(should_follow)

    async def _handle_tool_started(self, event: ToolCardStarted) -> None:
        """工具开始前闭合当前思考/正文块并挂载默认折叠的 `ToolCard`。"""
        should_follow: bool = self._capture_follow_intent()
        self.query_one("#activity-bar", ActivityBar).set_phase(f"执行 {event.name}…")

        if self._active_thinking is not None:
            self._active_thinking.finish()
            self._active_thinking = None
        if self._active_assistant is not None:
            await self._active_assistant.finish()
            self._active_assistant = None

        card = ToolCard(
            card_id=event.card_id,
            name=event.name,
            summary=event.summary,
            input_preview=event.input_preview,
            is_diff=event.is_diff,
            diff_stats=event.diff_stats,
            status="running",
        )
        self._tool_cards[event.card_id] = card

        scroll = self.query_one("#chat-scroll", VerticalScroll)
        await scroll.mount(card)
        self._apply_follow_scroll(should_follow)

    def _handle_tool_finished(self, event: ToolCardFinished) -> None:
        """按 `card_id` 闭合对应 `ToolCard` 并展示脱敏输出预览与耗时。"""
        card: ToolCard | None = self._tool_cards.get(event.card_id)
        if card is not None:
            card.mark_finished(
                success=event.success,
                summary_suffix=event.summary_suffix,
                output_preview=event.output_preview,
                elapsed_seconds=event.elapsed_seconds,
            )

    async def _handle_steer_injected(self, event: SteerInjected) -> None:
        """轮中转向消息注入历史后，闭合前段思考/正文卡片、追加用户转向消息并按实时队列深度刷新计数。"""
        should_follow: bool = self._capture_follow_intent()
        if self._active_thinking is not None:
            self._active_thinking.finish()
            self._active_thinking = None
        if self._active_assistant is not None:
            await self._active_assistant.finish()
            if self._active_assistant.raw_text.strip():
                self._last_assistant_text = self._active_assistant.raw_text
            self._active_assistant = None

        display_text: str = event.content or (
            f"[附带 {event.attachment_count} 个附件]" if event.attachment_count > 0 else ""
        )
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        await scroll.mount(UserMessageWidget(display_text))

        # 读取当前实时队列深度，避免并发新入队或已中止状态被旧事件快照覆盖
        chat_active: bool = self._runner.is_chat_running and not self.agent.aborted
        live_pending: int = self.agent.pending_steers if chat_active else 0
        self._queued_steer_count = live_pending
        activity = self.query_one("#activity-bar", ActivityBar)
        activity.set_queued_steers(live_pending)
        if chat_active:
            activity.set_phase("已注入转向，思考中…")
        self._apply_follow_scroll(should_follow)

    async def _handle_turn_finished(self, event: TurnFinished) -> None:
        """收尾流式思考与 Markdown 组件、停止活动条、清理残留交互弹窗并恢复输入焦点。"""
        self._turn_ui_pending = False
        self._queued_steer_count = 0
        should_follow: bool = self._capture_follow_intent()
        self.query_one("#activity-bar", ActivityBar).stop()
        self._dismiss_interaction_modals()

        if self._active_thinking is not None:
            self._active_thinking.finish()
            self._active_thinking = None

        if self._active_assistant is not None:
            await self._active_assistant.finish()
            if self._active_assistant.raw_text.strip():
                self._last_assistant_text = self._active_assistant.raw_text
            self._active_assistant = None

        if event.aborted:
            await self._append_notice("[已中止]", level="warning")
        elif event.title:
            self.notify(f"会话标题: {event.title}", timeout=2.5)

        self._refresh_hud()
        self._apply_follow_scroll(should_follow)
        if not self._shutting_down:
            self.query_one("#composer", ComposerArea).focus()

    async def _handle_compact_finished(self, event: CompactFinished) -> None:
        """处理后台手动压缩完成结果并更新统计与提示。"""
        self._turn_ui_pending = False
        self.query_one("#activity-bar", ActivityBar).stop()
        if event.usage.total_input_tokens > 0 or event.usage.output_tokens > 0:
            self._input_tokens += event.usage.total_input_tokens
            self._output_tokens += event.usage.output_tokens

        self._context_tokens = self._latest_context_tokens(self.agent)
        self._refresh_hud()

        if event.compacted:
            await self._append_notice(
                f"上下文压缩已完成（已归档前 {self.agent.session.offset - 1} 条历史消息）。",
                level="summary",
            )
        elif event.warning:
            await self._append_notice(f"上下文压缩失败: {event.warning}", level="warning")
        else:
            await self._append_notice("当前没有可压缩的历史上下文。", level="info")

    async def _handle_title_finished(self, event: TitleFinished) -> None:
        """处理后台 `/title` 标题生成结果。"""
        self._turn_ui_pending = False
        self.query_one("#activity-bar", ActivityBar).stop()
        self._refresh_hud()

        if event.error:
            await self._append_notice(f"生成标题失败: {event.error}", level="error")
        elif event.title:
            await self._append_notice(f"会话标题已更新: {event.title}", level="info")
        else:
            await self._append_notice("模型未返回有效标题。", level="warning")

    # --- 非阻塞审批与提问弹窗 ---

    def _open_approve_modal(self, event: ApproveRequested) -> None:
        """弹出工具权限审批弹窗并在关闭后唤醒工作线程 Future；已取消时直接丢弃。"""
        if self._shutting_down or self._gate.is_cancelled or not self._runner.is_running:
            self._gate.resolve_approve(event.request_id, event.tool_name, "deny")
            return

        modal = ApproveModal(
            tool_name=event.tool_name,
            summary=event.summary,
            input_preview=event.input_preview,
            is_diff=event.is_diff,
        )

        def _on_dismiss(decision: ApproveDecision | None) -> None:
            self._gate.resolve_approve(
                event.request_id,
                event.tool_name,
                decision or "deny",
            )

        self.push_screen(modal, _on_dismiss)

    def _open_ask_modal(self, event: AskUserRequested) -> None:
        """弹出 `ask_user` 提问弹窗并在关闭后唤醒工作线程 Future；已取消时直接丢弃。"""
        if self._shutting_down or self._gate.is_cancelled or not self._runner.is_running:
            self._gate.resolve_ask(event.request_id, None)
            return

        modal = AskUserModal(event.payload)

        def _on_dismiss(answer: str | None) -> None:
            self._gate.resolve_ask(event.request_id, answer)

        self.push_screen(modal, _on_dismiss)

    def _dismiss_interaction_modals(self) -> None:
        """中止或退出时关闭栈顶可能仍在显示的审批/提问弹窗，防止迟到交互残留。"""
        while isinstance(self.screen, ApproveModal | AskUserModal):
            current_screen = self.screen
            try:
                current_screen.dismiss(None)
            except Exception:
                break
            if self.screen is current_screen:
                break

    # --- 输入框、历史翻阅与 / 命令 / @ 路径补全交互 ---

    @on(TextArea.Changed, "#composer")
    def _on_composer_changed(self, event: TextArea.Changed) -> None:
        """根据首行 `/` 前缀、命令二级参数或光标前 `@` 路径动态显隐并过滤补全面板。"""
        composer = self.query_one("#composer", ComposerArea)
        self._prompt_history.reset_navigation()
        text: str = event.text_area.text

        # 1. 一级斜杠命令补全
        if "\n" not in text and text.startswith("/") and " " not in text:
            ranked: list[tuple[SlashCommandSpec, bool]] = match_slash_commands_ranked(
                text,
                busy=self._is_busy(),
            )
            if ranked:
                slash_options: list[Option] = []
                for spec, allowed in ranked:
                    label = Text()
                    if allowed:
                        label.append(f"{spec.name:<12}  ", style="bold")
                        label.append(spec.description)
                    else:
                        label.append(f"{spec.name:<12}  {spec.description} [运行中不可用]", style="dim")
                    slash_options.append(Option(label))

                self._show_popup(
                    mode="slash",
                    options=slash_options,
                    slash_matches=[spec for spec, _ in ranked],
                )
                return

        # 2. 二级枚举参数补全（忙碌态禁用状态变更命令的参数补全）
        arg_hit: tuple[str, list[tuple[str, str]]] | None = (
            None
            if self._is_busy()
            else match_command_arguments(
                text,
                gateways=self.engine.list_gateways(),
                profiles=[profile.name for profile in self.engine.get_all_profiles()],
                reasoning_efforts=self._model_efforts,
            )
        )
        if arg_hit is not None:
            arg_cmd, arg_matches = arg_hit
            arg_options: list[Option] = [
                Option(f"{value:<16}  {description}")
                for value, description in arg_matches
            ]
            self._show_popup(
                mode="arg",
                options=arg_options,
                arg_cmd=arg_cmd,
                arg_matches=arg_matches,
            )
            return

        # 3. 光标前 `@` 工作区路径补全
        row, col = composer.cursor_location
        if 0 <= row < composer.document.line_count:
            before_cursor: str = composer.document.get_line(row)[:col]
            at_hit: tuple[int, str] | None = extract_at_path_partial(before_cursor)
            if at_hit is not None:
                _, partial = at_hit
                path_matches: list[str] = match_workspace_paths(self.cwd, partial)
                if path_matches:
                    path_options: list[Option] = [Option(f"@{rel_path}") for rel_path in path_matches]
                    self._show_popup(
                        mode="path",
                        options=path_options,
                        path_matches=path_matches,
                    )
                    return

        self._hide_slash_popup()

    @on(TextArea.SelectionChanged, "#composer")
    def _on_composer_selection_changed(self, _event: TextArea.SelectionChanged) -> None:
        """光标离开 `@` 路径片段时及时关闭路径补全面板，避免悬停误触发。"""
        if self._popup_mode != "path":
            return

        composer = self.query_one("#composer", ComposerArea)
        row, col = composer.cursor_location
        if not (0 <= row < composer.document.line_count):
            self._hide_slash_popup()
            return

        before_cursor: str = composer.document.get_line(row)[:col]
        if extract_at_path_partial(before_cursor) is None:
            self._hide_slash_popup()

    @on(ComposerArea.HistoryNavigate)
    def _on_history_navigate(self, event: ComposerArea.HistoryNavigate) -> None:
        """响应首行 `↑` / 末行 `↓` 翻阅持久化输入历史，多行条目按方向停在首行尾或末行尾以支持连续翻阅。"""
        composer = self.query_one("#composer", ComposerArea)
        target: str | None = (
            self._prompt_history.previous(composer.text)
            if event.direction == "prev"
            else self._prompt_history.next()
        )
        if target is None:
            return

        self._hide_slash_popup()
        with composer.prevent(TextArea.Changed):
            composer.load_text(target)
            if event.direction == "prev":
                first_line_len: int = (
                    len(composer.document.get_line(0))
                    if composer.document.line_count > 0
                    else 0
                )
                composer.move_cursor((0, first_line_len))
            else:
                composer.move_cursor(composer.document.end)

    @on(ComposerArea.QuickAction)
    async def _on_composer_quick_action(self, event: ComposerArea.QuickAction) -> None:
        """响应空输入框下的 `?` 快捷帮助与 `Ctrl+D` 优雅退出。"""
        if isinstance(self.screen, ModalScreen):
            return

        if event.action == "help":
            await self._handle_slash_command("/help")
        elif event.action == "exit":
            await self.action_quit_app()

    @on(ComposerArea.SlashNavigate)
    def _on_slash_navigate(self, event: ComposerArea.SlashNavigate) -> None:
        """处理输入框在补全面板展开时转发的上下选择与 Tab/Enter 填入。"""
        popup = self.query_one("#slash-popup", OptionList)
        if self._popup_mode == "none":
            self._hide_slash_popup()
            return

        if event.action == "down":
            popup.action_cursor_down()
            self._update_popup_title()
        elif event.action == "up":
            popup.action_cursor_up()
            self._update_popup_title()
        elif event.action in ("tab", "select"):
            index: int = popup.highlighted if popup.highlighted is not None else 0
            self._select_popup_item(index, submit=(event.action == "select"))

    @on(OptionList.OptionSelected, "#slash-popup")
    def _on_slash_popup_selected(self, event: OptionList.OptionSelected) -> None:
        """鼠标点击补全项时执行斜杠命令、二级参数或插入工作区相对路径。"""
        self._select_popup_item(event.option_index, submit=True)

    @on(ComposerArea.Submitted)
    async def _on_composer_submitted(self, event: ComposerArea.Submitted) -> None:
        """空闲态发起新轮次；对话运行中普通输入直接调用 `steer()` 排队转向，无法受理时保留草稿。"""
        self._hide_slash_popup()
        cleaned: str = event.text.strip()
        if not cleaned or self._shutting_down:
            return

        if cleaned.startswith("/"):
            if not self._can_accept_input(event.text):
                self.notify("当前轮次正在运行，请先按 Esc 或 Ctrl+C 中止（输入草稿已保留）", severity="warning")
                return
            if cleaned.lower() != "/exit":
                self._prompt_history.record(event.text)
            self.query_one("#composer", ComposerArea).clear()
            await self._dispatch_user_input(event.text)
            return

        if self._runner.is_chat_running and not self._command_busy:
            if await self._steer_active_turn(cleaned):
                self._prompt_history.record(event.text)
                self.query_one("#composer", ComposerArea).clear()
            else:
                self.notify("当前轮次正在初始化或收尾，输入草稿已保留，请稍候重发", severity="warning")
            return

        if self._is_busy():
            self.notify("当前轮次正在运行，请先按 Esc 或 Ctrl+C 中止（输入草稿已保留）", severity="warning")
            return

        self._prompt_history.record(event.text)
        self.query_one("#composer", ComposerArea).clear()
        await self._start_chat_turn(cleaned)

    @on(_SlashCommandSubmitted)
    async def _on_slash_command_submitted(self, event: _SlashCommandSubmitted) -> None:
        """串行消费补全面板或选择器投递的斜杠命令消息。"""
        await self._dispatch_user_input(event.raw)

    @on(events.Click, "#jump-bottom")
    def _on_jump_bottom_clicked(self) -> None:
        """点击回底提示条时立即滚回底部并恢复自动跟随。"""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        self._auto_follow = True
        self._set_jump_hint(False)
        scroll.scroll_end(animate=False)

    # --- 补全面板、输入分派与会话启动 ---

    def _show_popup(
        self,
        *,
        mode: Literal["slash", "arg", "path"],
        options: list[Option],
        slash_matches: list[SlashCommandSpec] | None = None,
        arg_cmd: str = "",
        arg_matches: list[tuple[str, str]] | None = None,
        path_matches: list[str] | None = None,
    ) -> None:
        """统一刷新补全面板模式、候选缓存、列表条目与高亮计数标题。"""
        self._popup_mode = mode
        self._slash_matches = slash_matches or []
        self._arg_cmd = arg_cmd
        self._arg_matches = arg_matches or []
        self._path_matches = path_matches or []

        popup = self.query_one("#slash-popup", OptionList)
        popup.clear_options()
        for option in options:
            popup.add_option(option)
        popup.highlighted = 0
        popup.add_class("-visible")

        self.query_one("#composer", ComposerArea).slash_popup_visible = True
        self._update_popup_title()

    def _select_popup_item(self, index: int, *, submit: bool) -> None:
        """按当前补全面板模式与序号应用选中的命令、参数或路径项。"""
        match self._popup_mode:
            case "slash" if 0 <= index < len(self._slash_matches):
                self._apply_slash_completion(self._slash_matches[index], submit=submit)
            case "arg" if 0 <= index < len(self._arg_matches):
                value, _ = self._arg_matches[index]
                self._apply_arg_completion(self._arg_cmd, value, submit=submit)
            case "path" if 0 <= index < len(self._path_matches):
                self._apply_path_completion(self._path_matches[index])

    def _apply_slash_completion(self, spec: SlashCommandSpec, *, submit: bool) -> None:
        """填入补全后的斜杠命令并将光标移至末尾；用户按 Enter 时通过统一消息分派执行。"""
        composer = self.query_one("#composer", ComposerArea)
        self._hide_slash_popup()

        if submit:
            if not self._can_accept_input(spec.name):
                self.notify("当前有任务正在执行，请先按 Esc 或 Ctrl+C 中止", severity="warning")
                return
            if spec.name != "/exit":
                self._prompt_history.record(spec.name)
            composer.clear()
            self.post_message(_SlashCommandSubmitted(spec.name))
            return

        composer.load_text(spec.name + " ")
        composer.move_cursor(composer.document.end)
        composer.focus()

    def _apply_arg_completion(self, command: str, value: str, *, submit: bool) -> None:
        """填入或直接执行二级参数补全命令。"""
        full_command: str = f"{command} {value}"
        composer = self.query_one("#composer", ComposerArea)
        self._hide_slash_popup()

        if submit:
            if not self._can_accept_input(full_command):
                self.notify("当前有任务正在执行，请先按 Esc 或 Ctrl+C 中止", severity="warning")
                return
            self._prompt_history.record(full_command)
            composer.clear()
            self.post_message(_SlashCommandSubmitted(full_command))
            return

        composer.load_text(full_command)
        composer.move_cursor(composer.document.end)
        composer.focus()

    def _apply_path_completion(self, rel_path: str) -> None:
        """基于当前实时光标重新核验 `@partial` 区间并原地替换（目录不追空格以继续下钻）。"""
        composer = self.query_one("#composer", ComposerArea)
        self._hide_slash_popup()

        row, col = composer.cursor_location
        if not (0 <= row < composer.document.line_count):
            return

        at_hit: tuple[int, str] | None = extract_at_path_partial(composer.document.get_line(row)[:col])
        if at_hit is None:
            return

        at_col, _ = at_hit
        if rel_path.endswith("/"):
            replacement: str = f"@{rel_path}"
        elif any(ch.isspace() for ch in rel_path):
            # 含空白的文件路径使用引号包裹，与图片/路径扫描器语法保持一致
            replacement = f'@"{rel_path}" '
        else:
            replacement = f"@{rel_path} "
        composer.replace(replacement, (row, at_col), (row, col))
        composer.move_cursor((row, at_col + len(replacement)))
        composer.focus()

    def _update_popup_title(self) -> None:
        """在补全面板边框标题展示当前高亮序号与总数（如 `命令 (1/18)`）。"""
        popup = self.query_one("#slash-popup", OptionList)
        match self._popup_mode:
            case "slash":
                total = len(self._slash_matches)
                prefix = "命令"
            case "arg":
                total = len(self._arg_matches)
                prefix = f"{self._arg_cmd} 参数"
            case "path":
                total = len(self._path_matches)
                prefix = "工作区路径"
            case _:
                popup.border_title = None
                return

        if total <= 0:
            popup.border_title = None
            return

        current_index: int = (popup.highlighted if popup.highlighted is not None else 0) + 1
        popup.border_title = f"{prefix} ({current_index}/{total})"

    def _hide_slash_popup(self) -> None:
        """隐藏斜杠/参数/路径补全面板并复位状态。"""
        self._popup_mode = "none"
        self._slash_matches = []
        self._arg_cmd = ""
        self._arg_matches = []
        self._path_matches = []

        popup = self.query_one("#slash-popup", OptionList)
        popup.border_title = None
        popup.remove_class("-visible")
        self.query_one("#composer", ComposerArea).slash_popup_visible = False

    def _is_busy(self) -> bool:
        """判断是否存在在途后台推理、尚未消费的轮次终态、异步命令或退出流程。"""
        return (
            self._shutting_down
            or self._command_busy
            or self._turn_ui_pending
            or self._runner.is_running
        )

    def _can_accept_input(self, raw_text: str) -> bool:
        """判断当前状态下是否允许接受该条用户输入（对话运行中允许普通文本转向与只读/退出命令）。"""
        if self._shutting_down:
            return False

        cleaned: str = raw_text.strip()
        if cleaned.startswith("/"):
            command, _ = parse_slash_command(cleaned)
            if command in LIVE_ALLOWED_COMMANDS:
                return True
            return not self._is_busy()

        if self._runner.is_chat_running and not self._command_busy:
            return True
        return not self._is_busy()

    async def _extract_prompt_images(self, prompt: str, *, policy: PathPolicy) -> list[Attachment] | None:
        """扫描输入中的 `@image` 工作区图片引用并展示校验告警。"""
        if "@" not in prompt:
            return None
        detected, image_warnings = extract_image_attachments(prompt, policy=policy)
        for warning in image_warnings:
            await self._append_notice(warning, level="warning")
        return detected or None

    async def _steer_active_turn(self, prompt: str) -> bool:
        """向当前活跃对话轮次排队一条轮中转向消息（支持 `@image` 校验），入队成功返回 True。"""
        policy = PathPolicy(cwd=self.cwd, home_dir=self.home_dir)
        resolved_attachments: list[Attachment] | None = await self._extract_prompt_images(prompt, policy=policy)

        queued, remaining = self._runner.steer_current(prompt, attachments=resolved_attachments)
        if not queued:
            return False

        self._queued_steer_count = remaining
        self.query_one("#activity-bar", ActivityBar).set_queued_steers(remaining)
        notice: str = (
            f"已排队插话转向（当前队列 {remaining} 条，本步结束后注入）"
            if remaining > 0
            else "已提交插话转向"
        )
        self.notify(notice, timeout=2.5)
        return True

    async def _dispatch_user_input(self, text: str) -> None:
        """将输入按 `/` 前缀分派至斜杠命令、运行中转向或新一轮同步对话。"""
        cleaned: str = text.strip()
        if not cleaned or self._shutting_down:
            return

        if cleaned.startswith("/"):
            await self._handle_slash_command(cleaned)
            return

        if self._runner.is_chat_running and not self._command_busy:
            if not await self._steer_active_turn(cleaned):
                self.notify("当前轮次正在初始化或收尾，请稍候重发", severity="warning")
            return

        if self._is_busy():
            self.notify("当前轮次正在运行，请先按 Esc 或 Ctrl+C 中止", severity="warning")
            return

        await self._start_chat_turn(cleaned)

    async def _handle_slash_command(self, raw: str) -> None:
        """分派全部 TUI 斜杠命令到 `handlers.dispatch_slash_command`。"""
        await dispatch_slash_command(self, raw)

    async def _start_chat_turn(
        self,
        prompt: str,
        *,
        attachments: list[Attachment] | None = None,
        revalidate_attachments: bool = True,
    ) -> None:
        """挂载用户消息、校验 `@image` 或复用图片附件并启动后台同步 `TaskAgent.stream()`。"""
        # 确保上一轮流式卡片已闭合，防止直接调用入口或迟到终态导致跨轮内容拼接
        if self._active_thinking is not None:
            self._active_thinking.finish()
            self._active_thinking = None
        if self._active_assistant is not None:
            await self._active_assistant.finish()
            if self._active_assistant.raw_text.strip():
                self._last_assistant_text = self._active_assistant.raw_text
            self._active_assistant = None

        policy = PathPolicy(cwd=self.cwd, home_dir=self.home_dir)
        resolved_attachments: list[Attachment] | None = None

        # 校验复用附件或扫描输入中的工作区图片引用
        if attachments is not None:
            if revalidate_attachments:
                checked, image_warnings = revalidate_image_attachments(attachments, policy=policy)
                for warning in image_warnings:
                    await self._append_notice(warning, level="warning")
                resolved_attachments = checked or None
            else:
                resolved_attachments = attachments or None
        elif (detected := await self._extract_prompt_images(prompt, policy=policy)) is not None:
            resolved_attachments = detected
            self.notify(f"已附带 {len(detected)} 张图片", timeout=2.5)

        scroll = self.query_one("#chat-scroll", VerticalScroll)
        self._auto_follow = True
        self._set_jump_hint(False)

        display_prompt: str = prompt or (
            f"[附带 {len(resolved_attachments)} 个附件]" if resolved_attachments else ""
        )
        await scroll.mount(UserMessageWidget(display_prompt))
        self.call_after_refresh(scroll.scroll_end, animate=False)

        self.query_one("#activity-bar", ActivityBar).start("思考中…")
        self._active_turn_id = self._runner.start_chat_turn(
            self.agent,
            prompt,
            tracer=self._tracer,
            gate=self._gate,
            attachments=resolved_attachments,
        )
        self._turn_ui_pending = True
        self._refresh_hud()

    # --- 内部状态同步、历史回放、自动滚底与退出轮询 ---

    def _on_history_picked(self, selected: str | None) -> None:
        """历史检索确认后回填输入框并将光标置于末尾。"""
        if not selected:
            return

        composer = self.query_one("#composer", ComposerArea)
        self._hide_slash_popup()
        with composer.prevent(TextArea.Changed):
            composer.load_text(selected)
            composer.move_cursor(composer.document.end)
        composer.focus()

    def _toggle_collapsible_cards(self, card_type: type[Collapsible]) -> None:
        """统一切换同类型折叠卡片的展开/折叠状态（有任意折叠项则全部展开，否则全部折叠）。"""
        cards: list[Collapsible] = list(self.query(card_type))
        if not cards:
            return

        should_expand: bool = any(card.collapsed for card in cards)
        for card in cards:
            card.collapsed = not should_expand

    def _poll_quit_ready(self) -> None:
        """非阻塞定时检查后台任务是否已退出，完成后再离开事件循环。"""
        if not self._runner.is_running or time.monotonic() >= self._quit_deadline:
            self._stop_quit_timer()
            self.exit()

    def _stop_quit_timer(self) -> None:
        """停止退出轮询定时器。"""
        if self._quit_timer is not None:
            with suppress(Exception):
                self._quit_timer.stop()
            self._quit_timer = None

    def _abort_active_turn(self) -> None:
        """向在途后台任务发送取消信号、清空未消费转向排队、解除挂起 Future 并关闭残留交互弹窗。"""
        self._queued_steer_count = 0
        with suppress(Exception):
            self.query_one("#activity-bar", ActivityBar).set_queued_steers(0)
        self._runner.abort_current()
        self._dismiss_interaction_modals()
        self.notify("正在中止当前轮次…", severity="warning", timeout=2.0)

    def _attach_agent_hooks(self, agent: TaskAgent) -> TuiTurnTracer:
        """记录外部原有回调并为指定 `TaskAgent` 挂载 `TuiTurnTracer`、`approve` 与 `ask_handler`。"""
        self._saved_hooks = _SavedAgentHooks(
            agent=agent,
            tracer=agent.tracer,
            approve=agent.approve,
            ask_handler=agent.ask_handler,
        )
        tracer = TuiTurnTracer(
            session_id=agent.id,
            profile_name=agent.profile.name,
            cwd=self.cwd,
            log_dir=agent.engine.log_dir,
            post_event=self._post_worker_event,
        )
        agent.tracer = tracer
        agent.approve = self._gate.create_approve_callback(agent)
        agent.ask_handler = self._gate.ask_user
        return tracer

    def _restore_agent_hooks(self) -> None:
        """还原最近一次被 TUI 接管的 `TaskAgent` 原有回调，避免卸载后残留指向已关闭应用的引用。"""
        saved: _SavedAgentHooks | None = self._saved_hooks
        if saved is None:
            return
        saved.agent.tracer = saved.tracer
        saved.agent.approve = saved.approve
        saved.agent.ask_handler = saved.ask_handler
        self._saved_hooks = None

    async def _switch_active_agent(self, next_agent: TaskAgent, *, notice: str = "") -> None:
        """切换到新的 `TaskAgent`，失效旧轮事件、清理旧转向队列、还原旧回调、重置审批记忆并回放历史与待办。"""
        self._active_turn_id = 0
        self._turn_ui_pending = False
        self._queued_steer_count = 0
        self.agent.clear_steers()
        self._restore_agent_hooks()

        self.agent = next_agent
        self._gate.reset_session_memory()
        self._tracer = self._attach_agent_hooks(next_agent)

        self._input_tokens, self._output_tokens = self._sum_session_tokens(next_agent)
        self._context_tokens = self._latest_context_tokens(next_agent)
        self._context_window, self._model_efforts = self._resolve_model_caps()
        self._cache_hit_rate = self._latest_cache_hit_rate(next_agent)
        self._git_branch = detect_git_branch(self.cwd)

        await self._replay_current_session()
        if notice:
            await self._append_notice(notice, level="info")
        self._refresh_hud()
        self.query_one("#composer", ComposerArea).focus()

    async def _replay_current_session(self) -> None:
        """清空当前视图并直接从 `self.agent.session` 回放活跃历史消息、工具卡片与最新待办状态。"""
        await self.action_clear_view()
        self._last_assistant_text = ""
        self.query_one("#todo-bar", TodoBar).set_todos(extract_latest_todos(self.agent.session))

        entries = project_session_history(self.agent.session, cwd=self.cwd)
        if not entries:
            await self._mount_welcome()
            return

        scroll = self.query_one("#chat-scroll", VerticalScroll)
        for entry in entries:
            if entry.kind == "summary":
                await scroll.mount(NoticeWidget(entry.content, level="summary"))
            elif entry.kind == "user":
                await scroll.mount(UserMessageWidget(entry.content))
            elif entry.kind == "assistant":
                if entry.thinking:
                    await scroll.mount(ThinkingCard(entry.thinking, streaming=False))
                if entry.content:
                    await scroll.mount(AssistantMessageWidget(entry.content, streaming=False))
                    self._last_assistant_text = entry.content
                for idx, tool_item in enumerate(entry.tools):
                    card = ToolCard(
                        card_id=f"hist-{len(self._tool_cards)}-{idx}",
                        name=tool_item.name,
                        summary=tool_item.summary,
                        input_preview=tool_item.input_preview,
                        is_diff=tool_item.is_diff,
                        output_preview=tool_item.output_preview,
                        status=tool_item.status,
                    )
                    self._tool_cards[card.card_id] = card
                    await scroll.mount(card)

        self.call_after_refresh(scroll.scroll_end, animate=False)

    async def _mount_welcome(self) -> None:
        """空会话时在对话流顶部挂载极简 VeighNa 欢迎头（骏马剪影 + 纯文字摘要）。"""
        gateway_name: str = self.agent.gateway_name or self.engine.default_gateway_name
        skill_names: list[str] = (
            extract_loaded_skill_names(self.engine.get_skill_catalog())
            if self.agent.profile.use_skills
            else []
        )
        banner = WelcomeBanner(
            cwd=self.cwd,
            git_branch=self._git_branch,
            profile_name=self.agent.profile.name,
            gateway_name=gateway_name,
            model_name=self.agent.model,
            reasoning_effort=self.agent.reasoning_effort,
            skill_names=skill_names,
        )
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        await scroll.mount(banner)

    async def _append_notice(self, text: str, *, level: str = "info") -> None:
        """向对话区追加一条系统/告警/错误/摘要提示块。"""
        should_follow: bool = self._capture_follow_intent()
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        await scroll.mount(NoticeWidget(text, level=level))
        self._apply_follow_scroll(should_follow)

    def _refresh_hud(self) -> None:
        """同步刷新底部双行状态栏与输入框推理强度边框色。"""
        status = self.query_one("#status-bar", StatusBar)
        status.update_state(
            cwd_name=self.cwd.name or str(self.cwd),
            git_branch=self._git_branch,
            session_name=self.agent.name,
            profile_name=self.agent.profile.name,
            gateway_name=self.agent.gateway_name or self.engine.default_gateway_name,
            model_name=self.agent.model,
            reasoning_effort=self.agent.reasoning_effort,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            context_tokens=self._context_tokens,
            context_window=self._context_window,
            cache_hit_rate=self._cache_hit_rate,
            permission_mode=self.permission_mode,
            busy=self._runner.is_running,
        )

        composer = self.query_one("#composer", ComposerArea)
        composer.remove_class(*_EFFORT_CSS_CLASSES)
        effort: str = (self.agent.reasoning_effort or "").strip().lower()
        effort_class: str = f"-effort-{effort}"
        if effort_class in _EFFORT_CSS_CLASSES:
            composer.add_class(effort_class)

    def _capture_follow_intent(self) -> bool:
        """在内容增长前判定是否处于跟随贴底态（贴底且无文本选区）。"""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        has_selection: bool = bool(self.screen.selections)
        near_bottom: bool = scroll.max_scroll_y - scroll.scroll_y <= _NEAR_BOTTOM_TOLERANCE_ROWS
        self._auto_follow = near_bottom and not has_selection
        return self._auto_follow

    def _apply_follow_scroll(self, should_follow: bool) -> None:
        """布局刷新后按跟随意图滚底或显示回底提示条。"""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        if should_follow and not self.screen.selections:
            self.call_after_refresh(scroll.scroll_end, animate=False)
            self._set_jump_hint(False)
        else:
            self._set_jump_hint(True)

    def _set_jump_hint(self, visible: bool) -> None:
        """控制“有新输出”回底提示条显隐。"""
        hint = self.query_one("#jump-bottom", Static)
        hint.set_class(visible, "-visible")

    def _on_chat_scroll_y(self, scroll_y: float) -> None:
        """用户手动滚回对话区底部时自动隐藏回底提示条并恢复跟随状态。"""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        if scroll.max_scroll_y - scroll_y <= _NEAR_BOTTOM_TOLERANCE_ROWS:
            self._auto_follow = True
            self._set_jump_hint(False)

    def _resolve_model_caps(self) -> tuple[int, list[str]]:
        """查询当前模型的上下文窗口上限与受支持推理强度列表（本地静态优先，供补全零阻塞读取）。"""
        gateway_name: str = self.agent.gateway_name or self.engine.default_gateway_name
        info: ModelInfo | None = resolve_model_info(self.engine, gateway_name, self.agent.model)
        if info is None:
            return 0, []
        return max(0, info.context_window), list(info.reasoning_efforts)

    @staticmethod
    def _sum_session_tokens(agent: TaskAgent) -> tuple[int, int]:
        """分别累计历史会话中的总输入 Token 与总输出 Token。"""
        input_tokens: int = sum(message.usage.total_input_tokens for message in agent.messages)
        output_tokens: int = sum(message.usage.output_tokens for message in agent.messages)
        return input_tokens, output_tokens

    @staticmethod
    def _latest_context_tokens(agent: TaskAgent) -> int:
        """返回历史会话中最近一次助手响应的总输入 Token 数。"""
        for message in reversed(agent.messages):
            if message.usage.total_input_tokens > 0:
                return message.usage.total_input_tokens
        return 0

    @staticmethod
    def _compute_cache_hit_rate(context_tokens: int, cache_read_tokens: int) -> float | None:
        """计算 Prompt 缓存命中率百分比（未命中缓存或输入为 0 时返回 None）。"""
        if context_tokens <= 0 or cache_read_tokens <= 0:
            return None
        return min(100.0, cache_read_tokens * 100.0 / context_tokens)

    @classmethod
    def _latest_cache_hit_rate(cls, agent: TaskAgent) -> float | None:
        """返回历史会话最近一步助手响应的缓存命中率。"""
        for message in reversed(agent.messages):
            if message.usage.total_input_tokens > 0:
                return cls._compute_cache_hit_rate(
                    message.usage.total_input_tokens,
                    message.usage.cache_read_tokens,
                )
        return None


def run_tui(
    *,
    home_dir: str = "",
    cwd: Path | None = None,
    gateway: str = "",
    model: str = "",
    profile: str = "",
    reasoning: str = "",
    session_id: str = "",
    continue_last: bool = False,
    permission_mode: TuiPermissionMode = "auto_edits",
) -> None:
    """无头引导多网关引擎并启动全屏 Textual TUI（支持 `--continue`/`--resume` 续接与安全收尾）。"""
    # 1. 关闭控制台日志并引导多网关引擎
    setup_logging(enable_console=False)
    resolved_home: Path = resolve_home_dir_arg(home_dir)
    resolved_cwd: Path = cwd.resolve() if cwd is not None else Path.cwd().resolve()
    policy = PathPolicy(cwd=resolved_cwd, home_dir=resolved_home)

    startup_warnings: list[str] = []
    engine, primary_gateway = bootstrap_engine(
        home_dir=resolved_home,
        gateway_name=gateway,
        path_policy=policy,
        on_warning=startup_warnings.append,
    )

    app: VnagApp | None = None
    try:
        # 2. 续接既有会话或按 CLI 参数与默认配置创建新会话
        try:
            resumed: TaskAgent | None = resolve_resumed_agent(
                engine,
                session_id=session_id,
                continue_last=continue_last,
                path_policy=policy,
                cwd=resolved_cwd,
            )
            if resumed is not None:
                agent: TaskAgent = resumed
                apply_agent_overrides(
                    engine,
                    agent,
                    home_dir=resolved_home,
                    explicit_gateway=gateway,
                    explicit_model=model,
                    explicit_reasoning=reasoning,
                    primary_gateway=primary_gateway,
                )
            else:
                selected_profile: Profile = resolve_initial_profile(
                    engine,
                    home_dir=resolved_home,
                    explicit_profile=profile,
                )
                selected_model: str = resolve_initial_model(
                    engine,
                    home_dir=resolved_home,
                    explicit_gateway=gateway,
                    explicit_model=model,
                    primary_gateway=primary_gateway,
                )
                agent = engine.create_agent(
                    selected_profile,
                    save=True,
                    gateway_name=primary_gateway,
                    path_policy=policy,
                )
                agent.session.cwd = str(resolved_cwd)
                apply_agent_overrides(
                    engine,
                    agent,
                    home_dir=resolved_home,
                    explicit_model=selected_model,
                    explicit_reasoning=reasoning,
                    primary_gateway=primary_gateway,
                )
        except ValueError as exc:
            sys.stderr.write(f"[vnag] {exc}\n")
            raise SystemExit(EXIT_USAGE) from None

        # 3. 启动全屏 Textual 应用（引擎生命周期由外层 finally 统一托管）
        app = VnagApp(
            engine=engine,
            agent=agent,
            home_dir=resolved_home,
            cwd=resolved_cwd,
            permission_mode=permission_mode,
            owns_engine=False,
            startup_warnings=startup_warnings,
        )
        app.run()
    finally:
        # 仅在工作线程已退出或确认空闲后关闭引擎，避免与阻塞中的在途线程并发释放资源
        if app is None or app._runner.wait_idle(timeout=_QUIT_WAIT_TIMEOUT_SECONDS):
            engine.close()
