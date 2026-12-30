"""
PySide6 单会话交互主控件（SessionHeaderBar + AgentWidget）与公共符号重导出入口。

历史视图、一体式输入卡片及统一设置弹窗分别拆分至 chat.py、composer.py 与 dialog/ 子包，
本模块底部通过 __all__ 保持常用 `from vnag.gui.widget import ...` 公开符号的向后兼容。
"""


from collections.abc import Callable, Iterable
import mimetypes
from pathlib import Path
import time
from typing import Final, cast

from ..agent import TaskAgent
from ..compaction import validate_fork_prefix
from ..constant import AttachmentKind, Role
from ..engine import AgentEngine
from ..catalog import get_model_info
from ..host.completion import match_workspace_paths
from ..object import Attachment, Message, ModelInfo
from ..skill import parse_skill_name
from ..window import WindowAgent, WindowEngine
from .chat import (
    HistoryPage,
    HistoryWidget,
    QueuedMessage,
    format_attachment_text,
    get_attachment_display_name,
    get_attachment_source,
    resolve_safe_open_target,
)
from .composer import (
    AttachmentChip,
    AttachmentInputWidget,
    AttachmentPreviewWidget,
    CompletionEntry,
    ComposerWidget,
    build_at_completions,
    invoke_slash_completion,
)
from .dialog.legacy import ErrorDialog, GatewayDialog, ModelDialog, ProfileDialog, ToolDialog
from .dialog.project import configure_project_instructions
from .dialog.settings import SettingsDialog
from .history import HistoryPager, build_markdown_text, render_history
from .qt import QtCore, QtGui, QtWidgets
from .setting import get_setting, load_favorite_models
from .sidebar import project_display_name
from .style import COLOR_TEXT_SECONDARY, create_vector_icon
from .worker import CompactWorker, ModelFetchPool, ModelListWorker, StreamWorker, get_model_fetch_pool


_DEFAULT_EFFORT_CHOICES: Final[tuple[str, ...]] = ("off", "low", "medium", "high", "max")
_GUI_SLASH_COMMANDS: Final[list[tuple[str, str]]] = [
    ("/compact", "压缩早期对话历史为摘要"),
    ("/fork", "基于当前会话创建分支"),
    ("/new", "在当前项目下新建会话"),
    ("/settle", "切换当前会话收尾状态"),
    ("/export", "导出当前会话为 Markdown"),
]
_GUI_SLASH_COMMAND_SET: Final[frozenset[str]] = frozenset(command for command, _ in _GUI_SLASH_COMMANDS)
_AWAITING_MODELS_NOTICE: Final[str] = "正在加载目标服务的可用模型，请稍候"
_UNCONFIRMED_ROUTE_NOTICE: Final[str] = "当前服务暂无可用模型，请先选择模型或切换其他 AI 服务"


class SessionHeaderBar(QtWidgets.QFrame):
    """固定 50px 极简会话顶栏：会话标题、弱文字项目/智能体元信息与轻量动作区。"""

    compact_clicked: QtCore.Signal = QtCore.Signal()
    fork_clicked: QtCore.Signal = QtCore.Signal()
    settle_clicked: QtCore.Signal = QtCore.Signal()
    export_clicked: QtCore.Signal = QtCore.Signal()
    project_instructions_clicked: QtCore.Signal = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """构建紧凑 50px 极简顶栏及响应式溢出菜单。"""
        super().__init__(parent)
        self.setObjectName("vnagHeaderBar")
        self.setFixedHeight(50)

        self._full_title: str = ""
        self._full_project: str = "默认工作区"
        self._full_profile: str = ""
        self._settled: bool = False
        self._can_fork: bool = False
        self._can_compact: bool = False
        self._narrow_actions: bool = False

        # 左侧：清晰可读的会话标题（Preferred 策略避免塌缩为 0px）+ 弱文字「项目 · 智能体」
        self.title_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.title_label.setObjectName("vnagHeaderTitle")
        self.title_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.title_label.setMinimumWidth(60)

        self.meta_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.meta_label.setObjectName("vnagHeaderMeta")
        self.meta_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Maximum,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )

        # 右侧动作区：图标化压缩 / 分叉 + 收尾按钮 + 更多菜单
        self.compact_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.compact_button.setProperty("vnagIconButton", True)
        self.compact_button.setProperty("vnagGhostButton", True)
        self.compact_button.setIcon(create_vector_icon("compact", color=COLOR_TEXT_SECONDARY, size=17))
        self.compact_button.setIconSize(QtCore.QSize(17, 17))
        self.compact_button.setFixedSize(32, 32)
        self.compact_button.setToolTip("手动压缩早期对话历史为摘要")
        self.compact_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.compact_button.clicked.connect(self.compact_clicked.emit)

        self.fork_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.fork_button.setProperty("vnagIconButton", True)
        self.fork_button.setProperty("vnagGhostButton", True)
        self.fork_button.setIcon(create_vector_icon("fork", color=COLOR_TEXT_SECONDARY, size=17))
        self.fork_button.setIconSize(QtCore.QSize(17, 17))
        self.fork_button.setFixedSize(32, 32)
        self.fork_button.setToolTip("基于当前会话创建新的分支会话")
        self.fork_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.fork_button.clicked.connect(self.fork_clicked.emit)

        self.settle_button: QtWidgets.QPushButton = QtWidgets.QPushButton("收尾")
        self.settle_button.setProperty("vnagGhostButton", True)
        self.settle_button.setIcon(create_vector_icon("check", color=COLOR_TEXT_SECONDARY, size=16))
        self.settle_button.setIconSize(QtCore.QSize(16, 16))
        self.settle_button.setFixedHeight(32)
        self.settle_button.setToolTip("标记或取消会话收尾状态")
        self.settle_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.settle_button.clicked.connect(self.settle_clicked.emit)

        self.more_button: QtWidgets.QToolButton = QtWidgets.QToolButton()
        self.more_button.setProperty("vnagIconButton", True)
        self.more_button.setIcon(create_vector_icon("more", color=COLOR_TEXT_SECONDARY, size=18))
        self.more_button.setIconSize(QtCore.QSize(18, 18))
        self.more_button.setFixedSize(32, 32)
        self.more_button.setToolTip("更多会话操作")
        self.more_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.more_button.clicked.connect(self._show_more_menu)

        hbox = QtWidgets.QHBoxLayout(self)
        hbox.setContentsMargins(18, 0, 12, 0)
        hbox.setSpacing(6)
        hbox.addWidget(self.title_label, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        hbox.addSpacing(4)
        hbox.addWidget(self.meta_label, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        hbox.addStretch(1)
        hbox.addWidget(self.compact_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        hbox.addWidget(self.fork_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        hbox.addWidget(self.settle_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        hbox.addWidget(self.more_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

    def _refresh_elided_labels(self) -> None:
        """按当前顶栏实际可用宽度动态省略会话标题与元信息。"""
        meta_text: str = (
            f"{self._full_project} · {self._full_profile}"
            if self._full_profile
            else self._full_project
        )
        elided_meta: str = self.meta_label.fontMetrics().elidedText(
            meta_text, QtCore.Qt.TextElideMode.ElideRight, 200
        )
        self.meta_label.setText(elided_meta)

        right_reserve: int = 44 if self._narrow_actions else 190
        meta_reserve: int = (
            self.meta_label.fontMetrics().horizontalAdvance(elided_meta) + 18
            if self.meta_label.isVisible()
            else 0
        )
        avail: int = self.width() - right_reserve - meta_reserve - 48
        title_budget: int = max(80, min(520, avail)) if self.width() > 0 else 280
        elided_title: str = self.title_label.fontMetrics().elidedText(
            self._full_title, QtCore.Qt.TextElideMode.ElideRight, title_budget
        )
        self.title_label.setText(elided_title)

    def set_title(self, title: str) -> None:
        """更新顶栏显示的会话标题并按宽度省略。"""
        self._full_title = title
        self.title_label.setToolTip(title)
        self._refresh_elided_labels()

    def set_project(self, cwd: str) -> None:
        """更新项目工作区名称与完整路径提示。"""
        self._full_project = project_display_name(cwd)
        self.meta_label.setToolTip(cwd.strip() or "默认工作区")
        self._refresh_elided_labels()

    def set_profile(self, profile_name: str) -> None:
        """更新只读智能体配置名称。"""
        self._full_profile = profile_name
        self._refresh_elided_labels()

    def set_settled(self, settled: bool) -> None:
        """同步顶栏「收尾 / 取消收尾」按钮文案与矢量图标。"""
        self._settled = settled
        if settled:
            self.settle_button.setText("取消收尾")
            self.settle_button.setIcon(
                create_vector_icon("undo", color=COLOR_TEXT_SECONDARY, size=16)
            )
        else:
            self.settle_button.setText("收尾")
            self.settle_button.setIcon(
                create_vector_icon("check", color=COLOR_TEXT_SECONDARY, size=16)
            )

    def set_action_states(
        self,
        *,
        busy: bool,
        can_fork: bool,
        can_compact: bool,
    ) -> None:
        """根据运行状态同步顶栏动作按钮与溢出菜单项的可用性。"""
        self._can_fork = can_fork
        self._can_compact = can_compact

        self.compact_button.setEnabled(can_compact and not busy)
        self.fork_button.setEnabled(can_fork and not busy)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """按可用宽度渐进折叠元信息与次要动作按钮，保证会话标题始终清晰可读。"""
        super().resizeEvent(event)
        width: int = event.size().width()
        show_meta: bool = width >= 560
        show_actions: bool = width >= 480

        self._narrow_actions = not show_actions
        self.meta_label.setVisible(show_meta)
        self.compact_button.setVisible(show_actions)
        self.fork_button.setVisible(show_actions)
        self.settle_button.setVisible(show_actions)
        self._refresh_elided_labels()

    def _show_more_menu(self) -> None:
        """弹出更多操作菜单（导出 Markdown 及窄屏折叠项）。"""
        menu = QtWidgets.QMenu(self)

        if self._narrow_actions:
            compact_action = menu.addAction("压缩上下文")
            compact_action.setEnabled(self._can_compact)
            compact_action.triggered.connect(self.compact_clicked.emit)

            fork_action = menu.addAction("分叉会话")
            fork_action.setEnabled(self._can_fork)
            fork_action.triggered.connect(self.fork_clicked.emit)

            settle_action = menu.addAction("取消收尾" if self._settled else "收尾")
            settle_action.triggered.connect(self.settle_clicked.emit)
            menu.addSeparator()

        export_action = menu.addAction("导出 Markdown")
        export_action.triggered.connect(self.export_clicked.emit)

        project_action = menu.addAction("项目指令（AGENTS.md）")
        project_action.triggered.connect(self.project_instructions_clicked.emit)

        try:
            menu.exec(self.more_button.mapToGlobal(QtCore.QPoint(0, self.more_button.height())))
        finally:
            menu.deleteLater()


class AgentWidget(QtWidgets.QWidget):
    """单会话交互主控件（顶栏信息区 + 居中 WebEngine 历史区 + 一体式圆角输入卡）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(str, int)
    busy_changed: QtCore.Signal = QtCore.Signal(str, bool)
    turn_completed: QtCore.Signal = QtCore.Signal(str)
    settle_requested: QtCore.Signal = QtCore.Signal(str)
    export_requested: QtCore.Signal = QtCore.Signal(str)
    message_sending: QtCore.Signal = QtCore.Signal(str)
    new_session_requested: QtCore.Signal = QtCore.Signal()
    settings_requested: QtCore.Signal = QtCore.Signal(str)

    def __init__(
        self,
        engine: AgentEngine,
        agent: TaskAgent,
        update_list: Callable[[], None],
        parent: QtWidgets.QWidget | None = None,
        *,
        thread_pool: QtCore.QThreadPool | None = None,
        on_stop_ask: Callable[[str], None] | None = None,
    ) -> None:
        """初始化会话控件、绑定后台执行依赖并加载网关、模型与历史记录。"""
        super().__init__(parent)

        # 引擎、智能体与后台流式/压缩执行依赖
        self.engine: AgentEngine = engine
        self.agent: TaskAgent = agent
        self.worker: StreamWorker | None = None
        self.compact_worker: CompactWorker | None = None
        self.update_list: Callable[[], None] = update_list
        self.thread_pool: QtCore.QThreadPool = (
            thread_pool if thread_pool is not None else QtCore.QThreadPool.globalInstance()
        )
        self._on_stop_ask: Callable[[str], None] | None = on_stop_ask

        # 运行期延迟模型刷新标记、异步模型加载状态、单次复用模型快照、运行中工具队列与待发送附件
        self._pending_reload_models: bool = False
        self._configuring_project_instructions: bool = False
        self._awaiting_gateway_models: bool = False
        self._gateway_route_unconfirmed: bool = False
        self._model_pool: ModelFetchPool = get_model_fetch_pool()
        self._model_load_generation: int = 0
        self._model_worker: ModelListWorker | None = None
        self._closed: bool = False
        self._cached_models_for_efforts: list[ModelInfo] | None = None
        self._running_tools: list[str] = []
        self._queued_steer_count: int = 0
        self._pending_steer_drafts: list[tuple[str, list[Attachment]]] = []
        self._steer_view_desynced: bool = False
        self._pre_stream_summary: str = ""
        self._pre_stream_offset: int = 1
        self._pending_prompt: str = ""
        self._pending_attachments_backup: list[Attachment] = []
        self._turn_started_at: float = 0.0
        self.pending_attachments: list[Attachment] = []

        self._notice_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.setInterval(3000)
        self._notice_timer.timeout.connect(self._hide_transient_notice)

        self.init_ui()
        self.update_header(settled=False)
        self.refresh_gateways()
        self._model_pool.models_available.connect(self._on_models_available)
        self.load_favorite_models()
        self.display_history()

    @property
    def is_busy(self) -> bool:
        """返回当前会话是否正处于流式回复或上下文压缩运行中。"""
        return self.worker is not None or self.compact_worker is not None

    @property
    def awaiting_gateway_models(self) -> bool:
        """返回当前会话是否正在等待目标网关的冷缓存模型列表加载完成。"""
        return self._awaiting_gateway_models

    @property
    def gateway_route_unconfirmed(self) -> bool:
        """返回多网关冷加载或跨网关切换后是否尚未匹配到当前服务的可用模型。"""
        return self._gateway_route_unconfirmed

    def _check_gateway_route_ready(self) -> bool:
        """检查目标网关模型是否已加载并确认；未就绪时给出瞬时提示。"""
        if self._awaiting_gateway_models:
            self._show_transient_notice(_AWAITING_MODELS_NOTICE)
            return False
        if self._gateway_route_unconfirmed:
            self._show_transient_notice(_UNCONFIRMED_ROUTE_NOTICE)
            return False
        return True

    # --- 界面初始化 ---

    def init_ui(self) -> None:
        """组合 SessionHeaderBar、HistoryWidget 与 ComposerWidget，保留全部既有属性别名。"""
        # 1. 顶部 50px 紧凑会话栏
        self.header_bar: SessionHeaderBar = SessionHeaderBar(self)
        self.header_bar.compact_clicked.connect(self.compact_context)
        self.header_bar.fork_clicked.connect(self._on_fork_button_clicked)
        self.header_bar.settle_clicked.connect(lambda: self.settle_requested.emit(self.agent.id))
        self.header_bar.export_clicked.connect(lambda: self.export_requested.emit(self.agent.id))
        self.header_bar.project_instructions_clicked.connect(self._configure_project_instructions)

        self.compact_button: QtWidgets.QPushButton = self.header_bar.compact_button
        self.fork_button: QtWidgets.QPushButton = self.header_bar.fork_button
        self.settle_button: QtWidgets.QPushButton = self.header_bar.settle_button

        # 2. 会话历史视图
        self.history_widget: HistoryWidget = HistoryWidget(profile_name=self.agent.profile.name)
        self.history_widget.fork_requested.connect(self._on_history_fork_requested)
        self.history_widget.file_open_requested.connect(self._on_file_open_requested)
        self._history_pager: HistoryPager | None = None
        if isinstance(self.agent, WindowAgent) and isinstance(self.engine, WindowEngine) and self.agent.save:
            self._history_pager = HistoryPager(
                self.engine, self.agent, self.history_widget, self._show_transient_notice, self,
            )

        # 3. 与 820px 正文中轴对齐的一体式圆角输入卡片（组合模型选择器、@ / 补全与圆形发送/停止）
        self.composer_widget: ComposerWidget = ComposerWidget(self)
        self.composer_widget.set_zoom_factor(self.history_widget.zoomFactor())
        self.composer_widget.configure_models_requested.connect(
            lambda: self.settings_requested.emit("model")
        )
        self.composer_widget.completion_popup.entry_activated.connect(self._apply_completion_entry)
        self.history_widget.zoom_changed.connect(self.composer_widget.set_zoom_factor)

        self.gateway_combo: QtWidgets.QComboBox = self.composer_widget.gateway_combo
        self.gateway_combo.currentTextChanged.connect(self.on_gateway_changed)

        self.model_combo: QtWidgets.QComboBox = self.composer_widget.model_combo
        self.model_combo.currentTextChanged.connect(self.on_model_changed)

        self.effort_combo: QtWidgets.QComboBox = self.composer_widget.effort_combo
        self.effort_combo.currentIndexChanged.connect(self.on_effort_changed)

        self.tool_label: QtWidgets.QLabel = self.composer_widget.tool_label
        self.input_widget: AttachmentInputWidget = self.composer_widget.input_widget
        self.input_widget.installEventFilter(self)
        self.input_widget.attachment_paths_added.connect(self.add_attachment_paths)
        self.input_widget.textChanged.connect(self._update_input_completions)

        self.attachment_preview_widget: AttachmentPreviewWidget = (
            self.composer_widget.attachment_preview_widget
        )
        self.attachment_preview_widget.attachment_removed.connect(self.remove_attachment)

        self.attach_button: QtWidgets.QPushButton = self.composer_widget.attach_button
        self.attach_button.clicked.connect(self.select_attachments)

        self.send_button: QtWidgets.QPushButton = self.composer_widget.send_button
        self.send_button.clicked.connect(self.send_message)

        self.stop_button: QtWidgets.QPushButton = self.composer_widget.stop_button
        self.stop_button.clicked.connect(self.stop_stream)

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)
        vbox.addWidget(self.header_bar)
        if self._history_pager is not None:
            vbox.addWidget(self._history_pager)
        vbox.addWidget(self.history_widget, 1)
        vbox.addWidget(self.composer_widget)

    def update_header(self, *, settled: bool | None = None) -> None:
        """同步顶栏标题、项目路径胶囊、Profile 徽标及可选收尾状态。"""
        self.header_bar.set_title(self.agent.name)
        self.header_bar.set_project(self.agent.session.cwd)
        self.header_bar.set_profile(self.agent.profile.name)
        if settled is not None:
            self.header_bar.set_settled(settled)

    # --- 历史渲染、摘要分隔卡、分叉与 Markdown 导出 ---

    def _safe_fork_prefix_len(self, prefix_len: int) -> int:
        """校验给定前缀长度是否为合法工具平衡分叉点；不合法时返回 0。"""
        local_limit = prefix_len - (self.agent.message_count - len(self.agent.messages))

        try:
            validate_fork_prefix(self.agent.messages, local_limit)
        except ValueError:
            return 0
        return prefix_len

    def _on_history_fork_requested(self, prefix_len: int) -> None:
        """转发消息气泡的「从此处分叉」请求（流式、压缩或目标模型未就绪期间忽略）。"""
        if self.is_busy or not self._check_gateway_route_ready():
            return

        self.fork_requested.emit(self.agent.id, prefix_len)

    def _on_file_open_requested(self, raw_path: str) -> None:
        """在当前会话 PathPolicy 约束下安全打开文件芯片（可执行/脚本只定位所在目录）。"""
        cwd_str: str = self.agent.session.cwd.strip()
        workspace_cwd: Path | None = Path(cwd_str) if cwd_str else None
        target, opened_parent = resolve_safe_open_target(
            raw_path,
            path_policy=self.agent.path_policy,
            workspace_cwd=workspace_cwd,
        )
        if target is None:
            self._show_transient_notice("无法打开工作区外或受保护的文件路径")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target)))
        if opened_parent:
            self._show_transient_notice(f"已定位至脚本所在目录：{target.name}")

    def _workspace_cwd_path(self) -> Path | None:
        if self.agent.path_policy is not None:
            return self.agent.path_policy.cwd
        cwd_str: str = self.agent.session.cwd.strip()
        if cwd_str:
            candidate = Path(cwd_str)
            if candidate.is_dir():
                return candidate
        return None

    def _update_input_completions(self) -> None:
        """根据输入框光标前文本动态刷新 `@` 工作区文件与 `/` 命令/技能补全浮层。"""
        if self.compact_worker is not None or not self.input_widget.hasFocus():
            self.composer_widget.completion_popup.hide()
            return

        text: str = self.input_widget.toPlainText()
        cursor_pos: int = self.input_widget.textCursor().position()

        entries: list[CompletionEntry] = build_at_completions(
            text,
            cursor_pos,
            self._workspace_cwd_path(),
            lambda cwd, partial: match_workspace_paths(cwd, partial, limit=12),
        )
        if not entries and not self.is_busy and text.startswith("/"):
            # 当前会话的点名目录包含仅限手动调用的技能。
            skills: list[tuple[str, str]] = list(self.agent.get_user_skills().items())
            entries = invoke_slash_completion(text, cursor_pos, _GUI_SLASH_COMMANDS, skills)

        self.composer_widget.completion_popup.show_entries(entries, self.composer_widget.card)

    def _apply_completion_entry(self, entry: CompletionEntry) -> None:
        """将用户选中的补全条目替换写入输入框（目录项继续下钻补全）。"""
        cursor: QtGui.QTextCursor = self.input_widget.textCursor()
        cursor.setPosition(entry.replace_start)
        cursor.setPosition(entry.replace_end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(entry.insert_text)
        self.input_widget.setTextCursor(cursor)
        self.input_widget.setFocus()
        if entry.kind == "dir":
            self._update_input_completions()
        else:
            self.composer_widget.completion_popup.hide()

    def _try_execute_gui_slash(self, text: str) -> bool:
        """拦截并执行精确匹配的 GUI 快捷斜杠命令；非命令返回 False。"""
        cmd: str = text.strip().lower()
        handlers: dict[str, Callable[[], None]] = {
            "/compact": self.compact_context,
            "/fork": self._on_fork_button_clicked,
            "/new": self.new_session_requested.emit,
            "/settle": lambda: self.settle_requested.emit(self.agent.id),
            "/export": lambda: self.export_requested.emit(self.agent.id),
        }
        handler: Callable[[], None] | None = handlers.get(cmd)
        if handler is None:
            return False

        self.input_widget.clear()
        handler()
        return True

    def _on_fork_button_clicked(self) -> None:
        """转发顶栏按钮的当前会话分叉请求。"""
        if self.is_busy or not self._check_gateway_route_ready():
            return

        self.fork_requested.emit(self.agent.id, 0)

    def display_history(self) -> None:
        """重绘完整 SDK 列表，或读取官方窗口引擎已提交的最新一页。"""
        if self._history_pager is None:
            render_history(self.history_widget, self.agent.session, self.agent.messages)
        else:
            self._history_pager.show_latest()

        self.update_buttons()

    def build_markdown_text(self) -> str:
        """导出全部用户与助手正文，包含浏览页之外的消息。"""
        messages: Iterable[Message] = self.agent.messages
        revision = self.agent.storage_revision
        if isinstance(self.agent, WindowAgent) and isinstance(self.engine, WindowEngine) and revision is not None:
            messages = self.engine.iter_history(self.agent.id, revision=revision)

        return build_markdown_text(self.agent.name, messages)

    # --- 消息发送、上下文压缩、中止与轮次操作 ---

    def _show_transient_notice(self, text: str) -> None:
        """在悬浮提示胶囊中展示 3 秒后自动隐藏的非阻断提示。"""
        self._notice_timer.stop()
        self.tool_label.setText(text)
        self.tool_label.setVisible(True)
        self._notice_timer.start()

    def _hide_transient_notice(self) -> None:
        """定时隐藏瞬时提示（若当前存在运行中工具、排队转向或压缩任务则恢复对应状态文案）。"""
        if self.compact_worker is not None:
            return
        if self._running_tools or self._queued_steer_count > 0:
            self._update_tool_label()
            return
        self.tool_label.hide()

    def _restore_steer_drafts(self, drafts: list[tuple[str, list[Attachment]]]) -> None:
        """将停止时未消费的轮中转向文本与附件回填至输入框，不覆盖用户已输入的新草稿。"""
        restored_texts: list[str] = [text for text, _ in drafts if text]
        if restored_texts:
            current: str = self.input_widget.toPlainText().strip()
            if current:
                restored_texts.append(current)
            self.input_widget.setPlainText("\n\n".join(restored_texts))

        seen: set[str] = {att.path for att in self.pending_attachments if att.path}
        restored: list[Attachment] = []
        for _, atts in drafts:
            for att in atts:
                if not att.path or att.path not in seen:
                    if att.path:
                        seen.add(att.path)
                    restored.append(att)
        if restored:
            self.pending_attachments = [*restored, *self.pending_attachments]
            self.refresh_attachment_preview()

    def clear_pending_steers(self, *, restore_draft: bool = False) -> int:
        """清空当前会话尚未注入的轮中转向队列并刷新提示状态；按需回填未消费草稿。"""
        self.composer_widget.completion_popup.hide()
        cleared: int = self.agent.clear_steers()
        restored: list[tuple[str, list[Attachment]]] = (
            self._pending_steer_drafts[-cleared:] if restore_draft and cleared > 0 else []
        )
        self._pending_steer_drafts.clear()
        self._queued_steer_count = 0
        if restored:
            self._restore_steer_drafts(restored)
        if self.compact_worker is None:
            self._update_tool_label()
        return cleared

    def _steer_active_stream(self, text: str, attachments: list[Attachment]) -> None:
        """轮中可以插话，技能点名必须等到下一轮。"""
        if not attachments and text.lower() in _GUI_SLASH_COMMAND_SET:
            self._show_transient_notice("运行中暂不支持该斜杠命令，请先停止当前任务")
            return

        name = parse_skill_name(text)
        if name and not _is_gui_command_name(name) and name in self.agent.get_user_skills():
            self._show_transient_notice("运行中暂不支持技能调用，请先停止当前任务")
            return

        if not self.agent.steer(text, attachments or None):
            self._show_transient_notice("当前轮次正在初始化或收尾，草稿已保留，请稍候重发")
            return

        self._pending_steer_drafts.append((text, list(attachments)))
        self.input_widget.clear()
        self.clear_attachments()
        self._queued_steer_count = self.agent.pending_steers
        self._update_tool_label()

    def _configure_project_instructions(self) -> None:
        """仅在会话空闲且目标模型就绪时允许管理项目指令，确认弹窗期间延后异步模型刷新以防切换接收模型。"""
        if self.is_busy:
            self._show_transient_notice("请等待本轮结束后管理项目指令")
            return
        if not self._check_gateway_route_ready():
            return

        self._configuring_project_instructions = True
        try:
            configure_project_instructions(self, self.agent)
        finally:
            self._configuring_project_instructions = False
            if self._pending_reload_models and not self._closed and not self.is_busy:
                self._pending_reload_models = False
                self.load_favorite_models()

    def _project_instructions_ready(self) -> bool:
        """保留待确认会话的草稿，显式选择后才能恢复业务推理。"""
        if self.agent.session.project_source is not None and self.agent.project_instructions is None:
            self._configure_project_instructions()
        return self.agent.session.project_source is None or self.agent.project_instructions is not None

    def send_message(self) -> None:
        """校验配置后启动新一轮。运行中允许普通插话，技能点名保留在输入框中。"""
        if self.compact_worker is not None:
            return

        text: str = self.input_widget.toPlainText().strip()
        attachments: list[Attachment] = list(self.pending_attachments)
        if not text and not attachments:
            return

        self.composer_widget.completion_popup.hide()

        if self.worker is not None:
            self._steer_active_stream(text, attachments)
            return

        if self._awaiting_gateway_models:
            self._show_transient_notice(f"{_AWAITING_MODELS_NOTICE}重发")
            return

        gateway_name: str | None = self.agent.gateway_name or None
        if (
            not get_setting("gateway_type")
            and not gateway_name
            and not self.engine.get_cached_models()
            and not self.model_combo.currentText()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "AI服务未配置",
                "请先在【设置 - AI 服务与模型】配置 AI 服务",
            )
            return

        model: str = self.model_combo.currentText()
        if not model:
            QtWidgets.QMessageBox.warning(
                self,
                "模型未选择",
                "请先在【设置 - AI 服务与模型】配置常用模型",
            )
            return

        if not attachments and self._try_execute_gui_slash(text):
            return

        if not self._project_instructions_ready():
            return

        if self._history_pager is not None and not self._history_pager.prepare_live():
            return

        self._notice_timer.stop()
        self.tool_label.hide()
        self.input_widget.clear()
        self._queued_steer_count = 0
        self._pending_steer_drafts.clear()
        self._steer_view_desynced = False
        self._pre_stream_summary = self.agent.session.summary
        self._pre_stream_offset = self.agent.history_offset
        self._pending_prompt = text
        self._pending_attachments_backup = list(attachments)
        self._turn_started_at = time.monotonic()

        self.message_sending.emit(self.agent.id)

        self.history_widget.append_message(Role.USER, text, attachments=attachments)
        self.clear_attachments()
        self.history_widget.start_stream()

        # 带参数或附件的宿主命令仍作为普通文本发送，不能意外触发同名技能。
        is_command = _is_gui_command_name(parse_skill_name(text))
        worker = StreamWorker(self.agent, text, attachments, user_input=not is_command)

        # 后台信号排队投递，统一由 finished 回调解锁界面并清空 self.worker。
        worker.signals.content.connect(self.on_stream_content)
        worker.signals.thinking.connect(self.on_stream_thinking)
        worker.signals.usage.connect(self.on_stream_usage)
        worker.signals.finished.connect(self.on_stream_finished)
        worker.signals.error.connect(self.on_stream_error)
        worker.signals.title.connect(self.on_title_generated)
        worker.signals.tool_start.connect(self.on_tool_start)
        worker.signals.tool_detail.connect(self.on_tool_end)
        worker.signals.warning.connect(self.on_warning)
        worker.signals.steer_injected.connect(self.on_steer_injected)

        self.worker = worker
        self.composer_widget.set_busy(True, allow_steer=True)
        self.update_buttons()
        self.busy_changed.emit(self.agent.id, True)
        self.thread_pool.start(worker)

    def compact_context(self) -> None:
        """在后台线程池中启动 CompactWorker 手动压缩早期对话历史。"""
        if self.is_busy or not self._check_gateway_route_ready():
            return

        if len(self.agent.messages) <= 1:
            self._show_transient_notice("当前没有可压缩的历史消息")
            return

        if not self._project_instructions_ready():
            return

        self._notice_timer.stop()
        worker: CompactWorker = CompactWorker(self.agent)
        worker.signals.finished.connect(self.on_compact_finished)

        self.compact_worker = worker
        self.tool_label.setText("正在压缩上下文摘要...")
        self.tool_label.setVisible(True)
        self.composer_widget.set_busy(True)
        self.update_buttons()
        self.busy_changed.emit(self.agent.id, True)
        self.thread_pool.start(worker)

    def on_compact_finished(
        self,
        compacted: bool,
        warning: str,
        _input_tokens: int,
        _output_tokens: int,
    ) -> None:
        """处理后台上下文压缩结束：成功重绘分隔卡、失败显式弹窗、无需压缩短暂提示。"""
        self.compact_worker = None
        self.tool_label.hide()
        self.composer_widget.set_busy(False)
        self.update_buttons()
        self.busy_changed.emit(self.agent.id, False)

        if self._pending_reload_models:
            self._pending_reload_models = False
            self.load_favorite_models()

        if compacted:
            self.display_history()
        elif warning:
            dialog = ErrorDialog("上下文压缩失败：", warning, self)
            dialog.exec()
        elif not self.agent.aborted:
            self._show_transient_notice("当前对话历史无需压缩")

    def stop_stream(self) -> None:
        """停止在途流式回复或上下文压缩任务，回填未消费转向草稿并关闭挂起的交互提问弹窗。"""
        self.clear_pending_steers(restore_draft=True)
        if self.worker is not None:
            self.worker.stop()
        if self.compact_worker is not None:
            self.compact_worker.stop()
        if self._on_stop_ask is not None:
            self._on_stop_ask(self.agent.id)

    def cleanup(self) -> None:
        """释放控件内定时器、取消在途模型查询、清空转向队列并释放 WebEngine 页面资源。"""
        self._closed = True
        self._model_load_generation += 1
        if self._model_worker is not None:
            self._model_worker.cancel()
            self._model_worker = None
        self._notice_timer.stop()
        self.clear_pending_steers()
        self.history_widget.cleanup()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """控件关闭时同步释放定时器与 WebEngine 页面资源。"""
        self.cleanup()
        super().closeEvent(event)

    def update_buttons(self) -> None:
        """按当前忙碌状态与历史内容同步功能按钮、顶栏与下拉框可用状态。"""
        running: bool = self.is_busy
        if self._history_pager is not None:
            self._history_pager.sync_controls(busy=running)
        count = self.agent.message_count
        route_ready: bool = not self._awaiting_gateway_models and not self._gateway_route_unconfirmed
        can_fork: bool = not running and route_ready and count > 1
        can_compact: bool = not running and route_ready and len(self.agent.messages) > 1

        self.header_bar.set_action_states(
            busy=running,
            can_fork=can_fork,
            can_compact=can_compact,
        )
        # 流式回复期间保持输入框可编辑以支持插话转向，仅在上下文压缩期间只读锁定
        self.input_widget.setReadOnly(self.compact_worker is not None)

    # --- 附件管理与键盘输入事件 ---

    def select_attachments(self) -> None:
        """弹出文件对话框选择待发送附件。"""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "选择附件",
            "",
            "Images (*.png *.jpg *.jpeg *.gif *.webp *.bmp);;All files (*)",
        )
        if not paths:
            return
        self.add_attachment_paths(paths)

    def add_attachment_paths(self, paths: list[str]) -> None:
        """将本地路径列表去重并转换为附件加入待发送列表。"""
        existing_paths: set[str] = {
            attachment.path
            for attachment in self.pending_attachments
            if attachment.path
        }
        for path in paths:
            if path in existing_paths:
                continue

            mime: str = mimetypes.guess_type(path)[0] or ""
            kind: AttachmentKind = (
                AttachmentKind.IMAGE if mime.startswith("image/") else AttachmentKind.FILE
            )
            self.pending_attachments.append(
                Attachment(
                    kind=kind,
                    name=Path(path).name,
                    mime=mime,
                    path=path,
                )
            )
            existing_paths.add(path)

        self.refresh_attachment_preview()

    def clear_attachments(self) -> None:
        """清空待发送附件并隐藏预览区。"""
        self.pending_attachments.clear()
        self.refresh_attachment_preview()

    def remove_attachment(self, index: int) -> None:
        """按索引移除单个待发送附件。"""
        if index < 0 or index >= len(self.pending_attachments):
            return
        del self.pending_attachments[index]
        self.refresh_attachment_preview()

    def refresh_attachment_preview(self) -> None:
        """刷新附件预览区卡片、发送按钮亮暗态与按钮提示文案。"""
        self.attachment_preview_widget.set_attachments(self.pending_attachments)
        attachment_count: int = len(self.pending_attachments)
        self.composer_widget.set_has_attachments(attachment_count > 0)
        if attachment_count:
            self.attach_button.setToolTip(f"已添加 {attachment_count} 个附件")
        else:
            self.attach_button.setToolTip("添加图片或文件")

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """拦截输入框补全浮层导航与回车发送（Shift+Enter 换行；压缩中禁用，流式运行中触发轮中转向）。"""
        if obj is self.input_widget and event.type() == QtCore.QEvent.Type.KeyPress:
            key_event: QtGui.QKeyEvent = cast(QtGui.QKeyEvent, event)
            popup = self.composer_widget.completion_popup
            if popup.isVisible():
                key = key_event.key()
                if key == QtCore.Qt.Key.Key_Up:
                    popup.move_selection(-1)
                    return True
                if key == QtCore.Qt.Key.Key_Down:
                    popup.move_selection(1)
                    return True
                if key == QtCore.Qt.Key.Key_Escape:
                    popup.hide()
                    return True
                if key in (
                    QtCore.Qt.Key.Key_Tab,
                    QtCore.Qt.Key.Key_Return,
                    QtCore.Qt.Key.Key_Enter,
                ):
                    entry = popup.current_entry()
                    if entry is not None:
                        self._apply_completion_entry(entry)
                        return True
            if (
                key_event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter)
                and not (key_event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
                and self.compact_worker is None
            ):
                self.send_message()
                return True
        return bool(super().eventFilter(obj, event))

    # --- 流式回调与工具状态展示 ---

    def on_stream_content(self, content: str) -> None:
        """处理数据流返回的 content 数据块。"""
        self.history_widget.update_content(content)

    def on_stream_thinking(self, thinking_delta: str) -> None:
        """处理数据流返回的 thinking 数据块。"""
        self.history_widget.update_thinking(thinking_delta)

    def on_stream_usage(self, input_tokens: int, output_tokens: int) -> None:
        """处理数据流返回的 Token 使用量。"""
        self.history_widget.update_usage(input_tokens, output_tokens)

    def on_stream_finished(self) -> None:
        """处理数据流结束事件（统一收口流式控件状态、自动压缩同步、排队取消回滚与延迟模型刷新）。"""
        finished_worker: StreamWorker | None = self.worker
        self.worker = None
        self._notice_timer.stop()

        queued_cancelled: bool = (
            finished_worker is not None
            and finished_worker.stopped
            and not finished_worker.started
        )

        if queued_cancelled:
            self._running_tools.clear()
            self.tool_label.hide()
            self.display_history()
            # 排队未进入引擎即被停止时恢复草稿与附件，避免用户输入凭空丢失
            if not self.input_widget.toPlainText().strip() and self._pending_prompt:
                self.input_widget.setPlainText(self._pending_prompt)
            if not self.pending_attachments and self._pending_attachments_backup:
                self.pending_attachments = list(self._pending_attachments_backup)
                self.refresh_attachment_preview()
        elif (
            self._running_tools
            or self._reply_history_changed()
            or self._steer_view_desynced
            or (
                self.agent.aborted
                and self.agent.messages
                and self.agent.messages[-1].tool_results
            )
        ):
            self._running_tools.clear()
            self.tool_label.hide()
            self.display_history()
        else:
            self._finish_reply_view()

        self._queued_steer_count = 0
        self._pending_steer_drafts.clear()
        self._steer_view_desynced = False
        self._turn_started_at = 0.0
        self._pending_prompt = ""
        self._pending_attachments_backup = []

        self.composer_widget.set_busy(False)
        self.update_buttons()
        self._update_tool_label()

        if self._pending_reload_models:
            self._pending_reload_models = False
            self.load_favorite_models()

        self.busy_changed.emit(self.agent.id, False)
        if finished_worker is not None and (
            finished_worker.produced_reply
            and not finished_worker.stopped
            and not finished_worker.had_error
        ):
            self.turn_completed.emit(self.agent.id)

    def _reply_history_changed(self) -> bool:
        """检查本轮压缩或追加是否需要重新读取历史页。"""
        offset = self.agent.history_offset
        if offset != self._pre_stream_offset or self.agent.session.summary != self._pre_stream_summary:
            return True

        pager = self._history_pager
        return pager is not None and pager.needs_refresh()

    def _finish_reply_view(self) -> None:
        """提交流式气泡和最新页的位置，保留实时记录的耗时。"""
        count = self.agent.message_count
        prefix_len = self._safe_fork_prefix_len(count)
        elapsed_seconds = max(0.0, time.monotonic() - self._turn_started_at) if self._turn_started_at else 0.0
        self.history_widget.finish_stream(fork_prefix_len=prefix_len, elapsed_seconds=elapsed_seconds)
        if self._history_pager is not None:
            self._history_pager.settle_live_page()

    def on_stream_error(self, error_msg: str) -> None:
        """处理数据流错误事件（流收尾由随后的 finished 信号统一处理）。"""
        dialog = ErrorDialog("流式请求失败：", error_msg, self)
        dialog.exec()

    def _update_tool_label(self) -> None:
        """根据运行中工具列表与轮中转向排队数量刷新悬浮状态胶囊文案与显隐。"""
        self._notice_timer.stop()
        parts: list[str] = []
        if self._running_tools:
            parts.append("正在执行 " + "、".join(self._running_tools))
        if self._queued_steer_count > 0:
            parts.append(f"已排队 {self._queued_steer_count} 条转向消息（本步结束后注入）")
        if parts:
            self.tool_label.setText("  ·  ".join(parts))
            self.tool_label.setVisible(True)
        else:
            self.tool_label.hide()

    def on_steer_injected(
        self,
        content: str,
        raw_attachments: object,
        _remaining: int,
        prefix_len: int = 0,
    ) -> None:
        """在轮中转向消息注入历史后，按前段安全分叉边界闭合助手输出、渲染转向气泡并开启新回复流。"""
        if self.worker is None:
            return
        if self.agent.aborted:
            # 转向消息已落盘但本轮在主线程消费信号前中止/报错：标记视图失步，交由 on_stream_finished 回放历史补齐气泡
            self._steer_view_desynced = True
            return

        parsed_attachments: list[Attachment] = []
        if isinstance(raw_attachments, list):
            for item in raw_attachments:
                if isinstance(item, Attachment):
                    parsed_attachments.append(item)
                elif isinstance(item, dict):
                    parsed_attachments.append(Attachment.model_validate(item))

        safe_prefix: int = self._safe_fork_prefix_len(prefix_len) if prefix_len > 0 else 0
        self.history_widget.finish_stream(fork_prefix_len=safe_prefix)
        self.history_widget.append_message(Role.USER, content, attachments=parsed_attachments)
        self.history_widget.start_stream()

        # 读取实时排队深度，防止并发新入队或停止清零后被迟到事件快照覆盖回退
        self._queued_steer_count = self.agent.pending_steers
        self._update_tool_label()
        if not self._running_tools and self._queued_steer_count == 0:
            self._show_transient_notice("已注入轮中转向消息")

    def on_tool_start(self, tool_name: str) -> None:
        """显示当前正在执行的工具。"""
        self._running_tools.append(tool_name)
        self._update_tool_label()

    def on_tool_end(
        self,
        tool_name: str,
        success: bool,
        args_summary: str = "",
        args_json: str = "",
    ) -> None:
        """展示工具名称、状态与可展开的脱敏传参详情，不展示工具结果正文。"""
        if tool_name in self._running_tools:
            self._running_tools.remove(tool_name)
        self._update_tool_label()
        self.history_widget.append_tool_event(tool_name, success, args_summary, args_json)

    def on_warning(self, message: str) -> None:
        """处理系统警告事件并追加至当前回复视图。"""
        self.history_widget.update_content(f"\n[警告: {message}]\n")

    def on_title_generated(self, title: str) -> None:
        """处理首轮自动标题生成完成事件并同步顶栏与会话列表（若用户已手工改名则不覆盖）。"""
        if self.agent.name != "默认会话":
            return
        self.agent.rename(title)
        self.header_bar.set_title(title)
        self.update_list()

    # --- 网关、模型与推理强度选择 ---

    def refresh_gateways(self) -> None:
        """刷新可选 AI 服务网关下拉框（单网关自动隐藏但保留控件实例）。"""
        gateways: list[str] = self.engine.list_gateways()
        target: str = self.agent.gateway_name or self.engine.default_gateway_name

        self.gateway_combo.blockSignals(True)
        self.gateway_combo.clear()
        self.gateway_combo.addItems(gateways)
        if target in gateways:
            self.gateway_combo.setCurrentText(target)
        elif target:
            self.gateway_combo.addItem(target)
            self.gateway_combo.setCurrentText(target)
        elif gateways:
            self.gateway_combo.setCurrentIndex(0)

        has_multiple: bool = self.gateway_combo.count() > 1
        self.gateway_combo.setEnabled(not self.is_busy and has_multiple)
        self.gateway_combo.blockSignals(False)
        self.composer_widget.refresh_model_trigger()

    def on_gateway_changed(self, gateway_name: str) -> None:
        """切换当前会话绑定的网关，并刷新该网关可用模型与推理强度选项。"""
        if not gateway_name:
            return
        effective_target: str | None = (
            None if gateway_name == self.engine.default_gateway_name else gateway_name
        )
        if self.agent.project_instructions is not None and gateway_name != (
            self.agent.gateway_name or self.engine.default_gateway_name
        ):
            self.refresh_gateways()
            self._show_transient_notice("请先关闭项目指令（AGENTS.md），再切换网关")
            return

        try:
            self.agent.set_gateway(effective_target)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "切换网关失败", str(exc))
            self.refresh_gateways()
            return

        self._awaiting_gateway_models = True
        self._gateway_route_unconfirmed = True
        self.load_favorite_models()

    def on_model_changed(self, model: str) -> None:
        """处理模型变更并刷新推理强度档位。"""
        if self.agent.project_instructions is not None and model != self.agent.model:
            with QtCore.QSignalBlocker(self.model_combo):
                if self.model_combo.findText(self.agent.model) < 0:
                    self.model_combo.addItem(self.agent.model)
                self.model_combo.setCurrentText(self.agent.model)
            self._show_transient_notice("请先关闭项目指令（AGENTS.md），再切换模型")
        elif model:
            self.agent.set_model(model)
            if self._gateway_route_unconfirmed:
                self._gateway_route_unconfirmed = False
                self.update_buttons()
        self.refresh_reasoning_efforts()

    def on_effort_changed(self, index: int) -> None:
        """处理会话级推理强度切换并持久化。"""
        if index < 0:
            return
        value: str | None = self.effort_combo.itemData(index, QtCore.Qt.ItemDataRole.UserRole)
        self.agent.set_reasoning_effort(value)
        self.composer_widget.refresh_model_trigger()

    def _resolve_model_efforts(self, model_id: str) -> list[str]:
        """零网络解析目标模型支持的推理强度档位（优先当次快照与引擎缓存，缺省回退静态目录）。"""
        gateway_name: str | None = self.agent.gateway_name or None
        if model_id:
            models_to_scan: list[ModelInfo]
            if self._cached_models_for_efforts is not None:
                models_to_scan = self._cached_models_for_efforts
            else:
                models_to_scan = self.engine.get_cached_models(gateway_name) or []

            for info in models_to_scan:
                if info.id == model_id and info.reasoning_efforts:
                    return list(info.reasoning_efforts)

            static_info: ModelInfo | None = get_model_info(model_id)
            if static_info is not None and static_info.reasoning_efforts:
                return list(static_info.reasoning_efforts)

        return list(_DEFAULT_EFFORT_CHOICES)

    def refresh_reasoning_efforts(self) -> None:
        """按当前模型能力刷新会话级推理强度下拉框与输入卡徽标。"""
        efforts: list[str] = self._resolve_model_efforts(self.model_combo.currentText())
        current_effort: str | None = self.agent.session.reasoning_effort
        if current_effort and current_effort not in efforts:
            efforts.append(current_effort)

        self.effort_combo.blockSignals(True)
        self.effort_combo.clear()
        self.effort_combo.addItem("默认", None)
        for level in efforts:
            self.effort_combo.addItem(level, level)

        selected_idx: int = 0
        if current_effort:
            found: int = self.effort_combo.findData(current_effort, QtCore.Qt.ItemDataRole.UserRole)
            if found >= 0:
                selected_idx = found
        self.effort_combo.setCurrentIndex(selected_idx)
        self.effort_combo.blockSignals(False)
        self.composer_widget.refresh_model_trigger()

    def _set_model_combo_items(self, models: list[str], *, empty_placeholder: str) -> None:
        """静默刷新模型下拉项并尽量保持当前或会话既有模型选中。"""
        current_text: str = self.model_combo.currentText()
        with QtCore.QSignalBlocker(self.model_combo):
            self.model_combo.clear()
            self.model_combo.addItems(models)

            if current_text in models:
                self.model_combo.setCurrentText(current_text)
            elif self.agent.model in models:
                self.model_combo.setCurrentText(self.agent.model)
            elif models:
                self.model_combo.setCurrentIndex(0)
            else:
                self.model_combo.setPlaceholderText(empty_placeholder)
                self.model_combo.setCurrentIndex(-1)

    def _prepare_cold_model_placeholder(self) -> None:
        """冷缓存异步查询期间设置占位模型；多网关冷启动或跨网关切换等待期间禁止提前持久化、发送、分叉或压缩。"""
        if self._awaiting_gateway_models or len(self.engine.list_gateways()) > 1:
            self._awaiting_gateway_models = True
            self._gateway_route_unconfirmed = True
            self._set_model_combo_items([], empty_placeholder="加载模型中...")
            self.refresh_reasoning_efforts()
            self.update_buttons()
            return

        provisional_models: list[str] = list(load_favorite_models())
        if self.agent.model and self.agent.model not in provisional_models:
            provisional_models.insert(0, self.agent.model)
        self._set_model_combo_items(provisional_models, empty_placeholder="加载模型中...")

        selected_model: str = self.model_combo.currentText()
        if selected_model and selected_model != self.agent.model:
            self.on_model_changed(selected_model)
        else:
            self.refresh_reasoning_efforts()

    def load_favorite_models(self) -> None:
        """按当前会话网关加载可用常用模型并同步推理档位（缓存命中同步更新，未命中后台异步查询）。"""
        if self._closed:
            return
        if self.is_busy or self._configuring_project_instructions:
            self._pending_reload_models = True
            return

        self._model_load_generation += 1
        generation: int = self._model_load_generation
        if self._model_worker is not None:
            self._model_worker.cancel()
            self._model_worker = None

        gateway_name: str | None = self.agent.gateway_name or None
        cached_models: list[ModelInfo] | None = self.engine.get_cached_models(gateway_name)
        if cached_models is not None:
            self._awaiting_gateway_models = False
            self._apply_favorite_models(cached_models)
            self.update_buttons()
            return

        self._prepare_cold_model_placeholder()

        worker = ModelListWorker(self.engine.list_models, gateway_name, generation)
        self._model_worker = worker
        worker.signals.loaded.connect(self._on_favorite_models_loaded)
        self._model_pool.start(worker)

    def _on_favorite_models_loaded(
        self,
        generation: int,
        loaded_gateway: str,
        _models: object,
        _error_text: str,
    ) -> None:
        """有效回包到达后，从引擎缓存更新当前会话的常用模型。"""
        if self._closed or generation != self._model_load_generation:
            return
        self._model_worker = None
        if (self.agent.gateway_name or "") != loaded_gateway:
            return
        if self.is_busy or self._configuring_project_instructions:
            self._pending_reload_models = True
            return

        self._awaiting_gateway_models = False
        # 设置页可能先完成刷新并更新或清空缓存，迟到的回包不能覆盖该结果。
        fetched_models: list[ModelInfo] = self.engine.get_cached_models(loaded_gateway) or []
        self._apply_favorite_models(fetched_models)
        self.update_buttons()
        if fetched_models:
            self._model_pool.models_available.emit(self.engine, loaded_gateway)

    def _on_models_available(self, engine: AgentEngine, gateway_name: str) -> None:
        """本窗口先查空或失败时，复用其他窗口随后查到的列表，保留已有选择。"""
        if engine is not self.engine or self._closed or self._model_worker is not None:
            return
        current_gateway: str = self.agent.gateway_name or engine.default_gateway_name
        if self.model_combo.count() or current_gateway != (gateway_name or engine.default_gateway_name):
            return
        if engine.get_cached_models(current_gateway):
            self.load_favorite_models()

    def _apply_favorite_models(self, fetched_models: list[ModelInfo]) -> None:
        """根据已获取的网关模型列表过滤常用模型、同步下拉框与推理强度档位。"""
        available_ids: set[str] = {m.id for m in fetched_models}
        favorite_models: list[str] = [m for m in load_favorite_models() if m in available_ids]
        self._set_model_combo_items(favorite_models, empty_placeholder="选择模型")

        selected_model: str = self.model_combo.currentText()
        if selected_model:
            self._gateway_route_unconfirmed = False

        self._cached_models_for_efforts = fetched_models
        try:
            if selected_model != self.agent.model:
                self.on_model_changed(selected_model)
            else:
                self.refresh_reasoning_efforts()
        finally:
            self._cached_models_for_efforts = None


def _is_gui_command_name(name: str) -> bool:
    """按宿主命令的大小写规则判断首词是否占用，避免把它当成同名技能。"""
    return f"/{name.lower()}" in _GUI_SLASH_COMMAND_SET


__all__ = [
    "QueuedMessage",
    "get_attachment_source",
    "format_attachment_text",
    "get_attachment_display_name",
    "AttachmentInputWidget",
    "AttachmentChip",
    "AttachmentPreviewWidget",
    "ComposerWidget",
    "HistoryPage",
    "HistoryWidget",
    "SessionHeaderBar",
    "AgentWidget",
    "ErrorDialog",
    "ProfileDialog",
    "ToolDialog",
    "ModelDialog",
    "GatewayDialog",
    "SettingsDialog",
]
