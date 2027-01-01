"""PySide6 主窗口：管理可折叠侧栏、多项目会话绑定、三态流转与有序退出清理。"""

from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
import re
from typing import cast

from .. import __version__
from ..agent import Profile, TaskAgent
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..interaction import declare_ask_handler
from ..object import SessionMeta
from ..policy import PathPolicy
from ..profile import BUILTIN_PROFILES
from ..utility import write_text_file
from ..window import WindowEngine
from .archive import show_archive
from .ask import AskDialogManager
from .dialog.settings import SettingsDialog
from .qt import QtCore, QtGui, QtWidgets
from .setting import (
    DEFAULT_UI_FONT_PX,
    MAX_UI_FONT_PX,
    MIN_UI_FONT_PX,
    get_setting,
    load_font_family,
    load_saved_projects,
    load_selected_profile,
    load_selected_project,
    load_settled_sessions,
    load_sidebar_collapsed,
    load_sidebar_width,
    load_ui_font_px,
    load_zoom_factor,
    save_saved_projects,
    save_selected_profile,
    save_selected_project,
    save_settled_sessions,
    save_sidebar_collapsed,
    save_sidebar_width,
    save_ui_font_px,
    save_zoom_factor,
)
from .sidebar import (
    ROLE_ROW_KIND,
    ROW_KIND_SESSION,
    SIDEBAR_COLLAPSED_WIDTH,
    SidebarWidget,
)
from .style import apply_theme
from .widget import AgentWidget


class MainWindow(QtWidgets.QMainWindow):
    """现代无菜单栏主窗口（可折叠侧边栏、多项目路径策略绑定、三态会话协调与幂等排空退出）。"""

    def __init__(self, engine: AgentEngine) -> None:
        """初始化主窗口、专属线程池、非阻塞提问管理器与三态会话集合。"""
        super().__init__()

        # 引擎实例、已物化会话控件索引与当前激活会话 ID
        self.engine: AgentEngine = engine
        self.agent_widgets: dict[str, AgentWidget] = {}
        self.current_id: str = ""

        # 三态会话协调集合：工作中 / 等待回答 / 完成未读 / 已收尾
        self._working_ids: set[str] = set()
        self._asking_ids: set[str] = set()
        self._unread_ids: set[str] = set()
        self._settled_ids: set[str] = set(load_settled_sessions())

        # 侧栏记忆宽度、拖拽防抖定时器、会话历史导航栈、首次展示与退出幂等清理标志
        self._saved_sidebar_width: int = load_sidebar_width()
        self._nav_back: deque[str] = deque(maxlen=50)
        self._nav_forward: deque[str] = deque(maxlen=50)
        self._navigating_history: bool = False
        self._splitter_save_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._splitter_save_timer.setSingleShot(True)
        self._splitter_save_timer.setInterval(300)
        self._splitter_save_timer.timeout.connect(self._flush_sidebar_width)
        self._gateway_check_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._gateway_check_timer.setSingleShot(True)
        self._gateway_check_timer.setInterval(100)
        self._gateway_check_timer.timeout.connect(self.check_gateway_setting)
        self.first_show: bool = True
        self._cleaned_up: bool = False
        self._engine_closed: bool = False
        self._shortcuts: list[QtGui.QShortcut] = []

        # 专属后台线程池（独立于全局池且不挂在主窗口对象树下，便于退出期有界等待排空）与非阻塞提问协调器
        self.thread_pool: QtCore.QThreadPool = QtCore.QThreadPool()
        self.ask_manager: AskDialogManager = AskDialogManager(
            self, get_session_meta=engine.get_session_meta
        )
        self.ask_manager.session_asking_changed.connect(self._on_session_asking_changed)

        self._restore_ui_scale()
        self.init_ui()
        self.load_data()

    def _restore_ui_scale(self) -> None:
        """启动时自动恢复持久化的界面像素字号，确保重启或重建窗口后与上次缩放一致。"""
        saved_px: int = load_ui_font_px()
        app = QtWidgets.QApplication.instance()
        if isinstance(app, QtWidgets.QApplication) and app.font().pixelSize() != saved_px:
            apply_theme(app, font_family=load_font_family(), font_px=saved_px)

    # --- 界面布局、快捷键与系统托盘初始化 ---

    def init_ui(self) -> None:
        """初始化窗口标题、可拖拽分栏主布局、系统托盘与全局快捷键。"""
        self.setWindowTitle(f"VeighNa Agent - {__version__}")

        self.init_widgets()
        self.init_tray()
        self.init_shortcuts()

    def init_widgets(self) -> None:
        """构建 QSplitter（SidebarWidget + QStackedWidget）并暴露兼容属性别名。"""
        self.sidebar: SidebarWidget = SidebarWidget(self)
        self.stacked_widget: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget(self)

        # 保留常用向后兼容公开属性别名，支撑既有测试与外部属性访问契约
        self.session_list: QtWidgets.QListWidget = self.sidebar.session_list
        self.profile_combo: QtWidgets.QComboBox = self.sidebar.profile_combo
        self.profile_model: QtGui.QStandardItemModel = self.sidebar.profile_model
        self.new_button: QtWidgets.QPushButton = self.sidebar.new_button

        # 绑定侧栏与会话列表交互信号
        self.sidebar.new_session_requested.connect(self.new_agent_widget)
        self.sidebar.project_selected.connect(self._on_project_selected)
        self.sidebar.collapsed_changed.connect(self._on_sidebar_collapsed_changed)
        self.sidebar.settings_requested.connect(self.show_settings_dialog)
        self.sidebar.about_requested.connect(self.show_about)
        self.sidebar.website_requested.connect(self.open_website)
        self.sidebar.quit_requested.connect(self.quit_application)
        self.sidebar.settle_toggled.connect(self.toggle_settle_session)
        self.sidebar.session_more_requested.connect(self.show_session_context_menu)

        self.session_list.currentItemChanged.connect(self.on_current_item_changed)
        self.session_list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.session_list.customContextMenuRequested.connect(self.on_menu_requested)
        self.session_list.installEventFilter(self)

        # 可拖拽主分栏器（显式设置 1px 极细分隔条）
        self.splitter: QtWidgets.QSplitter = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Horizontal, self
        )
        self.splitter.setObjectName("vnagMainSplitter")
        self.splitter.setHandleWidth(1)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self.stacked_widget)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.splitterMoved.connect(self._on_splitter_moved)

        # 恢复上次保存的侧栏折叠状态与展开宽度
        collapsed: bool = load_sidebar_collapsed()
        self.sidebar.set_collapsed(collapsed, emit_signal=False)
        initial_sidebar_width: int = (
            SIDEBAR_COLLAPSED_WIDTH if collapsed else self._saved_sidebar_width
        )
        self.splitter.setSizes([initial_sidebar_width, 960])

        self.setCentralWidget(self.splitter)

    def init_shortcuts(self) -> None:
        """注册主窗口级全局快捷键：新建、折叠侧栏、搜索、设置、整体缩放与退出。"""
        bindings: tuple[tuple[str, Callable[[], None]], ...] = (
            ("Ctrl+N", self.new_agent_widget),
            ("Ctrl+B", self.toggle_sidebar),
            ("Ctrl+K", self.focus_sidebar_search),
            ("Ctrl+,", lambda: self.show_settings_dialog("general")),
            ("Alt+Left", self.navigate_back),
            ("Alt+Right", self.navigate_forward),
            ("Ctrl+=", self.zoom_in),
            ("Ctrl++", self.zoom_in),
            ("Ctrl+-", self.zoom_out),
            ("Ctrl+0", self.zoom_reset),
            ("Ctrl+Q", self.quit_application),
        )
        for sequence, handler in bindings:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(sequence), self)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

    def zoom_in(self) -> None:
        """全局放大界面字号与对话视图缩放（类 Chrome Ctrl++ / Ctrl+=）。"""
        self.adjust_ui_scale(+1)

    def zoom_out(self) -> None:
        """全局缩小界面字号与对话视图缩放（类 Chrome Ctrl+-）。"""
        self.adjust_ui_scale(-1)

    def zoom_reset(self) -> None:
        """重置全局界面字号与对话视图缩放到默认值（Ctrl+0）。"""
        self.adjust_ui_scale(None)

    def adjust_ui_scale(self, delta_px: int | None) -> tuple[int, float]:
        """
        联动调整全局 Qt 像素字号与 WebEngine 对话区缩放并原子持久化。

        返回调整后的 `(font_px, zoom_factor)`。
        """
        current_px: int = load_ui_font_px()
        if delta_px is None:
            target_px: int = DEFAULT_UI_FONT_PX
            target_zoom: float = 1.0
        else:
            target_px = max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, current_px + delta_px))
            target_zoom = round(target_px / DEFAULT_UI_FONT_PX, 2)

        try:
            save_ui_font_px(target_px)
            save_zoom_factor(target_zoom)
        except OSError:
            pass

        app = QtWidgets.QApplication.instance()
        if isinstance(app, QtWidgets.QApplication):
            apply_theme(app, font_family=load_font_family(), font_px=target_px)

        for agent_widget in self.agent_widgets.values():
            agent_widget.history_widget.setZoomFactor(target_zoom)
            agent_widget.composer_widget.set_zoom_factor(target_zoom)

        self.sidebar.session_list.doItemsLayout()
        self.sidebar.session_list.viewport().update()

        active_widget: AgentWidget | None = self.agent_widgets.get(self.current_id)
        if active_widget is not None and not active_widget.is_busy:
            pct: int = int(round(target_zoom * 100))
            active_widget._show_transient_notice(f"界面缩放：{pct}%（{target_px}px）")

        return target_px, target_zoom

    def init_tray(self) -> None:
        """初始化系统托盘图标、快捷菜单与单击激活行为。"""
        self.tray_icon: QtWidgets.QSystemTrayIcon = QtWidgets.QSystemTrayIcon(self)
        self.tray_icon.setIcon(self.windowIcon())
        self.tray_icon.setToolTip(f"VeighNa Agent - {__version__}")

        tray_menu: QtWidgets.QMenu = QtWidgets.QMenu(self)
        show_action: QtGui.QAction = tray_menu.addAction("显示")
        show_action.triggered.connect(self.show_normal)
        tray_menu.addSeparator()
        quit_action: QtGui.QAction = tray_menu.addAction("退出")
        quit_action.triggered.connect(self.quit_application)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self.on_tray_icon_activated)
        if QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon.show()

    # --- 侧栏折叠与宽度持久化 ---

    def toggle_sidebar(self) -> None:
        """快捷键切换侧边栏展开态与 56px 折叠图标轨。"""
        self.sidebar.set_collapsed(not self.sidebar.is_collapsed())

    def focus_sidebar_search(self) -> None:
        """快捷键聚焦侧边栏搜索框（折叠态先自动展开）。"""
        self.sidebar.focus_search()

    def _on_sidebar_collapsed_changed(self, collapsed: bool) -> None:
        """响应侧边栏折叠切换，更新分栏宽度并持久化状态。"""
        self._splitter_save_timer.stop()
        sizes: list[int] = self.splitter.sizes()
        total: int = max(400, sum(sizes))
        if collapsed:
            if sizes and sizes[0] >= 240:
                self._saved_sidebar_width = sizes[0]
            self.splitter.setSizes([SIDEBAR_COLLAPSED_WIDTH, max(200, total - SIDEBAR_COLLAPSED_WIDTH)])
        else:
            target: int = self._saved_sidebar_width
            self.splitter.setSizes([target, max(200, total - target)])

        try:
            save_sidebar_collapsed(collapsed)
            save_sidebar_width(self._saved_sidebar_width)
        except OSError:
            pass

    def _flush_sidebar_width(self) -> None:
        """将防抖后的侧边栏展开宽度原子持久化到磁盘。"""
        with suppress(OSError):
            save_sidebar_width(self._saved_sidebar_width)

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        """记录展开态侧边栏拖拽宽度并经防抖定时器持久化，避免每帧同步写盘。"""
        if self.sidebar.is_collapsed():
            return
        sizes: list[int] = self.splitter.sizes()
        if sizes and sizes[0] > 0:
            self._saved_sidebar_width = max(240, min(420, sizes[0]))
            self._splitter_save_timer.start()

    def _on_project_selected(self, project_path: str) -> None:
        """保存用户新选中或浏览加入的项目目录。"""
        cleaned: str = project_path.strip()
        if not cleaned:
            return
        try:
            saved: list[str] = load_saved_projects()
            if cleaned not in saved:
                saved.insert(0, cleaned)
                save_saved_projects(saved)
            save_selected_project(cleaned)
        except OSError:
            pass

    # --- 统一设置弹窗与向后兼容对话框入口 ---

    def update_profile_combo(self) -> None:
        """更新智能体配置下拉框，保持内置预设按默认顺序置顶、其余按名称排序。"""
        current_name: str = self.profile_combo.currentText()
        self.profile_combo.blockSignals(True)
        self.profile_model.clear()

        profiles: list[Profile] = self.engine.get_all_profiles()
        builtin_order: dict[str, int] = {
            profile.name: index for index, profile in enumerate(BUILTIN_PROFILES)
        }
        profile_names: list[str] = sorted(
            (profile.name for profile in profiles),
            key=lambda name: (0, builtin_order[name]) if name in builtin_order else (1, name),
        )

        for name in profile_names:
            item = QtGui.QStandardItem(name)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.profile_model.appendRow(item)

        if current_name in profile_names:
            self.profile_combo.setCurrentText(current_name)
        else:
            self.profile_combo.setCurrentIndex(0)

        self.profile_combo.blockSignals(False)

    def show_settings_dialog(self, section: str = "general") -> None:
        """打开统一左导航设置弹窗并在关闭后按需同步网关、模型、配置与项目列表。"""
        dialog: SettingsDialog = SettingsDialog(self.engine, self, initial_section=section)
        try:
            dialog.exec()

            any_hot_registered: bool = bool(
                dialog.any_gateway_hot_registered or dialog.hot_registered_gateway
            )
            gateway_modified: bool = dialog.gateway_modified
            hot_registered_gateway: str = dialog.hot_registered_gateway
            hot_register_error: str = dialog.hot_register_error
            models_modified: bool = dialog.models_modified
            profiles_modified: bool = dialog.profiles_modified
            projects_modified: bool = dialog.projects_modified
            zoom_reset_requested: bool = dialog.zoom_reset_requested
        finally:
            dialog.model_page.cleanup()
            dialog.deleteLater()

        if any_hot_registered:
            for agent_widget in self.agent_widgets.values():
                agent_widget.refresh_gateways()

        if gateway_modified:
            if hot_registered_gateway:
                msg: str = (
                    f"AI服务 [{hot_registered_gateway}] 已保存并即时生效，"
                    "可在输入栏右下角的模型选择器中直接切换；默认主服务变更将在下次重启后生效。"
                )
            elif hot_register_error:
                msg = (
                    f"AI服务配置已保存，但即时初始化未通过（{hot_register_error}），"
                    "请检查参数或重启后重试。"
                )
            else:
                msg = "AI服务配置已保存，需要重启应用程序才能生效。"
            QtWidgets.QMessageBox.information(
                self,
                "配置已保存",
                msg,
                QtWidgets.QMessageBox.StandardButton.Ok,
            )

        if models_modified:
            for agent_widget in self.agent_widgets.values():
                agent_widget.load_favorite_models()

        if profiles_modified:
            self.update_profile_combo()

        if projects_modified:
            self.sidebar.set_projects(load_saved_projects(), load_selected_project())

        if zoom_reset_requested:
            factor: float = load_zoom_factor()
            for agent_widget in self.agent_widgets.values():
                agent_widget.history_widget.setZoomFactor(factor)
                agent_widget.composer_widget.set_zoom_factor(factor)

        self.sidebar.session_list.doItemsLayout()
        self.sidebar.session_list.viewport().update()

    def show_gateway_dialog(self) -> None:
        """打开设置弹窗的 AI 服务配置分区（向后兼容入口）。"""
        self.show_settings_dialog("gateway")

    def show_profile_dialog(self) -> None:
        """打开设置弹窗的智能体配置分区（向后兼容入口）。"""
        self.show_settings_dialog("profile")

    def show_tool_dialog(self) -> None:
        """打开设置弹窗的工具与技能浏览分区（向后兼容入口）。"""
        self.show_settings_dialog("tools")

    def show_model_dialog(self) -> None:
        """打开设置弹窗的常用模型管理分区（向后兼容入口）。"""
        self.show_settings_dialog("model")

    # --- 启动加载与会话列表惰性同步 ---

    def load_data(self) -> None:
        """初始化项目列表、智能体配置下拉框，并惰性加载会话列表与首条会话控件。"""
        self.sidebar.set_projects(load_saved_projects(), load_selected_project())
        self.update_profile_combo()
        self.restore_selected_profile()
        self.load_agent_widgets()

    def restore_selected_profile(self) -> None:
        """恢复上次退出时保存的智能体配置选择。"""
        profile_name: str = load_selected_profile()
        if not profile_name:
            return

        profile_names: set[str] = {p.name for p in self.engine.get_all_profiles()}
        if profile_name in profile_names:
            self.profile_combo.setCurrentText(profile_name)

    def load_agent_widgets(self) -> None:
        """仅加载会话列表元数据，并按需创建首个激活会话的控件（延迟加载其余历史会话）。"""
        metas: list[SessionMeta] = self.engine.list_session_metas()
        if not metas:
            self.new_agent_widget()
            return

        self.switch_agent_widget(metas[0].id)

    def update_agent_list(self) -> None:
        """基于引擎轻量元数据、保存时间戳与三态集合刷新左侧会话列表（不触发未加载会话解析）。"""
        metas: list[SessionMeta] = self.engine.list_session_metas()
        mtimes_ns: dict[str, int] = {
            meta.id: mtime_ns for meta, mtime_ns in self.engine.list_persisted_sessions()
        }
        self.sidebar.refresh_sessions(
            metas,
            current_id=self.current_id,
            working_ids=self._working_ids,
            asking_ids=self._asking_ids,
            unread_ids=self._unread_ids,
            settled_ids=self._settled_ids,
            mtimes_ns=mtimes_ns,
        )

    @staticmethod
    def _resolve_directory_path(raw: str) -> Path | None:
        """安全解析目录路径；路径非法、无法展开用户目录或不存在时返回 None。"""
        cleaned: str = raw.strip()
        if not cleaned:
            return None
        try:
            candidate: Path = Path(cleaned).expanduser()
            if not candidate.is_dir():
                return None
            return candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            return None

    def _get_bound_agent(self, session_id: str) -> TaskAgent | None:
        """绑定历史会话的项目。目录缺失或不再可用时，窗口宿主仅提供只读原文。"""
        meta = self.engine.get_session_meta(session_id)
        if meta is None:
            return None

        project = self._resolve_directory_path(meta.cwd)
        if isinstance(self.engine, WindowEngine) and (not project or not Path(meta.cwd).is_absolute()):
            show_archive(self, self.engine, meta, "工作目录不可用")
            return None

        if meta.cwd and not project:
            QtWidgets.QMessageBox.warning(self, "项目目录已失效", "请恢复项目目录后重试。")
            return None

        policy = PathPolicy(project, home_dir=self.engine.home_dir) if project else None
        try:
            return self.engine.get_agent(session_id, path_policy=policy)
        except (ValueError, RuntimeError) as exc:
            if isinstance(self.engine, WindowEngine):
                show_archive(self, self.engine, meta, sanitize_diagnostic(str(exc)))
            else:
                QtWidgets.QMessageBox.warning(self, "项目路径冲突", sanitize_diagnostic(str(exc)))
            return None

    def _ensure_agent_widget(self, session_id: str) -> AgentWidget | None:
        """按需获取或懒创建指定会话对应的 AgentWidget（冷加载时严格恢复 PathPolicy）。"""
        existing: AgentWidget | None = self.agent_widgets.get(session_id)
        if existing is not None:
            return existing

        agent: TaskAgent | None = self._get_bound_agent(session_id)
        if agent is None:
            return None

        return self.add_agent_widget(agent)

    # --- 三态会话协调 ---

    def _persist_settled_sessions(self) -> None:
        """原子持久化已收尾会话 ID 集合（容错忽略磁盘只读异常）。"""
        with suppress(OSError):
            save_settled_sessions(sorted(self._settled_ids))

    def _on_session_busy_changed(self, session_id: str, busy: bool) -> None:
        """响应会话开始/结束执行流式或压缩任务并刷新侧栏工作态指示。"""
        if busy:
            self._working_ids.add(session_id)
        else:
            self._working_ids.discard(session_id)
        self.update_agent_list()

    def _on_session_asking_changed(self, session_id: str, asking: bool) -> None:
        """响应 ask_user 挂起/结束通知并刷新侧栏橙色等待回答提示（忽略已清理或已删除会话）。"""
        if self._cleaned_up:
            return
        if asking:
            if self.engine.get_session_meta(session_id) is None and session_id not in self.agent_widgets:
                return
            self._asking_ids.add(session_id)
        else:
            self._asking_ids.discard(session_id)
        self.update_agent_list()

    def _on_session_turn_completed(self, session_id: str) -> None:
        """后台会话回复完成时记入未读集合，驱动绿色未读指示点。"""
        if session_id != self.current_id:
            self._unread_ids.add(session_id)
            self.update_agent_list()

    def _on_session_message_sending(self, session_id: str) -> None:
        """向已收尾会话发送新消息时自动恢复为活跃状态。"""
        if session_id in self._settled_ids:
            self.set_session_settled(session_id, False)

    def set_session_settled(self, session_id: str, settled: bool) -> None:
        """显式设置指定会话的收尾状态，持久化并同步顶栏与侧栏展示。"""
        if not session_id:
            return
        if settled:
            self._settled_ids.add(session_id)
            self._unread_ids.discard(session_id)
        else:
            self._settled_ids.discard(session_id)

        self._persist_settled_sessions()

        widget: AgentWidget | None = self.agent_widgets.get(session_id)
        if widget is not None:
            widget.update_header(settled=settled)
        self.update_agent_list()

    def toggle_settle_session(self, session_id: str) -> None:
        """切换指定会话的收尾 / 活跃状态。"""
        self.set_session_settled(session_id, session_id not in self._settled_ids)

    # --- 会话创建、切换与分叉 ---

    def _resolve_new_project_dir(self) -> Path | None:
        """解析新建会话的项目目录；显式所选目录失效时提示并中止，绝不静默切换工作区。"""
        raw: str = self.sidebar.current_project().strip()
        if not raw:
            return Path.cwd().resolve()

        resolved: Path | None = self._resolve_directory_path(raw)
        if resolved is None:
            QtWidgets.QMessageBox.warning(
                self,
                "项目目录无效",
                f"所选项目目录不存在或无法访问：\n{raw}\n\n请先选择有效的项目目录后再新建会话。",
            )
            return None
        return resolved

    def new_agent_widget(self) -> None:
        """按当前选中的项目目录与智能体配置新建持久会话，绑定 PathPolicy 与 session.cwd。"""
        name: str = self.profile_combo.currentText()
        if not name:
            QtWidgets.QMessageBox.warning(self, "错误", "请先选择一个智能体配置")
            return

        profile: Profile | None = self.engine.get_profile(name)
        if not profile:
            QtWidgets.QMessageBox.warning(self, "错误", f"找不到智能体配置：{name}")
            return

        project_dir: Path | None = self._resolve_new_project_dir()
        if project_dir is None:
            return

        policy: PathPolicy = PathPolicy(project_dir, home_dir=self.engine.home_dir)
        with declare_ask_handler():
            agent: TaskAgent = self.engine.create_agent(profile, save=True, path_policy=policy)
        if not agent.session.cwd:
            agent.session.cwd = str(project_dir)
            agent.save_session()

        self.add_agent_widget(agent)
        self.switch_agent_widget(agent.id)

    def add_agent_widget(self, agent: TaskAgent) -> AgentWidget:
        """为已物化智能体注入会话级非阻塞提问回调并创建会话窗口。"""
        agent.ask_handler = self.ask_manager.create_handler(
            agent.id,
            is_cancelled=lambda: agent.aborted,
        )
        widget: AgentWidget = AgentWidget(
            engine=self.engine,
            agent=agent,
            update_list=self.update_agent_list,
            thread_pool=self.thread_pool,
            on_stop_ask=self.ask_manager.cancel_session,
        )
        widget.update_header(settled=agent.id in self._settled_ids)
        widget.fork_requested.connect(self._on_widget_fork_requested)
        widget.busy_changed.connect(self._on_session_busy_changed)
        widget.turn_completed.connect(self._on_session_turn_completed)
        widget.settle_requested.connect(self.toggle_settle_session)
        widget.export_requested.connect(self.export_session_markdown)
        widget.message_sending.connect(self._on_session_message_sending)
        widget.new_session_requested.connect(self.new_agent_widget)
        widget.settings_requested.connect(self.show_settings_dialog)

        self.stacked_widget.addWidget(widget)
        self.agent_widgets[agent.id] = widget
        return widget

    def _navigate_history(self, source: deque[str], target: deque[str]) -> None:
        """从来源访问栈弹出下一个存活会话并切换，同时将当前会话压入反向栈。"""
        while source:
            target_id: str = source.pop()
            if target_id == self.current_id:
                continue
            if self.engine.get_session_meta(target_id) is None and target_id not in self.agent_widgets:
                continue

            if self.current_id:
                target.append(self.current_id)

            self._navigating_history = True
            try:
                self.switch_agent_widget(target_id)
            finally:
                self._navigating_history = False
            return

    def navigate_back(self) -> None:
        """按访问历史返回上一个存活会话（Alt+←）。"""
        self._navigate_history(self._nav_back, self._nav_forward)

    def navigate_forward(self) -> None:
        """按访问历史前进到下一个存活会话（Alt+→）。"""
        self._navigate_history(self._nav_forward, self._nav_back)

    def switch_agent_widget(self, session_id: str) -> None:
        """根据 ID 按需加载并切换到对应会话控件，同时更新访问栈并清除未读标记。"""
        widget: AgentWidget | None = self._ensure_agent_widget(session_id)
        if widget is None:
            self.update_agent_list()
            return

        prev_widget: AgentWidget | None = (
            self.agent_widgets.get(self.current_id)
            if self.current_id and self.current_id != session_id
            else None
        )
        if prev_widget is not None:
            prev_widget.clear_pending_steers()

        if not self._navigating_history and self.current_id and self.current_id != session_id:
            if not self._nav_back or self._nav_back[-1] != self.current_id:
                self._nav_back.append(self.current_id)
            self._nav_forward.clear()

        self.current_id = session_id
        self._unread_ids.discard(session_id)
        widget.update_header(settled=session_id in self._settled_ids)
        self.stacked_widget.setCurrentWidget(widget)
        self.update_agent_list()

    def _on_widget_fork_requested(self, session_id: str, prefix_len: int) -> None:
        """响应会话控件或消息气泡发出的分叉请求（0 表示分叉完整历史）。"""
        message_count: int | None = prefix_len if prefix_len > 0 else None
        self.fork_agent_widget(session_id, message_count=message_count)

    def fork_agent_widget(
        self,
        session_id: str,
        *,
        message_count: int | None = None,
    ) -> None:
        """从指定会话分叉创建新会话并继承项目 cwd（流式、压缩或等待目标服务模型加载期间禁止分叉）。"""
        active_widget: AgentWidget | None = self.agent_widgets.get(session_id)
        if active_widget is not None and active_widget.is_busy:
            QtWidgets.QMessageBox.information(
                self,
                "会话运行中",
                "当前会话正在执行任务，请等待完成或停止后再创建分支。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )
            return

        if active_widget is not None and active_widget.awaiting_gateway_models:
            QtWidgets.QMessageBox.information(
                self,
                "模型加载中",
                "正在加载目标服务的可用模型，请等待加载完成后再创建分支。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )
            return

        if active_widget is not None and active_widget.gateway_route_unconfirmed:
            QtWidgets.QMessageBox.information(
                self,
                "模型未确认",
                "当前服务尚未确认可用模型，请先选择模型或切换其他 AI 服务后再创建分支。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )
            return

        parent: TaskAgent | None = (
            active_widget.agent
            if active_widget is not None
            else self._get_bound_agent(session_id)
        )
        if parent is None:
            return

        if (
            active_widget is None
            and len(self.engine.list_gateways()) > 1
            and self.engine.get_cached_models(parent.gateway_name or None) is None
        ):
            self.switch_agent_widget(session_id)
            QtWidgets.QMessageBox.information(
                self,
                "模型加载中",
                "正在加载目标服务的可用模型，请等待加载完成后再创建分支。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )
            return

        if parent.session.cwd and not self._resolve_directory_path(parent.session.cwd):
            QtWidgets.QMessageBox.warning(self, "项目目录已失效", "请恢复项目目录后重试。")
            return

        try:
            child: TaskAgent = parent.fork(
                message_count=message_count,
                save=True,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "分叉失败", str(exc))
            return

        self.add_agent_widget(child)
        self.switch_agent_widget(child.id)

    # --- 会话重命名、删除与导出 ---

    def rename_agent_widget(self, session_id: str) -> None:
        """重命名会话（冷加载时保持绑定原始项目 PathPolicy，防止破坏父会话边界）。"""
        agent: TaskAgent | None = self._get_bound_agent(session_id)
        if agent is None:
            return

        text, ok = QtWidgets.QInputDialog.getText(
            self,
            "重命名会话",
            "请输入新的会话名称：",
            text=agent.name,
        )
        if ok and text:
            try:
                agent.rename(text)
            except RuntimeError as exc:
                QtWidgets.QMessageBox.warning(self, "重命名失败", str(exc))
                return
            widget: AgentWidget | None = self.agent_widgets.get(session_id)
            if widget is not None:
                widget.update_header()
            self.update_agent_list()

    def delete_agent_widget(self, session_id: str) -> None:
        """删除会话（先停止在途任务并清理全部状态集合，支持直接删除未物化历史会话）。"""
        meta: SessionMeta | None = self.engine.get_session_meta(session_id)
        target_name: str = meta.name if meta is not None and meta.name else session_id
        reply: QtWidgets.QMessageBox.StandardButton = QtWidgets.QMessageBox.question(
            self,
            "删除会话",
            f"确定要删除会话「{target_name}」吗？此操作不可恢复。",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        widget: AgentWidget | None = self.agent_widgets.get(session_id)
        if widget is not None:
            widget.stop_stream()
        else:
            self.ask_manager.cancel_session(session_id)

        try:
            deleted: bool = self.engine.delete_agent(session_id)
        except (OSError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "删除失败", str(exc))
            return

        if not deleted:
            self.update_agent_list()
            return

        # 同步清理 4 个状态集合、会话历史导航栈并持久化收尾列表
        self._working_ids.discard(session_id)
        self._asking_ids.discard(session_id)
        self._unread_ids.discard(session_id)
        self._nav_back = deque((sid for sid in self._nav_back if sid != session_id), maxlen=50)
        self._nav_forward = deque((sid for sid in self._nav_forward if sid != session_id), maxlen=50)
        if session_id in self._settled_ids:
            self._settled_ids.discard(session_id)
            self._persist_settled_sessions()

        removed: AgentWidget | None = self.agent_widgets.pop(session_id, None)
        if removed is not None:
            removed.cleanup()
            self.stacked_widget.removeWidget(removed)
            removed.deleteLater()

        if self.current_id == session_id:
            remaining: list[SessionMeta] = self.engine.list_session_metas()
            if remaining:
                self.switch_agent_widget(remaining[0].id)
            else:
                self.current_id = ""
                self.new_agent_widget()
        else:
            self.update_agent_list()

    def export_session_markdown(self, session_id: str) -> None:
        """将会话正文导出为 Markdown 文件（按需加载目标会话）。"""
        widget: AgentWidget | None = self._ensure_agent_widget(session_id)
        if not widget:
            return

        safe_name: str = re.sub(r'[<>:"/\\|?*]', "_", widget.agent.name).strip()
        default_name: str = f"{safe_name}.md" if safe_name else f"{session_id}.md"

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "导出为 Markdown",
            default_name,
            "Markdown (*.md);;All (*)",
        )
        if not path:
            return

        try:
            write_text_file(path, widget.build_markdown_text())
        except (OSError, RuntimeError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "错误", f"无法保存文件：{exc}")

    def delete_current_widget(self) -> None:
        """删除当前选中的会话。"""
        if not self.current_id:
            QtWidgets.QMessageBox.warning(self, "警告", "没有选中的会话")
            return
        self.delete_agent_widget(self.current_id)

    # --- 帮助信息与窗口显示事件 ---

    def show_about(self) -> None:
        """打开统一设置弹窗的关于分区。"""
        self.show_settings_dialog("about")

    def open_website(self) -> None:
        """在系统默认浏览器中打开项目 GitHub 主页。"""
        QtGui.QDesktopServices.openUrl(QtCore.QUrl("https://www.github.com/vnpy/vnag"))

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """重写显示事件，首次展示主窗口后通过归属定时器延迟检查网关配置。"""
        super().showEvent(event)
        if self.first_show:
            self.first_show = False
            self._gateway_check_timer.start()

    def check_gateway_setting(self) -> None:
        """检查是否已配置默认网关，未配置时自动引导打开 AI 服务设置页。"""
        gateway_type = get_setting("gateway_type")
        if not gateway_type:
            self.show_gateway_dialog()

    # --- 托盘最小化兜底与有序退出清理 ---

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """托盘可用时最小化至系统托盘；无托盘桌面环境则执行清理并直接退出。"""
        if QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            event.ignore()
            self.hide()
            self.tray_icon.showMessage(
                "VeighNa Agent",
                "程序已最小化到系统托盘",
                QtWidgets.QSystemTrayIcon.MessageIcon.Information,
                2000,
            )
            return

        self.cleanup()
        event.accept()

    def on_tray_icon_activated(
        self,
        reason: QtWidgets.QSystemTrayIcon.ActivationReason,
    ) -> None:
        """响应托盘图标单击激活事件以恢复主窗口显示。"""
        if reason == QtWidgets.QSystemTrayIcon.ActivationReason.Trigger:
            self.show_normal()

    def show_normal(self) -> None:
        """从系统托盘或后台恢复显示并激活主窗口。"""
        self.show()
        self.activateWindow()

    def cleanup(self, *, wait_ms: int = 3000) -> bool:
        """
        幂等有序释放资源，返回专属线程池是否已在超时内排空。

        执行顺序：容错保存界面配置 -> 停止全部在途流式与压缩 Worker -> 唤醒并关闭所有挂起提问 ->
        有界等待专属线程池排空 -> 仅在排空后关闭引擎（超时则延迟关闭并允许后续补关）-> 隐藏托盘。
        """
        if self._cleaned_up and self._engine_closed:
            return True

        if not self._cleaned_up:
            self._splitter_save_timer.stop()
            self._gateway_check_timer.stop()
            for save_action in (
                lambda: save_selected_profile(self.profile_combo.currentText()),
                lambda: save_sidebar_width(self._saved_sidebar_width),
                lambda: save_sidebar_collapsed(self.sidebar.is_collapsed()),
            ):
                try:
                    save_action()
                except OSError as exc:
                    self.engine.gateway.write_log(
                        sanitize_diagnostic(f"退出保存配置失败: {type(exc).__name__}: {exc}")
                    )

            # 1. 停止全部在途流式与压缩任务并清理定时器
            widgets: list[AgentWidget] = list(self.agent_widgets.values())
            for widget in widgets:
                if widget.worker is not None:
                    widget.worker.stop()
                if widget.compact_worker is not None:
                    widget.compact_worker.stop()
                widget.cleanup()

            self.sidebar.cleanup()

            # 2. 关闭管理器并唤醒/关闭所有挂起提问弹窗
            self.ask_manager.cancel_all()
            self._cleaned_up = True

        # 3. 有界等待专属线程池排空
        drained: bool = self.thread_pool.waitForDone(wait_ms)

        # 4. 仅在线程池已排空时安全关闭引擎；超时时延迟关闭，避免强拆在途工具句柄
        if drained and not self._engine_closed:
            self.engine.close()
            self._engine_closed = True
        elif not drained:
            self.engine.gateway.write_log(
                f"退出等待后台任务超时（{wait_ms}ms），延迟关闭引擎资源"
            )

        self.tray_icon.hide()
        return drained

    def quit_application(self) -> None:
        """有序清理资源并退出应用程序。"""
        self.cleanup()
        QtWidgets.QApplication.quit()

    # --- 列表快捷键与右键/更多菜单交互 ---

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """拦截会话列表的 Delete 按键以快捷触发当前可见且已选中会话的删除（忽略状态分区头）。"""
        if obj is self.session_list and event.type() == QtCore.QEvent.Type.KeyPress:
            key_event: QtGui.QKeyEvent = cast(QtGui.QKeyEvent, event)
            if key_event.key() == QtCore.Qt.Key.Key_Delete:
                item: QtWidgets.QListWidgetItem | None = self.session_list.currentItem()
                if (
                    item is not None
                    and item.data(ROLE_ROW_KIND) == ROW_KIND_SESSION
                    and not item.isHidden()
                    and item.isSelected()
                ):
                    self.delete_agent_widget(item.data(QtCore.Qt.ItemDataRole.UserRole))
                    return True

        return bool(super().eventFilter(obj, event))

    def on_current_item_changed(
        self,
        current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        """响应会话列表当前项变更并切换右侧会话视图（忽略非会话分组行）。"""
        if current is not None and current.data(ROLE_ROW_KIND) == ROW_KIND_SESSION:
            session_id: str = str(current.data(QtCore.Qt.ItemDataRole.UserRole) or "")
            if session_id:
                self.switch_agent_widget(session_id)

    def show_session_context_menu(self, session_id: str, global_pos: QtCore.QPoint) -> None:
        """在指定全局坐标弹出会话操作菜单（收尾/取消收尾、分叉、重命名、导出、删除）。"""
        is_settled: bool = session_id in self._settled_ids
        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        settle_action: QtGui.QAction = menu.addAction("取消收尾" if is_settled else "收尾")
        settle_action.triggered.connect(lambda: self.toggle_settle_session(session_id))

        menu.addSeparator()

        fork_action: QtGui.QAction = menu.addAction("分叉")
        fork_action.triggered.connect(lambda: self.fork_agent_widget(session_id))

        rename_action: QtGui.QAction = menu.addAction("重命名")
        rename_action.triggered.connect(lambda: self.rename_agent_widget(session_id))

        export_action: QtGui.QAction = menu.addAction("导出")
        export_action.triggered.connect(lambda: self.export_session_markdown(session_id))

        menu.addSeparator()

        delete_action: QtGui.QAction = menu.addAction("删除")
        delete_action.triggered.connect(lambda: self.delete_agent_widget(session_id))

        try:
            menu.exec(global_pos)
        finally:
            menu.deleteLater()

    def on_menu_requested(self, pos: QtCore.QPoint) -> None:
        """在会话列表右键位置弹出会话操作菜单（忽略状态分区头）。"""
        item: QtWidgets.QListWidgetItem | None = self.session_list.itemAt(pos)
        if item is None or item.data(ROLE_ROW_KIND) != ROW_KIND_SESSION:
            return
        session_id: str = str(item.data(QtCore.Qt.ItemDataRole.UserRole) or "")
        if session_id:
            self.show_session_context_menu(session_id, self.session_list.mapToGlobal(pos))
