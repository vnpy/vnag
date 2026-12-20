"""PySide6 主窗口：管理惰性会话列表、多会话视图、非阻塞提问与有序退出清理。"""

import re
from typing import cast

from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..object import SessionMeta
from ..utility import WORKING_DIR, write_text_file
from ..agent import Profile, TaskAgent
from .. import __version__
from .ask import AskDialogManager
from .widget import (
    AgentWidget,
    ToolDialog,
    ModelDialog,
    ProfileDialog,
    GatewayDialog,
    KnowledgeDialog,
)
from .setting import get_setting, load_selected_profile, save_selected_profile
from .qt import QtWidgets, QtGui, QtCore


class MainWindow(QtWidgets.QMainWindow):
    """主窗口（支持惰性会话窗口、非阻塞会话级提问与有序资源退出清理）。"""

    def __init__(self, engine: AgentEngine) -> None:
        """构造函数"""
        super().__init__()

        self.engine: AgentEngine = engine

        self.agent_widgets: dict[str, AgentWidget] = {}

        self.current_id: str = ""

        self.first_show: bool = True
        self._cleaned_up: bool = False
        self._engine_closed: bool = False
        # 不将专属线程池挂在 MainWindow 子对象树上，避免窗口销毁期被阻塞任务无限卡死
        self.thread_pool: QtCore.QThreadPool = QtCore.QThreadPool()
        self.ask_manager: AskDialogManager = AskDialogManager(self, get_session_meta=engine.get_session_meta)

        self.init_ui()
        self.load_data()

    def init_ui(self) -> None:
        """初始化UI"""
        self.setWindowTitle(f"VeighNa Agent - {__version__} - [ {WORKING_DIR} ]")

        self.init_menu()
        self.init_widgets()
        self.init_tray()

        self.status_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.statusBar().addWidget(self.status_label, 1)

    def init_widgets(self) -> None:
        """初始化中央控件"""
        # 左侧会话相关
        self.new_button: QtWidgets.QPushButton = QtWidgets.QPushButton("新建会话")
        self.new_button.setFixedHeight(50)
        self.new_button.clicked.connect(self.new_agent_widget)

        self.profile_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.profile_combo.setEditable(True)

        profile_line: QtWidgets.QLineEdit | None = self.profile_combo.lineEdit()
        if profile_line:
            profile_line.setReadOnly(True)
            profile_line.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self.profile_model: QtGui.QStandardItemModel = QtGui.QStandardItemModel()
        self.profile_combo.setModel(self.profile_model)

        self.session_list: QtWidgets.QListWidget = QtWidgets.QListWidget()

        # 设置自定义样式表
        stylesheet: str = """
            QListWidget::item {
                padding-top: 10px;
                padding-bottom: 10px;
                padding-left: 10px;
                border-radius: 12px;
            }
            QListWidget::item:hover {
                background-color: rgba(42, 92, 142, 0.3);
                color: white;
            }
            QListWidget::item:selected {
                background-color: #4a90e2;
                color: white;
            }
        """
        self.session_list.setStyleSheet(stylesheet)

        self.session_list.currentItemChanged.connect(self.on_current_item_changed)
        self.session_list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.session_list.customContextMenuRequested.connect(self.on_menu_requested)
        self.session_list.installEventFilter(self)

        form: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
        form.addRow("智能体", self.profile_combo)

        left_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        left_vbox.addWidget(self.session_list)
        left_vbox.addLayout(form)
        left_vbox.addWidget(self.new_button)

        left_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        left_widget.setLayout(left_vbox)
        left_widget.setFixedWidth(350)

        # 右侧聊天相关
        self.stacked_widget: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()

        # 主布局
        main_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        main_hbox.addWidget(left_widget)
        main_hbox.addWidget(self.stacked_widget)

        central_widget = QtWidgets.QWidget()
        central_widget.setLayout(main_hbox)
        self.setCentralWidget(central_widget)

    def init_menu(self) -> None:
        """初始化菜单"""
        menu_bar: QtWidgets.QMenuBar = self.menuBar()

        sys_menu: QtWidgets.QMenu = menu_bar.addMenu("系统")
        sys_menu.addAction("退出", self.quit_application)

        session_menu: QtWidgets.QMenu = menu_bar.addMenu("会话")
        session_menu.addAction("新建会话", self.new_agent_widget)
        session_menu.addAction("分叉会话", self.fork_current_widget)
        session_menu.addAction("重命名会话", self.rename_current_widget)
        session_menu.addAction("删除会话", self.delete_current_widget)

        function_menu: QtWidgets.QMenu = menu_bar.addMenu("功能")
        function_menu.addAction("AI服务配置", self.show_gateway_dialog)
        function_menu.addSeparator()
        function_menu.addAction("模型浏览器", self.show_model_dialog)
        function_menu.addAction("工具浏览器", self.show_tool_dialog)
        function_menu.addAction("智能体配置", self.show_profile_dialog)
        function_menu.addSeparator()
        function_menu.addAction("知识库管理", self.show_knowledge_dialog)

        help_menu: QtWidgets.QMenu = menu_bar.addMenu("帮助")
        help_menu.addAction("官网", self.open_website)
        help_menu.addAction("关于", self.show_about)

    def init_tray(self) -> None:
        """初始化系统托盘"""
        # 创建托盘图标
        self.tray_icon: QtWidgets.QSystemTrayIcon = QtWidgets.QSystemTrayIcon(self)
        self.tray_icon.setIcon(self.windowIcon())
        self.tray_icon.setToolTip(f"VeighNa Agent - {__version__}")

        # 创建托盘菜单
        tray_menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        show_action: QtGui.QAction = tray_menu.addAction("显示")
        show_action.triggered.connect(self.show_normal)

        tray_menu.addSeparator()

        quit_action: QtGui.QAction = tray_menu.addAction("退出")
        quit_action.triggered.connect(self.quit_application)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(
            lambda reason: self.show_normal() if reason == QtWidgets.QSystemTrayIcon.ActivationReason.Trigger else None
        )
        self.tray_icon.show()

    def update_profile_combo(self) -> None:
        """更新智能体配置下拉框"""
        # 记录当前选中项的名称
        current_name: str = self.profile_combo.currentText()

        self.profile_combo.blockSignals(True)

        # 清空模型
        self.profile_model.clear()

        # 加载所有智能体配置
        profiles: list[Profile] = self.engine.get_all_profiles()
        profile_names: list[str] = sorted([p.name for p in profiles])

        for name in profile_names:
            item = QtGui.QStandardItem(name)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.profile_model.appendRow(item)

        # 设置当前选中项
        if current_name in profile_names:
            self.profile_combo.setCurrentText(current_name)
        else:
            self.profile_combo.setCurrentIndex(0)

        self.profile_combo.blockSignals(False)

    def show_gateway_dialog(self) -> None:
        """显示 Gateway 连接配置界面（支持热注册新增次要网关）。"""
        dialog: GatewayDialog = GatewayDialog(self, engine=self.engine)
        dialog.exec()

        if dialog.hot_registered_gateway:
            for agent_widget in self.agent_widgets.values():
                agent_widget.refresh_gateways()

        if not dialog.was_modified():
            return

        if dialog.hot_registered_gateway:
            msg: str = (
                f"AI服务 [{dialog.hot_registered_gateway}] 已保存并即时生效，"
                "可在会话底部网关下拉框中直接切换；默认主服务变更将在下次重启后生效。"
            )
        elif dialog.hot_register_error:
            msg = (
                f"AI服务配置已保存，但即时初始化未通过（{dialog.hot_register_error}），"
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

    def show_knowledge_dialog(self) -> None:
        """显示知识库管理界面"""
        dialog: KnowledgeDialog = KnowledgeDialog(self)
        dialog.exec()

    def show_profile_dialog(self) -> None:
        """显示智能体管理界面"""
        dialog: ProfileDialog = ProfileDialog(self.engine, self)
        dialog.setWindowState(QtCore.Qt.WindowState.WindowMaximized)
        dialog.exec()

        # 重新加载智能体配置
        self.update_profile_combo()

    def show_tool_dialog(self) -> None:
        """显示工具"""
        dialog: ToolDialog = ToolDialog(self.engine, self)
        dialog.setWindowState(QtCore.Qt.WindowState.WindowMaximized)
        dialog.exec()

    def show_model_dialog(self) -> None:
        """显示模型"""
        dialog: ModelDialog = ModelDialog(self.engine, self)
        dialog.setWindowState(QtCore.Qt.WindowState.WindowMaximized)
        dialog.exec()

        for agent_widget in self.agent_widgets.values():
            agent_widget.load_favorite_models()

    def load_data(self) -> None:
        """加载智能体配置和所有会话"""
        self.update_profile_combo()
        self.restore_selected_profile()

        self.load_agent_widgets()

    def restore_selected_profile(self) -> None:
        """恢复上次保存的智能体配置选择"""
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
        """基于引擎轻量元数据列表刷新左侧会话列表（不触发未加载会话解析）。"""
        self.session_list.blockSignals(True)
        self.session_list.clear()

        metas: list[SessionMeta] = self.engine.list_session_metas()
        for meta in metas:
            item: QtWidgets.QListWidgetItem = QtWidgets.QListWidgetItem(meta.name)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, meta.id)
            self.session_list.addItem(item)

            if meta.id == self.current_id:
                self.session_list.setCurrentItem(item)

        self.session_list.blockSignals(False)

    def _ensure_agent_widget(self, session_id: str) -> AgentWidget | None:
        """按需获取或懒创建指定会话对应的 AgentWidget（同步注入会话级 ask_handler）。"""
        existing: AgentWidget | None = self.agent_widgets.get(session_id)
        if existing is not None:
            return existing

        agent: TaskAgent | None = self.engine.get_agent(session_id)
        if agent is None:
            return None

        return self.add_agent_widget(agent)

    def new_agent_widget(self) -> None:
        """创建新会话"""
        name: str = self.profile_combo.currentText()
        if not name:
            QtWidgets.QMessageBox.warning(self, "错误", "请先选择一个智能体配置")
            return

        profile: Profile | None = self.engine.get_profile(name)
        if not profile:
            QtWidgets.QMessageBox.warning(self, "错误", f"找不到智能体配置：{name}")
            return

        agent: TaskAgent = self.engine.create_agent(profile, save=True)
        self.add_agent_widget(agent)
        self.switch_agent_widget(agent.id)

    def add_agent_widget(self, agent: TaskAgent) -> AgentWidget:
        """为已物化智能体注入会话级非阻塞提问回调并创建会话窗口。"""
        agent.ask_handler = self.ask_manager.make_handler(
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
        widget.fork_requested.connect(self._on_widget_fork_requested)
        self.stacked_widget.addWidget(widget)
        self.agent_widgets[agent.id] = widget
        return widget

    def switch_agent_widget(self, session_id: str) -> None:
        """根据 ID 按需加载并切换到对应会话控件。"""
        widget: AgentWidget | None = self._ensure_agent_widget(session_id)
        if widget is None:
            self.update_agent_list()
            return

        self.current_id = session_id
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
        """从指定会话（或指定平衡前缀）分叉创建新会话并切换过去（流式期间禁止分叉）。"""
        active_widget: AgentWidget | None = self.agent_widgets.get(session_id)
        if active_widget is not None and active_widget.worker is not None:
            QtWidgets.QMessageBox.information(
                self,
                "会话运行中",
                "当前会话正在生成回复，请等待完成或停止后再创建分支。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )
            return

        try:
            child: TaskAgent = self.engine.fork_agent(
                session_id,
                message_count=message_count,
                save=True,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "分叉失败", str(exc))
            return

        self.add_agent_widget(child)
        self.switch_agent_widget(child.id)

    def fork_current_widget(self) -> None:
        """分叉当前选中的会话。"""
        if not self.current_id:
            QtWidgets.QMessageBox.warning(self, "警告", "没有选中的会话")
            return

        self.fork_agent_widget(self.current_id)

    def rename_agent_widget(self, session_id: str) -> None:
        """重命名会话（兼容尚未创建界面控件的历史会话）。"""
        agent: TaskAgent | None = self.engine.get_agent(session_id)
        if agent is None:
            return

        text, ok = QtWidgets.QInputDialog.getText(
            self,
            "重命名会话",
            "请输入新的会话名称：",
            text=agent.name
        )

        if ok and text:
            agent.rename(text)
            self.update_agent_list()

    def delete_agent_widget(self, session_id: str) -> None:
        """删除会话（先停止在途流再取消提问，支持直接删除未物化历史会话）。"""
        reply: QtWidgets.QMessageBox.StandardButton = QtWidgets.QMessageBox.question(
            self,
            "删除会话",
            "确定要删除该会话吗？此操作不可恢复。",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.Yes,
        )

        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        # 先置位在途流中止标志，再取消并关闭该会话挂起的交互提问弹窗
        widget: AgentWidget | None = self.agent_widgets.get(session_id)
        if widget is not None:
            widget.stop_stream()
        else:
            self.ask_manager.cancel_session(session_id)

        try:
            deleted: bool = self.engine.delete_agent(session_id)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "删除失败", f"无法删除会话文件：{exc}")
            return

        if not deleted:
            self.update_agent_list()
            return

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

        text: str = widget.build_markdown_text()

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
            write_text_file(path, text)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "错误", f"无法保存文件：{e}")

    def rename_current_widget(self) -> None:
        """重命名当前选中的会话"""
        if not self.current_id:
            QtWidgets.QMessageBox.warning(self, "警告", "没有选中的会话")
            return

        self.rename_agent_widget(self.current_id)

    def delete_current_widget(self) -> None:
        """删除当前选中的会话"""
        if not self.current_id:
            QtWidgets.QMessageBox.warning(self, "警告", "没有选中的会话")
            return

        self.delete_agent_widget(self.current_id)

    def show_about(self) -> None:
        """显示关于"""
        QtWidgets.QMessageBox.information(
            self,
            "关于",
            (
                "VeighNa Agent\n"
                "\n"
                f"版本号：{__version__}\n"
                "\n"
                f"运行目录：{WORKING_DIR}"
            ),
            QtWidgets.QMessageBox.StandardButton.Ok
        )

    def open_website(self) -> None:
        """打开官网"""
        QtGui.QDesktopServices.openUrl(QtCore.QUrl("https://www.github.com/vnpy/vnag"))

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """重写显示事件，首次显示时检查配置"""
        super().showEvent(event)

        if self.first_show:
            self.first_show = False

            # 延迟调用，让主界面先完成渲染
            QtCore.QTimer.singleShot(100, self.check_gateway_setting)

    def check_gateway_setting(self) -> None:
        """检查 Gateway 配置，如果未配置则弹出配置对话框"""
        gateway_type = get_setting("gateway_type")
        if not gateway_type:
            self.show_gateway_dialog()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """重写关闭事件，最小化到托盘而不是退出"""
        event.ignore()
        self.hide()
        self.tray_icon.showMessage(
            "VeighNa Agent",
            "程序已最小化到系统托盘",
            QtWidgets.QSystemTrayIcon.MessageIcon.Information,
            2000
        )

    def on_tray_icon_activated(self, reason: QtWidgets.QSystemTrayIcon.ActivationReason) -> None:
        """处理托盘图标激活事件"""
        if reason == QtWidgets.QSystemTrayIcon.ActivationReason.Trigger:
            self.show_normal()

    def show_normal(self) -> None:
        """显示主界面"""
        self.show()
        self.activateWindow()

    def cleanup(self, *, wait_ms: int = 3000) -> bool:
        """
        幂等有序释放资源，返回专属线程池是否已在超时内排空。

        执行顺序：容错保存界面配置 -> 停止全部在途流并置位中止标志 -> 唤醒并关闭所有挂起提问 ->
        有界等待专属线程池排空 -> 仅在排空后关闭引擎（超时则保留在途资源并允许后续补关）-> 隐藏托盘。
        """
        if self._cleaned_up and self._engine_closed:
            return True

        if not self._cleaned_up:
            try:
                save_selected_profile(self.profile_combo.currentText())
            except OSError as exc:
                self.engine.gateway.write_log(
                    sanitize_diagnostic(f"退出保存配置失败: {type(exc).__name__}: {exc}")
                )

            # 1. 先统一置位全部在途 Worker 与 Agent 的中止信号，再唤醒挂起提问防继续推理竞态
            widgets: list[AgentWidget] = list(self.agent_widgets.values())
            for widget in widgets:
                if widget.worker is not None:
                    widget.worker.stop()
                widget.cleanup()

            # 2. 关闭管理器并唤醒/关闭所有挂起提问弹窗
            self.ask_manager.cancel_all()
            self._cleaned_up = True

        # 3. 有界等待专属线程池排空（同步 HTTP 阻塞期不可瞬时强杀）
        drained: bool = self.thread_pool.waitForDone(wait_ms)

        # 4. 仅在线程池已排空时安全关闭引擎；超时时记录日志，避免强拆在途工具使用的 MCP/日志句柄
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

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """事件过滤器"""
        if obj is self.session_list and event.type() == QtCore.QEvent.Type.KeyPress:
            key_event: QtGui.QKeyEvent = cast(QtGui.QKeyEvent, event)
            if key_event.key() == QtCore.Qt.Key.Key_Delete:
                item: QtWidgets.QListWidgetItem = self.session_list.currentItem()
                if item:
                    self.delete_agent_widget(item.data(QtCore.Qt.ItemDataRole.UserRole))
                    return True

        return super().eventFilter(obj, event)

    def on_current_item_changed(
        self,
        current: QtWidgets.QListWidgetItem | None,
        previous: QtWidgets.QListWidgetItem | None
    ) -> None:
        """处理当前列表项改变事件（支持键盘导航）"""
        if current:
            session_id: str = current.data(QtCore.Qt.ItemDataRole.UserRole)
            self.switch_agent_widget(session_id)

    def on_menu_requested(self, pos: QtCore.QPoint) -> None:
        """显示会话的右键菜单"""
        item: QtWidgets.QListWidgetItem | None = self.session_list.itemAt(pos)
        if not item:
            return

        session_id: str = item.data(QtCore.Qt.ItemDataRole.UserRole)

        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        fork_action: QtGui.QAction = menu.addAction("分叉")
        fork_action.triggered.connect(lambda: self.fork_agent_widget(session_id))

        rename_action: QtGui.QAction = menu.addAction("重命名")
        rename_action.triggered.connect(lambda: self.rename_agent_widget(session_id))

        export_action: QtGui.QAction = menu.addAction("导出")
        export_action.triggered.connect(lambda: self.export_session_markdown(session_id))

        delete_action: QtGui.QAction = menu.addAction("删除")
        delete_action.triggered.connect(lambda: self.delete_agent_widget(session_id))

        menu.exec(self.session_list.mapToGlobal(pos))
