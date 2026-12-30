"""设置窗口常用模型页：后台线程池拉取各网关模型列表，并维护对话中可切换的常用模型排序。"""

from collections import defaultdict
from functools import partial

from ...engine import AgentEngine
from ...gateway import sanitize_diagnostic
from ...object import ModelInfo
from ..qt import QtCore, QtGui, QtWidgets
from ..setting import load_favorite_models, save_favorite_models
from ..worker import ModelFetchPool, ModelListWorker, get_model_fetch_pool
from .card import install_scroll_wheel_guard, create_page_header


class ModelSettingsPage(QtWidgets.QWidget):
    """常用模型管理页：支持按网关切换、关键字过滤全量模型树与常用排序。"""

    saved: QtCore.Signal = QtCore.Signal()

    def __init__(
        self,
        engine: AgentEngine,
        parent: QtWidgets.QWidget | None = None,
        *,
        defer_load: bool = False,
        show_header: bool = True,
    ) -> None:
        """初始化常用模型管理页；支持异步惰性拉取模型树与代次防串台。"""
        super().__init__(parent)
        self._engine: AgentEngine = engine
        self._models_loaded: bool = False
        self._show_header: bool = show_header
        self._load_generation: int = 0
        self._active_worker: ModelListWorker | None = None
        self._closed: bool = False
        self._model_pool: ModelFetchPool = get_model_fetch_pool()
        self._init_ui(defer_load=defer_load)

    def _init_ui(self, *, defer_load: bool = False) -> None:
        """构建网关选择与过滤栏、左侧全量模型树与右侧常用模型排序区。"""
        self.gateway_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.gateway_combo.addItems(self._engine.list_gateways())
        install_scroll_wheel_guard(self.gateway_combo)
        self.gateway_combo.currentTextChanged.connect(self._on_gateway_combo_changed)

        self.filter_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        self.filter_line.setPlaceholderText("按模型 ID / 名称 / 厂商过滤...")
        self.filter_line.setClearButtonEnabled(True)
        self.filter_line.textChanged.connect(self.apply_model_filter)

        self.refresh_button: QtWidgets.QPushButton = QtWidgets.QPushButton("刷新")
        self.refresh_button.setProperty("vnagCompactButton", True)
        self.refresh_button.setToolTip("重新向当前 AI 服务查询最新可用模型列表")
        self.refresh_button.clicked.connect(lambda: self.request_models_async(refresh=True))

        top_bar = QtWidgets.QHBoxLayout()
        top_bar.addWidget(QtWidgets.QLabel("AI 服务"))
        top_bar.addWidget(self.gateway_combo)
        top_bar.addSpacing(8)
        top_bar.addWidget(self.filter_line, 1)
        top_bar.addWidget(self.refresh_button)

        scope_hint = QtWidgets.QLabel(
            "常用模型按模型 ID 跨 AI 服务共享；当前服务未返回的已收藏模型不会被自动移除。"
        )
        scope_hint.setObjectName("vnagSettingsPageHint")
        scope_hint.setWordWrap(True)

        headers: list[str] = ["厂商", "模型"]
        self.tree_widget: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree_widget.setColumnCount(len(headers))
        self.tree_widget.setHeaderLabels(headers)
        self.tree_widget.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree_widget.customContextMenuRequested.connect(self.show_context_menu)
        self.tree_widget.itemDoubleClicked.connect(lambda _item, _col: self.add_model())

        self.favorite_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        self.favorite_list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.favorite_list.customContextMenuRequested.connect(self.show_favorite_context_menu)

        add_button = QtWidgets.QPushButton(">")
        add_button.setProperty("vnagCompactButton", True)
        add_button.setToolTip("添加到常用模型")
        add_button.clicked.connect(self.add_model)
        add_button.setFixedSize(36, 32)

        remove_button = QtWidgets.QPushButton("<")
        remove_button.setProperty("vnagCompactButton", True)
        remove_button.setToolTip("从常用模型移除")
        remove_button.clicked.connect(self.remove_model)
        remove_button.setFixedSize(36, 32)

        up_button = QtWidgets.QPushButton("↑")
        up_button.setProperty("vnagCompactButton", True)
        up_button.setToolTip("上移")
        up_button.clicked.connect(self.move_model_up)
        up_button.setFixedSize(36, 32)

        down_button = QtWidgets.QPushButton("↓")
        down_button.setProperty("vnagCompactButton", True)
        down_button.setToolTip("下移")
        down_button.clicked.connect(self.move_model_down)
        down_button.setFixedSize(36, 32)

        button_vbox = QtWidgets.QVBoxLayout()
        button_vbox.addStretch()
        button_vbox.addWidget(add_button)
        button_vbox.addWidget(remove_button)
        button_vbox.addSpacing(16)
        button_vbox.addWidget(up_button)
        button_vbox.addWidget(down_button)
        button_vbox.addStretch()

        button_widget = QtWidgets.QWidget()
        button_widget.setLayout(button_vbox)
        button_widget.setFixedWidth(52)

        splitter = QtWidgets.QSplitter()
        splitter.setHandleWidth(1)
        splitter.addWidget(self.tree_widget)
        splitter.addWidget(button_widget)
        splitter.addWidget(self.favorite_list)
        splitter.setSizes([340, 52, 300])
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 4)

        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存")
        self.save_button.setProperty("vnagPrimaryButton", True)
        self.save_button.clicked.connect(self.save_settings)

        bottom_hbox = QtWidgets.QHBoxLayout()
        bottom_hbox.addWidget(scope_hint, 1)
        bottom_hbox.addSpacing(12)
        bottom_hbox.addWidget(self.save_button)

        vbox = QtWidgets.QVBoxLayout(self)
        if self._show_header:
            vbox.setContentsMargins(24, 16, 24, 20)
            vbox.addWidget(create_page_header("常用模型", "从已连接的 AI 服务挑选并排序常用模型"))
        else:
            vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(12)
        vbox.addLayout(top_bar)
        vbox.addWidget(splitter, 1)
        vbox.addLayout(bottom_hbox)

        self.load_settings()
        if not defer_load:
            self.populate_models()

    def ensure_models_loaded(self) -> None:
        """首次进入常用模型页时异步触发模型树加载，避免阻塞弹窗首帧或主线程。"""
        if not self._models_loaded:
            self.request_models_async()

    def _on_gateway_combo_changed(self, _gateway_name: str = "") -> None:
        """切换网关后异步刷新模型树（首次未加载前保持惰性）。"""
        if self._models_loaded:
            self.request_models_async()

    def request_models_async(self, *, refresh: bool = False) -> None:
        """在后台线程池异步拉取当前网关模型列表，使用递增代次丢弃过期回包。"""
        if self._closed:
            return
        self._models_loaded = True
        self._load_generation += 1
        gen: int = self._load_generation

        if self._active_worker is not None:
            self._active_worker.cancel()

        self.tree_widget.clear()
        loading_item = QtWidgets.QTreeWidgetItem(
            self.tree_widget,
            ["加载中", "正在获取可用模型列表..."],
        )
        loading_item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
        for i in range(self.tree_widget.columnCount()):
            self.tree_widget.resizeColumnToContents(i)

        gateway_name: str | None = self.gateway_combo.currentText() or None
        worker = ModelListWorker(
            partial(self._engine.list_models, refresh=refresh, raise_on_error=True),
            gateway_name,
            gen,
        )
        self._active_worker = worker
        worker.signals.loaded.connect(self._on_models_loaded)
        self._model_pool.start(worker)

    def _on_models_loaded(
        self,
        generation: int,
        gateway_name: str,
        models: object,
        error_text: str,
    ) -> None:
        """在主线程消费最新代次的异步模型结果；忽略过期或已关闭页面的回调。"""
        if self._closed or generation != self._load_generation:
            return
        self._active_worker = None
        model_list: list[ModelInfo] = list(models) if isinstance(models, list) else []
        self._render_models_tree(model_list, error_text=error_text)
        if model_list:
            self._model_pool.models_available.emit(self._engine, gateway_name)

    def populate_models(self, _gateway_name: str = "") -> None:
        """同步按当前选中网关填充全量模型分类树并应用过滤关键字（兼容独立调用）。"""
        self._models_loaded = True
        self._load_generation += 1
        if self._active_worker is not None:
            self._active_worker.cancel()
            self._active_worker = None

        gateway_name: str | None = self.gateway_combo.currentText() or None
        try:
            models: list[ModelInfo] = list(
                self._engine.list_models(gateway_name, raise_on_error=True)
            )
            error_text: str = ""
        except Exception as exc:
            models = []
            error_text = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
        self._render_models_tree(models, error_text=error_text)

    def _render_models_tree(
        self,
        models: list[ModelInfo],
        *,
        error_text: str = "",
    ) -> None:
        """将模型列表按厂商分组渲染到全量模型树并应用关键字过滤。"""
        by_provider: dict[str, list[ModelInfo]] = defaultdict(list)
        for info in models:
            key: str = info.provider or "其他"
            by_provider[key].append(info)

        self.tree_widget.clear()
        if not by_provider:
            msg: str = (
                f"获取模型失败：{error_text}"
                if error_text
                else "未获取到可用模型，请检查 AI 服务配置或运行日志"
            )
            empty_item = QtWidgets.QTreeWidgetItem(self.tree_widget, ["提示", msg])
            empty_item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
            for i in range(self.tree_widget.columnCount()):
                self.tree_widget.resizeColumnToContents(i)
            return

        for provider, infos in sorted(by_provider.items()):
            vendor_item = QtWidgets.QTreeWidgetItem(self.tree_widget, [provider, ""])
            for info in sorted(infos, key=lambda x: x.name or x.id):
                display: str = info.name or info.id
                item = QtWidgets.QTreeWidgetItem(vendor_item, ["", display])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, info.id)

        self.tree_widget.expandAll()
        self.apply_model_filter(self.filter_line.text())
        for i in range(self.tree_widget.columnCount()):
            self.tree_widget.resizeColumnToContents(i)

    def cleanup(self) -> None:
        """置位关闭标记与过期代次并通知在途查询取消（后台阻塞网络请求可能继续运行至自然结束，其回调将被忽略）。"""
        self._closed = True
        self._load_generation += 1
        if self._active_worker is not None:
            self._active_worker.cancel()
            self._active_worker = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """控件关闭时同步清理异步模型拉取线程池。"""
        self.cleanup()
        super().closeEvent(event)

    def apply_model_filter(self, keyword: str) -> None:
        """按关键字过滤全量模型树中的厂商与模型条目。"""
        query: str = keyword.strip().lower()
        for i in range(self.tree_widget.topLevelItemCount()):
            vendor_item = self.tree_widget.topLevelItem(i)
            if vendor_item is None:
                continue
            if vendor_item.childCount() == 0:
                continue
            vendor_text: str = vendor_item.text(0).lower()
            any_visible: bool = False
            for j in range(vendor_item.childCount()):
                child = vendor_item.child(j)
                if child is None:
                    continue
                model_id: str = str(child.data(0, QtCore.Qt.ItemDataRole.UserRole) or "").lower()
                display_text: str = child.text(1).lower()
                matched: bool = (
                    not query
                    or query in model_id
                    or query in display_text
                    or query in vendor_text
                )
                child.setHidden(not matched)
                if matched:
                    any_visible = True
            vendor_item.setHidden(not any_visible)

    def load_settings(self) -> None:
        """加载已保存的常用模型列表。"""
        self.favorite_list.clear()
        self.favorite_list.addItems(load_favorite_models())

    def save_settings(self) -> bool:
        """持久化常用模型列表并发射 saved 信号。"""
        models: list[str] = []
        for i in range(self.favorite_list.count()):
            item = self.favorite_list.item(i)
            if item is not None:
                models.append(item.text())

        save_favorite_models(models)
        self.saved.emit()
        QtWidgets.QMessageBox.information(
            self,
            "成功",
            "常用模型配置已保存！",
            QtWidgets.QMessageBox.StandardButton.Ok,
        )
        return True

    def add_model(self) -> None:
        """将左侧当前选中的模型添加到右侧常用列表。"""
        item = self.tree_widget.currentItem()
        if item is None:
            return
        model_name: str | None = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not model_name:
            return

        current_models: list[str] = [
            it.text()
            for i in range(self.favorite_list.count())
            if (it := self.favorite_list.item(i)) is not None
        ]
        if model_name not in current_models:
            self.favorite_list.addItem(model_name)

    def remove_model(self) -> None:
        """从常用列表中移除当前选中模型。"""
        item = self.favorite_list.currentItem()
        if item is not None:
            row: int = self.favorite_list.row(item)
            self.favorite_list.takeItem(row)

    def move_model_up(self) -> None:
        """将当前选中的常用模型上移一位。"""
        current_row: int = self.favorite_list.currentRow()
        if current_row > 0:
            item = self.favorite_list.takeItem(current_row)
            if item is not None:
                self.favorite_list.insertItem(current_row - 1, item)
                self.favorite_list.setCurrentRow(current_row - 1)

    def move_model_down(self) -> None:
        """将当前选中的常用模型下移一位。"""
        current_row: int = self.favorite_list.currentRow()
        if 0 <= current_row < self.favorite_list.count() - 1:
            item = self.favorite_list.takeItem(current_row)
            if item is not None:
                self.favorite_list.insertItem(current_row + 1, item)
                self.favorite_list.setCurrentRow(current_row + 1)

    def show_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示全量模型树的展开/折叠右键菜单。"""
        menu = QtWidgets.QMenu(self)
        expand_action = menu.addAction("全部展开")
        expand_action.triggered.connect(self.tree_widget.expandAll)
        collapse_action = menu.addAction("全部折叠")
        collapse_action.triggered.connect(self.tree_widget.collapseAll)
        try:
            menu.exec(self.tree_widget.viewport().mapToGlobal(pos))
        finally:
            menu.deleteLater()

    def show_favorite_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示常用模型列表的排序与移除右键菜单。"""
        item = self.favorite_list.itemAt(pos)
        if item is None:
            return
        menu = QtWidgets.QMenu(self)
        up_action = menu.addAction("上移")
        up_action.triggered.connect(self.move_model_up)
        down_action = menu.addAction("下移")
        down_action.triggered.connect(self.move_model_down)
        menu.addSeparator()
        remove_action = menu.addAction("移除")
        remove_action.triggered.connect(self.remove_model)
        menu.exec(self.favorite_list.viewport().mapToGlobal(pos))
