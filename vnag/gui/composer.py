"""PySide6 一体式 820px 中轴圆角消息输入卡片、组合模型选择器与 `@` / `/` 补全浮层。"""


from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final
import uuid

from ..host.completion import extract_at_path_partial
from ..object import Attachment
from ..utility import get_folder_path
from .chat import get_attachment_display_name, get_attachment_source
from .qt import QtCore, QtGui, QtWidgets
from .style import COLOR_PRIMARY_FG, COLOR_TEXT_SECONDARY, create_vector_icon

# 与 WebEngine 820px 正文阅读列对齐的卡片最大宽度
COMPOSER_BASE_MAX_WIDTH: Final[int] = 820

# 斜杠与路径候选共用一个弹窗，技能简介留出名称和标签的显示空间。
_MAX_COMPLETION_ITEMS: Final[int] = 12
_MAX_SKILL_DESCRIPTION_CHARS: Final[int] = 36


@dataclass(frozen=True, slots=True)
class CompletionEntry:
    """输入框 `@` 文件或 `/` 命令与技能补全候选条目。"""

    kind: str  # "file" | "dir" | "command" | "skill"
    label: str
    detail: str
    insert_text: str
    replace_start: int
    replace_end: int


class AttachmentInputWidget(QtWidgets.QTextEdit):
    """支持文件拖拽、剪贴板图片/文件粘贴与自适应增高的无边框多行输入框。"""

    attachment_paths_added: QtCore.Signal = QtCore.Signal(list)
    focus_changed: QtCore.Signal = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化支持文件拖拽、图片粘贴与高度自适应的无边框输入框。"""
        super().__init__(parent)

        self._min_height: int = 40
        self._max_height: int = 180

        self.setObjectName("vnagComposerInput")
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)
        self.setAcceptRichText(False)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.setFixedHeight(self._min_height)
        self.document().contentsChanged.connect(self._adjust_height)

    def set_height_bounds(self, min_height: int, max_height: int) -> None:
        """更新自适应高度的上下限并立即重算当前高度。"""
        self._min_height = max(32, min_height)
        self._max_height = max(self._min_height, max_height)
        self._adjust_height()

    def _adjust_height(self) -> None:
        doc_height: int = int(round(self.document().size().height())) + 10
        clamped: int = max(self._min_height, min(self._max_height, doc_height))
        if self.height() != clamped:
            self.setFixedHeight(clamped)

        need_scroll: bool = doc_height > self._max_height
        policy = (
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
            if need_scroll
            else QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        if self.verticalScrollBarPolicy() != policy:
            self.setVerticalScrollBarPolicy(policy)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """宽度变化引起换行重排时重新计算自适应高度。"""
        super().resizeEvent(event)
        self._adjust_height()

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:
        """获得焦点时通知外层输入卡片切换高亮边框。"""
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        """失去焦点时通知外层输入卡片取消高亮边框。"""
        super().focusOutEvent(event)
        self.focus_changed.emit(False)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """接受拖入的本地文件列表并放行常规文本拖拽。"""
        if self._extract_local_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """拖拽移动期间持续接受本地文件放置动作。"""
        if self._extract_local_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """将拖放的本地文件路径转化为待发送附件信号。"""
        paths: list[str] = self._extract_local_paths(event.mimeData())
        if paths:
            self.attachment_paths_added.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def canInsertFromMimeData(self, source: QtCore.QMimeData) -> bool:
        """允许从剪贴板粘贴本地文件、图片或普通文本。"""
        return bool(
            self._extract_local_paths(source)
            or source.hasImage()
            or super().canInsertFromMimeData(source)
        )

    def insertFromMimeData(self, source: QtCore.QMimeData) -> None:
        """优先将剪贴板文件或截图转为待发送附件，其余内容回退为纯文本粘贴。"""
        paths: list[str] = self._extract_local_paths(source)
        if paths:
            self.attachment_paths_added.emit(paths)
            return

        image_path: str | None = self._save_image_from_mime_data(source)
        if image_path:
            self.attachment_paths_added.emit([image_path])
            return

        super().insertFromMimeData(source)

    @staticmethod
    def _extract_local_paths(mime_data: QtCore.QMimeData | None) -> list[str]:
        if mime_data is None or not mime_data.hasUrls():
            return []

        paths: list[str] = []
        for url in mime_data.urls():
            if not url.isLocalFile():
                continue
            local_path: str = url.toLocalFile()
            if local_path and Path(local_path).is_file():
                paths.append(local_path)
        return paths

    @staticmethod
    def _save_image_from_mime_data(mime_data: QtCore.QMimeData | None) -> str | None:
        if mime_data is None or not mime_data.hasImage():
            return None

        image_data: object = mime_data.imageData()
        image: QtGui.QImage | None = None
        if isinstance(image_data, QtGui.QImage):
            image = image_data
        elif isinstance(image_data, QtGui.QPixmap):
            image = image_data.toImage()

        if image is None or image.isNull():
            return None

        image_dir: Path = get_folder_path("pasted_attachments")
        image_path: Path = image_dir.joinpath(f"clipboard_{uuid.uuid4().hex[:8]}.png")
        if not image.save(str(image_path)):
            return None

        return str(image_path)


class AttachmentChip(QtWidgets.QFrame):
    """单个待发送附件的紧凑预览芯片。"""

    remove_requested: QtCore.Signal = QtCore.Signal(int)

    def __init__(
        self,
        attachment: Attachment,
        index: int,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """构建单个待发送附件的紧凑预览芯片与移除按钮。"""
        super().__init__(parent)

        self.index: int = index
        self.setObjectName("attachmentChip")
        self.setFixedHeight(32)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 6, 2)
        layout.setSpacing(6)

        name_label = QtWidgets.QLabel(self._elide_text(get_attachment_display_name(attachment), 180))
        name_label.setObjectName("attachmentTitle")
        name_label.setToolTip(get_attachment_source(attachment))

        remove_button = QtWidgets.QToolButton()
        remove_button.setObjectName("attachmentRemoveButton")
        remove_button.setText("×")
        remove_button.setFixedSize(22, 22)
        remove_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        remove_button.setToolTip("移除此附件")
        remove_button.clicked.connect(lambda: self.remove_requested.emit(self.index))

        layout.addWidget(name_label)
        layout.addWidget(remove_button)

    def _elide_text(self, text: str, max_width: int) -> str:
        metrics: QtGui.QFontMetrics = self.fontMetrics()
        return str(metrics.elidedText(text, QtCore.Qt.TextElideMode.ElideRight, max_width))


class AttachmentPreviewWidget(QtWidgets.QWidget):
    """无外框水平可滚动的待发送附件预览条（空态零占位）。"""

    attachment_removed: QtCore.Signal = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化默认隐藏的水平可滚动附件预览条。"""
        super().__init__(parent)
        self.setVisible(False)

        self.scroll_area: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.scroll_area.setFixedHeight(38)

        self.content_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        self.content_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 2, 0, 2)
        self.content_layout.setSpacing(6)
        self.scroll_area.setWidget(self.content_widget)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 2)
        layout.addWidget(self.scroll_area)

    def set_attachments(self, attachments: list[Attachment]) -> None:
        """刷新待发送附件预览卡片列表。"""
        self._clear_content()
        if not attachments:
            self.setVisible(False)
            return

        for index, attachment in enumerate(attachments):
            chip = AttachmentChip(attachment, index, self.content_widget)
            chip.remove_requested.connect(self.attachment_removed)
            self.content_layout.addWidget(chip)

        self.content_layout.addStretch()
        self.setVisible(True)

    def _clear_content(self) -> None:
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()


class ComposerCompletionPopup(QtWidgets.QListWidget):
    """不抢占输入焦点的 `@` 工作区路径与 `/` 命令/技能补全浮层。"""

    entry_activated: QtCore.Signal = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化无边框、不抢焦点的输入补全浮层列表。"""
        super().__init__(parent)
        self.setObjectName("vnagCompletionPopup")
        self.setWindowFlags(
            QtCore.Qt.WindowType.ToolTip | QtCore.Qt.WindowType.FramelessWindowHint
        )
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.itemClicked.connect(self._on_item_clicked)
        self._entries: list[CompletionEntry] = []

    def show_entries(self, entries: list[CompletionEntry], anchor: QtWidgets.QWidget) -> None:
        """在指定锚点控件上方展示补全候选列表（空列表时自动隐藏）。"""
        self._entries = list(entries)
        self.clear()
        if not entries:
            self.hide()
            return

        for entry in entries:
            text: str = f"{entry.label}   {entry.detail}" if entry.detail else entry.label
            item = QtWidgets.QListWidgetItem(text)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, entry)
            self.addItem(item)

        self.setCurrentRow(0)
        row_h: int = 34
        popup_h: int = min(240, len(entries) * row_h + 10)
        popup_w: int = max(300, min(anchor.width(), 560))
        self.setFixedSize(popup_w, popup_h)

        top_left: QtCore.QPoint = anchor.mapToGlobal(QtCore.QPoint(0, -popup_h - 6))
        self.move(top_left)
        self.show()

    def current_entry(self) -> CompletionEntry | None:
        """返回当前高亮选中的补全条目。"""
        row: int = self.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def move_selection(self, delta: int) -> None:
        """按方向步长循环移动选中项。"""
        count: int = self.count()
        if count <= 0:
            return
        next_row: int = (self.currentRow() + delta) % count
        self.setCurrentRow(next_row)

    def _on_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        entry: object = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if isinstance(entry, CompletionEntry):
            self.entry_activated.emit(entry)


class ComposerWidget(QtWidgets.QWidget):
    """与 820px 阅读列对齐的现代圆角输入卡片（内嵌附件、组合模型选择器和圆形发送/停止）。"""

    configure_models_requested: QtCore.Signal = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """构建居中限宽的圆角输入卡片、状态胶囊、附件条与底部操作行。"""
        super().__init__(parent)
        self.setObjectName("vnagComposerContainer")

        self._has_attachments: bool = False
        self._busy: bool = False

        screen: QtGui.QScreen | None = QtWidgets.QApplication.primaryScreen()
        available_height: int = screen.availableGeometry().height() if screen else 900
        max_input_height: int = max(120, min(200, available_height // 4))

        # 居中限宽容器（默认 820px，与正文阅读列右缘对齐并支持缩放联动）
        self._center_box: QtWidgets.QWidget = QtWidgets.QWidget()
        self._center_box.setMaximumWidth(COMPOSER_BASE_MAX_WIDTH)
        self._center_box.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )

        # 1. 上方内容自适应宽度的运行状态胶囊
        self.tool_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.tool_label.setObjectName("vnagToolPill")
        self.tool_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.tool_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Maximum,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.tool_label.hide()

        # 2. 一体式圆角输入卡片
        self.card: QtWidgets.QFrame = QtWidgets.QFrame()
        self.card.setObjectName("vnagComposerCard")
        self.card.setProperty("focused", False)

        self.attachment_preview_widget: AttachmentPreviewWidget = AttachmentPreviewWidget()

        self.input_widget: AttachmentInputWidget = AttachmentInputWidget()
        self.input_widget.set_height_bounds(48, max_input_height)
        self.input_widget.setPlaceholderText("输入消息，@ 引用文件，/ 执行命令或技能...")
        self.input_widget.focus_changed.connect(self._on_input_focus_changed)
        self.input_widget.textChanged.connect(self._sync_send_button_empty_state)

        # 补全浮层
        self.completion_popup: ComposerCompletionPopup = ComposerCompletionPopup(self)

        # 3. 底部内嵌操作行（左：附件；右：组合「模型 · 强度 ▾」按钮 + 36px 圆形发送/停止）
        self.attach_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.attach_button.setProperty("vnagIconButton", True)
        self.attach_button.setProperty("vnagGhostButton", True)
        self.attach_button.setIcon(create_vector_icon("attach", color=COLOR_TEXT_SECONDARY, size=18))
        self.attach_button.setIconSize(QtCore.QSize(18, 18))
        self.attach_button.setFixedSize(34, 34)
        self.attach_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.attach_button.setToolTip("添加图片或文件")

        # 保留后端兼容下拉框实例（隐藏状态，供既有属性与测试契约读写）
        self.gateway_combo: QtWidgets.QComboBox = QtWidgets.QComboBox(self)
        self.gateway_combo.setProperty("vnagComposerCombo", True)
        self.gateway_combo.hide()

        self.model_combo: QtWidgets.QComboBox = QtWidgets.QComboBox(self)
        self.model_combo.setProperty("vnagComposerCombo", True)
        self.model_combo.setPlaceholderText("选择模型")
        self.model_combo.hide()

        self.effort_combo: QtWidgets.QComboBox = QtWidgets.QComboBox(self)
        self.effort_combo.setProperty("vnagComposerCombo", True)
        self.effort_combo.hide()

        # 组合触发按钮（单入口切换模型、推理强度与多网关）
        self.model_trigger_button: QtWidgets.QPushButton = QtWidgets.QPushButton("选择模型 ▾")
        self.model_trigger_button.setObjectName("vnagModelTrigger")
        self.model_trigger_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.model_trigger_button.setToolTip("切换模型、推理强度或 AI 服务")
        self.model_trigger_button.clicked.connect(self._show_model_menu)

        self.send_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.send_button.setObjectName("vnagSendButton")
        self.send_button.setProperty("empty", True)
        self.send_button.setIcon(create_vector_icon("send", color=COLOR_PRIMARY_FG, size=17))
        self.send_button.setIconSize(QtCore.QSize(17, 17))
        self.send_button.setFixedSize(36, 36)
        self.send_button.setToolTip("发送消息 (Enter)")
        self.send_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

        self.stop_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.stop_button.setObjectName("vnagStopButton")
        self.stop_button.setIcon(create_vector_icon("stop", color="#FFFFFF", size=15))
        self.stop_button.setIconSize(QtCore.QSize(15, 15))
        self.stop_button.setFixedSize(36, 36)
        self.stop_button.setToolTip("停止生成")
        self.stop_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.stop_button.setVisible(False)

        action_row = QtWidgets.QHBoxLayout()
        action_row.setContentsMargins(0, 4, 0, 0)
        action_row.setSpacing(6)
        action_row.addWidget(self.attach_button)
        action_row.addStretch()
        action_row.addWidget(self.model_trigger_button)
        action_row.addWidget(self.stop_button)
        action_row.addWidget(self.send_button)

        card_layout = QtWidgets.QVBoxLayout(self.card)
        card_layout.setContentsMargins(16, 10, 14, 10)
        card_layout.setSpacing(4)
        card_layout.addWidget(self.attachment_preview_widget)
        card_layout.addWidget(self.input_widget)
        card_layout.addLayout(action_row)

        center_vbox = QtWidgets.QVBoxLayout(self._center_box)
        center_vbox.setContentsMargins(0, 0, 0, 0)
        center_vbox.setSpacing(6)
        center_vbox.addWidget(self.tool_label, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        center_vbox.addWidget(self.card)

        root_layout = QtWidgets.QHBoxLayout(self)
        root_layout.setContentsMargins(16, 4, 16, 14)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._center_box)

    def set_zoom_factor(self, factor: float) -> None:
        """同步 WebEngine 缩放倍数，保持输入卡片与正文阅读列中轴宽度一致。"""
        clamped: float = max(0.75, min(1.8, float(factor)))
        target: int = max(560, int(round(COMPOSER_BASE_MAX_WIDTH * clamped)))
        self._center_box.setMaximumWidth(target)

    def refresh_model_trigger(self) -> None:
        """根据底层网关/模型/推理下拉框刷新组合触发按钮文案与提示。"""
        model_text: str = self.model_combo.currentText().strip()
        effort_text: str = self.effort_combo.currentText().strip()
        gateway_text: str = self.gateway_combo.currentText().strip()

        if not model_text:
            label: str = "选择模型 ▾"
        elif effort_text and effort_text != "默认":
            label = f"{model_text} · {effort_text} ▾"
        else:
            label = f"{model_text} ▾"

        self.model_trigger_button.setText(label)
        tooltip_parts: list[str] = []
        if gateway_text and self.gateway_combo.count() > 1:
            tooltip_parts.append(f"AI 服务：{gateway_text}")
        tooltip_parts.append(f"模型：{model_text or '未配置'}")
        tooltip_parts.append(f"推理强度：{effort_text or '默认'}")
        self.model_trigger_button.setToolTip("\n".join(tooltip_parts))

    def build_model_menu(self) -> QtWidgets.QMenu:
        """构造组合模型/推理/网关弹出菜单（独立公开便于离线测试核验）。"""
        menu = QtWidgets.QMenu(self)

        # 1. 模型列表
        model_count: int = self.model_combo.count()
        current_model: str = self.model_combo.currentText()
        if model_count > 0:
            model_header = menu.addAction("模型")
            model_header.setEnabled(False)
            for idx in range(model_count):
                name: str = self.model_combo.itemText(idx)
                act = menu.addAction(name)
                act.setCheckable(True)
                act.setChecked(name == current_model)
                act.triggered.connect(
                    lambda _checked=False, n=name: self._select_combo_text(self.model_combo, n)
                )
        else:
            cfg_act = menu.addAction("配置常用模型...")
            cfg_act.triggered.connect(self.configure_models_requested.emit)

        # 2. 推理强度
        effort_count: int = self.effort_combo.count()
        current_effort_idx: int = self.effort_combo.currentIndex()
        if effort_count > 0:
            menu.addSeparator()
            effort_header = menu.addAction("推理强度")
            effort_header.setEnabled(False)
            for idx in range(effort_count):
                label: str = self.effort_combo.itemText(idx)
                act = menu.addAction(label)
                act.setCheckable(True)
                act.setChecked(idx == current_effort_idx)
                act.triggered.connect(
                    lambda _checked=False, i=idx: self._select_combo_index(self.effort_combo, i)
                )

        # 3. 多网关子菜单（仅配置多个 AI 服务时展示）
        if self.gateway_combo.count() > 1:
            menu.addSeparator()
            gw_menu = menu.addMenu(f"AI 服务 ({self.gateway_combo.currentText()})")
            current_gw: str = self.gateway_combo.currentText()
            for idx in range(self.gateway_combo.count()):
                gateway_name: str = self.gateway_combo.itemText(idx)
                act = gw_menu.addAction(gateway_name)
                act.setCheckable(True)
                act.setChecked(gateway_name == current_gw)
                act.triggered.connect(
                    lambda _checked=False, g=gateway_name: self._select_combo_text(self.gateway_combo, g)
                )

        return menu

    def _show_model_menu(self) -> None:
        if self._busy:
            return
        menu: QtWidgets.QMenu = self.build_model_menu()
        try:
            menu_h: int = menu.sizeHint().height()
            pos: QtCore.QPoint = self.model_trigger_button.mapToGlobal(QtCore.QPoint(0, -menu_h - 4))
            menu.exec(pos)
        finally:
            menu.deleteLater()

    def _select_combo_text(self, combo: QtWidgets.QComboBox, text: str) -> None:
        combo.setCurrentText(text)
        self.refresh_model_trigger()

    def _select_combo_index(self, combo: QtWidgets.QComboBox, index: int) -> None:
        combo.setCurrentIndex(index)
        self.refresh_model_trigger()

    def set_has_attachments(self, has_attachments: bool) -> None:
        """同步待发送附件存在状态以刷新发送按钮亮暗反馈。"""
        self._has_attachments = has_attachments
        self._sync_send_button_empty_state()

    def _sync_send_button_empty_state(self) -> None:
        is_empty: bool = (not self.input_widget.toPlainText().strip()) and (not self._has_attachments)
        if self.send_button.property("empty") != is_empty:
            self.send_button.setProperty("empty", is_empty)
            style = self.send_button.style()
            if style is not None:
                style.unpolish(self.send_button)
                style.polish(self.send_button)

    def _on_input_focus_changed(self, focused: bool) -> None:
        self.card.setProperty("focused", focused)
        style = self.card.style()
        if style is not None:
            style.unpolish(self.card)
            style.polish(self.card)
        if not focused and not self.completion_popup.underMouse():
            self.completion_popup.hide()

    def set_busy(self, busy: bool, *, allow_steer: bool = False) -> None:
        """切换圆形发送/停止按钮；流式对话中允许保持输入区可发送插话转向，锁定模型切换控件。"""
        self._busy = busy
        can_steer: bool = busy and allow_steer
        self.send_button.setVisible((not busy) or can_steer)
        self.stop_button.setVisible(busy)
        self.attach_button.setEnabled((not busy) or can_steer)
        self.model_trigger_button.setEnabled(not busy)
        self.gateway_combo.setEnabled(not busy)
        self.model_combo.setEnabled(not busy)
        self.effort_combo.setEnabled(not busy)
        if can_steer:
            self.send_button.setToolTip("排队插话转向 (Enter)")
            self.input_widget.setPlaceholderText("运行中：直接输入发送可排队插话转向...")
        else:
            self.send_button.setToolTip("发送消息 (Enter)")
            self.input_widget.setPlaceholderText("输入消息，@ 引用文件，/ 执行命令或技能...")
        if busy and not can_steer:
            self.completion_popup.hide()


def invoke_slash_completion(
    text: str,
    cursor_pos: int,
    commands: list[tuple[str, str]],
    skills: list[tuple[str, str]],
) -> list[CompletionEntry]:
    """按输入框首词筛选命令和技能。命令优先，选择技能后可继续填写问题。"""
    prefix = text[:cursor_pos]
    if not prefix.startswith("/") or any(char.isspace() for char in prefix):
        return []

    needle = prefix[1:].lower()
    command_names = {command.lower() for command, _ in commands}
    results: list[CompletionEntry] = []
    for command, description in commands:
        if needle not in command.lstrip("/").lower():
            continue

        results.append(CompletionEntry(
            kind="command",
            label=command,
            detail=description,
            insert_text=command,
            replace_start=0,
            replace_end=cursor_pos,
        ))

    for name, description in skills:
        label = f"/{name}"
        if label.lower() in command_names or (needle and needle not in name.lower()):
            continue

        summary = description.strip()[:_MAX_SKILL_DESCRIPTION_CHARS] or "内置/本地技能"
        results.append(CompletionEntry(
            kind="skill",
            label=label,
            detail=f"[技能] {summary}",
            insert_text=f"{label} ",
            replace_start=0,
            replace_end=cursor_pos,
        ))

    return results[:_MAX_COMPLETION_ITEMS]


def build_at_completions(
    text: str,
    cursor_pos: int,
    workspace_cwd: Path | None,
    matcher: Callable[[Path, str], list[str]],
) -> list[CompletionEntry]:
    """根据光标前 `@` 片段生成工作区相对路径补全候选（纯函数便于单测）。"""
    if workspace_cwd is None:
        return []

    token = extract_at_path_partial(text[:cursor_pos])
    if token is None:
        return []

    at_offset, partial = token
    matches: list[str] = matcher(workspace_cwd, partial)
    entries: list[CompletionEntry] = []
    for rel_path in matches[:_MAX_COMPLETION_ITEMS]:
        is_dir: bool = rel_path.endswith("/")
        insert_text: str = f"@{rel_path}" if is_dir else f"@{rel_path} "
        entries.append(
            CompletionEntry(
                kind="dir" if is_dir else "file",
                label=f"@{rel_path}",
                detail="目录" if is_dir else "文件",
                insert_text=insert_text,
                replace_start=at_offset,
                replace_end=cursor_pos,
            )
        )
    return entries
