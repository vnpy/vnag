"""设置窗口「通用」分区：界面外观、工作区项目目录、快捷键速查与关于信息。"""

from pathlib import Path
from typing import Final

from ... import __version__
from ...utility import get_file_path, get_working_dir
from ..qt import QtCore, QtGui, QtWidgets
from ..setting import (
    MAX_UI_FONT_PX,
    MIN_UI_FONT_PX,
    SETTING_FILENAME,
    load_font_family,
    load_saved_projects,
    load_ui_font_px,
    load_zoom_factor,
    save_font_family,
    save_saved_projects,
    save_ui_font_px,
    save_zoom_factor,
)
from ..style import apply_theme
from .card import SettingsCard, install_scroll_wheel_guard, create_page_header, create_status_badge


# 主窗口常用快捷键速查表
_SHORTCUT_REFERENCE: Final[tuple[tuple[str, str], ...]] = (
    ("Ctrl+N", "新建会话"),
    ("Ctrl+B", "折叠 / 展开侧边栏"),
    ("Ctrl+K", "聚焦搜索会话"),
    ("Alt+← / Alt+→", "返回 / 前进切换历史会话"),
    ("Ctrl+,", "打开设置窗口"),
    ("Ctrl++ / Ctrl+- / Ctrl+0", "全局放大 / 缩小 / 重置界面缩放"),
    ("Ctrl+Q", "安全退出应用"),
    ("Enter / Shift+Enter", "发送消息 / 插入换行"),
    ("Delete", "删除列表当前选中会话"),
)


def get_config_dir() -> Path:
    """动态解析当前生效的运行配置目录（`.vnag/`）。"""
    return get_file_path(SETTING_FILENAME).parent


def open_local_directory(path: Path) -> None:
    """使用系统文件管理器打开指定本地目录。"""
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))


class GeneralSettingsPage(QtWidgets.QWidget):
    """通用设置页：分组卡片行布局（外观、工作区项目、窗口快捷键与底部关于信息）。"""

    projects_changed: QtCore.Signal = QtCore.Signal(list)
    zoom_reset: QtCore.Signal = QtCore.Signal()
    font_changed: QtCore.Signal = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化通用设置页并加载持久化偏好。"""
        super().__init__(parent)
        self._font_save_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._font_save_timer.setSingleShot(True)
        self._font_save_timer.setInterval(300)
        self._font_save_timer.timeout.connect(lambda: self.save_font_settings(silent=True))

        self._scroll_about_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._scroll_about_timer.setSingleShot(True)
        self._scroll_about_timer.setInterval(0)
        self._scroll_about_timer.timeout.connect(self._do_scroll_to_about)

        self._init_ui()
        self.load_values()

    def _init_ui(self) -> None:
        """构建外观、项目目录、窗口快捷键与关于四组卡片行。"""
        content = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(content)
        vbox.setContentsMargins(24, 6, 24, 24)
        vbox.setSpacing(20)

        vbox.addWidget(create_page_header("通用", "配置界面外观、工作区项目目录与版本信息"))

        # 1. 外观卡片（字体与字号自动防抖生效，缩放一键复位）
        appearance_card = SettingsCard("外观")

        self.font_family_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        self.font_family_line.setFixedWidth(230)
        self.font_family_line.setPlaceholderText("例如：微软雅黑、Noto Sans CJK SC")
        self.font_family_line.editingFinished.connect(lambda: self.save_font_settings(silent=True))
        appearance_card.add_row(
            "界面字体",
            "自定义默认字体家族，输入完成并回车或失焦后自动生效",
            self.font_family_line,
        )

        self.font_size_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.font_size_spin.setRange(MIN_UI_FONT_PX, MAX_UI_FONT_PX)
        self.font_size_spin.setSuffix(" px")
        self.font_size_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.font_size_spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.font_size_spin.setFixedWidth(88)
        install_scroll_wheel_guard(self.font_size_spin)
        self.font_size_spin.valueChanged.connect(self._schedule_font_save)
        appearance_card.add_row(
            "界面字号",
            "调整全局界面像素字号；也可在主窗口按 Ctrl++ / Ctrl+- 联动缩放",
            self.font_size_spin,
        )

        zoom_control = QtWidgets.QWidget()
        zoom_hbox = QtWidgets.QHBoxLayout(zoom_control)
        zoom_hbox.setContentsMargins(0, 0, 0, 0)
        zoom_hbox.setSpacing(10)
        self.zoom_value_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.zoom_value_label.setObjectName("vnagSettingsRowDesc")
        self.reset_zoom_button: QtWidgets.QPushButton = QtWidgets.QPushButton("重置缩放")
        self.reset_zoom_button.clicked.connect(self.reset_zoom)
        zoom_hbox.addWidget(self.zoom_value_label)
        zoom_hbox.addWidget(self.reset_zoom_button)
        appearance_card.add_row(
            "对话缩放",
            "当前对话阅读区域缩放比例，点击恢复为 100%",
            zoom_control,
        )
        vbox.addWidget(appearance_card)

        # 2. 工作区项目目录卡片
        projects_card = SettingsCard("工作区项目")

        proj_actions = QtWidgets.QWidget()
        proj_hbox = QtWidgets.QHBoxLayout(proj_actions)
        proj_hbox.setContentsMargins(0, 0, 0, 0)
        proj_hbox.setSpacing(8)
        self.add_project_button: QtWidgets.QPushButton = QtWidgets.QPushButton("添加目录...")
        self.add_project_button.clicked.connect(self.add_project_directory)
        self.remove_project_button: QtWidgets.QPushButton = QtWidgets.QPushButton("移除选中")
        self.remove_project_button.setProperty("vnagDangerButton", True)
        self.remove_project_button.clicked.connect(self.remove_selected_project)
        proj_hbox.addWidget(self.add_project_button)
        proj_hbox.addWidget(self.remove_project_button)

        projects_card.add_row(
            "已登记项目目录",
            "新建会话时可在左侧栏快速切换目标项目，工具读写受该目录路径策略约束",
            proj_actions,
        )

        self.project_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        self.project_list.setMinimumHeight(96)
        self.project_list.setMaximumHeight(168)
        self.project_list.setTextElideMode(QtCore.Qt.TextElideMode.ElideMiddle)
        projects_card.add_widget(self.project_list, margins=(16, 10, 16, 14), with_divider=False)
        vbox.addWidget(projects_card)

        # 3. 窗口与快捷键卡片
        window_card = SettingsCard("窗口与快捷键")
        window_card.add_row(
            "窗口关闭行为",
            "系统托盘可用时点击关闭最小化至托盘；无托盘环境自动清理后台任务并退出；按 Ctrl+Q 可直接安全退出",
        )

        shortcut_grid_widget = QtWidgets.QWidget()
        shortcut_grid = QtWidgets.QGridLayout(shortcut_grid_widget)
        shortcut_grid.setContentsMargins(0, 0, 0, 0)
        shortcut_grid.setHorizontalSpacing(18)
        shortcut_grid.setVerticalSpacing(8)
        for row_idx, (keys, desc) in enumerate(_SHORTCUT_REFERENCE):
            desc_lbl = QtWidgets.QLabel(desc)
            desc_lbl.setObjectName("vnagSettingsRowDesc")
            key_badge = create_status_badge(keys, "muted")
            shortcut_grid.addWidget(desc_lbl, row_idx, 0)
            shortcut_grid.addWidget(key_badge, row_idx, 1, QtCore.Qt.AlignmentFlag.AlignRight)
        shortcut_grid.setColumnStretch(0, 1)
        window_card.add_widget(shortcut_grid_widget, margins=(16, 12, 16, 14))
        vbox.addWidget(window_card)

        # 4. 关于与版本卡片（收口旧「关于」分区，支持 select_section("about") 平滑滚入）
        self.about_card: SettingsCard = SettingsCard("关于")

        self.website_button: QtWidgets.QPushButton = QtWidgets.QPushButton("GitHub 官网")
        self.website_button.clicked.connect(
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl("https://www.github.com/vnpy/vnag"))
        )
        self.about_card.add_row(
            "VeighNa Agent",
            f"当前版本 {__version__} · 开源 AI Agent 框架与桌面客户端",
            self.website_button,
        )

        config_dir: Path = get_config_dir()
        open_dir_btn = QtWidgets.QPushButton("打开目录")
        open_dir_btn.clicked.connect(lambda: open_local_directory(get_config_dir()))
        dir_row = self.about_card.add_row("配置与数据目录", str(config_dir), open_dir_btn)
        if dir_row.desc_label is not None:
            dir_row.desc_label.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
            )
        vbox.addWidget(self.about_card)
        vbox.addStretch()

        self.scroll_area: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setWidget(content)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.scroll_area)

    def scroll_to_top(self) -> None:
        """将通用页滚动回顶部。"""
        self._scroll_about_timer.stop()
        bar = self.scroll_area.verticalScrollBar()
        if bar is not None:
            bar.setValue(bar.minimum())

    def scroll_to_about(self) -> None:
        """平滑滚动到底部「关于」卡片（使用归属自身的定时器，销毁时自动取消）。"""
        self._scroll_about_timer.start()

    def _do_scroll_to_about(self) -> None:
        self.scroll_area.ensureWidgetVisible(self.about_card, 0, 24)

    def _schedule_font_save(self, _value: int) -> None:
        """字号调节后经 300ms 防抖自动保存并即时重应用主题。"""
        self._font_save_timer.start()

    def load_values(self) -> None:
        """从持久化设置重新加载字体、缩放与项目列表（静默不触发自动保存）。"""
        self._font_save_timer.stop()
        self.font_family_line.blockSignals(True)
        self.font_size_spin.blockSignals(True)
        self.font_family_line.setText(load_font_family())
        self.font_size_spin.setValue(load_ui_font_px())
        self.font_family_line.blockSignals(False)
        self.font_size_spin.blockSignals(False)

        self.zoom_value_label.setText(f"{int(round(load_zoom_factor() * 100))}%")

        self.project_list.clear()
        for path in load_saved_projects():
            item = QtWidgets.QListWidgetItem(path)
            item.setToolTip(path)
            self.project_list.addItem(item)

    def save_font_settings(self, *, silent: bool = True) -> None:
        """保存界面字体家族与像素字号，并重新应用统一主题避免 pt 污染。"""
        self._font_save_timer.stop()
        family: str = self.font_family_line.text().strip() or load_font_family()
        size_px: int = self.font_size_spin.value()
        if family == load_font_family() and size_px == load_ui_font_px():
            return

        save_font_family(family)
        save_ui_font_px(size_px)

        app = QtWidgets.QApplication.instance()
        if isinstance(app, QtWidgets.QApplication):
            apply_theme(app, font_family=family, font_px=size_px)

        self.font_changed.emit()

        if not silent:
            QtWidgets.QMessageBox.information(
                self,
                "已保存",
                "界面字体设置已保存并立即生效。",
                QtWidgets.QMessageBox.StandardButton.Ok,
            )

    def reset_zoom(self) -> None:
        """将 WebEngine 历史视图缩放倍数复位为 100%。"""
        save_zoom_factor(1.0)
        self.zoom_value_label.setText("100%")
        self.zoom_reset.emit()

    def add_project_directory(self) -> None:
        """弹出目录选择框添加项目路径并即时持久化。"""
        chosen: str = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "添加项目工作区目录",
            str(get_working_dir()),
        )
        if not chosen:
            return
        normalized: str = str(Path(chosen).resolve())
        projects: list[str] = load_saved_projects()
        if normalized not in projects:
            projects.insert(0, normalized)
            save_saved_projects(projects)
            self.load_values()
            self.projects_changed.emit(projects)

    def remove_selected_project(self) -> None:
        """从已登记列表移除当前选中项目目录并即时持久化。"""
        item: QtWidgets.QListWidgetItem | None = self.project_list.currentItem()
        if item is None:
            return
        target: str = item.text()
        projects: list[str] = [p for p in load_saved_projects() if p != target]
        save_saved_projects(projects)
        self.load_values()
        self.projects_changed.emit(projects)
