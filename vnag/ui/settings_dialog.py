"""PySide6 统一左导航设置弹窗（4 分区导航）与向后兼容对话框外壳。"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Final

from .. import __version__
from ..agent import Profile
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..gateways import GATEWAY_CLASSES, get_gateway_class
from ..object import ModelInfo, ToolSchema
from ..profile import BUILTIN_PROFILE_NAMES, BUILTIN_PROFILES, LEGACY_PROFILES, agentic_profile, is_builtin_profile
from ..utility import WORKING_DIR, get_file_path
from ._tool_tree import group_mcp_tool_schemas, sort_local_tool_schemas
from .factory import (
    create_gateway_by_type,
    load_gateway_setting,
    save_gateway_setting,
)
from .qt import QtCore, QtGui, QtWidgets
from .setting import (
    MAX_UI_FONT_PX,
    MIN_UI_FONT_PX,
    SETTING_FILENAME,
    load_favorite_models,
    load_font_family,
    load_gateway_type,
    load_saved_projects,
    load_selected_profile,
    load_ui_font_px,
    load_zoom_factor,
    save_favorite_models,
    save_font_family,
    save_gateway_type,
    save_saved_projects,
    save_ui_font_px,
    save_zoom_factor,
)
from .settings_widgets import (
    ROLE_PROFILE_BUILTIN,
    ROLE_PROFILE_DEFAULT,
    ROLE_PROFILE_DESC,
    ROLE_PROFILE_MAX_ITER,
    ROLE_PROFILE_TOOL_COUNT,
    ROLE_PROFILE_USE_SKILLS,
    ProfileCardListWidget,
    SettingsCard,
    install_scroll_wheel_guard,
    make_page_header,
    make_status_badge,
)
from .style import COLOR_TEXT_SECONDARY, apply_theme, create_vector_icon
from .worker import ModelListWorker


SETTINGS_SECTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("general", "通用"),
    ("gateway", "AI 服务与模型"),
    ("profile", "智能体"),
    ("tools", "工具与技能"),
)

_SECTION_ICONS: Final[dict[str, str]] = {
    "general": "settings",
    "gateway": "models",
    "profile": "agent",
    "tools": "tools",
}

# 明确需要密码掩码的凭据字段集合（避免误伤 thinking_budget_tokens 等整数配置项）
_SENSITIVE_FIELD_KEYS: Final[frozenset[str]] = frozenset({
    "api_key",
    "secret_key",
    "aws_secret_access_key",
    "aws_session_token",
    "access_token",
    "auth_token",
})

# 允许 api_key 为空的厂商（本地服务或依赖 IAM/环境凭证）
_OPTIONAL_API_KEY_GATEWAYS: Final[frozenset[str]] = frozenset({"Ollama", "Bedrock"})

# 内置智能体预设卡片简介（不改动核心 Profile 模型字段）
_BUILTIN_PROFILE_DESCRIPTIONS: Final[dict[str, str]] = {
    "全能助手": "可读写工作区文件、执行本地命令、联网检索、使用技能和调用子代理。",
}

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


def _get_config_dir() -> Path:
    """动态解析当前生效的运行配置目录（`.vnag/`）。"""
    return get_file_path(SETTING_FILENAME).parent


def _open_local_directory(path: Path) -> None:
    """使用系统文件管理器打开指定本地目录。"""
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))


class ErrorDialog(QtWidgets.QDialog):
    """可滚动、可复制的错误信息对话框。"""

    def __init__(
        self,
        title: str,
        message: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """初始化错误信息展示与一键复制对话框。"""
        super().__init__(parent)

        self.message: str = message

        self.setWindowTitle("错误")
        self.setMinimumSize(720, 480)

        layout = QtWidgets.QVBoxLayout(self)

        label = QtWidgets.QLabel(title)
        layout.addWidget(label)

        text_edit = QtWidgets.QPlainTextEdit()
        text_edit.setPlainText(message)
        text_edit.setReadOnly(True)
        layout.addWidget(text_edit)

        button_layout = QtWidgets.QHBoxLayout()
        button_layout.addStretch()

        copy_button = QtWidgets.QPushButton("复制")
        copy_button.clicked.connect(self.copy_message)
        button_layout.addWidget(copy_button)

        close_button = QtWidgets.QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        button_layout.addWidget(close_button)

        layout.addLayout(button_layout)

    def copy_message(self) -> None:
        """复制错误信息到剪贴板。"""
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.message)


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

        vbox.addWidget(make_page_header("通用", "配置界面外观、工作区项目目录与版本信息"))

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
            key_badge = make_status_badge(keys, "muted")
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

        config_dir: Path = _get_config_dir()
        open_dir_btn = QtWidgets.QPushButton("打开目录")
        open_dir_btn.clicked.connect(lambda: _open_local_directory(_get_config_dir()))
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
            str(WORKING_DIR),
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


class GatewaySettingsPage(QtWidgets.QWidget):
    """AI 服务网关连接参数配置页（api_key 默认密文输入，支持次要网关热注册与主服务解耦）。"""

    saved: QtCore.Signal = QtCore.Signal()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        engine: AgentEngine | None = None,
        set_primary_on_save: bool = True,
        show_header: bool = True,
    ) -> None:
        """初始化 13 家厂商表单堆栈并加载当前默认网关。"""
        super().__init__(parent)

        self._engine: AgentEngine | None = engine
        self._set_primary_on_save: bool = set_primary_on_save
        self._show_header: bool = show_header

        self.setting_modified: bool = False
        self.hot_registered_gateway: str = ""
        self.hot_register_error: str = ""
        self.last_saved_gateway: str = ""
        self.saved_needs_restart: bool = False

        # 嵌套字典: {gateway_type: {key: QLineEdit | QComboBox}}
        self.setting_widgets: dict[str, dict[str, QtWidgets.QWidget]] = {}
        self.page_indices: dict[str, int] = {}
        self._corrupt_gateways: set[str] = set()
        self._missing_sdk_gateways: dict[str, str] = {}

        self._init_ui()
        self.init_gateway_pages()
        self.load_current_setting()

    def _init_ui(self) -> None:
        """构建网关类型选择栏、参数堆栈表单与保存按钮。"""
        self.type_label: QtWidgets.QLabel = QtWidgets.QLabel("AI 服务商")
        self.type_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.type_combo.setMinimumWidth(240)
        self.type_combo.addItems(sorted(GATEWAY_CLASSES.keys()))
        install_scroll_wheel_guard(self.type_combo)
        self.type_combo.currentTextChanged.connect(self.on_type_changed)

        self._type_row_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        type_hbox = QtWidgets.QHBoxLayout(self._type_row_widget)
        type_hbox.setContentsMargins(0, 0, 0, 0)
        type_hbox.addWidget(self.type_label)
        type_hbox.addWidget(self.type_combo)
        type_hbox.addStretch()

        self.setting_label: QtWidgets.QLabel = QtWidgets.QLabel("连接参数")
        self.setting_label.setObjectName("vnagSettingsGroupTitle")

        self.stack_widget: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()

        form_card = QtWidgets.QFrame()
        form_card.setObjectName("vnagSettingsCard")
        form_card_vbox = QtWidgets.QVBoxLayout(form_card)
        form_card_vbox.setContentsMargins(18, 16, 18, 16)
        form_card_vbox.setSpacing(12)
        form_card_vbox.addWidget(self._type_row_widget)
        form_card_vbox.addWidget(self.setting_label)
        form_card_vbox.addWidget(self.stack_widget, 1)

        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存配置")
        self.save_button.setProperty("vnagPrimaryButton", True)
        self.save_button.clicked.connect(self.save_setting)

        self.button_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        self.button_hbox.addStretch()
        self.button_hbox.addWidget(self.save_button)

        main_vbox = QtWidgets.QVBoxLayout(self)
        if self._show_header:
            main_vbox.setContentsMargins(24, 16, 24, 20)
            main_vbox.addWidget(make_page_header("AI 服务", "配置大模型服务商连接参数与凭据"))
        else:
            main_vbox.setContentsMargins(0, 0, 0, 0)
        main_vbox.setSpacing(14)
        main_vbox.addWidget(form_card, 1)
        main_vbox.addLayout(self.button_hbox)

    def _attach_password_toggle(self, line_edit: QtWidgets.QLineEdit) -> None:
        """为敏感密钥输入框启用默认 Password 模式并在右侧挂载明/密文切换动作。"""
        line_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        eye_icon = create_vector_icon("eye", color=COLOR_TEXT_SECONDARY, size=14)
        eye_off_icon = create_vector_icon("eye_off", color=COLOR_TEXT_SECONDARY, size=14)

        toggle_action: QtGui.QAction = line_edit.addAction(
            eye_icon,
            QtWidgets.QLineEdit.ActionPosition.TrailingPosition,
        )
        toggle_action.setToolTip("显示/隐藏密钥")

        def _toggle() -> None:
            if line_edit.echoMode() == QtWidgets.QLineEdit.EchoMode.Password:
                line_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Normal)
                toggle_action.setIcon(eye_off_icon)
            else:
                line_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
                toggle_action.setIcon(eye_icon)

        toggle_action.triggered.connect(_toggle)

    def init_gateway_pages(self) -> None:
        """预先创建所有已注册 Gateway 的连接参数表单页并记录损坏/缺依赖状态。"""
        for gateway_type in sorted(GATEWAY_CLASSES.keys()):
            page_widget = QtWidgets.QWidget()
            page_layout = QtWidgets.QFormLayout(page_widget)
            page_layout.setContentsMargins(0, 6, 0, 6)
            page_layout.setSpacing(10)

            try:
                gateway_cls = get_gateway_class(gateway_type)
            except ImportError as exc:
                self._missing_sdk_gateways[gateway_type] = str(exc)
                hint_label = QtWidgets.QLabel(str(exc))
                hint_label.setWordWrap(True)
                page_layout.addRow(hint_label)
                self.page_indices[gateway_type] = self.stack_widget.addWidget(page_widget)
                continue

            default_setting: dict[str, Any] = gateway_cls.default_setting
            saved_setting: dict[str, Any] = {}
            load_error: str = ""
            try:
                raw_saved: Any = load_gateway_setting(gateway_type)
                if isinstance(raw_saved, dict):
                    saved_setting = raw_saved
                else:
                    load_error = "配置文件顶层结构不是对象"
            except Exception as exc:
                load_error = type(exc).__name__

            if load_error:
                self._corrupt_gateways.add(gateway_type)
                err_label = QtWidgets.QLabel(
                    f"现有配置文件损坏或不可读（{load_error}），已回退默认值；重新保存将覆盖修复。"
                )
                err_label.setObjectName("vnagSettingsPageHint")
                err_label.setWordWrap(True)
                page_layout.addRow(err_label)

            widgets: dict[str, QtWidgets.QWidget] = {}
            for key, default_value in default_setting.items():
                label: str = self.get_field_label(key)

                if isinstance(default_value, list):
                    combo_box = QtWidgets.QComboBox()
                    combo_box.addItems(default_value)
                    install_scroll_wheel_guard(combo_box)
                    saved_value: str = str(saved_setting.get(key, ""))
                    if saved_value and saved_value in default_value:
                        combo_box.setCurrentText(saved_value)
                    page_layout.addRow(label, combo_box)
                    widgets[key] = combo_box
                else:
                    line_edit = QtWidgets.QLineEdit()
                    value: Any = saved_setting.get(key, default_value)
                    line_edit.setText(str(value) if value not in (None, "") else "")
                    if key.lower() in _SENSITIVE_FIELD_KEYS:
                        self._attach_password_toggle(line_edit)
                    page_layout.addRow(label, line_edit)
                    widgets[key] = line_edit

            self.setting_widgets[gateway_type] = widgets
            self.page_indices[gateway_type] = self.stack_widget.addWidget(page_widget)

    def load_current_setting(self) -> None:
        """加载当前选中的默认 Gateway 类型并切换至对应表单页。"""
        gateway_type: str = load_gateway_type()
        if gateway_type and gateway_type in GATEWAY_CLASSES:
            self.type_combo.setCurrentText(gateway_type)
        else:
            self.type_combo.setCurrentIndex(0)
        self.on_type_changed(self.type_combo.currentText())

    def select_gateway(self, gateway_type: str) -> None:
        """切换到指定厂商表单页。"""
        if gateway_type in GATEWAY_CLASSES:
            self.type_combo.setCurrentText(gateway_type)
            self.on_type_changed(gateway_type)

    def on_type_changed(self, gateway_type: str) -> None:
        """Gateway 类型变更时切换对应的参数表单页。"""
        if gateway_type in self.page_indices:
            self.stack_widget.setCurrentIndex(self.page_indices[gateway_type])

    def get_field_label(self, key: str) -> str:
        """将网关配置字段键名映射为界面中文标签。"""
        labels: dict[str, str] = {
            "base_url": "API 地址",
            "api_key": "API 密钥",
            "reasoning_effort": "推理强度",
            "thinking_mode": "思考模式",
            "thinking_effort": "思考强度",
            "thinking_budget_tokens": "思考预算",
            "enable_cache": "提示词缓存",
            "proxy": "代理地址",
            "region_name": "区域",
        }
        return labels.get(key, key)

    def save_setting(self, *, set_primary: bool | None = None) -> bool:  # noqa: C901
        """
        校验并持久化当前网关配置（保留原 JSON 未知字段）。

        - `set_primary` 为 None 时遵循构造期 `set_primary_on_save`；
          若当前尚未配置任何主服务文件，则自动设为主服务。
        - 运行中引擎未注册该厂商时尝试即时热注册；已注册厂商标记需重启生效。
        """
        gateway_type: str = self.type_combo.currentText()
        widgets: dict[str, QtWidgets.QWidget] | None = self.setting_widgets.get(gateway_type)
        if not widgets:
            return False

        setting: dict[str, Any] = {}
        for key, widget in widgets.items():
            if isinstance(widget, QtWidgets.QComboBox):
                setting[key] = widget.currentText()
            elif isinstance(widget, QtWidgets.QLineEdit):
                setting[key] = widget.text().strip()

        gateway_cls = get_gateway_class(gateway_type)
        if gateway_cls:
            for key, default_value in gateway_cls.default_setting.items():
                val: str = str(setting.get(key, ""))
                if (
                    key == "api_key"
                    and gateway_type not in _OPTIONAL_API_KEY_GATEWAYS
                    and not val
                ):
                    QtWidgets.QMessageBox.warning(self, "配置错误", "API 密钥不能为空")
                    return False
                if key == "base_url" and gateway_type == "OpenAI" and not val:
                    QtWidgets.QMessageBox.warning(self, "配置错误", "OpenAI 的 API 地址不能为空")
                    return False
                if key == "host" and gateway_type == "Ollama" and not val:
                    QtWidgets.QMessageBox.warning(self, "配置错误", "Ollama 服务地址不能为空")
                    return False
                if key.endswith("_tokens") or (
                    isinstance(default_value, int) and not isinstance(default_value, bool)
                ):
                    if not val:
                        setting[key] = str(default_value) if default_value else "0"
                    else:
                        try:
                            parsed_int: int = int(val)
                        except ValueError:
                            QtWidgets.QMessageBox.warning(
                                self,
                                "配置错误",
                                f"「{self.get_field_label(key)}」必须为非负整数",
                            )
                            return False
                        if parsed_int < 0:
                            QtWidgets.QMessageBox.warning(
                                self,
                                "配置错误",
                                f"「{self.get_field_label(key)}」必须为非负整数",
                            )
                            return False

        # 合并保留原配置文件中的未知手工字段（文件损坏时干净覆盖）
        merged_setting: dict[str, Any] = dict(setting)
        try:
            existing_raw: Any = load_gateway_setting(gateway_type)
            if isinstance(existing_raw, dict):
                merged_setting = {**existing_raw, **setting}
        except Exception:
            pass

        save_gateway_setting(gateway_type, merged_setting)
        self._corrupt_gateways.discard(gateway_type)

        # 按需更新主服务：独立 GatewayDialog 默认切换；统一设置页仅在尚无已配置主服务时自动兜底
        should_set_primary: bool = (
            self._set_primary_on_save if set_primary is None else set_primary
        )
        if not should_set_primary:
            current_primary: str = load_gateway_type()
            primary_cfg_file: Path = get_file_path(f"connect_{current_primary.lower()}.json")
            if not current_primary or not primary_cfg_file.exists():
                should_set_primary = True
        if should_set_primary:
            save_gateway_type(gateway_type)

        self.last_saved_gateway = gateway_type
        self.hot_registered_gateway = ""
        self.hot_register_error = ""
        self.saved_needs_restart = False

        if self._engine is not None:
            if gateway_type not in self._engine.list_gateways():
                try:
                    gw = create_gateway_by_type(gateway_type, merged_setting, require_init=True)
                    self._engine.add_gateway(gateway_type, gw)
                    self.hot_registered_gateway = gateway_type
                    self.hot_register_error = ""
                except Exception as exc:
                    self.hot_registered_gateway = ""
                    self.hot_register_error = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
            else:
                self.saved_needs_restart = True

        self.setting_modified = True
        self.saved.emit()
        return True

    def was_modified(self) -> bool:
        """返回本页是否已保存配置修改。"""
        return self.setting_modified


_MODEL_FETCH_POOL: QtCore.QThreadPool | None = None


def _get_model_fetch_pool() -> QtCore.QThreadPool:
    """惰性获取供模型异步查询共享的有界后台线程池，独立于单个设置弹窗生命周期。"""
    global _MODEL_FETCH_POOL
    if _MODEL_FETCH_POOL is None:
        pool = QtCore.QThreadPool()
        pool.setMaxThreadCount(2)
        _MODEL_FETCH_POOL = pool
    return _MODEL_FETCH_POOL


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
        self._model_pool: QtCore.QThreadPool = _get_model_fetch_pool()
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

        top_bar = QtWidgets.QHBoxLayout()
        top_bar.addWidget(QtWidgets.QLabel("AI 服务"))
        top_bar.addWidget(self.gateway_combo)
        top_bar.addSpacing(8)
        top_bar.addWidget(self.filter_line, 1)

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
            vbox.addWidget(make_page_header("常用模型", "从已连接的 AI 服务挑选并排序常用模型"))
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

    def request_models_async(self) -> None:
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
        worker = ModelListWorker(self._engine.list_models, gateway_name, gen)
        self._active_worker = worker
        worker.signals.loaded.connect(self._on_models_loaded)
        self._model_pool.start(worker)

    def _on_models_loaded(
        self,
        generation: int,
        _gateway_name: str,
        models: object,
        error_text: str,
    ) -> None:
        """在主线程消费最新代次的异步模型结果；忽略过期或已关闭页面的回调。"""
        if self._closed or generation != self._load_generation:
            return
        self._active_worker = None
        model_list: list[ModelInfo] = list(models) if isinstance(models, list) else []
        self._render_models_tree(model_list, error_text=error_text)

    def populate_models(self, _gateway_name: str = "") -> None:
        """同步按当前选中网关填充全量模型分类树并应用过滤关键字（兼容独立调用）。"""
        self._models_loaded = True
        self._load_generation += 1
        if self._active_worker is not None:
            self._active_worker.cancel()
            self._active_worker = None

        gateway_name: str | None = self.gateway_combo.currentText() or None
        try:
            models: list[ModelInfo] = list(self._engine.list_models(gateway_name))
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


class AiSettingsPage(QtWidgets.QWidget):
    """AI 服务与模型合一页：内部提供「服务总览 / 服务编辑 / 常用模型」三子视图。"""

    primary_gateway_changed: QtCore.Signal = QtCore.Signal(str)

    def __init__(
        self,
        engine: AgentEngine,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """初始化合一页，内嵌复用 GatewaySettingsPage 与 ModelSettingsPage。"""
        super().__init__(parent)
        self._engine: AgentEngine = engine
        self._initial_primary_gateway: str = load_gateway_type()
        self._restart_required_gateways: set[str] = set()
        self._init_ui()
        self.refresh_overview()

    def _init_ui(self) -> None:
        """构建顶部标题、分段切换条与三子视图堆栈。"""
        header_row = QtWidgets.QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(12)
        header_row.addWidget(
            make_page_header("AI 服务与模型", "管理各厂商连接参数与对话中可直接切换的常用模型"),
            1,
        )

        # 顶部分段切换器：服务配置 | 常用模型
        seg_bar = QtWidgets.QFrame()
        seg_bar.setObjectName("vnagSegmentedBar")
        seg_hbox = QtWidgets.QHBoxLayout(seg_bar)
        seg_hbox.setContentsMargins(3, 3, 3, 3)
        seg_hbox.setSpacing(2)

        self.services_tab_button: QtWidgets.QPushButton = QtWidgets.QPushButton("服务配置")
        self.services_tab_button.setProperty("vnagSegment", True)
        self.services_tab_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.services_tab_button.clicked.connect(self.show_overview)

        self.models_tab_button: QtWidgets.QPushButton = QtWidgets.QPushButton("常用模型")
        self.models_tab_button.setProperty("vnagSegment", True)
        self.models_tab_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.models_tab_button.clicked.connect(self.show_models)

        seg_hbox.addWidget(self.services_tab_button)
        seg_hbox.addWidget(self.models_tab_button)
        header_row.addWidget(seg_bar, 0, QtCore.Qt.AlignmentFlag.AlignTop)

        # 内嵌复用现有页面（保证全部既有测试属性、校验与惰性模型契约不变）
        self.gateway_page: GatewaySettingsPage = GatewaySettingsPage(
            self,
            engine=self._engine,
            set_primary_on_save=False,
            show_header=False,
        )
        self.gateway_page.saved.connect(self._on_gateway_page_saved)

        self.model_page: ModelSettingsPage = ModelSettingsPage(
            self._engine,
            self,
            defer_load=True,
            show_header=False,
        )
        self.model_page.saved.connect(self.refresh_overview)

        # 子视图 0：服务总览（已配置服务卡片 + 虚线添加按钮 + 常用模型摘要卡）
        self._overview_content: QtWidgets.QWidget = QtWidgets.QWidget()
        self._overview_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self._overview_content)
        self._overview_vbox.setContentsMargins(0, 4, 4, 16)
        self._overview_vbox.setSpacing(12)

        self._cards_container: QtWidgets.QWidget = QtWidgets.QWidget()
        self._cards_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self._cards_container)
        self._cards_vbox.setContentsMargins(0, 0, 0, 0)
        self._cards_vbox.setSpacing(10)

        self.add_service_button: QtWidgets.QPushButton = QtWidgets.QPushButton("+ 添加 AI 服务")
        self.add_service_button.setObjectName("vnagDashedAddButton")
        self.add_service_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.add_service_button.clicked.connect(self._show_add_service_menu)

        self._model_summary_card: SettingsCard = SettingsCard("常用模型")
        manage_models_btn = QtWidgets.QPushButton("管理常用模型 ›")
        manage_models_btn.clicked.connect(self.show_models)
        self._model_summary_row = self._model_summary_card.add_row(
            "已收藏常用模型",
            "尚未收藏常用模型，点击右侧从已连接服务挑选",
            manage_models_btn,
        )

        self._overview_vbox.addWidget(self._cards_container)
        self._overview_vbox.addWidget(self.add_service_button)
        self._overview_vbox.addSpacing(4)
        self._overview_vbox.addWidget(self._model_summary_card)
        self._overview_vbox.addStretch()

        self._overview_scroll: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
        self._overview_scroll.setWidgetResizable(True)
        self._overview_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._overview_scroll.setWidget(self._overview_content)

        # 子视图 1：服务编辑（← 返回服务列表 + GatewaySettingsPage）
        self._edit_view: QtWidgets.QWidget = QtWidgets.QWidget()
        edit_vbox = QtWidgets.QVBoxLayout(self._edit_view)
        edit_vbox.setContentsMargins(0, 0, 0, 0)
        edit_vbox.setSpacing(10)

        edit_bar = QtWidgets.QHBoxLayout()
        edit_bar.setContentsMargins(0, 0, 0, 0)
        edit_bar.setSpacing(8)
        self.back_to_overview_button: QtWidgets.QPushButton = QtWidgets.QPushButton("← 返回服务列表")
        self.back_to_overview_button.setObjectName("vnagSettingsBackButton")
        self.back_to_overview_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.back_to_overview_button.clicked.connect(self.show_overview)

        self._edit_title_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self._edit_title_label.setObjectName("vnagSettingsSectionTitle")
        edit_bar.addWidget(self.back_to_overview_button)
        edit_bar.addSpacing(4)
        edit_bar.addWidget(self._edit_title_label)
        edit_bar.addStretch()

        edit_vbox.addLayout(edit_bar)
        edit_vbox.addWidget(self.gateway_page, 1)

        # 子视图堆栈
        self.sub_stack: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()
        self.sub_stack.addWidget(self._overview_scroll)  # 0: 服务总览
        self.sub_stack.addWidget(self._edit_view)  # 1: 服务编辑
        self.sub_stack.addWidget(self.model_page)  # 2: 常用模型

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(24, 6, 24, 20)
        root.setSpacing(16)
        root.addLayout(header_row)
        root.addWidget(self.sub_stack, 1)

        self._set_segment_active("services")

    def _set_segment_active(self, which: str) -> None:
        is_models: bool = which == "models"
        for btn, active in (
            (self.services_tab_button, not is_models),
            (self.models_tab_button, is_models),
        ):
            btn.setProperty("active", active)
            style = btn.style()
            if style is not None:
                style.unpolish(btn)
                style.polish(btn)

    def _list_configured_gateways(self) -> list[str]:
        """返回已配置、已注册或当前主服务的网关名称列表（主服务置顶）。"""
        primary_gw: str = load_gateway_type()
        registered: set[str] = set(self._engine.list_gateways())
        configured: list[str] = []
        for gw_type in sorted(GATEWAY_CLASSES.keys()):
            cfg_file: Path = get_file_path(f"connect_{gw_type.lower()}.json")
            if gw_type == primary_gw or gw_type in registered or cfg_file.exists():
                configured.append(gw_type)
        if primary_gw in configured:
            configured.remove(primary_gw)
            configured.insert(0, primary_gw)
        return configured

    def _describe_gateway_summary(self, gw_type: str, registered: set[str]) -> str:
        """生成不含敏感凭据的紧凑服务连接摘要文案。"""
        if gw_type in self.gateway_page._missing_sdk_gateways:
            return "未安装该服务商所需可选依赖包，点击编辑查看安装指引"
        if gw_type in self.gateway_page._corrupt_gateways:
            return "配置文件损坏或格式异常，请点击编辑重新保存修复"

        cfg_file: Path = get_file_path(f"connect_{gw_type.lower()}.json")
        if not cfg_file.exists():
            if gw_type in registered:
                return "当前运行期已注册（尚无独立连接配置文件）"
            return "尚未配置连接参数，点击编辑填写密钥或服务地址"

        try:
            raw: Any = load_gateway_setting(gw_type)
            if isinstance(raw, dict):
                endpoint: str = str(raw.get("base_url") or raw.get("host") or raw.get("region_name") or "").strip()
                has_key: bool = bool(str(raw.get("api_key") or "").strip())
                if endpoint:
                    return f"连接地址：{endpoint}"
                if has_key:
                    return "API 密钥已配置"
                if gw_type in _OPTIONAL_API_KEY_GATEWAYS:
                    return "使用本地服务或默认环境凭证"
                return "尚未填写 API 密钥"
        except Exception:
            return "配置文件读取异常，请点击编辑检查"
        return "已配置"

    def _clear_cards(self) -> None:
        while self._cards_vbox.count():
            item = self._cards_vbox.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()

    def _resolve_gateway_status_badge(
        self,
        gw_type: str,
        *,
        primary_gw: str,
        registered: set[str],
    ) -> tuple[str, str] | None:
        """按优先级解析单家服务商在总览卡片上的状态徽标 `(文案, 样式变体)`。"""
        if gw_type in self.gateway_page._missing_sdk_gateways:
            return "缺少依赖", "warn"
        if gw_type in self.gateway_page._corrupt_gateways:
            return "配置损坏", "danger"
        if gw_type in self._restart_required_gateways or (
            gw_type == primary_gw and primary_gw != self._initial_primary_gateway
        ):
            return "重启后生效", "warn"
        if gw_type in registered:
            return "已就绪", "success"
        return None

    def refresh_overview(self) -> None:
        """重建已配置服务商摘要卡片、添加按钮状态与常用模型计数。"""
        self._clear_cards()

        primary_gw: str = load_gateway_type()
        registered: set[str] = set(self._engine.list_gateways())
        configured: list[str] = self._list_configured_gateways()

        for gw_type in configured:
            card = QtWidgets.QFrame()
            card.setObjectName("vnagProviderCard")

            card_hbox = QtWidgets.QHBoxLayout(card)
            card_hbox.setContentsMargins(16, 12, 14, 12)
            card_hbox.setSpacing(12)

            info_vbox = QtWidgets.QVBoxLayout()
            info_vbox.setContentsMargins(0, 0, 0, 0)
            info_vbox.setSpacing(4)

            title_row = QtWidgets.QHBoxLayout()
            title_row.setContentsMargins(0, 0, 0, 0)
            title_row.setSpacing(6)

            name_lbl = QtWidgets.QLabel(gw_type)
            name_lbl.setObjectName("vnagSettingsSectionTitle")
            title_row.addWidget(name_lbl)

            if gw_type == primary_gw:
                title_row.addWidget(make_status_badge("主服务", "primary"))

            status_badge = self._resolve_gateway_status_badge(
                gw_type,
                primary_gw=primary_gw,
                registered=registered,
            )
            if status_badge is not None:
                title_row.addWidget(make_status_badge(*status_badge))
            title_row.addStretch()

            summary_lbl = QtWidgets.QLabel(self._describe_gateway_summary(gw_type, registered))
            summary_lbl.setObjectName("vnagSettingsRowDesc")
            summary_lbl.setWordWrap(True)

            info_vbox.addLayout(title_row)
            info_vbox.addWidget(summary_lbl)
            card_hbox.addLayout(info_vbox, 1)

            if (
                gw_type != primary_gw
                and gw_type not in self.gateway_page._missing_sdk_gateways
                and gw_type not in self.gateway_page._corrupt_gateways
            ):
                set_primary_btn = QtWidgets.QPushButton("设为主服务")
                set_primary_btn.setProperty("vnagGhostButton", True)
                set_primary_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                set_primary_btn.clicked.connect(
                    lambda _checked=False, g=gw_type: self.set_primary_gateway(g)
                )
                card_hbox.addWidget(set_primary_btn)

            edit_btn = QtWidgets.QPushButton("编辑")
            edit_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            edit_btn.clicked.connect(
                lambda _checked=False, g=gw_type: self.open_gateway_editor(g)
            )
            card_hbox.addWidget(edit_btn)

            self._cards_vbox.addWidget(card)

        unconfigured: list[str] = [
            g for g in sorted(GATEWAY_CLASSES.keys()) if g not in configured
        ]
        if unconfigured:
            self.add_service_button.setEnabled(True)
            self.add_service_button.setText(f"+ 添加 AI 服务（其余 {len(unconfigured)} 家）")
        else:
            self.add_service_button.setEnabled(False)
            self.add_service_button.setText("已添加全部内置 AI 服务商")

        favs: list[str] = load_favorite_models()
        if self._model_summary_row.desc_label is not None:
            if favs:
                preview: str = "、".join(favs[:4])
                suffix: str = f" 等共 {len(favs)} 个" if len(favs) > 4 else f"（共 {len(favs)} 个）"
                self._model_summary_row.desc_label.setText(f"当前收藏：{preview}{suffix}")
            else:
                self._model_summary_row.desc_label.setText("尚未收藏常用模型，点击右侧从已连接服务挑选")

        self._overview_content.updateGeometry()

    def _show_add_service_menu(self) -> None:
        """弹出尚未配置的 AI 服务商选择菜单，选中后进入编辑子视图。"""
        configured: set[str] = set(self._list_configured_gateways())
        unconfigured: list[str] = [
            g for g in sorted(GATEWAY_CLASSES.keys()) if g not in configured
        ]
        if not unconfigured:
            return

        menu = QtWidgets.QMenu(self)
        for gw_type in unconfigured:
            act = menu.addAction(gw_type)
            act.triggered.connect(
                lambda _checked=False, g=gw_type: self.open_gateway_editor(g)
            )
        try:
            menu.exec(self.add_service_button.mapToGlobal(QtCore.QPoint(0, self.add_service_button.height() + 4)))
        finally:
            menu.deleteLater()

    def set_primary_gateway(self, gateway_type: str) -> None:
        """显式将指定服务商设为下次启动的默认主服务（拦截缺依赖或配置损坏的网关，不篡改连接参数）。"""
        if (
            gateway_type in self.gateway_page._missing_sdk_gateways
            or gateway_type in self.gateway_page._corrupt_gateways
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "无法设为主服务",
                f"AI 服务 [{gateway_type}] 缺少依赖或配置文件已损坏，请先修复后再设为主服务。",
            )
            return
        save_gateway_type(gateway_type)
        self.refresh_overview()
        self.primary_gateway_changed.emit(gateway_type)

    def show_overview(self) -> None:
        """切换到 AI 服务总览子视图。"""
        self._set_segment_active("services")
        self.refresh_overview()
        self.sub_stack.setCurrentWidget(self._overview_scroll)

    def open_gateway_editor(self, gateway_type: str) -> None:
        """切换到指定厂商的连接参数编辑子视图。"""
        self._set_segment_active("services")
        self.gateway_page.select_gateway(gateway_type)
        self._edit_title_label.setText(f"配置 {gateway_type}")
        self.sub_stack.setCurrentWidget(self._edit_view)

    def show_models(self) -> None:
        """切换到常用模型子视图并按需惰性拉取模型列表。"""
        self._set_segment_active("models")
        self.sub_stack.setCurrentWidget(self.model_page)
        self.model_page.ensure_models_loaded()

    def _on_gateway_page_saved(self) -> None:
        """网关参数保存成功后记录重启标记、刷新总览卡片并同步返回总览。"""
        if self.gateway_page.saved_needs_restart and self.gateway_page.last_saved_gateway:
            self._restart_required_gateways.add(self.gateway_page.last_saved_gateway)
        self.refresh_overview()
        if self.sub_stack.currentWidget() is self._edit_view:
            self.sub_stack.setCurrentWidget(self._overview_scroll)


class ProfileSettingsPage(QtWidgets.QWidget):
    """智能体配置管理页：双列卡片总览 + 点击进入全宽编辑子视图（保留全部旧属性契约）。"""

    profiles_changed: QtCore.Signal = QtCore.Signal()

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化智能体双列卡片总览、全宽编辑表单与本地/MCP 工具勾选树。"""
        super().__init__(parent)
        self.engine: AgentEngine = engine
        self.profiles: dict[str, Profile] = {}
        self._creating_new: bool = False
        self._viewing_builtin: bool = False
        self._template_profile: Profile | None = None
        self._clean_snapshot: tuple[Any, ...] | None = None

        self._init_ui()
        self.load_profiles()

    def _init_ui(self) -> None:
        """构建「双列卡片总览 / 全宽编辑子视图」两层堆栈。"""
        # --- 子视图 0：双列卡片总览 ---
        self._overview_view: QtWidgets.QWidget = QtWidgets.QWidget()
        overview_vbox = QtWidgets.QVBoxLayout(self._overview_view)
        overview_vbox.setContentsMargins(0, 0, 0, 0)
        overview_vbox.setSpacing(14)

        overview_vbox.addWidget(
            make_page_header(
                "智能体",
                "点击卡片查看或编辑提示词与工具权限；内置预设支持一键复制为自定义智能体",
            )
        )

        self.profile_list: ProfileCardListWidget = ProfileCardListWidget()
        self.profile_list.currentItemChanged.connect(self._on_current_profile_changed)
        self.profile_list.itemClicked.connect(self._on_card_activated)
        self.profile_list.itemActivated.connect(self._on_card_activated)

        self.add_button: QtWidgets.QPushButton = QtWidgets.QPushButton("+ 新建自定义智能体")
        self.add_button.setObjectName("vnagDashedAddButton")
        self.add_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.add_button.clicked.connect(self._on_add_button_clicked)

        overview_vbox.addWidget(self.profile_list, 1)
        overview_vbox.addWidget(self.add_button)

        # --- 子视图 1：全宽编辑视图 ---
        self._editor_view: QtWidgets.QWidget = QtWidgets.QWidget()
        editor_vbox = QtWidgets.QVBoxLayout(self._editor_view)
        editor_vbox.setContentsMargins(0, 0, 0, 0)
        editor_vbox.setSpacing(12)

        # 顶部返回条 + 编辑标题 + 状态徽标 + 复制为自定义按钮
        editor_bar = QtWidgets.QHBoxLayout()
        editor_bar.setContentsMargins(0, 0, 0, 0)
        editor_bar.setSpacing(8)

        self.back_button: QtWidgets.QPushButton = QtWidgets.QPushButton("← 返回智能体列表")
        self.back_button.setObjectName("vnagSettingsBackButton")
        self.back_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.back_button.clicked.connect(self.return_to_overview)

        self._editor_title_label: QtWidgets.QLabel = QtWidgets.QLabel("新建智能体")
        self._editor_title_label.setObjectName("vnagSettingsSectionTitle")

        self._editor_badge_label: QtWidgets.QLabel = make_status_badge("自定义", "success")

        self.duplicate_button: QtWidgets.QPushButton = QtWidgets.QPushButton("复制为自定义")
        self.duplicate_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.duplicate_button.clicked.connect(self.duplicate_current_profile)

        editor_bar.addWidget(self.back_button)
        editor_bar.addSpacing(4)
        editor_bar.addWidget(self._editor_title_label)
        editor_bar.addWidget(self._editor_badge_label)
        editor_bar.addStretch()
        editor_bar.addWidget(self.duplicate_button)

        # 内置只读提示横幅
        self._builtin_banner: QtWidgets.QFrame = QtWidgets.QFrame()
        self._builtin_banner.setObjectName("vnagBuiltinBanner")
        banner_hbox = QtWidgets.QHBoxLayout(self._builtin_banner)
        banner_hbox.setContentsMargins(14, 10, 14, 10)
        banner_hbox.setSpacing(10)
        banner_lbl = QtWidgets.QLabel(
            "内置智能体为只读预设模板，不可直接修改或删除；点击右上角「复制为自定义」可创建可编辑副本。"
        )
        banner_lbl.setObjectName("vnagSettingsRowDesc")
        banner_lbl.setWordWrap(True)
        banner_hbox.addWidget(banner_lbl, 1)
        self._builtin_banner.setVisible(False)

        # 表单控件（完整保留旧属性名与校验器）
        self.name_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        self.name_line.setPlaceholderText("为此配置起个名字，例如：代码助手、翻译助理")

        self.prompt_text: QtWidgets.QTextEdit = QtWidgets.QTextEdit()
        self.prompt_text.setMinimumHeight(156)
        self.prompt_text.setPlaceholderText("定义智能体的角色、目标与行为规范（System Prompt）")

        c_locale: QtCore.QLocale = QtCore.QLocale.c()

        self.temperature_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        temperature_validator = QtGui.QDoubleValidator(0.0, 2.0, 1)
        temperature_validator.setLocale(c_locale)
        temperature_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.temperature_line.setValidator(temperature_validator)
        self.temperature_line.setPlaceholderText("0.0 ~ 2.0，留空默认")

        self.tokens_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        tokens_validator = QtGui.QIntValidator(1, 10_000_000)
        tokens_validator.setLocale(c_locale)
        self.tokens_line.setValidator(tokens_validator)
        self.tokens_line.setPlaceholderText("留空不限制")

        self.iterations_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.iterations_spin.setRange(1, 1000)
        self.iterations_spin.setSingleStep(1)
        self.iterations_spin.setValue(200)
        self.iterations_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.iterations_spin.setToolTip("智能体连续调用工具的最大轮数，建议保持默认值")
        install_scroll_wheel_guard(self.iterations_spin)

        self.compaction_threshold_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        compaction_validator = QtGui.QIntValidator(0, 10_000_000)
        compaction_validator.setLocale(c_locale)
        self.compaction_threshold_line.setValidator(compaction_validator)
        self.compaction_threshold_line.setPlaceholderText("0 表示不设固定阈值")

        self.compaction_turns_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.compaction_turns_spin.setRange(1, 50)
        self.compaction_turns_spin.setSingleStep(1)
        self.compaction_turns_spin.setValue(3)
        self.compaction_turns_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.compaction_turns_spin.setToolTip("压缩后保留最近多少轮完整对话")
        install_scroll_wheel_guard(self.compaction_turns_spin)

        self.skills_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("允许调用")
        self.skills_check.setToolTip("启用后，智能体可调用 skills/ 目录下的技能")

        self.tool_tree: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tool_tree.setHeaderHidden(True)
        self.tool_tree.setMinimumHeight(230)
        self.populate_tree()

        # 用 3 张分组卡片组织全宽编辑区
        form_container = QtWidgets.QWidget()
        form_vbox = QtWidgets.QVBoxLayout(form_container)
        form_vbox.setContentsMargins(0, 2, 6, 12)
        form_vbox.setSpacing(16)

        # 卡片 1：基础信息
        basic_card = SettingsCard("基础信息")
        basic_widget = QtWidgets.QWidget()
        basic_layout = QtWidgets.QVBoxLayout(basic_widget)
        basic_layout.setContentsMargins(0, 0, 0, 0)
        basic_layout.setSpacing(8)
        name_lbl = QtWidgets.QLabel("名称")
        name_lbl.setObjectName("vnagSettingsRowTitle")
        prompt_lbl = QtWidgets.QLabel("系统提示词（System Prompt）")
        prompt_lbl.setObjectName("vnagSettingsRowTitle")
        basic_layout.addWidget(name_lbl)
        basic_layout.addWidget(self.name_line)
        basic_layout.addSpacing(4)
        basic_layout.addWidget(prompt_lbl)
        basic_layout.addWidget(self.prompt_text)
        basic_card.add_widget(basic_widget, margins=(16, 14, 16, 14), with_divider=False)
        form_vbox.addWidget(basic_card)

        # 卡片 2：模型与上下文参数（紧凑两列网格）
        params_card = SettingsCard("模型与上下文参数")
        params_widget = QtWidgets.QWidget()
        params_grid = QtWidgets.QGridLayout(params_widget)
        params_grid.setContentsMargins(0, 0, 0, 0)
        params_grid.setHorizontalSpacing(18)
        params_grid.setVerticalSpacing(10)

        def _add_grid_field(row: int, col: int, label_text: str, field: QtWidgets.QWidget) -> None:
            lbl = QtWidgets.QLabel(label_text)
            lbl.setObjectName("vnagSettingsRowDesc")
            cell = QtWidgets.QVBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(4)
            cell.addWidget(lbl)
            cell.addWidget(field)
            params_grid.addLayout(cell, row, col)

        _add_grid_field(0, 0, "温度（Temperature）", self.temperature_line)
        _add_grid_field(0, 1, "单次最大 Token", self.tokens_line)
        _add_grid_field(1, 0, "最大工具迭代轮数", self.iterations_spin)
        _add_grid_field(1, 1, "自动压缩触发阈值（Token）", self.compaction_threshold_line)
        _add_grid_field(2, 0, "压缩后保留轮数", self.compaction_turns_spin)
        params_grid.setColumnStretch(0, 1)
        params_grid.setColumnStretch(1, 1)
        params_card.add_widget(params_widget, margins=(16, 14, 16, 14), with_divider=False)
        form_vbox.addWidget(params_card)

        # 卡片 3：技能与工具权限
        cap_card = SettingsCard("能力与工具权限")
        cap_card.add_row(
            "技能调用",
            "启用后智能体可自动发现并加载 skills/ 目录中的专业技能",
            self.skills_check,
        )
        tools_holder = QtWidgets.QWidget()
        tools_vbox = QtWidgets.QVBoxLayout(tools_holder)
        tools_vbox.setContentsMargins(0, 0, 0, 0)
        tools_vbox.setSpacing(8)
        tools_lbl = QtWidgets.QLabel("已授权工具（离线 MCP 工具权限在保存时自动保留）")
        tools_lbl.setObjectName("vnagSettingsRowDesc")
        tools_vbox.addWidget(tools_lbl)
        tools_vbox.addWidget(self.tool_tree)
        cap_card.add_widget(tools_holder, margins=(16, 12, 16, 14))
        form_vbox.addWidget(cap_card)
        form_vbox.addStretch()

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_area.setWidget(form_container)

        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存")
        self.save_button.setProperty("vnagPrimaryButton", True)
        self.save_button.clicked.connect(self.save_profile)

        self.delete_button: QtWidgets.QPushButton = QtWidgets.QPushButton("删除")
        self.delete_button.setProperty("vnagDangerButton", True)
        self.delete_button.clicked.connect(self.delete_profile)

        buttons_hbox = QtWidgets.QHBoxLayout()
        buttons_hbox.addWidget(self.delete_button)
        buttons_hbox.addStretch()
        buttons_hbox.addWidget(self.save_button)

        editor_vbox.addLayout(editor_bar)
        editor_vbox.addWidget(self._builtin_banner)
        editor_vbox.addWidget(scroll_area, 1)
        editor_vbox.addLayout(buttons_hbox)

        # 顶层子视图堆栈
        self.sub_stack: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()
        self.sub_stack.addWidget(self._overview_view)  # 0: 双列卡片总览
        self.sub_stack.addWidget(self._editor_view)  # 1: 全宽编辑视图

        main_vbox = QtWidgets.QVBoxLayout(self)
        main_vbox.setContentsMargins(24, 6, 24, 20)
        main_vbox.setSpacing(0)
        main_vbox.addWidget(self.sub_stack, 1)

    @staticmethod
    def _profile_summary_text(profile: Profile) -> str:
        """提取智能体卡片两行简介：内置预设取精选中文说明，自定义取提示词首个非空行。"""
        if profile.name in _BUILTIN_PROFILE_DESCRIPTIONS and is_builtin_profile(profile):
            return _BUILTIN_PROFILE_DESCRIPTIONS[profile.name]
        for line in profile.prompt.splitlines():
            cleaned: str = line.strip().lstrip("#>-* ").strip()
            if cleaned:
                return cleaned[:96]
        return "自定义智能体配置"

    def _capture_form_snapshot(self) -> tuple[Any, ...]:
        """捕获当前编辑表单状态快照，用于判断是否存在未保存修改。"""
        checked_tools: list[str] = []
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            item = iterator.value()
            tool_name = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole) or "")
            if tool_name and item.checkState(0) == QtCore.Qt.CheckState.Checked:
                checked_tools.append(tool_name)
            iterator += 1
        return (
            self.name_line.text(),
            self.prompt_text.toPlainText(),
            self.temperature_line.text(),
            self.tokens_line.text(),
            self.iterations_spin.value(),
            self.compaction_threshold_line.text(),
            self.compaction_turns_spin.value(),
            self.skills_check.isChecked(),
            tuple(sorted(checked_tools)),
        )

    def has_unsaved_changes(self) -> bool:
        """返回当前是否处于可编辑子视图且表单内容相对上次加载/保存有变动。"""
        if (
            self.sub_stack.currentWidget() is not self._editor_view
            or self._viewing_builtin
            or self._clean_snapshot is None
        ):
            return False
        return self._capture_form_snapshot() != self._clean_snapshot

    def confirm_leave_editor(self) -> bool:
        """若有未保存的编辑内容，弹窗询问保存/放弃/取消；返回是否允许离开。"""
        if not self.has_unsaved_changes():
            return True

        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("未保存的修改")
        box.setText("当前智能体配置有尚未保存的修改，是否先保存？")
        save_btn = box.addButton("保存", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton("放弃修改", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("取消", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked is save_btn:
            return self.save_profile()
        if clicked is discard_btn:
            self._clean_snapshot = self._capture_form_snapshot()
            return True
        return False

    def show_overview(self) -> None:
        """直接切换到智能体双列卡片总览视图。"""
        self.sub_stack.setCurrentWidget(self._overview_view)
        self.profile_list.sync_grid_geometry()

    def return_to_overview(self) -> None:
        """校验未保存修改后返回智能体卡片总览。"""
        if not self.confirm_leave_editor():
            return
        self.show_overview()

    def _on_card_activated(self, item: QtWidgets.QListWidgetItem) -> None:
        """点击或按回车激活智能体卡片，加载并进入全宽编辑子视图。"""
        self.on_profile_selected(item)
        self.sub_stack.setCurrentWidget(self._editor_view)

    def _on_add_button_clicked(self) -> None:
        """点击总览底部虚线新建按钮：重置表单并进入全宽编辑子视图。"""
        self.new_profile()
        self.sub_stack.setCurrentWidget(self._editor_view)

    def _apply_editor_mode(
        self,
        *,
        title: str,
        badge_text: str,
        badge_variant: str,
        read_only: bool,
        can_delete: bool,
        can_duplicate: bool,
    ) -> None:
        """统一同步全宽编辑器的标题、徽标、只读状态与按钮可用性。"""
        self._viewing_builtin = read_only
        self._editor_title_label.setText(title)
        self._editor_badge_label.setText(badge_text)
        self._editor_badge_label.setProperty("vnagBadge", badge_variant)
        style = self._editor_badge_label.style()
        if style is not None:
            style.unpolish(self._editor_badge_label)
            style.polish(self._editor_badge_label)

        self._builtin_banner.setVisible(read_only)
        self.duplicate_button.setVisible(can_duplicate)
        self.prompt_text.setReadOnly(read_only)
        self.temperature_line.setReadOnly(read_only)
        self.tokens_line.setReadOnly(read_only)
        self.iterations_spin.setReadOnly(read_only)
        self.compaction_threshold_line.setReadOnly(read_only)
        self.compaction_turns_spin.setReadOnly(read_only)
        self.skills_check.setEnabled(not read_only)
        self.tool_tree.setEnabled(not read_only)
        self.save_button.setEnabled(not read_only)
        self.save_button.setVisible(not read_only)
        self.delete_button.setEnabled(can_delete)
        self.delete_button.setVisible(not read_only)

    def load_profiles(self) -> None:
        """从引擎刷新智能体卡片列表（内置预设按默认顺序置顶，自定义按名称排序）。"""
        self.profile_list.blockSignals(True)
        self.profile_list.clear()
        all_profiles: list[Profile] = self.engine.get_all_profiles()
        self.profiles = {p.name: p for p in all_profiles}

        builtin_order: dict[str, int] = {
            p.name: idx for idx, p in enumerate(BUILTIN_PROFILES)
        }
        ordered_profiles: list[Profile] = sorted(
            all_profiles,
            key=lambda p: (
                0 if is_builtin_profile(p) else 1,
                builtin_order.get(p.name, 999),
                p.name.lower(),
            ),
        )
        default_profile_name: str = load_selected_profile()
        if default_profile_name not in self.profiles:
            default_profile_name = agentic_profile.name
        card_size: QtCore.QSize = self.profile_list.card_size()

        for profile in ordered_profiles:
            item = QtWidgets.QListWidgetItem(profile.name, self.profile_list)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, profile.name)
            item.setData(ROLE_PROFILE_BUILTIN, is_builtin_profile(profile))
            item.setData(ROLE_PROFILE_DEFAULT, profile.name == default_profile_name)
            item.setData(ROLE_PROFILE_DESC, self._profile_summary_text(profile))
            item.setData(ROLE_PROFILE_TOOL_COUNT, len(profile.tools))
            item.setData(ROLE_PROFILE_USE_SKILLS, profile.use_skills)
            item.setData(ROLE_PROFILE_MAX_ITER, profile.max_iterations)
            item.setSizeHint(card_size)

        self.profile_list.blockSignals(False)
        self.profile_list.sync_grid_geometry()

    def _select_profile_by_name(self, name: str) -> None:
        """在配置列表中定位并重新选中指定名称的智能体项。"""
        for i in range(self.profile_list.count()):
            item = self.profile_list.item(i)
            if item is not None and item.data(QtCore.Qt.ItemDataRole.UserRole) == name:
                self.profile_list.setCurrentItem(item)
                self.on_profile_selected(item)
                return

    def populate_tree(self) -> None:
        """填充本地工具（扁平展示）与 MCP 工具（按服务分组）勾选树。"""
        self.tool_tree.clear()

        group_flags = (
            QtCore.Qt.ItemFlag.ItemIsUserCheckable
            | QtCore.Qt.ItemFlag.ItemIsAutoTristate
        )

        def _make_group_item(
            parent: QtWidgets.QTreeWidget | QtWidgets.QTreeWidgetItem,
            label: str,
        ) -> QtWidgets.QTreeWidgetItem:
            group_item = QtWidgets.QTreeWidgetItem(parent, [label])
            group_item.setFlags(group_item.flags() | group_flags)
            group_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            return group_item

        def _make_tool_item(parent: QtWidgets.QTreeWidgetItem, tool_name: str) -> None:
            tool_item = QtWidgets.QTreeWidgetItem(parent, [tool_name])
            tool_item.setFlags(tool_item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            tool_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            tool_item.setData(0, QtCore.Qt.ItemDataRole.UserRole, tool_name)

        local_tools: dict[str, ToolSchema] = self.engine.get_local_schemas()
        if local_tools:
            local_root = _make_group_item(self.tool_tree, "本地工具")
            for schema in sort_local_tool_schemas(local_tools):
                _make_tool_item(local_root, schema.name)

        mcp_tools: dict[str, ToolSchema] = self.engine.get_mcp_schemas()
        if mcp_tools:
            mcp_root = QtWidgets.QTreeWidgetItem(self.tool_tree, ["MCP工具"])
            for server, server_entries in group_mcp_tool_schemas(mcp_tools):
                server_item = _make_group_item(mcp_root, server)
                for _, schema in server_entries:
                    _make_tool_item(server_item, schema.name)

        self.tool_tree.expandAll()

    def _on_current_profile_changed(
        self,
        current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        """响应配置列表选中项切换，同步编辑表单与删除按钮状态（不强行跳转视图）。"""
        if current is None:
            self.delete_button.setEnabled(False)
            return
        self.on_profile_selected(current)

    def _generate_copy_name(self, base_name: str) -> str:
        """为复制出的智能体生成不与现有配置冲突的默认名称。"""
        candidate: str = f"{base_name} 副本"
        idx: int = 2
        while candidate in self.profiles:
            candidate = f"{base_name} 副本 {idx}"
            idx += 1
        return candidate

    def duplicate_current_profile(self) -> None:
        """将当前查看的智能体（含内置预设）深拷贝为可编辑的新自定义智能体。"""
        if not self.confirm_leave_editor():
            return

        source_name: str = self.name_line.text().strip()
        source: Profile | None = self.profiles.get(source_name)
        if source is None:
            return

        copied: Profile = source.model_copy(deep=True)
        new_name: str = self._generate_copy_name(source.name)

        self.profile_list.blockSignals(True)
        self.profile_list.setCurrentRow(-1)
        self.profile_list.clearSelection()
        self.profile_list.blockSignals(False)

        self._creating_new = True
        self._template_profile = copied
        self._fill_form_from_profile(copied, override_name=new_name)
        self.name_line.setReadOnly(False)
        self._apply_editor_mode(
            title=f"基于「{source.name}」新建",
            badge_text="新建副本",
            badge_variant="primary",
            read_only=False,
            can_delete=False,
            can_duplicate=False,
        )
        self._clean_snapshot = self._capture_form_snapshot()
        self.sub_stack.setCurrentWidget(self._editor_view)
        self.name_line.setFocus()
        self.name_line.selectAll()

    def _fill_form_from_profile(
        self,
        profile: Profile,
        *,
        override_name: str | None = None,
    ) -> None:
        """将指定 Profile 的字段与工具勾选状态回填到编辑表单。"""
        self.name_line.setText(override_name if override_name is not None else profile.name)
        self.prompt_text.setPlainText(profile.prompt)

        if profile.temperature is not None:
            self.temperature_line.setText(str(profile.temperature))
        else:
            self.temperature_line.clear()

        if profile.max_tokens is not None:
            self.tokens_line.setText(str(profile.max_tokens))
        else:
            self.tokens_line.clear()

        self.iterations_spin.setValue(profile.max_iterations)
        self.compaction_threshold_line.setText(str(profile.compaction_threshold))
        self.compaction_turns_spin.setValue(profile.compaction_turns)
        self.skills_check.setChecked(profile.use_skills)

        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            tool_item: QtWidgets.QTreeWidgetItem = iterator.value()
            tool_name = tool_item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if tool_name:
                if tool_name in profile.tools:
                    tool_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
                else:
                    tool_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            iterator += 1

    def new_profile(self) -> None:
        """清空表单与列表当前选中项，并复位工具勾选树以新建智能体配置。"""
        self.profile_list.blockSignals(True)
        self.profile_list.setCurrentRow(-1)
        self.profile_list.clearSelection()
        self.profile_list.blockSignals(False)

        self._creating_new = True
        self._template_profile = None

        self.name_line.setReadOnly(False)
        self.name_line.clear()
        self.prompt_text.clear()
        self.temperature_line.clear()
        self.tokens_line.clear()
        self.iterations_spin.setValue(200)
        self.compaction_threshold_line.clear()
        self.compaction_turns_spin.setValue(3)
        self.skills_check.setChecked(False)

        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            item = iterator.value()
            item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            iterator += 1

        self._apply_editor_mode(
            title="新建自定义智能体",
            badge_text="新建",
            badge_variant="primary",
            read_only=False,
            can_delete=False,
            can_duplicate=False,
        )
        self._clean_snapshot = self._capture_form_snapshot()
        self.name_line.setFocus()

    def save_profile(self) -> bool:  # noqa: C901
        """校验表单并新增或更新智能体配置，拦截新建重名并保留离线不可见工具授权。"""
        name: str = self.name_line.text().strip()
        if not name:
            QtWidgets.QMessageBox.warning(self, "错误", "名称不能为空！")
            return False

        if is_builtin_profile(self.profiles.get(name)):
            QtWidgets.QMessageBox.warning(self, "错误", "内置智能体配置不能修改！")
            return False

        if self._creating_new and name in self.profiles:
            QtWidgets.QMessageBox.warning(
                self,
                "名称冲突",
                f"已存在名为「{name}」的智能体配置，请更换名称或返回列表编辑原配置。",
            )
            return False

        prompt: str = self.prompt_text.toPlainText()
        if not prompt:
            QtWidgets.QMessageBox.warning(self, "错误", "系统提示词不能为空！")
            return False

        temp_text: str = self.temperature_line.text().strip()
        max_tokens_text: str = self.tokens_line.text().strip()
        compaction_threshold_text: str = self.compaction_threshold_line.text().strip()

        if temp_text and not self.temperature_line.hasAcceptableInput():
            QtWidgets.QMessageBox.warning(self, "参数无效", "温度（Temperature）须为 0.0 ~ 2.0 之间的数字！")
            return False
        if max_tokens_text and not self.tokens_line.hasAcceptableInput():
            QtWidgets.QMessageBox.warning(self, "参数无效", "单次最大 Token 须为 1 ~ 10,000,000 之间的整数！")
            return False
        if compaction_threshold_text and not self.compaction_threshold_line.hasAcceptableInput():
            QtWidgets.QMessageBox.warning(self, "参数无效", "自动压缩触发阈值须为 0 ~ 10,000,000 之间的整数！")
            return False

        selected_tools: list[str] = []
        visible_tree_tools: set[str] = set()
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            item: QtWidgets.QTreeWidgetItem = iterator.value()
            tool_name: str = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole) or "")
            if tool_name:
                visible_tree_tools.add(tool_name)
                if item.checkState(0) == QtCore.Qt.CheckState.Checked:
                    selected_tools.append(tool_name)
            iterator += 1

        # 编辑已有配置或基于模板复制时保留暂未出现在当前工具树中的离线 MCP 工具授权
        source_for_hidden_tools: Profile | None = (
            self._template_profile if self._creating_new else self.profiles.get(name)
        )
        if source_for_hidden_tools is not None:
            for prev_tool in source_for_hidden_tools.tools:
                if prev_tool not in visible_tree_tools and prev_tool not in selected_tools:
                    selected_tools.append(prev_tool)

        profile_fields: dict[str, Any] = {
            "prompt": prompt,
            "tools": selected_tools,
            "use_skills": self.skills_check.isChecked(),
            "temperature": float(temp_text) if temp_text else None,
            "max_tokens": int(max_tokens_text) if max_tokens_text else None,
            "max_iterations": self.iterations_spin.value(),
            "compaction_threshold": (
                int(compaction_threshold_text) if compaction_threshold_text else 0
            ),
            "compaction_turns": self.compaction_turns_spin.value(),
        }

        existing_profile: Profile | None = self.profiles.get(name)
        if not self._creating_new and existing_profile is not None:
            updated: Profile = existing_profile.model_copy(
                update=profile_fields,
                deep=True,
            )
            self.engine.update_profile(updated)
        elif self._template_profile is not None:
            copied_new: Profile = self._template_profile.model_copy(
                update={"name": name, **profile_fields},
                deep=True,
            )
            self.engine.add_profile(copied_new)
        else:
            self.engine.add_profile(Profile(name=name, **profile_fields))

        self._creating_new = False
        self._template_profile = None
        self.load_profiles()
        self._select_profile_by_name(name)
        self._clean_snapshot = self._capture_form_snapshot()
        self.profiles_changed.emit()

        QtWidgets.QMessageBox.information(
            self,
            "成功",
            f"{name} 智能体配置已保存！",
            QtWidgets.QMessageBox.StandardButton.Ok,
        )
        return True

    def delete_profile(self) -> None:
        """删除智能体配置（拦截内置预设，并校验自定义配置的会话引用）。"""
        item: QtWidgets.QListWidgetItem | None = self.profile_list.currentItem()
        if item is None:
            return

        profile_name: str = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if is_builtin_profile(self.profiles.get(profile_name)):
            QtWidgets.QMessageBox.warning(self, "错误", "内置智能体配置不能删除！")
            return

        if profile_name not in BUILTIN_PROFILE_NAMES and profile_name not in LEGACY_PROFILES:
            dependent_agents: list[str] = [
                meta.name for meta in self.engine.list_session_metas() if meta.profile == profile_name
            ]
            if dependent_agents:
                msg: str = "无法删除，以下智能体正在使用该配置: \n" + "\n".join(dependent_agents)
                QtWidgets.QMessageBox.warning(self, "删除失败", msg)
                return

        reply: QtWidgets.QMessageBox.StandardButton = QtWidgets.QMessageBox.question(
            self,
            "删除配置",
            f"确定要删除智能体配置「{profile_name}」吗？",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        self.engine.delete_profile(profile_name)
        self.load_profiles()
        self.new_profile()
        self.show_overview()
        self.profiles_changed.emit()

    def on_profile_selected(self, item: QtWidgets.QListWidgetItem) -> None:
        """将选中的智能体配置内容回填至全宽编辑表单与工具树。"""
        profile_name: str = item.data(QtCore.Qt.ItemDataRole.UserRole)
        profile: Profile = self.profiles[profile_name]
        builtin: bool = is_builtin_profile(profile)

        self._creating_new = False
        self._template_profile = None
        self.name_line.setReadOnly(True)
        self._fill_form_from_profile(profile)
        self._apply_editor_mode(
            title=profile.name,
            badge_text="内置只读" if builtin else "自定义",
            badge_variant="muted" if builtin else "success",
            read_only=builtin,
            can_delete=not builtin,
            can_duplicate=True,
        )
        self._clean_snapshot = self._capture_form_snapshot()


class ToolBrowserPage(QtWidgets.QWidget):
    """工具与技能浏览页：顶部技能状态卡 + 单列层级工具树 + 等宽 Schema 详情。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化工具与技能浏览器并填充树状目录。"""
        super().__init__(parent)
        self._engine: AgentEngine = engine
        self._init_ui()

    def _init_ui(self) -> None:
        """构建页头、技能状态行、左侧单列工具树与右侧等宽 Schema 详情区。"""
        header = make_page_header("工具与技能", "浏览内置本地工具、已连接 MCP 服务工具定义与技能目录")

        # 顶部技能状态卡片（SettingsRow）
        skill_card = SettingsCard()
        skill_ctrl = QtWidgets.QWidget()
        skill_hbox = QtWidgets.QHBoxLayout(skill_ctrl)
        skill_hbox.setContentsMargins(0, 0, 0, 0)
        skill_hbox.setSpacing(10)

        self.skill_status_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.skill_status_label.setObjectName("vnagSettingsRowDesc")

        self.reload_skills_button: QtWidgets.QPushButton = QtWidgets.QPushButton("刷新技能")
        self.reload_skills_button.setIcon(
            create_vector_icon("refresh", color=COLOR_TEXT_SECONDARY, size=14)
        )
        self.reload_skills_button.setIconSize(QtCore.QSize(14, 14))
        self.reload_skills_button.setToolTip("重新扫描 skills/ 目录（下一轮对话生效）")
        self.reload_skills_button.clicked.connect(self.reload_skills)

        skill_hbox.addWidget(self.skill_status_label)
        skill_hbox.addWidget(self.reload_skills_button)
        skill_card.add_row("技能目录热刷新", "修改或新增 SKILL.md 后点击重载，无需重启应用", skill_ctrl)

        # 单列层级工具树（本地工具 / MCP -> 服务 -> 工具名）
        self.tree_widget: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree_widget.setColumnCount(1)
        self.tree_widget.setHeaderHidden(True)
        self.tree_widget.itemClicked.connect(self.on_item_clicked)
        self.tree_widget.currentItemChanged.connect(self._on_current_item_changed)
        self.tree_widget.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree_widget.customContextMenuRequested.connect(self.show_context_menu)

        self.detail_widget: QtWidgets.QTextEdit = QtWidgets.QTextEdit()
        self.detail_widget.setReadOnly(True)
        self.detail_widget.setPlaceholderText("从左侧选择一个工具查看说明与参数 Schema")
        mono_font: QtGui.QFont = QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont
        )
        mono_font.setPixelSize(max(12, load_ui_font_px() - 2))
        self.detail_widget.setFont(mono_font)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        splitter.addWidget(self.tree_widget)
        splitter.addWidget(self.detail_widget)
        splitter.setSizes([250, 470])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setContentsMargins(24, 6, 24, 20)
        vbox.setSpacing(14)
        vbox.addWidget(header)
        vbox.addWidget(skill_card)
        vbox.addWidget(splitter, 1)

        self.populate_tree()
        self._refresh_skill_hint()

    def _refresh_skill_hint(self, reloaded_count: int | None = None) -> None:
        """更新顶部技能摘要状态文案。"""
        if reloaded_count is not None:
            self.skill_status_label.setText(f"已刷新 {reloaded_count} 个技能")
            return
        catalog: str = self._engine.get_skill_catalog()
        has_skills: bool = bool(catalog.strip())
        self.skill_status_label.setText("技能目录已就绪" if has_skills else "暂无可用技能")

    def reload_skills(self) -> None:
        """显式触发 L1 技能目录重载并更新页面状态。"""
        skills: list[str] = self._engine.reload_skills()
        self.populate_tree()
        self._refresh_skill_hint(len(skills))

    def populate_tree(self) -> None:
        """填充单列层级工具树并自动选中首个工具项以消除右侧空态。"""
        self.tree_widget.clear()
        self.detail_widget.clear()
        first_leaf: QtWidgets.QTreeWidgetItem | None = None

        local_tools: dict[str, ToolSchema] = self._engine.get_local_schemas()
        if local_tools:
            local_root = QtWidgets.QTreeWidgetItem(self.tree_widget, ["本地工具"])
            for schema in sort_local_tool_schemas(local_tools):
                item = QtWidgets.QTreeWidgetItem(local_root, [schema.name])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, schema)
                item.setToolTip(0, schema.description or schema.name)
                if first_leaf is None:
                    first_leaf = item
            self.tree_widget.expandItem(local_root)

        mcp_tools: dict[str, ToolSchema] = self._engine.get_mcp_schemas()
        if mcp_tools:
            mcp_root = QtWidgets.QTreeWidgetItem(self.tree_widget, ["MCP 工具"])
            for server, server_entries in group_mcp_tool_schemas(mcp_tools):
                server_item = QtWidgets.QTreeWidgetItem(mcp_root, [server])
                for display_name, schema in server_entries:
                    item = QtWidgets.QTreeWidgetItem(server_item, [display_name])
                    item.setData(0, QtCore.Qt.ItemDataRole.UserRole, schema)
                    item.setToolTip(0, schema.description or schema.name)
                    if first_leaf is None:
                        first_leaf = item
            self.tree_widget.expandItem(mcp_root)

        if first_leaf is not None:
            self.tree_widget.setCurrentItem(first_leaf)
            self.on_item_clicked(first_leaf, 0)

    def _on_current_item_changed(
        self,
        current: QtWidgets.QTreeWidgetItem | None,
        _previous: QtWidgets.QTreeWidgetItem | None,
    ) -> None:
        """支持键盘方向键切换工具节点时同步右侧 Schema 详情。"""
        if current is not None:
            self.on_item_clicked(current, 0)

    def on_item_clicked(self, item: QtWidgets.QTreeWidgetItem, _column: int) -> None:
        """响应树节点点击并在右侧展示对应工具的名称、描述与参数 Schema。"""
        schema: ToolSchema | None = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if schema is not None:
            text: str = (
                f"[名称]\n{schema.name}\n\n"
                f"[描述]\n{schema.description}\n\n"
                f"[参数]\n{json.dumps(schema.parameters, indent=4, ensure_ascii=False)}"
            )
            self.detail_widget.setText(text)

    def show_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示工具树的展开/折叠右键菜单。"""
        menu = QtWidgets.QMenu(self)
        expand_action = menu.addAction("全部展开")
        expand_action.triggered.connect(self.tree_widget.expandAll)
        collapse_action = menu.addAction("全部折叠")
        collapse_action.triggered.connect(self.tree_widget.collapseAll)
        try:
            menu.exec(self.tree_widget.viewport().mapToGlobal(pos))
        finally:
            menu.deleteLater()


class SettingsDialog(QtWidgets.QDialog):
    """统一左导航设置弹窗（无竖线 4 项图标导航，兼容全部旧分区路由）。"""

    def __init__(
        self,
        engine: AgentEngine,
        parent: QtWidgets.QWidget | None = None,
        *,
        initial_section: str = "general",
    ) -> None:
        """初始化设置窗口并切换至目标初始分区（使用独立普通窗口标志避免 GNOME 附着主窗口联动拖动/中心缩放）。"""
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setObjectName("vnagSettingsDialog")
        self.setWindowTitle("设置")

        self.engine: AgentEngine = engine

        # 聚合变更追踪标志，供主窗口关闭后按需同步
        self.gateway_modified: bool = False
        self.any_gateway_hot_registered: bool = False
        self.hot_registered_gateway: str = ""
        self.hot_register_error: str = ""
        self.models_modified: bool = False
        self.profiles_modified: bool = False
        self.projects_modified: bool = False
        self.zoom_reset_requested: bool = False

        self._section_indices: dict[str, int] = {}

        self._init_size()
        self._init_ui()
        self.select_section(initial_section)

    def _init_size(self) -> None:
        """按 960×740 与当前可用屏幕 90% 上限确定弹窗尺寸。"""
        screen: QtGui.QScreen | None = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail: QtCore.QRect = screen.availableGeometry()
            target_w: int = min(960, int(avail.width() * 0.9))
            target_h: int = min(740, int(avail.height() * 0.9))
        else:
            target_w, target_h = 960, 740

        self.setMinimumSize(min(780, target_w), min(540, target_h))
        self.resize(target_w, target_h)

        # 独立 Window 标志不继承 Dialog 的自动居中，显式相对父窗口居中并钳制在屏幕可用区内
        parent_widget = self.parentWidget()
        if parent_widget is not None:
            parent_center = parent_widget.frameGeometry().center()
            pos_x: int = parent_center.x() - target_w // 2
            pos_y: int = parent_center.y() - target_h // 2
            if screen is not None:
                avail = screen.availableGeometry()
                pos_x = max(avail.left(), min(pos_x, avail.right() - target_w + 1))
                pos_y = max(avail.top(), min(pos_y, avail.bottom() - target_h + 1))
            self.move(pos_x, pos_y)

    def _init_ui(self) -> None:
        """构建无竖线 208px 图标左导航与右侧顶部动作条 + 4 分区页面堆栈。"""
        # 左侧导航列（与主内容区同色无硬竖线，顶部带「设置」标题）
        nav_panel = QtWidgets.QWidget()
        nav_panel.setObjectName("vnagSettingsNavPanel")
        nav_panel.setFixedWidth(208)

        nav_title = QtWidgets.QLabel("设置")
        nav_title.setObjectName("vnagSettingsNavTitle")

        self.nav_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        self.nav_list.setObjectName("vnagSettingsNav")
        self.nav_list.setIconSize(QtCore.QSize(16, 16))
        self.nav_list.setSpacing(2)

        nav_vbox = QtWidgets.QVBoxLayout(nav_panel)
        nav_vbox.setContentsMargins(12, 16, 8, 16)
        nav_vbox.setSpacing(6)
        nav_vbox.addWidget(nav_title)
        nav_vbox.addWidget(self.nav_list, 1)

        # 右侧顶部快捷操作条（打开配置目录）
        top_bar = QtWidgets.QWidget()
        top_bar.setObjectName("vnagSettingsTopBar")
        top_hbox = QtWidgets.QHBoxLayout(top_bar)
        top_hbox.setContentsMargins(24, 14, 24, 2)
        top_hbox.setSpacing(8)
        top_hbox.addStretch()

        self.open_config_dir_button: QtWidgets.QPushButton = QtWidgets.QPushButton("打开配置目录")
        self.open_config_dir_button.setIcon(
            create_vector_icon("external", color=COLOR_TEXT_SECONDARY, size=14)
        )
        self.open_config_dir_button.setIconSize(QtCore.QSize(14, 14))
        self.open_config_dir_button.setToolTip(f"在文件管理器中打开 {_get_config_dir()}")
        self.open_config_dir_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.open_config_dir_button.clicked.connect(
            lambda: _open_local_directory(_get_config_dir())
        )
        top_hbox.addWidget(self.open_config_dir_button)

        # 4 个核心分区页面（保留旧属性别名确保兼容）
        self.pages_stack: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()

        self.general_page: GeneralSettingsPage = GeneralSettingsPage(self)
        self.ai_page: AiSettingsPage = AiSettingsPage(self.engine, self)
        self.gateway_page: GatewaySettingsPage = self.ai_page.gateway_page
        self.model_page: ModelSettingsPage = self.ai_page.model_page
        self.profile_page: ProfileSettingsPage = ProfileSettingsPage(self.engine, self)
        self.tool_page: ToolBrowserPage = ToolBrowserPage(self.engine, self)
        self.about_page: SettingsCard = self.general_page.about_card

        # 连接各分区变更信号到聚合状态
        self.general_page.projects_changed.connect(self._on_projects_changed)
        self.general_page.zoom_reset.connect(self._on_zoom_reset)
        self.ai_page.primary_gateway_changed.connect(self._on_primary_gateway_changed)
        self.gateway_page.saved.connect(self._on_gateway_saved)
        self.model_page.saved.connect(self._on_models_saved)
        self.profile_page.profiles_changed.connect(self._on_profiles_changed)

        page_map: dict[str, QtWidgets.QWidget] = {
            "general": self.general_page,
            "gateway": self.ai_page,
            "profile": self.profile_page,
            "tools": self.tool_page,
        }

        for idx, (key, label) in enumerate(SETTINGS_SECTIONS):
            icon_name: str = _SECTION_ICONS.get(key, "settings")
            item = QtWidgets.QListWidgetItem(
                create_vector_icon(icon_name, color=COLOR_TEXT_SECONDARY, size=16),
                label,
            )
            item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
            self.nav_list.addItem(item)
            self.pages_stack.addWidget(page_map[key])
            self._section_indices[key] = idx

        self.nav_list.currentRowChanged.connect(self._on_nav_row_changed)

        right_vbox = QtWidgets.QVBoxLayout()
        right_vbox.setContentsMargins(0, 0, 0, 0)
        right_vbox.setSpacing(0)
        right_vbox.addWidget(top_bar)
        right_vbox.addWidget(self.pages_stack, 1)

        hbox = QtWidgets.QHBoxLayout(self)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(0)
        hbox.addWidget(nav_panel)
        hbox.addLayout(right_vbox, 1)

    def _on_nav_row_changed(self, row: int) -> None:
        """切换设置分区页面（默认不主动触发网络模型拉取）。"""
        if row < 0:
            return
        self.pages_stack.setCurrentIndex(row)

    def select_section(self, section: str) -> None:
        """
        按分区键名切换到对应设置页，兼容全部旧分区键名。

        - `about` 路由至「通用」并滚动到底部关于区；
        - `gateway` 路由至「AI 服务与模型」总览子视图；
        - `model` 路由至「AI 服务与模型」常用模型子视图并惰性拉取模型列表。
        """
        if section == "about":
            idx: int = self._section_indices["general"]
            self.nav_list.setCurrentRow(idx)
            self._on_nav_row_changed(idx)
            self.general_page.scroll_to_about()
            return

        if section == "model":
            idx = self._section_indices["gateway"]
            self.nav_list.setCurrentRow(idx)
            self._on_nav_row_changed(idx)
            self.ai_page.show_models()
            return

        if section == "gateway":
            idx = self._section_indices["gateway"]
            self.nav_list.setCurrentRow(idx)
            self._on_nav_row_changed(idx)
            self.ai_page.show_overview()
            return

        idx = self._section_indices.get(section, 0)
        self.nav_list.setCurrentRow(idx)
        self._on_nav_row_changed(idx)
        if idx == self._section_indices["general"]:
            self.general_page.scroll_to_top()

    def _on_primary_gateway_changed(self, _gateway_type: str) -> None:
        """记录默认主服务已变更。"""
        self.gateway_modified = True

    def _on_gateway_saved(self) -> None:
        """同步 AI 服务保存与热注册状态，并按需刷新模型页网关列表。"""
        self.gateway_modified = True
        self.hot_registered_gateway = self.gateway_page.hot_registered_gateway
        self.hot_register_error = self.gateway_page.hot_register_error
        if self.hot_registered_gateway:
            self.any_gateway_hot_registered = True
            current = self.model_page.gateway_combo.currentText()
            self.model_page.gateway_combo.blockSignals(True)
            self.model_page.gateway_combo.clear()
            self.model_page.gateway_combo.addItems(self.engine.list_gateways())
            if current:
                self.model_page.gateway_combo.setCurrentText(current)
            self.model_page.gateway_combo.blockSignals(False)
            if self.model_page._models_loaded:
                self.model_page.request_models_async()

    def _on_models_saved(self) -> None:
        """记录常用模型配置已修改。"""
        self.models_modified = True

    def _on_profiles_changed(self) -> None:
        """记录智能体配置已变更。"""
        self.profiles_modified = True

    def _on_projects_changed(self, _projects: list[str]) -> None:
        """记录已登记项目目录列表已变更。"""
        self.projects_modified = True

    def _on_zoom_reset(self) -> None:
        """记录页面缩放已请求重置。"""
        self.zoom_reset_requested = True

    def reject(self) -> None:
        """可见窗口关闭前检查智能体编辑区是否存在未保存更改，确认关闭后再清理异步模型页。"""
        if self.isVisible() and not self.profile_page.confirm_leave_editor():
            return
        self.model_page.cleanup()
        super().reject()

    def accept(self) -> None:
        """确认关闭设置弹窗时清理异步模型页状态。"""
        self.model_page.cleanup()
        super().accept()


# --- 4 个向后兼容薄外壳对话框（保留既有测试与启动引导依赖的构造签名及公开控件属性） ---


class GatewayDialog(QtWidgets.QDialog):
    """AI 服务网关连接参数配置与次要网关热注册对话框（薄兼容外壳）。"""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        engine: AgentEngine | None = None,
    ) -> None:
        """初始化独立 AI 服务配置对话框。"""
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("AI服务配置")
        self.setMinimumSize(600, 340)

        self._page: GatewaySettingsPage = GatewaySettingsPage(
            self,
            engine=engine,
            set_primary_on_save=True,
            show_header=True,
        )
        # 重绑保存按钮到外壳 save_setting() 以便保存成功后调用 accept()
        self._page.save_button.clicked.disconnect()
        self._page.save_button.clicked.connect(self.save_setting)

        self.cancel_button: QtWidgets.QPushButton = QtWidgets.QPushButton("取消")
        self.cancel_button.clicked.connect(self.reject)
        self._page.button_hbox.addWidget(self.cancel_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._page)

        # 公开控件属性别名
        self.type_label: QtWidgets.QLabel = self._page.type_label
        self.type_combo: QtWidgets.QComboBox = self._page.type_combo
        self.setting_label: QtWidgets.QLabel = self._page.setting_label
        self.stack_widget: QtWidgets.QStackedWidget = self._page.stack_widget
        self.save_button: QtWidgets.QPushButton = self._page.save_button
        self.setting_widgets: dict[str, dict[str, QtWidgets.QWidget]] = self._page.setting_widgets
        self.page_indices: dict[str, int] = self._page.page_indices

    @property
    def setting_modified(self) -> bool:
        """返回本次打开期间是否已修改网关配置。"""
        return self._page.setting_modified

    @property
    def hot_registered_gateway(self) -> str:
        """返回本次即时热注册成功的次要网关名称。"""
        return self._page.hot_registered_gateway

    @property
    def hot_register_error(self) -> str:
        """返回即时热注册失败时的脱敏诊断消息。"""
        return self._page.hot_register_error

    def load_current_setting(self) -> None:
        """加载当前选中的默认 Gateway 类型并切换表单页。"""
        self._page.load_current_setting()

    def on_type_changed(self, gateway_type: str) -> None:
        """Gateway 类型变更时切换对应的参数表单页。"""
        self._page.on_type_changed(gateway_type)

    def get_field_label(self, key: str) -> str:
        """将网关配置字段键名映射为界面中文标签。"""
        return self._page.get_field_label(key)

    def save_setting(self) -> None:
        """保存当前网关配置，校验通过后以 Accepted 关闭对话框。"""
        if self._page.save_setting():
            self.accept()

    def was_modified(self) -> bool:
        """返回本次打开对话框期间是否已保存配置修改。"""
        return self._page.was_modified()


class ModelDialog(QtWidgets.QDialog):
    """按网关浏览全部可用模型并维护常用模型排序的对话框（薄兼容外壳）。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化独立模型浏览器对话框。"""
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("模型浏览器")
        self.setMinimumSize(800, 600)

        self._page: ModelSettingsPage = ModelSettingsPage(engine, self, show_header=True)
        self._page.save_button.clicked.disconnect()
        self._page.save_button.clicked.connect(self.save_settings)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._page)

        self.gateway_combo: QtWidgets.QComboBox = self._page.gateway_combo
        self.tree_widget: QtWidgets.QTreeWidget = self._page.tree_widget
        self.favorite_list: QtWidgets.QListWidget = self._page.favorite_list
        self.save_button: QtWidgets.QPushButton = self._page.save_button

    def populate_models(self, gateway_name: str = "") -> None:
        """按当前选中网关填充全量模型分类树。"""
        self._page.populate_models(gateway_name)

    def load_settings(self) -> None:
        """加载已保存的常用模型列表。"""
        self._page.load_settings()

    def save_settings(self) -> None:
        """持久化常用模型列表并关闭对话框。"""
        if self._page.save_settings():
            self.close()

    def add_model(self) -> None:
        """将左侧当前选中的模型添加到右侧常用列表。"""
        self._page.add_model()

    def remove_model(self) -> None:
        """从常用列表中移除当前选中模型。"""
        self._page.remove_model()

    def move_model_up(self) -> None:
        """将当前选中的常用模型上移一位。"""
        self._page.move_model_up()

    def move_model_down(self) -> None:
        """将当前选中的常用模型下移一位。"""
        self._page.move_model_down()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """关闭对话框时清理后台模型加载线程池。"""
        self._page.cleanup()
        super().closeEvent(event)


class ProfileDialog(QtWidgets.QDialog):
    """智能体配置管理对话框（薄兼容外壳）。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化独立智能体配置管理对话框。"""
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("智能体配置")
        self.setMinimumSize(960, 600)

        self.engine: AgentEngine = engine
        self._page: ProfileSettingsPage = ProfileSettingsPage(engine, self)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._page)

        # 公开控件属性别名
        self.profile_list: QtWidgets.QListWidget = self._page.profile_list
        self.name_line: QtWidgets.QLineEdit = self._page.name_line
        self.prompt_text: QtWidgets.QTextEdit = self._page.prompt_text
        self.temperature_line: QtWidgets.QLineEdit = self._page.temperature_line
        self.tokens_line: QtWidgets.QLineEdit = self._page.tokens_line
        self.iterations_spin: QtWidgets.QSpinBox = self._page.iterations_spin
        self.compaction_threshold_line: QtWidgets.QLineEdit = self._page.compaction_threshold_line
        self.compaction_turns_spin: QtWidgets.QSpinBox = self._page.compaction_turns_spin
        self.skills_check: QtWidgets.QCheckBox = self._page.skills_check
        self.tool_tree: QtWidgets.QTreeWidget = self._page.tool_tree
        self.add_button: QtWidgets.QPushButton = self._page.add_button
        self.save_button: QtWidgets.QPushButton = self._page.save_button
        self.delete_button: QtWidgets.QPushButton = self._page.delete_button

    @property
    def profiles(self) -> dict[str, Profile]:
        """返回已加载的智能体配置字典。"""
        return self._page.profiles

    def load_profiles(self) -> None:
        """从引擎刷新智能体配置列表。"""
        self._page.load_profiles()

    def populate_tree(self) -> None:
        """填充本地与 MCP 工具勾选树。"""
        self._page.populate_tree()

    def new_profile(self) -> None:
        """清空表单以新建智能体配置。"""
        self._page.new_profile()

    def save_profile(self) -> None:
        """保存当前表单智能体配置并维持选中项。"""
        self._page.save_profile()

    def delete_profile(self) -> None:
        """删除当前选中的智能体配置。"""
        self._page.delete_profile()

    def on_profile_selected(self, item: QtWidgets.QListWidgetItem) -> None:
        """回填选中智能体配置到表单与工具树。"""
        self._page.on_profile_selected(item)


class ToolDialog(QtWidgets.QDialog):
    """显示可用工具与 JSON Schema 详情的浏览器对话框（薄兼容外壳）。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化独立工具浏览器对话框。"""
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("工具浏览器")
        self.setMinimumSize(800, 600)

        self._page: ToolBrowserPage = ToolBrowserPage(engine, self)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._page)

        self.tree_widget: QtWidgets.QTreeWidget = self._page.tree_widget
        self.detail_widget: QtWidgets.QTextEdit = self._page.detail_widget

    def populate_tree(self) -> None:
        """填充本地与 MCP 工具浏览树。"""
        self._page.populate_tree()

    def on_item_clicked(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        """展示点击工具的 JSON Schema 详情。"""
        self._page.on_item_clicked(item, column)
