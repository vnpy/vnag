"""统一左导航设置窗口 `SettingsDialog`：组装 4 个分区页面并兼容旧分区路由键。"""

from typing import Final

from ...engine import AgentEngine
from ..qt import QtCore, QtGui, QtWidgets
from ..style import COLOR_TEXT_SECONDARY, create_vector_icon
from .ai import AiSettingsPage
from .gateway import GatewaySettingsPage
from .general import GeneralSettingsPage, get_config_dir, open_local_directory
from .model import ModelSettingsPage
from .profile import ProfileSettingsPage
from .tool import ToolBrowserPage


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
        self.open_config_dir_button.setToolTip(f"在文件管理器中打开 {get_config_dir()}")
        self.open_config_dir_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.open_config_dir_button.clicked.connect(
            lambda: open_local_directory(get_config_dir())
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
            gateways: list[str] = self.engine.list_gateways()
            target: str = (
                self.hot_registered_gateway
                if self.hot_registered_gateway in gateways
                else self.model_page.gateway_combo.currentText()
            )
            self.model_page.gateway_combo.blockSignals(True)
            self.model_page.gateway_combo.clear()
            self.model_page.gateway_combo.addItems(gateways)
            if target:
                self.model_page.gateway_combo.setCurrentText(target)
            self.model_page.gateway_combo.blockSignals(False)
            if self.model_page._models_loaded:
                self.model_page.request_models_async(refresh=True)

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
