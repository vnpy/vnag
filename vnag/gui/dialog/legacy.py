"""
独立弹窗兼容层：错误信息对话框与 4 个旧版设置对话框薄外壳。

`GatewayDialog`、`ModelDialog`、`ProfileDialog`、`ToolDialog` 保留既有构造签名与公开控件属性，
内部直接复用统一设置窗口的分区页面，并由 `vnag.gui.widget` 继续重导出。
"""

from ...agent import Profile
from ...engine import AgentEngine
from ..qt import QtCore, QtGui, QtWidgets
from .gateway import GatewaySettingsPage
from .model import ModelSettingsPage
from .profile import ProfileSettingsPage
from .tool import ToolBrowserPage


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
