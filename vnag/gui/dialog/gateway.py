"""设置窗口 AI 服务连接页：按厂商编辑连接参数与凭据，保存后可热注册为次要网关。"""

from pathlib import Path
from typing import Any, Final

from ...engine import AgentEngine
from ...gateway import sanitize_diagnostic
from ...gateways import GATEWAY_CLASSES, get_gateway_class
from ...utility import get_file_path
from ..factory import create_gateway_by_type, load_gateway_setting, save_gateway_setting
from ..qt import QtCore, QtGui, QtWidgets
from ..setting import load_gateway_type, save_gateway_type
from ..style import COLOR_TEXT_SECONDARY, create_vector_icon
from .card import install_scroll_wheel_guard, create_page_header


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
OPTIONAL_API_KEY_GATEWAYS: Final[frozenset[str]] = frozenset({"Ollama", "Bedrock"})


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
            main_vbox.addWidget(create_page_header("AI 服务", "配置大模型服务商连接参数与凭据"))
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
                value: str = str(setting.get(key, ""))
                if (
                    key == "api_key"
                    and gateway_type not in OPTIONAL_API_KEY_GATEWAYS
                    and not value
                ):
                    QtWidgets.QMessageBox.warning(self, "配置错误", "API 密钥不能为空")
                    return False
                if key == "base_url" and gateway_type == "OpenAI" and not value:
                    QtWidgets.QMessageBox.warning(self, "配置错误", "OpenAI 的 API 地址不能为空")
                    return False
                if key == "host" and gateway_type == "Ollama" and not value:
                    QtWidgets.QMessageBox.warning(self, "配置错误", "Ollama 服务地址不能为空")
                    return False
                if key.endswith("_tokens") or (
                    isinstance(default_value, int) and not isinstance(default_value, bool)
                ):
                    if not value:
                        setting[key] = str(default_value) if default_value else "0"
                    else:
                        try:
                            parsed_int: int = int(value)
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
                    gateway = create_gateway_by_type(gateway_type, merged_setting, require_init=True)
                    self._engine.add_gateway(gateway_type, gateway)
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
