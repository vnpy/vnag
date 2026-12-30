"""设置窗口「AI 服务与模型」分区：服务总览卡片，以及进入连接页与常用模型页的子视图切换。"""

from pathlib import Path
from typing import Any

from ...engine import AgentEngine
from ...gateways import GATEWAY_CLASSES
from ...utility import get_file_path
from ..factory import load_gateway_setting
from ..qt import QtCore, QtWidgets
from ..setting import load_favorite_models, load_gateway_type, save_gateway_type
from .card import SettingsCard, create_page_header, create_status_badge
from .gateway import OPTIONAL_API_KEY_GATEWAYS, GatewaySettingsPage
from .model import ModelSettingsPage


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
            create_page_header("AI 服务与模型", "管理各厂商连接参数与对话中可直接切换的常用模型"),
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
        primary_gateway: str = load_gateway_type()
        registered: set[str] = set(self._engine.list_gateways())
        configured: list[str] = []
        for gateway_type in sorted(GATEWAY_CLASSES.keys()):
            config_file: Path = get_file_path(f"connect_{gateway_type.lower()}.json")
            if gateway_type == primary_gateway or gateway_type in registered or config_file.exists():
                configured.append(gateway_type)
        if primary_gateway in configured:
            configured.remove(primary_gateway)
            configured.insert(0, primary_gateway)
        return configured

    def _describe_gateway_summary(self, gateway_type: str, registered: set[str]) -> str:
        """生成不含敏感凭据的紧凑服务连接摘要文案。"""
        if gateway_type in self.gateway_page._missing_sdk_gateways:
            return "未安装该服务商所需可选依赖包，点击编辑查看安装指引"
        if gateway_type in self.gateway_page._corrupt_gateways:
            return "配置文件损坏或格式异常，请点击编辑重新保存修复"

        config_file: Path = get_file_path(f"connect_{gateway_type.lower()}.json")
        if not config_file.exists():
            if gateway_type in registered:
                return "当前运行期已注册（尚无独立连接配置文件）"
            return "尚未配置连接参数，点击编辑填写密钥或服务地址"

        try:
            raw: Any = load_gateway_setting(gateway_type)
            if isinstance(raw, dict):
                endpoint: str = str(raw.get("base_url") or raw.get("host") or raw.get("region_name") or "").strip()
                has_key: bool = bool(str(raw.get("api_key") or "").strip())
                if endpoint:
                    return f"连接地址：{endpoint}"
                if has_key:
                    return "API 密钥已配置"
                if GATEWAY_CLASSES[gateway_type].default_name in OPTIONAL_API_KEY_GATEWAYS:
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
        gateway_type: str,
        *,
        primary_gateway: str,
        registered: set[str],
    ) -> tuple[str, str] | None:
        """按优先级解析单家服务商在总览卡片上的状态徽标 `(文案, 样式变体)`。"""
        if gateway_type in self.gateway_page._missing_sdk_gateways:
            return "缺少依赖", "warn"
        if gateway_type in self.gateway_page._corrupt_gateways:
            return "配置损坏", "danger"
        if gateway_type in self._restart_required_gateways or (
            gateway_type == primary_gateway and primary_gateway != self._initial_primary_gateway
        ):
            return "重启后生效", "warn"
        if gateway_type in registered:
            return "已就绪", "success"
        return None

    def refresh_overview(self) -> None:
        """重建已配置服务商摘要卡片、添加按钮状态与常用模型计数。"""
        self._clear_cards()

        primary_gateway: str = load_gateway_type()
        registered: set[str] = set(self._engine.list_gateways())
        configured: list[str] = self._list_configured_gateways()

        for gateway_type in configured:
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

            name_lbl = QtWidgets.QLabel(gateway_type)
            name_lbl.setObjectName("vnagSettingsSectionTitle")
            title_row.addWidget(name_lbl)

            if gateway_type == primary_gateway:
                title_row.addWidget(create_status_badge("主服务", "primary"))

            status_badge = self._resolve_gateway_status_badge(
                gateway_type,
                primary_gateway=primary_gateway,
                registered=registered,
            )
            if status_badge is not None:
                title_row.addWidget(create_status_badge(*status_badge))
            title_row.addStretch()

            summary_lbl = QtWidgets.QLabel(self._describe_gateway_summary(gateway_type, registered))
            summary_lbl.setObjectName("vnagSettingsRowDesc")
            summary_lbl.setWordWrap(True)

            info_vbox.addLayout(title_row)
            info_vbox.addWidget(summary_lbl)
            card_hbox.addLayout(info_vbox, 1)

            if (
                gateway_type != primary_gateway
                and gateway_type not in self.gateway_page._missing_sdk_gateways
                and gateway_type not in self.gateway_page._corrupt_gateways
            ):
                set_primary_btn = QtWidgets.QPushButton("设为主服务")
                set_primary_btn.setProperty("vnagGhostButton", True)
                set_primary_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                set_primary_btn.clicked.connect(
                    lambda _checked=False, g=gateway_type: self.set_primary_gateway(g)
                )
                card_hbox.addWidget(set_primary_btn)

            edit_btn = QtWidgets.QPushButton("编辑")
            edit_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            edit_btn.clicked.connect(
                lambda _checked=False, g=gateway_type: self.open_gateway_editor(g)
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
        for gateway_type in unconfigured:
            act = menu.addAction(gateway_type)
            act.triggered.connect(
                lambda _checked=False, g=gateway_type: self.open_gateway_editor(g)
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
