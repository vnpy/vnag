"""设置窗口「智能体」分区：智能体卡片列表与配置编辑区（提示词、生成参数、压缩阈值与工具勾选）。"""

from typing import Any, Final

from ...agent import AgentTool, Profile
from ...engine import AgentEngine
from ...object import ToolSchema
from ...profile import (
    BUILTIN_PROFILE_NAMES,
    BUILTIN_PROFILES,
    LEGACY_PROFILES,
    agentic_profile,
    is_builtin_profile,
)
from ..qt import QtCore, QtGui, QtWidgets
from ..setting import load_selected_profile
from .card import (
    ROLE_PROFILE_BUILTIN,
    ROLE_PROFILE_DEFAULT,
    ROLE_PROFILE_DESC,
    ROLE_PROFILE_MAX_ITER,
    ROLE_PROFILE_TOOL_COUNT,
    ROLE_PROFILE_USE_SKILLS,
    ProfileCardListWidget,
    SettingsCard,
    install_scroll_wheel_guard,
    create_page_header,
    create_status_badge,
)
from .tree import group_mcp_tool_schemas, sort_local_tool_schemas


# 内置智能体预设卡片简介（不改动核心 Profile 模型字段）
_BUILTIN_PROFILE_DESCRIPTIONS: Final[dict[str, str]] = {
    "全能助手": "可读写工作区文件、执行本地命令、联网检索、使用技能和调用子代理。",
}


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
        """依次构建总览与编辑区，再组装两层子视图堆栈与主布局。"""
        self._init_overview()
        self._init_editor()

        self.sub_stack: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()
        self.sub_stack.addWidget(self._overview_view)
        self.sub_stack.addWidget(self._editor_view)

        main_vbox = QtWidgets.QVBoxLayout(self)
        main_vbox.setContentsMargins(24, 6, 24, 20)
        main_vbox.setSpacing(0)
        main_vbox.addWidget(self.sub_stack, 1)

    def _init_overview(self) -> None:
        """构建双列卡片总览：页头、配置列表与新建按钮。"""
        self._overview_view: QtWidgets.QWidget = QtWidgets.QWidget()
        overview_vbox = QtWidgets.QVBoxLayout(self._overview_view)
        overview_vbox.setContentsMargins(0, 0, 0, 0)
        overview_vbox.setSpacing(14)

        overview_vbox.addWidget(
            create_page_header(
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

    def _init_editor(self) -> None:
        """构建全宽编辑区：顶部栏、只读横幅、表单滚动区与保存删除按钮。"""
        self._editor_view: QtWidgets.QWidget = QtWidgets.QWidget()
        editor_vbox = QtWidgets.QVBoxLayout(self._editor_view)
        editor_vbox.setContentsMargins(0, 0, 0, 0)
        editor_vbox.setSpacing(12)

        editor_bar = QtWidgets.QHBoxLayout()
        editor_bar.setContentsMargins(0, 0, 0, 0)
        editor_bar.setSpacing(8)

        self.back_button: QtWidgets.QPushButton = QtWidgets.QPushButton("← 返回智能体列表")
        self.back_button.setObjectName("vnagSettingsBackButton")
        self.back_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.back_button.clicked.connect(self.return_to_overview)

        self._editor_title_label: QtWidgets.QLabel = QtWidgets.QLabel("新建智能体")
        self._editor_title_label.setObjectName("vnagSettingsSectionTitle")

        self._editor_badge_label: QtWidgets.QLabel = create_status_badge("自定义", "success")

        self.duplicate_button: QtWidgets.QPushButton = QtWidgets.QPushButton("复制为自定义")
        self.duplicate_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.duplicate_button.clicked.connect(self.duplicate_current_profile)

        editor_bar.addWidget(self.back_button)
        editor_bar.addSpacing(4)
        editor_bar.addWidget(self._editor_title_label)
        editor_bar.addWidget(self._editor_badge_label)
        editor_bar.addStretch()
        editor_bar.addWidget(self.duplicate_button)

        # 内置预设只能复制后再编辑。
        self._builtin_banner: QtWidgets.QFrame = QtWidgets.QFrame()
        self._builtin_banner.setObjectName("vnagBuiltinBanner")
        banner_hbox = QtWidgets.QHBoxLayout(self._builtin_banner)
        banner_hbox.setContentsMargins(14, 10, 14, 10)
        banner_hbox.setSpacing(10)
        banner_label = QtWidgets.QLabel(
            "内置智能体为只读预设模板，不可直接修改或删除；点击右上角「复制为自定义」可创建可编辑副本。"
        )
        banner_label.setObjectName("vnagSettingsRowDesc")
        banner_label.setWordWrap(True)
        banner_hbox.addWidget(banner_label, 1)
        self._builtin_banner.setVisible(False)

        scroll_area: QtWidgets.QScrollArea = self._create_form()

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

    def _create_form(self) -> QtWidgets.QScrollArea:
        """创建编辑表单控件、三张分组卡片与滚动区，并填充工具勾选树。"""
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
        self.tokens_line.setPlaceholderText("留空按模型自动设置")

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
        self.skills_check.setToolTip("关闭后，用户不能点名技能，模型也不能通过 get_skill 加载技能")

        self.tool_tree: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tool_tree.setHeaderHidden(True)
        self.tool_tree.setMinimumHeight(230)
        self.populate_tree()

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
        name_label = QtWidgets.QLabel("名称")
        name_label.setObjectName("vnagSettingsRowTitle")
        prompt_label = QtWidgets.QLabel("系统提示词（System Prompt）")
        prompt_label.setObjectName("vnagSettingsRowTitle")
        basic_layout.addWidget(name_label)
        basic_layout.addWidget(self.name_line)
        basic_layout.addSpacing(4)
        basic_layout.addWidget(prompt_label)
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
            field_label = QtWidgets.QLabel(label_text)
            field_label.setObjectName("vnagSettingsRowDesc")
            cell_layout = QtWidgets.QVBoxLayout()
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(4)
            cell_layout.addWidget(field_label)
            cell_layout.addWidget(field)
            params_grid.addLayout(cell_layout, row, col)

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
        capability_card = SettingsCard("能力与工具权限")
        capability_card.add_row(
            "技能调用",
            "在输入框用 / 点名技能，模型只能按需加载允许自主调用的技能",
            self.skills_check,
        )
        tools_holder = QtWidgets.QWidget()
        tools_vbox = QtWidgets.QVBoxLayout(tools_holder)
        tools_vbox.setContentsMargins(0, 0, 0, 0)
        tools_vbox.setSpacing(8)
        tools_label = QtWidgets.QLabel("已授权工具（离线 MCP 工具权限在保存时自动保留）")
        tools_label.setObjectName("vnagSettingsRowDesc")
        tools_vbox.addWidget(tools_label)
        tools_vbox.addWidget(self.tool_tree)
        capability_card.add_widget(tools_holder, margins=(16, 12, 16, 14))
        form_vbox.addWidget(capability_card)
        form_vbox.addStretch()

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_area.setWidget(form_container)
        return scroll_area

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

    def _iter_tool_tree(self) -> list[tuple[QtWidgets.QTreeWidgetItem, str]]:
        """按显示顺序收集整棵树节点。提前收集为列表，避免调用方提前退出时悬挂 Qt 迭代器。"""
        items: list[tuple[QtWidgets.QTreeWidgetItem, str]] = []
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while (item := iterator.value()) is not None:
            tool_name: str = str(item.data(0, QtCore.Qt.ItemDataRole.UserRole) or "")
            items.append((item, tool_name))
            iterator += 1
        return items

    def _capture_form_snapshot(self) -> tuple[Any, ...]:
        """捕获当前编辑表单状态快照，用于判断是否存在未保存修改。"""
        checked_tools: list[str] = []
        for item, tool_name in self._iter_tool_tree():
            if tool_name and item.checkState(0) == QtCore.Qt.CheckState.Checked:
                checked_tools.append(tool_name)

        # 工具勾选按名称排序比较，忽略显示顺序。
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

        def _create_group_item(
            parent: QtWidgets.QTreeWidget | QtWidgets.QTreeWidgetItem,
            label: str,
        ) -> QtWidgets.QTreeWidgetItem:
            group_item = QtWidgets.QTreeWidgetItem(parent, [label])
            group_item.setFlags(group_item.flags() | group_flags)
            group_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            return group_item

        def _create_tool_item(parent: QtWidgets.QTreeWidgetItem, tool_name: str) -> None:
            tool_item = QtWidgets.QTreeWidgetItem(parent, [tool_name])
            tool_item.setFlags(tool_item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            tool_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            tool_item.setData(0, QtCore.Qt.ItemDataRole.UserRole, tool_name)
            local = self.engine.get_local_tool(tool_name)
            if tool_name == "delegate":
                tool_item.setText(0, "delegate（只读咨询）")
            elif isinstance(local, AgentTool):
                access = "只读" if local.read_only else "按角色权限执行"
                tool_item.setText(0, f"{tool_name}（固定角色，{access}）")
                tool_item.setToolTip(0, local.description)

        local_tools: dict[str, ToolSchema] = self.engine.get_local_schemas()
        if local_tools:
            local_root = _create_group_item(self.tool_tree, "本地工具")
            for schema in sort_local_tool_schemas(local_tools):
                _create_tool_item(local_root, schema.name)

        mcp_tools: dict[str, ToolSchema] = self.engine.get_mcp_schemas()
        if mcp_tools:
            mcp_root = QtWidgets.QTreeWidgetItem(self.tool_tree, ["MCP工具"])
            for server, server_entries in group_mcp_tool_schemas(mcp_tools):
                server_item = _create_group_item(mcp_root, server)
                for _, schema in server_entries:
                    _create_tool_item(server_item, schema.name)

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

        for item, tool_name in self._iter_tool_tree():
            if not tool_name:
                continue

            if tool_name in profile.tools:
                item.setCheckState(0, QtCore.Qt.CheckState.Checked)
            else:
                item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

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

        for item, _ in self._iter_tool_tree():
            item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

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
        for item, tool_name in self._iter_tool_tree():
            if not tool_name:
                continue

            visible_tree_tools.add(tool_name)
            if item.checkState(0) == QtCore.Qt.CheckState.Checked:
                selected_tools.append(tool_name)

        # 只补回工具树中不可见的授权。可见但被用户取消勾选的工具必须保持未选中。
        source_for_hidden_tools: Profile | None = (
            self._template_profile if self._creating_new else self.profiles.get(name)
        )
        if source_for_hidden_tools is not None:
            for tool_name in source_for_hidden_tools.tools:
                if tool_name not in visible_tree_tools and tool_name not in selected_tools:
                    selected_tools.append(tool_name)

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
