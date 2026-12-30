"""设置窗口「工具与技能」分区：浏览本地工具、MCP 服务工具的 JSON Schema 与技能目录。"""


import json

from ...engine import AgentEngine
from ...object import ToolSchema
from ..qt import QtCore, QtGui, QtWidgets
from ..setting import load_ui_font_px
from ..style import COLOR_TEXT_SECONDARY, create_vector_icon
from .card import SettingsCard, create_page_header
from .tree import group_mcp_tool_schemas, sort_local_tool_schemas


class ToolBrowserPage(QtWidgets.QWidget):
    """工具与技能浏览页：顶部技能状态卡 + 单列层级工具树 + 等宽 Schema 详情。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化工具与技能浏览器并填充树状目录。"""
        super().__init__(parent)
        self._engine: AgentEngine = engine
        self._init_ui()

    def _init_ui(self) -> None:
        """构建页头、技能状态行、左侧单列工具树与右侧等宽 Schema 详情区。"""
        header = create_page_header("工具与技能", "浏览内置本地工具、已连接 MCP 服务工具定义与技能目录")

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
        self.reload_skills_button.setToolTip("重新扫描随包与用户技能目录（下一轮对话生效）")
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

        # 工具页汇总整个引擎，包含仅用户点名和仅模型可用的技能。
        has_skills = bool(self._engine.get_user_skills() or self._engine.get_skill_schema())
        self.skill_status_label.setText("技能目录已就绪" if has_skills else "暂无可用技能")

    def reload_skills(self) -> None:
        """重新加载技能目录，显示合并后成功加载的技能总数。"""
        names = self._engine.reload_skills()
        self.populate_tree()
        self._refresh_skill_hint(len(names))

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
