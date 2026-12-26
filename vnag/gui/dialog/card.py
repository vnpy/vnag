"""设置对话框复用基础组件：分组卡片、设置行、智能体卡片列表与滚动防误改拦截器。"""

from typing import Final

from ..qt import QtCore, QtGui, QtWidgets
from ..style import (
    COLOR_BORDER,
    COLOR_BORDER_STRONG,
    COLOR_CARD,
    COLOR_HOVER,
    COLOR_SELECTED_BG,
    COLOR_STATUS_UNREAD,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
)

# 智能体卡片自定义数据角色（与 UserRole 存放的 profile.name 不冲突）
ROLE_PROFILE_BUILTIN: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 1
ROLE_PROFILE_DEFAULT: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 2
ROLE_PROFILE_DESC: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 3
ROLE_PROFILE_TOOL_COUNT: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 4
ROLE_PROFILE_USE_SKILLS: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 5
ROLE_PROFILE_MAX_ITER: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole) + 6


class WheelGuardFilter(QtCore.QObject):
    """防止滚动区域内未聚焦的 SpinBox / ComboBox 在页面滚动时被滚轮误改数值。"""

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """拦截未获得焦点控件的滚轮事件，将滚动继续交由外层滚动区处理。"""
        if (
            event.type() == QtCore.QEvent.Type.Wheel
            and isinstance(watched, QtWidgets.QWidget)
            and not watched.hasFocus()
        ):
            event.ignore()
            return True
        return super().eventFilter(watched, event)


def install_scroll_wheel_guard(widget: QtWidgets.QWidget) -> WheelGuardFilter:
    """为数字框或下拉框挂载滚动防误改过滤器，并改为 StrongFocus 避免滑轮窃取焦点。"""
    widget.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    guard = WheelGuardFilter(widget)
    widget.installEventFilter(guard)
    return guard


def create_status_badge(text: str, variant: str = "muted") -> QtWidgets.QLabel:
    """创建紧凑状态徽标（variant: primary | success | warn | danger | muted）。"""
    label = QtWidgets.QLabel(text)
    label.setProperty("vnagBadge", variant)
    label.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Fixed,
        QtWidgets.QSizePolicy.Policy.Fixed,
    )
    return label


def create_page_header(
    title: str,
    subtitle: str = "",
) -> QtWidgets.QWidget:
    """创建设置页顶部标题与一句话副说明组合块。"""
    container = QtWidgets.QWidget()
    vbox = QtWidgets.QVBoxLayout(container)
    vbox.setContentsMargins(0, 0, 0, 0)
    vbox.setSpacing(4)

    title_label = QtWidgets.QLabel(title)
    title_label.setObjectName("vnagSettingsPageTitle")
    vbox.addWidget(title_label)

    if subtitle:
        sub_label = QtWidgets.QLabel(subtitle)
        sub_label.setObjectName("vnagSettingsSubTitle")
        sub_label.setWordWrap(True)
        vbox.addWidget(sub_label)

    return container


class SettingsRow(QtWidgets.QWidget):
    """单条设置行：左侧主标题与换行副说明，右侧对齐固定或紧凑控件。"""

    def __init__(
        self,
        title: str,
        description: str = "",
        control: QtWidgets.QWidget | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """初始化设置行并在右侧挂载目标控件。"""
        super().__init__(parent)

        text_vbox = QtWidgets.QVBoxLayout()
        text_vbox.setContentsMargins(0, 0, 0, 0)
        text_vbox.setSpacing(3)

        self.title_label: QtWidgets.QLabel = QtWidgets.QLabel(title)
        self.title_label.setObjectName("vnagSettingsRowTitle")
        text_vbox.addWidget(self.title_label)

        self.desc_label: QtWidgets.QLabel | None = None
        if description:
            desc_label = QtWidgets.QLabel(description)
            desc_label.setObjectName("vnagSettingsRowDesc")
            desc_label.setWordWrap(True)
            text_vbox.addWidget(desc_label)
            self.desc_label = desc_label

        hbox = QtWidgets.QHBoxLayout(self)
        hbox.setContentsMargins(16, 12, 16, 12)
        hbox.setSpacing(18)
        hbox.addLayout(text_vbox, 1)

        if control is not None:
            hbox.addWidget(control, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)


class SettingsCard(QtWidgets.QWidget):
    """分组卡片容器：卡片外部上方展示组标题，内部圆角卡自动以 1px 细线分隔各行。"""

    def __init__(
        self,
        group_title: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """初始化分组标题与圆角卡片框架。"""
        super().__init__(parent)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.group_label: QtWidgets.QLabel | None = None
        if group_title:
            label = QtWidgets.QLabel(group_title)
            label.setObjectName("vnagSettingsGroupTitle")
            root.addWidget(label)
            self.group_label = label

        self.card_frame: QtWidgets.QFrame = QtWidgets.QFrame()
        self.card_frame.setObjectName("vnagSettingsCard")
        self._card_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self.card_frame)
        self._card_layout.setContentsMargins(0, 0, 0, 0)
        self._card_layout.setSpacing(0)

        root.addWidget(self.card_frame)
        self._item_count: int = 0

    def _append_divider_if_needed(self) -> None:
        if self._item_count > 0:
            wrapper = QtWidgets.QWidget()
            wrapper_hbox = QtWidgets.QHBoxLayout(wrapper)
            wrapper_hbox.setContentsMargins(16, 0, 16, 0)
            wrapper_hbox.setSpacing(0)
            line = QtWidgets.QFrame()
            line.setObjectName("vnagSettingsRowDivider")
            wrapper_hbox.addWidget(line)
            self._card_layout.addWidget(wrapper)

    def add_row(
        self,
        title: str,
        description: str = "",
        control: QtWidgets.QWidget | None = None,
    ) -> SettingsRow:
        """向卡片追加一条标准左右分布设置行，并自动插入行间细线。"""
        self._append_divider_if_needed()
        row = SettingsRow(title, description, control, self.card_frame)
        self._card_layout.addWidget(row)
        self._item_count += 1
        return row

    def add_widget(
        self,
        widget: QtWidgets.QWidget,
        *,
        margins: tuple[int, int, int, int] = (16, 12, 16, 12),
        with_divider: bool = True,
    ) -> None:
        """向卡片追加自定义内嵌块（如项目列表或快捷键表）。"""
        if with_divider:
            self._append_divider_if_needed()
        holder = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(holder)
        vbox.setContentsMargins(*margins)
        vbox.setSpacing(0)
        vbox.addWidget(widget)
        self._card_layout.addWidget(holder)
        self._item_count += 1


class ProfileCardDelegate(QtWidgets.QStyledItemDelegate):
    """智能体双列卡片自绘委托（名称 + 徽章 + 自动换行简介 + 底部能力摘要与操作提示）。"""

    def __init__(self, list_widget: "ProfileCardListWidget") -> None:
        """绑定所属卡片列表控件以读取悬停行与动态卡片尺寸。"""
        super().__init__(list_widget)
        self._list_widget: ProfileCardListWidget = list_widget

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        """返回当前网格布局计算出的单张卡片尺寸。"""
        return self._list_widget.card_size()

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """绘制单张智能体卡片（底色描边、标题徽章、自动换行简介与底部能力摘要）。"""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect: QtCore.QRect = option.rect.adjusted(0, 0, -10, -10)
        card_rect = QtCore.QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5)

        is_selected: bool = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        is_hovered: bool = index.row() == self._list_widget.hovered_row
        is_builtin: bool = bool(index.data(ROLE_PROFILE_BUILTIN))
        is_default: bool = bool(index.data(ROLE_PROFILE_DEFAULT))

        # 卡片底色与描边（选中或当前默认微亮边框，悬浮柔和提亮）
        if is_selected:
            bg_color = COLOR_SELECTED_BG
            border_color = QtGui.QColor(COLOR_BORDER_STRONG)
        elif is_hovered:
            bg_color = COLOR_HOVER
            border_color = QtGui.QColor(COLOR_BORDER_STRONG)
        else:
            bg_color = COLOR_CARD
            border_color = (
                QtGui.QColor(86, 134, 254, 150)
                if is_default
                else QtGui.QColor(COLOR_BORDER)
            )

        painter.setBrush(QtGui.QColor(bg_color))
        painter.setPen(QtGui.QPen(border_color, 1.0))
        painter.drawRoundedRect(card_rect, 12.0, 12.0)

        base_px: int = option.font.pixelSize()
        if base_px <= 0:
            base_px = 15
        base_px = max(12, min(20, base_px))

        inner_left: int = rect.left() + 16
        inner_right: int = rect.right() - 16
        inner_w: int = max(80, inner_right - inner_left)

        # 1. 顶部行：智能体名称 + 徽章（当前默认 / 内置 / 自定义）
        title_font = QtGui.QFont(option.font)
        title_font.setPixelSize(base_px)
        title_font.setWeight(QtGui.QFont.Weight.DemiBold)
        title_metrics = QtGui.QFontMetrics(title_font)

        badge_font = QtGui.QFont(option.font)
        badge_font.setPixelSize(max(11, base_px - 4))
        badge_font.setWeight(QtGui.QFont.Weight.Medium)
        badge_metrics = QtGui.QFontMetrics(badge_font)

        badges: list[tuple[str, str, str]] = []
        if is_default:
            badges.append(("默认", "#93B4FF", "rgba(86, 134, 254, 0.18)"))
        if is_builtin:
            badges.append(("内置", COLOR_TEXT_SECONDARY, "rgba(255, 255, 255, 0.07)"))
        else:
            badges.append(("自定义", COLOR_STATUS_UNREAD, "rgba(61, 214, 140, 0.14)"))

        # 先从右侧排布徽章，避免挤压长名称
        badge_x: int = inner_right
        title_y: int = rect.top() + 14
        title_h: int = max(22, base_px + 7)
        for b_text, b_fg, b_bg in reversed(badges):
            bw: int = badge_metrics.horizontalAdvance(b_text) + 14
            bh: int = 20
            badge_x -= bw
            b_rect = QtCore.QRectF(badge_x, title_y + (title_h - bh) / 2.0, bw, bh)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            if b_bg.startswith("rgba("):
                parts = [float(p.strip()) for p in b_bg[5:-1].split(",")]
                painter.setBrush(
                    QtGui.QColor(int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3] * 255))
                )
            else:
                painter.setBrush(QtGui.QColor(b_bg))
            painter.drawRoundedRect(b_rect, 6.0, 6.0)
            painter.setFont(badge_font)
            painter.setPen(QtGui.QColor(b_fg))
            painter.drawText(b_rect, QtCore.Qt.AlignmentFlag.AlignCenter, b_text)
            badge_x -= 6

        name: str = str(index.data(QtCore.Qt.ItemDataRole.DisplayRole) or "未命名")
        name_max_w: int = max(40, badge_x - inner_left - 4)
        painter.setFont(title_font)
        painter.setPen(QtGui.QColor(COLOR_TEXT_PRIMARY))
        painter.drawText(
            QtCore.QRect(inner_left, title_y, name_max_w, title_h),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            title_metrics.elidedText(name, QtCore.Qt.TextElideMode.ElideRight, name_max_w),
        )

        # 2. 中部两行简介
        desc: str = str(index.data(ROLE_PROFILE_DESC) or "").strip() or "自定义智能体配置"
        desc_font = QtGui.QFont(option.font)
        desc_font.setPixelSize(max(12, base_px - 2))
        painter.setFont(desc_font)
        painter.setPen(QtGui.QColor(COLOR_TEXT_SECONDARY))
        footer_top: int = rect.bottom() - 36
        desc_top: int = title_y + title_h + 6
        desc_h: int = max(24, footer_top - desc_top - 8)
        painter.drawText(
            QtCore.QRect(inner_left, desc_top, inner_w, desc_h),
            int(
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignTop
                | QtCore.Qt.TextFlag.TextWordWrap
            ),
            desc,
        )

        # 3. 底部细分隔线 + 能力摘要与操作提示
        painter.setPen(QtGui.QPen(QtGui.QColor(COLOR_BORDER), 1.0))
        painter.drawLine(inner_left, footer_top, inner_right, footer_top)

        meta_font = QtGui.QFont(option.font)
        meta_font.setPixelSize(max(11, base_px - 3))
        meta_metrics = QtGui.QFontMetrics(meta_font)
        painter.setFont(meta_font)

        tool_count: int = int(index.data(ROLE_PROFILE_TOOL_COUNT) or 0)
        use_skills: bool = bool(index.data(ROLE_PROFILE_USE_SKILLS))
        meta_text: str = f"{tool_count} 个工具 · {'技能已开启' if use_skills else '未开启技能'}"

        action_text: str = "查看 / 复制 ›" if is_builtin else "编辑 ›"
        action_w: int = meta_metrics.horizontalAdvance(action_text) + 4
        footer_h: int = rect.bottom() - footer_top - 4

        painter.setPen(
            QtGui.QColor(COLOR_TEXT_PRIMARY if is_hovered or is_selected else COLOR_TEXT_MUTED)
        )
        painter.drawText(
            QtCore.QRect(inner_right - action_w, footer_top + 2, action_w, footer_h),
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            action_text,
        )

        meta_w: int = max(40, inner_w - action_w - 8)
        painter.setPen(QtGui.QColor(COLOR_TEXT_MUTED))
        painter.drawText(
            QtCore.QRect(inner_left, footer_top + 2, meta_w, footer_h),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            meta_metrics.elidedText(meta_text, QtCore.Qt.TextElideMode.ElideRight, meta_w),
        )

        painter.restore()


class ProfileCardListWidget(QtWidgets.QListWidget):
    """响应式双列/单列智能体卡片列表（继承 QListWidget，保留全部既有列表契约）。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化图标模式卡片网格、悬停追踪与自绘卡片委托。"""
        super().__init__(parent)
        self.setObjectName("vnagProfileCardList")
        self.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.setMovement(QtWidgets.QListView.Movement.Static)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

        self._hovered_row: int = -1
        self._card_w: int = 330
        self._card_h: int = 148
        self.setItemDelegate(ProfileCardDelegate(self))

    @property
    def hovered_row(self) -> int:
        """返回当前鼠标悬停卡片行号（无悬停时为 -1）。"""
        return self._hovered_row

    def card_size(self) -> QtCore.QSize:
        """返回含间距槽位的单卡片网格尺寸。"""
        return QtCore.QSize(self._card_w, self._card_h)

    def sync_grid_geometry(self) -> None:
        """根据视口宽度自动切换双列（>= 520px）或单列卡片网格并刷新项尺寸。"""
        vp = self.viewport()
        vp_w: int = vp.width() if vp is not None else 660
        # QListView 在 IconMode + ScrollBarAsNeeded 下会为未显示的纵向滚动条预留 PM_ScrollBarExtent
        sb_reserve: int = 0
        vsb = self.verticalScrollBar()
        if vsb is None or not vsb.isVisible():
            style = self.style()
            sb_reserve = (
                style.pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent)
                if style is not None
                else 14
            )
        usable_w: int = max(260, vp_w - sb_reserve - 2)
        cols: int = 2 if usable_w >= 520 else 1
        card_w: int = max(240, usable_w // cols)
        base_px: int = self.font().pixelSize()
        card_h: int = max(142, (base_px if base_px > 0 else 15) * 9 + 14)

        if card_w != self._card_w or card_h != self._card_h:
            self._card_w = card_w
            self._card_h = card_h
            size = QtCore.QSize(card_w, card_h)
            self.setGridSize(size)
            for idx in range(self.count()):
                item = self.item(idx)
                if item is not None:
                    item.setSizeHint(size)
            self.doItemsLayout()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """首次展示或切回总览视图时同步双列网格几何。"""
        super().showEvent(event)
        self.sync_grid_geometry()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """窗口缩放时按视口宽度自适应切换双列或单列卡片尺寸。"""
        super().resizeEvent(event)
        self.sync_grid_geometry()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """追踪鼠标悬停卡片行号并触发视口重绘。"""
        item = self.itemAt(event.position().toPoint())
        new_row: int = self.row(item) if item is not None else -1
        if new_row != self._hovered_row:
            self._hovered_row = new_row
            vp = self.viewport()
            if vp is not None:
                vp.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """鼠标离开卡片列表时清除悬停高亮状态。"""
        if self._hovered_row != -1:
            self._hovered_row = -1
            vp = self.viewport()
            if vp is not None:
                vp.update()
        super().leaveEvent(event)
