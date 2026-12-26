"""PySide6 可折叠现代侧边栏（等待 / 运行 / 收尾三折叠区 ↔ 56px 折叠图标轨）。"""

from contextlib import suppress
from pathlib import Path
import time
from typing import Final

from ..object import SessionMeta
from ..utility import WORKING_DIR
from .qt import QtCore, QtGui, QtWidgets
from .setting import (
    DEFAULT_UI_FONT_PX,
    MAX_SIDEBAR_WIDTH,
    MAX_UI_FONT_PX,
    MIN_SIDEBAR_WIDTH,
    MIN_UI_FONT_PX,
    load_collapsed_sections,
    save_collapsed_sections,
)
from .style import (
    COLOR_ACCENT,
    COLOR_ELEVATED,
    COLOR_HOVER,
    COLOR_SELECTED_BG,
    COLOR_STATUS_ASKING,
    COLOR_STATUS_SETTLED,
    COLOR_STATUS_UNREAD,
    COLOR_STATUS_WORKING,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    create_vector_icon,
    paint_vector_glyph,
)

# 侧边栏折叠图标轨固定宽度
SIDEBAR_COLLAPSED_WIDTH: Final[int] = 56

# 列表项自定义数据角色
ROLE_SESSION_ID: Final[int] = int(QtCore.Qt.ItemDataRole.UserRole)
ROLE_ROW_KIND: Final[int] = ROLE_SESSION_ID + 1
ROLE_PROJECT_PATH: Final[int] = ROLE_SESSION_ID + 2
ROLE_PROJECT_NAME: Final[int] = ROLE_SESSION_ID + 3
ROLE_PROFILE_NAME: Final[int] = ROLE_SESSION_ID + 4
ROLE_STATUS: Final[int] = ROLE_SESSION_ID + 5
ROLE_IS_UNREAD: Final[int] = ROLE_SESSION_ID + 6
ROLE_IS_SETTLED: Final[int] = ROLE_SESSION_ID + 7
ROLE_SEARCH_HAYSTACK: Final[int] = ROLE_SESSION_ID + 8
ROLE_SECTION_KEY: Final[int] = ROLE_SESSION_ID + 9
ROLE_SECTION_COLLAPSED: Final[int] = ROLE_SESSION_ID + 10
ROLE_SECTION_COUNT: Final[int] = ROLE_SESSION_ID + 11
ROLE_UPDATED_AT_NS: Final[int] = ROLE_SESSION_ID + 12

ROW_KIND_SECTION: Final[str] = "section"
ROW_KIND_SESSION: Final[str] = "session"

SECTION_RUNNING: Final[str] = "running"
SECTION_WAITING: Final[str] = "waiting"
SECTION_SETTLED: Final[str] = "settled"

SECTION_ORDER: Final[tuple[str, ...]] = (
    SECTION_WAITING,
    SECTION_RUNNING,
    SECTION_SETTLED,
)
SECTION_LABELS: Final[dict[str, str]] = {
    SECTION_RUNNING: "运行",
    SECTION_WAITING: "等待",
    SECTION_SETTLED: "收尾",
}

PROJECT_BROWSE_SENTINEL: Final[str] = "__vnag_browse_project__"


def project_display_name(cwd: str) -> str:
    """将项目工作目录绝对路径格式化为简短易读目录名。"""
    cleaned: str = cwd.strip()
    if not cleaned:
        return "默认工作区"
    path = Path(cleaned)
    return path.name or cleaned


def format_relative_time(mtime_ns: int, *, now_ns: int | None = None) -> str:
    """将会话最近保存时间戳（纳秒）格式化为紧凑中文相对时间。"""
    if mtime_ns <= 0:
        return ""
    ref_ns: int = time.time_ns() if now_ns is None else now_ns
    diff_sec: int = max(0, (ref_ns - mtime_ns) // 1_000_000_000)
    if diff_sec < 60:
        return "刚刚"
    diff_min: int = diff_sec // 60
    if diff_min < 60:
        return f"{diff_min} 分钟前"
    diff_hour: int = diff_min // 60
    if diff_hour < 24:
        return f"{diff_hour} 小时前"
    diff_day: int = diff_hour // 24
    if diff_day == 1:
        return "昨天"
    if diff_day < 30:
        return f"{diff_day} 天前"
    diff_month: int = diff_day // 30
    if diff_month < 12:
        return f"{diff_month} 个月前"
    return f"{diff_day // 365} 年前"


def row_action_rects(item_rect: QtCore.QRect) -> tuple[QtCore.QRect, QtCore.QRect]:
    """
    计算会话卡片右侧悬浮快捷按钮（收尾/取消收尾、更多）的共享矩形。

    Delegate 绘制与鼠标命中测试共用本函数，确保高 DPI 下绘制与点击完全一致。
    """
    btn_size: int = 28
    right_margin: int = 8
    gap: int = 4
    y: int = item_rect.top() + (item_rect.height() - btn_size) // 2
    more_rect = QtCore.QRect(item_rect.right() - right_margin - btn_size + 1, y, btn_size, btn_size)
    settle_rect = QtCore.QRect(more_rect.left() - gap - btn_size, y, btn_size, btn_size)
    return settle_rect, more_rect


class _RailBadgeButton(QtWidgets.QToolButton):
    """支持右上角状态提示点的图标轨展开按钮。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化不带聚合状态圆点的图标轨按钮。"""
        super().__init__(parent)
        self._badge_color: str = ""

    def set_badge_color(self, color: str) -> None:
        """设置右上角聚合状态圆点颜色（空串表示隐藏）。"""
        if self._badge_color != color:
            self._badge_color = color
            self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """绘制按钮本体后在右上角叠加聚合状态指示圆点。"""
        super().paintEvent(event)
        if not self._badge_color:
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(self._badge_color))
        painter.drawEllipse(QtCore.QRectF(self.width() - 11.5, 5.5, 7.0, 7.0))
        painter.end()


class SessionItemDelegate(QtWidgets.QStyledItemDelegate):
    """自绘「等待 / 运行 / 收尾」折叠分区头与双行会话卡片（含项目标识与悬浮快捷操作）。"""

    def __init__(self, list_widget: "SessionListWidget") -> None:
        """绑定所属会话列表控件以读取悬停行与操作按钮状态。"""
        super().__init__(list_widget)
        self._list_widget: SessionListWidget = list_widget

    @staticmethod
    def _base_px(option: QtWidgets.QStyleOptionViewItem) -> int:
        px: int = option.font.pixelSize()
        return max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, px)) if px > 0 else DEFAULT_UI_FONT_PX

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        """按当前像素字号动态计算分区标题行或双行会话卡片的高度。"""
        base_px: int = self._base_px(option)
        kind: str = str(index.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
        if kind == ROW_KIND_SECTION:
            height: int = max(34, base_px * 2 + 8)
        else:
            height = max(48, base_px * 3 + 11)
        return QtCore.QSize(option.rect.width(), height)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """按行类型分派绘制状态分区标题行或双行会话卡片。"""
        kind: str = str(index.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
        if kind == ROW_KIND_SECTION:
            self._paint_section_header(painter, option, index)
        else:
            self._paint_session_row(painter, option, index)

    def _paint_section_header(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """绘制状态折叠分区标题行（箭头 + 状态点/勾 + 标题 + 计数胶囊）。"""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect: QtCore.QRect = option.rect
        row: int = index.row()
        is_hovered: bool = row == self._list_widget.hovered_row

        if is_hovered:
            bg_rect = QtCore.QRectF(rect.adjusted(2, 3, -2, -3))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_HOVER))
            painter.drawRoundedRect(bg_rect, 7.0, 7.0)

        section_key: str = str(index.data(ROLE_SECTION_KEY) or SECTION_WAITING)
        collapsed: bool = bool(index.data(ROLE_SECTION_COLLAPSED))
        count: int = int(index.data(ROLE_SECTION_COUNT) or 0)
        label: str = SECTION_LABELS.get(section_key, section_key)

        cy: int = rect.top() + rect.height() // 2

        # 折叠箭头
        chevron_rect = QtCore.QRect(rect.left() + 8, cy - 8, 16, 16)
        paint_vector_glyph(
            painter,
            "chevron_right" if collapsed else "chevron_down",
            chevron_rect,
            color=COLOR_TEXT_SECONDARY if is_hovered else COLOR_TEXT_MUTED,
            stroke_width=1.6,
        )

        # 分区语义色标
        indicator_x: float = float(chevron_rect.right() + 7)
        if section_key == SECTION_RUNNING:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_STATUS_WORKING))
            painter.drawEllipse(QtCore.QRectF(indicator_x, cy - 4.0, 8.0, 8.0))
        elif section_key == SECTION_WAITING:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_STATUS_UNREAD))
            painter.drawEllipse(QtCore.QRectF(indicator_x, cy - 4.0, 8.0, 8.0))
        else:
            check_rect = QtCore.QRectF(indicator_x - 2.0, cy - 6.0, 12.0, 12.0)
            paint_vector_glyph(
                painter,
                "check",
                check_rect,
                color=COLOR_STATUS_SETTLED,
                stroke_width=1.6,
            )

        # 右侧静默计数文本（克制无厚胶囊，不与会话状态点抢焦点）
        base_px: int = self._base_px(option)
        count_font = QtGui.QFont(option.font)
        count_font.setPixelSize(max(11, base_px - 4))
        count_font.setWeight(QtGui.QFont.Weight.Normal)
        painter.setFont(count_font)
        count_text: str = str(count) if count <= 99 else "99+"
        count_metrics = QtGui.QFontMetrics(count_font)
        count_w: int = max(18, count_metrics.horizontalAdvance(count_text) + 6)
        count_rect = QtCore.QRect(
            rect.right() - count_w - 10,
            rect.top(),
            count_w,
            rect.height(),
        )
        painter.setPen(QtGui.QColor(COLOR_TEXT_MUTED))
        painter.drawText(
            count_rect,
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            count_text,
        )

        # 分区名称（12px 克制次要色，低于会话标题层级）
        title_font = QtGui.QFont(option.font)
        title_font.setPixelSize(max(11, base_px - 3))
        title_font.setWeight(QtGui.QFont.Weight.Medium)
        painter.setFont(title_font)
        title_left: int = int(indicator_x) + 14
        title_width: int = max(24, count_rect.left() - title_left - 8)
        painter.setPen(
            QtGui.QColor(COLOR_TEXT_PRIMARY if is_hovered else COLOR_TEXT_SECONDARY)
        )
        painter.drawText(
            QtCore.QRect(title_left, rect.top(), title_width, rect.height()),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            label,
        )

        painter.restore()

    def _paint_session_row(  # noqa: C901
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """绘制双行会话卡片（第 1 行标题、第 2 行「项目名 · 智能体」+ 状态标记与悬浮快捷操作）。"""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect: QtCore.QRect = option.rect
        card_rect = QtCore.QRectF(rect.adjusted(6, 2, -4, -2))
        row: int = index.row()

        is_selected: bool = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        has_focus: bool = bool(option.state & QtWidgets.QStyle.StateFlag.State_HasFocus)
        is_hovered: bool = row == self._list_widget.hovered_row
        status: str = str(index.data(ROLE_STATUS) or "idle")
        is_unread: bool = bool(index.data(ROLE_IS_UNREAD))
        is_settled: bool = bool(index.data(ROLE_IS_SETTLED))

        # 卡片背景：选中用克制中性灰底，键盘聚焦补 1px 蓝色焦点环
        if is_selected:
            painter.setBrush(QtGui.QColor(COLOR_SELECTED_BG))
            if has_focus:
                painter.setPen(QtGui.QPen(QtGui.QColor(COLOR_ACCENT), 1.0))
            else:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawRoundedRect(card_rect, 8.0, 8.0)
        elif is_hovered:
            painter.setBrush(QtGui.QColor(COLOR_HOVER))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawRoundedRect(card_rect, 8.0, 8.0)
        elif has_focus:
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(COLOR_ACCENT), 1.0))
            painter.drawRoundedRect(card_rect, 8.0, 8.0)

        # 固定左侧状态槽位，确保全部会话标题严格垂直左对齐
        dot_x: float = card_rect.left() + 10.0
        dot_y: float = card_rect.top() + 14.0
        text_left: int = int(card_rect.left()) + 24

        if status == "asking":
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_STATUS_ASKING))
            painter.drawEllipse(QtCore.QRectF(dot_x, dot_y, 7.5, 7.5))
        elif status == "working":
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_STATUS_WORKING))
            painter.drawEllipse(QtCore.QRectF(dot_x, dot_y, 7.5, 7.5))
        elif is_unread:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(COLOR_STATUS_UNREAD))
            painter.drawEllipse(QtCore.QRectF(dot_x, dot_y, 7.5, 7.5))
        elif is_settled:
            check_rect = QtCore.QRectF(dot_x - 2.0, dot_y - 2.0, 11.5, 11.5)
            paint_vector_glyph(
                painter,
                "check",
                check_rect,
                color=COLOR_STATUS_SETTLED,
                stroke_width=1.5,
            )

        show_actions: bool = is_hovered or has_focus
        settle_rect, more_rect = row_action_rects(rect)
        right_limit: int = settle_rect.left() - 6 if show_actions else int(card_rect.right()) - 10

        # 第一行：会话标题（仅选中/未读/运行/等待回答提重提亮，空闲历史降为常规字重）
        base_px: int = self._base_px(option)
        title_px: int = max(12, base_px - 1)
        sub_px: int = max(11, base_px - 3)
        title_h: int = max(18, title_px + 6)
        sub_h: int = max(16, sub_px + 5)
        top_pad: int = max(5, (int(card_rect.height()) - title_h - sub_h - 2) // 2)

        is_emphasized: bool = is_selected or is_unread or status in ("working", "asking")
        title: str = str(index.data(QtCore.Qt.ItemDataRole.DisplayRole) or "未命名会话")
        title_font = QtGui.QFont(option.font)
        title_font.setPixelSize(title_px)
        title_font.setWeight(
            QtGui.QFont.Weight.DemiBold if is_emphasized else QtGui.QFont.Weight.Normal
        )
        painter.setFont(title_font)

        if is_settled and not is_selected:
            title_color: str = COLOR_TEXT_MUTED
        elif is_emphasized or is_hovered:
            title_color = COLOR_TEXT_PRIMARY
        else:
            title_color = COLOR_TEXT_SECONDARY
        painter.setPen(QtGui.QColor(title_color))
        title_metrics = QtGui.QFontMetrics(title_font)
        title_width: int = max(24, right_limit - text_left)
        elided_title: str = title_metrics.elidedText(
            title,
            QtCore.Qt.TextElideMode.ElideRight,
            title_width,
        )
        title_rect = QtCore.QRect(text_left, int(card_rect.top()) + top_pad, title_width, title_h)
        painter.drawText(
            title_rect,
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            elided_title,
        )

        # 第二行：项目名 · 智能体 + 右侧琥珀色「等待回答」或相对时间
        project_name: str = str(index.data(ROLE_PROJECT_NAME) or "默认工作区")
        profile_name: str = str(index.data(ROLE_PROFILE_NAME) or "")
        sub_text: str = f"{project_name} · {profile_name}" if profile_name else project_name

        sub_font = QtGui.QFont(option.font)
        sub_font.setPixelSize(sub_px)
        painter.setFont(sub_font)
        sub_metrics = QtGui.QFontMetrics(sub_font)

        sub_top: int = title_rect.bottom() + 2
        sub_right: int = right_limit
        if not show_actions:
            if status == "asking":
                badge_text: str = "等待回答"
                badge_w: int = sub_metrics.horizontalAdvance(badge_text) + 4
                badge_rect = QtCore.QRect(sub_right - badge_w, sub_top, badge_w, sub_h)
                painter.setPen(QtGui.QColor(COLOR_STATUS_ASKING))
                painter.drawText(
                    badge_rect,
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    badge_text,
                )
                sub_right = badge_rect.left() - 6
            else:
                updated_ns: int = int(index.data(ROLE_UPDATED_AT_NS) or 0)
                rel_time: str = format_relative_time(updated_ns)
                if rel_time:
                    time_font = QtGui.QFont(option.font)
                    time_font.setPixelSize(max(10, sub_px - 1))
                    time_metrics = QtGui.QFontMetrics(time_font)
                    time_w: int = time_metrics.horizontalAdvance(rel_time) + 4
                    time_rect = QtCore.QRect(sub_right - time_w, sub_top, time_w, sub_h)
                    painter.setFont(time_font)
                    painter.setPen(QtGui.QColor(COLOR_TEXT_MUTED))
                    painter.drawText(
                        time_rect,
                        QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                        rel_time,
                    )
                    painter.setFont(sub_font)
                    sub_right = time_rect.left() - 6

        sub_width: int = max(20, sub_right - text_left)
        elided_sub: str = sub_metrics.elidedText(
            sub_text,
            QtCore.Qt.TextElideMode.ElideRight,
            sub_width,
        )
        painter.setPen(QtGui.QColor(COLOR_TEXT_MUTED))
        sub_rect = QtCore.QRect(text_left, sub_top, sub_width, sub_h)
        painter.drawText(
            sub_rect,
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            elided_sub,
        )

        # 悬停或键盘聚焦时绘制行内快捷操作图标（收尾/恢复 与 更多）
        if show_actions:
            hovered_action = self._list_widget.hovered_action
            for action_key, btn_rect, icon_name in (
                ("settle", settle_rect, "undo" if is_settled else "check"),
                ("more", more_rect, "more"),
            ):
                if hovered_action == (row, action_key):
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(QtGui.QColor(COLOR_ELEVATED))
                    painter.drawRoundedRect(QtCore.QRectF(btn_rect), 6.0, 6.0)
                    icon_color = COLOR_TEXT_PRIMARY
                else:
                    icon_color = COLOR_TEXT_SECONDARY
                paint_vector_glyph(painter, icon_name, btn_rect, color=icon_color, stroke_width=1.6)

        painter.restore()


class SessionListWidget(QtWidgets.QListWidget):
    """支持「等待 / 运行 / 收尾」垂直折叠分区与会话卡片悬浮快捷操作的自定义 QListWidget。"""

    settle_toggled: QtCore.Signal = QtCore.Signal(str)
    more_requested: QtCore.Signal = QtCore.Signal(str, QtCore.QPoint)
    section_toggled: QtCore.Signal = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化支持悬停追踪、逐像素滚动与自定义卡片委托的会话列表。"""
        super().__init__(parent)
        self.setObjectName("vnagSessionList")
        self.setMouseTracking(True)
        self.setUniformItemSizes(False)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSpacing(1)

        self._hovered_row: int = -1
        self._hovered_action: tuple[int, str] | None = None
        self.setItemDelegate(SessionItemDelegate(self))

    @property
    def hovered_row(self) -> int:
        """返回当前鼠标悬停的行号（无悬停时为 -1）。"""
        return self._hovered_row

    @property
    def hovered_action(self) -> tuple[int, str] | None:
        """返回当前鼠标悬停的行内按钮标识 `(row, action_key)`。"""
        return self._hovered_action

    def hit_test_action(self, pos: QtCore.QPoint) -> tuple[str, str] | None:
        """
        检测视口坐标是否命中会话行悬浮操作图标。

        命中时返回 `(session_id, "settle" | "more")`；否则返回 None。
        """
        item: QtWidgets.QListWidgetItem | None = self.itemAt(pos)
        if item is None or item.isHidden():
            return None

        kind: str = str(item.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
        if kind != ROW_KIND_SESSION:
            return None

        session_id: str = str(item.data(ROLE_SESSION_ID) or "")
        if not session_id:
            return None

        item_rect: QtCore.QRect = self.visualItemRect(item)
        settle_rect, more_rect = row_action_rects(item_rect)
        if settle_rect.contains(pos):
            return session_id, "settle"
        if more_rect.contains(pos):
            return session_id, "more"
        return None

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """追踪鼠标悬停行与悬浮按钮命中态并刷新上下文提示文案。"""
        pos: QtCore.QPoint = event.position().toPoint()
        item: QtWidgets.QListWidgetItem | None = self.itemAt(pos)
        new_row: int = self.row(item) if item is not None and not item.isHidden() else -1
        new_action: tuple[int, str] | None = None

        if new_row >= 0 and item is not None:
            hit = self.hit_test_action(pos)
            if hit is not None:
                new_action = (new_row, hit[1])
                if hit[1] == "settle":
                    is_settled = bool(item.data(ROLE_IS_SETTLED))
                    self.setToolTip("取消收尾（恢复等待）" if is_settled else "标记收尾")
                else:
                    self.setToolTip("更多会话操作")
            else:
                kind: str = str(item.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
                if kind == ROW_KIND_SECTION:
                    sec_key: str = str(item.data(ROLE_SECTION_KEY) or "")
                    sec_count: int = int(item.data(ROLE_SECTION_COUNT) or 0)
                    sec_label: str = SECTION_LABELS.get(sec_key, sec_key)
                    self.setToolTip(f"{sec_label}：{sec_count} 个会话（点击折叠/展开）")
                else:
                    proj_path: str = str(item.data(ROLE_PROJECT_PATH) or "")
                    self.setToolTip(proj_path or "默认工作区")
        else:
            self.setToolTip("")

        if new_row != self._hovered_row or new_action != self._hovered_action:
            self._hovered_row = new_row
            self._hovered_action = new_action
            self.viewport().update()

        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """鼠标移出列表时清除悬停行高亮与按钮提示。"""
        if self._hovered_row != -1 or self._hovered_action is not None:
            self._hovered_row = -1
            self._hovered_action = None
            self.setToolTip("")
            self.viewport().update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """优先拦截分区标题折叠与会话行悬浮快捷按钮点击，避免误切当前会话。"""
        pos: QtCore.QPoint = event.position().toPoint()
        item: QtWidgets.QListWidgetItem | None = self.itemAt(pos)

        if event.button() == QtCore.Qt.MouseButton.LeftButton and item is not None and not item.isHidden():
            kind: str = str(item.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
            if kind == ROW_KIND_SECTION:
                sec_key: str = str(item.data(ROLE_SECTION_KEY) or "")
                if sec_key:
                    self.section_toggled.emit(sec_key)
                event.accept()
                return

            hit = self.hit_test_action(pos)
            if hit is not None:
                target_id, action = hit
                if action == "settle":
                    self.settle_toggled.emit(target_id)
                else:
                    self.more_requested.emit(target_id, self.viewport().mapToGlobal(pos))
                event.accept()
                return

        super().mousePressEvent(event)


class SidebarWidget(QtWidgets.QWidget):
    """可折叠现代侧边栏（等待 / 运行 / 收尾三折叠区 + 新建项目选择 ↔ 56px 图标轨）。"""

    new_session_requested: QtCore.Signal = QtCore.Signal()
    project_selected: QtCore.Signal = QtCore.Signal(str)
    collapsed_changed: QtCore.Signal = QtCore.Signal(bool)
    settings_requested: QtCore.Signal = QtCore.Signal(str)
    about_requested: QtCore.Signal = QtCore.Signal()
    website_requested: QtCore.Signal = QtCore.Signal()
    quit_requested: QtCore.Signal = QtCore.Signal()
    settle_toggled: QtCore.Signal = QtCore.Signal(str)
    session_more_requested: QtCore.Signal = QtCore.Signal(str, QtCore.QPoint)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化可折叠侧边栏状态、搜索防抖定时器、相对时间刷新器与双态界面。"""
        super().__init__(parent)
        self.setObjectName("vnagSidebar")

        self._collapsed: bool = False
        self._saved_projects: list[str] = []
        self._selected_project: str = str(WORKING_DIR)
        self._collapsed_sections: set[str] = set(load_collapsed_sections())
        self._latest_metas: list[SessionMeta] = []
        self._latest_mtimes_ns: dict[str, int] = {}
        self._latest_current_id: str = ""
        self._latest_working_ids: set[str] = set()
        self._latest_asking_ids: set[str] = set()
        self._latest_unread_ids: set[str] = set()
        self._latest_settled_ids: set[str] = set()

        # 120ms 搜索防抖定时器，确保高频输入纯内存平滑过滤
        self._search_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(self.apply_filters)

        # 60s 轻量刷新相对时间显示（仅触发重绘，零磁盘读取）
        self._reltime_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._reltime_timer.setInterval(60_000)
        self._reltime_timer.timeout.connect(self._refresh_relative_times)

        self._init_ui()
        self.set_collapsed(False, emit_signal=False)
        self._reltime_timer.start()

    def _init_ui(self) -> None:
        self.stack: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()
        self._expanded_panel: QtWidgets.QWidget = self._build_expanded_panel()
        self._rail_panel: QtWidgets.QWidget = self._build_icon_rail()

        self.stack.addWidget(self._expanded_panel)
        self.stack.addWidget(self._rail_panel)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.stack)

    def _build_brand_bar(self) -> QtWidgets.QHBoxLayout:
        """Row 1（46px）：品牌标题 + 侧边栏折叠按钮。"""
        brand_label = QtWidgets.QLabel("VeighNa Agent")
        brand_label.setObjectName("vnagBrandTitle")

        self.collapse_button: QtWidgets.QToolButton = QtWidgets.QToolButton()
        self.collapse_button.setProperty("vnagIconButton", True)
        self.collapse_button.setIcon(
            create_vector_icon("sidebar_toggle", color=COLOR_TEXT_SECONDARY, size=17)
        )
        self.collapse_button.setIconSize(QtCore.QSize(17, 17))
        self.collapse_button.setFixedSize(32, 32)
        self.collapse_button.setToolTip("折叠侧边栏 (Ctrl+B)")
        self.collapse_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.collapse_button.clicked.connect(lambda: self.set_collapsed(True))

        top_bar = QtWidgets.QHBoxLayout()
        top_bar.setContentsMargins(12, 8, 8, 4)
        top_bar.setSpacing(2)
        top_bar.addWidget(brand_label)
        top_bar.addStretch()
        top_bar.addWidget(self.collapse_button)
        return top_bar

    def _build_search_and_context_box(self) -> QtWidgets.QVBoxLayout:
        """Row 2–3（~82px）：搜索框 + 新建会话目标项目、默认智能体选择器与新建按钮。"""
        self.search_input: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        self.search_input.setObjectName("vnagSearchInput")
        self.search_input.setPlaceholderText("搜索会话 (Ctrl+K)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._on_search_text_changed)

        # 新建会话绑定的项目工作区选择器（末项可浏览添加新目录）
        self.project_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.project_combo.setObjectName("vnagSidebarPicker")
        self.project_combo.setToolTip("新建会话绑定的项目目录")
        self.project_combo.setMinimumWidth(0)
        self.project_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.project_combo.setMinimumContentsLength(6)
        self.project_combo.currentIndexChanged.connect(self._on_project_combo_changed)

        # 新建会话默认使用的智能体选择器（非可编辑，保持 update_profile_combo 兼容）
        self.profile_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.profile_combo.setObjectName("vnagSidebarPicker")
        self.profile_combo.setToolTip("新建会话默认使用的智能体")
        self.profile_combo.setMinimumWidth(0)
        self.profile_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.profile_combo.setMinimumContentsLength(5)
        self.profile_model: QtGui.QStandardItemModel = QtGui.QStandardItemModel()
        self.profile_combo.setModel(self.profile_model)

        # 新建会话按钮：紧邻项目与智能体选择器右侧，形成统一的新建操作条
        self.new_button: QtWidgets.QPushButton = QtWidgets.QPushButton()
        self.new_button.setObjectName("vnagSidebarNewButton")
        self.new_button.setIcon(create_vector_icon("plus", color=COLOR_TEXT_PRIMARY, size=17))
        self.new_button.setIconSize(QtCore.QSize(17, 17))
        self.new_button.setFixedSize(34, 34)
        self.new_button.setToolTip("按当前项目与智能体新建会话 (Ctrl+N)")
        self.new_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.new_button.clicked.connect(self.new_session_requested.emit)

        picker_row = QtWidgets.QHBoxLayout()
        picker_row.setContentsMargins(0, 0, 0, 0)
        picker_row.setSpacing(6)
        picker_row.addWidget(self.project_combo, 11)
        picker_row.addWidget(self.profile_combo, 9)
        picker_row.addWidget(self.new_button)

        box = QtWidgets.QVBoxLayout()
        box.setContentsMargins(10, 4, 10, 8)
        box.setSpacing(6)
        box.addWidget(self.search_input)
        box.addLayout(picker_row)
        return box

    def _build_footer_bar(self) -> QtWidgets.QHBoxLayout:
        """构建底部固定设置与更多菜单栏。"""
        self.settings_button: QtWidgets.QPushButton = QtWidgets.QPushButton(" 设置")
        self.settings_button.setProperty("vnagGhostButton", True)
        self.settings_button.setIcon(create_vector_icon("settings", color=COLOR_TEXT_SECONDARY, size=17))
        self.settings_button.setIconSize(QtCore.QSize(17, 17))
        self.settings_button.setFixedHeight(36)
        self.settings_button.setToolTip("打开设置 (Ctrl+,)")
        self.settings_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.settings_button.clicked.connect(lambda: self.settings_requested.emit("general"))

        self.more_menu_button: QtWidgets.QToolButton = QtWidgets.QToolButton()
        self.more_menu_button.setProperty("vnagIconButton", True)
        self.more_menu_button.setIcon(create_vector_icon("more", color=COLOR_TEXT_SECONDARY, size=18))
        self.more_menu_button.setIconSize(QtCore.QSize(18, 18))
        self.more_menu_button.setFixedSize(36, 36)
        self.more_menu_button.setToolTip("更多选项")
        self.more_menu_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.more_menu_button.clicked.connect(lambda: self._show_app_menu(self.more_menu_button))

        footer = QtWidgets.QHBoxLayout()
        footer.setContentsMargins(10, 6, 10, 8)
        footer.setSpacing(6)
        footer.addWidget(self.settings_button, 1)
        footer.addWidget(self.more_menu_button)
        return footer

    def _build_expanded_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setObjectName("vnagSidebarExpanded")

        divider_top = QtWidgets.QFrame()
        divider_top.setObjectName("vnagSidebarDivider")
        divider_bottom = QtWidgets.QFrame()
        divider_bottom.setObjectName("vnagSidebarDivider")

        self.session_list: SessionListWidget = SessionListWidget()
        self.session_list.settle_toggled.connect(self.settle_toggled.emit)
        self.session_list.more_requested.connect(self.session_more_requested.emit)
        self.session_list.section_toggled.connect(self.toggle_section)

        self.empty_label: QtWidgets.QLabel = QtWidgets.QLabel("没有匹配的会话")
        self.empty_label.setObjectName("vnagEmptyHint")
        self.empty_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.empty_label.hide()

        vbox = QtWidgets.QVBoxLayout(panel)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)
        vbox.addLayout(self._build_brand_bar())
        vbox.addLayout(self._build_search_and_context_box())
        vbox.addWidget(divider_top)
        vbox.addWidget(self.session_list, 1)
        vbox.addWidget(self.empty_label)
        vbox.addWidget(divider_bottom)
        vbox.addLayout(self._build_footer_bar())
        return panel

    def _build_icon_rail(self) -> QtWidgets.QWidget:
        """构建 56px 折叠图标轨：展开（含聚合状态点）、新建、搜索、底部设置与更多。"""
        rail = QtWidgets.QWidget()
        rail.setObjectName("vnagIconRail")

        def _create_rail_button(icon_name: str, tooltip: str) -> QtWidgets.QToolButton:
            btn = QtWidgets.QToolButton()
            btn.setProperty("vnagIconButton", True)
            btn.setIcon(create_vector_icon(icon_name, color=COLOR_TEXT_SECONDARY, size=20))
            btn.setIconSize(QtCore.QSize(20, 20))
            btn.setFixedSize(40, 40)
            btn.setToolTip(tooltip)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            return btn

        self.rail_expand_button: _RailBadgeButton = _RailBadgeButton()
        self.rail_expand_button.setProperty("vnagIconButton", True)
        self.rail_expand_button.setIcon(
            create_vector_icon("sidebar_toggle", color=COLOR_TEXT_SECONDARY, size=20)
        )
        self.rail_expand_button.setIconSize(QtCore.QSize(20, 20))
        self.rail_expand_button.setFixedSize(40, 40)
        self.rail_expand_button.setToolTip("展开侧边栏 (Ctrl+B)")
        self.rail_expand_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.rail_expand_button.clicked.connect(lambda: self.set_collapsed(False))

        self.rail_new_button: QtWidgets.QToolButton = _create_rail_button("plus", "新建会话 (Ctrl+N)")
        self.rail_new_button.clicked.connect(self.new_session_requested.emit)

        self.rail_search_button: QtWidgets.QToolButton = _create_rail_button(
            "search", "搜索会话 (Ctrl+K)"
        )
        self.rail_search_button.clicked.connect(self.focus_search)

        self.rail_settings_button: QtWidgets.QToolButton = _create_rail_button(
            "settings", "设置 (Ctrl+,)"
        )
        self.rail_settings_button.clicked.connect(lambda: self.settings_requested.emit("general"))

        self.rail_more_button: QtWidgets.QToolButton = _create_rail_button("more", "更多选项")
        self.rail_more_button.clicked.connect(lambda: self._show_app_menu(self.rail_more_button))

        vbox = QtWidgets.QVBoxLayout(rail)
        vbox.setContentsMargins(8, 10, 8, 10)
        vbox.setSpacing(8)
        vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        vbox.addWidget(self.rail_expand_button)
        vbox.addWidget(self.rail_new_button)
        vbox.addWidget(self.rail_search_button)
        vbox.addStretch()
        vbox.addWidget(self.rail_settings_button)
        vbox.addWidget(self.rail_more_button)
        return rail

    def _show_app_menu(self, anchor: QtWidgets.QWidget) -> None:
        menu = QtWidgets.QMenu(self)
        about_action = menu.addAction("关于")
        about_action.triggered.connect(self.about_requested.emit)
        web_action = menu.addAction("官网")
        web_action.triggered.connect(self.website_requested.emit)
        menu.addSeparator()
        quit_action = menu.addAction("退出 (Ctrl+Q)")
        quit_action.triggered.connect(self.quit_requested.emit)
        try:
            menu.exec(anchor.mapToGlobal(QtCore.QPoint(0, -menu.sizeHint().height())))
        finally:
            menu.deleteLater()

    # --- 折叠状态、项目目录与搜索交互 ---

    def is_collapsed(self) -> bool:
        """返回侧边栏当前是否处于 56px 折叠图标轨模式。"""
        return self._collapsed

    def set_collapsed(self, collapsed: bool, *, emit_signal: bool = True) -> None:
        """切换展开态（240–420px）与 56px 折叠图标轨，并按需发射变更信号。"""
        changed: bool = self._collapsed != collapsed
        self._collapsed = collapsed
        self.stack.setCurrentIndex(1 if collapsed else 0)
        if collapsed:
            self.setMinimumWidth(SIDEBAR_COLLAPSED_WIDTH)
            self.setMaximumWidth(SIDEBAR_COLLAPSED_WIDTH)
        else:
            self.setMinimumWidth(MIN_SIDEBAR_WIDTH)
            self.setMaximumWidth(MAX_SIDEBAR_WIDTH)

        if emit_signal and changed:
            self.collapsed_changed.emit(collapsed)

    def focus_search(self) -> None:
        """展开侧边栏并聚焦搜索框。"""
        if self._collapsed:
            self.set_collapsed(False)
        self.search_input.setFocus()

    def cleanup(self) -> None:
        """停止防抖搜索与相对时间刷新定时器，避免退出期触发悬空刷新。"""
        self._search_timer.stop()
        self._reltime_timer.stop()

    def _refresh_relative_times(self) -> None:
        """按分钟静默重绘侧栏列表以更新相对时间文案。"""
        if not self._collapsed and self.isVisible():
            self.session_list.viewport().update()

    def _sync_project_combo(self) -> None:
        """按当前已登记项目重建 project_combo，不触发选中信号。"""
        self.project_combo.blockSignals(True)
        self.project_combo.clear()

        folder_icon: QtGui.QIcon = create_vector_icon("folder", color=COLOR_TEXT_SECONDARY, size=14)
        for path in self._saved_projects:
            self.project_combo.addItem(folder_icon, project_display_name(path), path)
            idx: int = self.project_combo.count() - 1
            self.project_combo.setItemData(idx, path, QtCore.Qt.ItemDataRole.ToolTipRole)

        add_icon: QtGui.QIcon = create_vector_icon("folder_plus", color=COLOR_TEXT_SECONDARY, size=14)
        self.project_combo.addItem(add_icon, "添加项目目录...", PROJECT_BROWSE_SENTINEL)

        selected_idx: int = self.project_combo.findData(self._selected_project)
        if selected_idx >= 0:
            self.project_combo.setCurrentIndex(selected_idx)
        elif self._saved_projects:
            self._selected_project = self._saved_projects[0]
            self.project_combo.setCurrentIndex(0)

        self.project_combo.setToolTip(f"新建会话项目目录：{self._selected_project or str(WORKING_DIR)}")
        self.project_combo.blockSignals(False)

    def _on_project_combo_changed(self, index: int) -> None:
        """响应项目选择器切换：选中真实项目保存偏好，选中哨兵项弹出目录选择。"""
        if index < 0:
            return
        data: object = self.project_combo.itemData(index)
        if data == PROJECT_BROWSE_SENTINEL:
            self.browse_and_add_project()
            return
        selected: str = str(data or "").strip()
        if selected and selected != self._selected_project:
            self._selected_project = selected
            self.project_combo.setToolTip(f"新建会话项目目录：{selected}")
            self.project_selected.emit(selected)

    def set_projects(self, saved_projects: list[str], selected_project: str = "") -> None:
        """同步已登记项目工作区列表及当前默认新建目标项目。"""
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in saved_projects:
            cleaned: str = raw.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)

        default_proj: str = selected_project.strip() or (
            normalized[0] if normalized else str(WORKING_DIR)
        )
        if default_proj and default_proj not in seen:
            normalized.insert(0, default_proj)

        self._saved_projects = normalized
        self._selected_project = default_proj
        self._sync_project_combo()

    def current_project(self) -> str:
        """返回当前新建会话默认绑定的项目工作区目录路径。"""
        return self._selected_project or str(WORKING_DIR)

    def browse_and_add_project(self) -> None:
        """弹出目录选择对话框登记新项目，并立即将其设为当前默认新建项目。"""
        start_dir: str = self.current_project()
        chosen: str = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "选择项目工作区目录",
            start_dir,
        )
        if not chosen:
            self._sync_project_combo()
            return
        resolved: str = str(Path(chosen).resolve())
        if resolved not in self._saved_projects:
            self._saved_projects.insert(0, resolved)
        self._selected_project = resolved
        self._sync_project_combo()
        self.project_selected.emit(resolved)

    # --- 运行 / 等待 / 收尾三折叠分区与零磁盘过滤 ---

    def _on_search_text_changed(self, _text: str) -> None:
        self._search_timer.start()

    def toggle_section(self, section_key: str) -> None:
        """折叠或展开指定状态分区（running / waiting / settled）并持久化。"""
        if section_key not in SECTION_ORDER:
            return
        if section_key in self._collapsed_sections:
            self._collapsed_sections.remove(section_key)
        else:
            self._collapsed_sections.add(section_key)
        with suppress(OSError):
            save_collapsed_sections(sorted(self._collapsed_sections))
        self.apply_filters()

    def is_section_collapsed(self, section_key: str) -> bool:
        """返回指定状态分区当前是否处于折叠状态。"""
        return section_key in self._collapsed_sections

    def section_count(self, section_key: str) -> int:
        """返回指定状态分区标题行当前统计的匹配会话数。"""
        for row in range(self.session_list.count()):
            item = self.session_list.item(row)
            if (
                item is not None
                and item.data(ROLE_ROW_KIND) == ROW_KIND_SECTION
                and item.data(ROLE_SECTION_KEY) == section_key
            ):
                return int(item.data(ROLE_SECTION_COUNT) or 0)
        return 0

    def session_count(self) -> int:
        """返回列表内全部会话条目总数（不含状态分区标题行）。"""
        total: int = 0
        for row in range(self.session_list.count()):
            item = self.session_list.item(row)
            if item is not None and item.data(ROLE_ROW_KIND) == ROW_KIND_SESSION:
                total += 1
        return total

    def refresh_sessions(
        self,
        metas: list[SessionMeta],
        *,
        current_id: str,
        working_ids: set[str],
        asking_ids: set[str],
        unread_ids: set[str],
        settled_ids: set[str],
        mtimes_ns: dict[str, int] | None = None,
    ) -> None:
        """根据轻量元数据与三态集合重建「运行 / 等待 / 收尾」三分区列表（不触发冷加载）。"""
        self._latest_metas = list(metas)
        self._latest_mtimes_ns = dict(mtimes_ns or {})
        self._latest_current_id = current_id
        self._latest_working_ids = set(working_ids)
        self._latest_asking_ids = set(asking_ids)
        self._latest_unread_ids = set(unread_ids)
        self._latest_settled_ids = set(settled_ids)

        # 同步 56px 折叠轨右上角聚合状态点（等待回答 > 运行中 > 完成未读）
        if asking_ids:
            self.rail_expand_button.set_badge_color(COLOR_STATUS_ASKING)
        elif working_ids:
            self.rail_expand_button.set_badge_color(COLOR_STATUS_WORKING)
        elif unread_ids:
            self.rail_expand_button.set_badge_color(COLOR_STATUS_UNREAD)
        else:
            self.rail_expand_button.set_badge_color("")

        self._rebuild_sectioned_list()

    def _classify_session(self, session_id: str) -> tuple[str, str, bool, bool]:
        """
        判定会话所属分区与行内状态，返回 `(section_key, status, is_unread, is_settled)`。

        - asking（等待回答）：归入「等待」区并优先置顶；
        - working（后台运行）：归入「运行」区；
        - settled（已收尾）：归入「收尾」区；
        - 其余活跃会话（含后台完成未读）：归入「等待」区。
        """
        if session_id in self._latest_asking_ids:
            return SECTION_WAITING, "asking", False, False
        if session_id in self._latest_working_ids:
            return SECTION_RUNNING, "working", False, False
        if session_id in self._latest_settled_ids:
            return SECTION_SETTLED, "idle", False, True
        is_unread: bool = session_id in self._latest_unread_ids
        return SECTION_WAITING, "idle", is_unread, False

    def _rebuild_sectioned_list(self) -> None:
        """按「等待 / 运行 / 收尾」三分区填充 SessionListWidget，再执行纯内存搜索过滤。"""
        buckets: dict[str, list[tuple[SessionMeta, str, bool, bool]]] = {
            key: [] for key in SECTION_ORDER
        }
        waiting_asking: list[tuple[SessionMeta, str, bool, bool]] = []
        waiting_unread: list[tuple[SessionMeta, str, bool, bool]] = []
        waiting_idle: list[tuple[SessionMeta, str, bool, bool]] = []

        for meta in self._latest_metas:
            sec_key, status, is_unread, is_settled = self._classify_session(meta.id)
            entry = (meta, status, is_unread, is_settled)
            if sec_key == SECTION_WAITING:
                if status == "asking":
                    waiting_asking.append(entry)
                elif is_unread:
                    waiting_unread.append(entry)
                else:
                    waiting_idle.append(entry)
            else:
                buckets[sec_key].append(entry)

        buckets[SECTION_WAITING] = waiting_asking + waiting_unread + waiting_idle

        self.session_list.blockSignals(True)
        self.session_list.clear()

        current_item: QtWidgets.QListWidgetItem | None = None
        for sec_key in SECTION_ORDER:
            entries = buckets[sec_key]
            header_item = QtWidgets.QListWidgetItem()
            header_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            header_item.setData(ROLE_ROW_KIND, ROW_KIND_SECTION)
            header_item.setData(ROLE_SECTION_KEY, sec_key)
            header_item.setData(ROLE_SECTION_COLLAPSED, sec_key in self._collapsed_sections)
            header_item.setData(ROLE_SECTION_COUNT, len(entries))
            self.session_list.addItem(header_item)

            for meta, status, is_unread, is_settled in entries:
                proj_path: str = (meta.cwd or "").strip()
                proj_name: str = project_display_name(proj_path)

                item = QtWidgets.QListWidgetItem(meta.name)
                item.setData(ROLE_ROW_KIND, ROW_KIND_SESSION)
                item.setData(ROLE_SESSION_ID, meta.id)
                item.setData(ROLE_SECTION_KEY, sec_key)
                item.setData(ROLE_PROJECT_PATH, proj_path)
                item.setData(ROLE_PROJECT_NAME, proj_name)
                item.setData(ROLE_PROFILE_NAME, meta.profile)
                item.setData(ROLE_STATUS, status)
                item.setData(ROLE_IS_UNREAD, is_unread)
                item.setData(ROLE_IS_SETTLED, is_settled)
                item.setData(ROLE_UPDATED_AT_NS, self._latest_mtimes_ns.get(meta.id, 0))

                haystack: str = f"{meta.name} {meta.profile} {proj_name} {proj_path}".lower()
                item.setData(ROLE_SEARCH_HAYSTACK, haystack)
                self.session_list.addItem(item)

                if meta.id == self._latest_current_id:
                    current_item = item

        if current_item is not None:
            self.session_list.setCurrentItem(current_item)
        self.session_list.blockSignals(False)

        self.apply_filters()

    def apply_filters(self) -> None:
        """按搜索关键字与三分区折叠状态纯内存刷新显隐与计数。"""
        query: str = self.search_input.text().strip().lower()
        section_counts: dict[str, int] = {key: 0 for key in SECTION_ORDER}
        section_headers: list[tuple[QtWidgets.QListWidgetItem, str]] = []

        total_sessions: int = 0
        visible_sessions: int = 0

        for row in range(self.session_list.count()):
            item: QtWidgets.QListWidgetItem | None = self.session_list.item(row)
            if item is None:
                continue

            kind: str = str(item.data(ROLE_ROW_KIND) or ROW_KIND_SESSION)
            sec_key: str = str(item.data(ROLE_SECTION_KEY) or SECTION_WAITING)
            if kind == ROW_KIND_SECTION:
                section_headers.append((item, sec_key))
                continue

            total_sessions += 1
            haystack: str = str(item.data(ROLE_SEARCH_HAYSTACK) or "")
            if query and query not in haystack:
                item.setHidden(True)
                continue

            section_counts[sec_key] = section_counts.get(sec_key, 0) + 1
            # 有搜索词时自动临时展开命中分区，避免收尾或已折叠分区内的结果不可见
            is_collapsed: bool = (not query) and (sec_key in self._collapsed_sections)
            item.setHidden(is_collapsed)
            if not is_collapsed:
                visible_sessions += 1

        for header_item, sec_key in section_headers:
            matched: int = section_counts.get(sec_key, 0)
            effective_collapsed: bool = (not query) and (sec_key in self._collapsed_sections)
            header_item.setData(ROLE_SECTION_COLLAPSED, effective_collapsed)
            header_item.setData(ROLE_SECTION_COUNT, matched)
            # 无搜索词时始终显示三个分区头，搜索时隐藏 0 命中分区保持结果简洁
            header_item.setHidden(bool(query) and matched == 0)

        # 若当前焦点行已被折叠或搜索隐藏，清空列表选中态防止误按 Delete 删除隐藏会话
        current_item: QtWidgets.QListWidgetItem | None = self.session_list.currentItem()
        if current_item is not None and current_item.isHidden():
            self.session_list.blockSignals(True)
            self.session_list.setCurrentRow(-1)
            self.session_list.clearSelection()
            self.session_list.blockSignals(False)

        self.empty_label.setVisible(bool(query) and total_sessions > 0 and visible_sessions == 0)
        self.session_list.viewport().update()
