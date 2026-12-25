"""
PySide6 现代中性暗灰主题、自足 QSS 样式表与高 DPI 矢量图标绘制辅助。

本模块顶层不导入 PySide6，确保无头环境下可安全读取色板与样式表；
主题应用与矢量图标渲染函数在调用期按需延迟导入 PySide6。
"""

from pathlib import Path
from typing import TYPE_CHECKING, Final

from .setting import MAX_UI_FONT_PX, MIN_UI_FONT_PX

if TYPE_CHECKING:
    from PySide6 import QtCore, QtGui, QtWidgets

_RESOURCES_DIR: Final[Path] = Path(__file__).resolve().parent / "resources"


def _resource_url(filename: str) -> str:
    """将内置资源文件名转为跨平台 QSS url(...) 路径。"""
    return (_RESOURCES_DIR / filename).as_posix()

# --- 现代中性锌灰暗色表面色板（侧栏深于正文建立主次景深，统一 Qt 外壳与 WebEngine 对话区） ---

COLOR_CANVAS: Final[str] = "#161618"
COLOR_SIDEBAR: Final[str] = "#111113"
COLOR_CARD: Final[str] = "#1D1E21"
COLOR_COMPOSER: Final[str] = "#202124"
COLOR_ELEVATED: Final[str] = "#28292E"
COLOR_BORDER: Final[str] = "#2A2B30"
COLOR_BORDER_STRONG: Final[str] = "#3D3F46"
COLOR_HOVER: Final[str] = "#232428"
COLOR_SELECTED_BG: Final[str] = "#2A2C32"
COLOR_ACCENT: Final[str] = "#5686FE"
COLOR_ACCENT_HOVER: Final[str] = "#6E98FF"
COLOR_PRIMARY_BG: Final[str] = "#F3F4F6"
COLOR_PRIMARY_BG_HOVER: Final[str] = "#FFFFFF"
COLOR_PRIMARY_FG: Final[str] = "#151517"

COLOR_TEXT_PRIMARY: Final[str] = "#F3F4F6"
COLOR_TEXT_SECONDARY: Final[str] = "#A8ADB6"
COLOR_TEXT_MUTED: Final[str] = "#787D86"

# --- 三态会话与警示语义色 ---

COLOR_STATUS_WORKING: Final[str] = "#38BDF8"
COLOR_STATUS_ASKING: Final[str] = "#F59E0B"
COLOR_STATUS_UNREAD: Final[str] = "#22C55E"
COLOR_STATUS_SETTLED: Final[str] = "#6B7078"
COLOR_DANGER: Final[str] = "#EF4444"
COLOR_DANGER_HOVER: Final[str] = "#DC2626"

# 聚合色板表，便于测试与样式统一引用
PALETTE: Final[dict[str, str]] = {
    "canvas": COLOR_CANVAS,
    "sidebar": COLOR_SIDEBAR,
    "card": COLOR_CARD,
    "composer": COLOR_COMPOSER,
    "elevated": COLOR_ELEVATED,
    "border": COLOR_BORDER,
    "border_strong": COLOR_BORDER_STRONG,
    "hover": COLOR_HOVER,
    "selected_bg": COLOR_SELECTED_BG,
    "accent": COLOR_ACCENT,
    "accent_hover": COLOR_ACCENT_HOVER,
    "primary_bg": COLOR_PRIMARY_BG,
    "primary_fg": COLOR_PRIMARY_FG,
    "text_primary": COLOR_TEXT_PRIMARY,
    "text_secondary": COLOR_TEXT_SECONDARY,
    "text_muted": COLOR_TEXT_MUTED,
    "status_working": COLOR_STATUS_WORKING,
    "status_asking": COLOR_STATUS_ASKING,
    "status_unread": COLOR_STATUS_UNREAD,
    "status_settled": COLOR_STATUS_SETTLED,
    "danger": COLOR_DANGER,
    "danger_hover": COLOR_DANGER_HOVER,
}

# 矢量图标支持的具名集合
VECTOR_ICON_NAMES: Final[tuple[str, ...]] = (
    "sidebar_toggle",
    "plus",
    "search",
    "settings",
    "more",
    "check",
    "undo",
    "fork",
    "compact",
    "send",
    "stop",
    "attach",
    "folder",
    "folder_plus",
    "chevron_down",
    "chevron_right",
    "eye",
    "eye_off",
    "refresh",
    "arrow_left",
    "arrow_right",
    "models",
    "agent",
    "tools",
    "external",
)


def build_app_qss(*, font_px: int = 15) -> str:
    """构建自足的现代中性暗灰应用 QSS，显式声明 px 字号阶梯与全量基础控件样式。"""
    base_px: int = max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, int(font_px)))
    small_px: int = max(12, base_px - 2)
    title_px: int = min(28, base_px + 4)
    chevron_url: str = _resource_url("chevron-down.svg")
    check_url: str = _resource_url("check.svg")
    minus_url: str = _resource_url("minus.svg")

    return f"""
/* --- 全局画布、基础控件与透明标签 --- */
QMainWindow, QDialog {{
    background-color: {COLOR_CANVAS};
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
}}

QWidget {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
}}

QLabel {{
    background: transparent;
    border: none;
    padding: 0px;
    color: {COLOR_TEXT_PRIMARY};
}}

QFrame {{
    background: transparent;
}}

QScrollArea, QAbstractScrollArea {{
    background: transparent;
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

/* --- 极细 1px 分隔条（需配合 setHandleWidth(1)） --- */
QSplitter::handle {{
    background-color: {COLOR_BORDER};
}}

QSplitter::handle:horizontal {{
    width: 1px;
}}

QSplitter::handle:vertical {{
    height: 1px;
}}

QSplitter::handle:hover {{
    background-color: {COLOR_ACCENT};
}}

/* --- 细滚动条 --- */
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 0px;
}}

QScrollBar::handle:vertical {{
    background: {COLOR_BORDER_STRONG};
    min-height: 28px;
    border-radius: 3px;
}}

QScrollBar::handle:vertical:hover {{
    background: {COLOR_TEXT_MUTED};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 0px 2px;
}}

QScrollBar::handle:horizontal {{
    background: {COLOR_BORDER_STRONG};
    min-width: 28px;
    border-radius: 3px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {COLOR_TEXT_MUTED};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}

/* --- 基础表单控件（输入、数字框、下拉、按钮、列表、树） --- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 6px 12px;
    font-size: {base_px}px;
    selection-background-color: {COLOR_ACCENT};
    selection-color: #FFFFFF;
}}

QLineEdit, QSpinBox {{
    min-height: 24px;
}}

QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus {{
    border-color: {COLOR_ACCENT};
}}

QLineEdit:read-only {{
    color: {COLOR_TEXT_SECONDARY};
    background-color: {COLOR_SIDEBAR};
}}

QComboBox {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 5px 28px 5px 12px;
    min-height: 24px;
    font-size: {base_px}px;
}}

QComboBox:hover {{
    border-color: {COLOR_BORDER_STRONG};
    background-color: {COLOR_HOVER};
}}

QComboBox:focus {{
    border-color: {COLOR_ACCENT};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 24px;
    border: none;
    background: transparent;
}}

QComboBox::down-arrow {{
    image: url("{chevron_url}");
    width: 12px;
    height: 12px;
}}

QComboBox QLineEdit {{
    background: transparent;
    border: none;
    padding: 0px;
    margin: 0px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: {COLOR_SELECTED_BG};
    selection-color: {COLOR_TEXT_PRIMARY};
}}

QComboBox QAbstractItemView::item {{
    padding: 7px 12px;
    border-radius: 5px;
    min-height: 24px;
}}

QPushButton {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 6px 16px;
    min-height: 24px;
    font-size: {base_px}px;
}}

QPushButton:hover {{
    background-color: {COLOR_ELEVATED};
    border-color: {COLOR_BORDER_STRONG};
}}

QPushButton:pressed {{
    background-color: {COLOR_SELECTED_BG};
}}

QPushButton:disabled {{
    color: {COLOR_TEXT_MUTED};
    background-color: {COLOR_SIDEBAR};
    border-color: {COLOR_BORDER};
}}

QPushButton[vnagPrimaryButton="true"] {{
    background-color: {COLOR_PRIMARY_BG};
    color: {COLOR_PRIMARY_FG};
    border: none;
    font-weight: 600;
}}

QPushButton[vnagPrimaryButton="true"]:hover {{
    background-color: {COLOR_PRIMARY_BG_HOVER};
}}

QPushButton[vnagPrimaryButton="true"]:disabled {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_MUTED};
}}

QPushButton[vnagDangerButton="true"] {{
    background: transparent;
    color: {COLOR_DANGER};
    border: 1px solid rgba(239, 68, 68, 0.35);
}}

QPushButton[vnagDangerButton="true"]:hover {{
    background-color: rgba(239, 68, 68, 0.14);
    border-color: {COLOR_DANGER};
}}

QPushButton[vnagDangerButton="true"]:disabled {{
    color: {COLOR_TEXT_MUTED};
    border-color: {COLOR_BORDER};
}}

QPushButton[vnagCompactButton="true"] {{
    padding: 0px;
    min-height: 26px;
}}

QCheckBox {{
    background: transparent;
    spacing: 8px;
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
}}

QCheckBox::indicator, QTreeWidget::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {COLOR_BORDER_STRONG};
    background-color: {COLOR_CARD};
}}

QCheckBox::indicator:hover, QTreeWidget::indicator:hover {{
    border-color: {COLOR_TEXT_SECONDARY};
}}

QCheckBox::indicator:checked, QTreeWidget::indicator:checked {{
    background-color: {COLOR_ACCENT};
    border: 1px solid {COLOR_ACCENT};
    image: url("{check_url}");
}}

QCheckBox::indicator:indeterminate, QTreeWidget::indicator:indeterminate {{
    background-color: rgba(86, 134, 254, 0.55);
    border: 1px solid {COLOR_ACCENT};
    image: url("{minus_url}");
}}

QListWidget, QTreeWidget {{
    background-color: {COLOR_SIDEBAR};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    outline: none;
    font-size: {base_px}px;
}}

QListWidget::item, QTreeWidget::item {{
    padding: 5px 8px;
    border-radius: 6px;
}}

QListWidget::item:hover, QTreeWidget::item:hover {{
    background-color: {COLOR_HOVER};
}}

QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: {COLOR_SELECTED_BG};
    color: {COLOR_TEXT_PRIMARY};
}}

QHeaderView::section {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-bottom: 1px solid {COLOR_BORDER};
    padding: 6px 8px;
    font-size: {small_px}px;
    font-weight: 600;
}}

/* --- 右键菜单与工具提示 --- */
QMenu {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
    font-size: {base_px}px;
}}

QMenu::item {{
    padding: 6px 14px;
    border-radius: 5px;
}}

QMenu::item:selected {{
    background-color: {COLOR_SELECTED_BG};
}}

QMenu::item:disabled {{
    color: {COLOR_TEXT_MUTED};
}}

QMenu::separator {{
    height: 1px;
    background-color: {COLOR_BORDER};
    margin: 4px 8px;
}}

QToolTip {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 6px;
    padding: 4px 8px;
    font-size: {small_px}px;
}}

/* --- 左侧边栏与 56px 折叠图标轨 --- */
#vnagSidebar, #vnagSidebarExpanded, #vnagIconRail {{
    background-color: {COLOR_SIDEBAR};
}}

#vnagBrandTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
    font-weight: 600;
    letter-spacing: 0.2px;
}}

#vnagSidebarDivider {{
    background-color: {COLOR_BORDER};
    max-height: 1px;
    min-height: 1px;
}}

#vnagSearchInput {{
    background-color: rgba(255, 255, 255, 0.045);
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 24px;
    font-size: {small_px + 1}px;
}}

#vnagSearchInput:hover {{
    background-color: rgba(255, 255, 255, 0.07);
}}

#vnagSearchInput:focus {{
    background-color: {COLOR_CARD};
    border-color: {COLOR_ACCENT};
}}

#vnagSidebarPicker {{
    background-color: rgba(255, 255, 255, 0.04);
    color: {COLOR_TEXT_SECONDARY};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 24px 4px 10px;
    min-height: 24px;
    font-size: {small_px}px;
}}

#vnagSidebarPicker:hover {{
    background-color: rgba(255, 255, 255, 0.08);
    color: {COLOR_TEXT_PRIMARY};
    border-color: {COLOR_BORDER};
}}

#vnagSidebarNewButton {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0px;
    min-height: 0px;
}}

#vnagSidebarNewButton:hover {{
    background-color: rgba(255, 255, 255, 0.13);
    border-color: {COLOR_BORDER_STRONG};
}}

#vnagSidebarNewButton:pressed {{
    background-color: {COLOR_SELECTED_BG};
}}

#vnagSessionList {{
    background-color: {COLOR_SIDEBAR};
    border: none;
    border-radius: 0px;
    outline: none;
    padding: 2px 6px;
}}

#vnagSessionList::item {{
    border: none;
    padding: 0px;
    background: transparent;
}}

#vnagEmptyHint {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px}px;
    padding: 16px 10px;
}}

/* --- 通用幽灵按钮与图标按钮 --- */
QPushButton[vnagGhostButton="true"] {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 22px;
    font-size: {small_px + 1}px;
}}

QToolButton[vnagIconButton="true"], QPushButton[vnagIconButton="true"] {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 8px;
    padding: 0px;
    min-height: 0px;
}}

QToolButton[vnagIconButton="true"]:hover, QPushButton[vnagGhostButton="true"]:hover, QPushButton[vnagIconButton="true"]:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
}}

QToolButton[vnagIconButton="true"]:pressed, QPushButton[vnagGhostButton="true"]:pressed, QPushButton[vnagIconButton="true"]:pressed {{
    background-color: {COLOR_SELECTED_BG};
}}

QToolButton[vnagIconButton="true"]:disabled, QPushButton[vnagGhostButton="true"]:disabled, QPushButton[vnagIconButton="true"]:disabled {{
    color: {COLOR_TEXT_MUTED};
}}

/* --- 44px 极简会话顶栏 --- */
#vnagHeaderBar {{
    background-color: {COLOR_CANVAS};
    border-bottom: 1px solid {COLOR_BORDER};
}}

#vnagHeaderTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
    font-weight: 600;
}}

#vnagHeaderMeta {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px}px;
}}

/* --- 底部一体式 820px 中轴圆角 Composer --- */
#vnagComposerContainer {{
    background-color: {COLOR_CANVAS};
}}

#vnagToolPill {{
    background-color: {COLOR_CARD};
    color: {COLOR_STATUS_WORKING};
    border: 1px solid {COLOR_BORDER};
    border-radius: 11px;
    padding: 3px 10px;
    font-size: {small_px}px;
}}

#vnagComposerCard {{
    background-color: {COLOR_COMPOSER};
    border: 1px solid {COLOR_BORDER};
    border-radius: 14px;
}}

#vnagComposerCard[focused="true"] {{
    border: 1px solid {COLOR_BORDER_STRONG};
}}

#vnagComposerInput {{
    background-color: transparent;
    color: {COLOR_TEXT_PRIMARY};
    border: none;
    padding: 5px 2px;
    font-size: {base_px}px;
}}

QComboBox[vnagComposerCombo="true"] {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 7px;
    padding: 4px 24px 4px 10px;
    min-height: 24px;
    font-size: {small_px + 1}px;
}}

QComboBox[vnagComposerCombo="true"]:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
}}

QComboBox[vnagComposerCombo="true"]:disabled {{
    color: {COLOR_TEXT_MUTED};
}}

#vnagModelTrigger {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 24px;
    font-size: {small_px + 1}px;
    font-weight: 500;
}}

#vnagModelTrigger:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
}}

#vnagModelTrigger:disabled {{
    color: {COLOR_TEXT_MUTED};
}}

#vnagCompletionPopup {{
    background-color: {COLOR_CARD};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 10px;
    padding: 4px;
    outline: none;
    font-size: {small_px + 1}px;
}}

#vnagCompletionPopup::item {{
    padding: 6px 10px;
    border-radius: 6px;
}}

#vnagCompletionPopup::item:selected {{
    background-color: {COLOR_SELECTED_BG};
    color: {COLOR_TEXT_PRIMARY};
}}

#vnagSendButton {{
    background-color: {COLOR_PRIMARY_BG};
    color: {COLOR_PRIMARY_FG};
    border: none;
    border-radius: 18px;
    padding: 0px;
    min-width: 36px;
    max-width: 36px;
    min-height: 36px;
    max-height: 36px;
}}

#vnagSendButton:hover {{
    background-color: {COLOR_PRIMARY_BG_HOVER};
}}

#vnagSendButton[empty="true"] {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_MUTED};
}}

#vnagSendButton[empty="true"]:hover {{
    background-color: {COLOR_BORDER_STRONG};
}}

#vnagSendButton:disabled {{
    background-color: {COLOR_ELEVATED};
    color: {COLOR_TEXT_MUTED};
}}

#vnagStopButton {{
    background-color: {COLOR_DANGER};
    color: #FFFFFF;
    border: none;
    border-radius: 18px;
    padding: 0px;
    min-width: 36px;
    max-width: 36px;
    min-height: 36px;
    max-height: 36px;
}}

#vnagStopButton:hover {{
    background-color: {COLOR_DANGER_HOVER};
}}

#attachmentChip {{
    background-color: {COLOR_ELEVATED};
    border: 1px solid {COLOR_BORDER};
    border-radius: 7px;
}}

#attachmentTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {small_px}px;
}}

#attachmentRemoveButton {{
    background: transparent;
    border: none;
    color: {COLOR_TEXT_MUTED};
    font-size: {base_px}px;
    padding: 0px;
    min-height: 0px;
}}

#attachmentRemoveButton:hover {{
    color: {COLOR_TEXT_PRIMARY};
}}

/* --- 统一左导航设置弹窗（无竖线图标导航与分组卡片行） --- */
#vnagSettingsDialog {{
    background-color: {COLOR_CANVAS};
}}

#vnagSettingsNavPanel {{
    background-color: {COLOR_CANVAS};
}}

#vnagSettingsNavTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px + 2}px;
    font-weight: 600;
    padding: 4px 12px 6px 12px;
}}

#vnagSettingsNav {{
    background-color: transparent;
    border: none;
    border-radius: 0px;
    padding: 4px 0px;
    outline: none;
    font-size: {base_px}px;
}}

#vnagSettingsNav::item {{
    color: {COLOR_TEXT_SECONDARY};
    padding: 9px 12px;
    margin: 2px 0px;
    border: none;
    border-radius: 10px;
    min-height: 22px;
}}

#vnagSettingsNav::item:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
}}

#vnagSettingsNav::item:selected {{
    background-color: {COLOR_SELECTED_BG};
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 600;
}}

#vnagSettingsNav::item:focus {{
    outline: none;
    border: none;
}}

#vnagSettingsTopBar {{
    background-color: transparent;
}}

#vnagSettingsPageTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {title_px}px;
    font-weight: 600;
}}

#vnagSettingsSubTitle {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px + 1}px;
}}

#vnagSettingsGroupTitle {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px}px;
    font-weight: 600;
    padding: 2px 2px 0px 2px;
}}

#vnagSettingsSectionTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
    font-weight: 600;
}}

#vnagSettingsPageHint {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px}px;
}}

#vnagSettingsCard {{
    background-color: {COLOR_CARD};
    border: 1px solid {COLOR_BORDER};
    border-radius: 12px;
}}

#vnagSettingsRowDivider {{
    background-color: {COLOR_BORDER};
    min-height: 1px;
    max-height: 1px;
}}

#vnagSettingsRowTitle {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: {base_px}px;
    font-weight: 500;
}}

#vnagSettingsRowDesc {{
    color: {COLOR_TEXT_MUTED};
    font-size: {small_px}px;
}}

#vnagSegmentedBar {{
    background-color: {COLOR_SIDEBAR};
    border: 1px solid {COLOR_BORDER};
    border-radius: 10px;
}}

QPushButton[vnagSegment="true"] {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 7px;
    padding: 5px 14px;
    min-height: 22px;
    font-size: {small_px + 1}px;
    font-weight: 500;
}}

QPushButton[vnagSegment="true"]:hover {{
    color: {COLOR_TEXT_PRIMARY};
}}

QPushButton[vnagSegment="true"][active="true"] {{
    background-color: {COLOR_SELECTED_BG};
    color: {COLOR_TEXT_PRIMARY};
    font-weight: 600;
}}

#vnagProviderCard {{
    background-color: {COLOR_CARD};
    border: 1px solid {COLOR_BORDER};
    border-radius: 12px;
}}

#vnagProviderCard:hover {{
    border-color: {COLOR_BORDER_STRONG};
}}

#vnagDashedAddButton {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: 1px dashed {COLOR_BORDER_STRONG};
    border-radius: 12px;
    padding: 12px 16px;
    min-height: 24px;
    font-size: {base_px}px;
    font-weight: 500;
}}

#vnagDashedAddButton:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
    border-color: {COLOR_TEXT_MUTED};
}}

#vnagDashedAddButton:disabled {{
    color: {COLOR_TEXT_MUTED};
    border-color: {COLOR_BORDER};
}}

#vnagSettingsBackButton {{
    background-color: transparent;
    color: {COLOR_TEXT_SECONDARY};
    border: none;
    border-radius: 8px;
    padding: 4px 10px;
    min-height: 24px;
    font-size: {small_px + 1}px;
}}

#vnagSettingsBackButton:hover {{
    background-color: {COLOR_HOVER};
    color: {COLOR_TEXT_PRIMARY};
}}

QLabel[vnagBadge="primary"] {{
    background-color: rgba(86, 134, 254, 0.16);
    color: #93B4FF;
    border: 1px solid rgba(86, 134, 254, 0.35);
    border-radius: 6px;
    padding: 1px 7px;
    font-size: {max(11, small_px - 1)}px;
    font-weight: 600;
}}

QLabel[vnagBadge="success"] {{
    background-color: rgba(61, 214, 140, 0.14);
    color: {COLOR_STATUS_UNREAD};
    border: 1px solid rgba(61, 214, 140, 0.32);
    border-radius: 6px;
    padding: 1px 7px;
    font-size: {max(11, small_px - 1)}px;
    font-weight: 500;
}}

QLabel[vnagBadge="warn"] {{
    background-color: rgba(245, 165, 36, 0.15);
    color: {COLOR_STATUS_ASKING};
    border: 1px solid rgba(245, 165, 36, 0.35);
    border-radius: 6px;
    padding: 1px 7px;
    font-size: {max(11, small_px - 1)}px;
    font-weight: 500;
}}

QLabel[vnagBadge="danger"] {{
    background-color: rgba(239, 68, 68, 0.15);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 6px;
    padding: 1px 7px;
    font-size: {max(11, small_px - 1)}px;
    font-weight: 500;
}}

QLabel[vnagBadge="muted"] {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {COLOR_TEXT_SECONDARY};
    border: 1px solid {COLOR_BORDER};
    border-radius: 6px;
    padding: 1px 7px;
    font-size: {max(11, small_px - 1)}px;
}}

#vnagProfileCardList {{
    background-color: transparent;
    border: none;
    outline: none;
    padding: 0px;
}}

#vnagProfileCardList::item {{
    background-color: transparent;
    border: none;
    padding: 0px;
    margin: 0px;
}}

#vnagBuiltinBanner {{
    background-color: rgba(86, 134, 254, 0.10);
    border: 1px solid rgba(86, 134, 254, 0.28);
    border-radius: 10px;
}}
"""


def build_polish_qss(*, font_px: int = 15) -> str:
    """兼容别名：返回完整的现代中性暗灰应用 QSS。"""
    return build_app_qss(font_px=font_px)


def apply_theme(
    app: "QtWidgets.QApplication",
    *,
    font_family: str = "微软雅黑",
    font_px: int = 15,
) -> None:
    """统一应用 Fusion 样式、暗色 QPalette、像素字号与完整应用 QSS。"""
    from .qt import QtGui

    app.setStyle("Fusion")

    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(COLOR_CANVAS))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(COLOR_TEXT_PRIMARY))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(COLOR_CARD))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(COLOR_SIDEBAR))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(COLOR_ELEVATED))
    palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(COLOR_TEXT_PRIMARY))
    palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(COLOR_TEXT_PRIMARY))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(COLOR_CARD))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(COLOR_TEXT_PRIMARY))
    palette.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor("#FFFFFF"))
    palette.setColor(QtGui.QPalette.ColorRole.Link, QtGui.QColor(COLOR_ACCENT))
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(COLOR_SELECTED_BG))
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(COLOR_TEXT_PRIMARY))
    palette.setColor(QtGui.QPalette.ColorRole.PlaceholderText, QtGui.QColor(COLOR_TEXT_MUTED))

    muted_qcolor = QtGui.QColor(COLOR_TEXT_MUTED)
    palette.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.Text,
        muted_qcolor,
    )
    palette.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.ButtonText,
        muted_qcolor,
    )
    palette.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.WindowText,
        muted_qcolor,
    )
    app.setPalette(palette)

    clamped_px: int = max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, int(font_px)))
    font = QtGui.QFont(font_family.strip() or "微软雅黑")
    font.setPixelSize(clamped_px)
    app.setFont(font)

    app.setStyleSheet(build_app_qss(font_px=clamped_px))


def _build_icon_path(name: str, size: float) -> "QtGui.QPainterPath":  # noqa: C901
    """按 16×16 归一化坐标系构造线性矢量图标路径。"""
    from .qt import QtCore, QtGui

    u: float = size / 16.0
    path = QtGui.QPainterPath()

    match name:
        case "sidebar_toggle":
            path.addRoundedRect(QtCore.QRectF(2 * u, 2.5 * u, 12 * u, 11 * u), 2 * u, 2 * u)
            path.moveTo(6 * u, 2.5 * u)
            path.lineTo(6 * u, 13.5 * u)
        case "plus":
            path.moveTo(8 * u, 3 * u)
            path.lineTo(8 * u, 13 * u)
            path.moveTo(3 * u, 8 * u)
            path.lineTo(13 * u, 8 * u)
        case "search":
            path.addEllipse(QtCore.QRectF(2.5 * u, 2.5 * u, 8.2 * u, 8.2 * u))
            path.moveTo(9.8 * u, 9.8 * u)
            path.lineTo(13.5 * u, 13.5 * u)
        case "settings":
            # 简洁齿轮线性图标（外环 + 中心孔 + 6 向短齿，16px 下清晰锐利）
            path.addEllipse(QtCore.QRectF(4.2 * u, 4.2 * u, 7.6 * u, 7.6 * u))
            path.addEllipse(QtCore.QRectF(6.5 * u, 6.5 * u, 3.0 * u, 3.0 * u))
            for x1, y1, x2, y2 in (
                (8.0, 1.8, 8.0, 3.8),
                (8.0, 12.2, 8.0, 14.2),
                (2.6, 4.9, 4.3, 5.9),
                (11.7, 10.1, 13.4, 11.1),
                (13.4, 4.9, 11.7, 5.9),
                (4.3, 10.1, 2.6, 11.1),
            ):
                path.moveTo(x1 * u, y1 * u)
                path.lineTo(x2 * u, y2 * u)
        case "more":
            for cx in (3.2, 8.0, 12.8):
                path.addEllipse(QtCore.QRectF((cx - 1.35) * u, 6.65 * u, 2.7 * u, 2.7 * u))
        case "check":
            path.moveTo(3 * u, 8.3 * u)
            path.lineTo(6.6 * u, 11.8 * u)
            path.lineTo(13.2 * u, 4.4 * u)
        case "undo":
            path.moveTo(5.8 * u, 4.2 * u)
            path.lineTo(2.8 * u, 6.8 * u)
            path.lineTo(5.8 * u, 9.4 * u)
            path.moveTo(3.2 * u, 6.8 * u)
            path.lineTo(9.6 * u, 6.8 * u)
            path.arcTo(QtCore.QRectF(7.2 * u, 6.8 * u, 5.6 * u, 5.2 * u), 90, -180)
            path.lineTo(5.5 * u, 12.0 * u)
        case "fork":
            path.addEllipse(QtCore.QRectF(3.5 * u, 2.2 * u, 2.6 * u, 2.6 * u))
            path.addEllipse(QtCore.QRectF(9.9 * u, 2.2 * u, 2.6 * u, 2.6 * u))
            path.addEllipse(QtCore.QRectF(6.7 * u, 11.2 * u, 2.6 * u, 2.6 * u))
            path.moveTo(4.8 * u, 4.8 * u)
            path.lineTo(4.8 * u, 7.6 * u)
            path.lineTo(8.0 * u, 9.2 * u)
            path.lineTo(8.0 * u, 11.2 * u)
            path.moveTo(11.2 * u, 4.8 * u)
            path.lineTo(11.2 * u, 7.6 * u)
            path.lineTo(8.0 * u, 9.2 * u)
        case "compact":
            path.moveTo(3 * u, 3.5 * u)
            path.lineTo(13 * u, 3.5 * u)
            path.moveTo(3 * u, 12.5 * u)
            path.lineTo(13 * u, 12.5 * u)
            path.moveTo(8 * u, 5 * u)
            path.lineTo(8 * u, 11 * u)
            path.moveTo(5.8 * u, 6.8 * u)
            path.lineTo(8 * u, 5 * u)
            path.lineTo(10.2 * u, 6.8 * u)
            path.moveTo(5.8 * u, 9.2 * u)
            path.lineTo(8 * u, 11 * u)
            path.lineTo(10.2 * u, 9.2 * u)
        case "send":
            path.moveTo(8 * u, 12.8 * u)
            path.lineTo(8 * u, 3.6 * u)
            path.moveTo(4.2 * u, 7.2 * u)
            path.lineTo(8 * u, 3.4 * u)
            path.lineTo(11.8 * u, 7.2 * u)
        case "stop":
            path.addRoundedRect(QtCore.QRectF(4.2 * u, 4.2 * u, 7.6 * u, 7.6 * u), 1.5 * u, 1.5 * u)
        case "attach":
            path.moveTo(11.6 * u, 5.4 * u)
            path.lineTo(6.3 * u, 10.7 * u)
            path.quadTo(4.2 * u, 12.8 * u, 2.6 * u, 11.2 * u)
            path.quadTo(1.0 * u, 9.6 * u, 3.1 * u, 7.5 * u)
            path.lineTo(9.2 * u, 1.8 * u)
            path.quadTo(11.8 * u, -0.2 * u, 13.7 * u, 1.7 * u)
            path.quadTo(15.6 * u, 3.6 * u, 13.5 * u, 5.7 * u)
            path.lineTo(7.4 * u, 11.8 * u)
            path.quadTo(6.2 * u, 13.0 * u, 5.2 * u, 12.0 * u)
            path.quadTo(4.2 * u, 11.0 * u, 5.4 * u, 9.8 * u)
            path.lineTo(10.0 * u, 5.2 * u)
        case "folder":
            path.moveTo(2.2 * u, 4.5 * u)
            path.lineTo(6.2 * u, 4.5 * u)
            path.lineTo(7.6 * u, 6.0 * u)
            path.lineTo(13.8 * u, 6.0 * u)
            path.lineTo(13.8 * u, 12.5 * u)
            path.lineTo(2.2 * u, 12.5 * u)
            path.closeSubpath()
        case "folder_plus":
            path.moveTo(2.0 * u, 4.2 * u)
            path.lineTo(6.0 * u, 4.2 * u)
            path.lineTo(7.4 * u, 5.6 * u)
            path.lineTo(14.0 * u, 5.6 * u)
            path.lineTo(14.0 * u, 12.6 * u)
            path.lineTo(2.0 * u, 12.6 * u)
            path.closeSubpath()
            path.moveTo(8.0 * u, 7.4 * u)
            path.lineTo(8.0 * u, 10.8 * u)
            path.moveTo(6.3 * u, 9.1 * u)
            path.lineTo(9.7 * u, 9.1 * u)
        case "chevron_down":
            path.moveTo(4.5 * u, 6.2 * u)
            path.lineTo(8.0 * u, 9.8 * u)
            path.lineTo(11.5 * u, 6.2 * u)
        case "chevron_right":
            path.moveTo(6.2 * u, 4.5 * u)
            path.lineTo(9.8 * u, 8.0 * u)
            path.lineTo(6.2 * u, 11.5 * u)
        case "eye":
            path.moveTo(2.0 * u, 8.0 * u)
            path.quadTo(8.0 * u, 2.5 * u, 14.0 * u, 8.0 * u)
            path.quadTo(8.0 * u, 13.5 * u, 2.0 * u, 8.0 * u)
            path.addEllipse(QtCore.QRectF(6.3 * u, 6.3 * u, 3.4 * u, 3.4 * u))
        case "eye_off":
            path.moveTo(2.0 * u, 8.0 * u)
            path.quadTo(8.0 * u, 2.8 * u, 14.0 * u, 8.0 * u)
            path.quadTo(8.0 * u, 13.2 * u, 2.0 * u, 8.0 * u)
            path.moveTo(3.0 * u, 13.0 * u)
            path.lineTo(13.0 * u, 3.0 * u)
        case "refresh":
            arc_rect = QtCore.QRectF(3 * u, 3 * u, 10 * u, 10 * u)
            path.arcMoveTo(arc_rect, 45)
            path.arcTo(arc_rect, 45, 290)
            path.moveTo(11.0 * u, 3.2 * u)
            path.lineTo(12.8 * u, 5.2 * u)
            path.lineTo(10.0 * u, 5.8 * u)
        case "arrow_left":
            path.moveTo(12.5 * u, 8.0 * u)
            path.lineTo(3.8 * u, 8.0 * u)
            path.moveTo(7.5 * u, 4.2 * u)
            path.lineTo(3.6 * u, 8.0 * u)
            path.lineTo(7.5 * u, 11.8 * u)
        case "arrow_right":
            path.moveTo(3.5 * u, 8.0 * u)
            path.lineTo(12.2 * u, 8.0 * u)
            path.moveTo(8.5 * u, 4.2 * u)
            path.lineTo(12.4 * u, 8.0 * u)
            path.lineTo(8.5 * u, 11.8 * u)
        case "models":
            # 堆叠圆柱 / 模型库线性图标
            path.addEllipse(QtCore.QRectF(2.8 * u, 2.4 * u, 10.4 * u, 3.4 * u))
            path.moveTo(2.8 * u, 4.1 * u)
            path.lineTo(2.8 * u, 11.8 * u)
            path.arcTo(QtCore.QRectF(2.8 * u, 10.1 * u, 10.4 * u, 3.4 * u), 180, 180)
            path.lineTo(13.2 * u, 4.1 * u)
            path.arcMoveTo(QtCore.QRectF(2.8 * u, 6.4 * u, 10.4 * u, 3.4 * u), 180)
            path.arcTo(QtCore.QRectF(2.8 * u, 6.4 * u, 10.4 * u, 3.4 * u), 180, 180)
        case "agent":
            # 三节点互联智能体线性图标
            path.addEllipse(QtCore.QRectF(6.2 * u, 2.2 * u, 3.6 * u, 3.6 * u))
            path.addEllipse(QtCore.QRectF(2.4 * u, 10.0 * u, 3.6 * u, 3.6 * u))
            path.addEllipse(QtCore.QRectF(10.0 * u, 10.0 * u, 3.6 * u, 3.6 * u))
            path.moveTo(7.0 * u, 5.6 * u)
            path.lineTo(4.9 * u, 10.1 * u)
            path.moveTo(9.0 * u, 5.6 * u)
            path.lineTo(11.1 * u, 10.1 * u)
            path.moveTo(6.0 * u, 11.8 * u)
            path.lineTo(10.0 * u, 11.8 * u)
        case "tools":
            # 双滑块工具与技能线性图标
            path.moveTo(2.4 * u, 5.0 * u)
            path.lineTo(13.6 * u, 5.0 * u)
            path.moveTo(2.4 * u, 11.0 * u)
            path.lineTo(13.6 * u, 11.0 * u)
            path.addEllipse(QtCore.QRectF(4.4 * u, 3.3 * u, 3.4 * u, 3.4 * u))
            path.addEllipse(QtCore.QRectF(8.4 * u, 9.3 * u, 3.4 * u, 3.4 * u))
        case "external":
            # 打开外部目录/链接线性图标
            path.moveTo(6.8 * u, 3.2 * u)
            path.lineTo(3.2 * u, 3.2 * u)
            path.lineTo(3.2 * u, 12.8 * u)
            path.lineTo(12.8 * u, 12.8 * u)
            path.lineTo(12.8 * u, 9.2 * u)
            path.moveTo(9.0 * u, 3.2 * u)
            path.lineTo(12.8 * u, 3.2 * u)
            path.lineTo(12.8 * u, 7.0 * u)
            path.moveTo(7.4 * u, 8.6 * u)
            path.lineTo(12.6 * u, 3.4 * u)
        case _:
            path.addEllipse(QtCore.QRectF(5 * u, 5 * u, 6 * u, 6 * u))

    return path


def paint_vector_glyph(
    painter: "QtGui.QPainter",
    name: str,
    rect: "QtCore.QRect | QtCore.QRectF",
    color: str = COLOR_TEXT_SECONDARY,
    *,
    stroke_width: float = 1.5,
    scale: float = 0.68,
) -> None:
    """在指定矩形内居中绘制矢量图标（用于自定义 Delegate 行内快捷图标）。"""
    from .qt import QtCore, QtGui

    painter.save()
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    glyph_size: float = float(min(rect.width(), rect.height())) * scale
    dx: float = float(rect.x()) + (float(rect.width()) - glyph_size) / 2.0
    dy: float = float(rect.y()) + (float(rect.height()) - glyph_size) / 2.0
    painter.translate(dx, dy)

    qcolor = QtGui.QColor(color)
    path = _build_icon_path(name, glyph_size)
    if name in ("more", "stop"):
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(qcolor)
        painter.drawPath(path)
    else:
        pen = QtGui.QPen(qcolor, stroke_width)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    painter.restore()


def create_vector_icon(
    name: str,
    *,
    color: str = COLOR_TEXT_SECONDARY,
    size: int = 16,
    dpr: float = 2.0,
) -> "QtGui.QIcon":
    """生成适配高 DPI 的 QPainterPath 矢量 QIcon（内部延迟导入 QtCore/QtGui）。"""
    from .qt import QtCore, QtGui

    pixel_size: int = max(1, int(round(size * dpr)))
    pixmap = QtGui.QPixmap(pixel_size, pixel_size)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)

    painter = QtGui.QPainter(pixmap)
    try:
        paint_vector_glyph(
            painter,
            name,
            QtCore.QRectF(0.0, 0.0, float(size), float(size)),
            color=color,
            stroke_width=1.6,
            scale=0.86,
        )
    finally:
        painter.end()

    return QtGui.QIcon(pixmap)
