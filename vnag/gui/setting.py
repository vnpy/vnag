"""PySide6 GUI 用户界面偏好设置原子读写模块。"""

import json
from pathlib import Path
from typing import Any, Final, cast

from ..utility import get_default_home_dir, get_file_path, write_json_atomic


# UI 偏好配置文件名及默认路径（落盘于 .vnag/ui_setting.json）
SETTING_FILENAME: Final[str] = "ui_setting.json"
SETTING_FILEPATH: Final[Path] = get_default_home_dir() / SETTING_FILENAME

# 侧边栏展开宽度默认与边界约束
DEFAULT_SIDEBAR_WIDTH: Final[int] = 280
MIN_SIDEBAR_WIDTH: Final[int] = 240
MAX_SIDEBAR_WIDTH: Final[int] = 420

# 界面铬层像素字号默认与边界约束（独立于旧版 pt 单位 font_size，避免旧配置撑爆紧凑布局）
DEFAULT_UI_FONT_PX: Final[int] = 15
MIN_UI_FONT_PX: Final[int] = 12
MAX_UI_FONT_PX: Final[int] = 24

# 左侧边栏允许持久化的合法折叠分区键集合
_VALID_SIDEBAR_SECTIONS: Final[frozenset[str]] = frozenset({"running", "waiting", "settled"})


def get_setting(key: str, default: Any = None) -> Any:
    """按配置键名读取 UI 偏好值，缺失时返回 default。"""
    settings = _load_settings()
    return settings.get(key, default)


def set_setting(key: str, value: Any) -> None:
    """更新单个 UI 偏好配置项并原子持久化到磁盘。"""
    settings = _load_settings()
    settings[key] = value
    _save_settings(settings)


# --- 各类 UI 偏好的类型化读写封装 ---


def load_favorite_models() -> list[str]:
    """加载常用模型列表。"""
    return cast(list[str], get_setting("favorite_models", []))


def save_favorite_models(models: list[str]) -> None:
    """保存常用模型列表。"""
    set_setting("favorite_models", models)


def load_zoom_factor() -> float:
    """加载页面缩放倍数并钳制到安全区间（默认 1.0）。"""
    raw: Any = get_setting("zoom_factor", 1.0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 1.0
    return max(0.5, min(2.5, float(raw)))


def save_zoom_factor(zoom_factor: float) -> None:
    """将页面缩放倍数钳制后原子持久化。"""
    clamped: float = max(0.5, min(2.5, float(zoom_factor)))
    set_setting("zoom_factor", clamped)


def load_font_family() -> str:
    """加载界面字体名称。"""
    return cast(str, get_setting("font_family", "微软雅黑"))


def save_font_family(font_family: str) -> None:
    """保存界面字体名称。"""
    set_setting("font_family", font_family)


def load_font_size() -> int:
    """加载旧版字体大小设置（保留向后兼容）。"""
    return cast(int, get_setting("font_size", 16))


def save_font_size(font_size: int) -> None:
    """保存旧版字体大小设置（保留向后兼容）。"""
    set_setting("font_size", font_size)


def load_ui_font_px() -> int:
    """加载界面像素字号并钳制到合法区间（默认 15px）。"""
    raw: Any = get_setting("ui_font_px", DEFAULT_UI_FONT_PX)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return DEFAULT_UI_FONT_PX
    return max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, raw))


def save_ui_font_px(font_px: int) -> None:
    """将界面像素字号钳制后原子持久化。"""
    clamped: int = max(MIN_UI_FONT_PX, min(MAX_UI_FONT_PX, int(font_px)))
    set_setting("ui_font_px", clamped)


def load_gateway_type() -> str:
    """加载当前选择的 gateway 类型。"""
    return cast(str, get_setting("gateway_type", "OpenAI"))


def save_gateway_type(gateway_type: str) -> None:
    """保存当前选择的 gateway 类型。"""
    set_setting("gateway_type", gateway_type)


def load_selected_profile() -> str:
    """加载当前选择的智能体配置名称。"""
    return cast(str, get_setting("selected_profile", ""))


def save_selected_profile(profile_name: str) -> None:
    """保存当前选择的智能体配置名称。"""
    set_setting("selected_profile", profile_name)


def load_saved_projects() -> list[str]:
    """加载已登记的项目工作区目录列表。"""
    return _normalize_str_list(get_setting("saved_projects", []))


def save_saved_projects(projects: list[str]) -> None:
    """原子保存已登记的项目工作区目录列表。"""
    set_setting("saved_projects", _normalize_str_list(projects))


def load_selected_project() -> str:
    """加载上次选中的项目工作区目录。"""
    raw: Any = get_setting("selected_project", "")
    return raw.strip() if isinstance(raw, str) else ""


def save_selected_project(project: str) -> None:
    """原子保存当前选中的项目工作区目录。"""
    set_setting("selected_project", project.strip())


def load_settled_sessions() -> list[str]:
    """加载已标记收尾的会话 ID 列表。"""
    return _normalize_str_list(get_setting("settled_sessions", []))


def save_settled_sessions(session_ids: list[str]) -> None:
    """原子保存已标记收尾的会话 ID 列表。"""
    set_setting("settled_sessions", _normalize_str_list(session_ids))


def load_sidebar_width() -> int:
    """加载侧边栏展开态宽度并钳制到合法区间。"""
    raw: Any = get_setting("sidebar_width", DEFAULT_SIDEBAR_WIDTH)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return DEFAULT_SIDEBAR_WIDTH
    return max(MIN_SIDEBAR_WIDTH, min(MAX_SIDEBAR_WIDTH, raw))


def save_sidebar_width(width: int) -> None:
    """将侧边栏展开态宽度钳制后原子持久化。"""
    clamped: int = max(MIN_SIDEBAR_WIDTH, min(MAX_SIDEBAR_WIDTH, int(width)))
    set_setting("sidebar_width", clamped)


def load_sidebar_collapsed() -> bool:
    """加载侧边栏是否处于 56px 折叠图标轨状态。"""
    return bool(get_setting("sidebar_collapsed", False))


def save_sidebar_collapsed(collapsed: bool) -> None:
    """原子保存侧边栏折叠状态。"""
    set_setting("sidebar_collapsed", bool(collapsed))


def load_collapsed_sections() -> list[str]:
    """加载左侧边栏已折叠的状态分区键列表（默认折叠收尾区）。"""
    raw: Any = get_setting("collapsed_sections", None)
    if raw is None:
        return ["settled"]
    return [key for key in _normalize_str_list(raw) if key in _VALID_SIDEBAR_SECTIONS]


def save_collapsed_sections(section_keys: list[str]) -> None:
    """原子保存左侧边栏已折叠的状态分区键列表（忽略未知分区键）。"""
    cleaned: list[str] = [
        key for key in _normalize_str_list(section_keys) if key in _VALID_SIDEBAR_SECTIONS
    ]
    set_setting("collapsed_sections", cleaned)


# --- 底层读写与规范化内部辅助 ---


def _load_settings() -> dict[str, Any]:
    """加载全部 UI 设置；文件缺失、JSON 损坏或读取失败时静默回退为空字典。"""
    filepath: Path = get_file_path(SETTING_FILENAME)
    if not filepath.exists():
        return {}

    try:
        with open(filepath, encoding="utf-8") as f:
            data: Any = json.load(f)
            return cast(dict[str, Any], data) if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {}


def _save_settings(data: dict[str, Any]) -> None:
    """将全部 UI 设置以原子写入方式落盘，防止写入中断导致配置损坏。"""
    write_json_atomic(get_file_path(SETTING_FILENAME), data)


def _normalize_str_list(raw: Any) -> list[str]:
    """规整并按首次出现顺序去重非空字符串列表。"""
    if not isinstance(raw, list):
        return []

    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned: str = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result
