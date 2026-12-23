"""PySide6 GUI 用户界面偏好设置原子读写模块。"""

import json
from pathlib import Path
from typing import Any, cast

from ..utility import TEMP_DIR, get_file_path, write_json_atomic


# UI 偏好配置文件名及默认路径（落盘于 .vnag/ui_setting.json）
SETTING_FILENAME: str = "ui_setting.json"
SETTING_FILEPATH: Path = TEMP_DIR.joinpath(SETTING_FILENAME)


def _load_settings() -> dict[str, Any]:
    """加载全部 UI 设置；文件缺失、JSON 损坏或读取失败时静默回退为空字典。"""
    filepath: Path = get_file_path(SETTING_FILENAME)
    if not filepath.exists():
        return {}

    try:
        with open(filepath, encoding="utf-8") as f:
            return cast(dict[str, Any], json.load(f))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_settings(data: dict[str, Any]) -> None:
    """将全部 UI 设置以原子写入方式落盘，防止写入中断导致配置损坏。"""
    write_json_atomic(get_file_path(SETTING_FILENAME), data)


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
    """加载页面缩放倍数。"""
    return cast(float, get_setting("zoom_factor", 1.0))


def save_zoom_factor(zoom_factor: float) -> None:
    """保存页面缩放倍数。"""
    set_setting("zoom_factor", zoom_factor)


def load_font_family() -> str:
    """加载界面字体名称。"""
    return cast(str, get_setting("font_family", "微软雅黑"))


def save_font_family(font_family: str) -> None:
    """保存界面字体名称。"""
    set_setting("font_family", font_family)


def load_font_size() -> int:
    """加载界面字体大小。"""
    return cast(int, get_setting("font_size", 16))


def save_font_size(font_size: int) -> None:
    """保存界面字体大小。"""
    set_setting("font_size", font_size)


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
