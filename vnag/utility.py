"""
通用路径与文件读写工具。

本模块严格保持零导入副作用：导入时不创建目录、不读取用户目录、不修改 sys.path。
"""

import json
from pathlib import Path
from typing import Any

DEFAULT_HOME_DIR_NAME: str = ".vnag"


def get_default_home_dir() -> Path:
    """
    返回默认运行目录路径（不创建目录）。
    """
    return Path.home() / DEFAULT_HOME_DIR_NAME


def resolve_home_dir(home_dir: str | Path | None = None) -> Path:
    """
    解析运行目录路径（不创建目录）。

    未显式指定时回退至默认用户运行目录；显式传入时展开用户主目录并解析为绝对路径。
    """
    if home_dir is None:
        return get_default_home_dir()
    return Path(home_dir).expanduser().resolve()


def ensure_dir(path: str | Path) -> Path:
    """
    确保目标目录存在并返回解析后的路径对象。
    """
    target: Path = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_file_path(home_dir: Path, filename: str) -> Path:
    """
    返回指定运行目录下的文件路径（不创建目录）。
    """
    return home_dir / filename


def get_folder_path(
    home_dir: Path,
    folder_name: str,
    *,
    create: bool = False,
) -> Path:
    """
    返回指定运行目录下的子目录路径。

    仅当 create 为 True 时才创建目录。
    """
    folder_path: Path = home_dir / folder_name
    if create:
        folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path


def load_json(path: str | Path) -> dict[str, Any]:
    """
    从指定路径读取 JSON 对象；文件不存在时返回空字典。
    """
    filepath: Path = Path(path)
    if not filepath.exists():
        return {}

    with filepath.open("r", encoding="utf-8") as f:
        data: Any = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"JSON 文件根元素必须是对象: {filepath}")

    return data


def save_json(path: str | Path, data: dict[str, Any] | list[Any]) -> None:
    """
    将 JSON 数据以 UTF-8 编码写入指定路径，按需自动创建父目录。
    """
    filepath: Path = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def read_text_file(path: str | Path) -> str:
    """
    使用 UTF-8 编码读取文本文件。
    """
    return Path(path).read_text(encoding="utf-8")


def write_text_file(path: str | Path, content: str) -> None:
    """
    使用 UTF-8 编码写入文本文件，按需自动创建父目录。
    """
    filepath: Path = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(content, encoding="utf-8")
