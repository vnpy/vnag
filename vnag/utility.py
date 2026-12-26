"""通用路径解析与文件读写工具，保持零导入副作用。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Final, TYPE_CHECKING

DEFAULT_HOME_DIR_NAME: Final[str] = ".vnag"  # 默认运行数据目录名

_active_home_dir: ContextVar[Path | None] = ContextVar(  # 当前调用上下文激活的隔离运行目录
    "vnag_active_home_dir",
    default=None,
)

# 仅向类型检查器声明旧版目录常量，运行时由文末 __getattr__ 按需延迟解析
if TYPE_CHECKING:
    WORKING_DIR: Path
    TEMP_DIR: Path
    PROFILE_DIR: Path
    SESSION_DIR: Path


def _detect_default_dirs(temp_name: str = DEFAULT_HOME_DIR_NAME) -> tuple[Path, Path]:
    """探测默认工作目录与运行目录路径（纯路径计算，不创建目录）。"""
    cwd: Path = Path.cwd()
    cwd_temp: Path = cwd / temp_name
    if cwd_temp.exists():  # 工作区存在局部 .vnag 时优先使用，避免触碰用户主目录
        return cwd, cwd_temp

    home_path: Path = Path.home()
    return home_path, home_path / temp_name


def get_default_home_dir() -> Path:
    """返回默认用户运行目录（`~/.vnag`）路径（不创建目录）。"""
    return Path.home() / DEFAULT_HOME_DIR_NAME


def get_working_dir() -> Path:
    """返回默认工作目录路径（不创建目录）。"""
    return _detect_default_dirs()[0]


def get_temp_dir() -> Path:
    """返回默认运行数据目录（`.vnag`）路径（不创建目录）。"""
    return _detect_default_dirs()[1]


def get_active_home_dir() -> Path | None:
    """返回当前上下文显式激活的隔离运行目录；未激活时返回 None。"""
    return _active_home_dir.get()


@contextmanager
def use_home_dir(home_dir: str | Path | None) -> Iterator[None]:
    """在当前调用上下文临时绑定隔离运行目录，退出时自动恢复。"""
    resolved: Path | None = (
        Path(home_dir).expanduser().resolve()
        if home_dir is not None
        else None
    )
    token: Token[Path | None] = _active_home_dir.set(resolved)
    try:
        yield
    finally:
        _active_home_dir.reset(token)


def resolve_home_dir(home_dir: str | Path | None = None) -> Path:
    """
    解析运行数据目录路径（不创建目录）。

    显式传入时展开 `~` 并解析为绝对路径；未指定时优先采用上下文激活的隔离目录，
    否则沿用旧路径探测规则（当前目录 `.vnag` 优先，或回退用户主目录 `.vnag`）。
    """
    if home_dir is not None:
        return Path(home_dir).expanduser().resolve()

    active: Path | None = _active_home_dir.get()
    if active is not None:
        return active

    return get_temp_dir()


def get_profile_dir(home_dir: str | Path | None = None) -> Path:
    """返回智能体配置目录路径（不创建目录）。"""
    return resolve_home_dir(home_dir) / "profile"


def get_session_dir(home_dir: str | Path | None = None) -> Path:
    """返回会话持久化目录路径（不创建目录）。"""
    return resolve_home_dir(home_dir) / "session"


def get_file_path(
    filename: str,
    *,
    home_dir: str | Path | None = None,
) -> Path:
    """返回运行数据目录下的文件路径（不创建目录）。"""
    return resolve_home_dir(home_dir) / filename


def get_folder_path(
    folder_name: str,
    *,
    home_dir: str | Path | None = None,
    create: bool = True,
) -> Path:
    """返回运行数据目录下的子目录路径；`create=True` 时按需创建。"""
    folder_path: Path = resolve_home_dir(home_dir) / folder_name
    if create:
        folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path


def load_json(
    filename: str,
    *,
    home_dir: str | Path | None = None,
) -> dict[str, Any]:
    """从运行数据目录读取 JSON 对象；文件不存在时返回空字典。"""
    filepath: Path = get_file_path(filename, home_dir=home_dir)
    if not filepath.exists():
        return {}

    with open(filepath, encoding="UTF-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


def write_text_atomic(path: str | Path, content: str) -> None:
    """以同目录临时文件 + flush/fsync + os.replace 原子写入 UTF-8 文本文件。"""
    filepath: Path = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=filepath.parent,  # 保障 1：同目录建临时文件，确保与目标位于同一文件系统
            prefix=f".{filepath.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())  # 保障 2：刷盘持久化后再替换，防掉电残留半截文件

        os.replace(tmp_path, filepath)  # 保障 3：同文件系统原子替换目标文件
    except BaseException:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def write_json_atomic(
    path: str | Path,
    data: dict[str, Any] | list[Any],
    *,
    indent: int = 4,
) -> None:
    """以同目录临时文件 + flush/fsync + os.replace 原子写入 JSON 文件。"""
    payload: str = json.dumps(data, indent=indent, ensure_ascii=False)
    write_text_atomic(path, payload)


def save_json(
    filename: str,
    data: dict[str, Any] | list[Any],
    *,
    home_dir: str | Path | None = None,
) -> None:
    """向运行数据目录原子写入 JSON 文件，按需自动创建父目录。"""
    filepath: Path = get_file_path(filename, home_dir=home_dir)
    write_json_atomic(filepath, data)


def read_text_file(path: str | Path) -> str:
    """读取文本文件，使用 UTF-8 编码。"""
    p: Path = Path(path)
    return p.read_text(encoding="utf-8")


def write_text_file(path: str | Path, content: str) -> None:
    """写入文本文件，使用 UTF-8 编码（按需创建父目录并覆盖写）。"""
    p: Path = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


_COMPAT_DIR_GETTERS: Final[dict[str, Callable[[], Path]]] = {  # 旧版模块级目录常量到延迟解析函数的兼容映射
    "WORKING_DIR": get_working_dir,
    "TEMP_DIR": resolve_home_dir,
    "PROFILE_DIR": get_profile_dir,
    "SESSION_DIR": get_session_dir,
}


def __getattr__(name: str) -> Path:
    """通过 PEP 562 兼容旧版目录常量导入，且不创建目录或文件。"""
    getter: Callable[[], Path] | None = _COMPAT_DIR_GETTERS.get(name)
    if getter is not None:
        return getter()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """返回模块公开属性列表（含 PEP 562 兼容目录常量）。"""
    return sorted(set(globals().keys()) | set(_COMPAT_DIR_GETTERS.keys()))
