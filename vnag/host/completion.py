"""桌面与终端输入框共用的工作区路径补全。"""

from contextlib import suppress
from pathlib import Path
import re
from typing import Final

_AT_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?:^|\s)@([^\s]*)$")
_IGNORED_NAMES: Final[frozenset[str]] = frozenset({"__pycache__", "node_modules"})


def extract_at_path_partial(text_before_cursor: str) -> tuple[int, str] | None:
    """从光标前文本末尾提取 `@<partial>` 片段，返回 `(@ 字符偏移, partial)`。"""
    match: re.Match[str] | None = _AT_TOKEN_PATTERN.search(text_before_cursor)
    if match is None:
        return None

    at_offset: int = match.start(1) - 1
    return at_offset, match.group(1)


def match_workspace_paths(cwd: Path, partial: str, *, limit: int = 30) -> list[str]:
    """
    基于工作区 `cwd` 匹配 `@` 相对路径候选项（目录追加 `/`）。

    拒绝绝对路径、`..` 穿越与越界符号链接，默认跳过隐藏目录/文件与 `__pycache__`。
    """
    normalized: str = partial.replace("\\", "/")
    if Path(normalized).anchor or ".." in Path(normalized).parts:
        return []

    directory, _, prefix = normalized.rpartition("/")
    prefix = prefix.lower()
    resolved_cwd = cwd.resolve()
    with suppress(OSError, ValueError):
        resolved_dir = (resolved_cwd / directory).resolve()
        if not resolved_dir.is_relative_to(resolved_cwd) or not resolved_dir.is_dir():
            return []

        results: list[str] = []
        entries = sorted(
            resolved_dir.iterdir(),
            key=lambda entry: (not entry.is_dir(), entry.name.lower()),
        )
        for entry in entries:
            if entry.name.startswith(".") or entry.name in _IGNORED_NAMES or not entry.name.lower().startswith(prefix):
                continue

            with suppress(OSError, ValueError):
                if not entry.resolve().is_relative_to(resolved_cwd):
                    continue
                relative_path: str = entry.relative_to(resolved_cwd).as_posix()
                if entry.is_dir():
                    relative_path += "/"
                results.append(relative_path)
                if len(results) >= limit:
                    break

        return results

    return []
