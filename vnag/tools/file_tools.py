"""常用的文件系统函数工具，统一经 PathPolicy 强制路径安全边界。"""

from collections.abc import Iterator
import os
from pathlib import Path, PurePath
import traceback

import chardet

from vnag.local import LocalTool
from vnag.path_policy import (
    PathAccessError,
    PathMode,
    PathPolicy,
    resolve_path_policy,
)


def _detect_encoding(raw: bytes) -> str:
    """使用 chardet 检测字节内容编码。"""
    if not raw:
        return "utf-8"

    result: chardet.ResultDict = chardet.detect(raw)
    encoding: str | None = result.get("encoding")
    return encoding if encoding else "utf-8"


def _get_encoding(path: Path) -> str:
    """使用 chardet 检测文件编码；文件不存在或为空时默认 utf-8。"""
    if not path.is_file() or path.stat().st_size == 0:
        return "utf-8"

    with open(path, "rb") as f:
        raw_data: bytes = f.read()
        return _detect_encoding(raw_data)


def _resolve_path(path: str, mode: PathMode) -> tuple[Path, PathPolicy]:
    """经当前生效的 PathPolicy 解析并校验目标路径。"""
    policy: PathPolicy = resolve_path_policy()
    return policy.resolve(path, mode), policy


def _resolve_file(path: str, mode: PathMode) -> Path:
    """经 PathPolicy 校验路径权限，并确保目标为现有文件。"""
    abs_path, _ = _resolve_path(path, mode)
    if not abs_path.is_file():
        raise ValueError(f"路径 '{path}' 不是一个有效的文件。")

    return abs_path


def _is_terminal_symlink(path: str, cwd: Path) -> bool:
    """判断路径末级条目本身是否为符号链接（解析父目录但不解引用末级名称）。"""
    raw_path: Path = Path(path).expanduser()
    candidate: Path = raw_path if raw_path.is_absolute() else cwd / raw_path
    if candidate.name in ("", ".", ".."):
        return False
    parent_real: Path = Path(os.path.realpath(candidate.parent))
    return (parent_real / candidate.name).is_symlink()


def _load_text_file(abs_path: Path) -> tuple[str, str]:
    """按检测到的编码读取文本文件，并返回内容与编码。"""
    encoding: str = _get_encoding(abs_path)
    with open(abs_path, encoding=encoding) as f:
        return f.read(), encoding


def _read_text_safe(abs_path: Path) -> str:
    """读取文本文件，并拒绝包含空字节的明显二进制内容。"""
    raw: bytes = abs_path.read_bytes()
    if b"\x00" in raw:
        raise ValueError("二进制文件不可读（或包含空字节）。")

    encoding: str = _detect_encoding(raw)
    return raw.decode(encoding, errors="replace")


def _validate_glob_pattern(pattern: str) -> tuple[str, bool]:
    """校验并规范化 glob 模式，拒绝绝对路径、UNC、驱动器前缀、NUL 与 `..` 穿越。"""
    if not isinstance(pattern, str):
        raise PathAccessError(
            repr(pattern),
            f"匹配模式必须为 str，实际为 {type(pattern).__name__}",
        )

    if not pattern or not pattern.strip():
        raise ValueError("匹配模式 pattern 不能为空。")

    if "\x00" in pattern:
        raise PathAccessError(pattern, "匹配模式不能包含 NUL 字节")

    normalized: str = pattern.replace("\\", "/")
    if normalized.startswith("/"):
        raise PathAccessError(pattern, "匹配模式不能使用绝对路径或 UNC 路径")

    if ":" in normalized:
        raise PathAccessError(pattern, "匹配模式不能包含驱动器前缀或非法冒号")

    dir_only: bool = normalized.endswith("/")
    cleaned: str = normalized.rstrip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]

    segments: list[str] = cleaned.split("/")
    if any(seg == ".." for seg in segments):
        raise PathAccessError(pattern, "匹配模式禁止包含上级目录穿越 '..'")

    if not cleaned or cleaned == ".":
        raise ValueError("匹配模式 pattern 不能为空。")

    return cleaned, dir_only


def _glob_zero_depth_prefix(cleaned_pattern: str) -> str | None:
    """提取末尾独立 `/**` 的零层目录前缀（对齐 Path.glob 对 `dir/**` 的目录匹配语义）。"""
    prefix: str = cleaned_pattern
    while prefix.endswith("/**"):
        prefix = prefix.removesuffix("/**")
    if prefix != cleaned_pattern:
        return prefix
    return None


def _walk_allowed_tree(
    root: Path,
    policy: PathPolicy,
    *,
    max_depth: int | None = None,
) -> Iterator[tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]]:
    """
    在 PathPolicy 约束下遍历目录，剪除越界/受保护子目录与 Windows junction 递归。

    每次产出 `(allowed_dirs, allowed_files)`，条目为 `(raw_entry, resolved_entry)`。
    """
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir: Path = Path(dirpath)
        depth: int = len(current_dir.relative_to(root).parts)

        dirnames.sort()
        filenames.sort()

        allowed_dirs: list[tuple[Path, Path]] = []
        next_dirnames: list[str] = []
        for name in dirnames:
            sub: Path = current_dir / name
            try:
                resolved_sub: Path = policy.resolve(sub, "read")
            except PathAccessError:
                continue
            allowed_dirs.append((sub, resolved_sub))
            # os.walk(followlinks=False) 仅跳过符号链接，需额外阻止递归进入 Windows junction
            if not os.path.isjunction(sub) and (
                max_depth is None or depth < max_depth
            ):
                next_dirnames.append(name)
        dirnames[:] = next_dirnames

        allowed_files: list[tuple[Path, Path]] = []
        for name in filenames:
            candidate: Path = current_dir / name
            try:
                resolved_file: Path = policy.resolve(candidate, "read")
            except PathAccessError:
                continue
            allowed_files.append((candidate, resolved_file))

        yield allowed_dirs, allowed_files


def _iter_searchable_files(abs_path: Path, policy: PathPolicy) -> Iterator[Path]:
    """按 PathPolicy 边界流式产出单个文件或目录树下的全部可读文件。"""
    if abs_path.is_file():
        yield abs_path
        return

    for _, allowed_files in _walk_allowed_tree(abs_path, policy):
        for _, resolved_file in allowed_files:
            if resolved_file.is_file():
                yield resolved_file


def list_directory(path: str) -> str:
    """
    列出指定路径下的文件和目录。

    受 PathPolicy 只读边界约束，自动过滤越界符号链接、受保护运行目录与凭据文件。
    """
    try:
        abs_path, policy = _resolve_path(path, "read")
        if not abs_path.is_dir():
            return f"错误：路径 '{path}' 不是一个有效的目录。"

        items: list[str] = [
            item.name
            for item in abs_path.iterdir()
            if policy.is_allowed(item, "read")
        ]
        return f"目录 '{path}' 下的内容:\n" + "\n".join(items)
    except PathAccessError:
        raise
    except PermissionError as exc:
        return f"错误：{exc}"
    except Exception:
        return f"列出目录时发生未知错误: {traceback.format_exc()}"


def read_file(path: str) -> str:
    """
    读取指定路径的文本文件内容。

    受 PathPolicy 只读边界约束（默认锚定工作目录）。
    """
    try:
        abs_path: Path = _resolve_file(path, "read")
        content, _ = _load_text_file(abs_path)
        return content
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"读取文件时发生未知错误: {traceback.format_exc()}"


def read_file_snippet(path: str, offset: int = 0, limit: int = 200) -> str:
    """
    按行读取文件片段，并返回带 1-based 行号的内容。

    参数:
        path: 目标文件路径（受 PathPolicy 只读边界约束）。
        offset: 起始行索引，从 0 开始。
        limit: 返回行数，最大为 2000。
    """
    try:
        if offset < 0:
            return "错误：offset 不能小于 0。"
        if limit <= 0:
            return "错误：limit 必须大于 0。"

        abs_path: Path = _resolve_file(path, "read")
        text: str = _read_text_safe(abs_path)
        lines: list[str] = text.splitlines()
        snippet_limit: int = min(limit, 2000)
        chunk: list[str] = lines[offset: offset + snippet_limit]

        if not chunk:
            return f"选定范围内无内容（{path}）。"

        return "\n".join(
            f"{offset + index + 1:>6}\t{line}"
            for index, line in enumerate(chunk)
        )
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"读取文件片段时发生未知错误: {traceback.format_exc()}"


def write_file(path: str, content: str) -> str:
    """
    将文本内容写入到指定的文件。如果文件已存在，则会覆盖。

    受 PathPolicy 写入边界约束（限定工作目录内且禁止写入受保护目录与 .git/hooks）。
    """
    try:
        abs_path, _ = _resolve_path(path, "write")
        abs_path.parent.mkdir(parents=True, exist_ok=True)

        encoding: str = _get_encoding(abs_path)
        with open(abs_path, "w", encoding=encoding) as f:
            f.write(content)
        return f"成功将内容写入到文件 '{path}'。"
    except PathAccessError:
        raise
    except PermissionError as exc:
        return f"错误：{exc}"
    except Exception:
        return f"写入文件时发生未知错误: {traceback.format_exc()}"


def delete_file(path: str) -> str:
    """
    删除指定路径的文件。

    受 PathPolicy 写入边界约束，且拒绝删除末级符号链接以防误删链接指向的真实文件。
    """
    try:
        abs_path, policy = _resolve_path(path, "write")
        if _is_terminal_symlink(path, policy.cwd):
            raise PathAccessError(path, "禁止通过 delete_file 删除符号链接")
        if not abs_path.is_file():
            raise ValueError(f"路径 '{path}' 不是一个有效的文件。")

        abs_path.unlink()
        return f"成功删除文件 '{path}'。"
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"删除文件时发生未知错误: {traceback.format_exc()}"


def check_file(path: str) -> str:
    """
    检查指定路径的文件是否存在，并返回基本信息。

    受 PathPolicy 只读边界约束。

    参数:
        path (str): 要检查的文件路径。

    返回:
        str: 文件的存在状态和大小信息。
    """
    try:
        abs_path, _ = _resolve_path(path, "read")
        if abs_path.is_file():
            size: int = abs_path.stat().st_size
            return f"文件存在: '{path}' (大小: {size} 字节)"
        elif abs_path.is_dir():
            return f"路径存在但是目录: '{path}'"
        else:
            return f"文件不存在: '{path}'"
    except PathAccessError:
        raise
    except PermissionError as exc:
        return f"错误：{exc}"
    except Exception:
        return f"检查文件时发生未知错误: {traceback.format_exc()}"


def glob_files(path: str, pattern: str) -> str:
    """
    根据给定的模式和路径，匹配符合条件的文件或目录。

    受 PathPolicy 只读边界约束，自动剪除越界链接、受保护运行目录与凭据文件。
    """
    try:
        abs_path, policy = _resolve_path(path, "read")
        if not abs_path.is_dir():
            return f"错误：路径 '{path}' 不是一个有效的目录。"

        cleaned_pattern, dir_only = _validate_glob_pattern(pattern)
        zero_depth_prefix: str | None = _glob_zero_depth_prefix(cleaned_pattern)
        max_depth: int | None = (
            None if "**" in cleaned_pattern else cleaned_pattern.count("/")
        )

        matched: list[Path] = []
        # 与 Path.glob() 一致：独立的 `**` / `**/`（含连续 `**/**`）包含搜索根目录本身
        if cleaned_pattern == "**" or zero_depth_prefix == "**":
            matched.append(abs_path)

        for allowed_dirs, allowed_files in _walk_allowed_tree(
            abs_path,
            policy,
            max_depth=max_depth,
        ):
            for raw_dir, resolved_dir in allowed_dirs:
                rel_path: PurePath = raw_dir.relative_to(abs_path)
                if rel_path.full_match(cleaned_pattern) or (
                    zero_depth_prefix is not None
                    and rel_path.full_match(zero_depth_prefix)
                ):
                    matched.append(resolved_dir)

            if not dir_only:
                for raw_file, resolved_file in allowed_files:
                    rel_path = raw_file.relative_to(abs_path)
                    if rel_path.full_match(cleaned_pattern):
                        matched.append(resolved_file)

        return f"符合模式 '{pattern}' 的文件:\n" + "\n".join(
            str(item) for item in matched
        )
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"匹配文件时发生未知错误: {traceback.format_exc()}"


def search_content(path: str, content: str) -> str:
    """
    在指定路径下搜索包含指定内容的文件。

    受 PathPolicy 只读边界约束，自动跳过越界链接、受保护运行目录与凭据文件。
    """
    try:
        abs_path, policy = _resolve_path(path, "read")
        if not abs_path.is_file() and not abs_path.is_dir():
            return f"错误：路径 '{path}' 不是一个有效的文件或目录。"

        files: list[Path] = []
        skipped_count: int = 0
        for file in _iter_searchable_files(abs_path, policy):
            encoding: str = _get_encoding(file)
            try:
                if content in file.read_text(encoding=encoding):
                    files.append(file)
            except Exception:
                skipped_count += 1

        result: str = (
            f"包含内容 '{content}' 的文件:\n"
            + "\n".join(str(file) for file in files)
        )
        if skipped_count:
            result += f"\n已跳过 {skipped_count} 个不可读文件。"
        return result
    except PathAccessError:
        raise
    except PermissionError as exc:
        return f"错误：{exc}"
    except Exception:
        return f"搜索内容时发生未知错误: {traceback.format_exc()}"


def replace_content(
    path: str,
    old_content: str,
    new_content: str,
    *,
    replace_all: bool = True,
    expected_occurrences: int | None = None,
) -> str:
    """
    替换指定文件中的内容。

    受 PathPolicy 写入边界约束。

    推荐用法:
        - 唯一替换: replace_all=True, expected_occurrences=1
        - 恰好 k 处全部替换: replace_all=True, expected_occurrences=k
        - 只替换第一处且必须唯一: replace_all=False, expected_occurrences=1
    """
    try:
        if old_content == "":
            return "错误：old_content 不能为空。"
        if expected_occurrences is not None and expected_occurrences < 0:
            return "错误：expected_occurrences 不能小于 0。"

        abs_path: Path = _resolve_file(path, "write")
        content, encoding = _load_text_file(abs_path)
        match_count: int = content.count(old_content)

        if (
            expected_occurrences is not None
            and match_count != expected_occurrences
        ):
            return (
                f"错误：文件 '{path}' 中共匹配 {match_count} 处，"
                f"预期为 {expected_occurrences} 处。"
            )

        if expected_occurrences == 0:
            return f"匹配次数为 0，文件 '{path}' 未修改。"

        if replace_all:
            updated_content: str = content.replace(old_content, new_content)
            replace_summary: str = "已全部替换"
        else:
            updated_content = content.replace(old_content, new_content, 1)
            replace_summary = "仅替换第一处"

        with open(abs_path, "w", encoding=encoding) as f:
            f.write(updated_content)

        return (
            f"成功替换文件 '{path}' 中的内容"
            f"（写前匹配 {match_count} 处，{replace_summary}）。"
        )
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"替换内容时发生未知错误: {traceback.format_exc()}"


def replace_line_block(
    path: str,
    start_line: int,
    end_line: int,
    new_content: str,
) -> str:
    """
    按 1-based 闭区间替换文件行块。

    受 PathPolicy 写入边界约束。会删除第 start_line 到 end_line 行，
    并在原位置插入 new_content；该工具会按统一换行重组内容，写回后可能改变原文件的换行风格。
    """
    try:
        if start_line < 1:
            return "错误：start_line 必须大于等于 1。"
        if end_line < start_line:
            return "错误：end_line 不能小于 start_line。"

        abs_path: Path = _resolve_file(path, "write")
        content, encoding = _load_text_file(abs_path)
        lines: list[str] = content.splitlines()

        if end_line > len(lines):
            return (
                f"错误：行号范围无效，文件 '{path}' "
                f"只有 {len(lines)} 行。"
            )

        insert_lines: list[str] = new_content.splitlines()
        updated_lines: list[str] = (
            lines[:start_line - 1] + insert_lines + lines[end_line:]
        )
        updated_content: str = "\n".join(updated_lines)

        with open(abs_path, "w", encoding=encoding) as f:
            f.write(updated_content)

        return f"成功替换文件 '{path}' 的第 {start_line} 到 {end_line} 行。"
    except PathAccessError:
        raise
    except (ValueError, PermissionError) as exc:
        return f"错误：{exc}"
    except Exception:
        return f"按行替换内容时发生未知错误: {traceback.format_exc()}"


# 注册工具
list_directory_tool: LocalTool = LocalTool(list_directory, concurrency_safe=True)

read_file_tool: LocalTool = LocalTool(read_file, concurrency_safe=True)

read_file_snippet_tool: LocalTool = LocalTool(read_file_snippet, concurrency_safe=True)

write_file_tool: LocalTool = LocalTool(write_file)

delete_file_tool: LocalTool = LocalTool(delete_file)

check_file_tool: LocalTool = LocalTool(check_file, concurrency_safe=True)

glob_files_tool: LocalTool = LocalTool(glob_files, concurrency_safe=True)

search_content_tool: LocalTool = LocalTool(search_content, concurrency_safe=True)

replace_content_tool: LocalTool = LocalTool(replace_content)

replace_line_block_tool: LocalTool = LocalTool(replace_line_block)
