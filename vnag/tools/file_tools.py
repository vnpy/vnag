"""常用的文件系统与本地检索函数工具，统一经 PathPolicy 强制路径安全边界。"""

from collections.abc import Iterator, Mapping
import os
from pathlib import Path, PurePath
import traceback
from typing import Final

import chardet

from vnag.local import LocalTool
from vnag.object import ToolError, ToolOutput
from vnag.path_policy import (
    PathAccessError,
    PathMode,
    PathPolicy,
    resolve_path_policy,
)
from vnag.tools._image import IMAGE_MAX_BYTES, read_image_sync
from vnag.tools._local_search import (
    run_glob_sync,
    run_grep_sync,
    validate_relative_glob,
)
from vnag.tools._patch import (
    apply_patch_sync,
    atomic_write_text,
    check_not_binary,
    ensure_regular_file,
    is_terminal_symlink,
)
from vnag.tools.spill import slice_utf8_head

READ_DEFAULT_OFFSET: Final[int] = 1
READ_DEFAULT_LIMIT: Final[int] = 2000
READ_MAX_LINE_LENGTH: Final[int] = 2000
READ_MAX_BYTES: Final[int] = 50 * 1024


def _detect_encoding(raw: bytes) -> str:
    """使用 chardet 检测字节内容编码。"""
    if not raw:
        return "utf-8"

    result: Mapping[str, object] = chardet.detect(raw)
    encoding: object = result.get("encoding")
    return encoding if isinstance(encoding, str) and encoding else "utf-8"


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


def _load_text_file(
    abs_path: Path,
    *,
    preserve_newlines: bool = False,
) -> tuple[str, str]:
    """按检测到的编码读取文本文件；需要原地替换写回时可保留原始 CRLF/LF 换行。"""
    encoding: str = _get_encoding(abs_path)
    newline: str | None = "" if preserve_newlines else None
    with open(abs_path, encoding=encoding, newline=newline) as f:
        return f.read(), encoding


def _read_text_safe(abs_path: Path) -> str:
    """读取文本文件，并拒绝包含空字节的明显二进制内容。"""
    raw: bytes = abs_path.read_bytes()
    if b"\x00" in raw:
        raise ValueError("二进制文件不可读（或包含空字节）。")

    encoding: str = _detect_encoding(raw)
    return raw.decode(encoding, errors="replace")


def _read_windowed_file(
    target: Path,
    display_path: str,
    *,
    offset: int,
    limit: int,
    max_line_length: int = READ_MAX_LINE_LENGTH,
    max_bytes: int = READ_MAX_BYTES,
) -> tuple[list[tuple[int, str]], int, bool]:
    """
    按有界流式窗口读取 UTF-8 文本行并严格控制最终渲染输出不超过 max_bytes。

    预留路径头与最坏续读页脚的 UTF-8 字节预算，每行按 `{line_no}: {text}` 渲染字节累计。
    """
    check_not_binary(target, display_path)

    # 预留顶部路径行、正文与页脚分隔空行及最坏续读页脚的字节预算
    worst_end: int = offset + limit
    worst_footer: str = (
        f"\n\n(Output capped. Showing lines {offset}-{worst_end}. "
        f"Use offset={worst_end + 1} to continue.)"
    )
    overhead_bytes: int = (
        len(f"{display_path}\n".encode())
        + len(worst_footer.encode())
        + 16
    )
    body_budget: int = max(0, max_bytes - overhead_bytes)

    selected: list[tuple[int, str]] = []
    total_lines: int = 0
    output_bytes: int = 0
    truncated_by_bytes: bool = False
    line_cap: int = max_line_length + 2
    line_buf: list[str] = []
    line_buf_len: int = 0
    line_has_text: bool = False

    def _wants_next() -> bool:
        return (
            not truncated_by_bytes
            and total_lines + 1 >= offset
            and len(selected) < limit
        )

    def _flush_line() -> None:
        nonlocal total_lines, output_bytes, truncated_by_bytes
        nonlocal line_buf, line_buf_len

        wanted: bool = _wants_next()
        total_lines += 1
        raw_line: str = "".join(line_buf)
        line_buf = []
        line_buf_len = 0

        if not wanted:
            return

        if raw_line.endswith("\r"):
            raw_line = raw_line[:-1]

        if len(raw_line) > max_line_length:
            text: str = (
                f"{raw_line[:max_line_length]}... "
                f"(line truncated to {max_line_length} chars)"
            )
        else:
            text = raw_line

        prefix: str = f"{total_lines}: "
        prefix_bytes: int = len(prefix.encode())
        rendered_bytes: int = len(f"{prefix}{text}".encode()) + (
            1 if selected else 0
        )
        if output_bytes + rendered_bytes > body_budget:
            # 窗口首行即超出剩余预算时，截断首行文本以保证续读 offset 严格递增
            if not selected and body_budget > prefix_bytes + 20:
                allowed_text_bytes: int = body_budget - prefix_bytes - 18
                clipped: str = (
                    slice_utf8_head(text, allowed_text_bytes) + "... (truncated)"
                )
                output_bytes += len(f"{prefix}{clipped}".encode())
                selected.append((total_lines, clipped))
            truncated_by_bytes = True
            return

        output_bytes += rendered_bytes
        selected.append((total_lines, text))

    def _append_piece(chunk: str, start: int, stop: int) -> None:
        nonlocal line_buf_len
        if _wants_next() and line_buf_len < line_cap:
            piece: str = chunk[start : min(stop, start + line_cap - line_buf_len)]
            if piece:
                line_buf.append(piece)
                line_buf_len += len(piece)

    # 分块流式扫描：在目标窗口外只计行数不缓存正文，防止超大单行撑爆内存
    try:
        with target.open("r", encoding="utf-8", newline="\n") as f:
            while True:
                chunk: str = f.read(65_536)
                if not chunk:
                    break
                start: int = 0
                while True:
                    nl_pos: int = chunk.find("\n", start)
                    if nl_pos == -1:
                        break
                    _append_piece(chunk, start, nl_pos)
                    _flush_line()
                    line_has_text = False
                    start = nl_pos + 1

                # 保存跨 64 KiB 块边界的残行片段，待遇到下一个换行或 EOF 时冲刷
                if start < len(chunk):
                    line_has_text = True
                    _append_piece(chunk, start, len(chunk))
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法读取 "{display_path}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{display_path}": {exc}') from exc

    # 文件末尾无换行时冲刷最后一段残行
    if line_has_text:
        _flush_line()

    if not truncated_by_bytes and offset > total_lines and not (
        total_lines == 0 and offset == 1
    ):
        raise ToolError(
            f'offset={offset} 超出文件 "{display_path}" 总行数范围（共 {total_lines} 行）。'
        )

    return selected, total_lines, truncated_by_bytes


def _format_windowed_read(
    display_path: str,
    lines: list[tuple[int, str]],
    *,
    offset: int,
    total_lines: int,
    truncated_by_bytes: bool,
) -> str:
    """将 1-based 窗口读取结果格式化为带行号和续读/文件尾提示的文本。"""
    end_line: int = lines[-1][0] if lines else max(0, offset - 1)
    if truncated_by_bytes:
        footer: str = (
            f"(Output capped. Showing lines {offset}-{end_line}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    elif end_line < total_lines:
        footer = (
            f"(Showing lines {offset}-{end_line} of {total_lines}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {total_lines} lines)"

    if lines:
        numbered: str = "\n".join(f"{num}: {text}" for num, text in lines)
        return f"{display_path}\n{numbered}\n\n{footer}"
    return f"{display_path}\n{footer}"


def _validate_glob_pattern(pattern: str) -> tuple[str, bool]:
    """校验并规范化旧版 glob_files 模式，复用基础相对路径校验并提取目录标记。"""
    try:
        normalized: str = validate_relative_glob(pattern, "匹配模式")
    except ToolError as exc:
        raise ValueError("匹配模式 pattern 不能为空。") from exc

    dir_only: bool = normalized.endswith("/")
    cleaned: str = normalized.rstrip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]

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


def read(
    path: str,
    offset: int = READ_DEFAULT_OFFSET,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """
    按 1-based 行号分页读取工作区内的 UTF-8 文本文件片段（默认第 1 行起最多 2000 行，输出上限 50 KiB）。

    适用于查看源码、配置、日志与大文件局部；输出带行号及续读 `offset` 提示，单行超 2000 字符会截断。
    不支持读取二进制文件、目录或越界路径；查看超大文件请结合 `offset`/`limit` 或先用 `file-tools_grep` 定位。
    """
    if isinstance(offset, bool) or offset < 1:
        raise ToolError("offset 必须为大于等于 1 的整数。")
    if isinstance(limit, bool) or limit < 1:
        raise ToolError("limit 必须为大于等于 1 的整数。")

    abs_path, _ = _resolve_path(path, "read")
    display_path: str = str(abs_path)
    ensure_regular_file(abs_path, display_path)

    lines, total_lines, truncated_by_bytes = _read_windowed_file(
        abs_path,
        display_path,
        offset=offset,
        limit=limit,
    )
    return _format_windowed_read(
        display_path,
        lines,
        offset=offset,
        total_lines=total_lines,
        truncated_by_bytes=truncated_by_bytes,
    )


def edit(
    path: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
) -> str:
    """
    精确替换工作区内单个 UTF-8 文本文件中的字面片段并原子写盘。

    适用于已有文件的定向局部修改；`old_string` 必须与原内容完全一致（含缩进与换行）。
    默认要求唯一匹配，匹配 0 处或未设 `replace_all=True` 出现多处匹配时均会报错；多文件改动请使用 `file-tools_apply-patch`。
    """
    if not old_string:
        raise ToolError("old_string 不能为空。")
    if old_string == new_string:
        raise ToolError("old_string 与 new_string 不能相同。")

    abs_path, _ = _resolve_path(path, "write")
    display_path: str = str(abs_path)
    ensure_regular_file(abs_path, display_path)
    check_not_binary(abs_path, display_path)

    try:
        with abs_path.open("r", encoding="utf-8", newline="") as f:
            before: str = f.read()
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法编辑 "{display_path}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{display_path}": {exc}') from exc

    count: int = before.count(old_string)
    if count == 0:
        raise ToolError(
            f'未在文件 "{display_path}" 中找到 old_string，请重新读取文件核对缩进与内容。'
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f'old_string 在文件 "{display_path}" 中匹配了 {count} 处；'
            "请补充更多上下文以唯一匹配，或设置 replace_all=True 全部替换。"
        )

    after: str = (
        before.replace(old_string, new_string)
        if replace_all
        else before.replace(old_string, new_string, 1)
    )
    try:
        atomic_write_text(abs_path, after)
    except OSError as exc:
        raise ToolError(f'写入文件失败 "{display_path}": {exc}') from exc

    if replace_all:
        return f"成功更新文件 '{display_path}'（已替换全部 {count} 处匹配）。"
    return f"成功更新文件 '{display_path}'（已唯一替换 1 处匹配）。"


def apply_patch(patch: str) -> str:
    """
    按 `*** Begin Patch` ... `*** End Patch` 格式一次性完成多文件新增、修改、移动或删除。

    适用于跨文件联动改造或多处集中补丁；全量预检通过后才落盘，任一文件或上下文不匹配则整批拒绝。
    单文件局部改动请优先使用 `file-tools_edit`。
    """
    policy: PathPolicy = resolve_path_policy()
    return apply_patch_sync(patch, policy)


def glob(pattern: str, path: str = ".") -> str:
    """
    按 glob 模式在工作区内查找匹配文件路径（仅返回普通文件，按修改时间排序，默认最多展示 100 条）。

    适用于按文件名、扩展名或目录结构定位文件（如 `**/*.py`、`src/*.json`）；
    按文件内容搜索请使用 `file-tools_grep`。
    """
    policy: PathPolicy = resolve_path_policy()
    return run_glob_sync(pattern, path, policy)


def grep(pattern: str, path: str = ".", include: str = "") -> str:
    """
    使用正则表达式搜索工作区文本文件内容，按文件分组返回行号与命中预览（默认最多展示 250 条）。

    适用于定位符号定义、调用点或报错信息；可通过 `include` 指定单个相对 glob 过滤文件（如 `*.py`）。
    """
    policy: PathPolicy = resolve_path_policy()
    return run_grep_sync(pattern, path, include, policy)


def read_image(path: str) -> ToolOutput:
    """
    读取工作区内的本地图片文件（支持 PNG、JPEG、GIF、WebP，单图上限 5 MiB），并以图像附件回传模型。

    适用于查看截图、图表、扫描件、渲染后的 PDF 页面等视觉内容；按文件真实魔数校验格式与尺寸，
    拒绝目录、越界路径、超大文件与非图片文件。读取文本或代码请使用 `file-tools_read`。
    """
    policy: PathPolicy = resolve_path_policy()
    return read_image_sync(path, policy, max_bytes=IMAGE_MAX_BYTES)


def list_directory(path: str) -> str:
    """
    列出指定路径下的文件和目录。

    受 PathPolicy 只读边界约束，自动过滤越界符号链接、受保护运行目录与凭据文件；
    目标不存在、非目录或读取失败时抛出 ToolError。
    """
    abs_path, policy = _resolve_path(path, "read")
    try:
        if not abs_path.exists():
            raise ToolError(f"目录不存在: '{path}'。")
        if not abs_path.is_dir():
            raise ToolError(f"路径 '{path}' 不是一个有效的目录。")

        items: list[str] = [
            item.name
            for item in abs_path.iterdir()
            if policy.is_allowed(item, "read")
        ]
    except OSError as exc:
        raise ToolError(f"列出目录 '{path}' 失败: {exc}") from exc

    return f"目录 '{path}' 下的内容:\n" + "\n".join(items)


def read_file(
    path: str,
    offset: int | None = None,
    limit: int | None = None,
) -> str:
    """
    读取指定路径的文本文件内容（可选 1-based 行号与行数窗口读取）。

    未传入 offset/limit 时保持旧版全文读取与 chardet 编码探测兼容（不做 NUL 二进制预检）；
    传入任一参数时按 1-based 行号与 50 KiB 上限执行有界 UTF-8 窗口读取。文件不存在、非普通文件
    或读取/解码失败时抛出 ToolError。
    """
    if offset is not None or limit is not None:
        return read(
            path,
            offset=READ_DEFAULT_OFFSET if offset is None else offset,
            limit=READ_DEFAULT_LIMIT if limit is None else limit,
        )

    abs_path, _ = _resolve_path(path, "read")
    ensure_regular_file(abs_path, path)
    try:
        content, _ = _load_text_file(abs_path)
        return content
    except (OSError, UnicodeError, LookupError) as exc:
        raise ToolError(f"读取文件 '{path}' 失败: {exc}") from exc


def read_file_snippet(path: str, offset: int = 0, limit: int = 200) -> str:
    """
    按 0-based 行索引读取文件片段，并返回带 1-based 行号的内容（旧版兼容入口）。

    采用 chardet 探测编码并容错解码，同时拒绝含空字节的二进制文件；参数非法、文件不存在、
    目标为二进制或非普通文件、或读取/编码表查找失败时抛出 ToolError。
    """
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ToolError("offset 不能小于 0。")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ToolError("limit 必须大于 0。")

    abs_path, _ = _resolve_path(path, "read")
    ensure_regular_file(abs_path, path)
    try:
        text: str = _read_text_safe(abs_path)
    except (ValueError, OSError, LookupError) as exc:
        raise ToolError(f"读取文件片段 '{path}' 失败: {exc}") from exc

    lines: list[str] = text.splitlines()
    snippet_limit: int = min(limit, 2000)
    chunk: list[str] = lines[offset : offset + snippet_limit]

    if not chunk:
        return f"选定范围内无内容（{path}）。"

    return "\n".join(
        f"{offset + index + 1:>6}\t{line}"
        for index, line in enumerate(chunk)
    )


def write_file(path: str, content: str) -> str:
    """
    在工作区内新建文件或整文件覆盖写入文本内容（自动创建缺失父目录并原子落盘）。

    适用于创建新文件或整篇重写；对已有文件做局部修改请优先使用 `file-tools_edit` 或 `file-tools_apply-patch`。
    """
    abs_path, _ = _resolve_path(path, "write")
    try:
        encoding: str = _get_encoding(abs_path)
        atomic_write_text(abs_path, content, encoding=encoding)
        return f"成功将内容写入到文件 '{path}'。"
    except OSError as exc:
        raise ToolError(f"写入文件 '{path}' 失败: {exc}") from exc


def delete_file(path: str) -> str:
    """
    删除指定路径的文件。

    受 PathPolicy 写入边界约束，且拒绝删除末级符号链接以防误删链接指向的真实文件。
    """
    try:
        abs_path, policy = _resolve_path(path, "write")
        if is_terminal_symlink(path, policy.cwd):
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
    根据给定的模式和路径，匹配符合条件的文件或目录（兼容旧版 Path.glob 输出格式）。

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
    在指定路径下搜索包含指定子串的文件（旧版兼容入口）。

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
    替换指定文件中的内容（旧版兼容入口，保留原始换行风格并采用原子写盘）。

    受 PathPolicy 写入边界约束；0 命中且未显式预期 0、或写盘 I/O 失败时抛出 ToolError。
    """
    try:
        if old_content == "":
            return "错误：old_content 不能为空。"
        if expected_occurrences is not None and expected_occurrences < 0:
            return "错误：expected_occurrences 不能小于 0。"

        abs_path: Path = _resolve_file(path, "write")
        content, encoding = _load_text_file(abs_path, preserve_newlines=True)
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

        if match_count == 0:
            raise ToolError(f"文件 '{path}' 中未找到待替换内容（匹配 0 处）。")

        if replace_all:
            updated_content: str = content.replace(old_content, new_content)
            replace_summary: str = "已全部替换"
        else:
            updated_content = content.replace(old_content, new_content, 1)
            replace_summary = "仅替换第一处"

        atomic_write_text(abs_path, updated_content, encoding=encoding)

        return (
            f"成功替换文件 '{path}' 中的内容"
            f"（写前匹配 {match_count} 处，{replace_summary}）。"
        )
    except (PathAccessError, ToolError):
        raise
    except OSError as exc:
        raise ToolError(f"替换文件 '{path}' 内容失败: {exc}") from exc
    except ValueError as exc:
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
    按 1-based 闭区间替换文件行块（旧版兼容入口）。

    受 PathPolicy 写入边界约束并采用原子写盘；会按统一换行重组第 start_line
    到 end_line 行，写盘 I/O 失败时抛出 ToolError。
    """
    try:
        if start_line < 1:
            return "错误：start_line 必须大于等于 1。"
        if end_line < start_line:
            return "错误：end_line 不能小于 start_line。"

        abs_path: Path = _resolve_file(path, "write")
        content, encoding = _load_text_file(abs_path, preserve_newlines=True)
        line_ending: str = "\r\n" if "\r\n" in content else "\n"
        lines: list[str] = content.splitlines()

        if end_line > len(lines):
            return (
                f"错误：行号范围无效，文件 '{path}' "
                f"只有 {len(lines)} 行。"
            )

        insert_lines: list[str] = new_content.splitlines()
        updated_lines: list[str] = (
            lines[: start_line - 1] + insert_lines + lines[end_line:]
        )
        updated_content: str = line_ending.join(updated_lines)

        atomic_write_text(abs_path, updated_content, encoding=encoding)

        return f"成功替换文件 '{path}' 的第 {start_line} 到 {end_line} 行。"
    except (PathAccessError, ToolError):
        raise
    except OSError as exc:
        raise ToolError(f"按行替换文件 '{path}' 失败: {exc}") from exc
    except ValueError as exc:
        return f"错误：{exc}"
    except Exception:
        return f"按行替换内容时发生未知错误: {traceback.format_exc()}"


# 注册工具（新一代标准工具）
read_tool: LocalTool = LocalTool(read, concurrency_safe=True)

edit_tool: LocalTool = LocalTool(edit)

apply_patch_tool: LocalTool = LocalTool(apply_patch)

glob_tool: LocalTool = LocalTool(glob, concurrency_safe=True)

grep_tool: LocalTool = LocalTool(grep, concurrency_safe=True)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True)

# 注册工具（既有兼容工具）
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
