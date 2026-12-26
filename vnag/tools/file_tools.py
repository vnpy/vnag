"""常用的文件系统与本地检索函数工具，统一经 PathPolicy 强制路径安全边界。"""

from pathlib import Path
from typing import Final

from ..local import LocalTool
from ..object import ToolError, ToolOutput
from ..policy import PathMode, resolve_path_policy
from ..spill import slice_utf8_head
from .helpers import file_image, file_patch, file_search

# 文本分页读取默认窗口与输出预算
READ_DEFAULT_OFFSET: Final[int] = 1  # 单位：1-based 行号
READ_DEFAULT_LIMIT: Final[int] = 2000  # 单位：行
READ_MAX_LINE_CHARS: Final[int] = 2000  # 单位：字符
READ_MAX_BYTES: Final[int] = 50 * 1024  # 单位：字节（50 KiB）


def _resolve_path(path: str, mode: PathMode) -> Path:
    """经当前生效的 PathPolicy 解析并校验目标路径。"""
    return resolve_path_policy().resolve(path, mode)


def _line_prefix(line_number: int) -> str:
    """生成计入正文预算的行号前缀。"""
    return f"{line_number}: "


def _capped_footer(offset: int, end_line: int) -> str:
    """字节预算不足时，提示从最后显示行的下一行续读。"""
    return (
        f"(Output capped. Showing lines {offset}-{end_line}. "
        f"Use offset={end_line + 1} to continue.)"
    )


def _read_lines(  # noqa: C901
    target: Path,
    display_path: str,
    *,
    offset: int,
    limit: int,
    max_line_length: int = READ_MAX_LINE_CHARS,
    max_bytes: int = READ_MAX_BYTES,
) -> tuple[list[tuple[int, str]], int, bool]:
    """分块扫描 UTF-8 文本，返回选中的行号与正文、文件总行数和是否因字节预算截断。"""
    file_patch.check_not_binary(target, display_path)

    # 为路径、正文前后的换行和续读页脚预留空间，另留 16 字节余量。
    reserved_footer: str = _capped_footer(offset, offset + limit)
    overhead_bytes: int = len(f"{display_path}\n".encode()) + len(f"\n\n{reserved_footer}".encode()) + 16
    remaining_bytes: int = max(0, max_bytes - overhead_bytes)
    selected: list[tuple[int, str]] = []
    total_lines: int = 0
    truncated_by_bytes: bool = False

    # 多存两个字符，区分恰好到达上限的 CRLF 行和真正超长的行。
    line_cap: int = max_line_length + 2
    line_buffer: list[str] = []
    buffered_chars: int = 0

    def _wants_next() -> bool:
        return not truncated_by_bytes and total_lines + 1 >= offset and len(selected) < limit

    def _append_piece(chunk: str, start: int, stop: int) -> None:
        """只保留当前页内每行的有限前缀，跨块时继续填充。"""
        nonlocal buffered_chars
        if not _wants_next() or buffered_chars >= line_cap:
            return

        piece: str = chunk[start : min(stop, start + line_cap - buffered_chars)]
        if piece:
            line_buffer.append(piece)
            buffered_chars += len(piece)

    def _flush_line() -> None:
        """每个换行或文件末尾的残行只结算一次，页外的行只计数。"""
        nonlocal total_lines, remaining_bytes, truncated_by_bytes, buffered_chars

        # 计数前判断，和追加片段时指向同一行。
        wanted: bool = _wants_next()
        total_lines += 1
        if not wanted:
            return

        text: str = "".join(line_buffer).removesuffix("\r")
        line_buffer.clear()
        buffered_chars = 0
        if len(text) > max_line_length:
            text = f"{text[:max_line_length]}... (line truncated to {max_line_length} chars)"

        # 行间换行占一个字节，首行前的换行已计入路径开销。
        prefix_bytes: int = len(_line_prefix(total_lines).encode())
        line_bytes: int = prefix_bytes + len(text.encode()) + (1 if selected else 0)
        if line_bytes <= remaining_bytes:
            selected.append((total_lines, text))
            remaining_bytes -= line_bytes
            return

        # 后续行留给下一页。首行扣除行号后若剩余超过 20 字节，才截短正文并为提示预留 18 字节。
        truncated_by_bytes = True
        if not selected and remaining_bytes > prefix_bytes + 20:
            clipped: str = slice_utf8_head(text, remaining_bytes - prefix_bytes - 18)
            selected.append((total_lines, clipped + "... (truncated)"))

    # 文本流按字符分块。页满后仍读到文件末尾，以统计总行数并校验 UTF-8。
    has_unfinished_line: bool = False
    try:
        with target.open("r", encoding="utf-8", newline="\n") as f:
            while chunk := f.read(65_536):
                start: int = 0
                while (newline_index := chunk.find("\n", start)) != -1:
                    _append_piece(chunk, start, newline_index)
                    _flush_line()
                    start = newline_index + 1

                has_unfinished_line = start < len(chunk)
                if has_unfinished_line:
                    _append_piece(chunk, start, len(chunk))
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法读取 "{display_path}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{display_path}": {exc}') from exc

    if has_unfinished_line:
        _flush_line()

    # 空文件（0 行）允许 offset=1 正常返回空页提示，其余越界 offset 显式报错
    if not truncated_by_bytes and offset > total_lines and not (total_lines == 0 and offset == 1):
        raise ToolError(
            f'offset={offset} 超出文件 "{display_path}" 总行数范围（共 {total_lines} 行）。'
        )

    return selected, total_lines, truncated_by_bytes


def _format_read(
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
        footer: str = _capped_footer(offset, end_line)
    elif end_line < total_lines:
        footer = (
            f"(Showing lines {offset}-{end_line} of {total_lines}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {total_lines} lines)"

    if lines:
        numbered: str = "\n".join(_line_prefix(num) + text for num, text in lines)
        return f"{display_path}\n{numbered}\n\n{footer}"
    return f"{display_path}\n{footer}"


def read(
    path: str,
    offset: int = READ_DEFAULT_OFFSET,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """
    按 1-based 行号分页读取工作区内的 UTF-8 文本文件片段（默认第 1 行起最多 2000 行，输出上限 50 KiB）。

    适用于查看源码、配置、日志与大文件局部；输出带行号及续读 `offset` 提示，单行超 2000 字符会截断。
    不支持读取二进制文件、目录或越界路径；查看超大文件请结合 `offset`/`limit` 或先用 `grep` 定位。
    """
    if isinstance(offset, bool) or offset < 1:
        raise ToolError("offset 必须为大于等于 1 的整数。")
    if isinstance(limit, bool) or limit < 1:
        raise ToolError("limit 必须为大于等于 1 的整数。")

    abs_path: Path = _resolve_path(path, "read")
    display_path: str = str(abs_path)
    file_patch.ensure_regular_file(abs_path, display_path)

    lines, total_lines, truncated_by_bytes = _read_lines(
        abs_path,
        display_path,
        offset=offset,
        limit=limit,
    )
    return _format_read(
        display_path,
        lines,
        offset=offset,
        total_lines=total_lines,
        truncated_by_bytes=truncated_by_bytes,
    )


def write(path: str, content: str) -> str:
    """
    在工作区内新建文件或整文件覆盖写入 UTF-8 文本内容（自动创建缺失父目录并原子落盘）。

    适用于创建新文件或整篇重写；对已有文件做局部修改请优先使用 `edit` 或 `apply_patch`。
    """
    abs_path: Path = _resolve_path(path, "write")
    try:
        file_patch.atomic_write_text(abs_path, content)
        return f"成功将内容写入到文件 '{path}'。"
    except OSError as exc:
        raise ToolError(f"写入文件 '{path}' 失败: {exc}") from exc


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
    默认要求唯一匹配，匹配 0 处或未设 `replace_all=True` 出现多处匹配时均会报错；多文件改动请使用 `apply_patch`。
    """
    if not old_string:
        raise ToolError("old_string 不能为空。")
    if old_string == new_string:
        raise ToolError("old_string 与 new_string 不能相同。")

    # 解析路径边界并读取 UTF-8 原文
    abs_path: Path = _resolve_path(path, "write")
    display_path: str = str(abs_path)
    file_patch.ensure_regular_file(abs_path, display_path)
    file_patch.check_not_binary(abs_path, display_path)

    try:
        with abs_path.open("r", encoding="utf-8", newline="") as f:
            before: str = f.read()
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法编辑 "{display_path}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{display_path}": {exc}') from exc

    # 校验匹配次数并执行原子替换写盘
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
        file_patch.atomic_write_text(abs_path, after)
    except OSError as exc:
        raise ToolError(f'写入文件失败 "{display_path}": {exc}') from exc

    if replace_all:
        return f"成功更新文件 '{display_path}'（已替换全部 {count} 处匹配）。"
    return f"成功更新文件 '{display_path}'（已唯一替换 1 处匹配）。"


def apply_patch(patch: str) -> str:
    """
    按 `*** Begin Patch` ... `*** End Patch` 格式一次性完成多文件新增、修改、移动或删除。

    适用于跨文件联动改造或多处集中补丁；全量预检通过后才落盘，任一文件或上下文不匹配则整批拒绝。
    单文件局部改动请优先使用 `edit`。
    """
    return file_patch.apply_patch(patch, resolve_path_policy())


def glob(pattern: str, path: str = ".") -> str:
    """
    按 glob 模式在工作区内查找匹配文件路径（仅返回普通文件，按修改时间排序，默认最多展示 100 条）。

    适用于按文件名、扩展名或目录结构定位文件（如 `**/*.py`、`src/*.json`）；
    按文件内容搜索请使用 `grep`。
    """
    return file_search.run_glob(pattern, path, resolve_path_policy())


def grep(pattern: str, path: str = ".", include: str = "") -> str:
    """
    使用正则表达式搜索工作区文本文件内容，按文件分组返回行号与命中预览（默认最多展示 250 条）。

    适用于定位符号定义、调用点或报错信息；可通过 `include` 指定单个相对 glob 过滤文件（如 `*.py`）。
    """
    return file_search.run_grep(pattern, path, include, resolve_path_policy())


def read_image(path: str) -> ToolOutput:
    """
    读取工作区内的本地图片文件（支持 PNG、JPEG、GIF、WebP，单图上限 5 MiB），并以图像附件回传模型。

    适用于查看截图、图表、扫描件、渲染后的 PDF 页面等视觉内容；按文件真实魔数校验格式与尺寸，
    拒绝目录、越界路径、超大文件与非图片文件。读取文本或代码请使用 `read`。
    """
    return file_image.read_image(path, resolve_path_policy(), max_bytes=file_image.IMAGE_MAX_BYTES)


read_tool: LocalTool = LocalTool(read, concurrency_safe=True, read_only=True)

write_tool: LocalTool = LocalTool(write)

edit_tool: LocalTool = LocalTool(edit)

apply_patch_tool: LocalTool = LocalTool(apply_patch)

glob_tool: LocalTool = LocalTool(glob, concurrency_safe=True, read_only=True)

grep_tool: LocalTool = LocalTool(grep, concurrency_safe=True, read_only=True)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True, read_only=True)
