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
READ_MAX_LINE_LENGTH: Final[int] = 2000  # 单位：字符
READ_MAX_BYTES: Final[int] = 50 * 1024  # 单位：字节（50 KiB）


def _resolve_path(path: str, mode: PathMode) -> Path:
    """经当前生效的 PathPolicy 解析并校验目标路径。"""
    return resolve_path_policy().resolve(path, mode)


def _read_lines(  # noqa: C901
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
    file_patch.check_not_binary(target, display_path)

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

    # 窗口计数状态
    selected: list[tuple[int, str]] = []
    total_lines: int = 0
    output_bytes: int = 0
    truncated_by_bytes: bool = False

    # 单行受限缓冲（+2 字符：兼容行尾 \r 并区分是否严格超长）
    line_cap: int = max_line_length + 2
    line_buffer: list[str] = []
    line_buffer_len: int = 0
    line_has_text: bool = False

    def _wants_next() -> bool:
        return (
            not truncated_by_bytes
            and total_lines + 1 >= offset
            and len(selected) < limit
        )

    def _flush_line() -> None:
        """结算当前缓冲行：在窗口外仅计数，在窗口内按单行字符与总字节预算截断入窗。"""
        nonlocal total_lines, output_bytes, truncated_by_bytes
        nonlocal line_buffer, line_buffer_len

        wanted: bool = _wants_next()
        total_lines += 1
        raw_line: str = "".join(line_buffer)
        line_buffer = []
        line_buffer_len = 0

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
        """仅在目标窗口内且缓冲未满时追加当前行片段，避免缓存超长行冗余文本。"""
        nonlocal line_buffer_len
        if _wants_next() and line_buffer_len < line_cap:
            piece: str = chunk[start : min(stop, start + line_cap - line_buffer_len)]
            if piece:
                line_buffer.append(piece)
                line_buffer_len += len(piece)

    # 分块流式扫描：在目标窗口外只计行数不缓存正文，防止超大单行撑爆内存
    try:
        with target.open("r", encoding="utf-8", newline="\n") as f:
            while True:
                chunk: str = f.read(65_536)
                if not chunk:
                    break

                start: int = 0
                while True:
                    newline_index: int = chunk.find("\n", start)
                    if newline_index == -1:
                        break
                    _append_piece(chunk, start, newline_index)
                    _flush_line()
                    line_has_text = False
                    start = newline_index + 1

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

    # 空文件（0 行）允许 offset=1 正常返回空页提示，其余越界 offset 显式报错
    if not truncated_by_bytes and offset > total_lines and not (
        total_lines == 0 and offset == 1
    ):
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


# 注册工具（只读工具标记 concurrency_safe=True 允许并发执行）
read_tool: LocalTool = LocalTool(read, concurrency_safe=True)

write_tool: LocalTool = LocalTool(write)

edit_tool: LocalTool = LocalTool(edit)

apply_patch_tool: LocalTool = LocalTool(apply_patch)

glob_tool: LocalTool = LocalTool(glob, concurrency_safe=True)

grep_tool: LocalTool = LocalTool(grep, concurrency_safe=True)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True)
