"""工作区文件与检索工具。读写均经 PathPolicy 校验，修改操作共用进程内写锁。"""


from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Final

from ..local import LocalTool
from ..object import ToolError, ToolOutput
from ..policy import resolve_path_policy
from ..spill import slice_utf8_head
from .helpers import file_image, file_patch, file_search

# 文本分页读取默认窗口与输出预算
READ_DEFAULT_OFFSET: Final[int] = 1  # 单位：1-based 行号
READ_DEFAULT_LIMIT: Final[int] = 2000  # 单位：行
READ_MAX_LINE_CHARS: Final[int] = 2000  # 单位：字符
READ_MAX_BYTES: Final[int] = 50 * 1024  # 含路径、版本、行号和页脚的整页字节数
_READ_CHUNK_CHARS: Final[int] = 65_536  # 单次解码的字符数上限


def read(
    path: str,
    offset: int = READ_DEFAULT_OFFSET,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """
    按 1-based 行号分页读取工作区内的 UTF-8 文本文件片段（默认第 1 行起最多 2000 行，输出上限 50 KiB）。

    第二行 version 是原文件全部字节的 SHA-256。修改已有文件时使用本次版本，冲突后重新读取并重做修改。
    输出带行号及续读 `offset` 提示，单行超 2000 字符会截断。
    不支持读取二进制文件、目录或越界路径；查看超大文件请结合 `offset`/`limit` 或先用 `grep` 定位。
    """
    if isinstance(offset, bool) or offset < 1:
        raise ToolError("offset 必须为大于等于 1 的整数。")

    if isinstance(limit, bool) or limit < 1:
        raise ToolError("limit 必须为大于等于 1 的整数。")

    target: Path = resolve_path_policy().resolve(path, "read")
    display_path = str(target).replace("\r", r"\r").replace("\n", r"\n")
    file_patch.ensure_regular_file(target, display_path)

    page = _read_lines(target, display_path, offset=offset, limit=limit)
    return _format_read(display_path, page, offset=offset)


def write(path: str, content: str, *, expected_version: str | None = None) -> str:
    """
    新建 UTF-8 文件或按版本整篇覆盖，自动创建缺失父目录。

    省略 expected_version 仅可新建。覆盖时传入生成本次修改所依据的 version，冲突后重新读取并重做修改。
    成功时第二行返回写后 version，可用于基于本次内容的后续修改。
    """
    policy = resolve_path_policy()

    with file_patch.write_lock() as check_cancelled:
        target = policy.resolve(path, "write")
        if expected_version is None and (target.exists() or file_patch.is_terminal_symlink(path, policy.cwd)):
            raise ToolError(f"写入文件 '{path}' 失败，目标已存在。请重新读取并用 expected_version 指定版本。")

        try:
            if expected_version is not None:
                file_patch.ensure_regular_file(target, str(target), missing_hint="，请重新读取并核对路径。")
                with target.open("rb") as stream:
                    version = hashlib.file_digest(stream, "sha256").hexdigest()
                file_patch.check_version(target, expected_version, version)

            check_cancelled()
            data = file_patch.atomic_write_text(target, content, create_only=expected_version is None)
        except OSError as exc:
            raise ToolError(f"写入文件 '{path}' 失败: {exc}") from exc

    return _write_result(f"成功将内容写入到文件 '{path}'。", data)


def edit(
    path: str,
    old_string: str,
    new_string: str,
    *,
    expected_version: str,
    replace_all: bool = False,
) -> str:
    """
    精确替换工作区内单个 UTF-8 文本文件中的字面片段并原子写盘。

    expected_version 必须是生成本次修改所依据的 version，冲突后重新读取并重做修改。
    成功时第二行返回写后 version，可用于基于本次内容的后续修改。
    `old_string` 必须与原内容完全一致（含缩进与换行）。
    默认要求唯一匹配，匹配 0 处或未设 `replace_all=True` 出现多处匹配时均会报错；多文件改动请使用 `apply_patch`。
    """
    if not old_string:
        raise ToolError("old_string 不能为空。")

    if old_string == new_string:
        raise ToolError("old_string 与 new_string 不能相同。")

    policy = resolve_path_policy()

    with file_patch.write_lock() as check_cancelled:
        target = policy.resolve(path, "write")
        _, before = file_patch.read_for_update(target, expected_version)

        count = before.count(old_string)
        if count == 0:
            raise ToolError(f'未在文件 "{target}" 中找到 old_string，请重新读取文件核对缩进与内容。')

        if count > 1 and not replace_all:
            raise ToolError(
                f'old_string 在文件 "{target}" 中匹配了 {count} 处；'
                "请补充更多上下文以唯一匹配，或设置 replace_all=True 全部替换。"
            )

        after = before.replace(old_string, new_string)

        check_cancelled()
        try:
            data = file_patch.atomic_write_text(target, after)
        except OSError as exc:
            raise ToolError(f'写入文件失败 "{target}": {exc}') from exc

    summary = f"已替换全部 {count} 处匹配" if replace_all else "已唯一替换 1 处匹配"
    return _write_result(f"成功更新文件 '{target}'（{summary}）。", data)


def _write_result(message: str, data: bytes) -> str:
    """固定第二行为本次写入的版本，不回读可能已被其他写入者修改的文件。"""
    first_line = message.replace("\r", r"\r").replace("\n", r"\n")
    return f"{first_line}\nversion: {hashlib.sha256(data).hexdigest()}"


def apply_patch(patch: str) -> str:
    """
    按 `*** Begin Patch` ... `*** End Patch` 格式一次性完成多文件新增、修改、移动或删除。

    已有文件的每个 Update File 或 Delete File 头后紧跟一行 *** Expected Version: <version>，
    放在 Move to 或 @@ 之前。同一路径用补丁开始时的同一读取版本。Add 和移动目标必须是新路径。
    预检失败整批拒绝。版本冲突后重新读取并重做修改。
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


# --- 文本分页与输出预算 ---


@dataclass(slots=True)
class _ReadPage:
    """按字节预算收集当前页。"""

    remaining_bytes: int
    max_line_length: int

    # 页内行号与显示文本，以及跨块残行的有限前缀。
    lines: list[tuple[int, str]] = field(default_factory=list)
    truncated_by_bytes: bool = False
    pending: str = ""

    # 整份文件的统计不受页长限制。
    total_lines: int = 0
    version: str = ""

    def collect(self, chunk: str, number: int, *, offset: int, limit: int) -> None:
        """从块首行号开始定位窗口，只保留当前页中的文本。"""
        # 块内包含窗口起点时，跳过前面的完整行。
        start = 0
        while number < offset:
            start = chunk.index("\n", start) + 1
            number += 1

        # 多留两个字符，区分边界处的 CRLF 和真正超长的行。
        while start < len(chunk) and len(self.lines) < limit and not self.truncated_by_bytes:
            end = chunk.find("\n", start)
            room = self.max_line_length + 2 - len(self.pending)
            if end < 0:
                self.pending += chunk[start : start + room]
                return

            self.finish_line(number, chunk[start : min(end, start + room)])
            number += 1
            start = end + 1

    def finish_line(self, number: int, tail: str = "") -> None:
        """结算一行的显示开销。字节预算不足时，仅允许截短页内首行。"""
        text = (self.pending + tail).removesuffix("\r")
        self.pending = ""
        if len(text) > self.max_line_length:
            text = f"{text[:self.max_line_length]}... (line truncated to {self.max_line_length} chars)"

        # 行间换行占一个字节，首行前的换行已计入路径开销。
        prefix_bytes: int = len(_line_prefix(number).encode())
        line_bytes: int = prefix_bytes + len(text.encode()) + (1 if self.lines else 0)
        if line_bytes <= self.remaining_bytes:
            self.lines.append((number, text))
            self.remaining_bytes -= line_bytes
            return

        # 后续行留给下一页。首行扣除行号后若剩余超过 20 字节，才截短正文并为提示预留 18 字节。
        self.truncated_by_bytes = True
        if not self.lines and self.remaining_bytes > prefix_bytes + 20:
            clipped: str = slice_utf8_head(text, self.remaining_bytes - prefix_bytes - 18)
            self.lines.append((number, clipped + "... (truncated)"))


def _read_header(display_path: str, version: str) -> str:
    """预算估算与最终输出共用相同的路径和版本格式。"""
    return f"{display_path}\nversion: {version}"


def _line_prefix(line_number: int) -> str:
    """生成计入正文预算的行号前缀。"""
    return f"{line_number}: "


def _capped_footer(offset: int, end_line: int) -> str:
    """字节预算不足时，提示从最后显示行的下一行续读。"""
    return (
        f"(Output capped. Showing lines {offset}-{end_line}. "
        f"Use offset={end_line + 1} to continue.)"
    )


def _read_lines(
    target: Path,
    display_path: str,
    *,
    offset: int,
    limit: int,
    max_line_length: int = READ_MAX_LINE_CHARS,
    max_bytes: int = READ_MAX_BYTES,
) -> _ReadPage:
    """按块扫描整个文件，只为窗口内的行保留有限长度的前缀。"""
    file_patch.check_not_binary(target, display_path)

    # SHA-256 的十六进制宽度固定，可在读取前准确预留版本行空间。
    digest = hashlib.sha256()
    header = _read_header(display_path, digest.hexdigest())
    footer = _capped_footer(offset, offset + limit)
    # 正文前一处换行、正文后两处换行，另给页脚行号增长留 16 字节。
    overhead = len(f"{header}\n\n\n{footer}".encode()) + 16
    page = _ReadPage(max(0, max_bytes - overhead), max_line_length)

    # 严格 UTF-8 解码且不转换换行，重新编码可原样保留 BOM、CR 和 LF。
    # 页外按块计数，页满后仍需校验到文件尾并计算整文件版本。
    has_unfinished_line = False
    try:
        with target.open("r", encoding="utf-8", newline="\n") as stream:
            while chunk := stream.read(_READ_CHUNK_CHARS):
                digest.update(chunk.encode("utf-8"))
                has_unfinished_line = not chunk.endswith("\n")
                first_line = page.total_lines + 1
                page.total_lines += chunk.count("\n")
                if page.total_lines + 1 >= offset:
                    page.collect(chunk, first_line, offset=offset, limit=limit)
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法读取 "{display_path}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{display_path}": {exc}') from exc

    if has_unfinished_line:
        page.total_lines += 1
    if page.pending:
        page.finish_line(page.total_lines)

    # 空文件允许从第一行读取，返回空页。
    if not page.truncated_by_bytes and offset > page.total_lines and not (page.total_lines == 0 and offset == 1):
        raise ToolError(
            f'offset={offset} 超出文件 "{display_path}" 总行数范围（共 {page.total_lines} 行）。'
        )

    page.version = digest.hexdigest()
    return page


def _format_read(display_path: str, page: _ReadPage, *, offset: int) -> str:
    """按实际输出的末行生成续读或文件尾提示。"""
    lines = page.lines
    end_line = lines[-1][0] if lines else max(0, offset - 1)

    if page.truncated_by_bytes:
        footer: str = _capped_footer(offset, end_line)
    elif end_line < page.total_lines:
        footer = (
            f"(Showing lines {offset}-{end_line} of {page.total_lines}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {page.total_lines} lines)"

    header = _read_header(display_path, page.version)
    if lines:
        numbered: str = "\n".join(_line_prefix(num) + text for num, text in lines)
        return f"{header}\n{numbered}\n\n{footer}"
    return f"{header}\n{footer}"


read_tool: LocalTool = LocalTool(read, concurrency_safe=True, read_only=True)

write_tool: LocalTool = LocalTool(write)

edit_tool: LocalTool = LocalTool(edit)

apply_patch_tool: LocalTool = LocalTool(apply_patch)

glob_tool: LocalTool = LocalTool(glob, concurrency_safe=True, read_only=True)

grep_tool: LocalTool = LocalTool(grep, concurrency_safe=True, read_only=True)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True, read_only=True)
