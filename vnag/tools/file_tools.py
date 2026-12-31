"""工作区文件与检索工具。读写均经 PathPolicy 校验，修改操作共用进程内写锁。"""


import codecs
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Final

from .. import image
from ..local import LocalTool
from ..object import ToolError, ToolOutput
from ..observation import EditTool, FileTool, observed_version, record_file_versions
from ..policy import ensure_regular_file, resolve_path_policy
from ..spill import READ_MAX_LINE_CHARS, slice_utf8_head
from .helpers import file_patch, file_search

# 文本分页读取默认窗口与输出预算
READ_DEFAULT_OFFSET: Final[int] = 1  # 单位：1-based 行号
READ_DEFAULT_LIMIT: Final[int] = 2000  # 单位：行
READ_MAX_BYTES: Final[int] = 50 * 1024  # 含路径、版本、行号和页脚的整页字节数
_READ_CHUNK_BYTES: Final[int] = 16 * 1024  # 限制定位页首时需逐行跳过的块内文本量


def read(
    path: str,
    offset: int = READ_DEFAULT_OFFSET,
    limit: int = READ_DEFAULT_LIMIT,
) -> str:
    """
    按行读取工作区 UTF-8 文本。大文件先用 grep 定位，再按 offset 和 limit 查看原文。

    默认从第 1 行起最多读 2000 行，整页最多 50 KiB，单行最多显示 2000 字符。按页尾 offset 续读。
    第二行 version 是整个文件的 SHA-256。仅当本次从首行读到文件尾且没有截断时，
    同一会话下一步的 edit 或不含移动的 Update File 才能沿用本次读取的版本。
    """
    if isinstance(offset, bool) or offset < 1:
        raise ToolError("offset 必须为大于等于 1 的整数。")

    if isinstance(limit, bool) or limit < 1:
        raise ToolError("limit 必须为大于等于 1 的整数。")

    target: Path = resolve_path_policy().resolve(path, "read")
    display_path = str(target).replace("\r", r"\r").replace("\n", r"\n")
    ensure_regular_file(target, display_path)

    page = _read_lines(target, display_path, offset=offset, limit=limit)
    complete = (
        offset == 1 and len(page.lines) == page.total_lines
        and not page.truncated_by_bytes and not page.truncated_line
    )
    record_file_versions({target: page.version if complete else None})
    return _format_read(display_path, page, offset=offset)


def write(path: str, content: str, *, expected_version: str | None = None) -> str:
    """
    新建 UTF-8 文件或按版本整篇覆盖，自动创建缺失父目录。

    省略 expected_version 只能新建。覆盖时必须显式传入所依据的 version，冲突后重新读取再修改。
    成功时第二行返回写后 version。局部替换用 edit，多文件或分散修改用 apply_patch。
    """
    policy = resolve_path_policy()

    with file_patch.write_lock() as check_cancelled:
        target = policy.resolve(path, "write")
        if expected_version is None and (target.exists() or file_patch.is_terminal_symlink(path, policy.cwd)):
            raise ToolError(f"写入文件 '{path}' 失败，目标已存在。请重新读取并用 expected_version 指定版本。")

        try:
            if expected_version is not None:
                ensure_regular_file(target, str(target), missing_hint="，请重新读取并核对路径。")
                with target.open("rb") as stream:
                    version = hashlib.file_digest(stream, "sha256").hexdigest()
                file_patch.check_version(target, expected_version, version)

            check_cancelled()
            data = file_patch.atomic_write_text(target, content, create_only=expected_version is None)
        except OSError as exc:
            record_file_versions({target: None})
            raise ToolError(f"写入文件 '{path}' 失败: {exc}") from exc

    return _write_result(target, f"成功将内容写入到文件 '{path}'。", data)


def edit(
    path: str,
    old_string: str,
    new_string: str,
    *,
    expected_version: str,
    replace_all: bool = False,
) -> str:
    """
    精确替换单个 UTF-8 文件的局部文本。多文件或分散修改用 apply_patch。

    old_string 须与原文一致，包括缩进和换行，不含 read 显示的行号。默认须唯一匹配，全部替换用 replace_all=True。
    expected_version 填所依据的 version。同一会话完整读取或成功写入后，下一步可省略。Python 直接调用仍须传入。
    成功时第二行返回写后 version。版本冲突或匹配失败时重新读取并核对原文。
    """
    return _edit(path, old_string, new_string, expected_version=expected_version, replace_all=replace_all)


def _edit(
    path: str, old_string: str, new_string: str, *, expected_version: str | None = None, replace_all: bool = False,
) -> str:
    """在同一写锁内解析目标、取得基线、核对内容并写回。"""
    if not old_string:
        raise ToolError("old_string 不能为空。")

    if old_string == new_string:
        raise ToolError("old_string 与 new_string 不能相同。")

    policy = resolve_path_policy()

    with file_patch.write_lock() as check_cancelled:
        target = policy.resolve(path, "write")
        if expected_version is None:
            expected_version = observed_version(target)
            if expected_version is None:
                raise ToolError("缺少 expected_version，请重新读取完整文件，或显式传入所依据的版本。")
        _, before = file_patch.read_for_update(target, expected_version)

        after, count = _replace_text(target, before, old_string, new_string, replace_all=replace_all)

        check_cancelled()
        try:
            data = file_patch.atomic_write_text(target, after)
        except OSError as exc:
            record_file_versions({target: None})
            raise ToolError(f'写入文件失败 "{target}": {exc}') from exc

    summary = f"已替换全部 {count} 处匹配" if replace_all else "已唯一替换 1 处匹配"
    return _write_result(target, f"成功更新文件 '{target}'（{summary}）。", data)


def _replace_text(target: Path, before: str, old_string: str, new_string: str, *, replace_all: bool) -> tuple[str, int]:
    """按字面量替换并返回待写入的文本和匹配次数。"""
    # 纯 CRLF 文件按 read 显示的 LF 匹配，混合换行仍须逐字一致。
    crlf_count = before.count("\r\n")
    pure_crlf = crlf_count > 0 and before.count("\r") == before.count("\n") == crlf_count
    if pure_crlf:
        before = before.replace("\r\n", "\n")
        old_string = old_string.replace("\r\n", "\n")

    count = before.count(old_string)
    if count == 0:
        hint = r"原文含 CRLF 换行，跨行匹配请核对 \r\n。" if "\r\n" in before else ""
        raise ToolError(f'未在文件 "{target}" 中找到 old_string，请重新读取并核对内容、缩进与换行。{hint}')

    if count > 1 and not replace_all:
        raise ToolError(
            f'old_string 在文件 "{target}" 中匹配了 {count} 处；'
            "请补充更多上下文以唯一匹配，或设置 replace_all=True 全部替换。"
        )

    after = before.replace(old_string, new_string)
    if pure_crlf:
        # 替换文本可能自带 CRLF，也可能在拼接处形成 CRLF。
        after = after.replace("\r\n", "\n")
        if after == before:
            raise ToolError("old_string 与 new_string 不能相同。")

        after = after.replace("\n", "\r\n")

    return after, count


def _write_result(target: Path, message: str, data: bytes) -> str:
    """登记并返回本次写入的版本，不回读可能已被其他写入者修改的文件。"""
    version = hashlib.sha256(data).hexdigest()
    record_file_versions({target: version})
    first_line = message.replace("\r", r"\r").replace("\n", r"\n")
    return f"{first_line}\nversion: {version}"


def apply_patch(patch: str) -> str:
    """
    多文件或分散修改用 *** Begin Patch ... *** End Patch，局部替换用 edit。

    *** Add File: <path> 后每行以 + 开头。新增和移动目标须为新路径。
    已有文件在 *** Update File: <path> 或 *** Delete File: <path> 后紧跟 *** Expected Version: <version>，
    放在 *** Move to: <path> 或 @@ 之前。同一路径用补丁开始时的版本。
    同一会话完整读取或成功写入后，下一步普通更新可省版本行，移动和删除仍须显式指定。
    预检失败整批不写入。冲突或匹配失败时重新读取并修正补丁。
    """
    return file_patch.apply_patch(patch, resolve_path_policy())


def glob(pattern: str, path: str = ".") -> str:
    """
    按 glob 模式查找文件。已知目录时用 src/*.py 限定范围，递归查找用 src/**/*.py。

    仅返回普通文件路径，按修改时间排序，默认最多展示 100 条。搜索内容用 grep，查看原文用 read。
    """
    return file_search.run_glob(pattern, path, resolve_path_policy())


def grep(pattern: str, path: str = ".", include: str = "") -> str:
    """
    用正则表达式搜索工作区文本，定位定义、调用点或报错信息。可用 include 指定相对 glob，如 *.py。

    按文件分组显示行号，默认最多展示 250 条。长行优先显示首个匹配附近的正文，截断标记不属于原文。
    修改前用 read 核对原文和版本。
    """
    return file_search.run_grep(pattern, path, include, resolve_path_policy())


def read_image(path: str) -> ToolOutput:
    """
    读取工作区内的本地图片文件（支持 PNG、JPEG、GIF、WebP，单图上限 5 MiB），并以图像附件回传模型。

    适用于查看截图、图表、扫描件、渲染后的 PDF 页面等视觉内容；按文件真实魔数校验格式与尺寸，
    拒绝目录、越界路径、超大文件与非图片文件。读取文本或代码请使用 `read`。
    """
    return image.read_image(path, resolve_path_policy(), max_bytes=image.IMAGE_MAX_BYTES)


# --- 文本分页与输出预算 ---


@dataclass(slots=True)
class _ReadPage:
    """按字节预算收集当前页。"""

    remaining_bytes: int
    max_line_length: int

    # 页内行号与显示文本，以及跨块残行的有限前缀。
    lines: list[tuple[int, str]] = field(default_factory=list)
    truncated_by_bytes: bool = False
    truncated_line: bool = False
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
            self.truncated_line = True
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

    # 版本按原始字节计算。UTF-8 多字节字符中不会出现 LF，可直接按字节统计行数。
    decoder = codecs.getincrementaldecoder("utf-8")()
    has_unfinished_line = False
    try:
        with target.open("rb") as stream:
            while data := stream.read(_READ_CHUNK_BYTES):
                chunk: str = decoder.decode(data)
                digest.update(data)
                has_unfinished_line = not data.endswith(b"\n")
                first_line = page.total_lines + 1
                page.total_lines += data.count(b"\n")
                if page.total_lines + 1 >= offset:
                    page.collect(chunk, first_line, offset=offset, limit=limit)

            # 即使已收满一页，也要拒绝文件末尾残缺的 UTF-8 字符。
            decoder.decode(b"", final=True)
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


read_tool: FileTool = FileTool(read, concurrency_safe=True, read_only=True)

write_tool: FileTool = FileTool(write)

edit_tool: EditTool = EditTool(edit, _edit)

apply_patch_tool: FileTool = FileTool(apply_patch)

glob_tool: LocalTool = LocalTool(glob, concurrency_safe=True, read_only=True)

grep_tool: LocalTool = LocalTool(grep, concurrency_safe=True, read_only=True)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True, read_only=True)
