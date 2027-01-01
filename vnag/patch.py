"""解析补丁文本，供宿主预览与文件操作共用。"""


from dataclasses import dataclass, field
import re
from typing import Final, Literal

from .object import ToolError


# Unicode White_Space 不包含 Python 默认 strip 额外去除的 U+001C 至 U+001F。
PATCH_WHITESPACE: Final[str] = (
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)


# 补丁协议块起止与文件操作头标记
_PATCH_BEGIN: Final[str] = "*** Begin Patch"
_PATCH_END: Final[str] = "*** End Patch"
_PATCH_EOF: Final[str] = "*** End of File"
_PATCH_MOVE: Final[str] = "*** Move to: "
_PATCH_HEADERS: Final[dict[str, Literal["add", "delete", "update"]]] = {
    "*** Add File": "add",
    "*** Delete File": "delete",
    "*** Update File": "update",
}

@dataclass
class PatchHunk:
    """单个更新补丁块（hunk）的上下文锚点、旧行和新行。"""

    line_number: int
    context: str | None = None
    old_lines: list[str] = field(default_factory=list)  # 期望匹配的原文件行（含上下文与删除行）
    new_lines: list[str] = field(default_factory=list)  # 替换后的新文件行（含上下文与新增行）
    is_end_of_file: bool = False


@dataclass
class PatchOperation:
    """解析后的单个补丁文件操作（add / update / delete，update 可携带 move_to）。"""

    kind: Literal["add", "update", "delete"]
    path: str
    line_number: int
    content: str = ""
    move_to: str | None = None
    hunks: list[PatchHunk] = field(default_factory=list)


def parse_patch(patch_text: str) -> list[PatchOperation]:
    """按文件头划分补丁操作，保留原始行号供语法和预检错误定位。"""
    first_line, lines = _patch_body(patch_text)
    operations: list[PatchOperation] = []
    current: PatchOperation | None = None
    additions: list[str] = []

    body = enumerate(lines, first_line)
    for line_no, text in body:
        # 更新块中的前导空格标记上下文，不能当作文件头的一部分去掉。
        header = text.rstrip(PATCH_WHITESPACE) if current and current.kind == "update" else text.strip(PATCH_WHITESPACE)
        if header == _PATCH_END:
            _finish_operation(current, line_no, additions)
            for extra_no, extra in body:
                if extra.strip(PATCH_WHITESPACE):
                    raise ToolError(f"Invalid patch at line {extra_no}: Unexpected content after '{_PATCH_END}'")
            return operations

        operation = _parse_file_header(header, line_no)
        if operation is None:
            _read_operation_line(current, line_no, text, additions)
            continue

        _finish_operation(current, line_no, additions)
        operations.append(operation)
        current = operation

    _finish_operation(current, first_line + len(lines), additions)
    return operations


def _require_hunk_lines(hunk: PatchHunk, line_no: int) -> None:
    """确保更新 hunk 至少包含一条上下文、新增或删除行。"""
    if not hunk.old_lines and not hunk.new_lines:
        raise ToolError(f"Invalid patch at line {line_no}: Update hunk must contain context, added, or removed lines")


def _parse_file_header(header: str, line_no: int) -> PatchOperation | None:
    """解析 Add / Delete / Update 文件操作头，非头行返回 None。"""
    if not header.startswith("*** "):
        return None

    label, separator, path = header.partition(": ")
    kind = _PATCH_HEADERS.get(label)
    if not separator or kind is None:
        return None

    return PatchOperation(kind=kind, path=path, line_number=line_no)


def _read_update_line(operation: PatchOperation, line_no: int, line_text: str) -> None:
    """解析移动指令、更新块边界或块内的单行变化。"""
    trimmed: str = line_text.rstrip(PATCH_WHITESPACE)
    previous: PatchHunk | None = operation.hunks[-1] if operation.hunks else None
    is_marker: bool = trimmed == "@@" or trimmed.startswith("@@ ")

    if previous is None and operation.move_to is None and trimmed.startswith(_PATCH_MOVE):
        operation.move_to = trimmed[len(_PATCH_MOVE):]
        return

    if is_marker:
        if previous is not None:
            _require_hunk_lines(previous, line_no)

        operation.hunks.append(PatchHunk(line_number=line_no, context=trimmed[3:] or None))
        return

    if previous is not None and previous.is_end_of_file:
        if trimmed:
            raise ToolError(f"Invalid patch at line {line_no}: Expected '@@' after '{_PATCH_EOF}'")
        return

    if trimmed == _PATCH_EOF:
        if previous is not None:
            _require_hunk_lines(previous, line_no)
            previous.is_end_of_file = True
        return

    _append_hunk_line(operation, line_no, line_text)


def _append_hunk_line(operation: PatchOperation, line_no: int, line_text: str) -> None:
    """无显式块头时首行即开启块，空行视作空的上下文行。"""
    prefix = line_text[:1]
    if line_text != "" and prefix not in (" ", "+", "-"):
        raise ToolError(
            f"Invalid patch at line {line_no}: Expected a context (' '), added ('+'), removed ('-') line, or '@@'"
        )

    if not operation.hunks:
        operation.hunks.append(PatchHunk(line_number=line_no))

    previous = operation.hunks[-1]
    body = line_text[1:]
    match prefix:
        case "+":
            previous.new_lines.append(body)
        case "-":
            previous.old_lines.append(body)
        case _:
            previous.old_lines.append(body)
            previous.new_lines.append(body)


def _patch_body(patch_text: str) -> tuple[int, list[str]]:
    """校验补丁首尾和可选的 heredoc 外壳，返回正文起始行号及正文行。"""
    first_line = patch_text.count("\n", 0, len(patch_text) - len(patch_text.lstrip(PATCH_WHITESPACE))) + 1
    lines = re.split(r"\r?\n", patch_text.strip(PATCH_WHITESPACE))
    if len(lines) >= 4 and lines[0] in ("<<EOF", "<<'EOF'", '<<"EOF"') and lines[-1].endswith("EOF"):
        lines = lines[1:-1]
        first_line += 1

    if lines[0].strip(PATCH_WHITESPACE) != _PATCH_BEGIN:
        raise ToolError(f"Invalid patch at line {first_line}: Expected '{_PATCH_BEGIN}'")
    if lines[-1].strip(PATCH_WHITESPACE) != _PATCH_END:
        raise ToolError(f"Invalid patch at line {first_line + len(lines) - 1}: Expected '{_PATCH_END}'")

    # 识别 heredoc 后才去掉正文中重复转换留下的第二个 CR。
    return first_line + 1, [line.removesuffix("\r") for line in lines[1:-1]]


def _read_operation_line(
    operation: PatchOperation | None, line_no: int, text: str, additions: list[str],
) -> None:
    """新增正文逐行收集，在操作结束时一起拼接。"""
    if operation is None and text.strip(PATCH_WHITESPACE).startswith("*** Environment ID:"):
        raise ToolError(
            f"Invalid patch at line {line_no}: Environment ID headers are unsupported; the caller selects the filesystem provider"
        )
    if operation is None:
        raise _header_error(line_no)
    if operation.kind == "add" and text.startswith("+"):
        additions.append(text[1:] + "\n")
    elif operation.kind == "update":
        _read_update_line(operation, line_no, text)
    else:
        raise _header_error(line_no)


def _header_error(line_no: int) -> ToolError:
    return ToolError(
        f"Invalid patch at line {line_no}: Expected an Add File, Delete File, or Update File header; "
        "added content must start with +"
    )


def _finish_operation(operation: PatchOperation | None, line_no: int, additions: list[str]) -> None:
    """遇到下一条操作或补丁结束标记时，拼接新增正文或检查最后一个更新块。"""
    if operation is None:
        return

    if operation.kind == "add":
        operation.content = "".join(additions)
        additions.clear()
    elif operation.kind == "update":
        if not operation.hunks:
            raise ToolError(
                f"Invalid patch at line {operation.line_number}: Update for '{operation.path}' requires at least one hunk"
            )
        _require_hunk_lines(operation.hunks[-1], line_no)
