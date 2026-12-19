"""内置文件系统工具：read、write、edit 与多文件 apply_patch。"""

import asyncio
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from ..constant import ErrorCode
from ..event import FileDiff
from ..path_policy import PathPolicy, resolve_path_policy
from ..policy import ToolCallContext
from ..tool import LocalTool, ToolError, ToolOutput
from ._args import optional_bool, optional_positive_int, require_str

READ_DEFAULT_OFFSET: Final[int] = 1
READ_DEFAULT_LIMIT: Final[int] = 2000
READ_MAX_LINE_LENGTH: Final[int] = 2000
READ_MAX_BYTES: Final[int] = 50 * 1024

_PATCH_BEGIN: Final[str] = "*** Begin Patch"
_PATCH_END: Final[str] = "*** End Patch"
_PATCH_EOF: Final[str] = "*** End of File"
_PATCH_MOVE: Final[str] = "*** Move to: "
_PATCH_ADD: Final[str] = "*** Add File: "
_PATCH_DELETE: Final[str] = "*** Delete File: "
_PATCH_UPDATE: Final[str] = "*** Update File: "

_DASH_RE: Final[re.Pattern[str]] = re.compile(r"[\u2010-\u2015\u2212]")
_SQUOTE_RE: Final[re.Pattern[str]] = re.compile(r"[\u2018-\u201B]")
_DQUOTE_RE: Final[re.Pattern[str]] = re.compile(r"[\u201C-\u201F]")
_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"[\u00A0\u2002-\u200A\u202F\u205F\u3000]")

READ_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": "Path to read, resolved by the filesystem backend.",
        },
        "offset": {
            "type": "number",
            "description": "1-based first line to return. Defaults to 1.",
        },
        "limit": {
            "type": "number",
            "description": "Maximum number of lines to return. Defaults to 2000.",
        },
    },
    "required": ["file_path"],
}

WRITE_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": (
                "Path to write, resolved by the filesystem backend. "
                "Provide `file_path` before `content` in the arguments."
            ),
        },
        "content": {
            "type": "string",
            "description": "Full UTF-8 text content to write.",
        },
    },
    "required": ["file_path", "content"],
}

EDIT_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": (
                "Path to edit, resolved by the filesystem backend. "
                "Provide `file_path` before `old_string` and `new_string` in the arguments."
            ),
        },
        "old_string": {
            "type": "string",
            "description": "Literal text to replace.",
        },
        "new_string": {
            "type": "string",
            "description": (
                "Literal replacement text. Use an empty string to delete the match."
            ),
        },
        "replace_all": {
            "type": "boolean",
            "description": (
                "Replace all matches. Defaults to false; when false, "
                "old_string must appear exactly once."
            ),
        },
    },
    "required": ["file_path", "old_string", "new_string"],
}

APPLY_PATCH_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": (
                "Patch text: start with *** Begin Patch and end with *** End Patch. "
                "Use *** Add File: path with + lines; *** Update File: path, "
                "optionally followed by *** Move to: path, with @@ or @@ context "
                "and space-prefixed context, + added, or - removed lines; "
                "*** End of File anchors the last hunk to the file end. "
                "Use *** Delete File: path to delete. Paths are relative to the "
                "Session working directory."
            ),
        },
    },
    "required": ["input"],
}


@dataclass
class PatchHunk:
    """单个更新补丁块（hunk）的上下文锚点、旧行与新行定义。"""

    line_number: int
    context: str | None = None
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)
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


_PATCH_HEADERS: Final[
    tuple[tuple[str, Literal["add", "delete", "update"], str], ...]
] = (
    (_PATCH_ADD, "add", "Add File"),
    (_PATCH_DELETE, "delete", "Delete File"),
    (_PATCH_UPDATE, "update", "Update File"),
)


@dataclass(frozen=True)
class _PlannedPatchOp:
    """全量预检阶段计算出的单条可写盘补丁计划。"""

    op: PatchOperation
    src: Path
    dest: Path | None
    before: str | None
    after: str = ""


def _get_existing_posix_mode(target: Path) -> int | None:
    """在 POSIX 平台上获取已有文件的权限位，用于原子替换时保留可执行位。"""
    if os.name == "nt" or not target.exists():
        return None
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return None


def _atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int | None = None,
) -> None:
    """通过同目录临时文件 + fsync + os.replace 原子写入原始字节并保留既有权限位。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    preserved_mode: int | None = (
        mode if mode is not None else _get_existing_posix_mode(target)
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if preserved_mode is not None and os.name != "nt":
            os.chmod(tmp_path, preserved_mode)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(
    target: Path,
    content: str,
    *,
    mode: int | None = None,
) -> None:
    """通过同目录临时文件 + fsync + os.replace 原子写入 UTF-8 文本并保留既有权限位。"""
    _atomic_write_bytes(target, content.encode("utf-8"), mode=mode)


def _ensure_regular_file(
    target: Path,
    display_path: str,
    *,
    missing_hint: str = "",
) -> os.stat_result:
    """校验路径存在且为普通文件，拒绝目录、命名管道（FIFO）、套接字或设备节点。"""
    try:
        st: os.stat_result = target.stat()
    except FileNotFoundError as exc:
        raise ToolError(f'File not found: "{display_path}"{missing_hint}') from exc
    except OSError as exc:
        raise ToolError(f'Failed to stat "{display_path}": {exc}') from exc

    if stat.S_ISDIR(st.st_mode):
        raise ToolError(f'"{display_path}" is a directory, not a file.')
    if not stat.S_ISREG(st.st_mode):
        raise ToolError(
            f'Cannot access "{display_path}": not a regular file.'
        )
    return st


def _check_not_binary(target: Path, display_path: str) -> None:
    """抽样检查文件头部是否包含 NUL 字节，拒绝将二进制文件当作 UTF-8 文本读取。"""
    try:
        with target.open("rb") as f:
            sample: bytes = f.read(8192)
    except OSError as exc:
        raise ToolError(f'Failed to open "{display_path}": {exc}') from exc

    if b"\x00" in sample:
        raise ToolError(
            f'Cannot read "{display_path}": binary file detected (contains NUL bytes).'
        )


def _read_windowed_file(
    target: Path,
    display_path: str,
    *,
    offset: int,
    limit: int,
    max_line_length: int = READ_MAX_LINE_LENGTH,
    max_bytes: int = READ_MAX_BYTES,
) -> tuple[list[tuple[int, str]], int, bool]:
    """按有界流式窗口读取 UTF-8 文本行，限制单行字符数与总字节数并统计精确总行数。"""
    _check_not_binary(target, display_path)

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

        line_bytes: int = len(text.encode("utf-8")) + (1 if selected else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by_bytes = True
            return

        output_bytes += line_bytes
        selected.append((total_lines, text))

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
                    if _wants_next() and line_buf_len < line_cap:
                        piece: str = chunk[start : min(nl_pos, start + line_cap - line_buf_len)]
                        if piece:
                            line_buf.append(piece)
                            line_buf_len += len(piece)
                    _flush_line()
                    line_has_text = False
                    start = nl_pos + 1

                if start < len(chunk):
                    line_has_text = True
                    if _wants_next() and line_buf_len < line_cap:
                        piece = chunk[start : min(len(chunk), start + line_cap - line_buf_len)]
                        if piece:
                            line_buf.append(piece)
                            line_buf_len += len(piece)
    except UnicodeDecodeError as exc:
        raise ToolError(
            f'Cannot read "{display_path}": file is not valid UTF-8 text.'
        ) from exc
    except OSError as exc:
        raise ToolError(f'Failed to read "{display_path}": {exc}') from exc

    if line_has_text:
        _flush_line()

    if not truncated_by_bytes and offset > total_lines and not (
        total_lines == 0 and offset == 1
    ):
        raise ToolError(
            f'offset {offset} is out of range for "{display_path}" ({total_lines} lines)'
        )

    return selected, total_lines, truncated_by_bytes


def _format_read_envelope(
    display_path: str,
    lines: list[tuple[int, str]],
    *,
    offset: int,
    total_lines: int,
    truncated_by_bytes: bool,
) -> str:
    """将窗口读取结果格式化为标准 XML 信封与续读/文件尾页脚。"""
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
        body: str = f"{numbered}\n\n{footer}"
    else:
        body = footer

    return f"<path>{display_path}</path>\n<type>file</type>\n<content>\n{body}\n</content>"


def _format_write_envelope(
    display_path: str,
    operation: Literal["create", "update"],
) -> str:
    verb: str = "Created" if operation == "create" else "Updated"
    return (
        f"<path>{display_path}</path>\n<type>file</type>\n"
        f"<content>\n{verb} file\n</content>"
    )


def _normalize_punctuation(value: str) -> str:
    text: str = value.strip()
    text = _DASH_RE.sub("-", text)
    text = _SQUOTE_RE.sub("'", text)
    text = _DQUOTE_RE.sub('"', text)
    text = _SPACE_RE.sub(" ", text)
    return text


def _seek_sequence(
    lines: list[str],
    pattern: list[str],
    start: int,
    eof: bool,
) -> int | None:
    """在源文件行列表中按 4 级归一化顺序定位补丁片段起始索引。"""
    if not pattern:
        return start
    if len(pattern) > len(lines):
        return None

    last: int = len(lines) - len(pattern)
    if eof and last < start:
        return None
    first: int = last if eof else start
    normalizers = (
        lambda s: s,
        lambda s: s.rstrip(),
        lambda s: s.strip(),
        _normalize_punctuation,
    )

    for norm in normalizers:
        expected: list[str] = [norm(item) for item in pattern]
        for idx in range(first, last + 1):
            if all(
                norm(lines[idx + off]) == expected[off]
                for off in range(len(expected))
            ):
                return idx
    return None


def _ensure_hunk_non_empty(hunk: PatchHunk, line_no: int) -> None:
    if not hunk.old_lines and not hunk.new_lines:
        raise ToolError(
            f"Invalid patch at line {line_no}: "
            "Update hunk must contain context, added, or removed lines",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )


def _parse_file_header(header: str, line_no: int) -> PatchOperation | None:
    for prefix, kind, label in _PATCH_HEADERS:
        if header.startswith(prefix):
            target_path: str = header[len(prefix) :].strip()
            if not target_path:
                raise ToolError(
                    f"Invalid patch at line {line_no}: {label} path cannot be empty",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                )
            return PatchOperation(kind=kind, path=target_path, line_number=line_no)
    return None


def parse_patch(patch_text: str) -> list[PatchOperation]:
    """解析 *** Begin Patch ... *** End Patch 多文件补丁文本，不触碰文件系统。"""
    stripped_leading: str = patch_text.lstrip()
    leading_ws: str = patch_text[: len(patch_text) - len(stripped_leading)]
    line_offset: int = leading_ws.count("\n")

    trimmed: str = patch_text.strip()
    if not trimmed:
        raise ToolError(
            "Invalid patch at line 1: Expected '*** Begin Patch'",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )

    raw_lines: list[str] = re.split(r"\r?\n", trimmed)
    numbered: list[tuple[int, str]] = [
        (line_offset + idx + 1, text) for idx, text in enumerate(raw_lines)
    ]

    # 兼容可选的 EOF heredoc 外壳包装
    if (
        len(numbered) >= 4
        and numbered[0][1] in ("<<EOF", "<<'EOF'", '<<"EOF"')
        and numbered[-1][1].endswith("EOF")
    ):
        numbered = numbered[1:-1]

    if numbered[0][1].strip() != _PATCH_BEGIN:
        raise ToolError(
            f"Invalid patch at line {numbered[0][0]}: Expected '{_PATCH_BEGIN}'",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    if numbered[-1][1].strip() != _PATCH_END:
        raise ToolError(
            f"Invalid patch at line {numbered[-1][0]}: Expected '{_PATCH_END}'",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )

    operations: list[PatchOperation] = []
    ended: bool = False
    last_idx: int = len(numbered) - 1

    def _ensure_update_complete(op: PatchOperation | None, line_no: int) -> None:
        if op is None or op.kind != "update":
            return
        if not op.hunks:
            raise ToolError(
                f"Invalid patch at line {op.line_number}: "
                f"Update for '{op.path}' requires at least one hunk",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        _ensure_hunk_non_empty(op.hunks[-1], line_no)

    for idx in range(1, len(numbered)):
        line_no, line_text = numbered[idx]
        current: PatchOperation | None = operations[-1] if operations else None
        header: str = (
            line_text.rstrip()
            if current is not None and current.kind == "update" and idx < last_idx
            else line_text.strip()
        )

        if ended and idx < last_idx:
            if line_text.strip():
                raise ToolError(
                    f"Invalid patch at line {line_no}: Unexpected content after '{_PATCH_END}'",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                )
            continue

        if header == _PATCH_END:
            _ensure_update_complete(current, line_no)
            ended = True
            continue

        file_op: PatchOperation | None = _parse_file_header(header, line_no)
        if file_op is not None:
            _ensure_update_complete(current, line_no)
            operations.append(file_op)
        elif current is not None and current.kind == "add" and line_text.startswith("+"):
            current.content += f"{line_text[1:]}\n"
        elif current is not None and current.kind == "update":
            _read_update_line(current, line_no, line_text)
        else:
            raise ToolError(
                f"Invalid patch at line {line_no}: "
                "Expected an Add File, Delete File, or Update File header; "
                "added content must start with '+'",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )

    return operations


def _read_update_line(op: PatchOperation, line_no: int, line_text: str) -> None:
    """将单行更新内容解析并追加到当前 PatchOperation 的 hunks 列表中。"""
    trimmed: str = line_text.rstrip()
    previous: PatchHunk | None = op.hunks[-1] if op.hunks else None
    is_marker: bool = trimmed == "@@" or trimmed.startswith("@@ ")

    if previous is not None and previous.is_end_of_file:
        if trimmed == "":
            return
        if not is_marker:
            raise ToolError(
                f"Invalid patch at line {line_no}: Expected '@@' after '{_PATCH_EOF}'",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )

    if previous is None and op.move_to is None and trimmed.startswith(_PATCH_MOVE):
        dest: str = trimmed[len(_PATCH_MOVE) :].strip()
        if not dest:
            raise ToolError(
                f"Invalid patch at line {line_no}: Move destination path cannot be empty",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        op.move_to = dest
        return

    if is_marker:
        if previous is not None:
            _ensure_hunk_non_empty(previous, line_no)
        op.hunks.append(
            PatchHunk(
                line_number=line_no,
                context=trimmed[3:] if trimmed.startswith("@@ ") else None,
            )
        )
        return

    if trimmed == _PATCH_EOF:
        if previous is not None:
            _ensure_hunk_non_empty(previous, line_no)
            previous.is_end_of_file = True
        return

    prefix: str = line_text[:1]
    if line_text != "" and prefix not in (" ", "+", "-"):
        raise ToolError(
            f"Invalid patch at line {line_no}: "
            "Expected a context (' '), added ('+'), removed ('-') line, or '@@'",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )

    if previous is None:
        previous = PatchHunk(line_number=line_no)
        op.hunks.append(previous)

    body: str = line_text[1:] if line_text else ""
    if prefix == "+":
        previous.new_lines.append(body)
    elif prefix == "-":
        previous.old_lines.append(body)
    else:
        previous.old_lines.append(body)
        previous.new_lines.append(body)


def apply_hunks(before: str, hunks: list[PatchHunk]) -> str:
    """在内存中将补丁 hunk 列表应用到原始文本，保留原文件换行风格，不匹配时抛出 ToolError。"""
    line_ending: str = "\r\n" if "\r\n" in before else "\n"
    normalized: str = before.replace("\r\n", "\n")
    original: list[str] = normalized.split("\n")
    if original and original[-1] == "":
        original.pop()

    replacements: list[tuple[int, int, list[str]]] = []
    line_index: int = 0

    for hunk in hunks:
        if hunk.context is not None:
            found_ctx: int | None = _seek_sequence(
                original, [hunk.context], line_index, False
            )
            if found_ctx is None:
                raise ToolError(
                    f"Failed to locate context '@@ {hunk.context}' (patch line {hunk.line_number})"
                )
            line_index = found_ctx + 1

        if not hunk.old_lines:
            insert_at: int = (
                len(original) - 1
                if original and original[-1] == ""
                else len(original)
            )
            replacements.append((insert_at, 0, list(hunk.new_lines)))
            continue

        pattern: list[str] = list(hunk.old_lines)
        new_lines: list[str] = list(hunk.new_lines)
        found: int | None = _seek_sequence(
            original, pattern, line_index, hunk.is_end_of_file
        )
        if found is None and pattern and pattern[-1] == "":
            pattern = pattern[:-1]
            if new_lines and new_lines[-1] == "":
                new_lines = new_lines[:-1]
            found = _seek_sequence(
                original, pattern, line_index, hunk.is_end_of_file
            )

        if found is None:
            snippet: str = pattern[0] if pattern else ""
            raise ToolError(
                f"Failed to match hunk at patch line {hunk.line_number} "
                f"(starting near '{snippet}')"
            )

        replacements.append((found, len(pattern), new_lines))
        line_index = found + len(pattern)

    # 按起始行稳定排序后逆序替换，避免前序替换偏移影响后续索引
    replacements.sort(key=lambda item: item[0])
    lines: list[str] = list(original)
    for start, old_len, new_lines in reversed(replacements):
        lines[start : start + old_len] = new_lines

    if not lines or lines[-1] != "":
        lines.append("")
    return line_ending.join(lines)


def _format_relative_display(path: Path, cwd: Path) -> str:
    try:
        return path.relative_to(cwd).as_posix()
    except ValueError:
        return str(path)


def _check_not_symlink_target(raw_path: str, cwd: Path) -> None:
    """补丁操作拒绝直接以符号链接作为源或目标路径。"""
    candidate: Path = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = cwd / candidate
    if candidate.is_symlink():
        raise ToolError(
            f"Patch target '{raw_path}' is a symbolic link and cannot be patched directly",
            code=ErrorCode.PERMISSION_DENIED,
        )


def _file_stat_meta(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"path": str(path), "mtime_ns": st.st_mtime_ns, "size": st.st_size}


def _read_file_sync(
    policy: PathPolicy,
    file_path: str,
    offset: int,
    limit: int,
) -> ToolOutput:
    """在工作线程中执行路径校验、有界窗口读取与信封封装。"""
    resolved: Path = policy.resolve(file_path, "read")
    display_path: str = str(resolved)
    st: os.stat_result = _ensure_regular_file(resolved, display_path)

    lines, total_lines, truncated_by_bytes = _read_windowed_file(
        resolved, display_path, offset=offset, limit=limit
    )
    content: str = _format_read_envelope(
        display_path,
        lines,
        offset=offset,
        total_lines=total_lines,
        truncated_by_bytes=truncated_by_bytes,
    )
    return ToolOutput(
        content=content,
        meta={
            "path": display_path,
            "mtime_ns": st.st_mtime_ns,
            "size": st.st_size,
            "offset": offset,
            "total_lines": total_lines,
        },
    )


def _write_file_sync(
    policy: PathPolicy,
    file_path: str,
    content: str,
) -> ToolOutput:
    """在工作线程中执行写前旧值快照与原子写盘。"""
    resolved: Path = policy.resolve(file_path, "write")
    display_path: str = str(resolved)

    before: str | None = None
    if resolved.exists():
        _ensure_regular_file(resolved, display_path)
        try:
            with resolved.open(
                "r", encoding="utf-8", errors="replace", newline=""
            ) as f:
                before = f.read()
        except OSError as exc:
            raise ToolError(
                f'Failed to inspect existing file "{display_path}": {exc}'
            ) from exc

    try:
        _atomic_write_text(resolved, content)
    except OSError as exc:
        raise ToolError(f'Failed to write "{display_path}": {exc}') from exc

    operation: Literal["create", "update"] = "create" if before is None else "update"
    meta: dict[str, Any] = _file_stat_meta(resolved)
    meta["operation"] = operation
    return ToolOutput(
        content=_format_write_envelope(display_path, operation),
        diffs=(FileDiff(path=display_path, old_text=before, new_text=content),),
        meta=meta,
    )


def _edit_file_sync(
    policy: PathPolicy,
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
) -> ToolOutput:
    """在工作线程中执行唯一匹配校验与原子替换写盘。"""
    resolved: Path = policy.resolve(file_path, "write")
    display_path: str = str(resolved)

    _ensure_regular_file(
        resolved,
        display_path,
        missing_hint=". Check the path or create it with write.",
    )
    _check_not_binary(resolved, display_path)
    try:
        with resolved.open("r", encoding="utf-8", newline="") as f:
            before: str = f.read()
    except UnicodeDecodeError as exc:
        raise ToolError(
            f'Cannot edit "{display_path}": file is not valid UTF-8 text.'
        ) from exc
    except OSError as exc:
        raise ToolError(f'Failed to read "{display_path}": {exc}') from exc

    count: int = before.count(old_string)
    if count == 0:
        raise ToolError(
            f'old_string not found in "{display_path}". '
            "Re-read the file with read and verify exact text, whitespace, "
            "and indentation before retrying."
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f'old_string matched {count} times in "{display_path}". '
            "Provide more surrounding context to uniquely identify the target, "
            "or set replace_all=true to replace all occurrences."
        )

    after: str = (
        before.replace(old_string, new_string)
        if replace_all
        else before.replace(old_string, new_string, 1)
    )
    try:
        _atomic_write_text(resolved, after)
    except OSError as exc:
        raise ToolError(f'Failed to write "{display_path}": {exc}') from exc

    message: str = (
        f"The file {display_path} has been updated. All occurrences were successfully replaced."
        if replace_all
        else f"The file {display_path} has been updated successfully."
    )
    return ToolOutput(
        content=message,
        diffs=(FileDiff(path=display_path, old_text=before, new_text=after),),
        meta=_file_stat_meta(resolved),
    )


def _preflight_patch(
    operations: list[PatchOperation],
    policy: PathPolicy,
) -> list[_PlannedPatchOp]:
    """全量预检全部补丁路径与 hunk 推演，任一问题汇总报错且零落盘。"""
    planned: list[_PlannedPatchOp] = []
    virtual: dict[Path, str | None] = {}
    errors: list[str] = []

    def _load_virtual(target: Path) -> str | None:
        if target in virtual:
            return virtual[target]
        if not target.exists():
            virtual[target] = None
            return None
        _ensure_regular_file(target, str(target))
        _check_not_binary(target, str(target))
        with target.open("r", encoding="utf-8", newline="") as f:
            text: str = f.read()
        virtual[target] = text
        return text

    for idx, op in enumerate(operations):
        try:
            src: Path = policy.resolve(op.path, "write")
            _check_not_symlink_target(op.path, policy.cwd)
            dest: Path | None = None
            if op.move_to is not None:
                dest = policy.resolve(op.move_to, "write")
                _check_not_symlink_target(op.move_to, policy.cwd)

            if op.kind == "add":
                if _load_virtual(src) is not None:
                    raise ToolError(f"cannot add '{op.path}': file already exists")
                virtual[src] = op.content
                planned.append(_PlannedPatchOp(op, src, None, None, op.content))
            elif op.kind == "delete":
                existing: str | None = _load_virtual(src)
                if existing is None:
                    raise ToolError(f"cannot delete '{op.path}': file not found")
                virtual[src] = None
                planned.append(_PlannedPatchOp(op, src, None, existing))
            else:
                existing = _load_virtual(src)
                if existing is None:
                    raise ToolError(f"cannot update '{op.path}': file not found")
                updated: str = apply_hunks(existing, op.hunks)
                if dest is not None and dest != src:
                    if _load_virtual(dest) is not None:
                        raise ToolError(
                            f"cannot move '{op.path}' to '{op.move_to}': destination already exists"
                        )
                    virtual[src] = None
                    virtual[dest] = updated
                else:
                    virtual[src] = updated
                planned.append(_PlannedPatchOp(op, src, dest, existing, updated))
        except Exception as exc:
            errors.append(
                f"- operation {idx + 1} ({op.kind} {op.path}, patch line {op.line_number}): {exc}"
            )

    if errors:
        raise ToolError(
            f"Patch rejected before any change ({len(errors)} problems):\n"
            + "\n".join(errors)
        )
    return planned


def _apply_patch_sync(
    operations: list[PatchOperation],
    policy: PathPolicy,
) -> ToolOutput:
    """在工作线程中执行补丁全量预检、原始字节快照、顺序写盘与失败逆序回滚。"""
    planned: list[_PlannedPatchOp] = _preflight_patch(operations, policy)

    # 记录触及文件的原始字节与权限位快照，用于写盘中途失败时尽力逆序恢复
    originals: dict[Path, tuple[bytes, int | None] | None] = {}
    for item in planned:
        for touched in (item.src, item.dest):
            if touched is None or touched in originals:
                continue
            if touched.is_file():
                originals[touched] = (
                    touched.read_bytes(),
                    _get_existing_posix_mode(touched),
                )
            else:
                originals[touched] = None

    modified_paths: list[Path] = []
    diffs: list[FileDiff] = []

    def _mark_modified(path_item: Path) -> None:
        if path_item not in modified_paths:
            modified_paths.append(path_item)

    try:
        for item in planned:
            if item.op.kind == "add":
                _mark_modified(item.src)
                _atomic_write_text(item.src, item.after)
                diffs.append(
                    FileDiff(path=str(item.src), old_text=None, new_text=item.after)
                )
            elif item.op.kind == "delete":
                _mark_modified(item.src)
                item.src.unlink()
                diffs.append(
                    FileDiff(path=str(item.src), old_text=item.before, new_text=None)
                )
            else:
                src_orig = originals.get(item.src)
                src_mode: int | None = src_orig[1] if src_orig is not None else None
                if item.dest is not None and item.dest != item.src:
                    _mark_modified(item.dest)
                    _atomic_write_text(item.dest, item.after, mode=src_mode)
                    _mark_modified(item.src)
                    item.src.unlink()
                    diffs.append(
                        FileDiff(
                            path=str(item.src), old_text=item.before, new_text=None
                        )
                    )
                    diffs.append(
                        FileDiff(
                            path=str(item.dest), old_text=None, new_text=item.after
                        )
                    )
                else:
                    _mark_modified(item.src)
                    _atomic_write_text(item.src, item.after, mode=src_mode)
                    diffs.append(
                        FileDiff(
                            path=str(item.src),
                            old_text=item.before,
                            new_text=item.after,
                        )
                    )
    except OSError as exc:
        rollback_failures: list[str] = []
        for path_to_restore in reversed(modified_paths):
            orig_entry = originals.get(path_to_restore)
            try:
                if orig_entry is None:
                    path_to_restore.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(
                        path_to_restore, orig_entry[0], mode=orig_entry[1]
                    )
            except OSError as rb_exc:
                rollback_failures.append(f"{path_to_restore}: {rb_exc}")

        rollback_note: str = (
            "Best-effort rollback restored prior file contents."
            if not rollback_failures
            else "Best-effort rollback partially failed: "
            + "; ".join(rollback_failures)
        )
        raise ToolError(f"Patch write failed: {exc}. {rollback_note}") from exc

    summary_lines: list[str] = ["Success. Updated the following files:"]
    for group_kind, prefix in (("add", "A"), ("update", "M"), ("delete", "D")):
        for item in planned:
            if item.op.kind != group_kind:
                continue
            target: Path = item.dest if item.dest is not None else item.src
            summary_lines.append(
                f"{prefix} {_format_relative_display(target, policy.cwd)}"
            )

    file_states: dict[str, dict[str, int] | None] = {}
    for path_item in modified_paths:
        path_key: str = str(path_item)
        if path_item.is_file():
            st = path_item.stat()
            file_states[path_key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
        else:
            file_states[path_key] = None

    return ToolOutput(
        content="\n".join(summary_lines),
        diffs=tuple(diffs),
        meta={
            "affected_paths": [str(p) for p in modified_paths],
            "file_states": file_states,
        },
    )


def create_file_tools(
    *,
    include_edit: bool = True,
    include_apply_patch: bool = True,
    path_policy: PathPolicy | None = None,
    home_dir: Path | None = None,
) -> list[LocalTool]:
    """创建内置文件读写与补丁工具集，支持按配置选择 edit / apply_patch 组合。"""

    async def _read_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        file_path: str = require_str(args, "file_path")
        offset: int = optional_positive_int(
            args, "offset", default=READ_DEFAULT_OFFSET
        )
        limit: int = optional_positive_int(args, "limit", default=READ_DEFAULT_LIMIT)
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        return await asyncio.to_thread(_read_file_sync, policy, file_path, offset, limit)

    async def _write_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        file_path: str = require_str(args, "file_path")
        content: str = require_str(args, "content", allow_empty=True)
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        return await asyncio.to_thread(_write_file_sync, policy, file_path, content)

    async def _edit_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        file_path: str = require_str(args, "file_path")
        old_string: str = require_str(args, "old_string", allow_whitespace=True)
        new_string: str = require_str(args, "new_string", allow_empty=True)
        replace_all: bool = optional_bool(args, "replace_all")
        if old_string == new_string:
            raise ToolError(
                "old_string and new_string must differ",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        return await asyncio.to_thread(
            _edit_file_sync, policy, file_path, old_string, new_string, replace_all
        )

    async def _apply_patch_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        patch_input: str = require_str(args, "input")
        operations: list[PatchOperation] = parse_patch(patch_input)
        if not operations:
            return ToolOutput(
                content="Success. No operations in patch.",
                meta={"affected_paths": [], "file_states": {}},
            )
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        return await asyncio.to_thread(_apply_patch_sync, operations, policy)

    write_guidance: str = (
        "Read an existing file before overwriting it with write and prefer edit for targeted changes."
        if include_edit
        else "Read an existing file before overwriting it with write."
    )

    tools: list[LocalTool] = [
        LocalTool(
            name="read",
            description="Read a UTF-8 text file and return line-numbered content.",
            parameters=READ_PARAMETERS,
            handler=_read_handler,
            concurrency_safe=True,
            guidance="Use read to inspect files instead of shell cat, head, or tail.",
            access="read",
        ),
        LocalTool(
            name="write",
            description="Create or fully replace a UTF-8 text file.",
            parameters=WRITE_PARAMETERS,
            handler=_write_handler,
            concurrency_safe=False,
            guidance=write_guidance,
            access="write",
        ),
    ]

    if include_edit:
        tools.append(
            LocalTool(
                name="edit",
                description="Edit an existing UTF-8 text file by replacing literal text.",
                parameters=EDIT_PARAMETERS,
                handler=_edit_handler,
                concurrency_safe=False,
                guidance="Read a file before editing it unless you just created or edited it in this session.",
                access="write",
            )
        )

    if include_apply_patch:
        tools.append(
            LocalTool(
                name="apply_patch",
                description=(
                    "Create, update, delete, or move UTF-8 text files with one patch; "
                    "prefer it over multiple edit calls when a change spans several files "
                    "or separated regions."
                ),
                parameters=APPLY_PATCH_PARAMETERS,
                handler=_apply_patch_handler,
                concurrency_safe=False,
                guidance=(
                    "Use apply_patch for multi-file or multi-hunk edits; every hunk is "
                    "validated before writing."
                ),
                access="write",
            )
        )

    return tools
