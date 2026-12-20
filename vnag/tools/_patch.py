"""文件原子写盘、普通文件校验与多文件 apply_patch 预检/回滚辅助。"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Final, Literal

from vnag.object import ToolError
from vnag.path_policy import PathAccessError, PathPolicy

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


@dataclass
class PatchHunk:
    """单个更新补丁块（hunk）的上下文锚点、旧行、新行与逐行操作记录。"""

    line_number: int
    context: str | None = None
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)
    changes: list[tuple[Literal[" ", "-", "+"], str]] = field(default_factory=list)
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
    after: str = ""


def get_existing_posix_mode(target: Path) -> int | None:
    """在 POSIX 平台上获取已有文件的权限位，用于原子替换时保留可执行位。"""
    if os.name == "nt" or not target.exists():
        return None
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return None


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int | None = None,
) -> None:
    """通过同目录临时文件 + fsync + os.replace 原子写入原始字节并保留既有权限位。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    preserved_mode: int | None = (
        mode if mode is not None else get_existing_posix_mode(target)
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path: Path = Path(tmp_name)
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


def atomic_write_text(
    target: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    mode: int | None = None,
) -> None:
    """通过同目录临时文件 + fsync + os.replace 原子写入文本并保留既有权限位。"""
    atomic_write_bytes(target, content.encode(encoding), mode=mode)


def is_terminal_symlink(path: str, cwd: Path) -> bool:
    """判断路径末级条目本身是否为符号链接（解析父目录但不解引用末级名称）。"""
    raw_path: Path = Path(path).expanduser()
    candidate: Path = raw_path if raw_path.is_absolute() else cwd / raw_path
    if candidate.name in ("", ".", ".."):
        return False
    parent_real: Path = Path(os.path.realpath(candidate.parent))
    return (parent_real / candidate.name).is_symlink()


def ensure_regular_file(
    target: Path,
    display_path: str,
    *,
    missing_hint: str = "",
) -> os.stat_result:
    """校验路径存在且为普通文件，拒绝目录、命名管道、套接字或设备节点。"""
    try:
        st: os.stat_result = target.stat()
    except FileNotFoundError as exc:
        raise ToolError(f'文件不存在: "{display_path}"{missing_hint}') from exc
    except OSError as exc:
        raise ToolError(f'无法访问文件 "{display_path}": {exc}') from exc

    if stat.S_ISDIR(st.st_mode):
        raise ToolError(f'路径 "{display_path}" 是目录而非文件。')
    if not stat.S_ISREG(st.st_mode):
        raise ToolError(f'路径 "{display_path}" 不是普通文件。')
    return st


def check_not_binary(target: Path, display_path: str) -> None:
    """抽样检查文件头部 8 KiB 是否包含 NUL 字节，拒绝将明显二进制文件当作文本处理。"""
    try:
        with target.open("rb") as f:
            sample: bytes = f.read(8192)
    except OSError as exc:
        raise ToolError(f'打开文件失败 "{display_path}": {exc}') from exc

    if b"\x00" in sample:
        raise ToolError(f'二进制文件不可作为文本处理（包含 NUL 字节）: "{display_path}"')


def _normalize_punctuation(value: str) -> str:
    """归一化常见 Unicode 破折号、引号与空白字符以支持补丁末级容错定位。"""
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
    """确保更新 hunk 至少包含一条上下文、新增或删除行。"""
    if not hunk.old_lines and not hunk.new_lines:
        raise ToolError(f"补丁语法错误（第 {line_no} 行）: 更新 hunk 不能为空")


def _parse_file_header(header: str, line_no: int) -> PatchOperation | None:
    """解析 Add / Delete / Update 文件操作头，非头行返回 None。"""
    for prefix, kind, label in _PATCH_HEADERS:
        if header.startswith(prefix):
            target_path: str = header[len(prefix) :].strip()
            if not target_path:
                raise ToolError(
                    f"补丁语法错误（第 {line_no} 行）: {label} 路径不能为空"
                )
            return PatchOperation(kind=kind, path=target_path, line_number=line_no)
    return None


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
                f"补丁语法错误（第 {line_no} 行）: '{_PATCH_EOF}' 后预期为 '@@'"
            )

    if previous is None and op.move_to is None and trimmed.startswith(_PATCH_MOVE):
        dest: str = trimmed[len(_PATCH_MOVE) :].strip()
        if not dest:
            raise ToolError(
                f"补丁语法错误（第 {line_no} 行）: Move 目标路径不能为空"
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
            f"补丁语法错误（第 {line_no} 行）: 预期上下文(' ')、新增('+')、删除('-')或 '@@'"
        )

    if previous is None:
        previous = PatchHunk(line_number=line_no)
        op.hunks.append(previous)

    body: str = line_text[1:] if line_text else ""
    if prefix == "+":
        previous.new_lines.append(body)
        previous.changes.append(("+", body))
    elif prefix == "-":
        previous.old_lines.append(body)
        previous.changes.append(("-", body))
    else:
        previous.old_lines.append(body)
        previous.new_lines.append(body)
        previous.changes.append((" ", body))


def parse_patch(patch_text: str) -> list[PatchOperation]:
    """解析 `*** Begin Patch` ... `*** End Patch` 多文件补丁文本，不触碰文件系统。"""
    stripped_leading: str = patch_text.lstrip()
    leading_ws: str = patch_text[: len(patch_text) - len(stripped_leading)]
    line_offset: int = leading_ws.count("\n")

    trimmed: str = patch_text.strip()
    if not trimmed:
        raise ToolError(f"补丁语法错误（第 1 行）: 预期 '{_PATCH_BEGIN}'")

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
            f"补丁语法错误（第 {numbered[0][0]} 行）: 预期 '{_PATCH_BEGIN}'"
        )
    if numbered[-1][1].strip() != _PATCH_END:
        raise ToolError(
            f"补丁语法错误（第 {numbered[-1][0]} 行）: 预期 '{_PATCH_END}'"
        )

    operations: list[PatchOperation] = []
    ended: bool = False
    last_idx: int = len(numbered) - 1

    def _ensure_update_complete(op: PatchOperation | None, line_no: int) -> None:
        if op is None or op.kind != "update":
            return
        if not op.hunks:
            raise ToolError(
                f"补丁语法错误（第 {op.line_number} 行）: 更新 '{op.path}' 至少需要一个 hunk"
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
                    f"补丁语法错误（第 {line_no} 行）: '{_PATCH_END}' 后出现多余内容"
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
                f"补丁语法错误（第 {line_no} 行）: "
                "预期 Add/Delete/Update 文件头，或以 '+' 开头的新增文件行"
            )

    return operations


def _build_replacement_lines(
    original: list[str],
    found: int,
    matched_len: int,
    hunk: PatchHunk,
    *,
    trimmed_trailing_empty: bool,
) -> list[str]:
    """根据匹配到的源文件切片构造替换结果，保持未变更上下文行的原始缩进与字符。"""
    if not hunk.changes:
        return list(hunk.new_lines[:-1] if trimmed_trailing_empty else hunk.new_lines)

    changes: list[tuple[Literal[" ", "-", "+"], str]] = list(hunk.changes)
    if trimmed_trailing_empty and changes and changes[-1] == (" ", ""):
        changes.pop()

    rebuilt: list[str] = []
    old_offset: int = 0
    for kind, text in changes:
        match kind:
            case " ":
                rebuilt.append(
                    original[found + old_offset] if old_offset < matched_len else text
                )
                old_offset += 1
            case "-":
                old_offset += 1
            case "+":
                rebuilt.append(text)
    return rebuilt


def apply_hunks(before: str, hunks: list[PatchHunk]) -> str:
    """
    在内存中将补丁 hunk 列表应用到原始文本。

    保留原文件的 CRLF/LF 风格、原始文件尾换行状态及未变更上下文行的真实缩进，
    不匹配时抛出 ToolError。
    """
    line_ending: str = "\r\n" if "\r\n" in before else "\n"
    normalized: str = before.replace("\r\n", "\n")
    has_trailing_nl: bool = normalized.endswith("\n")
    body_text: str = normalized[:-1] if has_trailing_nl else normalized
    original: list[str] = body_text.split("\n") if body_text else []

    replacements: list[tuple[int, int, list[str]]] = []
    line_index: int = 0

    for hunk in hunks:
        if hunk.context is not None:
            found_ctx: int | None = _seek_sequence(
                original, [hunk.context], line_index, False
            )
            if found_ctx is None:
                raise ToolError(
                    f"未定位到上下文 '@@ {hunk.context}'（补丁第 {hunk.line_number} 行）"
                )
            line_index = found_ctx + 1

        # 纯新增 hunk：有上下文锚点时插入锚点之后，无锚点时追加至文件末尾
        if not hunk.old_lines:
            insert_at: int = line_index if hunk.context is not None else len(original)
            replacements.append((insert_at, 0, list(hunk.new_lines)))
            continue

        pattern: list[str] = list(hunk.old_lines)
        trimmed_trailing_empty: bool = False
        found: int | None = _seek_sequence(
            original, pattern, line_index, hunk.is_end_of_file
        )
        # 仅当多行模式末尾附带多余空上下文行时做容错，严禁将单行删除模式裁为空列表
        if (
            found is None
            and len(pattern) > 1
            and pattern[-1] == ""
            and (not hunk.changes or hunk.changes[-1] == (" ", ""))
        ):
            pattern = pattern[:-1]
            trimmed_trailing_empty = True
            found = _seek_sequence(
                original, pattern, line_index, hunk.is_end_of_file
            )

        if found is None:
            snippet: str = pattern[0] if pattern else ""
            raise ToolError(
                f"补丁第 {hunk.line_number} 行 hunk 匹配失败（起始行附近: '{snippet}'）"
            )

        rebuilt: list[str] = _build_replacement_lines(
            original,
            found,
            len(pattern),
            hunk,
            trimmed_trailing_empty=trimmed_trailing_empty,
        )
        replacements.append((found, len(pattern), rebuilt))
        line_index = found + len(pattern)

    # 按起始行稳定排序后逆序替换，避免前序替换偏移影响后续索引
    replacements.sort(key=lambda item: item[0])
    lines: list[str] = list(original)
    for start, old_len, new_lines in reversed(replacements):
        lines[start : start + old_len] = new_lines

    if not lines:
        return ""
    joined: str = line_ending.join(lines)
    # 保留原始 EOF 换行状态；空文件首次追加内容时补尾换行
    if has_trailing_nl or before == "":
        joined += line_ending
    return joined


def _format_relative_display(path: Path, cwd: Path) -> str:
    """将路径格式化为相对工作区的 POSIX 显示路径。"""
    try:
        return path.relative_to(cwd).as_posix()
    except ValueError:
        return str(path)


def _norm_key(path: Path) -> str:
    """按平台大小写规则归一化路径键用于预检冲突判断。"""
    return os.path.normcase(str(path))


def _preflight_patch(
    operations: list[PatchOperation],
    policy: PathPolicy,
) -> list[_PlannedPatchOp]:
    """全量预检全部补丁路径写权限、文件/目录冲突与 hunk 推演，任一失败零落盘。"""
    planned: list[_PlannedPatchOp] = []
    virtual: dict[Path, str | None] = {}
    touched_file_keys: set[str] = set()
    touched_dir_keys: set[str] = set()
    errors: list[str] = []

    def _register_path_roles(target: Path) -> None:
        key: str = _norm_key(target)
        if key in touched_dir_keys:
            raise ToolError(f"补丁内路径 '{target}' 同时作为目录与文件，存在结构冲突")
        for parent in target.parents:
            if parent == policy.cwd.parent:
                break
            p_key: str = _norm_key(parent)
            if p_key in touched_file_keys:
                raise ToolError(
                    f"补丁内父路径 '{parent}' 同时作为文件与目录，存在结构冲突"
                )
            touched_dir_keys.add(p_key)
        touched_file_keys.add(key)

    def _load_virtual(target: Path) -> str | None:
        if target in virtual:
            return virtual[target]
        if not target.exists():
            virtual[target] = None
            return None
        ensure_regular_file(target, str(target))
        check_not_binary(target, str(target))
        try:
            with target.open("r", encoding="utf-8", newline="") as f:
                text: str = f.read()
        except UnicodeDecodeError as exc:
            raise ToolError(f'文件 "{target}" 不是有效的 UTF-8 文本') from exc
        virtual[target] = text
        return text

    def _resolve_target(raw_path: str, symlink_reason: str) -> Path:
        resolved: Path = policy.resolve(raw_path, "write")
        if is_terminal_symlink(raw_path, policy.cwd):
            raise PathAccessError(raw_path, symlink_reason)
        _register_path_roles(resolved)
        return resolved

    for idx, op in enumerate(operations):
        try:
            src: Path = _resolve_target(
                op.path, "禁止通过 apply_patch 直接修改符号链接"
            )
            dest: Path | None = (
                _resolve_target(
                    op.move_to, "禁止通过 apply_patch 将目标移动到符号链接"
                )
                if op.move_to is not None
                else None
            )

            match op.kind:
                case "add":
                    if _load_virtual(src) is not None:
                        raise ToolError(f"无法新增 '{op.path}': 文件已存在")
                    virtual[src] = op.content
                    planned.append(_PlannedPatchOp(op, src, None, op.content))
                case "delete":
                    existing: str | None = _load_virtual(src)
                    if existing is None:
                        raise ToolError(f"无法删除 '{op.path}': 文件不存在")
                    virtual[src] = None
                    planned.append(_PlannedPatchOp(op, src, None))
                case "update":
                    existing = _load_virtual(src)
                    if existing is None:
                        raise ToolError(f"无法更新 '{op.path}': 文件不存在")
                    updated: str = apply_hunks(existing, op.hunks)
                    if dest is not None and dest != src:
                        if _load_virtual(dest) is not None:
                            raise ToolError(
                                f"无法移动 '{op.path}' 到 '{op.move_to}': 目标文件已存在"
                            )
                        virtual[src] = None
                        virtual[dest] = updated
                    else:
                        virtual[src] = updated
                    planned.append(_PlannedPatchOp(op, src, dest, updated))
        except Exception as exc:
            errors.append(
                f"- 操作 {idx + 1} ({op.kind} {op.path}, 补丁第 {op.line_number} 行): {exc}"
            )

    if errors:
        raise ToolError(
            f"补丁预检失败，未写入任何文件（共 {len(errors)} 处问题）:\n"
            + "\n".join(errors)
        )
    return planned


def apply_patch_sync(patch_text: str, policy: PathPolicy) -> str:
    """执行补丁解析、全量预检、原始字节快照、顺序原子写盘与失败尽力逆序回滚。"""
    operations: list[PatchOperation] = parse_patch(patch_text)
    if not operations:
        return "补丁未包含任何文件操作。"

    planned: list[_PlannedPatchOp] = _preflight_patch(operations, policy)

    # 写盘前记录全部触及路径的原始字节与 POSIX 权限位，供中途失败时尽力逆序回滚
    originals: dict[Path, tuple[bytes, int | None] | None] = {}
    for item in planned:
        for touched in (item.src, item.dest):
            if touched is None or touched in originals:
                continue
            if touched.is_file():
                originals[touched] = (
                    touched.read_bytes(),
                    get_existing_posix_mode(touched),
                )
            else:
                originals[touched] = None

    modified_paths: list[Path] = []

    def _mark_modified(path_item: Path) -> None:
        if path_item not in modified_paths:
            modified_paths.append(path_item)

    # 仅在实际写盘/删除成功后登记 modified_paths，避免回滚触碰未实际修改的失败目标
    try:
        for item in planned:
            match item.op.kind:
                case "add":
                    atomic_write_text(item.src, item.after)
                    _mark_modified(item.src)
                case "delete":
                    item.src.unlink()
                    _mark_modified(item.src)
                case "update":
                    src_orig = originals.get(item.src)
                    src_mode: int | None = src_orig[1] if src_orig is not None else None
                    if item.dest is not None and item.dest != item.src:
                        atomic_write_text(item.dest, item.after, mode=src_mode)
                        _mark_modified(item.dest)
                        item.src.unlink()
                        _mark_modified(item.src)
                    else:
                        atomic_write_text(item.src, item.after, mode=src_mode)
                        _mark_modified(item.src)
    except OSError as exc:
        rollback_failures: list[str] = []
        for path_to_restore in reversed(modified_paths):
            orig_entry = originals.get(path_to_restore)
            try:
                if orig_entry is None:
                    path_to_restore.unlink(missing_ok=True)
                else:
                    atomic_write_bytes(
                        path_to_restore, orig_entry[0], mode=orig_entry[1]
                    )
            except OSError as rb_exc:
                rollback_failures.append(f"{path_to_restore}: {rb_exc}")

        rollback_note: str = (
            "已尽力回滚恢复原文件内容。"
            if not rollback_failures
            else "尽力回滚部分失败: " + "; ".join(rollback_failures)
        )
        raise ToolError(f"补丁写盘失败: {exc}。{rollback_note}") from exc

    summary_lines: list[str] = ["补丁应用成功，已更新以下文件:"]
    for group_kind, prefix in (("add", "A"), ("update", "M"), ("delete", "D")):
        for item in planned:
            if item.op.kind != group_kind:
                continue
            target: Path = item.dest if item.dest is not None else item.src
            summary_lines.append(
                f"{prefix} {_format_relative_display(target, policy.cwd)}"
            )
    return "\n".join(summary_lines)
