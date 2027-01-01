"""定位补丁块，按顺序预检并提交文件修改。"""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
from threading import Lock
from typing import Final
from uuid import uuid4

from loguru import logger

from ...gateway import sanitize_diagnostic
from ...interaction import get_cancel_check
from ...object import ToolError
from ...patch import PATCH_WHITESPACE, PatchHunk, PatchOperation, parse_patch
from ...policy import PathAccessError, PathPolicy, ensure_regular_file

# 三个文件修改工具共用一把锁，避免另一会话在预检和提交之间插入写入。
_WRITE_LOCK: Final[Lock] = Lock()
_CANCEL_POLL_SECONDS: Final[float] = 0.05  # 等待写锁时检查取消的间隔
_MUTATION_READ_CHUNK_BYTES: Final[int] = 64 * 1024

# 末级容错匹配用：常见 Unicode 破折号、弯引号与特殊空白归一化正则
_DASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2010-\u2015\u2212]")
_SINGLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2018-\u201B]")
_DOUBLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u201C-\u201F]")
_SPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u00A0\u2002-\u200A\u202F\u205F\u3000]")


@dataclass(frozen=True, slots=True)
class _Operation:
    """保留显示路径和预检时的物理目标，提交时复核写权限并拒绝链接改指。"""

    patch: PatchOperation
    source: Path
    destination: Path | None
    physical_source: Path
    physical_destination: Path | None

    @property
    def kind(self) -> str:
        """移动操作在补丁中以带目标路径的更新表示。"""
        return "move" if self.destination else self.patch.kind


def apply_patch(patch_text: str, policy: PathPolicy) -> str:
    """先推演整份补丁，开始提交后遇到失败或取消就停止，保留已完成的修改。"""
    operations = parse_patch(patch_text)
    if not operations:
        return "Success. No operations in patch."

    with write_lock():
        planned = _preflight_patch(operations, policy)
        return _commit_patch(planned, policy)


@contextmanager
def write_lock() -> Iterator[Callable[[], None]]:
    """串行执行进程内的文件修改，交给调用方在首次写盘前再检查一次取消。"""
    cancelled = get_cancel_check()

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise ToolError("文件修改已取消，未写入任何文件。")

    while not _WRITE_LOCK.acquire(timeout=_CANCEL_POLL_SECONDS):
        check_cancelled()

    try:
        check_cancelled()
        yield check_cancelled
    finally:
        _WRITE_LOCK.release()


class _PublicationCancelledError(ToolError):
    """已开始执行当前操作，取消后调用方需核对目标文件。"""


class _PublicationError(ToolError):
    """发布 I/O 错误只回显目标路径，并保留结果复核。"""


def _check_publication(operation: str) -> None:
    cancelled = get_cancel_check()
    if cancelled and cancelled():
        raise _PublicationCancelledError(f"{operation} aborted")


def atomic_write_text(target: Path, content: str, *, mode: int | None = None, cancellable: bool = True) -> None:
    """在同一文件系统的私有目录暂存文本，再原子替换并保留权限位。"""
    data = content.encode("utf-8")
    staging: Path | None = None
    temporary: Path | None = None

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing = ensure_regular_file(target, str(target), operation="write")
            if mode is None:
                mode = existing.st_mode

        candidate = target.parent / f".{target.name}.{os.getpid()}.{uuid4()}.tmpdir"
        candidate.mkdir(mode=0o700)
        staging = candidate
        if os.name != "nt":
            staging.chmod(0o700)
        staged_file = staging / f"{target.name}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(staged_file, flags, 0o600)
        temporary = staged_file
        _write_staged_content(fd, temporary, data, mode=mode)
        if cancellable:
            _check_publication("write")
        os.replace(str(temporary), target)
    except BaseException as exc:
        reason = file_error("write", target, exc) if isinstance(exc, OSError) else str(exc)
        if staging is not None:
            _discard_staging(staging, temporary, reason)
        if isinstance(exc, OSError):
            raise _PublicationError(reason) from exc
        raise
    else:
        try:
            staging.rmdir()
        except OSError:
            logger.warning("文件已写入，暂存目录清理失败")


def _write_staged_content(fd: int, temporary: Path, data: bytes, *, mode: int | None) -> None:
    """在写入期间限制临时文件的权限，刷盘后恢复原文件的权限位。"""
    with os.fdopen(fd, "wb") as stream:
        if os.name != "nt":
            os.fchmod(stream.fileno(), 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if mode is not None and os.name != "nt":
        temporary.chmod(mode & 0o777)


def _discard_staging(staging: Path, temporary: Path | None, reason: str) -> None:
    """目录权限中途被收回时，同时报告写入和清理失败。"""
    try:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        staging.rmdir()
    except OSError as exc:
        cleanup = "permission denied" if isinstance(exc, PermissionError) else exc.strerror or str(exc)
        raise _PublicationError(f"write failed ({reason}) and temp cleanup failed ({cleanup})") from exc


def check_text_sample(data: bytes | bytearray, display_path: str) -> None:
    """读取时只采样文件头部，完整修改前再检查余下文本。"""
    if data.find(b"\x00", 0, 8192) != -1:
        raise ToolError(f'cannot read "{display_path}": binary file')


def check_read_cancelled(operation: str) -> None:
    """在同步读取的检查点响应取消。"""
    cancelled = get_cancel_check()
    if cancelled and cancelled():
        raise ToolError(f"{operation} aborted")


def file_error(operation: str, path: str | Path, error: OSError) -> str:
    """使用稳定文案报告权限拒绝和读取期间的路径变化。"""
    if isinstance(error, IsADirectoryError):
        reason = "not a regular file"
    elif operation in {"read", "edit"} and isinstance(error, (FileNotFoundError, NotADirectoryError)):
        reason = "not found"
    elif isinstance(error, PermissionError):
        reason = "permission denied"
        if os.name == "nt":
            try:
                if Path(path).is_dir():
                    reason = "not a regular file"
            except OSError:
                # 无法复核路径状态时保留原始权限诊断。
                pass
    else:
        reason = error.strerror or str(error)
    return f'cannot {operation} "{path}": {reason}'


def read_for_update(target: Path, *, preflight: bool = False) -> str:
    """预检先做普通读取，再拒绝采样范围外的 NUL。实际编辑对整份文件检查。"""
    operation = "read" if preflight else "edit"
    ensure_regular_file(target, str(target), operation=operation)
    check_read_cancelled(operation)
    try:
        data = bytearray()
        with target.open("rb") as stream:
            while chunk := stream.read(_MUTATION_READ_CHUNK_BYTES):
                check_read_cancelled(operation)
                data.extend(chunk)
            check_read_cancelled(operation)
        if preflight:
            check_text_sample(data, str(target))
        elif b"\x00" in data:
            raise ToolError(f'cannot edit "{target}": binary file')
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ToolError(f'cannot {operation} "{target}": invalid UTF-8 text') from exc
    except OSError as exc:
        raise ToolError(file_error(operation, target, exc)) from exc

    if preflight and "\x00" in text:
        raise ToolError(f'cannot patch "{target}": binary file')
    return text


def restore_newlines(text: str, original: str) -> str:
    """原文前 4096 个 UTF-16 码元中 CRLF 占多数时按 CRLF 写回。"""
    sample = original[:4096].encode("utf-16-le")[:8192].decode("utf-16-le", errors="ignore")
    if sample.count("\r\n") * 2 > sample.count("\n"):
        return text.replace("\r\n", "\n").replace("\n", "\r\n")
    return text


def _identity_line(text: str) -> str:
    """保持原行文本不变（一级精确匹配归一化器）。"""
    return text


def _normalize_punctuation(value: str) -> str:
    """归一化常见 Unicode 破折号、引号与空白字符以支持补丁末级容错定位。"""
    text: str = value.strip(PATCH_WHITESPACE)
    text = _DASH_PATTERN.sub("-", text)
    text = _SINGLE_QUOTE_PATTERN.sub("'", text)
    text = _DOUBLE_QUOTE_PATTERN.sub('"', text)
    return _SPACE_PATTERN.sub(" ", text)


# 补丁片段定位的 4 级逐层放宽归一化策略：精确匹配 -> 去尾空白 -> 去首尾空白 -> Unicode 标点与空白归一化
_LINE_NORMALIZERS: Final[tuple[Callable[[str], str], ...]] = (
    _identity_line,
    lambda line: line.rstrip(PATCH_WHITESPACE),
    lambda line: line.strip(PATCH_WHITESPACE),
    _normalize_punctuation,
)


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

    # 标记 End of File 时仅锚定文件末尾对应位置，否则从 start 向后顺序扫描
    last: int = len(lines) - len(pattern)
    first: int = last if eof else start

    # 按由严到松 4 级归一化顺序依次尝试，优先返回最精确匹配
    for normalize in _LINE_NORMALIZERS:
        expected: list[str] = [normalize(item) for item in pattern]
        for idx in range(first, last + 1):
            if all(
                normalize(lines[idx + off]) == expected[off]
                for off in range(len(expected))
            ):
                return idx
    return None


def _mismatch(hunk: PatchHunk, stage: str, first: str, *, preview: bool) -> ToolError:
    message = f"hunk at patch line {hunk.line_number} ({stage}) does not match"
    if preview:
        excerpt = first[:80] + ("…" if len(first) > 80 else "")
        message += f" — {excerpt}"
    return ToolError(message)


def _locate_hunk(
    original: list[str], hunk: PatchHunk, start: int, *, preview: bool,
) -> tuple[int, int, list[str]]:
    """定位替换区间。未命中时允许省去模式末尾的一个空行。"""
    pattern, replacement = hunk.old_lines, hunk.new_lines
    found = _seek_sequence(original, pattern, start, hunk.is_end_of_file)
    if found is None and pattern[-1] == "":
        pattern = pattern[:-1]
        if replacement and replacement[-1] == "":
            replacement = replacement[:-1]
        found = _seek_sequence(original, pattern, start, hunk.is_end_of_file)
    if found is None:
        raise _mismatch(hunk, "oldLines", hunk.old_lines[0], preview=preview)
    return found, len(pattern), replacement


def apply_hunks(before: str, hunks: list[PatchHunk], *, preview: bool = True) -> str:
    """按 LF 划分原文，逆序替换已定位的补丁块，预检时附上失败模式的首行。"""
    lines = before.split("\n")
    if lines[-1] == "":
        lines.pop()

    replacements: list[tuple[int, int, list[str]]] = []
    cursor = 0
    for hunk in hunks:
        if hunk.context is not None:
            anchor = _seek_sequence(lines, [hunk.context], cursor, False)
            if anchor is None:
                raise _mismatch(hunk, "context", hunk.context, preview=preview)
            cursor = anchor + 1

        if not hunk.old_lines:
            # 纯新增块只用锚点校验位置，不消耗原文，追加时复用最后的空行。
            end = len(lines) - 1 if lines and lines[-1] == "" else len(lines)
            replacements.append((end, 0, hunk.new_lines))
            continue

        found, count, replacement = _locate_hunk(lines, hunk, cursor, preview=preview)
        replacements.append((found, count, replacement))
        cursor = found + count

    # EOF 块可以回到游标之前。稳定排序使同一位置的插入仍保持补丁顺序。
    replacements.sort(key=lambda item: item[0])
    for start, length, new_lines in reversed(replacements):
        lines[start:start + length] = new_lines
    if lines and lines[-1]:
        lines.append("")
    return "\n".join(lines)


def _patched_text(item: _Operation, text: str, *, preflight: bool) -> str:
    try:
        return apply_hunks(text.replace("\r\n", "\n"), item.patch.hunks, preview=preflight)
    except ToolError as exc:
        raise ToolError(f'cannot patch "{item.source}": {exc}') from exc


def _check_target(target: Path, states: dict[Path, str | None], *, source: bool, verb: str) -> None:
    """已推演过的路径以最新状态为准，首次访问只检查文件类型。"""
    if target in states:
        exists = states[target] is not None
    else:
        try:
            info = target.stat()
        except (FileNotFoundError, NotADirectoryError):
            exists = False
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ToolError(f'cannot modify "{target}": not a regular file')
            exists = True
    if source and not exists:
        raise ToolError(f'cannot {verb} "{target}": not found')


def _planned_target(target: Path, states: dict[Path, str | None]) -> Path:
    """预检时若悬空链接的目标已由前一步创建，后续操作共享该目标的内容。"""
    if target not in states and target.is_symlink():
        pointed = target.resolve()
        if states.get(pointed) is not None:
            return pointed
    return target


def _preflight_destination(move_to: str | None, policy: PathPolicy) -> tuple[Path | None, Path | None]:
    """分别保留移动目标的显示路径和预检时的物理路径。"""
    if not move_to:
        return None, None
    try:
        path = policy.file_path(move_to)
        return path, policy.resolve_file(path, "read")
    except (OSError, ToolError) as exc:
        reason = exc.reason if isinstance(exc, PathAccessError) else str(exc)
        if reason.startswith("cannot resolve "):
            raise
        raise ToolError(f'cannot resolve move destination "{move_to}": {reason}') from exc


def _check_targets(item: _Operation) -> None:
    """禁止移动到同一物理目标，也不允许通过末级链接删除或移走文件。"""
    if item.physical_destination == item.physical_source:
        raise ToolError(f'cannot move "{item.source}" to itself')
    if item.kind in ("delete", "move") and item.source.is_symlink():
        raise ToolError(
            f'cannot {item.kind} "{item.source}": path is a symbolic link — operate on its target path instead'
        )


def _simulate(item: _Operation, states: dict[Path, str | None]) -> None:
    """只在整项检查通过后推进状态，None 表示文件已被删除或移走。"""
    source, destination = item.physical_source, item.physical_destination
    verb = "edit" if item.kind == "update" else item.kind
    _check_target(source, states, source=item.kind != "add", verb=verb)
    if item.kind == "add":
        states[source] = item.patch.content
    elif item.kind == "delete":
        states[source] = None
    else:
        if destination:
            _check_target(destination, states, source=False, verb="write")
        text = states.get(source)
        if text is None:
            text = read_for_update(source, preflight=True)
        updated = _patched_text(item, text, preflight=True)
        states[destination or source] = updated
        if destination:
            states[source] = None


def _failure(index: int, item: _Operation, reason: str, *, show_destination: bool = False) -> str:
    move = f" -> {item.destination}" if show_destination and item.destination else ""
    return f"- operation {index} ({item.kind} {item.source}{move}, patch line {item.patch.line_number}): {reason}"


def _rejection(errors: list[str]) -> ToolError:
    return ToolError(f"Patch rejected before any change ({len(errors)} problems):\n" + "\n".join(errors))


def _preflight_patch(operations: list[PatchOperation], policy: PathPolicy) -> list[_Operation]:
    """按补丁顺序汇总所有可定位的问题。写权限由实际提交时的路径策略复核。"""
    planned: list[_Operation] = []
    states: dict[Path, str | None] = {}
    errors: list[str] = []
    for index, patch in enumerate(operations, 1):
        # 解析失败时保留补丁里的源路径，只有解析成功才改用工作区路径。
        source_display: str | Path = patch.path
        try:
            source_path = policy.file_path(patch.path)
            source = policy.resolve_file(source_path, "read")
            source_display = source_path
            destination_path, destination = _preflight_destination(patch.move_to, policy)
            item = _Operation(
                patch, source_path, destination_path, _planned_target(source, states),
                _planned_target(destination, states) if destination else None,
            )
            _check_targets(item)
            _simulate(item, states)
        except (OSError, ToolError) as exc:
            kind = "move" if patch.move_to else patch.kind
            reason = exc.reason if isinstance(exc, PathAccessError) else str(exc)
            errors.append(f"- operation {index} ({kind} {source_display}, patch line {patch.line_number}): {reason}")
        else:
            planned.append(item)

    if errors:
        raise _rejection(errors)
    return planned


def _identity(path: Path) -> tuple[int, ...] | None:
    """比较一次写盘前后的文件身份与元数据，不依赖会话读取历史。"""
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _outcome_unknown(error: Exception, before: dict[Path, tuple[int, ...] | None]) -> bool:
    """暂存期间取消时结果未知，其他 I/O 错误检查操作是否已落盘。"""
    if isinstance(error, _PublicationCancelledError):
        return True
    if not isinstance(error, (OSError, _PublicationError)):
        return False
    try:
        return any(_identity(path) != state for path, state in before.items())
    except OSError:
        return True


def _remove_source(source: Path, display: Path) -> None:
    """删除和移动共用源文件诊断，保留 I/O 失败后的落盘复核。"""
    try:
        source.unlink()
    except OSError as exc:
        reason = sanitize_diagnostic(exc.strerror or str(exc))
        raise OSError(f'cannot delete "{display}": {reason}') from exc


def _publish(item: _Operation, source: Path, destination: Path | None) -> None:
    """提交时重新加载源文件，在定位补丁块与发布之间检查外部改写。"""
    if item.kind == "add":
        atomic_write_text(source, item.patch.content)
        return
    if item.kind == "delete":
        _check_publication("delete")
        _remove_source(source, item.source)
        return

    identity = _identity(source)
    original = read_for_update(source)
    updated = restore_newlines(_patched_text(item, original, preflight=False), original)
    if _identity(source) != identity:
        verb = "move" if destination else "patch"
        raise ToolError(f'cannot {verb} "{item.source}": file changed since it was read — re-read the file, then retry')
    if destination:
        # 开始移动后，取消不应把写入目标与移除源文件拆开。
        mode = source.stat().st_mode
        _check_publication("move")
        atomic_write_text(destination, updated, mode=mode, cancellable=False)
    else:
        atomic_write_text(source, updated)


def _completed_lines(items: list[_Operation]) -> list[str]:
    return [
        f"{marker} {item.destination or item.source}"
        for kind, marker in (("add", "A"), ("update", "M"), ("delete", "D"))
        for item in items if item.patch.kind == kind
    ]


def _stopped(
    items: list[_Operation], completed: int, failure: str = "", *, unknown: bool = False, partial_move: bool = False,
) -> str:
    """提交已产生效果或结果不确定时，列出已完成、失败和未执行的操作。"""
    lines = [f"Patch stopped after {completed} of {len(items)} operations."]
    if completed:
        lines.extend(["Completed:", *_completed_lines(items[:completed])])
    if failure:
        item = items[completed]
        if not completed and not unknown and not partial_move:
            raise _rejection([_failure(1, item, failure)])
        lines.append("Outcome unknown:" if unknown else "Failed:")
        if unknown:
            failure += " — re-read the affected files before retrying"
        lines.append(_failure(completed + 1, item, failure, show_destination=True))
        if partial_move:
            lines.append(f"  destination {item.destination} was written; source {item.source} remains")
        completed += 1

    if completed < len(items):
        lines.append("Not executed:")
        for index, item in enumerate(items[completed:], completed + 1):
            lines.append(f"- operation {index} ({item.kind} {item.source})")
    return "\n".join(lines)


def _check_commit_target(policy: PathPolicy, display: Path, planned: Path) -> None:
    """复核写权限，避免提交时跟随已改指的链接。"""
    if policy.resolve_file(display, "write") == planned:
        return

    # 前一步移走目标后，策略只校验了悬空链接，重建前还要检查实际落盘路径。
    if display.is_symlink() and display.resolve() == planned and policy.resolve_file(planned, "write") == planned:
        return

    raise ToolError(
        f'cannot write "{display}": path target changed since it was resolved — re-read the file, then retry'
    )


def _check_commit_paths(item: _Operation, policy: PathPolicy) -> None:
    """移动的两端都通过授权和路径检查后才能发布。"""
    _check_commit_target(policy, item.source, item.physical_source)
    if item.destination is not None and item.physical_destination is not None:
        _check_commit_target(policy, item.destination, item.physical_destination)
    _check_targets(item)


def _commit_patch(items: list[_Operation], policy: PathPolicy) -> str:
    """逐项复核写权限，首次失败或取消后不再开始下一项。"""
    cancelled = get_cancel_check()
    for index, item in enumerate(items):
        if cancelled and cancelled():
            return _stopped(items, index)

        before: dict[Path, tuple[int, ...] | None] = {}
        try:
            _check_commit_paths(item, policy)
            source, destination = item.physical_source, item.physical_destination
            before = {path: _identity(path) for path in (source, destination) if path is not None}
            _publish(item, source, destination)
        except (ToolError, OSError, UnicodeEncodeError) as exc:
            reason = exc.reason if isinstance(exc, PathAccessError) else str(exc)
            return _stopped(items, index, reason, unknown=_outcome_unknown(exc, before))

        if destination is None:
            continue

        # 移动目标已经发布，此时删除失败需单独报告两端状态。
        try:
            _remove_source(source, item.source)
        except OSError as exc:
            return _stopped(items, index, str(exc), partial_move=True)

    return "\n".join(["Success. Updated the following files:", *_completed_lines(items)])
