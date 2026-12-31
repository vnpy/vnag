"""定位补丁块，按顺序预检并提交文件修改。"""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import stat
import tempfile
from threading import Lock
from typing import Final

from ...interaction import get_cancel_check
from ...object import ToolError
from ...patch import PATCH_WHITESPACE, PatchHunk, PatchOperation, parse_patch
from ...policy import PathAccessError, PathMode, PathPolicy, ensure_regular_file

# 三个文件修改工具共用一把锁，避免另一会话在预检和提交之间插入写入。
_WRITE_LOCK: Final[Lock] = Lock()
_CANCEL_POLL_SECONDS: Final[float] = 0.05  # 等待写锁时检查取消的间隔

# 末级容错匹配用：常见 Unicode 破折号、弯引号与特殊空白归一化正则
_DASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2010-\u2015\u2212]")
_SINGLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2018-\u201B]")
_DOUBLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u201C-\u201F]")
_SPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u00A0\u2002-\u200A\u202F\u205F\u3000]")


@dataclass(frozen=True, slots=True)
class _Operation:
    """保留调用方的路径拼写，执行时重新解析实际写入目标。"""

    patch: PatchOperation
    source: Path
    destination: Path | None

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


class _PublicationDeniedError(ToolError):
    """发布的系统权限错误只回显目标路径，并保留结果复核。"""


def _check_publication(operation: str) -> None:
    cancelled = get_cancel_check()
    if cancelled and cancelled():
        raise _PublicationCancelledError(f"{operation} aborted")


def atomic_write_text(target: Path, content: str, *, mode: int | None = None, cancellable: bool = True) -> None:
    """在同目录写临时文件后原子替换，保留已有普通文件的权限位。"""
    data = content.encode("utf-8")
    name: str | None = None

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing = ensure_regular_file(target, str(target), operation="write")
            if mode is None:
                mode = existing.st_mode

        fd, name = tempfile.mkstemp(dir=target.parent, prefix=".vnag-", suffix=".tmp")
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None and os.name != "nt":
            os.chmod(name, mode & 0o777)
        if cancellable:
            _check_publication("write")
        os.replace(name, target)
    except BaseException as exc:
        denied = isinstance(exc, PermissionError) and exc.errno in (errno.EACCES, errno.EPERM)
        reason = f'cannot write "{target}": permission denied' if denied else str(exc)
        if name is not None:
            _discard_staged_file(name, reason)
        if denied:
            raise _PublicationDeniedError(reason) from exc
        raise


def _discard_staged_file(name: str, reason: str) -> None:
    """目录权限中途被收回时，同时报告写入和清理失败。"""
    try:
        Path(name).unlink(missing_ok=True)
    except PermissionError as exc:
        raise _PublicationDeniedError(f"write failed ({reason}) and temp cleanup failed (permission denied)") from exc


def check_text_sample(data: bytes, display_path: str) -> None:
    """读取时只采样文件头部，完整修改前再检查余下文本。"""
    if data.find(b"\x00", 0, 8192) != -1:
        raise ToolError(f'cannot read "{display_path}": binary file')


def read_for_update(target: Path, *, preflight: bool = False) -> str:
    """预检先做普通读取，再拒绝采样范围外的 NUL。实际编辑对整份文件检查。"""
    operation = "read" if preflight else "edit"
    ensure_regular_file(target, str(target), operation=operation)
    try:
        data = target.read_bytes()
        if preflight:
            check_text_sample(data, str(target))
        elif b"\x00" in data:
            raise ToolError(f'cannot edit "{target}": binary file')
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ToolError(f'cannot {operation} "{target}": invalid UTF-8 text') from exc
    except OSError as exc:
        raise ToolError(f'cannot {operation} "{target}": {exc}') from exc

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


def _mismatch(hunk: PatchHunk, stage: str, first: str) -> ToolError:
    preview = first[:80] + ("…" if len(first) > 80 else "")
    return ToolError(f"hunk at patch line {hunk.line_number} ({stage}) does not match — {preview}")


def _locate_hunk(original: list[str], hunk: PatchHunk, start: int) -> tuple[int, int, list[str]]:
    """定位替换区间。未命中时允许省去模式末尾的一个空行。"""
    pattern, replacement = hunk.old_lines, hunk.new_lines
    found = _seek_sequence(original, pattern, start, hunk.is_end_of_file)
    if found is None and pattern[-1] == "":
        pattern = pattern[:-1]
        if replacement and replacement[-1] == "":
            replacement = replacement[:-1]
        found = _seek_sequence(original, pattern, start, hunk.is_end_of_file)
    if found is None:
        raise _mismatch(hunk, "oldLines", hunk.old_lines[0])
    return found, len(pattern), replacement


def apply_hunks(before: str, hunks: list[PatchHunk]) -> str:
    """按 LF 划分原文，按补丁顺序定位后逆序替换，保留补丁给出的上下文文本。"""
    lines = before.split("\n")
    if lines[-1] == "":
        lines.pop()

    replacements: list[tuple[int, int, list[str]]] = []
    cursor = 0
    for hunk in hunks:
        if hunk.context is not None:
            anchor = _seek_sequence(lines, [hunk.context], cursor, False)
            if anchor is None:
                raise _mismatch(hunk, "context", hunk.context)
            cursor = anchor + 1

        if not hunk.old_lines:
            # 纯新增块只用锚点校验位置，不消耗原文，追加时复用最后的空行。
            end = len(lines) - 1 if lines and lines[-1] == "" else len(lines)
            replacements.append((end, 0, hunk.new_lines))
            continue

        found, count, replacement = _locate_hunk(lines, hunk, cursor)
        replacements.append((found, count, replacement))
        cursor = found + count

    # EOF 块可以回到游标之前。稳定排序使同一位置的插入仍保持补丁顺序。
    replacements.sort(key=lambda item: item[0])
    for start, length, new_lines in reversed(replacements):
        lines[start:start + length] = new_lines
    if lines and lines[-1]:
        lines.append("")
    return "\n".join(lines)


def _patched_text(item: _Operation, text: str) -> str:
    try:
        return apply_hunks(text.replace("\r\n", "\n"), item.patch.hunks)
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


def _resolve_operation(item: _Operation, policy: PathPolicy, mode: PathMode) -> tuple[Path, Path | None]:
    """预检与提交都按当时的链接目标判断，避免移动后误删同一文件。"""
    source = policy.resolve_file(item.source, mode)
    destination = policy.resolve_file(item.destination, mode) if item.destination else None
    if destination == source:
        raise ToolError(f'cannot move "{item.source}" to itself')
    if item.kind in ("delete", "move") and item.source.is_symlink():
        raise ToolError(
            f'cannot {item.kind} "{item.source}": path is a symbolic link — operate on its target path instead'
        )

    return source, destination


def _simulate(item: _Operation, states: dict[Path, str | None], policy: PathPolicy) -> None:
    """只在整项检查通过后推进状态，None 表示文件已被删除或移走。"""
    source, destination = _resolve_operation(item, policy, "read")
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
        updated = _patched_text(item, text)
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
        try:
            item = _Operation(
                patch, policy.file_path(patch.path), policy.file_path(patch.move_to) if patch.move_to else None,
            )
        except OSError as exc:
            kind = "move" if patch.move_to else patch.kind
            errors.append(f"- operation {index} ({kind} {patch.path}, patch line {patch.line_number}): {exc}")
            continue
        try:
            _simulate(item, states, policy)
        except (OSError, ToolError) as exc:
            errors.append(_failure(index, item, str(exc)))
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
    if not isinstance(error, (OSError, _PublicationDeniedError)):
        return False
    try:
        return any(_identity(path) != state for path, state in before.items())
    except OSError:
        return True


def _publish(item: _Operation, source: Path, destination: Path | None) -> None:
    """提交时重新加载源文件，在定位补丁块与发布之间检查外部改写。"""
    if item.kind == "add":
        atomic_write_text(source, item.patch.content)
        return
    if item.kind == "delete":
        _check_publication("delete")
        source.unlink()
        return

    identity = _identity(source)
    original = read_for_update(source)
    updated = restore_newlines(_patched_text(item, original), original)
    if _identity(source) != identity:
        raise ToolError(f'cannot {item.kind} "{item.source}": file changed since it was read')
    if destination:
        # 开始移动后，取消不应把写入目标与移除源文件拆开。
        _check_publication("move")
        atomic_write_text(destination, updated, mode=source.stat().st_mode, cancellable=False)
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


def _commit_patch(items: list[_Operation], policy: PathPolicy) -> str:
    """逐项复核写权限，首次失败或取消后不再开始下一项。"""
    cancelled = get_cancel_check()
    for index, item in enumerate(items):
        if cancelled and cancelled():
            return _stopped(items, index)

        before: dict[Path, tuple[int, ...] | None] = {}
        try:
            source, destination = _resolve_operation(item, policy, "write")
            before = {path: _identity(path) for path in (source, destination) if path is not None}
            _publish(item, source, destination)
        except (ToolError, OSError, UnicodeEncodeError) as exc:
            reason = exc.reason if isinstance(exc, PathAccessError) else str(exc)
            return _stopped(items, index, reason, unknown=_outcome_unknown(exc, before))

        if destination:
            try:
                source.unlink()
            except OSError as exc:
                return _stopped(items, index, f'cannot delete "{item.source}": {exc}', partial_move=True)

    return "\n".join(["Success. Updated the following files:", *_completed_lines(items)])
