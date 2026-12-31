"""
文件版本校验、单文件发布与多文件补丁。

从 apply_patch 读起。解析只处理文本，预检、提交及必要的回滚共用一次 write_lock。
"""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
from threading import Lock
from typing import Final, Literal

from ...interaction import get_cancel_check
from ...object import ToolError
from ...observation import observed_version, record_file_versions
from ...policy import PathAccessError, PathPolicy, ensure_regular_file

# 三个文件修改工具共用一把锁，避免另一会话在预检和回滚之间插入写入。
_WRITE_LOCK: Final[Lock] = Lock()
_CANCEL_POLL_SECONDS: Final[float] = 0.05  # 等待写锁时检查取消的间隔

# 补丁协议块起止与文件操作头标记
_PATCH_BEGIN: Final[str] = "*** Begin Patch"
_PATCH_END: Final[str] = "*** End Patch"
_PATCH_EOF: Final[str] = "*** End of File"
_PATCH_VERSION: Final[str] = "*** Expected Version: "
_PATCH_MOVE: Final[str] = "*** Move to: "
_PATCH_HEADERS: Final[dict[str, Literal["add", "delete", "update"]]] = {
    "*** Add File": "add",
    "*** Delete File": "delete",
    "*** Update File": "update",
}

# 末级容错匹配用：常见 Unicode 破折号、弯引号与特殊空白归一化正则
_DASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2010-\u2015\u2212]")
_SINGLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u2018-\u201B]")
_DOUBLE_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u201C-\u201F]")
_SPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\u00A0\u2002-\u200A\u202F\u205F\u3000]")


@dataclass
class PatchHunk:
    """单个更新补丁块（hunk）的上下文锚点、旧行、新行与逐行操作记录。"""

    line_number: int
    context: str | None = None
    old_lines: list[str] = field(default_factory=list)  # 期望匹配的原文件行（含上下文与删除行）
    new_lines: list[str] = field(default_factory=list)  # 替换后的新文件行（含上下文与新增行）
    changes: list[tuple[Literal[" ", "-", "+"], str]] = field(default_factory=list)  # 逐行变更序列，供重建时保留上下文原行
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
    expected_version: str | None = None


@dataclass(slots=True)
class _PatchFile:
    """补丁按路径保存的原始快照与当前推演文本。新路径没有原始版本。"""

    text: str | None
    original: bytes | None = None
    version: str | None = None
    mode: int | None = None


@dataclass(frozen=True, slots=True)
class _PlannedPatchOperation:
    """一条预检通过的修改。移动操作先创建目标，再删除源文件。"""

    kind: Literal["add", "update", "delete"]
    source: Path
    destination: Path | None = None  # 只有显式 Move 才设置目标路径
    after: str = ""


def apply_patch(patch_text: str, policy: PathPolicy) -> str:
    """解析补丁，在同一把写锁内完成预检、快照、提交及失败回滚。"""
    operations = parse_patch(patch_text)
    if not operations:
        return "补丁未包含任何文件操作。"

    with write_lock() as check_cancelled:
        planned, files = _preflight_patch(operations, policy)
        check_cancelled()
        versions = _commit_patch(planned, files)

    # 只登记整批提交后的最终状态。删除和移动留下的源路径没有版本。
    record_file_versions({path: versions.get(path) for path in files})
    summary = ["补丁应用成功，已更新以下文件:"]
    for kind, prefix in (("add", "A"), ("update", "M"), ("delete", "D")):
        summary.extend(
            f"{prefix} {_format_relative_display(item.destination or item.source, policy.cwd)}"
            for item in planned if item.kind == kind
        )

    if versions:
        summary.append("本次写入的文件版本:")
        summary.extend(
            f"version: {version}  {_format_relative_display(path, policy.cwd)}"
            for path, version in versions.items()
        )

    return "\n".join(summary)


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


def _get_posix_mode(target: Path) -> int | None:
    """在 POSIX 平台上获取已有文件的权限位，用于原子替换时保留可执行位。"""
    if os.name == "nt" or not target.exists():
        return None

    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return None


class _PublishedFileError(OSError):
    """文件已创建，但未能清除同目录的临时链接。"""

    def __init__(self, target: Path, error: OSError) -> None:
        """记录已发布的目标，让补丁回滚覆盖这次创建。"""
        self.target: Path = target
        super().__init__(f"已创建 '{target}'，但清理临时文件失败: {error}")


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int | None = None,
    create_only: bool = False,
) -> None:
    """先同步同目录临时文件，再用硬链接创建或原子替换。POSIX 下尽量保留权限位。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode is None and not create_only:
        mode = _get_posix_mode(target)

    # 临时文件和目标必须位于同一文件系统，才能直接链接或替换。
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

        if mode is not None and os.name != "nt":
            os.chmod(tmp_path, mode)

        if not create_only:
            os.replace(tmp_path, target)
            return

        # 存在性检查后仍可能有外部写入者抢先创建，不允许退回覆盖。
        os.link(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    # 硬链接已发布。此时清理失败，回滚清单仍须包含目标。
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError as exc:
        raise _PublishedFileError(target, exc) from exc


def atomic_write_text(
    target: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    mode: int | None = None,
    create_only: bool = False,
) -> bytes:
    """按创建或替换语义发布文本，返回本次写出的原始字节。"""
    data = content.encode(encoding)
    atomic_write_bytes(target, data, mode=mode, create_only=create_only)
    return data


def is_terminal_symlink(path: str, cwd: Path) -> bool:
    """判断路径末级条目本身是否为符号链接（解析父目录但不解引用末级名称）。"""
    raw_path: Path = Path(path).expanduser()
    candidate: Path = raw_path if raw_path.is_absolute() else cwd / raw_path
    if candidate.name in ("", ".", ".."):
        return False

    parent_real: Path = Path(os.path.realpath(candidate.parent))
    return (parent_real / candidate.name).is_symlink()


def check_not_binary(target: Path, display_path: str) -> None:
    """抽样检查文件头部 8 KiB 是否包含 NUL 字节，拒绝将明显二进制文件当作文本处理。"""
    try:
        with target.open("rb") as f:
            sample: bytes = f.read(8192)
    except OSError as exc:
        raise ToolError(f'打开文件失败 "{display_path}": {exc}') from exc

    if b"\x00" in sample:
        raise ToolError(f'二进制文件不可作为文本处理（包含 NUL 字节）: "{display_path}"')


def check_version(target: Path, expected: str | None, actual: str | None) -> None:
    """比较本次修改所依据的版本，不向过期请求直接提供可重试的新版本。"""
    if expected != actual:
        raise ToolError(f'文件 "{target}" 版本缺失或冲突，请重新读取并根据原文重新生成修改。')


def read_for_update(target: Path, expected_version: str) -> tuple[bytes, str]:
    """从同一份字节核对版本、解码原文并为补丁保留回滚快照。"""
    ensure_regular_file(target, str(target), missing_hint="，请重新读取并核对路径。")
    check_not_binary(target, str(target))
    try:
        data = target.read_bytes()
        check_version(target, expected_version, hashlib.sha256(data).hexdigest())
        return data, data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f'无法编辑 "{target}": 文件不是有效的 UTF-8 文本。') from exc
    except OSError as exc:
        raise ToolError(f'读取文件失败 "{target}": {exc}') from exc


def _identity_line(text: str) -> str:
    """保持原行文本不变（一级精确匹配归一化器）。"""
    return text


def _normalize_punctuation(value: str) -> str:
    """归一化常见 Unicode 破折号、引号与空白字符以支持补丁末级容错定位。"""
    text: str = value.strip()
    text = _DASH_PATTERN.sub("-", text)
    text = _SINGLE_QUOTE_PATTERN.sub("'", text)
    text = _DOUBLE_QUOTE_PATTERN.sub('"', text)
    return _SPACE_PATTERN.sub(" ", text)


# 补丁片段定位的 4 级逐层放宽归一化策略：精确匹配 -> 去尾空白 -> 去首尾空白 -> Unicode 标点与空白归一化
_LINE_NORMALIZERS: Final[tuple[Callable[[str], str], ...]] = (
    _identity_line,
    str.rstrip,
    str.strip,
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
    if eof and last < start:
        return None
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


def parse_patch(patch_text: str) -> list[PatchOperation]:
    """按文件头划分补丁操作，保留原始行号供语法和预检错误定位。"""
    first_line, lines = _patch_body(patch_text)
    operations: list[PatchOperation] = []
    current: PatchOperation | None = None
    additions: list[str] = []

    body = enumerate(lines, first_line)
    for line_no, text in body:
        # 更新块中的前导空格标记上下文，不能当作文件头的一部分去掉。
        header = text.rstrip() if current and current.kind == "update" else text.strip()
        if header == _PATCH_END:
            _finish_operation(current, line_no, additions)
            for extra_no, extra in body:
                if extra.strip():
                    raise ToolError(f"补丁语法错误（第 {extra_no} 行）: '{_PATCH_END}' 后出现多余内容")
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
        raise ToolError(f"补丁语法错误（第 {line_no} 行）: 更新 hunk 不能为空")


def _parse_file_header(header: str, line_no: int) -> PatchOperation | None:
    """解析 Add / Delete / Update 文件操作头，非头行返回 None。"""
    if not header.startswith("*** "):
        return None

    label, separator, path = header.partition(": ")
    kind = _PATCH_HEADERS.get(label)
    if not separator or kind is None:
        return None

    path = path.strip()
    if not path:
        raise ToolError(f"补丁语法错误（第 {line_no} 行）: {label.removeprefix('*** ')} 路径不能为空")

    return PatchOperation(kind=kind, path=path, line_number=line_no)


def _read_update_line(operation: PatchOperation, line_no: int, line_text: str) -> None:
    """解析移动指令、更新块边界或块内的单行变化。"""
    trimmed: str = line_text.rstrip()
    previous: PatchHunk | None = operation.hunks[-1] if operation.hunks else None
    is_marker: bool = trimmed == "@@" or trimmed.startswith("@@ ")

    # End of File 标记后的同一文件内仅允许忽略空行或开启新的 @@ hunk
    if previous is not None and previous.is_end_of_file:
        if trimmed == "":
            return

        if not is_marker:
            raise ToolError(
                f"补丁语法错误（第 {line_no} 行）: '{_PATCH_EOF}' 后预期为 '@@'"
            )

    # Move to 指令仅允许出现在首个 hunk 之前，且每条更新操作最多声明一次
    if previous is None and operation.move_to is None and trimmed.startswith(_PATCH_MOVE):
        dest: str = trimmed[len(_PATCH_MOVE) :].strip()
        if not dest:
            raise ToolError(
                f"补丁语法错误（第 {line_no} 行）: Move 目标路径不能为空"
            )
        operation.move_to = dest
        return

    if is_marker:
        if previous is not None:
            _require_hunk_lines(previous, line_no)

        operation.hunks.append(
            PatchHunk(
                line_number=line_no,
                context=trimmed[3:] if trimmed.startswith("@@ ") else None,
            )
        )
        return

    if trimmed == _PATCH_EOF:
        if previous is not None:
            _require_hunk_lines(previous, line_no)
            previous.is_end_of_file = True
        return

    # 空行按空上下文行容错处理；非空行首字符必须为 ' '、'+' 或 '-'
    prefix: str = line_text[:1]
    if line_text != "" and prefix not in (" ", "+", "-"):
        raise ToolError(
            f"补丁语法错误（第 {line_no} 行）: 预期上下文(' ')、新增('+')、删除('-')或 '@@'"
        )

    if previous is None:
        previous = PatchHunk(line_number=line_no)
        operation.hunks.append(previous)

    body: str = line_text[1:] if line_text else ""
    match prefix:
        case "+":
            previous.new_lines.append(body)
            previous.changes.append(("+", body))
        case "-":
            previous.old_lines.append(body)
            previous.changes.append(("-", body))
        case _:
            previous.old_lines.append(body)
            previous.new_lines.append(body)
            previous.changes.append((" ", body))


def _patch_body(patch_text: str) -> tuple[int, list[str]]:
    """校验补丁首尾和可选的 heredoc 外壳，返回正文起始行号及正文行。"""
    trimmed = patch_text.strip()
    if not trimmed:
        raise ToolError(f"补丁语法错误（第 1 行）: 预期 '{_PATCH_BEGIN}'")

    first_line = patch_text.count("\n", 0, len(patch_text) - len(patch_text.lstrip())) + 1
    lines = re.split(r"\r?\n", trimmed)
    if len(lines) >= 4 and lines[0] in ("<<EOF", "<<'EOF'", '<<"EOF"') and lines[-1].endswith("EOF"):
        lines = lines[1:-1]
        first_line += 1

    if lines[0].strip() != _PATCH_BEGIN:
        raise ToolError(f"补丁语法错误（第 {first_line} 行）: 预期 '{_PATCH_BEGIN}'")
    if lines[-1].strip() != _PATCH_END:
        raise ToolError(f"补丁语法错误（第 {first_line + len(lines) - 1} 行）: 预期 '{_PATCH_END}'")

    return first_line + 1, lines[1:-1]


def _read_operation_line(
    operation: PatchOperation | None, line_no: int, text: str, additions: list[str],
) -> None:
    """版本行只允许紧跟更新或删除头。新增正文逐行收集，在操作结束时一起拼接。"""
    if operation is None:
        raise ToolError(f"补丁语法错误（第 {line_no} 行）: 预期 Add/Delete/Update 文件头")

    if text.startswith(_PATCH_VERSION):
        if operation.kind == "add" or line_no != operation.line_number + 1:
            raise ToolError(f"补丁语法错误（第 {line_no} 行）: 版本必须紧跟 Update 或 Delete 文件头")
        operation.expected_version = text.removeprefix(_PATCH_VERSION).strip()
    elif operation.kind == "add" and text.startswith("+"):
        additions.append(text[1:] + "\n")
    elif operation.kind == "update":
        _read_update_line(operation, line_no, text)
    else:
        raise ToolError(f"补丁语法错误（第 {line_no} 行）: 预期文件头或以 '+' 开头的新增文件行")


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
                f"补丁语法错误（第 {operation.line_number} 行）: 更新 '{operation.path}' 至少需要一个 hunk"
            )
        _require_hunk_lines(operation.hunks[-1], line_no)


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
                # 上下文行优先回填源文件真实原行，避免宽松归一化匹配意外改写未变更行的缩进或标点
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
    # 拆行前记录原始换行风格和尾换行。
    line_ending: str = "\r\n" if "\r\n" in before else "\n"
    normalized: str = before.replace("\r\n", "\n")
    has_trailing_nl: bool = normalized.endswith("\n")
    body_text: str = normalized[:-1] if has_trailing_nl else normalized
    original: list[str] = body_text.split("\n") if body_text else []

    replacements: list[tuple[int, int, list[str]]] = []
    line_index: int = 0

    # 在原文中顺序定位每个 hunk，记录起始行、原长度和替换行。
    for hunk in hunks:
        if hunk.context is not None:
            found_ctx: int | None = _seek_sequence(
                original, [hunk.context], line_index, False
            )
            if found_ctx is None:
                raise ToolError(
                    f"未定位到上下文 '@@ {hunk.context}'（补丁第 {hunk.line_number} 行），请重新读取并核对锚点和块顺序。"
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
                f"补丁第 {hunk.line_number} 行 hunk 匹配失败（起始行附近: '{snippet}'），"
                "请重新读取并核对上下文、删除行和块顺序。"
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
    """将操作清单与版本行中的路径显示为单行。"""
    try:
        display = path.relative_to(cwd).as_posix()
    except ValueError:
        display = str(path)

    return display.replace("\r", r"\r").replace("\n", r"\n")


def _preflight_patch(
    operations: list[PatchOperation], policy: PathPolicy,
) -> tuple[list[_PlannedPatchOperation], dict[Path, _PatchFile]]:
    """在内存中按顺序推演文件内容，汇总各项错误后再决定是否写盘。"""
    planned: list[_PlannedPatchOperation] = []
    files: dict[Path, _PatchFile] = {}
    file_keys: set[str] = set()
    directory_keys: set[str] = set()
    errors: list[str] = []

    def resolve_target(path: str, symlink_reason: str) -> Path:
        target = policy.resolve(path, "write")
        if is_terminal_symlink(path, policy.cwd):
            raise PathAccessError(path, symlink_reason)

        # 同一补丁内，一个路径不能既作文件又作另一文件的父目录。
        key = os.path.normcase(target)
        if key in directory_keys:
            raise ToolError(f"补丁内路径 '{target}' 同时作为目录与文件，存在结构冲突")

        for parent in target.parents:
            if parent == policy.cwd.parent:
                break

            parent_key = os.path.normcase(parent)
            if parent_key in file_keys:
                raise ToolError(f"补丁内父路径 '{parent}' 同时作为文件与目录，存在结构冲突")

            directory_keys.add(parent_key)

        file_keys.add(key)
        return target

    for index, operation in enumerate(operations, 1):
        try:
            source = resolve_target(operation.path, "禁止通过 apply_patch 直接修改符号链接")
            destination = None
            if operation.move_to is not None:
                destination = resolve_target(operation.move_to, "禁止通过 apply_patch 将目标移动到符号链接")

            planned.append(_plan_operation(operation, source, destination, files))
        except Exception as exc:
            errors.append(f"- 操作 {index} ({operation.kind} {operation.path}, 补丁第 {operation.line_number} 行): {exc}")

    if errors:
        raise ToolError(f"补丁预检失败，未写入任何文件（共 {len(errors)} 处问题）:\n" + "\n".join(errors))

    return planned, files


def _plan_operation(
    operation: PatchOperation, source: Path, destination: Path | None, files: dict[Path, _PatchFile],
) -> _PlannedPatchOperation:
    """按补丁开始时的版本校验，按前序操作产生的内容匹配。"""
    # 曾经占用过的路径即使刚被删除或移走，也不能作为新增或移动目标。
    new_path = source if operation.kind == "add" else destination
    if new_path is not None and (new_path in files or new_path.exists()):
        raise ToolError(f"目标文件已存在或已在补丁中使用: '{new_path}'")

    if operation.kind == "add":
        files[source] = _PatchFile(operation.content)
        return _PlannedPatchOperation(operation.kind, source, after=operation.content)

    state = files.get(source)
    expected = operation.expected_version
    # 本批新增或移入的路径没有原始版本，不能套用会话中旧文件的版本。
    if (
        expected is None
        and operation.kind == "update"
        and destination is None
        and (state is None or state.version is not None)
    ):
        expected = observed_version(source)

    if state is not None:
        check_version(source, expected, state.version)
    elif expected is None:
        raise ToolError("缺少版本，请重新读取并在文件头后添加 *** Expected Version: <version>")
    else:
        data, text = read_for_update(source, expected)
        state = _PatchFile(text, data, expected, _get_posix_mode(source))
        files[source] = state

    if state.text is None:
        raise ToolError(f"文件已删除或移走: '{source}'")

    if operation.kind == "delete":
        state.text = None
        return _PlannedPatchOperation(operation.kind, source)

    updated = apply_hunks(state.text, operation.hunks)
    if destination is None:
        state.text = updated
    else:
        state.text = None
        files[destination] = _PatchFile(updated, mode=state.mode)
    return _PlannedPatchOperation(operation.kind, source, destination, updated)


def _commit_patch(
    planned: list[_PlannedPatchOperation], files: dict[Path, _PatchFile],
) -> dict[Path, str]:
    """提交开始后完成整批写入或回滚，成功时只返回最终存留路径的版本。"""
    modified: dict[Path, _PatchFile] = {}
    versions: dict[Path, str] = {}
    try:
        for item in planned:
            target = item.destination or item.source
            if item.kind != "delete":
                # 移动目标一律按新文件创建，不能按路径相等性推断是否允许覆盖。
                create_only = item.kind == "add" or item.destination is not None
                data = atomic_write_text(target, item.after, mode=files[item.source].mode, create_only=create_only)
                modified[target] = files[target]

                # 回读可能拿到外部写入者的内容。同一路径只保留最后一次发布的版本。
                versions[target] = hashlib.sha256(data).hexdigest()

            # 移动先登记已创建的目标，删除源文件失败时才能撤销目标写入。
            if item.kind == "delete" or target != item.source:
                item.source.unlink()
                modified[item.source] = files[item.source]
                versions.pop(item.source, None)
    except (OSError, UnicodeEncodeError) as exc:
        if isinstance(exc, _PublishedFileError):
            modified[exc.target] = files[exc.target]
        rollback_note = _rollback_patch(modified)
        record_file_versions(dict.fromkeys(files))
        # 工具诊断有长度上限，优先保留未能恢复的路径。
        raise ToolError(f"补丁写盘失败。{rollback_note} 原因: {exc}。请重新读取相关文件，确认磁盘内容后再修改。") from exc

    return versions


def _rollback_patch(modified: dict[Path, _PatchFile]) -> str:
    """按首次修改的逆序恢复文件，单个路径失败时继续恢复其他路径。"""
    failures: list[str] = []
    for path, state in reversed(modified.items()):
        try:
            if state.original is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write_bytes(path, state.original, mode=state.mode)
        except OSError as exc:
            failures.append(f"{path}: {exc}")
    if failures:
        return "尽力回滚部分失败: " + "; ".join(failures)

    return "已尽力回滚恢复原文件内容。"
