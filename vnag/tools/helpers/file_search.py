"""用随包安装的 ripgrep 搜索文件，按会话工作目录解释路径和过滤条件。"""


from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, files
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from threading import Lock
import time
from typing import IO, Final

from ...constant import ECMASCRIPT_WHITESPACE
from ...gateway import redact_diagnostic_text
from ...interaction import get_cancel_check
from ...object import ToolError
from ...policy import PathAccessError, PathPolicy
from ...spill import get_active_spill_dir, save_spill_text

# 模型内联页上限，溢写文件仍按相同字节预算预览每行。
GLOB_MAX_RESULTS: Final[int] = 100
GREP_MAX_MATCHES: Final[int] = 250
GREP_MAX_LINE_BYTES: Final[int] = 2000

# 文件发现排除版本控制目录，所有检索都必须在读盘前排除凭据和运行目录。
_VCS_EXCLUDES: Final[tuple[str, ...]] = (".git", ".svn", ".hg", ".bzr", ".jj", ".sl")
_CREDENTIAL_GLOB: Final[str] = "[Cc][Oo][Nn][Nn][Ee][Cc][Tt]_*.[Jj][Ss][Oo][Nn]"
_MAX_PRUNING_BYTES: Final[int] = 8 * 1024  # 额外目录剪枝参数的总字节数，含终止符

# 进程预算。stdout 必须完整，stderr 只取尾部诊断。
_SEARCH_TIMEOUT_SECONDS: Final[float] = 30.0
_MAX_STDOUT_BYTES: Final[int] = 20_000_000
_MAX_STDERR_BYTES: Final[int] = 64 * 1024
_RG_PATH_LOCK: Final[Lock] = Lock()  # 并发首次检索只读取一次安装记录
_PARTIAL_NOTE: Final[str] = "(Incomplete result: ripgrep reported an error for part of this search, so some results are missing.)"


class SearchCommandError(ToolError):
    """保留受限 stderr 的完整诊断，为工具名、退出状态和截断标记留出空间。"""

    max_diagnostic_chars = _MAX_STDERR_BYTES + 128


@dataclass(frozen=True, slots=True)
class _GrepMatch:
    """内联和溢写复用同一份行首预览。"""

    path: str
    line_number: int
    line: str


def _validate_args(pattern: str, path: str | None, *, glob: bool) -> None:
    """正则可以匹配纯空白，文件名模式和路径则不可全为空白。"""
    if not isinstance(pattern, str) or not pattern or (glob and not pattern.strip(ECMASCRIPT_WHITESPACE)):
        raise ToolError("invalid arguments: pattern must be a non-empty string")

    if path is not None and (not isinstance(path, str) or not path.strip(ECMASCRIPT_WHITESPACE)):
        raise ToolError("invalid arguments: path must be a non-empty string when given")


def _validate_include(include: str) -> None:
    """空串等价于省略过滤器。只接受一个正向 glob，允许花括号内逗号。"""
    if not isinstance(include, str) or not include.strip(ECMASCRIPT_WHITESPACE):
        raise ToolError("invalid arguments: include must be a non-empty glob when given")

    if include.startswith("!"):
        raise ToolError('invalid arguments: include must be a positive glob filter; negated patterns ("!…") are not supported')

    depth = 0
    for char in include:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            raise ToolError("invalid arguments: include must be one glob, not a comma-separated list (use {a,b} alternation instead)")


def _build_rg_pruning(pattern: str) -> list[str]:
    """仅对字面量目录前缀剪枝，末段仍交给 rg 匹配。"""
    directories = pattern.split("/")[:-1]
    if not directories or any(
        name in (".", "..", *_VCS_EXCLUDES) or not re.fullmatch(r"[\w .-]+", name, flags=re.ASCII)
        for name in directories
    ):
        return []

    names = ",".join(dict.fromkeys(directories))
    args = ["--glob=!**", f"--glob={{{names}}}/"]
    if sum(len(arg) + 1 for arg in args) > _MAX_PRUNING_BYTES:
        return []

    return args


def _protected_globs(policy: PathPolicy, root: Path, search_path: str) -> list[str]:
    """将受保护目录转换为排除规则。显式单文件还要在传给 rg 前检查。"""
    globs = [f"--glob=!**/{_CREDENTIAL_GLOB}", f"--glob=!**/{_CREDENTIAL_GLOB}/**"]
    for denied in policy.denied_roots:
        if not denied.is_relative_to(root):
            continue

        # 匹配 rg 的原始路径拼写，保留重复分隔符和中间的点号。
        # 绝对路径去掉 cwd，显式相对路径在遍历和匹配时各去掉一层 ./。
        target = os.path.join(search_path, str(denied.relative_to(root))).replace(os.sep, "/")
        if os.path.isabs(target):
            target = target.removeprefix(policy.cwd.as_posix().rstrip("/") + "/")
        else:
            target = target.removeprefix("./").removeprefix("./")
        escaped = re.sub(r"([*?\[\]{}!\\])", r"\\\1", target)
        globs.extend((f"--glob=!/{escaped}", f"--glob=!/{escaped}/**"))

    return globs


@cache
def _rg_path() -> str | None:
    """首次检索时查找随包安装的程序。安装记录缺失也缓存到本进程结束。"""
    name = "rg.exe" if os.name == "nt" else "rg"
    with suppress(OSError, PackageNotFoundError):
        for entry in files("ripgrep-bin") or ():
            if entry.name == name:
                return str(Path(entry.locate()).resolve())
    return None


def _check_search_active(name: str, deadline: float) -> float:
    """检查调用方取消与整次检索共用的期限，返回可用于等待进程的剩余秒数。"""
    cancelled = get_cancel_check()
    if cancelled is not None and cancelled():
        raise ToolError(f"{name} was aborted before completion (tool timeout or caller cancellation)")

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ToolError(f"tool call timed out after {int(_SEARCH_TIMEOUT_SECONDS * 1000)}ms")
    return remaining


def _search(name: str, args: list[str], path: str | None, policy: PathPolicy, deadline: float) -> tuple[int, str, str]:
    """校验物理目标，但将输入路径原样传给 rg，保留相对路径和显式的 ./ 前缀。"""
    _check_search_active(name, deadline)
    if path is not None and "\x00" in path:
        raise ToolError(f"{name} could not start its search command (ripgrep launch failed)")

    root = policy.resolve_search(path or ".")
    argv = [*args, *_protected_globs(policy, root, path or "")]
    if path is not None:
        argv.extend(["--", path])

    with _RG_PATH_LOCK:
        binary = _rg_path()
    if binary is None:
        _check_search_active(name, deadline)
        raise ToolError(f"{name} could not start its search command (ripgrep launch failed)")

    exit_code, stdout, stderr = _run_rg_process(binary, argv, cwd=policy.cwd, deadline=deadline)
    if exit_code < 0:
        signame = signal.Signals(-exit_code).name if -exit_code in signal.Signals else "(unknown)"
        raise ToolError(f"{name} search command was killed by signal {signame}")

    return exit_code, stdout, stderr


def _collect_pipe(pipe: IO[bytes], limit: int) -> tuple[bytearray, bool]:
    """始终排空管道，只保留上限内的尾部。stdout 超限后整次检索失败。"""
    data = bytearray()
    truncated = False
    with pipe:
        while chunk := pipe.read(65_536):
            data.extend(chunk)
            if len(data) > limit:
                truncated = True
                del data[:len(data) - limit]
    return data, truncated


def _wait_for_rg(proc: subprocess.Popen[bytes], name: str, deadline: float) -> None:
    """在调用线程检查取消状态，让读管道的线程独立排空两条流。"""
    while True:
        remaining = _check_search_active(name, deadline)
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=min(remaining, 0.05))
            return


def _stop_rg(proc: subprocess.Popen[bytes]) -> None:
    """取消时先请求退出，三秒后仍未结束再强制终止。"""
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError, subprocess.TimeoutExpired):
        proc.terminate()
        proc.wait(timeout=3)
        return

    proc.kill()
    proc.wait()


def _run_rg_process(rg_bin: str, argv: list[str], *, cwd: Path, deadline: float) -> tuple[int, str, str]:
    """并发排空两条输出流，进程退出后核对取消与完整性，再交给对应工具解析。"""
    name = "glob" if argv[0] == "--files" else "grep"
    _check_search_active(name, deadline)
    try:
        proc = subprocess.Popen(
            [rg_bin, "--no-config", *argv], cwd=cwd,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except (OSError, ValueError) as exc:
        _check_search_active(name, deadline)
        # 工作目录失效时，不能把失败归因于 rg 程序本身。
        if isinstance(exc, OSError) and (exc.filename in (cwd, str(cwd)) or not cwd.is_dir()):
            raise ToolError(f"{name} subprocess failed before reporting an outcome (ripgrep provider failure)") from exc
        raise ToolError(f"{name} could not start its search command (ripgrep launch failed)") from exc

    assert proc.stdout is not None and proc.stderr is not None  # 上方两条流均指定为 PIPE
    try:
        with ThreadPoolExecutor(max_workers=2) as readers:
            try:
                output = readers.submit(_collect_pipe, proc.stdout, _MAX_STDOUT_BYTES)
                diagnostic = readers.submit(_collect_pipe, proc.stderr, _MAX_STDERR_BYTES)
                _wait_for_rg(proc, name, deadline)
            finally:
                _stop_rg(proc)

        stdout, overflow = output.result()
        stderr, truncated = diagnostic.result()
    except OSError as exc:
        raise ToolError(f"{name} subprocess failed before reporting an outcome (ripgrep provider failure)") from exc

    _check_search_active(name, deadline)
    if proc.returncode < 0:
        return proc.returncode, "", ""

    narrow = "narrow pattern, path, or include and retry"
    if overflow:
        raise ToolError(
            f"{name} produced more raw output than the subprocess seam retained within the {_MAX_STDOUT_BYTES}-byte cap; {narrow}"
        )

    text = stdout.decode(errors="replace")
    if "\ufffd" in text and (size := len(text.encode())) > _MAX_STDOUT_BYTES:
        raise ToolError(f"{name} produced {size} bytes of raw output, over the {_MAX_STDOUT_BYTES}-byte cap; {narrow}")

    detail = stderr.decode(errors="replace").strip(ECMASCRIPT_WHITESPACE)
    if truncated and detail:
        detail += " [stderr truncated]"
    return proc.returncode, text, detail


def _check_rg_status(name: str, exit_code: int, stderr: str, *, has_results: bool) -> str | None:
    """部分成功时保留诊断（可为空串），返回 None 表示完整成功。"""
    if exit_code in (0, 1):
        return None

    stderr = redact_diagnostic_text(stderr)
    if re.search(r"regex parse error|error parsing glob", stderr, re.IGNORECASE):
        raise SearchCommandError(f"{name} pattern rejected by ripgrep: {stderr}")

    if exit_code == 2 and has_results:
        return stderr

    suffix = f": {stderr}" if stderr else ""
    raise SearchCommandError(f"{name} search failed (exit {exit_code}){suffix}")


def _display_path(raw: str, policy: PathPolicy) -> str | None:
    """复核每个结果的访问权限，只有工作区内的绝对路径转为相对路径。"""
    path = Path(raw)
    try:
        policy.resolve_search(path)
    except (PathAccessError, OSError):
        return None

    if not path.is_absolute():
        return raw

    normalized = Path(os.path.normpath(raw))
    return str(normalized.relative_to(policy.cwd)) if normalized.is_relative_to(policy.cwd) else raw


def _malformed(detail: str) -> ToolError:
    return ToolError(f"grep received malformed ripgrep --json output ({detail})")


def _parse_rg_record(raw_line: str) -> _GrepMatch | None:
    """只处理匹配记录。非 UTF-8 行保留行号，并用占位文本替代内容。"""
    try:
        record = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise _malformed("a line is not JSON") from exc

    if not isinstance(record, dict | list):
        raise _malformed("a record is not an object")
    if not isinstance(record, dict) or record.get("type") != "match":
        return None

    data = record.get("data")
    if not isinstance(data, dict):
        raise _malformed("a match record has no data")

    path = data.get("path")
    number = data.get("line_number")
    if not isinstance(path, dict) or not isinstance(path.get("text"), str):
        raise _malformed("a match record has no path text")
    if type(number) is not int:
        raise _malformed("a match record has no line number")

    match data.get("lines"):
        case {"text": str(text)}:
            if text.endswith("\n"):
                text = text[:-1].removesuffix("\r")
            if len(text) > GREP_MAX_LINE_BYTES // 4 and len(raw := text.encode()) > GREP_MAX_LINE_BYTES:
                text = raw[:GREP_MAX_LINE_BYTES].decode(errors="ignore") + " (line truncated)"
        case {"bytes": str()}:
            text = "(line is not valid UTF-8)"
        case dict() | list():
            raise _malformed("a match record has neither line text nor bytes")
        case _:
            raise _malformed("a match record has no line content")

    return _GrepMatch(path["text"], number, text)


def _parse_rg_matches(stdout: str, policy: PathPolicy, deadline: float) -> list[_GrepMatch]:
    """按 LF 切 JSON 记录，同一次检索的每个文件仅复核一次物理路径。"""
    matches: list[_GrepMatch] = []
    paths: dict[str, str | None] = {}
    for line in stdout.split("\n"):
        _check_search_active("grep", deadline)
        if not line or (item := _parse_rg_record(line)) is None:
            continue

        if item.path not in paths:
            paths[item.path] = _display_path(item.path, policy)
        display = paths[item.path]
        if display is not None:
            matches.append(item if display == item.path else _GrepMatch(display, item.line_number, item.line))
    return matches


def _format_grep_grouped(matches: list[_GrepMatch]) -> str:
    """保留 rg 首次遇到各文件的顺序和每个文件中的行序。"""
    groups: dict[str, list[str]] = {}
    for item in matches:
        groups.setdefault(item.path, []).append(f"Line {item.line_number}: {item.line}")
    return "\n\n".join(path + "\n" + "\n".join(lines) for path, lines in groups.items())


def _spill_search_overflow(filename: str, text: str, label: str, filters: str) -> str:
    """保存完整的格式化结果。没有会话目录或写盘失败时提示缩小范围。"""
    if (directory := get_active_spill_dir()) is not None:
        with suppress(OSError):
            path, _ = save_spill_text(directory, filename, text)
            return f"{label} stored at: {path}. Use read with offset/limit, or grep this path to search within it."

    return f"The complete result could not be saved; narrow {filters} to see more."


def _with_diagnostics(body: str, diagnostic: str | None) -> str:
    if diagnostic is None:
        return body

    return body + (f"\n\n{diagnostic}" if diagnostic else "") + f"\n\n{_PARTIAL_NOTE}"


def run_glob(pattern: str, path: str | None, policy: PathPolicy) -> str:
    """按修改时间列出匹配路径，超出内联页时保存全部路径。"""
    deadline = time.monotonic() + _SEARCH_TIMEOUT_SECONDS
    _validate_args(pattern, path, glob=True)
    argv = ["--files"]
    if path is None:
        argv.extend(_build_rg_pruning(pattern))
    argv.extend((f"--glob={pattern}", "--sort=modified", "--no-ignore", "--hidden"))
    for name in _VCS_EXCLUDES:
        argv.extend((f"--glob=!**/{name}", f"--glob=!**/{name}/**"))

    code, stdout, stderr = _search("glob", argv, path, policy, deadline)
    paths: list[str] = []
    for line in stdout.split("\n"):
        _check_search_active("glob", deadline)
        if line and (display := _display_path(line, policy)) is not None:
            paths.append(display)

    diagnostic = _check_rg_status("glob", code, stderr, has_results=bool(paths))
    body = "\n".join(paths[:GLOB_MAX_RESULTS]) if paths else "No files found"
    if len(paths) > GLOB_MAX_RESULTS:
        _check_search_active("glob", deadline)
        hint = _spill_search_overflow("glob-results.txt", "\n".join(paths), "Full sorted result", "pattern or path")
        body += f"\n\n(Showing {GLOB_MAX_RESULTS} of {len(paths)} paths. {hint})"

    _check_search_active("glob", deadline)
    return _with_diagnostics(body, diagnostic)


def run_grep(pattern: str, path: str | None, include: str, policy: PathPolicy) -> str:
    """搜索正则并按文件分组，超出内联页时保存所有命中行的预览。"""
    deadline = time.monotonic() + _SEARCH_TIMEOUT_SECONDS
    _validate_args(pattern, path, glob=False)
    argv = ["--json", f"--regexp={pattern}"]
    if include != "":
        _validate_include(include)
        argv.append(f"--glob={include}")

    code, stdout, stderr = _search("grep", argv, path, policy, deadline)
    matches = _parse_rg_matches(stdout, policy, deadline)
    diagnostic = _check_rg_status("grep", code, stderr, has_results=bool(matches))
    count = len(matches)
    if not count:
        body = "No matches found"
    else:
        header = f"Found {count} {'match' if count == 1 else 'matches'}"
        body = f"{header}\n\n{_format_grep_grouped(matches)}"
        if count > GREP_MAX_MATCHES:
            _check_search_active("grep", deadline)
            hint = _spill_search_overflow("grep-results.txt", body, "Full grep result", "pattern, path, or include")
            preview = _format_grep_grouped(matches[:GREP_MAX_MATCHES])
            body = f"Found {GREP_MAX_MATCHES} of {count} matches\n\n{preview}\n\n({hint})"

    _check_search_active("grep", deadline)
    return _with_diagnostics(body, diagnostic)
