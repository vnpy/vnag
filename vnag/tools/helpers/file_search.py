"""本地文件与内容检索同步引擎：rg 优先，缺失时降级有界纯 Python 并全程受 PathPolicy 约束。"""

from contextlib import suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import IO, Any, Final

from ...object import ToolError
from ...policy import PathAccessError, PathPolicy
from ...spill import get_active_spill_dir, save_spill_text, slice_utf8_head

# 返回结果展示与单行预览上限
GLOB_MAX_RESULTS: Final[int] = 100  # 单位：文件路径条数
GREP_MAX_MATCHES: Final[int] = 250  # 单位：命中行条数
GREP_MAX_LINE_BYTES: Final[int] = 2000  # 单位：字节

# 默认排除的 VCS 目录与凭据文件 glob 规则
_VCS_EXCLUDES: Final[tuple[str, ...]] = (".git", ".svn", ".hg", ".bzr", ".jj", ".sl")
_VCS_EXCLUDE_SET: Final[frozenset[str]] = frozenset(_VCS_EXCLUDES)
_CREDENTIAL_GLOB_PATTERNS: Final[tuple[str, ...]] = (
    "![Cc][Oo][Nn][Nn][Ee][Cc][Tt]_*.[Jj][Ss][Oo][Nn]",
    "!**/[Cc][Oo][Nn][Nn][Ee][Cc][Tt]_*.[Jj][Ss][Oo][Nn]",
)

# 纯 Python 降级检索与花括号展开的资源边界
_MAX_SCAN_FILES: Final[int] = 50_000  # 单位：文件数
_MAX_FALLBACK_MATCHES: Final[int] = 5_000  # 单位：命中行条数
_MAX_FILE_BYTES: Final[int] = 2 * 1024 * 1024  # 单位：字节（2 MiB）
_MAX_LINE_CHARS: Final[int] = 65_536  # 单位：字符
_MAX_BRACE_VARIANTS: Final[int] = 64  # 单位：展开分支数

# ripgrep 子进程超时、管道字节上限与 glob 元字符匹配
_SEARCH_TIMEOUT_SECONDS: Final[float] = 30.0  # 单位：秒
_MAX_STDOUT_BYTES: Final[int] = 16 * 1024 * 1024  # 单位：字节（16 MiB）
_MAX_STDERR_BYTES: Final[int] = 64 * 1024  # 单位：字节（64 KiB）
_GLOB_META_PATTERN: Final[re.Pattern[str]] = re.compile(r"([*?\[\]{}!])")


@dataclass(frozen=True)
class _GrepMatch:
    """单条内容检索命中记录。"""

    path: str
    line_number: int
    line: str


def validate_relative_glob(pattern: str, label: str = "pattern") -> str:
    """校验 glob 表达式为非空相对模式，拒绝非字符串、NUL、绝对路径、UNC、冒号与 `..` 穿越。"""
    if not isinstance(pattern, str):
        raise PathAccessError(
            repr(pattern),
            f"{label} 必须为 str，实际为 {type(pattern).__name__}",
        )
    if not pattern or not pattern.strip():
        raise ToolError(f"{label} 不能为空。")
    if "\x00" in pattern:
        raise PathAccessError(pattern, f"{label} 不能包含 NUL 字节")

    normalized: str = pattern.replace("\\", "/")
    if normalized.startswith("/"):
        raise PathAccessError(pattern, f"{label} 不能使用绝对路径或 UNC 路径")
    if ":" in normalized:
        raise PathAccessError(pattern, f"{label} 不能包含驱动器前缀或非法冒号")
    if any(seg == ".." for seg in normalized.split("/")):
        raise PathAccessError(pattern, f"{label} 禁止包含上级目录穿越 '..'")
    return normalized


def _validate_include_glob(include: str) -> str:
    """校验 grep include 参数为单个正向相对 glob，拒绝否定规则与裸逗号列表。"""
    normalized: str = validate_relative_glob(include, "include")
    if normalized.startswith("!"):
        raise ToolError('include 必须为正向 glob 过滤规则，不支持否定模式 ("!...")。')

    brace_depth: int = 0
    for ch in normalized:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "," and brace_depth == 0:
            raise ToolError(
                "include 只能传入单个 glob 模式，不能使用裸逗号分隔列表（请改用 {a,b} 语法）。"
            )
    return normalized


def _expand_braces(
    pattern: str,
    *,
    max_variants: int = _MAX_BRACE_VARIANTS,
) -> list[str]:
    """有界展开 `{a,b}` 花括号分支，超上限时抛出 ToolError 避免组合爆炸。"""
    open_idx: int = pattern.find("{")
    if open_idx == -1:
        return [pattern]

    # 按嵌套深度定位首个完整花括号组并提取顶层逗号分隔的各分支
    depth: int = 0
    close_idx: int = -1
    parts: list[str] = []
    start: int = open_idx + 1

    for idx in range(open_idx, len(pattern)):
        ch: str = pattern[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                parts.append(pattern[start:idx])
                close_idx = idx
                break
        elif ch == "," and depth == 1:
            parts.append(pattern[start:idx])
            start = idx + 1

    if close_idx == -1 or len(parts) <= 1:
        return [pattern]

    # 递归展开后缀与各分支的笛卡尔组合，累加超过上限时提前中止
    prefix: str = pattern[:open_idx]
    suffix: str = pattern[close_idx + 1 :]
    tails: list[str] = _expand_braces(suffix, max_variants=max_variants)

    expanded: list[str] = []
    for part in parts:
        for tail in tails:
            sub: list[str] = _expand_braces(
                f"{prefix}{part}{tail}", max_variants=max_variants
            )
            if len(expanded) + len(sub) > max_variants:
                raise ToolError(f"glob 花括号展开超过上限 {max_variants} 项。")
            expanded.extend(sub)
    return expanded


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """将常见 glob 表达式（支持 **、*、?、[...] 与有界花括号展开）编译为正则。"""
    normalized: str = pattern.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    # 不含路径分隔符的裸文件名模式默认匹配任意层级子目录
    if "/" not in normalized:
        normalized = f"**/{normalized}"

    variants: list[str] = _expand_braces(normalized)
    regex_parts: list[str] = []

    for variant in variants:
        cleaned: str = variant.lstrip("/")
        buf: list[str] = ["^"]
        idx: int = 0
        length: int = len(cleaned)
        while idx < length:
            ch: str = cleaned[idx]
            match ch:
                case "*":
                    if idx + 1 < length and cleaned[idx + 1] == "*":
                        # "**/" 匹配零层或多层目录前缀，独立 "**" 匹配跨目录任意字符
                        if idx + 2 < length and cleaned[idx + 2] == "/":
                            buf.append("(?:.*/)?")
                            idx += 3
                        else:
                            buf.append(".*")
                            idx += 2
                    else:
                        buf.append("[^/]*")
                        idx += 1
                case "?":
                    buf.append("[^/]")
                    idx += 1
                case "[":
                    end: int = cleaned.find("]", idx + 1)
                    if end == -1:
                        buf.append(re.escape(ch))
                        idx += 1
                    else:
                        inner: str = cleaned[idx + 1 : end]
                        # 将 glob 字符类否定前缀 "!" 转换为正则否定前缀 "^"
                        if inner.startswith("!"):
                            inner = "^" + inner[1:]
                        buf.append(f"[{inner}]")
                        idx = end + 1
                case _:
                    buf.append(re.escape(ch))
                    idx += 1
        buf.append("$")
        regex_parts.append("".join(buf))

    return re.compile("|".join(f"(?:{item})" for item in regex_parts))


def _preview_line(line: str, max_bytes: int = GREP_MAX_LINE_BYTES) -> str:
    """按 UTF-8 字节上限截断单条命中行预览。"""
    clipped: str = slice_utf8_head(line, max_bytes)
    if len(clipped) == len(line):
        return line
    return f"{clipped}... (truncated)"


def _to_display_path(target: Path, cwd: Path) -> str:
    """将匹配路径格式化为相对工作区的 POSIX 显示路径。"""
    try:
        return target.relative_to(cwd).as_posix()
    except ValueError:
        return target.as_posix()


def _escape_rg_glob(path_rel: str) -> str:
    """转义动态路径中的 ripgrep glob 元字符，防止受保护目录排除规则失效。"""
    return _GLOB_META_PATTERN.sub(r"[\1]", path_rel)


def _build_rg_excludes(
    policy: PathPolicy,
    search_root: Path,
) -> list[str]:
    """生成 ripgrep 前置排除参数，在子进程读盘前屏蔽凭据、VCS 与受保护运行目录。"""
    globs: list[str] = []
    for vcs in _VCS_EXCLUDES:
        globs.append(f"--glob=!**/{vcs}")
        globs.append(f"--glob=!**/{vcs}/**")

    for cred_pat in _CREDENTIAL_GLOB_PATTERNS:
        globs.append(f"--glob={cred_pat}")

    # 当搜索根就是当前会话 spill_dir 或其子目录时，不排除包裹它的外层 denied_root
    spill_dir: Path | None = policy.spill_dir
    for denied in policy.denied_roots:
        if spill_dir is not None and (
            search_root == spill_dir or search_root.is_relative_to(spill_dir)
        ):
            continue
        try:
            rel: str = denied.relative_to(search_root).as_posix()
        except ValueError:
            continue
        if rel and rel != ".":
            escaped: str = _escape_rg_glob(rel)
            globs.append(f"--glob=!{escaped}")
            globs.append(f"--glob=!{escaped}/**")
    return globs


def _read_pipe_capped(
    pipe: IO[bytes] | None,
    *,
    max_bytes: int,
    on_overflow: threading.Event | None,
    proc: subprocess.Popen[bytes],
    out: list[bytes],
) -> None:
    """在后台线程有界读取子进程管道，超上限时可触发立刻中止进程。"""
    if pipe is None:
        return

    read_once = getattr(pipe, "read1", pipe.read)
    buf = bytearray()
    try:
        while True:
            chunk: bytes = read_once(65_536)
            if not chunk:
                break

            # 超限策略：stdout（带 on_overflow 回调）立即置位并强杀子进程；stderr 截断保留头部后继续排空
            if len(buf) + len(chunk) > max_bytes:
                if on_overflow is not None:
                    on_overflow.set()
                    with suppress(OSError):
                        proc.kill()
                    break

                # stderr 无回调：先保留上限内的前段错误摘要，再继续排空剩余字节
                remain: int = max_bytes - len(buf)
                if remain > 0:
                    buf.extend(chunk[:remain])
                # 排空超出 stderr 上限的剩余字节，防止子进程写管道阻塞
                while read_once(65_536):
                    pass
                break
            buf.extend(chunk)
    finally:
        out.append(bytes(buf))
        with suppress(OSError):
            pipe.close()


def _kill_and_reap(proc: subprocess.Popen[bytes]) -> None:
    """强杀并尽力回收 ripgrep 子进程句柄。"""
    with suppress(OSError):
        proc.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=5)


def _run_rg_process(
    rg_bin: str,
    argv: list[str],
    *,
    cwd: Path,
    timeout: float = _SEARCH_TIMEOUT_SECONDS,
    max_stdout_bytes: int = _MAX_STDOUT_BYTES,
) -> tuple[int, str, str]:
    """同步执行 ripgrep，流式限制 stdout/stderr 字节上限并在超时或超限时强杀回收。"""
    # 直接以显式 argv 启动 ripgrep，避免经由 Shell 解析
    try:
        proc: subprocess.Popen[bytes] = subprocess.Popen(
            [rg_bin, *argv],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise ToolError(f"启动 ripgrep 失败: {exc}") from exc

    # 双后台线程并发排空 stdout/stderr，防止管道写满死锁并强制 stdout 字节封顶
    stdout_holder: list[bytes] = []
    stderr_holder: list[bytes] = []
    overflow_event: threading.Event = threading.Event()

    stdout_thread = threading.Thread(
        target=_read_pipe_capped,
        kwargs={
            "pipe": proc.stdout,
            "max_bytes": max_stdout_bytes,
            "on_overflow": overflow_event,
            "proc": proc,
            "out": stdout_holder,
        },
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_read_pipe_capped,
        kwargs={
            "pipe": proc.stderr,
            "max_bytes": _MAX_STDERR_BYTES,
            "on_overflow": None,
            "proc": proc,
            "out": stderr_holder,
        },
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()

    # 有限等待退出，超时或中断时强杀并回收子进程
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_and_reap(proc)
        stdout_thread.join(timeout=1.0)
        stderr_thread.join(timeout=1.0)
        raise ToolError(f"搜索超过 {int(timeout)} 秒已超时，请缩小检索范围。") from exc
    except BaseException:
        _kill_and_reap(proc)
        raise

    stdout_thread.join(timeout=2.0)
    stderr_thread.join(timeout=2.0)

    if overflow_event.is_set():
        raise ToolError(
            f"搜索原始输出超过上限 {max_stdout_bytes} 字节，请缩小 pattern、path 或 include 过滤范围。"
        )

    stdout_raw: bytes = stdout_holder[0] if stdout_holder else b""
    stderr_raw: bytes = stderr_holder[0] if stderr_holder else b""
    stdout_text: str = stdout_raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    stderr_text: str = stderr_raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return proc.returncode or 0, stdout_text, stderr_text


def _prune_allowed_dirs(
    current_dir: Path,
    dirnames: list[str],
    policy: PathPolicy,
    *,
    sort_names: bool = False,
) -> list[str]:
    """过滤 VCS 目录、Windows junction 以及越界或受保护子目录。"""
    candidates: list[str] = sorted(dirnames) if sort_names else dirnames
    allowed: list[str] = []
    for name in candidates:
        if name in _VCS_EXCLUDE_SET:
            continue
        sub: Path = current_dir / name
        if os.path.isjunction(sub) or not policy.is_allowed(sub, "read"):
            continue
        allowed.append(name)
    return allowed


def _glob_python_fallback(
    search_root: Path,
    pattern: str,
    policy: PathPolicy,
    *,
    timeout: float = _SEARCH_TIMEOUT_SECONDS,
) -> tuple[list[Path], bool]:
    """无 ripgrep 时的有界 Python 遍历降级，返回 `(匹配文件列表, 是否触发扫描上限)`。"""
    matcher: re.Pattern[str] = _glob_to_regex(pattern)
    matched: list[tuple[int, Path]] = []
    scanned: int = 0
    capped: bool = False
    deadline: float = time.monotonic() + timeout

    for dirpath, dirnames, filenames in os.walk(search_root, followlinks=False):
        if time.monotonic() >= deadline:
            capped = True
            break

        current_dir: Path = Path(dirpath)
        dirnames[:] = _prune_allowed_dirs(current_dir, dirnames, policy)

        for filename in filenames:
            scanned += 1
            if scanned > _MAX_SCAN_FILES or time.monotonic() >= deadline:
                capped = True
                break

            candidate: Path = current_dir / filename
            try:
                rel_posix: str = candidate.relative_to(search_root).as_posix()
            except ValueError:
                continue
            if not matcher.match(rel_posix):
                continue

            # 命中模式后经 PathPolicy 复核读取权限与普通文件属性，过滤越界符号链接
            try:
                resolved: Path = policy.resolve(candidate, "read")
                if not resolved.is_file():
                    continue
                mtime_ns: int = resolved.stat().st_mtime_ns
            except (PathAccessError, OSError):
                continue
            matched.append((mtime_ns, resolved))

        if capped:
            break

    # 按修改时间升序排列（同时间戳按路径字典序稳定兜底），与 rg --sort=modified 对齐
    matched.sort(key=lambda item: (item[0], str(item[1])))
    return [item[1] for item in matched], capped


def _grep_python_fallback(  # noqa: C901
    target: Path,
    pattern: str,
    include: str | None,
    policy: PathPolicy,
    cwd: Path,
    *,
    timeout: float = _SEARCH_TIMEOUT_SECONDS,
) -> tuple[list[_GrepMatch], bool]:
    """无 ripgrep 时的有界 Python 正则检索降级，返回 `(命中列表, 是否触发扫描/耗时上限)`。"""
    try:
        regex: re.Pattern[str] = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"无效正则表达式 '{pattern}': {exc}") from exc

    include_matcher: re.Pattern[str] | None = (
        _glob_to_regex(include) if include is not None else None
    )
    matches: list[_GrepMatch] = []
    capped: bool = False
    deadline: float = time.monotonic() + timeout

    def _scan_file(file_path: Path, rel_root: Path) -> None:
        """在耗时与命中上限内校验并逐行正则扫描单个文本文件。"""
        nonlocal capped
        if len(matches) >= _MAX_FALLBACK_MATCHES or time.monotonic() >= deadline:
            capped = True
            return

        # 经 PathPolicy 二次解析并校验读取权限
        try:
            resolved: Path = policy.resolve(file_path, "read")
        except PathAccessError:
            return

        # 按相对路径执行可选 include glob 过滤
        if include_matcher is not None:
            try:
                rel_key: str = file_path.relative_to(rel_root).as_posix()
            except ValueError:
                rel_key = file_path.name
            if not include_matcher.match(rel_key):
                return

        # 跳过非普通文件、超大文件以及头部含 NUL 字节的二进制文件
        try:
            st = resolved.stat()
            if not resolved.is_file() or st.st_size > _MAX_FILE_BYTES:
                return
            with resolved.open("rb") as fb:
                head: bytes = fb.read(4096)
            if b"\x00" in head:
                return

            # 逐行扫描文本内容并记录命中
            with resolved.open("r", encoding="utf-8", errors="replace") as ft:
                display: str = _to_display_path(resolved, cwd)
                for line_no, raw_line in enumerate(ft, start=1):
                    if time.monotonic() >= deadline:
                        capped = True
                        return
                    line_text: str = raw_line.rstrip("\r\n")
                    # 限制单行参与正则匹配的长度，缓解无 rg 降级时的超长行回溯风险
                    scan_text: str = (
                        line_text[:_MAX_LINE_CHARS]
                        if len(line_text) > _MAX_LINE_CHARS
                        else line_text
                    )
                    if regex.search(scan_text):
                        matches.append(
                            _GrepMatch(
                                path=display,
                                line_number=line_no,
                                line=line_text,
                            )
                        )
                        if len(matches) >= _MAX_FALLBACK_MATCHES:
                            capped = True
                            return
        except OSError:
            return

    # 单文件直接扫描；目录则有序遍历并在进入前剪枝 VCS、junction 与受限子目录
    if target.is_file():
        _scan_file(target, target.parent)
        return matches, capped

    scanned: int = 0
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        if time.monotonic() >= deadline:
            capped = True
            break
        current_dir: Path = Path(dirpath)
        dirnames[:] = _prune_allowed_dirs(
            current_dir, dirnames, policy, sort_names=True
        )

        for filename in sorted(filenames):
            scanned += 1
            if scanned > _MAX_SCAN_FILES or capped or time.monotonic() >= deadline:
                capped = True
                return matches, True
            _scan_file(current_dir / filename, target)

    return matches, capped


def _parse_rg_matches(
    stdout: str,
    policy: PathPolicy,
    *,
    base_dir: Path,
) -> list[_GrepMatch]:
    """解析 ripgrep --json 输出行，按实际搜索根还原路径并经 PathPolicy 二次过滤。"""
    matches: list[_GrepMatch] = []
    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        try:
            record: Any = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ToolError(f"解析 ripgrep --json 输出失败: {exc}") from exc

        if not isinstance(record, dict) or record.get("type") != "match":
            continue

        data: Any = record.get("data")
        if not isinstance(data, dict):
            continue
        path_obj: Any = data.get("path")
        line_num: Any = data.get("line_number")
        lines_obj: Any = data.get("lines")
        if (
            not isinstance(path_obj, dict)
            or not isinstance(path_obj.get("text"), str)
            or not isinstance(line_num, int)
            or not isinstance(lines_obj, dict)
        ):
            continue

        # 按实际搜索根还原路径并经 PathPolicy 二次校验，防止符号链接越界泄露
        raw_match: Path = Path(path_obj["text"])
        candidate: Path = (
            raw_match if raw_match.is_absolute() else (base_dir / raw_match)
        )
        try:
            resolved: Path = policy.resolve(candidate, "read")
        except PathAccessError:
            continue

        line_text: str = (
            lines_obj["text"].rstrip("\r\n")
            if isinstance(lines_obj.get("text"), str)
            else "(line is not valid UTF-8)"
        )
        matches.append(
            _GrepMatch(
                path=_to_display_path(resolved, policy.cwd),
                line_number=line_num,
                line=line_text,
            )
        )
    return matches


def _format_grep_grouped(matches: list[_GrepMatch]) -> str:
    """按文件首次出现顺序分组渲染 grep 命中行。"""
    grouped: dict[str, list[_GrepMatch]] = {}
    for item in matches:
        grouped.setdefault(item.path, []).append(item)

    sections: list[str] = []
    for path_key, group in grouped.items():
        rows: str = "\n".join(
            f"Line {m.line_number}: {_preview_line(m.line)}" for m in group
        )
        sections.append(f"{path_key}\n{rows}")
    return "\n\n".join(sections)


def _spill_search_overflow(
    *,
    filename: str,
    full_text: str,
    stored_label: str,
    fallback_hint: str,
) -> str:
    """将超限检索结果按需落盘至当前会话 spill_dir 并返回恢复指引，落盘失败降级提示。"""
    spill_dir: Path | None = get_active_spill_dir()
    if spill_dir is not None:
        with suppress(OSError):
            saved_path, _ = save_spill_text(spill_dir, filename, full_text)
            return (
                f"{stored_label} stored at: {saved_path}. "
                "Use read or grep to inspect it."
            )
    return fallback_hint


def _check_rg_status(
    tool_label: str,
    exit_code: int,
    stderr: str,
    *,
    has_results: bool,
) -> str:
    """处理 ripgrep 非 0/1 退出码：无命中时显式报错，有部分命中时返回不完整告警。"""
    if exit_code in (0, 1):
        return ""
    detail: str = stderr.strip() or "unknown error"
    if not has_results:
        raise ToolError(f"{tool_label} 执行失败 (rg exit {exit_code}): {detail}")
    return f"Warning: rg exited with code {exit_code} ({detail}); results may be incomplete."


def run_glob(
    pattern: str,
    path: str,
    policy: PathPolicy,
    *,
    max_results: int = GLOB_MAX_RESULTS,
) -> str:
    """执行 rg 优先、缺失降级 Python 的 glob 文件检索并受 PathPolicy 过滤。"""
    normalized_pattern: str = validate_relative_glob(pattern, "pattern")
    search_root: Path = policy.resolve(path or ".", "read")
    if not search_root.exists():
        raise ToolError(f'搜索目录不存在: "{search_root}"')
    if not search_root.is_dir():
        raise ToolError(f'搜索路径不是目录: "{search_root}"')

    rg_bin: str | None = shutil.which("rg")
    found_paths: list[Path] = []
    partial_note: str = ""
    if rg_bin is not None:
        # 阶段 1（rg 主路径）：禁用外部配置以保证排除规则可控，并在读盘前屏蔽敏感路径
        argv: list[str] = [
            "--no-config",
            "--files",
            f"--glob={normalized_pattern}",
            "--sort=modified",
            "--no-ignore",
            "--hidden",
            *_build_rg_excludes(policy, search_root),
        ]
        exit_code, stdout, stderr = _run_rg_process(rg_bin, argv, cwd=search_root)

        # 对 rg 返回路径逐条经 PathPolicy 二次校验，拦截越界或失效符号链接
        for line in stdout.splitlines():
            if not line:
                continue
            try:
                resolved: Path = policy.resolve(search_root / line, "read")
            except PathAccessError:
                continue
            if resolved.is_file():
                found_paths.append(resolved)
        partial_note = _check_rg_status(
            "glob", exit_code, stderr, has_results=bool(found_paths)
        )
    else:
        found_paths, scan_capped = _glob_python_fallback(
            search_root, normalized_pattern, policy
        )
        if scan_capped:
            partial_note = "Scan limit reached; results may be incomplete."

    # 阶段 2：格式化展示路径，超限时落盘完整排序结果并返回恢复指引
    display_paths: list[str] = [
        _to_display_path(item, policy.cwd) for item in found_paths
    ]
    if not display_paths:
        return f"No files found\n\n({partial_note})" if partial_note else "No files found"

    if len(display_paths) <= max_results:
        body: str = "\n".join(display_paths)
        return f"{body}\n\n({partial_note})" if partial_note else body

    shown: list[str] = display_paths[:max_results]
    stored_label: str = (
        "Partial sorted result" if partial_note else "Full sorted result"
    )
    recovery: str = _spill_search_overflow(
        filename="glob-results.txt",
        full_text="\n".join(display_paths),
        stored_label=stored_label,
        fallback_hint="narrow pattern or path to see more.",
    )
    extra: str = f" {partial_note}" if partial_note else ""
    return (
        "\n".join(shown)
        + f"\n\n(Showing {len(shown)} of {len(display_paths)} paths. {recovery}{extra})"
    )


def run_grep(
    pattern: str,
    path: str,
    include: str,
    policy: PathPolicy,
    *,
    max_matches: int = GREP_MAX_MATCHES,
) -> str:
    """执行 rg 优先、缺失降级 Python 的正则内容检索并受 PathPolicy 过滤。"""
    if not pattern:
        raise ToolError("pattern 不能为空。")

    normalized_include: str | None = (
        _validate_include_glob(include) if include else None
    )
    target: Path = policy.resolve(path or ".", "read")
    if not target.exists():
        raise ToolError(f'搜索目标不存在: "{target}"')

    # 单文件目标提前校验 include，避免 rg 对显式文件参数跳过 --glob 过滤
    if (
        target.is_file()
        and normalized_include is not None
        and not _glob_to_regex(normalized_include).match(target.name)
    ):
        return "No matches found"

    # 阶段 1：优先使用 ripgrep 执行检索，缺失时降级为有界纯 Python 扫描
    rg_bin: str | None = shutil.which("rg")
    partial_note: str = ""
    if rg_bin is not None:
        is_file_target: bool = target.is_file()
        search_root: Path = target.parent if is_file_target else target
        target_arg: str = target.name if is_file_target else "."

        # 禁用外部配置并用显式 "--" 分隔目标路径，防止以 "-" 开头的路径被误解析为选项
        argv: list[str] = ["--no-config", "--json", f"--regexp={pattern}"]
        if normalized_include is not None and not is_file_target:
            argv.append(f"--glob={normalized_include}")
        argv.extend(_build_rg_excludes(policy, search_root))
        argv.extend(["--", target_arg])

        exit_code, stdout, stderr = _run_rg_process(rg_bin, argv, cwd=search_root)
        matches: list[_GrepMatch] = _parse_rg_matches(
            stdout,
            policy,
            base_dir=search_root,
        )
        partial_note = _check_rg_status(
            "grep", exit_code, stderr, has_results=bool(matches)
        )
    else:
        matches, scan_capped = _grep_python_fallback(
            target,
            pattern,
            normalized_include,
            policy,
            policy.cwd,
        )
        if scan_capped:
            partial_note = "Scan limit reached; results may be incomplete."

    # 阶段 2：按文件分组渲染命中预览，超限时落盘完整结果并返回恢复指引
    if not matches:
        return (
            f"No matches found\n\n({partial_note})"
            if partial_note
            else "No matches found"
        )

    noun: str = "match" if len(matches) == 1 else "matches"
    if len(matches) <= max_matches:
        body: str = f"Found {len(matches)} {noun}\n\n{_format_grep_grouped(matches)}"
        return f"{body}\n\n({partial_note})" if partial_note else body

    retained: list[_GrepMatch] = matches[:max_matches]
    full_formatted: str = (
        f"Found {len(matches)} {noun}\n\n{_format_grep_grouped(matches)}"
    )
    stored_label: str = (
        "Partial grep result" if partial_note else "Full grep result"
    )
    recovery: str = _spill_search_overflow(
        filename="grep-results.txt",
        full_text=full_formatted,
        stored_label=stored_label,
        fallback_hint="narrow pattern, path, or include to see more.",
    )
    header: str = f"Found {len(retained)} of {len(matches)} matches"
    extra: str = f" {partial_note}" if partial_note else ""
    return (
        f"{header}\n\n{_format_grep_grouped(retained)}\n\n({recovery}{extra})"
    )
