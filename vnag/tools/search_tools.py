"""内置文件与内容搜索工具：glob 与 grep（优先 ripgrep，缺失时有界 Python 降级）。"""

import asyncio
import json
import os
import re
import shutil
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ..constant import ErrorCode
from ..path_policy import PathPolicy, resolve_path_policy
from ..policy import ToolCallContext
from ..tool import LocalTool, ToolError, ToolOutput, save_spill_text
from ._args import optional_str, require_str

GLOB_MAX_RESULTS: Final[int] = 100
GREP_MAX_MATCHES: Final[int] = 250
GREP_MAX_LINE_BYTES: Final[int] = 2000
_VCS_EXCLUDES: Final[tuple[str, ...]] = (".git", ".svn", ".hg", ".bzr", ".jj", ".sl")
_VCS_EXCLUDE_SET: Final[frozenset[str]] = frozenset(_VCS_EXCLUDES)
_CREDENTIAL_GLOB_PATTERNS: Final[tuple[str, ...]] = (
    "![Cc][Oo][Nn][Nn][Ee][Cc][Tt]_*.[Jj][Ss][Oo][Nn]",
    "!**/[Cc][Oo][Nn][Nn][Ee][Cc][Tt]_*.[Jj][Ss][Oo][Nn]",
)
_MAX_SCAN_FILES: Final[int] = 50_000
_MAX_FALLBACK_MATCHES: Final[int] = 5_000
_MAX_GREP_FILE_BYTES: Final[int] = 2 * 1024 * 1024
_MAX_BRACE_VARIANTS: Final[int] = 64
_SEARCH_TIMEOUT_SECONDS: Final[float] = 30.0
_MAX_RG_STDOUT_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_RG_STDERR_BYTES: Final[int] = 64 * 1024

GLOB_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "pattern": {
            "type": "string",
            "description": (
                'Glob pattern to match file paths against (e.g. "**/*.ts", '
                '"src/**/*.test.js"). A pattern with no "/" matches the basename '
                'at any depth, so "*" and "*.ts" both search the whole tree; '
                "include a separator to anchor the depth."
            ),
        },
        "path": {
            "type": "string",
            "description": (
                "Directory to search in. Defaults to the session workspace; "
                "a relative path resolves against it."
            ),
        },
    },
    "required": ["pattern"],
}

GREP_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "pattern": {
            "type": "string",
            "description": "Regular expression to search for (ripgrep syntax).",
        },
        "path": {
            "type": "string",
            "description": (
                "File or directory to search. Defaults to the session workspace; "
                "a relative path resolves against it."
            ),
        },
        "include": {
            "type": "string",
            "description": (
                'One glob filter for which files to search (e.g. "*.ts", '
                '"*.{js,jsx}"). Not a list; negation is not supported.'
            ),
        },
    },
    "required": ["pattern"],
}


@dataclass(frozen=True)
class _GrepMatch:
    """单条内容检索命中记录。"""

    path: str
    line_number: int
    line: str


def _expand_braces(
    pattern: str,
    *,
    max_variants: int = _MAX_BRACE_VARIANTS,
) -> list[str]:
    """有界展开 `{a,b}` 花括号可选分支，超上限时报错避免组合爆炸。"""
    open_idx: int = pattern.find("{")
    if open_idx == -1:
        return [pattern]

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
                raise ToolError(
                    f"Glob pattern brace expansion exceeded limit of {max_variants} variants.",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                )
            expanded.extend(sub)
    return expanded


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """将常见 glob 表达式（支持 **、*、?、[...] 与有界花括号展开）编译为正则。"""
    normalized: str = pattern.replace("\\", "/")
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
            if ch == "*":
                if idx + 1 < length and cleaned[idx + 1] == "*":
                    if idx + 2 < length and cleaned[idx + 2] == "/":
                        buf.append("(?:.*/)?")
                        idx += 3
                    else:
                        buf.append(".*")
                        idx += 2
                else:
                    buf.append("[^/]*")
                    idx += 1
            elif ch == "?":
                buf.append("[^/]")
                idx += 1
            elif ch == "[":
                end: int = cleaned.find("]", idx + 1)
                if end == -1:
                    buf.append(re.escape(ch))
                    idx += 1
                else:
                    inner: str = cleaned[idx + 1 : end]
                    if inner.startswith("!"):
                        inner = "^" + inner[1:]
                    buf.append(f"[{inner}]")
                    idx = end + 1
            else:
                buf.append(re.escape(ch))
                idx += 1
        buf.append("$")
        regex_parts.append("".join(buf))

    return re.compile("|".join(f"(?:{item})" for item in regex_parts))


def _validate_include_glob(include: str) -> None:
    """校验 grep include 参数为单个正向 glob，拒绝否定规则与裸逗号分隔列表。"""
    if not include.strip():
        raise ToolError(
            "include must be a non-empty glob when given",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    if include.startswith("!"):
        raise ToolError(
            'include must be a positive glob filter; negated patterns ("!...") are not supported',
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    brace_depth: int = 0
    for ch in include:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "," and brace_depth == 0:
            raise ToolError(
                "include must be one glob, not a comma-separated list "
                "(use {a,b} alternation instead)",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )


def _preview_line(line: str, max_bytes: int = GREP_MAX_LINE_BYTES) -> str:
    """按 UTF-8 字节上限截断单条命中行预览。"""
    encoded: bytes = line.encode("utf-8")
    if len(encoded) <= max_bytes:
        return line
    cut: bytes = encoded[:max_bytes]
    return cut.decode("utf-8", errors="ignore") + "... (truncated)"


def _to_display_path(target: Path, cwd: Path) -> str:
    try:
        return target.relative_to(cwd).as_posix()
    except ValueError:
        return target.as_posix()


def _build_rg_security_globs(
    policy: PathPolicy,
    search_root: Path,
) -> list[str]:
    """生成 ripgrep 前置排除参数，在子进程读取文件内容前屏蔽凭据、VCS 与受保护运行目录。"""
    globs: list[str] = []
    for vcs in _VCS_EXCLUDES:
        globs.append(f"--glob=!**/{vcs}")
        globs.append(f"--glob=!**/{vcs}/**")
    for cred_pat in _CREDENTIAL_GLOB_PATTERNS:
        globs.append(f"--glob={cred_pat}")

    # 若工作区内嵌套了自定义 home_dir 或 ~/.vnag，前置排除之（仅当查询根不是其 spill_dir 时）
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
            globs.append(f"--glob=!{rel}")
            globs.append(f"--glob=!{rel}/**")
    return globs


async def _read_stream_capped(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int,
    error_on_overflow: bool,
) -> tuple[bytes, bool]:
    """流式读取子进程管道并在达到字节上限时立刻停止，避免内存耗尽。"""
    if stream is None:
        return b"", False

    buf = bytearray()
    while True:
        chunk: bytes = await stream.read(65_536)
        if not chunk:
            return bytes(buf), False
        if len(buf) + len(chunk) > max_bytes:
            if error_on_overflow:
                return bytes(buf), True
            remain: int = max_bytes - len(buf)
            if remain > 0:
                buf.extend(chunk[:remain])
            return bytes(buf), True
        buf.extend(chunk)


async def _kill_and_wait_rg(proc: asyncio.subprocess.Process) -> None:
    """确定性终止并回收 ripgrep 子进程。"""
    if proc.returncode is None:
        with suppress(ProcessLookupError):
            proc.kill()
    with suppress(ProcessLookupError):
        await proc.wait()


async def _run_rg_process(
    rg_bin: str,
    argv: list[str],
    *,
    cwd: Path,
    max_stdout_bytes: int = _MAX_RG_STDOUT_BYTES,
) -> tuple[int, str, str]:
    """直接经 create_subprocess_exec 执行 ripgrep，在读取阶段强制字节上限并在超时/取消时确定回收。"""
    proc = await asyncio.create_subprocess_exec(
        rg_bin,
        *argv,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS):
            (stdout_raw, stdout_overflow), (stderr_raw, _) = await asyncio.gather(
                _read_stream_capped(
                    proc.stdout,
                    max_bytes=max_stdout_bytes,
                    error_on_overflow=True,
                ),
                _read_stream_capped(
                    proc.stderr,
                    max_bytes=_MAX_RG_STDERR_BYTES,
                    error_on_overflow=False,
                ),
            )
            if stdout_overflow:
                await _kill_and_wait_rg(proc)
                raise ToolError(
                    f"Search output exceeded raw limit of {max_stdout_bytes} bytes; "
                    "narrow pattern, path, or include filter."
                )
            await proc.wait()
    except TimeoutError as exc:
        await _kill_and_wait_rg(proc)
        raise ToolError(
            f"Search timed out after {int(_SEARCH_TIMEOUT_SECONDS)}s."
        ) from exc
    except asyncio.CancelledError:
        await asyncio.shield(_kill_and_wait_rg(proc))
        raise
    except BaseException:
        await _kill_and_wait_rg(proc)
        raise

    stdout_text: str = stdout_raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    stderr_text: str = stderr_raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return proc.returncode or 0, stdout_text, stderr_text


def _glob_python_fallback(
    search_root: Path,
    pattern: str,
    policy: PathPolicy,
) -> list[Path]:
    """无 ripgrep 时的有界 Python 遍历降级，按修改时间升序返回匹配文件（与 rg --sort=modified 一致）。"""
    matcher: re.Pattern[str] = _glob_to_regex(pattern)
    matched: list[tuple[int, Path]] = []
    scanned: int = 0

    for dirpath, dirnames, filenames in os.walk(search_root, followlinks=False):
        current_dir = Path(dirpath)
        dirnames[:] = [
            name
            for name in dirnames
            if name not in _VCS_EXCLUDE_SET
            and policy.is_allowed(current_dir / name, "read")
        ]
        for filename in filenames:
            scanned += 1
            if scanned > _MAX_SCAN_FILES:
                break
            candidate: Path = current_dir / filename
            try:
                rel_posix: str = candidate.relative_to(search_root).as_posix()
            except ValueError:
                continue
            if not matcher.match(rel_posix):
                continue
            if not policy.is_allowed(candidate, "read"):
                continue
            try:
                mtime_ns: int = candidate.stat().st_mtime_ns
            except OSError:
                continue
            matched.append((mtime_ns, candidate))
        if scanned > _MAX_SCAN_FILES:
            break

    matched.sort(key=lambda item: (item[0], str(item[1])))
    return [item[1] for item in matched]


def _grep_python_fallback(
    target: Path,
    pattern: str,
    include: str | None,
    policy: PathPolicy,
    cwd: Path,
) -> list[_GrepMatch]:
    """无 ripgrep 时的有界 Python 正则搜索降级，先校验权限再读盘并限制文件与命中总数。"""
    try:
        regex: re.Pattern[str] = re.compile(pattern)
    except re.error as exc:
        raise ToolError(
            f"Invalid regular expression '{pattern}': {exc}",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        ) from exc

    include_matcher: re.Pattern[str] | None = (
        _glob_to_regex(include) if include is not None else None
    )
    matches: list[_GrepMatch] = []

    def _scan_file(file_path: Path, rel_root: Path) -> None:
        if len(matches) >= _MAX_FALLBACK_MATCHES:
            return
        if not policy.is_allowed(file_path, "read"):
            return
        if include_matcher is not None:
            try:
                rel_key: str = file_path.relative_to(rel_root).as_posix()
            except ValueError:
                rel_key = file_path.name
            if not include_matcher.match(rel_key):
                return
        try:
            st = file_path.stat()
            if st.st_size > _MAX_GREP_FILE_BYTES:
                return
            with file_path.open("rb") as fb:
                head: bytes = fb.read(4096)
            if b"\x00" in head:
                return
            with file_path.open("r", encoding="utf-8", errors="replace") as ft:
                display: str = _to_display_path(file_path, cwd)
                for line_no, raw_line in enumerate(ft, start=1):
                    line_text: str = raw_line.rstrip("\r\n")
                    if regex.search(line_text):
                        matches.append(
                            _GrepMatch(
                                path=display,
                                line_number=line_no,
                                line=line_text,
                            )
                        )
                        if len(matches) >= _MAX_FALLBACK_MATCHES:
                            return
        except OSError:
            return

    if target.is_file():
        _scan_file(target, target.parent)
        return matches

    scanned: int = 0
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        current_dir = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _VCS_EXCLUDE_SET
            and policy.is_allowed(current_dir / name, "read")
        )
        for filename in sorted(filenames):
            scanned += 1
            if scanned > _MAX_SCAN_FILES or len(matches) >= _MAX_FALLBACK_MATCHES:
                return matches
            _scan_file(current_dir / filename, target)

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


def _parse_rg_json_matches(stdout: str, policy: PathPolicy) -> list[_GrepMatch]:
    """解析 ripgrep --json 输出行并逐条通过 PathPolicy 二次校验读取权限。"""
    matches: list[_GrepMatch] = []
    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        try:
            record: Any = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ToolError(
                f"grep received malformed ripgrep --json output: {exc}"
            ) from exc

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

        match_path: Path = Path(path_obj["text"])
        match_path = (
            match_path.resolve()
            if match_path.is_absolute()
            else (policy.cwd / match_path).resolve()
        )
        if not policy.is_allowed(match_path, "read"):
            continue

        line_text: str = (
            lines_obj["text"].rstrip("\r\n")
            if isinstance(lines_obj.get("text"), str)
            else "(line is not valid UTF-8)"
        )
        matches.append(
            _GrepMatch(
                path=_to_display_path(match_path, policy.cwd),
                line_number=line_num,
                line=line_text,
            )
        )
    return matches


async def _spill_truncated_search(
    spill_dir: Path,
    *,
    filename: str,
    full_text: str,
    total_count: int,
    shown_count: int,
    stored_label: str,
    fallback_hint: str,
) -> tuple[str, dict[str, Any]]:
    """将超限搜索结果落盘至会话 spill_dir 并组装恢复指引与元数据。"""
    spill_path: Path | None = None
    with suppress(OSError):
        spill_path, _ = await asyncio.to_thread(
            save_spill_text, spill_dir, filename, full_text
        )

    if spill_path is not None:
        recovery: str = (
            f"{stored_label} stored at: {spill_path}. "
            "Use read or grep to inspect it."
        )
    else:
        recovery = f"The complete result could not be saved; {fallback_hint}"

    meta: dict[str, Any] = {
        "count": total_count,
        "shown": shown_count,
        "truncated": True,
    }
    if spill_path is not None:
        meta["spilled_path"] = str(spill_path)
    return recovery, meta


def create_search_tools(
    *,
    path_policy: PathPolicy | None = None,
    home_dir: Path | None = None,
    glob_max_results: int = GLOB_MAX_RESULTS,
    grep_max_matches: int = GREP_MAX_MATCHES,
) -> list[LocalTool]:
    """创建内置 glob 与 grep 搜索工具，前置排除受保护路径并对命中结果二次校验。"""

    async def _glob_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        raw_pattern: str = require_str(args, "pattern")
        raw_path: str | None = optional_str(args, "path")

        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        search_root: Path = policy.resolve(raw_path or ".", "read")
        if not search_root.exists():
            raise ToolError(f'Search directory not found: "{search_root}"')
        if not search_root.is_dir():
            raise ToolError(f'Search path is not a directory: "{search_root}"')

        rg_bin: str | None = shutil.which("rg")
        found_paths: list[Path] = []
        if rg_bin is not None:
            argv: list[str] = [
                "--no-config",
                "--files",
                f"--glob={raw_pattern}",
                "--sort=modified",
                "--no-ignore",
                "--hidden",
                *_build_rg_security_globs(policy, search_root),
            ]
            exit_code, stdout, stderr = await _run_rg_process(
                rg_bin, argv, cwd=search_root
            )
            if exit_code not in (0, 1) and not stdout.strip():
                raise ToolError(
                    f"glob failed (rg exit {exit_code}): {stderr.strip() or 'unknown error'}"
                )
            for line in stdout.splitlines():
                if not line:
                    continue
                candidate: Path = (search_root / line).resolve()
                if policy.is_allowed(candidate, "read"):
                    found_paths.append(candidate)
        else:
            found_paths = await asyncio.to_thread(
                _glob_python_fallback, search_root, raw_pattern, policy
            )

        display_paths: list[str] = [
            _to_display_path(item, policy.cwd) for item in found_paths
        ]
        if not display_paths:
            return ToolOutput(content="No files found", meta={"count": 0})

        if len(display_paths) <= glob_max_results:
            return ToolOutput(
                content="\n".join(display_paths),
                meta={"count": len(display_paths), "truncated": False},
            )

        shown: list[str] = display_paths[:glob_max_results]
        recovery, meta = await _spill_truncated_search(
            ctx.agent.spill_dir,
            filename="glob-results.txt",
            full_text="\n".join(display_paths),
            total_count=len(display_paths),
            shown_count=len(shown),
            stored_label="Full sorted result",
            fallback_hint="narrow pattern or path to see more.",
        )
        body: str = "\n".join(shown)
        footer: str = f"(Showing {len(shown)} of {len(display_paths)} paths. {recovery})"
        return ToolOutput(content=f"{body}\n\n{footer}", meta=meta)

    async def _grep_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        raw_pattern: str = require_str(args, "pattern", allow_whitespace=True)
        raw_path: str | None = optional_str(args, "path")
        raw_include: str | None = optional_str(args, "include", allow_empty=True)
        include: str | None = None
        if raw_include:
            _validate_include_glob(raw_include)
            include = raw_include

        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=path_policy, home_dir=home_dir
        )
        target: Path = policy.resolve(raw_path or ".", "read")
        if not target.exists():
            raise ToolError(f'Search target not found: "{target}"')

        rg_bin: str | None = shutil.which("rg")
        if rg_bin is not None:
            search_root: Path = target if target.is_dir() else target.parent
            argv: list[str] = ["--no-config", "--json", f"--regexp={raw_pattern}"]
            if include is not None:
                argv.append(f"--glob={include}")
            argv.extend(_build_rg_security_globs(policy, search_root))
            argv.extend(["--", str(target)])

            exit_code, stdout, stderr = await _run_rg_process(
                rg_bin, argv, cwd=policy.cwd
            )
            if exit_code not in (0, 1) and not stdout.strip():
                raise ToolError(
                    f"grep failed (rg exit {exit_code}): {stderr.strip() or 'unknown error'}"
                )
            matches: list[_GrepMatch] = _parse_rg_json_matches(stdout, policy)
        else:
            matches = await asyncio.to_thread(
                _grep_python_fallback,
                target,
                raw_pattern,
                include,
                policy,
                policy.cwd,
            )

        if not matches:
            return ToolOutput(content="No matches found", meta={"count": 0})

        noun: str = "match" if len(matches) == 1 else "matches"
        if len(matches) <= grep_max_matches:
            return ToolOutput(
                content=f"Found {len(matches)} {noun}\n\n{_format_grep_grouped(matches)}",
                meta={"count": len(matches), "truncated": False},
            )

        retained: list[_GrepMatch] = matches[:grep_max_matches]
        full_formatted: str = (
            f"Found {len(matches)} {noun}\n\n{_format_grep_grouped(matches)}"
        )
        recovery, meta = await _spill_truncated_search(
            ctx.agent.spill_dir,
            filename="grep-results.txt",
            full_text=full_formatted,
            total_count=len(matches),
            shown_count=len(retained),
            stored_label="Full grep result",
            fallback_hint="narrow pattern, path, or include to see more.",
        )
        header: str = f"Found {len(retained)} of {len(matches)} matches"
        return ToolOutput(
            content=f"{header}\n\n{_format_grep_grouped(retained)}\n\n({recovery})",
            meta=meta,
        )

    return [
        LocalTool(
            name="glob",
            description=(
                "Find files, not directories, whose paths match a glob pattern, "
                "including hidden and ignored files. Returns up to 100 paths in "
                "modification-time order; a larger result reports where the "
                "complete list was saved."
            ),
            parameters=GLOB_PARAMETERS,
            handler=_glob_handler,
            concurrency_safe=True,
            guidance="Use the glob tool — not shell find — to discover files by path pattern.",
            access="read",
        ),
        LocalTool(
            name="grep",
            description=(
                "Search file contents with a ripgrep regular expression. "
                "Returns matching lines with line numbers, grouped by file. "
                "Returns up to 250 matches; a larger result reports where the "
                "complete match list was saved."
            ),
            parameters=GREP_PARAMETERS,
            handler=_grep_handler,
            concurrency_safe=True,
            guidance=(
                "Use the grep tool — not shell grep or rg — to search file contents. "
                "Use read on a matched file when you need surrounding context."
            ),
            access="read",
        ),
    ]
