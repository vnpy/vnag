"""超长工具输出溢写（Spill）纯函数与会话级 spill_dir 上下文管理。"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
import logging
import os
from pathlib import Path
import re
import secrets
import sys
from typing import Final

DEFAULT_MAX_INLINE_TOKENS: Final[int] = 12_500
DEFAULT_SPILL_SKIP_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "file-tools_read",
        "file-tools_read-file-snippet",
        "terminal-tools_run-shell",
    }
)
_EXIT_MARKER_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "code-tools_execute-code",
        "code-tools_execute-file",
    }
)
_TRAILING_EXIT_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\r?\n)?(\[exit code: -?\d+\])\Z"
)
_SPILL_GAP: Final[str] = "\n\n[...]\n\n"
_MAX_SEGMENT_LEN: Final[int] = 64
_WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "CON",
        "CONIN$",
        "CONOUT$",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_logger: logging.Logger = logging.getLogger(__name__)

_active_spill_dir: ContextVar[Path | None] = ContextVar(
    "vnag_active_spill_dir",
    default=None,
)


def _is_safe_session_segment(session_id: str) -> bool:
    """校验 session_id 为单一合法目录名，拒绝路径分隔符、尾随点/空格与 Windows 保留名。"""
    if not session_id or session_id in (".", ".."):
        return False
    if session_id != session_id.strip() or session_id.endswith("."):
        return False
    if any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in session_id):
        return False

    stem: str = session_id.split(".", 1)[0].rstrip(" .").upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        return False
    if sys.platform == "win32" and os.path.isreserved(session_id):
        return False
    return True


def resolve_session_spill_dir(home_dir: object, session_id: str) -> Path | None:
    """
    安全推导会话私有溢写目录 `home_dir/spill/<session_id>`（不创建目录）。

    若 session_id 非法，或 `spill` 目录 / 会话目录已指向符号链接或 Windows junction
    导致真实路径偏离预期，则返回 None 以安全降级关闭 Spill，避免扩大只读白名单。
    """
    if not isinstance(home_dir, Path) or not _is_safe_session_segment(session_id):
        return None

    home_real: Path = Path(os.path.realpath(str(home_dir.expanduser()), strict=False))
    spill_root: Path = home_real / "spill"
    session_dir: Path = spill_root / session_id

    for candidate in (spill_root, session_dir):
        if candidate.is_symlink() or os.path.isjunction(candidate):
            return None

    resolved: Path = Path(os.path.realpath(str(session_dir), strict=False))
    if os.path.normcase(str(resolved)) != os.path.normcase(str(session_dir)):
        return None
    return resolved


def get_active_spill_dir() -> Path | None:
    """返回当前上下文绑定的会话私有 spill_dir；未绑定时返回 None。"""
    return _active_spill_dir.get()


@contextmanager
def use_spill_dir(spill_dir: str | Path | None) -> Iterator[None]:
    """在当前调用上下文临时绑定会话 spill_dir，退出时自动恢复。"""
    resolved: Path | None = (
        Path(spill_dir).expanduser().resolve()
        if spill_dir is not None
        else None
    )
    token: Token[Path | None] = _active_spill_dir.set(resolved)
    try:
        yield
    finally:
        _active_spill_dir.reset(token)


def estimate_tokens(text: str) -> int:
    """按 UTF-8 字节数执行轻量单调 Token 估算（约 4 字节/token）。"""
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 3) // 4


def slice_utf8_head(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限截取最长完整前缀，不切碎多字节字符。"""
    if max_bytes <= 0 or not text:
        return ""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def slice_utf8_tail(text: str, max_bytes: int) -> tuple[str, bool]:
    """按 UTF-8 字节上限截取文本尾部，返回 `(保留文本, 是否发生截断)`。"""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    if max_bytes <= 0:
        return "", True

    tail_bytes: bytes = raw[-max_bytes:]
    # 跳过截断落在多字节 UTF-8 字符中间的续字节（0b10xxxxxx）
    start: int = 0
    while start < len(tail_bytes) and (tail_bytes[start] & 0xC0) == 0x80:
        start += 1
    return tail_bytes[start:].decode("utf-8", errors="ignore"), True


def _encode_spill_segment(raw: str) -> str:
    """将建议文件名编码为跨平台安全、防穿越且限长的单个文件名片段。"""
    if not raw or raw in (".", ".."):
        return "output.txt"

    out: list[str] = [
        ch if (ch.isascii() and (ch.isalnum() or ch in "._-")) else "_"
        for ch in raw
    ]
    cleaned: str = "".join(out).strip(" .")
    if not cleaned:
        return "output.txt"
    if len(cleaned) > _MAX_SEGMENT_LEN:
        cleaned = cleaned[-_MAX_SEGMENT_LEN:].lstrip(" .")
    return cleaned or "output.txt"


def save_spill_text(
    spill_dir: Path,
    suggested_name: str,
    content: str,
) -> tuple[Path, int]:
    """将完整工具输出独占落盘至会话 spill_dir，返回 `(落盘路径, UTF-8 字节数)`。"""
    resolved_dir: Path = spill_dir.expanduser().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    safe_name: str = _encode_spill_segment(suggested_name)
    token: str = secrets.token_hex(6)
    target: Path = (resolved_dir / f"{token}-{safe_name}").resolve()
    encoded: bytes = content.encode("utf-8")

    # 独占创建避免并发只读工具写入覆盖同名溢写文件
    with target.open("xb") as f:
        f.write(encoded)
    return target, len(encoded)


def _format_spill_notice(omitted_bytes: int, saved_path: Path) -> str:
    """生成面向模型的溢写省略提示与只读回看指引。"""
    return (
        f"(Omitted {omitted_bytes} bytes. Full output stored at: "
        f"{saved_path}. Use file-tools_read or file-tools_grep to inspect it.)"
    )


def spill_tool_output(
    content: str,
    *,
    spill_dir: Path | None,
    tool_name: str,
    max_inline_tokens: int = DEFAULT_MAX_INLINE_TOKENS,
    skip_tools: Iterable[str] = DEFAULT_SPILL_SKIP_TOOLS,
) -> str:
    """
    当工具输出超过内联 Token 阈值时落盘至会话 spill_dir 并返回首尾预览。

    落盘失败时仅记录告警并降级原样返回原文，不抛出异常也不标错。
    """
    if isinstance(max_inline_tokens, bool) or max_inline_tokens < 0:
        raise ValueError(
            f"max_inline_tokens 必须为非负整数，实际为 {max_inline_tokens!r}"
        )
    skip_set: frozenset[str] | set[str] = (
        skip_tools if isinstance(skip_tools, (frozenset, set)) else set(skip_tools)
    )
    if spill_dir is None or tool_name in skip_set:
        return content
    if estimate_tokens(content) <= max_inline_tokens:
        return content

    try:
        saved_path, total_bytes = save_spill_text(
            spill_dir,
            f"{tool_name}.txt",
            content,
        )
    except OSError as exc:
        _logger.warning(
            "溢写工具 [%s] 输出到 [%s] 失败，降级保留原文: %s",
            tool_name,
            spill_dir,
            exc,
        )
        return content

    # 对携带正交退出码尾标的执行工具，溢写预览保留末行 [exit code: N] 位于提示之后
    exit_marker: str = ""
    preview_source: str = content
    if tool_name in _EXIT_MARKER_TOOLS:
        match: re.Match[str] | None = _TRAILING_EXIT_MARKER_RE.search(content)
        if match is not None:
            exit_marker = match.group(1)
            preview_source = content[: match.start()]

    # 预留分隔符、提示文本与可选退出码尾标的 Token 预算，剩余预算按首尾均分截取预览
    source_bytes: int = (
        len(preview_source.encode("utf-8")) if exit_marker else total_bytes
    )
    worst_notice: str = _format_spill_notice(source_bytes, saved_path)
    reserved_tokens: int = (
        estimate_tokens(_SPILL_GAP)
        + estimate_tokens(f"\n\n{worst_notice}")
        + (estimate_tokens(f"\n{exit_marker}") if exit_marker else 0)
    )
    content_budget: int = max(0, max_inline_tokens - reserved_tokens)

    head: str = slice_utf8_head(preview_source, ((content_budget + 1) // 2) * 4)
    remainder: str = preview_source[len(head) :]
    tail, _ = slice_utf8_tail(remainder, (content_budget // 2) * 4)

    kept_bytes: int = len(head.encode("utf-8")) + len(tail.encode("utf-8"))
    omitted_bytes: int = max(0, source_bytes - kept_bytes)
    notice: str = _format_spill_notice(omitted_bytes, saved_path)

    preview: str = f"{head}{_SPILL_GAP}{tail}\n\n{notice}" if (head or tail) else notice
    if exit_marker:
        return f"{preview}\n{exit_marker}"
    return preview
