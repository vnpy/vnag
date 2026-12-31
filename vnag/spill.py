"""将超长工具输出写入会话目录，并生成供模型阅读的截断预览。"""


from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
import logging
import os
from pathlib import Path
import secrets
import sys
from typing import Final

from .constant import WINDOWS_RESERVED_NAMES

# 回读单行上限、溢写触发阈值与豁免工具
READ_MAX_LINE_CHARS: Final[int] = 2000  # read 以 UTF-16 码元计数，不含其显示行号
DEFAULT_MAX_INLINE_TOKENS: Final[int] = 12_500  # 超过此估算 token 数触发落盘溢写
DEFAULT_SPILL_SKIP_TOOLS: Final[frozenset[str]] = frozenset({"read"})  # 回读溢写文件时避免再次溢写

# 预览分隔符、文件名安全约束与上下文状态
SHELL_RETRIEVAL_HINT: Final[str] = "Use read with offset/limit, or grep this path to search within it."
_SPILL_GAP: Final[str] = "\n\n[...]\n\n"
_MAX_SEGMENT_CHARS: Final[int] = 64  # 编码后溢写文件名片段最大字符数

_logger: logging.Logger = logging.getLogger(__name__)
_active_spill_dir: ContextVar[Path | None] = ContextVar("vnag_active_spill_dir", default=None)  # 当前会话绑定的私有溢写目录


def _is_safe_segment(session_id: str) -> bool:
    """校验 session_id 为单一合法目录名，拒绝路径分隔符、尾随点/空格与 Windows 保留名。"""
    if not session_id or session_id in (".", ".."):
        return False
    if session_id != session_id.strip() or session_id.endswith("."):
        return False
    if any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in session_id):
        return False

    stem: str = session_id.split(".", 1)[0].rstrip(" .").upper()
    if stem in WINDOWS_RESERVED_NAMES:
        return False
    if sys.platform == "win32" and os.path.isreserved(session_id):
        return False
    return True


def resolve_session_spill_dir(home_dir: object, session_id: str) -> Path | None:
    """
    安全推导会话私有溢写目录 `home_dir/spill/<session_id>`，不创建目录。

    若 session_id 非法，或 `spill` 目录 / 会话目录已指向符号链接或 Windows junction
    导致真实路径偏离预期，则返回 None 以安全降级关闭 Spill，避免扩大只读白名单。
    """
    if not isinstance(home_dir, Path) or not _is_safe_segment(session_id):
        return None

    home_real: Path = Path(os.path.realpath(str(home_dir.expanduser()), strict=False))
    spill_root: Path = home_real / "spill"
    session_dir: Path = spill_root / session_id

    for candidate in (spill_root, session_dir):
        if candidate.is_symlink() or os.path.isjunction(candidate):  # 拒绝符号链接与 junction，防只读白名单逃逸
            return None

    resolved: Path = Path(os.path.realpath(str(session_dir), strict=False))
    if os.path.normcase(str(resolved)) != os.path.normcase(str(session_dir)):  # 二次核验真实路径未偏离预期目录
        return None
    return resolved


def get_active_spill_dir() -> Path | None:
    """返回当前上下文绑定的会话私有 spill_dir；未绑定时返回 None。"""
    return _active_spill_dir.get()


@contextmanager
def use_spill_dir(spill_dir: str | Path | None) -> Iterator[None]:
    """在当前调用上下文临时绑定会话 spill_dir，退出时自动恢复。"""
    resolved: Path | None = Path(spill_dir).expanduser().resolve() if spill_dir is not None else None
    token: Token[Path | None] = _active_spill_dir.set(resolved)
    try:
        yield
    finally:
        _active_spill_dir.reset(token)


def estimate_tokens(text: str) -> int:
    """按 UTF-8 字节数执行轻量单调 Token 估算（约 4 字节/token）。"""
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 3) // 4  # 向上取整，按每 4 字节约 1 token 估算


def slice_utf8_head(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限截取最长完整前缀，不切碎多字节字符。"""
    if max_bytes <= 0 or not text:
        return ""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")  # 丢弃末尾被截断的不完整多字节字符


def slice_utf8_tail(text: str, max_bytes: int) -> tuple[str, bool]:
    """按 UTF-8 字节上限截取文本尾部，返回 `(保留文本, 是否发生截断)`。"""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    if max_bytes <= 0:  # raw[-0:] 会保留全部字节。
        return "", True

    return raw[-max_bytes:].decode("utf-8", errors="ignore"), True


def _encode_segment(raw: str) -> str:
    """将建议文件名编码为跨平台安全、防穿越且限长的单个文件名片段。"""
    if not raw or raw in (".", ".."):
        return "output.txt"

    cleaned: str = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "._-")) else "_"
        for ch in raw
    ).strip(" .")
    if not cleaned:
        return "output.txt"
    if len(cleaned) > _MAX_SEGMENT_CHARS:
        cleaned = cleaned[-_MAX_SEGMENT_CHARS:].lstrip(" .")
    return cleaned or "output.txt"


def save_spill_text(spill_dir: Path, suggested_name: str, content: str) -> tuple[Path, int]:
    """将完整工具输出独占落盘至会话 spill_dir，返回 `(落盘路径, UTF-8 字节数)`。"""
    resolved_dir: Path = spill_dir.expanduser().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    safe_name: str = _encode_segment(suggested_name)
    target: Path = (resolved_dir / f"{secrets.token_hex(6)}-{safe_name}").resolve()
    encoded: bytes = content.encode("utf-8")

    # 独占创建避免并发只读工具写入覆盖同名溢写文件
    with target.open("xb") as file:
        file.write(encoded)
    return target, len(encoded)


def _format_notice(omitted_bytes: int, saved_path: Path) -> str:
    """生成面向模型的溢写省略提示与只读回看指引。"""
    return f"(Omitted {omitted_bytes} bytes. Full output stored at: {saved_path}. Use read or grep to inspect it.)"


def _text_block_tokens(text: str) -> int:
    """命令回执按 UTF-16 码元估算正文，每个文本块另占 4 个 token。"""
    return 4 + (len(text.encode("utf-16-le")) + 7) // 8


def _shell_preview(content: str, saved_path: Path, total_bytes: int, limit: int) -> str:
    """为两端正文、间隔、回看提示分别预留块开销，省略量仍以原始 UTF-8 字节计算。"""
    def notice(omitted: int) -> str:
        return (
            f"(Omitted {omitted} bytes. Full formatted result stored at: {saved_path}. "
            f"{SHELL_RETRIEVAL_HINT})"
        )

    budget = limit - _text_block_tokens(_SPILL_GAP) - _text_block_tokens("\n\n" + notice(total_bytes))
    head_bytes = max(0, (budget + 1) // 2 - 4) * 8
    tail_bytes = max(0, budget // 2 - 4) * 8
    data = content.encode("utf-16-le")
    head = data[:head_bytes].decode("utf-16-le", errors="ignore")
    tail = data[-tail_bytes:].decode("utf-16-le", errors="ignore") if tail_bytes else ""
    if not (head or tail):
        return notice(total_bytes)
    omitted = total_bytes - len(head.encode()) - len(tail.encode())
    return f"{head}{_SPILL_GAP}{tail}\n\n{notice(omitted)}"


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
        raise ValueError(f"max_inline_tokens 必须为非负整数，实际为 {max_inline_tokens!r}")

    skip_set: frozenset[str] | set[str] = skip_tools if isinstance(skip_tools, frozenset | set) else set(skip_tools)
    shell = tool_name in {"bash", "pwsh", "job_output", "job_list", "job_kill"}
    price = _text_block_tokens if shell else estimate_tokens
    if spill_dir is None or tool_name in skip_set or price(content) <= max_inline_tokens:
        return content

    try:
        saved_path, total_bytes = save_spill_text(spill_dir, f"{tool_name}.txt", content)
    except OSError as exc:
        _logger.warning("溢写工具 [%s] 输出到 [%s] 失败，降级保留原文: %s", tool_name, spill_dir, exc)
        return content

    if shell:
        return _shell_preview(content, saved_path, total_bytes, max_inline_tokens)

    # 预留分隔符与提示文本的 Token 预算，剩余预算按首尾均分截取预览
    worst_notice: str = _format_notice(total_bytes, saved_path)  # 按最大省略字节数预估提示开销，防预算倒挂
    reserved_tokens: int = estimate_tokens(_SPILL_GAP) + estimate_tokens(f"\n\n{worst_notice}")
    content_budget: int = max(0, max_inline_tokens - reserved_tokens)

    head: str = slice_utf8_head(content, ((content_budget + 1) // 2) * 4)  # 奇数预算优先多分 1 token 给头部
    tail, _ = slice_utf8_tail(content[len(head) :], (content_budget // 2) * 4)  # 从头部剩余部分取尾，避免首尾重叠

    kept_bytes: int = len(head.encode("utf-8")) + len(tail.encode("utf-8"))
    notice: str = _format_notice(max(0, total_bytes - kept_bytes), saved_path)
    return f"{head}{_SPILL_GAP}{tail}\n\n{notice}" if (head or tail) else notice
