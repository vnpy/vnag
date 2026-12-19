"""超长工具输出溢写策略：超阈值自动落盘会话 spill_dir 并保留首尾预览。"""

import asyncio
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Final

from ..object import ToolResultBlock
from ..policy import BasePolicy, ToolCallContext, ToolNext
from ..tool import save_spill_text

DEFAULT_MAX_INLINE_TOKENS: Final[int] = 12_500
_SPILL_GAP: Final[str] = "\n\n[...]\n\n"
_logger: logging.Logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """按 UTF-8 字节数执行单调递增的轻量 Token 估算（约 4 字节/token）。"""
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 3) // 4


def _fit_prefix(text: str, budget_tokens: int) -> str:
    """按 Token 预算（4 字节/token）截取最长完整 UTF-8 前缀。"""
    max_bytes: int = budget_tokens * 4
    if max_bytes <= 0 or not text:
        return ""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _fit_suffix(text: str, budget_tokens: int) -> str:
    """按 Token 预算（4 字节/token）截取最长完整 UTF-8 后缀。"""
    max_bytes: int = budget_tokens * 4
    if max_bytes <= 0 or not text:
        return ""
    raw: bytes = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[-max_bytes:].decode("utf-8", errors="ignore")


def _format_spill_notice(omitted_bytes: int, saved_path: Path) -> str:
    return (
        f"(Omitted {omitted_bytes} bytes. Full formatted result stored at: "
        f"{saved_path}. Use read or grep to inspect it.)"
    )


class SpillPolicy(BasePolicy):
    """
    无状态超长工具输出溢写策略。

    当工具输出估算 Token 数超过 max_inline_tokens 时，将完整原文写入当前会话的
    ctx.agent.spill_dir，并向模型返回首尾预览、省略字节数及 read/grep 检索提示；
    若落盘失败则记录告警并降级原样保留原文，不将成功结果标错。
    """

    name: str = "spill"
    order: int = 30

    def __init__(
        self,
        *,
        max_inline_tokens: int = DEFAULT_MAX_INLINE_TOKENS,
        skip_tools: Iterable[str] = ("read",),
    ) -> None:
        """初始化内联 Token 上限与跳过溢写的工具名集合。"""
        if isinstance(max_inline_tokens, bool) or max_inline_tokens < 0:
            raise ValueError(
                f"max_inline_tokens 必须为非负整数，实际为 {max_inline_tokens!r}"
            )
        self.max_inline_tokens: Final[int] = max_inline_tokens
        self.skip_tools: Final[frozenset[str]] = frozenset(skip_tools)

    async def on_tool_call(
        self,
        ctx: ToolCallContext,
        call_next: ToolNext,
    ) -> ToolResultBlock:
        """拦截工具结果；超阈值时执行安全落盘并构造首尾截断预览副本。"""
        result: ToolResultBlock = await call_next(ctx)
        if ctx.name in self.skip_tools:
            return result

        content: str = result.content
        if estimate_tokens(content) <= self.max_inline_tokens:
            return result

        try:
            saved_path, total_bytes = await asyncio.to_thread(
                save_spill_text,
                ctx.agent.spill_dir,
                f"{ctx.name}.txt",
                content,
            )
        except OSError as exc:
            _logger.warning(
                "溢写工具 [%s] 输出到 [%s] 失败，降级保留原文: %s",
                ctx.name,
                ctx.agent.spill_dir,
                exc,
            )
            return result

        # 为省略提示与分隔符预留预算，再按头尾均分保留预览片段
        worst_notice: str = _format_spill_notice(total_bytes, saved_path)
        reserved_tokens: int = estimate_tokens(_SPILL_GAP) + estimate_tokens(
            f"\n\n{worst_notice}"
        )
        content_budget: int = max(0, self.max_inline_tokens - reserved_tokens)

        head: str = _fit_prefix(content, (content_budget + 1) // 2)
        remainder: str = content[len(head) :]
        tail: str = _fit_suffix(remainder, content_budget // 2)

        kept_bytes: int = len(head.encode("utf-8")) + len(tail.encode("utf-8"))
        omitted_bytes: int = max(0, total_bytes - kept_bytes)
        notice: str = _format_spill_notice(omitted_bytes, saved_path)

        if head or tail:
            preview: str = f"{head}{_SPILL_GAP}{tail}\n\n{notice}"
        else:
            preview = notice

        updated_meta: dict[str, object] = dict(result.meta)
        updated_meta["spilled_path"] = str(saved_path)
        updated_meta["omitted_bytes"] = omitted_bytes
        return result.model_copy(
            update={"content": preview, "meta": updated_meta},
            deep=True,
        )
