"""
会话内历史按需回查工具：在当前会话中字面检索并分段读取被摘要或剪枝隐藏的原文证据。

公开入口：`HISTORY_RECALL_TOOL_NAME`、`create_history_recall_tool()`、`register_history_recall_tool()`
以及供 `TaskAgent` 构建受限不可变投影的 `build_history_recall_context()`。
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal
from weakref import WeakSet

from ..compaction import PRUNE_THRESHOLD_CHARS, canonical_json, is_internal_user_message
from ..constant import Role
from ..gateway import redact_diagnostic_text
from ..local import LocalTool
from ..object import Message, ToolError

if TYPE_CHECKING:
    from ..engine import AgentEngine

HISTORY_RECALL_TOOL_NAME: Final[str] = "search_history"

_DEFAULT_LIMIT: Final[int] = 5
_MAX_LIMIT: Final[int] = 20
_DEFAULT_WINDOW: Final[int] = 1
_MAX_WINDOW: Final[int] = 3
_DEFAULT_MAX_CHARS: Final[int] = 3_000
_MIN_MAX_CHARS: Final[int] = 200
_MAX_MAX_CHARS: Final[int] = 8_000

_SENSITIVE_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:api[_-]?key|x-api-key|authorization|access[_-]?token|refresh[_-]?token|"
    r"aws[_-]?secret[_-]?access[_-]?key|secret[_-]?key|client[_-]?secret|secret|token|"
    r"password|passwd|pwd|credential|private[_-]?key|cookie)"
)
_QUOTED_SECRET_KV_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(\b(?:api[_-]?key|x-api-key|authorization|access[_-]?token|refresh[_-]?token|"""
    r"""token|aws[_-]?secret[_-]?access[_-]?key|secret[_-]?key|client[_-]?secret|secret|"""
    r"""password|passwd|pwd|credential|private[_-]?key|cookie)\s*["']?\s*[:=]\s*)"""
    r"""(["'])(?:\\.|(?!\2).)*\2"""
)
_PASSWORD_KV_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(\b(?:password|passwd|pwd|client[_-]?secret|cookie)\s*["']?\s*[:=]\s*["']?)([^\s"',;&{}]+)"""
)
_FRAMEWORK_REMINDER_TAIL: Final[re.Pattern[str]] = re.compile(
    r"\n\n<system-reminder>\n"
    r"(?:You are repeating the exact same tool call|Repeated tool call detected:|"
    r"Only \d+ iterations remain before the iteration limit\.)"
    r"[\s\S]*?</system-reminder>\s*$"
)

type _VisibilityStatus = Literal["summarized", "pruned", "visible"]
type _EntryKind = Literal["text", "tool_call", "tool_result", "tool_error"]


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """单条已脱敏的用户可见历史片段（不含系统指令、推理载荷与回查自身记录）。"""

    msg_index: int
    role: str
    tool_name: str
    kind: _EntryKind
    status: _VisibilityStatus
    text: str


@dataclass(frozen=True, slots=True)
class HistoryRecallContext:
    """运行期仅透传给历史回查工具的不可变会话可见投影（不暴露原始可变 Message）。"""

    entries: tuple[HistoryEntry, ...]
    total_messages: int
    offset: int


_HISTORY_RECALL_TOOLS: WeakSet[LocalTool] = WeakSet()

_active_history_recall_context: ContextVar[HistoryRecallContext | None] = ContextVar(
    "vnag_active_history_recall_context",
    default=None,
)


def is_history_recall_tool(tool: object) -> bool:
    """判断给定工具实例是否由历史回查工厂构造。"""
    return isinstance(tool, LocalTool) and tool in _HISTORY_RECALL_TOOLS


def get_active_history_recall_context() -> HistoryRecallContext | None:
    """返回当前调用上下文绑定的历史回查只读投影；非回查工具执行期为 None。"""
    return _active_history_recall_context.get()


@contextmanager
def use_history_recall_context(ctx: HistoryRecallContext | None) -> Iterator[None]:
    """在当前调用上下文绑定或清空历史回查只读投影，退出时自动恢复。"""
    token: Token[HistoryRecallContext | None] = _active_history_recall_context.set(ctx)
    try:
        yield
    finally:
        _active_history_recall_context.reset(token)


def build_history_recall_context(
    messages: Sequence[Message],
    *,
    offset: int,
    has_summary: bool,
    pruned_until_index: int,
    exclude_tool_name: str = HISTORY_RECALL_TOOL_NAME,
) -> HistoryRecallContext:
    """将当前会话消息投影为不可变、已脱敏的用户可见条目集合，剥离系统消息、推理载荷与回查自身。"""
    entries: list[HistoryEntry] = []
    for msg_index in range(1, len(messages)):
        entries.extend(
            _extract_message_entries(
                messages[msg_index],
                msg_index,
                offset=offset,
                has_summary=has_summary,
                pruned_until_index=pruned_until_index,
                exclude_tool_name=exclude_tool_name,
            )
        )
    return HistoryRecallContext(
        entries=tuple(entries),
        total_messages=len(messages),
        offset=offset,
    )


def create_history_recall_tool(*, name: str = HISTORY_RECALL_TOOL_NAME) -> LocalTool:
    """构造只读并发安全的会话内历史回查本地工具（`search_history`）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("历史回查工具名称必须为非空字符串。")
    resolved_name: str = name.strip()

    def _search_history(
        query: Annotated[str, "按字面子串检索的关键词（大小写不敏感）；与 message_index 至少提供一个"] = "",
        message_index: Annotated[int | None, "按消息位置读取目标消息及相邻片段（从 1 开始，不含系统消息）"] = None,
        window: Annotated[int, "按 message_index 读取时前后附带的相邻消息数（0–3）"] = _DEFAULT_WINDOW,
        hidden_only: Annotated[bool, "是否仅检索被摘要或剪枝标记覆盖的历史消息"] = False,
        limit: Annotated[int, "字面检索最多返回的命中条数（1–20）"] = _DEFAULT_LIMIT,
        char_offset: Annotated[int, "按 message_index 分段读取目标消息时的连续字符偏移"] = 0,
        max_chars: Annotated[int, "单次返回结果的严格最大字符数（200–8000）"] = _DEFAULT_MAX_CHARS,
    ) -> str:
        """
        在当前会话的原始历史中按字面检索或按位置回查被摘要/剪枝隐藏的依据。

        仅检索当前会话中用户可见且已脱敏的消息与工具记录（排除系统指令、推理载荷、
        框架提醒、已删除轮次及本工具自身结果），优先返回已摘要或已剪枝消息的命中片段；
        拿到消息位置 `msg #N` 后可用 `message_index=N` 读取相邻上下文或通过 `char_offset`
        连续分段读取整条消息的全部工具结果。
        """
        if not query.strip() and message_index is None:
            raise ToolError("必须提供 query 或 message_index 至少其一。")
        if window < 0 or window > _MAX_WINDOW:
            raise ToolError(f"window 必须在 0 到 {_MAX_WINDOW} 之间。")
        if limit < 1 or limit > _MAX_LIMIT:
            raise ToolError(f"limit 必须在 1 到 {_MAX_LIMIT} 之间。")
        if char_offset < 0:
            raise ToolError("char_offset 不能为负数。")
        if max_chars < _MIN_MAX_CHARS or max_chars > _MAX_MAX_CHARS:
            raise ToolError(f"max_chars 必须在 {_MIN_MAX_CHARS} 到 {_MAX_MAX_CHARS} 之间。")

        ctx: HistoryRecallContext | None = get_active_history_recall_context()
        if ctx is None:
            raise ToolError("当前不在智能体执行上下文中，无法回查会话历史。")

        if message_index is not None:
            return _read_message_window(
                ctx,
                message_index=message_index,
                window=window,
                query=query,
                char_offset=char_offset,
                max_chars=max_chars,
            )

        return _search_entries(
            ctx,
            query=query,
            hidden_only=hidden_only,
            limit=limit,
            max_chars=max_chars,
        )

    recall_tool: LocalTool = LocalTool(_search_history, name=resolved_name, concurrency_safe=True)
    _HISTORY_RECALL_TOOLS.add(recall_tool)
    return recall_tool


def register_history_recall_tool(
    engine: "AgentEngine",
    *,
    name: str = HISTORY_RECALL_TOOL_NAME,
) -> LocalTool:
    """在 AgentEngine 上注册会话内历史回查工具并返回工具实例。"""
    recall_tool: LocalTool = create_history_recall_tool(name=name)
    engine.register_tool(recall_tool)
    return recall_tool


# --- 私有脱敏、投影提取、检索匹配与严格限长渲染 ---


def _redact_history_text(text: str) -> str:
    """在检索与回传前对历史文本执行无截断凭据脱敏（含带空格引号值）与控制符清理。"""
    if not text:
        return ""
    masked: str = _QUOTED_SECRET_KV_PATTERN.sub(r"\1\2***\2", text)
    masked = redact_diagnostic_text(masked)
    return _PASSWORD_KV_PATTERN.sub(r"\1***", masked)


def _sanitize_header_label(label: str) -> str:
    """清理标头中的工具名等标签，去除换行与潜在凭据片段。"""
    return " ".join(_redact_history_text(label).split())


def _redact_arguments(value: Any) -> Any:
    """递归脱敏结构化工具调用参数：敏感字段整体掩码，普通字符串按文本规则脱敏。"""
    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and _SENSITIVE_KEY_PATTERN.search(key):
                redacted[key] = "***"
            else:
                redacted[key] = _redact_arguments(item)
        return redacted
    if isinstance(value, list):
        return [_redact_arguments(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_arguments(item) for item in value]
    if isinstance(value, str):
        return _redact_history_text(value)
    return value


def _strip_framework_reminders(text: str) -> str:
    """剥离框架追加在工具结果尾部的内部 `<system-reminder>` 提醒块，保留真实工具输出。"""
    cleaned: str = text
    while True:
        updated: str = _FRAMEWORK_REMINDER_TAIL.sub("", cleaned)
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _extract_message_entries(
    msg: Message,
    msg_index: int,
    *,
    offset: int,
    has_summary: bool,
    pruned_until_index: int,
    exclude_tool_name: str,
) -> list[HistoryEntry]:
    """从单条非系统消息提取允许回查的脱敏条目，跳过推理载荷、框架提醒与回查自身。"""
    if msg_index <= 0 or msg.role == Role.SYSTEM or is_internal_user_message(msg):
        return []

    is_summarized: bool = has_summary and msg_index < offset
    base_status: _VisibilityStatus = "summarized" if is_summarized else "visible"
    entries: list[HistoryEntry] = []

    if msg.content:
        redacted: str = _redact_history_text(msg.content)
        if redacted:
            entries.append(
                HistoryEntry(
                    msg_index=msg_index,
                    role=msg.role.value,
                    tool_name="",
                    kind="text",
                    status=base_status,
                    text=redacted,
                )
            )

    for tool_call in msg.tool_calls:
        if tool_call.name == exclude_tool_name:
            continue
        safe_name: str = _sanitize_header_label(tool_call.name)
        if tool_call.parse_error:
            if tool_call.raw_arguments:
                args_text: str = _redact_history_text(tool_call.raw_arguments)
            else:
                args_text = f"[参数 JSON 解析失败，原文不可用: {_redact_history_text(tool_call.parse_error)}]"
        else:
            args_text = canonical_json(_redact_arguments(tool_call.arguments))
        entries.append(
            HistoryEntry(
                msg_index=msg_index,
                role="assistant",
                tool_name=safe_name,
                kind="tool_call",
                status=base_status,
                text=f"{safe_name}({args_text})",
            )
        )

    for tool_result in msg.tool_results:
        if tool_result.name == exclude_tool_name:
            continue
        is_pruned: bool = (
            not is_summarized
            and msg_index < pruned_until_index
            and len(tool_result.content) > PRUNE_THRESHOLD_CHARS
        )
        result_status: _VisibilityStatus = "summarized" if is_summarized else ("pruned" if is_pruned else "visible")
        stripped_content: str = _strip_framework_reminders(tool_result.content)
        redacted_result: str = _redact_history_text(stripped_content)
        if not redacted_result and tool_result.attachments:
            redacted_result = f"[attachments: {len(tool_result.attachments)}]"
        if redacted_result:
            entries.append(
                HistoryEntry(
                    msg_index=msg_index,
                    role="tool",
                    tool_name=_sanitize_header_label(tool_result.name),
                    kind="tool_error" if tool_result.is_error else "tool_result",
                    status=result_status,
                    text=redacted_result,
                )
            )

    return entries


def _format_entry_header(entry: HistoryEntry, *, part_index: int | None = None) -> str:
    """格式化单条历史回查结果的定位标头。"""
    index_label: str = f"#{entry.msg_index}.{part_index}" if part_index is not None else f"#{entry.msg_index}"
    tool_part: str = f" | tool={entry.tool_name}" if entry.tool_name else ""
    return f"[msg {index_label} | {entry.status} | {entry.role}{tool_part} | {entry.kind}]"


def _find_literal_match(text: str, needle: str) -> tuple[int, int] | None:
    """在原文坐标下执行大小写不敏感字面检索，规避 Unicode 大小写映射长度变化导致的偏移错位。"""
    if not needle:
        return None
    match: re.Match[str] | None = re.search(re.escape(needle), text, re.IGNORECASE)
    return (match.start(), match.end()) if match is not None else None


def _fit_text(text: str, budget: int) -> str:
    """将任意文本严格裁剪到不超过 budget 字符。"""
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    if budget <= 3:
        return text[:budget]
    return text[: budget - 3] + "..."


def _slice_around_match(text: str, start_pos: int, end_pos: int, budget: int) -> str:
    """以原文命中区间为中心截取严格不超过 budget 字符的片段（含两端省略标记）。"""
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    if budget <= 6:
        return _fit_text(text[start_pos:], budget)

    match_len: int = max(1, end_pos - start_pos)
    inner_budget: int = max(1, budget - 6)  # 预留前后各 3 字符省略号空间，确保最终长度不超 budget
    half: int = max(0, (inner_budget - match_len) // 2)
    start: int = max(0, start_pos - half)
    end: int = min(len(text), start + inner_budget)
    if end == len(text):
        start = max(0, end - inner_budget)

    prefix: str = "..." if start > 0 else ""
    suffix: str = "..." if end < len(text) else ""
    return _fit_text(f"{prefix}{text[start:end]}{suffix}", budget)


def _slice_with_offset(text: str, *, char_offset: int, budget: int) -> str:
    """按连续字符偏移截取严格不超过 budget 字符的片段，剩余内容附带精确可续读游标。"""
    if budget <= 0:
        return ""
    if char_offset >= len(text):
        return _fit_text(f"[char_offset={char_offset} 已超出文本长度 {len(text)}]", budget)

    remaining_total: int = len(text) - char_offset
    if remaining_total <= budget:
        return text[char_offset:]

    # 迭代收紧续读提示占用的字符数，确保 body + notice 总长严格 <= budget
    notice_template: str = "\n[... 剩余 {rem} 字符，可用 char_offset={next_off} 继续读取]"
    sample_notice: str = notice_template.format(rem=remaining_total, next_off=len(text))
    body_budget: int = budget - len(sample_notice)
    if body_budget <= 0:
        return _fit_text(text[char_offset:], budget)

    next_offset: int = char_offset + body_budget
    notice: str = notice_template.format(rem=len(text) - next_offset, next_off=next_offset)
    while len(text[char_offset:next_offset]) + len(notice) > budget and body_budget > 1:
        body_budget -= 1
        next_offset = char_offset + body_budget
        notice = notice_template.format(rem=len(text) - next_offset, next_off=next_offset)
    return f"{text[char_offset:next_offset]}{notice}"


def _format_message_text(entries: Sequence[HistoryEntry]) -> str:
    """将同一消息编号下的全部条目组合为统一连续文本，供精准定位与连续偏移翻页。"""
    use_part_index: bool = len(entries) > 1
    return "\n\n".join(
        f"{_format_entry_header(entry, part_index=idx if use_part_index else None)}\n{entry.text}"
        for idx, entry in enumerate(entries, start=1)
    )


def _read_message_window(
    ctx: HistoryRecallContext,
    *,
    message_index: int,
    window: int,
    query: str,
    char_offset: int,
    max_chars: int,
) -> str:
    """按消息位置读取目标消息（优先保证预算）及相邻消息，严格满足总长 <= max_chars。"""
    if ctx.total_messages <= 1:
        raise ToolError("当前会话暂无可回查的历史消息。")
    if message_index <= 0 or message_index >= ctx.total_messages:
        raise ToolError(
            f"消息位置 #{message_index} 超出当前会话可回查范围（有效区间 1..{ctx.total_messages - 1}，不含系统消息）。"
        )

    start_idx: int = max(1, message_index - window)
    end_idx: int = min(ctx.total_messages - 1, message_index + window)
    by_message: dict[int, list[HistoryEntry]] = {}
    for entry in ctx.entries:
        if start_idx <= entry.msg_index <= end_idx:
            by_message.setdefault(entry.msg_index, []).append(entry)

    if not by_message:
        return _fit_text(f"消息区间 #{start_idx}..#{end_idx} 内没有可回查的用户可见文本或工具记录。", max_chars)

    header: str = _fit_text(
        f"会话历史片段（定位 msg #{message_index}，窗口 #{start_idx}..#{end_idx}，"
        f"总消息数 {ctx.total_messages - 1}，摘要偏移 offset={ctx.offset}）：",
        max_chars,
    )
    available: int = max_chars - len(header) - 2
    if available <= 0:
        return header

    rendered_by_index: dict[int, str] = {}
    neighbor_indices: list[int] = sorted(
        (idx for idx in by_message if idx != message_index),
        key=lambda idx: (abs(idx - message_index), idx),
    )

    # 1. 优先为目标消息分配预算，防止前置邻居挤占目标内容
    if message_index in by_message:
        target_full: str = _format_message_text(by_message[message_index])
        if not neighbor_indices:
            target_budget: int = available
        else:
            reserved_for_neighbors: int = min(available // 3, 600)
            target_budget = max(1, available - reserved_for_neighbors)

        needle: str = query.strip()
        if char_offset > 0:
            target_block: str = _slice_with_offset(target_full, char_offset=char_offset, budget=target_budget)
        elif needle and (span := _find_literal_match(target_full, needle)) is not None:
            target_block = _slice_around_match(target_full, span[0], span[1], target_budget)
        else:
            target_block = _slice_with_offset(target_full, char_offset=0, budget=target_budget)
        rendered_by_index[message_index] = target_block
        available -= len(target_block)

    # 2. 用剩余预算由近及远填充相邻消息
    omitted_neighbors: int = 0
    for idx_pos, neighbor_idx in enumerate(neighbor_indices):
        remaining_neighbors: int = len(neighbor_indices) - idx_pos
        separator_cost: int = 2 if rendered_by_index else 0
        if available <= separator_cost + 24:
            omitted_neighbors = remaining_neighbors
            break
        neighbor_full: str = _format_message_text(by_message[neighbor_idx])
        slot_budget: int = max(24, (available - separator_cost) // remaining_neighbors)
        neighbor_block: str = _slice_with_offset(neighbor_full, char_offset=0, budget=slot_budget)
        rendered_by_index[neighbor_idx] = neighbor_block
        available -= separator_cost + len(neighbor_block)

    blocks: list[str] = [header, *(rendered_by_index[idx] for idx in sorted(rendered_by_index))]
    if omitted_neighbors > 0:
        note: str = f"[... 另有 {omitted_neighbors} 条相邻消息因 max_chars={max_chars} 预算省略]"
        if available >= len(note) + 2:
            blocks.append(note)

    return _fit_text("\n\n".join(blocks), max_chars)


def _search_entries(
    ctx: HistoryRecallContext,
    *,
    query: str,
    hidden_only: bool,
    limit: int,
    max_chars: int,
) -> str:
    """对当前会话可见投影执行大小写不敏感字面检索，优先返回已摘要/已剪枝消息并严格遵守 max_chars。"""
    needle: str = query.strip()
    matches: list[tuple[int, int, HistoryEntry, int, int]] = []

    for entry in ctx.entries:
        if hidden_only and entry.status == "visible":
            continue
        span: tuple[int, int] | None = _find_literal_match(entry.text, needle)
        if span is None:
            continue
        priority: int = 0 if entry.status in ("summarized", "pruned") else 1
        matches.append((priority, -entry.msg_index, entry, span[0], span[1]))

    if not matches:
        scope: str = "被摘要或剪枝标记覆盖的" if hidden_only else "可回查的"
        return _fit_text(
            f"未在当前会话{scope}历史中找到匹配内容"
            "（系统指令、推理载荷、框架提醒、已删除轮次及入库前被截断的原文不可回查）。",
            max_chars,
        )

    matches.sort(key=lambda item: (item[0], item[1]))
    selected = matches[:limit]
    header: str = _fit_text(
        f"会话历史检索命中 {len(matches)} 处（展示前 {len(selected)} 处，优先已摘要/已剪枝证据；"
        f"总消息数 {max(0, ctx.total_messages - 1)}，摘要偏移 offset={ctx.offset}）：",
        max_chars,
    )
    remaining_budget: int = max_chars - len(header)
    blocks: list[str] = [header]

    for idx, (_, _, entry, start_pos, end_pos) in enumerate(selected):
        left_count: int = len(selected) - idx
        entry_header: str = _format_entry_header(entry)
        overhead: int = 2 + len(entry_header) + 1  # "\n\n" + header + "\n"
        if remaining_budget <= overhead + 12:
            omitted_note: str = f"[... 其余 {left_count} 条命中因 max_chars={max_chars} 预算省略]"
            if remaining_budget >= len(omitted_note) + 2:
                blocks.append(omitted_note)
            break

        slot_budget: int = min(remaining_budget, max(overhead + 12, remaining_budget // left_count))
        snippet_budget: int = slot_budget - overhead
        snippet: str = _slice_around_match(entry.text, start_pos, end_pos, snippet_budget)
        block: str = f"{entry_header}\n{snippet}"
        blocks.append(block)
        remaining_budget -= 2 + len(block)

    return _fit_text("\n\n".join(blocks), max_chars)
