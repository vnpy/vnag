"""
窗口安全上下文压缩（出站剪枝与滚动摘要）、模型预算估算、工具配对边界校验与溢出识别。

初读建议先看 `resolve_compaction_budget`、`prune_tool_results` 与 `select_compaction_cutoff`；
溢出正则模式与多轮切点扫描属于细节边界，可第二遍再细读。
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import random
import re
import ssl
from typing import TYPE_CHECKING, Any, Final, TypeGuard

from .constant import Role
from .gateway import sanitize_diagnostic
from .object import Attachment, Message, ModelInfo, Profile, ToolCall, ToolResult, ToolSchema
from .spill import estimate_tokens

if TYPE_CHECKING:
    from .engine import AgentEngine

# 派生提示词模板
TITLE_PROMPT: Final[str] = """
请根据以上对话内容，生成一个简洁的标题来概括这次会话的主题。

要求：
1. 标题应该准确反映对话的核心内容和主要议题
2. 标题长度不超过{max_length}个字
3. 使用简洁、专业、易懂的语言
4. 直接返回标题文本，不需要引号、标点或额外说明
5. 如果对话涉及多个话题，提取最主要的主题
"""

COMPACTION_MAX_TOKENS: Final[int] = 1024  # 单次滚动摘要输出 token 上限
COMPACTION_PROMPT: Final[str] = f"""
请将以上对话压缩为一段供后续继续对话使用的上下文摘要。

请按以下结构分段总结（无相关内容的小节可省略，直接返回摘要正文，不要附加寒暄或元说明）：
1. 目标与约束：用户核心目标、验收标准、关键约束，以及用户明确要求记住且仍有效的标识、数值与约定（原样保留）。
2. 关键文件与符号：已读取或已修改的文件路径、重要类/函数/配置符号及改动要点。
3. 命令与测试结果：已执行的关键命令、构建/测试结论与重要输出摘要（省略冗长日志）。
4. 未决错误与阻塞点：尚未解决的报错信息、根因线索、失败用例或外部阻塞。
5. 当前状态与下一步：当前已完成进度、剩余待办及紧接着应执行的下一步行动。

要求：使用简洁、准确的中文表述，忽略寒暄与重复表达；必须在不超过{COMPACTION_MAX_TOKENS}个 token 的输出预算内完整写完摘要，不要输出半句或未完成列表。
"""

# 摘要前缀、降级标记、续写、运行期上下文覆盖与循环防呆参数
SUMMARY_PREFIX: Final[str] = "[vnag:session_summary]"
DEGRADED_COMPACTION_MARKER: Final[str] = "[vnag:compaction_degraded]"
CONTEXT_UPDATE_PREFIX: Final[str] = "[vnag:context_update]"

LENGTH_CONTINUATION_PREFIX: Final[str] = "[vnag:continue]"
LENGTH_CONTINUATION_PROMPT: Final[str] = (
    f"{LENGTH_CONTINUATION_PREFIX}\n"
    "上一条回复因输出长度限制被截断。请直接从中断处继续完成未尽的回复或工具调用，"
    "不要重复已输出内容，也不要展开冗长推理。"
)
TRUNCATED_ASSISTANT_PLACEHOLDER: Final[str] = "[... output truncated before text response ...]"
MAX_LENGTH_CONTINUATIONS: Final[int] = 2  # 因长度截断最多连续自动续写次数

ITERATION_REMINDER_MIN_LIMIT: Final[int] = 10  # 最大迭代上限不低于此值时才启用收尾提醒
ITERATION_REMINDER_REMAINING: Final[int] = 5  # 剩余步数等于此值时注入一次性收尾提醒

REPEAT_CALL_THRESHOLDS: Final[tuple[int, ...]] = (3, 5, 8)  # 连续相同工具调用达到这些次数时升级提醒
MAX_REPEAT_TOOL_CALLS: Final[int] = 12  # 连续相同工具调用触发硬熔断的次数上限
_REPEAT_PREVIEW_CHARS: Final[int] = 500  # 重复调用提醒中参数预览的最大字符数

# 出站工具剪枝与历史附件剥离阈值
PRUNE_THRESHOLD_CHARS: Final[int] = 8_192  # 超过此字符数的历史工具文本触发头尾剪枝
PRUNE_HEAD_CHARS: Final[int] = 4_096  # 剪枝保留的头部字符数
PRUNE_TAIL_CHARS: Final[int] = 1_024  # 剪枝保留的尾部字符数
PRUNE_MARKER: Final[str] = "\n\n[... tool result middle pruned ...]\n\n"
PRUNE_ATTACHMENT_MARKER: Final[str] = "[... historical tool attachments omitted"
ATTACHMENT_ESTIMATE_TOKENS: Final[int] = 1024  # 单个工具结果附件的保守 token 估算值
KEEP_RECENT_TOOLS: Final[int] = 2  # 默认保护最近 N 条工具消息不被立即文本剪枝
KEEP_RECENT_IMAGES: Final[int] = 2  # 默认保留最近 N 条含附件工具消息的原始附件

# 上下文窗口预算与默认输出上限
MAX_HEADROOM_TOKENS: Final[int] = 65_536  # 安全余量 token 封顶，避免超长窗口浪费过多空间
DEFAULT_RETAIN_RATIO: Final[float] = 0.16  # 压缩后尾部原文默认保留占可用预算比例
DEFAULT_MAX_TOKENS: Final[int] = 16_384  # 模型未声明输出上限时的保守默认 max_tokens
DEFAULT_MAX_TOKENS_CAP: Final[int] = 32_768  # 自动推导 max_tokens 的软封顶，防单轮过度预留
DEFAULT_THINKING_TEXT_HEADROOM: Final[int] = 8_192  # 固定思考预算之上额外为正文预留的最小 token 空间

# 溢出识别与限流排除正则
_CONTEXT_OVERFLOW_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?:^|[^a-z0-9])context[\s_-](?:length|window)[\s_-](?:exceed(?:ed|s)?|overflow(?:ed)?|limit[\s_-]exceeded)(?:$|[^a-z0-9])", re.IGNORECASE),
    re.compile(r"\b(?:maximum|max)(?:\s+(?:allowed|supported))?\s+context\s+(?:length|window)\b", re.IGNORECASE),
    re.compile(r"\b(?:request|prompt|input|messages?)\s+(?:is\s+|are\s+)?too\s+(?:large|long)\s+for\s+(?:(?:this|the|requested)\s+)?(?:model(?:'s)?\s+)?(?:context(?:\s+window)?|model)\b", re.IGNORECASE),
    re.compile(r"\b(?:input|prompt|request|messages?)\b.{0,40}\b(?:exceed(?:s|ed)?|overflows?|is\s+larger\s+than)\b.{0,40}\b(?:the\s+)?(?:model(?:'s)?\s+)?context(?:\s+(?:length|window))?\b", re.IGNORECASE),
    re.compile(r"\bprompt\s+is\s+too\s+long\b", re.IGNORECASE),
    re.compile(r"\binput\s+token\s+count\b.{0,40}\bexceeds?\s+the\s+maximum\b", re.IGNORECASE),
    re.compile(r"\btoo\s+many\s+tokens\b.{0,40}\b(?:context|window|model|maximum)\b", re.IGNORECASE),
)

_RATE_LIMIT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:rate[\s_-]?limit|too[\s_-]+many[\s_-]+requests|(?:tokens?|requests?)[\s_-]+per[\s_-]+(?:minute|second|hour|day)|quota[\s_-]+exceeded|\binsufficient_quota\b)",
    re.IGNORECASE,
)

# 瞬态重试参数与错误分类规则
MAX_RETRY_DELAY: Final[float] = 60.0  # 瞬态重试单次退避延迟上限（秒）
RETRY_BASE_DELAY: Final[float] = 1.0  # 指数退避基础延迟（秒）
_RETRY_AFTER_NUM_RE: Final[re.Pattern[str]] = re.compile(r"\d+(?:\.\d+)?")
_NON_RETRYABLE_ERROR_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?:insufficient[\s_-]*(?:quota|balance|funds|credits?)|credit[\s_-]+balance|out[\s_-]+of[\s_-]+credits?|quota[\s_-]*exhausted|exceeded\s+your\s+current\s+quota|billing[\s_-]*(?:hard[\s_-]*limit|not[\s_-]*active|disabled|error|suspended|limit|exhausted|details)|account[\s_-]*(?:deactivated|suspended)|payment[\s_-]+required|context[\s_-]+(?:length|window)[\s_-]+exceeded|\[ssl:\s*[a-z0-9_]+\]|(?:ssl|tls)[\s_-]*handshake|wrong[\s_-]+version[\s_-]+number|certificate[\s_-]+verify[\s_-]+failed|self[\s_-]+signed[\s_-]+certificate)", re.IGNORECASE)
_NON_RETRYABLE_ERROR_CODES: Final[frozenset[str]] = frozenset({"insufficient_quota", "quota_exhausted", "billing_hard_limit_reached", "billing_not_active", "context_length_exceeded", "context_window_exceeded", "max_tokens_exceeded", "prompt_too_long"})
_TRANSIENT_ERROR_CODES: Final[frozenset[str]] = frozenset({"overloaded_error", "rate_limit_exceeded", "rate_limit_error", "server_error", "service_unavailable", "unavailable", "resource_exhausted", "throttlingexception", "toomanyrequestsexception", "serviceunavailableexception", "internalserverexception", "modeltimeoutexception", "modelnotreadyexception"})
_TRANSIENT_EXC_NAMES: Final[frozenset[str]] = frozenset({"Timeout", "TimeoutException", "ConnectionError", "NetworkError", "RemoteProtocolError", "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "OverloadedError", "ServiceUnavailableError", "ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError", "ConnectionClosedError", "ConnectTimeout", "ReadTimeout", "ChunkedEncodingError"})


@dataclass(frozen=True, slots=True)
class CompactionBudget:
    """按目标模型上下文窗口计算出的主动压缩阈值与尾部保留预算。"""

    context_window: int  # 目标模型声明的总上下文窗口 token 数
    reserved_output: int  # 为本轮模型输出与思考预留的 token 空间
    headroom: int  # 扣减输出预留与安全缓冲后的总余量
    threshold: int  # 触发主动压缩的输入 token 阈值
    retain_tokens: int  # 摘要压缩后希望留在原文窗口中的尾部 token 预算


def merge_reasoning(collected: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> None:
    """将增量 reasoning 数据合并到已收集列表中（按 index 拼接字符串字段）。"""
    for new_item in incoming:
        if "index" not in new_item:
            collected.append(new_item)
            continue

        existing_item = next((item for item in collected if item.get("index") == new_item["index"]), None)
        if existing_item:
            for key, value in new_item.items():
                if key in ("text", "data", "summary") and isinstance(value, str):  # 流式分片字段按序拼接，其余元数据覆盖更新
                    existing_item[key] = existing_item.get(key, "") + value
                else:
                    existing_item[key] = value
        else:
            collected.append(new_item)


def canonical_json(value: Any, *, sort_keys: bool = False) -> str:
    """将载荷序列化为紧凑 UTF-8 JSON 字符串，供估算、签名与诊断提取复用。"""
    return json.dumps(value, sort_keys=sort_keys, ensure_ascii=False, separators=(",", ":"), default=str)


def build_repeat_reminder(tool_name: str, count: int, canonical_args: str) -> str:
    """在连续重复工具调用命中阈值时生成引导模型切换思路的系统提醒（参数预览先脱敏再截断）。"""
    if count == REPEAT_CALL_THRESHOLDS[0]:
        return (
            "You are repeating the exact same tool call with identical arguments. "
            "Carefully analyze the previous result before calling again: if the task is "
            "not complete, try a different approach or different arguments instead of repeating the call."
        )

    preview: str = sanitize_diagnostic(canonical_args, max_len=_REPEAT_PREVIEW_CHARS)
    return (
        f"Repeated tool call detected:\n- tool: {tool_name}\n"
        f"- consecutive_calls: {count}\n- arguments: {preview}\n"
        "The repeated calls are not making progress. Do not call this tool with these exact arguments again. "
        "Inspect the latest result and choose a different action, different arguments, or finish the task."
    )


def collect_tool_results(
    calls: Sequence[ToolCall],
    results: Sequence[ToolResult | None],
    repeat_key: tuple[str, str] | None,
    repeat_count: int,
) -> tuple[list[ToolResult], tuple[str, str] | None, int]:
    """按原请求序收集本轮工具结果，追踪连续重复调用并在命中阈值时附加系统提醒。"""
    completed: list[ToolResult] = []
    for tool_call, result in zip(calls, results, strict=True):
        if result is None:
            continue
        if tool_call.parse_error:  # 参数解析失败不计入重复调用，且打断连续计数
            repeat_key, repeat_count = None, 0
            completed.append(result)
            continue

        canonical_args: str = canonical_json(tool_call.arguments, sort_keys=True)
        call_key: tuple[str, str] = (tool_call.name, canonical_args)
        repeat_count = repeat_count + 1 if call_key == repeat_key else 1
        repeat_key = call_key

        if repeat_count in REPEAT_CALL_THRESHOLDS:
            reminder: str = build_repeat_reminder(tool_call.name, repeat_count, canonical_args)
            result = result.model_copy(
                update={"content": f"{result.content}\n\n<system-reminder>\n{reminder}\n</system-reminder>"},
                deep=True,
            )
        completed.append(result)
    return completed, repeat_key, repeat_count


def plan_repeat_limit(
    calls: Sequence[ToolCall],
    repeat_key: tuple[str, str] | None,
    repeat_count: int,
    *,
    limit: int = MAX_REPEAT_TOOL_CALLS,
) -> tuple[int | None, str, int]:
    """
    在工具审批与执行前按请求顺序扫描连续重复调用链，定位首次触达硬上限的下标。

    返回 `(首次达上限下标或 None, 触发工具名, 触发时的连续次数)`；允许该下标工具执行并闭合，
    后续调用应跳过执行以阻止单批或跨批绕过硬熔断。
    """
    current_key: tuple[str, str] | None = repeat_key
    current_count: int = repeat_count
    for index, tool_call in enumerate(calls):
        if tool_call.parse_error:
            current_key, current_count = None, 0
            continue
        call_key: tuple[str, str] = (tool_call.name, canonical_json(tool_call.arguments, sort_keys=True))
        current_count = current_count + 1 if call_key == current_key else 1
        current_key = call_key
        if current_count >= limit:
            return index, tool_call.name, current_count
    return None, "", 0


def build_iteration_reminder(remaining: int) -> str:
    """生成临近迭代上限的一次性温和收尾系统提醒。"""
    return (
        f"Only {remaining} iterations remain before the iteration limit. "
        "Prioritize completing core changes, running targeted verification, "
        "and delivering a concise final summary."
    )


_DEGRADED_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    r"\[vnag:compaction_degraded\]\n上下文溢出自愈时模型摘要失败，已跳过 msg #(\d+)\.\.#(\d+)（共 \d+ 条历史消息，本段未经摘要覆盖）。[^\n]*$"
)


def build_degraded_summary(
    previous_summary: str,
    *,
    dropped_start: int,
    dropped_end: int,
    allow_history_recall: bool = True,
) -> str:
    """在被动溢出自愈遭遇摘要失败时保留旧摘要并追加或合并相邻确定性降级标记。"""
    prior: str = previous_summary.strip()
    effective_start: int = dropped_start
    if prior and (match := _DEGRADED_RANGE_RE.search(prior)) is not None:
        prev_start, prev_end = int(match.group(1)), int(match.group(2))
        if dropped_start == prev_end + 1:
            effective_start = prev_start
            prior = prior[: match.start()].rstrip()

    dropped_count: int = max(0, dropped_end - effective_start)
    recall_hint: str = (
        "原始历史仍完整保存在当前会话中，如需核实早期细节请调用 search_history 回查。"
        if allow_history_recall
        else "原始历史仍完整保存在当前会话记录中，但本段未经摘要覆盖。"
    )
    note: str = (
        f"{DEGRADED_COMPACTION_MARKER}\n"
        f"上下文溢出自愈时模型摘要失败，已跳过 msg #{effective_start}..#{dropped_end - 1}"
        f"（共 {dropped_count} 条历史消息，本段未经摘要覆盖）。{recall_hint}"
    )
    return f"{prior}\n\n{note}" if prior else note


def is_continuation_message(message: Message) -> bool:
    """判断消息是否为单轮长度截断自动续写注入的内部 USER 消息（精确匹配防撞车）。"""
    return (
        message.role == Role.USER
        and not message.attachments
        and not message.tool_results
        and message.content == LENGTH_CONTINUATION_PROMPT
    )


def is_context_update_message(message: Message) -> bool:
    """判断消息是否为运行期追加的工作区/模式上下文覆盖通知（内部消息，保前缀缓存不改 messages[0]）。"""
    return (
        message.role == Role.USER
        and not message.attachments
        and not message.tool_results
        and message.content.startswith(f"{CONTEXT_UPDATE_PREFIX}\n")
    )


def is_internal_user_message(message: Message) -> bool:
    """判断消息是否为框架内部注入的 USER 消息（长度续写或运行期上下文覆盖通知）。"""
    return is_continuation_message(message) or is_context_update_message(message)


def has_user_input(message: Message) -> bool:
    """判断消息是否构成真实用户输入轮次（区分纯 tool_results 与框架内部注入 USER 消息）。"""
    return message.role == Role.USER and not is_internal_user_message(message) and bool(message.content or message.attachments)


def validate_fork_prefix(messages: Sequence[Message], message_count: int) -> None:
    """校验分叉前缀边界与工具调用/结果配对完整性。"""
    if not messages or messages[0].role != Role.SYSTEM:
        raise ValueError("会话缺少首条系统消息，无法分叉")
    if isinstance(message_count, bool) or message_count < 1 or message_count > len(messages):
        raise ValueError(f"分叉边界 message_count={message_count} 越界，有效范围为 [1, {len(messages)}]")

    pending_call_ids: list[str] = []  # 追踪当前尚未闭合的 assistant tool_call id
    for index, msg in enumerate(messages[:message_count]):
        if msg.tool_calls and msg.role != Role.ASSISTANT:
            raise ValueError(f"消息 #{index} 存在非助手角色的 tool_calls，无法分叉")
        if msg.tool_results and msg.role != Role.USER:
            raise ValueError(f"消息 #{index} 存在非用户角色的 tool_results，无法分叉")

        if msg.tool_results:
            if not pending_call_ids:
                raise ValueError(f"消息 #{index} 存在未配对的工具结果，无法分叉")
            for tool_result in msg.tool_results:
                if tool_result.id not in pending_call_ids:
                    raise ValueError(f"消息 #{index} 的工具结果 id={tool_result.id!r} 与待闭合调用不匹配")
                pending_call_ids.remove(tool_result.id)
            if pending_call_ids and (msg.content or msg.attachments):  # 工具调用尚未全部闭合前不允许混入新用户输入
                raise ValueError(f"消息 #{index} 未闭合工具调用 {pending_call_ids} 即混入用户输入")
            continue

        if pending_call_ids:
            raise ValueError(f"消息 #{index} 之前存在未闭合的工具调用: {pending_call_ids}")
        if msg.tool_calls:
            pending_call_ids = [tool_call.id for tool_call in msg.tool_calls]

    if pending_call_ids:
        raise ValueError(f"分叉边界 message_count={message_count} 落在未闭合的工具调用之后，缺失工具结果: {pending_call_ids}")
    if is_continuation_message(messages[message_count - 1]):
        raise ValueError(f"分叉边界 message_count={message_count} 不能落在内部自动续写提示消息上")


def build_plaintext_messages(messages: Sequence[Message]) -> list[Message]:
    """构造仅含纯文本上下文的消息列表，供摘要与标题等派生请求使用。"""
    plaintext_messages: list[Message] = []
    for msg in messages:
        if is_continuation_message(msg):
            continue

        # 展开工具结果为可读文本，并剥离结构化调用与思考载荷
        plain_msg: Message = msg.model_copy(deep=True)
        tool_result_lines: list[str] = [
            f"[{'工具错误' if result.is_error else '工具结果'}{f':{result.name}' if result.name else ''}] "
            f"{result.content or (_format_attachment_note(result.attachments) if result.attachments else '')}"
            for result in plain_msg.tool_results
        ]
        plain_msg.tool_calls = []
        plain_msg.tool_results = []
        plain_msg.thinking = ""
        plain_msg.reasoning = []

        if tool_result_lines:
            extra_text: str = "\n".join(tool_result_lines)
            plain_msg.content = "\n\n".join(part for part in (plain_msg.content, extra_text) if part)

        if plain_msg.role != Role.SYSTEM and not plain_msg.content and not plain_msg.attachments:
            continue

        # 跳过内部续写提示后若出现相邻纯文本助手消息，合并为单条保持派生请求角色交替清晰
        if (
            plain_msg.role == Role.ASSISTANT
            and plaintext_messages
            and plaintext_messages[-1].role == Role.ASSISTANT
            and not plaintext_messages[-1].attachments
            and not plain_msg.attachments
        ):
            plaintext_messages[-1].content = f"{plaintext_messages[-1].content}{plain_msg.content}"
            continue
        plaintext_messages.append(plain_msg)

    return plaintext_messages


def is_positive_int(value: Any) -> TypeGuard[int]:
    """判断值是否为大于 0 的整数（显式排除 bool）。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def resolve_max_tokens(profile: Profile, model_info: ModelInfo | None = None, *, thinking_budget: int | None = None) -> int:
    """统一解析输出 Token 预算：显式配置优先，自动路径封顶 32768 并为固定思考预算留足正文空间。"""
    if is_positive_int(profile.max_tokens):
        return profile.max_tokens

    max_output: int = model_info.max_output_tokens if model_info is not None and model_info.max_output_tokens > 0 else 0
    base: int = min(max_output, DEFAULT_MAX_TOKENS_CAP) if max_output > 0 else DEFAULT_MAX_TOKENS

    if is_positive_int(thinking_budget) and base <= thinking_budget:  # 固定思考预算吃满默认上限时，抬高预算保证正文空间
        desired: int = thinking_budget + DEFAULT_THINKING_TEXT_HEADROOM
        return min(max_output, desired) if max_output > 0 else desired
    return base


def resolve_thinking_budget(engine: "AgentEngine", gateway_name: str, model: str, reasoning_effort: str | None = None) -> int | None:
    """查询目标网关对当前模型与推理档位启用的固定思考预算；不适用时返回 None。"""
    get_gateway = getattr(engine, "get_gateway", None)
    if not model or not callable(get_gateway):
        return None
    try:
        resolver = getattr(get_gateway(gateway_name or None), "resolve_thinking_budget", None)
        budget: Any = resolver(model, reasoning_effort) if callable(resolver) else None
    except Exception:
        return None
    return budget if is_positive_int(budget) else None


def _merge_model_info(primary: ModelInfo | None, fallback: ModelInfo | None) -> ModelInfo | None:
    """合并两组模型元数据，保留两侧已知的正数上下文窗口、输出上限与推理档位。"""
    if primary is None or fallback is None:
        return primary or fallback
    return ModelInfo(
        id=primary.id or fallback.id,
        provider=primary.provider or fallback.provider,
        name=primary.name or fallback.name,
        context_window=primary.context_window if primary.context_window > 0 else fallback.context_window,
        max_output_tokens=primary.max_output_tokens if primary.max_output_tokens > 0 else fallback.max_output_tokens,
        reasoning_efforts=list(primary.reasoning_efforts or fallback.reasoning_efforts),
        default_reasoning_effort=primary.default_reasoning_effort if primary.default_reasoning_effort is not None else fallback.default_reasoning_effort,
    )


def resolve_model_info(engine: "AgentEngine", gateway_name: str, model: str, *, allow_list_models: bool = True) -> ModelInfo | None:
    """查询目标模型能力元数据：优先零网络静态目录与引擎缓存，按需回退并合并动态列表互补字段。"""
    if not model:
        return None

    # 1. 优先查询网关内置静态模型目录（零网络）
    static_info: ModelInfo | None = None
    get_gateway = getattr(engine, "get_gateway", None)
    if callable(get_gateway):
        try:
            get_info = getattr(get_gateway(gateway_name or None), "get_model_info", None)
            if callable(get_info):
                static_info = get_info(model)
        except Exception:
            pass

    # 2. 合并引擎已缓存的模型列表互补字段
    cache: Any = getattr(engine, "_models_by_gateway", None)
    resolved_gateway: str = gateway_name or str(getattr(engine, "default_gateway_name", "") or "")
    cached_models: Any = cache.get(resolved_gateway) if isinstance(cache, dict) else None
    cached_info: ModelInfo | None = next((info for info in cached_models if info.id == model), None) if isinstance(cached_models, list) else None
    merged: ModelInfo | None = _merge_model_info(cached_info, static_info)

    if not allow_list_models or (merged is not None and merged.context_window > 0 and merged.max_output_tokens > 0):
        return merged

    # 3. 仍缺少关键窗口/输出元数据时，按需回退动态拉取模型列表
    list_models = getattr(engine, "list_models", None)
    if callable(list_models):
        try:
            models: list[ModelInfo] = list_models(gateway_name) if gateway_name else list_models()
        except Exception:
            return merged
        return _merge_model_info(next((info for info in models if info.id == model), None), merged)
    return merged


def _resolve_window(
    engine: "AgentEngine",
    profile: Profile,
    gateway_name: str,
    model: str,
    *,
    model_info: ModelInfo | None = None,
    reasoning_effort: str | None = None,
) -> tuple[int, int] | None:
    """解析目标模型的 `(context_window, reserved_output)`；窗口未知时返回 None。"""
    resolved_info: ModelInfo | None = model_info if model_info is not None else resolve_model_info(engine, gateway_name, model)
    if resolved_info is None or resolved_info.context_window <= 0:
        return None
    effort: str | None = reasoning_effort if reasoning_effort is not None else profile.reasoning_effort
    thinking_budget: int | None = resolve_thinking_budget(engine, gateway_name, model, effort)
    return resolved_info.context_window, resolve_max_tokens(profile, resolved_info, thinking_budget=thinking_budget)


def resolve_compaction_budget(
    engine: "AgentEngine",
    profile: Profile,
    gateway_name: str,
    model: str,
    *,
    model_info: ModelInfo | None = None,
    reasoning_effort: str | None = None,
) -> CompactionBudget | None:
    """按 Profile.compaction_ratio 与目标模型上下文窗口计算安全压缩预算。"""
    if profile.compaction_ratio is None:
        return None
    window_spec = _resolve_window(engine, profile, gateway_name, model, model_info=model_info, reasoning_effort=reasoning_effort)
    return compute_compaction_budget(window_spec[0], window_spec[1], threshold_ratio=profile.compaction_ratio) if window_spec else None


def resolve_summary_budget(
    engine: "AgentEngine",
    profile: Profile,
    gateway_name: str,
    model: str,
    *,
    model_info: ModelInfo | None = None,
    reasoning_effort: str | None = None,
) -> int | None:
    """返回目标模型单次摘要请求可安全承载的输入 Token 预算；未知窗口返回 None。"""
    window_spec = _resolve_window(engine, profile, gateway_name, model, model_info=model_info, reasoning_effort=reasoning_effort)
    if window_spec is None:
        return None
    usable: int = window_spec[0] - max(0, window_spec[1])
    return usable if usable > 0 else None


def count_prunable_results(messages: Sequence[Message], start: int, end: int) -> int:
    """无拷贝统计区间 `[start, end)` 中满足文本剪枝条件的超长工具结果条数。"""
    upper: int = min(end, len(messages))
    if upper <= start:
        return 0
    return sum(1 for idx in range(max(0, start), upper) for result in messages[idx].tool_results if len(result.content) > PRUNE_THRESHOLD_CHARS)


def count_prunable_attachments(messages: Sequence[Message], start: int, end: int) -> int:
    """无拷贝统计区间 `[start, end)` 中携带工具附件的 ToolResult 条数。"""
    upper: int = min(end, len(messages))
    if upper <= start:
        return 0
    return sum(1 for idx in range(max(0, start), upper) for result in messages[idx].tool_results if result.attachments)


def select_attachment_cutoff(
    messages: Sequence[Message],
    *,
    offset: int = 1,
    end: int | None = None,
    keep_turns: int = 1,
    keep_recent_images: int = KEEP_RECENT_IMAGES,
) -> int:
    """单次逆扫计算历史工具附件剥离水位：保留近期用户轮次与最近 N 条含附件工具消息。"""
    upper: int = len(messages) if end is None else min(end, len(messages))
    if offset < 1 or upper <= offset:
        return max(0, offset)

    turns_to_keep: int = max(1, keep_turns)
    turn_cutoff, turn_found, user_turns = offset, False, 0
    image_cutoff: int = upper if keep_recent_images <= 0 else offset
    image_found: bool = keep_recent_images <= 0
    image_count: int = 0

    for idx in range(upper - 1, offset - 1, -1):
        msg: Message = messages[idx]
        if not turn_found and has_user_input(msg):
            user_turns += 1
            if user_turns >= turns_to_keep:
                turn_cutoff, turn_found = idx, True

        if not image_found and msg.tool_results and any(result.attachments for result in msg.tool_results):
            image_count += 1
            if image_count == keep_recent_images:
                image_cutoff = idx
            elif image_count > keep_recent_images:
                image_found = True

        if turn_found and image_found:
            break

    # 仅当含附件工具消息总数超过保留上限时，image_cutoff 才启用，否则退回 offset
    if keep_recent_images > 0 and image_count <= keep_recent_images:
        image_cutoff = offset
    return max(turn_cutoff, image_cutoff)


def select_text_cutoff(
    messages: Sequence[Message],
    *,
    offset: int = 1,
    end: int | None = None,
    keep_recent_tools: int = 0,
) -> int:
    """计算超长工具文本剪枝水位，按需保护最近 N 条工具结果消息不被立即剪枝。"""
    upper: int = len(messages) if end is None else min(end, len(messages))
    if offset < 1 or upper <= offset:
        return max(0, offset)
    if keep_recent_tools <= 0:
        return upper

    seen: int = 0
    for idx in range(upper - 1, offset - 1, -1):
        if messages[idx].tool_results:
            seen += 1
            if seen == keep_recent_tools:
                return idx
    return offset


def advance_prune_watermarks(
    messages: Sequence[Message],
    *,
    offset: int,
    prune_until: int,
    text_watermark: int,
    attachment_watermark: int,
    keep_turns: int,
    keep_recent_tools: int = 0,
    keep_recent_images: int = KEEP_RECENT_IMAGES,
) -> tuple[int, int, int]:
    """推进出站文本剪枝与历史工具附件剥离水位，返回 `(新文本水位, 新附件水位, 新增处理条数)`。"""
    end: int = min(prune_until, len(messages))
    text_cutoff: int = select_text_cutoff(messages, offset=offset, end=end, keep_recent_tools=keep_recent_tools)
    text_pruned: int = count_prunable_results(messages, max(offset, text_watermark), text_cutoff)
    next_text: int = max(text_watermark, text_cutoff) if text_pruned > 0 else text_watermark

    attachment_cutoff: int = select_attachment_cutoff(
        messages, offset=offset, end=end, keep_turns=max(1, keep_turns), keep_recent_images=keep_recent_images
    )
    attachments_pruned: int = count_prunable_attachments(messages, max(offset, attachment_watermark), attachment_cutoff)
    next_attachment: int = max(attachment_watermark, attachment_cutoff) if attachments_pruned > 0 else attachment_watermark

    return next_text, next_attachment, text_pruned + attachments_pruned


def estimate_message_tokens(message: Message) -> int:
    """估算单条消息的 Token 占用（含轻量消息封包与工具附件开销）。"""
    total: int = 4  # 单条消息的基础角色/封包开销估算
    if message.content:
        total += estimate_tokens(message.content)
    if message.thinking:
        total += estimate_tokens(message.thinking)

    for item in message.reasoning:
        text: Any = item.get("text") or item.get("summary") or ""
        total += estimate_tokens(text) if isinstance(text, str) and text else 64  # 无明文的加密/签名推理块按 64 token 估算

    for tool_call in message.tool_calls:
        raw_args: str = tool_call.raw_arguments or canonical_json(tool_call.arguments)
        total += estimate_tokens(tool_call.name) + estimate_tokens(raw_args) + 8  # 单次工具调用包装开销

    for result in message.tool_results:
        total += estimate_tokens(result.name) + estimate_tokens(result.content) + 6  # 单条工具结果包装开销
        if result.attachments:
            total += ATTACHMENT_ESTIMATE_TOKENS * len(result.attachments)

    if message.attachments:
        total += 256 * len(message.attachments)  # 普通用户消息附件的轻量固定 token 估算
    return total


def estimate_request_tokens(messages: Sequence[Message], tool_schemas: Sequence[ToolSchema] = ()) -> int:
    """估算完整请求（消息列表与可见工具 Schema）的总 Token 占用。"""
    total: int = sum(estimate_message_tokens(msg) for msg in messages)
    for schema in tool_schemas:
        total += estimate_tokens(schema.name) + estimate_tokens(schema.description) + estimate_tokens(canonical_json(schema.parameters)) + 8
    return total


def compute_compaction_budget(
    context_window: int,
    reserved_output: int,
    *,
    threshold_ratio: float,
    max_headroom_tokens: int = MAX_HEADROOM_TOKENS,
    retain_ratio: float = DEFAULT_RETAIN_RATIO,
) -> CompactionBudget | None:
    """按窗口安全公式计算主动压缩预算；窗口未知或不满足 0 < T < W 护栏时返回 None。"""
    if context_window <= 0:
        return None
    if not math.isfinite(threshold_ratio) or not 0.0 < threshold_ratio <= 1.0:
        return None
    if not math.isfinite(retain_ratio) or not 0.0 <= retain_ratio < 1.0:
        return None

    reserved: int = max(0, reserved_output)
    message_budget: int = context_window - reserved
    if message_budget <= 0:
        return None

    headroom: int = min(max(0, max_headroom_tokens), context_window // 4)  # 安全余量不超过总窗口的 1/4
    threshold: int = math.floor(min(context_window * threshold_ratio, message_budget - headroom))  # 兼顾比例阈值与硬余量上限
    if not 0 < threshold < context_window:
        return None

    retain_tokens: int = min(math.floor(message_budget * retain_ratio), max(0, threshold - 1))  # 尾部保留须严格低于触发阈值以保证净缩减
    return CompactionBudget(
        context_window=context_window,
        reserved_output=reserved,
        headroom=headroom,
        threshold=threshold,
        retain_tokens=retain_tokens,
    )


def _prune_result_text(content: str) -> str | None:
    """对单条超长工具结果执行头尾保留剪枝；未超阈值或剪枝无净缩减时返回 None。"""
    if len(content) <= PRUNE_THRESHOLD_CHARS:
        return None
    pruned: str = f"{content[:PRUNE_HEAD_CHARS]}{PRUNE_MARKER}{content[-PRUNE_TAIL_CHARS:]}"
    return pruned if len(pruned) < len(content) else None


def _format_attachment_note(attachments: Sequence[Attachment]) -> str:
    """生成剥离历史工具附件后的简短占位说明。"""
    names: list[str] = [att.name or (Path(att.path).name if att.path else "") or att.kind.value for att in attachments]
    return f"{PRUNE_ATTACHMENT_MARKER}: {len(attachments)} ({', '.join(names)}) ...]"


def prune_tool_results(message: Message, *, prune_text: bool = True, strip_attachments: bool = False) -> Message:
    """对单条消息内的超长工具输出或历史工具附件执行非破坏式剪枝拷贝，无变化时返回原对象。"""
    if not message.tool_results:
        return message

    updated_results: list[ToolResult] | None = None  # 延迟拷贝：仅在首条结果真正被剪枝时才分配新列表
    for idx, result in enumerate(message.tool_results):
        pruned_text: str | None = _prune_result_text(result.content) if prune_text else None
        drop_attachments: bool = strip_attachments and bool(result.attachments)
        if pruned_text is None and not drop_attachments:
            if updated_results is not None:
                updated_results.append(result.model_copy(deep=True))
            continue

        if updated_results is None:
            updated_results = [item.model_copy(deep=True) for item in message.tool_results[:idx]]

        new_content: str = result.content if pruned_text is None else pruned_text
        updates: dict[str, Any] = {}
        if drop_attachments:
            note: str = _format_attachment_note(result.attachments)
            new_content = f"{new_content}\n\n{note}" if new_content else note
            updates["attachments"] = []
        if new_content != result.content:
            updates["content"] = new_content
        updated_results.append(result.model_copy(update=updates, deep=True))

    if updated_results is None:
        return message
    return message.model_copy(update={"tool_results": updated_results}, deep=True)


def _compute_cut_boundaries(messages: Sequence[Message], offset: int) -> list[bool]:
    """标记从 offset 起可安全切分的后边界：无未闭合 tool_calls，且下一条非 tool_results 或内部续写提示。"""
    pending: list[str] = []
    total: int = len(messages)
    cuttable: list[bool] = [False] * total

    for idx in range(offset, total):
        msg: Message = messages[idx]
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            pending.extend(tool_call.id for tool_call in msg.tool_calls)
        elif msg.role == Role.USER and msg.tool_results:
            for result in msg.tool_results:
                if result.id in pending:
                    pending.remove(result.id)

        # 仅当无待闭合调用且下一条不属于同一轮工具结果或自动续写时，才可在此截断
        next_has_results: bool = idx + 1 < total and bool(messages[idx + 1].tool_results)
        next_is_continuation: bool = idx + 1 < total and is_continuation_message(messages[idx + 1])
        cuttable[idx] = not pending and not next_has_results and not next_is_continuation

    return cuttable


def _find_round_tail(messages: Sequence[Message], *, offset: int) -> int:
    """逆向定位活动窗口内末尾最近一个助手步的起始下标，保护当前最新步。"""
    if offset < 1 or offset >= len(messages):
        return len(messages)
    for idx in range(len(messages) - 1, offset - 1, -1):
        if messages[idx].role == Role.ASSISTANT:
            return idx
    return offset


def select_round_cutoff(
    messages: Sequence[Message],
    *,
    offset: int,
    retain_tokens: int,
    max_preserve_start: int | None = None,
) -> tuple[list[Message], int] | None:
    """
    在当前活跃轮内部选取工具配对平衡的早期步压缩切点。

    按 `retain_tokens` 保留近期尾部并始终保护当前最新未响应步（至少最后 1 个助手步）与可选上界
    `max_preserve_start`（如保护近期轮中转向输入），且仅当待压缩切片包含至少一条已完成助手步时
    返回 `(messages_to_compact, preserve_start)`，避免空压单条用户输入。
    """
    tail_upper: int = _find_round_tail(messages, offset=offset)
    if max_preserve_start is not None:
        tail_upper = min(tail_upper, max_preserve_start)
    if tail_upper <= offset:
        return None

    cutoff = select_compaction_cutoff(messages, offset=offset, retain_tokens=retain_tokens, max_preserve_start=tail_upper)
    if cutoff is None:
        return None
    compacted, preserve_start = cutoff
    if not any(msg.role == Role.ASSISTANT for msg in compacted):
        return None
    return compacted, preserve_start


def select_compaction_cutoff(
    messages: Sequence[Message],
    *,
    offset: int,
    keep_turns: int | None = None,
    retain_tokens: int | None = None,
    max_preserve_start: int | None = None,
) -> tuple[list[Message], int] | None:
    """
    在活动历史 `[offset:]` 中选出工具配对完全平衡的最大可压缩边界。

    支持按最近用户轮数（`keep_turns`）或按尾部保留估算 Token 数（`retain_tokens`）定位切点，
    通过 `max_preserve_start` 硬性保护当前活跃轮次，并向前对齐至最近的安全切分边界。
    返回 `(待压缩消息切片, 保留区间起点 preserve_start)`；无可合法压缩区间时返回 None。
    """
    total: int = len(messages)
    upper_bound: int = total if max_preserve_start is None else min(total, max_preserve_start)
    if offset < 1 or upper_bound <= offset:
        return None

    # 先按 Token 保留预算或用户轮数确定理想的保留起点
    preserve_start: int | None = None
    if retain_tokens is not None:
        if retain_tokens > 0:
            accumulated, keep_from = 0, total
            for idx in range(total - 1, offset - 1, -1):
                accumulated += estimate_message_tokens(messages[idx])
                keep_from = idx
                if accumulated >= retain_tokens:
                    break
            preserve_start = min(keep_from, upper_bound)
        else:
            preserve_start = total - 1 if max_preserve_start is None and has_user_input(messages[-1]) else upper_bound  # 0 预算时仍保护末尾待响应的用户输入

    else:
        turns_to_keep: int = max(1, keep_turns or 1)
        user_turns: int = 0
        for idx in range(total - 1, 0, -1):
            if has_user_input(messages[idx]):
                user_turns += 1
                if user_turns >= turns_to_keep:
                    preserve_start = min(idx, upper_bound)
                    break

    if preserve_start is None or preserve_start <= offset:
        return None

    # 向前对齐至最近的工具配对平衡边界，避免拆断 tool_calls / tool_results
    cuttable: list[bool] = _compute_cut_boundaries(messages, offset)
    candidate_end: int = preserve_start - 1
    while candidate_end >= offset and not cuttable[candidate_end]:
        candidate_end -= 1

    if candidate_end < offset:
        return None
    final_start: int = candidate_end + 1
    return list(messages[offset:final_start]), final_start


def split_summary_chunks(messages: Sequence[Message], *, max_chunk_tokens: int) -> list[list[Message]]:
    """按单次摘要输入预算与工具配对平衡边界将待压缩历史切分为一批或多批滚动摘要切片。"""
    if not messages:
        return []
    if max_chunk_tokens <= 0:
        return [list(messages)]

    tokens: list[int] = [estimate_message_tokens(msg) for msg in messages]
    if sum(tokens) <= max_chunk_tokens:
        return [list(messages)]

    cuttable: list[bool] = _compute_cut_boundaries(messages, 0)
    chunks: list[list[Message]] = []
    start: int = 0
    total: int = len(messages)

    while start < total:
        # 优先取预算内最靠后的平衡切点；若最小平衡单元已超预算，则推进至首个平衡点保证收敛
        accumulated: int = 0
        fit_end: int | None = None
        first_balanced: int | None = None

        for idx in range(start, total):
            accumulated += tokens[idx]
            if cuttable[idx]:
                if first_balanced is None:
                    first_balanced = idx
                if accumulated <= max_chunk_tokens:
                    fit_end = idx
            if accumulated > max_chunk_tokens and first_balanced is not None:
                break

        end: int = fit_end if fit_end is not None else (first_balanced if first_balanced is not None else total - 1)
        chunks.append(list(messages[start : end + 1]))
        start = end + 1

    return chunks


def _extract_status_code(exc: BaseException) -> int | None:
    """提取 SDK 异常或其 response 对象上的 HTTP 错误状态码（忽略 2xx/3xx 运输层状态）。"""
    resp: Any = getattr(exc, "response", None)
    meta: Any = resp.get("ResponseMetadata") if isinstance(resp, dict) else None
    return next((c for c in (getattr(exc, "status_code", None), getattr(exc, "code", None), meta.get("HTTPStatusCode") if isinstance(meta, dict) else None, getattr(resp, "status_code", None)) if isinstance(c, int) and not isinstance(c, bool) and 400 <= c <= 599), None)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """沿 __cause__ 与 __context__ 收集无环异常链（__cause__ 优先，并覆盖 __context__）。"""
    chain: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        if id(current := stack.pop()) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        stack.extend(nxt for nxt in (current.__context__, current.__cause__) if nxt is not None and id(nxt) not in seen)
    return chain


def _iter_exception_records(exc: BaseException) -> list[tuple[BaseException, int | None, str, set[str]]]:
    """沿异常链一次性收集异常对象、HTTP 错误码、文本载荷（含已缓存响应体）与结构化错误码。"""
    records: list[tuple[BaseException, int | None, str, set[str]]] = []
    for current in _iter_exception_chain(exc):
        codes: set[str] = {v.strip().lower() for a in ("code", "error_code", "type", "status") if isinstance(v := getattr(current, a, None), str) and v.strip()}
        parts: list[str] = [str(current), *codes, *(v for v in (getattr(current, "message", None),) if isinstance(v, str) and v)]
        resp: Any = getattr(current, "response", None)
        for payload in (getattr(current, "body", None), getattr(current, "details", None), resp):
            if isinstance(payload, dict):
                parts.append(canonical_json(payload))
                codes.update(v.strip().lower() for obj in (payload, payload.get("error"), payload.get("Error")) if isinstance(obj, dict) for k in ("code", "Code", "type", "status") if isinstance(v := obj.get(k), str) and v.strip())
            elif isinstance(payload, str) and payload:
                parts.append(payload)
        if isinstance(raw_bytes := getattr(resp, "_content", None), (bytes, bytearray)) and raw_bytes:
            parts.append(raw_bytes[:4096].decode("utf-8", errors="replace"))
        records.append((current, _extract_status_code(current), " ".join(p for p in parts if p), codes))
    return records


def is_context_overflow_error(exc: BaseException) -> bool:
    """判断异常是否为各厂商 API 可识别的上下文窗口溢出错误（优先排除 429 与速率限制）。"""
    records = _iter_exception_records(exc)
    if any(code == 429 or (text and _RATE_LIMIT_PATTERN.search(text)) for _, code, text, _ in records):
        return False
    return any(text and any(pattern.search(text) for pattern in _CONTEXT_OVERFLOW_PATTERNS) for _, _, text, _ in records)


def is_transient_error(exc: BaseException) -> bool:
    """判断异常是否为可重试的瞬态 LLM/网络故障（排除溢出、非重试 4xx、TLS/证书与永久配额耗尽）。"""
    if not isinstance(exc, Exception) or is_context_overflow_error(exc):
        return False
    retryable: bool = False
    for current, status_code, text, codes in _iter_exception_records(exc):
        mro_names: tuple[str, ...] = tuple(cls.__name__ for cls in type(current).__mro__)
        if isinstance(current, ssl.SSLError) or "SSLError" in mro_names or (codes & _NON_RETRYABLE_ERROR_CODES) or (text and _NON_RETRYABLE_ERROR_PATTERN.search(text)):
            return False
        if status_code is not None and status_code not in (408, 429) and not 500 <= status_code <= 599:
            return False
        if status_code is not None or (codes & _TRANSIENT_ERROR_CODES) or isinstance(current, (TimeoutError, ConnectionError)) or any(n in _TRANSIENT_EXC_NAMES for n in mro_names):
            retryable = True
    return retryable


def parse_retry_after(exc: BaseException, *, max_delay: float = MAX_RETRY_DELAY) -> float | None:
    """从异常链提取并解析 HTTP `Retry-After` 头（支持秒数与 HTTP-date），非法值忽略并按上限封顶。"""
    cap: float = min(MAX_RETRY_DELAY, max(0.0, max_delay)) if math.isfinite(max_delay) else MAX_RETRY_DELAY
    for cur in _iter_exception_chain(exc):
        resp: Any = getattr(cur, "response", None)
        meta: Any = resp.get("ResponseMetadata") if isinstance(resp, dict) else None
        for hdrs in (h for h in (getattr(resp, "headers", None), meta.get("HTTPHeaders") if isinstance(meta, dict) else None, getattr(cur, "headers", None)) if isinstance(h, Mapping)):
            if not (raw := next((s for k, v in hdrs.items() if isinstance(k, str) and k.lower() == "retry-after" and v is not None and not isinstance(v, bool) and (s := str(v).strip())), "")):
                continue
            if _RETRY_AFTER_NUM_RE.fullmatch(raw):
                return min(float(raw), cap)
            try:
                dt: datetime = parsedate_to_datetime(raw)
                return min(max(0.0, ((dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt) - datetime.now(UTC)).total_seconds()), cap)
            except (TypeError, ValueError, OverflowError):
                continue
    return None


def compute_retry_delay(attempt: int, exc: BaseException, *, base_delay: float = RETRY_BASE_DELAY, max_delay: float = MAX_RETRY_DELAY) -> float:
    """计算瞬态重试退避延迟：优先采用合法 `Retry-After`，否则按指数退避加抖动并封顶。"""
    cap: float = min(MAX_RETRY_DELAY, max(0.0, max_delay)) if math.isfinite(max_delay) else MAX_RETRY_DELAY
    if (retry_after := parse_retry_after(exc, max_delay=cap)) is not None:
        return retry_after
    base: float = max(0.0, base_delay) if math.isfinite(base_delay) else RETRY_BASE_DELAY
    return min(base * (2 ** min(max(0, attempt - 1), 16)) * (0.75 + 0.5 * random.random()), cap)
