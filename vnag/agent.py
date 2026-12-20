"""任务智能体（TaskAgent）ReAct 流式编排器与子智能体工具（AgentTool）。"""

from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import contextvars
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .object import (
    Session, Profile, Delta, Request, Response, Message,
    Usage, ToolCall, ToolError, ToolResult, ToolSchema, Attachment
)
from .constant import Role, FinishReason, DeltaEvent
from .gateway import sanitize_diagnostic
from .local import is_async_callable
from .tools._compaction import (
    CompactionBudget,
    build_plaintext_messages,
    canonical_json,
    count_prunable_tool_results,
    estimate_request_tokens,
    has_user_input,
    is_context_overflow_error,
    prune_message_tool_results,
    resolve_compaction_budget,
    resolve_summary_input_budget,
    select_compaction_cutoff,
    split_messages_for_summary,
    validate_fork_prefix,
)
from .tools.spill import resolve_session_spill_dir, use_spill_dir
from .tools.subagent_tools import (
    DEFAULT_MAX_SUBAGENT_DEPTH,
    SUBAGENT_TOOL_NAME,
    SubagentContext,
    get_active_subagent_context,
    use_subagent_context,
    validate_subagent_tool_call,
)
from .utility import get_session_dir, write_json_atomic
from .tracer import LogTracer, remove_file_sink

if TYPE_CHECKING:
    from .engine import AgentEngine


type ToolApproveCallback = Callable[[ToolCall], bool]

MAX_TOOL_CONCURRENCY: int = 8
REPEAT_CALL_THRESHOLDS: tuple[int, ...] = (3, 5, 8)
_REPEAT_PREVIEW_CHARS: int = 500


@dataclass
class StepResult:
    """单次 LLM 调用的收集结果（ReAct 循环中的一个 step）"""
    id: str = ""
    content: str = ""
    thinking: str = ""
    reasoning: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: FinishReason | None = None
    source_gateway: str = ""
    source_model: str = ""
    history_epoch: int = 0


@dataclass
class _PendingToolBatch:
    """已入历史、等待结算闭合的单轮工具调用批次。"""

    calls: list[ToolCall]
    results: list[ToolResult | None] = field(init=False)
    in_flight_indices: set[int] = field(default_factory=set, init=False)
    traced_end_indices: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        """按待执行工具数量初始化结果占位槽。"""
        self.results = [None] * len(self.calls)


# 构建总结请求的提示词
TITLE_PROMPT: str = """
请根据以上对话内容，生成一个简洁的标题来概括这次会话的主题。

要求：
1. 标题应该准确反映对话的核心内容和主要议题
2. 标题长度不超过{max_length}个字
3. 使用简洁、专业、易懂的语言
4. 直接返回标题文本，不需要引号、标点或额外说明
5. 如果对话涉及多个话题，提取最主要的主题
"""

COMPACTION_MAX_TOKENS: int = 1024
COMPACTION_PROMPT: str = f"""
请将以上对话压缩为一段供后续继续对话使用的上下文摘要。

要求：
1. 保留用户目标、已确认事实、重要结论、未完成事项和关键约束。
2. 记录重要的文件名、工具结果结论、术语或实体名称。
3. 忽略寒暄、重复表达和冗长工具输出细节。
4. 使用简洁、连续的中文表述，直接返回摘要正文，不要附加说明。
5. 必须在不超过{COMPACTION_MAX_TOKENS}个 token 的输出预算内完整写完摘要，不要输出半句或未完成列表。
"""

SUMMARY_PREFIX: str = "[vnag:session_summary]"


def _add_usage(target: Usage, incoming: Usage) -> None:
    """将单次增量用量累加到聚合 Usage 对象。"""
    target.input_tokens += incoming.input_tokens
    target.output_tokens += incoming.output_tokens
    target.cache_read_tokens += incoming.cache_read_tokens
    target.cache_write_tokens += incoming.cache_write_tokens


def _build_repeat_reminder(tool_name: str, count: int, canonical_args: str) -> str:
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


class TaskAgent:
    """标准的、可直接使用的任务智能体。"""

    def __init__(
        self,
        engine: "AgentEngine",
        profile: Profile,
        session: Session,
        save: bool = False,
        *,
        approve: ToolApproveCallback | None = None,
    ) -> None:
        """构造函数，可选通过 approve 绑定工具调用前的同步审批单回调。"""
        if approve is not None:
            if not callable(approve):
                raise TypeError(f"approve 必须为可调用对象或 None，实际为 {type(approve).__name__}")
            if is_async_callable(approve):
                raise TypeError("approve 仅支持同步可调用对象，不支持 async 协程或异步生成器")

        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.session: Session = session
        self.save: bool = save
        self.approve: ToolApproveCallback | None = approve
        self.tracer: LogTracer = LogTracer(
            session_id=self.session.id,
            profile_name=self.profile.name,
            log_dir=getattr(engine, "log_dir", None),
        )
        self.current_step: StepResult | None = None
        self.aborted: bool = False
        self._cancel_event: threading.Event = threading.Event()
        self.round_prompt: str = ""
        self.round_attachments: list[Attachment] = []
        self.round_start: int = 0
        self._pruned_until_index: int = 0

        self._ensure_system_message()
        self._normalize_offset()
        self._init_round()

    def _has_user_input(self, msg: Message) -> bool:
        """判断消息是否构成有效的用户输入轮次。"""
        return has_user_input(msg)

    def _init_round(self) -> None:
        """从已有消息推导最后一轮的轮次状态"""
        for i in range(len(self.session.messages) - 1, -1, -1):
            msg: Message = self.session.messages[i]
            if msg.role == Role.SYSTEM:
                break
            if self._has_user_input(msg):
                self.round_prompt = msg.content
                self.round_attachments = msg.attachments
                self.round_start = i
                return

        self.round_prompt = ""
        self.round_attachments = []
        self.round_start = len(self.session.messages)

    def _ensure_system_message(self) -> None:
        """确保会话首条消息始终为 system"""
        if self.session.messages and self.session.messages[0].role == Role.SYSTEM:
            return

        system_content: str = self.profile.prompt

        # 如果启用了技能，追加 Level 1 技能目录
        if self.profile.use_skills:
            skill_catalog: str = self.engine.get_skill_catalog()
            if skill_catalog:
                system_content += "\n\n" + skill_catalog

        system_message: Message = Message(
            role=Role.SYSTEM,
            content=system_content
        )

        if self.session.messages:
            self.session.messages.insert(0, system_message)
        else:
            self.session.messages.append(system_message)

        self._save_session()

    def _normalize_offset(self) -> None:
        """规范化摘要偏移量，避免请求窗口越界"""
        # 会话首条始终为 system，因此 offset 至少应跳过它
        min_offset: int = 1

        # 没有摘要时，不需要跳过任何普通消息，直接回到首条普通消息边界
        if not self.session.summary:
            self.session.offset = min_offset
            return

        # 已有摘要时，offset 不能小于最小边界，也不能超过当前消息列表长度
        self.session.offset = min(
            max(self.session.offset, min_offset),
            len(self.session.messages),
        )

    def _get_session_dir(self) -> Path:
        """返回当前智能体关联的会话存储目录。"""
        session_dir: Path | None = getattr(self.engine, "session_dir", None)
        if session_dir is not None:
            return session_dir
        return get_session_dir()

    def _save_session(self) -> None:
        """原子保存会话状态到文件。"""
        if not self.save:
            return

        session_dir: Path = self._get_session_dir()
        file_path: Path = session_dir.joinpath(f"{self.session.id}.json")
        write_json_atomic(file_path, self.session.model_dump())

    def _merge_reasoning(self, collected: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> None:
        """将增量 reasoning 数据合并到已收集列表中（按 index 拼接字符串字段）"""
        for new_item in incoming:
            if "index" not in new_item:
                collected.append(new_item)
                continue

            existing_item = next(
                (item for item in collected if item.get("index") == new_item["index"]), None
            )
            if existing_item:
                for key, value in new_item.items():
                    if key in ("text", "data", "summary") and isinstance(value, str):
                        existing_item[key] = existing_item.get(key, "") + value
                    else:
                        existing_item[key] = value
            else:
                collected.append(new_item)

    def _get_last_input_tokens(self) -> int:
        """返回最近一次模型请求的总输入 token 数（含缓存读写）。"""
        for message in reversed(self.session.messages):
            if message.role == Role.ASSISTANT:
                return message.usage.total_input_tokens
        return 0

    def _current_gateway_id(self) -> str:
        """返回当前会话生效网关在引擎注册表中的标识名称。"""
        if self.session.gateway_name:
            return self.session.gateway_name

        default_name: object = getattr(self.engine, "default_gateway_name", "")
        if isinstance(default_name, str) and default_name:
            return default_name

        gateway: object = getattr(self.engine, "gateway", None)
        if gateway is None:
            return ""
        return str(getattr(gateway, "gateway_name", "") or getattr(gateway, "default_name", ""))

    def _stream_request(self, request: Request, gateway_name: str = "") -> Generator[Delta]:
        """按会话网关路由流式请求；未绑定时保持单参数引擎调用以兼容轻量桩。"""
        if gateway_name:
            return self.engine.stream(request, gateway_name=gateway_name)
        return self.engine.stream(request)

    def _resolve_reasoning_effort(self) -> str | None:
        """按 session > profile > 网关默认（None）优先级解析推理强度。"""
        return self.session.reasoning_effort or self.profile.reasoning_effort or None

    def _can_replay_reasoning(self, msg: Message, current_gateway: str, current_model: str) -> bool:
        """判断历史 assistant 消息的原生推理块与思考文本是否可安全回放。"""
        if msg.history_epoch != self.session.history_epoch:
            return False
        if msg.source_gateway and current_gateway and msg.source_gateway != current_gateway:
            return False
        if msg.source_model and current_model and msg.source_model != current_model:
            return False
        return True

    def _project_messages_for_request(
        self,
        messages: list[Message],
        *,
        prune_until: int = 0,
        start_index: int = 0,
    ) -> list[Message]:
        """对出站消息执行跨模型/跨 epoch 推理降级与 Stage 1 剪枝投影（不改写持久化历史）。"""
        current_gateway: str = self._current_gateway_id()
        current_model: str = self.session.model
        projected: list[Message] = []

        for session_idx, msg in enumerate(messages, start=start_index):
            candidate: Message = msg
            if (
                candidate.role == Role.ASSISTANT
                and (candidate.reasoning or candidate.thinking)
                and not self._can_replay_reasoning(candidate, current_gateway, current_model)
            ):
                candidate = candidate.model_copy(update={"thinking": "", "reasoning": []}, deep=True)
            elif prune_until > 0 and candidate.tool_results and session_idx < prune_until:
                candidate = prune_message_tool_results(candidate)
            projected.append(candidate)

        return projected

    def _get_request_messages(self) -> list[Message]:
        """构造发送给模型的请求消息（含摘要窗口、安全降级与 Stage 1 剪枝投影）。"""
        messages: list[Message] = self.session.messages
        if not self.session.summary:
            return self._project_messages_for_request(
                messages,
                prune_until=self._pruned_until_index,
                start_index=0,
            )

        self._normalize_offset()
        summary_msg: Message = Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{self.session.summary}")
        projected_tail: list[Message] = self._project_messages_for_request(
            messages[self.session.offset:],
            prune_until=self._pruned_until_index,
            start_index=self.session.offset,
        )
        return [messages[0], summary_msg, *projected_tail]

    def _build_plaintext_messages(self, messages: list[Message]) -> list[Message]:
        """构造仅含纯文本上下文的消息列表，供标题/摘要等派生请求使用。"""
        return build_plaintext_messages(messages)

    def _get_compaction_target(
        self,
        *,
        retain_tokens: int | None = None,
        max_preserve_start: int | None = None,
    ) -> tuple[list[Message], int] | None:
        """返回工具配对平衡的可压缩旧消息切片及保留区间起点。"""
        self._normalize_offset()
        return select_compaction_cutoff(
            self.session.messages,
            offset=self.session.offset,
            keep_turns=max(1, self.profile.compaction_turns),
            retain_tokens=retain_tokens,
            max_preserve_start=max_preserve_start,
        )

    def _apply_stage1_prune(self, prune_until: int) -> int:
        """推进 Stage 1 出站剪枝水位（不改写持久化历史），返回本次新增剪枝条数。"""
        self._normalize_offset()
        start: int = max(self.session.offset, self._pruned_until_index)
        end: int = min(prune_until, len(self.session.messages))
        newly_pruned: int = count_prunable_tool_results(self.session.messages, start, end)
        if newly_pruned > 0:
            self._pruned_until_index = end
        return newly_pruned

    def _request_text(self, request: Request) -> str:
        """聚合流式响应中的纯文本内容。"""
        parts: list[str] = [
            delta.content
            for delta in self._stream_request(request, self.session.gateway_name)
            if delta.content
        ]
        return "".join(parts).strip()

    def _generate_summary(
        self,
        messages_to_compact: list[Message],
        *,
        previous_summary: str | None = None,
    ) -> str:
        """为待压缩的旧消息生成滚动摘要"""
        summary_messages: list[Message] = [self.session.messages[0]]
        prior: str = self.session.summary if previous_summary is None else previous_summary
        if prior:
            summary_messages.append(
                Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{prior}")
            )
        summary_messages.extend(messages_to_compact)
        summary_messages.append(Message(role=Role.USER, content=COMPACTION_PROMPT))

        request: Request = Request(
            model=self.session.model,
            messages=self._build_plaintext_messages(summary_messages),
            tool_schemas=[],
            temperature=1.0,
            max_tokens=self.profile.max_tokens,
            reasoning_effort=self._resolve_reasoning_effort(),
        )
        return self._request_text(request)

    def _run_stage2_summary(
        self,
        messages_to_compact: list[Message],
        preserve_start: int,
    ) -> tuple[bool, str | None]:
        """执行 Stage 2 纯文本滚动摘要（已知窗口超限时按平衡边界分批）并写回会话；失败返回告警。"""
        summary_input: list[Message] = [prune_message_tool_results(m) for m in messages_to_compact]
        input_budget: int | None = resolve_summary_input_budget(
            self.engine, self.profile, self.session.gateway_name, self.session.model
        )
        rolling_summary: str = self.session.summary
        chunks: list[list[Message]] = [summary_input]

        if input_budget is not None:
            overhead_msgs: list[Message] = [
                self.session.messages[0],
                Message(role=Role.USER, content=COMPACTION_PROMPT),
            ]
            if rolling_summary:
                overhead_msgs.append(
                    Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{rolling_summary}")
                )
            chunk_budget: int = max(
                1, input_budget - estimate_request_tokens(overhead_msgs) - COMPACTION_MAX_TOKENS
            )
            chunks = split_messages_for_summary(summary_input, max_chunk_tokens=chunk_budget)

        try:
            for chunk in chunks:
                rolling_summary = self._generate_summary(chunk, previous_summary=rolling_summary)
                if not rolling_summary:
                    return False, "上下文压缩摘要返回空内容，已跳过压缩"
        except Exception as exc:
            return False, sanitize_diagnostic(f"上下文压缩摘要生成失败: {type(exc).__name__}: {exc}")

        self.session.summary = rolling_summary
        self.session.offset = preserve_start
        self.session.history_epoch += 1
        if self._pruned_until_index <= preserve_start:
            self._pruned_until_index = 0
        self._save_session()
        return True, None

    def _active_round_upper_bound(self) -> int | None:
        """返回当前活跃轮次的保护上界，防止压缩吞掉本轮用户输入与在途工具链。"""
        return self.round_start if 1 <= self.round_start < len(self.session.messages) else None

    def _maybe_compact_session(self, tool_schemas: list[ToolSchema] | None = None) -> str | None:
        """在新用户轮次开始前按窗口预算或固定阈值执行两级压缩，摘要失败返回告警文本。"""
        budget: CompactionBudget | None = resolve_compaction_budget(
            self.engine, self.profile, self.session.gateway_name, self.session.model
        )
        fixed_threshold: int = self.profile.compaction_threshold
        if budget is None and fixed_threshold <= 0:
            return None

        last_input_tokens: int = self._get_last_input_tokens()
        schemas: list[ToolSchema] = tool_schemas if tool_schemas is not None else []
        if budget is None and last_input_tokens <= fixed_threshold:
            return None

        estimated_before: int = estimate_request_tokens(self._get_request_messages(), schemas)
        effective_threshold: int = (
            min(budget.threshold, fixed_threshold) if fixed_threshold > 0 else budget.threshold
        ) if budget is not None else fixed_threshold
        if budget is not None and max(last_input_tokens, estimated_before) < effective_threshold:
            return None

        # Stage 1：在出站投影层剪枝超长旧工具输出，降压后达标则跳过 LLM 摘要
        if self._apply_stage1_prune(len(self.session.messages)) > 0:
            estimated_after: int = estimate_request_tokens(self._get_request_messages(), schemas)
            adjusted_last: int = max(0, last_input_tokens - max(0, estimated_before - estimated_after))
            relieved: bool = (
                max(adjusted_last, estimated_after) < effective_threshold
                if budget is not None
                else adjusted_last <= fixed_threshold
            )
            if relieved:
                return None

        # Stage 2：在工具配对平衡边界生成纯文本滚动摘要（保护当前活跃轮次）
        target = self._get_compaction_target(
            retain_tokens=budget.retain_tokens if budget is not None else None,
            max_preserve_start=self._active_round_upper_bound(),
        )
        if not target:
            return None

        _, warning = self._run_stage2_summary(*target)
        return warning

    def _compact_for_overflow(self) -> tuple[bool, str | None]:
        """遭遇上下文溢出时执行被动两级压缩（不越过当前活跃轮次），产生有效缩减返回 True。"""
        pruned_count: int = self._apply_stage1_prune(len(self.session.messages))
        target = self._get_compaction_target(
            retain_tokens=0,
            max_preserve_start=self._active_round_upper_bound(),
        )
        if not target:
            return pruned_count > 0, None

        compacted, warning = self._run_stage2_summary(*target)
        return (True, None) if compacted else (pruned_count > 0, warning)

    def _apply_delta(self, step: StepResult, delta: Delta) -> None:
        """将单个流式 Delta 增量归并到当前步的聚合结果中。"""
        if delta.id and not step.id:
            step.id = delta.id
        if delta.content:
            step.content += delta.content
        if delta.thinking:
            step.thinking += delta.thinking
        if delta.reasoning:
            self._merge_reasoning(step.reasoning, delta.reasoning)
        if delta.tool_calls:
            step.tool_calls.extend(tc.model_copy(deep=True) for tc in delta.tool_calls)
        if delta.usage:
            _add_usage(step.usage, delta.usage)
        if delta.finish_reason:
            step.finish_reason = delta.finish_reason

    def _get_spill_dir(self) -> Path | None:
        """返回当前会话私有的溢写目录路径（不创建目录，拒绝链接重定向与非法会话名）。"""
        return resolve_session_spill_dir(
            getattr(self.engine, "home_dir", None),
            self.session.id,
        )

    def _build_subagent_context(self) -> SubagentContext:
        """构造当前工具执行期的父代理快照，透传每轮独立取消信号、深度与只读白名单。"""
        active: SubagentContext | None = get_active_subagent_context()
        parent_aborted = active.aborted_check if active is not None else None
        turn_cancel: threading.Event = self._cancel_event

        def _is_aborted() -> bool:
            return turn_cancel.is_set() or (parent_aborted() if parent_aborted is not None else False)

        return SubagentContext(
            engine=self.engine,
            parent_profile=self.profile,
            parent_gateway_name=self.session.gateway_name,
            parent_model=self.session.model,
            parent_reasoning_effort=self._resolve_reasoning_effort(),
            parent_approve=self.approve,
            parent_spill_dir=self._get_spill_dir(),
            depth=active.depth if active is not None else 0,
            max_depth=active.max_depth if active is not None else DEFAULT_MAX_SUBAGENT_DEPTH,
            force_read_only=active.force_read_only if active is not None else False,
            allowed_tools=active.allowed_tools if active is not None else None,
            aborted_check=_is_aborted,
        )

    def _deny_subagent_tool(self, tool_call: ToolCall) -> ToolResult | None:
        """若当前处于子代理上下文且工具越界，返回错误结果；允许执行返回 None。"""
        err: str | None = validate_subagent_tool_call(self.engine, tool_call)
        if err is None:
            return None
        return ToolResult(id=tool_call.id, name=tool_call.name, content=err, is_error=True)

    def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """执行单个工具调用，先校验子代理工具白名单再绑定会话上下文执行。"""
        denied: ToolResult | None = self._deny_subagent_tool(tool_call)
        if denied is not None:
            return denied

        try:
            with (
                use_spill_dir(self._get_spill_dir()),
                use_subagent_context(self._build_subagent_context()),
            ):
                return self.engine.execute_tool(tool_call)
        except Exception as e:
            return ToolResult(
                id=tool_call.id,
                name=tool_call.name,
                content=sanitize_diagnostic(
                    f"工具 [{tool_call.name}] 执行失败: {type(e).__name__}: {e}"
                ),
                is_error=True,
            )

    def _get_tool_schemas(self) -> list[ToolSchema]:
        """查询当前 profile 声明的工具 Schema 列表（启用技能时追加 get_skill）。"""
        schemas: list[ToolSchema] = self.engine.get_tool_schemas(self.profile.tools)
        if self.profile.use_skills:
            skill_schema: ToolSchema | None = self.engine.get_skill_schema()
            if skill_schema:
                schemas.append(skill_schema)
        return schemas

    def _is_tool_concurrency_safe(self, tool_call: ToolCall) -> bool:
        """判断单次工具调用是否允许进入只读并发波次（可写 subagent 与写/未知工具均串行）。"""
        if tool_call.parse_error:
            return False
        if (
            tool_call.name == SUBAGENT_TOOL_NAME
            and tool_call.arguments.get("read_only", True) is not True
        ):
            return False
        checker: Any = getattr(self.engine, "is_tool_concurrency_safe", None)
        if not callable(checker):
            return False
        return bool(checker(tool_call.name))

    def _partition_tool_waves(
        self,
        calls: list[ToolCall],
    ) -> list[list[tuple[int, ToolCall]]]:
        """将单轮工具调用切分为连续只读可并发波次与独占串行屏障波次。"""
        waves: list[list[tuple[int, ToolCall]]] = []
        last_concurrent: bool = False
        for idx, call in enumerate(calls):
            is_concurrent: bool = self._is_tool_concurrency_safe(call)
            if is_concurrent and last_concurrent:
                waves[-1].append((idx, call))
            else:
                waves.append([(idx, call)])
            last_concurrent = is_concurrent
        return waves

    def _check_approval(self, tool_call: ToolCall) -> ToolResult | None:
        """在工具执行前运行可选同步审批回调；放行返回 None，拒绝或异常按 fail-closed 返回错误结果。"""
        if self.approve is None or tool_call.parse_error:
            return None

        default_deny: str = f"工具 [{tool_call.name}] 未通过审批，已拒绝执行"
        error_content: str | None = None
        try:
            decision: Any = self.approve(tool_call.model_copy(deep=True))
        except ToolError as exc:
            error_content = sanitize_diagnostic(str(exc)) or default_deny
        except Exception as exc:
            error_content = sanitize_diagnostic(
                f"工具 [{tool_call.name}] 审批回调异常，已拒绝执行: {type(exc).__name__}: {exc}"
            )
        else:
            if inspect.iscoroutine(decision):
                decision.close()
            if not isinstance(decision, bool):
                error_content = sanitize_diagnostic(
                    f"工具 [{tool_call.name}] 审批回调返回值必须为 bool，"
                    f"实际为 {type(decision).__name__}，已拒绝执行"
                )
            elif not decision:
                error_content = default_deny

        if error_content is None:
            return None
        return ToolResult(
            id=tool_call.id,
            name=tool_call.name,
            content=error_content,
            is_error=True,
        )

    def _record_tool_end(
        self,
        batch: _PendingToolBatch,
        index: int,
        result: ToolResult,
    ) -> None:
        """确保单个工具调用下标仅触发一次 LogTracer.on_tool_end()。"""
        if index not in batch.traced_end_indices:
            batch.traced_end_indices.add(index)
            self.tracer.on_tool_end(result)

    def _execute_wave_items(
        self,
        items: list[tuple[int, ToolCall]],
        pending_tools: _PendingToolBatch,
    ) -> None:
        """执行本波次已放行的工具调用：单项直接串行执行，多项经有界线程池并发执行。"""
        if not items:
            return
        if len(items) == 1:
            idx, tool_call = items[0]
            pending_tools.in_flight_indices.add(idx)
            pending_tools.results[idx] = self._execute_tool(tool_call)
            pending_tools.in_flight_indices.discard(idx)
            return
        self._run_concurrent_tools(items, pending_tools)

    def _run_concurrent_tools(
        self,
        items: list[tuple[int, ToolCall]],
        pending_tools: _PendingToolBatch,
    ) -> None:
        """在有界线程池内并发执行同波次只读工具，逐任务透传 ContextVar 并按中止状态收尾。"""
        executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=min(len(items), MAX_TOOL_CONCURRENCY),
            thread_name_prefix="vnag-tool",
        )
        future_to_idx: dict[Future[ToolResult | None], int] = {}
        aborted_or_failed: bool = False

        def _run_if_active(call: ToolCall) -> ToolResult | None:
            return None if self.aborted else self._execute_tool(call)

        try:
            for idx, tool_call in items:
                if self.aborted:
                    aborted_or_failed = True
                    break
                ctx: contextvars.Context = contextvars.copy_context()
                pending_tools.in_flight_indices.add(idx)
                future_to_idx[executor.submit(ctx.run, _run_if_active, tool_call)] = idx

            pending: set[Future[ToolResult | None]] = set(future_to_idx.keys())
            while pending and not aborted_or_failed:
                if self.aborted:
                    aborted_or_failed = True
                    break
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for fut in done:
                    idx = future_to_idx[fut]
                    result: ToolResult | None = fut.result()
                    pending_tools.in_flight_indices.discard(idx)
                    if result is not None:
                        pending_tools.results[idx] = result
        except BaseException:
            aborted_or_failed = True
            raise
        finally:
            if aborted_or_failed:
                for fut, idx in future_to_idx.items():
                    if idx not in pending_tools.in_flight_indices:
                        continue
                    if fut.cancel():
                        pending_tools.in_flight_indices.discard(idx)
                    elif fut.done() and not fut.cancelled() and fut.exception() is None:
                        settled: ToolResult | None = fut.result()
                        pending_tools.in_flight_indices.discard(idx)
                        if settled is not None:
                            pending_tools.results[idx] = settled
            executor.shutdown(wait=not aborted_or_failed, cancel_futures=aborted_or_failed)

    def _collect_tool_results(
        self,
        batch: _PendingToolBatch,
        repeat_key: tuple[str, str] | None,
        repeat_count: int,
    ) -> tuple[list[ToolResult], tuple[str, str] | None, int]:
        """按原请求序收集本轮工具结果，追踪连续重复调用并在命中阈值时附加系统提醒。"""
        completed: list[ToolResult] = []
        for tool_call, res in zip(batch.calls, batch.results, strict=True):
            if res is None:
                continue
            if tool_call.parse_error:
                repeat_key, repeat_count = None, 0
                completed.append(res)
                continue

            canonical_args: str = canonical_json(tool_call.arguments, sort_keys=True)
            call_key: tuple[str, str] = (tool_call.name, canonical_args)
            repeat_count = repeat_count + 1 if call_key == repeat_key else 1
            repeat_key = call_key

            if repeat_count in REPEAT_CALL_THRESHOLDS:
                reminder: str = _build_repeat_reminder(tool_call.name, repeat_count, canonical_args)
                res = res.model_copy(
                    update={"content": f"{res.content}\n\n<system-reminder>\n{reminder}\n</system-reminder>"},
                    deep=True,
                )
            completed.append(res)
        return completed, repeat_key, repeat_count

    def _close_pending_tool_calls(self, batch: _PendingToolBatch) -> None:
        """按原调用序为中止时未结算工具补齐闭合错误结果并写入追踪日志。"""
        closed_results: list[ToolResult] = []
        for index, tool_call in enumerate(batch.calls):
            existing: ToolResult | None = batch.results[index]
            if existing is not None:
                self._record_tool_end(batch, index, existing)
                closed_results.append(existing)
                continue

            content: str = (
                f"工具 [{tool_call.name}] 在执行过程中被中止，执行结果未知"
                if index in batch.in_flight_indices
                else f"工具 [{tool_call.name}] 已中止，未执行"
            )
            aborted_result: ToolResult = ToolResult(
                id=tool_call.id, name=tool_call.name, content=content, is_error=True
            )
            closed_results.append(aborted_result)
            self._record_tool_end(batch, index, aborted_result)

        self.session.messages.append(Message(role=Role.USER, tool_results=closed_results))

    def _finalize_stream(
        self,
        checkpoint: int,
        pending_tools: _PendingToolBatch | None,
    ) -> None:
        """
        流式结束后的清理：闭合未结算工具或回滚未完成响应，并原子持久化会话。

        当工具调用已入历史并在执行阶段中止时，保留该轮助手消息与已完成工具结果，
        按原调用序补齐未结算工具的闭合错误结果；当流式生成尚未入历史即中止时，
        回滚 checkpoint 之后的残留消息并仅保留可展示的正文与思考。
        """
        if self.aborted:
            if pending_tools is not None:
                self._close_pending_tool_calls(pending_tools)
            else:
                # 回滚 checkpoint 之后的残留消息
                if len(self.session.messages) > checkpoint:
                    del self.session.messages[checkpoint:]

                # 仅保留可展示的正文与思考，丢弃未闭合的原生 reasoning 结构
                step: StepResult | None = self.current_step
                if step and (step.content or step.thinking):
                    partial_msg: Message = Message(
                        role=Role.ASSISTANT,
                        content=step.content,
                        thinking=step.thinking,
                        usage=step.usage,
                        source_gateway=step.source_gateway,
                        source_model=step.source_model,
                        history_epoch=step.history_epoch,
                    )
                    self.session.messages.append(partial_msg)

        self.current_step = None
        self._save_session()

    @property
    def id(self) -> str:
        """任务ID"""
        return self.session.id

    @property
    def parent_id(self) -> str | None:
        """父会话 ID（非分叉会话为 None）。"""
        return self.session.parent_id

    @property
    def name(self) -> str:
        """任务名称"""
        return self.session.name

    @property
    def gateway_name(self) -> str:
        """当前会话绑定的网关名称（空串表示回退引擎默认主网关）。"""
        return self.session.gateway_name

    @property
    def model(self) -> str:
        """模型名称"""
        return self.session.model

    @property
    def reasoning_effort(self) -> str | None:
        """当前生效的推理强度（会话级覆盖优先，其次 Profile 级）。"""
        return self._resolve_reasoning_effort()

    @property
    def messages(self) -> list[Message]:
        """会话消息"""
        return self.session.messages

    def stream(
        self,
        prompt: str,
        attachments: list[Attachment] | None = None,
    ) -> Generator[Delta]:
        """
        流式生成（ReAct 编排器）

        实现 ReAct（Reasoning + Acting）循环：
        1. Thought  — 调用 LLM，流式收集响应（content / thinking / tool_calls）
        2. Action   — 若 LLM 请求工具调用，按连续只读波次与串行屏障依次播报开始、
                      审批、执行并按原请求序播报完成
        3. Observation — 将工具结果注入会话上下文，回到 step 1

        循环在以下任一条件满足时退出：
        - LLM 返回 finish_reason=STOP（正常结束）
        - 达到 max_iterations 上限（发出 WARNING 事件）
        - 外部调用 abort_stream()（中止）
        - 发生异常（标记中止后重新抛出）

        所有 Delta 均通过 yield 向上层（UI / Worker）传递，
        stream() 是唯一的 yield 源，不使用子生成器。
        """
        # 若会话显式绑定了网关，先确认该网关已注册，避免失败时向历史残留未发送的用户消息
        if self.session.gateway_name:
            self.engine.get_gateway(self.session.gateway_name)

        self.aborted = False
        self._cancel_event = threading.Event()
        user_attachments: list[Attachment] = attachments or []
        self.round_prompt = prompt
        self.round_attachments = user_attachments
        self.round_start = len(self.session.messages)
        self.session.messages.append(
            Message(role=Role.USER, content=prompt, attachments=user_attachments)
        )

        iteration: int = 0
        response_id: str = ""
        checkpoint: int = len(self.session.messages)
        pending_tools: _PendingToolBatch | None = None
        repeat_key: tuple[str, str] | None = None
        repeat_count: int = 0

        tool_schemas: list[ToolSchema] = self._get_tool_schemas()

        try:
            # 仅在新用户轮次开始前按需执行主动两级压缩，避免工具调用续轮中途剥离活跃签名
            compaction_warning: str | None = self._maybe_compact_session(tool_schemas)
            if compaction_warning:
                yield Delta(
                    id=response_id or str(uuid4()),
                    event=DeltaEvent.WARNING,
                    payload={"message": compaction_warning},
                )

            while iteration < self.profile.max_iterations:
                if self.aborted:
                    break

                iteration += 1
                checkpoint = len(self.session.messages)

                # Thought：执行单步模型流式推理，首帧前遇上下文溢出则被动自愈重试至多 1 次
                overflow_retried: bool = False
                step: StepResult | None = None
                while True:
                    if self.aborted:
                        break

                    req_gateway_name: str = self.session.gateway_name
                    req_gateway: str = self._current_gateway_id()
                    req_model: str = self.session.model
                    req_epoch: int = self.session.history_epoch

                    request: Request = Request(
                        model=req_model,
                        messages=self._get_request_messages(),
                        tool_schemas=tool_schemas,
                        temperature=self.profile.temperature,
                        max_tokens=self.profile.max_tokens,
                        reasoning_effort=self._resolve_reasoning_effort(),
                    )
                    self.tracer.on_llm_start(request)

                    step = StepResult(
                        source_gateway=req_gateway,
                        source_model=req_model,
                        history_epoch=req_epoch,
                    )
                    self.current_step = step
                    emitted_delta: bool = False

                    try:
                        delta_stream: Generator[Delta] = self._stream_request(
                            request, req_gateway_name
                        )
                        try:
                            for delta in delta_stream:
                                if self.aborted:
                                    break
                                self._apply_delta(step, delta)
                                self.tracer.on_llm_delta(delta)
                                emitted_delta = True
                                yield delta
                                if self.aborted:
                                    break
                        finally:
                            if hasattr(delta_stream, "close"):
                                delta_stream.close()
                        break
                    except Exception as exc:
                        if (
                            overflow_retried
                            or emitted_delta
                            or self.aborted
                            or not is_context_overflow_error(exc)
                        ):
                            raise

                        self.current_step = None
                        healed, overflow_warning = self._compact_for_overflow()
                        if overflow_warning:
                            yield Delta(
                                id=response_id or str(uuid4()),
                                event=DeltaEvent.WARNING,
                                payload={"message": overflow_warning},
                            )
                        if not healed:
                            raise
                        overflow_retried = True

                if self.aborted or step is None:
                    break

                if not response_id and step.id:
                    response_id = step.id

                assistant_msg: Message = Message(
                    role=Role.ASSISTANT,
                    content=step.content,
                    thinking=step.thinking,
                    reasoning=step.reasoning,
                    tool_calls=step.tool_calls,
                    usage=step.usage,
                    source_gateway=step.source_gateway,
                    source_model=step.source_model,
                    history_epoch=step.history_epoch,
                )
                self.session.messages.append(assistant_msg)
                self.current_step = None
                self.tracer.on_llm_end(assistant_msg)

                # Action: 优先依据实际存在的工具调用驱动控制流，兼容误标 stop 的网关
                if step.tool_calls:
                    rid: str = response_id or str(uuid4())
                    pending_tools = _PendingToolBatch(
                        calls=[tc.model_copy(deep=True) for tc in step.tool_calls]
                    )

                    for wave_items in self._partition_tool_waves(pending_tools.calls):
                        if self.aborted:
                            break

                        to_run: list[tuple[int, ToolCall]] = []
                        for idx, tool_call in wave_items:
                            if self.aborted:
                                break

                            yield Delta(
                                id=rid,
                                event=DeltaEvent.TOOL_START,
                                payload={"name": tool_call.name},
                            )
                            if self.aborted:
                                break

                            self.tracer.on_tool_start(tool_call)
                            denied: ToolResult | None = (
                                self._deny_subagent_tool(tool_call)
                                or self._check_approval(tool_call)
                            )
                            if denied is not None:
                                pending_tools.results[idx] = denied
                            elif not self.aborted:
                                to_run.append((idx, tool_call))
                            if self.aborted:
                                break

                        if self.aborted:
                            break

                        self._execute_wave_items(to_run, pending_tools)
                        if self.aborted:
                            break

                        for idx, tool_call in wave_items:
                            settled_result: ToolResult | None = pending_tools.results[idx]
                            if settled_result is None:
                                continue
                            self._record_tool_end(pending_tools, idx, settled_result)
                            yield Delta(
                                id=rid,
                                event=DeltaEvent.TOOL_END,
                                payload={
                                    "name": tool_call.name,
                                    "success": not settled_result.is_error,
                                },
                            )
                            if self.aborted:
                                break

                    if self.aborted:
                        break

                    # Observation：按原请求序收集结果、追踪连续重复调用并注入上下文
                    completed_results, repeat_key, repeat_count = self._collect_tool_results(
                        pending_tools, repeat_key, repeat_count
                    )
                    self.session.messages.append(
                        Message(role=Role.USER, tool_results=completed_results)
                    )
                    pending_tools = None
                    checkpoint = len(self.session.messages)
                    continue

                # 无工具调用的助手消息已完整提交，推进回滚点防止收尾警告阶段被误删
                checkpoint = len(self.session.messages)

                # 无工具调用时按结束原因收尾，均通过 break 退出以避免误入上限 else 分支
                match step.finish_reason:
                    case FinishReason.STOP:
                        pass
                    case FinishReason.LENGTH:
                        yield Delta(
                            id=response_id or str(uuid4()),
                            event=DeltaEvent.WARNING,
                            payload={"message": "模型输出因长度限制被截断"},
                        )
                    case FinishReason.UNKNOWN | FinishReason.ERROR | None:
                        yield Delta(
                            id=response_id or str(uuid4()),
                            event=DeltaEvent.WARNING,
                            payload={"message": "模型以非预期结束原因结束"},
                        )

                break
            else:
                # 仅当循环自然耗尽迭代上限退出时才发出警告
                yield Delta(
                    id=response_id or str(uuid4()),
                    event=DeltaEvent.WARNING,
                    payload={"message": "达到最大迭代次数限制"},
                )

        except BaseException:
            # 异常、KeyboardInterrupt 或生成器被关闭引发 GeneratorExit 时统一标记中止并结算
            self.aborted = True
            self._cancel_event.set()
            raise
        finally:
            # 无论正常结束还是异常/中止，都执行清理和会话持久化
            self._finalize_stream(checkpoint, pending_tools)

    def close(self) -> None:
        """显式幂等释放当前智能体关联的日志文件 sink 资源。"""
        remove_file_sink(self.session.id, log_dir=getattr(self.engine, "log_dir", None))

    def abort_stream(self) -> None:
        """中止当前轮次流式生成并永久置位本轮取消信号。"""
        self.aborted = True
        self._cancel_event.set()

    def invoke(
        self,
        prompt: str,
        attachments: list[Attachment] | None = None,
    ) -> Response:
        """阻塞式生成"""
        full_content: str = ""
        response_id: str = ""
        total_usage: Usage = Usage()

        for delta in self.stream(prompt, attachments=attachments):
            if delta.id:
                response_id = delta.id
            if delta.content:
                full_content += delta.content
            if delta.usage:
                _add_usage(total_usage, delta.usage)

        return Response(id=response_id, content=full_content, usage=total_usage)

    def rename(self, name: str) -> None:
        """重命名任务"""
        self.session.name = name

        self._save_session()

    def delete_round(self) -> None:
        """删除最后一轮对话，截断到轮次起始位置并更新历史代际。"""
        if self.round_start >= len(self.session.messages):
            return

        del self.session.messages[self.round_start:]
        self._pruned_until_index = min(
            self._pruned_until_index, len(self.session.messages)
        )
        self.session.history_epoch += 1
        self._normalize_offset()
        self._init_round()
        self._save_session()

    def pop_round(self) -> tuple[str, list[Attachment]]:
        """删除最后一轮对话并返回用户 prompt 和附件（用于重发）"""
        prompt: str = self.round_prompt
        attachments: list[Attachment] = list(self.round_attachments)
        self.delete_round()
        return prompt, attachments

    def set_gateway(self, gateway_name: str | None) -> None:
        """设置会话绑定的网关并持久化；跨网关切换时递增 history_epoch 以安全降级旧签名。"""
        target: str = gateway_name or ""
        if target:
            self.engine.get_gateway(target)

        prev_gateway_name: str = self.session.gateway_name
        prev_epoch: int = self.session.history_epoch
        old_effective: str = self._current_gateway_id()

        self.session.gateway_name = target
        new_effective: str = self._current_gateway_id()
        if old_effective != new_effective:
            self.session.history_epoch += 1

        try:
            self._save_session()
        except BaseException:
            self.session.gateway_name = prev_gateway_name
            self.session.history_epoch = prev_epoch
            raise

    def set_model(self, model: str) -> None:
        """设置模型；跨模型切换时递增 history_epoch 以安全降级旧签名。"""
        if self.session.model and model != self.session.model:
            self.session.history_epoch += 1
        self.session.model = model

        self._save_session()

    def set_reasoning_effort(self, reasoning_effort: str | None) -> None:
        """设置会话级推理强度覆盖并持久化（传 None 或空白串恢复继承）。"""
        self.session.reasoning_effort = (reasoning_effort or "").strip() or None

        self._save_session()

    def fork(
        self,
        *,
        message_count: int | None = None,
        name: str | None = None,
        save: bool | None = None,
    ) -> "TaskAgent":
        """基于当前会话的合法平衡前缀创建分支智能体（校验工具配对并维护 summary/offset）。"""
        self._normalize_offset()

        prefix_len: int = len(self.session.messages) if message_count is None else message_count
        validate_fork_prefix(self.session.messages, prefix_len)

        # 分叉点回退到摘要偏移之前时清空旧摘要，避免被裁掉的后续对话污染新分支
        if self.session.summary and prefix_len >= self.session.offset:
            new_summary, new_offset = self.session.summary, self.session.offset
        else:
            new_summary, new_offset = "", 1

        new_name: str = (name or "").strip() or f"{self.session.name or '默认会话'} (分支)"
        effective_save: bool = self.save if save is None else save

        if effective_save and self.engine.get_profile(self.session.profile) is None:
            raise ValueError(f"Profile [{self.session.profile}] 未注册到引擎，无法持久化分叉会话")

        new_session: Session = Session(
            id=self.engine._generate_session_id(),
            profile=self.session.profile,
            name=new_name,
            gateway_name=self.session.gateway_name,
            model=self.session.model,
            messages=[msg.model_copy(deep=True) for msg in self.session.messages[:prefix_len]],
            summary=new_summary,
            offset=new_offset,
            reasoning_effort=self.session.reasoning_effort,
            history_epoch=self.session.history_epoch + 1,
            parent_id=self.session.id,
        )
        child: TaskAgent = TaskAgent(
            self.engine, self.profile, new_session, save=effective_save, approve=self.approve
        )

        try:
            child._save_session()
        except BaseException:
            remove_file_sink(new_session.id, log_dir=self.engine.log_dir)
            raise

        self.engine._agents[new_session.id] = child
        return child

    def generate_title(self, max_length: int = 20) -> str:
        """生成会话标题"""
        messages: list[Message] = self._build_plaintext_messages(self._get_request_messages())
        messages.append(Message(role=Role.USER, content=TITLE_PROMPT.format(max_length=max_length)))

        request: Request = Request(
            model=self.session.model,
            messages=messages,
            tool_schemas=[],
            temperature=1.0,
            max_tokens=self.profile.max_tokens,
            reasoning_effort=self._resolve_reasoning_effort(),
        )
        title: str = self._request_text(request).strip()
        for quote in ['"', "'", '"', '"', ''', ''']:
            if title.startswith(quote) and title.endswith(quote):
                title = title[1:-1]
                break
        return title


class AgentTool:
    """智能体工具：将 Profile 封装为单入参可调用工具，每次调用使用独立临时会话。"""

    def __init__(
        self,
        engine: "AgentEngine",
        profile: Profile,
        model: str,
        name: str = "",
        description: str = "",
        *,
        gateway_name: str | None = None,
    ) -> None:
        """构造函数，可选通过 gateway_name 指定子智能体路由网关。"""
        resolved_name: str = (name or profile.name).replace("_", "-")
        self.name: str = f"agent_{resolved_name}"
        self.description: str = description or f"调用智能体 [{profile.name}] 处理任务"
        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.model: str = model
        self.gateway_name: str = gateway_name or ""
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "发送给智能体的提示词"}
            },
            "required": ["prompt"],
        }

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema。"""
        return ToolSchema(
            name=self.name, description=self.description, parameters=self.parameters
        )

    def execute(self, prompt: str) -> str:
        """执行子智能体任务，并在结束或异常时自动释放临时会话与日志句柄。"""
        params = inspect.signature(self.engine.create_agent).parameters
        accepts_register: bool = "register" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if self.gateway_name:
            kwargs["gateway_name"] = self.gateway_name
        if accepts_register:
            kwargs["register"] = False

        agent: TaskAgent = self.engine.create_agent(self.profile, save=False, **kwargs)
        try:
            agent.set_model(self.model)
            response: Response = agent.invoke(prompt)
            return response.content
        finally:
            if not accepts_register:
                agents_map: Any = getattr(self.engine, "_agents", None)
                if isinstance(agents_map, dict) and agents_map.get(agent.id) is agent:
                    agents_map.pop(agent.id, None)
            agent.close()
