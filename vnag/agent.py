"""任务智能体（TaskAgent）ReAct 流式编排器与 AgentTool 封装。"""

from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
import contextvars
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid4

from .compaction import (
    COMPACTION_MAX_TOKENS as COMPACTION_MAX_TOKENS,
    COMPACTION_PROMPT as COMPACTION_PROMPT,
    CONTEXT_UPDATE_PREFIX as CONTEXT_UPDATE_PREFIX,
    DEGRADED_COMPACTION_MARKER as DEGRADED_COMPACTION_MARKER,
    ITERATION_REMINDER_MIN_LIMIT, ITERATION_REMINDER_REMAINING,
    KEEP_RECENT_IMAGES, KEEP_RECENT_TOOLS, LENGTH_CONTINUATION_PROMPT,
    MAX_LENGTH_CONTINUATIONS as MAX_LENGTH_CONTINUATIONS,
    MAX_REPEAT_TOOL_CALLS as MAX_REPEAT_TOOL_CALLS,
    REPEAT_CALL_THRESHOLDS as REPEAT_CALL_THRESHOLDS,
    SUMMARY_PREFIX as SUMMARY_PREFIX,
    TITLE_PROMPT as TITLE_PROMPT,
    TRUNCATED_ASSISTANT_PLACEHOLDER,
    CompactionBudget, advance_prune_watermarks, build_degraded_summary,
    build_iteration_reminder, build_plaintext_messages, collect_tool_results,
    compute_retry_delay, estimate_request_tokens, has_user_input,
    is_context_overflow_error, is_context_update_message, is_continuation_message,
    is_positive_int, is_transient_error, merge_reasoning, plan_repeat_limit,
    prune_tool_results, resolve_compaction_budget, resolve_max_tokens,
    resolve_model_info, resolve_summary_budget, resolve_thinking_budget,
    select_compaction_cutoff, select_round_cutoff, split_summary_chunks,
    validate_fork_prefix,
)
from .constant import DeltaEvent, FinishReason, Role
from .gateway import sanitize_diagnostic
from .interaction import AskHandler, use_ask_handler
from .local import is_async_callable
from .object import (
    Attachment, Delta, Message, ModelInfo, Profile, Request, Response,
    Session, ToolCall, ToolError, ToolResult, ToolSchema, Usage,
)
from .path_policy import PathPolicy, get_active_path_policy, validate_path_policy
from .profile import (
    build_runtime_context,
    default_profile as default_profile,
    extract_runtime_cwd,
    is_dynamic_prompt_profile, resolve_session_prompt, sync_runtime_context,
)
from .skill import parse_skill_catalog
from .spill import resolve_session_spill_dir, use_spill_dir
from .tools.subagent_tools import (
    DEFAULT_MAX_SUBAGENT_DEPTH, FATAL_WARNING_CODES, SUBAGENT_TOOL_NAME,
    SubagentContext, collect_child_stream, get_active_subagent_context,
    use_subagent_context, validate_subagent_tool_call,
)
from .tracer import LogTracer, remove_file_sink
from .utility import get_session_dir, write_text_atomic

if TYPE_CHECKING:
    from .engine import AgentEngine

type ToolApproveCallback = Callable[[ToolCall], bool]
# 模型能力元数据缓存，键序：(生效网关标识, 模型 ID, 是否允许触发 list_models 在线发现)
type _ModelInfoCache = dict[tuple[str, str, bool], ModelInfo | None]

MAX_TOOL_CONCURRENCY: int = 8  # 单批次只读工具并发线程池上限
MAX_PROTOCOL_ERROR_STREAK: Final[int] = 3  # 连续整批协议错误触发熔断的阈值
MAX_COMPACTION_FAIL_STREAK: Final[int] = 2  # 单轮连续主动摘要失败触发冷却的阈值
MAX_TRANSIENT_RETRIES: Final[int] = 2  # 单步首帧前瞬态 LLM 故障最大重试次数

MAX_ALLOWED_TOOLS_HINT: Final[int] = 20  # 拒绝提示中最多列出的可用工具数量
MAX_DENIED_TOOL_HINT_CHARS: Final[int] = 512  # 工具拒绝提示的总字符上限
MAX_TOOL_NAME_HINT_CHARS: Final[int] = 64  # 拒绝提示中单个工具名的脱敏截断长度

TOOL_ARG_LENGTH_HINT: Final[str] = (
    "提示：本轮响应因达到 max_tokens 输出上限被截断（finish_reason=LENGTH），"
    "工具参数 JSON 可能不完整。请拆小写入内容，或改用 edit / apply_patch 分段编辑。"
)


@dataclass
class StepResult:
    """单次 LLM 调用的聚合结果（ReAct 循环中的一个 step）。"""

    id: str = ""
    content: str = ""
    thinking: str = ""
    reasoning: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)

    usage: Usage = field(default_factory=Usage)
    has_usage: bool = False  # 是否实际收到服务端返回的用量数据，用于区分缺用量错误步与真实 0 命中
    finish_reason: FinishReason | None = None

    source_gateway: str = ""
    source_model: str = ""
    history_epoch: int = 0


@dataclass(frozen=True, slots=True)
class _PreparedStep:
    """单步流式推理发起前的路由与请求准备快照。"""

    requested_gateway_name: str
    request: Request
    step: StepResult


def _step_to_message(step: StepResult, *, complete: bool = True) -> Message:
    """将单步聚合结果转为助手历史消息；未完整收尾时丢弃未闭合的原生 reasoning 与未执行 tool_calls。"""
    return Message(
        role=Role.ASSISTANT, content=step.content, thinking=step.thinking,
        reasoning=step.reasoning if complete else [], tool_calls=step.tool_calls if complete else [],
        usage=step.usage, source_gateway=step.source_gateway, source_model=step.source_model, history_epoch=step.history_epoch,
    )


@dataclass
class _PendingToolBatch:
    """已入历史、等待结算闭合的单轮工具调用批次。"""

    calls: list[ToolCall]
    results: list[ToolResult | None] = field(init=False)  # 与 calls 下标对齐的结果槽，None 表示尚未结算
    in_flight_indices: set[int] = field(default_factory=set, init=False)  # 已派发未返回的工具下标，中止时标为结果未知
    traced_start_indices: set[int] = field(default_factory=set, init=False)  # 已触发 on_tool_start 的下标，避免中止时产生孤立 end
    traced_end_indices: set[int] = field(default_factory=set, init=False)  # 已触发 on_tool_end 的下标，防止追踪重复记录

    def __post_init__(self) -> None:
        """按待执行工具数量初始化结果占位槽。"""
        self.results = [None] * len(self.calls)


def _build_truncated_tool_result(tool_call: ToolCall) -> ToolResult:
    """为长度截断响应中的工具调用构造带截断归因提示的 fail-closed 错误结果。"""
    safe_name: str = sanitize_diagnostic(tool_call.name, max_len=MAX_TOOL_NAME_HINT_CHARS)
    detail: str = sanitize_diagnostic(tool_call.parse_error) if tool_call.parse_error else f"工具 [{safe_name}] 因响应被截断未执行。"
    return ToolResult(id=tool_call.id, name=tool_call.name, content=f"{detail}\n{TOOL_ARG_LENGTH_HINT}", is_error=True)


def _format_tool_denied_message(reason: str, allowed: tuple[str, ...]) -> str:
    """构造受总字符与数量上限约束的工具拒绝提示，保留总数与省略计数。"""
    safe_reason: str = sanitize_diagnostic(reason, max_len=200)
    if not allowed:
        return f"{safe_reason}；当前会话未启用任何工具。"

    total: int = len(allowed)
    shown: list[str] = []
    best: str = f"{safe_reason}。当前可用工具 (共 {total} 个，已省略 {total} 个)"
    for name in allowed[:MAX_ALLOWED_TOOLS_HINT]:
        shown.append(sanitize_diagnostic(name, max_len=MAX_TOOL_NAME_HINT_CHARS))
        shown_count: int = len(shown)
        joined: str = ", ".join(shown)
        candidate: str = (
            f"{safe_reason}。当前可用工具 ({total}): {joined}"
            if shown_count == total
            else f"{safe_reason}。当前可用工具 (共 {total} 个，展示前 {shown_count} 个): {joined} ... (另有 {total - shown_count} 个已省略)"
        )
        if len(candidate) > MAX_DENIED_TOOL_HINT_CHARS:
            break
        best = candidate
    return best


def _warning_delta(response_id: str, message: str, *, code: str, **extra: Any) -> Delta:
    """构造带稳定告警码的 WARNING 结构化事件 Delta。"""
    return Delta(id=response_id or str(uuid4()), event=DeltaEvent.WARNING, payload={"code": code, "message": message, **extra})


def _compaction_deltas(
    response_id: str, usage: Usage, warning: str | None, *, warning_code: str = "compaction_failed"
) -> list[Delta]:
    """按非零摘要用量与失败/降级告警构造压缩阶段待发送的 Delta 列表。"""
    deltas: list[Delta] = []
    if usage.total_input_tokens > 0 or usage.output_tokens > 0:
        deltas.append(Delta(id=response_id or str(uuid4()), usage=usage))
    if warning:
        deltas.append(_warning_delta(response_id, warning, code=warning_code))
    return deltas


def _add_usage(target: Usage, incoming: Usage) -> None:
    """将单次增量用量累加到聚合 Usage 对象。"""
    target.input_tokens += incoming.input_tokens
    target.output_tokens += incoming.output_tokens
    target.cache_read_tokens += incoming.cache_read_tokens
    target.cache_write_tokens += incoming.cache_write_tokens


def _validate_callback(callback: object, name: str) -> None:
    """校验可选同步回调为同步可调用对象，拒绝非可调用或 async 协程/异步生成器。"""
    if callback is None:
        return
    if not callable(callback):
        raise TypeError(f"{name} 必须为可调用对象或 None，实际为 {type(callback).__name__}")
    if is_async_callable(callback):
        raise TypeError(f"{name} 仅支持同步可调用对象，不支持 async 协程或异步生成器")


class TaskAgent:
    """标准任务智能体：编排单个会话的 ReAct 流式对话、工具调度、上下文压缩与持久化。"""

    def __init__(
        self, engine: "AgentEngine", profile: Profile, session: Session, save: bool = False,
        *, approve: ToolApproveCallback | None = None, ask_handler: AskHandler | None = None,
        path_policy: PathPolicy | None = None,
    ) -> None:
        """初始化任务智能体，可选通过 approve / ask_handler / path_policy 绑定会话级回调与路径策略。"""
        _validate_callback(approve, "approve")
        _validate_callback(ask_handler, "ask_handler")
        validate_path_policy(path_policy)

        # 核心依赖与持久化配置
        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.session: Session = session
        self.save: bool = save  # 是否在关键状态节点将 session 原子落盘

        # 会话级回调、路径边界与日志追踪
        self.approve: ToolApproveCallback | None = approve
        self.ask_handler: AskHandler | None = ask_handler
        self._path_policy: PathPolicy | None = path_policy  # 会话显式路径边界，None 时回退引擎默认策略
        self._tracer: LogTracer | None = None  # 延迟创建，避免仅浏览历史会话时打开日志文件

        # 在途执行、中止控制与轻量内存转向队列
        self.current_step: StepResult | None = None  # 当前流式推理步聚合态，供异常或中止时保留正文
        self.aborted: bool = False
        self._cancel_event: threading.Event = threading.Event()  # 本轮取消信号，透传给并发工具与子代理
        self._busy_lock: threading.Lock = threading.Lock()  # 覆盖 stream() 与 compact() 全生命周期的会话级互斥锁
        self._steer_lock: threading.Lock = threading.Lock()  # 保护 _streaming 与内存 _steer_queue 的并发访问
        self._steer_queue: deque[Message] = deque()  # 活跃轮次内存转向队列（不落盘、中止即清空）
        self._streaming: bool = False  # 仅在活跃 stream() 受理窗口内为 True，防止空闲期残留孤立转向消息
        self._remaining_steer_budget: int = 0  # 本轮剩余可消费的转向次数上限（受 _steer_lock 保护）

        # 轮次锚点、出站剪枝水位与压缩后用量有效水位
        self.round_prompt: str = ""
        self.round_start: int = 0  # 最后一轮用户输入在 session.messages 中的起始下标
        self._summary_anchor: tuple[str, int, int] | None = None  # 绑定 `(summary, offset, anchor_idx)`，防跨轮改写或手工改摘要后残留旧锚点
        self._pruned_until_index: int = 0  # 出站投影已截断长工具文本的消息下标水位
        self._pruned_attachments_until_index: int = 0  # 出站投影已剥离旧工具附件的消息下标水位
        self._usage_valid_from: int = 0  # 压缩提交时的消息长度水位，屏蔽压缩前旧助手 usage

        self._ensure_system_message()
        self._normalize_offset()
        self._init_round()

    @property
    def tracer(self) -> LogTracer:
        """延迟初始化分会话日志追踪器，避免仅浏览历史会话时打开文件日志句柄。"""
        if self._tracer is None:
            # 引擎侧可选属性均通过 getattr 读取，以兼容 L1/L2 中仅实现最小接口的轻量测试桩
            self._tracer = LogTracer(
                session_id=self.session.id, profile_name=self.profile.name, log_dir=getattr(self.engine, "log_dir", None)
            )
        return self._tracer

    @tracer.setter
    def tracer(self, value: LogTracer) -> None:
        """允许外部测试或宿主替换当前会话的日志追踪器实例。"""
        self._tracer = value

    @property
    def id(self) -> str:
        """会话唯一标识。"""
        return self.session.id

    @property
    def parent_id(self) -> str | None:
        """父会话 ID（非分叉会话为 None）。"""
        return self.session.parent_id

    @property
    def name(self) -> str:
        """会话显示名称。"""
        return self.session.name

    @property
    def gateway_name(self) -> str:
        """当前会话绑定的网关名称（空串表示回退引擎默认主网关）。"""
        return self.session.gateway_name

    @property
    def model(self) -> str:
        """当前会话绑定的模型名称。"""
        return self.session.model

    @property
    def reasoning_effort(self) -> str | None:
        """当前生效的推理强度（会话级覆盖优先，其次 Profile 级）。"""
        return self._resolve_reasoning_effort()

    @property
    def path_policy(self) -> PathPolicy | None:
        """当前会话配置的原始 PathPolicy（会话级显式绑定优先，否则回退引擎默认；执行期由引擎叠加运行目录保护与会话溢写目录）。"""
        if self._path_policy is not None:
            return self._path_policy
        engine_policy: Any = getattr(self.engine, "path_policy", None)
        return engine_policy if isinstance(engine_policy, PathPolicy) else None

    @property
    def messages(self) -> list[Message]:
        """会话历史消息列表。"""
        return self.session.messages

    def stream(self, prompt: str, attachments: list[Attachment] | None = None) -> Generator[Delta]:  # noqa: C901
        """
        流式执行单轮 ReAct（Reasoning + Acting）对话编排。

        流程分为 Thought（流式推理与首帧前溢出自愈）、Action（分批并发只读与串行写工具调度）
        和 Observation（结果回收、重复调用提醒与协议错误熔断）三阶段；在正常结束、有界续写耗尽、
        异常结束原因、协议熔断、达到迭代上限或外部中止时退出。

        `stream()` 是唯一的 yield 源，不使用子生成器，确保异常与中止状态下的回滚和持久化闭合。
        """
        # 占用会话级独占执行权后立即进入统一外层 try/finally，保证任何初始化异常均释放锁
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("当前会话已有任务正在执行")

        user_appended: bool = False
        steer_commit_failed: bool = False
        checkpoint: int = 0
        pending_tools: _PendingToolBatch | None = None
        prev_aborted: bool = self.aborted
        prev_cancel_event: threading.Event = self._cancel_event
        try:
            # 轮前准备前先发布本轮独立取消信号，防止阻塞期到达的 abort_stream() 被后续覆写
            turn_cancel: threading.Event = threading.Event()
            self.aborted = False
            self._cancel_event = turn_cancel

            # 轮前只读校验与消息构造：任何失败在修改历史前退出，恢复原取消态且不触发 _finalize_stream
            user_attachments: list[Attachment] = attachments or []
            user_message: Message = Message(role=Role.USER, content=prompt, attachments=user_attachments)
            if self.session.gateway_name:
                self.engine.get_gateway(self.session.gateway_name)
            tool_schemas: list[ToolSchema] = self._get_tool_schemas()
            allowed_tools: tuple[str, ...] = tuple(dict.fromkeys(schema.name for schema in tool_schemas))  # 按声明顺序去重

            if self._is_turn_aborted(turn_cancel):
                return

            if self.session.messages and is_continuation_message(self.session.messages[-1]):
                self.session.messages.pop()
                self._clamp_watermarks(len(self.session.messages))
                self._normalize_offset()

            # 安全写入用户消息并立即落盘；若首次持久化失败则原子回滚内存消息与锚点，避免二次写盘掩盖原始异常
            prev_round_prompt, prev_round_start = self.round_prompt, self.round_start
            self.round_prompt = prompt
            self.round_start = len(self.session.messages)
            self.session.messages.append(user_message)
            try:
                self._save_session()
            except BaseException:
                self.session.messages.pop()
                self.round_prompt, self.round_start = prev_round_prompt, prev_round_start
                raise
            checkpoint = len(self.session.messages)  # 回滚点：保护已落盘的本轮用户输入消息
            user_appended = True
            with self._steer_lock:
                self._steer_queue.clear()
                self._remaining_steer_budget = max(0, self.profile.max_iterations - 1)
                self._streaming = (
                    self._remaining_steer_budget > 0 and not self.aborted and not turn_cancel.is_set()
                )

            # 轮次计数、重复调用追踪、收尾提醒、长度续写、熔断/冷却与元数据缓存
            iteration: int = 0
            response_id: str = ""
            repeat_key: tuple[str, str] | None = None
            repeat_count: int = 0
            wrap_up_reminded: bool = False
            length_continuations: int = 0
            protocol_error_streak: int = 0
            compaction_fail_streak: int = 0
            model_info_cache: _ModelInfoCache = {}

            # 轮前压缩：按需执行两级主动压缩
            compaction_fail_streak, compact_deltas = self._run_proactive_compaction(
                tool_schemas, in_active_round=False, fail_streak=compaction_fail_streak,
                model_info_cache=model_info_cache, response_id=response_id,
            )
            if self._is_turn_aborted(turn_cancel):
                return
            for event_delta in compact_deltas:
                yield event_delta
                if self._is_turn_aborted(turn_cancel):
                    return

            while iteration < self.profile.max_iterations:
                if self._is_turn_aborted(turn_cancel):
                    break

                iteration += 1
                with self._steer_lock:
                    self._remaining_steer_budget = max(0, self.profile.max_iterations - iteration)
                    if self._remaining_steer_budget == 0:
                        self._streaming = False
                # 步间主动压缩：多步工具循环中按窗口比例检查并提前降压；连续摘要失败达上限后本轮仅继续剪枝
                if iteration > 1:
                    compaction_fail_streak, compact_deltas = self._run_proactive_compaction(
                        tool_schemas, in_active_round=True, fail_streak=compaction_fail_streak,
                        model_info_cache=model_info_cache, response_id=response_id,
                    )
                    if self._is_turn_aborted(turn_cancel):
                        return
                    for event_delta in compact_deltas:
                        yield event_delta
                        if self._is_turn_aborted(turn_cancel):
                            return

                checkpoint = len(self.session.messages)  # 回滚点：本步推理前已提交的历史边界

                # Thought：发起单步模型流式推理；首帧前遇溢出尝试被动压缩（至多 1 次），遇瞬态故障可取消重试（至多 2 次）
                overflow_retried: bool = False
                transient_retries: int = 0
                step: StepResult | None = None
                step_has_error: bool = False
                while True:
                    if self.aborted or turn_cancel.is_set():
                        break

                    prepared: _PreparedStep = self._prepare_step(tool_schemas, model_info_cache)
                    self.tracer.on_llm_start(prepared.request)
                    if self.aborted or turn_cancel.is_set():
                        break

                    step = prepared.step
                    self.current_step = step
                    emitted_delta: bool = False
                    step_has_error = False

                    try:
                        delta_stream: Generator[Delta] = self._stream_request(prepared.request, prepared.requested_gateway_name)
                        try:
                            for delta in delta_stream:
                                if self.aborted:
                                    break
                                emitted_delta = True  # 首帧抵达即关闭重试资格，避免本地追踪器异常触发重复请求
                                self._apply_delta(step, delta)
                                if delta.event == DeltaEvent.ERROR:
                                    step_has_error = True
                                self.tracer.on_llm_delta(delta)
                                yield delta
                                if self.aborted:
                                    break
                        finally:
                            if hasattr(delta_stream, "close"):
                                delta_stream.close()
                        break
                    except Exception as exc:
                        # 仅首帧前且未中止时允许自愈/重试：emitted_delta 为 True 后正文已交付上层，重试会造成重复输出
                        if emitted_delta or self.aborted or turn_cancel.is_set():
                            raise

                        if not overflow_retried and is_context_overflow_error(exc):
                            self.current_step = None
                            overflow_usage: Usage = Usage()
                            healed, overflow_warning, overflow_code = self._compact_for_overflow(
                                model_info_cache=model_info_cache, usage=overflow_usage
                            )
                            if self._is_turn_aborted(turn_cancel):
                                return
                            for event_delta in _compaction_deltas(
                                response_id, overflow_usage, overflow_warning, warning_code=overflow_code
                            ):
                                yield event_delta
                                if self._is_turn_aborted(turn_cancel):
                                    return
                            if not healed:
                                raise
                            overflow_retried = True
                            continue

                        if transient_retries >= MAX_TRANSIENT_RETRIES or not is_transient_error(exc):
                            raise

                        self.current_step = None
                        if self._wait_retry_delay(turn_cancel, 0.0):
                            return
                        transient_retries += 1
                        delay: float = compute_retry_delay(transient_retries, exc)
                        retry_msg: str = sanitize_diagnostic(f"模型请求发生瞬态错误（{type(exc).__name__}），{delay:.1f}s 后进行第 {transient_retries}/{MAX_TRANSIENT_RETRIES} 次重试")
                        yield _warning_delta(response_id, retry_msg, code="llm_retry", attempt=transient_retries, max_retries=MAX_TRANSIENT_RETRIES, delay=round(delay, 3))
                        if self._wait_retry_delay(turn_cancel, delay):
                            return

                if self.aborted or step is None:
                    break
                if not response_id and step.id:
                    response_id = step.id

                # 网关以显式错误结束时，仅保留可展示正文与思考并终止本轮
                if step_has_error or step.finish_reason == FinishReason.ERROR:
                    self.current_step = None
                    if step.content or step.thinking:
                        error_msg: Message = _step_to_message(step, complete=False)
                        self.session.messages.append(error_msg)
                        self.tracer.on_llm_end(error_msg)
                    elif self.session.messages and is_continuation_message(self.session.messages[-1]):
                        self.session.messages.pop()
                        self._clamp_watermarks(len(self.session.messages))
                    checkpoint = len(self.session.messages)  # 回滚点：保留已写入的错误态可见正文/思考
                    break

                assistant_msg: Message = _step_to_message(step)
                self.session.messages.append(assistant_msg)
                self.current_step = None
                self.tracer.on_llm_end(assistant_msg)

                # Action：优先依据实际存在的 tool_calls 驱动控制流，兼容误标 finish_reason=STOP 的网关
                if step.tool_calls:
                    event_response_id: str = response_id or str(uuid4())
                    truncated_by_length: bool = step.finish_reason == FinishReason.LENGTH
                    batch_all_protocol_errors: bool = True
                    # 先登记待结算批次槽位，确保后续任意阶段中止都能按原序补齐闭合结果
                    pending_tools = _PendingToolBatch(calls=[tool_call.model_copy(deep=True) for tool_call in step.tool_calls])
                    repeat_trip_index: int | None = None
                    repeat_trip_tool: str = ""
                    repeat_trip_count: int = 0

                    if truncated_by_length:
                        # 响应因输出长度被截断时先确定整批 fail-closed 结果，跳过审批与执行，中止时亦保留截断归因
                        for index, tool_call in enumerate(pending_tools.calls):
                            pending_tools.results[index] = _build_truncated_tool_result(tool_call)
                        for index, tool_call in enumerate(pending_tools.calls):
                            if self._is_turn_aborted(turn_cancel):
                                break
                            yield Delta(id=event_response_id, event=DeltaEvent.TOOL_START, payload={"id": tool_call.id, "name": tool_call.name})
                            if self._is_turn_aborted(turn_cancel):
                                break
                            self._record_tool_start(pending_tools, index, tool_call)
                            if (truncated_result := pending_tools.results[index]) is not None:
                                self._record_tool_end(pending_tools, index, truncated_result)
                            yield Delta(id=event_response_id, event=DeltaEvent.TOOL_END, payload={"id": tool_call.id, "name": tool_call.name, "success": False})
                            if self._is_turn_aborted(turn_cancel):
                                break
                    else:
                        # 调度前按请求序预判连续重复硬上限，允许第 12 次执行，其后同批调用直接跳过以防超限副作用
                        repeat_trip_index, repeat_trip_tool, repeat_trip_count = plan_repeat_limit(
                            pending_tools.calls, repeat_key, repeat_count
                        )
                        exec_calls: list[ToolCall] = (
                            pending_tools.calls[: repeat_trip_index + 1]
                            if repeat_trip_index is not None
                            else pending_tools.calls
                        )
                        if repeat_trip_index is not None:
                            for skip_index in range(repeat_trip_index + 1, len(pending_tools.calls)):
                                skipped_call: ToolCall = pending_tools.calls[skip_index]
                                safe_skip: str = sanitize_diagnostic(skipped_call.name, max_len=MAX_TOOL_NAME_HINT_CHARS)
                                pending_tools.results[skip_index] = ToolResult(
                                    id=skipped_call.id,
                                    name=skipped_call.name,
                                    content=f"工具 [{safe_skip}] 因连续重复调用达到上限 ({repeat_trip_count} 次) 未执行",
                                    is_error=True,
                                )

                        for batch_items in self._partition_tool_batches(exec_calls, allowed_tools=allowed_tools):
                            if self._is_turn_aborted(turn_cancel):
                                break

                            to_run: list[tuple[int, ToolCall]] = []
                            for index, tool_call in batch_items:
                                if self._is_turn_aborted(turn_cancel):
                                    break

                                yield Delta(id=event_response_id, event=DeltaEvent.TOOL_START, payload={"id": tool_call.id, "name": tool_call.name})
                                if self._is_turn_aborted(turn_cancel):
                                    break

                                self._record_tool_start(pending_tools, index, tool_call)
                                policy_denied, is_protocol_error = self._evaluate_tool_access(tool_call, allowed_tools)
                                if not tool_call.parse_error and not is_protocol_error:
                                    batch_all_protocol_errors = False

                                denied: ToolResult | None = policy_denied or self._check_approval(tool_call)
                                if self._is_turn_aborted(turn_cancel):
                                    break
                                if denied is not None:
                                    pending_tools.results[index] = denied
                                else:
                                    to_run.append((index, tool_call))

                            if self._is_turn_aborted(turn_cancel):
                                break

                            self._execute_tool_batch(to_run, pending_tools, allowed_tools=allowed_tools)
                            if self._is_turn_aborted(turn_cancel):
                                break

                            for index, tool_call in batch_items:
                                settled_result: ToolResult | None = pending_tools.results[index]
                                if settled_result is None:
                                    continue

                                self._record_tool_end(pending_tools, index, settled_result)
                                yield Delta(
                                    id=event_response_id, event=DeltaEvent.TOOL_END,
                                    payload={"id": tool_call.id, "name": tool_call.name, "success": not settled_result.is_error},
                                )
                                if self._is_turn_aborted(turn_cancel):
                                    break

                        if repeat_trip_index is not None and not self._is_turn_aborted(turn_cancel):
                            for skip_index in range(repeat_trip_index + 1, len(pending_tools.calls)):
                                if self._is_turn_aborted(turn_cancel):
                                    break
                                skipped_call = pending_tools.calls[skip_index]
                                yield Delta(id=event_response_id, event=DeltaEvent.TOOL_START, payload={"id": skipped_call.id, "name": skipped_call.name})
                                if self._is_turn_aborted(turn_cancel):
                                    break
                                self._record_tool_start(pending_tools, skip_index, skipped_call)
                                if (skipped_result := pending_tools.results[skip_index]) is not None:
                                    self._record_tool_end(pending_tools, skip_index, skipped_result)
                                yield Delta(id=event_response_id, event=DeltaEvent.TOOL_END, payload={"id": skipped_call.id, "name": skipped_call.name, "success": False})

                    if self._is_turn_aborted(turn_cancel):
                        break

                    # Observation：按原请求序收集结果、追踪连续重复调用（截断未执行批次断链）并按需附加一次性收尾提醒
                    length_continuations = 0
                    if truncated_by_length:
                        completed_results: list[ToolResult] = [r for r in pending_tools.results if r is not None]
                        repeat_key, repeat_count = None, 0
                    else:
                        completed_results, repeat_key, repeat_count = collect_tool_results(
                            pending_tools.calls, pending_tools.results, repeat_key, repeat_count
                        )
                    remaining_iterations: int = self.profile.max_iterations - iteration
                    if (
                        not wrap_up_reminded and completed_results
                        and self.profile.max_iterations >= ITERATION_REMINDER_MIN_LIMIT
                        and remaining_iterations == ITERATION_REMINDER_REMAINING
                    ):
                        wrap_up_reminded = True
                        wrap_up_note: str = build_iteration_reminder(remaining_iterations)
                        last_result: ToolResult = completed_results[-1]
                        completed_results[-1] = last_result.model_copy(
                            update={"content": f"{last_result.content}\n\n<system-reminder>\n{wrap_up_note}\n</system-reminder>"}, deep=True
                        )

                    self.session.messages.append(Message(role=Role.USER, tool_results=completed_results))
                    pending_tools = None
                    checkpoint = len(self.session.messages)  # 回滚点：本步工具调用与结果已成对闭合
                    self._save_session()

                    protocol_error_streak = protocol_error_streak + 1 if batch_all_protocol_errors else 0
                    if protocol_error_streak >= MAX_PROTOCOL_ERROR_STREAK:
                        yield _warning_delta(response_id, "连续多次工具调用均出现协议错误，已中止本轮执行", code="protocol_error_limit")
                        break
                    if repeat_trip_index is not None or repeat_count >= MAX_REPEAT_TOOL_CALLS:
                        hit_tool: str = repeat_trip_tool or (repeat_key[0] if repeat_key else "")
                        hit_count: int = repeat_trip_count if repeat_trip_index is not None else repeat_count
                        tool_label: str = sanitize_diagnostic(hit_tool, max_len=MAX_TOOL_NAME_HINT_CHARS)
                        yield _warning_delta(
                            response_id,
                            f"连续 {hit_count} 次重复调用相同工具 [{tool_label}] 且参数未变化，已中止本轮执行",
                            code="repeat_call_limit",
                            tool=tool_label,
                            count=hit_count,
                        )
                        break

                    # 工具结果闭合落盘后，若存在排队转向则取出一条作为独立 Role.USER 消息注入
                    if iteration < self.profile.max_iterations and not self._is_turn_aborted(turn_cancel):
                        try:
                            steer_event: Delta | None = self._commit_next_steer(response_id)
                        except BaseException:
                            steer_commit_failed = True
                            raise
                        if steer_event is not None:
                            checkpoint = len(self.session.messages)
                            repeat_key, repeat_count, protocol_error_streak = None, 0, 0
                            yield steer_event
                            if self._is_turn_aborted(turn_cancel):
                                break
                    continue

                # 无工具调用的助手消息已完整提交，推进回滚点防止收尾警告阶段被误删
                checkpoint = len(self.session.messages)
                protocol_error_streak = 0

                # 终态收尾：无工具调用时按结束原因收尾；自然结束前先原子检查并消费排队转向消息
                match step.finish_reason:
                    case FinishReason.STOP:
                        if iteration < self.profile.max_iterations and not self._is_turn_aborted(turn_cancel):
                            try:
                                steer_event = self._commit_next_steer(response_id, close_if_empty=True)
                            except BaseException:
                                steer_commit_failed = True
                                raise
                            if steer_event is not None:
                                checkpoint = len(self.session.messages)
                                repeat_key, repeat_count, protocol_error_streak, length_continuations = None, 0, 0, 0
                                yield steer_event
                                if self._is_turn_aborted(turn_cancel):
                                    break
                                continue
                    case FinishReason.LENGTH:
                        if length_continuations < MAX_LENGTH_CONTINUATIONS and iteration < self.profile.max_iterations and not self._is_turn_aborted(turn_cancel):
                            length_continuations += 1
                            self.session.messages.append(Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT))
                            checkpoint = len(self.session.messages)  # 回滚点：自动续写提示已写入历史
                            continue
                        yield _warning_delta(response_id, "模型输出因长度限制被截断", code="length_truncation")
                    case FinishReason.TOOL_CALLS:
                        yield _warning_delta(response_id, "模型返回了工具调用结束状态但未提供任何工具调用", code="empty_tool_calls")
                    case FinishReason.UNKNOWN | FinishReason.ERROR | None:
                        yield _warning_delta(response_id, "模型以非预期结束原因结束", code="unexpected_finish_reason")
                break
            else:  # 正常耗尽 max_iterations（非 break 退出）时触发上限告警
                yield _warning_delta(response_id, "达到最大迭代次数限制", code="max_iterations")

            # 非主动中止退出主循环时，统一关闭转向受理窗口并对未消费的排队转向显式告警
            if not self._is_turn_aborted(turn_cancel) and (dropped_delta := self._drain_unconsumed_steers_warning(response_id)):
                yield dropped_delta

        except BaseException as exc:
            # 用户消息已入历史后统一标记中止并结算；普通异常下若丢弃了已排队转向则附加可读诊断
            if user_appended:
                was_already_aborted: bool = self.aborted or turn_cancel.is_set()
                with self._steer_lock:
                    dropped_on_error: int = self._close_steer_window_locked()
                    self.aborted = True
                    self._cancel_event.set()
                if isinstance(exc, Exception) and dropped_on_error > 0 and not was_already_aborted:
                    exc.add_note(f"本轮因异常终止，已丢弃 {dropped_on_error} 条尚未注入的轮中转向消息")
            else:
                self.aborted = prev_aborted
                self._cancel_event = prev_cancel_event
            raise
        finally:
            with self._steer_lock:
                self._close_steer_window_locked()
            try:
                if user_appended:
                    if steer_commit_failed:
                        self._finalize_stream(checkpoint, pending_tools, skip_save=True)
                    else:
                        self._finalize_stream(checkpoint, pending_tools)
            finally:
                self._busy_lock.release()

    def invoke(self, prompt: str, attachments: list[Attachment] | None = None) -> Response:
        """同步执行完整 ReAct 对话，聚合正文、用量、有效响应 ID 与最终结束状态。"""
        full_content, response_id, fallback_id = "", "", ""
        total_usage: Usage = Usage()
        last_finish_reason: FinishReason | None = None
        has_fatal_error: bool = False

        for delta in self.stream(prompt, attachments=attachments):
            # 优先采用携带实质模型输出或报错事件的响应 ID，避免被纯用量/告警事件的临时 UUID 覆盖
            if delta.id:
                fallback_id = fallback_id or delta.id
                if delta.event == DeltaEvent.ERROR or (
                    delta.event is None
                    and (delta.content or delta.thinking or delta.reasoning or delta.tool_calls or delta.finish_reason is not None)
                ):
                    response_id = delta.id

            if delta.content:
                full_content += delta.content
            if delta.usage:
                _add_usage(total_usage, delta.usage)
            if delta.finish_reason is not None:
                last_finish_reason = delta.finish_reason
            if delta.event == DeltaEvent.ERROR or (
                delta.event == DeltaEvent.WARNING and delta.payload.get("code") in FATAL_WARNING_CODES
            ):
                has_fatal_error = True

        finish_reason: FinishReason | None = FinishReason.ERROR if has_fatal_error else last_finish_reason
        return Response(id=response_id or fallback_id, content=full_content, usage=total_usage, finish_reason=finish_reason)

    @property
    def pending_steers(self) -> int:
        """返回当前轮次内存转向队列中尚未消费的消息条数。"""
        with self._steer_lock:
            return len(self._steer_queue)

    def steer(self, prompt: str, attachments: list[Attachment] | None = None) -> bool:
        """
        在活跃流式轮次中排队一条轮中转向消息，成功入队返回 True，空闲/已中止/空输入返回 False。

        转向消息在工具结果闭合落盘后或模型准备自然结束前按 FIFO 每次取出一条，作为独立 `Role.USER` 消息
        追加历史并落盘，绝不并入带 `tool_results` 的消息；本轮 `round_prompt` / `round_start` 保持指向
        原始任务目标不漂移，而 `has_user_input()` 仍将已落盘的转向消息识别为真实用户输入（便于历史重加载与摘要切分）。
        """
        user_attachments: list[Attachment] = list(attachments or [])
        if not prompt.strip() and not user_attachments:
            return False
        message: Message = Message(role=Role.USER, content=prompt, attachments=user_attachments)
        with self._steer_lock:
            if (
                not self._streaming
                or self.aborted
                or self._cancel_event.is_set()
                or len(self._steer_queue) >= self._remaining_steer_budget
            ):
                return False
            self._steer_queue.append(message)
            return True

    def clear_steers(self) -> int:
        """清空当前尚未消费的内存转向队列并返回清除条数。"""
        with self._steer_lock:
            count: int = len(self._steer_queue)
            self._steer_queue.clear()
            return count

    def _close_steer_window_locked(self) -> int:
        """在持有 `_steer_lock` 时关闭转向受理窗口、清零预算并清空队列，返回被清除条数。"""
        self._streaming = False
        self._remaining_steer_budget = 0
        dropped: int = len(self._steer_queue)
        self._steer_queue.clear()
        return dropped

    def _pop_steer(self, *, close_if_empty: bool = False) -> tuple[Message, int] | None:
        """原子取出队首转向消息并同步扣减剩余预算；队列为空且 `close_if_empty=True` 时关闭本轮转向窗口。"""
        with self._steer_lock:
            if self.aborted or self._cancel_event.is_set() or not self._steer_queue:
                if close_if_empty:
                    self._close_steer_window_locked()
                elif self.aborted or self._cancel_event.is_set():
                    self._steer_queue.clear()
                return None
            message: Message = self._steer_queue.popleft()
            self._remaining_steer_budget = max(0, self._remaining_steer_budget - 1)
            if self._remaining_steer_budget == 0:
                self._streaming = False
            return message, len(self._steer_queue)

    def _commit_next_steer(self, response_id: str, *, close_if_empty: bool = False) -> Delta | None:
        """取出队首转向消息写入历史并落盘，返回结构化 `STEER` 事件；落盘失败时回滚未持久化消息。"""
        steered = self._pop_steer(close_if_empty=close_if_empty)
        if steered is None:
            return None
        steer_msg, remaining = steered
        prefix_len: int = len(self.session.messages)
        self.session.messages.append(steer_msg)
        try:
            self._save_session()
        except BaseException:
            self.session.messages.pop()
            raise
        return self._steer_delta(response_id, steer_msg, remaining=remaining, prefix_len=prefix_len)

    def _drain_unconsumed_steers_warning(self, response_id: str) -> Delta | None:
        """在异常或熔断终止前关闭受理窗口并清空未消费转向；若有被丢弃项则返回显式告警事件。"""
        with self._steer_lock:
            dropped: int = self._close_steer_window_locked()
        if dropped <= 0:
            return None
        return _warning_delta(
            response_id,
            f"本轮提前终止，已丢弃 {dropped} 条尚未注入的轮中转向消息",
            code="steer_dropped",
            count=dropped,
        )

    def _steer_delta(self, response_id: str, message: Message, *, remaining: int, prefix_len: int) -> Delta:
        """构造轮中转向消息已注入历史的结构化 `DeltaEvent.STEER` 事件。"""
        return Delta(
            id=response_id or str(uuid4()),
            event=DeltaEvent.STEER,
            payload={
                "content": message.content,
                "attachments": [attachment.model_dump(mode="json") for attachment in message.attachments],
                "attachment_count": len(message.attachments),
                "remaining": remaining,
                "prefix_len": prefix_len,
            },
        )

    def _is_turn_aborted(self, cancel_event: threading.Event | None = None) -> bool:
        """判断当前轮次或任意祖先父会话是否已触发中止信号；祖先中止时同步置位本轮取消态。"""
        if self.aborted or self._cancel_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
            return True
        active: SubagentContext | None = get_active_subagent_context()
        if active is not None and active.aborted_check is not None and active.aborted_check():
            self.abort_stream()
            return True
        return False

    def abort_stream(self) -> None:
        """中止当前轮次流式生成、永久置位本轮取消信号并清空未消费的转向队列。"""
        with self._steer_lock:
            self.aborted = True
            self._cancel_event.set()
            self._close_steer_window_locked()

    def _wait_retry_delay(self, turn_cancel: threading.Event, delay: float) -> bool:
        """可取消等待退避延迟；子代理执行期同步感知父会话中止信号，返回 True 表示已中止。"""
        active: SubagentContext | None = get_active_subagent_context()
        parent_aborted = active.aborted_check if active is not None else None
        if parent_aborted is None:
            return self.aborted or turn_cancel.is_set() or (delay > 0.0 and turn_cancel.wait(delay)) or self.aborted
        deadline: float = time.monotonic() + delay
        while not (self.aborted or turn_cancel.is_set() or parent_aborted()):
            if (remaining := deadline - time.monotonic()) <= 0.0:
                return False
            if turn_cancel.wait(min(remaining, 0.05)):
                return True
        self.abort_stream()
        return True

    def close(self) -> None:
        """显式幂等释放当前智能体关联的日志文件 sink 资源与免注册标记。"""
        self._tracer = None
        remove_file_sink(self.session.id, log_dir=getattr(self.engine, "log_dir", None))
        store: Any = getattr(self.engine, "_session_store", None)
        if store is not None:
            store.clear_ephemeral(self.session.id)

    def rename(self, name: str) -> None:
        """重命名会话并持久化。"""
        self.session.name = name
        self._save_session()

    def set_gateway(self, gateway_name: str | None) -> None:
        """设置会话绑定的网关并持久化；跨网关切换时递增 history_epoch 以安全降级旧签名。"""
        target: str = gateway_name or ""
        if target:
            self.engine.get_gateway(target)

        prev_gateway_name: str = self.session.gateway_name
        prev_epoch: int = self.session.history_epoch
        old_effective: str = self._current_gateway_id()

        self.session.gateway_name = target
        gateway_changed: bool = old_effective != self._current_gateway_id()
        if gateway_changed:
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
        self, *, message_count: int | None = None, name: str | None = None,
        save: bool | None = None, path_policy: PathPolicy | None = None,
    ) -> "TaskAgent":
        """基于当前会话的合法平衡前缀创建分支智能体（校验工具配对、继承或覆盖 path_policy 并维护 summary/offset）。"""
        validate_path_policy(path_policy)
        self._normalize_offset()

        prefix_len: int = len(self.session.messages) if message_count is None else message_count
        validate_fork_prefix(self.session.messages, prefix_len)

        # 分叉点回退到摘要偏移之前时清空旧摘要并重置剪枝水位，避免后置水位误伤前缀历史
        reset_watermarks: bool = bool(self.session.summary and prefix_len < self.session.offset)
        new_summary, new_offset = (self.session.summary, self.session.offset) if self.session.summary and not reset_watermarks else ("", 1)
        new_name: str = (name or "").strip() or f"{self.session.name or '默认会话'} (分支)"
        effective_save: bool = self.save if save is None else save
        # 未显式覆写时继承父路径边界，但剥离父 spill_dir 使分支按新会话 ID 绑定独立溢写目录
        effective_path_policy: PathPolicy | None = (
            (self._path_policy.with_spill_dir(None) if self._path_policy is not None else None) if path_policy is None else path_policy
        )

        if effective_save and self.engine.get_profile(self.session.profile) is None:
            raise ValueError(f"Profile [{self.session.profile}] 未注册到引擎，无法持久化分叉会话")

        new_session: Session = Session(
            id=self.engine._generate_session_id(), profile=self.session.profile, name=new_name,
            gateway_name=self.session.gateway_name, model=self.session.model,
            messages=[msg.model_copy(deep=True) for msg in self.session.messages[:prefix_len]],
            summary=new_summary, offset=new_offset, reasoning_effort=self.session.reasoning_effort,
            history_epoch=self.session.history_epoch + 1, parent_id=self.session.id,
        )
        child: TaskAgent = TaskAgent(
            self.engine, self.profile, new_session,
            save=effective_save, approve=self.approve, ask_handler=self.ask_handler, path_policy=effective_path_policy,
        )
        if not reset_watermarks:
            child._pruned_until_index = min(self._pruned_until_index, prefix_len)
            child._pruned_attachments_until_index = min(self._pruned_attachments_until_index, prefix_len)
            child._usage_valid_from = min(self._usage_valid_from, prefix_len)
            if (
                self._summary_anchor is not None
                and self._summary_anchor[0] == new_summary
                and self._summary_anchor[1] == new_offset
                and prefix_len > new_offset
                and self._summary_anchor[2] < new_offset
            ):
                child._summary_anchor = self._summary_anchor
            else:
                child._summary_anchor = child._infer_summary_anchor()

        try:
            child._save_session()
        except BaseException:
            child.close()
            raise

        register_fn: Any = getattr(self.engine, "_register_agent", None)  # 兼容未实现 _register_agent 的轻量引擎测试桩
        if callable(register_fn):
            register_fn(child)
        else:
            self.engine._agents[new_session.id] = child
        return child

    def compact(self, *, usage: Usage | None = None) -> tuple[bool, str | None]:
        """空闲态手动触发上下文滚动摘要压缩，返回 `(是否已压缩, 失败告警)`。"""
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("当前轮次正在执行，无法手动压缩上下文")
        try:
            if self.session.gateway_name:
                self.engine.get_gateway(self.session.gateway_name)

            self.aborted = False
            self._cancel_event = threading.Event()
            target = self._get_compaction_target(max_preserve_start=None) or self._get_compaction_target(
                retain_tokens=0, max_preserve_start=None
            )
            if not target:
                return False, None

            return self._summarize_context(*target, usage=usage)
        finally:
            self._busy_lock.release()

    def generate_title(self, max_length: int = 20) -> str:
        """基于当前纯文本会话上下文生成简短会话标题并去除外层引号。"""
        messages: list[Message] = self._build_plaintext_messages(self._get_request_messages())
        messages.append(Message(role=Role.USER, content=TITLE_PROMPT.format(max_length=max_length)))

        request: Request = Request(
            model=self.session.model,
            messages=messages,
            tool_schemas=[],
            temperature=1.0,
            max_tokens=self._resolve_max_tokens(),
            reasoning_effort=self._resolve_reasoning_effort(),
        )
        title: str = "".join(
            delta.content for delta in self._stream_request(request, self.session.gateway_name) if delta.content
        ).strip()
        for left, right in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
            if len(title) >= 2 and title.startswith(left) and title.endswith(right):
                return title[1:-1].strip()
        return title

    # --- 会话初始化与持久化 ---

    def _init_round(self) -> None:
        """从已有消息逆向推导最后一轮的起始下标与用户提示，并按需恢复步间摘要锚点。"""
        self.round_prompt = ""
        self.round_start = len(self.session.messages)
        for index in range(len(self.session.messages) - 1, -1, -1):
            msg: Message = self.session.messages[index]
            if msg.role == Role.SYSTEM:
                break
            if has_user_input(msg):
                self.round_prompt = msg.content
                self.round_start = index
                break

        self._summary_anchor = self._infer_summary_anchor()

    def _is_post_tool_steer(self, index: int) -> bool:
        """判断指定下标消息是否为紧接工具结果之后注入的轮中转向消息（区别于普通新轮次首条提问）。"""
        messages: list[Message] = self.session.messages
        return index > 1 and has_user_input(messages[index]) and bool(messages[index - 1].tool_results)

    def _infer_summary_anchor(self) -> tuple[str, int, int] | None:
        """会话加载时若存在切入某轮内部的摘要偏移，跳过工具后轮中转向并推导该轮原始用户起点。"""
        messages: list[Message] = self.session.messages
        offset: int = self.session.offset
        if not self.session.summary or not (1 < offset < len(messages)):
            return None
        # 若切点落在普通新轮次首条提问上（非工具后转向），说明属于轮间常规压缩而非轮内切分
        if has_user_input(messages[offset]) and not self._is_post_tool_steer(offset):
            return None
        for index in range(offset - 1, 0, -1):
            if has_user_input(messages[index]) and messages[index].content and not self._is_post_tool_steer(index):
                return (self.session.summary, offset, index)
        return None

    def _ensure_system_message(self) -> None:
        """确保会话首条消息始终为 system；已有历史对话后绝不原地改写 messages[0]，跨工作区仅尾部追加覆盖通知。"""
        policy: PathPolicy | None = self.path_policy or get_active_path_policy()
        session_cwd: Path | None = policy.cwd if policy is not None else None
        if self.session.messages and self.session.messages[0].role == Role.SYSTEM:
            if is_dynamic_prompt_profile(self.profile):
                target_cwd: Path = (session_cwd or Path.cwd()).expanduser().resolve()
                if len(self.session.messages) == 1:
                    self.session.messages[0].content = sync_runtime_context(self.session.messages[0].content, target_cwd)
                else:
                    self._append_runtime_context_update_if_changed(target_cwd)
            return

        system_content: str = resolve_session_prompt(self.profile, session_cwd)
        if self.profile.use_skills and (skill_catalog := self.engine.get_skill_catalog()):
            system_content += "\n\n" + skill_catalog

        system_message: Message = Message(role=Role.SYSTEM, content=system_content)
        if self.session.messages:
            self.session.messages.insert(0, system_message)
        else:
            self.session.messages.append(system_message)
        self._save_session()

    def _append_runtime_context_update_if_changed(self, target_cwd: Path) -> None:
        """已有对话跨工作区恢复或分叉时，在尾部追加运行环境覆盖通知以保前缀 KV Cache；同工作区幂等跳过。"""
        latest_runtime: tuple[str, bool] | None = None
        for msg in reversed(self.session.messages[1:]):
            if is_context_update_message(msg) and (found := extract_runtime_cwd(msg.content)) is not None:
                latest_runtime = found
                break
        if latest_runtime is None:
            latest_runtime = extract_runtime_cwd(self.session.messages[0].content)
        if latest_runtime is None or latest_runtime[0] == str(target_cwd):
            return

        updated_block: str = build_runtime_context(target_cwd, include_date=latest_runtime[1])
        update_text: str = (
            f"{CONTEXT_UPDATE_PREFIX}\n当前会话工作区与运行环境已变更，以下信息覆盖先前环境声明：\n{updated_block}"
        )
        self.session.messages.append(Message(role=Role.USER, content=update_text))
        self._save_session()

    def _normalize_offset(self) -> None:
        """规范化摘要偏移量，避免请求窗口越界。"""
        min_offset: int = 1
        if not self.session.summary:
            self.session.offset = min_offset
            return
        self.session.offset = min(max(self.session.offset, min_offset), len(self.session.messages))

    def _save_session(self) -> None:
        """以 Pydantic v2 Rust JSON 编码原子保存会话，并经引擎同步边界更新索引。"""
        if not self.save:
            return
        save_via_engine: Any = getattr(self.engine, "_save_agent_session", None)
        if callable(save_via_engine):
            save_via_engine(self, write_text_atomic)
            return

        session_dir: Path = getattr(self.engine, "session_dir", None) or get_session_dir()
        write_text_atomic(session_dir / f"{self.session.id}.json", self.session.model_dump_json(indent=4))

    def _clamp_watermarks(self, limit: int) -> None:
        """将出站剪枝与压缩用量水位收缩到不超过给定消息长度上限。"""
        self._pruned_until_index = min(self._pruned_until_index, limit)
        self._pruned_attachments_until_index = min(self._pruned_attachments_until_index, limit)
        self._usage_valid_from = min(self._usage_valid_from, limit)
        if self._summary_anchor is not None and (self._summary_anchor[1] >= limit or self._summary_anchor[2] >= limit):
            self._summary_anchor = None

    def _last_input_tokens(self) -> int:
        """返回上次压缩提交之后最近一次模型请求的总输入 token 数（含缓存读写）。"""
        lower: int = max(0, self._usage_valid_from)
        for index in range(len(self.session.messages) - 1, lower - 1, -1):
            message: Message = self.session.messages[index]
            if message.role == Role.ASSISTANT:
                return message.usage.total_input_tokens
        return 0

    # --- 网关路由、模型能力与出站消息投影 ---

    def _current_gateway_id(self) -> str:
        """返回当前会话生效网关在引擎注册表中的标识名称。"""
        if self.session.gateway_name:
            return self.session.gateway_name
        default_name: object = getattr(self.engine, "default_gateway_name", "")
        if isinstance(default_name, str) and default_name:
            return default_name
        gateway: object = getattr(self.engine, "gateway", None)
        return str(getattr(gateway, "gateway_name", "") or getattr(gateway, "default_name", "")) if gateway is not None else ""

    def _prepare_step(self, tool_schemas: list[ToolSchema], model_info_cache: _ModelInfoCache) -> _PreparedStep:
        """组装本步流式推理的路由目标、出站 Request 与初始 StepResult（不发起模型调用，不改写会话历史）。"""
        requested_gateway_name, effective_gateway_name = self.session.gateway_name, self._current_gateway_id()
        request_model, request_epoch = self.session.model, self.session.history_epoch
        request: Request = Request(
            model=request_model,
            messages=self._get_request_messages(),
            tool_schemas=tool_schemas,
            temperature=self.profile.temperature,
            max_tokens=self._resolve_max_tokens(model_info_cache),
            reasoning_effort=self._resolve_reasoning_effort(),
        )
        step: StepResult = StepResult(
            source_gateway=effective_gateway_name, source_model=request_model, history_epoch=request_epoch
        )
        return _PreparedStep(requested_gateway_name=requested_gateway_name, request=request, step=step)

    def _stream_request(self, request: Request, gateway_name: str = "") -> Generator[Delta]:
        """按会话网关与路径策略路由流式请求；未绑定时保持最小参数调用以兼容轻量桩。"""
        kwargs: dict[str, Any] = {}
        if gateway_name:
            kwargs["gateway_name"] = gateway_name
        if self._path_policy is not None:
            kwargs["path_policy"] = self._path_policy
        return self.engine.stream(request, **kwargs)

    def _resolve_model_info(self, cache: _ModelInfoCache | None = None, *, allow_list_models: bool = False) -> ModelInfo | None:
        """查询当前会话模型能力元数据；普通推理默认零网络，仅压缩流程按需启用在线发现。"""
        if cache is None:
            return resolve_model_info(self.engine, self.session.gateway_name, self.session.model, allow_list_models=allow_list_models)
        gateway_id, model = self._current_gateway_id(), self.session.model
        if not allow_list_models and (gateway_id, model, True) in cache:
            return cache[(gateway_id, model, True)]
        key: tuple[str, str, bool] = (gateway_id, model, allow_list_models)
        if key not in cache:
            cache[key] = resolve_model_info(self.engine, self.session.gateway_name, self.session.model, allow_list_models=allow_list_models)
        return cache[key]

    def _resolve_max_tokens(self, cache: _ModelInfoCache | None = None) -> int:
        """统一解析当前请求的输出 Token 预算（显式正整数优先，否则按模型上限与固定思考预算解析）。"""
        if is_positive_int(self.profile.max_tokens):
            return self.profile.max_tokens
        budget: int | None = resolve_thinking_budget(self.engine, self.session.gateway_name, self.session.model, self._resolve_reasoning_effort())
        return resolve_max_tokens(self.profile, self._resolve_model_info(cache, allow_list_models=False), thinking_budget=budget)

    def _resolve_reasoning_effort(self) -> str | None:
        """按 session > profile > 网关默认（None）优先级解析推理强度。"""
        return self.session.reasoning_effort or self.profile.reasoning_effort or None

    def _can_replay_reasoning(self, msg: Message, current_gateway: str, current_model: str) -> bool:
        """判断历史 assistant 消息的原生推理块与思考文本是否可安全回放。"""
        if msg.history_epoch != self.session.history_epoch:
            return False
        if msg.source_gateway and current_gateway and msg.source_gateway != current_gateway:
            return False
        return not (msg.source_model and current_model and msg.source_model != current_model)

    def _project_messages(self, messages: list[Message], *, start_index: int = 0) -> list[Message]:
        """对出站消息执行跨模型/跨 epoch 推理降级、空截断占位与出站剪枝投影（不改写持久化历史）。"""
        current_gateway, current_model = self._current_gateway_id(), self.session.model
        text_limit, attachment_limit = self._pruned_until_index, self._pruned_attachments_until_index
        projected: list[Message] = []
        total: int = len(messages)

        for local_index, msg in enumerate(messages):
            session_index: int = start_index + local_index
            candidate: Message = msg
            if (
                candidate.role == Role.ASSISTANT
                and not candidate.content.strip()
                and not candidate.tool_calls
                and local_index + 1 < total
                and messages[local_index + 1].role == Role.USER
            ):
                # 助手无有效正文且无工具调用（如纯思考截断/空异常响应）但后继存在 USER 时补占位，
                # 避免各网关跳过空助手消息导致连续 USER 或发送非法空白文本，且不回放未完成思考块
                candidate = candidate.model_copy(
                    update={"content": TRUNCATED_ASSISTANT_PLACEHOLDER, "thinking": "", "reasoning": []},
                    deep=True,
                )

            elif (  # 跨网关、跨模型或跨代际时剥离旧推理与思考块，避免上游签名校验失败
                candidate.role == Role.ASSISTANT
                and (candidate.reasoning or candidate.thinking)
                and not self._can_replay_reasoning(candidate, current_gateway, current_model)
            ):
                candidate = candidate.model_copy(update={"thinking": "", "reasoning": []}, deep=True)

            elif candidate.tool_results and (session_index < text_limit or session_index < attachment_limit):  # 按出站水位剪枝旧工具长文本与附件，不改持久化历史
                candidate = prune_tool_results(
                    candidate,
                    prune_text=session_index < text_limit,
                    strip_attachments=session_index < attachment_limit,
                )
            projected.append(candidate)

        return projected

    def _format_summary_window_message(self, summary: str, offset: int) -> str:
        """拼装摘要窗口首条提示文本，在活跃轮跨偏移时保留原始目标及已被跨过的最新轮中转向约束。"""
        messages: list[Message] = self.session.messages
        anchor: int | None = None
        if self._summary_anchor is not None and self._summary_anchor[0] == summary and self._summary_anchor[1] == offset:
            anchor = self._summary_anchor[2]
        elif self.round_start < offset < len(messages) and self.round_prompt:
            anchor = self.round_start
        if anchor is None or not (0 < anchor < offset < len(messages)):
            return f"{SUMMARY_PREFIX}\n{summary}"

        goal_text: str = messages[anchor].content
        if not goal_text:
            return f"{SUMMARY_PREFIX}\n{summary}"
        if len(goal_text) > 4_000:
            goal_text = f"{goal_text[:3_000]}\n...[已省略]...\n{goal_text[-1_000:]}"

        sections: list[str] = [f"{SUMMARY_PREFIX}\n[当前任务原始目标]\n{goal_text}"]
        skipped_steers: list[str] = [
            msg.content.strip()
            for msg in messages[anchor + 1 : offset]
            if has_user_input(msg) and msg.content.strip()
        ]
        if skipped_steers:
            steer_block: str = "\n\n".join(skipped_steers[-3:])
            if len(steer_block) > 4_000:
                steer_block = f"{steer_block[:3_000]}\n...[已省略]...\n{steer_block[-1_000:]}"
            sections.append(f"[最新轮中转向要求（优先级高于原始目标）]\n{steer_block}")
        sections.append(f"[历史进展摘要]\n{summary}")
        return "\n\n".join(sections)

    def _get_request_messages(self) -> list[Message]:
        """构造发送给模型的请求消息（含摘要窗口、安全降级与出站剪枝投影）。"""
        messages: list[Message] = self.session.messages
        if not self.session.summary:
            return self._project_messages(messages)

        self._normalize_offset()
        summary_msg: Message = Message(role=Role.USER, content=self._format_summary_window_message(self.session.summary, self.session.offset))
        projected_tail: list[Message] = self._project_messages(messages[self.session.offset :], start_index=self.session.offset)
        return [messages[0], summary_msg, *projected_tail]

    def _build_plaintext_messages(self, messages: list[Message]) -> list[Message]:
        """构造仅含纯文本上下文的消息列表，供标题/摘要等派生请求使用。"""
        return build_plaintext_messages(messages)

    # --- 上下文剪枝、滚动摘要与溢出自愈 ---

    def _get_compaction_target(
        self, *, retain_tokens: int | None = None, max_preserve_start: int | None = None
    ) -> tuple[list[Message], int] | None:
        """返回工具配对平衡的可压缩旧消息切片及保留区间起点。"""
        self._normalize_offset()
        return select_compaction_cutoff(
            self.session.messages, offset=self.session.offset, keep_turns=max(1, self.profile.compaction_turns),
            retain_tokens=retain_tokens, max_preserve_start=max_preserve_start,
        )

    def _prune_context(
        self, prune_until: int, *, keep_turns: int | None = None,
        keep_recent_tools: int = 0, keep_recent_images: int = KEEP_RECENT_IMAGES,
    ) -> int:
        """推进出站剪枝水位（长文本截断与旧图剥离，不改写历史），返回新增处理条数。"""
        self._normalize_offset()
        self._pruned_until_index, self._pruned_attachments_until_index, count = advance_prune_watermarks(
            self.session.messages, offset=self.session.offset, prune_until=prune_until,
            text_watermark=self._pruned_until_index, attachment_watermark=self._pruned_attachments_until_index,
            keep_turns=self.profile.compaction_turns if keep_turns is None else keep_turns,
            keep_recent_tools=keep_recent_tools, keep_recent_images=keep_recent_images,
        )
        return count

    def _build_summary_request(
        self, messages_to_compact: list[Message], *, previous_summary: str | None = None,
        model_info_cache: _ModelInfoCache | None = None,
    ) -> Request:
        """构造单批滚动摘要的纯文本 Request。"""
        summary_messages: list[Message] = [self.session.messages[0]]
        prior: str = self.session.summary if previous_summary is None else previous_summary
        if prior:
            summary_messages.append(Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{prior}"))
        summary_messages.extend(messages_to_compact)
        summary_messages.append(Message(role=Role.USER, content=COMPACTION_PROMPT))

        return Request(
            model=self.session.model, messages=self._build_plaintext_messages(summary_messages),
            tool_schemas=[], temperature=1.0, max_tokens=self._resolve_max_tokens(model_info_cache),
            reasoning_effort=self._resolve_reasoning_effort(),
        )

    def _stream_summary_text(self, request: Request, *, usage: Usage | None = None) -> tuple[str | None, str | None]:
        """流式聚合摘要正文并累加用量，校验中止、截断与错误终态，返回 `(正文, 告警)`。"""
        if self._is_turn_aborted():
            return None, None

        parts: list[str] = []
        last_finish_reason: FinishReason | None = None
        error_message: str | None = None
        delta_stream: Generator[Delta] = self._stream_request(request, self.session.gateway_name)
        try:
            for delta in delta_stream:
                if self._is_turn_aborted():
                    return None, None
                if delta.usage and usage is not None:
                    _add_usage(usage, delta.usage)
                if delta.event == DeltaEvent.ERROR:
                    raw_msg: Any = delta.payload.get("message")
                    error_message = str(raw_msg) if raw_msg else "摘要流式请求报错"
                if delta.content:
                    parts.append(delta.content)
                if delta.finish_reason is not None:
                    last_finish_reason = delta.finish_reason
                if self._is_turn_aborted():
                    return None, None
        finally:
            if hasattr(delta_stream, "close"):
                delta_stream.close()

        if self._is_turn_aborted():
            return None, None
        if error_message:
            return None, sanitize_diagnostic(f"上下文压缩摘要生成失败: {error_message}")
        if last_finish_reason == FinishReason.LENGTH:
            return None, "上下文压缩摘要因长度限制被截断，已跳过压缩"
        if last_finish_reason != FinishReason.STOP:
            return None, "上下文压缩摘要生成异常结束，已跳过压缩"

        text: str = "".join(parts).strip()
        if not text:
            return None, "上下文压缩摘要返回空内容，已跳过压缩"
        return text, None

    def _summarize_context(
        self,
        messages_to_compact: list[Message],
        preserve_start: int,
        *,
        model_info_cache: _ModelInfoCache | None = None,
        usage: Usage | None = None,
    ) -> tuple[bool, str | None]:
        """执行纯文本滚动摘要（已知窗口超限时按平衡边界分批）并写回会话；失败返回告警。"""
        if self._is_turn_aborted():
            return False, None

        summary_input: list[Message] = [prune_tool_results(msg, strip_attachments=True) for msg in messages_to_compact]
        model_info: ModelInfo | None = self._resolve_model_info(model_info_cache, allow_list_models=True)
        input_budget: int | None = (
            resolve_summary_budget(
                self.engine, self.profile, self.session.gateway_name, self.session.model,
                model_info=model_info, reasoning_effort=self._resolve_reasoning_effort(),
            )
            if model_info is not None and model_info.context_window > 0
            else None
        )

        rolling_summary: str = self.session.summary
        chunks: list[list[Message]] = [summary_input]

        if input_budget is not None:
            overhead_msgs: list[Message] = [self.session.messages[0], Message(role=Role.USER, content=COMPACTION_PROMPT)]
            if rolling_summary:
                overhead_msgs.append(Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{rolling_summary}"))
            chunk_budget: int = max(1, input_budget - estimate_request_tokens(overhead_msgs) - COMPACTION_MAX_TOKENS)
            chunks = split_summary_chunks(summary_input, max_chunk_tokens=chunk_budget)

        try:
            for chunk in chunks:
                if self._is_turn_aborted():
                    return False, None
                request: Request = self._build_summary_request(chunk, previous_summary=rolling_summary, model_info_cache=model_info_cache)
                chunk_summary, summary_warning = self._stream_summary_text(request, usage=usage)
                if self._is_turn_aborted():
                    return False, None
                if chunk_summary is None:
                    return False, summary_warning
                rolling_summary = chunk_summary
        except Exception as exc:
            return False, sanitize_diagnostic(f"上下文压缩摘要生成失败: {type(exc).__name__}: {exc}")

        if self._is_turn_aborted():
            return False, None

        self._commit_compaction(rolling_summary, preserve_start)
        return True, None

    def _commit_compaction(self, summary: str, preserve_start: int) -> None:
        """更新压缩摘要、保留起点、用量有效水位、代际签名与剪枝水位并持久化会话（底层原子替换落盘）。"""
        self.session.summary = summary
        self.session.offset = preserve_start
        self._summary_anchor = (
            (summary, preserve_start, self.round_start)
            if self.round_start < preserve_start < len(self.session.messages) and self.round_prompt
            else None
        )
        self._usage_valid_from = len(self.session.messages)
        next_epoch: int = self.session.history_epoch + 1
        # 步间主动压缩与溢出自愈期间，仅对保留区间内原代际仍有效的同模型/同网关助手消息结转签名
        current_gateway, current_model = self._current_gateway_id(), self.session.model
        for msg in self.session.messages[max(preserve_start, self.round_start) :]:  # 仅扫描保留窗口与活跃轮交集，避免旧轮签名跨代泄漏
            if msg.role == Role.ASSISTANT and (msg.reasoning or msg.thinking) and self._can_replay_reasoning(msg, current_gateway, current_model):
                msg.history_epoch = next_epoch
        self.session.history_epoch = next_epoch

        if self._pruned_until_index <= preserve_start:
            self._pruned_until_index = 0
        if self._pruned_attachments_until_index <= preserve_start:
            self._pruned_attachments_until_index = 0
        self._save_session()

    def _round_upper_bound(self) -> int | None:
        """返回历史轮优先压缩的上界（当前活跃轮起点）；无可压缩历史轮时由活跃轮切点回退推进至本轮内部。"""
        return self.round_start if 1 <= self.round_start < len(self.session.messages) else None

    def _run_proactive_compaction(
        self, tool_schemas: list[ToolSchema], *, in_active_round: bool,
        fail_streak: int, model_info_cache: _ModelInfoCache, response_id: str,
    ) -> tuple[int, list[Delta]]:
        """执行轮前或步间主动压缩并更新失败冷却计数，返回 `(新失败计数, 待发 Delta 列表)`。"""
        usage: Usage = Usage()
        compacted, warning = self._maybe_compact_session(
            tool_schemas, in_active_round=in_active_round,
            allow_summarize=fail_streak < MAX_COMPACTION_FAIL_STREAK,
            model_info_cache=model_info_cache, usage=usage,
        )
        if self.aborted:
            return fail_streak, []
        next_streak: int = 0 if compacted else (fail_streak + 1 if warning else fail_streak)
        return next_streak, _compaction_deltas(response_id, usage, warning)

    def _maybe_compact_session(
        self, tool_schemas: list[ToolSchema] | None = None, *, in_active_round: bool = False,
        allow_summarize: bool = True, model_info_cache: _ModelInfoCache | None = None, usage: Usage | None = None,
    ) -> tuple[bool, str | None]:
        """按窗口预算或固定阈值执行剪枝与摘要压缩（支持轮前与单轮步间），返回 `(是否提交摘要, 失败告警)`。"""
        budget: CompactionBudget | None = None
        if self.profile.compaction_ratio is not None:
            model_info: ModelInfo | None = self._resolve_model_info(model_info_cache, allow_list_models=True)
            if model_info is not None and model_info.context_window > 0:
                budget = resolve_compaction_budget(
                    self.engine, self.profile, self.session.gateway_name, self.session.model,
                    model_info=model_info, reasoning_effort=self._resolve_reasoning_effort(),
                )
        # 步间主动压缩仅在配置了窗口比例且模型窗口已知时触发，保持纯 fixed_threshold 轮次边界语义
        if in_active_round and budget is None:
            return False, None

        fixed_threshold: int = self.profile.compaction_threshold
        if budget is None and fixed_threshold <= 0:
            return False, None

        last_input_tokens: int = self._last_input_tokens()
        schemas: list[ToolSchema] = tool_schemas if tool_schemas is not None else []
        if budget is None and last_input_tokens <= fixed_threshold:
            return False, None

        estimated_before: int = estimate_request_tokens(self._get_request_messages(), schemas)
        effective_threshold: int = (
            min(budget.threshold, fixed_threshold) if fixed_threshold > 0 else budget.threshold
        ) if budget is not None else fixed_threshold
        if budget is not None and max(last_input_tokens, estimated_before) < effective_threshold:
            return False, None

        # 先在出站投影层剪枝超长旧工具输出（步间保护近期工具结果），降压达标则跳过 LLM 摘要
        keep_recent_tools: int = KEEP_RECENT_TOOLS if in_active_round else 0
        if self._prune_context(len(self.session.messages), keep_recent_tools=keep_recent_tools) > 0:
            estimated_after: int = estimate_request_tokens(self._get_request_messages(), schemas)
            adjusted_last: int = max(0, last_input_tokens - max(0, estimated_before - estimated_after))
            relieved: bool = max(adjusted_last, estimated_after) < effective_threshold if budget is not None else adjusted_last <= fixed_threshold
            if relieved:
                return False, None

        if not allow_summarize:
            return False, None

        # 再在历史用户轮平衡边界生成滚动摘要；单轮长任务步间无更早轮次时回退至本轮早期工具步
        retain_tokens: int | None = budget.retain_tokens if budget is not None else None
        target = self._get_compaction_target(retain_tokens=retain_tokens, max_preserve_start=self._round_upper_bound())
        if not target and in_active_round and retain_tokens is not None:
            target = select_round_cutoff(self.session.messages, offset=self.session.offset, retain_tokens=retain_tokens)
        if not target:
            return False, None

        return self._summarize_context(*target, model_info_cache=model_info_cache, usage=usage)

    def _active_steer_indices(self) -> tuple[int | None, int | None]:
        """返回活跃轮有效窗口内 `(最近一条真实转向消息下标, 最早一条带附件转向消息下标)`。"""
        start_index: int = max(self.session.offset, self.round_start + 1)
        latest_steer: int | None = None
        earliest_attachment_steer: int | None = None
        for idx in range(start_index, len(self.session.messages)):
            msg: Message = self.session.messages[idx]
            if not has_user_input(msg):
                continue
            latest_steer = idx
            if msg.attachments and earliest_attachment_steer is None:
                earliest_attachment_steer = idx
        return latest_steer, earliest_attachment_steer

    def _compact_for_overflow(
        self,
        *,
        model_info_cache: _ModelInfoCache | None = None,
        usage: Usage | None = None,
    ) -> tuple[bool, str | None, str]:
        """遭遇上下文溢出时执行被动剪枝、滚动摘要与失败确定性降级，返回 `(是否有效缓解, 告警文案, 告警码)`。"""
        estimated_before: int = estimate_request_tokens(self._get_request_messages())
        pruned_count: int = self._prune_context(len(self.session.messages), keep_turns=1, keep_recent_tools=1, keep_recent_images=1)
        target = self._get_compaction_target(retain_tokens=0, max_preserve_start=self._round_upper_bound())
        if not target and pruned_count == 0:
            target = select_round_cutoff(self.session.messages, offset=self.session.offset, retain_tokens=0)

        compacted: bool = False
        warning: str | None = None
        if target:
            compacted, warning = self._summarize_context(*target, model_info_cache=model_info_cache, usage=usage)
            if self._is_turn_aborted():
                return False, None, "compaction_failed"

        # 若前期剪枝或旧轮摘要未实现实质降压（如极短旧历史 + 本轮单步超大输出），允许追加剪枝最新超长输出
        estimated_after: int = estimate_request_tokens(self._get_request_messages())
        if (not compacted and pruned_count == 0) or (estimated_before > 0 and estimated_after >= int(estimated_before * 0.85)):
            pruned_count += self._prune_context(len(self.session.messages), keep_turns=1, keep_recent_tools=0, keep_recent_images=1)
            estimated_after = estimate_request_tokens(self._get_request_messages())

        if compacted:
            return True, None, "compaction_failed"
        if self._is_turn_aborted():
            return False, None, "compaction_failed"

        # 仅在被动溢出遭遇摘要失败且剪枝不足以缓解时确定性降级：保护活跃转向并验证真实净缩减
        pruned_sufficient: bool = pruned_count > 0 and (
            estimated_before <= 0 or estimated_after < int(estimated_before * 0.85)
        )
        if not pruned_sufficient and target is not None and warning is not None:
            dropped_start: int = self.session.offset
            _, preserve_start = target

            # 保护活跃轮中的真实转向输入：带附件转向为硬上界绝不越过，纯文本转向优先保留于尾部
            latest_steer, earliest_attachment_steer = self._active_steer_indices()
            if earliest_attachment_steer is not None:
                if preserve_start > earliest_attachment_steer:
                    guarded_attachment = select_round_cutoff(
                        self.session.messages, offset=dropped_start, retain_tokens=0, max_preserve_start=earliest_attachment_steer
                    )
                    if guarded_attachment is None:
                        return pruned_count > 0, warning, "compaction_failed"
                    preserve_start = guarded_attachment[1]
            elif latest_steer is not None and preserve_start > latest_steer:
                guarded = select_round_cutoff(
                    self.session.messages, offset=dropped_start, retain_tokens=0, max_preserve_start=latest_steer
                )
                if guarded is not None:
                    preserve_start = guarded[1]

            degraded_summary: str = build_degraded_summary(
                self.session.summary, dropped_start=dropped_start, dropped_end=preserve_start
            )
            candidate_msgs: list[Message] = [
                self.session.messages[0],
                Message(role=Role.USER, content=self._format_summary_window_message(degraded_summary, preserve_start)),
                *self._project_messages(self.session.messages[preserve_start:], start_index=preserve_start),
            ]
            if estimate_request_tokens(candidate_msgs) >= estimated_after:
                return pruned_count > 0, warning, "compaction_failed"

            if self._is_turn_aborted():
                return False, None, "compaction_failed"
            self._commit_compaction(degraded_summary, preserve_start)
            reason_brief: str = sanitize_diagnostic(warning, max_len=180)
            degraded_msg: str = (
                f"上下文溢出自愈降级：已跳过 msg #{dropped_start}..#{preserve_start - 1} 的历史消息"
                f"（原始历史仍保留在会话记录中）；原因：{reason_brief}"
            )
            return True, sanitize_diagnostic(degraded_msg), "compaction_degraded"

        return pruned_count > 0, warning, "compaction_failed"

    # --- 流式收集、工具调度与并发收尾 ---

    def _apply_delta(self, step: StepResult, delta: Delta) -> None:
        """将单个流式 Delta 增量归并到当前步的聚合结果中。"""
        if delta.id and not step.id:
            step.id = delta.id
        if delta.content:
            step.content += delta.content
        if delta.thinking:
            step.thinking += delta.thinking
        if delta.reasoning:
            merge_reasoning(step.reasoning, delta.reasoning)
        if delta.tool_calls:
            step.tool_calls.extend(tool_call.model_copy(deep=True) for tool_call in delta.tool_calls)
        if delta.usage:
            step.has_usage = True
            _add_usage(step.usage, delta.usage)
        if delta.finish_reason:
            step.finish_reason = delta.finish_reason

    def _get_spill_dir(self) -> Path | None:
        """返回当前会话私有的溢写目录路径（不创建目录，拒绝链接重定向与非法会话名）。"""
        return resolve_session_spill_dir(getattr(self.engine, "home_dir", None), self.session.id)

    def _build_subagent_context(self, *, cancel_event: threading.Event | None = None) -> SubagentContext:
        """构造当前工具执行期的父代理快照，透传每轮独立取消信号、深度与只读白名单。"""
        active: SubagentContext | None = get_active_subagent_context()
        parent_aborted = active.aborted_check if active is not None else None
        turn_cancel: threading.Event = self._cancel_event if cancel_event is None else cancel_event

        def _is_aborted() -> bool:
            return turn_cancel.is_set() or (parent_aborted() if parent_aborted is not None else False)

        return SubagentContext(
            engine=self.engine, parent_profile=self.profile, parent_gateway_name=self.session.gateway_name,
            parent_model=self.session.model, parent_reasoning_effort=self._resolve_reasoning_effort(),
            parent_approve=self.approve, parent_spill_dir=self._get_spill_dir(), parent_path_policy=self._path_policy,
            depth=active.depth if active is not None else 0,
            max_depth=active.max_depth if active is not None else DEFAULT_MAX_SUBAGENT_DEPTH,
            force_read_only=active.force_read_only if active is not None else False,
            allowed_tools=active.allowed_tools if active is not None else None, aborted_check=_is_aborted,
        )

    def _evaluate_tool_access(
        self, tool_call: ToolCall, allowed_tools: tuple[str, ...] | None = None
    ) -> tuple[ToolResult | None, bool]:
        """校验子代理边界、工具白名单与目录可用性，返回 `(拒绝结果或 None, 是否属于协议错误)`。"""
        allowed: tuple[str, ...] = (
            tuple(dict.fromkeys(schema.name for schema in self._get_tool_schemas())) if allowed_tools is None else allowed_tools
        )
        has_tool: Any = getattr(self.engine, "has_tool", None)
        safe_name: str = sanitize_diagnostic(tool_call.name, max_len=MAX_TOOL_NAME_HINT_CHARS)

        # 子代理越界与未授权工具属于协议错误；轮中目录临时下线不计入协议熔断
        is_protocol_error: bool = False
        reason: str | None = validate_subagent_tool_call(self.engine, tool_call)
        if reason is not None:
            is_protocol_error = True
        elif tool_call.name not in allowed:
            reason = f"工具 [{safe_name}] 未被当前会话授权或不存在"
            is_protocol_error = True
        elif callable(has_tool) and not has_tool(tool_call.name):
            reason = f"工具 [{safe_name}] 当前已不可用或已从目录移除"

        if reason is None:
            return None, False
        live_allowed: tuple[str, ...] = tuple(name for name in allowed if has_tool(name)) if callable(has_tool) else allowed
        denied: ToolResult = ToolResult(
            id=tool_call.id, name=tool_call.name, content=_format_tool_denied_message(reason, live_allowed), is_error=True
        )
        return denied, is_protocol_error

    def _execute_tool(
        self, tool_call: ToolCall, *, allowed_tools: tuple[str, ...] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolResult:
        """执行单个工具调用，强制校验子代理边界与 Profile 工具白名单，再绑定会话上下文执行。"""
        denied: ToolResult | None = self._evaluate_tool_access(tool_call, allowed_tools)[0]
        if denied is not None:
            return denied

        try:
            # 通过 ContextVar 透传溢写目录、子代理快照与交互处理器
            subagent_context: SubagentContext = self._build_subagent_context(cancel_event=cancel_event)
            with (
                use_spill_dir(self._get_spill_dir()),
                use_subagent_context(subagent_context),
                use_ask_handler(self.ask_handler) if self.ask_handler is not None else nullcontext(),
            ):
                # 最终执行前仅以只读方式复核本轮与祖先取消信号，绝不在工具线程调用 abort_stream() 污染后续新轮
                if subagent_context.aborted_check is not None and subagent_context.aborted_check():
                    return ToolResult(id=tool_call.id, name=tool_call.name, content=f"工具 [{tool_call.name}] 已中止，未执行", is_error=True)
                kwargs: dict[str, Any] = {"path_policy": self._path_policy} if self._path_policy is not None else {}
                return self.engine.execute_tool(tool_call, **kwargs)
        except Exception as exc:
            msg: str = sanitize_diagnostic(f"工具 [{tool_call.name}] 执行失败: {type(exc).__name__}: {exc}")
            return ToolResult(id=tool_call.id, name=tool_call.name, content=msg, is_error=True)

    def _get_tool_schemas(self) -> list[ToolSchema]:
        """查询当前 profile 声明的工具 Schema 列表（启用技能时追加去重后的 get_skill）。"""
        schemas: list[ToolSchema] = self.engine.get_tool_schemas(self.profile.tools)
        if self.profile.use_skills:
            known: dict[str, str] = (
                parse_skill_catalog(self.session.messages[0].content)
                if self.session.messages and self.session.messages[0].role == Role.SYSTEM
                else {}
            )
            # 探测参数签名以兼容 L1/L2 中仅实现零参 get_skill_schema() 的轻量引擎测试桩
            get_skill_schema = self.engine.get_skill_schema
            skill_schema: ToolSchema | None = (
                get_skill_schema(known_descriptions=known)
                if "known_descriptions" in inspect.signature(get_skill_schema).parameters
                else get_skill_schema()
            )
            if skill_schema is not None:
                schemas.append(skill_schema)
        return schemas

    def _is_concurrent_tool(self, tool_call: ToolCall, *, allowed_tools: tuple[str, ...] | None = None) -> bool:
        """判断单次工具调用是否允许进入只读并发批次（未授权、坏 JSON、可写 subagent 与写/未知工具均串行）。"""
        if tool_call.parse_error or (allowed_tools is not None and tool_call.name not in allowed_tools):
            return False
        if tool_call.name == SUBAGENT_TOOL_NAME and tool_call.arguments.get("read_only", True) is not True:
            return False
        checker: Any = getattr(self.engine, "is_tool_concurrency_safe", None)
        return bool(checker(tool_call.name)) if callable(checker) else False

    def _partition_tool_batches(
        self, calls: list[ToolCall], *, allowed_tools: tuple[str, ...] | None = None
    ) -> list[list[tuple[int, ToolCall]]]:
        """将单轮工具调用切分为连续只读可并发批次与独占串行屏障批次。"""
        batches: list[list[tuple[int, ToolCall]]] = []
        last_concurrent: bool = False
        for index, call in enumerate(calls):
            is_concurrent: bool = self._is_concurrent_tool(call, allowed_tools=allowed_tools)
            if is_concurrent and last_concurrent:
                batches[-1].append((index, call))
            else:
                batches.append([(index, call)])
            last_concurrent = is_concurrent
        return batches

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
            error_content = sanitize_diagnostic(f"工具 [{tool_call.name}] 审批回调异常，已拒绝执行: {type(exc).__name__}: {exc}")
        else:
            if inspect.iscoroutine(decision):
                decision.close()
            if not isinstance(decision, bool):
                error_content = sanitize_diagnostic(
                    f"工具 [{tool_call.name}] 审批回调返回值必须为 bool，实际为 {type(decision).__name__}，已拒绝执行"
                )
            elif not decision:
                error_content = default_deny

        if error_content is None:
            return None
        return ToolResult(id=tool_call.id, name=tool_call.name, content=error_content, is_error=True)

    def _record_tool_start(self, batch: _PendingToolBatch, index: int, tool_call: ToolCall) -> None:
        """记录单个工具调用进入追踪开始态，确保与 on_tool_end 成对闭合。"""
        batch.traced_start_indices.add(index)
        self.tracer.on_tool_start(tool_call)

    def _record_tool_end(self, batch: _PendingToolBatch, index: int, result: ToolResult) -> None:
        """确保单个工具调用下标仅触发一次 LogTracer.on_tool_end()。"""
        if index not in batch.traced_end_indices:
            batch.traced_end_indices.add(index)
            self.tracer.on_tool_end(result)

    def _execute_tool_batch(
        self, items: list[tuple[int, ToolCall]], pending_tools: _PendingToolBatch,
        *, allowed_tools: tuple[str, ...] | None = None,
    ) -> None:
        """执行本批次已放行的工具调用：单项直接串行执行，多项经有界线程池并发执行。"""
        if not items:
            return
        if len(items) == 1:
            index, tool_call = items[0]
            pending_tools.in_flight_indices.add(index)
            pending_tools.results[index] = self._execute_tool(tool_call, allowed_tools=allowed_tools, cancel_event=self._cancel_event)
            pending_tools.in_flight_indices.discard(index)
            return
        self._run_concurrent_tools(items, pending_tools, allowed_tools=allowed_tools)

    def _run_concurrent_tools(  # noqa: C901
        self, items: list[tuple[int, ToolCall]], pending_tools: _PendingToolBatch,
        *, allowed_tools: tuple[str, ...] | None = None,
    ) -> None:
        """在有界线程池内并发执行同批次只读工具，捕获本轮不可重置取消信号并透传 ContextVar。"""
        turn_cancel: threading.Event = self._cancel_event
        executor: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=min(len(items), MAX_TOOL_CONCURRENCY), thread_name_prefix="vnag-tool")
        future_to_index: dict[Future[ToolResult | None], int] = {}
        aborted_or_failed: bool = False

        active_parent = get_active_subagent_context()
        parent_aborted_check = active_parent.aborted_check if active_parent is not None else None

        def _run_if_active(call: ToolCall) -> ToolResult | None:
            if turn_cancel.is_set() or (parent_aborted_check is not None and parent_aborted_check()):
                return None
            return self._execute_tool(call, allowed_tools=allowed_tools, cancel_event=turn_cancel)

        try:
            for index, tool_call in items:
                if self._is_turn_aborted(turn_cancel):
                    aborted_or_failed = True
                    break
                context: contextvars.Context = contextvars.copy_context()  # 为每个工作线程复制独立 ContextVar 快照
                pending_tools.in_flight_indices.add(index)
                future_to_index[executor.submit(context.run, _run_if_active, tool_call)] = index

            pending: set[Future[ToolResult | None]] = set(future_to_index.keys())
            while pending and not aborted_or_failed:
                if self._is_turn_aborted(turn_cancel):
                    aborted_or_failed = True
                    break
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)  # 短超时轮询以便及时响应外部中止
                for future in done:
                    index = future_to_index[future]
                    result: ToolResult | None = future.result()
                    pending_tools.in_flight_indices.discard(index)
                    if result is not None:
                        pending_tools.results[index] = result
        except BaseException:
            aborted_or_failed = True
            turn_cancel.set()
            raise
        finally:
            if aborted_or_failed:
                for future, index in future_to_index.items():
                    if index not in pending_tools.in_flight_indices:
                        continue
                    if future.cancel():
                        pending_tools.in_flight_indices.discard(index)
                    elif future.done() and not future.cancelled() and future.exception() is None:
                        settled: ToolResult | None = future.result()
                        pending_tools.in_flight_indices.discard(index)
                        if settled is not None:
                            pending_tools.results[index] = settled

            executor.shutdown(wait=not aborted_or_failed, cancel_futures=aborted_or_failed)  # 中止时不阻塞等待卡住的后台线程

    def _close_pending_tools(self, batch: _PendingToolBatch) -> None:
        """按原调用序为中止时未结算工具补齐闭合错误结果，仅对已启动项补写 on_tool_end。"""
        closed_results: list[ToolResult] = []
        for index, tool_call in enumerate(batch.calls):
            result: ToolResult | None = batch.results[index]
            if result is None:
                content: str = (
                    f"工具 [{tool_call.name}] 在执行过程中被中止，执行结果未知"
                    if index in batch.in_flight_indices
                    else f"工具 [{tool_call.name}] 已中止，未执行"
                )
                result = ToolResult(id=tool_call.id, name=tool_call.name, content=content, is_error=True)
            if index in batch.traced_start_indices:
                self._record_tool_end(batch, index, result)
            closed_results.append(result)

        self.session.messages.append(Message(role=Role.USER, tool_results=closed_results))

    def _finalize_stream(
        self, checkpoint: int, pending_tools: _PendingToolBatch | None, *, skip_save: bool = False
    ) -> None:
        """
        流式结束后的清理：闭合未结算工具或回滚未完成响应，并原子持久化会话。

        当工具调用已入历史并在执行阶段中止时，保留该轮助手消息与已完成工具结果，
        按原调用序补齐未结算工具的闭合错误结果；当流式生成尚未入历史即中止时，
        回滚 checkpoint 之后的残留消息并仅保留可展示的正文与思考。
        """
        if self.aborted:
            if pending_tools is not None:
                self._close_pending_tools(pending_tools)
            else:
                if len(self.session.messages) > checkpoint:
                    del self.session.messages[checkpoint:]

                step: StepResult | None = self.current_step
                if step and (step.content or step.thinking):
                    self.session.messages.append(_step_to_message(step, complete=False))
                elif self.session.messages and is_continuation_message(self.session.messages[-1]):
                    # 续写步尚未产生任何内容即中止/出错时清理末尾悬挂内部续写提示
                    self.session.messages.pop()
                self._clamp_watermarks(len(self.session.messages))

        self.current_step = None
        if not skip_save:
            self._save_session()


# --- AgentTool：将 Profile 封装为单入参子智能体工具 ---


class AgentTool:
    """智能体工具：将 Profile 封装为单入参可调用工具，每次调用使用独立临时会话。"""

    def __init__(
        self, engine: "AgentEngine", profile: Profile, model: str,
        name: str = "", description: str = "", *, gateway_name: str | None = None,
    ) -> None:
        """初始化智能体工具，可选通过 gateway_name 指定子智能体路由网关。"""
        resolved_name: str = (name or profile.name).replace("_", "-")
        self.name: str = f"agent_{resolved_name}"
        self.description: str = description or f"调用智能体 [{profile.name}] 处理任务"

        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.model: str = model
        self.gateway_name: str = gateway_name or ""

        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {"prompt": {"type": "string", "description": "发送给智能体的提示词"}},
            "required": ["prompt"],
        }

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema。"""
        return ToolSchema(name=self.name, description=self.description, parameters=self.parameters)

    def execute(self, prompt: str, *, path_policy: PathPolicy | None = None) -> str:
        """执行子智能体任务，继承活跃父会话审批与中止信号并在退出时自动释放临时会话与日志句柄。"""
        validate_path_policy(path_policy)
        active_context: SubagentContext | None = get_active_subagent_context()
        parent_approve: ToolApproveCallback | None = active_context.parent_approve if active_context is not None else None
        parent_aborted: Callable[[], bool] | None = active_context.aborted_check if active_context is not None else None
        if parent_aborted is not None and parent_aborted():
            raise ToolError(f"智能体工具 [{self.name}] 任务已随父会话中止")

        # 动态探测 register 参数，向后兼容覆写旧版两参数 create_agent(profile, save=False) 的引擎子类
        params = inspect.signature(self.engine.create_agent).parameters
        accepts_register: bool = "register" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        kwargs: dict[str, Any] = {}
        if self.gateway_name:
            kwargs["gateway_name"] = self.gateway_name
        if accepts_register:
            kwargs["register"] = False
        if parent_approve is not None:
            kwargs["approve"] = parent_approve
        if path_policy is not None:
            kwargs["path_policy"] = path_policy.with_spill_dir(None)  # 剥离父 spill_dir，子会话按独立边界溢写

        agent: TaskAgent = self.engine.create_agent(self.profile, save=False, **kwargs)
        try:
            agent.set_model(self.model)
            with use_spill_dir(None):  # 清空外层溢写上下文，防止父会话溢写目录透传给子智能体
                collected = collect_child_stream(
                    agent, prompt, aborted_check=parent_aborted,
                    error_fallback="子智能体流式响应报错", warning_prefix="子智能体触发告警",
                )
            if collected.aborted or (parent_aborted is not None and parent_aborted()):
                raise ToolError(f"智能体工具 [{self.name}] 任务已随父会话中止")
            if collected.fatal_errors or collected.finish_reason in (FinishReason.ERROR, FinishReason.UNKNOWN):
                reason: str = "; ".join(collected.fatal_errors) if collected.fatal_errors else f"模型以 {collected.finish_reason} 状态结束"
                raise ToolError(sanitize_diagnostic(f"智能体工具 [{self.name}] 执行异常: {reason}"))
            return collected.content
        finally:
            if not accepts_register:
                agents_map: Any = getattr(self.engine, "_agents", None)
                if isinstance(agents_map, dict) and agents_map.get(agent.id) is agent:
                    agents_map.pop(agent.id, None)
            agent.close()
