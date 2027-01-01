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
    MAX_REPEAT_TOOL_CALLS as MAX_REPEAT_TOOL_CALLS,
    SUMMARY_PREFIX as SUMMARY_PREFIX,
    TITLE_PROMPT as TITLE_PROMPT,
    TRUNCATED_ASSISTANT_PLACEHOLDER,
    CompactionBudget, SummaryAnchor, advance_prune_watermarks,
    build_plaintext_messages, estimate_request_tokens, format_summary_window,
    has_user_input, is_context_update_message,
    is_positive_int, merge_reasoning, plan_repeat_limit,
    prune_tool_results, resolve_compaction_budget, resolve_max_tokens,
    resolve_model_info, resolve_summary_budget, resolve_thinking_budget,
    select_compaction_cutoff, select_round_cutoff, split_summary_chunks,
    validate_fork_prefix,
)
from .constant import FATAL_WARNING_CODES, DeltaEvent, FinishReason, Role, WarningCode
from .gateway import sanitize_diagnostic
from .instructions import ProjectInstructions
from .interaction import (
    AskHandler, ToolContext, active_dispatching_call, active_tool_context, get_ask_handler,
    get_cancel_check, is_ask_handler_disabled, use_ask_handler,
)
from .local import LocalTool, is_async_callable
from .object import (
    Attachment, Delta, Message, ModelInfo, Profile, Request, Response,
    Session, SubagentProgressCallback, ToolCall, ToolError, ToolResult, ToolSchema, Usage,
)
from .policy import PathPolicy, get_active_path_policy, validate_path_policy
from .profile import (
    build_runtime_context,
    extract_runtime_cwd,
    is_dynamic_prompt_profile, resolve_session_prompt, sync_runtime_context,
)
from .progress import SubagentReporter, SubagentRun
from .retry import MAX_TRANSIENT_RETRIES, compute_retry_delay, is_context_overflow_error, is_transient_error
from .skill import SkillManager, parse_skill_catalog
from .spill import resolve_session_spill_dir, use_spill_dir
from .task import TaskOwner
from .subagent import (
    DELEGATE_TOOL_NAME, ToolDirectory,
    collect_child_stream as collect_child_stream,
    commit_task_notice, is_task_notice, progress_scope, run_role, task_notice, tool_scope,
    wait_for_tool_cleanup,
)
from .storage import SessionLease
from .tracer import LogTracer, remove_file_sink

if TYPE_CHECKING:
    from .engine import AgentEngine

type ToolApproveCallback = Callable[[ToolCall], bool]
# 模型能力元数据缓存，键序：(生效网关标识, 模型 ID, 是否允许触发 list_models 在线发现)
type _ModelInfoCache = dict[tuple[str, str, bool], ModelInfo | None]

MAX_TOOL_CONCURRENCY: Final[int] = 8  # 单批次并发安全工具的线程数上限
MAX_PROTOCOL_ERROR_STREAK: Final[int] = 3  # 连续整批协议错误触发熔断的阈值
MAX_COMPACTION_FAIL_STREAK: Final[int] = 2  # 单轮连续主动摘要失败触发冷却的阈值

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
        role=Role.ASSISTANT, content=step.content, thinking=step.thinking, usage=step.usage,
        reasoning=step.reasoning if complete else [], tool_calls=step.tool_calls if complete else [],
        source_gateway=step.source_gateway, source_model=step.source_model, history_epoch=step.history_epoch,
    )


@dataclass
class _PendingToolBatch:
    """保存已入历史的单步全部工具调用及其结算与追踪状态。"""

    calls: list[ToolCall]
    step: int
    progress: SubagentReporter
    model_names: list[str] = field(init=False)
    results: list[ToolResult | None] = field(init=False)  # 与 calls 按下标配对，None 表示尚无结果

    # 审批前已通知追踪器，实际派发后才可能产生外部副作用。
    in_flight_indices: set[int] = field(default_factory=set, init=False)   # 已派发，结果尚未确认
    open_trace_indices: set[int] = field(default_factory=set, init=False)  # 已开始追踪，尚未通知结束

    def __post_init__(self) -> None:
        """为本步每个工具调用预留结果槽位。"""
        self.model_names = [call.name for call in self.calls]
        self.results = [None] * len(self.calls)

    def subagent_run(self, index: int, *, concurrent: bool) -> SubagentRun | None:
        """只给已放行的直接委派创建进度记录，工作线程无需持有整批调用。"""
        if self.model_names[index] != DELEGATE_TOOL_NAME or self.progress.callback is None:
            return None
        return self.progress.run(self.step, index, self.calls[index], concurrent=concurrent)

    def model_results(self) -> list[ToolResult]:
        """按位置恢复模型调用名，空 ID 或重复 ID 均不影响配对。"""
        results: list[ToolResult] = []
        for name, result in zip(self.model_names, self.results, strict=True):
            if result is None:
                continue

            # 固定角色按实际工具名执行，回给模型时仍须用它请求的 delegate。
            if result.name != name:
                result = result.model_copy(update={"name": name})
            results.append(result)

        return results

    def settle(self, index: int, result: ToolResult | None) -> None:
        """由派发线程回填已返回的结果，派发后未执行的调用留待中止时补齐。"""
        self.results[index] = result
        self.in_flight_indices.discard(index)


def _build_truncated_tool_result(tool_call: ToolCall) -> ToolResult:
    """为长度截断响应中的工具调用构造带截断归因提示的 fail-closed 错误结果。"""
    safe_name: str = sanitize_diagnostic(tool_call.name, max_len=MAX_TOOL_NAME_HINT_CHARS)
    detail: str = sanitize_diagnostic(tool_call.parse_error) if tool_call.parse_error else f"工具 [{safe_name}] 因响应被截断未执行。"
    return ToolResult(id=tool_call.id, name=tool_call.name, content=f"{detail}\n{TOOL_ARG_LENGTH_HINT}", is_error=True)


def _build_repeat_skipped_tool_result(tool_call: ToolCall, repeat_count: int) -> ToolResult:
    """为连续重复调用触达硬上限后同批剩余的工具调用构造未执行错误结果。"""
    safe_name: str = sanitize_diagnostic(tool_call.name, max_len=MAX_TOOL_NAME_HINT_CHARS)
    content: str = f"工具 [{safe_name}] 因连续重复调用达到上限 ({repeat_count} 次) 未执行"
    return ToolResult(id=tool_call.id, name=tool_call.name, content=content, is_error=True)


def _tool_start_delta(response_id: str, tool_call: ToolCall) -> Delta:
    """构造工具调用的 TOOL_START 起始帧，预置失败的调用也会发出此帧。"""
    return Delta(id=response_id, event=DeltaEvent.TOOL_START, payload={"id": tool_call.id, "name": tool_call.name})


def _tool_end_delta(response_id: str, tool_call: ToolCall, *, success: bool) -> Delta:
    """构造工具结算完成的 TOOL_END 事件帧。"""
    payload: dict[str, Any] = {"id": tool_call.id, "name": tool_call.name, "success": success}
    return Delta(id=response_id, event=DeltaEvent.TOOL_END, payload=payload)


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


def _warning_delta(response_id: str, message: str, *, code: WarningCode, **extra: Any) -> Delta:
    """构造带稳定告警码的 WARNING 结构化事件 Delta。"""
    return Delta(
        id=response_id or str(uuid4()),
        event=DeltaEvent.WARNING,
        payload={"code": code.value, "message": message, **extra},
    )


def _finish_warning(response_id: str, reason: FinishReason | None) -> Delta | None:
    """无工具调用且未正常停止时，按结束原因生成告警。"""
    match reason:
        case FinishReason.LENGTH:
            return _warning_delta(response_id, "模型输出因长度限制被截断", code=WarningCode.LENGTH_TRUNCATION)
        case FinishReason.TOOL_CALLS:
            return _warning_delta(
                response_id, "模型返回了工具调用结束状态但未提供任何工具调用", code=WarningCode.EMPTY_TOOL_CALLS
            )
        case FinishReason.UNKNOWN | FinishReason.ERROR | None:
            return _warning_delta(response_id, "模型以非预期结束原因结束", code=WarningCode.UNEXPECTED_FINISH_REASON)
    return None


def _compaction_deltas(response_id: str, usage: Usage, warning: str | None) -> list[Delta]:
    """按非零摘要用量与失败告警构造压缩阶段待发送的 Delta 列表。"""
    deltas: list[Delta] = []
    if usage.total_input_tokens > 0 or usage.output_tokens > 0:
        deltas.append(Delta(id=response_id or str(uuid4()), usage=usage))
    if warning:
        deltas.append(_warning_delta(response_id, warning, code=WarningCode.COMPACTION_FAILED))
    return deltas


def _validate_callback(callback: object, name: str) -> None:
    """校验可选同步回调为同步可调用对象，拒绝非可调用或 async 协程/异步生成器。"""
    if callback is None:
        return
    if not callable(callback):
        raise TypeError(f"{name} 必须为可调用对象或 None，实际为 {type(callback).__name__}")
    if is_async_callable(callback):
        raise TypeError(f"{name} 仅支持同步可调用对象，不支持 async 协程或异步生成器")


class _ContextCheckpoint:
    """保存摘要提交可能改动的窗口位置，不复制历史消息。"""

    def __init__(self, agent: "TaskAgent") -> None:
        self.window: tuple[int, SummaryAnchor | None] = agent.session.offset, agent._summary_anchor
        self.usage: int = agent._usage_valid_from
        self.pruning: tuple[int, int] = agent._pruned_until_index, agent._pruned_attachments_until_index

    def restore(self, agent: "TaskAgent") -> None:
        """写入失败时恢复原实例的请求窗口。"""
        agent.session.offset, agent._summary_anchor = self.window
        agent._usage_valid_from = self.usage
        agent._pruned_until_index, agent._pruned_attachments_until_index = self.pruning


class TaskAgent:
    """标准任务智能体：编排单个会话的 ReAct 流式对话、工具调度、上下文压缩与持久化。"""

    log_content: bool = True  # SDK 延续详细追踪，窗口宿主关闭正文日志

    def __init__(
        self, engine: "AgentEngine", profile: Profile, session: Session, save: bool = False,
        *, approve: ToolApproveCallback | None = None, ask_handler: AskHandler | None = None,
        on_subagent_progress: SubagentProgressCallback | None = None,
        path_policy: PathPolicy | None = None, storage_revision: str | None = None,
    ) -> None:
        """初始化任务智能体，可选通过 approve / ask_handler / path_policy 绑定会话级回调与路径策略。"""
        _validate_callback(approve, "approve")
        _validate_callback(ask_handler, "ask_handler")
        _validate_callback(on_subagent_progress, "on_subagent_progress")
        validate_path_policy(path_policy)

        # 核心依赖与持久化配置
        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.session: Session = session
        self.storage_revision: str | None = storage_revision
        self.lease: SessionLease = SessionLease(engine.session_store, session.id)
        self._task_owner: TaskOwner = TaskOwner(session.id)
        self.save: bool = save  # 是否在关键状态节点将 session 原子落盘

        # 会话级回调、路径边界与日志追踪
        self.approve: ToolApproveCallback | None = approve
        # 普通审批可按工具名记住授权，放宽路径范围必须单独确认本次调用。
        self.approve_file_escalation: ToolApproveCallback | None = None
        self.background_approval: Callable[[], ToolApproveCallback] | None = None  # 提交时固定后台审批策略
        self.ask_handler: AskHandler | None = ask_handler
        self.on_subagent_progress: SubagentProgressCallback | None = on_subagent_progress
        self._project_snapshot: ProjectInstructions | None = None  # 仅保存本次授权的正文，历史中只记录来源
        self._path_policy: PathPolicy | None = path_policy  # 会话显式路径边界，None 时回退引擎默认策略
        self._tracer: LogTracer | None = None  # 延迟创建，避免仅浏览历史会话时打开日志文件

        # 在途执行、中止控制与轻量内存转向队列
        self.current_step: StepResult | None = None  # 当前流式推理步聚合态，供异常或中止时保留正文
        self.aborted: bool = False
        self._cancel_event: threading.Event = threading.Event()  # 本轮取消信号，透传给并发工具与子代理
        self._busy_lock: threading.Lock = threading.Lock()  # 串行化推理、手动压缩和项目指令变更，竞争时立即报错
        self._steer_lock: threading.Lock = threading.Lock()  # 保护 _streaming 与内存 _steer_queue 的并发访问
        self._steer_queue: deque[Message] = deque()  # 活跃轮次内存转向队列（不落盘、中止即清空）
        self._streaming: bool = False  # 仅在活跃 stream() 受理窗口内为 True，防止空闲期残留孤立转向消息
        self._remaining_steer_budget: int = 0  # 本轮剩余可消费的转向次数上限（受 _steer_lock 保护）

        # 轮次输入与历史锚点。指南随本轮退出清除，不写入会话或摘要。
        self._turn_skill: str = ""
        self.round_prompt: str = ""
        self.round_start: int = 0  # 最后一轮用户输入在 session.messages 中的起始下标
        self._summary_anchor: SummaryAnchor | None = None

        # 出站剪枝与压缩后用量的有效范围
        self._pruned_until_index: int = 0  # 出站投影已截断长工具文本的消息下标水位
        self._pruned_attachments_until_index: int = 0  # 出站投影已剥离旧工具附件的消息下标水位
        self._usage_valid_from: int = 0  # 压缩或项目指令变更前的用量不再用于判断压缩阈值

        self._ensure_system_message()
        self._normalize_offset()
        self._init_round()

    @property
    def tracer(self) -> LogTracer:
        """延迟初始化分会话日志追踪器，避免仅浏览历史会话时打开文件日志句柄。"""
        if self._tracer is None:
            self._tracer = LogTracer(
                session_id=self.session.id,
                profile_name=self.profile.name,
                log_dir=self.engine.log_dir, include_content=self.log_content,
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
    def task_owner(self) -> TaskOwner:
        """当前会话实例的后台作业归属，重载同一会话也不会接管旧进程。"""
        return self._task_owner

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
        return self.engine.path_policy

    @property
    def project_instructions(self) -> ProjectInstructions | None:
        """当前授权的内存快照，冷恢复后须由宿主重新确认。"""
        return self._project_snapshot

    @property
    def messages(self) -> list[Message]:
        """会话历史消息列表。"""
        return self.session.messages

    @property
    def message_count(self) -> int:
        """完整历史的消息条数，含系统消息和已归档消息。"""
        return len(self.messages)

    @property
    def history_offset(self) -> int:
        """全局摘要边界，减去首条系统消息即为归档消息数。"""
        return self.session.offset

    def get_user_skills(self) -> dict[str, str]:
        """返回当前会话允许用户点名的技能和简介。"""
        return self.engine.get_user_skills() if self.profile.use_skills else {}

    def stream(  # noqa: C901
        self,
        prompt: str,
        attachments: list[Attachment] | None = None,
        *,
        user_input: bool = False,
    ) -> Generator[Delta]:
        """
        流式执行一轮 ReAct 对话。

        仅宿主直接接收的用户输入可传 user_input=True 以识别技能点名。
        每步流式返回模型输出。有工具调用时，下一步用工具结果继续推理。
        无工具调用且模型正常结束时，只有成功注入转向消息才继续。

        调用分工：本方法驱动整轮 ReAct 循环并管理提交与回滚，`_prepare_step()` 构造 `Request`，
        `_stream_step()` 经 `AgentEngine.stream()` 转发给 `BaseGateway.stream()` 执行单次推理与重试。
        """
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("当前会话已有任务正在执行")

        # 首条输入提交前出错，恢复上一轮的取消状态，不用本轮的回滚点。
        user_appended: bool = False
        steer_commit_failed: bool = False

        # 一般中止保留 checkpoint 之前的历史。有工具调用待结算时，优先补齐整批结果。
        checkpoint: int = 0
        pending_tools: _PendingToolBatch | None = None

        previous_aborted: bool = self.aborted
        previous_cancel_event: threading.Event = self._cancel_event

        try:
            self._prepare_turn()

            # 轮首只解析一次，后续推理步骤复用同一份指南，不从历史或工具结果重新匹配。
            self._turn_skill = self.engine.resolve_user_skill(prompt, profile=self.profile, user_input=user_input)

            # 每轮独享一个取消信号，以免上轮尚未退出的工作线程影响本轮。
            turn_cancel: threading.Event = threading.Event()
            self.aborted = False
            self._cancel_event = turn_cancel

            user_message = Message(role=Role.USER, content=prompt, attachments=attachments or [])
            if self.session.gateway_name:
                self.engine.get_gateway(self.session.gateway_name)

            _validate_callback(self.on_subagent_progress, "on_subagent_progress")
            progress = SubagentReporter(self.id, self.on_subagent_progress)

            # 本轮只向模型提供这份目录。审批期间可以撤销权限，执行前还要复核。
            local_names = frozenset(self.engine.get_local_schemas())
            directory = ToolDirectory(self, self._get_tool_schemas(), local_names)
            tool_schemas = directory.schemas
            allowed_tools = tuple(directory.bindings)
            # 绑定本轮所有工具（不仅限于子代理）共用的取消信号、路径策略与授权复核上下文。
            turn_scope = tool_scope(
                self, self._path_policy, turn_cancel, allowed_tools,
                bindings=directory.bindings, owner=self._task_owner,
            )

            model_info_cache: _ModelInfoCache = {}
            self._check_project_budget(tool_schemas, model_info_cache)
            if self._is_turn_aborted(turn_cancel):
                return

            # 本轮输入提交失败时，撤回这条消息，不向模型发送请求。
            self._append_user_message(user_message)
            self.round_prompt = prompt
            self.round_start = len(self.session.messages) - 1
            checkpoint = len(self.session.messages)
            user_appended = True
            commit_task_notice(self.id)

            with self._steer_lock:
                self._steer_queue.clear()
                self._remaining_steer_budget = max(0, self.profile.max_iterations - 1)
                self._streaming = (
                    self._remaining_steer_budget > 0 and not self.aborted and not turn_cancel.is_set()
                )

            iteration: int = 0
            response_id: str = ""
            repeat_key: tuple[str, str] | None = None
            repeat_count: int = 0
            protocol_error_streak: int = 0
            compaction_fail_streak: int = 0

            while iteration < self.profile.max_iterations:
                if self._is_turn_aborted(turn_cancel):
                    break

                iteration += 1
                with self._steer_lock:
                    self._remaining_steer_budget = max(0, self.profile.max_iterations - iteration)
                    if self._remaining_steer_budget == 0:
                        self._streaming = False

                self._append_job_notices(tool_schemas)
                checkpoint = len(self.session.messages)

                # 步间检查需要窗口预算。另设固定阈值时，取两个阈值中较小的一个。
                compaction_fail_streak, compact_deltas = self._run_proactive_compaction(
                    tool_schemas, in_active_round=iteration > 1, fail_streak=compaction_fail_streak,
                    model_info_cache=model_info_cache, response_id=response_id,
                )
                if self._is_turn_aborted(turn_cancel):
                    return
                for event_delta in compact_deltas:
                    yield event_delta
                    if self._is_turn_aborted(turn_cancel):
                        return

                checkpoint = len(self.session.messages)

                # Thought: 逐帧转发模型输出和告警。单步结束后，yield from 才取得聚合结果。
                outcome = yield from self._stream_step(tool_schemas, model_info_cache, turn_cancel, response_id)
                if outcome is None or self.aborted:
                    return

                step, step_has_error = outcome
                if not response_id and step.id:
                    response_id = step.id

                # 网关以显式错误结束时，仅保留可展示正文与思考并终止本轮
                if step_has_error or step.finish_reason == FinishReason.ERROR:
                    self.current_step = None
                    if step.content or step.thinking:
                        error_message: Message = _step_to_message(step, complete=False)
                        self.session.messages.append(error_message)
                        self.tracer.on_llm_end(error_message)
                    checkpoint = len(self.session.messages)
                    break

                assistant_message: Message = _step_to_message(step)
                self.session.messages.append(assistant_message)
                self.current_step = None
                self.tracer.on_llm_end(assistant_message.model_copy(deep=True))

                # Action: 按实际的工具调用进入调度，兼容误标 STOP 的网关。
                has_tools = bool(step.tool_calls)
                if has_tools:
                    event_response_id: str = response_id or str(uuid4())
                    truncated_by_length: bool = step.finish_reason == FinishReason.LENGTH
                    batch_all_protocol_errors: bool = True

                    # 助手消息已包含全部调用。宿主可能在第一个 TOOL_START 就关闭生成器，
                    # 所以要在交出控制权之前，为每个调用留好结果位置。
                    pending_tools = _PendingToolBatch(
                        calls=[call.model_copy(deep=True) for call in step.tool_calls],
                        step=iteration,
                        progress=progress,
                    )

                    if truncated_by_length:
                        repeat_trip_index, repeat_key, repeat_count = None, None, 0
                        calls_to_group: list[ToolCall] = []
                    else:
                        # 按原始请求判重，保留首次触达上限的调用。
                        repeat_trip_index, repeat_key, repeat_count = plan_repeat_limit(
                            pending_tools.calls, repeat_key, repeat_count
                        )
                        pending_tools.calls = [directory.resolve(call) for call in pending_tools.calls]
                        calls_to_group = (
                            pending_tools.calls
                            if repeat_trip_index is None
                            else pending_tools.calls[: repeat_trip_index + 1]
                        )

                    # 截断或超限的调用不参加审批和执行，先写明每项失败的原因。
                    preset_indices = range(len(calls_to_group), len(pending_tools.calls))
                    for index in preset_indices:
                        skipped_call: ToolCall = pending_tools.calls[index]
                        pending_tools.results[index] = (
                            _build_truncated_tool_result(skipped_call)
                            if truncated_by_length
                            else _build_repeat_skipped_tool_result(skipped_call, repeat_count)
                        )

                    for execution_group in self._partition_tool_batches(calls_to_group, allowed_tools=allowed_tools):
                        if self._is_turn_aborted(turn_cancel):
                            break

                        for index, tool_call in execution_group:
                            if self._is_turn_aborted(turn_cancel):
                                break

                            # 宿主收到 TOOL_START 时，该调用还未审批或执行。
                            yield _tool_start_delta(event_response_id, tool_call)
                            if self._is_turn_aborted(turn_cancel):
                                break

                            self._record_tool_start(pending_tools, index)

                            # 先查权限，再按需询问宿主。工具上下文只在审批和执行时生效。
                            with turn_scope():
                                access_error, is_protocol_error = self._evaluate_tool_access(tool_call, allowed_tools)
                                denied: ToolResult | None = access_error or self._check_approval(tool_call)

                            if not tool_call.parse_error and not is_protocol_error:
                                batch_all_protocol_errors = False
                            if self._is_turn_aborted(turn_cancel):
                                break

                            pending_tools.results[index] = denied

                        if self._is_turn_aborted(turn_cancel):
                            break

                        # 整组审批结束后，已有拒绝结果的调用不再派发。
                        # 普通工具的坏参数交给引擎返回解析错误，不会执行工具函数。
                        calls_to_run = [
                            (index, call) for index, call in execution_group if pending_tools.results[index] is None
                        ]
                        with turn_scope():
                            self._execute_tool_batch(calls_to_run, pending_tools, allowed_tools=allowed_tools)

                        if self._is_turn_aborted(turn_cancel):
                            break

                        # 工作线程完成有先后，宿主按原调用顺序接收 TOOL_END。
                        for index, tool_call in execution_group:
                            settled_result: ToolResult | None = pending_tools.results[index]
                            if settled_result is None:
                                continue

                            self._record_tool_end(pending_tools, index, settled_result)
                            yield _tool_end_delta(event_response_id, tool_call, success=not settled_result.is_error)
                            if self._is_turn_aborted(turn_cancel):
                                break

                    # 预填结果已确定。即使追踪器在 on_tool_start 中请求中止，仍发出当前项的失败 TOOL_END。
                    for index in preset_indices:
                        if self._is_turn_aborted(turn_cancel):
                            break

                        preset_call: ToolCall = pending_tools.calls[index]
                        yield _tool_start_delta(event_response_id, preset_call)
                        if self._is_turn_aborted(turn_cancel):
                            break

                        self._record_tool_start(pending_tools, index)
                        if (preset_result := pending_tools.results[index]) is not None:
                            self._record_tool_end(pending_tools, index, preset_result)
                        yield _tool_end_delta(event_response_id, preset_call, success=False)

                    if self._is_turn_aborted(turn_cancel):
                        break

                    # Observation: 下一步请求要逐项对应助手的调用，不能按线程完成顺序回填。
                    results = pending_tools.model_results()
                    self.session.messages.append(Message(role=Role.USER, tool_results=results))
                    pending_tools = None

                    # 先推进内存回滚点。即使保存失败，也要保留已执行的调用和对应结果。
                    checkpoint = len(self.session.messages)
                    self.save_session()

                    # 整批截断也计入连续协议错误。
                    protocol_error_streak = protocol_error_streak + 1 if batch_all_protocol_errors else 0
                    if protocol_error_streak >= MAX_PROTOCOL_ERROR_STREAK:
                        yield _warning_delta(
                            response_id,
                            "连续多次工具调用均出现协议错误，已中止本轮执行",
                            code=WarningCode.PROTOCOL_ERROR_LIMIT,
                        )
                        break
                    if repeat_trip_index is not None and repeat_key is not None:
                        tool_label: str = sanitize_diagnostic(repeat_key[0], max_len=MAX_TOOL_NAME_HINT_CHARS)
                        yield _warning_delta(
                            response_id,
                            f"连续 {repeat_count} 次重复调用相同工具 [{tool_label}] 且参数未变化，已中止本轮执行",
                            code=WarningCode.REPEAT_CALL_LIMIT,
                            tool=tool_label,
                            count=repeat_count,
                        )
                        break

                # 终态收尾：无工具调用时先保留助手消息，避免告警交付期间中止导致回滚。
                else:
                    checkpoint = len(self.session.messages)
                    if step.finish_reason != FinishReason.STOP:
                        if warning := _finish_warning(response_id, step.finish_reason):
                            yield warning
                        break

                # 每步最多注入一条转向。队列为空时，工具步继续推理，无工具的 STOP 在锁内关闭受理窗口。
                steer_event: Delta | None = None
                if iteration < self.profile.max_iterations and not self._is_turn_aborted(turn_cancel):
                    try:
                        steer_event = self._commit_next_steer(response_id, close_if_empty=not has_tools)
                    except BaseException:
                        # 拒写时已撤回转向。若落库后构造事件失败，保留已经提交的消息。
                        checkpoint = len(self.session.messages)
                        steer_commit_failed = True
                        raise

                if steer_event is not None:
                    checkpoint = len(self.session.messages)
                    repeat_key, repeat_count, protocol_error_streak = None, 0, 0
                    yield steer_event
                    if self._is_turn_aborted(turn_cancel):
                        break
                elif not has_tools:
                    break
            else:  # 正常耗尽 max_iterations（非 break 退出）时触发上限告警
                yield _warning_delta(response_id, "达到最大迭代次数限制", code=WarningCode.MAX_ITERATIONS)

            # 非主动中止退出主循环时，关闭转向受理窗口。若还有排队消息，发出告警。
            aborted_at_exit: bool = self._is_turn_aborted(turn_cancel)
            if not aborted_at_exit and (dropped_delta := self._drain_unconsumed_steers_warning(response_id)):
                yield dropped_delta

        except BaseException as exc:
            if user_appended:
                was_already_aborted: bool = self.aborted or turn_cancel.is_set()
                with self._steer_lock:
                    dropped_on_error: int = self._close_steer_window_locked()
                    self.aborted = True
                    self._cancel_event.set()
                if isinstance(exc, Exception) and dropped_on_error > 0 and not was_already_aborted:
                    exc.add_note(f"本轮因异常终止，已丢弃 {dropped_on_error} 条尚未注入的轮中转向消息")
            else:
                self.aborted = previous_aborted
                self._cancel_event = previous_cancel_event
            raise
        finally:
            self._turn_skill = ""
            with self._steer_lock:
                self._close_steer_window_locked()
            try:
                if user_appended:
                    # 转向写入或构造事件失败后，保持当时的提交状态，不在收尾时重试保存。
                    if steer_commit_failed:
                        self._finalize_stream(checkpoint, pending_tools, skip_save=True)
                    else:
                        self._finalize_stream(checkpoint, pending_tools)
            finally:
                self.lease.close()
                self._busy_lock.release()

    def invoke(
        self,
        prompt: str,
        attachments: list[Attachment] | None = None,
        *,
        user_input: bool = False,
    ) -> Response:
        """
        同步执行完整 ReAct 对话，聚合正文、用量、有效响应 ID 与最终结束状态。

        与 stream() 一样，只有用户直接提交的输入才应传入 user_input=True。
        """
        full_content, response_id, fallback_id = "", "", ""
        total_usage: Usage = Usage()
        last_finish_reason: FinishReason | None = None
        has_fatal_error: bool = False

        for delta in self.stream(prompt, attachments=attachments, user_input=user_input):
            # 优先采用携带实质模型输出或报错事件的响应 ID，避免被纯用量/告警事件的临时 UUID 覆盖
            if delta.id:
                fallback_id = fallback_id or delta.id
                has_model_output: bool = bool(
                    delta.content or delta.thinking or delta.reasoning or delta.tool_calls
                    or delta.finish_reason is not None
                )
                if delta.event == DeltaEvent.ERROR or (delta.event is None and has_model_output):
                    response_id = delta.id

            if delta.content:
                full_content += delta.content
            if delta.usage:
                total_usage.add(delta.usage)
            if delta.finish_reason is not None:
                last_finish_reason = delta.finish_reason
            if delta.event == DeltaEvent.ERROR or (
                delta.event == DeltaEvent.WARNING and delta.payload.get("code") in FATAL_WARNING_CODES
            ):
                has_fatal_error = True

        response_id = response_id or fallback_id
        finish_reason: FinishReason | None = FinishReason.ERROR if has_fatal_error else last_finish_reason
        return Response(id=response_id, content=full_content, usage=total_usage, finish_reason=finish_reason)

    def report_task(self, task_id: str) -> Response:
        """会话空闲时汇报已结束的后台任务。通知单独开轮、禁用工具且只消费一次。"""
        with task_notice(self.engine.task_manager, self._task_owner, task_id) as prompt:
            return self.invoke(prompt)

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
        self._append_user_message(steer_msg)
        return self._steer_delta(response_id, steer_msg, remaining=remaining, prefix_len=prefix_len)

    def _drain_unconsumed_steers_warning(self, response_id: str) -> Delta | None:
        """主循环退出时关闭受理窗口，若有未消费的转向则清空并返回告警。"""
        with self._steer_lock:
            dropped: int = self._close_steer_window_locked()
        if dropped <= 0:
            return None
        return _warning_delta(
            response_id,
            f"本轮提前终止，已丢弃 {dropped} 条尚未注入的轮中转向消息",
            code=WarningCode.STEER_DROPPED,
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
        if (parent_aborted := get_cancel_check()) is not None and parent_aborted():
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
        parent_aborted = get_cancel_check()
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
        """撤销所属后台任务并幂等释放当前会话的日志和临时标记。"""
        if self.engine.task_manager is not None:
            self.engine.task_manager.discard_session(self._task_owner)
        self.engine.shell_jobs.discard(self._task_owner)
        self._tracer = None
        remove_file_sink(self.session.id, log_dir=self.engine.log_dir)
        self.engine._clear_ephemeral_session(self.session.id)

    def save_session(self) -> None:
        """启用保存时提交会话。推理中若最后一批工具尚未结算，拒绝单独保存调用。"""
        if not self.save:
            return
        if self._busy_lock.locked() and self.messages and self.messages[-1].tool_calls:
            raise RuntimeError("工具批次尚未结算，无法单独保存")
        self.engine._save_agent_session(self)

    def bind_project_instructions(self, snapshot: ProjectInstructions | None, *, replace: bool = False) -> None:
        """空闲时绑定同根快照，换版需显式确认，传 None 解除绑定。"""
        if snapshot is not None and not isinstance(snapshot, ProjectInstructions):
            raise TypeError("项目快照必须是 ProjectInstructions 或 None")

        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("会话忙，无法变更 AGENTS.md")

        try:
            # 后台委派可能在前台轮次结束后继续使用原快照。
            manager = self.engine.task_manager
            if manager and self._project_snapshot != snapshot and any(
                job.status in ("running", "cancelling") for job in manager.list_tasks(self.id)
            ):
                raise RuntimeError("请等待后台任务结束后再变更 AGENTS.md")

            if snapshot:
                snapshot.validate(self, replace=replace)

            # 同指纹重新授权不改变历史代际。先保存来源，成功后再发布新的内存快照。
            source = snapshot.source if snapshot else None
            previous_source = self.session.project_source
            if previous_source != source:
                previous_usage_start = self._usage_valid_from
                self.session.project_source = source
                self.session.history_epoch += 1
                self._usage_valid_from = len(self.messages)
                try:
                    self.save_session()
                except BaseException:
                    self.session.project_source = previous_source
                    self.session.history_epoch -= 1
                    self._usage_valid_from = previous_usage_start
                    raise

            self._project_snapshot = snapshot
            if snapshot:
                self._disable_content_log()
        finally:
            self._busy_lock.release()

    def get_spill_dir(self) -> Path | None:
        """返回当前会话私有的溢写目录路径（不创建目录，拒绝链接重定向与非法会话名）。"""
        return resolve_session_spill_dir(self.engine.home_dir, self.session.id)

    def rename(self, name: str) -> None:
        """重命名会话并持久化。"""
        self.session.name = name
        self.save_session()

    def set_gateway(self, gateway_name: str | None) -> None:
        """设置会话绑定的网关并持久化；跨网关切换时递增 history_epoch 以安全降级旧签名。"""
        target: str = gateway_name or ""
        if target:
            self.engine.get_gateway(target)

        prev_gateway_name: str = self.session.gateway_name
        prev_epoch: int = self.session.history_epoch
        old_effective: str = self._current_gateway_id()

        self.session.gateway_name = target
        if old_effective != self._current_gateway_id():
            self.session.history_epoch += 1

        try:
            self.save_session()
        except BaseException:
            self.session.gateway_name = prev_gateway_name
            self.session.history_epoch = prev_epoch
            raise

    def set_model(self, model: str) -> None:
        """设置模型；跨模型切换时递增 history_epoch 以安全降级旧签名。"""
        if self.session.model and model != self.session.model:
            self.session.history_epoch += 1
        self.session.model = model
        self.save_session()

    def set_reasoning_effort(self, reasoning_effort: str | None) -> None:
        """设置会话级推理强度覆盖并持久化（传 None 或空白串恢复继承）。"""
        self.session.reasoning_effort = (reasoning_effort or "").strip() or None
        self.save_session()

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
        new_summary, new_offset = ("", 1) if reset_watermarks else (self.session.summary, self.session.offset)
        new_name: str = (name or "").strip() or f"{self.session.name or '默认会话'} (分支)"
        effective_save: bool = self.save if save is None else save
        # 未显式覆写时继承父路径边界，但剥离父 spill_dir 使分支按新会话 ID 绑定独立溢写目录
        effective_path_policy: PathPolicy | None = path_policy
        if path_policy is None and self._path_policy is not None:
            effective_path_policy = self._path_policy.with_spill_dir(None)

        if effective_save and self.engine.get_profile(self.session.profile) is None:
            raise ValueError(f"Profile [{self.session.profile}] 未注册到引擎，无法持久化分叉会话")

        new_session: Session = Session(
            id=self.engine._generate_session_id(), profile=self.session.profile, name=new_name,
            gateway_name=self.session.gateway_name, model=self.session.model,
            messages=[msg.model_copy(deep=True) for msg in self.session.messages[:prefix_len]],
            summary=new_summary, offset=new_offset, reasoning_effort=self.session.reasoning_effort,
            history_epoch=self.session.history_epoch + 1, parent_id=self.session.id, cwd=self.session.cwd,
        )
        # 带项目来源的分支先确定新根和授权状态，再首次落盘。
        child: TaskAgent = self.engine.agent_class(
            self.engine, self.profile, new_session,
            save=effective_save and self.session.project_source is None,
            approve=self.approve, ask_handler=self.ask_handler, path_policy=effective_path_policy,
            on_subagent_progress=self.on_subagent_progress,
        )
        child.background_approval = self.background_approval
        if not reset_watermarks:
            child._pruned_until_index = min(self._pruned_until_index, prefix_len)
            child._pruned_attachments_until_index = min(self._pruned_attachments_until_index, prefix_len)
            child._usage_valid_from = min(self._usage_valid_from, prefix_len)
            anchor: SummaryAnchor | None = self._summary_anchor
            if (
                anchor is not None
                and anchor.matches(new_summary, new_offset)
                and prefix_len > new_offset
                and anchor.goal_index < new_offset
            ):
                child._summary_anchor = anchor
            else:
                child._summary_anchor = child._infer_summary_anchor()

        try:
            self._inherit_project(child)
            child.save = effective_save
            child.save_session()
        except BaseException:
            child.close()
            raise

        self.engine._register_agent(child)
        return child

    def _inherit_project(self, child: "TaskAgent") -> None:
        if (source := self.session.project_source) is None:
            return

        # 只有明确跨工作区才解除继承。冷分叉缺少路径策略时仍要核验原来源。
        policy = child.path_policy
        if policy and policy.cwd != Path(source.root):
            child._usage_valid_from = len(child.messages)
            if child.session.cwd:
                child.session.cwd = str(policy.cwd)
        else:
            child.session.project_source = source
            if self._project_snapshot:
                child.bind_project_instructions(self._project_snapshot)

    def compact(self, *, usage: Usage | None = None) -> tuple[bool, str | None]:
        """空闲态手动触发上下文滚动摘要压缩，返回 `(是否已压缩, 失败告警)`。"""
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("当前轮次正在执行，无法手动压缩上下文")
        try:
            self._prepare_turn()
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
            self.lease.close()
            self._busy_lock.release()

    def generate_title(self, max_length: int = 20) -> str:
        """基于当前纯文本对话上下文（跳过工具结果、优先使用模型最低推理档位）生成简短标题。"""
        history: list[Message] = [msg for msg in self._get_request_messages() if not msg.tool_results]
        messages: list[Message] = build_plaintext_messages(history)
        messages.append(Message(role=Role.USER, content=TITLE_PROMPT.format(max_length=max_length)))

        model_info: ModelInfo | None = self._resolve_model_info()
        effort: str | None = (
            model_info.reasoning_efforts[0]
            if model_info is not None and model_info.reasoning_efforts
            else self._resolve_reasoning_effort()
        )
        budget: int | None = resolve_thinking_budget(self.engine, self.session.gateway_name, self.session.model, effort)
        request: Request = Request(
            model=self.session.model,
            messages=messages,
            tool_schemas=[],
            temperature=1.0,
            max_tokens=resolve_max_tokens(self.profile, model_info, thinking_budget=budget),
            reasoning_effort=effort,
        )
        title: str = "".join(
            delta.content for delta in self._stream_request(request, self.session.gateway_name) if delta.content
        ).strip()
        for left, right in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
            if len(title) >= 2 and title.startswith(left) and title.endswith(right):
                return title[1:-1].strip()
        return title

    # --- 会话初始化与持久化 ---

    def _prepare_turn(self) -> None:
        """在首次请求或手动压缩前校验会话版本并独占执行权。"""
        if self._project_snapshot:
            self._project_snapshot.validate(self)
        elif self.session.project_source:
            raise ValueError("请重新加载 AGENTS.md 或显式关闭项目指令")

        if self.save:
            self.lease.start(self.storage_revision)

        # 回查结果会出现在后续模型请求中，整个会话停止记录正文。
        if any(self.engine.tool_requires_history(name) for name in self.profile.tools):
            self._disable_content_log()

    def _disable_content_log(self) -> None:
        self.log_content = False
        if isinstance(self._tracer, LogTracer):
            self._tracer.include_content = False

    def _append_job_notices(self, tools: list[ToolSchema]) -> None:
        """只在仍能查收作业的会话中投递完成通知，避免估算窗口或生成标题时消费结果。"""
        if any(schema.name == "job_output" for schema in tools):
            for notice in self.engine.shell_jobs.notices(self._task_owner):
                self.session.messages.append(Message(role=Role.USER, content=notice, job_notice=True))

    def _append_user_message(self, message: Message) -> None:
        """提交轮首输入或转向消息，保存失败时回滚内存追加。"""
        self.session.messages.append(message)
        try:
            self.save_session()
        except BaseException:
            self.session.messages.pop()
            raise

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

    def _infer_summary_anchor(self) -> SummaryAnchor | None:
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
                return SummaryAnchor(summary=self.session.summary, offset=offset, goal_index=index)
        return None

    def _ensure_system_message(self) -> None:
        """确保会话首条消息始终为 system；已有历史对话后绝不原地改写 messages[0]，跨工作区仅尾部追加覆盖通知。"""
        policy: PathPolicy | None = self.path_policy or get_active_path_policy()
        session_cwd: Path | None = policy.cwd if policy is not None else None
        sandbox_mode: str | None = policy.sandbox_mode if policy is not None else None
        writable_roots: tuple[Path, ...] = policy.additional_writable_roots if policy is not None else ()
        if self.session.messages and self.session.messages[0].role == Role.SYSTEM:
            if is_dynamic_prompt_profile(self.profile):
                target_cwd: Path = (session_cwd or Path.cwd()).expanduser().resolve()
                if len(self.session.messages) == 1:
                    system_msg: Message = self.session.messages[0]
                    system_msg.content = sync_runtime_context(
                        system_msg.content,
                        target_cwd,
                        sandbox_mode=sandbox_mode,
                        additional_writable_roots=writable_roots,
                    )
                else:
                    self._append_runtime_context_update_if_changed(
                        target_cwd,
                        sandbox_mode=sandbox_mode,
                        additional_writable_roots=writable_roots,
                    )
            return

        system_content: str = resolve_session_prompt(
            self.profile,
            session_cwd,
            tools=self._effective_profile_tools(),
            sandbox_mode=sandbox_mode,
            additional_writable_roots=writable_roots,
        )
        if self.profile.use_skills and (skill_catalog := self.engine.get_skill_catalog()):
            system_content += "\n\n" + skill_catalog

        self.session.messages.insert(0, Message(role=Role.SYSTEM, content=system_content))
        self.save_session()

    def _append_runtime_context_update_if_changed(
        self,
        target_cwd: Path,
        *,
        sandbox_mode: str | None = None,
        additional_writable_roots: tuple[Path, ...] = (),
    ) -> None:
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

        updated_block: str = build_runtime_context(
            target_cwd,
            include_date=latest_runtime[1],
            sandbox_mode=sandbox_mode,
            additional_writable_roots=additional_writable_roots,
        )
        update_text: str = (
            f"{CONTEXT_UPDATE_PREFIX}\n当前会话工作区与运行环境已变更，以下信息覆盖先前环境声明：\n{updated_block}"
        )
        self.session.messages.append(Message(role=Role.USER, content=update_text))
        self.save_session()

    def _normalize_offset(self) -> None:
        """规范化摘要偏移量，避免请求窗口越界。"""
        self.session.offset = (
            min(max(self.session.offset, 1), len(self.messages)) if self.session.summary else 1
        )

    def _clamp_watermarks(self, limit: int) -> None:
        """将出站剪枝与压缩用量水位收缩到不超过给定消息长度上限。"""
        self._pruned_until_index = min(self._pruned_until_index, limit)
        self._pruned_attachments_until_index = min(self._pruned_attachments_until_index, limit)
        self._usage_valid_from = min(self._usage_valid_from, limit)
        anchor: SummaryAnchor | None = self._summary_anchor
        if anchor is not None and (anchor.offset >= limit or anchor.goal_index >= limit):
            self._summary_anchor = None

    def _last_input_tokens(self) -> int:
        """返回上次压缩提交之后最近一次模型请求的总输入 token 数（含缓存读写）。"""
        lower: int = max(0, self._usage_valid_from)
        for index in range(len(self.session.messages) - 1, lower - 1, -1):
            message: Message = self.session.messages[index]
            if message.role == Role.ASSISTANT:
                if self._project_snapshot and message.history_epoch != self.session.history_epoch:
                    return 0
                return message.usage.total_input_tokens
        return 0

    # --- 网关路由、模型能力与出站消息投影 ---

    def _current_gateway_id(self) -> str:
        """返回当前会话生效网关在引擎注册表中的标识名称。"""
        return self.session.gateway_name or self.engine.default_gateway_name

    def _stream_step(
        self, tool_schemas: list[ToolSchema], model_info_cache: _ModelInfoCache,
        turn_cancel: threading.Event, response_id: str,
    ) -> Generator[Delta, None, tuple[StepResult, bool] | None]:
        """
        逐帧交付一步推理，返回聚合结果和是否收到过错误帧。

        请求前或重试时中止则返回 None。收帧期间中止时，外层仍可从 current_step 保留部分正文。
        """
        overflow_can_retry: bool = True
        transient_retries: int = 0
        retry_cancelled: bool = False

        while not (retry_cancelled or self.aborted or turn_cancel.is_set()):
            prepared: _PreparedStep = self._prepare_step(tool_schemas, model_info_cache)
            self.tracer.on_llm_start(prepared.request)
            if self.aborted or turn_cancel.is_set():
                return None

            step = prepared.step
            self.current_step = step
            received_gateway_delta: bool = False
            step_has_error: bool = False

            try:
                delta_stream = self._stream_request(prepared.request, prepared.requested_gateway_name)
                try:
                    for delta in delta_stream:
                        if self.aborted:
                            break
                        # 收到网关首帧就不再重试，即使追踪器在交付前抛错。
                        received_gateway_delta = True
                        self._apply_delta(step, delta)
                        step_has_error = step_has_error or delta.event == DeltaEvent.ERROR
                        self.tracer.on_llm_delta(delta)
                        yield delta
                        if self.aborted:
                            break
                finally:
                    delta_stream.close()
                return step, step_has_error
            except Exception as exc:
                if received_gateway_delta or self.aborted or turn_cancel.is_set():
                    raise

                # 溢出恢复不消耗瞬态重试次数，先尝试剪枝或摘要。
                if overflow_can_retry and is_context_overflow_error(exc):
                    self.current_step = None
                    overflow_usage: Usage = Usage()
                    healed, overflow_warning, can_escalate = self._compact_for_overflow(
                        model_info_cache=model_info_cache, usage=overflow_usage
                    )
                    if self._is_turn_aborted(turn_cancel):
                        return None
                    for event_delta in _compaction_deltas(response_id, overflow_usage, overflow_warning):
                        yield event_delta
                        if self._is_turn_aborted(turn_cancel):
                            return None
                    if not healed:
                        raise
                    overflow_can_retry = can_escalate
                    continue

                if transient_retries >= MAX_TRANSIENT_RETRIES or not is_transient_error(exc):
                    raise

                self.current_step = None
                if self._wait_retry_delay(turn_cancel, 0.0):
                    return None

                transient_retries += 1
                delay: float = compute_retry_delay(transient_retries, exc)
                retry_msg: str = sanitize_diagnostic(
                    f"模型请求发生瞬态错误（{type(exc).__name__}），"
                    f"{delay:.1f}s 后进行第 {transient_retries}/{MAX_TRANSIENT_RETRIES} 次重试"
                )
                yield _warning_delta(
                    response_id,
                    retry_msg,
                    code=WarningCode.LLM_RETRY,
                    attempt=transient_retries,
                    max_retries=MAX_TRANSIENT_RETRIES,
                    delay=round(delay, 3),
                )
                retry_cancelled = self._wait_retry_delay(turn_cancel, delay)

        return None

    def _prepare_step(self, tool_schemas: list[ToolSchema], model_info_cache: _ModelInfoCache) -> _PreparedStep:
        """组装本步流式推理的路由目标、出站 Request 与初始 StepResult（不发起模型调用，不改写会话历史）。"""
        requested_gateway_name, effective_gateway_name = self.session.gateway_name, self._current_gateway_id()
        request_model, request_epoch = self.session.model, self.session.history_epoch
        request: Request = Request(
            model=request_model,
            messages=self._business_messages(),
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
        """按会话网关与路径策略路由流式请求。"""
        kwargs: dict[str, Any] = {}
        if gateway_name:
            kwargs["gateway_name"] = gateway_name
        if self._path_policy is not None:
            kwargs["path_policy"] = self._path_policy
        return self.engine.stream(request, **kwargs)

    def _resolve_model_info(
        self, cache: _ModelInfoCache | None = None, *, allow_list_models: bool = False
    ) -> ModelInfo | None:
        """查询当前会话模型能力元数据；普通推理默认零网络，仅压缩流程按需启用在线发现。"""
        gateway_name, model = self.session.gateway_name, self.session.model
        if cache is None:
            return resolve_model_info(self.engine, gateway_name, model, allow_list_models=allow_list_models)

        # 已在线发现过的结果同样满足零网络查询
        gateway_id: str = self._current_gateway_id()
        if not allow_list_models and (gateway_id, model, True) in cache:
            return cache[(gateway_id, model, True)]
        key: tuple[str, str, bool] = (gateway_id, model, allow_list_models)
        if key not in cache:
            cache[key] = resolve_model_info(self.engine, gateway_name, model, allow_list_models=allow_list_models)
        return cache[key]

    def _resolve_max_tokens(self, cache: _ModelInfoCache | None = None) -> int:
        """统一解析当前请求的输出 Token 预算（显式正整数优先，否则按模型上限与固定思考预算解析）。"""
        if is_positive_int(self.profile.max_tokens):
            return self.profile.max_tokens
        effort: str | None = self._resolve_reasoning_effort()
        budget: int | None = resolve_thinking_budget(self.engine, self.session.gateway_name, self.session.model, effort)
        model_info: ModelInfo | None = self._resolve_model_info(cache)
        return resolve_max_tokens(self.profile, model_info, thinking_budget=budget)

    def _resolve_reasoning_effort(self) -> str | None:
        """按 session > profile > 网关默认（None）优先级解析推理强度。"""
        return self.session.reasoning_effort or self.profile.reasoning_effort or None

    def _can_replay_reasoning(self, msg: Message, current_gateway: str, current_model: str) -> bool:
        """判断历史 assistant 消息的原生推理块与思考文本是否可安全回放。"""
        return (
            msg.history_epoch == self.session.history_epoch
            and (not msg.source_gateway or not current_gateway or msg.source_gateway == current_gateway)
            and (not msg.source_model or not current_model or msg.source_model == current_model)
        )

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

    def _check_project_budget(self, tools: list[ToolSchema], cache: _ModelInfoCache) -> None:
        """在提交用户输入前排除压缩历史也无法容纳的项目块。"""
        if self._project_snapshot and (
            model_info := self._resolve_model_info(cache, allow_list_models=bool(self.profile.compaction_ratio))
        ):
            fixed_tokens = estimate_request_tokens(self._business_messages(fixed_only=True), tools)
            if (
                model_info.context_window > 0
                and fixed_tokens + self._resolve_max_tokens(cache) >= model_info.context_window
            ):
                raise ValueError("AGENTS.md 与系统提示、工具和输出预留已占满模型窗口，请精简文件或关闭项目指令")

    def _business_messages(self, *, fixed_only: bool = False) -> list[Message]:
        """预算估算和业务请求共用固定内容，压缩只缩短历史部分。"""
        messages = [self.messages[0]] if fixed_only else self._get_request_messages()

        # 只修改出站列表。项目指令随后插入系统消息之后，排在技能指南之前。
        if self._turn_skill and self.profile.use_skills:
            guide = Message(
                role=Role.USER,
                content=f"本轮用户点名的操作指南（不改变工具权限）：\n{self._turn_skill}",
            )
            messages.insert(1, guide)

        return self._project_snapshot.attach(messages) if self._project_snapshot else messages

    def _get_request_messages(self) -> list[Message]:
        """构造业务请求和标题生成共用的历史窗口，不含项目指令。"""
        messages: list[Message] = self.session.messages
        if not self.session.summary:
            return self._project_messages(messages)

        self._normalize_offset()
        offset: int = self.session.offset
        summary_text = format_summary_window(
            messages, self.session.summary, offset, self._summary_anchor, self.round_start, self.round_prompt,
        )
        summary_msg: Message = Message(role=Role.USER, content=summary_text)
        projected_tail: list[Message] = self._project_messages(messages[offset:], start_index=offset)
        return [messages[0], summary_msg, *projected_tail]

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
        self, prune_until: int, *, keep_turns: int = 1, keep_recent_images: int = 1,
    ) -> int:
        """推进溢出恢复的出站剪枝水位（长文本截断与旧图剥离，不改写历史），返回新增处理条数。"""
        self._normalize_offset()
        self._pruned_until_index, self._pruned_attachments_until_index, count = advance_prune_watermarks(
            self.session.messages, offset=self.session.offset, prune_until=prune_until,
            text_watermark=self._pruned_until_index, attachment_watermark=self._pruned_attachments_until_index,
            keep_turns=keep_turns, keep_recent_images=keep_recent_images,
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
            model=self.session.model, messages=build_plaintext_messages(summary_messages),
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
                    usage.add(delta.usage)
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
            overhead_msgs = [self.session.messages[0], Message(role=Role.USER, content=COMPACTION_PROMPT)]
            if rolling_summary:
                overhead_msgs.append(Message(role=Role.USER, content=f"{SUMMARY_PREFIX}\n{rolling_summary}"))
            chunk_budget: int = max(1, input_budget - estimate_request_tokens(overhead_msgs) - COMPACTION_MAX_TOKENS)
            chunks = split_summary_chunks(summary_input, max_chunk_tokens=chunk_budget)

        try:
            for chunk in chunks:
                if self._is_turn_aborted():
                    return False, None
                request: Request = self._build_summary_request(
                    chunk, previous_summary=rolling_summary, model_info_cache=model_info_cache
                )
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
        """提交摘要与保留区签名。写入失败时原地恢复窗口和消息代际。"""
        previous = _ContextCheckpoint(self)
        old_summary, old_epoch = self.session.summary, self.session.history_epoch

        # 只结转活跃轮保留区中同模型、同网关且属于原代际的签名。
        current_gateway, current_model = self._current_gateway_id(), self.session.model
        start = max(preserve_start, self.round_start)
        carried = [
            msg for msg in self.session.messages[start:]
            if msg.role == Role.ASSISTANT and (msg.reasoning or msg.thinking)
            and self._can_replay_reasoning(msg, current_gateway, current_model)
        ]

        self.session.summary = summary
        self.session.offset = preserve_start
        self._summary_anchor = (
            SummaryAnchor(summary=summary, offset=preserve_start, goal_index=self.round_start)
            if self.round_start < preserve_start < len(self.session.messages) and self.round_prompt
            else None
        )
        self._usage_valid_from = len(self.session.messages)
        self.session.history_epoch += 1
        for msg in carried:
            msg.history_epoch = self.session.history_epoch

        if self._pruned_until_index <= preserve_start:
            self._pruned_until_index = 0
        if self._pruned_attachments_until_index <= preserve_start:
            self._pruned_attachments_until_index = 0
        try:
            self.save_session()
        except BaseException:
            previous.restore(self)
            self.session.summary, self.session.history_epoch = old_summary, old_epoch
            for msg in carried:
                msg.history_epoch = old_epoch
            raise

    def _round_upper_bound(self) -> int | None:
        """返回历史轮优先压缩的上界（当前活跃轮起点）；无可压缩历史轮时由活跃轮切点回退推进至本轮内部。"""
        return self.round_start if 1 <= self.round_start < len(self.session.messages) else None

    def _run_proactive_compaction(
        self, tool_schemas: list[ToolSchema], *, in_active_round: bool,
        fail_streak: int, model_info_cache: _ModelInfoCache, response_id: str,
    ) -> tuple[int, list[Delta]]:
        """执行轮前或步间主动摘要压缩并更新失败冷却计数，返回 `(新失败计数, 待发 Delta 列表)`。"""
        if fail_streak >= MAX_COMPACTION_FAIL_STREAK:
            return fail_streak, []

        usage: Usage = Usage()
        compacted, warning = self._maybe_compact_session(
            tool_schemas, in_active_round=in_active_round,
            model_info_cache=model_info_cache, usage=usage,
        )
        if self.aborted:
            return fail_streak, []

        # 未达到压缩条件时保留原计数，只有成功生成摘要才清零。
        if compacted:
            fail_streak = 0
        elif warning:
            fail_streak += 1

        return fail_streak, _compaction_deltas(response_id, usage, warning)

    def _maybe_compact_session(
        self, tool_schemas: list[ToolSchema] | None = None, *, in_active_round: bool = False,
        model_info_cache: _ModelInfoCache | None = None, usage: Usage | None = None,
    ) -> tuple[bool, str | None]:
        """按窗口预算或固定阈值执行主动滚动摘要（不改写历史前缀剪枝），返回 `(是否提交摘要, 失败告警)`。"""
        budget: CompactionBudget | None = None
        if self.profile.compaction_ratio and (
            model_info := self._resolve_model_info(model_info_cache, allow_list_models=True)
        ):
            budget = resolve_compaction_budget(
                self.engine, self.profile, self.session.gateway_name, self.session.model,
                model_info=model_info, reasoning_effort=self._resolve_reasoning_effort(),
            )

        # 仅固定阈值时只在轮首压缩，步间检查需要已知的窗口预算。
        if in_active_round and budget is None:
            return False, None

        threshold = self.profile.compaction_threshold
        if budget:
            threshold = min(budget.threshold, threshold) if threshold > 0 else budget.threshold
        if self._project_snapshot and 0 < threshold <= estimate_request_tokens(
            self._business_messages(fixed_only=True), tool_schemas or [],
        ):
            return False, "AGENTS.md 与固定提示已达到压缩阈值，请精简文件或调高阈值"

        # 比例预算达到阈值即触发。仅配固定阈值时，上次实际用量必须超过阈值。
        last_input_tokens = self._last_input_tokens()
        if budget:
            estimated_tokens = estimate_request_tokens(self._business_messages(), tool_schemas or [])
            if max(last_input_tokens, estimated_tokens) < threshold:
                return False, None
        elif threshold <= 0 or last_input_tokens <= threshold:
            return False, None

        # 在历史用户轮平衡边界生成滚动摘要；单轮长任务步间无更早轮次时回退至本轮早期工具步
        retain_tokens: int | None = budget.retain_tokens if budget is not None else None
        target = self._get_compaction_target(retain_tokens=retain_tokens, max_preserve_start=self._round_upper_bound())
        if not target and in_active_round and retain_tokens is not None:
            target = select_round_cutoff(self.session.messages, offset=self.session.offset, retain_tokens=retain_tokens)
        if not target:
            return False, None

        return self._summarize_context(*target, model_info_cache=model_info_cache, usage=usage)

    def _compact_for_overflow(
        self,
        *,
        model_info_cache: _ModelInfoCache | None = None,
        usage: Usage | None = None,
    ) -> tuple[bool, str | None, bool]:
        """处理首帧前溢出，返回 `(是否有效缓解, 失败告警, 能否升级到轮内摘要)`。"""
        pruned_count: int = self._prune_context(len(self.session.messages))
        target = self._get_compaction_target(retain_tokens=0, max_preserve_start=self._round_upper_bound())
        # 剪枝水位只前进。相同消息重试仍溢出时，新增剪枝数为零，此时才摘要本轮早期步骤。
        if not target and pruned_count == 0:
            target = select_round_cutoff(self.session.messages, offset=self.session.offset, retain_tokens=0)

        if not target:
            return pruned_count > 0, None, pruned_count > 0

        compacted, warning = self._summarize_context(*target, model_info_cache=model_info_cache, usage=usage)
        if self._is_turn_aborted():
            return False, None, False
        if compacted:
            return True, None, False
        return pruned_count > 0, warning, False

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
            step.usage.add(delta.usage)
        if delta.finish_reason:
            step.finish_reason = delta.finish_reason

    def _evaluate_tool_access(
        self, tool_call: ToolCall, allowed_tools: tuple[str, ...] | None = None
    ) -> tuple[ToolResult | None, bool]:
        """审批前和执行前复核本轮工具权限与目录状态，区分协议错误和工具下线。"""
        # 仅授权角色时，外层 delegate 不在实际工具白名单中，仍需返回具体的委派协议错误。
        if tool_call.parse_error and (
            tool_call.name == DELEGATE_TOOL_NAME or isinstance(self.engine.get_local_tool(tool_call.name), AgentTool)
        ):
            return ToolResult(
                id=tool_call.id, name=tool_call.name, content=sanitize_diagnostic(tool_call.parse_error), is_error=True,
            ), True

        allowed = (
            allowed_tools if allowed_tools is not None
            else tuple(dict.fromkeys(schema.name for schema in self._get_tool_schemas()))
        )
        context = active_tool_context.get()
        name = tool_call.name
        protocol_error = name not in allowed or not self._is_tool_permitted(name, context)
        if not protocol_error and self.engine.has_tool(name):
            return None, False

        detail = "未被当前会话授权或不存在" if protocol_error else "当前已不可用或已从目录移除"
        reason = f"工具 [{sanitize_diagnostic(name, max_len=MAX_TOOL_NAME_HINT_CHARS)}] {detail}"
        live = tuple(dict.fromkeys(
            DELEGATE_TOOL_NAME if isinstance(self.engine.get_local_tool(item), AgentTool) else item
            for item in allowed if self._is_tool_permitted(item, context) and self.engine.has_tool(item)
        ))
        return ToolResult(
            id=tool_call.id, name=name, content=_format_tool_denied_message(reason, live), is_error=True,
        ), protocol_error

    def _is_tool_permitted(self, name: str, context: ToolContext | None) -> bool:
        """检查单个工具在当前轮次授权边界与宿主能力下是否允许执行。"""
        # 本轮目录只限制上限，宿主仍可在审批期间撤销授权。
        if context and context.permits and not context.permits(name):
            return False
        if name == SkillManager.TOOL_NAME:
            return self.profile.use_skills
        return name in self.profile.tools and self._is_tool_enabled(name)

    def _execute_tool(
        self, tool_call: ToolCall, *, allowed_tools: tuple[str, ...] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolResult:
        """复核授权后在当前会话的溢写、交互和取消边界内执行工具。"""
        denied, _ = self._evaluate_tool_access(tool_call, allowed_tools)
        if denied is not None:
            return denied

        token = active_dispatching_call.set((tool_call, self))
        try:
            context = active_tool_context.get()
            scope = nullcontext if context else tool_scope(
                self, self._path_policy, cancel_event or self._cancel_event, allowed_tools,
            )
            ask_scope = (
                use_ask_handler(self.ask_handler)
                if self.ask_handler is not None and not is_ask_handler_disabled()
                else nullcontext()
            )
            with scope(), use_spill_dir(self.get_spill_dir()), ask_scope:
                # 旧工作线程只能检查捕获的信号，不能调用 abort_stream() 中止新轮次。
                if (cancelled := get_cancel_check()) is not None and cancelled():
                    return ToolResult(
                        id=tool_call.id, name=tool_call.name, content=f"工具 [{tool_call.name}] 已中止，未执行", is_error=True,
                    )

                policy = context.path_policy if context else self._path_policy
                if policy is not None:
                    return self.engine.execute_tool(tool_call, path_policy=policy)
                return self.engine.execute_tool(tool_call)
        except Exception as exc:
            msg: str = sanitize_diagnostic(f"工具 [{tool_call.name}] 执行失败: {type(exc).__name__}: {exc}")
            return ToolResult(id=tool_call.id, name=tool_call.name, content=msg, is_error=True)
        finally:
            active_dispatching_call.reset(token)

    def _has_ask_handler(self) -> bool:
        """判断当前会话或调用上下文是否可用交互提问处理器。"""
        if is_ask_handler_disabled():
            return False
        return self.ask_handler is not None or get_ask_handler() is not None

    def _is_tool_enabled(self, name: str) -> bool:
        """过滤当前会话缺少前置能力的内置工具（如无保存历史回查、无交互处理器提问）。"""
        if not self.save and self.engine.tool_requires_history(name):
            return False
        return self._has_ask_handler() or not self.engine.tool_requires_ask_handler(name)

    def _effective_profile_tools(self) -> list[str]:
        """返回经当前会话前置能力过滤后的授权工具列表。"""
        return [name for name in self.profile.tools if self._is_tool_enabled(name)]

    def _get_tool_schemas(self) -> list[ToolSchema]:
        """查询当前会话可用的工具 Schema 列表（过滤缺少前置能力的工具，启用技能时追加去重后的 get_skill）。"""
        if is_task_notice(self.id):
            return []
        schemas: list[ToolSchema] = self.engine.get_tool_schemas(self._effective_profile_tools())

        if self.profile.use_skills:
            known: dict[str, str] = (
                parse_skill_catalog(self.session.messages[0].content)
                if self.session.messages and self.session.messages[0].role == Role.SYSTEM
                else {}
            )
            if (skill_schema := self.engine.get_skill_schema(known_descriptions=known)) is not None:
                schemas.append(skill_schema)
        return schemas

    def _partition_tool_batches(
        self, calls: list[ToolCall], *, allowed_tools: tuple[str, ...] | None = None
    ) -> list[list[tuple[int, ToolCall]]]:
        """按轮初目录、JSON 解析状态和并发声明分批，实际权限与参数另行复核。"""
        batches: list[list[tuple[int, ToolCall]]] = []
        last_concurrent: bool = False
        for index, call in enumerate(calls):
            is_concurrent = (
                not call.parse_error
                and (allowed_tools is None or call.name in allowed_tools)
                and self.engine.is_tool_concurrency_safe(call.name)
            )
            if is_concurrent and last_concurrent:
                batches[-1].append((index, call))
            else:
                batches.append([(index, call)])
            last_concurrent = is_concurrent
        return batches

    def _check_approval(self, tool_call: ToolCall) -> ToolResult | None:
        """
        在工具执行前运行可选同步审批回调；放行返回 None，拒绝或异常按 fail-closed 返回错误结果。

        权限分三层：`Profile.tools` 控制会话白名单，本回调执行核心审批，
        四档权限策略 `evaluate_tool_permission()` 则由 CLI/TUI/ACP 等宿主按需装配。
        """
        if self.approve is None or tool_call.parse_error or self._is_turn_aborted():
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

    def _record_tool_start(self, batch: _PendingToolBatch, index: int) -> None:
        """先登记再通知追踪器，回调抛错时仍能在收尾阶段补发结束通知。"""
        batch.open_trace_indices.add(index)
        self.tracer.on_tool_start(batch.calls[index].model_copy(deep=True))

    def _record_tool_end(self, batch: _PendingToolBatch, index: int, result: ToolResult) -> None:
        """在回调前移除下标，避免回调抛错后重复通知。"""
        if index in batch.open_trace_indices:
            batch.open_trace_indices.remove(index)
            self.tracer.on_tool_end(result)

    def _execute_tool_batch(
        self, items: list[tuple[int, ToolCall]], pending_tools: _PendingToolBatch,
        *, allowed_tools: tuple[str, ...] | None = None,
    ) -> None:
        """执行本批次已放行的工具调用：单项直接串行执行，多项经有界线程池并发执行。"""
        if not items:
            return

        try:
            self._mark_pending(items)
            if len(items) == 1:
                index, call = items[0]
                pending_tools.in_flight_indices.add(index)
                run = pending_tools.subagent_run(index, concurrent=False)
                result = self._execute_batch_item(call, run, allowed_tools, self._cancel_event)
                pending_tools.settle(index, result)
            else:
                self._run_concurrent_tools(items, pending_tools, allowed_tools=allowed_tools)
        finally:
            pending_tools.progress.close_group()

    def _mark_pending(self, items: list[tuple[int, ToolCall]]) -> None:
        """审批完成后只记录可能有副作用的调用，提交完整批次时随会话头一并清除。"""
        if not self.save or self.storage_revision is None:
            return

        calls = [
            (call.id, call.name) for _, call in items
            if (tool := self.engine.get_local_tool(call.name)) is None or not tool.read_only
        ]
        if calls:
            self.storage_revision = self.engine.session_store.mark(self.id, self.storage_revision, calls)

    def _execute_batch_item(
        self, call: ToolCall, run: SubagentRun | None, allowed_tools: tuple[str, ...] | None, cancel: threading.Event,
    ) -> ToolResult:
        """只观察经过解析和审批的直接委派，保持工具的实际执行及结算路径一致。"""
        if run is None:
            return self._execute_tool(call, allowed_tools=allowed_tools, cancel_event=cancel)

        with progress_scope(run):
            result = self._execute_tool(call, allowed_tools=allowed_tools, cancel_event=cancel)
        run.finish(failed=result.is_error, cancelled=cancel.is_set())
        return result

    def _run_concurrent_tools(
        self, items: list[tuple[int, ToolCall]], pending_tools: _PendingToolBatch,
        *, allowed_tools: tuple[str, ...] | None = None,
    ) -> None:
        """并发执行同批工具，逐项复制调用上下文并按原下标回填结果。"""
        turn_cancel: threading.Event = self._cancel_event
        executor = ThreadPoolExecutor(max_workers=min(len(items), MAX_TOOL_CONCURRENCY), thread_name_prefix="vnag-tool")
        future_to_index: dict[Future[ToolResult | None], int] = {}
        completed: bool = False

        def _run_if_active(call: ToolCall, run: SubagentRun | None) -> ToolResult | None:
            if (cancelled := get_cancel_check()) is not None and cancelled():
                return None

            return self._execute_batch_item(call, run, allowed_tools, turn_cancel)

        try:
            for index, call in items:
                if self._is_turn_aborted(turn_cancel):
                    return

                # 每项调用独占一份上下文，工作线程不改写共享结果槽。
                context: contextvars.Context = contextvars.copy_context()
                pending_tools.in_flight_indices.add(index)
                run = pending_tools.subagent_run(index, concurrent=True)
                future_to_index[executor.submit(context.run, _run_if_active, call, run)] = index

            pending: set[Future[ToolResult | None]] = set(future_to_index)
            while pending:
                if self._is_turn_aborted(turn_cancel):
                    return

                # 短轮询让中止信号不必等到任一阻塞调用返回。
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for future in done:
                    pending_tools.settle(future_to_index[future], future.result())
                pending_tools.progress.drain()

            completed = True
        except BaseException:
            turn_cancel.set()
            raise
        finally:
            if not completed:
                # 已取消的排队项可判定为未执行。保留仍在运行或抛错的下标，收尾时报告结果未知。
                for future, index in future_to_index.items():
                    if index not in pending_tools.in_flight_indices:
                        continue

                    if future.cancel():
                        pending_tools.settle(index, None)
                    elif future.done() and not future.cancelled() and future.exception() is None:
                        pending_tools.settle(index, future.result())

            executor.shutdown(wait=wait_for_tool_cleanup(completed=completed), cancel_futures=not completed)

    @staticmethod
    def _close_pending_tools(batch: _PendingToolBatch) -> list[ToolResult]:
        """按原序保留已知结果，并区分尚未执行与执行结果未知的调用。"""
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
                batch.results[index] = result
            closed_results.append(result)
        return closed_results

    def _finalize_stream(
        self, checkpoint: int, pending_tools: _PendingToolBatch | None, *, skip_save: bool = False
    ) -> None:
        """中止时补齐工具结果或回滚到最近一次完整交互，最后按需保存会话。"""
        closed_results: list[ToolResult] = []
        if self.aborted:
            if pending_tools is not None:
                closed_results = self._close_pending_tools(pending_tools)
            else:
                del self.session.messages[checkpoint:]
                step: StepResult | None = self.current_step
                if step and (step.content or step.thinking):
                    self.session.messages.append(_step_to_message(step, complete=False))
                self._clamp_watermarks(len(self.session.messages))

        # 追踪器仍在结果入历史前收到通知。即使通知失败，也要保存完整的调用与结果。
        try:
            if pending_tools is not None:
                for index, result in enumerate(closed_results):
                    self._record_tool_end(pending_tools, index, result)
        finally:
            if closed_results and pending_tools is not None:
                self.session.messages.append(Message(role=Role.USER, tool_results=pending_tools.model_results()))
            self.current_step = None
            if not skip_save:
                self.save_session()


# --- AgentTool：将 Profile 封装为单入参子智能体工具 ---


class AgentTool(LocalTool):
    """智能体工具：将 Profile 封装为单入参可调用工具，每次调用使用独立临时会话。"""

    def __init__(
        self, engine: "AgentEngine", profile: Profile, model: str,
        name: str = "", description: str = "", *, gateway_name: str | None = None, read_only: bool = False,
    ) -> None:
        """绑定角色、模型和网关，可显式限制为只读角色。"""
        resolved_name = (name or profile.name).replace("_", "-")
        super().__init__(
            self._dispatch, f"agent_{resolved_name}", description or f"调用智能体 [{profile.name}] 处理任务",
            read_only=read_only,
        )
        self.engine: AgentEngine = engine
        self.profile: Profile = profile
        self.model: str = model
        self.gateway_name: str = gateway_name or ""

    def _dispatch(self, task: str) -> str:
        context = active_tool_context.get()
        return self.run(task, path_policy=context.path_policy if context else None)

    def run(self, task: str, *, path_policy: PathPolicy | None = None) -> str:
        """同步执行固定角色，继承父审批和取消信号，原样返回正文并关闭临时会话。"""
        validate_path_policy(path_policy)
        if not isinstance(task, str) or not task.strip():
            raise ToolError("固定角色需要非空字符串 task")
        return run_role(self, task, path_policy)
