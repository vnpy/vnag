"""TUI 后台同步工作线程桥接、结构化工具追踪器（TuiTurnTracer）与 Future 交互握手闸门。"""

from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
import difflib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Final, Literal

from ..agent import TaskAgent
from ..host.bootstrap import (
    is_read_only_tool_call,
    is_workspace_edit_tool_call,
)
from ..host.tasks import background_approval
from ..constant import FATAL_WARNING_CODES, DeltaEvent, FinishReason
from ..gateway import redact_diagnostic_text, sanitize_diagnostic
from ..interaction import AskPayload
from ..object import Attachment, Delta, Message, Request, SubagentProgress, ToolCall, ToolError, ToolResult, Usage
from ..policy import (
    PermissionDecision,
    PermissionMode,
    evaluate_tool_permission,
    matches_workspace_policy,
)
from ..tracer import LogTracer
from .cards import ToolCardFinished as ToolCardFinished, ToolCardProgress, ToolCardStarted as ToolCardStarted

ApproveDecision = Literal["allow_once", "allow_always", "deny", "deny_always"]
TuiPermissionMode = PermissionMode

type _ToolKey = tuple[str, str]  # (tool_call.id, tool_call.name)

_SUBAGENT_PROGRESS_LABELS: Final[dict[str, str]] = {
    "started": "子任务运行中",
    "completed": "子任务已完成",
    "failed": "子任务失败",
    "cancelled": "子任务已取消",
}

# 工具参数脱敏与摘要解析正则
_SENSITIVE_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:api[_-]?key|token|secret|password|passwd|authorization|cookie|credential)",
    re.IGNORECASE,
)
_EXIT_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\[exit code:\s*(-?\d+)\]")
_PATCH_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$",
    re.MULTILINE,
)

# 预览截断与高频流式合帧阈值
_MAX_INPUT_PREVIEW_CHARS: Final[int] = 6_000  # 工具输入/Diff 预览保留正文字符数（超长时追加截断提示）
_MAX_OUTPUT_PREVIEW_CHARS: Final[int] = 6_000  # 工具输出预览保留正文字符数（超长时追加截断提示）
_MAX_ARG_VALUE_CHARS: Final[int] = 2_000  # 单个字符串参数值脱敏后保留正文字符数（超长时追加截断提示）
_MAX_SUMMARY_CHARS: Final[int] = 88  # 工具卡片标题单行摘要最大字符数
_STREAM_COALESCE_INTERVAL_SECONDS: Final[float] = 0.025  # 高频流式增量合并窗口（约 40fps）
_AUTO_TITLE_MIN_MESSAGES: Final[int] = 3  # 默认名称会话触发自动命名的最小消息条数（未改名时后续轮次仍可重试）
_AUTO_TITLE_MAX_CHARS: Final[int] = 12  # 向模型请求生成的目标标题长度（提示词软约束）


# --- 跨线程只读事件载荷（工作线程投递，UI 线程消费） ---


@dataclass(frozen=True, slots=True)
class StreamTextChunk:
    """合并后的流式文本或思考增量。"""

    turn_id: int
    kind: Literal["thinking", "content"]
    text: str


@dataclass(frozen=True, slots=True)
class TodosUpdated:
    """`write_todos` 成功执行后的最新声明式待办列表快照。"""

    turn_id: int
    items: tuple[tuple[str, str], ...]  # ((content, status), ...)


@dataclass(frozen=True, slots=True)
class StepUsageReported:
    """单步推理完成后的上下文窗口占用与缓存命中快照。"""

    turn_id: int
    context_tokens: int
    cache_read_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TurnUsageDelta:
    """流式增量 Token 用量（来自 `Delta.usage`，不重复统计）。"""

    turn_id: int
    usage: Usage


@dataclass(frozen=True, slots=True)
class TurnNotice:
    """单轮过程中的结构化告警或错误提示。"""

    turn_id: int
    level: Literal["info", "warning", "error"]
    message: str
    code: str = ""


@dataclass(frozen=True, slots=True)
class SteerInjected:
    """轮中转向消息已写入历史的通知。"""

    turn_id: int
    content: str
    attachment_count: int = 0
    remaining: int = 0


@dataclass(frozen=True, slots=True)
class ApproveRequested:
    """工具审批请求（工作线程已阻塞等待对应 `request_id` Future）。"""

    turn_id: int
    request_id: str
    tool_name: str
    summary: str
    input_preview: str
    is_diff: bool


@dataclass(frozen=True, slots=True)
class AskUserRequested:
    """`ask_user` 提问请求（工作线程已阻塞等待对应 `request_id` Future）。"""

    turn_id: int
    request_id: str
    payload: AskPayload


@dataclass(frozen=True, slots=True)
class TurnFinished:
    """单轮对话彻底结束并落盘后的收尾通知。"""

    turn_id: int
    aborted: bool
    failed: bool
    title: str = ""


@dataclass(frozen=True, slots=True)
class CompactFinished:
    """后台手动压缩完成事件。"""

    turn_id: int
    compacted: bool
    warning: str | None
    usage: Usage


@dataclass(frozen=True, slots=True)
class TitleFinished:
    """后台手动生成标题完成事件。"""

    turn_id: int
    title: str
    error: str | None = None


type WorkerEvent = (
    StreamTextChunk
    | ToolCardStarted
    | ToolCardFinished
    | ToolCardProgress
    | TodosUpdated
    | StepUsageReported
    | TurnUsageDelta
    | TurnNotice
    | SteerInjected
    | ApproveRequested
    | AskUserRequested
    | TurnFinished
    | CompactFinished
    | TitleFinished
)


# --- 工具参数脱敏、摘要与拟议 Diff 格式化 ---


def sanitize_tool_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """对工具参数字典执行递归敏感键脱敏（含嵌套列表与字典），避免泄露凭据。"""
    cleaned: dict[str, Any] = {}
    for key, value in arguments.items():
        key_text: str = str(key)
        if _SENSITIVE_KEY_PATTERN.search(key_text):
            cleaned[key_text] = "***"
        else:
            cleaned[key_text] = _sanitize_value(value)
    return cleaned


def summarize_tool_call(tool_name: str, arguments: Mapping[str, Any], *, cwd: Path) -> str:
    """生成工具卡片标题所需的 1 行操作摘要。"""
    match tool_name:
        case "run_shell":
            return _preview_one_line(arguments.get("command", ""))
        case "read" | "read_image" | "write" | "edit":
            target: str = _display_path(arguments.get("path", ""), cwd)
            if tool_name == "write" and isinstance(arguments.get("content"), str):
                return _preview_one_line(f"{target} ({len(arguments['content'])} 字符)")
            if tool_name == "edit" and arguments.get("replace_all"):
                return _preview_one_line(f"{target} [全部替换]")
            return _preview_one_line(target)
        case "apply_patch":
            patch_text: Any = arguments.get("patch")
            if isinstance(patch_text, str):
                files: list[str] = [
                    _display_path(match.group(1), cwd)
                    for match in _PATCH_PATH_PATTERN.finditer(patch_text)
                ]
                if files:
                    unique_files: list[str] = list(dict.fromkeys(files))
                    shown: str = ", ".join(unique_files[:3])
                    extra: str = f" 等 {len(unique_files)} 个文件" if len(unique_files) > 3 else ""
                    return _preview_one_line(shown + extra)
            return "补丁变更"
        case "glob" | "grep":
            pattern: str = str(arguments.get("pattern", ""))
            path: str = _display_path(arguments.get("path", ""), cwd)
            return _preview_one_line(f"{pattern} ({path})" if path else pattern)
        case "web_search":
            return _preview_one_line(arguments.get("query", ""))
        case "web_fetch":
            return _preview_one_line(arguments.get("url", ""))
        case "delegate":
            return _preview_one_line(
                f"{arguments.get('agent') or arguments.get('model') or arguments.get('gateway') or 'delegate'}: "
                f"{arguments.get('task', '')}"
            )
        case "list_models":
            return _preview_one_line(arguments.get("gateway") or "已注册网关")
        case _:
            if not arguments:
                return ""
            safe_args: dict[str, Any] = sanitize_tool_arguments(arguments)
            first_key: str = next(iter(safe_args))
            return _preview_one_line(f"{first_key}={safe_args[first_key]}")


def summarize_tool_result(tool_name: str, result: ToolResult) -> str:
    """从工具执行结果中提取紧凑状态尾标（如 `run_shell` 退出码）。"""
    if tool_name == "run_shell":
        match = _EXIT_CODE_PATTERN.search(result.content)
        if match:
            return f"[exit={match.group(1)}]"
    return ""


def build_tool_card_input(
    tool_call: ToolCall,
    *,
    cwd: Path,
) -> tuple[str, bool, tuple[int, int] | None]:
    """单次构造工具卡片输入详情，返回 `(预览文本, 是否为 Diff, 增删行统计)`。"""
    args: dict[str, Any] = tool_call.arguments

    if raw_diff := _build_raw_tool_diff(tool_call, cwd=cwd):
        return (
            _truncate_block(raw_diff, max_chars=_MAX_INPUT_PREVIEW_CHARS),
            True,
            count_diff_changes(raw_diff),
        )

    match tool_call.name:
        case "run_shell":
            command: str = str(args.get("command", ""))
            scope: str = _display_path(args.get("cwd", ""), cwd)
            header: str = f"$ {command}" if not scope else f"[{scope}] $ {command}"
            return _truncate_block(header, max_chars=_MAX_INPUT_PREVIEW_CHARS), False, None
        case "write":
            target: str = _display_path(args.get("path", ""), cwd)
            content: Any = args.get("content")
            body: str = str(content) if isinstance(content, str) else ""
            preview: str = f"文件: {target} ({len(body)} 字符)\n\n{body}"
            return _truncate_block(preview, max_chars=_MAX_INPUT_PREVIEW_CHARS), False, None

    safe_args: dict[str, Any] = sanitize_tool_arguments(args)
    if not safe_args:
        return "(无参数)", False, None

    formatted: str = json.dumps(safe_args, ensure_ascii=False, indent=2)
    return _truncate_block(formatted, max_chars=_MAX_INPUT_PREVIEW_CHARS), False, None


def format_tool_card_input(tool_call: ToolCall, *, cwd: Path) -> tuple[str, bool]:
    """格式化工具卡片的输入详情，返回 `(预览文本, 是否为 Diff 内容)`。"""
    preview, is_diff, _ = build_tool_card_input(tool_call, cwd=cwd)
    return preview, is_diff


def format_tool_card_output(result: ToolResult) -> str:
    """格式化工具执行结果预览（自动脱敏与限长）。"""
    text: str = result.content.strip()
    if not text:
        return "(无输出)"
    return _truncate_block(text, max_chars=_MAX_OUTPUT_PREVIEW_CHARS)


def count_diff_changes(diff_text: str) -> tuple[int, int] | None:
    """统计统一 Diff 或 `apply_patch` 文本中的新增与删除行数，无变更返回 None。"""
    added: int = 0
    removed: int = 0
    in_change_body: bool = False

    for line in diff_text.splitlines():
        if line.startswith("diff "):
            in_change_body = False
        elif line.startswith("@@") or line.strip() == "*** Begin Patch":
            in_change_body = True

        # 统一 Diff 的文件头在变更块之前，apply_patch 则用星号标记文件头。
        if not in_change_body and (line in ("+++", "---") or line.startswith(("+++ ", "--- ", "+++\t", "---\t"))):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1

    if added == 0 and removed == 0:
        return None
    return added, removed


def extract_todo_items(arguments: Mapping[str, Any]) -> tuple[tuple[str, str], ...] | None:
    """从 `write_todos` 参数中提取规范化的 `(content, status)` 只读元组。"""
    raw_todos: Any = arguments.get("todos")
    if not isinstance(raw_todos, list):
        return None

    parsed: list[tuple[str, str]] = []
    for item in raw_todos:
        if not isinstance(item, Mapping):
            continue
        content: str = str(item.get("content") or "").strip()
        status: str = str(item.get("status") or "pending").strip()
        if content:
            parsed.append((content, status))

    return tuple(parsed)


# --- TUI 工具执行追踪器 ---


class TuiTurnTracer(LogTracer):
    """
    面向 TUI 的轻量 Trace 拦截器。

    延迟初始化底层 `LogTracer` 文件句柄，以 `(call_id, name)` FIFO 队列精确配对工具起止，
    向 UI 线程投递脱敏参数/Diff 与输出事件，并在中止时为在途卡片补齐闭合。
    """

    def __init__(
        self,
        *,
        session_id: str,
        profile_name: str,
        cwd: Path,
        log_dir: Path | None,
        post_event: Callable[[WorkerEvent], None],
    ) -> None:
        """初始化延迟日志追踪状态与跨线程事件回调。"""
        # 静态会话与回调配置
        self.session_id: str = session_id
        self.profile_name: str = profile_name
        self._cwd: Path = cwd
        self._log_dir: Path | None = log_dir
        self._post_event: Callable[[WorkerEvent], None] = post_event

        # 并发工具调用共享状态（由 _lock 保护；底层文件日志延迟初始化）
        self._file_tracer: LogTracer | None = None
        self._lock: threading.Lock = threading.Lock()
        self._turn_id: int = 0
        self._step_seq: int = 0
        self._call_seq: int = 0
        self._active_ids: dict[_ToolKey, list[str]] = {}
        self._card_started_at: dict[str, float] = {}
        self._pending_todos: dict[str, tuple[tuple[str, str], ...]] = {}

    def begin_turn(self, turn_id: int) -> None:
        """绑定当前轮次编号并重置步号与工具映射。"""
        with self._lock:
            self._turn_id = turn_id
            self._step_seq = 0
            self._call_seq = 0
            self._active_ids.clear()
            self._card_started_at.clear()
            self._pending_todos.clear()

    def close_unfinished_cards(self, *, reason: str = "已中止") -> None:
        """在轮次异常或中止收尾时，为所有尚未闭合的在途工具卡片补发失败终态。"""
        now: float = time.monotonic()
        with self._lock:
            turn_id: int = self._turn_id
            closing_events: list[ToolCardFinished] = [
                ToolCardFinished(
                    turn_id=turn_id,
                    card_id=card_id,
                    name=tool_key[1],
                    summary_suffix=f"[{reason}]",
                    output_preview=reason,
                    success=False,
                    elapsed_seconds=max(0.0, now - self._card_started_at.pop(card_id, now)),
                )
                for tool_key, ids in self._active_ids.items()
                for card_id in ids
            ]
            self._active_ids.clear()
            self._card_started_at.clear()
            self._pending_todos.clear()

        for event in closing_events:
            self._safe_post(event)

    def on_llm_start(self, request: Request) -> None:
        """记录单步请求开始并递增步号。"""
        with self._lock:
            self._step_seq += 1
            self._call_seq = 0

        if tracer := self._ensure_file_tracer():
            tracer.on_llm_start(request)

    def on_llm_delta(self, delta: Delta) -> None:
        """转发底层文件日志（正文与思考由主生成器消费，不在此重复投递）。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_llm_delta(delta)

    def on_llm_end(self, message: Message) -> None:
        """单步推理完成后上报本步实际输入 Token（用于底栏上下文窗口占比）。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_llm_end(message)

        used_tokens: int = message.usage.total_input_tokens
        if used_tokens <= 0:
            return

        with self._lock:
            turn_id: int = self._turn_id

        self._safe_post(
            StepUsageReported(
                turn_id=turn_id,
                context_tokens=used_tokens,
                cache_read_tokens=message.usage.cache_read_tokens,
            )
        )

    def on_tool_start(self, tool_call: ToolCall) -> None:
        """分配唯一卡片 ID，构造脱敏参数/拟议 Diff 并向 UI 投递工具开始事件。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_tool_start(tool_call)

        key: _ToolKey = (tool_call.id, tool_call.name)
        todo_snapshot: tuple[tuple[str, str], ...] | None = (
            extract_todo_items(tool_call.arguments)
            if tool_call.name == "write_todos"
            else None
        )

        with self._lock:
            self._call_seq += 1
            turn_id: int = self._turn_id
            card_id: str = f"t{turn_id}-s{self._step_seq}-c{self._call_seq}"
            self._active_ids.setdefault(key, []).append(card_id)
            self._card_started_at[card_id] = time.monotonic()
            if todo_snapshot is not None:
                self._pending_todos[card_id] = todo_snapshot

        summary: str = summarize_tool_call(tool_call.name, tool_call.arguments, cwd=self._cwd)
        input_preview, is_diff, diff_stats = build_tool_card_input(tool_call, cwd=self._cwd)

        self._safe_post(
            ToolCardStarted(
                turn_id=turn_id,
                card_id=card_id,
                name=tool_call.name,
                summary=summary,
                input_preview=input_preview,
                is_diff=is_diff,
                diff_stats=diff_stats,
            )
        )

    def on_subagent_progress(self, progress: SubagentProgress) -> None:
        """按工具调用位置定位卡片，为 UI 线程投递子任务状态摘要。"""
        with self._lock:
            turn_id = self._turn_id
            card_id = f"t{turn_id}-s{self._step_seq}-c{progress.call_index + 1}"
            key = (progress.call_id, progress.name)
            if progress.session_id != self.session_id or card_id not in self._active_ids.get(key, ()):
                return

        summary = _SUBAGENT_PROGRESS_LABELS[progress.status]
        self._safe_post(ToolCardProgress(turn_id, card_id, summary, progress.elapsed_ms / 1000))

    def on_tool_end(self, result: ToolResult) -> None:
        """按 FIFO 弹出对应卡片 ID 并向 UI 投递成对闭合的工具结束事件与耗时。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_tool_end(result)

        key: _ToolKey = (result.id, result.name)
        now: float = time.monotonic()

        with self._lock:
            turn_id: int = self._turn_id
            queue_ids: list[str] | None = self._active_ids.get(key)
            if not queue_ids:
                return
            card_id: str = queue_ids.pop(0)
            if not queue_ids:
                self._active_ids.pop(key, None)
            started_at: float | None = self._card_started_at.pop(card_id, None)
            todo_snapshot: tuple[tuple[str, str], ...] | None = self._pending_todos.pop(card_id, None)

        elapsed: float = max(0.0, now - started_at) if started_at is not None else 0.0
        self._safe_post(
            ToolCardFinished(
                turn_id=turn_id,
                card_id=card_id,
                name=result.name,
                summary_suffix=summarize_tool_result(result.name, result),
                output_preview=format_tool_card_output(result),
                success=not result.is_error,
                elapsed_seconds=elapsed,
            )
        )

        if todo_snapshot is not None and not result.is_error:
            self._safe_post(TodosUpdated(turn_id=turn_id, items=todo_snapshot))

    def _ensure_file_tracer(self) -> LogTracer | None:
        """在锁外按需延迟创建底层分会话文件日志追踪器，再短时加锁发布单例引用。"""
        existing: LogTracer | None = self._file_tracer
        if existing is not None:
            return existing

        created: LogTracer | None = None
        with suppress(Exception):
            created = LogTracer(
                session_id=self.session_id,
                profile_name=self.profile_name,
                log_dir=self._log_dir,
                include_content=False,
            )
        if created is None:
            return None

        with self._lock:
            if self._file_tracer is None:
                self._file_tracer = created
            return self._file_tracer

    def _safe_post(self, event: WorkerEvent) -> None:
        """安全投递跨线程事件，避免 UI 已退出时抛出异常。"""
        with suppress(Exception):
            self._post_event(event)


# --- 审批与 ask_user 同步 Future 交互闸门 ---


class InteractionGate:
    """
    管理后台同步工具线程与 TUI 模态弹窗之间的 `approve` / `ask_user` 一次性 Future 握手。

    所有挂起请求登记在同一把锁下；中止或退出时通过 `cancel_all()` 发送拒绝/空串以唤醒等待中的工具线程。
    """

    def __init__(
        self,
        *,
        cwd: Path,
        permission_mode: TuiPermissionMode,
        post_event: Callable[[WorkerEvent], None],
    ) -> None:
        """初始化权限模式、会话级审批记忆与挂起 Future 登记表。"""
        # 外部配置与回调
        self._cwd: Path = cwd
        self.permission_mode: TuiPermissionMode = permission_mode
        self._post_event: Callable[[WorkerEvent], None] = post_event

        # 跨线程共享状态（全部受 _lock 保护）
        self._lock: threading.Lock = threading.Lock()
        self._seq: int = 0
        self._cancelled: bool = False
        self._turn_id: int = 0
        self._approved_tools: set[str] = set()
        self._denied_tools: set[str] = set()
        self._pending_approves: dict[str, Future[bool]] = {}
        self._pending_asks: dict[str, Future[str]] = {}

    @property
    def is_cancelled(self) -> bool:
        """判断当前轮交互闸门是否已进入取消状态。"""
        with self._lock:
            return self._cancelled

    @property
    def has_pending(self) -> bool:
        """判断是否存在尚未结算的挂起审批或提问 Future。"""
        with self._lock:
            return bool(self._pending_approves or self._pending_asks)

    def begin_turn(self, turn_id: int) -> None:
        """新轮开始时复位取消标记并记录轮次编号。"""
        with self._lock:
            self._turn_id = turn_id
            self._cancelled = False

    def reset_session_memory(self) -> None:
        """切换或新建会话时清空本会话的「始终允许/始终拒绝」工具记忆。"""
        with self._lock:
            self._approved_tools.clear()
            self._denied_tools.clear()

    def snapshot_background_approval(self, agent: TaskAgent) -> Callable[[ToolCall], bool]:
        """固定提交时的权限模式和拒绝记忆，后台工具无需等待弹窗。"""
        with self._lock:
            mode = self.permission_mode
            denied_tools = frozenset(self._denied_tools)
        return background_approval(agent, permission_mode=mode, cwd=self._cwd, denied_tools=denied_tools)

    def create_approve_callback(self, agent: TaskAgent) -> Callable[[ToolCall], bool]:
        """构造绑定到指定会话引擎的同步 `TaskAgent.approve` 回调。"""
        def _approve(tool_call: ToolCall) -> bool:
            is_read_only: bool = is_read_only_tool_call(agent.engine, tool_call)
            if tool_call.name == "ask_user" or is_read_only:
                return True

            # 单次读取快照，避免同一校验周期内权限模式被 UI 线程切换导致判断分裂
            mode: TuiPermissionMode = self.permission_mode
            if mode == "read_only":
                raise ToolError(
                    f"工具 [{tool_call.name}] 需要写入或执行权限；当前会话处于只读权限模式"
                )

            is_edit: bool = is_workspace_edit_tool_call(agent.engine, tool_call)
            workspace_matched: bool = matches_workspace_policy(agent.path_policy, self._cwd)
            with self._lock:
                if self._cancelled or agent.aborted:
                    return False
                decision: PermissionDecision = evaluate_tool_permission(
                    mode,
                    is_read_only=False,
                    is_workspace_edit=is_edit,
                    workspace_matched=workspace_matched,
                    tool_name=tool_call.name,
                    approved_tools=self._approved_tools,
                    denied_tools=self._denied_tools,
                )
                if decision == "deny":
                    return False
                if decision == "allow":
                    return True

                self._seq += 1
                request_id: str = f"approve-{self._seq}"
                turn_id: int = self._turn_id
                future: Future[bool] = Future()
                self._pending_approves[request_id] = future

            try:
                summary: str = summarize_tool_call(
                    tool_call.name,
                    tool_call.arguments,
                    cwd=self._cwd,
                )
                input_preview, is_diff = format_tool_card_input(tool_call, cwd=self._cwd)
                self._post_event(
                    ApproveRequested(
                        turn_id=turn_id,
                        request_id=request_id,
                        tool_name=tool_call.name,
                        summary=summary,
                        input_preview=input_preview,
                        is_diff=is_diff,
                    )
                )
                return future.result()
            finally:
                with self._lock:
                    self._pending_approves.pop(request_id, None)

        return _approve

    def ask_user(self, payload: AskPayload) -> str:
        """同步阻塞等待 UI 弹出 `AskUserModal` 并回传用户答案；已取消时立即返回空串。"""
        with self._lock:
            if self._cancelled:
                return ""
            self._seq += 1
            request_id: str = f"ask-{self._seq}"
            turn_id: int = self._turn_id
            future: Future[str] = Future()
            self._pending_asks[request_id] = future

        try:
            self._post_event(
                AskUserRequested(
                    turn_id=turn_id,
                    request_id=request_id,
                    payload=payload,
                )
            )
            return future.result()
        finally:
            with self._lock:
                self._pending_asks.pop(request_id, None)

    def resolve_approve(
        self,
        request_id: str,
        tool_name: str,
        decision: ApproveDecision,
    ) -> bool:
        """
        在 UI 线程收到用户审批选择后结算对应 Future 并更新会话记忆。

        仅当成功认领到尚未取消的挂起 Future 时才写入「始终允许/始终拒绝」记忆，
        防止已取消弹窗的迟到回调污染下一轮权限状态。
        """
        allow: bool = decision in ("allow_once", "allow_always")
        with self._lock:
            future: Future[bool] | None = self._pending_approves.pop(request_id, None)
            if future is None or future.done() or self._cancelled:
                return False
            if decision == "allow_always":
                self._approved_tools.add(tool_name)
            elif decision == "deny_always":
                self._denied_tools.add(tool_name)

        future.set_result(allow)
        return True

    def resolve_ask(self, request_id: str, answer: str | None) -> bool:
        """在 UI 线程收到用户回答或取消后结算对应 `ask_user` Future。"""
        with self._lock:
            future: Future[str] | None = self._pending_asks.pop(request_id, None)
            if future is None or future.done():
                return False

        future.set_result(answer or "")
        return True

    def cancel_all(self) -> None:
        """置位取消标志并以拒绝/空串结算全部挂起 Future，唤醒阻塞在交互弹窗上的工具线程。"""
        with self._lock:
            self._cancelled = True
            approves: list[Future[bool]] = list(self._pending_approves.values())
            asks: list[Future[str]] = list(self._pending_asks.values())
            self._pending_approves.clear()
            self._pending_asks.clear()

        for approve_future in approves:
            if not approve_future.done():
                approve_future.set_result(False)
        for ask_future in asks:
            if not ask_future.done():
                ask_future.set_result("")


# --- 单写者串行后台任务调度器 ---


class TurnRunner:
    """
    串行管理 TUI 的后台同步任务线程（流式对话、手动压缩与标题生成）。

    采用非 daemon 线程并确保同一时刻仅有一个后台任务修改 `TaskAgent` 状态。
    """

    def __init__(self, post_event: Callable[[WorkerEvent], None]) -> None:
        """初始化后台线程引用与轮次单调序号。"""
        self._post_event: Callable[[WorkerEvent], None] = post_event
        self._lock: threading.Lock = threading.Lock()
        self._turn_seq: int = 0
        self._starting: bool = False  # 覆盖锁内占位至线程成功启动前的窗口，防并发双启
        self._start_done: threading.Event = threading.Event()
        self._start_done.set()
        self._thread: threading.Thread | None = None
        self._active_agent: TaskAgent | None = None
        self._active_gate: InteractionGate | None = None
        self._active_kind: Literal["chat", "compact", "title"] | None = None
        self._explicit_abort: bool = False

    @property
    def is_running(self) -> bool:
        """判断当前是否有后台推理、压缩或标题生成线程仍在运行。"""
        with self._lock:
            return self._starting or (self._thread is not None and self._thread.is_alive())

    def _is_chat_running_locked(self) -> bool:
        """在持有 `_lock` 时判断是否处于未中止的活跃对话流式轮次。"""
        return (
            self._active_kind == "chat"
            and not self._explicit_abort
            and (self._starting or (self._thread is not None and self._thread.is_alive()))
        )

    @property
    def is_chat_running(self) -> bool:
        """判断当前是否有活跃对话流式轮次正在执行（压缩与标题任务返回 False）。"""
        with self._lock:
            return self._is_chat_running_locked()

    def steer_current(
        self,
        prompt: str,
        *,
        attachments: list[Attachment] | None = None,
    ) -> tuple[bool, int]:
        """向当前在途对话轮次排队一条轮中转向消息，返回 `(是否入队成功, 当前剩余排队条数)`。"""
        with self._lock:
            agent: TaskAgent | None = self._active_agent if self._is_chat_running_locked() else None

        if agent is None:
            return False, 0
        queued: bool = agent.steer(prompt, attachments=attachments)
        return queued, agent.pending_steers

    def start_chat_turn(
        self,
        agent: TaskAgent,
        prompt: str,
        *,
        tracer: TuiTurnTracer,
        gate: InteractionGate,
        attachments: list[Attachment] | None = None,
    ) -> int:
        """启动新的流式对话工作线程，返回本次分配的 `turn_id`；忙碌时抛出 `RuntimeError`。"""
        def _prepare(turn_id: int) -> None:
            tracer.begin_turn(turn_id)
            gate.begin_turn(turn_id)

        def _create_worker(turn_id: int) -> Callable[[], None]:
            def _worker() -> None:
                self._run_chat_worker(
                    turn_id=turn_id,
                    agent=agent,
                    prompt=prompt,
                    tracer=tracer,
                    attachments=attachments,
                )

            return _worker

        return self._launch_task(
            agent=agent,
            gate=gate,
            kind="chat",
            thread_name_prefix="vnag-tui-turn",
            prepare=_prepare,
            worker_factory=_create_worker,
        )

    def start_compact(self, agent: TaskAgent) -> int:
        """在后台非 daemon 线程中执行手动 `agent.compact()`，避免阻塞 TUI 事件循环。"""
        def _create_worker(turn_id: int) -> Callable[[], None]:
            def _worker() -> None:
                usage = Usage()
                compacted: bool = False
                warning: str | None = None
                try:
                    if not self._is_explicitly_aborted():
                        compacted, warning = agent.compact(usage=usage)
                except Exception as exc:
                    warning = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
                finally:
                    self._clear_active_refs()
                    self._post_event(
                        CompactFinished(
                            turn_id=turn_id,
                            compacted=compacted,
                            warning=warning,
                            usage=usage,
                        )
                    )

            return _worker

        return self._launch_task(
            agent=agent,
            gate=None,
            kind="compact",
            thread_name_prefix="vnag-tui-compact",
            worker_factory=_create_worker,
        )

    def start_title(self, agent: TaskAgent) -> int:
        """在后台非 daemon 线程中执行 `agent.generate_title()`，避免同步请求冻结 UI。"""
        def _create_worker(turn_id: int) -> Callable[[], None]:
            def _worker() -> None:
                title: str = ""
                error: str | None = None
                try:
                    if not self._is_explicitly_aborted():
                        generated: str = agent.generate_title()
                        if generated and not self._is_explicitly_aborted():
                            agent.rename(generated)
                            title = generated
                except Exception as exc:
                    error = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
                finally:
                    self._clear_active_refs()
                    self._post_event(
                        TitleFinished(
                            turn_id=turn_id,
                            title=title,
                            error=error,
                        )
                    )

            return _worker

        return self._launch_task(
            agent=agent,
            gate=None,
            kind="title",
            thread_name_prefix="vnag-tui-title",
            worker_factory=_create_worker,
        )

    def abort_current(self) -> bool:
        """向在途任务发送取消信号并解除全部挂起审批/提问交互；有在途任务时返回 True。"""
        with self._lock:
            agent: TaskAgent | None = self._active_agent
            gate: InteractionGate | None = self._active_gate
            running: bool = self._starting or (self._thread is not None and self._thread.is_alive())
            if running:
                self._explicit_abort = True

        # 核心中止信号不能唤醒正在等待用户答复的线程，审批和提问也要单独解除。
        if agent is not None:
            agent.abort_stream()
        if gate is not None:
            gate.cancel_all()
        return running

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """有界等待当前工作线程退出，返回是否已空闲（阻塞网络调用无法保证在超时内强停）。"""
        deadline: float = time.monotonic() + max(0.0, timeout)

        # 若另一线程正处于启动窗口，先在剩余预算内等待线程对象就绪
        if not self._start_done.is_set():
            remaining: float = max(0.0, deadline - time.monotonic())
            if not self._start_done.wait(timeout=remaining):
                return False

        with self._lock:
            if self._starting:
                return False
            thread: threading.Thread | None = self._thread

        if thread is None or not thread.is_alive():
            return True

        remaining = max(0.0, deadline - time.monotonic())
        thread.join(timeout=remaining)
        return not thread.is_alive()

    def _launch_task(
        self,
        *,
        agent: TaskAgent,
        gate: InteractionGate | None,
        kind: Literal["chat", "compact", "title"],
        thread_name_prefix: str,
        worker_factory: Callable[[int], Callable[[], None]],
        prepare: Callable[[int], None] | None = None,
    ) -> int:
        """原子占位分配新 `turn_id` 并启动单个非 daemon 后台工作线程。"""
        with self._lock:
            if self._starting or (self._thread is not None and self._thread.is_alive()):
                raise RuntimeError("当前已有任务正在执行")
            self._turn_seq += 1
            turn_id: int = self._turn_seq
            self._starting = True
            self._start_done.clear()
            self._active_agent = agent
            self._active_gate = gate
            self._active_kind = kind
            self._explicit_abort = False

        try:
            if prepare is not None:
                prepare(turn_id)

            # 若启动窗口期间收到取消，补发一次取消给 gate，防止 prepare() 复位覆盖
            if self._is_explicitly_aborted() and gate is not None:
                gate.cancel_all()

            thread = threading.Thread(
                target=worker_factory(turn_id),
                name=f"{thread_name_prefix}-{turn_id}",
                daemon=False,
            )
            with self._lock:
                self._thread = thread
            thread.start()
        except Exception:
            with self._lock:
                self._thread = None
                self._clear_active_refs_locked()
            raise
        finally:
            with self._lock:
                self._starting = False
                self._start_done.set()

        return turn_id

    def _is_explicitly_aborted(self) -> bool:
        """检查当前任务是否已收到显式中止请求。"""
        with self._lock:
            return self._explicit_abort

    def _clear_active_refs_locked(self) -> None:
        """在持有 `_lock` 时清空活动会话、任务类型与交互闸门引用。"""
        self._active_agent = None
        self._active_gate = None
        self._active_kind = None

    def _clear_active_refs(self) -> None:
        """任务收尾时清除活动会话、任务类型与交互闸门引用。"""
        with self._lock:
            self._clear_active_refs_locked()

    def _run_chat_worker(  # noqa: C901
        self,
        *,
        turn_id: int,
        agent: TaskAgent,
        prompt: str,
        tracer: TuiTurnTracer,
        attachments: list[Attachment] | None,
    ) -> None:
        """在后台线程中消费 `agent.stream()`、按帧合并文本并在轮末自动生成默认会话标题。"""
        failed: bool = False
        generated_title: str = ""

        # 流式思考/正文合帧缓冲（避免逐 token 刷爆 UI 事件队列）
        pending_kind: Literal["thinking", "content"] | None = None
        pending_parts: list[str] = []
        last_flush: float = time.monotonic()

        def _flush_text() -> None:
            nonlocal last_flush
            if pending_kind is not None and pending_parts:
                self._post_event(
                    StreamTextChunk(
                        turn_id=turn_id,
                        kind=pending_kind,
                        text="".join(pending_parts),
                    )
                )
                pending_parts.clear()
                last_flush = time.monotonic()

        def _queue_text(kind: Literal["thinking", "content"], chunk: str) -> None:
            nonlocal pending_kind
            if pending_kind is not None and pending_kind != kind:
                _flush_text()
            pending_kind = kind
            pending_parts.append(chunk)
            if time.monotonic() - last_flush >= _STREAM_COALESCE_INTERVAL_SECONDS:
                _flush_text()

        try:
            if not self._is_explicitly_aborted():
                for delta in agent.stream(prompt, attachments=attachments):
                    if delta.thinking:
                        _queue_text("thinking", delta.thinking)
                    if delta.content:
                        _queue_text("content", delta.content)

                    if delta.usage is not None:
                        self._post_event(TurnUsageDelta(turn_id=turn_id, usage=delta.usage))

                    if delta.event is not None:
                        # 先交付已合并的正文或思考，避免后来的工具事件越过它们。
                        _flush_text()
                        if delta.event == DeltaEvent.WARNING:
                            warn_code: str = str(delta.payload.get("code", ""))
                            if warn_code in FATAL_WARNING_CODES:
                                failed = True
                            self._post_event(
                                TurnNotice(
                                    turn_id=turn_id,
                                    level="warning",
                                    code=warn_code,
                                    message=sanitize_diagnostic(str(delta.payload.get("message", ""))),
                                )
                            )
                        elif delta.event == DeltaEvent.STEER:
                            self._post_event(
                                SteerInjected(
                                    turn_id=turn_id,
                                    content=str(delta.payload.get("content") or ""),
                                    attachment_count=int(delta.payload.get("attachment_count") or 0),
                                    remaining=int(delta.payload.get("remaining") or 0),
                                )
                            )
                        elif delta.event == DeltaEvent.ERROR:
                            failed = True
                            self._post_event(
                                TurnNotice(
                                    turn_id=turn_id,
                                    level="error",
                                    message=sanitize_diagnostic(
                                        str(delta.payload.get("message") or "流式响应发生错误")
                                    ),
                                )
                            )
                    elif delta.finish_reason == FinishReason.ERROR:
                        failed = True
        except Exception as exc:
            failed = True
            _flush_text()
            notes: tuple[str, ...] = tuple(getattr(exc, "__notes__", ()))
            detail: str = f"{type(exc).__name__}: {exc}"
            if notes:
                detail = f"{detail}（{'；'.join(notes)}）"
            self._post_event(
                TurnNotice(
                    turn_id=turn_id,
                    level="error",
                    message=sanitize_diagnostic(detail),
                )
            )
        finally:
            # 1. 刷出剩余流式分片并补齐在途工具卡片终态
            _flush_text()
            was_aborted: bool = self._is_explicitly_aborted()
            tracer.close_unfinished_cards(reason="已中止" if was_aborted else "已结束")

            # 2. 正常结束后，若会话仍为默认名称则尝试自动生成简短标题
            if (
                not failed
                and not was_aborted
                and not agent.aborted
                and agent.name == "默认会话"
                and len(agent.messages) >= _AUTO_TITLE_MIN_MESSAGES
            ):
                with suppress(Exception):
                    title: str = agent.generate_title(max_length=_AUTO_TITLE_MAX_CHARS)
                    was_aborted = self._is_explicitly_aborted()
                    if title and not was_aborted and not agent.aborted:
                        agent.rename(title)
                        generated_title = title

            # 3. 清理活动引用并投递轮次收尾事件
            with self._lock:
                was_aborted = self._explicit_abort
                self._clear_active_refs_locked()

            self._post_event(
                TurnFinished(
                    turn_id=turn_id,
                    aborted=was_aborted,
                    failed=failed,
                    title=generated_title,
                )
            )


# --- 脱敏、截断、Diff 构造与路径显示内部辅助 ---


def _build_raw_tool_diff(tool_call: ToolCall, *, cwd: Path) -> str | None:
    """为 `edit` 与 `apply_patch` 构造未截断的原始 Diff 文本，其他工具返回 None。"""
    args: dict[str, Any] = tool_call.arguments

    if tool_call.name == "edit":
        old_str: Any = args.get("old_string")
        new_str: Any = args.get("new_string")
        if isinstance(old_str, str) and isinstance(new_str, str):
            target: str = _display_path(args.get("path", "file"), cwd) or "file"
            diff_lines: list[str] = list(
                difflib.unified_diff(
                    old_str.splitlines(),
                    new_str.splitlines(),
                    fromfile=f"a/{target}",
                    tofile=f"b/{target}",
                    lineterm="",
                )
            )
            if diff_lines:
                if args.get("replace_all"):
                    diff_lines.insert(0, "# 替换模式: 全部替换 (replace_all=True)")
                return "\n".join(diff_lines)
        return None

    if tool_call.name == "apply_patch":
        patch_text: Any = args.get("patch")
        if isinstance(patch_text, str) and patch_text.strip():
            return patch_text

    return None


def _preview_one_line(value: Any, *, max_len: int = _MAX_SUMMARY_CHARS) -> str:
    """将任意值折叠为脱敏的单行摘要。"""
    text: str = " ".join(str(value or "").split())
    redacted: str = redact_diagnostic_text(text)
    if len(redacted) <= max_len:
        return redacted
    return redacted[: max_len - 1] + "…"


def _truncate_block(text: str, *, max_chars: int) -> str:
    """对多行预览做脱敏与长度截断。"""
    redacted: str = redact_diagnostic_text(text)
    if len(redacted) <= max_chars:
        return redacted
    omitted: int = len(redacted) - max_chars
    return f"{redacted[:max_chars]}\n... (已截断 {omitted} 字符)"


def _sanitize_value(value: Any) -> Any:
    """递归对嵌套字典、列表与字符串值执行敏感键与令牌脱敏。"""
    if isinstance(value, Mapping):
        return sanitize_tool_arguments(value)
    if isinstance(value, list | tuple):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, str):
        return _truncate_block(value, max_chars=_MAX_ARG_VALUE_CHARS)
    return value


def _display_path(raw: Any, cwd: Path) -> str:
    """尽量将路径格式化为相对 cwd 的简洁路径。"""
    text: str = str(raw or "").strip()
    if not text:
        return ""

    with suppress(OSError, ValueError):
        candidate: Path = Path(text)
        if candidate.is_absolute():
            relative_path: Path = candidate.resolve().relative_to(cwd.resolve())
            return str(relative_path)

    return text
