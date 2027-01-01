"""
ACP `session/update` 投影、工具元数据构造、Trace 钩子与零模型恢复摘要。

初读建议先看 `AcpTurnTracer`（单轮工具生命周期与用量投影）与 `RecoverySummary`（会话恢复速览）。
"""


from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from itertools import islice
from pathlib import Path
import re
import threading
from typing import Any, Final

from ..agent import TaskAgent
from ..constant import ECMASCRIPT_WHITESPACE, Role
from ..gateway import redact_diagnostic_text, sanitize_diagnostic
from ..host.preview import (
    SHELL_TOOL_NAMES,
    SUBAGENT_PROGRESS_LABELS,
    TERMINAL_TAIL_PREVIEW_CHARS,
    format_preview_value,
    patch_paths,
    sanitize_tool_mapping,
    shell_status,
    tool_failed,
)
from ..object import Delta, Message, Request, SubagentProgress, ToolCall, ToolResult, Usage
from ..subagent import get_active_subagent_context
from ..tracer import LogTracer
from ..window import WindowEngine
from .protocol import INTERNAL_ERROR, AcpRpcError
from .transport import StdioJsonRpcTransport

type _ToolCallKey = tuple[str, str]  # (模型侧 call_id, tool_name)

_USER_REQUEST_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"<user_request>\s*(.*?)\s*</user_request>",
    re.DOTALL,
)
_HOST_INSTRUCTIONS_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*<t3_code_instructions>.*?</t3_code_instructions>\s*",
    re.DOTALL,
)

_TOOL_KINDS: Final[dict[str, str]] = {
    "read": "read",
    "read_image": "read",
    "list_models": "read",
    "get_skill": "read",
    "glob": "search",
    "grep": "search",
    "write": "edit",
    "edit": "edit",
    "apply_patch": "edit",
    "run_shell": "execute",
    "bash": "execute",
    "pwsh": "execute",
    "job_list": "read",
    "job_output": "read",
    "job_kill": "execute",
    "web_search": "fetch",
    "web_fetch": "fetch",
    "write_todos": "think",
    "delegate": "think",
}

_JOB_TITLES: Final[dict[str, str]] = {
    "job_list": "列出后台作业",
    "job_output": "读取后台作业 {job_id} 输出",
    "job_kill": "停止后台作业 {job_id}",
}

_MAX_TOOL_OUTPUT_CHARS: Final[int] = 16_000  # 单条 tool_call_update 回传文本上限
_MAX_INPUT_STR_CHARS: Final[int] = 4_000  # rawInput 中单个字段字符串展示上限
_MAX_TITLE_PREVIEW_CHARS: Final[int] = 120  # 工具卡片标题中的单行预览上限


def classify_tool_kind(call: ToolCall) -> str:
    """按实际工具或历史委派参数选择 ACP 类型，固定角色可能有写权限。"""
    if call.name == "delegate" and "agent" in call.arguments:
        return "other"
    return _TOOL_KINDS.get(call.name, "other")


def extract_tool_locations(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    cwd: Path,
) -> list[dict[str, Any]]:
    """从工具参数中提取受影响的文件路径列表（覆盖 `apply_patch` 多文件头）。"""
    if tool_name == "apply_patch":
        patch_text = arguments.get("input", arguments.get("patch"))
        if not isinstance(patch_text, str):
            return []
        paths = dict.fromkeys(
            resolved for path in patch_paths(patch_text)
            if (resolved := _resolve_display_path(path, cwd))
        )
        return [{"path": path} for path in paths]

    if tool_name in SHELL_TOOL_NAMES:
        legacy = tool_name == "run_shell"
        target_cwd = arguments.get("cwd" if legacy else "workdir") or "."
        resolved = _resolve_display_path(target_cwd, cwd, expand_home=legacy)
        return [{"path": resolved}] if resolved else []

    for key in ("file_path", "path"):
        if resolved := _resolve_display_path(arguments.get(key), cwd):
            return [{"path": resolved}]
    return []


def describe_tool_call(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    cwd: Path,
) -> str:
    """构造人类可读的工具标题，明确呈现操作目标、作用范围与预期副作用。"""
    if title := _JOB_TITLES.get(tool_name):
        return title.format(job_id=_preview_text(arguments.get("job_id", "")))

    match tool_name:
        case "bash" | "pwsh" | "run_shell":
            return _describe_shell_call(tool_name, arguments, cwd)
        case "write":
            target: str = _preview_text(arguments.get("file_path", arguments.get("path", "")))
            content: Any = arguments.get("content")
            size_hint: str = f" ({len(content)} 字符)" if isinstance(content, str) else ""
            return f"写入文件: {target}{size_hint} [副作用: 创建或覆盖工作区文件]"
        case "edit":
            target = _preview_text(arguments.get("file_path", arguments.get("path", "")))
            return f"编辑文件: {target} [副作用: 局部修改工作区文件]"
        case "apply_patch":
            locations: list[dict[str, Any]] = extract_tool_locations(tool_name, arguments, cwd=cwd)
            names: list[str] = [Path(loc["path"]).name for loc in locations[:4]]
            suffix: str = f" 等共 {len(locations)} 个文件" if len(locations) > 4 else ""
            file_desc: str = ", ".join(names) + suffix if names else "补丁内容"
            return f"应用补丁: {file_desc} [副作用: 增删改工作区文件]"
        case "read" | "read_image":
            return f"读取文件: {_preview_text(arguments.get('file_path', arguments.get('path', '')))}"
        case "glob":
            return f"查找文件: {_preview_text(arguments.get('pattern', ''))}"
        case "grep":
            return f"搜索内容: {_preview_text(arguments.get('pattern', ''))}"
        case "web_search":
            return f"联网搜索: {_preview_text(arguments.get('query', ''))} [副作用: 外部只读请求]"
        case "web_fetch":
            return f"抓取网页: {_preview_text(arguments.get('url', ''))} [副作用: 外部只读请求]"
        case "delegate":
            label = f"委派给 {_preview_text(arguments['agent'])}" if "agent" in arguments else "只读咨询"
            return f"{label}: {_preview_text(arguments.get('task', ''))}"
        case "list_models":
            target = _preview_text(arguments.get("gateway") or "已注册网关")
            return f"查询模型目录: {target}"
        case "write_todos":
            return "更新任务待办清单"
        case _:
            return f"调用工具 {tool_name} [副作用: 外部或扩展工具操作]"


def sanitize_tool_input(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """返回适合放入 ACP `rawInput` 的脱敏限长参数字典。"""
    return sanitize_tool_mapping(arguments, format_string=_truncate_input_text)


def extract_default_title(prompt_text: str) -> str:
    """从首轮输入提取会话标题，去除宿主前置指令。"""
    match = _USER_REQUEST_PATTERN.search(prompt_text)
    cleaned = match.group(1) if match else _HOST_INSTRUCTIONS_PATTERN.sub("", prompt_text)
    return " ".join(cleaned.split())[:48]


def build_usage_payload(total_usage: Usage) -> dict[str, int] | None:
    """将总用量转换为 ACP PromptResponse 的 usage 字段。"""
    total_tokens = total_usage.total_input_tokens + total_usage.output_tokens
    if total_tokens <= 0:
        return None

    return {
        "inputTokens": total_usage.input_tokens,
        "outputTokens": total_usage.output_tokens,
        "cachedReadTokens": total_usage.cache_read_tokens,
        "cachedWriteTokens": total_usage.cache_write_tokens,
        "totalTokens": total_tokens,
    }


def format_tool_output_text(content: str, *, tool_name: str = "") -> str:
    """脱敏并限制结果长度，为终端和作业结果保留状态尾部。"""
    cleaned: str = redact_diagnostic_text(content)
    if len(cleaned) <= _MAX_TOOL_OUTPUT_CHARS:
        return cleaned

    notice = f"\n...[输出已截断，总长 {len(cleaned)} 字符]"
    if tool_name in SHELL_TOOL_NAMES or tool_name == "job_output":
        head_limit = _MAX_TOOL_OUTPUT_CHARS - len(notice) - TERMINAL_TAIL_PREVIEW_CHARS - 1
        return cleaned[:head_limit] + notice + "\n" + cleaned[-TERMINAL_TAIL_PREVIEW_CHARS:]

    head: str = cleaned[: _MAX_TOOL_OUTPUT_CHARS - 80]
    return head + notice


def extract_plan_entries(arguments: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """从 `write_todos` 参数提取标准 ACP `plan` 条目列表。"""
    raw_todos: Any = arguments.get("todos")
    if not isinstance(raw_todos, list):
        return None

    entries: list[dict[str, str]] = []
    for item in raw_todos:
        if not isinstance(item, dict):
            continue

        content: Any = item.get("content")
        status: Any = item.get("status", "pending")
        if not isinstance(content, str) or not (text := content.strip(ECMASCRIPT_WHITESPACE)):
            continue

        valid_status: str = status if status in ("pending", "in_progress", "completed") else "pending"
        entries.append({
            "content": text,
            "priority": "medium",
            "status": valid_status,
        })

    return entries


def pop_matching_tool_call[T](
    pending: list[tuple[T, ToolCall]],
    result: ToolResult,
) -> tuple[T, ToolCall] | None:
    """按相邻轮次顺序为 `ToolResult` 配对并弹出对应的 `ToolCall`（兼容空 ID 与重名并发调用）。"""
    if result.id:
        for index, (_, call) in enumerate(pending):
            if call.id == result.id and call.name == result.name:
                return pending.pop(index)
        for index, (_, call) in enumerate(pending):
            if call.id == result.id:
                return pending.pop(index)

    for index, (_, call) in enumerate(pending):
        if call.name == result.name:
            return pending.pop(index)

    return None


def extract_latest_plan(messages: Sequence[Message]) -> list[dict[str, str]] | None:
    """按相邻消息配对扫描历史，返回最近一次成功执行的 `write_todos` 待办列表。"""
    pending: list[tuple[None, ToolCall]] = []
    latest_call: ToolCall | None = None

    for message in messages:
        if message.role == Role.ASSISTANT:
            pending = [(None, call) for call in message.tool_calls]
        elif message.role == Role.USER and message.tool_results:
            for result in message.tool_results:
                matched = pop_matching_tool_call(pending, result)
                if matched is not None and result.name == "write_todos" and not result.is_error:
                    latest_call = matched[1]
            pending = []

    if latest_call is None:
        return None

    return extract_plan_entries(latest_call.arguments)


def iter_replay_messages(agent: TaskAgent, transport: StdioJsonRpcTransport) -> Iterator[Message]:
    """跳过系统消息。窗口会话从已提交的同一版本逐页读取原文。"""
    engine, revision = agent.engine, agent.storage_revision
    if isinstance(engine, WindowEngine) and revision is not None:
        messages = engine.iter_history(agent.id, revision=revision)
    else:
        messages = iter(agent.messages)

    for message in islice(messages, 1, None):
        if transport.write_closed:
            raise AcpRpcError(INTERNAL_ERROR, "历史回放中断，ACP 写入通道已关闭")
        yield message


class RecoverySummary:
    """随历史回放提取事实，保留文件名、最近执行结果及待办。"""

    def __init__(self, cwd: Path) -> None:
        """记录回放工作目录并初始化工具配对状态。"""
        self._cwd = cwd
        self._pending: list[tuple[None, ToolCall]] = []
        self._files: dict[str, None] = {}
        self._checks: deque[str] = deque(maxlen=4)
        self._errors: deque[str] = deque(maxlen=3)
        self._plan: list[dict[str, str]] | None = None

    def add(self, message: Message) -> None:
        """按历史顺序消费消息，在调用和结果配对后更新恢复信息。"""
        if message.role == Role.ASSISTANT:
            self._pending = [(None, call) for call in message.tool_calls]
            return
        if message.role != Role.USER or not message.tool_results:
            return

        for result in message.tool_results:
            matched = pop_matching_tool_call(self._pending, result)
            if tool_failed(result):
                self._errors.append(f"{result.name}: {_preview_text(result.content, max_len=100)}")
            elif matched is not None:
                self._record_success(matched[1], result)

        self._pending.clear()

    def render(self, summary: str) -> str:
        """将已有摘要和回放事实拼成 ACP 的恢复速览。"""
        lines: list[str] = []
        if summary.strip():
            lines.append("[会话恢复摘要]\n" + summary.strip())

        facts: list[str] = []
        if self._files:
            shown_files = ", ".join(reversed(list(islice(reversed(self._files), 8))))
            facts.append(f"- 已修改文件 ({len(self._files)}): {shown_files}")
        if self._checks:
            facts.append(f"- 最近命令验证: {'; '.join(self._checks)}")
        if self._errors:
            facts.append(f"- 近期未决错误/阻塞: {'; '.join(self._errors)}")
        if self._plan:
            done = sum(item["status"] == "completed" for item in self._plan)
            facts.append(f"- 待办进度: {done}/{len(self._plan)} 已完成")

        if facts:
            lines.append("[当前状态速览]\n" + "\n".join(facts))

        return "\n\n".join(lines)

    def _record_success(self, call: ToolCall, result: ToolResult) -> None:
        """提取已配对的成功结果中的文件、验证命令或待办信息。"""
        if result.name in ("write", "edit", "apply_patch"):
            for location in extract_tool_locations(result.name, call.arguments, cwd=self._cwd):
                self._files[location["path"]] = None
        elif result.name in SHELL_TOOL_NAMES:
            command = _preview_text(call.arguments.get("command", ""), max_len=60)
            status = shell_status(result.content, legacy=result.name == "run_shell") or "done"
            self._checks.append(f"`{command}` ({status})")
        elif result.name == "write_todos":
            self._plan = extract_plan_entries(call.arguments)


class AcpTurnTracer(LogTracer):
    """
    面向 ACP 单轮执行的轻量 Trace 拦截器。

    延迟创建文件日志句柄（避免探测或无发言会话污染 `log/`），为每次工具调用分配
    会话内唯一非空 ACP `toolCallId`（规避 Gemini 等网关空 ID），并保证工具生命周期
    `pending -> in_progress -> completed|failed` 严格成对闭合、不发孤儿终态事件。
    """

    def __init__(
        self,
        *,
        session_id: str,
        profile_name: str,
        cwd: Path,
        log_dir: Path | None,
        emit_update: Callable[[dict[str, Any]], None],
        context_window_getter: Callable[[], int],
        on_transport_error: Callable[[], None],
    ) -> None:
        """初始化延迟日志拦截器与当前轮次工具调用追踪状态。"""
        # 会话标识与外层事件回调
        self.session_id: str = session_id
        self.profile_name: str = profile_name
        self._cwd: Path = cwd
        self._log_dir: Path | None = log_dir
        self._emit_update: Callable[[dict[str, Any]], None] = emit_update
        self._context_window_getter: Callable[[], int] = context_window_getter
        self._on_transport_error: Callable[[], None] = on_transport_error

        # 延迟底层文件日志与单调序号（仅在真实推理轮次中创建磁盘日志）
        self._file_tracer: LogTracer | None = None
        self._lock: threading.Lock = threading.Lock()
        self._turn_seq: int = 0
        self._step_seq: int = 0
        self._call_seq: int = 0
        self._sub_seq: int = 0  # 子代理嵌套工具审批专用序号

        # 当前步中 (call_id, tool_name) 队列 -> 稳定 ACP toolCallId，支持同名/空 ID 并发调用
        self._active_ids: dict[_ToolCallKey, list[str]] = {}
        self._started_calls: dict[str, ToolCall] = {}  # 已发 tool_call 的在途卡片，确保成对闭合

    def begin_turn(self) -> None:
        """开始新的一轮 prompt，递增轮次序号并清理上一轮工具映射。"""
        with self._lock:
            self._turn_seq += 1
            self._step_seq = 0
            self._call_seq = 0
            self._sub_seq = 0
            self._active_ids.clear()
            self._started_calls.clear()

    def current_tool_call_id(self, tool_call: ToolCall) -> str:
        """返回对应工具的稳定 ACP `toolCallId`；子代理内部工具审批始终分配独立隔离 ID。"""
        sub_ctx = get_active_subagent_context()
        in_subagent: bool = sub_ctx is not None and sub_ctx.depth > 0
        key: _ToolCallKey = (tool_call.id, tool_call.name)

        with self._lock:
            if not in_subagent:
                queue: list[str] | None = self._active_ids.get(key)
                if queue:
                    return queue[-1]

            self._sub_seq += 1
            return f"t{self._turn_seq}-s{self._step_seq}-sub{self._sub_seq}"

    def mark_in_progress(self, acp_call_id: str) -> None:
        """在审批放行后将对应已启动的工具卡片从 `pending` 推进为 `in_progress`。"""
        with self._lock:
            is_active: bool = acp_call_id in self._started_calls

        if is_active:
            self._safe_emit({
                "sessionUpdate": "tool_call_update",
                "toolCallId": acp_call_id,
                "status": "in_progress",
            })

    def on_llm_start(self, request: Request) -> None:
        """记录单步模型请求开始并递增步号。"""
        with self._lock:
            self._step_seq += 1
            self._call_seq = 0

        if tracer := self._ensure_file_tracer():
            tracer.on_llm_start(request)

    def on_llm_delta(self, delta: Delta) -> None:
        """转发底层日志（流式文本与思考由外层消费生成器推送，不在此重复发送）。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_llm_delta(delta)

    def on_llm_end(self, message: Message) -> None:
        """模型单步结束时按当前窗口占用推送 `usage_update`（窗口未知时省略）。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_llm_end(message)

        window: int = self._context_window_getter()
        used: int = message.usage.total_input_tokens
        if window > 0 and used > 0:
            self._safe_emit({
                "sessionUpdate": "usage_update",
                "used": used,
                "size": window,
            })

    def on_tool_start(self, tool_call: ToolCall) -> None:
        """工具开始前分配唯一 ACP ID 并推送 `tool_call(status='pending')`。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_tool_start(tool_call)

        key: _ToolCallKey = (tool_call.id, tool_call.name)
        with self._lock:
            self._call_seq += 1
            acp_id: str = f"t{self._turn_seq}-s{self._step_seq}-c{self._call_seq}"
            self._active_ids.setdefault(key, []).append(acp_id)
            self._started_calls[acp_id] = tool_call

        update: dict[str, Any] = {
            "sessionUpdate": "tool_call",
            "toolCallId": acp_id,
            "title": describe_tool_call(tool_call.name, tool_call.arguments, cwd=self._cwd),
            "kind": classify_tool_kind(tool_call),
            "status": "pending",
            "rawInput": sanitize_tool_input(tool_call.arguments),
        }
        locations: list[dict[str, Any]] = extract_tool_locations(
            tool_call.name, tool_call.arguments, cwd=self._cwd
        )
        if locations:
            update["locations"] = locations

        self._safe_emit(update)

    def on_subagent_progress(self, progress: SubagentProgress) -> None:
        """更新当前工具卡片的子任务标题，收到工具结果后才闭合卡片。"""
        with self._lock:
            acp_id = f"t{self._turn_seq}-s{self._step_seq}-c{progress.call_index + 1}"
            call = self._started_calls.get(acp_id)
            if (
                progress.session_id != self.session_id
                or call is None
                or (call.id, call.name) != (progress.call_id, progress.name)
            ):
                return

        label = SUBAGENT_PROGRESS_LABELS[progress.status]
        route = _preview_text(f"{progress.gateway}/{progress.model}", max_len=48)
        title = f"{_preview_text(progress.name, max_len=32)} · {route} · {label}"
        if progress.elapsed_ms > 0:
            title += f" · {progress.elapsed_ms / 1000:.1f}s"
        self._safe_emit({
            "sessionUpdate": "tool_call_update",
            "toolCallId": acp_id,
            "status": "in_progress",
            "title": title,
        })

    def on_tool_end(self, result: ToolResult) -> None:
        """工具结算后发送成对闭合的 `tool_call_update`（忽略中止时未曾 start 的孤儿调用）。"""
        if tracer := self._ensure_file_tracer():
            tracer.on_tool_end(result)

        key: _ToolCallKey = (result.id, result.name)
        with self._lock:
            queue: list[str] | None = self._active_ids.get(key)
            if not queue:
                return

            acp_id: str = queue.pop(0)
            if not queue:
                self._active_ids.pop(key, None)

            origin_call: ToolCall | None = self._started_calls.pop(acp_id, None)
            if origin_call is None:
                return

        output_text: str = format_tool_output_text(result.content, tool_name=result.name)
        self._safe_emit({
            "sessionUpdate": "tool_call_update",
            "toolCallId": acp_id,
            "status": "failed" if tool_failed(result) else "completed",
            "content": [{"type": "content", "content": {"type": "text", "text": output_text}}],
        })

        # `write_todos` 成功执行时同步发送 ACP `plan` 更新
        if not result.is_error and result.name == "write_todos":
            entries: list[dict[str, str]] | None = extract_plan_entries(origin_call.arguments)
            if entries is not None:
                self._safe_emit({"sessionUpdate": "plan", "entries": entries})

    def flush_unclosed_as_cancelled(self) -> None:
        """兜底闭合本轮任何因异常尚未收到 `on_tool_end` 的已启动工具调用。"""
        with self._lock:
            remaining_ids: list[str] = list(self._started_calls)
            self._started_calls.clear()
            self._active_ids.clear()

        for acp_id in remaining_ids:
            self._safe_emit({
                "sessionUpdate": "tool_call_update",
                "toolCallId": acp_id,
                "status": "failed",
                "content": [
                    {
                        "type": "content",
                        "content": {"type": "text", "text": sanitize_diagnostic("工具执行已中止")},
                    }
                ],
            })

    def _ensure_file_tracer(self) -> LogTracer | None:
        """仅在真实推理轮次中按需创建底层文件日志追踪器。"""
        if self._file_tracer is None:
            with suppress(Exception):
                self._file_tracer = LogTracer(
                    session_id=self.session_id,
                    profile_name=self.profile_name,
                    log_dir=self._log_dir,
                    include_content=False,
                )
        return self._file_tracer

    def _safe_emit(self, update: dict[str, Any]) -> None:
        """发出 ACP `session/update`；传输写异常时吞掉并触发中止，避免打断落盘。"""
        try:
            self._emit_update(update)
        except Exception:
            self._on_transport_error()


# --- 私有格式化与脱敏辅助 ---


def _describe_shell_call(tool_name: str, arguments: Mapping[str, Any], cwd: Path) -> str:
    """审批标题同时显示实际命令和用于说明用途的描述。"""
    command = _preview_text(arguments.get("command", ""))
    directory_key = "cwd" if tool_name == "run_shell" else "workdir"
    scope = _preview_text(arguments.get(directory_key) or cwd.name or ".")
    title = f"执行命令 ({directory_key}={scope}): {command} [副作用: 进程执行/工作区变更]"
    if tool_name != "run_shell" and (description := _preview_text(arguments.get("description", ""))):
        return f"{title} · {description}"
    return title


def _resolve_display_path(raw: Any, cwd: Path, *, expand_home: bool = True) -> str | None:
    """将相对或绝对路径规范化为用于 ACP `locations` 的绝对路径字符串。"""
    if not isinstance(raw, str) or not raw.strip():
        return None

    candidate = Path(raw)
    with suppress(OSError, RuntimeError, ValueError):
        if expand_home and candidate.parts and candidate.parts[0] == "~":
            candidate = candidate.expanduser()
        return str((cwd / candidate).resolve(strict=False))
    return None


def _preview_text(value: Any, *, max_len: int = _MAX_TITLE_PREVIEW_CHARS) -> str:
    """将单行预览文本脱敏并压缩空白后截断到指定长度，嵌套容器先做敏感键脱敏。"""
    text: str = " ".join(format_preview_value(value).split())
    if len(text) <= max_len:
        return text

    return text[: max_len - 3] + "..."


def _truncate_input_text(value: str) -> str:
    """对 ACP `rawInput` 中的单个字符串字段执行凭据脱敏与限长。"""
    cleaned: str = redact_diagnostic_text(value)
    if len(cleaned) <= _MAX_INPUT_STR_CHARS:
        return cleaned
    return cleaned[: _MAX_INPUT_STR_CHARS - 3] + "..."
