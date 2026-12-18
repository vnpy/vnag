"""Append-Only JSONL 会话日志与分支（Fork）持久化层。"""

import json
import os
import sys
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from .constant import ErrorCode, Role, StopReason
from .object import ContentBlock, Message, TextBlock, ToolResultBlock
from .utility import validate_safe_name

EVENTS_FILENAME: Final[str] = "events.jsonl"
LOCK_FILENAME: Final[str] = "session.lock"
SPILL_DIRNAME: Final[str] = "spill"


class SessionError(RuntimeError):
    """会话持久层基础异常。"""


class SessionLockError(SessionError):
    """获取单会话写锁失败（已有活跃写者持有该会话）。"""


class SessionCorruptedError(SessionError):
    """会话日志结构损坏（头缺失、中间行损坏、Schema 校验失败或序号不连续）。"""


class InvalidForkBoundaryError(SessionError):
    """指定的 Fork 边界越界、未闭合或工具调用/结果配对不平衡。"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def validate_session_id(session_id: str) -> str:
    """校验会话标识为跨平台安全的单个路径组件。"""
    return validate_safe_name(session_id, label="session_id")


class SessionHeader(BaseModel):
    """JSONL v1 首行会话头（seq=0），记录会话元信息、谱系与缓存域键。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["session_header"] = "session_header"
    schema_version: Literal[1] = 1
    seq: Literal[0] = 0
    session_id: str = Field(min_length=1)
    profile: str = ""
    name: str = ""
    created_at: str
    cache_key: str = Field(min_length=1)
    parent_session_id: str | None = None
    seed_length: int = Field(default=0, ge=0)
    fork_from_seq: int | None = None
    cwd: str = ""


class BaseRecord(BaseModel):
    """不可变递增事件基类（落盘时由 Session.append 自动盖章 seq >= 1 与 UTC ts）。"""

    model_config = ConfigDict(frozen=True)

    seq: int = Field(default=0, ge=0)
    ts: str = ""


class SystemHeadRecord(BaseRecord):
    """冻结静态系统提示词事件（每会话至多存在一条）。"""

    type: Literal["system_head"] = "system_head"
    content: str


class RuntimeContextRecord(BaseRecord):
    """独立 user-role <runtime-context> 动态快照事件。"""

    type: Literal["runtime_context"] = "runtime_context"
    content: str
    digest: str


class ModelSelectedRecord(BaseRecord):
    """会话级模型路由与思考强度切换事件。"""

    type: Literal["model_selected"] = "model_selected"
    gateway: str
    model: str
    reasoning_effort: str | None = None


class RenameRecord(BaseRecord):
    """会话重命名事件（取最新一条覆盖初始标题）。"""

    type: Literal["session_renamed"] = "session_renamed"
    name: str = Field(min_length=1)


class TurnStartRecord(BaseRecord):
    """单轮对话开始标记事件。"""

    type: Literal["turn_start"] = "turn_start"
    turn_id: str = Field(min_length=1)


class TurnEndRecord(BaseRecord):
    """单轮对话结束标记事件。"""

    type: Literal["turn_end"] = "turn_end"
    turn_id: str = Field(min_length=1)
    stop_reason: StopReason
    diagnostic: str | None = None


class UserMessageRecord(BaseRecord):
    """用户消息持久事件。"""

    type: Literal["user_message"] = "user_message"
    turn_id: str = ""
    message: Message

    @field_validator("message")
    @classmethod
    def _validate_user_role(cls, value: Message) -> Message:
        if value.role != Role.USER:
            raise ValueError(f"user_message 角色必须为 USER，实际为: {value.role}")
        if value.replay is not None:
            raise ValueError("user_message 不允许携带 assistant 回放信封")
        if value.tool_calls:
            raise ValueError("user_message 不允许携带工具调用块")
        return value


class AssistantMessageRecord(BaseRecord):
    """已提交助手消息持久事件（携带完整 blocks 与无损 ReplayEnvelope）。"""

    type: Literal["assistant_message"] = "assistant_message"
    turn_id: str = ""
    attempt_id: str = ""
    message: Message

    @field_validator("message")
    @classmethod
    def _validate_assistant_message(cls, value: Message) -> Message:
        if value.role != Role.ASSISTANT:
            raise ValueError(
                f"assistant_message 角色必须为 ASSISTANT，实际为: {value.role}"
            )
        seen_ids: set[str] = set()
        for tc in value.tool_calls:
            if not tc.call_id:
                raise ValueError("assistant_message 中的工具调用缺少 call_id")
            if tc.call_id in seen_ids:
                raise ValueError(f"assistant_message 内存在重复 call_id: {tc.call_id}")
            seen_ids.add(tc.call_id)
        return value


class AssistantAttemptRecord(BaseRecord):
    """仅日志事件：流式中断或失败的半成品尝试，不投影进模型历史。"""

    type: Literal["assistant_attempt"] = "assistant_attempt"
    turn_id: str = ""
    attempt_id: str
    blocks: list[ContentBlock] = Field(default_factory=list)
    reason: str = ""


class ToolDispatchedRecord(BaseRecord):
    """工具已派发执行写前标记（区分派发前中止与派发后未知副作用）。"""

    type: Literal["tool_dispatched"] = "tool_dispatched"
    turn_id: str = ""
    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class ToolResultRecord(BaseRecord):
    """工具执行结果持久事件。"""

    type: Literal["tool_result"] = "tool_result"
    turn_id: str = ""
    result: ToolResultBlock


class ToolResultPrunedRecord(BaseRecord):
    """无破坏剪枝投影事件：读取历史时覆写指定 tool_result 文本，不改旧行。"""

    type: Literal["tool_result_pruned"] = "tool_result_pruned"
    target_seq: int = Field(ge=1)
    call_id: str = Field(min_length=1)
    pruned_content: str
    original_chars: int = Field(ge=0)


class CompactionCheckpointRecord(BaseRecord):
    """无破坏压缩检查点：将 covers_up_to_seq 之前历史投影为摘要文本，旧行完整留存。"""

    type: Literal["compaction_checkpoint"] = "compaction_checkpoint"
    covers_up_to_seq: int = Field(ge=1)
    summary: str
    replaced_events: int = Field(default=0, ge=0)


class TodoUpdatedRecord(BaseRecord):
    """持久化任务清单更新事件（不进入模型消息历史）。"""

    type: Literal["todo_updated"] = "todo_updated"
    entries: list[dict[str, str]] = Field(default_factory=list)


class LogRepairedRecord(BaseRecord):
    """崩溃恢复截断尾部半截 JSON 行的审计记录。"""

    type: Literal["log_repaired"] = "log_repaired"
    truncated_bytes: int = Field(ge=0)
    reason: str = "corrupt_tail"


SessionRecord = Annotated[
    SystemHeadRecord
    | RuntimeContextRecord
    | ModelSelectedRecord
    | RenameRecord
    | TurnStartRecord
    | TurnEndRecord
    | UserMessageRecord
    | AssistantMessageRecord
    | AssistantAttemptRecord
    | ToolDispatchedRecord
    | ToolResultRecord
    | ToolResultPrunedRecord
    | CompactionCheckpointRecord
    | TodoUpdatedRecord
    | LogRepairedRecord,
    Field(discriminator="type"),
]

_RECORD_ADAPTER: TypeAdapter[SessionRecord] = TypeAdapter(SessionRecord)
_TRANSIENT_FORK_TAIL_TYPES: tuple[type[BaseRecord], ...] = (
    TurnStartRecord,
    AssistantAttemptRecord,
    ToolDispatchedRecord,
)


@dataclass
class _PendingTool:
    call_id: str
    name: str
    turn_id: str
    dispatched: bool = False


@dataclass
class _PrefixScanState:
    open_turn_id: str | None = None
    pending_tools: dict[str, _PendingTool] = field(default_factory=dict)


def _apply_record_to_state(
    state: _PrefixScanState,
    rec: BaseRecord,
    *,
    error_cls: type[Exception],
) -> None:
    """将单条事件应用到轮次/工具状态机，非法转换按 error_cls 立即报错。"""
    prefix: str = f"seq={rec.seq} " if rec.seq > 0 else ""

    match rec:
        case TurnStartRecord():
            if state.open_turn_id is not None:
                raise error_cls(
                    f"{prefix}轮次 [{state.open_turn_id}] 尚未闭合，禁止重复开启轮次 [{rec.turn_id}]"
                )
            state.open_turn_id = rec.turn_id

        case TurnEndRecord():
            if state.open_turn_id != rec.turn_id:
                raise error_cls(
                    f"{prefix}turn_end ({rec.turn_id}) 与当前活动轮次 ({state.open_turn_id}) 不匹配"
                )
            if state.pending_tools:
                raise error_cls(
                    f"{prefix}存在未结算工具调用，禁止闭合轮次: {list(state.pending_tools)}"
                )
            state.open_turn_id = None

        case AssistantMessageRecord():
            for tc in rec.message.tool_calls:
                if tc.call_id in state.pending_tools:
                    raise error_cls(
                        f"{prefix}重复声明尚未结算的活动 call_id: {tc.call_id}"
                    )
                state.pending_tools[tc.call_id] = _PendingTool(
                    call_id=tc.call_id,
                    name=tc.name,
                    turn_id=rec.turn_id,
                )

        case ToolDispatchedRecord():
            pending = state.pending_tools.get(rec.call_id)
            if pending is None:
                raise error_cls(
                    f"{prefix}存在未处于活动态的 tool_dispatched: {rec.call_id}"
                )
            if pending.dispatched:
                raise error_cls(f"{prefix}重复写入 tool_dispatched: {rec.call_id}")
            if pending.name != rec.name:
                raise error_cls(
                    f"{prefix}tool_dispatched 名称 ({rec.name}) 与声明 ({pending.name}) 不一致"
                )
            if pending.turn_id and rec.turn_id and pending.turn_id != rec.turn_id:
                raise error_cls(
                    f"{prefix}tool_dispatched 轮次 ({rec.turn_id}) 与声明 ({pending.turn_id}) 不一致"
                )
            pending.dispatched = True

        case ToolResultRecord():
            pending = state.pending_tools.get(rec.result.call_id)
            if pending is None:
                raise error_cls(
                    f"{prefix}存在孤立或重复的 tool_result: {rec.result.call_id}"
                )
            if pending.name != rec.result.name:
                raise error_cls(
                    f"{prefix}tool_result 名称 ({rec.result.name}) 与声明 ({pending.name}) 不一致"
                )
            if pending.turn_id and rec.turn_id and pending.turn_id != rec.turn_id:
                raise error_cls(
                    f"{prefix}tool_result 轮次 ({rec.turn_id}) 与声明 ({pending.turn_id}) 不一致"
                )
            state.pending_tools.pop(rec.result.call_id)

        case _:
            pass


def _scan_tool_and_turn_state(
    records: Sequence[SessionRecord],
    *,
    error_cls: type[SessionError],
) -> _PrefixScanState:
    """
    扫描事件前缀中的活动轮次与未闭合工具调用状态。

    工具调用以 AssistantMessageRecord 中的 ToolCallBlock 为唯一声明来源，
    结算后立即移出活动表以支持跨轮复用 call_id；非法状态统一按 error_cls 抛出。
    """
    state = _PrefixScanState()
    for rec in records:
        _apply_record_to_state(state, rec, error_cls=error_cls)
    return state


class _SessionFileLock:
    """跨平台非阻塞单会话文件锁（Windows msvcrt / POSIX fcntl），释放时不删锁文件。"""

    def __init__(self, lock_path: Path, session_id: str) -> None:
        """绑定目标锁文件路径与会话标识（构造期不创建或加锁）。"""
        self._lock_path: Path = lock_path
        self._session_id: str = session_id
        self._fd: int | None = None

    @property
    def locked(self) -> bool:
        """返回当前实例是否正持有文件锁。"""
        return self._fd is not None

    def acquire(self) -> None:
        """非阻塞获取排他文件锁；若已被占用则立即抛出 SessionLockError。"""
        if self._fd is not None:
            return

        # 打开或创建锁文件并执行跨平台非阻塞排他加锁
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd: int = os.open(str(self._lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if sys.platform == "win32":
                import msvcrt

                # Windows 字节范围锁需定位至字节 0，并在空文件时写入占位字节
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise SessionLockError(
                f"会话 [{self._session_id}] 已被其他写者锁定: {self._lock_path}"
            ) from exc

        self._fd = fd

    def release(self) -> None:
        """幂等释放已持有的排他文件锁。"""
        if self._fd is None:
            return

        fd: int = self._fd
        self._fd = None
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _parse_jsonl_file(
    events_path: Path,
    *,
    expected_session_id: str | None = None,
) -> tuple[SessionHeader, list[SessionRecord], int, bool]:
    """
    流式逐行解析 JSONL 文件并记录有效字节偏移。

    仅将尾部未完整写入的半截 JSON 语法视为可修复尾行；语法完整但 Schema 校验失败、
    版本不兼容、头标识不匹配或中间行损坏一律直接抛出 SessionCorruptedError。
    """
    if not events_path.exists():
        raise SessionCorruptedError(f"会话日志文件不存在: {events_path}")

    with events_path.open("rb") as f:
        # 1. 校验并解析首行 SessionHeader（seq=0）
        header_line: bytes = f.readline()
        if not header_line:
            raise SessionCorruptedError(f"会话日志文件为空: {events_path}")

        try:
            raw_header: Any = json.loads(header_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SessionCorruptedError(f"会话头 JSON 损坏: {events_path}") from exc

        if isinstance(raw_header, dict):
            version: Any = raw_header.get("schema_version")
            if isinstance(version, int) and version != 1:
                raise SessionCorruptedError(
                    f"不支持的会话日志版本 schema_version={version}: {events_path}"
                )

        try:
            header: SessionHeader = SessionHeader.model_validate(raw_header)
        except ValidationError as exc:
            raise SessionCorruptedError(f"会话头损坏: {events_path}") from exc

        if expected_session_id is not None and header.session_id != expected_session_id:
            raise SessionCorruptedError(
                f"会话头 session_id ({header.session_id}) 与目标目录 ({expected_session_id}) 不一致"
            )

        good_offset: int = len(header_line)
        needs_newline: bool = not header_line.endswith(b"\n")
        records: list[SessionRecord] = []
        expected_seq: int = 1
        line_no: int = 1

        # 2. 单行前瞻流式读取，准确判定当前行是否为文件末行
        current_line: bytes = f.readline()
        while current_line:
            line_no += 1
            next_line: bytes = f.readline()
            is_last: bool = not next_line

            # 3. 区分未完整尾行 JSON 语法与语法完整的 Schema 损坏
            try:
                parsed: Any = json.loads(current_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if is_last and (not current_line.endswith(b"\n") or not current_line.strip()):
                    break
                raise SessionCorruptedError(
                    f"会话日志第 {line_no} 行 JSON 损坏: {events_path}"
                ) from exc

            try:
                record: SessionRecord = _RECORD_ADAPTER.validate_python(parsed)
            except ValidationError as exc:
                raise SessionCorruptedError(
                    f"会话日志第 {line_no} 行 Schema 校验失败: {events_path}"
                ) from exc

            # 4. 强制序号严格递增连续并推进有效字节偏移
            if record.seq != expected_seq:
                raise SessionCorruptedError(
                    f"会话日志序号不连续（期望 {expected_seq}，实际 {record.seq}）: {events_path}"
                )

            records.append(record)
            good_offset += len(current_line)
            needs_newline = not current_line.endswith(b"\n")
            expected_seq += 1
            current_line = next_line

    # 5. 校验已加载记录的状态机一致性（允许存在未恢复的活动轮次与待结算工具）
    system_head_count: int = sum(1 for rec in records if isinstance(rec, SystemHeadRecord))
    if system_head_count > 1:
        raise SessionCorruptedError(f"会话日志包含多条 system_head: {events_path}")
    _scan_tool_and_turn_state(records, error_cls=SessionCorruptedError)

    return header, records, good_offset, needs_newline


def _validate_prefix_balance(
    records: Sequence[SessionRecord],
    up_to_seq: int,
    *,
    require_closed_turn: bool,
) -> tuple[list[SessionRecord], str | None]:
    """校验 `1..up_to_seq` 前缀的工具配对平衡与闭合状态，非法边界抛出 InvalidForkBoundaryError。"""
    max_seq: int = records[-1].seq if records else 0
    if up_to_seq < 0 or up_to_seq > max_seq:
        raise InvalidForkBoundaryError(
            f"up_to_seq={up_to_seq} 超出有效范围 [0, {max_seq}]"
        )
    if up_to_seq == 0:
        return [], None

    prefix: list[SessionRecord] = [rec for rec in records if rec.seq <= up_to_seq]
    if not prefix or prefix[-1].seq != up_to_seq:
        raise InvalidForkBoundaryError(f"日志中不存在 seq={up_to_seq}")
    if isinstance(prefix[-1], _TRANSIENT_FORK_TAIL_TYPES):
        raise InvalidForkBoundaryError(
            f"seq={up_to_seq} 落在未完成中间记录 ({prefix[-1].type}) 上，不允许作为边界"
        )

    scan: _PrefixScanState = _scan_tool_and_turn_state(
        prefix, error_cls=InvalidForkBoundaryError
    )
    if scan.pending_tools:
        raise InvalidForkBoundaryError(
            f"seq={up_to_seq} 存在未闭合工具调用，工具配对不平衡: {list(scan.pending_tools)}"
        )
    if require_closed_turn and scan.open_turn_id is not None:
        raise InvalidForkBoundaryError(
            f"轮次 [{scan.open_turn_id}] 在 seq={up_to_seq} 处尚未闭合"
        )

    return prefix, scan.open_turn_id


class Session:
    """Append-Only 会话日志句柄，负责串行事件落盘与无损消息历史重建。"""

    def __init__(
        self,
        session_dir: Path,
        header: SessionHeader,
        records: Sequence[SessionRecord],
        *,
        lock: _SessionFileLock | None,
        needs_newline: bool = False,
    ) -> None:
        """初始化已加载的会话句柄（lock 为 None 时处于只读模式）。"""
        self.header: Final[SessionHeader] = header
        self.events_path: Final[Path] = session_dir / EVENTS_FILENAME
        self.spill_dir: Final[Path] = session_dir / SPILL_DIRNAME
        self._records: list[SessionRecord] = [
            rec.model_copy(deep=True) for rec in records
        ]
        self._lock: _SessionFileLock | None = lock
        self._write_lock: threading.Lock = threading.Lock()
        self._needs_newline: bool = needs_newline
        self._closed: bool = False

    @property
    def session_id(self) -> str:
        """返回当前会话唯一标识。"""
        return self.header.session_id

    @property
    def profile(self) -> str:
        """返回创建会话时绑定的 Profile 名称。"""
        return self.header.profile

    @property
    def name(self) -> str:
        """返回会话当前显示标题（优先取最新重命名记录，否则回退初始标题）。"""
        for rec in reversed(self._records):
            if isinstance(rec, RenameRecord):
                return rec.name
        return self.header.name

    @property
    def cache_key(self) -> str:
        """返回前缀缓存域键（Fork 会话自动继承父级 cache_key）。"""
        return self.header.cache_key

    @property
    def writable(self) -> bool:
        """返回当前句柄是否持有单写者锁且未关闭。"""
        return not self._closed and self._lock is not None and self._lock.locked

    @property
    def last_seq(self) -> int:
        """返回当前日志已提交的最大事件序号（无事件时为 0）。"""
        return self._records[-1].seq if self._records else 0

    @property
    def records(self) -> tuple[SessionRecord, ...]:
        """返回当前已加载事件的深拷贝只读快照元组，隔离内部嵌套对象。"""
        with self._write_lock:
            return tuple(rec.model_copy(deep=True) for rec in self._records)

    @property
    def current_model_selection(self) -> ModelSelectedRecord | None:
        """返回最近一次持久化的模型与思考强度选择记录。"""
        for rec in reversed(self._records):
            if isinstance(rec, ModelSelectedRecord):
                return rec
        return None

    @property
    def current_reasoning_effort(self) -> str | None:
        """返回当前会话激活的思考强度档位。"""
        selected = self.current_model_selection
        return selected.reasoning_effort if selected is not None else None

    @property
    def current_runtime_context_digest(self) -> str | None:
        """返回最近一条 <runtime-context> 快照的摘要哈希。"""
        for rec in reversed(self._records):
            if isinstance(rec, RuntimeContextRecord):
                return rec.digest
        return None

    # ---- 高层语义写入方法 ----

    def set_system_head(self, content: str) -> SystemHeadRecord:
        """写入会话唯一的冻结静态系统提示词。"""
        return self.append(SystemHeadRecord(content=content))

    def append_runtime_context(self, content: str, digest: str) -> RuntimeContextRecord:
        """追加动态 <runtime-context> 快照事件。"""
        return self.append(RuntimeContextRecord(content=content, digest=digest))

    def select_model(
        self,
        gateway: str,
        model: str,
        *,
        reasoning_effort: str | None = None,
    ) -> ModelSelectedRecord:
        """追加模型路由与思考强度切换记录。"""
        return self.append(
            ModelSelectedRecord(
                gateway=gateway,
                model=model,
                reasoning_effort=reasoning_effort,
            )
        )

    def rename(self, name: str) -> RenameRecord:
        """追加会话重命名事件。"""
        cleaned: str = name.strip()
        if not cleaned:
            raise ValueError("会话名称不能为空")
        return self.append(RenameRecord(name=cleaned))

    def start_turn(self, turn_id: str) -> TurnStartRecord:
        """追加轮次开始标记。"""
        return self.append(TurnStartRecord(turn_id=turn_id))

    def end_turn(
        self,
        turn_id: str,
        stop_reason: StopReason,
        *,
        diagnostic: str | None = None,
    ) -> TurnEndRecord:
        """追加轮次结束标记。"""
        return self.append(
            TurnEndRecord(
                turn_id=turn_id,
                stop_reason=stop_reason,
                diagnostic=diagnostic,
            )
        )

    def add_user_message(
        self,
        message: Message,
        *,
        turn_id: str = "",
    ) -> UserMessageRecord:
        """追加用户消息记录。"""
        return self.append(UserMessageRecord(turn_id=turn_id, message=message))

    def add_assistant_message(
        self,
        message: Message,
        *,
        turn_id: str = "",
        attempt_id: str = "",
    ) -> AssistantMessageRecord:
        """追加已提交的助手消息记录。"""
        return self.append(
            AssistantMessageRecord(
                turn_id=turn_id,
                attempt_id=attempt_id,
                message=message,
            )
        )

    def add_assistant_attempt(
        self,
        attempt_id: str,
        blocks: Sequence[ContentBlock],
        *,
        turn_id: str = "",
        reason: str = "",
    ) -> AssistantAttemptRecord:
        """追加失败或中断的助手尝试审计记录（不进入模型历史）。"""
        return self.append(
            AssistantAttemptRecord(
                turn_id=turn_id,
                attempt_id=attempt_id,
                blocks=list(blocks),
                reason=reason,
            )
        )

    def mark_tool_dispatched(
        self,
        call_id: str,
        name: str,
        *,
        turn_id: str = "",
    ) -> ToolDispatchedRecord:
        """在执行真实工具前落盘写前派发标记。"""
        return self.append(
            ToolDispatchedRecord(
                turn_id=turn_id,
                call_id=call_id,
                name=name,
            )
        )

    def add_tool_result(
        self,
        result: ToolResultBlock,
        *,
        turn_id: str = "",
    ) -> ToolResultRecord:
        """追加工具执行结果记录。"""
        return self.append(ToolResultRecord(turn_id=turn_id, result=result))

    def prune_tool_result(
        self,
        target_seq: int,
        call_id: str,
        pruned_content: str,
        original_chars: int,
    ) -> ToolResultPrunedRecord:
        """追加无破坏工具结果剪枝覆盖事件。"""
        return self.append(
            ToolResultPrunedRecord(
                target_seq=target_seq,
                call_id=call_id,
                pruned_content=pruned_content,
                original_chars=original_chars,
            )
        )

    def add_compaction(
        self,
        covers_up_to_seq: int,
        summary: str,
        *,
        replaced_events: int = 0,
    ) -> CompactionCheckpointRecord:
        """追加无破坏压缩检查点事件。"""
        return self.append(
            CompactionCheckpointRecord(
                covers_up_to_seq=covers_up_to_seq,
                summary=summary,
                replaced_events=replaced_events,
            )
        )

    def update_todos(self, entries: Sequence[dict[str, str]]) -> TodoUpdatedRecord:
        """追加任务清单更新事件。"""
        return self.append(TodoUpdatedRecord(entries=[dict(e) for e in entries]))

    # ---- 底层强类型追加与无损消息重建 ----

    def append[R: BaseRecord](self, record: R) -> R:
        """串行追加单条强类型事件并同步 fsync 落盘，返回深拷贝副本。"""
        with self._write_lock:
            if not self.writable:
                raise SessionError(
                    f"会话 [{self.session_id}] 当前为只读或已关闭，禁止追加写入"
                )

            # 1. 校验状态机不变量，防止写入非法转换或破坏静态前缀
            self._validate_append(record)

            # 2. 盖章递增序号与时间戳，深拷贝嵌套对象后追加单行 JSONL 并 fsync
            updates: dict[str, Any] = {"seq": self.last_seq + 1, "ts": _utc_now_iso()}
            stored: R = record.model_copy(update=updates, deep=True)
            with self.events_path.open("a", encoding="utf-8", newline="\n") as f:
                if self._needs_newline:
                    f.write("\n")
                    self._needs_newline = False
                f.write(stored.model_dump_json() + "\n")
                f.flush()
                os.fsync(f.fileno())

            self._records.append(cast(SessionRecord, stored))
            return stored.model_copy(deep=True)

    def get_messages(self) -> list[Message]:
        """
        基于 Append-Only 日志重建无损消息列表（永不原地修改日志）。

        依次应用静态系统提示词、最新压缩检查点与工具结果剪枝覆盖；
        助手消息保留完整块结构与原生 ReplayEnvelope，供网关层按目标协议投影。
        """
        with self._write_lock:
            snapshot: list[SessionRecord] = list(self._records)

        # 1. 收集静态系统提示词、最新压缩检查点与工具剪枝覆盖表
        system_head: SystemHeadRecord | None = None
        latest_compaction: CompactionCheckpointRecord | None = None
        pruned_map: dict[tuple[int, str], str] = {}

        for rec in snapshot:
            match rec:
                case SystemHeadRecord():
                    system_head = rec
                case CompactionCheckpointRecord():
                    latest_compaction = rec
                case ToolResultPrunedRecord():
                    pruned_map[(rec.target_seq, rec.call_id)] = rec.pruned_content
                case _:
                    pass

        # 2. 注入系统提示词与最新压缩检查点摘要
        messages: list[Message] = []
        if system_head is not None:
            messages.append(
                Message(role=Role.SYSTEM, blocks=[TextBlock(text=system_head.content)])
            )

        cutoff_seq: int = 0
        if latest_compaction is not None:
            cutoff_seq = latest_compaction.covers_up_to_seq
            messages.append(
                Message(
                    role=Role.USER,
                    blocks=[TextBlock(text=latest_compaction.summary)],
                )
            )

        # 3. 投影有效区间内的运行时上下文、用户消息、无损助手消息与工具结果
        for rec in snapshot:
            if rec.seq <= cutoff_seq:
                continue

            match rec:
                case RuntimeContextRecord():
                    messages.append(
                        Message(role=Role.USER, blocks=[TextBlock(text=rec.content)])
                    )
                case UserMessageRecord():
                    messages.append(rec.message.model_copy(deep=True))
                case AssistantMessageRecord():
                    messages.append(rec.message.model_copy(deep=True))
                case ToolResultRecord():
                    result_copy: ToolResultBlock = rec.result.model_copy(deep=True)
                    pruned_text: str | None = pruned_map.get(
                        (rec.seq, result_copy.call_id)
                    )
                    if pruned_text is not None:
                        result_copy.content = pruned_text
                        result_copy.meta["pruned"] = True
                    messages.append(Message(role=Role.TOOL, blocks=[result_copy]))
                case _:
                    pass

        return messages

    def close(self) -> None:
        """幂等关闭会话句柄并释放单写者文件锁。"""
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            if self._lock is not None:
                self._lock.release()

    def __enter__(self) -> Self:
        """进入上下文管理器并返回当前会话句柄。"""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出上下文管理器时自动释放单写者文件锁。"""
        self.close()

    def _validate_append(self, record: BaseRecord) -> None:
        match record:
            case SystemHeadRecord():
                if any(isinstance(rec, SystemHeadRecord) for rec in self._records):
                    raise ValueError("会话已存在冻结的 system_head，禁止重复写入")

            case (
                TurnStartRecord()
                | TurnEndRecord()
                | AssistantMessageRecord()
                | ToolDispatchedRecord()
                | ToolResultRecord()
            ):
                state = _scan_tool_and_turn_state(
                    self._records, error_cls=SessionCorruptedError
                )
                _apply_record_to_state(state, record, error_cls=ValueError)

            case ToolResultPrunedRecord():
                target = next(
                    (rec for rec in self._records if rec.seq == record.target_seq),
                    None,
                )
                if (
                    not isinstance(target, ToolResultRecord)
                    or target.result.call_id != record.call_id
                ):
                    raise ValueError(
                        f"剪枝目标 seq={record.target_seq} 与 call_id={record.call_id} 不匹配现有 tool_result"
                    )

            case CompactionCheckpointRecord():
                _validate_prefix_balance(
                    self._records,
                    record.covers_up_to_seq,
                    require_closed_turn=False,
                )

            case _:
                pass

    def _recover_under_lock(self, *, good_offset: int) -> None:
        """仅在持锁状态下执行崩溃恢复：尾行截断修复与未闭合工具/轮次诚实结算。"""
        # 1. 若尾部存在半截 JSON 残留字节，截断回退并写入审计记录
        file_size: int = self.events_path.stat().st_size
        if good_offset < file_size:
            with self.events_path.open("r+b") as f:
                f.truncate(good_offset)
                f.flush()
                os.fsync(f.fileno())
            self.append(LogRepairedRecord(truncated_bytes=file_size - good_offset))

        # 2. 按原调用序补齐未闭合工具调用（严格区分派发前中止与派发后未知副作用）
        scan = _scan_tool_and_turn_state(
            self._records, error_cls=SessionCorruptedError
        )
        for pending in scan.pending_tools.values():
            if pending.dispatched:
                block = ToolResultBlock(
                    call_id=pending.call_id,
                    name=pending.name,
                    content=(
                        f"Error: 工具 [{pending.name}]（call_id={pending.call_id}）在已派发执行后"
                        "进程中断，执行结果未知；严禁在未核查状态前自动重派有副作用操作。"
                    ),
                    is_error=True,
                    error_code=ErrorCode.TOOL_OUTCOME_UNKNOWN,
                    meta={"recovered": True, "outcome": "unknown"},
                )
            else:
                block = ToolResultBlock(
                    call_id=pending.call_id,
                    name=pending.name,
                    content=(
                        f"Error: 工具 [{pending.name}]（call_id={pending.call_id}）"
                        "在派发执行前已中止，未产生副作用。"
                    ),
                    is_error=True,
                    error_code=ErrorCode.ABORTED_BEFORE_DISPATCH,
                    meta={"recovered": True, "outcome": "aborted_before_dispatch"},
                )
            self.add_tool_result(block, turn_id=pending.turn_id)

        # 3. 若上次运行中断在未闭合轮次中，补齐终态 TurnEndRecord
        if scan.open_turn_id is not None:
            self.end_turn(
                scan.open_turn_id,
                StopReason.ERROR,
                diagnostic="会话在上一次运行中异常中断，已在持锁恢复阶段自动闭合。",
            )


class SessionStore:
    """会话目录、文件锁与分支会话（Fork）管理器。"""

    def __init__(self, sessions_dir: Path) -> None:
        """绑定会话存储根目录路径（不主动创建目录）。"""
        self.sessions_dir: Final[Path] = sessions_dir

    def create(
        self,
        *,
        session_id: str | None = None,
        profile: str = "",
        name: str = "",
        cwd: str | Path = "",
        cache_key: str | None = None,
    ) -> Session:
        """创建全新会话、获取单写者文件锁并以独占模式落盘 JSONL v1 头部。"""
        sid: str = (
            validate_session_id(session_id)
            if session_id is not None
            else uuid.uuid4().hex
        )
        session_dir: Path = self.sessions_dir / sid

        # 先持锁再以独占模式落盘头部，失败时确保释放锁
        lock = _SessionFileLock(session_dir / LOCK_FILENAME, sid)
        lock.acquire()
        try:
            header = SessionHeader(
                session_id=sid,
                profile=profile,
                name=name,
                created_at=_utc_now_iso(),
                cache_key=cache_key or sid,
                cwd=str(cwd) if cwd else "",
            )
            self._write_initial_file(session_dir / EVENTS_FILENAME, sid, header, ())
            return Session(session_dir, header, (), lock=lock)
        except BaseException:
            lock.release()
            raise

    def open(self, session_id: str) -> Session:
        """以单写者模式打开已有会话：先持锁，再执行尾行修复与未闭合工具/轮次恢复。"""
        sid: str = validate_session_id(session_id)
        session_dir: Path = self.sessions_dir / sid
        events_path: Path = session_dir / EVENTS_FILENAME
        if not events_path.exists():
            raise FileNotFoundError(f"会话 [{sid}] 不存在: {events_path}")

        # 严格保证先成功获取写锁，再执行磁盘解析与崩溃恢复
        lock = _SessionFileLock(session_dir / LOCK_FILENAME, sid)
        lock.acquire()
        try:
            header, records, good_offset, needs_newline = _parse_jsonl_file(
                events_path, expected_session_id=sid
            )
            session = Session(
                session_dir, header, records, lock=lock, needs_newline=needs_newline
            )
            session._recover_under_lock(good_offset=good_offset)
            return session
        except BaseException:
            lock.release()
            raise

    def read(self, session_id: str) -> Session:
        """以只读模式加载会话快照（不加写锁，不修改或截断源文件）。"""
        sid: str = validate_session_id(session_id)
        session_dir: Path = self.sessions_dir / sid
        events_path: Path = session_dir / EVENTS_FILENAME
        if not events_path.exists():
            raise FileNotFoundError(f"会话 [{sid}] 不存在: {events_path}")

        header, records, _, _ = _parse_jsonl_file(events_path, expected_session_id=sid)
        return Session(session_dir, header, records, lock=None)

    def list_sessions(self) -> list[str]:
        """按字母序返回当前目录中存在有效日志文件的会话 ID 列表。"""
        if not self.sessions_dir.exists():
            return []
        return sorted(
            entry.name
            for entry in self.sessions_dir.iterdir()
            if entry.is_dir() and (entry / EVENTS_FILENAME).is_file()
        )

    def fork(
        self,
        source_session_id: str,
        up_to_seq: int | None = None,
        *,
        new_session_id: str | None = None,
        name: str | None = None,
        require_closed_turn: bool = True,
    ) -> Session:
        """基于源会话的合法平衡前缀创建分支会话，继承 profile、name 与 cache_key。"""
        # 1. 只读加载源会话并校验工具配对平衡与闭合边界
        source: Session = self.read(source_session_id)
        target_seq: int = source.last_seq if up_to_seq is None else up_to_seq
        prefix, open_turn_id = _validate_prefix_balance(
            source._records, target_seq, require_closed_turn=require_closed_turn
        )

        # 2. 为新分支持锁并独占写入继承缓存域键的头与种子前缀
        sid: str = (
            validate_session_id(new_session_id)
            if new_session_id is not None
            else uuid.uuid4().hex
        )
        target_dir: Path = self.sessions_dir / sid
        lock = _SessionFileLock(target_dir / LOCK_FILENAME, sid)
        lock.acquire()
        try:
            header = SessionHeader(
                session_id=sid,
                profile=source.profile,
                name=source.name if name is None else name,
                created_at=_utc_now_iso(),
                cache_key=source.cache_key,
                parent_session_id=source.session_id,
                seed_length=len(prefix),
                fork_from_seq=target_seq,
                cwd=source.header.cwd,
            )
            self._write_initial_file(target_dir / EVENTS_FILENAME, sid, header, prefix)
            forked = Session(target_dir, header, prefix, lock=lock)

            # 允许未闭合轮次 fork（如子代理分支）时，为子会话自动补齐闭合标记
            if not require_closed_turn and open_turn_id is not None:
                forked.end_turn(
                    open_turn_id,
                    StopReason.END_TURN,
                    diagnostic="由父会话平衡前缀边界 fork 自动闭合轮次。",
                )
            return forked
        except BaseException:
            lock.release()
            raise

    @staticmethod
    def _write_initial_file(
        events_path: Path,
        session_id: str,
        header: SessionHeader,
        records: Sequence[SessionRecord],
    ) -> None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # 独占创建模式防止并发 create/fork 覆盖已提交会话日志
            with events_path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(header.model_dump_json() + "\n")
                for rec in records:
                    f.write(rec.model_dump_json() + "\n")
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError as exc:
            raise SessionError(f"会话 [{session_id}] 已存在: {events_path}") from exc
