"""会话级日志追踪器，按需延迟加载 loguru 并隔离单会话日志输出。"""

import re
import sys
from pathlib import Path
from typing import Any, Self

from .event import (
    AgentEvent,
    ApprovalRequested,
    FileChanged,
    PlanUpdated,
    QuestionAsked,
    TextDelta,
    ThinkingDelta,
    ToolFinished,
    ToolStarted,
    ToolUpdated,
    TurnEnded,
    UsageReported,
)
from .policy import PolicyManager
from .session import validate_session_id
from .utility import resolve_home_dir

_MAX_LOG_FIELD_CHARS: int = 256
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[:=]\s*)\S+"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
)


def _sanitize_summary(text: str, *, limit: int = _MAX_LOG_FIELD_CHARS) -> str:
    """对日志摘要执行凭据脱敏与长度截断，防止将密钥明文写入追踪日志。"""
    redacted: str = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)

    if len(redacted) <= limit:
        return redacted
    return f"{redacted[:limit]}...(truncated {len(redacted) - limit} chars)"


def _format_event_log(event: AgentEvent) -> tuple[str, str]:
    """将 AgentEvent 映射为 `(level, message)`，工具正文默认只记元数据防凭据泄露。"""
    match event:
        case TextDelta():
            return "TRACE", f"text_delta len={len(event.text)}"
        case ThinkingDelta():
            return "TRACE", f"thinking_delta len={len(event.text)}"
        case ToolStarted():
            return (
                "INFO",
                f"tool_start call_id={event.call_id} name={event.name} title={_sanitize_summary(event.title, limit=120)}",
            )
        case ToolUpdated():
            return (
                "DEBUG",
                f"tool_update call_id={event.call_id} output_len={len(event.output)} diffs={len(event.diffs)}",
            )
        case ToolFinished():
            return (
                "INFO",
                f"tool_end call_id={event.call_id} name={event.name} is_error={event.is_error} output_len={len(event.output)} diffs={len(event.diffs)}",
            )
        case FileChanged():
            paths: str = ", ".join(diff.path for diff in event.diffs[:10])
            return "INFO", f"file_changed source={event.source} files=[{paths}]"
        case PlanUpdated():
            return "DEBUG", f"plan_updated entries={len(event.entries)}"
        case ApprovalRequested():
            return (
                "INFO",
                f"approval_requested request_id={event.request_id} tool={event.tool_name}",
            )
        case QuestionAsked():
            return (
                "INFO",
                f"question_asked request_id={event.request_id} count={len(event.questions)}",
            )
        case UsageReported():
            u = event.usage
            return (
                "DEBUG",
                f"usage in={u.input_tokens} cache_read={u.cache_read_tokens} cache_write={u.cache_write_tokens} out={u.output_tokens}",
            )
        case TurnEnded():
            diag: str = (
                _sanitize_summary(event.diagnostic) if event.diagnostic else ""
            )
            return (
                "INFO",
                f"turn_end turn_id={event.turn_id} stop_reason={event.stop_reason.value} diagnostic={diag}",
            )


class LogTracer:
    """会话隔离的日志追踪器，支持直接调用 on_event() 或挂载到 PolicyManager。"""

    def __init__(
        self,
        session_id: str,
        profile_name: str = "",
        *,
        log_dir: Path | None = None,
        level: str = "DEBUG",
        enable_console: bool = False,
    ) -> None:
        """校验会话标识并初始化日志路径配置（构造期不创建目录，也不导入 loguru）。"""
        valid_id: str = validate_session_id(session_id)
        target_dir: Path = log_dir if log_dir is not None else resolve_home_dir() / "log"

        self._session_id: str = valid_id
        self._profile_name: str = profile_name
        self._log_dir: Path = target_dir
        self._log_path: Path = target_dir / f"{valid_id}.log"
        self._level: str = level
        self._enable_console: bool = enable_console

        self._policies: PolicyManager | None = None
        self._listener_name: str = f"tracer:{valid_id}"
        self._sink_ids: list[int] = []
        self._bound_logger: Any = None
        self._logger_module: Any = None

    @property
    def session_id(self) -> str:
        """返回绑定的会话标识。"""
        return self._session_id

    @property
    def profile_name(self) -> str:
        """返回绑定的 Profile 名称。"""
        return self._profile_name

    @property
    def log_path(self) -> Path:
        """返回该会话对应的日志文件路径。"""
        return self._log_path

    @property
    def attached(self) -> bool:
        """返回当前追踪器是否已挂载到 PolicyManager。"""
        return self._policies is not None

    def attach(self, policies: PolicyManager) -> None:
        """挂载到目标 PolicyManager 监听会话事件；任意失败自动回滚已注册 sink。"""
        if self._policies is not None:
            raise RuntimeError(f"LogTracer [{self._session_id}] 已挂载，禁止重复 attach")

        self._ensure_sinks()
        try:
            policies.register_event(self._listener_name, self.on_event)
        except BaseException:
            self._remove_sinks()
            raise

        self._policies = policies

    def on_event(self, event: AgentEvent) -> None:
        """记录单条属于当前会话的 AgentEvent（首次调用时按需初始化 loguru sink）。"""
        if event.session_id != self._session_id:
            return

        self._ensure_sinks()
        level, message = _format_event_log(event)
        self._bound_logger.log(level, message)

    def close(self) -> None:
        """幂等卸载事件监听并关闭自有日志文件句柄。"""
        if self._policies is not None:
            self._policies.unregister_event(self._listener_name)
            self._policies = None
        self._remove_sinks()

    def __enter__(self) -> Self:
        """进入上下文管理器并返回当前追踪器实例。"""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出上下文管理器时自动卸载并关闭日志文件句柄。"""
        self.close()

    def _ensure_sinks(self) -> None:
        if self._bound_logger is not None:
            return

        # 延迟导入 loguru 并仅注册本会话隔离 sink，失败时回滚已建 sink
        from loguru import logger

        self._log_dir.mkdir(parents=True, exist_ok=True)
        session_id: str = self._session_id
        profile_tag: str = f" | {self._profile_name}" if self._profile_name else ""

        def _session_filter(record: Any) -> bool:
            return bool(record["extra"].get("vnag_session_id") == session_id)

        created_sinks: list[int] = []
        try:
            created_sinks.append(
                logger.add(
                    self._log_path,
                    level=self._level,
                    encoding="utf-8",
                    filter=_session_filter,
                    format=(
                        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<7}"
                        f"{profile_tag} | {{message}}"
                    ),
                )
            )
            if self._enable_console:
                created_sinks.append(
                    logger.add(
                        sys.stdout,
                        level="INFO",
                        filter=_session_filter,
                        format=(
                            "{time:HH:mm:ss} | {level:<7} | "
                            f"[{{extra[vnag_session_id]}}]{profile_tag} {{message}}"
                        ),
                    )
                )
        except BaseException:
            for sink_id in reversed(created_sinks):
                try:
                    logger.remove(sink_id)
                except ValueError:
                    pass
            raise

        self._logger_module = logger
        self._sink_ids = created_sinks
        self._bound_logger = logger.bind(vnag_session_id=session_id)

    def _remove_sinks(self) -> None:
        logger = self._logger_module
        sink_ids: list[int] = self._sink_ids
        self._sink_ids = []
        self._bound_logger = None
        self._logger_module = None

        if logger is None:
            return
        for sink_id in reversed(sink_ids):
            try:
                logger.remove(sink_id)
            except ValueError:
                pass
