"""基于 loguru 的分会话日志追踪模块。"""

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
import sys
import threading
from typing import Final, TYPE_CHECKING

if TYPE_CHECKING:
    from loguru import Logger, Record
from loguru import logger

from .object import Request, Delta, Message, ToolCall, ToolResult
from .utility import get_folder_path


_CONSOLE_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[profile_name]}</cyan> | "
    "<level>{message}</level>"
)

_FILE_FORMAT: Final[str] = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "{extra[profile_name]} | "
    "{message}"
)


# 保护全局日志初始化与 _file_sink_map / loguru handler 并发增删
_tracer_lock: threading.Lock = threading.Lock()
_initialized: bool = False

# 按 (session_id, resolved_log_file) 追踪文件 sink 的 handler ID，用于隔离与移除。
_file_sink_map: dict[tuple[str, Path], int] = {}


def _is_vnag_record(record: "Record") -> bool:
    """判断日志记录是否来自 vnag 模块。"""
    return record["extra"].get("vnag_module") is True


def _is_session_record(record: "Record", session_id: str, log_file: str) -> bool:
    """判断日志记录是否来自 vnag 模块的指定会话与日志文件。"""
    return (
        _is_vnag_record(record)
        and record["extra"].get("session_id") == session_id
        and record["extra"].get("log_file") == log_file
    )


def _create_session_filter(
    session_id: str,
    log_file: str,
) -> Callable[["Record"], bool]:
    """创建指定会话与日志文件的过滤函数。"""
    def _filter(record: "Record") -> bool:
        return _is_session_record(record, session_id, log_file)
    return _filter


def setup_logging(*, enable_console: bool = True) -> None:
    """一次性初始化 vnag 日志系统（CLI 模式应传 enable_console=False）；入口未调用时由 LogTracer 自动兜底。"""
    global _initialized

    with _tracer_lock:
        if _initialized:
            return

        # 移除 loguru 默认 handler，避免 DEBUG 日志输出到 stderr
        with suppress(ValueError):
            logger.remove(0)

        if enable_console:
            logger.add(
                sys.stdout,
                level="INFO",
                filter=_is_vnag_record,
                format=_CONSOLE_FORMAT,
            )

        _initialized = True


def _resolve_log_file(session_id: str, log_dir: Path | None = None) -> Path:
    """解析指定会话对应的规范化日志文件路径（不创建目录）。"""
    log_path: Path = (
        log_dir
        if log_dir is not None
        else get_folder_path("log", create=False)
    )
    return (log_path / f"{session_id}.log").resolve()


def _add_file_sink(session_id: str, *, log_dir: Path | None = None, rotate: bool = False) -> Path:
    """为指定会话和日志目录添加文件日志 sink（按复合键去重，多目录互不干扰）。"""
    file_path: Path = _resolve_log_file(session_id, log_dir)
    sink_key: tuple[str, Path] = (session_id, file_path)

    with _tracer_lock:
        if sink_key in _file_sink_map:
            return file_path

    # 目录创建放在锁外，避免文件系统 I/O 阻塞其他线程日志注册
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with _tracer_lock:
        if sink_key in _file_sink_map:  # 双重检查锁：防止锁外建目录期间已被其他线程抢先注册
            return file_path

        handler_id: int = logger.add(
            file_path,
            level="DEBUG",
            rotation="10 MB" if rotate else None,
            retention=3 if rotate else None,
            filter=_create_session_filter(session_id, str(file_path)),
            format=_FILE_FORMAT,
        )
        _file_sink_map[sink_key] = handler_id
        return file_path


def remove_file_sink(
    session_id: str,
    *,
    log_dir: Path | None = None,
) -> None:
    """移除指定会话的文件日志 sink；未传 log_dir 时移除该会话全部目录的 sink。"""
    target_key: tuple[str, Path] | None = (
        (session_id, _resolve_log_file(session_id, log_dir))
        if log_dir is not None
        else None
    )

    with _tracer_lock:
        keys_to_remove: list[tuple[str, Path]] = (
            [target_key]
            if target_key is not None
            else [key for key in list(_file_sink_map.keys()) if key[0] == session_id]
        )

        for key in keys_to_remove:
            handler_id: int | None = _file_sink_map.pop(key, None)
            if handler_id is not None:
                with suppress(ValueError):
                    logger.remove(handler_id)


class LogTracer:
    """基于 loguru 的分会话日志追踪器。"""

    def __init__(
        self,
        session_id: str,
        profile_name: str,
        *,
        log_dir: Path | None = None,
        include_content: bool = True,
    ) -> None:
        """初始化追踪器，绑定会话与日志目录上下文并注册独立文件 sink。"""
        self.session_id: str = session_id
        self.profile_name: str = profile_name
        self.include_content: bool = include_content

        setup_logging()
        file_path: Path = _add_file_sink(self.session_id, log_dir=log_dir, rotate=not include_content)

        # vnag_module 与 log_file 用于 filter 隔离，避免多目录或宿主应用日志串写
        self.logger: Logger = logger.bind(
            session_id=self.session_id,
            profile_name=self.profile_name,
            log_file=str(file_path),
            vnag_module=True,
        )

    def on_llm_start(self, request: Request) -> None:
        """记录 LLM 调用开始事件。"""
        self.logger.info(f"LLM -> 请求已发送 (模型: {request.model})")
        if self.include_content:
            self.logger.debug(f"LLM -> 完整请求数据: {request.model_dump_json(indent=4)}")

    def on_llm_delta(self, delta: Delta) -> None:
        """记录 LLM 返回流式数据块（Delta）事件。"""
        if self.include_content:
            self.logger.trace(f"LLM -> 收到数据块: {delta.model_dump_json(indent=4)}")  # 文件 sink 默认 DEBUG 级别，TRACE 仅显式降级时落盘

    def on_llm_end(self, message: Message) -> None:
        """记录 LLM 调用结束事件。"""
        self.logger.info("LLM <- 响应已接收")
        if self.include_content:
            self.logger.debug(f"LLM <- 完整响应数据: {message.model_dump_json(indent=4)}")

    def on_tool_start(self, tool_call: ToolCall) -> None:
        """记录工具调用开始事件。"""
        self.logger.info(f"工具 -> 开始执行: {tool_call.name}")
        if self.include_content:
            self.logger.debug(f"工具 -> 调用参数: {tool_call.arguments}")

    def on_tool_end(self, result: ToolResult) -> None:
        """记录工具调用结束事件。"""
        self.logger.info(f"工具 <- 执行完毕: {result.name}")
        if self.include_content:
            self.logger.debug(f"工具 <- 返回结果: {result.content}")
