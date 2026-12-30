"""PySide6 后台流式对话、上下文压缩与异步模型查询工作线程及信号定义。"""


from collections import deque
from collections.abc import Callable
from contextlib import suppress
import threading
from typing import Any

from ..agent import TaskAgent
from ..constant import FATAL_WARNING_CODES, DeltaEvent, FinishReason, Role
from ..gateway import sanitize_diagnostic
from ..object import Attachment, ModelInfo, ToolCall, ToolResult, Usage
from .chat import format_tool_arguments
from .qt import QtCore


class StreamSignals(QtCore.QObject):
    """StreamWorker 跨线程发射的 PySide6 信号集合。"""

    # 助手正文增量文本
    content: QtCore.Signal = QtCore.Signal(str)
    # 助手思考过程增量文本
    thinking: QtCore.Signal = QtCore.Signal(str)
    # 单轮流式任务最终结束通知（正常结束、出错或中止均保证发射）
    finished: QtCore.Signal = QtCore.Signal()
    # 脱敏限长后的错误诊断消息
    error: QtCore.Signal = QtCore.Signal(str)
    # 首轮结束后自动生成的会话标题
    title: QtCore.Signal = QtCore.Signal(str)
    # 本轮累计 Token 用量：(total_input_tokens, output_tokens)
    usage: QtCore.Signal = QtCore.Signal(int, int)
    # 单个工具开始执行：(tool_name)
    tool_start: QtCore.Signal = QtCore.Signal(str)
    # 单个工具执行结束：(tool_name, success)
    tool_end: QtCore.Signal = QtCore.Signal(str, bool)
    # 单个工具执行结束及参数详情：(tool_name, success, args_summary, args_json)
    tool_detail: QtCore.Signal = QtCore.Signal(str, bool, str, str)
    # 系统告警消息（上下文压缩、长度截断、协议熔断等）
    warning: QtCore.Signal = QtCore.Signal(str)
    # 轮中转向消息已注入历史：(content, attachments_payload, remaining_count, prefix_len)
    steer_injected: QtCore.Signal = QtCore.Signal(str, object, int, int)


class StreamWorker(QtCore.QRunnable):
    """
    在后台线程池中消费 TaskAgent.stream() 并安全回传 UI 信号的执行器。

    所有信号经 Qt 跨线程队列投递至主线程槽函数；默认启用 QRunnable 自动回收，
    任务结束后由所属 QThreadPool 负责释放实例。
    """

    def __init__(
        self,
        agent: TaskAgent,
        prompt: str,
        attachments: list[Attachment] | None = None,
        *,
        user_input: bool = False,
    ) -> None:
        """初始化流式工作线程状态与信号对象。"""
        super().__init__()

        self.agent: TaskAgent = agent
        self.prompt: str = prompt
        self.attachments: list[Attachment] = attachments or []
        self.user_input: bool = user_input  # 仅在宿主确认本轮允许识别用户点名时开启

        self.signals: StreamSignals = StreamSignals()
        self.stopped: bool = False
        self.started: bool = False
        self.had_error: bool = False
        self.produced_reply: bool = False

    def stop(self) -> None:
        """停止流式请求并置位会话级取消信号。"""
        # 同时置位 worker.stopped（拦截尚在线程池排队未启动的任务）与 agent.abort_stream()（中止在途循环）
        self.stopped = True
        self.agent.abort_stream()

    def run(self) -> None:  # noqa: C901
        """消费流式响应并在 finished 前按需生成首次标题，避免与下一轮对话并发竞态。"""
        total_input: int = 0
        total_output: int = 0
        failed: bool = False

        orig_tracer: Any = None
        tracer_wrapped: bool = False

        try:
            # 若排队等待线程期间已被取消，绝不进入 agent.stream() 发起新请求
            if self.stopped:
                return

            self.started = True
            # 延迟获取 tracer 放在 try 内：避免日志目录不可写时逃逸导致 UI 永久停留在忙碌态
            orig_tracer = self.agent.tracer
            arg_tracker: _ToolArgTracker = _ToolArgTracker(orig_tracer)
            self.agent.tracer = arg_tracker  # type: ignore[assignment]  # 代理转发全部 LogTracer 方法并在 finally 还原
            tracer_wrapped = True
            for delta in self.agent.stream(self.prompt, self.attachments, user_input=self.user_input):
                if self.stopped:
                    self.agent.abort_stream()
                    break

                if delta.thinking:
                    self.produced_reply = True
                    _safe_emit(self.signals.thinking, delta.thinking)
                if delta.content:
                    self.produced_reply = True
                    _safe_emit(self.signals.content, delta.content)
                if delta.usage:
                    total_input += delta.usage.total_input_tokens
                    total_output += delta.usage.output_tokens
                if delta.finish_reason == FinishReason.ERROR:
                    failed = True

                # 结构化控制事件分派
                match delta.event:
                    case DeltaEvent.TOOL_START:
                        self.produced_reply = True
                        _safe_emit(self.signals.tool_start, delta.payload["name"])
                    case DeltaEvent.TOOL_END:
                        tool_name: str = str(delta.payload["name"])
                        call_id: str = str(delta.payload.get("id") or "")
                        success: bool = bool(delta.payload["success"])
                        args_summary, args_json = format_tool_arguments(
                            arg_tracker.pop_completed_args(tool_name, call_id)
                        )
                        _safe_emit(self.signals.tool_end, tool_name, success)
                        _safe_emit(
                            self.signals.tool_detail,
                            tool_name,
                            success,
                            args_summary,
                            args_json,
                        )
                    case DeltaEvent.WARNING:
                        if delta.payload.get("code") in FATAL_WARNING_CODES:
                            failed = True
                        _safe_emit(self.signals.warning, delta.payload["message"])
                    case DeltaEvent.STEER:
                        # 按转向边界分段提交前段助手用量，使实时视图与历史回放保持一致
                        if total_input > 0 or total_output > 0:
                            _safe_emit(self.signals.usage, total_input, total_output)
                            total_input = 0
                            total_output = 0
                        _safe_emit(
                            self.signals.steer_injected,
                            str(delta.payload.get("content") or ""),
                            list(delta.payload.get("attachments") or []),
                            int(delta.payload.get("remaining") or 0),
                            int(delta.payload.get("prefix_len") or 0),
                        )
                    case DeltaEvent.ERROR:
                        failed = True
                        error_text: str = sanitize_diagnostic(
                            str(delta.payload.get("message") or "流式响应发生错误")
                        )
                        _safe_emit(self.signals.error, error_text)

        except Exception as exc:
            failed = True
            self.agent.abort_stream()
            notes: tuple[str, ...] = tuple(getattr(exc, "__notes__", ()))
            detail: str = f"{type(exc).__name__}: {exc}"
            if notes:
                detail = f"{detail}（{'；'.join(notes)}）"
            error_msg: str = sanitize_diagnostic(detail)
            _safe_emit(self.signals.error, error_msg)
        finally:
            if tracer_wrapped:
                self.agent.tracer = orig_tracer
            self.had_error = failed
            # 固定发射顺序不变量：usage -> 可选 title -> finished；
            # 确保主线程先消费统计与标题更新，再由 finished 统一收口按钮状态并释放 worker 引用
            _safe_emit(self.signals.usage, total_input, total_output)

            # 在 finished 之前同步完成首次自动标题生成；失败不覆盖成功回复也不发射 error
            if not failed and not self.stopped and self._should_generate_title():
                with suppress(Exception):
                    title: str = self.agent.generate_title(max_length=10)
                    if title and not self.stopped:
                        _safe_emit(self.signals.title, title)

            _safe_emit(self.signals.finished)

    def _should_generate_title(self) -> bool:
        """判断是否需要为刚完成首轮对话的默认会话自动生成标题。"""
        # 仅当仍使用默认名称、至少完成 system+user+assistant 首轮且末尾为助手消息时触发
        return (
            self.agent.name == "默认会话"
            and len(self.agent.messages) >= 3
            and self.agent.messages[-1].role == Role.ASSISTANT
        )


class CompactSignals(QtCore.QObject):
    """CompactWorker 跨线程发射的上下文压缩信号。"""

    # 压缩完成通知：(compacted, warning, total_input_tokens, output_tokens)
    finished: QtCore.Signal = QtCore.Signal(bool, str, int, int)


class CompactWorker(QtCore.QRunnable):
    """在后台线程池中执行 TaskAgent.compact() 并在收尾保证发射 finished 信号的执行器。"""

    def __init__(self, agent: TaskAgent) -> None:
        """初始化上下文压缩工作线程状态与信号对象。"""
        super().__init__()

        self.agent: TaskAgent = agent
        self.signals: CompactSignals = CompactSignals()
        self.stopped: bool = False

    def stop(self) -> None:
        """取消上下文压缩任务并置位会话级中止标志。"""
        self.stopped = True
        self.agent.abort_stream()

    def run(self) -> None:
        """执行会话历史摘要压缩，异常统一脱敏并在 finally 保证发射 finished。"""
        compacted: bool = False
        warning_msg: str = ""
        usage: Usage = Usage()

        try:
            # 排队期间已被取消时绝不调用 compact()
            if self.stopped:
                return

            ok, warning = self.agent.compact(usage=usage)
            if not self.stopped:
                compacted = bool(ok)
                warning_msg = sanitize_diagnostic(warning) if warning else ""
        except Exception as exc:
            self.agent.abort_stream()
            if not self.stopped:
                warning_msg = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
        finally:
            _safe_emit(
                self.signals.finished,
                compacted,
                warning_msg,
                usage.total_input_tokens,
                usage.output_tokens,
            )


class ModelFetchPool(QtCore.QThreadPool):
    """共享的模型查询线程池。查询成功后，空白会话栏可重新读取同一网关的缓存。"""

    models_available: QtCore.Signal = QtCore.Signal(object, str)


_MODEL_FETCH_POOL: ModelFetchPool | None = None


def get_model_fetch_pool() -> ModelFetchPool:
    """惰性获取供会话栏与设置页共用的有界异步模型查询线程池。"""
    global _MODEL_FETCH_POOL
    if _MODEL_FETCH_POOL is None:
        pool = ModelFetchPool()
        pool.setMaxThreadCount(2)
        _MODEL_FETCH_POOL = pool
    return _MODEL_FETCH_POOL


class ModelListSignals(QtCore.QObject):
    """ModelListWorker 跨线程发射的异步模型列表拉取信号。"""

    # 拉取完成通知：(generation, gateway_name, models, error_text)
    loaded: QtCore.Signal = QtCore.Signal(int, str, object, str)


class ModelListWorker(QtCore.QRunnable):
    """在后台线程池中异步调用 engine.list_models()，以请求代次防并发串台。"""

    def __init__(
        self,
        fetch_fn: Callable[[str | None], list[ModelInfo]],
        gateway_name: str | None,
        generation: int,
    ) -> None:
        """初始化异步模型拉取任务与所属代次号。"""
        super().__init__()
        self._fetch_fn: Callable[[str | None], list[ModelInfo]] = fetch_fn
        self._gateway_name: str | None = gateway_name
        self._generation: int = generation
        self.signals: ModelListSignals = ModelListSignals()
        self.cancelled: bool = False

    def cancel(self) -> None:
        """标记本代次任务已过期或取消，阻止后续无用回调。"""
        self.cancelled = True

    def run(self) -> None:
        """执行模型列表查询并将结果安全回传主线程。"""
        models: list[ModelInfo] = []
        error_text: str = ""
        try:
            if self.cancelled:
                return
            models = list(self._fetch_fn(self._gateway_name))
        except Exception as exc:
            if not self.cancelled:
                error_text = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
        finally:
            if not self.cancelled:
                _safe_emit(
                    self.signals.loaded,
                    self._generation,
                    self._gateway_name or "",
                    models,
                    error_text,
                )


class _ToolArgTracker:
    """临时包装 agent.tracer，优先按调用 ID（缺省回退工具名）安全配对每个工具的调用参数。"""

    def __init__(self, inner: Any) -> None:
        """保存原始 tracer 引用并初始化线程安全的参数追踪容器。"""
        self._inner: Any = inner
        self._lock: threading.Lock = threading.Lock()
        self._started_args: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._completed: deque[tuple[str, str, dict[str, Any] | None]] = deque()

    def on_tool_start(self, tool_call: ToolCall) -> None:
        """记录工具开始调用时的入参快照并转发给底层 tracer。"""
        with self._lock:
            key: tuple[str, str] = (tool_call.id, tool_call.name)
            self._started_args.setdefault(key, deque()).append(dict(tool_call.arguments))
        self._inner.on_tool_start(tool_call)

    def on_tool_end(self, result: ToolResult) -> None:
        """配对工具完成结果与其入参快照，按调用 ID 与完成序入队并转发给底层 tracer。"""
        with self._lock:
            key: tuple[str, str] = (result.id, result.name)
            bucket: deque[dict[str, Any]] | None = self._started_args.get(key)
            args: dict[str, Any] | None = bucket.popleft() if bucket else None
            if bucket is not None and not bucket:
                self._started_args.pop(key, None)
            self._completed.append((result.id, result.name, args))
        self._inner.on_tool_end(result)

    def pop_completed_args(self, tool_name: str, call_id: str = "") -> dict[str, Any] | None:
        """显式传非空 call_id 时精确匹配，缺省空 call_id 时按工具名 FIFO 回退，未命中返回 None。"""
        with self._lock:
            if call_id:
                for idx, (cid, name, args) in enumerate(self._completed):
                    if cid == call_id and name == tool_name:
                        del self._completed[idx]
                        return args
                return None
            for idx, (_cid, name, args) in enumerate(self._completed):
                if name == tool_name:
                    del self._completed[idx]
                    return args
        return None

    def __getattr__(self, name: str) -> Any:
        """透明转发其余未拦截属性与方法调用至原始 tracer。"""
        return getattr(self._inner, name)


def _safe_emit(signal: QtCore.SignalInstance, *args: Any) -> None:
    """安全发射信号；窗口已关闭导致 Qt 信号对象被销毁时静默忽略。"""
    with suppress(RuntimeError):
        signal.emit(*args)
