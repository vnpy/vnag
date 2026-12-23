"""PySide6 后台流式对话工作线程（StreamWorker）与信号定义。"""

from contextlib import suppress
from typing import Any

from ..agent import TaskAgent
from ..constant import DeltaEvent, FinishReason, Role
from ..gateway import sanitize_diagnostic
from ..object import Attachment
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
    # 系统告警消息（上下文压缩、长度截断、协议熔断等）
    warning: QtCore.Signal = QtCore.Signal(str)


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
    ) -> None:
        """初始化流式工作线程状态与信号对象。"""
        super().__init__()

        self.agent: TaskAgent = agent
        self.prompt: str = prompt
        self.attachments: list[Attachment] = attachments or []
        self.signals: StreamSignals = StreamSignals()
        self.stopped: bool = False

    def stop(self) -> None:
        """停止流式请求并置位会话级取消信号。"""
        # 同时置位 worker.stopped（拦截尚在线程池排队未启动的任务）与 agent.abort_stream()（中止在途循环）
        self.stopped = True
        self.agent.abort_stream()

    def _safe_emit(self, signal: QtCore.SignalInstance, *args: Any) -> None:
        """安全发射信号；窗口已关闭导致 Qt 信号对象被销毁时静默忽略。"""
        with suppress(RuntimeError):
            signal.emit(*args)

    def run(self) -> None:
        """消费流式响应并在 finished 前按需生成首次标题，避免与下一轮对话并发竞态。"""
        total_input: int = 0
        total_output: int = 0
        failed: bool = False

        try:
            # 若排队等待线程期间已被取消，绝不进入 agent.stream() 发起新请求
            if self.stopped:
                return

            for delta in self.agent.stream(self.prompt, self.attachments):
                if self.stopped:
                    self.agent.abort_stream()
                    break

                if delta.thinking:
                    self._safe_emit(self.signals.thinking, delta.thinking)
                if delta.content:
                    self._safe_emit(self.signals.content, delta.content)
                if delta.usage:
                    total_input += delta.usage.total_input_tokens
                    total_output += delta.usage.output_tokens
                if delta.finish_reason == FinishReason.ERROR:
                    failed = True

                # 结构化控制事件分派
                match delta.event:
                    case DeltaEvent.TOOL_START:
                        self._safe_emit(self.signals.tool_start, delta.payload["name"])
                    case DeltaEvent.TOOL_END:
                        self._safe_emit(
                            self.signals.tool_end,
                            delta.payload["name"],
                            delta.payload["success"],
                        )
                    case DeltaEvent.WARNING:
                        self._safe_emit(self.signals.warning, delta.payload["message"])
                    case DeltaEvent.ERROR:
                        failed = True
                        error_text: str = sanitize_diagnostic(
                            str(delta.payload.get("message") or "流式响应发生错误")
                        )
                        self._safe_emit(self.signals.error, error_text)

        except Exception as exc:
            failed = True
            self.agent.abort_stream()
            error_msg: str = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
            self._safe_emit(self.signals.error, error_msg)
        finally:
            # 固定发射顺序不变量：usage -> 可选 title -> finished；
            # 确保主线程先消费统计与标题更新，再由 finished 统一收口按钮状态并释放 worker 引用
            self._safe_emit(self.signals.usage, total_input, total_output)

            # 在 finished 之前同步完成首次自动标题生成；失败不覆盖成功回复也不发射 error
            if not failed and not self.stopped and self._should_generate_title():
                with suppress(Exception):
                    title: str = self.agent.generate_title(max_length=10)
                    if title and not self.stopped:
                        self._safe_emit(self.signals.title, title)

            self._safe_emit(self.signals.finished)

    def _should_generate_title(self) -> bool:
        """判断是否需要为刚完成首轮对话的默认会话自动生成标题。"""
        # 仅当仍使用默认名称、至少完成 system+user+assistant 首轮且末尾为助手消息时触发
        return (
            self.agent.name == "默认会话"
            and len(self.agent.messages) >= 3
            and self.agent.messages[-1].role == Role.ASSISTANT
        )
