"""PySide6 后台流式对话工作线程（StreamWorker）与信号定义。"""

from typing import Any

from ..agent import TaskAgent
from ..constant import Role, DeltaEvent, FinishReason
from ..gateway import sanitize_diagnostic
from ..object import Attachment
from .qt import QtCore


class StreamSignals(QtCore.QObject):
    """
    定义StreamWorker可以发出的信号
    """
    # 流式响应块（content 内容）
    content: QtCore.Signal = QtCore.Signal(str)

    # 流式响应块（thinking 内容）
    thinking: QtCore.Signal = QtCore.Signal(str)

    # 流式响应结束
    finished: QtCore.Signal = QtCore.Signal()

    # 流式响应错误
    error: QtCore.Signal = QtCore.Signal(str)

    # 标题生成完成
    title: QtCore.Signal = QtCore.Signal(str)

    # Token 使用量更新 (input_tokens, output_tokens)
    usage: QtCore.Signal = QtCore.Signal(int, int)

    # 工具开始执行信号
    tool_start: QtCore.Signal = QtCore.Signal(str)

    # 工具执行完成信号
    tool_end: QtCore.Signal = QtCore.Signal(str, bool)

    # 警告信号
    warning: QtCore.Signal = QtCore.Signal(str)


class StreamWorker(QtCore.QRunnable):
    """
    在线程池中处理流式网关请求的Worker
    """
    def __init__(
        self,
        agent: TaskAgent,
        prompt: str,
        attachments: list[Attachment] | None = None,
    ) -> None:
        """构造函数"""
        super().__init__()

        self.agent: TaskAgent = agent
        self.prompt: str = prompt
        self.attachments: list[Attachment] = attachments or []
        self.signals: StreamSignals = StreamSignals()
        self.stopped: bool = False

    def stop(self) -> None:
        """停止流式请求并置位会话级取消信号。"""
        self.stopped = True
        self.agent.abort_stream()

    def _safe_emit(self, signal: QtCore.SignalInstance, *args: Any) -> None:
        """安全地发出信号，忽略对象已删除的情况"""
        try:
            signal.emit(*args)
        except RuntimeError:
            # 信号对象已被删除（窗口已关闭），忽略
            pass

    def run(self) -> None:
        """处理数据流并在发出 finished 之前按需生成首次标题，避免与下一轮对话并发竞态。"""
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

        except Exception as e:
            failed = True
            self.agent.abort_stream()
            error_msg: str = sanitize_diagnostic(f"{type(e).__name__}: {e}")
            self._safe_emit(self.signals.error, error_msg)
        finally:
            self._safe_emit(self.signals.usage, total_input, total_output)

            # 在 finished 之前同步完成首次自动标题生成；失败不覆盖成功回复也不发射 error
            if not failed and not self.stopped and self._should_generate_title():
                try:
                    title: str = self.agent.generate_title(max_length=10)
                    if title and not self.stopped:
                        self._safe_emit(self.signals.title, title)
                except Exception:
                    pass

            self._safe_emit(self.signals.finished)

    def _should_generate_title(self) -> bool:
        """判断是否需要为刚完成首轮对话的默认会话自动生成标题。"""
        return (
            self.agent.name == "默认会话"
            and len(self.agent.messages) >= 3
            and self.agent.messages[-1].role == Role.ASSISTANT
        )
