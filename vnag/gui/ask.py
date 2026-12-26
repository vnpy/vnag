"""PySide6 非阻塞跨线程 ask_user 弹窗协调器。"""

from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
import threading
from uuid import uuid4

from ..interaction import AskHandler, AskPayload
from ..object import SessionMeta
from .qt import QtCore, QtWidgets


@dataclass(slots=True)
class _PendingAsk:
    """单次挂起的交互提问请求及其唤醒事件。"""

    request_id: str
    session_id: str
    payload: AskPayload
    event: threading.Event = field(default_factory=threading.Event)
    answer: str = ""
    cancelled: bool = False


class AskDialogManager(QtCore.QObject):
    """
    基于 request_id + threading.Event + 非阻塞 Qt Signal 的会话级提问管理器。

    - 工作线程通过会话级回调登记独立请求并发射异步信号，不再使用全局单槽或 BlockingQueuedConnection；
    - 主线程按 FIFO 串行展示非阻塞模态 QInputDialog（使用 open() 而非嵌套 exec()），杜绝多标签覆写与弹窗重入；
    - 支持按会话或全局立即取消并自动关闭在途弹窗，消除停止流与退出应用时的死锁；
    - 通过 session_asking_changed 信号通知界面更新各会话的「等待回答」状态。
    """

    ask_requested: QtCore.Signal = QtCore.Signal(str)
    session_asking_changed: QtCore.Signal = QtCore.Signal(str, bool)

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        get_session_meta: Callable[[str], SessionMeta | None] | None = None,
    ) -> None:
        """初始化提问管理器并连接主线程队列槽函数。"""
        super().__init__(parent)

        # 宿主窗口与会话元数据查询回调
        self._parent_widget: QtWidgets.QWidget | None = parent
        self._get_session_meta: Callable[[str], SessionMeta | None] | None = get_session_meta

        # 跨线程请求状态表、FIFO 展示队列与在途弹窗引用
        self._lock: threading.Lock = threading.Lock()
        self._pending: dict[str, _PendingAsk] = {}
        self._queue: deque[str] = deque()
        self._active_request_id: str | None = None
        self._active_dialog: QtWidgets.QInputDialog | None = None
        self._closed: bool = False

        # 强制使用 QueuedConnection，确保工作线程发射的信号始终投递到主线程事件循环再建框
        self.ask_requested.connect(
            self._on_ask_requested,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )

    def create_handler(
        self,
        session_id: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> AskHandler:
        """为指定会话创建独立的同步 ask_user 回调（可选传入本轮中止判定防止迟到弹窗）。"""
        def _ask(payload: AskPayload) -> str:
            return self.request_answer(session_id, payload, is_cancelled=is_cancelled)

        return _ask

    def request_answer(
        self,
        session_id: str,
        payload: AskPayload,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        """提交一次提问并阻塞等待用户输入；若已关闭或本轮已取消则立即返回空串。"""
        # 1. 主线程直接调用时走同步安全兜底，避免在同一线程等待 Event 造成自锁
        if QtCore.QThread.currentThread() == self.thread():
            with self._lock:
                if self._closed or (is_cancelled is not None and is_cancelled()):
                    return ""
            self._emit_asking_changed(session_id, True)
            try:
                return self._ask_on_main_thread(session_id, payload)
            finally:
                with self._lock:
                    still_asking: bool = self._has_pending_locked(session_id)
                if not still_asking:
                    self._emit_asking_changed(session_id, False)

        # 2. 工作线程路径：分配唯一 request_id 并在锁内登记，拦截已关闭或已中止的迟到提问
        request_id: str = uuid4().hex
        pending: _PendingAsk = _PendingAsk(
            request_id=request_id,
            session_id=session_id,
            payload=payload,
        )
        with self._lock:
            if self._closed or (is_cancelled is not None and is_cancelled()):
                return ""
            self._pending[request_id] = pending

        # 3. 异步投递主线程建框信号并阻塞等待唤醒；状态通知延后到主线程 _on_ask_requested 串行发射，
        #    避免工作线程排队的 True 信号晚于主线程同步 cancel_session 的 False 信号造成顺序反转
        try:
            self.ask_requested.emit(request_id)
        except RuntimeError:
            self._cancel_request(request_id)
            return ""

        pending.event.wait()
        return "" if pending.cancelled else pending.answer

    def cancel_session(self, session_id: str) -> None:
        """取消指定会话的全部挂起提问，并关闭属于该会话的在途弹窗。"""
        to_wake: list[_PendingAsk] = []
        active_dialog: QtWidgets.QInputDialog | None = None
        had_pending: bool = False

        with self._lock:
            matched_ids: list[str] = [
                req_id
                for req_id, item in self._pending.items()
                if item.session_id == session_id
            ]
            had_pending = bool(matched_ids)
            for req_id in matched_ids:
                item = self._pending.pop(req_id)
                item.cancelled = True
                item.answer = ""
                to_wake.append(item)
                if self._active_request_id == req_id:
                    active_dialog = self._active_dialog

        # 不变量：必须在释放 self._lock 后再唤醒线程并调用 reject()，
        # 因为 reject() 会同步发射 finished 并回调 _on_dialog_finished() 重入获取 self._lock，持锁调用会自死锁
        for item in to_wake:
            item.event.set()

        if had_pending:
            self._emit_asking_changed(session_id, False)

        if active_dialog is not None:
            active_dialog.reject()

    def cancel_all(self) -> None:
        """关闭管理器、取消全部挂起提问并自动关闭当前弹窗（用于应用退出清理）。"""
        to_wake: list[_PendingAsk] = []
        cleared_sessions: set[str] = set()
        active_dialog: QtWidgets.QInputDialog | None = None

        with self._lock:
            self._closed = True
            self._queue.clear()
            for item in self._pending.values():
                item.cancelled = True
                item.answer = ""
                cleared_sessions.add(item.session_id)
                to_wake.append(item)
            self._pending.clear()
            active_dialog = self._active_dialog

        # 同 cancel_session：锁外唤醒并调用 reject()，防止同步触发 _on_dialog_finished() 重入 self._lock 导致自死锁
        for item in to_wake:
            item.event.set()

        for session_id in cleared_sessions:
            self._emit_asking_changed(session_id, False)

        if active_dialog is not None:
            active_dialog.reject()

    def _emit_asking_changed(self, session_id: str, asking: bool) -> None:
        """安全通知宿主某会话的等待回答状态发生变更。"""
        with suppress(RuntimeError):
            self.session_asking_changed.emit(session_id, asking)

    def _has_pending_locked(self, session_id: str) -> bool:
        """在持锁前提下判断指定会话是否仍有挂起的提问请求。"""
        return any(item.session_id == session_id for item in self._pending.values())

    def _ask_on_main_thread(self, session_id: str, payload: AskPayload) -> str:
        """在主线程直接调用时的安全同步兜底（绕开 FIFO 队列并立即释放对话框）。"""
        dialog: QtWidgets.QInputDialog = self._build_dialog(session_id, payload)
        try:
            accepted: bool = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
            return self._extract_dialog_answer(dialog) if accepted else ""
        finally:
            dialog.deleteLater()

    def _build_dialog(self, session_id: str, payload: AskPayload) -> QtWidgets.QInputDialog:
        """构造窗口级模态提问对话框，并在标题栏标明提问来源以防切换会话后误答后台请求。"""
        dialog: QtWidgets.QInputDialog = QtWidgets.QInputDialog(self._parent_widget)
        meta = self._get_session_meta(session_id) if self._get_session_meta else None
        metrics = dialog.fontMetrics()
        name = metrics.elidedText(meta.name, QtCore.Qt.TextElideMode.ElideRight, 200) if meta else ""
        source = f"{name}（{session_id}）" if name else session_id
        title = f"模型提问 · {source}"
        dialog.setWindowTitle(title)
        dialog.setLabelText(payload.question)
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)

        if payload.choices:
            dialog.setComboBoxItems(list(payload.choices))
            dialog.setComboBoxEditable(payload.allow_other)
        else:
            dialog.setInputMode(QtWidgets.QInputDialog.InputMode.TextInput)

        # 为系统标题栏按钮留出空间，避免同名会话的编号被截断。
        size = dialog.sizeHint()
        dialog.resize(max(size.width(), metrics.horizontalAdvance(title) + 100), size.height())
        return dialog

    @staticmethod
    def _extract_dialog_answer(dialog: QtWidgets.QInputDialog) -> str:
        """从已确认的对话框提取并规整用户回答文本。"""
        return str(dialog.textValue().strip())

    def _on_ask_requested(self, request_id: str) -> None:
        """主线程接收异步提问请求，确认未取消后先发射状态通知再入队串行展示。"""
        session_id: str | None = None
        with self._lock:
            if self._closed or request_id not in self._pending:
                return
            pending: _PendingAsk = self._pending[request_id]
            if pending.cancelled:
                return
            session_id = pending.session_id
            self._queue.append(request_id)
        if session_id is not None:
            self._emit_asking_changed(session_id, True)
        self._drain_next()

    def _drain_next(self) -> None:
        """若当前无活跃弹窗，则从队列取出下一条有效请求弹出非阻塞模态输入框。"""
        while True:
            pending: _PendingAsk | None = None
            with self._lock:
                if self._active_dialog is not None:
                    return
                if self._closed:
                    self._queue.clear()
                    return
                while self._queue:
                    next_id: str = self._queue.popleft()
                    candidate: _PendingAsk | None = self._pending.get(next_id)
                    if candidate is not None and not candidate.cancelled:
                        pending = candidate
                        self._active_request_id = next_id
                        break

            if pending is None:
                return

            # 锁外建框避免持锁调用 Qt 控件构造；随后二次加锁复检，拦截建框期间发生的取消或退出
            dialog: QtWidgets.QInputDialog = self._build_dialog(pending.session_id, pending.payload)
            with self._lock:
                if self._closed or pending.cancelled:
                    if self._active_request_id == pending.request_id:
                        self._active_request_id = None
                    dialog.deleteLater()
                    continue
                self._active_dialog = dialog

            dialog.finished.connect(
                lambda result, req_id=pending.request_id, dlg=dialog: self._on_dialog_finished(
                    req_id, dlg, result
                )
            )
            # 使用非阻塞 open() 而非嵌套 exec()，避免重入事件循环导致多会话信号或退出清理交错
            dialog.open()
            return

    def _on_dialog_finished(
        self,
        request_id: str,
        dialog: QtWidgets.QInputDialog,
        result: int,
    ) -> None:
        """弹窗关闭后写回结果、唤醒等待中的工作线程并继续展示后续排队请求。"""
        cleared_session_id: str | None = None
        with self._lock:
            pending: _PendingAsk | None = self._pending.pop(request_id, None)
            if self._active_request_id == request_id:
                self._active_request_id = None
                self._active_dialog = None
            if pending is not None and not self._has_pending_locked(pending.session_id):
                cleared_session_id = pending.session_id

        if pending is not None and not pending.cancelled:
            if result == int(QtWidgets.QDialog.DialogCode.Accepted):
                pending.answer = self._extract_dialog_answer(dialog)
            else:
                pending.answer = ""
            pending.event.set()

        if cleared_session_id is not None:
            self._emit_asking_changed(cleared_session_id, False)

        dialog.deleteLater()
        self._drain_next()

    def _cancel_request(self, request_id: str) -> None:
        """取消单个挂起请求并唤醒其等待线程。"""
        cleared_session_id: str | None = None
        with self._lock:
            pending: _PendingAsk | None = self._pending.pop(request_id, None)
            if pending is not None and not self._has_pending_locked(pending.session_id):
                cleared_session_id = pending.session_id
        if pending is not None:
            pending.cancelled = True
            pending.answer = ""
            pending.event.set()
        if cleared_session_id is not None:
            self._emit_asking_changed(cleared_session_id, False)
