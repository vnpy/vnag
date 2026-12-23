"""CLI ask_user 协调器：通过双向队列完成工具线程与主线程的同步提问握手。"""

from queue import Queue
import threading
from uuid import uuid4

from ..constant import DeltaEvent
from ..interaction import AskPayload
from ..object import Delta


class AskCoordinator:
    """
    CLI 主线程与工具线程之间的 ask_user 同步握手协调器。

    工具线程调用本对象向 out_queue 投递 ASK_USER 事件并阻塞等待 answer_queue；
    主线程在终端采集输入后通过 submit() 或 cancel() 唤醒等待方。
    """

    def __init__(
        self,
        out_queue: Queue[Delta | None],
        answer_queue: Queue[str],
    ) -> None:
        """初始化双向通信队列与并发握手状态锁。"""
        # 双向通信队列（out_queue 投递提问事件，answer_queue 回传用户回答）
        self.out_queue: Queue[Delta | None] = out_queue
        self.answer_queue: Queue[str] = answer_queue

        # 挂起状态与互斥锁（确保单次提问至多回传一次答案或取消信号）
        self._lock: threading.Lock = threading.Lock()
        self._waiting: bool = False
        self._answered: bool = False

    def __call__(self, payload: AskPayload) -> str:
        """投递 ASK_USER 事件，并阻塞等待答案。"""
        with self._lock:
            self._waiting = True
            self._answered = False

        self.out_queue.put(
            Delta(
                id=str(uuid4()),
                event=DeltaEvent.ASK_USER,
                payload=payload.to_dict(),
            )
        )

        try:
            return self.answer_queue.get()
        finally:
            # 无论正常收到回答还是异常退出都立即复位握手状态，避免污染后续提问
            with self._lock:
                self._waiting = False
                self._answered = False

    def submit(self, text: str) -> None:
        """提交答案，若当前无挂起问题则忽略。"""
        if self._claim_answer():
            self.answer_queue.put(text)

    def cancel(self) -> None:
        """取消挂起提问，使用空字符串唤醒等待方。"""
        if self._claim_answer():
            self.answer_queue.put("")

    def is_waiting(self) -> bool:
        """检查当前是否存在挂起提问。"""
        with self._lock:
            return self._waiting and not self._answered

    def _claim_answer(self) -> bool:
        """原子声明本次回答权，防止 submit() 与 cancel() 并发或重入时向队列双投答案。"""
        with self._lock:
            if not self._waiting or self._answered:
                return False

            self._answered = True
            return True
