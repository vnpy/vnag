"""后台线程桥接：在子线程中消费 TaskAgent.stream()，通过队列向主线程投递事件。"""

import queue
import threading
from typing import Any
from uuid import uuid4

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML

from ..agent import TaskAgent
from ..constant import DeltaEvent
from ..gateway import sanitize_diagnostic
from ..interaction import AskPayload, use_ask_handler
from ..object import Attachment, Delta, ToolError
from .ask import AskCoordinator
from .renderer import Renderer


def _reject_non_interactive_ask(_payload: AskPayload) -> str:
    """非交互模式下拒绝 ask_user 提问，避免阻塞等待用户输入。"""
    raise ToolError("ask_user 在非交互模式下不可用，无法等待用户输入")


class StreamBridge:
    """桥接后台 TaskAgent.stream() 与主线程终端渲染及交互提问。"""

    def __init__(self, agent: TaskAgent, renderer: Renderer) -> None:
        """绑定目标智能体与终端渲染器。"""
        self.agent: TaskAgent = agent
        self.renderer: Renderer = renderer

    def run(
        self,
        prompt: str,
        session: PromptSession | None = None,
        attachments: list[Attachment] | None = None,
    ) -> None:
        """
        阻塞式运行一轮对话。

        在子线程中消费 stream()，主线程从队列取出 Delta 并渲染；
        非交互模式（session=None）对 ask_user 返回受控错误而不阻塞，
        交互模式下 Ctrl+C / EOF 中止流并取消挂起提问。
        """
        # 阶段 1：准备事件队列与交互处理器，并在后台线程消费 TaskAgent.stream()
        event_queue: queue.Queue[Delta | None] = queue.Queue()
        coordinator: AskCoordinator | None = (
            AskCoordinator(event_queue, queue.Queue()) if session is not None else None
        )
        ask_handler = coordinator if coordinator is not None else _reject_non_interactive_ask

        def worker() -> None:
            try:
                with use_ask_handler(ask_handler):
                    for delta in self.agent.stream(prompt, attachments=attachments):
                        event_queue.put(delta)
            except Exception as exc:
                event_queue.put(Delta(
                    id=str(uuid4()),
                    event=DeltaEvent.ERROR,
                    payload={"message": sanitize_diagnostic(f"{type(exc).__name__}: {exc}")},
                ))
            finally:
                # 无论正常完成还是异常退出都投递哨兵 None，保证主线程循环与排空阶段能够退出
                event_queue.put(None)

        # 使用 daemon 线程，防止进程异常退出时因阻塞的同步网络请求而永久挂起
        thread: threading.Thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        # 阶段 2：主线程串行消费队列，独占终端渲染与 ASK_USER 交互输入
        self.renderer.start_stream()
        try:
            while True:
                delta: Delta | None = event_queue.get()
                if delta is None:
                    break

                # ASK_USER 由主线程独占 PromptSession 读取，避免后台线程与主线程争抢 stdin
                if delta.event == DeltaEvent.ASK_USER:
                    if session is None or coordinator is None:
                        continue
                    self.renderer.render_ask_prompt(delta.payload)
                    try:
                        answer: str = self._prompt_ask(session, delta.payload)
                    except (KeyboardInterrupt, EOFError):
                        self._abort_run(coordinator, event_queue)
                        break

                    coordinator.submit(answer)
                    continue

                self.renderer.render_delta(delta)
        except KeyboardInterrupt:
            # 阶段 3：收到中断信号后中止后台流并排空队列，随后在 finally 闭合终端渲染
            self._abort_run(coordinator, event_queue)
        finally:
            self.renderer.finish_stream()

    def _abort_run(
        self,
        coordinator: AskCoordinator | None,
        event_queue: queue.Queue[Delta | None],
    ) -> None:
        """中止当前轮次、取消挂起提问并排空事件队列。"""
        # 以下三步时序不可颠倒：
        # 1. 先置位 abort_stream()，阻止工具线程被唤醒后继续进入下一轮推理；
        # 2. 再取消挂起的 ask_user 提问，唤醒阻塞中的工具线程使其退出；
        # 3. 最后排空至哨兵 None，确保后台流完整收尾落盘后再把终端交还用户。
        self.agent.abort_stream()
        if coordinator is not None and coordinator.is_waiting():
            coordinator.cancel()
        self._drain_queue(event_queue, coordinator)
        self.renderer.show_info("\n[已中止]")

    def _drain_queue(
        self,
        event_queue: queue.Queue[Delta | None],
        coordinator: AskCoordinator | None = None,
    ) -> None:
        """排空事件队列直至后台线程投递哨兵 None，并取消期间迟到的挂起提问。"""
        while (delta := event_queue.get()) is not None:
            if delta.event == DeltaEvent.ASK_USER and coordinator is not None:
                coordinator.cancel()

    def _prompt_ask(
        self,
        session: PromptSession,
        payload: dict[str, Any],
    ) -> str:
        """循环读取并校验 ask_user 的用户输入。"""
        choices: list[str] | None = payload.get("choices")
        allow_other: bool = bool(payload.get("allow_other", False))

        while True:
            raw: str = session.prompt(
                HTML("<ansicyan><b>回答 › </b></ansicyan>")
            ).strip()
            if not choices:
                return raw

            success, answer = self._resolve_choice(raw, choices, allow_other)
            if success:
                return answer

            self.renderer.show_info("请输入有效选项编号或选项原文。")

    def _resolve_choice(
        self,
        raw: str,
        choices: list[str],
        allow_other: bool,
    ) -> tuple[bool, str]:
        """将用户输入（1-based 编号、选项原文或自定义文本）解析为最终答案。"""
        if raw.isdigit():
            index: int = int(raw) - 1
            if 0 <= index < len(choices):
                return True, choices[index]

        if raw in choices:
            return True, raw

        if allow_other and raw:
            return True, raw

        return False, ""
