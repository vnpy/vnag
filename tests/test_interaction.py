import threading
from collections.abc import Iterator
from queue import Queue
from unittest.mock import MagicMock

import pytest

from vnag.constant import DeltaEvent
from vnag.interaction import (
    AskPayload,
    get_ask_handler,
    set_ask_handler,
)
from vnag.tools import interaction_tools


@pytest.fixture
def isolated_ask_handler() -> Iterator[None]:
    old_handler = get_ask_handler()
    set_ask_handler(None)
    try:
        yield
    finally:
        set_ask_handler(old_handler)


def test_ask_user_returns_unavailable_without_handler(
    isolated_ask_handler: None,
) -> None:
    result: str = interaction_tools.ask_user("继续吗？")
    assert result == "ask_user 在当前环境不可用：未配置交互处理器"


def test_ask_user_normalizes_payload_before_calling_handler(
    isolated_ask_handler: None,
) -> None:
    captured: dict[str, AskPayload] = {}

    def handler(payload: AskPayload) -> str:
        captured["payload"] = payload
        return "继续"

    set_ask_handler(handler)

    result: str = interaction_tools.ask_user(
        "  请选择后续动作  ",
        [" 继续 ", " 退出 "],
        allow_other=True,
    )

    assert result == "继续"
    assert captured["payload"].question == "请选择后续动作"
    assert captured["payload"].choices == ["继续", "退出"]
    assert captured["payload"].allow_other is True


def test_ask_user_rejects_invalid_choices(isolated_ask_handler: None) -> None:
    result: str = interaction_tools.ask_user("请选择", ["  ", "继续"])
    assert result == "错误：选项内容不能为空。"


def test_ask_user_treats_empty_choices_as_open_prompt(
    isolated_ask_handler: None,
) -> None:
    captured: dict[str, AskPayload] = {}

    def handler(payload: AskPayload) -> str:
        captured["payload"] = payload
        return "自定义输入"

    set_ask_handler(handler)

    result: str = interaction_tools.ask_user("请输入内容", [])

    assert result == "自定义输入"
    assert captured["payload"].choices is None


def test_coordinator_emits_delta_and_returns_answer() -> None:
    from vnag.cli.ask import AskCoordinator

    out_queue: Queue = Queue()
    answer_queue: Queue = Queue()
    coordinator = AskCoordinator(out_queue, answer_queue)
    result: list[str] = []

    def worker() -> None:
        answer: str = coordinator(AskPayload("请选择", ["继续", "退出"]))
        result.append(answer)

    thread = threading.Thread(target=worker)
    thread.start()

    delta = out_queue.get(timeout=1)
    assert delta.event == DeltaEvent.ASK_USER
    assert delta.payload["question"] == "请选择"
    assert delta.payload["choices"] == ["继续", "退出"]
    assert coordinator.is_waiting() is True

    coordinator.submit("继续")

    thread.join(timeout=1)
    assert not thread.is_alive()
    assert result == ["继续"]
    assert coordinator.is_waiting() is False


def test_cancel_pending_only_sends_one_answer() -> None:
    from vnag.cli.ask import AskCoordinator

    out_queue: Queue = Queue()
    answer_queue: Queue = Queue()
    coordinator = AskCoordinator(out_queue, answer_queue)
    result: list[str] = []

    def worker() -> None:
        answer: str = coordinator(AskPayload("请选择", ["继续", "退出"]))
        result.append(answer)

    thread = threading.Thread(target=worker)
    thread.start()

    out_queue.get(timeout=1)
    coordinator.cancel()
    coordinator.submit("继续")

    thread.join(timeout=1)
    assert not thread.is_alive()
    assert result == [""]
    assert answer_queue.empty() is True


def test_resolve_choice_accepts_other_text() -> None:
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("rich")
    from vnag.cli.bridge import StreamBridge

    bridge = StreamBridge(MagicMock(), MagicMock())

    success, answer = bridge._resolve_choice(
        "稍后再说",
        ["继续", "退出"],
        True,
    )

    assert success is True
    assert answer == "稍后再说"
