from collections.abc import Iterator
from pathlib import Path
import threading

import pytest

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


def test_tui_interaction_gate_emits_ask_and_returns_answer(tmp_path: Path) -> None:
    from vnag.tui.worker import AskUserRequested, InteractionGate

    events: list[object] = []
    ready = threading.Event()

    def _post(event: object) -> None:
        events.append(event)
        ready.set()

    gate = InteractionGate(cwd=tmp_path, permission_mode="ask", post_event=_post)
    gate.begin_turn(1)
    result: list[str] = []

    def worker() -> None:
        result.append(gate.ask_user(AskPayload("请选择", ["继续", "退出"])))

    thread = threading.Thread(target=worker)
    thread.start()

    assert ready.wait(timeout=1.0) is True
    assert len(events) == 1
    req = events[0]
    assert isinstance(req, AskUserRequested)
    assert req.payload.question == "请选择"
    assert req.payload.choices == ["继续", "退出"]

    gate.resolve_ask(req.request_id, "继续")

    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert result == ["继续"]


def test_tui_interaction_gate_cancel_all_resolves_once(tmp_path: Path) -> None:
    from vnag.tui.worker import AskUserRequested, InteractionGate

    events: list[object] = []
    ready = threading.Event()

    def _post(event: object) -> None:
        events.append(event)
        ready.set()

    gate = InteractionGate(cwd=tmp_path, permission_mode="ask", post_event=_post)
    gate.begin_turn(1)
    result: list[str] = []

    def worker() -> None:
        result.append(gate.ask_user(AskPayload("请选择", ["继续", "退出"])))

    thread = threading.Thread(target=worker)
    thread.start()

    assert ready.wait(timeout=1.0) is True
    req = events[0]
    assert isinstance(req, AskUserRequested)

    gate.cancel_all()
    gate.resolve_ask(req.request_id, "继续")

    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert result == [""]
