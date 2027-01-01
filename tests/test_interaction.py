from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
import threading
from typing import Any

import pytest

from vnag.engine import AgentEngine
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.interaction import (
    AskPayload,
    get_ask_handler,
    set_ask_handler,
)
from vnag.local import LocalTool
from vnag.object import ToolCall, ToolError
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


@pytest.mark.parametrize(
    ("arguments", "diagnostic"),
    [
        ({"question": "   "}, "错误：问题内容不能为空。"),
        ({"question": "请选择", "choices": ["  ", "继续"]}, "错误：选项内容不能为空。"),
        ({"question": "请选择", "choices": ["继续"]}, "错误：选项模式至少需要 2 个选项。"),
        ({"question": "继续吗？"}, "ask_user 在当前环境不可用：未配置交互处理器"),
    ],
)
def test_ask_user_reports_local_errors_only_on_registered_path(
    isolated_ask_handler: None, tmp_path: Path, arguments: dict[str, Any], diagnostic: str,
) -> None:
    assert interaction_tools.ask_user(**arguments) == diagnostic
    with pytest.raises(ToolError) as error:
        interaction_tools.ask_user_tool.execute(arguments)
    assert str(error.value) == diagnostic

    with closing(AgentEngine(OpenaiGateway(), home_dir=tmp_path / "home")) as engine:
        engine.init()
        failed = engine.execute_tool(ToolCall(id="failed", name="ask_user", arguments=arguments))
        assert failed.is_error and failed.content == diagnostic

        # 回答恰好等于诊断时也必须当作用户原话。
        set_ask_handler(lambda _: diagnostic)
        assert interaction_tools.ask_user("继续吗？") == diagnostic
        answered = engine.execute_tool(ToolCall(id="answered", name="ask_user", arguments={"question": "继续吗？"}))
        assert not answered.is_error and answered.content == diagnostic


@pytest.mark.parametrize("exception", [ToolError("用户取消提问"), RuntimeError("宿主回调失败")])
def test_ask_user_direct_preserves_handler_exceptions(isolated_ask_handler: None, exception: Exception) -> None:
    def fail(payload: AskPayload) -> str:
        raise exception

    set_ask_handler(fail)
    with pytest.raises(type(exception)) as error:
        interaction_tools.ask_user("继续吗？")
    assert error.value is exception


def test_ask_user_registered_metadata_matches_public_function() -> None:
    registered = interaction_tools.ask_user_tool
    assert registered.get_schema() == LocalTool(interaction_tools.ask_user).get_schema()
    assert not registered.concurrency_safe and not registered.read_only and not registered.requires_history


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
    assert interaction_tools.ask_user_tool.execute({"question": "请输入内容", "choices": []}) == "自定义输入"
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
