from collections.abc import Generator
from contextlib import closing
import json
from pathlib import Path
from typing import Any

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.gateway import BaseGateway
from vnag.object import Delta, Message, ModelInfo, Request, Response, ToolCall, ToolResult
from vnag.window import WindowAgent, WindowEngine

pytest.importorskip("PySide6.QtWebEngineWidgets")
pytest.importorskip("pytestqt")

from vnag.gui.qt import QtCore, QtWidgets
from vnag.gui.widget import AgentWidget


class _Gateway(BaseGateway):
    default_name: str = "Fake"

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="reply", content="分页之后的回答")

    def stream(self, request: Request) -> Generator[Delta]:
        yield Delta(id="reply", content="分页之后的回答", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="fixture-model", context_window=32_768)]


def _add_round(agent: TaskAgent, number: int) -> None:
    agent.messages.extend([
        Message(role=Role.USER, content=f"提问 [{number}]"),
        Message(role=Role.ASSISTANT, content=f"答复 [{number}]"),
    ])


def _seed(engine: WindowEngine) -> WindowAgent:
    profile = engine.get_profile("开发助手")
    assert profile is not None
    agent = engine.create_agent(profile, save=True)
    agent.set_model("fixture-model")
    for number in range(65):
        _add_round(agent, number)
    agent.save_session()

    # 回退尾轮后再追加，确保数据库序号与全局消息位置不再相同。
    del agent.messages[-2:]
    agent.save_session()
    _add_round(agent, 64)

    tool_calls = [ToolCall(id=str(index), name="read", arguments={"path": f"文档-{index}"}) for index in range(2)]
    agent.messages.extend([
        Message(role=Role.USER, content="工具批次"),
        Message(role=Role.ASSISTANT, tool_calls=tool_calls),
        *(Message(role=Role.USER, tool_results=[
            ToolResult(id=call.id, name=call.name, content="不渲染的工具正文"),
        ]) for call in tool_calls),
        Message(role=Role.ASSISTANT, content="工具结论"),
    ])
    for number in range(65, 114):
        _add_round(agent, number)

    agent.session.summary = "压缩内容"
    agent.session.offset = 117
    agent.save_session()
    assert engine.release_agent(agent.id, disable_save=True)
    resumed = engine.get_agent(agent.id)
    assert isinstance(resumed, WindowAgent)
    return resumed


def _snapshot(qtbot: Any, widget: AgentWidget) -> dict[str, Any]:
    values: list[str] = []
    widget.history_widget.page().runJavaScript("""
        JSON.stringify({
            text: document.querySelector('#history').textContent,
            children: document.querySelector('#history').children.length,
            forks: [...document.querySelectorAll('#history .fork-button[href]')].map(e => e.getAttribute('href')),
            summary: document.querySelector('#history .compaction-divider')?.textContent,
        })
    """, values.append)
    qtbot.waitUntil(lambda: bool(values))
    snapshot: dict[str, Any] = json.loads(values[0])
    return snapshot


def _button(widget: AgentWidget, label: str) -> QtWidgets.QPushButton:
    return next(button for button in widget.findChildren(QtWidgets.QPushButton) if button.text() == label)


def test_paged_history_pairs_tools_and_keeps_absolute_fork_positions(qtbot: Any, tmp_path: Path) -> None:
    with closing(WindowEngine(_Gateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _seed(engine)
        widget = AgentWidget(engine, agent, lambda: None)
        try:
            qtbot.waitUntil(lambda: widget.history_widget.page_loaded)
            latest = _snapshot(qtbot, widget)
            assert "答复 [113]" in latest["text"]
            assert "提问 [0]" not in latest["text"]
            assert "文档-0" in latest["text"] and "文档-1" in latest["text"]
            assert "不渲染的工具正文" not in latest["text"]
            assert latest["forks"][-1] == f"vnag://fork/{agent.message_count}"
            assert latest["children"] <= 103

            older = _button(widget, "更早")
            newer = _button(widget, "较新")
            older.click()
            middle = _snapshot(qtbot, widget)
            assert "答复 [64]" in middle["text"]
            assert "答复 [65]" not in middle["text"]
            assert middle["forks"][-1] == "vnag://fork/131"
            assert "压缩内容" in middle["summary"]

            older.click()
            assert "提问 [0]" in _snapshot(qtbot, widget)["text"]
            assert not older.isEnabled()
            newer.click()
            # 两次点击的边界可以因工具批次而调整，最后应始终恢复最新一页。
            for _ in range(2):
                newer.click()
            assert not newer.isEnabled()
            assert "答复 [113]" in _snapshot(qtbot, widget)["text"]

            markdown = widget.build_markdown_text()
            assert "提问 [0]" in markdown and "答复 [113]" in markdown
            assert "不渲染的工具正文" not in markdown

            displayed = _snapshot(qtbot, widget)
            with closing(WindowEngine(_Gateway(), home_dir=tmp_path, mcp_configs={})) as other:
                other.init()
                updated = other.get_agent(agent.id)
                assert updated is not None
                updated.rename("新提交")
            older.click()
            assert _snapshot(qtbot, widget) == displayed
            assert "请重新加载" in widget.tool_label.text()
            with pytest.raises(RuntimeError, match="请重新加载"):
                widget.build_markdown_text()
        finally:
            widget.close()
            widget.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)


def test_send_from_older_page_returns_to_latest_and_uses_global_position(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("vnag.gui.widget.load_favorite_models", lambda: ["fixture-model"])
    failures: list[str] = []
    monkeypatch.setattr(AgentWidget, "on_stream_error", lambda self, message: failures.append(message))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: failures.append(str(args[-1])))

    with closing(WindowEngine(_Gateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _seed(engine)
        widget = AgentWidget(engine, agent, lambda: None)
        try:
            qtbot.waitUntil(lambda: widget.history_widget.page_loaded)
            _button(widget, "更早").click()
            assert "答复 [113]" not in _snapshot(qtbot, widget)["text"]

            widget.input_widget.setPlainText("分页之后的提问")
            widget.send_message()
            qtbot.waitUntil(lambda: not widget.is_busy)
            assert not failures
            snapshot = _snapshot(qtbot, widget)
            assert "分页之后的提问" in snapshot["text"]
            assert "分页之后的回答" in snapshot["text"]
            assert "答复 [113]" in snapshot["text"]
            assert snapshot["forks"][-1] == f"vnag://fork/{agent.message_count}"
        finally:
            widget.close()
            widget.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)


def test_history_scroll_to_bottom_runs_without_js_reference_error(
    qtbot: Any, tmp_path: Path,
) -> None:
    # 运行期实测：QtWebEngine 加载后 window.scrollToBottom 可正常调用且不抛 ReferenceError
    with closing(WindowEngine(_Gateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        agent = _seed(engine)
        widget = AgentWidget(engine, agent, lambda: None)
        try:
            qtbot.waitUntil(lambda: widget.history_widget.page_loaded)
            widget.history_widget.scroll_history(to_end=True)
            probe: list[str] = []
            widget.history_widget.page().runJavaScript(
                """
                (() => {
                    try {
                        scrollToBottom();
                        return JSON.stringify({ok: true, fnType: typeof window.scrollToBottom});
                    } catch (err) {
                        return JSON.stringify({ok: false, err: String(err)});
                    }
                })()
                """,
                probe.append,
            )
            qtbot.waitUntil(lambda: bool(probe))
            result = json.loads(probe[0])
            assert result == {"ok": True, "fnType": "function"}
        finally:
            widget.cleanup()
            widget.close()
            widget.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)
