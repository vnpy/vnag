from collections.abc import Callable, Generator, Iterator
from pathlib import Path
import threading
from typing import Any
from unittest.mock import patch

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.utility import use_home_dir

pytest.importorskip("PySide6.QtWebEngineWidgets")
pytest.importorskip("pytestqt")

from pytestqt.qtbot import QtBot

from vnag.gui.dialog.model import ModelSettingsPage
from vnag.gui.qt import QtCore, QtWidgets
from vnag.gui.setting import save_favorite_models, save_gateway_type
from vnag.gui.widget import AgentWidget
from vnag.gui.window import MainWindow
from vnag.gui.worker import CompactWorker, ModelListWorker, StreamWorker

_MODEL_ID: str = "worker-model"
_GATEWAY_NAME: str = "WorkerFake"


class _FakeGateway(BaseGateway):
    default_name: str = _GATEWAY_NAME

    def __init__(
        self,
        name: str = _GATEWAY_NAME,
        *,
        models: list[ModelInfo] | None = None,
        handler: Callable[[Request], Generator[Delta]] | None = None,
        list_handler: Callable[[], list[ModelInfo]] | None = None,
    ) -> None:
        super().__init__()
        self.gateway_name: str = name
        self._models: list[ModelInfo] = models or [ModelInfo(id=_MODEL_ID, provider="fake", name="Worker Model")]
        self._handler: Callable[[Request], Generator[Delta]] | None = handler
        self._list_handler: Callable[[], list[ModelInfo]] | None = list_handler

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        pytest.fail("离线用例不应走非流式 invoke")

    def stream(self, request: Request) -> Generator[Delta]:
        if self._handler is None:
            pytest.fail("模型目录测试不应发起对话")
        yield from self._handler(request)

    def list_models(self) -> list[ModelInfo]:
        if self._list_handler is not None:
            return list(self._list_handler())
        return list(self._models)


@pytest.fixture
def errors(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []

    class _ErrorDialog:
        def __init__(self, title: str, message: str, parent: object | None = None) -> None:
            shown.append(f"{title}{message}")

        def exec(self) -> int:
            return 0

    monkeypatch.setattr("vnag.gui.widget.ErrorDialog", _ErrorDialog)
    return shown


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    with use_home_dir(tmp_path):
        save_gateway_type(_GATEWAY_NAME)
        save_favorite_models([_MODEL_ID])
        yield tmp_path


def _is_title_request(request: Request) -> bool:
    return bool(request.messages) and "生成一个简洁的标题" in request.messages[-1].content


def _is_compact_request(request: Request) -> bool:
    return bool(request.messages) and "请将以上对话压缩为一段" in request.messages[-1].content


def _wait_event(event: threading.Event) -> None:
    assert event.wait(timeout=8), "等待后台事件超时"


def _seed_rounds(agent: TaskAgent) -> None:
    agent.messages.extend([
        Message(role=Role.USER, content="第一轮问题"),
        Message(role=Role.ASSISTANT, content="第一轮回答"),
        Message(role=Role.USER, content="第二轮问题"),
        Message(role=Role.ASSISTANT, content="第二轮回答"),
    ])


def _make_engine(home: Path, gateway: _FakeGateway) -> AgentEngine:
    engine = AgentEngine(gateway, gateway_name=gateway.gateway_name, home_dir=home)
    engine.init()
    return engine


def _make_agent(engine: AgentEngine, *, rename: str | None = "工作会话") -> TaskAgent:
    profile = engine.get_profile("开发助手")
    assert profile is not None
    agent = engine.create_agent(profile, save=True)
    agent.set_model(_MODEL_ID)
    if rename is not None:
        agent.rename(rename)
    return agent


def _start_pool() -> QtCore.QThreadPool:
    pool = QtCore.QThreadPool()
    pool.setMaxThreadCount(2)
    return pool


def _destroy_view(view: AgentWidget | MainWindow) -> None:
    # 显式销毁持有 WebEngine 页面的控件，避免进程退出时先释放默认配置。
    view.close()
    view.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(view, QtCore.QEvent.Type.DeferredDelete)


def _tree_model_ids(page: ModelSettingsPage) -> list[str]:
    ids: list[str] = []
    for index in range(page.tree_widget.topLevelItemCount()):
        vendor = page.tree_widget.topLevelItem(index)
        if vendor is None:
            continue
        for child_index in range(vendor.childCount()):
            child = vendor.child(child_index)
            if child is not None:
                ids.append(str(child.data(0, QtCore.Qt.ItemDataRole.UserRole) or ""))
    return ids


def test_stream_worker_success_restores_tracer_and_widget(
    qtbot: QtBot, home: Path,
) -> None:
    def handler(request: Request) -> Generator[Delta]:
        if _is_title_request(request):
            yield Delta(id="title", content="首轮标题", finish_reason=FinishReason.STOP)
            return
        yield Delta(id="s1", thinking="先想一步")
        yield Delta(id="s1", content="完整回复")
        yield Delta(
            id="s1",
            usage=Usage(input_tokens=9, output_tokens=4),
            finish_reason=FinishReason.STOP,
        )

    gateway = _FakeGateway(handler=handler)
    engine = _make_engine(home, gateway)
    agent = _make_agent(engine, rename=None)
    original_tracer = agent.tracer
    pool = _start_pool()
    events: list[str] = []
    worker = StreamWorker(agent, "请回答")
    worker.signals.content.connect(lambda _: events.append("content"))
    worker.signals.thinking.connect(lambda _: events.append("thinking"))
    worker.signals.usage.connect(lambda *_: events.append("usage"))
    worker.signals.title.connect(lambda title: events.append(f"title:{title}"))
    worker.signals.finished.connect(lambda: events.append("finished"))
    try:
        pool.start(worker)
        qtbot.waitUntil(lambda: events[-1:] == ["finished"], timeout=5000)
        # 跨线程收口顺序固定，tracer 必须还原，自动标题不得重复 finished。
        assert events == ["thinking", "content", "usage", "title:首轮标题", "finished"]
        assert worker.started is True
        assert worker.produced_reply is True
        assert worker.had_error is False
        assert agent.tracer is original_tracer
    finally:
        pool.waitForDone(3000)
        engine.close()

    engine = _make_engine(home / "widget", _FakeGateway(handler=handler))
    agent = _make_agent(engine, rename=None)
    pool = _start_pool()
    widget = AgentWidget(engine, agent, lambda: None, thread_pool=pool)
    completed: list[str] = []
    widget.turn_completed.connect(completed.append)
    try:
        widget.input_widget.setPlainText("请回答")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert widget.worker is None
        assert agent.name == "首轮标题"
        assert completed == [agent.id]
        assert widget.input_widget.isReadOnly() is False

        widget.input_widget.setPlainText("第二轮")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert widget.worker is None
        assert completed == [agent.id, agent.id]
        assert agent.messages[-1].content == "完整回复"
    finally:
        widget.cleanup()
        pool.waitForDone(3000)
        _destroy_view(widget)
        engine.close()


def test_stream_worker_inflight_stop_isolates_sessions_and_recovers(
    qtbot: QtBot, home: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def handler(request: Request) -> Generator[Delta]:
        yield Delta(id="slow", content="前半段")
        started.set()
        _wait_event(release)
        yield Delta(id="slow", content="后半段", finish_reason=FinishReason.STOP)

    gateway = _FakeGateway(handler=handler)
    engine = _make_engine(home, gateway)
    window = MainWindow(engine)
    try:
        first_id = window.current_id
        window.new_agent_widget()
        second_id = window.current_id
        first = window.agent_widgets[first_id]
        second = window.agent_widgets[second_id]
        first.agent.rename("后台会话")
        second.agent.rename("前台会话")
        first.agent.set_model(_MODEL_ID)
        second.agent.set_model(_MODEL_ID)
        original_messages = [message.model_copy(deep=True) for message in second.agent.messages]

        window.switch_agent_widget(first_id)
        first.input_widget.setPlainText("后台提问")
        first.send_message()
        _wait_event(started)
        window.switch_agent_widget(second_id)
        first.stop_stream()
        release.set()
        qtbot.waitUntil(lambda: not first.is_busy, timeout=5000)

        # 在途停止后后台会话退出忙碌，前台会话历史不被旧回复写入。
        assert first.worker is None
        assert first_id not in window._unread_ids
        assert second.is_busy is False
        assert second.agent.messages == original_messages

        window.switch_agent_widget(first_id)
        first.input_widget.setPlainText("恢复后再问")
        first.send_message()
        qtbot.waitUntil(lambda: not first.is_busy, timeout=5000)
        assert first.agent.messages[-1].role == Role.ASSISTANT
        assert first.agent.messages[-1].content == "前半段后半段"
    finally:
        release.set()
        window.cleanup(wait_ms=3000)
        _destroy_view(window)


def test_stream_worker_error_notes_and_finish_reason_keep_ui_recoverable(
    qtbot: QtBot, home: Path, errors: list[str],
) -> None:
    mode = "raise"

    def handler(request: Request) -> Generator[Delta]:
        if _is_title_request(request):
            yield Delta(id="title", content="不应生成", finish_reason=FinishReason.STOP)
            return
        if mode == "raise":
            error = RuntimeError("gateway boom sk-secret123456")
            error.add_note("附加诊断")
            raise error
        if mode == "finish_error":
            yield Delta(id="err", content="半截", finish_reason=FinishReason.ERROR)
            return
        yield Delta(id="ok", content="恢复成功", finish_reason=FinishReason.STOP)

    gateway = _FakeGateway(handler=handler)
    engine = _make_engine(home, gateway)
    agent = _make_agent(engine, rename=None)
    pool = _start_pool()
    widget = AgentWidget(engine, agent, lambda: None, thread_pool=pool)
    completed: list[str] = []
    widget.turn_completed.connect(completed.append)
    try:
        widget.input_widget.setPlainText("触发异常")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)

        # 异常备注并入脱敏错误，失败轮次不改默认标题，也不记完成未读。
        assert widget.worker is None
        assert agent.name == "默认会话"
        assert completed == []
        assert errors
        assert "RuntimeError" in errors[0]
        assert "附加诊断" in errors[0]
        assert "sk-secret123456" not in errors[0]

        mode = "finish_error"
        widget.input_widget.setPlainText("错误终态")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert widget.worker is None
        assert agent.name == "默认会话"
        assert completed == []

        mode = "ok"
        widget.input_widget.setPlainText("错误后重试")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert widget.worker is None
        assert any(message.content == "恢复成功" for message in agent.messages)
        assert completed == [agent.id]
    finally:
        widget.cleanup()
        pool.waitForDone(3000)
        _destroy_view(widget)
        engine.close()


def test_stream_worker_pairs_duplicate_tool_arguments(
    qtbot: QtBot, home: Path,
) -> None:
    def echo_note(text: str) -> str:
        return text

    def tool_handler(request: Request) -> Generator[Delta]:
        if request.messages[-1].content == "调用两次":
            yield Delta(
                id="tool",
                tool_calls=[
                    ToolCall(id="call-a", name="echo_note", arguments={"text": "甲参数"}),
                    ToolCall(id="call-b", name="echo_note", arguments={"text": "乙参数"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            return
        yield Delta(id="tool-2", content="工具后回复", finish_reason=FinishReason.STOP)

    gateway = _FakeGateway(handler=tool_handler)
    engine = AgentEngine(gateway, gateway_name=_GATEWAY_NAME, home_dir=home)
    engine.register_tool(LocalTool(echo_note, name="echo_note"))
    engine.init()
    profile = Profile(name="工具助手", prompt="系统", tools=["echo_note"])
    agent = engine.create_agent(profile, save=False)
    agent.set_model(_MODEL_ID)
    agent.rename("工具会话")
    pool = _start_pool()
    details: list[tuple[str, bool, str, str]] = []
    finished: list[int] = []
    worker = StreamWorker(agent, "调用两次")
    worker.signals.tool_detail.connect(
        lambda name, success, summary, args_json: details.append((name, success, summary, args_json))
    )
    worker.signals.finished.connect(lambda: finished.append(1))
    try:
        pool.start(worker)
        qtbot.waitUntil(lambda: finished == [1], timeout=5000)
        # 同名工具的两份参数都应到达界面。
        assert [(name, success) for name, success, _, _ in details] == [("echo_note", True)] * 2
        assert "甲参数" in details[0][3]
        assert "乙参数" in details[1][3]
        assert worker.produced_reply is True
        assert worker.had_error is False
    finally:
        pool.waitForDone(3000)
        engine.close()


def test_stream_worker_splits_steer_usage(qapp: QtWidgets.QApplication, home: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def steer_handler(request: Request) -> Generator[Delta]:
        if request.messages[-1].content == "先问一句":
            yield Delta(id="steer-1", content="前段")
            started.set()
            _wait_event(release)
            yield Delta(
                id="steer-1",
                usage=Usage(input_tokens=4, output_tokens=2),
                finish_reason=FinishReason.STOP,
            )
            return
        assert request.messages[-1].content == "改成这个方向"
        yield Delta(
            id="steer-2",
            content="后段",
            usage=Usage(input_tokens=6, output_tokens=3),
            finish_reason=FinishReason.STOP,
        )

    engine = _make_engine(home, _FakeGateway(handler=steer_handler))
    agent = _make_agent(engine)
    events: list[tuple[int, int] | str] = []
    worker = StreamWorker(agent, "先问一句")
    worker.signals.usage.connect(lambda inp, out: events.append((inp, out)))
    worker.signals.steer_injected.connect(
        lambda content, _attachments, _remaining, _prefix: events.append(content)
    )
    worker.signals.finished.connect(lambda: events.append("finished"))
    pool = _start_pool()
    try:
        pool.start(worker)
        _wait_event(started)
        assert agent.steer("改成这个方向") is True
        release.set()
        assert pool.waitForDone(5000)
        qapp.processEvents()
        # 用量必须在转向前结算，否则界面会把前段用量计到后一个气泡。
        assert events == [(4, 2), "改成这个方向", (6, 3), "finished"]
    finally:
        release.set()
        pool.waitForDone(3000)
        engine.close()


def test_compact_worker_success_abort_warning_and_widget_recovery(
    qtbot: QtBot, home: Path, errors: list[str],
) -> None:
    mode = "ok"
    started = threading.Event()
    release = threading.Event()

    def handler(request: Request) -> Generator[Delta]:
        if _is_compact_request(request):
            if mode == "abort":
                started.set()
                _wait_event(release)
                yield Delta(id="sum", content="不应提交的摘要", finish_reason=FinishReason.STOP)
                return
            if mode == "empty":
                yield Delta(id="sum", content="", finish_reason=FinishReason.STOP)
                return
            yield Delta(id="sum", content="压缩后的摘要正文")
            yield Delta(
                id="sum",
                usage=Usage(input_tokens=11, output_tokens=5),
                finish_reason=FinishReason.STOP,
            )
            return
        yield Delta(id="chat", content="压缩后可继续", finish_reason=FinishReason.STOP)

    gateway = _FakeGateway(handler=handler)
    engine = _make_engine(home, gateway)
    agent = _make_agent(engine)
    _seed_rounds(agent)
    pool = _start_pool()
    widget = AgentWidget(engine, agent, lambda: None, thread_pool=pool)
    finished: list[tuple[bool, str, int, int]] = []
    compact_worker = CompactWorker(agent)
    compact_worker.signals.finished.connect(
        lambda ok, warning, inp, out: finished.append((ok, warning, inp, out))
    )
    try:
        pool.start(compact_worker)
        qtbot.waitUntil(lambda: finished == [(True, "", 11, 5)], timeout=5000)
        assert agent.session.summary == "压缩后的摘要正文"

        # 无新增对话时应给出提示，摘要代次保持不变。
        previous_epoch = agent.session.history_epoch
        widget.compact_context()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert "无需压缩" in widget.tool_label.text()
        assert agent.session.history_epoch == previous_epoch

        # 追加两轮对话后经界面触发真正的压缩和重绘。
        _seed_rounds(agent)
        agent.save_session()
        with patch.object(widget, "display_history", wraps=widget.display_history) as redraw:
            widget.compact_context()
            qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
            redraw.assert_called_once_with()
        assert engine.export_session(agent.id).history_epoch == previous_epoch + 1
        assert widget.compact_worker is None
        assert widget.input_widget.isReadOnly() is False
    finally:
        widget.cleanup()
        pool.waitForDone(3000)
        _destroy_view(widget)
        engine.close()

    mode = "abort"
    engine_abort = _make_engine(home / "abort", _FakeGateway(handler=handler))
    agent_abort = _make_agent(engine_abort)
    _seed_rounds(agent_abort)
    agent_abort.save_session()
    before = engine_abort.export_session(agent_abort.id)
    pool_abort = _start_pool()
    widget_abort = AgentWidget(engine_abort, agent_abort, lambda: None, thread_pool=pool_abort)
    try:
        widget_abort.compact_context()
        abort_worker = widget_abort.compact_worker
        assert abort_worker is not None
        abort_finished: list[tuple[bool, str, int, int]] = []
        abort_worker.signals.finished.connect(
            lambda ok, warning, inp, out: abort_finished.append((ok, warning, inp, out))
        )
        _wait_event(started)
        widget_abort.stop_stream()
        release.set()
        qtbot.waitUntil(lambda: not widget_abort.is_busy, timeout=5000)
        # 在途取消后压缩结果不得落盘，界面解除只读并可再次发送。
        assert abort_finished == [(False, "", 0, 0)]
        assert agent_abort.session.summary == ""
        assert engine_abort.export_session(agent_abort.id) == before
        assert widget_abort.input_widget.isReadOnly() is False

        mode = "empty"
        widget_abort.compact_context()
        qtbot.waitUntil(lambda: not widget_abort.is_busy, timeout=5000)
        assert errors
        assert "空内容" in errors[-1]
        assert engine_abort.export_session(agent_abort.id) == before

        mode = "ok"
        widget_abort.input_widget.setPlainText("压缩失败后继续")
        widget_abort.send_message()
        qtbot.waitUntil(lambda: not widget_abort.is_busy, timeout=5000)
        assert any(message.content == "压缩后可继续" for message in agent_abort.messages)
    finally:
        release.set()
        widget_abort.cleanup()
        pool_abort.waitForDone(3000)
        _destroy_view(widget_abort)
        engine_abort.close()


def test_compact_worker_rejects_busy_session(qtbot: QtBot, home: Path) -> None:
    busy_started = threading.Event()
    busy_release = threading.Event()

    def busy_handler(request: Request) -> Generator[Delta]:
        busy_started.set()
        _wait_event(busy_release)
        yield Delta(id="busy", content="占用中", finish_reason=FinishReason.STOP)

    engine = _make_engine(home, _FakeGateway(handler=busy_handler))
    agent = _make_agent(engine)
    _seed_rounds(agent)
    pool = _start_pool()
    stream_worker = StreamWorker(agent, "先占住会话")
    stream_finished: list[int] = []
    stream_worker.signals.finished.connect(lambda: stream_finished.append(1))
    worker = CompactWorker(agent)
    results: list[tuple[bool, str, int, int]] = []
    worker.signals.finished.connect(
        lambda ok, warning, inp, out: results.append((ok, warning, inp, out))
    )
    try:
        pool.start(stream_worker)
        _wait_event(busy_started)
        pool.start(worker)
        qtbot.waitUntil(lambda: len(results) == 1, timeout=5000)
        # 会话仍被流式占用时，压缩异常出口仍只发射一次 finished。
        assert results[0][0] is False
        assert "当前轮次正在执行" in results[0][1]
        busy_release.set()
        qtbot.waitUntil(lambda: stream_finished == [1], timeout=5000)
    finally:
        busy_release.set()
        pool.waitForDone(3000)
        engine.close()


def test_model_list_worker_cancel_and_error(
    qtbot: QtBot,
) -> None:
    pool = _start_pool()

    loaded: list[tuple[int, str, object, str]] = []
    worker = ModelListWorker(
        lambda _name: [ModelInfo(id="alpha", provider="fake", name="Alpha")],
        "Primary",
        3,
    )
    worker.signals.loaded.connect(
        lambda generation, gateway, models, error: loaded.append((generation, gateway, models, error))
    )
    pool.start(worker)
    qtbot.waitUntil(lambda: len(loaded) == 1, timeout=5000)
    generation, gateway_name, models, error_text = loaded[0]
    assert generation == 3
    assert gateway_name == "Primary"
    assert error_text == ""
    assert isinstance(models, list) and models[0].id == "alpha"

    def boom(_name: str | None) -> list[ModelInfo]:
        raise RuntimeError("list failed sk-secret555555")

    error_loaded: list[tuple[int, str, object, str]] = []
    error_worker = ModelListWorker(boom, None, 4)
    error_worker.signals.loaded.connect(
        lambda generation, gateway, models, error: error_loaded.append((generation, gateway, models, error))
    )
    pool.start(error_worker)
    qtbot.waitUntil(lambda: len(error_loaded) == 1, timeout=5000)
    assert error_loaded[0][0] == 4
    assert error_loaded[0][1] == ""
    assert error_loaded[0][2] == []
    assert "sk-secret555555" not in str(error_loaded[0][3])
    assert "RuntimeError" in str(error_loaded[0][3])

    fetch_calls: list[str] = []

    def skip_fetch(name: str | None) -> list[ModelInfo]:
        fetch_calls.append(str(name))
        return [ModelInfo(id="never")]

    cancelled_before = ModelListWorker(skip_fetch, "Skip", 5)
    cancelled_loaded: list[int] = []
    cancelled_before.signals.loaded.connect(lambda *_args: cancelled_loaded.append(1))
    cancelled_before.cancel()
    pool.start(cancelled_before)
    assert pool.waitForDone(3000) is True
    QtWidgets.QApplication.processEvents()
    assert fetch_calls == []
    assert cancelled_loaded == []

    started = threading.Event()
    release = threading.Event()

    def slow_fetch(_name: str | None) -> list[ModelInfo]:
        started.set()
        _wait_event(release)
        return [ModelInfo(id="late")]

    inflight = ModelListWorker(slow_fetch, "Slow", 6)
    inflight_loaded: list[int] = []
    inflight.signals.loaded.connect(lambda *_args: inflight_loaded.append(1))
    pool.start(inflight)
    _wait_event(started)
    inflight.cancel()
    release.set()
    assert pool.waitForDone(3000) is True
    QtWidgets.QApplication.processEvents()
    # 拉取过程中取消后不得再向主线程投递 loaded。
    assert inflight_loaded == []


def test_model_page_discards_queued_results_after_switch_and_close(qtbot: QtBot, home: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def list_secondary() -> list[ModelInfo]:
        started.set()
        _wait_event(release)
        return [ModelInfo(id="fresh-model", provider="secondary", name="Fresh")]

    primary = _FakeGateway("Primary", models=[ModelInfo(id="stale-model", provider="primary", name="Stale")])
    secondary = _FakeGateway("Secondary", list_handler=list_secondary)
    engine = AgentEngine(primary, gateway_name="Primary", home_dir=home)
    engine.add_gateway("Secondary", secondary)
    engine.init()
    page = ModelSettingsPage(engine, defer_load=True)
    qtbot.addWidget(page)
    try:
        # 主线程先等旧信号入队，切换网关后再交给 Qt 分发，单靠取消 worker 无法拦截。
        page.ensure_models_loaded()
        assert page._model_pool.waitForDone(3000)
        page.gateway_combo.setCurrentText("Secondary")
        _wait_event(started)
        QtWidgets.QApplication.processEvents()
        assert _tree_model_ids(page) == []
        assert page._active_worker is not None

        release.set()
        qtbot.waitUntil(lambda: _tree_model_ids(page) == ["fresh-model"], timeout=5000)
        assert page._active_worker is None

        # 关闭同样发生在旧结果已投递、主线程尚未消费的窗口。
        page.gateway_combo.setCurrentText("Primary")
        assert page._model_pool.waitForDone(3000)
        page.cleanup()
        QtWidgets.QApplication.processEvents()
        assert _tree_model_ids(page) == []
    finally:
        release.set()
        page.cleanup()
        page._model_pool.waitForDone(3000)
        page.close()
        engine.close()


def test_window_cleanup_and_delete_keep_other_session_intact(
    qtbot: QtBot, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()

    def handler(request: Request) -> Generator[Delta]:
        started.set()
        _wait_event(release)
        yield Delta(id="bye", content="收尾前片段", finish_reason=FinishReason.STOP)

    gateway = _FakeGateway(handler=handler)
    engine = _make_engine(home, gateway)
    window = MainWindow(engine)
    warnings: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text, *_args, **_kwargs: warnings.append(f"{title}:{text}"),
    )
    try:
        first_id = window.current_id
        window.new_agent_widget()
        second_id = window.current_id
        first = window.agent_widgets[first_id]
        second = window.agent_widgets[second_id]
        first.agent.rename("待删除会话")
        second.agent.rename("保留会话")
        first.agent.set_model(_MODEL_ID)
        second.agent.set_model(_MODEL_ID)

        window.switch_agent_widget(first_id)
        first.input_widget.setPlainText("运行中删除")
        first.send_message()
        _wait_event(started)
        window.delete_agent_widget(first_id)

        # 请求仍阻塞时删除必须明确失败，且不得误删另一会话。
        assert first_id in window.agent_widgets
        assert engine.get_session_meta(first_id) is not None
        assert len(warnings) == 1 and "删除失败" in warnings[0] and "正在执行" in warnings[0]
        assert first.agent.aborted
        assert engine.get_session_meta(second_id) is not None
        assert engine.export_session(second_id).name == "保留会话"

        release.set()
        qtbot.waitUntil(lambda: not first.is_busy, timeout=5000)
        window.delete_agent_widget(first_id)
        qtbot.waitUntil(lambda: first_id not in window.agent_widgets, timeout=5000)
        assert engine.get_session_meta(first_id) is None
        window.switch_agent_widget(second_id)
        assert window.current_id == second_id

        started.clear()
        release.clear()
        current = window.agent_widgets[window.current_id]
        current.input_widget.setPlainText("退出前仍在跑")
        current.send_message()
        _wait_event(started)
        assert not window.cleanup(wait_ms=0)
        assert current.agent.aborted and not window._engine_closed
        release.set()
        assert window.cleanup(wait_ms=3000)
        assert window._engine_closed
    finally:
        release.set()
        window.cleanup(wait_ms=3000)
        _destroy_view(window)
