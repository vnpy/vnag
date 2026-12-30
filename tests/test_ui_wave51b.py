from collections.abc import Generator
from contextlib import closing
import json
from pathlib import Path
import threading
from typing import Any

import pytest

PySide6 = pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6 import QtCore, QtWebEngineCore, QtWidgets  # noqa: E402

from vnag.agent import TaskAgent  # noqa: E402
from vnag.constant import FinishReason, Role  # noqa: E402
from vnag.engine import AgentEngine  # noqa: E402
from vnag.gateway import BaseGateway  # noqa: E402
from vnag.interaction import AskPayload  # noqa: E402
from vnag.object import (  # noqa: E402
    Delta,
    Message,
    ModelInfo,
    Request,
    Response,
    SessionMeta,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.gui.ask import AskDialogManager  # noqa: E402
from vnag.gui.factory import (  # noqa: E402
    create_gateway_by_type,
    register_configured_gateways,
    save_gateway_setting,
)
from vnag.gui.setting import save_favorite_models, save_gateway_type  # noqa: E402
from vnag.gui.widget import AgentWidget, HistoryPage, HistoryWidget  # noqa: E402
from vnag.gui.window import MainWindow  # noqa: E402
from vnag.gui.worker import StreamWorker  # noqa: E402
from vnag.utility import use_home_dir  # noqa: E402


class _FakeUiGateway(BaseGateway):
    default_name: str = "FakePrimary"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        name: str = "FakePrimary",
        models: list[ModelInfo] | None = None,
        handler: Any = None,
    ) -> None:
        super().__init__()
        self.gateway_name = name
        self._models: list[ModelInfo] = models or [
            ModelInfo(
                id="model-a",
                provider="fake",
                name="Model A",
                reasoning_efforts=["off", "low", "high"],
            )
        ]
        self._handler: Any = handler
        self.logs: list[str] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def write_log(self, msg: str) -> None:
        self.logs.append(msg)

    def invoke(self, request: Request) -> Response:
        return Response(
            id="ui-resp",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        if callable(self._handler):
            yield from self._handler(request)
            return
        yield Delta(id="ui-resp", content="你好")
        yield Delta(id="ui-resp", content="，世界")
        yield Delta(
            id="ui-resp",
            usage=Usage(input_tokens=10, output_tokens=5),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)


def test_ask_dialog_manager_serializes_cancels_and_guards_late_requests(
    qtbot: Any,
) -> None:
    parent = QtWidgets.QWidget()
    qtbot.addWidget(parent)
    manager = AskDialogManager(
        parent, get_session_meta=lambda sid: SessionMeta(id=sid, name="同名会话", profile="测试")
    )

    cancelled_flag: list[bool] = [False]
    handler_a = manager.create_handler("sess-a", is_cancelled=lambda: cancelled_flag[0])
    handler_b = manager.create_handler("sess-b")
    answers: dict[str, str] = {}

    t_a = threading.Thread(
        target=lambda: answers.__setitem__("a", handler_a(AskPayload("问题A")))
    )
    t_b = threading.Thread(
        target=lambda: answers.__setitem__(
            "b", handler_b(AskPayload("问题B", ["选项1", "选项2"], allow_other=True))
        )
    )
    t_a.start()
    t_b.start()

    # 第一个弹窗出现并确认
    qtbot.waitUntil(lambda: manager._active_dialog is not None, timeout=3000)
    first_dialog: QtWidgets.QInputDialog | None = manager._active_dialog
    assert first_dialog is not None
    first_q: str = first_dialog.labelText()
    first_title = first_dialog.windowTitle()
    first_fits = first_dialog.width() >= first_dialog.fontMetrics().horizontalAdvance(first_title)
    first_dialog.setTextValue("回答A" if first_q == "问题A" else "选项2")
    first_dialog.accept()

    # 第二个排队弹窗依次弹出并确认
    qtbot.waitUntil(
        lambda: manager._active_dialog is not None and manager._active_dialog is not first_dialog,
        timeout=3000,
    )
    second_dialog: QtWidgets.QInputDialog | None = manager._active_dialog
    assert second_dialog is not None
    second_q: str = second_dialog.labelText()
    second_title = second_dialog.windowTitle()
    second_fits = second_dialog.width() >= second_dialog.fontMetrics().horizontalAdvance(second_title)
    assert second_q != first_q
    second_dialog.setTextValue("回答A" if second_q == "问题A" else "选项2")
    second_dialog.accept()

    t_a.join(timeout=3.0)
    t_b.join(timeout=3.0)
    assert first_fits and second_fits
    assert "同名会话" in first_title and "同名会话" in second_title
    assert "sess-a" in (first_title if first_q == "问题A" else second_title)
    assert "sess-b" in (first_title if first_q == "问题B" else second_title)
    assert not t_a.is_alive()
    assert not t_b.is_alive()
    assert answers == {"a": "回答A", "b": "选项2"}

    # 本轮已取消后迟到的提问必须立刻返回空串，不得再弹窗挂起
    cancelled_flag[0] = True
    assert handler_a(AskPayload("迟到的提问")) == ""
    assert manager._active_dialog is None
    cancelled_flag[0] = False

    # cancel_session 立即关闭在途弹窗并唤醒对应线程
    cancelled_out: list[str] = []
    t_c = threading.Thread(
        target=lambda: cancelled_out.append(handler_a(AskPayload("待取消问题")))
    )
    t_c.start()
    qtbot.waitUntil(lambda: manager._active_dialog is not None, timeout=3000)
    manager.cancel_session("sess-a")
    t_c.join(timeout=3.0)
    assert not t_c.is_alive()
    assert cancelled_out == [""]

    # cancel_all 关闭管理器后，后续调用立刻返回空串不阻塞
    manager.cancel_all()
    assert handler_b(AskPayload("关闭后的提问")) == ""


def test_history_widget_multi_flush_incremental_deltas_and_strict_fork_guard(
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widget = HistoryWidget("测试助手")
    qtbot.addWidget(widget)
    widget.page_loaded = True

    executed_js: list[str] = []
    monkeypatch.setattr(widget.page(), "runJavaScript", lambda script: executed_js.append(script))

    widget.start_stream()
    widget.update_content("第一段")
    widget._flush_deltas()
    widget.update_content("第二段")
    widget._flush_deltas()
    widget.update_thinking("思考一")
    widget._flush_deltas()
    widget.update_content("第三段")
    widget.update_thinking("思考二")
    widget.update_usage(12, 8)
    full: str = widget.finish_stream(fork_prefix_len=5)

    assert full == "第一段第二段第三段"
    delta_scripts: list[str] = [s for s in executed_js if s.startswith("appendAssistantDelta(")]
    thinking_scripts: list[str] = [s for s in executed_js if s.startswith("appendThinkingDelta(")]
    finish_scripts: list[str] = [s for s in executed_js if s.startswith("finishAssistantMessage(")]

    # 至少 3 次独立增量发送，且每次严格只传新增片段（非累积全文）
    sent_content_deltas: list[str] = [
        json.loads(s.split(", ", 1)[1][:-1]) for s in delta_scripts
    ]
    sent_thinking_deltas: list[str] = [
        json.loads(s.split(", ", 1)[1][:-1]) for s in thinking_scripts
    ]
    assert sent_content_deltas == ["第一段", "第二段", "第三段"]
    assert sent_thinking_deltas == ["思考一", "\n\n思考二"]
    assert len(finish_scripts) == 1
    assert ", 12, 8, 5)" in finish_scripts[0]
    assert all("updateAssistantMessage(" not in s for s in executed_js)
    assert all("updateThinking(" not in s for s in executed_js)

    # 严格导航守卫：仅主框架用户点击合法 ASCII 正整数触发 fork_requested
    captured_forks: list[int] = []
    widget.fork_requested.connect(captured_forks.append)
    page: HistoryPage = widget.page()  # type: ignore[assignment]  # HistoryWidget 构造时固定绑定 HistoryPage
    link_click = QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
    other_nav = QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeOther

    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/7"), link_click, True) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/9"), link_click, False) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/11"), other_nav, True) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/bad"), link_click, True) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/0"), link_click, True) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("vnag://fork/12345678"), link_click, True) is False
    assert captured_forks == [7]

    widget.cleanup()


def test_history_widget_real_dom_finalize_markdown_consistency_and_no_raw_html(
    qtbot: Any,
) -> None:
    widget = HistoryWidget("渲染助手")
    qtbot.addWidget(widget)
    qtbot.waitUntil(lambda: widget.page_loaded, timeout=10000)

    # 分多帧发送含空行有序列表、后置引用链接与不可信原始 HTML 的 Markdown
    widget.start_stream()
    widget.update_content("1. 第一项 [文档][ref]\n\n")
    widget._flush_deltas()
    qtbot.wait(50)
    widget.update_content("2. 第二项 <img src=x onerror=\"window.__xss=1\">\n\n[ref]: https://example.com\n")
    widget._flush_deltas()
    widget.finish_stream(fork_prefix_len=3)

    probe_result: list[Any] = []
    js_probe: str = """
    JSON.stringify((() => {
        const msg = document.querySelector('#history .message.assistant:last-child');
        const content = msg ? msg.querySelector('.message-content') : null;
        const fork = msg ? msg.querySelector('.fork-button') : null;
        return {
            olCount: content ? content.querySelectorAll('ol').length : -1,
            linkHref: content && content.querySelector('a') ? content.querySelector('a').getAttribute('href') : '',
            imgCount: content ? content.querySelectorAll('img').length : -1,
            xssFired: Boolean(window.__xss),
            forkHref: fork ? fork.getAttribute('href') : '',
        };
    })())
    """
    widget.page().runJavaScript(js_probe, lambda res: probe_result.append(res))
    qtbot.waitUntil(lambda: len(probe_result) == 1, timeout=5000)

    raw_probe: Any = probe_result[0]
    result: dict[str, Any] = json.loads(raw_probe) if isinstance(raw_probe, str) else raw_probe
    assert result["olCount"] == 1
    assert result["linkHref"] == "https://example.com"
    assert result["imgCount"] == 0
    assert result["xssFired"] is False
    assert result["forkHref"] == "vnag://fork/3"

    widget.cleanup()


def _history_snapshot(qtbot: Any, history: HistoryWidget) -> dict[str, Any]:
    results: list[str] = []
    history.page().runJavaScript("""
        JSON.stringify({
            replies: document.querySelectorAll('#history .assistant').length,
            forks: document.querySelectorAll('#history .fork-button[href]').length,
            thoughts: [...document.querySelectorAll('.thinking-content')].map(el => el.textContent.trim()).filter(Boolean),
            tools: [...document.querySelectorAll('.message-content code')].map(el => el.textContent),
            text: document.querySelector('#history .assistant:last-child .message-content')?.textContent.trim()
        })
    """, results.append)
    qtbot.waitUntil(lambda: bool(results))
    return json.loads(results[0])


def test_empty_stream_removes_placeholder_and_keeps_previous_reply(qtbot: Any) -> None:
    history = HistoryWidget("测试")
    qtbot.addWidget(history)
    qtbot.waitUntil(lambda: history.page_loaded)
    history.append_message(Role.ASSISTANT, "上次回答", fork_prefix_len=3)
    history.append_message(Role.USER, "新问题")
    before = _history_snapshot(qtbot, history)
    history.start_stream()
    history.finish_stream(fork_prefix_len=4)
    assert _history_snapshot(qtbot, history) == before


@pytest.mark.parametrize("scenario", ["thinking", "tools", "interrupted", "between_waves"])
def test_live_and_reloaded_history_match(qtbot: Any, tmp_path: Path, scenario: str) -> None:
    with use_home_dir(tmp_path):
        engine = AgentEngine(_FakeUiGateway(), home_dir=tmp_path)
        engine.init()
        try:
            profile = engine.get_profile("聊天助手")
            assert profile is not None
            agent = engine.create_agent(profile)
            agent.messages.extend([Message(role=Role.SYSTEM), Message(role=Role.USER, content="查询")])
            widget = AgentWidget(engine, agent, lambda: None)
            qtbot.addWidget(widget)
            history = widget.history_widget
            qtbot.waitUntil(lambda: history.page_loaded)
            history.start_stream()
            if scenario == "thinking":
                history.update_thinking("部分思考")
                agent.messages.append(Message(role=Role.ASSISTANT, thinking="部分思考"))
            else:
                name = "--main--_ticket"
                calls = [ToolCall(id=key, name=name, arguments={}) for key in ("a", "b")]
                agent.messages.append(Message(role=Role.ASSISTANT, tool_calls=calls))
                results = [ToolResult(id=c.id, name=name, content="私有输出", is_error=c.id == "b") for c in calls]
                agent.messages.append(Message(role=Role.USER, tool_results=results))
                widget.on_tool_start(name)
                if scenario != "between_waves":
                    widget.on_tool_start(name)
                widget.on_tool_end(name, True)
                assert widget.tool_label.isHidden() == (scenario == "between_waves")
                if scenario == "tools":
                    widget.on_tool_end(name, False)
                    assert widget.tool_label.isHidden()
                else:
                    agent.abort_stream()
            widget.on_stream_finished()
            assert widget.tool_label.isHidden()
            live = _history_snapshot(qtbot, history)
            widget.display_history()
            assert _history_snapshot(qtbot, history) == live
            if scenario == "thinking":
                assert live["thoughts"] == ["部分思考"]
            else:
                assert live["tools"] == [name, name]
                assert "成功" in live["text"] and "失败" in live["text"]
                assert "私有输出" not in live["text"]
        finally:
            engine.close()


@pytest.mark.parametrize("call_id", ["", "repeated"], ids=["empty", "duplicate"])
def test_delegation_history_keeps_arguments_for_each_occurrence(
    qtbot: Any, tmp_path: Path, call_id: str,
) -> None:
    engine = AgentEngine(_FakeUiGateway(), home_dir=tmp_path)
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None
    agent = engine.create_agent(profile)
    arguments = [{"task": "分析"}, {"task": "修订", "agent": "agent_editor"}]
    agent.messages.extend([
        Message(role=Role.USER, content="检查"),
        Message(role=Role.ASSISTANT, tool_calls=[
            ToolCall(id=call_id, name="delegate", arguments=options) for options in arguments
        ]),
        Message(role=Role.USER, tool_results=[
            ToolResult(id=call_id, name="delegate", content="完成"),
            ToolResult(id=call_id, name="delegate", content="拒绝", is_error=True),
        ]),
    ])
    widget = AgentWidget(engine, agent, lambda: None)
    try:
        history = widget.history_widget
        qtbot.waitUntil(lambda: history.page_loaded)
        widget.display_history()
        captured: list[str] = []
        history.page().runJavaScript(
            "JSON.stringify([...document.querySelectorAll('pre.tool-arg-detail')].map(el => JSON.parse(el.textContent)))",
            captured.append,
        )
        qtbot.waitUntil(lambda: bool(captured))
        assert json.loads(captured[0]) == arguments
    finally:
        widget.close()
        widget.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)
        engine.close()


def test_stream_worker_title_order_error_isolation_and_queued_cancellation(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    call_count: int = 0

    def _ok_then_title(request: Request) -> Generator[Delta]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield Delta(id="s1", content="第一轮答复")
            yield Delta(id="s1", usage=Usage(input_tokens=5, output_tokens=3), finish_reason=FinishReason.STOP)
            return
        yield Delta(id="t1", content="自动标题")
        yield Delta(id="t1", finish_reason=FinishReason.STOP)

    engine = AgentEngine(_FakeUiGateway(handler=_ok_then_title), home_dir=tmp_path / "w1")
    engine.init()
    profile = engine.get_profile("聊天助手")
    assert profile is not None
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("model-a")

    events: list[str] = []
    worker = StreamWorker(agent, "你好")
    worker.signals.content.connect(lambda _: events.append("content"))
    worker.signals.usage.connect(lambda *_: events.append("usage"))
    worker.signals.title.connect(lambda t: events.append(f"title:{t}"))
    worker.signals.error.connect(lambda e: events.append(f"error:{e}"))
    worker.signals.finished.connect(lambda: events.append("finished"))

    worker.run()
    assert events == ["content", "usage", "title:自动标题", "finished"]
    engine.close()

    # 标题生成失败不得发射 error 覆盖成功回复
    call_count = 0

    def _ok_then_title_boom(request: Request) -> Generator[Delta]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            yield Delta(id="s2", content="正常回复")
            yield Delta(id="s2", finish_reason=FinishReason.STOP)
            return
        raise RuntimeError("title api down")

    engine2 = AgentEngine(_FakeUiGateway(handler=_ok_then_title_boom), home_dir=tmp_path / "w2")
    engine2.init()
    agent2: TaskAgent = engine2.create_agent(profile, save=False)
    agent2.set_model("model-a")

    events2: list[str] = []
    worker2 = StreamWorker(agent2, "你好")
    worker2.signals.error.connect(lambda e: events2.append(f"error:{e}"))
    worker2.signals.finished.connect(lambda: events2.append("finished"))
    worker2.run()
    assert events2 == ["finished"]
    engine2.close()

    # 排队中的 Worker 被 stop() 后不得发起任何网关调用
    queued_calls: list[Request] = []
    blocker_started = threading.Event()
    release_blocker = threading.Event()

    class _BlockRunnable(QtCore.QRunnable):
        def run(self) -> None:
            blocker_started.set()
            release_blocker.wait(timeout=3.0)

    def _counting_stream(request: Request) -> Generator[Delta]:
        queued_calls.append(request)
        yield Delta(id="never", content="should not run", finish_reason=FinishReason.STOP)

    engine3 = AgentEngine(_FakeUiGateway(handler=_counting_stream), home_dir=tmp_path / "w3")
    engine3.init()
    agent3: TaskAgent = engine3.create_agent(profile, save=False)
    agent3.set_model("model-a")

    pool = QtCore.QThreadPool()
    pool.setMaxThreadCount(1)
    finished_flag: list[bool] = []
    queued_worker = StreamWorker(agent3, "已取消任务")
    queued_worker.signals.finished.connect(lambda: finished_flag.append(True))

    pool.start(_BlockRunnable())
    assert blocker_started.wait(timeout=2.0)
    pool.start(queued_worker)
    queued_worker.stop()
    release_blocker.set()
    assert pool.waitForDone(3000) is True
    qtbot.waitUntil(lambda: finished_flag == [True], timeout=3000)
    assert queued_calls == []
    assert len(agent3.messages) == 1
    engine3.close()


def test_register_configured_gateways_resilience_ollama_and_require_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = tmp_path / "gw_home"
    with use_home_dir(home_dir):
        save_gateway_setting("DeepSeek", {"api_key": "sk-test", "base_url": "https://example.com"})
        save_gateway_setting("Ollama", {"host": "http://localhost:11434", "api_key": ""})
        save_gateway_setting("MiniMax", {"api_key": ""})
        save_gateway_setting("Anthropic", {"api_key": "sk-ant"})
        (home_dir / "connect_broken.json").write_text("{broken-json", encoding="utf-8")

        class _StubKeyGw(BaseGateway):
            default_name = "DeepSeek"
            default_setting = {"api_key": "", "base_url": ""}

            def init(self, setting: dict[str, Any]) -> bool:
                return bool(setting.get("api_key"))

            def invoke(self, request: Request) -> Response:
                raise NotImplementedError

            def stream(self, request: Request) -> Generator[Delta]:
                return iter(())

            def list_models(self) -> list[ModelInfo]:
                return []

        class _StubOllamaGw(_StubKeyGw):
            default_name = "Ollama"
            default_setting = {"host": "http://localhost:11434", "api_key": ""}

            def init(self, setting: dict[str, Any]) -> bool:
                return bool(setting.get("host"))

        class _StubMiniMax(_StubKeyGw):
            default_name = "MiniMax"

        def _fake_get_cls(name: str) -> type[BaseGateway]:
            if name == "DeepSeek":
                return _StubKeyGw
            if name == "Ollama":
                return _StubOllamaGw
            if name == "MiniMax":
                return _StubMiniMax
            raise ImportError("pip install vnag[anthropic]")

        monkeypatch.setattr("vnag.host.bootstrap.get_gateway_class", _fake_get_cls)
        engine = AgentEngine(_FakeUiGateway("OpenAI"), gateway_name="OpenAI", home_dir=home_dir)
        added: list[str] = register_configured_gateways(
            engine,
            gateway_types=["OpenAI", "Broken", "DeepSeek", "Ollama", "MiniMax", "Anthropic"],
        )

        # 损坏配置不阻断，本地免密 Ollama 正常注册，init=False 的 MiniMax 与缺 SDK 的 Anthropic 被跳过
        assert added == ["DeepSeek", "Ollama"]
        assert engine.list_gateways() == ["OpenAI", "DeepSeek", "Ollama"]

        # require_init=True 对 init 返回 False 的网关必须抛错（防热注册误报生效）
        with pytest.raises(ValueError, match="初始化未通过"):
            create_gateway_by_type("MiniMax", {"api_key": ""}, require_init=True)
        engine.close()


def test_main_window_lazy_v1_controls_prefix_fork_guards_and_cleanup(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = tmp_path / "ui_home"
    with use_home_dir(home_dir):
        save_gateway_type("Primary")
        save_favorite_models(["model-a", "model-b"])

        gw_primary = _FakeUiGateway(
            "Primary",
            models=[
                ModelInfo(
                    id="model-a",
                    provider="primary",
                    name="Model A",
                    reasoning_efforts=["off", "low", "high"],
                )
            ],
        )
        gw_secondary = _FakeUiGateway(
            "Secondary",
            models=[
                ModelInfo(
                    id="model-b",
                    provider="secondary",
                    name="Model B",
                    reasoning_efforts=["off", "medium", "max"],
                )
            ],
        )

        # 预置 3 个持久化历史会话（每个包含 2 轮共 5 条消息，便于测真前缀分叉）
        seed_engine = AgentEngine(gw_primary, gateway_name="Primary", home_dir=home_dir)
        seed_engine.init()
        profile = seed_engine.get_profile("聊天助手")
        assert profile is not None
        ids: list[str] = []
        for idx in range(3):
            ag = seed_engine.create_agent(profile, save=True)
            ag.rename(f"历史会话{idx + 1}")
            ag.set_model("model-a")
            ag.session.messages.extend([
                Message(role=Role.USER, content=f"第一轮问{idx + 1}"),
                Message(role=Role.ASSISTANT, content=f"第一轮答{idx + 1}"),
                Message(role=Role.USER, content=f"第二轮问{idx + 1}"),
                Message(role=Role.ASSISTANT, content=f"第二轮答{idx + 1}"),
            ])
            ag.save_session()
            ids.append(ag.id)
        seed_engine.close()

        engine = AgentEngine(gw_primary, gateway_name="Primary", home_dir=home_dir)
        engine.add_gateway("Secondary", gw_secondary)
        engine.init()

        window = MainWindow(engine)
        qtbot.addWidget(window)
        try:
            assert window.sidebar.session_count() == 3
            assert len(window.agent_widgets) == 1
            assert len(engine._agents) == 1
            newest_id: str = ids[-1]
            oldest_id: str = ids[0]
            assert window.current_id == newest_id

            active_widget: AgentWidget = window.agent_widgets[newest_id]
            assert active_widget.agent.ask_handler is not None

            # 1.0 UI 入口：多 Gateway 切换 -> 自动刷新模型与推理强度
            assert active_widget.gateway_combo.count() == 2
            active_widget.gateway_combo.setCurrentText("Secondary")
            assert active_widget.agent.gateway_name == "Secondary"
            qtbot.waitUntil(lambda: active_widget.model_combo.currentText() == "model-b", timeout=3000)

            # 1.0 UI 入口：会话级 reasoning_effort 切换
            max_idx: int = active_widget.effort_combo.findData("max", QtCore.Qt.ItemDataRole.UserRole)
            assert max_idx > 0
            active_widget.effort_combo.setCurrentIndex(max_idx)
            assert active_widget.agent.session.reasoning_effort == "max"
            active_widget.effort_combo.setCurrentIndex(0)
            assert active_widget.agent.session.reasoning_effort is None

            # 真前缀分叉：从 5 条消息中按第一轮结束前缀 message_count=3 分叉，断言第二轮不存在
            active_widget.history_widget.fork_requested.emit(3)
            assert window.current_id != newest_id
            forked_widget: AgentWidget = window.agent_widgets[window.current_id]
            assert forked_widget.agent.parent_id == newest_id
            assert len(forked_widget.agent.messages) == 3
            assert forked_widget.agent.messages[-1].content == "第一轮答3"
            assert all("第二轮" not in m.content for m in forked_widget.agent.messages)
            assert forked_widget.agent.gateway_name == "Secondary"

            # 流式期间守卫：禁止菜单分叉，且 load_favorite_models 延迟到流结束后刷新
            forked_widget.worker = StreamWorker(forked_widget.agent, "running")
            info_calls: list[str] = []
            monkeypatch.setattr(
                QtWidgets.QMessageBox,
                "information",
                lambda *args, **kwargs: info_calls.append(str(args[1])),
            )
            count_before_guard: int = len(engine.list_session_metas())
            window.fork_agent_widget(forked_widget.agent.id)
            assert len(engine.list_session_metas()) == count_before_guard
            assert info_calls == ["会话运行中"]

            forked_widget.load_favorite_models()
            assert forked_widget._pending_reload_models is True
            forked_widget.on_stream_finished()
            assert forked_widget._pending_reload_models is False

            # 直接删除从未物化的最旧历史会话
            monkeypatch.setattr(
                QtWidgets.QMessageBox,
                "question",
                lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Yes,
            )
            window.delete_agent_widget(oldest_id)
            assert oldest_id not in window.agent_widgets
            assert engine.get_session_meta(oldest_id) is None

            # 退出清理：即使配置保存抛 OSError，仍继续完成停止/取消/关闭；超时不强拆引擎且后续可补关
            monkeypatch.setattr(
                "vnag.gui.window.save_selected_profile",
                lambda _name: (_ for _ in ()).throw(OSError("readonly")),
            )
            call_order: list[str] = []
            orig_cancel_all = window.ask_manager.cancel_all
            orig_wait = window.thread_pool.waitForDone
            orig_close = engine.close
            wait_returns: list[bool] = [False, True]

            def _track_cancel() -> None:
                call_order.append("cancel_all")
                orig_cancel_all()

            def _track_wait(msecs: int = -1) -> bool:
                call_order.append("wait_pool")
                ret: bool = wait_returns.pop(0) if wait_returns else orig_wait(msecs)
                return ret

            def _track_close() -> None:
                call_order.append("engine_close")
                orig_close()

            monkeypatch.setattr(window.ask_manager, "cancel_all", _track_cancel)
            monkeypatch.setattr(window.thread_pool, "waitForDone", _track_wait)
            monkeypatch.setattr(engine, "close", _track_close)

            # 首次超时：完成 cancel_all 与 wait_pool，延迟 engine_close
            assert window.cleanup(wait_ms=10) is False
            assert call_order == ["cancel_all", "wait_pool"]

            # 再次调用且排空：补齐 engine_close，第三次幂等无重复关闭
            assert window.cleanup(wait_ms=1000) is True
            assert window.cleanup(wait_ms=1000) is True
            assert call_order == ["cancel_all", "wait_pool", "wait_pool", "engine_close"]
        finally:
            window.cleanup(wait_ms=500)

        with closing(AgentEngine(gw_primary, gateway_name="Primary", home_dir=home_dir)) as restored:
            restored.init()
            persisted_ids = {meta.id for meta, _ in restored.list_persisted_sessions()}
            assert persisted_ids == {ids[1], newest_id, forked_widget.agent.id}
            assert restored.export_session(forked_widget.agent.id).parent_id == newest_id


def test_gui_bootstrap_uses_one_user_database_for_two_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag import __main__ as desktop
    from vnag.gui import launcher
    from vnag.gui.setting import get_setting, set_setting
    from vnag.utility import get_active_home_dir
    from vnag.window import WindowEngine

    user = tmp_path / "user"
    monkeypatch.setattr(launcher, "get_default_home_dir", lambda: user)
    ids: list[str] = []

    def launch() -> None:
        assert get_active_home_dir() == user.resolve()
        assert get_setting("example", []) == ids
        with closing(WindowEngine(_FakeUiGateway(), home_dir=get_active_home_dir(), mcp_configs={})) as engine:
            engine.init()
            assert [meta.id for meta in engine.list_session_metas()] == ids
            profile = engine.get_profile("聊天助手")
            assert profile
            from vnag.policy import PathPolicy

            agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(Path.cwd(), home_dir=user))
            ids.append(agent.id)
            set_setting("example", ids)

    monkeypatch.setattr(launcher, "_run_gui", launch)
    for project in ("A", "B"):
        directory = tmp_path / project
        (directory / ".vnag").mkdir(parents=True)
        monkeypatch.chdir(directory)
        desktop.main()
        assert not list((directory / ".vnag").iterdir())

    assert (user / "sessions.db").is_file()
    assert len(ids) == 2


@pytest.mark.parametrize(("provider", "address"), [("Ollama", "host"), ("Bedrock", "region_name"), ("OpenAI", "base_url")])
def test_registered_gateway_type_in_settings(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, address: str,
) -> None:
    from unittest.mock import Mock

    from vnag import gateways
    from vnag.gui.dialog.gateway import GatewaySettingsPage
    from vnag.gui.factory import load_gateway_setting

    class _ExtraGateway(_FakeUiGateway):
        default_name = provider
        default_setting = {address: "", "api_key": ""}

    monkeypatch.setattr(gateways, "_REGISTERED_GATEWAYS", {})
    gateways.register_gateway("LocalDemo", _ExtraGateway)
    warn = Mock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warn)
    with use_home_dir(tmp_path), closing(AgentEngine(_FakeUiGateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        save_gateway_type("LocalDemo")
        save_gateway_setting("LocalDemo", {address: "offline", "api_key": "test" if provider == "OpenAI" else ""})
        page = GatewaySettingsPage(engine=engine)
        qtbot.addWidget(page)
        assert page.type_combo.currentText() == "LocalDemo"
        endpoint = page.setting_widgets["LocalDemo"][address]
        assert isinstance(endpoint, QtWidgets.QLineEdit) and endpoint.text() == "offline"

        if provider in {"Ollama", "OpenAI"}:
            endpoint.clear()
            assert not page.save_setting()
            assert "地址" in warn.call_args.args[-1]
            warn.reset_mock()

        endpoint.setText("other")
        assert page.save_setting()
        warn.assert_not_called()
        assert page.hot_registered_gateway == "LocalDemo"
        assert isinstance(engine.get_gateway("LocalDemo"), _ExtraGateway)
        assert load_gateway_setting("LocalDemo")[address] == "other"
        assert not load_gateway_setting(provider)
