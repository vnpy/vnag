from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, ProjectSource, Request, Response, Usage
from vnag.utility import use_home_dir

pytest.importorskip("PySide6.QtWebEngineWidgets")
pytest.importorskip("pytestqt")

from pytestqt.qtbot import QtBot

from vnag.gui.dialog.tool import ToolBrowserPage
from vnag.gui.qt import QtCore
from vnag.gui.setting import save_favorite_models, save_gateway_type
from vnag.gui.widget import AgentWidget
from vnag.gui.worker import StreamWorker

_MODEL_ID: str = "skill-model"
_GATEWAY_NAME: str = "SkillFake"


class _FakeGateway(BaseGateway):
    default_name: str = _GATEWAY_NAME

    def __init__(self) -> None:
        super().__init__()
        self.gateway_name: str = _GATEWAY_NAME
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        pytest.fail("离线用例不应走非流式 invoke")

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        yield Delta(id="skill-stream", content="完成回复")
        yield Delta(
            id="skill-stream",
            usage=Usage(input_tokens=4, output_tokens=2),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id=_MODEL_ID, provider="fake", name="Skill Model")]


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    home = tmp_path / "home"
    with use_home_dir(home):
        save_gateway_type(_GATEWAY_NAME)
        save_favorite_models([_MODEL_ID])
        yield home


@contextmanager
def _open_widget(
    home: Path, qtbot: QtBot, *, profile_name: str = "开发助手",
) -> Iterator[tuple[AgentWidget, _FakeGateway]]:
    gateway = _FakeGateway()
    with closing(AgentEngine(gateway, gateway_name=_GATEWAY_NAME, home_dir=home)) as engine:
        engine.init()
        profile = engine.get_profile(profile_name)
        if profile is None and profile_name == "纯对话":
            profile = Profile(name="纯对话", prompt="自定义纯对话", tools=[], use_skills=False)
            engine.add_profile(profile)
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        agent.set_model(_MODEL_ID)
        agent.rename("技能会话")

        widget = AgentWidget(engine, agent, lambda: None)
        try:
            qtbot.waitUntil(lambda: widget.model_combo.currentText() == _MODEL_ID, timeout=3000)
            yield widget, gateway
        finally:
            # 在关闭引擎前处理 Qt 延迟销毁，避免后台页面跨用例存活。
            widget.cleanup()
            widget.close()
            widget.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)


def test_busy_skill_invocation_keeps_draft_while_plain_steer_still_queues(
    qtbot: QtBot, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    steers: list[str] = []
    with _open_widget(home, qtbot) as (widget, _), monkeypatch.context() as patch:
        patch.setattr(
            widget.agent,
            "steer",
            lambda text, attachments=None: steers.append(text) or True,
        )
        patch.setattr(widget, "worker", StreamWorker(widget.agent, "running"))

        widget.input_widget.setPlainText("/ask-all 比较方案")
        widget.send_message()
        assert steers == []
        assert widget.input_widget.toPlainText() == "/ask-all 比较方案"
        assert "技能调用" in widget.tool_label.text()

        widget.input_widget.setPlainText("/Ask-All 大小写不同")
        widget.send_message()
        assert steers == ["/Ask-All 大小写不同"]
        assert widget.input_widget.toPlainText() == ""

        widget.input_widget.setPlainText("普通转向")
        widget.send_message()
        assert steers == ["/Ask-All 大小写不同", "普通转向"]
        assert widget.input_widget.toPlainText() == ""

        widget.input_widget.setPlainText("/compact")
        widget.send_message()
        assert steers == ["/Ask-All 大小写不同", "普通转向"]
        assert widget.input_widget.toPlainText() == "/compact"


def test_pending_project_instructions_keep_skill_draft(
    qtbot: QtBot, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _open_widget(home, qtbot) as (widget, gateway):
        widget.agent.session.project_source = ProjectSource(
            root=str(home),
            size=12,
            sha256="a" * 64,
        )
        monkeypatch.setattr(
            "vnag.gui.widget.configure_project_instructions",
            lambda *_args, **_kwargs: None,
        )
        widget.input_widget.setPlainText("/office 处理表格")
        widget.send_message()
        assert widget.worker is None
        assert not gateway.requests
        assert widget.input_widget.toPlainText() == "/office 处理表格"

        widget.agent.bind_project_instructions(None)
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy)
        assert len(gateway.requests) == 1
        assert "# 技能: office" in gateway.requests[0].messages[1].content


def test_direct_skill_invocation_respects_profile_case_and_host_commands(
    qtbot: QtBot, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    skill_dir = home / "skills" / "compact"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: compact\ndescription: 与宿主命令同名\n---\n\n同名技能正文不应被宿主命令路径加载。\n",
        encoding="utf-8",
    )

    with _open_widget(home, qtbot) as (widget, gateway):
        assert "ask-all" in widget.agent.get_user_skills()
        assert "compact" in widget.agent.get_user_skills()
        compacted: list[bool] = []
        monkeypatch.setattr(widget, "compact_context", lambda: compacted.append(True))
        widget.input_widget.setPlainText("/compact")
        widget.send_message()
        assert compacted == [True] and not gateway.requests

        widget.input_widget.setPlainText("/Ask-All 大小写不同")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        joined = gateway.requests[0].model_dump_json()
        assert "本轮用户点名的操作指南" not in joined
        assert "/Ask-All 大小写不同" in joined

        widget.input_widget.setPlainText("/compact 继续聊")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy, timeout=5000)
        assert len(gateway.requests) == 2
        joined = gateway.requests[1].model_dump_json()
        assert "本轮用户点名的操作指南" not in joined
        assert "同名技能正文不应被宿主命令路径加载" not in joined
        assert "/compact 继续聊" in joined

    with _open_widget(home, qtbot, profile_name="纯对话") as (closed_widget, closed_gateway):
        assert closed_widget.agent.get_user_skills() == {}
        closed_widget.input_widget.setPlainText("/ask-all 比较两个方案")
        closed_widget.send_message()
        qtbot.waitUntil(lambda: not closed_widget.is_busy, timeout=5000)
        joined = closed_gateway.requests[0].model_dump_json()
        assert "本轮用户点名的操作指南" not in joined
        assert "/ask-all 比较两个方案" in joined


def test_skill_completion_sends_original_text_and_attachment(
    qtbot: QtBot, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 旧名称内的空格不能把一次补全拆成另一个技能及其参数。
    directory = home / "skills"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text("---\nname: ask-all notes\ndescription: 旧版\n---\n笔记", encoding="utf-8")
    with _open_widget(home, qtbot) as (widget, gateway):
        monkeypatch.setattr(widget.input_widget, "hasFocus", lambda: True)
        widget.input_widget.setPlainText("/ask")
        cursor = widget.input_widget.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        widget.input_widget.setTextCursor(cursor)
        widget._update_input_completions()
        popup = widget.composer_widget.completion_popup
        assert popup.isVisible() and popup.count() == 1
        entry = popup.current_entry()
        assert entry is not None and entry.kind == "skill"
        widget._apply_completion_entry(entry)
        assert widget.input_widget.toPlainText() == "/ask-all "
        assert not popup.isVisible() and not gateway.requests

        note = home.parent / "brief.md"
        note.write_text("附件正文", encoding="utf-8")
        widget.add_attachment_paths([str(note)])
        widget.input_widget.insertPlainText("比较两个方案")
        widget.send_message()
        qtbot.waitUntil(lambda: not widget.is_busy)
        request, = gateway.requests
        assert request.messages[-1].content == "/ask-all 比较两个方案"
        assert [item.name for item in request.messages[-1].attachments] == ["brief.md"]
        assert "# 技能: ask-all" in request.messages[1].content
        assert "# 技能:" not in widget.agent.session.model_dump_json()


def test_tool_page_counts_manual_skills(qtbot: QtBot, home: Path) -> None:
    with closing(AgentEngine(_FakeGateway(), gateway_name=_GATEWAY_NAME, home_dir=home)) as engine:
        engine.init()
        page = ToolBrowserPage(engine)
        qtbot.addWidget(page)

        assert page.skill_status_label.text() == "技能目录已就绪"
        page.reload_skills()
        assert page.skill_status_label.text() == "已刷新 4 个技能"

        directory = home / "skills"
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            "---\nname: auto\ndescription: 后台技能\nuser-invocable: false\n---\n内容", encoding="utf-8",
        )
        page.reload_skills()
        assert "auto" not in engine.get_user_skills()
        assert page.skill_status_label.text() == "已刷新 5 个技能"
