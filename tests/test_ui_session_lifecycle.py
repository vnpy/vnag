from collections.abc import Generator, Iterator
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.agent import TaskAgent
from vnag.constant import AttachmentKind, Role
from vnag.gateway import BaseGateway
from vnag.object import Delta, Message, ModelInfo, Request, Response
from vnag.policy import PathPolicy
from vnag.utility import use_home_dir
from vnag.window import WindowEngine

pytest.importorskip("PySide6.QtWebEngineWidgets")
pytest.importorskip("pytestqt")

from pytestqt.qtbot import QtBot

from vnag.gui.chat import HistoryPage, resolve_safe_open_target
from vnag.gui.composer import AttachmentInputWidget
from vnag.gui.dialog import gateway as gateway_page
from vnag.gui.dialog.model import ModelSettingsPage
from vnag.gui.factory import load_gateway_setting, save_gateway_setting
from vnag.gui.qt import QtCore, QtGui, QtWebEngineCore, QtWidgets
from vnag.gui.setting import (
    load_gateway_type, load_settled_sessions, save_favorite_models, save_gateway_type,
    save_saved_projects, save_selected_project,
)
from vnag.gui.widget import AgentWidget
from vnag.gui.window import MainWindow


class _OfflineGateway(BaseGateway):
    default_name: str = "Offline"

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        pytest.fail("不应发起模型请求")

    def stream(self, request: Request) -> Generator[Delta]:
        pytest.fail("不应发起模型请求")

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="offline-model")]


def _create_session(engine: WindowEngine, project: Path, name: str) -> TaskAgent:
    profile = engine.get_profile("聊天助手")
    assert profile is not None
    agent = engine.create_agent(profile, save=True, path_policy=PathPolicy(project, home_dir=engine.home_dir))
    agent.session.cwd = str(project)
    agent.rename(name)
    return agent


def test_delete_confirmation_and_stale_revision_keep_session(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "runtime"
    with use_home_dir(home), closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        kept = _create_session(engine, project, "保留会话")
        target = _create_session(engine, project, "删除目标")
        window = MainWindow(engine)
        qtbot.addWidget(window)

        warning = Mock(return_value=QtWidgets.QMessageBox.StandardButton.Ok)
        confirmation = Mock(return_value=QtWidgets.QMessageBox.StandardButton.No)
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", warning)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", confirmation)
        try:
            window.switch_agent_widget(target.id)
            window.set_session_settled(target.id, True)
            original_widget = window.agent_widgets[target.id]
            window.delete_current_widget()
            assert window.current_id == target.id
            assert engine.export_session(target.id).name == "删除目标"
            assert load_settled_sessions() == [target.id]
            assert window.sidebar.session_count() == 2

            # 用第二个引擎提交真实 SQLite 修订，当前窗口仍持有原实例。
            with closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as external:
                external.init()
                updated = external.get_agent(target.id)
                assert updated is not None
                updated.rename("外部已更新")

            confirmation.return_value = QtWidgets.QMessageBox.StandardButton.Yes
            window.delete_current_widget()
            assert confirmation.call_count == 2
            assert "删除目标" in confirmation.call_args.args[2]
            assert warning.call_count == 1
            assert warning.call_args.args[1] == "删除失败"
            assert "请重新加载" in warning.call_args.args[2]
            assert engine.export_session(target.id).name == "外部已更新"
            assert engine.export_session(kept.id).name == "保留会话"
            assert window.current_id == target.id
            assert window.stacked_widget.currentWidget() is original_widget
            assert window.sidebar.session_count() == 2
            assert load_settled_sessions() == [target.id]
        finally:
            window.cleanup()
            window.close()


def test_unavailable_workspace_shows_read_only_history_and_guards_pages(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed_project = tmp_path / "removed"
    current_project = tmp_path / "current"
    removed_project.mkdir()
    current_project.mkdir()
    home = tmp_path / "runtime"

    with use_home_dir(home), closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        missing = _create_session(engine, removed_project, "已归档的项目")
        for number in range(55):
            missing.messages.extend([
                Message(role=Role.USER, content=f"归档问题 [{number}]"),
                Message(role=Role.ASSISTANT, content=f"归档回复 [{number}]"),
            ])
        missing.save_session()
        missing_id = missing.id
        assert engine.release_agent(missing_id, disable_save=True)
        removed_project.rmdir()
        current = _create_session(engine, current_project, "可执行会话")
        window = MainWindow(engine)
        qtbot.addWidget(window)
        assert window.current_id == current.id
        inspected: list[str] = []

        def inspect_archive(dialog: QtWidgets.QDialog) -> QtWidgets.QDialog.DialogCode:
            assert dialog.windowTitle() == "已归档的项目 · 只读"
            text, = dialog.findChildren(QtWidgets.QPlainTextEdit)
            assert text.isReadOnly()
            assert "归档回复 [54]" in text.toPlainText()
            assert "归档问题 [0]" not in text.toPlainText()
            older, newer = dialog.findChildren(QtWidgets.QPushButton)
            assert older.text() == "上一页" and newer.text() == "下一页"
            assert older.isEnabled() and not newer.isEnabled()

            older.click()
            assert "归档问题 [0]" in text.toPlainText()
            assert "归档回复 [54]" not in text.toPlainText()
            assert not older.isEnabled() and newer.isEnabled()
            newer.click()
            assert "归档回复 [54]" in text.toPlainText()

            # 已打开的归档页不能混用后续修订的分页正文。
            with closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as external:
                external.init()
                updated = external.get_agent(missing_id)
                assert updated is not None
                updated.rename("外部更新归档")

            older.click()
            assert "请重新加载" in text.toPlainText()
            assert not older.isEnabled() and not newer.isEnabled()
            inspected.append(dialog.windowTitle())
            return QtWidgets.QDialog.DialogCode.Rejected

        monkeypatch.setattr(QtWidgets.QDialog, "exec", inspect_archive)
        try:
            window.switch_agent_widget(missing_id)
            assert inspected == ["已归档的项目 · 只读"]
            assert window.current_id == current.id
            assert missing_id not in window.agent_widgets
            exported = engine.export_session(missing_id)
            assert exported.cwd == str(removed_project)
            assert exported.messages[1].content == "归档问题 [0]"
            assert exported.messages[-1].content == "归档回复 [54]"
        finally:
            window.cleanup()
            window.close()


def test_saved_connection_is_preserved_when_hot_registration_fails(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "runtime"
    with use_home_dir(home), closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        save_gateway_setting("OpenAI", {"base_url": "https://primary.invalid/v1", "api_key": "offline-only"})
        save_gateway_type("OpenAI")
        page = gateway_page.GatewaySettingsPage(engine=engine, set_primary_on_save=False)
        qtbot.addWidget(page)
        page.select_gateway("DeepSeek")
        key = page.setting_widgets["DeepSeek"]["api_key"]
        address = page.setting_widgets["DeepSeek"]["base_url"]
        assert isinstance(key, QtWidgets.QLineEdit)
        assert isinstance(address, QtWidgets.QLineEdit)
        key.setText("offline-dummy")
        address.setText("https://deepseek.invalid")
        factory = Mock(side_effect=[RuntimeError("初始化被拒绝"), _OfflineGateway()])
        monkeypatch.setattr(gateway_page, "create_gateway_by_type", factory)

        with qtbot.waitSignal(page.saved, timeout=1000):
            page.save_button.click()
        saved = load_gateway_setting("DeepSeek")
        assert saved["base_url"] == "https://deepseek.invalid"
        assert load_gateway_type() == "OpenAI"
        assert page.hot_registered_gateway == ""
        assert "初始化被拒绝" in page.hot_register_error
        assert not page.saved_needs_restart
        assert "DeepSeek" not in engine.list_gateways()

        # 重新打开页面后可直接使用持久化配置重试。
        reopened = gateway_page.GatewaySettingsPage(engine=engine, set_primary_on_save=False)
        qtbot.addWidget(reopened)
        reopened.select_gateway("DeepSeek")
        with qtbot.waitSignal(reopened.saved, timeout=1000):
            reopened.save_button.click()
        assert reopened.hot_registered_gateway == "DeepSeek"
        assert reopened.hot_register_error == ""
        assert engine.list_gateways() == ["Offline", "DeepSeek"]
        assert load_gateway_setting("DeepSeek") == saved
        assert load_gateway_type() == "OpenAI"
        factory.assert_called_with("DeepSeek", saved, require_init=True)


def test_deleting_current_sessions_rebinds_window_and_clears_settled_status(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "runtime"
    with use_home_dir(home), closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        save_saved_projects([str(project)])
        save_selected_project(str(project))
        first = _create_session(engine, project, "第一段会话")
        second = _create_session(engine, project, "第二段会话")
        window = MainWindow(engine)
        qtbot.addWidget(window)
        monkeypatch.setattr(
            QtWidgets.QMessageBox, "question", Mock(return_value=QtWidgets.QMessageBox.StandardButton.Yes),
        )
        try:
            window.switch_agent_widget(first.id)
            window.switch_agent_widget(second.id)
            window.set_session_settled(second.id, True)
            assert load_settled_sessions() == [second.id]

            window.delete_current_widget()
            assert window.current_id == first.id
            assert window.stacked_widget.currentWidget() is window.agent_widgets[first.id]
            assert window.stacked_widget.count() == 1
            assert engine.get_session_meta(second.id) is None
            assert load_settled_sessions() == []
            window.navigate_back()
            assert window.current_id == first.id

            window.delete_current_widget()
            replacement = window.current_id
            assert replacement and replacement not in {first.id, second.id}
            assert engine.export_session(replacement).cwd == str(project)
            assert engine.get_session_meta(first.id) is None
            assert set(window.agent_widgets) == {replacement}
            assert window.sidebar.session_count() == 1
        finally:
            window.cleanup()
            window.close()


@pytest.fixture
def session_widget(qapp: QtWidgets.QApplication, tmp_path: Path) -> Iterator[AgentWidget]:
    project = tmp_path / "项目"
    project.mkdir()
    home = tmp_path / "runtime"
    with use_home_dir(home), closing(WindowEngine(_OfflineGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        agent = _create_session(engine, project, "输入测试")
        widget = AgentWidget(engine, agent, lambda: None)
        try:
            yield widget
        finally:
            # 先销毁视图，避免 WebEngine 默认配置在延迟删除事件之前退出。
            widget.close()
            widget.deleteLater()
            qapp.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)


def test_drop_and_paste_keep_only_local_files_and_reindex_preview(session_widget: AgentWidget) -> None:
    widget = session_widget
    editor = widget.input_widget
    root = Path(widget.agent.session.cwd)
    note = root / "说明 1.txt"
    note.write_text("合成文本", encoding="utf-8")
    picture = root / "图.png"
    image = QtGui.QImage(3, 2, QtGui.QImage.Format.Format_RGB32)
    image.fill(QtCore.Qt.GlobalColor.red)
    assert image.save(str(picture))

    # 同一次拖放可能同时声明 URL、文本和图片，优先使用可用的本地文件。
    data = QtCore.QMimeData()
    data.setUrls([
        QtCore.QUrl.fromLocalFile(str(note)), QtCore.QUrl("https://example.invalid/online.png"),
        QtCore.QUrl.fromLocalFile(str(root)), QtCore.QUrl.fromLocalFile(str(root / "不存在.txt")),
        QtCore.QUrl.fromLocalFile(str(picture)), QtCore.QUrl.fromLocalFile(str(note)),
    ])
    data.setText("文件描述")
    data.setImageData(image)
    action = QtCore.Qt.DropAction.CopyAction
    button = QtCore.Qt.MouseButton.LeftButton
    modifiers = QtCore.Qt.KeyboardModifier.NoModifier
    point = QtCore.QPoint(2, 2)
    enter = QtGui.QDragEnterEvent(point, action, data, button, modifiers)
    move = QtGui.QDragMoveEvent(point, action, data, button, modifiers)
    drop = QtGui.QDropEvent(QtCore.QPointF(point), action, data, button, modifiers)
    editor.dragEnterEvent(enter)
    editor.dragMoveEvent(move)
    editor.dropEvent(drop)
    assert enter.isAccepted() and move.isAccepted() and drop.isAccepted()
    assert [a.name for a in widget.pending_attachments] == [note.name, picture.name]

    # 粘贴必须补回已移除的图片，同时避免重复添加现有文档。
    widget.remove_attachment(1)
    assert [a.name for a in widget.pending_attachments] == [note.name]
    assert editor.canInsertFromMimeData(data)
    editor.insertFromMimeData(data)
    assert editor.toPlainText() == ""
    assert [(a.kind, Path(a.path)) for a in widget.pending_attachments] == [
        (AttachmentKind.FILE, note), (AttachmentKind.IMAGE, picture),
    ]
    assert not (widget.engine.home_dir / "pasted_attachments").exists()
    preview = widget.attachment_preview_widget
    assert not preview.isHidden() and widget.send_button.property("empty") is False
    # 删除首项后，原第二项的移除按钮必须使用刷新后的下标。
    for remaining in [[picture.name], []]:
        item = preview.content_layout.itemAt(0)
        assert item is not None
        chip = item.widget()
        assert chip is not None
        remove = chip.findChild(QtWidgets.QToolButton, "attachmentRemoveButton")
        assert remove is not None
        remove.click()
        assert [a.name for a in widget.pending_attachments] == remaining
    assert preview.isHidden() and widget.send_button.property("empty") is True
    assert note.is_file() and picture.is_file()


@pytest.mark.parametrize("as_pixmap", [False, True])
def test_pasted_image_round_trips_in_session_home(qtbot: QtBot, tmp_path: Path, as_pixmap: bool) -> None:
    editor = AttachmentInputWidget()
    qtbot.addWidget(editor)
    image = QtGui.QImage(3, 2, QtGui.QImage.Format.Format_ARGB32)
    image.fill(QtGui.QColor(32, 96, 128, 180))
    data = QtCore.QMimeData()
    data.setImageData(QtGui.QPixmap.fromImage(image) if as_pixmap else image)
    data.setText("图片说明")
    added: list[list[str]] = []
    editor.attachment_paths_added.connect(added.append)
    with use_home_dir(tmp_path):
        assert editor.canInsertFromMimeData(data)
        editor.insertFromMimeData(data)
    (filename,), = added
    path = Path(filename)
    assert path.parent == tmp_path / "pasted_attachments" and path.suffix == ".png"
    restored = QtGui.QImage(filename)
    assert restored.size() == image.size()
    assert restored.pixelColor(0, 0).alpha() == 180
    assert editor.toPlainText() == ""


@pytest.mark.parametrize("source", ["text", "empty-image", "write-failed"])
def test_plain_text_paste_with_or_without_unusable_image(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    editor = AttachmentInputWidget()
    qtbot.addWidget(editor)
    data = QtCore.QMimeData()
    data.setText("保留普通文本")
    if source == "empty-image":
        data.setImageData(QtGui.QImage())
    elif source == "write-failed":
        image = QtGui.QImage(1, 1, QtGui.QImage.Format.Format_RGB32)
        image.fill(QtCore.Qt.GlobalColor.blue)
        data.setImageData(image)
        save = Mock(return_value=False)
        monkeypatch.setattr(QtGui.QImage, "save", save)
    added: list[list[str]] = []
    editor.attachment_paths_added.connect(added.append)
    with use_home_dir(tmp_path):
        assert editor.canInsertFromMimeData(data)
        editor.insertFromMimeData(data)
    if source == "write-failed":
        save.assert_called_once()
    assert not added and editor.toPlainText() == "保留普通文本"
    assert not list(tmp_path.rglob("*.png"))


def test_completion_navigation_and_local_command_do_not_send_a_chat_turn(
    qtbot: QtBot, session_widget: AgentWidget,
) -> None:
    widget = session_widget
    folder = Path(widget.agent.session.cwd) / "docs"
    folder.mkdir()
    for filename in ("one.md", "two.md"):
        (folder / filename).write_text("资料", encoding="utf-8")

    save_favorite_models(["offline-model"])
    widget.load_favorite_models()
    assert widget.model_combo.currentText() == "offline-model"
    widget.show()
    widget.activateWindow()
    editor = widget.input_widget
    editor.setFocus()
    qtbot.waitUntil(editor.hasFocus, timeout=3000)
    popup = widget.composer_widget.completion_popup
    sent: list[str] = []
    widget.message_sending.connect(sent.append)
    editor.insertPlainText("请看 @do")
    assert popup.isVisible() and popup.count() == 1
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Tab)
    assert editor.toPlainText() == "请看 @docs/"
    assert popup.isVisible() and popup.count() == 2
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Up)
    assert popup.currentRow() == 1
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Down)
    assert popup.currentRow() == 0
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)
    assert editor.toPlainText() == "请看 @docs/one.md " and not popup.isVisible()
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return, modifier=QtCore.Qt.KeyboardModifier.ShiftModifier)
    assert editor.toPlainText().endswith("one.md \n")

    editor.clear()
    editor.insertPlainText("/new")
    assert popup.isVisible()
    qtbot.keyClick(editor, QtCore.Qt.Key.Key_Escape)
    assert editor.toPlainText() == "/new" and not popup.isVisible()
    with qtbot.waitSignal(widget.new_session_requested, timeout=1000):
        qtbot.keyClick(editor, QtCore.Qt.Key.Key_Return)
    assert not editor.toPlainText()
    assert not sent and not widget.is_busy


def test_model_menu_changes_and_restores_persisted_route(session_widget: AgentWidget) -> None:
    widget = session_widget
    composer = widget.composer_widget
    requests: list[str] = []
    widget.settings_requested.connect(requests.append)
    menu = composer.build_model_menu()
    configure, = [action for action in menu.actions() if action.text().startswith("配置常用模型")]
    configure.trigger()
    assert requests == ["model"]

    widget.engine.add_gateway("Backup", _OfflineGateway())
    save_favorite_models(["offline-model"])
    widget.refresh_gateways()
    widget.load_favorite_models()

    def select_gateway(name: str) -> None:
        menu = composer.build_model_menu()
        services, = menu.findChildren(QtWidgets.QMenu)
        current, = [action.text() for action in services.actions() if action.isChecked()]
        assert current == widget.gateway_combo.currentText()
        target, = [action for action in services.actions() if action.text() == name]
        target.trigger()
        assert widget.gateway_combo.currentText() == name
        assert name in composer.model_trigger_button.toolTip()

    select_gateway("Backup")
    saved = widget.engine.export_session(widget.agent.id)
    assert (saved.gateway_name, saved.model) == ("Backup", "offline-model")
    select_gateway(widget.engine.default_gateway_name)
    restored = widget.engine.export_session(widget.agent.id)
    assert (restored.gateway_name, restored.model) == ("", "offline-model")
    assert restored.history_epoch == saved.history_epoch + 1


def test_history_click_routes_only_allowed_targets(
    session_widget: AgentWidget, monkeypatch: pytest.MonkeyPatch,
) -> None:
    widget = session_widget
    root = Path(widget.agent.session.cwd)
    document = root / "说明 文件.md"
    script = root / "示例.py"
    document.touch()
    script.touch()
    page = widget.history_widget.page()
    assert isinstance(page, HistoryPage)
    click = QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
    opened = Mock(return_value=True)
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", opened)

    for target in ("vnag://open", "vnag://open?p=lost.md", "vnag://other", document.as_uri()):
        assert not page.acceptNavigationRequest(target, click, True)
    assert "无法打开" in widget.tool_label.text()
    link = "vnag://open?p=说明%20文件.md%23L10-L14"
    assert not page.acceptNavigationRequest(link, click, False)
    opened.assert_not_called()
    assert not page.acceptNavigationRequest(link, click, True)
    opened.assert_called_once_with(QtCore.QUrl.fromLocalFile(str(document)))
    opened.reset_mock()
    assert not page.acceptNavigationRequest("vnag://open/示例.py", click, True)
    opened.assert_called_once_with(QtCore.QUrl.fromLocalFile(str(root)))
    assert "脚本所在目录" in widget.tool_label.text()
    opened.reset_mock()
    external = QtCore.QUrl("https://example.invalid/guide")
    assert not page.acceptNavigationRequest(external, click, True)
    opened.assert_called_once_with(external)


def test_open_target_uses_workspace_when_policy_is_absent(tmp_path: Path) -> None:
    project = tmp_path / "项目"
    project.mkdir()
    document = project / "notes.md"
    document.touch()
    outside = tmp_path / "外部.txt"
    outside.touch()
    for path in ("", "#L3", "missing.md", str(outside), "../外部.txt"):
        assert resolve_safe_open_target(path, path_policy=None, workspace_cwd=project) == (None, False)
    assert resolve_safe_open_target(document.as_uri(), path_policy=None, workspace_cwd=project) == (document, False)
    assert resolve_safe_open_target("notes.md", path_policy=None, workspace_cwd=None) == (None, False)


class _ConcurrentModelGateway(_OfflineGateway):
    default_name: str = "Primary"

    def __init__(self, first: tuple[str, ...] | Exception, second: tuple[str, ...]) -> None:
        self.started = [Event(), Event()]
        self.release = [Event(), Event()]
        self.results = iter(enumerate((first, second)))

    def list_models(self) -> list[ModelInfo]:
        index, result = next(self.results)
        self.started[index].set()
        assert self.release[index].wait(10.0)
        if isinstance(result, Exception):
            raise result
        return [ModelInfo(id=model_id) for model_id in result]


@pytest.mark.parametrize("first_result", [("current",), (), RuntimeError("offline")], ids=["ok", "empty", "error"])
def test_concurrent_cold_sessions_share_first_available_models(
    qtbot: QtBot, tmp_path: Path, first_result: tuple[str, ...] | Exception,
) -> None:
    first_ok = first_result == ("current",)
    gateway = _ConcurrentModelGateway(first_result, ("other",) if first_ok else ("current",))
    home = tmp_path / "runtime"
    with use_home_dir(home), closing(WindowEngine(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        engine.add_gateway("Backup", _OfflineGateway())
        save_gateway_type("Primary")
        save_favorite_models(["current", "other"])
        widgets: list[AgentWidget] = []
        try:
            for index, ready in enumerate(gateway.started):
                agent = _create_session(engine, tmp_path, f"会话 {index}")
                agent.set_model("current")
                widgets.append(AgentWidget(engine, agent, lambda: None))
                assert ready.wait(5.0)

            gateway.release[0].set()
            qtbot.waitUntil(lambda: widgets[0]._model_worker is None, timeout=5000)
            assert widgets[0].gateway_route_unconfirmed is (not first_ok)
            assert widgets[0].model_combo.currentText() == ("current" if first_ok else "")

            gateway.release[1].set()
            qtbot.waitUntil(lambda: widgets[1]._model_worker is None, timeout=5000)
            for widget in widgets:
                assert widget.model_combo.currentText() == "current"
                assert not widget.gateway_route_unconfirmed
                assert engine.export_session(widget.agent.id).model == "current"
        finally:
            for event in gateway.release:
                event.set()
            for widget in widgets:
                widget.close()


@pytest.mark.parametrize("latest_ids", [("current", "alternate"), ()], ids=["updated-list", "empty-list"])
@pytest.mark.parametrize("order", ["late-chat", "early-chat", "chat-during-refresh"])
def test_chat_uses_latest_models_after_settings_refresh(
    qtbot: QtBot, tmp_path: Path, latest_ids: tuple[str, ...], order: str,
) -> None:
    home = tmp_path / "runtime"
    refresh_first = order == "chat-during-refresh"
    stale_ids = ("retired",)
    replies = (latest_ids, stale_ids) if refresh_first else (stale_ids, latest_ids)
    gateway = _ConcurrentModelGateway(*replies)
    with use_home_dir(home), closing(WindowEngine(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        engine.add_gateway("Backup", _OfflineGateway())
        engine.list_models("Backup")
        save_gateway_type("Primary")
        save_favorite_models(["retired", "current", "alternate", "offline-model"])
        agent = _create_session(engine, tmp_path, "异步模型刷新")
        agent.set_model("current")
        settings = ModelSettingsPage(engine, defer_load=True)
        settings.gateway_combo.setCurrentText("Primary")
        widget: AgentWidget | None = None
        try:
            if refresh_first:
                settings.request_models_async(refresh=True)
                assert gateway.started[0].wait(5.0)
            widget = AgentWidget(engine, agent, lambda: None)
            assert widget.awaiting_gateway_models
            if not refresh_first:
                assert gateway.started[0].wait(5.0)
                settings.request_models_async(refresh=True)
            assert gateway.started[1].wait(5.0)

            # 若旧查询在刷新中途返回，不能先把已过期的模型写入会话。
            if order == "early-chat":
                gateway.release[0].set()
                qtbot.waitUntil(lambda: widget._model_worker is None, timeout=5000)
                assert widget.gateway_route_unconfirmed
                assert engine.export_session(agent.id).model == "current"

            gateway.release[0 if refresh_first else 1].set()
            qtbot.waitUntil(lambda: settings._active_worker is None, timeout=5000)
            if not latest_ids:
                assert settings.tree_widget.topLevelItem(0).text(1).startswith("未获取到可用模型")
            assert tuple(model.id for model in engine.get_cached_models() or []) == latest_ids

            gateway.release[1 if refresh_first else 0].set()
            qtbot.waitUntil(lambda: widget._model_worker is None, timeout=5000)
            assert tuple(model.id for model in engine.get_cached_models() or []) == latest_ids
            assert tuple(widget.model_combo.itemText(i) for i in range(widget.model_combo.count())) == latest_ids
            assert widget.gateway_route_unconfirmed is (not latest_ids)
            assert agent.model == engine.export_session(agent.id).model == "current"

            if latest_ids:
                widget.model_combo.setCurrentText("alternate")
                assert engine.export_session(agent.id).model == "alternate"
            else:
                widget.gateway_combo.setCurrentText("Backup")
                assert engine.export_session(agent.id).model == "offline-model"
            assert not widget.gateway_route_unconfirmed
        finally:
            for event in gateway.release:
                event.set()
            settings.close()
            if widget is not None:
                widget.close()


def test_agent_widget_async_model_loading_nonblocking_and_guards(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from vnag.gui.dialog import project as project_dialog

    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("项目规范内容", encoding="utf-8")
    home = tmp_path / "runtime"
    main_tid: int = threading.get_ident()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    caller_tids: list[int] = []

    class _SlowGateway(_OfflineGateway):
        default_name: str = "SlowPrimary"

        def list_models(self) -> list[ModelInfo]:
            caller_tids.append(threading.get_ident())
            started.set()
            assert release.wait(5.0)
            try:
                return [
                    ModelInfo(
                        id="slow-model",
                        provider="slow",
                        reasoning_efforts=["off", "low", "max"],
                    )
                ]
            finally:
                finished.set()

    class _SlowSecondaryGateway(_OfflineGateway):
        default_name: str = "SlowSecondary"

        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()

        def list_models(self) -> list[ModelInfo]:
            self.started.set()
            assert self.release.wait(5.0)
            return [ModelInfo(id="sec-model", provider="slow")]

    secondary_gw = _SlowSecondaryGateway()
    with use_home_dir(home), closing(WindowEngine(_SlowGateway(), home_dir=home, mcp_configs={})) as engine:
        engine.init()
        save_gateway_type("SlowPrimary")
        save_favorite_models(["slow-model", "sec-model"])
        agent = _create_session(engine, project, "异步加载测试")
        widget = AgentWidget(engine, agent, lambda: None)
        try:
            # 1. 网关阻塞时构造必须立即返回，且后台工作线程在非主线程发起查询
            assert started.wait(3.0)
            assert widget._model_worker is not None
            assert widget.model_combo.currentText() == "slow-model"
            # _resolve_model_efforts 严格零网络，不额外触发 list_models
            assert len(caller_tids) == 1
            _ = widget._resolve_model_efforts("slow-model")
            assert len(caller_tids) == 1

            # 2. 放行后台查询后更新到完整在线推理档位（默认 medium/high 消失），且调用在工作线程
            release.set()
            qtbot.waitUntil(lambda: widget._model_worker is None, timeout=3000)
            assert caller_tids == [caller_tids[0]] and caller_tids[0] != main_tid
            efforts = [
                widget.effort_combo.itemData(i, QtCore.Qt.ItemDataRole.UserRole)
                for i in range(widget.effort_combo.count())
            ]
            assert efforts == [None, "off", "low", "max"]

            # 3. 缓存命中路径同步返回，零后台任务与零二次查询
            widget.load_favorite_models()
            assert widget._model_worker is None
            assert len(caller_tids) == 1

            # 4. 过期代次与跨网关回包必须被丢弃，不覆盖当前下拉选项
            widget._on_favorite_models_loaded(0, "", [], "")
            widget._on_favorite_models_loaded(widget._model_load_generation, "OtherGW", [], "")
            assert widget.model_combo.currentText() == "slow-model"

            # 5. 跨网关冷缓存切换期间禁止用旧模型发送、分叉、压缩或配置项目指令，保留草稿，待后台回包后恢复
            # 先写入一条对话确保切换前分叉/压缩按钮真实可用，避免禁用断言出现伪覆盖
            agent.session.messages.append(Message(role=Role.USER, content="已有对话"))
            agent.save_session()
            widget.update_buttons()
            assert widget.fork_button.isEnabled() is True
            assert widget.compact_button.isEnabled() is True

            engine.add_gateway("SlowSecondary", secondary_gw)
            widget.refresh_gateways()
            widget.gateway_combo.setCurrentText("SlowSecondary")
            assert secondary_gw.started.wait(3.0)
            assert widget._awaiting_gateway_models is True
            assert widget.awaiting_gateway_models is True
            assert widget.fork_button.isEnabled() is False
            assert widget.compact_button.isEnabled() is False

            fork_signals: list[tuple[str, int]] = []
            widget.fork_requested.connect(lambda sid, prefix: fork_signals.append((sid, prefix)))
            widget._on_fork_button_clicked()
            widget._on_history_fork_requested(1)
            widget.compact_context()
            widget._configure_project_instructions()
            assert fork_signals == []
            assert widget.compact_worker is None
            assert "正在加载目标服务的可用模型" in widget.tool_label.text()

            widget.input_widget.setPlainText("跨网关等待草稿")
            widget.send_message()
            assert widget.worker is None
            assert widget.input_widget.toPlainText() == "跨网关等待草稿"
            assert "正在加载目标服务的可用模型" in widget.tool_label.text()

            # 模拟冷加载期间应用重启恢复：已有旧模型但多网关冷缓存仍必须启用发送/分叉守卫
            restarted_widget = AgentWidget(engine, agent, lambda: None)
            try:
                assert restarted_widget.awaiting_gateway_models is True
                assert restarted_widget.model_combo.currentText() == ""
                assert restarted_widget.fork_button.isEnabled() is False
                restarted_widget.input_widget.setPlainText("重启抢发草稿")
                restarted_widget.send_message()
                assert restarted_widget.worker is None
                assert restarted_widget.input_widget.toPlainText() == "重启抢发草稿"
                assert "正在加载目标服务的可用模型" in restarted_widget.tool_label.text()
            finally:
                restarted_widget.cleanup()
                restarted_widget.close()
                restarted_widget.deleteLater()
                QtCore.QCoreApplication.sendPostedEvents(restarted_widget, QtCore.QEvent.Type.DeferredDelete)

            secondary_gw.release.set()
            qtbot.waitUntil(lambda: widget._model_worker is None, timeout=3000)
            assert widget._awaiting_gateway_models is False
            assert widget.awaiting_gateway_models is False
            assert widget.gateway_route_unconfirmed is False
            assert widget.model_combo.currentText() == "sec-model"
            assert widget.fork_button.isEnabled() is True
            assert widget.compact_button.isEnabled() is True

            # 5b. 切至空模型列表网关后，等待标记解除但路由仍未确认：压缩/分叉/项目指令保持拦截，切回已缓存网关即恢复
            class _EmptyModelsGateway(_OfflineGateway):
                default_name: str = "EmptyGW"

                def list_models(self) -> list[ModelInfo]:
                    return []

            engine.add_gateway("EmptyGW", _EmptyModelsGateway())
            widget.refresh_gateways()
            widget.gateway_combo.setCurrentText("EmptyGW")
            qtbot.waitUntil(lambda: widget._model_worker is None, timeout=3000)
            assert widget.awaiting_gateway_models is False
            assert widget.gateway_route_unconfirmed is True
            assert widget.model_combo.currentText() == ""
            assert widget.fork_button.isEnabled() is False
            assert widget.compact_button.isEnabled() is False
            widget.compact_context()
            widget._on_fork_button_clicked()
            widget._configure_project_instructions()
            assert widget.compact_worker is None
            assert fork_signals == []
            assert "暂无可用模型" in widget.tool_label.text()

            # 快速切回已缓存的 SlowSecondary，路由立即确认且按钮恢复
            widget.gateway_combo.setCurrentText("SlowSecondary")
            assert widget.awaiting_gateway_models is False
            assert widget.gateway_route_unconfirmed is False
            assert widget.model_combo.currentText() == "sec-model"
            assert widget.fork_button.isEnabled() is True
            assert widget.compact_button.isEnabled() is True

            # 5c. 验证 MainWindow.fork_agent_widget 拦截等待中活跃会话与未物化冷缓存侧栏会话
            from vnag.gui.window import MainWindow

            second_agent = _create_session(engine, project, "侧栏未物化会话")
            second_agent.set_gateway("SlowSecondary")
            second_agent.session.messages.append(Message(role=Role.USER, content="历史消息"))
            second_agent.save_session()

            window = MainWindow(engine)
            info_mock = Mock(return_value=QtWidgets.QMessageBox.StandardButton.Ok)
            monkeypatch.setattr(QtWidgets.QMessageBox, "information", info_mock)
            try:
                # 打开的会话是最近更新的 second_agent；先测未物化会话 agent.id 在冷缓存下被物化并拦截
                secondary_gw.started.clear()
                secondary_gw.release.clear()
                engine._models_by_gateway.clear()
                assert agent.id not in window.agent_widgets
                before_metas = {m.id for m in engine.list_session_metas()}
                window.fork_agent_widget(agent.id)
                assert agent.id in window.agent_widgets
                assert {m.id for m in engine.list_session_metas()} == before_metas
                assert info_mock.call_count == 1
                assert "模型加载中" in info_mock.call_args.args[1]

                # 已物化会话处于 awaiting_gateway_models 期间再次分叉同样拦截
                active_w = window.agent_widgets[agent.id]
                assert secondary_gw.started.wait(3.0)
                assert active_w.awaiting_gateway_models is True
                window.fork_agent_widget(agent.id)
                assert {m.id for m in engine.list_session_metas()} == before_metas
                assert info_mock.call_count == 2
                assert "模型加载中" in info_mock.call_args.args[1]
            finally:
                secondary_gw.release.set()
                window.close()
                window.deleteLater()
                QtCore.QCoreApplication.sendPostedEvents(window, QtCore.QEvent.Type.DeferredDelete)

            # 6. 项目指令确认弹窗期间到达的异步模型列表必须延后，且弹窗内若路由被外部改写则拒绝绑定
            def _simulate_modal_race(_parent: QtWidgets.QWidget, target_agent: TaskAgent) -> None:
                # 确认弹窗打开时模拟异步模型回包到达：必须只置 _pending_reload_models，不篡改当前模型
                widget._on_favorite_models_loaded(
                    widget._model_load_generation,
                    target_agent.gateway_name or "",
                    [ModelInfo(id="slow-model", provider="slow")],
                    "",
                )
                assert widget._pending_reload_models is True
                assert target_agent.model == "sec-model"

            monkeypatch.setattr("vnag.gui.widget.configure_project_instructions", _simulate_modal_race)
            widget._configure_project_instructions()
            assert widget._configuring_project_instructions is False
            assert widget._pending_reload_models is False

            # 直接验证 _load_project_instructions：若确认框 exec() 期间模型发生变更，必须拒绝绑定
            def _mutating_exec(dialog: QtWidgets.QMessageBox) -> int:
                for btn in dialog.buttons():
                    if btn.text() in ("确认启用", "确认采用新版"):
                        agent.set_model("slow-model")
                        monkeypatch.setattr(dialog, "clickedButton", lambda target=btn: target)
                        return 0
                return 0

            monkeypatch.setattr(QtWidgets.QMessageBox, "exec", _mutating_exec)
            with pytest.raises(RuntimeError, match="确认期间接收模型已变更"):
                project_dialog._load_project_instructions(widget, agent, "SlowSecondary", "sec-model")
            assert agent.project_instructions is None

            # 7. 在途加载期间执行 cleanup() 后放行工作线程，确定性等待线程结束且控件状态不再被修改
            agent.set_gateway(None)
            engine._models_by_gateway.clear()
            started.clear()
            release.clear()
            finished.clear()
            widget.load_favorite_models()
            assert started.wait(3.0)
            widget.cleanup()
            assert widget._closed is True and widget._model_worker is None
            release.set()
            assert finished.wait(3.0)
            QtWidgets.QApplication.processEvents()
            assert widget._closed is True and widget._model_worker is None
        finally:
            release.set()
            secondary_gw.release.set()
            widget.cleanup()
            widget.close()
            widget.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(widget, QtCore.QEvent.Type.DeferredDelete)
