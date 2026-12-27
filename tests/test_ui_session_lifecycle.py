from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.agent import TaskAgent
from vnag.constant import Role
from vnag.gateway import BaseGateway
from vnag.object import Delta, Message, ModelInfo, Request, Response
from vnag.policy import PathPolicy
from vnag.utility import use_home_dir
from vnag.window import WindowEngine

pytest.importorskip("PySide6.QtWebEngineWidgets")
pytest.importorskip("pytestqt")

from pytestqt.qtbot import QtBot

from vnag.gui.dialog import gateway as gateway_page
from vnag.gui.factory import load_gateway_setting, save_gateway_setting
from vnag.gui.qt import QtWidgets
from vnag.gui.setting import (
    load_gateway_type, load_settled_sessions, save_gateway_type,
    save_saved_projects, save_selected_project,
)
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
