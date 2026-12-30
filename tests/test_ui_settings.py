from unittest.mock import Mock, call

import pytest


@pytest.mark.parametrize(
    ("gateway_modified", "any_registered", "registered_gateway", "register_error", "message"),
    [
        (False, False, "", "", ""),
        (True, True, "测试服务", "", "测试服务] 已保存并即时生效"),
        (True, True, "", "第二次连接失败", "即时初始化未通过（第二次连接失败）"),
        (True, False, "", "本地连接拒绝", "即时初始化未通过（本地连接拒绝）"),
        (True, False, "", "", "需要重启应用程序才能生效"),
    ],
)
def test_settings_close_updates_gateway_only_when_registered(
    monkeypatch: pytest.MonkeyPatch,
    gateway_modified: bool,
    any_registered: bool,
    registered_gateway: str,
    register_error: str,
    message: str,
) -> None:
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from vnag.gui import window

    dialog = Mock(
        gateway_modified=gateway_modified,
        any_gateway_hot_registered=any_registered,
        hot_registered_gateway=registered_gateway,
        hot_register_error=register_error,
        models_modified=False,
        profiles_modified=False,
        projects_modified=False,
        zoom_reset_requested=False,
    )
    dialog_type = Mock(return_value=dialog)
    notification = Mock()
    monkeypatch.setattr(window, "SettingsDialog", dialog_type)
    monkeypatch.setattr(window.QtWidgets.QMessageBox, "information", notification)
    first, second = Mock(), Mock()
    launcher = Mock(agent_widgets={"tab-a": first, "tab-b": second})

    window.MainWindow.show_settings_dialog(launcher, "gateway")

    dialog_type.assert_called_once_with(launcher.engine, launcher, initial_section="gateway")
    assert dialog.mock_calls == [call.exec(), call.model_page.cleanup(), call.deleteLater()]
    for widget in (first, second):
        assert widget.refresh_gateways.call_count == int(any_registered)
        widget.load_favorite_models.assert_not_called()
    if message:
        notification.assert_called_once()
        assert message in notification.call_args.args[2]
    else:
        notification.assert_not_called()
    launcher.update_profile_combo.assert_not_called()
    launcher.sidebar.set_projects.assert_not_called()
    launcher.sidebar.session_list.doItemsLayout.assert_called_once()
    launcher.sidebar.session_list.viewport.return_value.update.assert_called_once()


def test_settings_close_applies_changed_panes_to_both_tabs(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from vnag.gui import window

    dialog = Mock(
        gateway_modified=False,
        any_gateway_hot_registered=False,
        hot_registered_gateway="",
        hot_register_error="",
        models_modified=True,
        profiles_modified=True,
        projects_modified=True,
        zoom_reset_requested=True,
    )
    first, second = Mock(), Mock()
    launcher = Mock(agent_widgets={"tab-a": first, "tab-b": second})
    projects = ["项目甲", "项目乙"]
    monkeypatch.setattr(window, "SettingsDialog", Mock(return_value=dialog))
    monkeypatch.setattr(window, "load_saved_projects", lambda: projects)
    monkeypatch.setattr(window, "load_selected_project", lambda: "项目乙")
    monkeypatch.setattr(window, "load_zoom_factor", lambda: 1.25)

    window.MainWindow.show_settings_dialog(launcher)

    for widget in (first, second):
        assert widget.mock_calls == [
            call.load_favorite_models(),
            call.history_widget.setZoomFactor(1.25),
            call.composer_widget.set_zoom_factor(1.25),
        ]
    launcher.update_profile_combo.assert_called_once_with()
    launcher.sidebar.set_projects.assert_called_once_with(projects, "项目乙")


def test_settings_dialog_cleans_model_page_if_modal_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from vnag.gui import window

    dialog = Mock()
    dialog.exec.side_effect = RuntimeError("模拟设置窗口失败")
    monkeypatch.setattr(window, "SettingsDialog", Mock(return_value=dialog))
    launcher = Mock()
    with pytest.raises(RuntimeError, match="设置窗口失败"):
        window.MainWindow.show_settings_dialog(launcher)
    assert dialog.mock_calls == [call.exec(), call.model_page.cleanup(), call.deleteLater()]
    launcher.sidebar.session_list.doItemsLayout.assert_not_called()


def test_chat_html_exports_all_python_top_level_js_entries() -> None:
    from pathlib import Path
    import re

    gui_root = Path(__file__).resolve().parent.parent / "vnag" / "gui"
    chat_py = (gui_root / "chat.py").read_text(encoding="utf-8")
    chat_html = (gui_root / "resources" / "chat.html").read_text(encoding="utf-8")

    # 静态门禁（不依赖 Qt）：chat.py 通过 _run_js / runJavaScript 调用的顶层函数名均须挂在 window.*
    called_funcs = set(
        re.findall(r'(?:_run_js|runJavaScript)\([^)]*?["\']([a-zA-Z_][a-zA-Z0-9_]*)\(', chat_py)
    )
    called_funcs.discard("window")
    assert "scrollToBottom" in called_funcs
    exported_funcs = set(re.findall(r"window\.([a-zA-Z_][a-zA-Z0-9_]*)\s*=", chat_html))
    missing_exports = called_funcs - exported_funcs
    assert not missing_exports, f"chat.html 缺少 window 全局导出: {sorted(missing_exports)}"
