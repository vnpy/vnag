from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest

from test_acp import _AcpTestHarness, _acp_prompt, _build_engine, _config_option
from vnag.acp.protocol import INVALID_PARAMS
from vnag.constant import Role
from vnag.engine import AgentEngine
from vnag.policy import PathPolicy
from vnag.window import WindowEngine


@pytest.mark.parametrize("engine_class", [AgentEngine, WindowEngine])
def test_acp_project_instructions_authorize_and_resume(
    tmp_path: Path, engine_class: type[AgentEngine],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "AGENTS.md"
    engine, gateway, alternate = _build_engine(tmp_path, engine_class=engine_class)
    with closing(engine), closing(_AcpTestHarness(engine)) as harness:
        harness.request("initialize", {"protocolVersion": 1})
        workspace_params = {"cwd": str(workspace), "mcpServers": []}
        created = harness.request("session/new", workspace_params)
        session_id: str = created["sessionId"]
        config = {"sessionId": session_id, "configId": "project_instructions"}
        method = "session/set_config_option"
        assert _config_option(created, "project_instructions")["currentValue"] == "off"
        assert harness.request_expect_error(method, dict(config, value="on"))["code"] == INVALID_PARAMS
        assert harness.request("session/prompt", _acp_prompt(session_id, "initial"))["stopReason"] == "end_turn"
        assert not any("<project_instructions " in message.content for message in gateway.requests[0].messages)

        old_text = "LOCAL_RULE_0618A"
        source.write_text(old_text, encoding="utf-8")
        enabled = harness.request(method, dict(config, value="on"))
        status = _config_option(enabled, "project_instructions")
        assert status["currentValue"] == "on"
        assert sha256(old_text.encode()).hexdigest() in status["description"]
        assert old_text not in str(enabled)

        other_model = next(
            group["options"][0]["value"]
            for group in _config_option(enabled, "model")["options"] if group["group"] == "Ollama"
        )
        route_error = harness.request_expect_error(method, dict(config, configId="model", value=other_model))
        assert route_error["code"] == INVALID_PARAMS
        harness.request("session/prompt", _acp_prompt(session_id, "with old rules"))
        messages = gateway.requests[-1].messages
        assert [message.role for message in messages[:2]] == [Role.SYSTEM, Role.USER]
        assert old_text in messages[1].content
        assert not alternate.requests

        new_text = "LOCAL_RULE_0618B"
        source.write_text(new_text, encoding="utf-8")
        harness.request("session/close", {"sessionId": session_id})
        resumed = harness.request("session/resume", dict(workspace_params, sessionId=session_id))
        assert _config_option(resumed, "project_instructions")["currentValue"] == "pending"
        request_count = len(gateway.requests)
        prompt_error = harness.request_expect_error("session/prompt", _acp_prompt(session_id, "missing authorization"))
        assert prompt_error["code"] == INVALID_PARAMS
        assert len(gateway.requests) == request_count
        assert harness.request_expect_error(method, dict(config, value="on"))["code"] == INVALID_PARAMS

        replaced = harness.request(method, dict(config, value="replace"))
        assert _config_option(replaced, "project_instructions")["currentValue"] == "on"
        harness.request("session/prompt", _acp_prompt(session_id, "with new rules"))
        assert new_text in gateway.requests[-1].messages[1].content
        assert old_text not in gateway.requests[-1].messages[1].content

        harness.request("session/close", {"sessionId": session_id})
        source.unlink()
        resumed = harness.request("session/resume", dict(workspace_params, sessionId=session_id))
        assert _config_option(resumed, "project_instructions")["currentValue"] == "pending"
        stopped = harness.request(method, dict(config, value="off"))
        assert _config_option(stopped, "project_instructions")["currentValue"] == "off"
        harness.request("session/prompt", _acp_prompt(session_id, "without rules"))
        assert not any("<project_instructions " in message.content for message in gateway.requests[-1].messages)


def test_gui_project_instructions_confirm_current_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from vnag.gui.dialog.project import configure_project_instructions
    from vnag.gui.qt import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "AGENTS.md"
    source.write_text("First rules", encoding="utf-8")

    seen_status: list[str] = []
    button_names: Iterator[str] = iter([
        "读取文件", "确认启用", "重新读取", "Cancel", "重新读取", "确认采用新版", "关闭项目指令",
    ])

    def choose(box: QtWidgets.QMessageBox) -> int:
        target = next(button_names)
        seen_status.append(box.text())
        if target == "Cancel":
            box.button(QtWidgets.QMessageBox.StandardButton.Cancel).click()
        else:
            next(button for button in box.buttons() if button.text() == target).click()
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", choose)
    engine, _, _ = _build_engine(tmp_path)
    with closing(engine):
        profile = engine.get_all_profiles()[0]
        agent = engine.create_agent(profile, path_policy=PathPolicy(workspace), save=False)
        agent.set_model("deepseek-v4-pro")
        configure_project_instructions(parent, agent)
        assert agent.project_instructions is not None
        original = agent.project_instructions
        assert original.text == "First rules"
        assert "deepseek-v4-pro" in seen_status[1]
        assert original.source.sha256 in seen_status[1]

        source.write_text("Updated rules", encoding="utf-8")
        configure_project_instructions(parent, agent)
        assert agent.project_instructions is original

        configure_project_instructions(parent, agent)
        assert agent.project_instructions is not None
        assert agent.project_instructions.text == "Updated rules"

        configure_project_instructions(parent, agent)
        assert agent.project_instructions is None
        assert agent.session.project_source is None

    parent.close()
    app.processEvents()
