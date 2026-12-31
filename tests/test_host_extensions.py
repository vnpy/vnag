from contextlib import closing
import os
from pathlib import Path
from typing import Any

import pytest

from vnag import gateways
from vnag.gateway import BaseGateway
from vnag.gateways.completion_gateway import CompletionGateway


class _ExampleGateway(CompletionGateway):
    default_name = "Example"
    default_setting = {"endpoint": ""}

    def init(self, setting: dict[str, Any]) -> bool:
        self.endpoint = setting.get("endpoint", "")
        return bool(self.endpoint)


def test_host_compatibility_imports(tmp_path: Path) -> None:
    from vnag import subagent
    from vnag.cli import bootstrap as legacy_bootstrap
    from vnag.host import bootstrap, completion
    from vnag.local import LocalManager
    from vnag.tools import subagent_tools
    from vnag.tui import commands, events, worker

    assert legacy_bootstrap.bootstrap_engine is bootstrap.bootstrap_engine
    assert commands.match_workspace_paths is completion.match_workspace_paths
    assert commands.extract_at_path_partial is completion.extract_at_path_partial

    assert subagent_tools.SubagentContext is subagent.SubagentContext
    assert subagent_tools.get_active_subagent_context is subagent.get_active_subagent_context
    assert subagent_tools.use_subagent_context is subagent.use_subagent_context
    assert subagent_tools.list_models is subagent.list_models
    assert subagent_tools.delegate is subagent.delegate
    assert worker.ToolCardStarted is events.ToolCardStarted
    assert worker.ToolCardProgress is events.ToolCardProgress
    assert worker.TurnFinished is events.TurnFinished

    manager = LocalManager(tools_dir=tmp_path / "tools")
    names = [schema.name for schema in manager.list_tools()]
    assert len(names) == 14
    assert names.index("list_models") < names.index("delegate")


def test_host_preview_redaction_parity_across_tui_and_acp(tmp_path: Path) -> None:
    from vnag.acp.updates import sanitize_tool_input
    from vnag.host.preview import sanitize_tool_mapping
    from vnag.object import ToolCall
    from vnag.tui.worker import build_tool_card_input, sanitize_tool_arguments

    payload: dict[str, Any] = {
        "api_key": "k1",
        "api-key": "k2",
        "apikey": "k3",
        "private_key": "k4",
        "access_key": "k5",
        "session_key": "k6",
        "webhook": "https://hooks.example/secret",
        "token": "t1",
        "secret": "s1",
        "password": "p1",
        "passwd": "p2",
        "authorization": "Bearer abcdef123456",
        "cookie": "sid=1",
        "credential": "c1",
        "key": "harmless-lookup-key",
        "nested": {"a": {"b": {"c": {"d": {"e": {"f": "deep"}}}}}},
        "exact_items": list(range(50)),
        "overflow_items": list(range(51)),
        "items": list(range(60)),
    }

    expected_masked = (
        "api_key",
        "api-key",
        "apikey",
        "private_key",
        "access_key",
        "session_key",
        "webhook",
        "token",
        "secret",
        "password",
        "passwd",
        "authorization",
        "cookie",
        "credential",
    )

    for sanitized in (
        sanitize_tool_mapping(payload),
        sanitize_tool_arguments(payload),
        sanitize_tool_input(payload),
    ):
        for field_name in expected_masked:
            assert sanitized[field_name] == "***", field_name
        assert sanitized["key"] == "harmless-lookup-key"
        assert sanitized["nested"]["a"]["b"]["c"]["d"]["e"] == "..."
        assert sanitized["exact_items"] == list(range(50))
        assert sanitized["overflow_items"] == [*range(50), "... (省略其余 1 项，共 51 项)"]
        assert sanitized["items"] == [*range(50), "... (省略其余 10 项，共 60 项)"]

    preview_50, _, _ = build_tool_card_input(
        ToolCall(id="c50", name="batch_op", arguments={"ops": list(range(50))}),
        cwd=tmp_path,
    )
    preview_51, _, _ = build_tool_card_input(
        ToolCall(id="c51", name="batch_op", arguments={"ops": list(range(51))}),
        cwd=tmp_path,
    )
    assert preview_50 != preview_51
    assert "省略其余 1 项，共 51 项" in preview_51


@pytest.mark.parametrize(
    ("marker", "status"),
    [
        ("[killed by signal: SIGTERM]", "signal=SIGTERM"),
        ("[exit code: 143]", "exit=143"),
        ("[cancelled; process tree terminated]", "cancelled"),
        ("[timed out after 1s; process tree terminated]\n[hint: for long-running commands, ...]", "timed out"),
    ],
)
def test_shell_status_uses_final_marker_across_hosts(tmp_path: Path, marker: str, status: str) -> None:
    from vnag.acp.updates import RecoverySummary
    from vnag.constant import Role
    from vnag.object import Message, ToolCall, ToolResult
    from vnag.tui.worker import summarize_tool_result

    call = ToolCall(id="check", name="run_shell", arguments={"command": "run-check"})
    result = ToolResult(id=call.id, name=call.name, content=f"[exit code: 0]\n{marker}")
    summary = RecoverySummary(tmp_path)
    summary.add(Message(role=Role.ASSISTANT, tool_calls=[call]))
    summary.add(Message(role=Role.USER, tool_results=[result]))
    assert f"`run-check` ({status})" in summary.render("")
    assert summarize_tool_result(call.name, result) == f"[{status}]"


def test_partial_patch_does_not_mark_all_requested_paths_complete(tmp_path: Path) -> None:
    from vnag.acp.updates import RecoverySummary, extract_tool_locations
    from vnag.constant import Role
    from vnag.object import Message, ToolCall, ToolResult
    from vnag.tui.worker import summarize_tool_call, summarize_tool_result

    patch = "*** Begin Patch\n*** Add File: a\n+one\n*** Add File: b\n+two\n*** End Patch"
    call = ToolCall(id="update", name="apply_patch", arguments={"input": patch})
    content = "Patch stopped after 1 of 2 operations.\nCompleted:\nA a\nFailed:\n- operation 2 (add b, patch line 4): denied"
    result = ToolResult(id=call.id, name=call.name, content=content)
    assert extract_tool_locations(call.name, call.arguments, cwd=tmp_path) == [
        {"path": str(tmp_path / "a")}, {"path": str(tmp_path / "b")},
    ]
    assert summarize_tool_call(call.name, call.arguments, cwd=tmp_path) == "a, b"
    assert summarize_tool_result(call.name, result) == "[stopped]"
    summary = RecoverySummary(tmp_path)
    summary.add(Message(role=Role.ASSISTANT, tool_calls=[call]))
    summary.add(Message(role=Role.USER, tool_results=[result]))
    rendered = summary.render("")
    assert "Patch stopped" in rendered and str(tmp_path / "b") not in rendered


def test_malformed_structured_tool_args_redacted_across_hosts(tmp_path: Path) -> None:
    from vnag.acp.updates import describe_tool_call, sanitize_tool_input
    from vnag.object import ToolCall
    from vnag.tui.worker import build_tool_card_input, summarize_tool_call

    cases: tuple[tuple[str, dict[str, Any], tuple[str, ...]], ...] = (
        (
            "run_shell",
            {"command": {"webhook": "shell-cmd-secret"}, "cwd": {"api_key": "shell-cwd-secret"}},
            ("shell-cmd-secret", "shell-cwd-secret"),
        ),
        (
            "write",
            {"path": {"token": "write-path-secret"}, "content": {"secret": "write-body-secret"}},
            ("write-path-secret", "write-body-secret"),
        ),
        (
            "delegate",
            {"agent": {"password": "agent-role-secret"}, "task": {"webhook": "agent-task-secret"}},
            ("agent-role-secret", "agent-task-secret"),
        ),
        (
            "glob",
            {"pattern": {"access_key": "glob-pat-secret"}, "path": {"cookie": "glob-path-secret"}},
            ("glob-pat-secret", "glob-path-secret"),
        ),
    )

    for tool_name, arguments, forbidden_values in cases:
        call = ToolCall(id=f"bad-{tool_name}", name=tool_name, arguments=arguments)
        tui_summary = summarize_tool_call(tool_name, arguments, cwd=tmp_path)
        tui_preview, _, _ = build_tool_card_input(call, cwd=tmp_path)
        acp_title = describe_tool_call(tool_name, arguments, cwd=tmp_path)
        acp_raw = str(sanitize_tool_input(arguments))

        for rendered in (tui_summary, tui_preview, acp_title, acp_raw):
            assert "***" in rendered, (tool_name, rendered)
            for forbidden in forbidden_values:
                assert forbidden not in rendered, (tool_name, forbidden, rendered)


def test_gui_chat_redaction_parity() -> None:
    pytest.importorskip("PySide6")
    import json
    from vnag.gui.chat import format_tool_arguments

    payload: dict[str, Any] = {
        "todos": list(range(60)),
        "api-key": "secret-hyphen",
        "private_key": "secret-priv",
        "webhook": "https://hooks.example/secret",
        "key": "harmless-lookup-key",
        "nested": {"a": {"b": {"c": {"d": {"e": {"f": "deep"}}}}}},
        "exact_items": list(range(50)),
    }
    summary, detail_json = format_tool_arguments(payload)
    parsed: dict[str, Any] = json.loads(detail_json)
    assert summary.startswith("[60 项]")
    assert parsed["api-key"] == "***"
    assert parsed["private_key"] == "***"
    assert parsed["webhook"] == "***"
    assert parsed["key"] == "harmless-lookup-key"
    assert parsed["nested"]["a"]["b"]["c"]["d"]["e"] == "..."
    assert parsed["exact_items"] == list(range(50))
    assert parsed["todos"] == [*range(50), "... (省略其余 10 项，共 60 项)"]

    sensitive_list_summary, sensitive_list_json = format_tool_arguments({"tokens": list(range(60))})
    assert sensitive_list_summary == "tokens=***"
    assert json.loads(sensitive_list_json)["tokens"] == "***"

    malformed_summary, malformed_json = format_tool_arguments(
        {"command": {"webhook": "gui-shell-secret"}}
    )
    assert "gui-shell-secret" not in malformed_summary
    assert "gui-shell-secret" not in malformed_json
    assert json.loads(malformed_json)["command"]["webhook"] == "***"


def test_primary_gateway_precedence_with_broken_preferences(tmp_path: Path) -> None:
    from vnag.host.bootstrap import resolve_primary_gateway_name

    cli = tmp_path / "cli_setting.json"
    ui = tmp_path / "ui_setting.json"
    connection = tmp_path / "connect_anthropic.json"
    cli.write_text('{"gateway_name": "deepseek"}', encoding="utf-8")
    ui.write_text('{"gateway_type": "Ollama"}', encoding="utf-8")
    connection.write_text('{"endpoint": "offline"}', encoding="utf-8")

    assert resolve_primary_gateway_name(tmp_path, " minimax ") == "MiniMax"
    assert resolve_primary_gateway_name(tmp_path) == "DeepSeek"
    cli.write_text('{"gateway_name": " Custom "}', encoding="utf-8")
    assert resolve_primary_gateway_name(tmp_path) == "Custom"
    cli.write_text("[]", encoding="utf-8")
    assert resolve_primary_gateway_name(tmp_path) == "Ollama"
    ui.write_text("{", encoding="utf-8")
    assert resolve_primary_gateway_name(tmp_path) == "Anthropic"
    connection.write_text("{}", encoding="utf-8")
    assert resolve_primary_gateway_name(tmp_path) == "OpenAI"


def test_gateway_fallback_skips_failed_config_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vnag.host import bootstrap

    for key in tuple(os.environ):
        if key.lower() in {"all_proxy", "http_proxy", "https_proxy"}:
            monkeypatch.delenv(key)

    monkeypatch.setattr(bootstrap, "get_gateway_names", lambda: ["Broken", "OpenAI", "Empty", "Ready"])
    monkeypatch.setattr(bootstrap, "get_gateway_class", lambda name: _ExampleGateway)
    (tmp_path / "connect_broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "connect_empty.json").write_text('{"endpoint": ""}', encoding="utf-8")
    (tmp_path / "connect_ready.json").write_text('{"endpoint": "offline"}', encoding="utf-8")

    warnings: list[str] = []
    engine, primary = bootstrap.bootstrap_engine(
        home_dir=tmp_path, gateway_name="Broken", mcp_configs={}, on_warning=warnings.append,
    )
    with closing(engine):
        assert primary == "OpenAI"
        assert engine.list_gateways() == ["OpenAI", "Ready"]
        assert len(warnings) == 2
        assert "[Broken]" in warnings[0] and "JSONDecodeError" in warnings[0]
        assert "[Empty]" in warnings[1] and "ValueError" in warnings[1]

    # 同一个 init() 返回 False 的网关可以作为主网关启动，供宿主随后补齐设置。
    engine, primary = bootstrap.bootstrap_engine(home_dir=tmp_path, gateway_name="Empty", mcp_configs={})
    with closing(engine):
        assert primary == "Empty"
        assert engine.list_gateways() == ["Empty", "Ready"]


def test_gateway_type_registration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vnag.gui.factory import create_gateway_by_type
    from vnag.host.bootstrap import bootstrap_engine

    monkeypatch.setattr(gateways, "_REGISTERED_GATEWAYS", {})

    class _NeedsArgument(_ExampleGateway):
        def __init__(self, endpoint: str) -> None:
            super().__init__()
            self.endpoint = endpoint

    original = gateways.get_gateway_names()
    for invalid in ("", " ", "a/b", "../outside", "a\\b", "a:b", " name"):
        with pytest.raises(ValueError):
            gateways.register_gateway(invalid, _ExampleGateway)
    for invalid_class in (object, BaseGateway, _ExampleGateway(), _NeedsArgument):
        with pytest.raises(TypeError):
            gateways.register_gateway("Example", invalid_class)

    with pytest.raises(TypeError, match="replace"):
        gateways.register_gateway("OpenAI", _ExampleGateway, replace="false")
    gateways.register_gateway("Example", _ExampleGateway)
    assert gateways.get_gateway_names() == [*original, "Example"]
    assert list(gateways.GATEWAY_CLASSES) == gateways.get_gateway_names()
    assert gateways.GATEWAY_CLASSES["Example"] is gateways.get_gateway_class("Example") is _ExampleGateway
    for conflict in ("Example", "example", "OpenAI", "deepseek"):
        with pytest.raises(ValueError):
            gateways.register_gateway(conflict, _ExampleGateway)
    with pytest.raises(ValueError):
        gateways.register_gateway("example", _ExampleGateway, replace=True)

    (tmp_path / "connect_example.json").write_text('{"endpoint":"offline"}', encoding="utf-8")
    engine, primary = bootstrap_engine(home_dir=tmp_path, gateway_name="EXAMPLE", mcp_configs={})
    with closing(engine):
        assert primary == "Example"
        assert isinstance(engine.gateway, _ExampleGateway) and engine.gateway.endpoint == "offline"
        gateways.register_gateway("Example", CompletionGateway, replace=True)
        assert gateways.get_gateway_class("Example") is CompletionGateway
        assert isinstance(engine.gateway, _ExampleGateway)

    gateways.register_gateway("Example", _ExampleGateway, replace=True)
    engine, primary = bootstrap_engine(home_dir=tmp_path, gateway_name="OpenAI", mcp_configs={})
    with closing(engine):
        assert primary == "OpenAI"
        assert engine.list_gateways() == ["OpenAI", "Example"]
        assert isinstance(engine.get_gateway("Example"), _ExampleGateway)

    gateways.register_gateway("DeepSeek", _ExampleGateway, replace=True)
    assert gateways.get_gateway_names() == [*original, "Example"]
    assert gateways.GATEWAY_CLASSES["DeepSeek"] is _ExampleGateway
    assert gateways.DeepseekGateway is not _ExampleGateway
    assert isinstance(create_gateway_by_type("DeepSeek", {"endpoint": "offline"}), _ExampleGateway)
    assert gateways.get_gateway_class("unknown") is CompletionGateway
    with pytest.raises(KeyError):
        _ = gateways.GATEWAY_CLASSES["unknown"]


def test_patch_preview_follows_parser_for_indentation_and_home(tmp_path: Path) -> None:
    from vnag.acp.updates import extract_tool_locations
    from vnag.tui.worker import summarize_tool_call

    patch = "*** Begin Patch\n*** Add File: a\n+one\n *** Delete File: b\n*** End Patch"
    args = {"input": patch}
    assert summarize_tool_call("apply_patch", args, cwd=tmp_path) == "a, b"
    assert extract_tool_locations("apply_patch", args, cwd=tmp_path) == [
        {"path": str(tmp_path / "a")}, {"path": str(tmp_path / "b")},
    ]
    assert extract_tool_locations("write", {"file_path": "~/note"}, cwd=tmp_path) == [
        {"path": str(Path.home().resolve() / "note")},
    ]
