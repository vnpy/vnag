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
    from vnag.profile import SHELL_TOOL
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
    assert len(names) == 17
    assert {"job_list", "job_output", "job_kill", SHELL_TOOL} <= set(names)
    assert "run_shell" not in names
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


@pytest.mark.parametrize("tool_name", ["bash", "pwsh"])
@pytest.mark.parametrize(
    ("content", "status"),
    [
        ("hi\n\n", "exit=0"),
        ("[exit code: 5]", "exit=0"),
        ("[killed by signal: SIGKILL]", "exit=0"),
        ("start\n[exit code: 3]\nfinish\n", "exit=0"),
        ("oops\n[exit code: 3]", "exit=3"),
        ("gone\n[killed by signal: SIGKILL]", "signal=SIGKILL"),
        ("slow\n[timed out after 100ms]\n[killed by signal: SIGTERM]", "timed out"),
        ("(no output)\n[timed out after 100ms]\n[exit code: null]", "timed out"),
        ("(no output)\n[timed out after 1000ms]", "timed out"),
        ("(no output)\n[stopped: cancelled by the user]\n[killed by signal: SIGTERM]", "stopped"),
        ("started background job bash-7", "background=bash-7"),
        ("partial\n[still running after 250ms; moved to background job pwsh-7]", "background=pwsh-7"),
    ],
)
def test_dsh_shell_status_matches_tui_and_acp_history(
    tmp_path: Path, tool_name: str, content: str, status: str,
) -> None:
    _assert_shell_status(tmp_path, tool_name, content, status)


def _assert_shell_status(tmp_path: Path, tool_name: str, content: str, status: str) -> None:
    from vnag.acp.updates import RecoverySummary
    from vnag.constant import Role
    from vnag.object import Message, ToolCall, ToolResult
    from vnag.tui.worker import summarize_tool_result

    call = ToolCall(id="check", name=tool_name, arguments={"command": "run-check"})
    result = ToolResult(id=call.id, name=call.name, content=content)
    summary = RecoverySummary(tmp_path)
    summary.add(Message(role=Role.ASSISTANT, tool_calls=[call]))
    summary.add(Message(role=Role.USER, tool_results=[result]))
    assert f"`run-check` ({status})" in summary.render("")
    assert summarize_tool_result(call.name, result) == f"[{status}]"
    assert summarize_tool_result(call.name, result.model_copy(update={"is_error": True})) == ""


@pytest.mark.parametrize(("marker", "status"), [
    ("[exit code: 7]", "exit=7"),
    ("[still running after 200ms; moved to background job bash-42]", "background=bash-42"),
])
def test_shell_status_precedes_generated_spill_footer(tmp_path: Path, marker: str, status: str) -> None:
    from vnag.spill import spill_tool_output

    preview = spill_tool_output("X" * 58_000 + "\n" + marker, spill_dir=tmp_path, tool_name="bash")
    assert "Full formatted result stored at:" in preview
    _assert_shell_status(tmp_path, "bash", preview, status)


@pytest.mark.parametrize("tool_name", ["bash", "pwsh"])
def test_dsh_shell_previews_command_description_and_workdir(tmp_path: Path, tool_name: str) -> None:
    from vnag.acp.updates import classify_tool_kind, describe_tool_call, extract_tool_locations
    from vnag.object import ToolCall
    from vnag.tui.worker import format_tool_card_input, summarize_tool_call

    args = {
        "command": "run-check",
        "description": "Verify generated files token=synthetic-preview-value",
        "workdir": "sub",
    }
    call = ToolCall(id="shell", name=tool_name, arguments=args)
    title = describe_tool_call(tool_name, args, cwd=tmp_path)
    preview, is_diff = format_tool_card_input(call, cwd=tmp_path)

    assert classify_tool_kind(call) == "execute"
    assert extract_tool_locations(tool_name, args, cwd=tmp_path) == [{"path": str(tmp_path / "sub")}]
    assert extract_tool_locations(tool_name, {"workdir": "~/sub"}, cwd=tmp_path) == [
        {"path": str(tmp_path / "~" / "sub")},
    ]
    assert extract_tool_locations(tool_name, {"workdir": "\0"}, cwd=tmp_path) == []
    assert summarize_tool_call(tool_name, args, cwd=tmp_path) == "run-check"
    assert not is_diff
    assert "[sub] $ run-check" in preview
    assert "workdir=sub" in title and "run-check" in title
    for rendered in (title, preview):
        assert "Verify generated files token=***" in rendered
        assert "synthetic-preview-value" not in rendered


@pytest.mark.parametrize(
    ("tool_name", "status"),
    [("bash", "[exit code: 3]"), ("job_output", "[status: completed, exit code: 0]")],
)
def test_host_output_preview_preserves_tail_status(tool_name: str, status: str) -> None:
    from vnag.acp.updates import format_tool_output_text
    from vnag.object import ToolResult
    from vnag.tui.worker import format_tool_card_output

    body = f"token=synthetic-output-value\n{'x' * 16_200}\n{status}"
    acp = format_tool_output_text(body, tool_name=tool_name)
    tui = format_tool_card_output(ToolResult(id="terminal", name=tool_name, content=body))
    assert len(acp) <= 16_000 and len(tui) < 6_100
    for preview in (acp, tui):
        assert preview.startswith("token=***\n")
        assert "synthetic-output-value" not in preview and "已截断" in preview
        assert preview.endswith("\n" + status)


@pytest.mark.parametrize(
    ("tool_name", "kind", "title"),
    [
        ("job_list", "read", "列出后台作业"),
        ("job_output", "read", "读取后台作业 bash-7 输出"),
        ("job_kill", "execute", "停止后台作业 bash-7"),
    ],
)
def test_acp_job_tool_kinds_and_titles(tmp_path: Path, tool_name: str, kind: str, title: str) -> None:
    from vnag.acp.updates import classify_tool_kind, describe_tool_call
    from vnag.object import ToolCall

    arguments = {} if tool_name == "job_list" else {"job_id": "bash-7"}
    call = ToolCall(id="job", name=tool_name, arguments=arguments)
    assert classify_tool_kind(call) == kind
    assert describe_tool_call(tool_name, arguments, cwd=tmp_path) == title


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
            "bash",
            {"command": {"token": "bash-cmd-secret"}, "workdir": {"api_key": "bash-dir-secret"}},
            ("bash-cmd-secret", "bash-dir-secret"),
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
