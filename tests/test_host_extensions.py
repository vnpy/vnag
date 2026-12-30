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


def test_host_compatibility_imports() -> None:
    from vnag.cli import bootstrap as legacy_bootstrap, tasks as legacy_tasks
    from vnag.host import bootstrap, completion, tasks
    from vnag.tui import commands

    assert legacy_bootstrap.bootstrap_engine is bootstrap.bootstrap_engine
    assert legacy_tasks.background_approval is tasks.background_approval
    assert commands.match_workspace_paths is completion.match_workspace_paths
    assert commands.extract_at_path_partial is completion.extract_at_path_partial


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
