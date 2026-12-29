from contextlib import closing
import os
from pathlib import Path
from typing import Any

import pytest

from vnag.gateways.completion_gateway import CompletionGateway


class _ExampleGateway(CompletionGateway):
    default_name = "Example"
    default_setting = {"endpoint": ""}

    def init(self, setting: dict[str, Any]) -> bool:
        self.endpoint = setting.get("endpoint", "")
        return bool(self.endpoint)


def test_primary_gateway_precedence_with_broken_preferences(tmp_path: Path) -> None:
    from vnag.cli.bootstrap import resolve_primary_gateway_name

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
    from vnag.cli import bootstrap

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
        assert len(warnings) == 1
        assert "[Broken]" in warnings[0] and "JSONDecodeError" in warnings[0]

    # 同一个 init() 返回 False 的网关可以作为主网关启动，供宿主随后补齐设置。
    engine, primary = bootstrap.bootstrap_engine(home_dir=tmp_path, gateway_name="Empty", mcp_configs={})
    with closing(engine):
        assert primary == "Empty"
        assert engine.list_gateways() == ["Empty", "Ready"]
