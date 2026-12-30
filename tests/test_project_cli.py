import asyncio
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any

import pytest

from vnag.cli import app as cli_app
from vnag.host import bootstrap as cli_bootstrap
from vnag.cli import runner as cli_runner
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response
from vnag.policy import PathPolicy


@dataclass(frozen=True, slots=True)
class _CliResult:
    code: int
    stdout: str
    stderr: str

    @property
    def session_id(self) -> str:
        session_id = json.loads(self.stdout)["session_id"]
        assert isinstance(session_id, str) and session_id
        return session_id


class _ProjectGateway(BaseGateway):
    def __init__(self) -> None:
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise AssertionError("预期使用流式请求")

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        yield Delta(id="reply", content="已完成", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="fake-model", provider="fake", name="fake-model")]


def test_project_instructions_flags_are_mutually_exclusive() -> None:
    assert cli_app.parse_args([]).project_instructions is None
    assert cli_app.parse_args(["--project-instructions"]).project_instructions is True
    assert cli_app.parse_args(["--no-project-instructions"]).project_instructions is False
    with pytest.raises(SystemExit) as exc_info:
        cli_app.parse_args(["--project-instructions", "--no-project-instructions"])
    assert exc_info.value.code == cli_runner.EXIT_USAGE


def test_headless_project_instructions_bind_restore_and_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "AGENTS.md"
    gateway = _ProjectGateway()

    def init_gateway(_name: str, *, require_init: bool, **_kwargs: Any) -> _ProjectGateway | None:
        return None if require_init else gateway

    monkeypatch.setattr(cli_bootstrap, "_try_init_gateway", init_gateway)

    def run(*, enabled: bool | None = None, session_id: str = "", recent: bool = False) -> _CliResult:
        stdout, stderr = io.StringIO(), io.StringIO()
        code = cli_runner.run_headless_cli(
            prompt="执行任务",
            home_dir=str(home),
            cwd=str(workspace),
            model="fake-model",
            output_format="json",
            project_instructions=enabled,
            session_id=session_id,
            continue_last=recent,
            stdout=stdout,
            stderr=stderr,
        )
        return _CliResult(code, stdout.getvalue(), stderr.getvalue())

    # 默认未启用时，坏编码的文件不影响请求。
    source.write_bytes(b"\xff")
    initial = run()
    assert initial.code == cli_runner.EXIT_OK and not initial.stderr
    assert len(gateway.requests) == 1 and len(gateway.requests[-1].messages) == 2

    invalid = run(enabled=True)
    assert invalid.code == cli_runner.EXIT_USAGE and not invalid.stdout and "UTF-8" in invalid.stderr
    assert len(gateway.requests) == 1

    # 载入失败不能抢占 --continue 指向的最近会话。
    recent = run(recent=True)
    assert recent.code == cli_runner.EXIT_OK and recent.session_id == initial.session_id

    source.write_text("PROJECT_RULE_V1", encoding="utf-8")
    enabled = run(enabled=True)
    assert enabled.code == cli_runner.EXIT_OK and not enabled.stderr
    project_id = enabled.session_id
    messages = gateway.requests[-1].messages
    assert [message.role for message in messages] == [Role.SYSTEM, Role.USER, Role.USER]
    assert "PROJECT_RULE_V1" in messages[1].content

    pending = run(session_id=project_id)
    assert pending.code == cli_runner.EXIT_USAGE and not pending.stdout
    assert "--project-instructions" in pending.stderr
    assert len(gateway.requests) == 3

    resumed = run(enabled=True, session_id=project_id)
    assert resumed.code == cli_runner.EXIT_OK and not resumed.stderr
    assert resumed.session_id == project_id
    messages = gateway.requests[-1].messages
    assert sum(message.content.count("PROJECT_RULE_V1") for message in messages) == 1

    source.write_text("PROJECT_RULE_V2", encoding="utf-8")
    changed = run(enabled=True, session_id=project_id)
    assert changed.code == cli_runner.EXIT_USAGE and not changed.stdout and "已变更" in changed.stderr
    assert len(gateway.requests) == 4

    # 即使文件已删除，用户仍能撤销授权，后续续接无需再次确认。
    source.unlink()
    disabled = run(enabled=False, session_id=project_id)
    assert disabled.code == cli_runner.EXIT_OK and not disabled.stderr
    assert disabled.session_id == project_id
    assert all("PROJECT_RULE_V1" not in message.content for message in gateway.requests[-1].messages)

    reopened = run(session_id=project_id)
    assert reopened.code == cli_runner.EXIT_OK and not reopened.stderr
    assert reopened.session_id == project_id
    assert all("<project_instructions " not in message.content for message in gateway.requests[-1].messages)


def test_tui_project_instructions_command_and_route_guard(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.handlers import dispatch_slash_command

    async def exercise(engine: AgentEngine, workspace: Path) -> None:
        profile = Profile(name="project-test", prompt="系统提示", tools=[])
        agent = engine.create_agent(profile, path_policy=PathPolicy(workspace), save=False)
        agent.set_model("fake-model")
        app = VnagApp(engine=engine, agent=agent, home_dir=engine.home_dir, cwd=workspace)
        source = workspace / "AGENTS.md"

        async with app.run_test(size=(100, 30)):
            await dispatch_slash_command(app, "/agents")
            assert agent.project_instructions is None and agent.session.project_source is None

            source.write_text("RULE_V1", encoding="utf-8")
            await dispatch_slash_command(app, "/agents on")
            first = agent.project_instructions
            assert first is not None and first.text == "RULE_V1"

            await dispatch_slash_command(app, "/model another-model")
            assert agent.model == "fake-model"
            await dispatch_slash_command(app, "/gateway Alternative")
            assert agent.gateway_name != "Alternative"

            source.write_text("RULE_V2", encoding="utf-8")
            await dispatch_slash_command(app, "/agents on")
            assert agent.project_instructions is first
            await dispatch_slash_command(app, "/agents reload")
            current = agent.project_instructions
            assert current is not None and current.text == "RULE_V2"

            source.unlink()
            await dispatch_slash_command(app, "/agents off")
            assert agent.project_instructions is None and agent.session.project_source is None
            await dispatch_slash_command(app, "/model another-model")
            assert agent.model == "another-model"

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with closing(AgentEngine(_ProjectGateway(), home_dir=tmp_path / "home", mcp_configs={})) as engine:
        engine.init()
        engine.add_gateway("Alternative", _ProjectGateway())
        asyncio.run(exercise(engine, workspace))
