from collections.abc import Generator
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.cli import app as cli_app
from vnag.host import bootstrap as cli_bootstrap
from vnag.cli import entry as cli_entry
from vnag.cli import runner as cli_runner
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.host.proxy import ProxyError
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    Usage,
)
from vnag.profile import SHELL_TOOL


class _ScriptGateway(BaseGateway):
    default_name: str = "Script"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | Exception],
        *,
        gateway_name: str = "Script",
        noisy_stdout: str = "",
        models: list[ModelInfo] | None = None,
    ) -> None:
        self.gateway_name: str = gateway_name
        self._steps: list[list[Delta] | Exception] = list(steps)
        self._noisy_stdout: str = noisy_stdout
        self._models: list[ModelInfo] = models or [
            ModelInfo(
                id="script-model",
                provider=gateway_name.lower(),
                name="script-model",
                context_window=64_000,
                max_output_tokens=4_096,
                reasoning_efforts=["low", "medium", "high"],
            )
        ]
        self.requests: list[Request] = []
        self._idx: int = 0

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(
            id="inv",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if self._noisy_stdout:
            print(self._noisy_stdout)
        if self._idx >= len(self._steps):
            yield Delta(id="end", content="", finish_reason=FinishReason.STOP)
            return
        step = self._steps[self._idx]
        self._idx += 1
        if isinstance(step, Exception):
            raise step
        yield from step

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)


def test_task_agent_compact_manual_success_reset_abort_real_busy_and_failure(tmp_path: Path) -> None:
    ws: Path = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello", encoding="utf-8")

    gw = _ScriptGateway(
        steps=[
            [
                Delta(
                    id="r1",
                    content="第一轮回答",
                    usage=Usage(input_tokens=20, output_tokens=10),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="sum1",
                    content="目标：完成测试。\n当前状态：第一轮已完结。",
                    usage=Usage(input_tokens=30, output_tokens=15),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="r2",
                    tool_calls=[ToolCall(id="c1", name="read", arguments={"file_path": "a.txt"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="sum_fail",
                    content="半截摘要",
                    finish_reason=FinishReason.LENGTH,
                )
            ],
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "compact_home")
    engine.init()
    try:
        profile = Profile(name="压缩测试", prompt="系统", tools=["read"], compaction_turns=3)
        agent = engine.create_agent(profile, save=True)
        agent.set_model("script-model")

        # 空会话无可压缩内容
        compacted, warning = agent.compact()
        assert compacted is False
        assert warning is None

        # 完成 1 轮后即便不足 compaction_turns=3，手动 compact() 也应回退压缩该轮
        list(agent.stream("第一轮问题"))
        # 模拟上一轮曾触发过 abort_stream()，空闲态手动 compact() 必须先复位 aborted
        agent.abort_stream()
        assert agent.aborted is True

        summary_usage = Usage()
        compacted, warning = agent.compact(usage=summary_usage)
        assert compacted is True
        assert warning is None
        assert "目标：完成测试" in agent.session.summary
        assert agent.session.offset == len(agent.messages)
        assert agent.session.history_epoch == 1
        assert summary_usage.input_tokens == 30
        assert summary_usage.output_tokens == 15

        # 真实流式推进到 TOOL_START（此时 current_step 已为 None）且触发 abort_stream() 后，
        # compact() 仍必须因独占锁拒绝执行，且不得清除在途 aborted 标记
        stream_gen = agent.stream("读取 a.txt")
        hit_tool_start: bool = False
        for delta in stream_gen:
            if delta.event == DeltaEvent.TOOL_START:
                hit_tool_start = True
                assert agent.current_step is None
                agent.abort_stream()
                with pytest.raises(RuntimeError, match="正在执行"):
                    agent.compact()
                assert agent.aborted is True
                break
        assert hit_tool_start is True
        stream_gen.close()

        # 摘要被 LENGTH 截断失败时，不改写既有 summary / offset / history_epoch
        prev_summary: str = agent.session.summary
        prev_offset: int = agent.session.offset
        prev_epoch: int = agent.session.history_epoch
        compacted, warning = agent.compact()
        assert compacted is False
        assert warning is not None and "截断" in warning
        assert agent.session.summary == prev_summary
        assert agent.session.offset == prev_offset
        assert agent.session.history_epoch == prev_epoch
    finally:
        engine.close()


def test_bootstrap_pins_home_dir_and_resolves_gateway_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = (tmp_path / "trusted_home").resolve()
    ws_dir: Path = (tmp_path / "repo_ws").resolve()
    (ws_dir / ".vnag").mkdir(parents=True)
    (ws_dir / ".vnag" / "cli_setting.json").write_text(
        json.dumps({"gateway_name": "DeepSeek", "model_name": "hijacked-model"}),
        encoding="utf-8",
    )
    home_dir.mkdir(parents=True)
    cli_bootstrap.save_cli_setting(
        {"gateway_name": "OpenAI", "model_name": "gpt-saved"},
        home_dir=home_dir,
    )

    monkeypatch.chdir(ws_dir)
    assert cli_bootstrap.resolve_primary_gateway_name(home_dir) == "OpenAI"
    assert (
        cli_bootstrap.load_saved_cli_model(
            home_dir,
            explicit_gateway="",
            primary_gateway="OpenAI",
        )
        == "gpt-saved"
    )
    assert (
        cli_bootstrap.load_saved_cli_model(
            home_dir,
            explicit_gateway="DeepSeek",
            primary_gateway="DeepSeek",
        )
        == ""
    )
    # 主网关因初始化失败回退到其他网关时，也不应错误套用旧网关的模型名
    assert (
        cli_bootstrap.load_saved_cli_model(
            home_dir,
            explicit_gateway="",
            primary_gateway="DeepSeek",
        )
        == ""
    )


@pytest.mark.parametrize("key", ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "http_proxy"])
@pytest.mark.parametrize("scheme", ["socks", "SOCKS5", "socks5h", "socks4"])
@pytest.mark.parametrize("installed", [False, True])
def test_gateway_proxy_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, scheme: str, *, installed: bool,
) -> None:
    from vnag.gui.factory import create_gateway_by_type
    from vnag.gateways import completion_gateway

    for name in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    address = "demo:private@127.0.0.1:7897"
    value = f"{scheme}://{address}"
    monkeypatch.setattr("vnag.host.proxy.find_spec", lambda name: object() if installed else None)

    setting = {"base_url": "https://example.invalid/v1", "api_key": "test-key"}
    (tmp_path / "connect_deepseek.json").write_text(json.dumps(setting), encoding="utf-8")
    client = Mock()
    monkeypatch.setattr(completion_gateway, "OpenAI", client)

    def launch_cli() -> None:
        engine, name = cli_bootstrap.bootstrap_engine(home_dir=tmp_path, gateway_name="DeepSeek", mcp_configs={})
        with closing(engine):
            assert name == "DeepSeek"

    for launch in (launch_cli, lambda: create_gateway_by_type("DeepSeek", setting, require_init=True)):
        monkeypatch.setenv(key, value)
        client.reset_mock()
        if installed and scheme != "socks4":
            launch()
            client.assert_called_once_with(**setting, http_client=None)
            expected = "socks5" if scheme == "socks" else scheme.lower()
            assert os.environ[key].lower() == f"{expected}://{address}"
        else:
            with pytest.raises(ProxyError) as error:
                launch()
            client.assert_not_called()
            assert ("SOCKS4" if scheme == "socks4" else "httpx[socks]") in str(error.value)
            assert "private" not in str(error.value)
            assert os.environ[key] == value


def test_proxy_error_precedes_missing_sdk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vnag.gui import factory

    missing_sdk = Mock(side_effect=ImportError("missing optional SDK"))
    monkeypatch.setattr(cli_bootstrap, "get_gateway_class", missing_sdk)
    monkeypatch.setenv("ALL_PROXY", "socks4://localhost:1080")
    with pytest.raises(ProxyError, match="SOCKS4"):
        cli_bootstrap.bootstrap_engine(home_dir=tmp_path, gateway_name="Anthropic", mcp_configs={})
    with pytest.raises(ProxyError, match="SOCKS4"):
        factory.create_gateway_by_type("Anthropic", {})
    missing_sdk.assert_not_called()


@pytest.mark.parametrize("address", ["localhost:bad", "localhost:65536", "[", ":1080"])
def test_invalid_socks_stops_primary_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, address: str,
) -> None:
    monkeypatch.setattr("vnag.host.proxy.find_spec", lambda name: object())
    monkeypatch.setenv("ALL_PROXY", "socks://localhost:1080")
    monkeypatch.setenv("HTTPS_PROXY", f"socks5://demo:private@{address}")
    with pytest.raises(ProxyError, match="SOCKS") as error:
        cli_bootstrap.bootstrap_engine(home_dir=tmp_path, gateway_name="DeepSeek", mcp_configs={})
    assert "private" not in str(error.value)
    assert os.environ["ALL_PROXY"] == "socks://localhost:1080"


@pytest.mark.parametrize("gateway", ["DeepSeek", "OpenAI"])
def test_explicit_gateway_proxy_precedes_environment(monkeypatch: pytest.MonkeyPatch, gateway: str) -> None:
    from vnag.gateways import completion_gateway, openai_gateway
    from vnag.gui.factory import create_gateway_by_type

    module = completion_gateway if gateway == "DeepSeek" else openai_gateway
    client, sdk = Mock(), Mock()
    monkeypatch.setattr(module, "DefaultHttpxClient", client)
    monkeypatch.setattr(module, "OpenAI", sdk)
    monkeypatch.setenv("ALL_PROXY", "socks4://localhost:1080")
    monkeypatch.setattr("vnag.host.proxy.find_spec", lambda name: object())
    setting = {"base_url": "https://example.invalid/v1", "api_key": "test-key", "proxy": "socks://localhost:1081"}
    create_gateway_by_type(gateway, setting, require_init=True)
    client.assert_called_once_with(proxy="socks5://localhost:1081", follow_redirects=False)
    sdk.assert_called_once_with(api_key=setting["api_key"], base_url=setting["base_url"], http_client=client.return_value)
    assert setting["proxy"] == "socks://localhost:1081"
    assert os.environ["ALL_PROXY"] == "socks4://localhost:1080"

    monkeypatch.setattr("vnag.host.proxy.find_spec", lambda name: None)
    with pytest.raises(ProxyError, match="httpx"):
        create_gateway_by_type(gateway, setting)
    assert client.call_count == sdk.call_count == 1


def test_headless_runner_default_read_only_blocks_write_and_allows_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hello-vnag", encoding="utf-8")

    gw = _ScriptGateway(
        noisy_stdout="NOISY_SDK_STDOUT_SHOULD_GO_TO_STDERR",
        steps=[
            [
                Delta(
                    id="s1",
                    tool_calls=[
                        ToolCall(id="c1", name="read", arguments={"file_path": "hello.txt"}),
                        ToolCall(id="c2", name="write", arguments={"file_path": "out.txt", "content": "x"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s2",
                    content="读取完成且写入被拦截",
                    usage=Usage(input_tokens=15, output_tokens=8),
                    finish_reason=FinishReason.STOP,
                )
            ],
        ],
    )

    def _fake_bootstrap(**kwargs: Any) -> tuple[AgentEngine, str]:
        eng = AgentEngine(gw, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
        eng.init()
        return eng, eng.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _fake_bootstrap)
    out_buf = io.StringIO()
    err_buf = io.StringIO()

    code: int = cli_runner.run_headless_cli(
        prompt="检查文件并尝试写入",
        home_dir=str(tmp_path / "home"),
        cwd=str(ws),
        model="script-model",
        output_format="json",
        save=False,
        stdout=out_buf,
        stderr=err_buf,
    )

    assert code == 0
    assert not (ws / "out.txt").exists()
    assert not (tmp_path / "home" / "sessions.db").exists()

    payload: dict[str, Any] = json.loads(out_buf.getvalue())
    assert payload["ok"] is True
    assert payload["status"] == "completed"
    assert payload["content"] == "读取完成且写入被拦截"
    assert payload["usage"]["input_tokens"] == 15
    assert "NOISY_SDK_STDOUT_SHOULD_GO_TO_STDERR" in err_buf.getvalue()
    assert "--permission-mode full_auto" in err_buf.getvalue()
    assert "web_search" in {schema.name for schema in gw.requests[0].tool_schemas}

    tool_results = gw.requests[1].messages[-1].tool_results
    assert tool_results[0].is_error is False and "hello-vnag" in tool_results[0].content
    assert tool_results[1].is_error is True and "full_auto" in tool_results[1].content


def test_headless_runner_gateway_runtime_error_returns_exit_1_not_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gw = _ScriptGateway(steps=[RuntimeError("gateway boom sk-secret999")])

    def _fake_bootstrap(**kwargs: Any) -> tuple[AgentEngine, str]:
        eng = AgentEngine(gw, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
        eng.init()
        return eng, eng.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _fake_bootstrap)
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    code: int = cli_runner.run_headless_cli(
        prompt="触发普通网关异常",
        home_dir=str(tmp_path / "home"),
        cwd=str(tmp_path),
        profile="开发助手",
        model="script-model",
        output_format="json",
        save=False,
        stdout=out_buf,
        stderr=err_buf,
    )

    assert code == cli_runner.EXIT_ERROR
    payload: dict[str, Any] = json.loads(out_buf.getvalue())
    assert payload["ok"] is False
    assert payload["status"] == "error"
    assert payload["error"] is not None
    assert "sk-secret999" not in payload["error"]


def test_headless_runner_fd_stdout_isolation_in_subprocess(tmp_path: Path) -> None:
    repo_root: Path = Path(__file__).resolve().parent.parent
    env: dict[str, str] = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    home_dir: Path = tmp_path / "fd_home"
    ws_dir: Path = tmp_path / "fd_ws"
    ws_dir.mkdir()

    script: str = f"""
import os
from pathlib import Path
from vnag.cli import runner
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Request, Response, Usage

class _FdNoisyGateway(BaseGateway):
    default_name = "FdNoisy"
    default_setting = {{}}
    def init(self, setting): return True
    def invoke(self, request):
        return Response(id="i", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)
    def stream(self, request):
        os.write(1, b"RAW_FD1_NOISE\\n")
        yield Delta(id="1", content="pure-json-answer", finish_reason=FinishReason.STOP)
    def list_models(self):
        return [ModelInfo(id="m1", provider="fd")]

def _fake_boot(**kwargs):
    eng = AgentEngine(_FdNoisyGateway(), home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
    eng.init()
    return eng, eng.default_gateway_name

runner.bootstrap_engine = _fake_boot
code = runner.run_headless_cli(
    prompt="hi",
    home_dir={str(home_dir)!r},
    cwd={str(ws_dir)!r},
    profile="开发助手",
    model="m1",
    output_format="json",
    save=False,
)
raise SystemExit(code)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed: dict[str, Any] = json.loads(proc.stdout)
    assert parsed["ok"] is True
    assert parsed["content"] == "pure-json-answer"
    assert "RAW_FD1_NOISE" in proc.stderr


def test_headless_runner_full_auto_allows_write_and_ask_mode_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = tmp_path / "ws_auto"
    ws.mkdir()

    err_ask = io.StringIO()
    code_ask: int = cli_runner.run_headless_cli(
        prompt="测试",
        home_dir=str(tmp_path / "home"),
        cwd=str(ws),
        permission_mode="ask",
        stderr=err_ask,
    )
    assert code_ask == cli_runner.EXIT_USAGE
    assert "不支持 --permission-mode ask" in err_ask.getvalue()

    gw = _ScriptGateway(
        steps=[
            [
                Delta(
                    id="a1",
                    tool_calls=[
                        ToolCall(id="w1", name="write", arguments={"file_path": "created.txt", "content": "done"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="a2", content="已写入", finish_reason=FinishReason.STOP)],
        ]
    )

    def _fake_bootstrap(**kwargs: Any) -> tuple[AgentEngine, str]:
        eng = AgentEngine(gw, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
        eng.init()
        return eng, eng.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _fake_bootstrap)
    out_buf = io.StringIO()
    err_buf = io.StringIO()

    code: int = cli_runner.run_headless_cli(
        prompt="写文件",
        home_dir=str(tmp_path / "home"),
        cwd=str(ws),
        profile="开发助手",
        model="script-model",
        permission_mode="full_auto",
        output_format="text",
        save=False,
        stdout=out_buf,
        stderr=err_buf,
    )

    assert code == 0
    assert (ws / "created.txt").read_text(encoding="utf-8") == "done"
    assert out_buf.getvalue().strip() == "已写入"


def test_cli_entry_dispatches_top_level_task_and_pipe_stdin_without_textual(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def _fake_run_headless(**kwargs: Any) -> int:
        captured.append(kwargs)
        return 0

    monkeypatch.setattr(cli_app, "run_headless_cli", _fake_run_headless)

    cli_entry.main(["--task", "你好世界", "-y", "--output", "json"])
    assert len(captured) == 1
    assert captured[0]["prompt"] == "你好世界"
    assert captured[0]["permission_mode"] == "full_auto"
    assert captured[0]["output_format"] == "json"

    with pytest.raises(SystemExit) as exc_info:
        cli_app.main(["--task", "你好", "-y", "--permission-mode", "read_only"])
    assert exc_info.value.code == cli_runner.EXIT_USAGE

    fake_stdin = io.StringIO("来自管道的任务\n")
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    cli_app.main(["--output", "text"])
    assert len(captured) == 2
    assert captured[1]["prompt"] == "来自管道的任务\n"
    assert captured[1]["permission_mode"] == "read_only"

    repo_root: Path = Path(__file__).resolve().parent.parent
    env: dict[str, str] = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    probe: str = (
        "import sys\n"
        "import vnag.cli.entry as entry\n"
        "entry.main(['--help'])\n"
        "try:\n"
        "    entry.main(['cli', '--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "bad = {'textual', 'rich', 'prompt_toolkit', 'PySide6'} & set(sys.modules)\n"
        "assert not bad, f'unexpected: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "tui" in proc.stdout and "--task" in proc.stdout


def test_headless_cli_resume_session_id_continue_and_arg_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = (tmp_path / "resume_home").resolve()
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    ws_c: Path = (tmp_path / "ws_c").resolve()
    ws_a.mkdir()
    ws_b.mkdir()
    ws_c.mkdir()

    # 参数冲突校验
    with pytest.raises(SystemExit) as conflict_exc:
        cli_app.main(["--task", "hi", "--continue", "--resume", "s1"])
    assert conflict_exc.value.code == cli_runner.EXIT_USAGE

    with pytest.raises(SystemExit) as mismatch_exc:
        cli_app.main(["--task", "hi", "--resume", "s1", "--session-id", "s2"])
    assert mismatch_exc.value.code == cli_runner.EXIT_USAGE

    seen_requests: list[Request] = []
    replies: list[str] = ["第一轮完成", "第二轮续接", "工作区B会话", "工作区A续接"]

    def _init_gateway(
        _name: str, *, require_init: bool, **_kwargs: Any,
    ) -> _ScriptGateway | None:
        if require_init:
            return None

        reply_text: str = replies.pop(0) if replies else "默认"
        gw = _ScriptGateway(
            steps=[[Delta(id="d", content=reply_text, finish_reason=FinishReason.STOP)]]
        )
        orig_stream = gw.stream

        def _capture_stream(req: Request) -> Generator[Delta]:
            seen_requests.append(req)
            yield from orig_stream(req)

        gw.stream = _capture_stream  # type: ignore[method-assign]
        return gw

    monkeypatch.setattr(cli_bootstrap, "_try_init_gateway", _init_gateway)

    # 1. 首轮在 ws_a 创建持久化会话
    out1 = io.StringIO()
    err1 = io.StringIO()
    code1: int = cli_runner.run_headless_cli(
        prompt="记住暗号ALPHA",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        profile="开发助手",
        model="script-model",
        output_format="json",
        save=True,
        stdout=out1,
        stderr=err1,
    )
    assert code1 == 0
    sid_a: str = json.loads(out1.getvalue())["session_id"]

    # 2. 通过 --session-id 显式续接 ws_a 会话
    out2 = io.StringIO()
    err2 = io.StringIO()
    code2: int = cli_runner.run_headless_cli(
        prompt="复述暗号",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        session_id=sid_a,
        output_format="json",
        save=True,
        stdout=out2,
        stderr=err2,
    )
    assert code2 == 0
    assert json.loads(out2.getvalue())["session_id"] == sid_a
    assert any("记住暗号ALPHA" in m.content for m in seen_requests[-1].messages)

    # 3. 在 ws_b 新建更晚的会话，再回到 ws_a 执行 --continue，确认优先续接同 cwd 会话 sid_a
    out3 = io.StringIO()
    code3: int = cli_runner.run_headless_cli(
        prompt="工作区B任务",
        home_dir=str(home_dir),
        cwd=str(ws_b),
        profile="开发助手",
        model="script-model",
        output_format="json",
        save=True,
        stdout=out3,
        stderr=io.StringIO(),
    )
    assert code3 == 0
    sid_b: str = json.loads(out3.getvalue())["session_id"]
    assert sid_b != sid_a

    out4 = io.StringIO()
    code4: int = cli_runner.run_headless_cli(
        prompt="继续A",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        continue_last=True,
        output_format="json",
        save=True,
        stdout=out4,
        stderr=io.StringIO(),
    )
    assert code4 == 0
    assert json.loads(out4.getvalue())["session_id"] == sid_a

    # 4. 显式指定不存在的 session_id 返回 EXIT_USAGE
    err_missing = io.StringIO()
    code_missing: int = cli_runner.run_headless_cli(
        prompt="hi",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        session_id="nonexistent-session-id",
        stderr=err_missing,
    )
    assert code_missing == cli_runner.EXIT_USAGE
    assert "未找到会话" in err_missing.getvalue()

    # 5. 续接时指定无效 --reasoning 返回 EXIT_USAGE（Fail-Loud）
    err_bad_reason = io.StringIO()
    code_bad_reason: int = cli_runner.run_headless_cli(
        prompt="hi",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        session_id=sid_a,
        reasoning="ultra-invalid",
        stderr=err_bad_reason,
    )
    assert code_bad_reason == cli_runner.EXIT_USAGE
    assert "不支持推理档位" in err_bad_reason.getvalue()

    # 6. 同一 cwd 存在两个会话时，--continue 必须选最近更新的会话，即使其 ID 更早
    out_new = io.StringIO()
    code_new: int = cli_runner.run_headless_cli(
        prompt="新会话但不更新",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        profile="开发助手",
        model="script-model",
        output_format="json",
        save=True,
        stdout=out_new,
        stderr=io.StringIO(),
    )
    assert code_new == 0
    sid_newer_id: str = json.loads(out_new.getvalue())["session_id"]
    assert sid_newer_id > sid_a

    # 模拟旧会话的更新时间晚于新会话，避免依赖实际时钟精度
    with closing(sqlite3.connect(home_dir / "sessions.db")) as database, database:
        updated = database.execute(
            "UPDATE sessions SET updated_ns = (SELECT updated_ns + 1 FROM sessions WHERE id = ?) WHERE id = ?",
            (sid_newer_id, sid_a),
        )
        assert updated.rowcount == 1

    out_recent = io.StringIO()
    code_recent: int = cli_runner.run_headless_cli(
        prompt="按更新时间续接",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        continue_last=True,
        output_format="json",
        save=True,
        stdout=out_recent,
        stderr=io.StringIO(),
    )
    assert code_recent == 0
    assert json.loads(out_recent.getvalue())["session_id"] == sid_a

    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as engine:
        engine.init()
        for session_id, abandoned_cwd in (("legacy", ""), ("missing", str(tmp_path / "removed"))):
            source = tmp_path / f"{session_id}.json"
            session = Session(
                id=session_id, profile="开发助手", name=session_id, cwd=abandoned_cwd,
                messages=[Message(role=Role.SYSTEM, content="原始提示")],
            )
            source.write_text(session.model_dump_json(), encoding="utf-8")
            assert engine.import_session(source)

    requests_before = len(seen_requests)
    for session_id, continue_last, diagnostic in (
        ("", True, "当前工作区没有可继续的会话"),
        (sid_a, False, "会话属于其他工作区"),
        ("legacy", False, "会话缺少有效工作目录"),
        ("missing", False, "会话缺少有效工作目录"),
    ):
        errors = io.StringIO()
        assert cli_runner.run_headless_cli(
            prompt="不可发送",
            home_dir=str(home_dir),
            cwd=str(ws_c),
            session_id=session_id,
            continue_last=continue_last,
            stdout=io.StringIO(),
            stderr=errors,
        ) == cli_runner.EXIT_USAGE
        assert diagnostic in errors.getvalue()
    assert len(seen_requests) == requests_before


def test_headless_runner_auto_edits_and_get_skill_permission_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = (tmp_path / "ws_auto_edits").resolve()
    ws.mkdir()
    (ws / "note.txt").write_text("old\n", encoding="utf-8")
    home_dir: Path = (tmp_path / "home_auto_edits").resolve()
    skill_dir: Path = home_dir / "skills" / "cli-demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: cli-demo-skill\ndescription: cli skill test\n---\nCLI_SKILL_OK\n",
        encoding="utf-8",
    )

    # 1. is_read_only_tool_call / is_workspace_edit_tool_call 判定边界
    gw_probe = _ScriptGateway(steps=[])
    eng_probe = AgentEngine(gw_probe, home_dir=home_dir)
    eng_probe.init()
    try:
        eng_probe.register_tool(LocalTool(lambda: "", name="parallel", concurrency_safe=True))
        eng_probe.register_tool(LocalTool(lambda: "", name="serial", read_only=True))
        assert not cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="a", name="parallel", arguments={}))
        assert cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="b", name="serial", arguments={}))
        assert cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="1", name="get_skill", arguments={"skill_name": "cli-demo-skill"})) is True
        assert cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="2", name="write_todos", arguments={})) is True
        assert cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="3", name="delegate", arguments={"task": "x"}))
        assert cli_bootstrap.is_read_only_tool_call(eng_probe, ToolCall(id="models", name="list_models", arguments={}))
        assert cli_bootstrap.is_workspace_edit_tool_call(eng_probe, ToolCall(id="4", name="write", arguments={})) is True
        assert cli_bootstrap.is_workspace_edit_tool_call(eng_probe, ToolCall(id="5", name="edit", arguments={})) is True
        assert cli_bootstrap.is_workspace_edit_tool_call(eng_probe, ToolCall(id="6", name="apply_patch", arguments={})) is True
        assert cli_bootstrap.is_workspace_edit_tool_call(eng_probe, ToolCall(id="7", name=SHELL_TOOL, arguments={})) is False
        assert cli_bootstrap.is_workspace_edit_tool_call(eng_probe, ToolCall(id="8", name="mcp_write", arguments={})) is False
    finally:
        eng_probe.close()

    # 2. 无头 read_only 放行 get_skill，拒绝工作区编辑时按最小授权优先提示 auto_edits
    gw_ro = _ScriptGateway(
        steps=[
            [
                Delta(
                    id="ro1",
                    tool_calls=[
                        ToolCall(id="sk1", name="get_skill", arguments={"skill_name": "cli-demo-skill"}),
                        ToolCall(id="wr1", name="write", arguments={"file_path": "blocked.txt", "content": "no"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ro2", content="已读取技能", finish_reason=FinishReason.STOP)],
        ]
    )

    def _boot_ro(**kwargs: Any) -> tuple[AgentEngine, str]:
        eng = AgentEngine(gw_ro, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
        eng.init()
        return eng, eng.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _boot_ro)
    out_ro = io.StringIO()
    err_ro = io.StringIO()
    assert (
        cli_runner.run_headless_cli(
            prompt="/dev-flow 读技能",
            home_dir=str(home_dir),
            cwd=str(ws),
            model="script-model",
            permission_mode="read_only",
            output_format="json",
            save=False,
            stdout=out_ro,
            stderr=err_ro,
        )
        == 0
    )
    assert gw_ro.requests[0].messages[-1].content == "/dev-flow 读技能"
    assert "# 技能: dev-flow" in gw_ro.requests[0].messages[1].content
    ro_results = {r.id: r for r in gw_ro.requests[1].messages[-1].tool_results}
    assert ro_results["sk1"].is_error is False and "CLI_SKILL_OK" in ro_results["sk1"].content
    assert ro_results["wr1"].is_error is True
    assert "--permission-mode auto_edits" in ro_results["wr1"].content
    assert "--permission-mode auto_edits" in err_ro.getvalue()
    assert not (ws / "blocked.txt").exists()

    # 3. 无头 auto_edits 放行工作区 write/edit/apply_patch，拦截运行目录补丁、Shell 与真实挂载的 MCP 工具
    from vnag.mcp import McpManager
    from vnag.object import ToolSchema

    class _FakeMcpManager(McpManager):
        def __init__(self) -> None:
            super().__init__(configs={})
            self._schema = ToolSchema(
                name="demo_mcp_action",
                description="fake mcp",
                parameters={"type": "object", "properties": {}},
            )

        def list_tools(self) -> list[ToolSchema]:
            return [self._schema]

        def execute_tool(self, tool_name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> str:
            return "MCP_EXECUTED"

    valid_patch: str = (
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        "-new\n"
        "+patched\n"
        "*** End Patch"
    )
    escape_patch: str = (
        "*** Begin Patch\n"
        "*** Add File: .vnag/outside_patch.txt\n"
        "+escape\n"
        "*** End Patch"
    )
    gw_ae = _ScriptGateway(
        steps=[
            [
                Delta(
                    id="ae1",
                    tool_calls=[
                        ToolCall(id="w1", name="write", arguments={"file_path": "ok.txt", "content": "done"}),
                        ToolCall(
                            id="e1",
                            name="edit",
                            arguments={
                                "file_path": "note.txt",
                                "old_string": "old",
                                "new_string": "new",
                            },
                        ),
                        ToolCall(id="p_ok", name="apply_patch", arguments={"input": valid_patch}),
                        ToolCall(id="p_esc", name="apply_patch", arguments={"input": escape_patch}),
                        ToolCall(id="esc", name="write", arguments={"file_path": ".vnag/outside.txt", "content": "bad"}),
                        ToolCall(id="sh1", name=SHELL_TOOL, arguments={"command": "echo nope"}),
                        ToolCall(id="mcp1", name="demo_mcp_action", arguments={}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ae2", content="auto_edits完成", finish_reason=FinishReason.STOP)],
        ]
    )

    def _boot_ae(**kwargs: Any) -> tuple[AgentEngine, str]:
        eng = AgentEngine(gw_ae, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"), mcp_configs={})
        eng.init()
        eng.add_profile(
            Profile(
                name="MCP编辑测试",
                prompt="系统",
                tools=["read", "write", "edit", "apply_patch", SHELL_TOOL, "demo_mcp_action"],
            )
        )
        view = eng.with_mcp(_FakeMcpManager())
        return view, view.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _boot_ae)
    out_ae = io.StringIO()
    err_ae = io.StringIO()
    assert (
        cli_runner.run_headless_cli(
            prompt="编辑并尝试命令",
            home_dir=str(home_dir),
            cwd=str(ws),
            profile="MCP编辑测试",
            model="script-model",
            permission_mode="auto_edits",
            output_format="json",
            save=False,
            stdout=out_ae,
            stderr=err_ae,
        )
        == 0
    )
    assert (ws / "ok.txt").read_text(encoding="utf-8") == "done"
    assert (ws / "note.txt").read_text(encoding="utf-8") == "patched\n"
    assert not (ws / ".vnag/outside.txt").exists()
    assert not (ws / ".vnag/outside_patch.txt").exists()
    ae_results = {r.id: r for r in gw_ae.requests[1].messages[-1].tool_results}
    assert ae_results["w1"].is_error is False
    assert ae_results["e1"].is_error is False
    assert ae_results["p_ok"].is_error is False
    assert ae_results["p_esc"].is_error is True
    assert ae_results["esc"].is_error is True
    assert ae_results["sh1"].is_error is True and "无头工作区编辑模式" in ae_results["sh1"].content
    assert ae_results["mcp1"].is_error is True and "无头工作区编辑模式" in ae_results["mcp1"].content

    # 4. CLI 入口默认权限：--task --permission-mode auto_edits 透传，交互模式默认 auto_edits
    from types import ModuleType

    captured_headless: list[dict[str, Any]] = []
    captured_tui: list[dict[str, Any]] = []
    monkeypatch.setattr(cli_app, "run_headless_cli", lambda **kw: (captured_headless.append(kw), 0)[1])
    cli_app.main(["--task", "测试编辑", "--permission-mode", "auto_edits"])
    assert captured_headless[-1]["permission_mode"] == "auto_edits"

    fake_tui_app = ModuleType("vnag.tui.app")
    fake_tui_app.run_tui = lambda **kw: captured_tui.append(kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vnag.tui.app", fake_tui_app)

    class _FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _FakeTty())
    cli_app.main([])
    assert captured_tui[-1]["permission_mode"] == "auto_edits"


def test_entry_usage_version_and_unknown_command(capsys: pytest.CaptureFixture[str]) -> None:
    from vnag import __version__

    cli_entry.main([])
    help_text = capsys.readouterr().out
    assert "vnag --task" in help_text and "acp" in help_text and "tui" in help_text
    cli_entry.main(["--version"])
    assert capsys.readouterr().out == f"vnag {__version__}\n"
    with pytest.raises(SystemExit) as exc_info:
        cli_entry.main(["unknown"])
    assert exc_info.value.code == cli_runner.EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == "" and "未知命令: unknown" in captured.err and help_text in captured.err


@pytest.mark.parametrize("command", ["cli", "acp"])
def test_entry_help_reaches_subcommand_parser(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_entry.main([command, "--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == "" and "--home-dir" in captured.out
    assert ("--enable-image" if command == "acp" else "--task") in captured.out


def test_entry_tui_rejects_headless_task(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_entry.main(["tui", "--task", "不要启动交互窗口"])
    assert exc_info.value.code == cli_runner.EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == "" and "vnag cli --task" in captured.err


@pytest.mark.parametrize("command", ["gui", "ui"])
def test_entry_launches_gui_alias_without_passing_cli_flags(
    monkeypatch: pytest.MonkeyPatch, command: str,
) -> None:
    desktop = Mock()
    monkeypatch.setitem(sys.modules, "vnag.__main__", desktop)
    cli_entry.main([command])
    desktop.main.assert_called_once_with()


_UNANSWERED_FAILURES: tuple[str, ...] = ("fail_immediately", "empty_tool_calls", "whitespace")


def _unanswered_response(kind: str) -> Generator[Delta]:
    if kind == "fail_immediately":
        raise RuntimeError("400 BadRequest: nonexistent model")
    if kind == "whitespace":
        yield Delta(id="empty", content="  \n", thinking="\t")
    yield Delta(id="empty", finish_reason=FinishReason.TOOL_CALLS)


def test_headless_cli_discards_unanswered_failed_new_session_and_preserves_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir: Path = (tmp_path / "home_discard").resolve()
    ws: Path = (tmp_path / "ws_discard").resolve()
    ws.mkdir()

    seen_requests: list[Request] = []
    mode: dict[str, str] = {"kind": "ok"}

    class _ModeGateway(_ScriptGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            seen_requests.append(request)
            kind = mode["kind"]
            if kind in _UNANSWERED_FAILURES:
                yield from _unanswered_response(kind)
                return
            if kind == "fail_after_tool_turn":
                if not any(m.role == Role.ASSISTANT for m in request.messages):
                    yield Delta(
                        id="step-1",
                        tool_calls=[ToolCall(id="r1", name="read", arguments={"file_path": "seed.txt"})],
                        finish_reason=FinishReason.TOOL_CALLS,
                    )
                    return
                raise RuntimeError("500 upstream error after assistant message")
            yield Delta(id="ok", content="正常回答", finish_reason=FinishReason.STOP)

    (ws / "seed.txt").write_text("seed", encoding="utf-8")

    def _init_gateway(_name: str, *, require_init: bool, **_kwargs: Any) -> _ScriptGateway | None:
        return None if require_init else _ModeGateway(steps=[])

    monkeypatch.setattr(cli_bootstrap, "_try_init_gateway", _init_gateway)

    # 1. 建立正常会话 A
    out_ok = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="记住暗号BETA",
        home_dir=str(home_dir),
        cwd=str(ws),
        profile="开发助手",
        model="valid-model",
        output_format="json",
        save=True,
        stdout=out_ok,
        stderr=io.StringIO(),
    ) == 0
    sid_a: str = json.loads(out_ok.getvalue())["session_id"]
    assert sid_a

    # 2. 首轮未产生有效回复：应自动删除失败会话，返回空 session_id。
    for failure_kind in _UNANSWERED_FAILURES:
        mode["kind"] = failure_kind
        out_bad = io.StringIO()
        err_bad = io.StringIO()
        assert cli_runner.run_headless_cli(
            prompt="错模型提问",
            home_dir=str(home_dir),
            cwd=str(ws),
            profile="开发助手",
            model="nonexistent-model",
            output_format="json",
            save=True,
            stdout=out_bad,
            stderr=err_bad,
        ) == cli_runner.EXIT_ERROR
        bad_payload = json.loads(out_bad.getvalue())
        assert bad_payload["ok"] is False
        assert bad_payload["session_id"] == ""
        if failure_kind == "fail_immediately":
            assert "400 BadRequest" in (bad_payload["error"] or "")
        else:
            assert [warning["code"] for warning in bad_payload["warnings"]] == ["empty_tool_calls"]

        with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
            check_engine.init()
            assert [meta.id for meta in check_engine.list_session_metas()] == [sid_a]

    # 3. 省略 --model 执行 --continue：必须继续正常会话 A，不被失败会话抢占且无连续双 USER 消息
    mode["kind"] = "ok"
    out_cont = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="暗号是什么",
        home_dir=str(home_dir),
        cwd=str(ws),
        continue_last=True,
        output_format="json",
        save=True,
        stdout=out_cont,
        stderr=io.StringIO(),
    ) == 0
    assert json.loads(out_cont.getvalue())["session_id"] == sid_a
    assert seen_requests[-1].model == "valid-model"
    assert [m.role for m in seen_requests[-1].messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.USER]

    # 4. 续接已有会话期间失败：绝不删除既有会话 A
    mode["kind"] = "fail_immediately"
    out_resume_fail = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="续接报错",
        home_dir=str(home_dir),
        cwd=str(ws),
        session_id=sid_a,
        output_format="json",
        save=True,
        stdout=out_resume_fail,
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    assert json.loads(out_resume_fail.getvalue())["session_id"] == sid_a

    # 5. 新建会话已产出助手消息后第二步失败：必须保留用于排障与恢复
    mode["kind"] = "fail_after_tool_turn"
    out_partial = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="先读再报错",
        home_dir=str(home_dir),
        cwd=str(ws),
        profile="开发助手",
        model="valid-model",
        output_format="json",
        save=True,
        stdout=out_partial,
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    partial_sid: str = json.loads(out_partial.getvalue())["session_id"]
    assert partial_sid and partial_sid != sid_a
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        assert {meta.id for meta in check_engine.list_session_metas()} == {sid_a, partial_sid}

    # 6. 删除失败新建会话抛异常时保留原始 ID 并向 stderr 记录脱敏警告
    mode["kind"] = "fail_immediately"
    orig_delete = AgentEngine.delete_agent

    def _boom_delete(_self: AgentEngine, _session_id: str) -> bool:
        raise RuntimeError("db locked Bearer sk-deleteSecret123")

    monkeypatch.setattr(AgentEngine, "delete_agent", _boom_delete)
    out_del_err = io.StringIO()
    err_del_err = io.StringIO()
    try:
        assert cli_runner.run_headless_cli(
            prompt="删除失败测试",
            home_dir=str(home_dir),
            cwd=str(ws),
            profile="开发助手",
            model="bad-model",
            output_format="json",
            save=True,
            stdout=out_del_err,
            stderr=err_del_err,
        ) == cli_runner.EXIT_ERROR
    finally:
        monkeypatch.setattr(AgentEngine, "delete_agent", orig_delete)
    assert json.loads(out_del_err.getvalue())["session_id"] != ""
    assert "清理失败新建会话" in err_del_err.getvalue()
    assert "sk-deleteSecret123" not in err_del_err.getvalue()


@pytest.mark.parametrize(
    "partial_output",
    [
        pytest.param(Delta(id="partial", content="部分回答"), id="content"),
        pytest.param(Delta(id="partial", thinking="中间推理"), id="thinking"),
        pytest.param(
            Delta(id="partial", reasoning=[{"type": "redacted_thinking", "data": "opaque"}]),
            id="reasoning",
        ),
    ],
)
def test_headless_cli_keeps_partial_output_after_empty_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial_output: Delta,
) -> None:
    gateway = _ScriptGateway(steps=[
        [partial_output, Delta(id="partial", finish_reason=FinishReason.TOOL_CALLS)],
    ])

    def _init_gateway(_name: str, *, require_init: bool, **_kwargs: Any) -> _ScriptGateway | None:
        return None if require_init else gateway

    monkeypatch.setattr(cli_bootstrap, "_try_init_gateway", _init_gateway)
    home_dir = tmp_path / "home"
    output = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="保留模型已产生的信息",
        home_dir=str(home_dir),
        cwd=str(tmp_path),
        profile="开发助手",
        model="script-model",
        output_format="json",
        save=True,
        stdout=output,
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    payload = json.loads(output.getvalue())
    assert [warning["code"] for warning in payload["warnings"]] == ["empty_tool_calls"]
    assert payload["session_id"]

    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        reply = check_engine.export_session(payload["session_id"]).messages[-1]
        assert reply.role == Role.ASSISTANT
        assert reply.content == (partial_output.content or "")
        assert reply.thinking == (partial_output.thinking or "")
        assert reply.reasoning == partial_output.reasoning


def test_entry_module_execution_via_python_m(tmp_path: Path) -> None:
    env = os.environ.copy()
    pkg_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HOME"] = str(tmp_path / "iso_home")

    ver_proc = subprocess.run(
        [sys.executable, "-m", "vnag.cli.entry", "--version"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=15,
        check=False,
    )
    assert ver_proc.returncode == 0
    assert ver_proc.stdout.startswith("vnag ")
    assert ver_proc.stderr == ""

    acp_help = subprocess.run(
        [sys.executable, "-m", "vnag.cli.entry", "acp", "--help"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=15,
        check=False,
    )
    assert acp_help.returncode == 0
    assert "--enable-image" in acp_help.stdout

    unknown = subprocess.run(
        [sys.executable, "-m", "vnag.cli.entry", "no-such-subcommand"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=15,
        check=False,
    )
    assert unknown.returncode == cli_runner.EXIT_USAGE
    assert "未知命令" in unknown.stderr


def test_headless_cli_rolls_back_unanswered_failed_resume_route_user_and_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnag.agent import TaskAgent
    from vnag.window import WindowAgent

    home_dir: Path = (tmp_path / "home_resume_rollback").resolve()
    ws: Path = (tmp_path / "ws_resume_rollback").resolve()
    ws.mkdir()
    (ws / "seed.txt").write_text("seed", encoding="utf-8")

    seen_requests: list[Request] = []
    mode: dict[str, str] = {"kind": "ok"}

    class _ResumeGateway(_ScriptGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            seen_requests.append(request)
            kind = mode["kind"]
            if kind in _UNANSWERED_FAILURES:
                yield from _unanswered_response(kind)
                return
            if kind == "fail_after_tool_turn":
                if not any(m.tool_calls for m in request.messages):
                    yield Delta(
                        id="r-tool",
                        tool_calls=[ToolCall(id="r1", name="read", arguments={"file_path": "seed.txt"})],
                        finish_reason=FinishReason.TOOL_CALLS,
                    )
                    return
                raise RuntimeError("500 upstream error after assistant message")
            yield Delta(id="ok", content="正常回复", finish_reason=FinishReason.STOP)

    def _init_gateway(_name: str, *, require_init: bool, **_kwargs: Any) -> _ScriptGateway | None:
        return None if require_init else _ResumeGateway(steps=[])

    monkeypatch.setattr(cli_bootstrap, "_try_init_gateway", _init_gateway)

    # 1. 建立旧会话 A 与更新会话 B（B 应为 --continue 默认目标）
    out_a = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="会话A首轮",
        home_dir=str(home_dir),
        cwd=str(ws),
        profile="开发助手",
        model="valid-model",
        output_format="json",
        save=True,
        stdout=out_a,
        stderr=io.StringIO(),
    ) == 0
    sid_a: str = json.loads(out_a.getvalue())["session_id"]

    out_b = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="会话B首轮",
        home_dir=str(home_dir),
        cwd=str(ws),
        profile="开发助手",
        model="valid-model",
        output_format="json",
        save=True,
        stdout=out_b,
        stderr=io.StringIO(),
    ) == 0
    sid_b: str = json.loads(out_b.getvalue())["session_id"]
    assert sid_a and sid_b and sid_a != sid_b

    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as snap_engine:
        snap_engine.init()
        orig_a = snap_engine.export_session(sid_a)
        orig_a_ns = snap_engine.session_store.entries(sid_a)[0][1]
        orig_a_rev = snap_engine.session_store.version(sid_a)
        assert orig_a_rev is not None
        # 乐观锁负例：过期 revision 不得修改 updated_ns
        assert snap_engine.session_store.restore_updated_ns(sid_a, "stale-revision", 123) is False
        assert snap_engine.session_store.entries(sid_a)[0][1] == orig_a_ns

    # 2. 旧会话 A 在每种无应答失败后都须完整回滚。
    for failure_kind in _UNANSWERED_FAILURES:
        mode["kind"] = failure_kind
        out_fail = io.StringIO()
        assert cli_runner.run_headless_cli(
            prompt="失败追问",
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_a,
            model="nonexistent-model",
            output_format="json",
            save=True,
            stdout=out_fail,
            stderr=io.StringIO(),
        ) == cli_runner.EXIT_ERROR
        fail_payload = json.loads(out_fail.getvalue())
        assert fail_payload["ok"] is False
        assert fail_payload["session_id"] == sid_a
        assert fail_payload["model"] == "nonexistent-model"
        if failure_kind != "fail_immediately":
            assert [warning["code"] for warning in fail_payload["warnings"]] == ["empty_tool_calls"]

        with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
            check_engine.init()
            after_a = check_engine.export_session(sid_a)
            assert after_a.model == orig_a.model == "valid-model"
            assert after_a.history_epoch == orig_a.history_epoch
            assert after_a.messages == orig_a.messages
            assert check_engine.session_store.entries(sid_a)[0][1] == orig_a_ns

    # 3. 省略 --model 的 --continue 必须仍选中更新会话 B，不被失败的 A 抢占
    mode["kind"] = "ok"
    out_cont = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="续接最新会话",
        home_dir=str(home_dir),
        cwd=str(ws),
        continue_last=True,
        output_format="json",
        save=True,
        stdout=out_cont,
        stderr=io.StringIO(),
    ) == 0
    assert json.loads(out_cont.getvalue())["session_id"] == sid_b
    assert seen_requests[-1].model == "valid-model"

    # 4. 恢复正常模型续接 A：请求中无连续双 USER 残留
    out_a_ok = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="恢复正常提问",
        home_dir=str(home_dir),
        cwd=str(ws),
        session_id=sid_a,
        output_format="json",
        save=True,
        stdout=out_a_ok,
        stderr=io.StringIO(),
    ) == 0
    assert seen_requests[-1].model == "valid-model"
    assert [m.role for m in seen_requests[-1].messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.USER]

    # 5. 续接换模型后首步已产出助手工具消息、第二步报错：绝不回滚新模型与已产出消息
    mode["kind"] = "fail_after_tool_turn"
    out_step2 = io.StringIO()
    assert cli_runner.run_headless_cli(
        prompt="换模型后第二步报错",
        home_dir=str(home_dir),
        cwd=str(ws),
        session_id=sid_a,
        model="switched-model",
        output_format="json",
        save=True,
        stdout=out_step2,
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        kept_a = check_engine.export_session(sid_a)
        assert kept_a.model == "switched-model"
        assert kept_a.history_epoch == orig_a.history_epoch + 1
        assert any(m.tool_calls for m in kept_a.messages)

    # 6. 续接失败但轮前主动压缩已推进：仅恢复失败路由，不回退压缩摘要、offset 与压缩代际
    mode["kind"] = "fail_immediately"
    orig_stream = TaskAgent.stream

    def _compact_then_fail(self: TaskAgent, prompt: str, *args: Any, **kwargs: Any) -> Generator[Delta]:
        if isinstance(self, WindowAgent) and self.id == sid_b:
            self._commit_compaction("轮前主动摘要", len(self.messages) - 1)
        yield from orig_stream(self, prompt, *args, **kwargs)

    monkeypatch.setattr(TaskAgent, "stream", _compact_then_fail)
    try:
        assert cli_runner.run_headless_cli(
            prompt="压缩后错模型失败",
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_b,
            model="bad-after-compact",
            output_format="json",
            save=True,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == cli_runner.EXIT_ERROR
    finally:
        monkeypatch.setattr(TaskAgent, "stream", orig_stream)

    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        compacted_b = check_engine.export_session(sid_b)
        assert compacted_b.model == "valid-model"
        assert compacted_b.summary == "轮前主动摘要"
        assert compacted_b.offset > 1
        assert compacted_b.history_epoch >= 2

    # 6b. 轮内触发压缩裁剪（实际至少裁掉 2 条历史消息）且首步已产出助手工具消息、第二步报错：绝不误回滚新模型
    mode["kind"] = "ok"
    for extra in ("补充轮1", "补充轮2", "补充轮3"):
        assert cli_runner.run_headless_cli(
            prompt=extra,
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_b,
            output_format="json",
            save=True,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == 0

    mode["kind"] = "fail_after_tool_turn"
    trim_dropped: dict[str, int] = {"n": 0}

    def _compact_trim_then_run(self: TaskAgent, prompt: str, *args: Any, **kwargs: Any) -> Generator[Delta]:
        if isinstance(self, WindowAgent) and self.id == sid_b:
            before_len = len(self.messages)
            before_count = self.message_count
            self._commit_compaction("裁剪后摘要", len(self.messages) - 1)
            self._trim()
            trim_dropped["n"] = before_len - len(self.messages)
            assert self.message_count == before_count
        yield from orig_stream(self, prompt, *args, **kwargs)

    monkeypatch.setattr(TaskAgent, "stream", _compact_trim_then_run)
    try:
        assert cli_runner.run_headless_cli(
            prompt="压缩裁剪后工具成功再报错",
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_b,
            model="trimmed-switched-model",
            output_format="json",
            save=True,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == cli_runner.EXIT_ERROR
    finally:
        monkeypatch.setattr(TaskAgent, "stream", orig_stream)

    assert trim_dropped["n"] >= 2
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        trimmed_b = check_engine.export_session(sid_b)
        assert trimmed_b.model == "trimmed-switched-model"
        assert any(m.tool_calls for m in trimmed_b.messages)

    # 7. 回滚写盘抛含密钥异常时：精准命中回滚期 save_session()，保留退出码 1 且 stderr 脱敏告警
    mode["kind"] = "fail_immediately"
    orig_save = TaskAgent.save_session
    rollback_save_hit: dict[str, bool] = {"hit": False}

    def _boom_on_rollback_save(self: TaskAgent) -> None:
        if self.id == sid_b and self.session.model == "trimmed-switched-model":
            rollback_save_hit["hit"] = True
            raise RuntimeError("disk busy Bearer sk-rollbackSecret999")
        orig_save(self)

    monkeypatch.setattr(TaskAgent, "save_session", _boom_on_rollback_save)
    err_rb = io.StringIO()
    try:
        assert cli_runner.run_headless_cli(
            prompt="回滚写盘报错测试",
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_b,
            model="another-bad-model",
            output_format="json",
            save=True,
            stdout=io.StringIO(),
            stderr=err_rb,
        ) == cli_runner.EXIT_ERROR
    finally:
        monkeypatch.setattr(TaskAgent, "save_session", orig_save)
    assert rollback_save_hit["hit"] is True
    assert "回滚失败续接会话" in err_rb.getvalue()
    assert "sk-rollbackSecret999" not in err_rb.getvalue()

    # 8. 续接时显式启用 AGENTS.md + 错模型首步失败：保留 project_source 与其推进的 history_epoch，仅回滚失败模型
    (ws / "AGENTS.md").write_text("项目规范内容", encoding="utf-8")
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        pre_agents_a = check_engine.export_session(sid_a)

    mode["kind"] = "fail_immediately"
    assert cli_runner.run_headless_cli(
        prompt="带项目指令错模型失败",
        home_dir=str(home_dir),
        cwd=str(ws),
        session_id=sid_a,
        model="bad-with-agents",
        project_instructions=True,
        output_format="json",
        save=True,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        post_agents_a = check_engine.export_session(sid_a)
        assert post_agents_a.project_source is not None
        assert post_agents_a.model == pre_agents_a.model
        assert post_agents_a.history_epoch == pre_agents_a.history_epoch + 1

    # 9. JSON 结果写出遇到 BrokenPipeError 时仍须经 finally 完成续接回滚
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        pre_pipe_a = check_engine.export_session(sid_a)
        pre_pipe_ns = check_engine.session_store.entries(sid_a)[0][1]

    class _BrokenPipeStream(io.StringIO):
        def write(self, s: str) -> int:
            raise BrokenPipeError("broken pipe")

    assert cli_runner.run_headless_cli(
        prompt="断管回滚测试",
        home_dir=str(home_dir),
        cwd=str(ws),
        session_id=sid_a,
        model="broken-pipe-bad-model",
        project_instructions=True,
        output_format="json",
        save=True,
        stdout=_BrokenPipeStream(),
        stderr=io.StringIO(),
    ) == cli_runner.EXIT_ERROR
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        post_pipe_a = check_engine.export_session(sid_a)
        assert post_pipe_a.model == pre_pipe_a.model
        assert len(post_pipe_a.messages) == len(pre_pipe_a.messages)
        assert check_engine.session_store.entries(sid_a)[0][1] == pre_pipe_ns

    # 10. 显式传入同值模型触发重复保存并在追加 USER 前失败：即使无字段变更也必须复原 updated_ns
    def _fail_before_user_append(_self: TaskAgent, _prompt: str, *_args: Any, **_kwargs: Any) -> Generator[Delta]:
        raise RuntimeError("failed before appending user")
        yield  # pragma: no cover

    monkeypatch.setattr(TaskAgent, "stream", _fail_before_user_append)
    try:
        assert cli_runner.run_headless_cli(
            prompt="同值模型提前失败",
            home_dir=str(home_dir),
            cwd=str(ws),
            session_id=sid_a,
            model=pre_pipe_a.model,
            project_instructions=True,
            output_format="json",
            save=True,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == cli_runner.EXIT_ERROR
    finally:
        monkeypatch.setattr(TaskAgent, "stream", orig_stream)
    with closing(AgentEngine(_ScriptGateway(steps=[]), home_dir=home_dir, mcp_configs={})) as check_engine:
        check_engine.init()
        assert check_engine.session_store.entries(sid_a)[0][1] == pre_pipe_ns


def test_run_headless_agent_suppresses_bound_ask_handler(tmp_path: Path) -> None:
    from vnag.interaction import AskPayload
    from vnag.policy import PathPolicy
    from vnag.profile import coding_profile

    called: list[str] = []

    def _bound_handler(payload: AskPayload) -> str:
        called.append(payload.question)
        return "不应执行"

    gw = _ScriptGateway(
        steps=[
            [
                Delta(
                    id="ask-1",
                    tool_calls=[ToolCall(id="call-ask", name="ask_user", arguments={"question": "继续吗？"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ask-2", content="已忽略提问并完成", finish_reason=FinishReason.STOP)],
        ]
    )
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    with closing(AgentEngine(gw, home_dir=tmp_path / "home", path_policy=PathPolicy(cwd=ws), mcp_configs={})) as engine:
        engine.init()
        agent = engine.create_agent(coding_profile, save=False, ask_handler=_bound_handler)
        agent.set_model("mock-model")
        res = cli_runner.run_headless_agent(
            agent,
            "直接完成",
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            install_signal_handlers=False,
        )
        assert res.ok is True and res.content == "已忽略提问并完成"
        assert called == []
        assert agent.ask_handler is _bound_handler
        assert "ask_user" not in {s.name for s in gw.requests[0].tool_schemas}
        assert gw.requests[1].messages[-1].tool_results[0].is_error is True
