from collections.abc import Generator
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from vnag.cli import app as cli_app
from vnag.cli import bootstrap as cli_bootstrap
from vnag.cli import entry as cli_entry
from vnag.cli import runner as cli_runner
from vnag.constant import DeltaEvent, FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import (
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    Usage,
)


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
                    tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "a.txt"})],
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

    # Ubuntu/GNOME 导出的 socks:// 代理环境变量自动规范化为 httpx 可识别的 socks5://
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:7897/")
    monkeypatch.setenv("all_proxy", "SOCKS://127.0.0.1:7897/")
    cli_bootstrap._normalize_socks_proxy_env()
    assert os.environ["ALL_PROXY"] == "socks5://127.0.0.1:7897/"
    assert os.environ["all_proxy"] == "socks5://127.0.0.1:7897/"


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
                        ToolCall(id="c1", name="read", arguments={"path": "hello.txt"}),
                        ToolCall(id="c2", name="write", arguments={"path": "out.txt", "content": "x"}),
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
        profile="聊天助手",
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
    profile="聊天助手",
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
                        ToolCall(id="w1", name="write", arguments={"path": "created.txt", "content": "done"})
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
    ws_a.mkdir()
    ws_b.mkdir()

    # 参数冲突校验
    with pytest.raises(SystemExit) as conflict_exc:
        cli_app.main(["--task", "hi", "--continue", "--resume", "s1"])
    assert conflict_exc.value.code == cli_runner.EXIT_USAGE

    with pytest.raises(SystemExit) as mismatch_exc:
        cli_app.main(["--task", "hi", "--resume", "s1", "--session-id", "s2"])
    assert mismatch_exc.value.code == cli_runner.EXIT_USAGE

    seen_requests: list[Request] = []
    replies: list[str] = ["第一轮完成", "第二轮续接", "工作区B会话", "工作区A续接"]

    def _fake_bootstrap(**kwargs: Any) -> tuple[AgentEngine, str]:
        reply_text: str = replies.pop(0) if replies else "默认"
        gw = _ScriptGateway(
            steps=[[Delta(id="d", content=reply_text, finish_reason=FinishReason.STOP)]]
        )
        orig_stream = gw.stream

        def _capture_stream(req: Request) -> Generator[Delta]:
            seen_requests.append(req)
            yield from orig_stream(req)

        gw.stream = _capture_stream  # type: ignore[method-assign]
        eng = AgentEngine(gw, home_dir=kwargs["home_dir"], path_policy=kwargs.get("path_policy"))
        eng.init()
        return eng, eng.default_gateway_name

    monkeypatch.setattr(cli_runner, "bootstrap_engine", _fake_bootstrap)

    # 1. 首轮在 ws_a 创建持久化会话
    out1 = io.StringIO()
    err1 = io.StringIO()
    code1: int = cli_runner.run_headless_cli(
        prompt="记住暗号ALPHA",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        profile="聊天助手",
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
        profile="聊天助手",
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

    # 6. 同一 cwd 存在两个会话时，--continue 必须选最近更新（mtime 更晚）的旧 ID 会话而非仅按 ID 排序
    out_new = io.StringIO()
    code_new: int = cli_runner.run_headless_cli(
        prompt="新会话但不更新",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        profile="聊天助手",
        model="script-model",
        output_format="json",
        save=True,
        stdout=out_new,
        stderr=io.StringIO(),
    )
    assert code_new == 0
    sid_newer_id: str = json.loads(out_new.getvalue())["session_id"]
    assert sid_newer_id > sid_a

    # 人为抬高旧 ID 会话 sid_a 的 mtime（模拟旧会话刚刚被续写），验证 --continue 选中 sid_a
    older_file: Path = home_dir / "session" / f"{sid_a}.json"
    newer_file: Path = home_dir / "session" / f"{sid_newer_id}.json"
    newer_mtime: float = newer_file.stat().st_mtime
    os.utime(older_file, (newer_mtime + 60.0, newer_mtime + 60.0))

    out_mtime = io.StringIO()
    code_mtime: int = cli_runner.run_headless_cli(
        prompt="按更新时间续接",
        home_dir=str(home_dir),
        cwd=str(ws_a),
        continue_last=True,
        output_format="json",
        save=True,
        stdout=out_mtime,
        stderr=io.StringIO(),
    )
    assert code_mtime == 0
    assert json.loads(out_mtime.getvalue())["session_id"] == sid_a
