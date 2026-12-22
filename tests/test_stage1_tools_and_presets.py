from contextlib import suppress
from datetime import date
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
from typing import Any

import pytest

from vnag.engine import AgentEngine, default_profile
from vnag.gateway import BaseGateway
from vnag.local import LocalManager
from vnag.object import ModelInfo, Request, Response, ToolCall, ToolError
from vnag.path_policy import PathAccessError, PathPolicy, use_path_policy
from vnag.tools import (
    CODING_CORE_TOOLS,
    CODING_EXEC_TOOLS,
    CODING_SYSTEM_PROMPT,
    build_coding_profile,
    build_coding_prompt,
    build_runtime_context,
    code_tools,
    file_tools,
    presets,
    spill,
    terminal_tools,
)


class _DummyGateway(BaseGateway):
    default_name: str = "Dummy"
    default_setting: dict[str, Any] = {}

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Any:
        return iter(())

    def list_models(self) -> list[ModelInfo]:
        return []


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and f'"{pid}"' in proc.stdout

    stat_path: Path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        with suppress(OSError):
            raw: str = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen: int = raw.rfind(")")
            if rparen != -1:
                fields: list[str] = raw[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _force_kill_pid(pid: int) -> None:
    if sys.platform == "win32":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    else:
        with suppress(OSError):
            os.kill(pid, 9)


def _kill_and_wait(pid: int) -> None:
    if not _pid_alive(pid):
        return
    _force_kill_pid(pid)
    deadline: float = time.monotonic() + 2.0
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)


def _cleanup_pid_file(pid_file: Path) -> None:
    with suppress(OSError, ValueError):
        if pid_file.is_file():
            _kill_and_wait(int(pid_file.read_text(encoding="utf-8").strip()))


def _cleanup_ready_json(ready_file: Path) -> None:
    with suppress(OSError, ValueError, KeyError, json.JSONDecodeError):
        if ready_file.is_file():
            meta: dict[str, Any] = json.loads(ready_file.read_text(encoding="utf-8"))
            _kill_and_wait(int(meta["pid"]))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root: Path = (tmp_path / "workspace").resolve()
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def test_code_tools_exit_codes_stderr_timeout_and_path_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    ws.mkdir()
    outside.mkdir()

    policy: PathPolicy = PathPolicy(cwd=ws)
    with use_path_policy(policy):
        out_ok: str = code_tools.execute_code("print('hello-py')")
        assert out_ok == "hello-py\n[exit code: 0]"

        out_silent_zero: str = code_tools.execute_code("pass")
        assert out_silent_zero == "(no output)\n[exit code: 0]"

        out_silent_seven: str = code_tools.execute_code("import sys; sys.exit(7)")
        assert out_silent_seven == "(no output)\n[exit code: 7]"
        assert out_silent_seven != out_silent_zero

        out_stderr: str = code_tools.execute_code(
            "import sys; print('std-line'); print('err-line', file=sys.stderr); sys.exit(3)"
        )
        assert "std-line" in out_stderr
        assert "[stderr]\nerr-line" in out_stderr
        assert out_stderr.endswith("[exit code: 3]")

        cwd_out: str = code_tools.execute_code("import pathlib; print(pathlib.Path.cwd())")
        assert str(ws) in cwd_out
        assert cwd_out.endswith("[exit code: 0]")

        with pytest.raises(ToolError, match="超时"):
            code_tools.execute_code("import time; time.sleep(10)", timeout=1)

        bad_timeouts: tuple[Any, ...] = (0, -5, True, 0.5, None, "3")
        for bad_timeout in bad_timeouts:
            with pytest.raises(ToolError, match="timeout"):
                code_tools.execute_code("pass", timeout=bad_timeout)

        # execute_file 正常执行、静默非零退出、超时、缺失文件与目录拒绝
        ok_script: Path = ws / "ok.py"
        ok_script.write_text("print('from-file')\n", encoding="utf-8")
        assert code_tools.execute_file("ok.py") == "from-file\n[exit code: 0]"

        exit7_script: Path = ws / "exit7.py"
        exit7_script.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
        assert code_tools.execute_file("exit7.py") == "(no output)\n[exit code: 7]"

        slow_script: Path = ws / "slow.py"
        slow_script.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
        with pytest.raises(ToolError, match="超时"):
            code_tools.execute_file("slow.py", timeout=1)

        with pytest.raises(ToolError, match="文件不存在"):
            code_tools.execute_file("missing.py")

        (ws / "subdir").mkdir()
        with pytest.raises(ToolError, match="目录"):
            code_tools.execute_file("subdir")

        # execute_file 接入 PathPolicy 读边界：越界文件、越界 symlink 与 connect_*.json 均被拒绝
        outside_script: Path = outside / "escape.py"
        outside_script.write_text("print('escaped')\n", encoding="utf-8")
        cred_file: Path = ws / "connect_openai.json"
        cred_file.write_text('{"api_key": "sk-test"}', encoding="utf-8")

        for blocked in (str(outside_script), str(cred_file)):
            with pytest.raises(PathAccessError):
                code_tools.execute_file(blocked)
            with pytest.raises(ToolError):
                code_tools.execute_file_tool.execute({"path": blocked})

        escape_link: Path = ws / "link_escape.py"
        try:
            os.symlink(outside_script, escape_link)
        except OSError:
            escape_link_created: bool = False
        else:
            escape_link_created = True
        if escape_link_created:
            with pytest.raises(PathAccessError):
                code_tools.execute_file(str(escape_link))
            with pytest.raises(ToolError):
                code_tools.execute_file_tool.execute({"path": str(escape_link)})

        # 启动进程 OSError 转为 ToolError
        def _boom_run(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("cannot spawn")

        with monkeypatch.context() as mp:
            mp.setattr(subprocess, "run", _boom_run)
            with pytest.raises(ToolError, match="启动 Python 进程失败"):
                code_tools.execute_code("pass")


def test_code_tools_large_output_spill_preserves_trailing_exit_code(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    spill_dir: Path = home_dir / "spill" / "sess-code"
    ws.mkdir()
    home_dir.mkdir()

    big_script: Path = ws / "big_exit7.py"
    big_script.write_text(
        "import sys\n"
        "print('PY_HEAD_' + ('A' * 60000) + '_PY_TAIL')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )

    engine: AgentEngine = AgentEngine(
        _DummyGateway(),
        home_dir=home_dir,
        path_policy=PathPolicy(cwd=ws, home_dir=home_dir),
    )
    engine.init()

    res_code = engine.execute_tool(
        ToolCall(
            id="code-spill-1",
            name="code-tools_execute-code",
            arguments={
                "code": "import sys; print('CODE_HEAD_' + ('B' * 60000) + '_CODE_TAIL'); sys.exit(7)"
            },
        ),
        spill_dir=spill_dir,
    )
    assert res_code.is_error is False
    assert "CODE_HEAD_" in res_code.content
    assert "_CODE_TAIL" in res_code.content
    assert "Full output stored at:" in res_code.content
    assert res_code.content.endswith("\n[exit code: 7]")
    assert res_code.content.count("[exit code: 7]") == 1
    code_files: list[Path] = list(spill_dir.glob("*code-tools_execute-code.txt"))
    assert len(code_files) == 1
    assert code_files[0].read_text(encoding="utf-8").endswith("[exit code: 7]")

    res_file = engine.execute_tool(
        ToolCall(
            id="file-spill-1",
            name="code-tools_execute-file",
            arguments={"path": "big_exit7.py"},
        ),
        spill_dir=spill_dir,
    )
    assert res_file.is_error is False
    assert "PY_HEAD_" in res_file.content
    assert "_PY_TAIL" in res_file.content
    assert "Full output stored at:" in res_file.content
    assert res_file.content.endswith("\n[exit code: 7]")
    assert res_file.content.count("[exit code: 7]") == 1
    file_spills: list[Path] = list(spill_dir.glob("*code-tools_execute-file.txt"))
    assert len(file_spills) == 1
    assert file_spills[0].read_text(encoding="utf-8").endswith("[exit code: 7]")

    # 极小 Token 预算下仍保留末行 [exit code: 9]
    tiny_preview: str = spill.spill_tool_output(
        ("Z" * 2000) + "\n[exit code: 9]",
        spill_dir=spill_dir,
        tool_name="code-tools_execute-code",
        max_inline_tokens=10,
    )
    assert "Full output stored at:" in tiny_preview
    assert tiny_preview.endswith("\n[exit code: 9]")


def test_run_shell_reports_lingering_pipe_termination_notice(workspace: Path) -> None:
    child_pid_file: Path = workspace / "pipe_holder.pid"
    launcher: Path = workspace / "hold_pipe.py"
    launcher.write_text(
        "import pathlib, subprocess, sys\n"
        f"pid_file = pathlib.Path({str(child_pid_file)!r})\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "print('MAIN_DONE', flush=True)\n",
        encoding="utf-8",
    )
    cmd: str = (
        f'& "{sys.executable}" "{launcher}"'
        if sys.platform == "win32"
        else f'"{sys.executable}" "{launcher}"'
    )
    try:
        start_ts: float = time.monotonic()
        with use_path_policy(PathPolicy(cwd=workspace)):
            out: str = terminal_tools.run_shell(cmd, timeout=5)
        elapsed: float = time.monotonic() - start_ts

        assert elapsed < 10.0
        assert "MAIN_DONE" in out
        assert "lingering background processes" in out
        assert "redirect stdio" in out
        assert out.endswith("[exit code: 0]")
        assert child_pid_file.is_file()

        if sys.platform != "win32":
            assert "terminated lingering background processes" in out
            child_pid: int = int(child_pid_file.read_text(encoding="utf-8").strip())
            deadline: float = time.monotonic() + 3.0
            while _pid_alive(child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _pid_alive(child_pid)
    finally:
        _cleanup_pid_file(child_pid_file)

    # POSIX 下若后台子进程另建会话但未重定向管道，无法经原进程组杀除时应如实提示管道未关闭
    if sys.platform != "win32":
        detached_pid_file: Path = workspace / "detached_pipe_holder.pid"
        detached_launcher: Path = workspace / "hold_detached_pipe.py"
        detached_launcher.write_text(
            "import pathlib, subprocess, sys\n"
            f"pid_file = pathlib.Path({str(detached_pid_file)!r})\n"
            "child = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(15)'],\n"
            "    start_new_session=True,\n"
            ")\n"
            "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
            "print('DETACHED_MAIN_DONE', flush=True)\n",
            encoding="utf-8",
        )
        try:
            with use_path_policy(PathPolicy(cwd=workspace)):
                detached_out: str = terminal_tools.run_shell(
                    f'"{sys.executable}" "{detached_launcher}"',
                    timeout=5,
                )
            assert "DETACHED_MAIN_DONE" in detached_out
            assert "attempted to terminate lingering background processes" in detached_out
            assert "pipes remained open" in detached_out
            assert detached_out.endswith("[exit code: 0]")
        finally:
            _cleanup_pid_file(detached_pid_file)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 后台常驻保活专项回归")
@pytest.mark.parametrize(
    ("mode", "prefix"),
    [
        ("plain", ""),
        ("nohup", "nohup "),
        ("setsid", "setsid "),
    ],
)
def test_run_shell_preserves_redirected_background_tcp_service(
    workspace: Path,
    mode: str,
    prefix: str,
) -> None:
    ready_file: Path = workspace / f"svc_{mode}.json"
    server_script: Path = workspace / f"svc_{mode}.py"
    server_script.write_text(
        "import json, os, pathlib, socket, time\n"
        f"ready = pathlib.Path({str(ready_file)!r})\n"
        "srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "srv.bind(('127.0.0.1', 0))\n"
        "srv.listen(5)\n"
        "srv.settimeout(1.0)\n"
        "tmp = ready.with_suffix('.tmp')\n"
        "tmp.write_text(json.dumps({'pid': os.getpid(), 'port': srv.getsockname()[1]}), encoding='utf-8')\n"
        "tmp.replace(ready)\n"
        "deadline = time.monotonic() + 30.0\n"
        "while time.monotonic() < deadline:\n"
        "    try:\n"
        "        conn, _ = srv.accept()\n"
        "    except TimeoutError:\n"
        "        continue\n"
        "    with conn:\n"
        "        conn.sendall(b'PONG')\n",
        encoding="utf-8",
    )
    server_cmd: str = f"{shlex.quote(sys.executable)} {shlex.quote(str(server_script))}"
    shell_cmd: str = (
        f"{prefix}{server_cmd} </dev/null >/dev/null 2>&1 &\n"
        "for i in $(seq 1 60); do\n"
        f"  test -s {shlex.quote(str(ready_file))} && break\n"
        "  sleep 0.05\n"
        "done\n"
        f"test -s {shlex.quote(str(ready_file))}\n"
    )
    try:
        with use_path_policy(PathPolicy(cwd=workspace)):
            out: str = terminal_tools.run_shell(shell_cmd, timeout=10)

        assert out.endswith("[exit code: 0]")
        assert "lingering background processes" not in out
        assert ready_file.is_file()

        meta: dict[str, Any] = json.loads(ready_file.read_text(encoding="utf-8"))
        server_pid: int = int(meta["pid"])
        port: int = int(meta["port"])
        assert _pid_alive(server_pid)

        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as sock:
            assert sock.recv(16) == b"PONG"
        assert _pid_alive(server_pid)
    finally:
        _cleanup_ready_json(ready_file)


def test_legacy_file_tools_fail_loud_spill_and_backward_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    spill_dir: Path = (tmp_path / "home" / "spill" / "s1").resolve()
    ws.mkdir()
    (ws / "folder").mkdir()
    sample: Path = ws / "sample.txt"
    sample.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    binary_file: Path = ws / "bin.dat"
    binary_file.write_bytes(b"\x00\x01\x02")

    with use_path_policy(PathPolicy(cwd=ws)):
        # list_directory 缺目录、目标为文件与 OSError 均抛 ToolError
        with pytest.raises(ToolError, match="目录不存在"):
            file_tools.list_directory("no_such_dir")
        with pytest.raises(ToolError, match="不是一个有效的目录"):
            file_tools.list_directory("sample.txt")

        # read_file 缺文件、目标为目录与解码失败均抛 ToolError
        with pytest.raises(ToolError, match="文件不存在"):
            file_tools.read_file("missing.txt")
        with pytest.raises(ToolError, match="目录"):
            file_tools.read_file("folder")

        # read_file_snippet 参数非法、缺文件、目录与二进制均抛 ToolError
        with pytest.raises(ToolError, match="offset"):
            file_tools.read_file_snippet("sample.txt", offset=-1)
        with pytest.raises(ToolError, match="offset"):
            file_tools.read_file_snippet("sample.txt", offset=True)
        with pytest.raises(ToolError, match="limit"):
            file_tools.read_file_snippet("sample.txt", limit=0)
        with pytest.raises(ToolError, match="limit"):
            file_tools.read_file_snippet("sample.txt", limit=False)
        with pytest.raises(ToolError, match="文件不存在"):
            file_tools.read_file_snippet("missing.txt")
        with pytest.raises(ToolError, match="目录"):
            file_tools.read_file_snippet("folder")
        with pytest.raises(ToolError, match="二进制文件不可读"):
            file_tools.read_file_snippet("bin.dat")

        def _boom_load(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte")

        with monkeypatch.context() as mp:
            mp.setattr(file_tools, "_load_text_file", _boom_load)
            with pytest.raises(ToolError, match="读取文件"):
                file_tools.read_file("sample.txt")

    # spill.py 移除无界 file-tools_read-file，保留有界读与 run-shell
    assert "file-tools_read-file" not in spill.DEFAULT_SPILL_SKIP_TOOLS
    assert "file-tools_read" in spill.DEFAULT_SPILL_SKIP_TOOLS
    assert "file-tools_read-file-snippet" in spill.DEFAULT_SPILL_SKIP_TOOLS
    assert "terminal-tools_run-shell" in spill.DEFAULT_SPILL_SKIP_TOOLS

    large_body: str = "HEAD_MARK_" + ("X" * 60_000) + "_TAIL_MARK"
    spilled: str = spill.spill_tool_output(
        large_body,
        spill_dir=spill_dir,
        tool_name="file-tools_read-file",
        max_inline_tokens=160,
    )
    assert "Full output stored at:" in spilled
    assert "HEAD_MARK_" in spilled
    assert "_TAIL_MARK" in spilled
    assert len(list(spill_dir.glob("*file-tools_read-file.txt"))) == 1

    # 10 个旧版文件工具名全部保持注册并支持显式调用
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    legacy_names: tuple[str, ...] = (
        "file-tools_list-directory",
        "file-tools_read-file",
        "file-tools_read-file-snippet",
        "file-tools_write-file",
        "file-tools_delete-file",
        "file-tools_check-file",
        "file-tools_glob-files",
        "file-tools_search-content",
        "file-tools_replace-content",
        "file-tools_replace-line-block",
    )
    for name in legacy_names:
        assert mgr.get_tool(name) is not None

    with use_path_policy(PathPolicy(cwd=ws)):
        assert "sample.txt" in mgr.execute_tool("file-tools_list-directory", {"path": "."})
        assert "alpha" in mgr.execute_tool("file-tools_read-file", {"path": "sample.txt"})
        assert "beta" in mgr.execute_tool(
            "file-tools_read-file-snippet",
            {"path": "sample.txt", "offset": 1, "limit": 1},
        )
        assert "成功" in mgr.execute_tool(
            "file-tools_write-file",
            {"path": "created.txt", "content": "one\ntwo\n"},
        )
        assert "文件存在" in mgr.execute_tool("file-tools_check-file", {"path": "created.txt"})
        assert "created.txt" in mgr.execute_tool(
            "file-tools_glob-files",
            {"path": ".", "pattern": "*.txt"},
        )
        assert "created.txt" in mgr.execute_tool(
            "file-tools_search-content",
            {"path": ".", "content": "one"},
        )
        assert "成功替换" in mgr.execute_tool(
            "file-tools_replace-content",
            {"path": "created.txt", "old_content": "one", "new_content": "ONE"},
        )
        assert "成功替换" in mgr.execute_tool(
            "file-tools_replace-line-block",
            {"path": "created.txt", "start_line": 2, "end_line": 2, "new_content": "TWO"},
        )
        assert "成功删除" in mgr.execute_tool("file-tools_delete-file", {"path": "created.txt"})


def test_core_tool_descriptions_and_schemas_are_concise_and_accurate(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    inspected: tuple[str, ...] = (*CODING_EXEC_TOOLS, "code-tools_execute-file")
    internal_jargon: tuple[str, ...] = ("PathPolicy", "Wave ", "Phase ", "Spill")
    descriptions: dict[str, str] = {}

    for name in inspected:
        local_tool = mgr.get_tool(name)
        assert local_tool is not None
        schema = local_tool.get_schema()
        assert schema.name == name
        assert schema.description.strip()
        assert len(schema.description) < 350
        for banned in internal_jargon:
            assert banned not in schema.description
        assert schema.parameters.get("type") == "object"
        assert isinstance(schema.parameters.get("properties"), dict)
        descriptions[name] = schema.description

    run_shell_desc: str = descriptions["terminal-tools_run-shell"]
    assert "[exit code: N]" in run_shell_desc
    assert "</dev/null" in run_shell_desc
    assert "无系统沙箱" in run_shell_desc

    exec_code_desc: str = descriptions["code-tools_execute-code"]
    assert "sys.executable" in exec_code_desc
    assert "[exit code: N]" in exec_code_desc
    assert "无系统沙箱" in exec_code_desc

    exec_file_desc: str = descriptions["code-tools_execute-file"]
    assert "sys.executable" in exec_file_desc
    assert "[exit code: N]" in exec_file_desc
    assert "无系统沙箱" in exec_file_desc


def test_coding_presets_runtime_context_and_profile_builders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 独立硬编码期望名单，防止常量漂移导致自指假通过
    expected_core7: tuple[str, ...] = (
        "terminal-tools_run-shell",
        "file-tools_read",
        "file-tools_write-file",
        "file-tools_edit",
        "file-tools_apply-patch",
        "file-tools_glob",
        "file-tools_grep",
    )
    expected_core8: tuple[str, ...] = (*expected_core7, "code-tools_execute-code")

    assert presets.CODING_CORE_TOOLS == CODING_CORE_TOOLS == expected_core7
    assert presets.CODING_EXEC_TOOLS == CODING_EXEC_TOOLS == expected_core8
    assert presets.CODING_SYSTEM_PROMPT == CODING_SYSTEM_PROMPT

    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    for tool_name in expected_core8:
        assert mgr.get_tool(tool_name) is not None

    # Prompt 不得包含任何 Benchmark 题面专用词或过拟合特化词
    lowered_prompt: str = CODING_SYSTEM_PROMPT.lower()
    forbidden_terms: tuple[str, ...] = (
        "cython",
        "grpc",
        "kv-store",
        "financial",
        "pdf",
        "ocr",
        "portfolio",
        "sqlite",
        "query-optimize",
        "terminal-bench",
        "harbor",
        "deepseek",
        "50 步",
    )
    for term in forbidden_terms:
        assert term not in lowered_prompt

    assert "最小完整交付物" in CODING_SYSTEM_PROMPT
    assert "独立验收" in CODING_SYSTEM_PROMPT
    assert "立即停止" in CODING_SYSTEM_PROMPT
    assert "</dev/null" in CODING_SYSTEM_PROMPT

    # build_runtime_context 静态稳定、无动态时间戳、不触碰 ~/.vnag/ 且不暴露环境变量值
    ws: Path = (tmp_path / "proj").resolve()
    fake_home: Path = (tmp_path / "isolated_home").resolve()
    ws.mkdir()
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("VNAG_CANARY_API_KEY", "sk-canary-secret-value-999")

    ctx1: str = build_runtime_context(ws)
    ctx2: str = build_runtime_context(ws)
    assert ctx1 == ctx2
    assert str(ws) in ctx1
    assert sys.executable in ctx1
    assert f"- date: {date.today().isoformat()}" in ctx1
    assert re.search(r"\b\d{2}:\d{2}:\d{2}\b", ctx1) is None
    assert "sk-canary-secret-value-999" not in ctx1
    assert "VNAG_CANARY_API_KEY" not in ctx1
    assert not (fake_home / ".vnag").exists()

    ctx_no_date: str = build_runtime_context(ws, include_date=False)
    assert "- date:" not in ctx_no_date
    assert str(ws) in ctx_no_date

    assert build_coding_prompt(ws, include_runtime_context=False) == CODING_SYSTEM_PROMPT
    full_prompt: str = build_coding_prompt(ws)
    assert full_prompt.startswith(CODING_SYSTEM_PROMPT)
    assert ctx1 in full_prompt

    # build_coding_profile 两档切换正确，且不改变 default_profile
    orig_default_dump: dict[str, Any] = default_profile.model_dump()

    core_profile = build_coding_profile(ws)
    assert core_profile.name == "coding"
    assert core_profile.tools == list(expected_core7)
    assert core_profile.max_iterations == 200
    assert core_profile.compaction_ratio == 0.8
    assert core_profile.temperature is None
    assert core_profile.max_tokens is None
    assert core_profile.reasoning_effort is None
    assert str(ws) in core_profile.prompt

    exec_profile = build_coding_profile(
        ws,
        name="coding-exec",
        include_code_exec=True,
        max_iterations=80,
        temperature=0.2,
        max_tokens=8192,
        compaction_ratio=None,
        reasoning_effort="high",
    )
    assert exec_profile.name == "coding-exec"
    assert exec_profile.tools == list(expected_core8)
    assert exec_profile.max_iterations == 80
    assert exec_profile.compaction_ratio is None
    assert exec_profile.temperature == 0.2
    assert exec_profile.max_tokens == 8192
    assert exec_profile.reasoning_effort == "high"

    # 校验异常入参
    with pytest.raises(ValueError, match="name"):
        build_coding_profile(ws, name="   ")
    bad_iters_list: tuple[Any, ...] = (0, -1, True, 1.5)
    for bad_iters in bad_iters_list:
        with pytest.raises(ValueError, match="max_iterations"):
            build_coding_profile(ws, max_iterations=bad_iters)

    # default_profile 完全不受影响
    assert default_profile.model_dump() == orig_default_dump
