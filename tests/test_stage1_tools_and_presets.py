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

from vnag import profile as profile_mod, spill
from vnag.agent import default_profile as agent_default_profile
from vnag.engine import default_profile as engine_default_profile
from vnag.local import LocalManager
from vnag.policy import PathPolicy, use_path_policy
from vnag.profile import (
    CODING_CORE_TOOLS,
    CODING_SYSTEM_PROMPT,
    IMAGE_READ_TOOL,
    build_coding_profile,
    build_coding_prompt,
    build_runtime_context,
    default_profile,
)
from vnag.tools import terminal_tools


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


def test_terminal_tools_exposes_only_run_shell() -> None:
    assert terminal_tools.run_shell_tool.name == "run_shell"
    for removed in ("get_system_info", "get_env_variable", "which_command"):
        assert not hasattr(terminal_tools, removed)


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
            "print('X' * 80000 + 'DETACHED_MAIN_DONE', flush=True)\n",
            encoding="utf-8",
        )
        spill_dir = workspace / "spill"
        try:
            with use_path_policy(PathPolicy(cwd=workspace)), spill.use_spill_dir(spill_dir):
                detached_out: str = terminal_tools.run_shell(
                    f'"{sys.executable}" "{detached_launcher}"',
                    timeout=5,
                )
            assert "DETACHED_MAIN_DONE" in detached_out
            assert "capture incomplete" in detached_out and "full output" not in detached_out
            assert not list(spill_dir.iterdir())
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


def test_core_tool_descriptions_and_schemas_are_concise_and_accurate(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    expected_14: tuple[str, ...] = (
        "read",
        "write",
        "edit",
        "apply_patch",
        "glob",
        "grep",
        "read_image",
        "run_shell",
        "web_search",
        "web_fetch",
        "write_todos",
        "ask_user",
        "delegate",
        "list_models",
    )
    internal_jargon: tuple[str, ...] = ("PathPolicy", "Wave ", "Phase ", "Spill")
    descriptions: dict[str, str] = {}

    assert set(mgr.tools.keys()) == set(expected_14)
    for name in expected_14:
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

    run_shell_desc: str = descriptions["run_shell"]
    assert "[exit code: N]" in run_shell_desc
    assert "</dev/null" in run_shell_desc
    assert "无系统沙箱" in run_shell_desc
    assert set(mgr.tools["delegate"].parameters["properties"]) == {"task", "gateway", "model", "reasoning_effort"}
    assert set(mgr.tools["list_models"].parameters["properties"]) == {"gateway"}


def test_coding_presets_runtime_context_spill_and_profile_builders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 独立硬编码期望名单，防止常量漂移导致自指假通过
    expected_core7: tuple[str, ...] = (
        "run_shell",
        "read",
        "write",
        "edit",
        "apply_patch",
        "glob",
        "grep",
    )

    assert CODING_CORE_TOOLS == expected_core7
    assert IMAGE_READ_TOOL == "read_image"
    assert CODING_SYSTEM_PROMPT.strip() != ""
    assert not hasattr(profile_mod, "CODING_EXEC_TOOLS")
    assert default_profile is engine_default_profile
    assert default_profile is agent_default_profile

    # spill.py 仅跳过自带上限控制的扁平核心工具 read 与 run_shell
    assert spill.DEFAULT_SPILL_SKIP_TOOLS == frozenset({"read", "run_shell"})

    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    for tool_name in (*expected_core7, IMAGE_READ_TOOL):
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

    assert "`run_shell`" in CODING_SYSTEM_PROMPT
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

    # build_coding_profile 构造正确且不改变 default_profile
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

    custom_profile = build_coding_profile(
        ws,
        name="coding-vision",
        include_image_read=True,
        max_iterations=80,
        temperature=0.2,
        max_tokens=8192,
        compaction_ratio=None,
        reasoning_effort="high",
    )
    assert custom_profile.name == "coding-vision"
    assert custom_profile.tools == [*expected_core7, IMAGE_READ_TOOL]
    assert custom_profile.max_iterations == 80
    assert custom_profile.compaction_ratio is None
    assert custom_profile.temperature == 0.2
    assert custom_profile.max_tokens == 8192
    assert custom_profile.reasoning_effort == "high"

    # 校验异常入参
    with pytest.raises(ValueError, match="name"):
        build_coding_profile(ws, name="   ")
    bad_iters_list: tuple[Any, ...] = (0, -1, True, 1.5)
    for bad_iters in bad_iters_list:
        with pytest.raises(ValueError, match="max_iterations"):
            build_coding_profile(ws, max_iterations=bad_iters)

    # default_profile 完全不受影响
    assert default_profile.model_dump() == orig_default_dump
