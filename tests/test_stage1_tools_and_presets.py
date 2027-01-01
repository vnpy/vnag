from contextlib import suppress
from datetime import date
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import pytest

from vnag import profile as profile_mod, spill
from vnag.local import LocalManager
from vnag.policy import PathPolicy, use_path_policy
from vnag.profile import (
    CODING_CORE_TOOLS,
    CODING_SYSTEM_PROMPT,
    CODING_TOOLS,
    IMAGE_READ_TOOL,
    SHELL_TOOL,
    WEB_TOOLS,
    build_coding_profile,
    build_coding_prompt,
    build_runtime_context,
    coding_profile,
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


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root: Path = (tmp_path / "workspace").resolve()
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def test_terminal_tools_exposes_the_platform_shell() -> None:
    expected = "pwsh" if sys.platform == "win32" else "bash"
    assert SHELL_TOOL == expected
    assert terminal_tools.shell_tool.name == expected
    for removed in ("run_shell_tool", "get_system_info", "get_env_variable", "which_command"):
        assert not hasattr(terminal_tools, removed)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 进程组和管道语义")
@pytest.mark.parametrize("detached", [False, True], ids=["same-group", "new-session"])
def test_shell_settles_when_a_child_holds_the_pipe(workspace: Path, detached: bool) -> None:
    child_pid_file = workspace / "child.pid"
    launcher = workspace / "hold_pipe.py"
    output_size = 80_000 if detached else 0
    launcher.write_text(
        "import pathlib, subprocess, sys\n"
        f"pid_file = pathlib.Path({str(child_pid_file)!r})\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        f"    start_new_session={detached!r},\n"
        ")\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        f"print('X' * {output_size} + 'MAIN_DONE', flush=True)\n",
        encoding="utf-8",
    )
    policy = PathPolicy(workspace, sandbox_mode="danger-full-access")
    spill_dir = workspace / "spill"
    try:
        start = time.monotonic()
        with use_path_policy(policy), spill.use_spill_dir(spill_dir):
            output = terminal_tools.shell_tool.execute({
                "command": shlex.join([sys.executable, str(launcher)]),
                "timeoutMs": 5_000,
            })

        assert time.monotonic() - start < 10
        assert isinstance(output, str)
        if detached:
            assert "MAIN_DONE\n\n[output truncated; full output: (unavailable)]" in output
            assert not list(spill_dir.iterdir())
        else:
            assert output == "MAIN_DONE\n"
            child_pid = int(child_pid_file.read_text(encoding="utf-8"))
            deadline = time.monotonic() + 3
            while _pid_alive(child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _pid_alive(child_pid)
    finally:
        _cleanup_pid_file(child_pid_file)


def test_core_tool_descriptions_and_schemas_are_concise_and_accurate(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    expected_tools: tuple[str, ...] = (
        "read",
        "write",
        "edit",
        "apply_patch",
        "glob",
        "grep",
        "read_image",
        SHELL_TOOL,
        "job_list",
        "job_output",
        "job_kill",
        "web_search",
        "web_fetch",
        "write_todos",
        "ask_user",
        "delegate",
        "list_models",
    )
    internal_jargon: tuple[str, ...] = ("PathPolicy", "Wave ", "Phase ", "Spill")

    assert set(mgr.tools.keys()) == set(expected_tools)
    for name in expected_tools:
        local_tool = mgr.get_tool(name)
        assert local_tool is not None
        schema = local_tool.get_schema()
        assert schema.name == name
        assert schema.description.strip()
        if name != SHELL_TOOL:
            assert len(schema.description) < 350
        for banned in internal_jargon:
            assert banned not in schema.description
        assert schema.parameters.get("type") == "object"
        assert isinstance(schema.parameters.get("properties"), dict)

    shell_schema = mgr.tools[SHELL_TOOL].get_schema()
    assert "workdir" in shell_schema.description
    assert "sandbox" in shell_schema.description
    assert set(shell_schema.parameters["properties"]) == {
        "description", "command", "timeoutMs", "workdir", "run_in_background", "sandbox_permissions", "justification",
    }
    assert shell_schema.parameters["required"] == ["description", "command"]
    assert set(mgr.tools["delegate"].parameters["properties"]) == {"task", "gateway", "model", "reasoning_effort"}
    assert set(mgr.tools["list_models"].parameters["properties"]) == {"gateway"}


def test_coding_presets_runtime_context_spill_and_profile_builders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 独立硬编码期望名单，防止常量漂移导致自指假通过
    expected_core_tools = (
        SHELL_TOOL,
        "read",
        "write",
        "edit",
        "apply_patch",
        "glob",
        "grep",
        "job_list",
        "job_output",
        "job_kill",
        IMAGE_READ_TOOL,
    )
    expected_coding_tools = (
        *expected_core_tools,
        *WEB_TOOLS,
        "write_todos",
        "ask_user",
        "delegate",
        "list_models",
    )

    assert CODING_CORE_TOOLS == expected_core_tools
    assert CODING_TOOLS == expected_coding_tools
    assert IMAGE_READ_TOOL == "read_image"
    assert CODING_SYSTEM_PROMPT.strip() != ""
    assert not hasattr(profile_mod, "CODING_EXEC_TOOLS")
    assert not hasattr(profile_mod, "default_profile")
    assert not hasattr(profile_mod, "agentic_profile")
    assert not hasattr(profile_mod, "LEGACY_PROFILES")

    assert spill.DEFAULT_SPILL_SKIP_TOOLS == frozenset({"read"})

    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")
    for tool_name in expected_core_tools:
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

    assert f"`{SHELL_TOOL}`" in CODING_SYSTEM_PROMPT
    assert "`job_output`" in CODING_SYSTEM_PROMPT
    assert "`read_image`" in CODING_SYSTEM_PROMPT
    assert "wait=true" in CODING_SYSTEM_PROMPT and "轮询" in CODING_SYSTEM_PROMPT
    assert "并行发出多个无依赖的只读工具调用" in CODING_SYSTEM_PROMPT
    assert "针对性验证" in CODING_SYSTEM_PROMPT
    assert "逐项核对" in CODING_SYSTEM_PROMPT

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

    # build_coding_profile 构造正确且不改变 coding_profile
    orig_coding_dump: dict[str, Any] = coding_profile.model_dump()

    full_profile = build_coding_profile(ws)
    assert full_profile.name == "coding"
    assert full_profile.tools == list(expected_coding_tools)
    assert full_profile.use_skills is True
    assert full_profile.max_iterations == 200
    assert full_profile.compaction_ratio == 0.8
    assert full_profile.temperature is None
    assert full_profile.max_tokens is None
    assert full_profile.reasoning_effort is None
    assert str(ws) in full_profile.prompt

    custom_profile = build_coding_profile(
        ws,
        name="coding-no-vision",
        include_image_read=False,
        allow_web=False,
        use_skills=False,
        max_iterations=80,
        temperature=0.2,
        max_tokens=8192,
        compaction_ratio=None,
        reasoning_effort="high",
    )
    assert custom_profile.name == "coding-no-vision"
    assert custom_profile.tools == [
        name for name in expected_coding_tools if name not in {IMAGE_READ_TOOL, *WEB_TOOLS}
    ]
    assert custom_profile.use_skills is False
    assert build_coding_profile(ws, include_image_read=True).tools == list(expected_coding_tools)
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

    # coding_profile 完全不受影响
    assert coding_profile.model_dump() == orig_coding_dump
