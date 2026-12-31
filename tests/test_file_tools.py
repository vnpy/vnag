from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import ToolContext, use_tool_context
from vnag.local import LocalTool
from vnag.object import ToolCall, ToolError
from vnag.policy import PathAccessError, PathMode, PathPolicy, use_path_policy
from vnag.spill import use_spill_dir
from vnag.tools import file_tools
from vnag.tools.helpers import file_patch, file_search


requires_directory_permissions = pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: -1)() == 0,
    reason="需要 POSIX 目录权限拒绝",
)


@pytest.fixture
def allowed_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root: Path = (tmp_path / "workspace").resolve()
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def test_file_tools_exposes_only_7_core_tools() -> None:
    removed_names: tuple[str, ...] = (
        "list_directory",
        "read_file",
        "read_file_snippet",
        "write_file",
        "delete_file",
        "check_file",
        "glob_files",
        "search_content",
        "replace_content",
        "replace_line_block",
    )
    for name in removed_names:
        assert not hasattr(file_tools, name)

    expected_tools: dict[str, str] = {
        "read_tool": "read",
        "write_tool": "write",
        "edit_tool": "edit",
        "apply_patch_tool": "apply_patch",
        "glob_tool": "glob",
        "grep_tool": "grep",
        "read_image_tool": "read_image",
    }
    for attr, tool_name in expected_tools.items():
        assert getattr(file_tools, attr).name == tool_name


def test_write_creates_overwrites_utf8_and_rejects_directory(allowed_root: Path) -> None:
    assert "Created file" in file_tools.write("nested/note.txt", "ascii-only\n")
    assert "1: ascii-only" in file_tools.read("nested/note.txt")

    # 覆盖写入包含中文的 UTF-8 文本不因旧文件纯 ASCII 报错
    assert "Updated file" in file_tools.write("nested/note.txt", "中文内容\n第二行\n")
    assert "1: 中文内容\n2: 第二行" in file_tools.read("nested/note.txt")

    (allowed_root / "a_dir").mkdir()
    with pytest.raises(ToolError, match="not a regular file"):
        file_tools.write("a_dir", "cannot overwrite dir")


@requires_directory_permissions
@pytest.mark.parametrize("existing", [False, True], ids=["create", "overwrite"])
def test_write_reports_target_when_staging_is_denied(allowed_root: Path, *, existing: bool) -> None:
    locked = allowed_root / "locked"
    locked.mkdir()
    target = locked / "note"
    if existing:
        target.write_bytes(b"old\n")
    locked.chmod(0o555)
    try:
        with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline")) as engine:
            engine.register_tool(file_tools.write_tool)
            result = engine.execute_tool(
                ToolCall(id="write", name="write", arguments={"file_path": "locked/note", "content": "new\n"})
            )
        assert result.is_error
        assert result.content == f'Error: cannot write "{target}": permission denied'
        if existing:
            assert target.read_bytes() == b"old\n"
        else:
            assert not target.exists()
        assert not list(locked.glob(".vnag-*.tmp"))
    finally:
        locked.chmod(0o755)


@requires_directory_permissions
def test_write_reports_both_failures_when_directory_permission_is_revoked(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = allowed_root / "note"
    target.write_bytes(b"old\n")
    replace = os.replace

    def revoke_permission(source: str, destination: Path) -> None:
        allowed_root.chmod(0o555)
        replace(source, destination)

    monkeypatch.setattr(os, "replace", revoke_permission)
    try:
        with pytest.raises(ToolError) as error:
            file_tools.write("note", "new\n")
        assert str(error.value) == (
            f'write failed (cannot write "{target}": permission denied) and temp cleanup failed (permission denied)'
        )
        assert target.read_bytes() == b"old\n"
        assert len(list(allowed_root.glob(".vnag-*.tmp"))) == 1
    finally:
        allowed_root.chmod(0o755)


@pytest.mark.parametrize("stage", ["first", "partial", "changed"])
def test_patch_reports_target_when_publication_is_denied(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    target = allowed_root / "note"
    target.write_bytes(b"old\n")
    first = allowed_root / "first"
    last = allowed_root / "last"
    replace = os.replace
    staged: list[Path] = []

    def deny_publication(source: str | Path, destination: str | Path) -> None:
        if destination == target:
            temporary = Path(source)
            assert temporary.read_bytes() == b"new\n"
            staged.append(temporary)
            if stage == "changed":
                # 写入被拒的同时，另一个进程也可能已经更新目标。
                target.write_bytes(b"other writer\n")
            raise PermissionError(errno.EPERM, "Operation not permitted", str(temporary))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", deny_publication)
    body = "*** Add File: first\n+ok\n" if stage == "partial" else ""
    patch = (
        f"*** Begin Patch\n{body}*** Update File: note\n-old\n+new\n"
        "*** Add File: last\n+skipped\n*** End Patch"
    )
    with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline")) as engine:
        engine.register_tool(file_tools.apply_patch_tool)
        result = engine.execute_tool(ToolCall(id="patch", name="apply_patch", arguments={"input": patch}))

    diagnostic = f'cannot write "{target}": permission denied'
    if stage == "partial":
        assert not result.is_error
        assert result.content == (
            f"Patch stopped after 1 of 3 operations.\nCompleted:\nA {first}\nFailed:\n"
            f"- operation 2 (update {target}, patch line 4): {diagnostic}\n"
            f"Not executed:\n- operation 3 (add {last})"
        )
        assert first.read_bytes() == b"ok\n"
    elif stage == "changed":
        assert not result.is_error
        assert result.content == (
            f"Patch stopped after 0 of 2 operations.\nOutcome unknown:\n"
            f"- operation 1 (update {target}, patch line 2): {diagnostic} — re-read the affected files before retrying\n"
            f"Not executed:\n- operation 2 (add {last})"
        )
    else:
        assert result.is_error
        assert result.content == (
            "Error: Patch rejected before any change (1 problems):\n"
            f"- operation 1 (update {target}, patch line 2): {diagnostic}"
        )
    assert len(staged) == 1 and not staged[0].exists()
    assert target.read_bytes() == (b"other writer\n" if stage == "changed" else b"old\n")
    assert not last.exists()


def test_waiting_write_cancels_without_blocking_read(allowed_root: Path) -> None:
    (allowed_root / "note").write_bytes(b"original")
    waiting = Event()
    cancelled = Event()

    def cancel_check() -> bool:
        waiting.set()
        return cancelled.is_set()

    def write() -> str:
        with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancel_check)):
            return file_tools.write("nested/new", "late")

    # 等待者必须在持锁方释放之前自行退出，读取不排队。
    with ThreadPoolExecutor(max_workers=2) as pool, file_patch._WRITE_LOCK:
        result = pool.submit(write)
        assert waiting.wait(2)
        assert "original" in pool.submit(file_tools.read, "note").result(timeout=2)
        cancelled.set()
        with pytest.raises(ToolError, match="取消"):
            result.result(timeout=2)

    assert not (allowed_root / "nested").exists()
    assert "Updated file" in file_tools.write("note", "next")


def test_cancelled_write_exits_before_resolving_target(allowed_root: Path) -> None:
    context = ToolContext(Mock(spec=AgentEngine), None, lambda: True)
    with use_tool_context(context), pytest.raises(ToolError, match="取消"):
        file_tools.write("../forbidden", "late")
    assert not file_patch._WRITE_LOCK.locked()


@pytest.mark.parametrize("tool", ["write", "edit", "apply_patch"])
def test_cancel_after_path_check_prevents_first_mutation(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, tool: str,
) -> None:
    target = allowed_root / "note"
    target.write_bytes(b"before\n")
    policy = PathPolicy(cwd=allowed_root)
    cancelled = Event()
    resolve = policy.resolve_file

    def cancel_after_resolve(path: str | Path, mode: PathMode) -> Path:
        assert file_patch._WRITE_LOCK.locked()
        resolved = resolve(path, mode)
        cancelled.set()
        return resolved

    monkeypatch.setattr(policy, "resolve_file", cancel_after_resolve)
    context = ToolContext(Mock(spec=AgentEngine), policy, cancelled.is_set)
    with use_tool_context(context), use_path_policy(policy):
        if tool == "apply_patch":
            result = file_tools.apply_patch("*** Begin Patch\n*** Delete File: note\n*** End Patch")
            assert "Patch stopped after 0 of 1 operations." in result
        else:
            with pytest.raises(ToolError, match="取消"):
                if tool == "write":
                    file_tools.write("nested/new", "late")
                else:
                    file_tools.edit("note", "before", "after")

    assert not (allowed_root / "nested").exists()
    assert target.read_bytes() == b"before\n"
    assert "updated successfully" in file_tools.edit("note", "before", "after")


def test_patch_stops_before_next_operation_on_cancellation(allowed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = allowed_root / "first"
    first.write_bytes(b"before\n")
    patch = (
        "*** Begin Patch\n*** Update File: first\n@@\n-before\n+after\n"
        "*** Add File: second\n+late\n*** End Patch"
    )
    cancelled = Event()
    replace = os.replace

    def replace_and_cancel(source: Path, target: Path) -> None:
        assert file_patch._WRITE_LOCK.locked()
        replace(source, target)
        cancelled.set()

    context = ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)
    with monkeypatch.context() as writes, use_tool_context(context):
        writes.setattr(os, "replace", replace_and_cancel)
        result = file_tools.apply_patch(patch)
    assert result == (
        f"Patch stopped after 1 of 2 operations.\nCompleted:\nM {first}\nNot executed:\n"
        f"- operation 2 (add {allowed_root / 'second'})"
    )
    assert first.read_bytes() == b"after\n"
    assert not (allowed_root / "second").exists()
    assert not list(allowed_root.glob(".*.tmp"))
    assert not file_patch._WRITE_LOCK.locked()


def test_patch_move_reports_retained_destination_when_delete_fails(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = allowed_root / "first"
    source.write_bytes(b"before\n")
    unlink = Path.unlink

    def fail_source_delete(path: Path, *, missing_ok: bool = False) -> None:
        if path == source:
            raise OSError("源文件无法删除")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_source_delete)
    patch = (
        "*** Begin Patch\n*** Update File: first\n"
        "*** Move to: second\n@@\n-before\n+after\n*** End Patch"
    )
    result = file_tools.apply_patch(patch)
    destination = allowed_root / "second"
    assert "源文件无法删除" in result
    assert f"destination {destination} was written; source {source} remains" in result
    assert source.read_bytes() == b"before\n"
    assert destination.read_bytes() == b"after\n"
    assert not file_patch._WRITE_LOCK.locked()


def test_file_tools_default_anchor_ignores_legacy_filesystem_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("outside-secret", encoding="utf-8")

    # 文件工具的权限由宿主控制，忽略旧版 tool_filesystem.json。
    vnag_dir: Path = workspace / ".vnag"
    vnag_dir.mkdir()
    (vnag_dir / "tool_filesystem.json").write_text(
        json.dumps({"read_allowed": [str(outside)], "write_allowed": [str(outside)]}),
        encoding="utf-8",
    )

    monkeypatch.chdir(workspace)

    assert "Created file" in file_tools.write("notes/todo.txt", "hello\n")
    assert "1: hello" in file_tools.read("notes/todo.txt")
    assert "notes/todo.txt" in file_tools.glob("**/*.txt")
    assert "Line 1: hello" in file_tools.grep("hello")

    assert "outside-secret" in file_tools.read(str(outside / "secret.txt"))
    with use_path_policy(PathPolicy(cwd=workspace, sandbox_mode="read-only")), pytest.raises(PathAccessError):
        file_tools.write(str(outside / "pwn.txt"), "x")
    with pytest.raises(PathAccessError):
        file_tools.read(".vnag/tool_filesystem.json")


def test_file_sandbox_checks_modes_and_canonical_roots(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = allowed_root.parent / "extra"
    extra.mkdir()
    target = extra / "note"
    monkeypatch.setattr("vnag.policy._temporary_roots", lambda: ())
    with pytest.raises(PathAccessError, match="workspace-write"):
        file_tools.write(str(target), "blocked")
    assert not target.exists()
    with use_path_policy(PathPolicy(allowed_root, additional_writable_roots=[extra])):
        file_tools.write(str(target), "allowed")
    with use_path_policy(PathPolicy(allowed_root, sandbox_mode="danger-full-access")):
        file_tools.edit(str(target), "allowed", "updated")
    assert target.read_bytes() == b"updated"


def test_file_sandbox_protects_credentials_in_all_modes(allowed_root: Path) -> None:
    for mode in ("read-only", "workspace-write", "danger-full-access"):
        with use_path_policy(PathPolicy(allowed_root, sandbox_mode=mode)):
            for path in ("connect_openai.json", ".vnag/session"):
                with pytest.raises(PathAccessError):
                    file_tools.read(path)
                with pytest.raises(PathAccessError):
                    file_tools.write(path, "x")
                with pytest.raises(PathAccessError):
                    file_tools.edit(path, "x", "y")
    assert not list(allowed_root.iterdir())


@pytest.mark.parametrize("search", [file_tools.glob_tool, file_tools.grep_tool])
@pytest.mark.parametrize("path", ["", "  ", "\ufeff"])
def test_search_rejects_blank_path(allowed_root: Path, search: LocalTool, path: str) -> None:
    with pytest.raises(ToolError, match="path must be a non-empty string"):
        search.execute({"pattern": "needle", "path": path})


@pytest.mark.parametrize(
    ("search", "arguments", "field"),
    [
        (file_tools.glob_tool, {}, "pattern"),
        (file_tools.glob_tool, {"pattern": False}, "pattern"),
        (file_tools.glob_tool, {"pattern": "x", "path": None}, "path"),
        (file_tools.grep_tool, {}, "pattern"),
        (file_tools.grep_tool, {"pattern": 1}, "pattern"),
        (file_tools.grep_tool, {"pattern": "x", "path": 1}, "path"),
        (file_tools.grep_tool, {"pattern": "x", "include": None}, "include"),
        (file_tools.grep_tool, {"pattern": "x", "include": False}, "include"),
        (file_tools.grep_tool, {"pattern": "x", "include": []}, "include"),
    ],
)
def test_search_rejects_invalid_argument_types(
    search: LocalTool, arguments: dict[str, Any], field: str,
) -> None:
    with pytest.raises(ToolError, match=field):
        search.execute(arguments)


@pytest.mark.parametrize(
    ("search", "fields"),
    [(file_tools.glob_tool, ["pattern", "path"]), (file_tools.grep_tool, ["pattern", "path", "include"])],
)
def test_search_tools_register_read_only_string_parameters(search: LocalTool, fields: list[str]) -> None:
    schema = search.get_schema().parameters
    assert search.read_only and search.concurrency_safe
    assert schema["required"] == ["pattern"]
    assert list(schema["properties"]) == fields
    for spec in schema["properties"].values():
        assert spec["type"] == "string" and "description" in spec
        assert "default" not in spec and "anyOf" not in spec


@pytest.mark.parametrize(
    ("search", "arguments", "message"),
    [
        (file_tools.glob_tool, {"pattern": ""}, "pattern must be a non-empty string"),
        (file_tools.glob_tool, {"pattern": " \t"}, "pattern must be a non-empty string"),
        (file_tools.glob_tool, {"pattern": "\ufeff"}, "pattern must be a non-empty string"),
        (file_tools.grep_tool, {"pattern": ""}, "pattern must be a non-empty string"),
        (file_tools.grep_tool, {"pattern": "x", "include": "  "}, "include must be a non-empty glob"),
        (file_tools.grep_tool, {"pattern": "x", "include": "!*.ts"}, "negated patterns"),
        (file_tools.grep_tool, {"pattern": "x", "include": "*.ts,*.js"}, "comma-separated list"),
    ],
)
def test_search_validates_argument_values_before_spawning(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
    search: LocalTool, arguments: dict[str, str], message: str,
) -> None:
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(ToolError, match=message):
        search.execute(arguments)
    start.assert_not_called()


@pytest.mark.parametrize("path", [".git", ".git/hooks"])
def test_glob_excludes_explicit_vcs_root(allowed_root: Path, path: str) -> None:
    (allowed_root / ".git" / "hooks").mkdir(parents=True)
    (allowed_root / ".git" / "config").touch()
    (allowed_root / ".git" / "hooks" / "sample").touch()
    assert file_tools.glob("*", path=path) == "No files found"


@pytest.mark.parametrize("search", [file_tools.glob, file_tools.grep])
def test_search_precancelled_does_not_resolve_rg(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, search: Callable[[str], str],
) -> None:
    locate = Mock()
    start = Mock()
    monkeypatch.setattr(file_search, "_rg_path", locate)
    monkeypatch.setattr(subprocess, "Popen", start)
    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, lambda: True)):
        with pytest.raises(ToolError, match="was aborted before completion"):
            search("*")
    locate.assert_not_called()
    start.assert_not_called()


def test_search_cancelled_while_locating_rg_does_not_spawn(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = Event()

    def locate() -> str:
        cancelled.set()
        return "rg"

    start = Mock()
    monkeypatch.setattr(file_search, "_rg_path", locate)
    monkeypatch.setattr(subprocess, "Popen", start)
    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)):
        with pytest.raises(ToolError, match="glob was aborted before completion"):
            file_tools.glob("*")
    assert cancelled.is_set()
    start.assert_not_called()


def test_grep_cancellation_reaps_the_started_process(allowed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    processes: list[subprocess.Popen[bytes]] = []
    start = subprocess.Popen

    def start_and_cancel(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process = start(*args, **kwargs)
        processes.append(process)
        return process

    (allowed_root / "note").write_bytes(b"needle\n" * 20_000)
    monkeypatch.setattr(subprocess, "Popen", start_and_cancel)
    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, lambda: bool(processes))):
        with pytest.raises(ToolError, match="grep was aborted before completion"):
            file_tools.grep_tool.execute({"pattern": "needle"})

    process, = processes
    assert process.returncode is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed


@pytest.mark.parametrize("search", [file_tools.glob, file_tools.grep])
def test_cancelled_search_stops_before_spilling_results(
    allowed_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search: Callable[[str], str],
) -> None:
    cancelled = Event()
    policy = PathPolicy(allowed_root)
    original = policy.resolve_search
    spill_dir = tmp_path / "spill"

    def cancel_on_result(path: str | Path) -> Path:
        if Path(path) == Path("first"):
            cancelled.set()
        return original(path)

    monkeypatch.setattr(policy, "resolve_search", cancel_on_result)
    if search is file_tools.glob:
        output = "first\n" + "item\n" * 100
    else:
        output = "\n".join(_rg_match("first", number, "needle") for number in range(1, 252))
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(0, output, "")))

    with (
        use_path_policy(policy), use_spill_dir(spill_dir),
        use_tool_context(ToolContext(Mock(spec=AgentEngine), policy, cancelled.is_set)),
        pytest.raises(ToolError, match="was aborted before completion"),
    ):
        search("needle")
    assert cancelled.is_set() and not spill_dir.exists()


def test_search_reports_missing_executable(allowed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (allowed_root / "visible.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=FileNotFoundError("ripgrep")))
    with pytest.raises(ToolError, match="grep could not start its search command"):
        file_tools.grep("needle")
    with pytest.raises(ToolError, match="glob could not start its search command"):
        file_tools.glob("*.txt")


def test_search_reports_cancellation_when_rg_launch_fails(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = Event()

    def fail_to_launch(*_args: object, **_kwargs: object) -> None:
        cancelled.set()
        raise OSError("ripgrep failed to start")

    monkeypatch.setattr(subprocess, "Popen", fail_to_launch)
    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)):
        with pytest.raises(ToolError, match="grep was aborted before completion"):
            file_tools.grep("needle")


def test_glob_and_grep_filter_runtime_credentials(allowed_root: Path) -> None:
    (allowed_root / ".vnag").mkdir()
    (allowed_root / "sub").mkdir()
    for path in ("sub/ok.txt", "connect_openai.json", ".vnag/mcp_config.json"):
        (allowed_root / path).write_text("shared-needle\n", encoding="utf-8")

    safe_path = str(Path("sub") / "ok.txt")
    assert file_tools.glob("**/*") == safe_path
    assert file_tools.grep("shared-needle") == f"Found 1 match\n\n{safe_path}\nLine 1: shared-needle"

    for path in ("connect_openai.json", ".vnag/mcp_config.json"):
        with pytest.raises(PathAccessError):
            file_tools.glob("*", path)
        with pytest.raises(PathAccessError):
            file_tools.grep("shared-needle", path)


def test_glob_and_grep_filter_escaping_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()

    safe_file: Path = workspace / "ok.txt"
    safe_file.write_text("shared-needle\n", encoding="utf-8")
    outside_secret: Path = outside / "escape_secret.txt"
    outside_secret.write_text("shared-needle\n", encoding="utf-8")

    try:
        os.symlink(outside_secret, workspace / "escape_file.txt")
        os.symlink(outside, workspace / "escape_dir")
    except OSError:
        pytest.skip("当前环境无创建符号链接权限")

    monkeypatch.chdir(workspace)

    globbed: str = file_tools.glob("**/*")
    assert "ok.txt" in globbed
    assert "escape_secret.txt" not in globbed
    assert "escape_file.txt" not in globbed

    searched: str = file_tools.grep("shared-needle")
    assert "ok.txt" in searched
    assert "escape_secret.txt" not in searched
    assert "escape_file.txt" not in searched


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction 遍历过滤专项测试")
def test_glob_and_grep_filter_windows_junction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()

    safe_file: Path = workspace / "ok.txt"
    safe_file.write_text("shared-needle\n", encoding="utf-8")
    (outside / "escape_secret.txt").write_text("shared-needle\n", encoding="utf-8")

    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(workspace / "junc_out"), str(outside)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"无法创建 NTFS junction: {proc.stderr}")

    monkeypatch.chdir(workspace)

    globbed: str = file_tools.glob("**/*")
    assert "ok.txt" in globbed
    assert "escape_secret.txt" not in globbed

    searched: str = file_tools.grep("shared-needle")
    assert "ok.txt" in searched
    assert "escape_secret.txt" not in searched


def test_file_tools_respects_active_use_path_policy(tmp_path: Path) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    spill_dir: Path = (tmp_path / "home" / "sessions" / "s1" / "spill").resolve()
    workspace.mkdir()
    spill_dir.mkdir(parents=True)
    spill_file: Path = spill_dir / "out.txt"
    spill_file.write_text("spilled-body\n", encoding="utf-8")

    policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=tmp_path / "home",
    )
    with use_path_policy(policy):
        assert "1: spilled-body" in file_tools.read(str(spill_file))
        with pytest.raises(PathAccessError, match="spill"):
            file_tools.write(str(spill_file), "mutate")


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("{alpha,beta}.txt", {"alpha.txt", "beta.txt", "sub/alpha.txt"}),
        ("**/a?pha.t[xy]t", {"alpha.txt", "sub/alpha.txt"}),
        ("{alpha,{beta,gamma}}.txt", {"alpha.txt", "beta.txt", "gamma.txt", "sub/alpha.txt"}),
        ("missing*.txt", set()),
    ],
)
def test_glob_patterns(allowed_root: Path, pattern: str, expected: set[str]) -> None:
    (allowed_root / "sub").mkdir()
    for name in ("alpha.txt", "beta.txt", "gamma.txt", "alpha.csv", "sub/alpha.txt"):
        (allowed_root / name).touch()

    output = file_tools.glob(pattern)
    matched = set() if output == "No files found" else {Path(line).as_posix() for line in output.splitlines()}
    assert matched == expected


def test_search_patterns_are_relative_to_the_session_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = tmp_path / "session"
    process_cwd = tmp_path / "process"
    process_cwd.mkdir()
    monkeypatch.chdir(process_cwd)

    for root, name in (
        (session, "src/note.ts"), (session, "src/deeper/decoy.ts"),
        (session, "elsewhere/src/decoy.ts"), (process_cwd, "src/not-in-session.ts"),
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle\n", encoding="utf-8")

    note = str(Path("src") / "note.ts")
    match = f"{note}\nLine 1: needle"
    with use_path_policy(PathPolicy(cwd=session)):
        assert file_tools.glob("src/*.ts") == note
        assert file_tools.glob("src/*.ts", path="src") == note
        assert file_tools.glob("src/*.ts", path=".") == f".{os.sep}{note}"
        assert file_tools.glob("src/*.ts", path=str(session)) == note
        assert file_tools.grep("needle", include="src/*.ts") == f"Found 1 match\n\n{match}"
        assert file_tools.grep("needle", path="src", include="src/*.ts") == f"Found 1 match\n\n{match}"
        assert file_tools.grep("needle", path=".", include="src/*.ts") == (
            f"Found 1 match\n\n.{os.sep}{match}"
        )


def test_search_respects_ripgrep_explicit_file_semantics(allowed_root: Path) -> None:
    name = "- spaced.txt"
    (allowed_root / name).write_text("-needle\n", encoding="utf-8")
    assert file_tools.glob("*.ts", path=name) == name
    assert file_tools.grep("-needle", path=name, include="*.ts") == f"Found 1 match\n\n{name}\nLine 1: -needle"


def test_glob_prunes_literal_directory_prefix_only_when_path_is_omitted(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pattern = "src/lib/*.py"
    expected: list[str] = []
    files = ("src/lib/b.py", "src/lib/.a.py", "src/lib/nested/c.py", "other/src/lib/d.py")
    for index, name in enumerate(files):
        path = allowed_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (1_600_000_000 + index, 1_600_000_000 + index))
        if index < 2:
            expected.append(str(Path(name)))
    (allowed_root / ".ignore").write_text("src/\n", encoding="utf-8")

    run_process = Mock(wraps=file_search._run_rg_process)
    monkeypatch.setattr(file_search, "_run_rg_process", run_process)
    assert file_tools.glob(pattern) == "\n".join(expected)
    assert file_tools.glob(pattern, path=".") == "\n".join(f".{os.sep}{path}" for path in expected)

    omitted, explicit = run_process.call_args_list
    assert omitted.kwargs["cwd"] == explicit.kwargs["cwd"] == allowed_root
    assert omitted.args[1][:4] == ["--files", "--glob=!**", "--glob={src,lib}/", f"--glob={pattern}"]
    assert "--" not in omitted.args[1]
    assert "--glob=!**" not in explicit.args[1]
    assert explicit.args[1][-2:] == ["--", "."]


@pytest.mark.parametrize(
    "pattern",
    [
        "*.py", "!src/*.py", "src/**/*.py", "*/lib/*.py", "{src,lib}/*",
        "./src/*", "src//*.py", "src/.git/*", "子目录/*.py",
    ],
)
def test_glob_skips_pruning_for_nonliteral_directory_prefixes(pattern: str) -> None:
    assert file_search._build_rg_pruning(pattern) == []


def test_glob_rg_pruning_argument_budget() -> None:
    available = 8 * 1024 - len(b"--glob=!**\0--glob={}/\0")
    directory = "a" * available
    args = file_search._build_rg_pruning(f"{directory}/*.py")
    assert sum(len(arg.encode()) + 1 for arg in args) == 8 * 1024
    assert file_search._build_rg_pruning(f"{directory}a/*.py") == []


@pytest.mark.parametrize("directory", ["src", "-"])
def test_glob_lists_hidden_and_ignored_but_grep_obeys_ignore(allowed_root: Path, directory: str) -> None:
    (allowed_root / directory).mkdir()
    visible = Path(directory) / "note.ts"
    hidden = Path(directory) / ".hidden.ts"
    (allowed_root / visible).write_text("needle\n", encoding="utf-8")
    (allowed_root / hidden).write_text("needle\n", encoding="utf-8")
    (allowed_root / ".ignore").write_text(f"{directory}/\n", encoding="utf-8")

    assert set(file_tools.glob(f"{directory}/*.ts").splitlines()) == {str(visible), str(hidden)}
    include = f"{directory}/*.ts"
    assert file_tools.grep("needle", path=".", include=include) == "No matches found"
    with pytest.raises(ToolError, match=r"grep search failed \(exit 2\): rg: No files were searched"):
        file_tools.grep("needle", include=include)


def test_search_preserves_unicode_path_and_line_separators(allowed_root: Path) -> None:
    name = " 甲\u0085乙\u2028丙\u2029丁.py\u3000"
    line = "needle\u0085before\u2028middle\u2029after"
    (allowed_root / name).write_bytes(f"{line}\r\n".encode())
    assert file_tools.glob("*") == name
    assert file_tools.grep("needle") == f"Found 1 match\n\n{name}\nLine 1: {line}"
    assert file_tools.grep("absent") == "No matches found"


def test_grep_accepts_empty_include_and_space_regex(allowed_root: Path) -> None:
    (allowed_root / "note.ts").write_text("a  b\n", encoding="utf-8")
    expected = "Found 1 match\n\nnote.ts\nLine 1: a  b"
    assert file_tools.grep("  ") == expected
    assert file_tools.grep("  ", include="") == expected
    assert file_tools.grep("  ", include="*.{ts,tsx}") == expected


@pytest.mark.parametrize("search", [file_tools.glob, file_tools.grep])
@pytest.mark.parametrize("target", ["missing", "file/sub", "missing/../file"])
def test_search_reports_invalid_target(allowed_root: Path, search: Callable[[str, str], str], target: str) -> None:
    (allowed_root / "file").touch()
    with pytest.raises(ToolError, match=r"search failed \(exit 2\)"):
        search("needle", target)


@pytest.mark.parametrize("search", [file_tools.glob, file_tools.grep])
def test_search_reports_invalid_pattern(allowed_root: Path, search: Callable[[str], str]) -> None:
    (allowed_root / "note").touch()
    with pytest.raises(ToolError, match="pattern rejected by ripgrep"):
        search("[")


def _rg_match(path: str, line_number: int, line: str) -> str:
    return json.dumps(
        {"type": "match", "data": {"path": {"text": path}, "line_number": line_number, "lines": {"text": line}}},
        ensure_ascii=False,
    )


@pytest.mark.parametrize(
    "record",
    [
        "{", "null", "42", '"match"', '{"type":"match"}',
        '{"type":"match","data":{"path":{"bytes":"YQ=="},"line_number":1,"lines":{"text":"x"}}}',
        '{"type":"match","data":{"path":{"text":"a"},"lines":{"text":"x"}}}',
        '{"type":"match","data":{"path":{"text":"a"},"line_number":true,"lines":{"text":"x"}}}',
        '{"type":"match","data":{"path":{"text":"a"},"line_number":1}}',
        '{"type":"match","data":{"path":{"text":"a"},"line_number":1,"lines":{"bytes":42}}}',
    ],
)
def test_grep_rejects_malformed_rg_records_after_match(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, record: str,
) -> None:
    (allowed_root / "a").touch()
    output = _rg_match("a", 1, "x") + "\n" + record
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(0, output, "")))
    with pytest.raises(ToolError, match="grep received malformed ripgrep --json output"):
        file_tools.grep("x")


def test_grep_groups_matches_by_first_path_and_skips_nonmatch_records(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("a", "b"):
        (allowed_root / name).touch()
    records = [
        '{"type":"begin"}', '[]', _rg_match("b", 2, "x\n"), _rg_match("a", 1, "y\r\n"),
        _rg_match("b", 5, "z\r"), '{"type":"end"}', '{"type":"summary"}',
    ]
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(0, "\n".join(records), "")))
    assert file_tools.grep(".") == "Found 3 matches\n\nb\nLine 2: x\nLine 5: z\r\n\na\nLine 1: y"


def test_grep_uses_placeholder_for_non_utf8_match(allowed_root: Path) -> None:
    (allowed_root / "bin.dat").write_bytes(b"needle\xff\n")
    assert file_tools.grep("needle", path="bin.dat") == "Found 1 match\n\nbin.dat\nLine 1: (line is not valid UTF-8)"


def test_grep_redacts_rejected_pattern_in_direct_call(allowed_root: Path) -> None:
    with pytest.raises(ToolError, match="pattern rejected by ripgrep") as error:
        file_tools.grep("( token=example-secret")
    assert "token=***" in str(error.value) and "example-secret" not in str(error.value)


def test_grep_redacts_diagnostics_without_changing_matches(allowed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = _rg_match("note", 1, "api_key=example-content")
    failure = "rg: token=example-secret\x1b denied"
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(2, record, failure)))
    result = file_tools.grep("api_key")
    assert "api_key=example-content" in result
    assert "token=***" in result and "example-secret" not in result and "\x1b" not in result
    assert "Incomplete result" in result


@pytest.mark.parametrize("diagnostic", ["", "rg: locked: permission denied"])
@pytest.mark.parametrize("name", ["glob", "grep"])
def test_search_preserves_partial_results_with_diagnostics(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, diagnostic: str, name: str,
) -> None:
    (allowed_root / "note").touch()
    if name == "glob":
        search, pattern, stdout, body = file_tools.glob, "*", "note\n", "note"
    else:
        search, pattern, stdout, body = file_tools.grep, "needle", _rg_match("note", 1, "needle"), (
            "Found 1 match\n\nnote\nLine 1: needle"
        )
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(2, stdout, diagnostic)))
    details = f"\n\n{diagnostic}" if diagnostic else ""
    assert search(pattern) == (
        body + details + "\n\n(Incomplete result: ripgrep reported an error for part of this search, so some results are missing.)"
    )


@pytest.mark.parametrize(
    ("exit_code", "stderr", "has_matches", "reason"),
    [
        (2, "", False, r"grep search failed \(exit 2\)$"),
        (2, "Regex parse error", True, "grep pattern rejected by ripgrep"),
        (3, "failed", True, r"grep search failed \(exit 3\): failed"),
        pytest.param(
            -9, "ignored", True, "grep search command was killed by signal SIGKILL",
            marks=pytest.mark.skipif(os.name != "posix", reason="SIGKILL 只在 POSIX 平台上可用"),
        ),
    ],
)
def test_grep_fatal_exit_rejects_any_results(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int,
    stderr: str, has_matches: bool, reason: str,
) -> None:
    (allowed_root / "note").touch()
    stdout = _rg_match("note", 1, "needle") if has_matches else ""
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(exit_code, stdout, stderr)))
    with pytest.raises(ToolError, match=reason):
        file_tools.grep("needle")


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL 只在 POSIX 平台上可用")
def test_grep_reports_signal_even_if_stdout_ends_in_incomplete_json(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(file_search, "_run_rg_process", Mock(return_value=(-9, "{", "")))
    with pytest.raises(ToolError, match="grep search command was killed by signal SIGKILL"):
        file_tools.grep("needle")


def test_glob_reports_truncated_rg_diagnostics(allowed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_search, "_MAX_STDERR_BYTES", 32)
    with pytest.raises(ToolError, match=r"glob search failed \(exit 2\): .*missing '\]'.*\[stderr truncated\]"):
        file_tools.glob("[")


@pytest.mark.parametrize(
    ("prefix", "retained"),
    [
        ("x" * 2000, "x" * 2000),
        ("甲" * 667, "甲" * 666),
    ],
)
def test_grep_previews_long_lines_from_the_start(allowed_root: Path, prefix: str, retained: str) -> None:
    (allowed_root / "note").write_bytes(f"{prefix}needle\r\nshort needle\r\n".encode())
    assert file_tools.grep("needle", "note") == (
        f"Found 2 matches\n\nnote\nLine 1: {retained} (line truncated)\nLine 2: short needle"
    )


def test_grep_does_not_truncate_a_line_that_fits_exactly(allowed_root: Path) -> None:
    line = "needle" + "x" * 1994
    (allowed_root / "note").write_bytes(f"{line}\r\n".encode())
    assert file_tools.grep("needle", "note") == f"Found 1 match\n\nnote\nLine 1: {line}"


@pytest.mark.parametrize("spill", [False, True])
def test_glob_overflow_keeps_modification_time_order(
    allowed_root: Path, tmp_path: Path, spill: bool,
) -> None:
    for directory in ("first", "last"):
        (allowed_root / directory).mkdir()
    paths = [Path("first") / f"{index}.ts" for index in range(100)] + [Path("last") / "extra.ts"]
    for index, relative in enumerate(paths):
        path = allowed_root / relative
        path.touch()
        os.utime(path, (1_600_000_000 + index, 1_600_000_000 + index))

    spill_dir = tmp_path / "spill"
    with use_spill_dir(spill_dir if spill else None):
        output = file_tools.glob("*.ts")

    head, footer = output.split("\n\n")
    assert head.splitlines() == list(map(str, paths[:100]))
    if spill:
        saved, = spill_dir.iterdir()
        assert saved.read_text(encoding="utf-8") == "\n".join(map(str, paths))
        assert footer == (
            f"(Showing 100 of 101 paths. Full sorted result stored at: {saved}. "
            "Use read with offset/limit, or grep this path to search within it.)"
        )
    else:
        assert footer == "(Showing 100 of 101 paths. The complete result could not be saved; narrow pattern or path to see more.)"


@pytest.mark.parametrize("spill", [False, True])
def test_grep_overflow_spills_all_line_previews(
    allowed_root: Path, tmp_path: Path, spill: bool,
) -> None:
    (allowed_root / "note").write_text("needle\n" * 250 + "甲" * 667 + "needle\n", encoding="utf-8")
    spill_dir = tmp_path / "spill"
    with use_spill_dir(spill_dir if spill else None):
        output = file_tools.grep("needle")

    head, body, footer = output.split("\n\n")
    assert head == "Found 250 of 251 matches"
    assert body == "note\n" + "\n".join(f"Line {number}: needle" for number in range(1, 251))
    if spill:
        saved, = spill_dir.iterdir()
        assert saved.read_text(encoding="utf-8") == (
            f"Found 251 matches\n\n{body}\nLine 251: {'甲' * 666} (line truncated)"
        )
        assert footer == (
            f"(Full grep result stored at: {saved}. "
            "Use read with offset/limit, or grep this path to search within it.)"
        )
    else:
        assert footer == "(The complete result could not be saved; narrow pattern, path, or include to see more.)"


@pytest.mark.parametrize("tool", ["write", "edit", "apply_patch", "move"])
def test_cancel_during_staging_respects_publication_boundary(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, tool: str,
) -> None:
    source = allowed_root / "note"
    source.write_bytes(b"old\n")
    cancelled = Event()
    fsync = os.fsync

    def cancel_during_sync(fd: int) -> None:
        fsync(fd)
        if tool != "apply_patch" or (allowed_root / "first").exists():
            cancelled.set()

    monkeypatch.setattr(os, "fsync", cancel_during_sync)
    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)):
        if tool == "apply_patch":
            report = file_tools.apply_patch(
                "*** Begin Patch\n*** Add File: first\n+ok\n*** Update File: note\n-old\n+new\n"
                "*** Add File: last\n+skipped\n*** End Patch"
            )
            assert "Patch stopped after 1 of 3 operations." in report
            assert "Outcome unknown:" in report and "write aborted" in report
            assert "Not executed:" in report
            assert (allowed_root / "first").read_bytes() == b"ok\n"
            assert not (allowed_root / "last").exists()
        elif tool == "move":
            report = file_tools.apply_patch(
                "*** Begin Patch\n*** Update File: note\n*** Move to: moved\n-old\n+new\n*** End Patch"
            )
            assert "Success." in report
            assert not source.exists()
            assert (allowed_root / "moved").read_bytes() == b"new\n"
        else:
            with pytest.raises(ToolError, match="write aborted"):
                if tool == "write":
                    file_tools.write("note", "new")
                else:
                    file_tools.edit("note", "old", "new")

    assert cancelled.is_set()
    if tool != "move":
        assert source.read_bytes() == b"old\n"
    assert not list(allowed_root.glob(".vnag-*.tmp"))


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_file_links_check_physical_escape_and_replace_dangling_leaf(allowed_root: Path) -> None:
    outside = allowed_root.parent / "outside"
    nested = outside / "a" / "b"
    nested.mkdir(parents=True)
    (outside / "note").write_text("secret", encoding="utf-8")
    (allowed_root / "link").symlink_to(nested, target_is_directory=True)
    assert "secret" in file_tools.read("../outside/note")
    with pytest.raises(PathAccessError, match="越界"):
        file_tools.read("link/../../note")
    with pytest.raises(PathAccessError, match="越界"):
        file_tools.write("link/../../note", "new")
    assert (outside / "note").read_text(encoding="utf-8") == "secret"

    alias = allowed_root / "alias"
    alias.symlink_to("missing")
    file_tools.write("alias", "created")
    assert not alias.is_symlink() and alias.read_bytes() == b"created"
    assert not (allowed_root / "missing").exists()


def test_registered_file_arguments_and_errors(allowed_root: Path) -> None:
    read = file_tools.read_tool
    assert read.parameters["properties"]["limit"]["type"] == "number"
    assert "additionalProperties" not in read.parameters
    with pytest.raises(ToolError) as missing:
        read.execute({"path": "note"})
    assert str(missing.value) == 'Error: invalid arguments: missing required property "file_path"'
    with pytest.raises(ToolError) as invalid:
        read.execute({"file_path": "note", "offset": True, "limit": "2"})
    assert str(invalid.value) == 'Error: invalid arguments: "offset" must be a number; "limit" must be a number'
    with pytest.raises(ToolError) as fraction:
        read.execute({"file_path": "note", "offset": 1.5})
    assert str(fraction.value) == "Error: invalid arguments: offset must be a positive integer"
    with pytest.raises(ToolError) as edit:
        file_tools.edit_tool.execute({"file_path": "note", "old_string": "a", "new_string": "b"})
    assert str(edit.value) == (
        f'Error: cannot edit "{allowed_root / "note"}": file changed since it was read — re-read the file, then retry'
    )
    file_tools.write_tool.execute({"file_path": "note", "content": "hello", "extra": 1})
    assert "1: hello" in str(read.execute({"file_path": "note", "limit": 1.0}))


def test_file_sandbox_request_never_grants_itself_permissions(allowed_root: Path) -> None:
    write = file_tools.write_tool
    target = {"file_path": "note", "content": "ok"}
    for tool in (write, file_tools.edit_tool, file_tools.apply_patch_tool):
        assert tool.parameters["properties"]["sandbox_permissions"]["enum"] == ["workspace-write", "danger-full-access"]
    assert "sandbox_permissions" not in file_tools.read_tool.parameters["properties"]
    with use_path_policy(PathPolicy(allowed_root, sandbox_mode="read-only")):
        with pytest.raises(ToolError, match=r"Error: \[sandbox: file access denied under read-only mode\]"):
            write.execute(target)
        with pytest.raises(ToolError, match="requires a justification"):
            write.execute({**target, "sandbox_permissions": "workspace-write"})
        with pytest.raises(ToolError, match="no approval service"):
            write.execute({**target, "sandbox_permissions": "workspace-write", "justification": "create note"})
        with pytest.raises(ToolError, match="only valid together"):
            write.execute({**target, "justification": "create note"})
        assert not (allowed_root / "note").exists()
    write.execute({**target, "sandbox_permissions": "workspace-write"})
    assert (allowed_root / "note").read_bytes() == b"ok"
