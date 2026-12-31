from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.engine import AgentEngine
from vnag.interaction import ToolContext, use_tool_context
from vnag.object import ToolError
from vnag.policy import PathAccessError, PathMode, PathPolicy, use_path_policy
from vnag.tools import file_tools
from vnag.tools.helpers import file_patch, file_search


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
    assert "成功将内容写入" in file_tools.write("nested/note.txt", "ascii-only\n")
    assert "1: ascii-only" in file_tools.read("nested/note.txt")

    # 覆盖写入包含中文的 UTF-8 文本不因旧文件纯 ASCII 报错
    version = sha256((allowed_root / "nested/note.txt").read_bytes()).hexdigest()
    assert "成功将内容写入" in file_tools.write("nested/note.txt", "中文内容\n第二行\n", expected_version=version)
    assert "1: 中文内容\n2: 第二行" in file_tools.read("nested/note.txt")

    (allowed_root / "a_dir").mkdir()
    with pytest.raises(ToolError, match="已存在|不是普通文件"):
        file_tools.write("a_dir", "cannot overwrite dir")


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
    assert "成功" in file_tools.write("note", "next", expected_version=sha256(b"original").hexdigest())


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
    version = sha256(target.read_bytes()).hexdigest()
    policy = PathPolicy(cwd=allowed_root)
    cancelled = Event()
    resolve = policy.resolve

    def cancel_after_resolve(path: str | Path, mode: PathMode) -> Path:
        assert file_patch._WRITE_LOCK.locked()
        resolved = resolve(path, mode)
        cancelled.set()
        return resolved

    monkeypatch.setattr(policy, "resolve", cancel_after_resolve)
    context = ToolContext(Mock(spec=AgentEngine), policy, cancelled.is_set)
    with use_tool_context(context), use_path_policy(policy), pytest.raises(ToolError, match="取消"):
        if tool == "write":
            file_tools.write("nested/new", "late")
        elif tool == "edit":
            file_tools.edit("note", "before", "after", expected_version=version)
        else:
            file_tools.apply_patch(
                f"*** Begin Patch\n*** Delete File: note\n*** Expected Version: {version}\n*** End Patch"
            )

    assert not (allowed_root / "nested").exists()
    assert target.read_bytes() == b"before\n"
    assert "成功" in file_tools.edit("note", "before", "after", expected_version=version)


@pytest.mark.parametrize("failure", ["none", "commit", "rollback"])
def test_patch_finishes_commit_or_rollback_after_cancellation(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    first = allowed_root / "first"
    first.write_bytes(b"before\n")
    version = sha256(first.read_bytes()).hexdigest()
    patch = (
        f"*** Begin Patch\n*** Update File: first\n*** Expected Version: {version}\n@@\n-before\n+after\n"
        "*** Add File: second\n+new\n*** End Patch"
    )
    cancelled = Event()
    replace = os.replace
    link = os.link

    def replace_and_cancel(source: Path, target: Path) -> None:
        assert file_patch._WRITE_LOCK.locked()
        if cancelled.is_set() and failure == "rollback":
            raise OSError("恢复失败")
        replace(source, target)
        cancelled.set()

    def link_after_cancel(source: Path, target: Path, **kwargs: Any) -> None:
        assert file_patch._WRITE_LOCK.locked() and cancelled.is_set()
        if failure != "none":
            raise OSError("写盘失败" + "." * 512)
        link(source, target, **kwargs)

    context = ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)
    with monkeypatch.context() as writes, use_tool_context(context):
        writes.setattr(os, "replace", replace_and_cancel)
        writes.setattr(os, "link", link_after_cancel)
        if failure == "none":
            assert "成功" in file_tools.apply_patch(patch)
        else:
            expected = "部分失败.*first" if failure == "rollback" else "已尽力回滚"
            with pytest.raises(ToolError, match=expected):
                file_tools.apply_patch_tool.execute({"patch": patch})

    assert first.read_bytes() == (b"before\n" if failure == "commit" else b"after\n")
    assert (allowed_root / "second").exists() == (failure == "none")
    assert not list(allowed_root.glob(".*.tmp"))
    assert not file_patch._WRITE_LOCK.locked()
    assert "成功" in file_tools.write("next", "ok")


def test_patch_move_removes_destination_when_source_delete_fails(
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
    version = sha256(source.read_bytes()).hexdigest()
    patch = (
        f"*** Begin Patch\n*** Update File: first\n*** Expected Version: {version}\n"
        "*** Move to: second\n@@\n-before\n+after\n*** End Patch"
    )
    with pytest.raises(ToolError, match="源文件无法删除"):
        file_tools.apply_patch(patch)
    assert source.read_bytes() == b"before\n"
    assert not (allowed_root / "second").exists()
    assert not file_patch._WRITE_LOCK.locked()


def test_patch_rolls_back_on_invalid_utf8_from_python(allowed_root: Path) -> None:
    patch = "*** Begin Patch\n*** Add File: first\n+ok\n*** Add File: second\n+\ud800\n*** End Patch"
    with pytest.raises(ToolError, match="回滚"):
        file_tools.apply_patch(patch)
    assert not list(allowed_root.iterdir())


def test_file_tools_default_anchor_ignores_legacy_filesystem_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("outside-secret", encoding="utf-8")

    # 即使工作区 .vnag 下存在旧版 tool_filesystem.json，也不得放宽越界权限
    vnag_dir: Path = workspace / ".vnag"
    vnag_dir.mkdir()
    (vnag_dir / "tool_filesystem.json").write_text(
        json.dumps({"read_allowed": [str(outside)], "write_allowed": [str(outside)]}),
        encoding="utf-8",
    )

    monkeypatch.chdir(workspace)

    assert "成功将内容写入" in file_tools.write("notes/todo.txt", "hello\n")
    assert "1: hello" in file_tools.read("notes/todo.txt")
    assert "notes/todo.txt" in file_tools.glob("**/*.txt")
    assert "Line 1: hello" in file_tools.grep("hello")

    with pytest.raises(PathAccessError):
        file_tools.read(str(outside / "secret.txt"))
    with pytest.raises(PathAccessError):
        file_tools.write(str(outside / "pwn.txt"), "x")
    with pytest.raises(PathAccessError):
        file_tools.read(".vnag/tool_filesystem.json")


def test_file_tools_blocks_credentials_git_hooks_and_invalid_raw_paths(
    allowed_root: Path,
) -> None:
    (allowed_root / ".git" / "hooks").mkdir(parents=True)
    hook: Path = allowed_root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    cred: Path = allowed_root / "connect_openai.json"
    cred.write_text('{"api_key": "sk-123"}', encoding="utf-8")

    assert "echo ok" in file_tools.read(str(hook))

    none_arg: Any = None
    for op in (
        lambda: file_tools.write(str(hook), "pwn"),
        lambda: file_tools.edit(str(hook), "ok", "bad", expected_version="0" * 64),
        lambda: file_tools.read(str(cred)),
        lambda: file_tools.write(str(cred), "{}"),
        lambda: file_tools.edit(str(cred), "sk-123", "x", expected_version="0" * 64),
        lambda: file_tools.read(r"\\server\share\file.txt"),
        lambda: file_tools.read("sample.txt:ads"),
        lambda: file_tools.write("CON", "x"),
        lambda: file_tools.write(none_arg, "x"),
        lambda: file_tools.glob(none_arg),
    ):
        with pytest.raises(PathAccessError):
            op()


def test_glob_and_grep_filter_runtime_credentials_and_bad_patterns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    (workspace / ".vnag").mkdir()
    (workspace / "sub").mkdir()

    safe_file: Path = workspace / "sub" / "ok.txt"
    safe_file.write_text("shared-needle\n", encoding="utf-8")
    (workspace / "connect_openai.json").write_text("shared-needle\n", encoding="utf-8")
    (workspace / ".vnag" / "mcp_config.json").write_text("shared-needle\n", encoding="utf-8")

    monkeypatch.chdir(workspace)

    globbed: str = file_tools.glob("**/*")
    assert "sub/ok.txt" in globbed
    assert "connect_openai.json" not in globbed
    assert "mcp_config.json" not in globbed

    searched: str = file_tools.grep("shared-needle")
    assert "sub/ok.txt" in searched
    assert "connect_openai.json" not in searched
    assert "mcp_config.json" not in searched

    # 拒绝包含越界/非法语法的 glob pattern
    for bad_pattern in ("../outside/*.txt", "/etc/*", r"\\server\share\*", "C:*.txt", "a\x00b"):
        with pytest.raises(PathAccessError):
            file_tools.glob(bad_pattern)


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


@pytest.mark.parametrize("backend", ["rg", "python"])
@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("{alpha,beta}.txt", {"alpha.txt", "beta.txt", "sub/alpha.txt"}),
        ("**/a?pha.t[xy]t", {"alpha.txt", "sub/alpha.txt"}),
        ("missing*.txt", set()),
    ],
)
def test_glob_common_grammar_matches_with_and_without_rg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    pattern: str,
    expected: set[str],
) -> None:
    if backend == "python":
        monkeypatch.setenv("PATH", str(tmp_path))
        assert shutil.which("rg") is None
    elif shutil.which("rg") is None:
        pytest.skip("当前环境未安装 rg")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "sub").mkdir()
    for name in ("alpha.txt", "beta.txt", "gamma.txt", "alpha.csv", "sub/alpha.txt"):
        (workspace / name).write_text("验收\n", encoding="utf-8")
    policy = PathPolicy(cwd=workspace)

    output = file_search.run_glob(pattern, ".", policy)
    matched = set() if output == "No files found" else {Path(line).as_posix() for line in output.splitlines()}
    assert matched == expected


@pytest.mark.parametrize(
    "pattern",
    [
        "*.py", "!src/*.py", "src/**/*.py", "src/**.py", "*/lib/*.py", "{src,lib}/*",
        "src/[ab].py", "./src/*", "src//*.py", "src/.git/*", "src/",
    ],
)
def test_glob_pruning_skips_ambiguous_patterns(pattern: str) -> None:
    assert file_search._literal_glob_directories(pattern) == []
    assert file_search._build_rg_pruning(pattern) == []


def test_glob_rg_pruning_argument_budget() -> None:
    available = 8 * 1024 - len(b"--glob=!**\0--glob={}/\0")
    directory = "甲" * (available // 3) + "a" * (available % 3)
    args = file_search._build_rg_pruning(f"{directory}/*.py")
    assert sum(len(arg.encode()) + 1 for arg in args) == 8 * 1024
    assert file_search._build_rg_pruning(f"{directory}a/*.py") == []


def test_glob_rg_pruning_preserves_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("rg") is None:
        pytest.skip("当前环境未安装 rg")

    root = tmp_path / "workspace"
    files = [
        "src/lib/b.py", "src/lib/.a.py", "src/lib/other.txt", "src/lib/connect_test.json",
        "src/lib/src/a.py", "src/lib/.git/hidden.py", "src/.hidden.py", "other/src/lib/a.py",
        "子 目录/note.py", "other/src/lib/lib", "lib",
    ]
    for index, name in enumerate(files, start=1):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (index * 10, index * 10))
    (root / ".ignore").write_text("src/\n", encoding="utf-8")

    policy = PathPolicy(cwd=tmp_path)
    patterns = ["src/lib/*.py", "src/lib/*", "src/lib/src/?.py", "src/.*", "子 目录/*.py", "missing/*"]
    run_process = Mock(wraps=file_search._run_rg_process)
    monkeypatch.setattr(file_search, "_run_rg_process", run_process)
    results = [file_search.run_glob(pattern, "workspace", policy) for pattern in patterns]
    assert results[0].splitlines() == ["workspace/src/lib/b.py", "workspace/src/lib/.a.py"]
    assert "connect_test.json" not in results[1]
    assert run_process.call_args_list[2].args[1][3] == "--glob={src,lib}/"
    for pattern, call in zip(patterns, run_process.call_args_list, strict=True):
        assert call.kwargs["cwd"] == root.resolve()
        assert call.args[1][2] == "--glob=!**"
        assert call.args[1][4] == f"--glob={pattern}"

    monkeypatch.setattr(file_search, "_build_rg_pruning", lambda pattern: [])
    assert results == [file_search.run_glob(pattern, "workspace", policy) for pattern in patterns]


@pytest.mark.parametrize("backend", ["rg", "python"])
def test_search_preserves_unicode_paths_and_ignore_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    if backend == "python":
        monkeypatch.setenv("PATH", str(tmp_path))
    elif shutil.which("rg") is None:
        pytest.skip("当前环境未安装 rg")

    name = " 甲\u0085乙\u2028丙\u2029丁.py\u3000"
    (tmp_path / name).write_text("needle", encoding="utf-8")
    policy = PathPolicy(cwd=tmp_path)
    assert file_search.run_glob("*", ".", policy) == name
    assert file_search.run_grep("needle", ".", "", policy) == f"Found 1 match\n\n{name}\nLine 1: needle"
    assert file_search.run_grep("absent", ".", "", policy) == "No matches found"

    # glob 列出被忽略的文件，只有 rg 的内容搜索遵守 .ignore。
    (tmp_path / ".ignore").write_text("src/\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "note.py").write_text("needle", encoding="utf-8")
    assert file_search.run_glob("src/*.py", ".", policy) == "src/note.py"
    result = file_search.run_grep("needle", ".", "src/*.py", policy)
    if backend == "rg":
        assert result == "No matches found"
    else:
        assert result == "Found 1 match\n\nsrc/note.py\nLine 1: needle"


def test_python_search_prunes_only_literal_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(file_search, "_MAX_SCAN_FILES", 1)
    for name in ("root.txt", "other/a.py", "src/skip.txt", "src/extra/b.py", "src/lib/c.py", "src/lib/inner/d.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle", encoding="utf-8")

    policy = PathPolicy(cwd=tmp_path)
    assert file_search.run_glob("src/lib/*.py", ".", policy) == "src/lib/c.py"
    assert file_search.run_grep("needle", ".", "src/lib/*.py", policy) == "Found 1 match\n\nsrc/lib/c.py\nLine 1: needle"
    assert "Scan limit reached" in file_search.run_glob("src/**/*.py", ".", policy)

    # 降级匹配器的 ** 即使不单独成段也能跨过目录分隔符。
    monkeypatch.setattr(file_search, "_MAX_SCAN_FILES", 6)
    assert set(file_search.run_glob("src/**.py", ".", policy).splitlines()) == {
        "src/extra/b.py", "src/lib/c.py", "src/lib/inner/d.py",
    }


def test_python_search_keeps_leaf_links_without_following_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "src").mkdir()
    target = tmp_path / "other" / "note.txt"
    target.parent.mkdir()
    target.write_text("needle", encoding="utf-8")
    try:
        (tmp_path / "src" / "alias.py").symlink_to(target)
        (tmp_path / "linked").symlink_to(target.parent, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境无法创建符号链接")

    policy = PathPolicy(cwd=tmp_path)
    assert file_search.run_glob("src/*.py", ".", policy) == "other/note.txt"
    assert file_search.run_grep("needle", ".", "src/*.py", policy) == "Found 1 match\n\nother/note.txt\nLine 1: needle"
    assert file_search.run_glob("linked/*.txt", ".", policy) == "No files found"
    assert file_search.run_grep("needle", ".", "linked/*.txt", policy) == "No matches found"


def test_glob_python_nested_braces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("alpha.txt", "beta.txt", "gamma.txt", "delta.txt"):
        (tmp_path / name).touch()
    output = file_search.run_glob("{alpha,{beta,gamma}}.txt", ".", PathPolicy(cwd=tmp_path))
    assert set(output.splitlines()) == {"alpha.txt", "beta.txt", "gamma.txt"}


def test_glob_python_brace_limit_and_unclosed_literal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    policy = PathPolicy(cwd=tmp_path)
    for name in ("first.txt", "last.txt", "literal{unclosed.txt"):
        (tmp_path / name).touch()
    alternatives = ["first", *(f"missing{i}" for i in range(62)), "last"]
    at_limit = "{" + ",".join(alternatives) + "}.txt"
    assert set(file_search.run_glob(at_limit, ".", policy).splitlines()) == {"first.txt", "last.txt"}
    over_limit = "{" + ",".join([*alternatives, "extra"]) + "}.txt"
    with pytest.raises(ToolError, match="超过上限 64"):
        file_search.run_glob(over_limit, ".", policy)
    assert file_search.run_glob("literal{unclosed.txt", ".", policy) == "literal{unclosed.txt"


def test_glob_python_filters_external_link_and_reports_scan_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("one.txt", "two.txt", "three.txt"):
        (workspace / name).touch()
    outside = tmp_path / "outside.txt"
    outside.touch()
    try:
        (workspace / "external.txt").symlink_to(outside)
    except OSError:
        pytest.skip("当前环境无法创建符号链接")
    policy = PathPolicy(cwd=workspace)
    assert set(file_search.run_glob("*.txt", ".", policy).splitlines()) == {
        "one.txt", "two.txt", "three.txt",
    }
    monkeypatch.setattr(file_search, "_MAX_SCAN_FILES", 1)
    assert "Scan limit reached; results may be incomplete." in file_search.run_glob("*.txt", ".", policy)


def test_glob_python_output_count_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    for counter, name in enumerate(("first.txt", "second.txt", "third.txt"), start=1):
        path = tmp_path / name
        path.touch()
        os.utime(path, (counter, counter))
    output = file_search.run_glob("*.txt", ".", PathPolicy(cwd=tmp_path), max_results=2)
    assert output.splitlines()[:2] == ["first.txt", "second.txt"]
    assert "(Showing 2 of 3 paths." in output
    assert "third.txt" not in output


def test_grep_rg_keeps_unicode_separators_inside_json(allowed_root: Path) -> None:
    path = allowed_root / "note"
    text = "needle\u0085before\u2028middle\u2029after"
    path.write_text(text, encoding="utf-8")
    record = {
        "type": "match",
        "data": {"path": {"text": "note"}, "line_number": 1, "lines": {"text": text + "\n"}},
    }
    output = json.dumps(record, ensure_ascii=False) + '\n{"type":"summary"}\n'
    policy = PathPolicy(cwd=allowed_root)
    matches = file_search._parse_rg_matches(output, policy, base_dir=allowed_root)
    assert [(item.path, item.line_number, item.line) for item in matches] == [("note", 1, text)]

    with pytest.raises(ToolError, match="解析 ripgrep"):
        file_search._parse_rg_matches(output + "{", policy, base_dir=allowed_root)


@pytest.mark.parametrize(
    "record",
    [
        None, [], "match", {"type": "match"},
        {"type": "match", "data": {"path": {"bytes": "YQ=="}, "line_number": 1, "lines": {"text": "x"}}},
        {"type": "match", "data": {"path": {"text": "a"}, "lines": {"text": "x"}}},
        {"type": "match", "data": {"path": {"text": "a"}, "line_number": True, "lines": {"text": "x"}}},
        {"type": "match", "data": {"path": {"text": "a"}, "line_number": 1}},
        {"type": "match", "data": {"path": {"text": "a"}, "line_number": 1, "lines": {"bytes": 42}}},
    ],
)
def test_grep_rg_rejects_malformed_records_after_match(tmp_path: Path, record: object) -> None:
    valid = {"type": "match", "data": {"path": {"text": "a"}, "line_number": 1, "lines": {"text": "x"}}}
    output = json.dumps(valid) + "\n" + json.dumps(record)
    with pytest.raises(ToolError, match="解析 ripgrep"):
        file_search._parse_rg_matches(output, PathPolicy(cwd=tmp_path), base_dir=tmp_path)


def test_grep_rg_accepts_bytes_and_skips_non_match_records(tmp_path: Path) -> None:
    records = [
        {"type": "begin"},
        {"type": "match", "data": {"path": {"text": "a"}, "line_number": 4, "lines": {"bytes": "/w=="}}},
        {"type": "context"}, {"type": "end"}, {"type": "summary"}, {"type": "future"},
    ]
    output = "\r\n".join(map(json.dumps, records))
    matches = file_search._parse_rg_matches(output, PathPolicy(cwd=tmp_path), base_dir=tmp_path)
    assert file_search._format_grep_grouped(matches) == "a\nLine 4: (line is not valid UTF-8)"


@pytest.mark.parametrize(
    ("exit_code", "stderr", "reason"),
    [
        (2, "Regex parse error", "模式无效"),
        (2, "ERROR parsing glob '*.['", "模式无效"),
        (3, "failed", "执行失败"),
        (-9, "", "执行失败"),
    ],
)
def test_rg_fatal_exit_rejects_partial_results(exit_code: int, stderr: str, reason: str) -> None:
    with pytest.raises(ToolError, match=rf"{reason} \(rg exit {exit_code}\)"):
        file_search._check_rg_status("grep", exit_code, stderr, has_results=True)


def test_rg_exit_two_retains_results_with_warning() -> None:
    note = file_search._check_rg_status("glob", 2, "permission denied", has_results=True)
    assert "permission denied" in note and "results may be incomplete" in note


@pytest.mark.parametrize("backend", ["rg", "python"])
def test_grep_previews_first_match_in_long_utf8_lines(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    if backend == "python":
        monkeypatch.setenv("PATH", str(allowed_root))
    elif shutil.which("rg") is None:
        pytest.skip("当前环境未安装 rg")

    lines = [
        "short needle",
        "needle" + "x" * 2500,
        "甲" * 1200 + "needle" + "乙" * 300,
        "甲" * 1200 + "needle" + "乙" * 1000 + "needle",
        "x" * 1950 + "始" + "甲" * 500 + "尾",
        "甲" * 1200 + "始" + "甲" * 800 + "尾",
        "甲" * 1200 + "ending",
        "x" * 3600 + "needle",
        "x" * 1994 + "needle",
        "x" * 1991 + "needle" + "x" * 3000,
    ]
    (allowed_root / "note").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    result = file_tools.grep("needle|始甲+尾|ending.*", "note")
    header, _, path, *rows = result.splitlines()
    assert (header, path) == ("Found 10 matches", "note")
    assert rows[0] == "Line 1: short needle"
    assert rows[1].startswith("Line 2: needlex") and rows[1].endswith("x... (truncated)")
    assert rows[2].startswith("Line 3: (truncated) ...甲")
    assert rows[2].endswith("needle" + "乙" * 300)
    assert "甲needle乙" in rows[3] and rows[3].endswith("乙... (truncated)")
    assert rows[4].endswith("始" + "甲" * 500 + "尾")
    assert rows[5].startswith("Line 6: (truncated) ...始甲") and rows[5].endswith("甲... (truncated)")
    assert rows[6].endswith("甲ending")
    assert rows[7].endswith("xneedle") and rows[8].endswith("xneedle")
    assert "xneedlex" in rows[9] and rows[9].endswith("x... (truncated)")
    for row in rows:
        assert len(row) <= file_tools.READ_MAX_LINE_CHARS
        body = row.split(": ", 1)[1].removeprefix("(truncated) ...").removesuffix("... (truncated)")
        assert len(body.encode()) <= 2000
        assert "�" not in body


@pytest.mark.parametrize(
    "submatches",
    [
        None, [], [{}], [{"start": "2400", "end": 2403}], [{"start": True, "end": 2403}],
        [{"start": -1, "end": 2403}], [{"start": 2403, "end": 2400}], [{"start": 2400, "end": 3001}],
        [{"start": 2401, "end": 2403}], [{"start": 2400, "end": 2401}],
    ],
)
def test_grep_rg_invalid_offsets_keep_head_preview(allowed_root: Path, submatches: object) -> None:
    (allowed_root / "note").touch()
    data: dict[str, object] = {"path": {"text": "note"}, "line_number": 1, "lines": {"text": "甲" * 1000}}
    if submatches is not None:
        data["submatches"] = submatches
    output = json.dumps({"type": "match", "data": data})
    matches = file_search._parse_rg_matches(output, PathPolicy(cwd=allowed_root), base_dir=allowed_root)
    assert file_search._format_grep_grouped(matches) == f"note\nLine 1: {'甲' * 666}... (truncated)"


def test_grep_python_reports_skipped_files_and_keeps_scanning(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(allowed_root))
    monkeypatch.setattr(file_search, "_MAX_FILE_BYTES", 6)
    (allowed_root / "a.txt").write_bytes(b"needle\n")
    (allowed_root / "b.txt").write_bytes(b"needle")

    skipped = file_tools.grep("needle", "a.txt")
    assert "results may be incomplete" in skipped
    assert "Line 1:" not in skipped
    found = file_tools.grep("needle")
    assert "results may be incomplete" in found
    assert "b.txt\nLine 1: needle" in found
    assert "a.txt" not in found
    assert file_tools.grep("absent", include="b.txt") == "No matches found"


def test_grep_python_never_matches_a_truncated_line_as_complete(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(allowed_root))
    monkeypatch.setattr(file_search, "_MAX_LINE_CHARS", 3)
    (allowed_root / "note").write_bytes("开头Aextra\r\n中文A\r\n".encode())

    found = file_tools.grep("A$", "note")
    assert "Line 1:" not in found
    assert "Line 2: 中文A" in found
    assert "results may be incomplete" in found

    for pattern in ("^开头", "extra"):
        skipped = file_tools.grep(pattern, "note")
        assert skipped.startswith("No matches found")
        assert "results may be incomplete" in skipped
