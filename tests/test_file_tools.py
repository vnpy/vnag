import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from vnag.object import ToolError
from vnag.path_policy import PathAccessError, PathPolicy, use_path_policy
from vnag.tools import file_tools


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
    assert "成功将内容写入" in file_tools.write("nested/note.txt", "中文内容\n第二行\n")
    assert "1: 中文内容\n2: 第二行" in file_tools.read("nested/note.txt")

    (allowed_root / "a_dir").mkdir()
    with pytest.raises(ToolError, match="写入文件"):
        file_tools.write("a_dir", "cannot overwrite dir")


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
        lambda: file_tools.edit(str(hook), "ok", "bad"),
        lambda: file_tools.read(str(cred)),
        lambda: file_tools.write(str(cred), "{}"),
        lambda: file_tools.edit(str(cred), "sk-123", "x"),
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
