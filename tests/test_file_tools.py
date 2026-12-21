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


def test_read_file_snippet_returns_line_numbers(allowed_root: Path) -> None:
    path: Path = allowed_root / "sample.txt"
    path.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    result: str = file_tools.read_file_snippet(str(path), offset=1, limit=2)

    assert result == "     2\tbeta\n     3\tgamma"


def test_read_file_snippet_rejects_binary_file(allowed_root: Path) -> None:
    path: Path = allowed_root / "data.bin"
    path.write_bytes(b"\x00\x01\x02")

    with pytest.raises(ToolError, match="二进制文件不可读"):
        file_tools.read_file_snippet(str(path))


def test_replace_content_rejects_mismatched_occurrences(allowed_root: Path) -> None:
    path: Path = allowed_root / "replace.txt"
    path.write_text("foo\nbar\nfoo\n", encoding="utf-8")

    result: str = file_tools.replace_content(
        str(path),
        "foo",
        "baz",
        expected_occurrences=1,
    )

    assert "预期为 1 处" in result
    assert path.read_text(encoding="utf-8") == "foo\nbar\nfoo\n"


def test_replace_content_replaces_only_first_match(allowed_root: Path) -> None:
    path: Path = allowed_root / "replace_once.txt"
    path.write_text("foo\nbar\nfoo\n", encoding="utf-8")

    result: str = file_tools.replace_content(
        str(path),
        "foo",
        "baz",
        replace_all=False,
        expected_occurrences=2,
    )

    assert "仅替换第一处" in result
    assert path.read_text(encoding="utf-8") == "baz\nbar\nfoo\n"


def test_replace_line_block_replaces_closed_interval(allowed_root: Path) -> None:
    path: Path = allowed_root / "lines.txt"
    path.write_text("1\n2\n3\n4\n5\n", encoding="utf-8")

    result: str = file_tools.replace_line_block(str(path), 2, 4, "A\nB")

    assert "第 2 到 4 行" in result
    assert path.read_text(encoding="utf-8") == "1\nA\nB\n5"


def test_glob_files_requires_directory_path(allowed_root: Path) -> None:
    path: Path = allowed_root / "sample.txt"
    path.write_text("text", encoding="utf-8")

    result: str = file_tools.glob_files(str(path), "*.txt")

    assert result == f"错误：路径 '{path}' 不是一个有效的目录。"


@pytest.mark.parametrize(
    "pattern",
    [
        "**",
        "**/",
        "**/**",
        "**/*",
        "*.txt",
        "./*.txt",
        "contracts/**",
        "contracts/**/",
        "contracts/*.md",
        "contracts/",
        "contracts/nested/**",
    ],
)
def test_glob_files_matches_path_glob_parity_in_safe_tree(
    allowed_root: Path,
    pattern: str,
) -> None:
    (allowed_root / "contracts" / "nested").mkdir(parents=True)
    (allowed_root / "root.txt").write_text("root", encoding="utf-8")
    (allowed_root / "contracts" / "a.md").write_text("a", encoding="utf-8")
    (allowed_root / "contracts" / "nested" / "b.md").write_text("b", encoding="utf-8")

    expected: set[str] = {str(p.resolve()) for p in allowed_root.glob(pattern)}
    output: str = file_tools.glob_files(".", pattern)
    lines: list[str] = output.splitlines()[1:]
    actual: set[str] = {line for line in lines if line}

    assert actual == expected


def test_search_content_reports_skipped_files(
    allowed_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_file: Path = allowed_root / "good.txt"
    bad_file: Path = allowed_root / "bad.txt"
    good_file.write_text("needle", encoding="utf-8")
    bad_file.write_text("ignored", encoding="utf-8")
    original_read_text = Path.read_text

    def fake_read_text(
        path_obj: Path,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        if path_obj == bad_file:
            raise UnicodeDecodeError("utf-8", b"", 0, 1, "bad")
        return original_read_text(path_obj, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    result: str = file_tools.search_content(str(allowed_root), "needle")

    assert str(good_file.resolve()) in result
    assert "已跳过 1 个不可读文件。" in result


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

    assert "成功将内容写入" in file_tools.write_file("notes/todo.txt", "hello")
    assert file_tools.read_file("notes/todo.txt") == "hello"
    assert "文件存在" in file_tools.check_file("notes/todo.txt")
    assert "成功删除" in file_tools.delete_file("notes/todo.txt")

    with pytest.raises(PathAccessError):
        file_tools.read_file(str(outside / "secret.txt"))
    with pytest.raises(PathAccessError):
        file_tools.write_file(str(outside / "pwn.txt"), "x")
    with pytest.raises(PathAccessError):
        file_tools.read_file(".vnag/tool_filesystem.json")


def test_file_tools_blocks_credentials_git_hooks_and_invalid_raw_paths(
    allowed_root: Path,
) -> None:
    (allowed_root / ".git" / "hooks").mkdir(parents=True)
    hook: Path = allowed_root / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    cred: Path = allowed_root / "connect_openai.json"
    cred.write_text('{"api_key": "sk-123"}', encoding="utf-8")

    assert "echo ok" in file_tools.read_file(str(hook))

    none_arg: Any = None
    for op in (
        lambda: file_tools.write_file(str(hook), "pwn"),
        lambda: file_tools.delete_file(str(hook)),
        lambda: file_tools.replace_content(str(hook), "ok", "bad"),
        lambda: file_tools.replace_line_block(str(hook), 1, 1, "bad"),
        lambda: file_tools.read_file(str(cred)),
        lambda: file_tools.read_file_snippet(str(cred)),
        lambda: file_tools.check_file(str(cred)),
        lambda: file_tools.write_file(str(cred), "{}"),
        lambda: file_tools.delete_file(str(cred)),
        lambda: file_tools.read_file(r"\\server\share\file.txt"),
        lambda: file_tools.read_file("sample.txt:ads"),
        lambda: file_tools.write_file("CON", "x"),
        lambda: file_tools.write_file(none_arg, "x"),
        lambda: file_tools.glob_files(".", none_arg),
    ):
        with pytest.raises(PathAccessError):
            op()


def test_delete_file_refuses_terminal_symlink_and_preserves_target(
    allowed_root: Path,
) -> None:
    (allowed_root / "sub").mkdir()
    target: Path = allowed_root / "important.txt"
    target.write_text("keep-me", encoding="utf-8")
    link_path: Path = allowed_root / "alias.txt"
    try:
        os.symlink(target, link_path)
    except OSError:
        pytest.skip("当前环境无创建符号链接权限")

    with pytest.raises(PathAccessError, match="符号链接"):
        file_tools.delete_file(str(link_path))
    with pytest.raises(PathAccessError, match="符号链接"):
        file_tools.delete_file("sub/../alias.txt")

    assert target.is_file()
    assert target.read_text(encoding="utf-8") == "keep-me"
    assert link_path.is_symlink()


def test_list_glob_and_search_filter_runtime_credentials_and_bad_patterns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    (workspace / ".vnag").mkdir()
    (workspace / "sub").mkdir()

    safe_file: Path = workspace / "sub" / "ok.txt"
    safe_file.write_text("shared-needle", encoding="utf-8")
    (workspace / "connect_openai.json").write_text("shared-needle", encoding="utf-8")
    (workspace / ".vnag" / "mcp_config.json").write_text("shared-needle", encoding="utf-8")

    monkeypatch.chdir(workspace)

    listed: str = file_tools.list_directory(".")
    assert "sub" in listed
    assert ".vnag" not in listed
    assert "connect_openai.json" not in listed

    globbed: str = file_tools.glob_files(".", "**/*")
    assert str(safe_file.resolve()) in globbed
    assert "connect_openai.json" not in globbed
    assert "mcp_config.json" not in globbed

    searched: str = file_tools.search_content(".", "shared-needle")
    assert str(safe_file.resolve()) in searched
    assert "connect_openai.json" not in searched
    assert "mcp_config.json" not in searched
    assert "已跳过" not in searched

    # 拒绝包含越界/非法语法的 glob pattern
    for bad_pattern in ("../outside/*.txt", "/etc/*", r"\\server\share\*", "C:*.txt", "a\x00b"):
        with pytest.raises(PathAccessError):
            file_tools.glob_files(".", bad_pattern)


def test_list_glob_and_search_filter_escaping_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()

    safe_file: Path = workspace / "ok.txt"
    safe_file.write_text("shared-needle", encoding="utf-8")
    outside_secret: Path = outside / "escape_secret.txt"
    outside_secret.write_text("shared-needle", encoding="utf-8")

    try:
        os.symlink(outside_secret, workspace / "escape_file.txt")
        os.symlink(outside, workspace / "escape_dir")
    except OSError:
        pytest.skip("当前环境无创建符号链接权限")

    monkeypatch.chdir(workspace)

    listed: str = file_tools.list_directory(".")
    assert "ok.txt" in listed
    assert "escape_file.txt" not in listed
    assert "escape_dir" not in listed

    globbed: str = file_tools.glob_files(".", "**/*")
    assert str(safe_file.resolve()) in globbed
    assert "escape_secret.txt" not in globbed

    searched: str = file_tools.search_content(".", "shared-needle")
    assert str(safe_file.resolve()) in searched
    assert "escape_secret.txt" not in searched


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction 遍历过滤专项测试")
def test_list_glob_and_search_filter_windows_junction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    workspace.mkdir()
    outside.mkdir()

    safe_file: Path = workspace / "ok.txt"
    safe_file.write_text("shared-needle", encoding="utf-8")
    (outside / "escape_secret.txt").write_text("shared-needle", encoding="utf-8")

    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(workspace / "junc_out"), str(outside)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"无法创建 NTFS junction: {proc.stderr}")

    monkeypatch.chdir(workspace)

    listed: str = file_tools.list_directory(".")
    assert "ok.txt" in listed
    assert "junc_out" not in listed

    globbed: str = file_tools.glob_files(".", "**/*")
    assert str(safe_file.resolve()) in globbed
    assert "escape_secret.txt" not in globbed

    searched: str = file_tools.search_content(".", "shared-needle")
    assert str(safe_file.resolve()) in searched
    assert "escape_secret.txt" not in searched


def test_file_tools_respects_active_use_path_policy(tmp_path: Path) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    spill_dir: Path = (tmp_path / "home" / "sessions" / "s1" / "spill").resolve()
    workspace.mkdir()
    spill_dir.mkdir(parents=True)
    spill_file: Path = spill_dir / "out.txt"
    spill_file.write_text("spilled-body", encoding="utf-8")

    policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=tmp_path / "home",
    )
    with use_path_policy(policy):
        assert file_tools.read_file(str(spill_file)) == "spilled-body"
        with pytest.raises(PathAccessError, match="spill"):
            file_tools.write_file(str(spill_file), "mutate")
