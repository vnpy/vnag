from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest

from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import ModelInfo, Request, Response, ToolCall, ToolError
from vnag import spill
from vnag.policy import PathAccessError, PathPolicy, use_path_policy
from vnag.tools import file_tools, terminal_tools
from vnag.tools.helpers import file_patch as _patch, file_search as _local_search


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
        if proc.returncode != 0:
            raise AssertionError(f"tasklist 查询失败: {proc.stderr}")
        return f'"{pid}"' in proc.stdout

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


def _make_fake_rg(tmp_path: Path, name: str, script_body: str) -> str:
    py_script: Path = tmp_path / f"{name}.py"
    py_script.write_text(script_body, encoding="utf-8")
    if sys.platform == "win32":
        wrapper: Path = tmp_path / f"{name}.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_script}" %*\r\n',
            encoding="utf-8",
        )
        return str(wrapper)
    wrapper = tmp_path / f"{name}.sh"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{py_script}" "$@"\n',
        encoding="utf-8",
    )
    os.chmod(wrapper, 0o755)
    return str(wrapper)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root: Path = (tmp_path / "workspace").resolve()
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def test_file_tools_reject_blank_paths(workspace: Path) -> None:
    with pytest.raises(ToolError, match="file_path must be a non-empty string"):
        file_tools.read_tool.execute({"file_path": "   "})
    with pytest.raises(ToolError, match="file_path must be a non-empty string"):
        file_tools.write_tool.execute({"file_path": "   ", "content": "a"})
    with pytest.raises(ToolError, match="file_path must be a non-empty string"):
        file_tools.edit_tool.execute({
            "file_path": "   ", "old_string": "a", "new_string": "b",
        })

    assert not list(workspace.iterdir())


@pytest.mark.parametrize("field", ["offset", "limit"])
@pytest.mark.parametrize("value", [1.5, float("nan")])
def test_read_rejects_non_integer_paging(workspace: Path, field: str, value: float) -> None:
    target = workspace / "lines.txt"
    target.write_bytes(b"one\ntwo\n")
    arguments: dict[str, Any] = {field: value}
    with pytest.raises(ToolError, match=field):
        file_tools.read(target.name, **arguments)


@pytest.mark.parametrize("limit", [2001, 99999])
def test_read_rejects_limit_above_cap(workspace: Path, limit: int) -> None:
    target = workspace / "short.txt"
    target.write_bytes(b"one")
    with pytest.raises(ToolError, match="limit.*2000"):
        file_tools.read_tool.execute({"file_path": target.name, "limit": limit})


def test_read_windowed_paging_and_errors(workspace: Path) -> None:
    sample: Path = workspace / "sample.txt"
    sample.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    page1: str = file_tools.read("sample.txt", offset=1, limit=2)
    assert "1: line1\n2: line2" in page1
    assert "Showing lines 1-2 of 4. Use offset=3 to continue." in page1

    page2: str = file_tools.read("sample.txt", offset=3, limit=5)
    assert "3: line3\n4: line4" in page2
    assert "End of file - total 4 lines" in page2

    # 空文件在 offset=1 时允许返回 EOF 页脚；越界或非法参数抛出 ToolError
    empty: Path = workspace / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert file_tools.read(empty.name) == (
        f"<path>{empty}</path>\n<type>file</type>\n<content>\n(End of file - total 0 lines)\n</content>"
    )
    with pytest.raises(ToolError, match="offset 5 is out of range"):
        file_tools.read("sample.txt", offset=5)
    for invalid in (-3, 0, True):
        with pytest.raises(ToolError, match="offset"):
            file_tools.read("sample.txt", offset=invalid)
        with pytest.raises(ToolError, match="limit"):
            file_tools.read("sample.txt", limit=invalid)

    # 单行超 2000 字符截断
    (workspace / "long.txt").write_text("a" * 2500 + "\nsecond\n", encoding="utf-8")
    long_out: str = file_tools.read("long.txt")
    assert "line truncated to 2000 chars" in long_out
    assert "2: second" in long_out

    # 每行 31 个字节，含行间换行的 1600 行正文占 51199 字节，行号和外层标记不计入预算。
    dense = workspace / "dense.txt"
    dense.write_bytes("".join(f"row-{i:04d}-{'x' * 22}\n" for i in range(1, 2001)).encode())
    chunk1 = file_tools.read("dense.txt")
    assert len(chunk1.encode()) > file_tools.READ_MAX_BYTES
    assert chunk1.endswith(
        f"1600: row-1600-{'x' * 22}\n\n(Output capped. Showing lines 1-1600. Use offset=1601 to continue.)\n</content>"
    )

    chunk2 = file_tools.read("dense.txt", offset=1601)
    assert f"<content>\n1601: row-1601-{'x' * 22}\n" in chunk2
    assert chunk2.endswith(f"2000: row-2000-{'x' * 22}\n\n(End of file - total 2000 lines)\n</content>")

    # 拒绝目录、缺失文件、二进制与非法 UTF-8
    (workspace / "sub").mkdir()
    (workspace / "bin.dat").write_bytes(b"abc\x00def")
    (workspace / "bad_utf8.txt").write_bytes(b"\xff\xfe\xfd")
    for target in ("sub", "missing.txt", "bin.dat", "bad_utf8.txt"):
        with pytest.raises(ToolError):
            file_tools.read(target)


def test_read_counts_complete_lines_across_chunks(workspace: Path) -> None:
    target: Path = workspace / "wrapped.txt"
    target.write_bytes(("汉" * 131_072 + "\n甲\r\n\r\n末行").encode())

    excerpt: str = "汉" * 2000
    assert file_tools.read(target.name, limit=1) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n1: {excerpt}... (line truncated to 2000 chars)\n\n"
        "(Showing lines 1-1 of 4. Use offset=2 to continue.)\n</content>"
    )
    assert file_tools.read(target.name, offset=2, limit=3) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n2: 甲\n3: \n4: 末行\n\n"
        "(End of file - total 4 lines)\n</content>"
    )


@pytest.mark.parametrize("chunk_bytes", [1, 4])
def test_read_strips_only_initial_bom_across_chunks(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, chunk_bytes: int,
) -> None:
    monkeypatch.setattr(file_tools, "_READ_CHUNK_BYTES", chunk_bytes)
    target = workspace / "split.txt"
    target.write_bytes("\ufeff🙂\r\n\ufeff末".encode())
    assert file_tools.read(target.name) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n1: 🙂\n2: \ufeff末\n\n"
        "(End of file - total 2 lines)\n</content>"
    )

    target.write_bytes(b"\xef\xbb\xbf")
    assert "<content>\n(End of file - total 0 lines)\n</content>" in file_tools.read(target.name)


def test_read_truncates_by_utf16_units_and_returns_utf8_text(workspace: Path) -> None:
    target = workspace / "emoji.txt"
    target.write_bytes(("🙂" * 1000 + "\n" + "x" * 1999 + "🙂z").encode())
    output = file_tools.read(target.name)
    assert output.split("\n")[3:5] == [
        f"1: {'🙂' * 1000}",
        f"2: {'x' * 1999}�... (line truncated to 2000 chars)",
    ]


def test_read_distinguishes_crlf_from_lone_cr_at_line_limit(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 首块恰好在 CR 处结束，下一块的首字符决定该行是否超长。
    monkeypatch.setattr(file_tools, "_READ_CHUNK_BYTES", 2001)
    target = workspace / "boundary.txt"
    prefix = "x" * 2000
    target.write_bytes(f"{prefix}\r\n{prefix}\rXYZ\nnext".encode())

    assert file_tools.read(target.name).split("\n")[3:6] == [
        f"1: {prefix}",
        f"2: {prefix}... (line truncated to 2000 chars)",
        "3: next",
    ]


def test_read_skips_dense_chunks_on_both_sides_of_page(workspace: Path) -> None:
    target = workspace / "dense.txt"
    data = b"x\n" * 65_536 + "甲\r\n乙\n".encode() + b"\n" * 65_536 + b"last"
    target.write_bytes(data)

    assert file_tools.read(target.name, offset=65_537, limit=2) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n65537: 甲\n65538: 乙\n\n"
        "(Showing lines 65537-65538 of 131075. Use offset=65539 to continue.)\n</content>"
    )


@pytest.mark.parametrize("suffix", [b"\xff\n", b"\xe6\xb1"])
def test_read_rejects_invalid_utf8_in_later_chunk_after_page_is_full(workspace: Path, suffix: bytes) -> None:
    target: Path = workspace / "late_invalid.txt"
    target.write_bytes(b"first\n" + b"x" * 70_000 + suffix)

    with pytest.raises(ToolError, match="invalid UTF-8 text"):
        file_tools.read(target.name, limit=1)


def test_read_byte_budget_at_three_digit_line_number(workspace: Path) -> None:
    target: Path = workspace / "numbered.txt"
    target.write_bytes(b"a\n" * 98 + "甲\n🙂\n末".encode())

    # 两行 UTF-8 正文加行间换行刚好 8 字节。
    full = file_tools._read_lines(target, "sample", offset=99, limit=2, max_bytes=8)
    assert full.lines == [(99, "甲"), (100, "🙂")]
    assert full.total_lines == 101
    assert not full.truncated_by_bytes

    page = file_tools._read_lines(target, "sample", offset=99, limit=2, max_bytes=7)
    assert page.lines == [(99, "甲")]
    assert page.total_lines == 101
    assert page.truncated_by_bytes
    assert file_tools._format_read("sample", page, offset=99) == (
        "<path>sample</path>\n<type>file</type>\n<content>\n99: 甲\n\n"
        "(Output capped. Showing lines 99-99. Use offset=100 to continue.)\n</content>"
    )

    short = file_tools._read_lines(target, "sample", offset=99, limit=2, max_bytes=2)
    assert short.lines == [] and short.truncated_by_bytes


def test_write_reports_operation_and_preserves_supplied_bytes(workspace: Path) -> None:
    target = workspace / "nested" / "note.txt"
    content = "\ufeffA\r\nB\nC"
    assert file_tools.write_tool.execute({"file_path": "nested/note.txt", "content": content}) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\nCreated file\n</content>"
    )
    assert target.read_bytes() == content.encode()

    target.write_bytes(b"\xff\x00")
    assert file_tools.write(file_path=str(target), content="") == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\nUpdated file\n</content>"
    )
    assert target.read_bytes() == b""


@pytest.mark.parametrize(("data", "message"), [(b"a\x00b", "binary file"), (b"a\xffb", "UTF-8")])
def test_edit_rejects_non_text_without_changing_bytes(workspace: Path, data: bytes, message: str) -> None:
    target = workspace / "nontext"
    target.write_bytes(data)
    with pytest.raises(ToolError, match=message):
        file_tools.edit(target.name, "a", "b")
    assert target.read_bytes() == data


def test_edit_rejects_late_nul_beyond_read_sample(workspace: Path) -> None:
    target = workspace / "late-nul.txt"
    data = b"a" * 8192 + b"\x00b"
    target.write_bytes(data)
    assert "1: aaa" in file_tools.read(target.name)
    with pytest.raises(ToolError, match="binary file"):
        file_tools.edit(target.name, "b", "c")
    assert target.read_bytes() == data


@pytest.mark.parametrize(
    ("original", "old", "new", "expected"),
    [
        ("\ufeffa\r\nb\nc\r\n", "a\nb", "x\r\ny", "x\r\ny\r\nc\r\n"),
        ("a\nb\r\nc", "a\r\nb", "x\r\ny", "x\ny\nc"),
        ("a\r\nb", "a\n", "a\r\n", "a\r\nb"),
        ("aaa", "aa", "", "a"),
    ],
)
def test_edit_literal_replacement_and_line_endings(
    workspace: Path, original: str, old: str, new: str, expected: str,
) -> None:
    target = workspace / "before"
    target.write_bytes(original.encode())
    result = file_tools.edit_tool.execute({"file_path": target.name, "old_string": old, "new_string": new})
    assert result == f"The file {target} has been updated successfully."
    assert target.read_bytes() == expected.encode()


def test_edit_uses_first_4096_utf16_units_to_choose_line_endings(workspace: Path) -> None:
    target = workspace / "sample"
    prefix = "🙂" * 2047
    target.write_bytes(f"{prefix}\r\nb\nc\n".encode())
    file_tools.edit(target.name, "c", "d")
    assert target.read_bytes() == f"{prefix}\r\nb\r\nd\r\n".encode()


def test_edit_strict_matching_crlf_preservation_and_write_errors(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target: Path = workspace / "code.py"
    target.write_bytes(b"alpha = 1\r\nbeta = 2\r\nalpha = 1\r\n")

    # 故意将仅限关键字的 replace_all 作为位置参数传入。
    with pytest.raises(TypeError, match="positional"):
        file_tools.edit("code.py", "alpha = 1", "alpha = 9", True)  # type: ignore[call-arg]

    with pytest.raises(ToolError, match="old_string was not found"):
        file_tools.edit("code.py", "missing", "x")
    with pytest.raises(ToolError, match="old_string matched 2 times.*replace_all"):
        file_tools.edit("code.py", "alpha = 1", "alpha = 9")
    with pytest.raises(ToolError, match="old_string must be a non-empty string"):
        file_tools.edit("code.py", "", "x")
    with pytest.raises(ToolError, match="old_string and new_string must differ"):
        file_tools.edit("code.py", "beta = 2", "beta = 2")
    assert target.read_bytes() == b"alpha = 1\r\nbeta = 2\r\nalpha = 1\r\n"

    ok_single = file_tools.edit("code.py", "beta = 2", "beta = 20")
    assert ok_single == f"The file {target} has been updated successfully."
    assert target.read_bytes() == b"alpha = 1\r\nbeta = 20\r\nalpha = 1\r\n"

    ok_all = file_tools.edit("code.py", "alpha = 1", "alpha = 9", replace_all=True)
    assert ok_all == f"The file {target} has been updated. All occurrences were successfully replaced."
    assert target.read_bytes() == b"alpha = 9\r\nbeta = 20\r\nalpha = 9\r\n"

    def _boom_write(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(file_tools.file_patch, "atomic_write_text", _boom_write)
    with pytest.raises(ToolError, match="disk full"):
        file_tools.write("code.py", "x")
    with pytest.raises(ToolError, match="disk full"):
        file_tools.edit("code.py", "beta = 20", "beta = 30")
    assert target.read_bytes() == b"alpha = 9\r\nbeta = 20\r\nalpha = 9\r\n"


def test_patch_additions_keep_file_boundaries_and_original_line_numbers() -> None:
    patch = (
        "\n<<'EOF'\n*** Begin Patch\n*** Add File: a\n+one\n+\n"
        "*** Add File: empty\n*** Add File: b\n+two\n*** End Patch\nEOF"
    )
    operations = _patch.parse_patch(patch)
    assert [(op.path, op.line_number, op.content) for op in operations] == [
        ("a", 4, "one\n\n"), ("empty", 7, ""), ("b", 8, "two\n"),
    ]

    with pytest.raises(ToolError, match="line 11:.*after"):
        _patch.parse_patch(patch.replace("+two", "+two\n*** End Patch\n+extra"))


def test_patch_distinguishes_indented_context_from_headers() -> None:
    patch = (
        "*** Begin Patch\n*** Update File: note\n*** End of File\n"
        " *** Add File: other\n *** End Patch\n@@ anchor\n-old\n+new\n*** End Patch"
    )
    [operation] = _patch.parse_patch(patch)
    first, second = operation.hunks
    assert first.old_lines == first.new_lines == ["*** Add File: other", "*** End Patch"]
    assert not first.is_end_of_file
    assert second.context == "anchor"
    assert second.old_lines == ["old"]
    assert second.new_lines == ["new"]


def test_apply_patch_empty_batch(workspace: Path) -> None:
    assert file_tools.apply_patch("*** Begin Patch\n*** End Patch") == "Success. No operations in patch."
    assert not list(workspace.iterdir())


def test_apply_patch_groups_completed_paths_and_reports_move_destination(workspace: Path) -> None:
    (workspace / "keep.txt").write_bytes(b"line1\r\nline2\r\nline3\r\n")
    (workspace / "old.txt").write_bytes(b"before\nend\n")
    (workspace / "drop.txt").write_bytes(b"bye\n")
    patch = (
        "*** Begin Patch\n"
        "*** Delete File: drop.txt\n"
        "*** Update File: keep.txt\n@@ line1\n-line2\n+line2-updated\n"
        "*** Add File: created/new.txt\n+hello\n+world\n"
        "*** Update File: old.txt\n*** Move to: moved/renamed.txt\n"
        "@@\n-before\n+after\n end\n*** End of File\n*** End Patch"
    )
    result = file_tools.apply_patch_tool.execute({"input": patch})
    assert isinstance(result, str)
    assert result.splitlines() == [
        "Success. Updated the following files:",
        f"A {workspace / 'created/new.txt'}",
        f"M {workspace / 'keep.txt'}",
        f"M {workspace / 'moved/renamed.txt'}",
        f"D {workspace / 'drop.txt'}",
    ]
    assert (workspace / "created/new.txt").read_bytes() == b"hello\nworld\n"
    assert (workspace / "keep.txt").read_bytes() == b"line1\r\nline2-updated\r\nline3\r\n"
    assert not (workspace / "old.txt").exists()
    assert (workspace / "moved/renamed.txt").read_bytes() == b"after\nend\n"
    assert not (workspace / "drop.txt").exists()


@pytest.mark.parametrize("path", ["../restricted/escape.txt", ".vnag/blocked.txt", "file/child.txt"])
def test_apply_patch_rejects_invalid_paths_before_writing(workspace: Path, path: str) -> None:
    policy = PathPolicy(cwd=workspace).with_denied_root(workspace.parent / "restricted")
    (workspace / "file").write_bytes(b"original\n")
    patch = (
        "*** Begin Patch\n*** Add File: no_write.txt\n+x\n"
        f"*** Delete File: file\n*** Add File: {path}\n+bad\n*** End Patch"
    )
    with use_path_policy(policy), pytest.raises(ToolError, match="Patch rejected before any change"):
        file_tools.apply_patch(patch)
    assert (workspace / "file").read_bytes() == b"original\n"
    assert not (workspace / "no_write.txt").exists()
    assert not (workspace / path).exists()


def test_apply_patch_rejects_first_write_in_read_only_mode(workspace: Path) -> None:
    policy = PathPolicy(cwd=workspace, sandbox_mode="read-only")
    patch = "*** Begin Patch\n*** Add File: .git/hooks/post-checkout\n+blocked\n*** Add File: last\n+late\n*** End Patch"
    with use_path_policy(policy), pytest.raises(ToolError, match="(?s)Patch rejected before any change.*read-only"):
        file_tools.apply_patch(patch)
    assert not list(workspace.iterdir())


def test_apply_patch_stops_at_failed_write_without_rollback(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = workspace / "first"
    second = workspace / "second"
    last = workspace / "last"
    first.write_bytes(b"one\n")
    second.write_bytes(b"two\n")
    write = _patch.atomic_write_text
    attempts: list[Path] = []

    def fail_second_write(target: Path, content: str) -> None:
        attempts.append(target)
        if target == second:
            raise OSError("disk full")
        write(target, content)

    monkeypatch.setattr(_patch, "atomic_write_text", fail_second_write)
    patch = (
        "*** Begin Patch\n*** Update File: first\n-one\n+ONE\n"
        "*** Update File: second\n-two\n+TWO\n*** Add File: last\n+late\n*** End Patch"
    )
    lines = file_tools.apply_patch(patch).splitlines()
    assert lines[:4] == ["Patch stopped after 1 of 3 operations.", "Completed:", f"M {first}", "Failed:"]
    assert f"operation 2 (update {second}, patch line 5)" in lines[4] and "disk full" in lines[4]
    assert lines[5:] == ["Not executed:", f"- operation 3 (add {last})"]
    assert attempts == [first, second]
    assert first.read_bytes() == b"ONE\n"
    assert second.read_bytes() == b"two\n"
    assert not last.exists()


@pytest.mark.parametrize("published", [False, True])
def test_apply_patch_distinguishes_first_failure_from_unknown_outcome(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, published: bool,
) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    replace = os.replace

    def fail_replace(temporary: str | Path, destination: Path) -> None:
        assert destination == target
        assert Path(temporary).read_bytes() == b"new\n"
        if published:
            replace(temporary, destination)
        raise OSError("I/O failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    patch = "*** Begin Patch\n*** Update File: note\n-old\n+new\n*** Add File: last\n+late\n*** End Patch"
    if published:
        message = file_tools.apply_patch(patch)
        assert message.startswith("Patch stopped after 0 of 2 operations.\nOutcome unknown:")
        assert "re-read the affected files before retrying" in message
        assert message.endswith(f"Not executed:\n- operation 2 (add {workspace / 'last'})")
        assert target.read_bytes() == b"new\n"
    else:
        with pytest.raises(ToolError) as error:
            file_tools.apply_patch(patch)
        message = str(error.value)
        assert message.startswith("Patch rejected before any change (1 problems):")
        assert target.read_bytes() == b"old\n"

    assert f"operation 1 (update {target}, patch line 2)" in message
    assert "I/O failure" in message
    assert list(workspace.iterdir()) == [target]


def test_glob_and_grep_python_fallback_security_limits_and_overflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    spill_dir: Path = home_dir / "spill" / "sess-1"
    for folder in (workspace / "src", workspace / ".git", workspace / ".vnag", outside):
        folder.mkdir(parents=True)

    # 刻意在 .git/.vnag/outside 下放同样匹配 *.py 的危险样本，确保过滤真实生效
    (workspace / "src" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (workspace / "src" / "b.md").write_text("alpha doc\n", encoding="utf-8")
    (workspace / ".git" / "hidden.py").write_text("alpha git\n", encoding="utf-8")
    (workspace / ".vnag" / "secret.py").write_text("alpha vnag\n", encoding="utf-8")
    (workspace / "connect_openai.json").write_text('{"k": "alpha"}\n', encoding="utf-8")
    (outside / "leak.py").write_text("alpha outside\n", encoding="utf-8")

    created_escape: bool = False
    try:
        os.symlink(outside / "leak.py", workspace / "link_leak.py")
        created_escape = True
    except OSError:
        pass
    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(workspace / "junc_out"), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            created_escape = True

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    policy: PathPolicy = PathPolicy(cwd=workspace, home_dir=home_dir, spill_dir=spill_dir)

    with use_path_policy(policy), spill.use_spill_dir(spill_dir):
        # 不限后缀检索全部文件与内容，确认凭据、.git、.vnag 与越界链接均被拦截
        glob_all: str = file_tools.glob("*")
        assert "src/a.py" in glob_all
        assert "src/b.md" in glob_all
        assert "connect_openai.json" not in glob_all
        assert "hidden.py" not in glob_all
        assert "secret.py" not in glob_all
        if created_escape:
            assert "leak.py" not in glob_all

        grep_all: str = file_tools.grep("alpha")
        assert "src/a.py" in grep_all
        assert "src/b.md" in grep_all
        assert "connect_openai.json" not in grep_all
        assert "hidden.py" not in grep_all
        assert "secret.py" not in grep_all
        if created_escape:
            assert "leak.py" not in grep_all

        grep_py: str = file_tools.grep("alpha", include="*.py")
        assert "src/a.py" in grep_py
        assert "src/b.md" not in grep_py
        assert "hidden.py" not in grep_py
        assert "secret.py" not in grep_py

        # 非法 include / 正则 / 越界 glob 均明确失败
        with pytest.raises(ToolError, match="正向"):
            file_tools.grep("alpha", include="!*.py")
        with pytest.raises(ToolError, match="逗号"):
            file_tools.grep("alpha", include="*.py,*.md")
        with pytest.raises(ToolError, match="无效正则表达式"):
            file_tools.grep("[unclosed")
        with pytest.raises(PathAccessError):
            file_tools.glob("../outside/*.py")

        # 触发扫描上限时明确提示不完整，禁止宣称 Full
        for idx in range(5):
            (workspace / "src" / f"extra_{idx}.py").write_text(
                f"alpha item {idx}\n", encoding="utf-8"
            )
        monkeypatch.setattr(_local_search, "_MAX_SCAN_FILES", 2)
        capped_scan_glob: str = file_tools.glob("*.py")
        assert "Scan limit reached" in capped_scan_glob
        assert "Full sorted result" not in capped_scan_glob
        capped_scan_grep: str = file_tools.grep("alpha", include="*.py")
        assert "Scan limit reached" in capped_scan_grep
        assert "Full grep result" not in capped_scan_grep
        monkeypatch.setattr(_local_search, "_MAX_SCAN_FILES", 50_000)

        # 未触达扫描上限但超过展示条数时落盘到 spill_dir 并支持只读回看
        capped_glob: str = _local_search.run_glob(
            "*.py", ".", policy, max_results=2
        )
        assert "Showing 2 of" in capped_glob
        assert "Full sorted result stored at:" in capped_glob

        capped_grep: str = _local_search.run_grep(
            "alpha", ".", "*.py", policy, max_matches=2
        )
        assert "Found 2 of" in capped_grep
        assert "Full grep result stored at:" in capped_grep
        spill_file: Path = next(spill_dir.glob("*grep-results.txt"))
        assert "alpha item 4" in file_tools.read(str(spill_file))
        assert "alpha item 4" in file_tools.grep("alpha item 4", path=str(spill_file))


def test_glob_and_grep_rg_priority_root_alignment_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    (workspace / "sub" / "inner").mkdir(parents=True)
    outside.mkdir()
    inner_py: Path = workspace / "sub" / "inner" / "ok.py"
    inner_py.write_text("needle = 42\n", encoding="utf-8")
    outside_py: Path = outside / "escape.py"
    outside_py.write_text("needle = 99\n", encoding="utf-8")
    cred_file: Path = workspace / "sub" / "connect_openai.json"
    cred_file.write_text('{"needle": "secret"}\n', encoding="utf-8")

    meta_log: Path = tmp_path / "rg_meta.json"
    fake_rg: str = _make_fake_rg(
        tmp_path,
        "fake_rg",
        f"""
import json, os, pathlib, sys
argv = sys.argv[1:]
pathlib.Path({str(meta_log)!r}).write_text(
    json.dumps({{"cwd": os.getcwd(), "argv": argv}}),
    encoding="utf-8",
)
if "--files" in argv:
    print("inner/ok.py")
    print("connect_openai.json")
    print({str(outside_py)!r})
    sys.exit(0)
if "--json" in argv:
    for p, line in [
        ("inner/ok.py", "needle = 42\\n"),
        ("connect_openai.json", '{{"needle": "secret"}}\\n'),
        ({str(outside_py)!r}, "needle = 99\\n"),
    ]:
        print(json.dumps({{
            "type": "match",
            "data": {{
                "path": {{"text": p}},
                "line_number": 1,
                "lines": {{"text": line}},
            }},
        }}))
    sys.exit(0)
""",
    )
    monkeypatch.setattr(shutil, "which", lambda name: fake_rg if name == "rg" else None)

    policy: PathPolicy = PathPolicy(cwd=workspace)
    with use_path_policy(policy):
        # 目录搜索使用 cwd=search_root，相对路径还原回 workspace 显示并二次过滤
        glob_out: str = file_tools.glob("*.py", path="sub")
        assert glob_out == "sub/inner/ok.py"
        glob_meta: dict[str, Any] = json.loads(meta_log.read_text(encoding="utf-8"))
        assert Path(glob_meta["cwd"]).resolve() == (workspace / "sub").resolve()
        assert "--no-config" in glob_meta["argv"]

        grep_out: str = file_tools.grep("needle", path="sub", include="inner/*.py")
        assert "sub/inner/ok.py" in grep_out
        assert "Line 1: needle = 42" in grep_out
        assert "connect_openai.json" not in grep_out
        assert "escape.py" not in grep_out
        grep_meta: dict[str, Any] = json.loads(meta_log.read_text(encoding="utf-8"))
        assert Path(grep_meta["cwd"]).resolve() == (workspace / "sub").resolve()
        assert grep_meta["argv"][-2:] == ["--", "."]
        assert "--glob=inner/*.py" in grep_meta["argv"]

        # 单文件搜索提前校验 include：不匹配直接返回 No matches found
        assert file_tools.grep("needle", path="sub/inner/ok.py", include="*.md") == "No matches found"

    # rg 返回 exit 2 且仅输出 JSON summary（stdout 非空但无匹配）时必须报错，绝不返回 No matches found
    err_rg: str = _make_fake_rg(
        tmp_path,
        "err_rg",
        """
import json, sys
print(json.dumps({"type": "summary", "data": {}}))
sys.stderr.write("permission denied\\n")
sys.exit(2)
""",
    )
    monkeypatch.setattr(shutil, "which", lambda name: err_rg if name == "rg" else None)
    with use_path_policy(policy):
        with pytest.raises(ToolError, match="rg exit 2"):
            file_tools.grep("needle", path="sub")

    # rg 超 stdout 字节上限时强杀并抛 ToolError
    flood_rg: str = _make_fake_rg(
        tmp_path,
        "flood_rg",
        "import sys\nsys.stdout.write('x' * 4096)\nsys.stdout.flush()\n",
    )
    with pytest.raises(ToolError, match="超过上限"):
        _local_search._run_rg_process(
            flood_rg,
            [],
            cwd=workspace,
            max_stdout_bytes=512,
        )


def test_real_rg_subdirectory_and_single_file_include(workspace: Path) -> None:
    if shutil.which("rg") is None:
        pytest.skip("当前环境未安装 ripgrep (rg)")

    (workspace / "pkg" / "tools").mkdir(parents=True)
    target: Path = workspace / "pkg" / "tools" / "demo.py"
    target.write_text("REAL_RG_MARKER = 1\n", encoding="utf-8")

    with use_path_policy(PathPolicy(cwd=workspace)):
        hit: str = file_tools.grep("REAL_RG_MARKER", path="pkg", include="tools/*.py")
        assert "pkg/tools/demo.py" in hit
        assert (
            file_tools.grep("REAL_RG_MARKER", path=str(target), include="*.md")
            == "No matches found"
        )


@pytest.mark.parametrize(
    ("stdout", "stderr", "budget", "expected", "truncated"),
    [
        ("A" * 100, "B" * 100, 21, "AAAAA\n[stderr]\nBBBBBB", (True, True)),
        ("ok\n", "B" * 100, 20, "ok\n[stderr]\n" + "B" * 8, (False, True)),
        ("A" * 100, "err", 20, "A" * 7 + "\n[stderr]\nerr", (True, False)),
        ("A" * 100, "", 5, "AAAAA", (True, False)),
        ("", "B" * 100, 14, "[stderr]\nBBBBB", (False, True)),
        ("甲乙丙", "🍎🍏", 21, "乙丙\n[stderr]\n🍏", (True, True)),
        ("🍎🍏", "B" * 100, 15, "🍏\n[stderr]\nB", (True, True)),
        ("A" * 100, "🍎🍏", 14, "[stderr]\n🍏", (True, True)),
        ("甲乙丙", "", 5, "丙", (True, False)),
        ("ok", "err", 7, "", (True, True)),
        ("ok", "err", 8, "[stderr]", (True, True)),
        ("ok", "err", 10, "[stderr]\nr", (True, True)),
    ],
)
def test_run_shell_shared_tail_budget(
    stdout: str, stderr: str, budget: int, expected: str, truncated: tuple[bool, bool],
) -> None:
    preview = terminal_tools._select_output_tail(stdout, stderr, budget)
    assert preview.text == expected
    assert (preview.stdout_truncated, preview.stderr_truncated) == truncated


def _run_shell_output(
    workspace: Path,
    stdout: bytes,
    stderr: bytes,
    *,
    max_output: int,
) -> str:
    (workspace / "out.bin").write_bytes(stdout)
    (workspace / "err.bin").write_bytes(stderr)
    command: str = (
        f'"{sys.executable}" -c "import sys; from pathlib import Path; '
        "sys.stdout.buffer.write(Path('out.bin').read_bytes()); "
        "sys.stderr.buffer.write(Path('err.bin').read_bytes())\""
    )
    if sys.platform == "win32":
        command = f"& {command}; exit $LASTEXITCODE"

    with use_path_policy(PathPolicy(cwd=workspace)):
        return terminal_tools.run_shell(command, max_output=max_output, timeout=10)


def test_run_shell_exact_budget_needs_no_spill(workspace: Path) -> None:
    spill_dir: Path = workspace / "spill"
    with spill.use_spill_dir(spill_dir):
        result: str = _run_shell_output(workspace, "甲\n".encode(), "🍏".encode(), max_output=17)

    assert result == "甲\n[stderr]\n🍏\n[exit code: 0]"
    assert not spill_dir.exists()


@pytest.mark.parametrize(("size", "label"), [(64_000, "output"), (64_001, "stdout")])
def test_run_shell_stream_spill_threshold(workspace: Path, size: int, label: str) -> None:
    spill_dir: Path = workspace / "spill"
    with spill.use_spill_dir(spill_dir):
        result: str = _run_shell_output(workspace, b"A" * size, b"", max_output=50_000)

    (saved,) = spill_dir.iterdir()
    assert f"[{label} truncated to tail; full output: {saved}]" in result
    assert saved.read_bytes() == b"A" * size


@pytest.mark.parametrize("repeats", [100, 8800], ids=["short-stderr", "both-large"])
def test_run_shell_spills_complete_streams_and_shares_tail_budget(workspace: Path, repeats: int) -> None:
    spill_dir: Path = workspace / "spill"
    # 非 UTF-8 字节和 CRLF 必须原样落盘，跨块错位或重复写入也会改变字节序列。
    stdout: bytes = b"OUT_HEAD\r\n" + bytes(range(251)) * 8800 + b"OUT_END"
    stderr: bytes = b"ERR_HEAD\r\n" + bytes(range(253)) * repeats + b"ERR_END"
    with spill.use_spill_dir(spill_dir):
        result: str = _run_shell_output(workspace, stdout, stderr, max_output=24)

    assert result.startswith("OUT_END\n[stderr]\nERR_END\n")
    assert result.endswith("[exit code: 0]")
    assert result.count("full output:") == 2
    files: list[Path] = list(spill_dir.iterdir())
    assert len(files) == 2
    for label, expected in (("stdout", stdout), ("stderr", stderr)):
        (saved,) = (path for path in files if f"[{label} truncated to tail; full output: {path}]" in result)
        assert saved.read_bytes() == expected


def test_run_shell_spill_limit_applies_per_stream(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert terminal_tools._MAX_SPILL_BYTES == 64 * 1024 * 1024
    monkeypatch.setattr(terminal_tools, "_MAX_SPILL_BYTES", 100_000)
    spill_dir: Path = workspace / "spill"
    stdout: bytes = b"OUT_END".rjust(100_000, b"A")
    stderr: bytes = b"ERR_END".rjust(100_001, b"B")
    with spill.use_spill_dir(spill_dir):
        result: str = _run_shell_output(workspace, stdout, stderr, max_output=24)

    (saved,) = spill_dir.iterdir()
    assert saved.read_bytes() == stdout
    assert result.startswith("OUT_END\n[stderr]\nERR_END\n")
    assert f"[stdout truncated to tail; full output: {saved}]" in result
    assert result.count("full output:") == 1
    assert any(line.startswith("[stderr truncated to tail;") and "limit" in line for line in result.splitlines())
    assert result.endswith("[exit code: 0]")


def test_run_shell_keeps_raw_bytes_when_decoding_exceeds_spill_limit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(terminal_tools, "_MAX_SPILL_BYTES", 100_000)
    monkeypatch.setattr(terminal_tools, "_get_shell_encoding", lambda: "utf-8")
    spill_dir = workspace / "spill"
    original = b"\xff" * 64_000
    with spill.use_spill_dir(spill_dir):
        result = _run_shell_output(workspace, original, b"", max_output=64_000)

    [saved] = spill_dir.iterdir()
    assert f"full output: {saved}]" in result
    assert saved.read_bytes() == original


def test_run_shell_without_session_keeps_only_tails(workspace: Path) -> None:
    with spill.use_spill_dir(None):
        result: str = _run_shell_output(workspace, b"A" * 200_000 + b"23", b"B" * 200_000 + b"56", max_output=14)

    assert result.startswith("23\n[stderr]\n56\n")
    assert "truncated to tail" in result
    assert "full output" not in result
    assert result.endswith("[exit code: 0]")
    assert {path.name for path in workspace.iterdir()} == {"out.bin", "err.bin"}


def test_run_shell_spill_failure_keeps_both_tails(workspace: Path) -> None:
    blocked: Path = workspace / "file"
    blocked.touch()
    with spill.use_spill_dir(blocked):
        result: str = _run_shell_output(workspace, b"123", b"456", max_output=14)
        large: str = _run_shell_output(workspace, b"A" * 200_000 + b"23", b"B" * 200_000 + b"56", max_output=14)

    assert result.startswith("23\n[stderr]\n56\n[output truncated to tail;")
    assert "kept 14 bytes" in result
    assert "full output" not in result
    assert result.endswith("[exit code: 0]")

    assert large.startswith("23\n[stderr]\n56\n")
    assert large.count("spill failed") == 2
    assert "full output" not in large
    assert large.endswith("[exit code: 0]")
    assert blocked.read_bytes() == b""
    assert {path.name for path in workspace.iterdir()} == {"out.bin", "err.bin", "file"}


@pytest.mark.parametrize("failure", ["short-write", "close"])
def test_run_shell_discards_partial_spill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    output = terminal_tools._OutputSpill(tmp_path, "stdout.txt")
    output.write(b"start")
    assert output.path is not None and output.path.is_file()
    write, close = os.write, os.close

    def short_write(fd: int, chunk: bytes) -> int:
        return write(fd, chunk[:-1])

    def failed_close(fd: int) -> None:
        close(fd)
        raise OSError("delayed write error")

    with monkeypatch.context() as patch:
        if failure == "short-write":
            patch.setattr(os, "write", short_write)
        else:
            patch.setattr(os, "close", failed_close)
        output.write(b"end")
        output.finish()

    assert output.error == "spill failed" and output.path is None
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 信号退出状态")
def test_run_shell_reports_termination_signal(workspace: Path) -> None:
    with use_path_policy(PathPolicy(cwd=workspace)):
        output: str = terminal_tools.run_shell("kill -TERM $$")

    assert output == "(no output)\n[killed by signal: SIGTERM]"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 默认管道退出状态")
def test_run_shell_reports_pipeline_status(workspace: Path) -> None:
    with use_path_policy(PathPolicy(cwd=workspace)):
        output: str = terminal_tools.run_shell("false | printf 'error'")

    assert output == "error\n[exit code: 0]"


@pytest.mark.parametrize("field", ["timeout", "max_output"])
def test_run_shell_rejects_non_integer_limits_before_spawn(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, field: str,
) -> None:
    def unexpected_spawn(*args: Any, **kwargs: Any) -> None:
        pytest.fail("参数无效时不应启动命令")

    monkeypatch.setattr(subprocess, "Popen", unexpected_spawn)
    arguments: dict[str, Any] = {field: float("nan")}
    with pytest.raises(ToolError, match=field):
        terminal_tools.run_shell("echo started", **arguments)


def test_run_shell_explicit_argv_policy_single_spill_and_exit_code(
    tmp_path: Path,
) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    spill_dir: Path = home_dir / "spill" / "s1"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "sub").mkdir()

    argv: list[str] = terminal_tools._resolve_shell_argv("echo hi")
    if sys.platform == "win32":
        assert "-Command" in argv
        assert argv[-1] == "echo hi"
    else:
        assert argv[-2:] == ["-c", "echo hi"]

    policy: PathPolicy = PathPolicy(cwd=workspace, home_dir=home_dir, spill_dir=spill_dir)
    with use_path_policy(policy), spill.use_spill_dir(spill_dir):
        with pytest.raises(PathAccessError):
            terminal_tools.run_shell("echo x", cwd=str(outside))
        with pytest.raises(PathAccessError):
            terminal_tools.run_shell("echo x", cwd=str(spill_dir))
        with pytest.raises(ToolError, match="command"):
            terminal_tools.run_shell("   ")
        with pytest.raises(ToolError, match="timeout"):
            terminal_tools.run_shell("echo x", timeout=0)

    # 两条流都未达到按流溢写阈值，合并后超过内联预算时仍只保存一份。
    engine_spill: Path = home_dir / "spill" / "s_engine"
    engine: AgentEngine = AgentEngine(
        _DummyGateway(),
        home_dir=home_dir,
        path_policy=PathPolicy(cwd=workspace, home_dir=home_dir),
    )
    engine.init()
    cmd_big: str = (
        f'"{sys.executable}" -c "import sys; print(\'HEAD_MARK\' + \'A\'*60000 + \'尾部TAIL_END\'); '
        'print(\'B\'*60000 + \'ERR_LINE\', file=sys.stderr); sys.exit(7)"'
    )
    if sys.platform == "win32":
        cmd_big = f"& {cmd_big}; exit $LASTEXITCODE"

    res = engine.execute_tool(
        ToolCall(
            id="sh-1",
            name="run_shell",
            arguments={"command": cmd_big, "cwd": "sub"},
        ),
        spill_dir=engine_spill,
    )
    assert res.is_error is False
    assert "HEAD_MARK" not in res.content
    assert "尾部TAIL_END\n[stderr]\nBBB" in res.content
    assert "ERR_LINE\n[output truncated" in res.content
    assert "[output truncated to tail; full output:" in res.content
    assert res.content.endswith("[exit code: 7]")

    # 引擎不得二次 Spill：spill 目录中只应有一个 run-shell.txt
    (saved,) = engine_spill.glob("*.txt")
    assert str(saved) in res.content
    assert saved.read_text(encoding="utf-8") == (
        "HEAD_MARK" + "A" * 60000 + "尾部TAIL_END\n[stderr]\n" + "B" * 60000 + "ERR_LINE\n"
    )


def test_run_shell_timeout_kills_process_tree_and_background_pipe_holder(
    workspace: Path,
) -> None:
    child_pid_file: Path = workspace / "child.pid"
    launcher: Path = workspace / "spawn_tree.py"
    launcher.write_text(
        "import pathlib, subprocess, sys, time\n"
        f"pid_file = pathlib.Path({str(child_pid_file)!r})\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "print('CAPTURED_TAIL_BEFORE_TIMEOUT', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    cmd: str = (
        f'& "{sys.executable}" "{launcher}"'
        if sys.platform == "win32"
        else f'"{sys.executable}" "{launcher}"'
    )
    child_pid: int | None = None
    try:
        with use_path_policy(PathPolicy(cwd=workspace)):
            output: str = terminal_tools.run_shell(cmd, timeout=3)

        assert "[timed out after 3s; process tree terminated]" in output
        assert "CAPTURED_TAIL_BEFORE_TIMEOUT" in output
        assert child_pid_file.is_file()
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

        deadline: float = time.monotonic() + 3.0
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(child_pid)
    finally:
        if child_pid is not None and _pid_alive(child_pid):
            _force_kill_pid(child_pid)

    # 父进程立即退出、派生子进程继承 stdout 管道时，不得突破超时预算永久阻塞
    bg_pid_file: Path = workspace / "bg_child.pid"
    bg_launcher: Path = workspace / "spawn_bg.py"
    bg_launcher.write_text(
        "import pathlib, subprocess, sys\n"
        f"pid_file = pathlib.Path({str(bg_pid_file)!r})\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "print('PARENT_EXITED_OK', flush=True)\n",
        encoding="utf-8",
    )
    bg_cmd: str = (
        f'& "{sys.executable}" "{bg_launcher}"'
        if sys.platform == "win32"
        else f'"{sys.executable}" "{bg_launcher}"'
    )
    bg_pid: int | None = None
    try:
        start_ts: float = time.monotonic()
        with use_path_policy(PathPolicy(cwd=workspace)):
            bg_out: str = terminal_tools.run_shell(bg_cmd, timeout=4)
        elapsed: float = time.monotonic() - start_ts

        assert "PARENT_EXITED_OK" in bg_out
        assert elapsed < 10.0
        if bg_pid_file.is_file():
            bg_pid = int(bg_pid_file.read_text(encoding="utf-8").strip())
    finally:
        if bg_pid is not None and _pid_alive(bg_pid):
            _force_kill_pid(bg_pid)


def test_spill_helpers_session_redirection_guard_and_path_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = (tmp_path / "ws").resolve()
    home_dir: Path = (tmp_path / "home").resolve()
    spill_a: Path = home_dir / "spill" / "sess-a"
    spill_b: Path = home_dir / "spill" / "sess-b"
    workspace.mkdir()
    home_dir.mkdir()

    # resolve_session_spill_dir 拒绝非法/保留 session_id 与 symlink/junction 重定向
    assert spill.resolve_session_spill_dir(home_dir, "sess-a") == spill_a.resolve()
    for bad_id in ("", ".", "..", "a/b", "a\\b", "CON", "NUL.txt", "bad.", "bad "):
        assert spill.resolve_session_spill_dir(home_dir, bad_id) is None

    (home_dir / "session").mkdir()
    (home_dir / "spill").mkdir()
    redirected_link: Path = home_dir / "spill" / "hijacked"
    link_created: bool = False
    try:
        os.symlink(home_dir / "session", redirected_link, target_is_directory=True)
        link_created = True
    except OSError:
        if sys.platform == "win32":
            proc = subprocess.run(
                [
                    "cmd",
                    "/c",
                    "mklink",
                    "/J",
                    str(redirected_link),
                    str(home_dir / "session"),
                ],
                capture_output=True,
                check=False,
            )
            link_created = proc.returncode == 0
    if link_created:
        assert spill.resolve_session_spill_dir(home_dir, "hijacked") is None

    base: PathPolicy = PathPolicy(cwd=workspace, home_dir=home_dir)
    assert base.with_spill_dir(None) is base

    derived_a: PathPolicy = base.with_spill_dir(spill_a)
    assert derived_a.spill_dir == spill_a.resolve()
    assert derived_a.with_spill_dir(spill_a) is derived_a
    assert derived_a.is_allowed(spill_a / "x.txt", "read") is True
    assert derived_a.is_allowed(spill_a / "x.txt", "write") is False
    assert derived_a.is_allowed(spill_b / "x.txt", "read") is False

    with pytest.raises(ValueError, match="spill_dir"):
        base.with_spill_dir(home_dir)

    # UTF-8 截尾跳过多字节续字节，不产生乱码
    cn_text: str = "中文前缀-" + ("汉" * 20)
    tail_str, was_cut = spill.slice_utf8_tail(cn_text, 10)
    assert was_cut is True
    assert tail_str.encode("utf-8") and len(tail_str.encode("utf-8")) <= 10
    assert tail_str == "汉" * 3
    assert spill.slice_utf8_tail("🍎x", 4) == ("x", True)
    assert spill.slice_utf8_tail("🍎x", 5) == ("🍎x", False)
    assert spill.slice_utf8_tail("汉", 0) == ("", True)
    assert spill.slice_utf8_tail("汉", -1) == ("", True)
    assert spill.slice_utf8_tail("", 0) == ("", False)

    # spill_tool_output 正常溢写、极小预算、跳过工具与落盘失败降级不标错
    large: str = "HEAD_SIG_" + ("Z" * 2000) + "_TAIL_SIG"
    preview: str = spill.spill_tool_output(
        large,
        spill_dir=spill_a,
        tool_name="custom_tool",
        max_inline_tokens=160,
    )
    assert "HEAD_SIG_" in preview
    assert "_TAIL_SIG" in preview
    assert "[...]" in preview
    assert "Full output stored at:" in preview
    assert "Use read or grep to inspect it." in preview

    tiny_budget_preview: str = spill.spill_tool_output(
        large,
        spill_dir=spill_a,
        tool_name="custom_tool",
        max_inline_tokens=10,
    )
    assert "Full output stored at:" in tiny_budget_preview

    assert (
        spill.spill_tool_output(
            large,
            spill_dir=spill_a,
            tool_name="read",
            max_inline_tokens=160,
        )
        == large
    )
    assert (
        spill.spill_tool_output(
            large,
            spill_dir=spill_a,
            tool_name="run_shell",
            max_inline_tokens=160,
        )
        == large
    )

    def _fail_save(*_args: Any, **_kwargs: Any) -> tuple[Path, int]:
        raise OSError("disk read-only")

    monkeypatch.setattr(spill, "save_spill_text", _fail_save)
    assert (
        spill.spill_tool_output(
            large,
            spill_dir=spill_a,
            tool_name="custom_tool",
            max_inline_tokens=160,
        )
        == large
    )

    # AgentEngine.execute_tool 透传 spill_dir 时自动挂入 PathPolicy 只读白名单
    engine: AgentEngine = AgentEngine(
        _DummyGateway(),
        home_dir=home_dir,
        path_policy=base,
    )
    engine.init()
    saved_file: Path = spill_a / "saved.txt"
    spill_a.mkdir(parents=True, exist_ok=True)
    saved_file.write_text("from-spill-a\n", encoding="utf-8")

    ok_read = engine.execute_tool(
        ToolCall(id="1", name="read", arguments={"file_path": str(saved_file)}),
        spill_dir=spill_a,
    )
    deny_write = engine.execute_tool(
        ToolCall(
            id="2",
            name="write",
            arguments={"file_path": str(saved_file), "content": "mut"},
        ),
        spill_dir=spill_a,
    )
    deny_cross = engine.execute_tool(
        ToolCall(id="3", name="read", arguments={"file_path": str(saved_file)}),
        spill_dir=spill_b,
    )
    assert ok_read.is_error is False and "from-spill-a" in ok_read.content
    assert deny_write.is_error is True and "只读" in deny_write.content
    assert deny_cross.is_error is True and "运行目录" in deny_cross.content
