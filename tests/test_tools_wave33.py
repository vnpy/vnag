from contextlib import closing, suppress
import errno
import os
from pathlib import Path
import shlex
import subprocess
import sys
from threading import Event
import time
from typing import Any
from unittest.mock import Mock

import pytest

from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import ModelInfo, Request, Response, ToolCall, ToolError
from vnag import shell, spill
from vnag.policy import PathPolicy, use_path_policy
from vnag.profile import SHELL_TOOL, build_system_prompt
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


def test_file_mutation_schemas_request_paths_before_content() -> None:
    for tool, fields, hint in (
        (file_tools.write_tool, ["file_path", "content"], "before `content`"),
        (file_tools.edit_tool, ["file_path", "old_string", "new_string"], "before `old_string` and `new_string`"),
    ):
        schema = tool.get_schema().parameters
        assert list(schema["properties"])[:len(fields)] == schema["required"] == fields
        assert f"Provide `file_path` {hint} in the arguments." in schema["properties"]["file_path"]["description"]


@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf")])
def test_file_dispatch_rejects_non_json_numbers_before_field_validation(workspace: Path, number: float) -> None:
    with pytest.raises(ToolError, match="tool execution arguments must be losslessly JSON-serializable"):
        file_tools.read_tool.execute({"file_path": "never-read", "offset": number})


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


def test_read_window_keeps_a_high_surrogate_and_counts_its_utf8_replacement(workspace: Path) -> None:
    target = workspace / "emoji.txt"
    target.write_text("abcd😀z", encoding="utf-8")
    text = "abcd�... (line truncated to 5 chars)"
    size = len(text.encode())

    page = file_tools._read_lines(target, str(target), offset=1, limit=1, max_line_length=5, max_bytes=size)
    assert page.lines == [(1, "abcd\ud83d... (line truncated to 5 chars)")]
    assert page.remaining_bytes == 0
    assert file_tools._format_read(str(target), page, offset=1).encode() == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n1: {text}\n\n"
        "(End of file - total 1 lines)\n</content>"
    ).encode()

    short_page = file_tools._read_lines(target, str(target), offset=1, limit=1, max_line_length=5, max_bytes=size - 1)
    assert short_page.lines == [] and short_page.truncated_by_bytes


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

    # 在刷盘时失败，让写入和编辑共同经过暂存文件的错误处理与清理。
    monkeypatch.setattr(os, "fsync", Mock(side_effect=OSError(errno.ENOSPC, "disk full")))
    with pytest.raises(ToolError, match="cannot write .*code.py.*disk full"):
        file_tools.write("code.py", "x")
    with pytest.raises(ToolError, match="cannot write .*code.py.*disk full"):
        file_tools.edit("code.py", "beta = 20", "beta = 30")
    assert list(workspace.iterdir()) == [target]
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


@pytest.mark.parametrize("relative", [True, False])
def test_search_excludes_only_the_protected_tree(tmp_path: Path, relative: bool) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = workspace if relative else tmp_path / "outside"
    home = root / "runtime[1]"
    public = root / "sub" / home.name / "note"
    home.mkdir(parents=True)
    public.parent.mkdir(parents=True)
    public.write_bytes(b"needle")
    (home / "private").write_bytes(b"needle")

    path = None if relative else str(root)
    shown = str(public.relative_to(workspace) if relative else public)
    with use_path_policy(PathPolicy(cwd=workspace, home_dir=home)):
        assert file_tools.glob("*", path) == shown
        assert file_tools.grep("needle", path) == f"Found 1 match\n\n{shown}\nLine 1: needle"


@pytest.mark.parametrize("path", ["parent", "absolute-dot", "absolute-slashes", "././.", ".//"])
def test_search_skips_protected_contents_before_collecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str,
) -> None:
    workspace = tmp_path / "ws"
    home = workspace / "engine"
    home.mkdir(parents=True)
    (home / "private").write_bytes(b"needle" * 4096)
    (workspace / "public").write_bytes(b"needle")
    # 仅事后过滤路径时，受保护文件的匹配正文仍会耗尽标准输出预算。
    monkeypatch.setattr(_local_search, "_MAX_STDOUT_BYTES", 4096)
    with use_path_policy(PathPolicy(cwd=workspace, home_dir=home)):
        target = {
            "parent": str(tmp_path),
            "absolute-dot": str(workspace) + os.sep + ".",
            "absolute-slashes": str(workspace) + os.sep * 2,
        }.get(path, path)
        result = file_tools.grep("needle", target)
        assert result.startswith("Found 1 match\n\n") and result.endswith("public\nLine 1: needle")


def test_search_can_read_and_search_the_session_spill(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    home = tmp_path / "home"
    spill_dir = home / "spill" / "session"
    policy = PathPolicy(cwd=workspace, home_dir=home, spill_dir=spill_dir)
    target = workspace / "events.txt"
    target.write_bytes(b"alpha\n" * 250 + b"alpha last\n")
    with use_path_policy(policy), spill.use_spill_dir(spill_dir):
        file_tools.grep("alpha", path=str(target))
        (saved,) = spill_dir.glob("*grep-results.txt")
        assert "alpha last" in file_tools.read(str(saved))
        assert "Line 254: Line 251: alpha last" in file_tools.grep("alpha last", path=str(saved))


def test_search_uses_packaged_binary_without_path(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "visible").write_bytes(b"needle")
    monkeypatch.setenv("PATH", "")
    config = workspace.parent / "rg.conf"
    config.write_text("--glob=!visible\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config))
    assert file_tools.glob("*") == "visible"
    assert file_tools.grep("needle") == "Found 1 match\n\nvisible\nLine 1: needle"


@pytest.mark.parametrize("installed", [True, False])
def test_search_resolves_package_once_even_on_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, installed: bool,
) -> None:
    (workspace / "input.txt").write_bytes(b"other")
    lookup = Mock(wraps=_local_search.files)
    if not installed:
        lookup.side_effect = _local_search.PackageNotFoundError("ripgrep-bin")
    monkeypatch.setattr(_local_search, "files", lookup)
    _local_search._rg_path.cache_clear()
    try:
        description = file_tools.glob_tool.get_schema().description
        assert "Returns up to 100 paths in modification-time order; a larger result keeps the first paths" in description
        assert "sampled across top-level entries" not in description
        lookup.assert_not_called()
        for tool in (file_tools.glob_tool, file_tools.grep_tool):
            if installed:
                assert tool.execute({"pattern": "needle"}).startswith("No ")
            else:
                with pytest.raises(ToolError, match="ripgrep launch failed"):
                    tool.execute({"pattern": "needle"})
        lookup.assert_called_once_with("ripgrep-bin")
    finally:
        _local_search._rg_path.cache_clear()


def test_search_defaults_and_grep_arguments(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _local_search._SEARCH_TIMEOUT_SECONDS == 30
    assert _local_search._MAX_STDERR_BYTES == 64 * 1024
    process = Mock()
    process.poll.return_value = None
    _local_search._stop_rg(process)
    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=3)

    (workspace / "-leading-dash").mkdir()
    (workspace / "-leading-dash" / "file.ts").write_bytes(b"example")
    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    file_tools.glob("*")
    file_tools.grep("foo.*bar")
    file_tools.grep("x", path="-leading-dash", include="*.{ts,tsx}")
    assert [call.kwargs["cwd"] for call in spawn.call_args_list] == [workspace] * 3
    assert all(call.kwargs["stdin"] == subprocess.DEVNULL for call in spawn.call_args_list)
    glob, default, filtered = (call.args[0] for call in spawn.call_args_list)
    assert glob[:7] == [
        _local_search._rg_path(), "--no-config", "--files", "--glob=*", "--sort=modified", "--no-ignore", "--hidden",
    ]
    excludes = [arg for name in (".git", ".svn", ".hg", ".bzr", ".jj", ".sl")
                for arg in (f"--glob=!**/{name}", f"--glob=!**/{name}/**")]
    assert glob[7:7 + len(excludes)] == excludes
    assert default[1:4] == ["--no-config", "--json", "--regexp=foo.*bar"]
    assert "--" not in default
    assert filtered[1:5] == ["--no-config", "--json", "--regexp=x", "--glob=*.{ts,tsx}"]
    assert filtered[-2:] == ["--", "-leading-dash"]


@pytest.mark.parametrize("stage", ["lookup", "launch", "results"])
def test_search_deadline_covers_the_whole_call(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    (workspace / "a.txt").write_bytes(b"needle")
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(_local_search, "time", clock)
    monkeypatch.setattr(_local_search, "_SEARCH_TIMEOUT_SECONDS", 0.1)
    module, attribute = {
        "lookup": (_local_search, "_rg_path"),
        "launch": (subprocess, "Popen"),
        "results": (_local_search, "_display_path"),
    }[stage]
    original = getattr(module, attribute)

    def expire(*args: Any, **kwargs: Any) -> Any:
        value = original(*args, **kwargs)
        clock.monotonic.return_value = 0.1
        return value

    monkeypatch.setattr(module, attribute, expire)
    if stage == "lookup":
        monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("超时后仍启动了检索")))

    with pytest.raises(ToolError, match="^Error: tool call timed out after 100ms$"):
        file_tools.grep_tool.execute({"pattern": "needle"})


@pytest.mark.parametrize("first", ["timeout", "cancel", "failure"])
def test_search_keeps_first_failure_during_cleanup(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, first: str,
) -> None:
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(_local_search, "time", clock)
    monkeypatch.setattr(_local_search, "_SEARCH_TIMEOUT_SECONDS", 0.1)
    cancelled = Event()
    cleaned = Event()
    wait = _local_search._wait_for_rg
    stop = _local_search._stop_rg

    def interrupt(process: subprocess.Popen[bytes], name: str, deadline: float) -> None:
        if first == "failure":
            raise OSError("wait failed")
        if first == "timeout":
            clock.monotonic.return_value = deadline
        else:
            cancelled.set()
        wait(process, name, deadline)

    def cleanup(process: subprocess.Popen[bytes]) -> None:
        clock.monotonic.return_value = 1.0
        cancelled.set()
        stop(process)
        cleaned.set()

    monkeypatch.setattr(_local_search, "get_cancel_check", lambda: cancelled.is_set)
    monkeypatch.setattr(_local_search, "_wait_for_rg", interrupt)
    monkeypatch.setattr(_local_search, "_stop_rg", cleanup)
    expected = {
        "timeout": "tool call timed out after 100ms",
        "cancel": "grep was aborted before completion (tool timeout or caller cancellation)",
        "failure": "grep subprocess failed before reporting an outcome (ripgrep provider failure)",
    }
    with pytest.raises(ToolError) as error:
        file_tools.grep_tool.execute({"pattern": "x"})
    assert cleaned.is_set()
    assert str(error.value) == f"Error: {expected[first]}"


@pytest.mark.parametrize(
    ("tool", "pattern", "detail", "category"),
    [
        ("grep", "(", "rg: regex parse error:\n    (\nerror: unclosed group", "pattern rejected by ripgrep"),
        ("glob", "[", "rg: error parsing glob '[': unclosed character class", "pattern rejected by ripgrep"),
        ("grep", "x", "rg: missing.dir: IO error: no such file or directory", "search failed (exit 2)"),
        ("grep", "x", "rg: ./locked: Permission denied (os error 13)", "search failed (exit 2)"),
    ],
)
def test_search_reports_full_failure_to_the_model(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, tool: str, pattern: str, detail: str, category: str,
) -> None:
    monkeypatch.setattr(_local_search, "_run_rg_process", Mock(return_value=(2, "", detail)))
    with closing(AgentEngine(_DummyGateway(), home_dir=workspace.parent / "home")) as engine:
        engine.init()
        result = engine.execute_tool(ToolCall(id="failure", name=tool, arguments={"pattern": pattern}))
    assert result.is_error
    assert result.content == f"Error: {tool} {category}: {detail}"


def test_search_process_limits(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "big").write_bytes(b"x" * 4096)
    monkeypatch.setattr(_local_search, "_MAX_STDOUT_BYTES", 512)
    with pytest.raises(ToolError, match="within the 512-byte cap; narrow pattern"):
        file_tools.grep("x+", "big")

    monkeypatch.setattr(_local_search, "_SEARCH_TIMEOUT_SECONDS", 0)
    with pytest.raises(ToolError, match="^Error: tool call timed out after 0ms$"):
        file_tools.grep_tool.execute({"pattern": "x+", "path": "big"})


@pytest.mark.parametrize("pattern", ["missing/*.ts", "notes.md/*.ts", "src/alpha.ts/*.ts", "SRC/*.ts"])
def test_glob_literal_prefix_reports_missing_or_case_mismatched_directory(
    workspace: Path, pattern: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    (workspace / "src").mkdir()
    (workspace / "src" / "alpha.ts").touch()
    (workspace / "notes.md").touch()

    assert file_tools.glob("src/*.ts") == str(Path("src") / "alpha.ts")
    assert file_tools.glob(pattern) == "No files found"
    if pattern == "SRC/*.ts":
        assert "--glob={SRC}/" in spawn.call_args.args[0]


def test_glob_literal_pruning_does_not_follow_directory_link(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    (workspace / "src" / "nested").mkdir(parents=True)
    (workspace / "src" / "nested" / "note.ts").touch()
    try:
        (workspace / "linked").symlink_to(workspace / "src", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"无法创建目录符号链接: {exc}")

    assert file_tools.glob("src/nested/*.ts") == str(Path("src") / "nested" / "note.ts")
    assert file_tools.glob("linked/nested/*.ts") == "No files found"
    assert "--" not in spawn.call_args.args[0]


def test_glob_orders_hidden_and_quoted_names_and_keeps_dash_literal(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = ("src/alpha.ts", "src/beta.ts", ".hidden.ts", "spaced dir/wei'rd name.ts", "-/file.ts")
    for index, name in enumerate((*expected, ".git/config.ts", "notes.md")):
        target = workspace / name
        target.parent.mkdir(exist_ok=True)
        target.touch()
        os.utime(target, (1_600_000_000 + index,) * 2)
    (workspace / ".ignore").write_bytes(b"src/\n")

    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    paths = file_tools.glob_tool.execute({"pattern": "**/*.ts"})
    assert paths == "\n".join(str(Path(name)) for name in expected)
    assert file_tools.glob_tool.execute({"pattern": "-/*.ts"}) == str(Path("-/file.ts"))
    assert "--" not in spawn.call_args.args[0]


@pytest.mark.parametrize("options", [{}, {"include": ""}])
def test_grep_unfiltered_groups_each_file_once(workspace: Path, options: dict[str, str]) -> None:
    (workspace / "src").mkdir()
    (workspace / "src/alpha.ts").write_bytes(b"export const alpha = 1\n// TODO: refit alpha\n")
    (workspace / "notes.md").write_bytes(b"alpha appears here too\n")
    (workspace / ".ignore").write_bytes(b"ignored\n")
    (workspace / "ignored").write_bytes(b"alpha\n")

    result = file_tools.grep_tool.execute({"pattern": "alpha", **options})
    assert isinstance(result, str)
    header, first, second = result.split("\n\n")
    assert header == "Found 3 matches"
    assert {first, second} == {
        f"{Path('src/alpha.ts')}\nLine 1: export const alpha = 1\nLine 2: // TODO: refit alpha",
        "notes.md\nLine 1: alpha appears here too",
    }


@pytest.mark.parametrize("pattern", ["$(touch pwned)", "`touch pwned`", 'say "hi there"', "it's"])
def test_search_treats_patterns_as_inert_arguments(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, pattern: str,
) -> None:
    (workspace / "ordinary.txt").write_text("needle\n", encoding="utf-8")
    spawn = subprocess.Popen
    argv: list[list[str]] = []

    def capture(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        argv.append(command)
        return spawn(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", capture)

    assert file_tools.glob(pattern) == "No files found"
    assert file_tools.grep(pattern) == "No matches found"
    glob_argv, grep_argv = argv
    assert f"--glob={pattern}" in glob_argv
    assert grep_argv[1:4] == ["--no-config", "--json", f"--regexp={pattern}"]
    assert [entry.name for entry in workspace.iterdir()] == ["ordinary.txt"]


@pytest.mark.parametrize("pattern", ["a\nb", "--flag", "*?[a-z]{x,y}"])
def test_search_passes_pattern_verbatim_to_rg(workspace: Path, monkeypatch: pytest.MonkeyPatch, pattern: str) -> None:
    run = Mock(return_value=(1, "", ""))
    monkeypatch.setattr(_local_search, "_run_rg_process", run)
    assert file_tools.glob(pattern, path="docs dir") == "No files found"
    assert file_tools.grep(pattern) == "No matches found"
    assert file_tools.grep(pattern, include="") == "No matches found"
    glob, grep, empty = run.call_args_list
    assert glob.args[1][1] == f"--glob={pattern}"
    assert glob.args[1][-2:] == ["--", "docs dir"]
    assert grep.args[1][:2] == ["--json", f"--regexp={pattern}"]
    assert empty.args == grep.args and empty.kwargs["cwd"] == grep.kwargs["cwd"]


@pytest.mark.parametrize("enabled", [(), ("glob",), ("grep",), ("glob", "grep"), ("read", "grep")])
def test_search_guidance_follows_enabled_tools(enabled: tuple[str, ...]) -> None:
    guidance = build_system_prompt(enabled, include_runtime_context=False)
    assert ("用 `read` 看命中上下文" in guidance) == ("read" in enabled and "grep" in enabled)
    for tool, replacement in (("glob", "find"), ("grep", "rg")):
        assert (f"`{tool}`" in guidance) == (tool in enabled)
        assert (f"`{replacement}`" in guidance) == (tool in enabled)


def test_glob_displays_only_workspace_absolutes_as_relative(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sibling = workspace.with_name(workspace.name + "-sibling") / "b.ts"
    upward = workspace / ".." / "up.ts"
    paths = [workspace / "deep/a.ts", workspace, sibling, "rel/b.ts", upward]
    run = Mock(return_value=(0, "\n".join(map(str, paths)), ""))
    monkeypatch.setattr(_local_search, "_run_rg_process", run)
    assert file_tools.glob("*.ts").splitlines() == [str(Path("deep/a.ts")), ".", str(sibling), "rel/b.ts", str(upward)]


def test_search_preserves_first_page_after_spill_failure(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "a.ts").write_bytes(b"needle\nneedle\n")
    (workspace / "b.ts").touch()
    os.utime(workspace / "a.ts", (1_600_000_000, 1_600_000_000))
    os.utime(workspace / "b.ts", (1_600_000_001, 1_600_000_001))
    monkeypatch.setattr(_local_search, "GLOB_MAX_RESULTS", 1)
    monkeypatch.setattr(_local_search, "GREP_MAX_MATCHES", 1)
    # 使用普通文件占住目录位置，确保两次保存都失败。
    blocked = workspace.parent / "blocked"
    blocked.write_bytes(b"unchanged")
    with spill.use_spill_dir(blocked):
        assert file_tools.glob("*.ts") == (
            "a.ts\n\n(Showing 1 of 2 paths. The complete result could not be saved; narrow pattern or path to see more.)"
        )
        assert file_tools.grep("needle") == (
            "Found 1 of 2 matches\n\na.ts\nLine 1: needle\n\n"
            "(The complete result could not be saved; narrow pattern, path, or include to see more.)"
        )
    assert blocked.read_bytes() == b"unchanged"


def test_search_keeps_inline_results_out_of_spill_directory(workspace: Path) -> None:
    (workspace / "note.txt").write_text("needle\n", encoding="utf-8")
    spill_dir = workspace.parent / "spill"
    spill_dir.mkdir()

    with spill.use_spill_dir(spill_dir):
        assert file_tools.glob("*.txt") == "note.txt"
        assert file_tools.grep("needle") == "Found 1 match\n\nnote.txt\nLine 1: needle"

    assert not list(spill_dir.iterdir())


def test_grep_changes_only_workspace_absolute_matches_to_relative_paths(workspace: Path) -> None:
    inner = workspace / "deep"
    sibling = workspace.with_name(f"{workspace.name}-sibling")
    inner.mkdir()
    sibling.mkdir()
    for folder in (inner, sibling):
        (folder / "note.txt").write_text("before\nneedle\n", encoding="utf-8")

    relative = str(Path("deep") / "note.txt")
    for path, display in (
        (workspace, relative),
        (Path("deep"), relative),
        (sibling, str(sibling / "note.txt")),
    ):
        assert file_tools.grep("needle", path=str(path)) == f"Found 1 match\n\n{display}\nLine 2: needle"


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0, reason="需要 POSIX 非 root 目录权限")
@pytest.mark.parametrize("name", ["glob", "grep"])
def test_search_keeps_diagnostics_after_result_spill(workspace: Path, name: str) -> None:
    locked = workspace / "locked"
    locked.mkdir()
    (locked / "hidden.txt").write_text("needle\n", encoding="utf-8")
    spill_dir = workspace.parent / "spill"
    if name == "glob":
        for index in range(101):
            (workspace / f"note-{index:03}.txt").touch()
    else:
        (workspace / "note.txt").write_text("needle\n" * 250 + "needle last\n", encoding="utf-8")

    locked.chmod(0)
    try:
        with spill.use_spill_dir(spill_dir):
            result = file_tools.glob("*.txt") if name == "glob" else file_tools.grep("needle")
    finally:
        locked.chmod(0o700)

    assert "Permission denied" in result or "os error 13" in result
    assert result.endswith("(Incomplete result: ripgrep reported an error for part of this search, so some results are missing.)")
    (saved,) = spill_dir.iterdir()
    stored = saved.read_text(encoding="utf-8")
    if name == "glob":
        assert "Showing 100 of 101 paths. Full sorted result stored at:" in result
        assert set(stored.splitlines()) == {f"note-{index:03}.txt" for index in range(101)}
    else:
        assert result.startswith("Found 250 of 251 matches\n")
        assert "Full grep result stored at:" in result
        assert "Line 251: needle last" in stored
    assert str(saved) in result


def test_search_reaps_process_after_success_and_failure(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (workspace / "note.txt").write_text("needle\n", encoding="utf-8")
    spawn = subprocess.Popen
    started: list[subprocess.Popen[bytes]] = []

    def capture(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        proc = spawn(command, **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", capture)

    policy = PathPolicy(cwd=workspace)
    with closing(AgentEngine(_DummyGateway(), home_dir=workspace.parent / "home", path_policy=policy)) as engine:
        engine.init()
        found = engine.execute_tool(ToolCall(id="ok", name="glob", arguments={"pattern": "*.txt"}))
        assert not found.is_error and found.content == "note.txt"
        failed = engine.execute_tool(ToolCall(id="fail", name="grep", arguments={"pattern": "("}))
        assert failed.is_error and "pattern rejected by ripgrep" in failed.content
        assert engine.shell_jobs.list_jobs(None) == "(no background jobs)"

    assert [proc.returncode for proc in started] == [0, 2]
    for proc in started:
        assert proc.stdout is not None and proc.stdout.closed
        assert proc.stderr is not None and proc.stderr.closed


@pytest.mark.parametrize("pattern", ["*", "src/*.ts"])
def test_glob_reports_a_missing_session_directory_as_search_failure(tmp_path: Path, pattern: str) -> None:
    directory = tmp_path / "session"
    directory.mkdir()
    policy = PathPolicy(cwd=directory)
    directory.rmdir()

    with use_path_policy(policy), pytest.raises(ToolError, match="subprocess failed before reporting an outcome") as error:
        file_tools.glob_tool.execute({"pattern": pattern})
    assert "could not start" not in str(error.value)


def test_glob_reports_missing_ripgrep_executable_as_launch_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_local_search, "_rg_path", lambda: str(workspace / "missing-rg"))
    with pytest.raises(ToolError, match="could not start its search command"):
        file_tools.glob_tool.execute({"pattern": "*"})


def _script_command(executable: str, script: Path) -> str:
    if sys.platform == "win32":
        program = executable.replace("'", "''")
        argument = str(script).replace("'", "''")
        return f"& '{program}' '{argument}'; exit $LASTEXITCODE"
    return shlex.join([executable, str(script)])


def _execute_shell(workspace: Path, command: str, **arguments: str | float) -> str:
    with use_path_policy(PathPolicy(cwd=workspace, sandbox_mode="danger-full-access")):
        result = terminal_tools.shell_tool.execute({"command": command, "timeoutMs": 10_000, **arguments})
    assert isinstance(result, str)
    return result


@pytest.mark.parametrize("outcome", ["missing", "cancel", "missing_after_cancel"])
def test_unmanaged_shell_preserves_spawn_failure_during_cancel(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    requested = Event()
    observed = Event()

    def cancelled() -> bool:
        if requested.is_set():
            observed.set()
            return True
        return False

    def fail_spawn(*args: Any, **kwargs: Any) -> None:
        if outcome != "missing":
            requested.set()
            assert observed.wait(5)
        if outcome == "cancel":
            raise ToolError("tool call aborted")
        raise FileNotFoundError(errno.ENOENT, "missing")

    monkeypatch.setattr(shell, "get_cancel_check", lambda: cancelled)
    monkeypatch.setattr(subprocess, "Popen", fail_spawn)
    expected = "tool call aborted" if outcome == "cancel" else "cannot start .*ENOENT"
    with pytest.raises(ToolError, match=expected):
        _execute_shell(workspace, "echo ignored")
    assert observed.is_set() == (outcome != "missing")


@pytest.mark.skipif(sys.platform == "win32", reason="使用 Bash 的物理路径输出")
@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("workdir", [None, "relative"])
def test_bash_uses_resolved_session_directory(
    workspace: Path, background: bool, workdir: str | None,
) -> None:
    session = workspace / "session"
    (session / "relative").mkdir(parents=True)
    args: dict[str, Any] = {"command": "pwd -P", "run_in_background": background}
    if workdir:
        args["workdir"] = workdir
    policy = PathPolicy(cwd=session, sandbox_mode="danger-full-access")
    with closing(AgentEngine(_DummyGateway(), home_dir=workspace.parent / "home", path_policy=policy)) as engine:
        engine.init()
        result = engine.execute_tool(ToolCall(id="launch", name="bash", arguments=args))
        assert not result.is_error
        if background:
            assert result.content.startswith("started background job bash-")
            job_id = result.content.split()[-1]
            result = engine.execute_tool(ToolCall(id="read", name="job_output", arguments={"job_id": job_id, "wait": True}))
            assert not result.is_error and result.content.endswith("[status: completed, exit code: 0]")
        assert result.content.splitlines()[0] == str(session / (workdir or "."))


def _shell_output(workspace: Path, stdout: bytes, stderr: bytes) -> str:
    (workspace / "out.bin").write_bytes(stdout)
    (workspace / "err.bin").write_bytes(stderr)
    script = workspace / "emit_streams.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.stdout.buffer.write(Path('out.bin').read_bytes())\n"
        "sys.stderr.buffer.write(Path('err.bin').read_bytes())\n",
        encoding="utf-8",
    )
    return _execute_shell(workspace, _script_command(sys.executable, script))


@pytest.mark.parametrize(
    ("stdout", "stderr", "text"),
    [
        (b"", b"", "(no output)"),
        (b"line\n", b"", "line\n"),
        ("甲\n".encode(), "🍏".encode(), "甲\n[stderr]\n🍏"),
        (b"a\xffb", b"\xff", "a�b\n[stderr]\n�"),
    ],
)
def test_shell_preserves_output_and_success_status(workspace: Path, stdout: bytes, stderr: bytes, text: str) -> None:
    spill_dir = workspace / "spill"
    with spill.use_spill_dir(spill_dir):
        assert _shell_output(workspace, stdout, stderr) == text

    assert not spill_dir.exists()


@pytest.mark.parametrize("size", [64_000, 64_001])
def test_shell_stream_spill_threshold(workspace: Path, size: int) -> None:
    spill_dir = workspace / "spill"
    original = b"A" * size
    with spill.use_spill_dir(spill_dir):
        result = _shell_output(workspace, original, b"")

    if size == 64_000:
        assert result == original.decode()
        assert not spill_dir.exists()
    else:
        (saved,) = spill_dir.iterdir()
        assert result == "A" * 64_000 + f"\n[output truncated; full output: {saved}]"
        assert saved.read_bytes() == original


@pytest.mark.parametrize("repeats", [100, 8800], ids=["small-stderr", "both-large"])
def test_shell_keeps_full_raw_streams(workspace: Path, repeats: int) -> None:
    spill_dir = workspace / "spill"
    # 无效 UTF-8 和 CRLF 仍按原始字节落盘，双流分别截取尾部。
    stdout = b"OUT_HEAD\r\n" + bytes(range(251)) * 8800 + b"OUT_END"
    stderr = b"ERR_HEAD\r\n" + bytes(range(253)) * repeats + b"ERR_END"
    with spill.use_spill_dir(spill_dir):
        result = _shell_output(workspace, stdout, stderr)

    output_text, error_text = result.split("\n[stderr]\n", 1)
    files = {path.read_bytes(): path for path in spill_dir.iterdir()}
    assert "OUT_HEAD" not in output_text
    assert output_text.endswith(f"OUT_END\n[output truncated; full output: {files[stdout]}]")
    if repeats == 100:
        assert error_text.endswith("ERR_END")
        assert "ERR_HEAD" in error_text
        assert files.keys() == {stdout}
    else:
        assert "ERR_HEAD" not in error_text
        assert error_text.endswith(f"ERR_END\n[output truncated; full output: {files[stderr]}]")
        assert files.keys() == {stdout, stderr}


def test_shell_spill_limit_applies_per_stream(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shell, "_MAX_SPILL_BYTES", 100_000)
    spill_dir = workspace / "spill"
    stdout = b"OUT_END".rjust(100_000, b"A")
    stderr = b"ERR_END".rjust(100_001, b"B")
    with spill.use_spill_dir(spill_dir):
        result = _shell_output(workspace, stdout, stderr)

    (saved,) = spill_dir.iterdir()
    assert saved.read_bytes() == stdout
    assert result == (
        stdout[-64_000:].decode() + f"\n[output truncated; full output: {saved}]\n[stderr]\n"
        + stderr[-64_000:].decode() + "\n[output truncated; full output: (unavailable)]"
    )


@pytest.mark.parametrize("failed_spill", [False, True])
def test_shell_keeps_both_tails_when_spill_is_unavailable(workspace: Path, failed_spill: bool) -> None:
    blocked = workspace / "file"
    directory = None
    if failed_spill:
        blocked.touch()
        directory = blocked

    with spill.use_spill_dir(directory):
        result = _shell_output(workspace, b"A" * 200_000 + b"23", b"B" * 200_000 + b"56")

    unavailable = "\n[output truncated; full output: (unavailable)]"
    assert result == "A" * 63_998 + "23" + unavailable + "\n[stderr]\n" + "B" * 63_998 + "56" + unavailable
    if failed_spill:
        assert blocked.read_bytes() == b""


@pytest.mark.parametrize("failure", ["short-write", "close"])
def test_shell_discards_partial_spill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    output = shell._OutputSpill(tmp_path, "stdout.txt")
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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 信号和管道状态")
@pytest.mark.parametrize(
    ("command", "result"),
    [
        ("kill -TERM $$", "(no output)\n[killed by signal: SIGTERM]"),
        ("exit 143", "(no output)\n[exit code: 143]"),
        ("false | printf 'error'", "error"),
    ],
)
def test_shell_reports_signals_and_preserves_pipeline_status(workspace: Path, command: str, result: str) -> None:
    assert _execute_shell(workspace, command) == result


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"command": " \t\n"}, "invalid command"),
        ({"description": " \t", "command": "echo started"}, "invalid description"),
        ({"timeoutMs": 0, "command": "echo started"}, "invalid timeoutMs"),
        ({"timeoutMs": float("nan"), "command": "echo started"}, "tool execution arguments must be losslessly JSON-serializable"),
        ({"timeoutMs": "50", "command": "echo started"}, '"timeoutMs" must be a number'),
    ],
)
def test_shell_validates_arguments_before_spawn(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any], message: str,
) -> None:
    def unexpected_spawn(*args: Any, **kwargs: Any) -> None:
        pytest.fail("参数无效时不应启动命令")

    monkeypatch.setattr(subprocess, "Popen", unexpected_spawn)
    with use_path_policy(PathPolicy(cwd=workspace, sandbox_mode="danger-full-access")), pytest.raises(ToolError, match=message):
        terminal_tools.shell_tool.execute(arguments)


@pytest.mark.parametrize("name", ["job_output", "job_kill"])
def test_job_error_preserves_id_spaces_and_redacts_credentials(tmp_path: Path, name: str) -> None:
    with closing(AgentEngine(_DummyGateway(), home_dir=tmp_path)) as engine:
        engine.init()
        for identifier, expected in [(" ", " "), ("token=private ", "token=*** "), ("x" * 600, "x" * 490 + "...")]:
            result = engine.execute_tool(ToolCall(id="test", name=name, arguments={"job_id": identifier}))
            assert result.is_error
            assert result.content == f"Error: unknown job {expected}"


def test_shell_workdir_and_engine_spill(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    workdir = workspace / "sub"
    home_dir = tmp_path / "host"
    spill_dir = home_dir / "spill" / "s1"
    workdir.mkdir(parents=True)
    script = workspace / "emit.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "sys.stdout.buffer.write(str(Path.cwd()).encode() + b'\\n' + b'A' * 58_000 + b'\\n')\n"
        "sys.stderr.buffer.write(b'stderr\\n')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )

    policy = PathPolicy(workspace, home_dir=home_dir, sandbox_mode="danger-full-access")
    with closing(AgentEngine(_DummyGateway(), home_dir=home_dir, path_policy=policy)) as engine:
        engine.init()
        result = engine.execute_tool(
            ToolCall(id="shell", name=SHELL_TOOL, arguments={
                "command": _script_command(sys.executable, script),
                "workdir": "sub",
            }),
            spill_dir=spill_dir,
        )

    assert not result.is_error
    assert str(workdir) in result.content
    assert "[stderr]\nstderr\n[exit code: 7]" in result.content
    assert "Full formatted result stored at:" in result.content
    (saved,) = spill_dir.iterdir()
    assert str(saved) in result.content
    assert saved.read_text(encoding="utf-8") == str(workdir) + "\n" + "A" * 58_000 + "\n[stderr]\nstderr\n[exit code: 7]"


def test_shell_unmanaged_timeout_kills_process_tree(workspace: Path) -> None:
    child_pid_file = workspace / "child.pid"
    launcher = workspace / "spawn_tree.py"
    launcher.write_text(
        "import pathlib, subprocess, sys, time\n"
        f"pid_file = pathlib.Path({str(child_pid_file)!r})\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "sys.stdout.buffer.write(b'CAPTURED_TAIL_BEFORE_TIMEOUT\\n')\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    try:
        result = _execute_shell(workspace, _script_command(sys.executable, launcher), timeoutMs=3_000)
        assert "CAPTURED_TAIL_BEFORE_TIMEOUT\n[timed out after 3000ms]" in result
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 3
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(child_pid)
    finally:
        if child_pid_file.is_file():
            child_pid = int(child_pid_file.read_text(encoding="utf-8"))
            if _pid_alive(child_pid):
                _force_kill_pid(child_pid)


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
