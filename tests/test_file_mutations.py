from copy import deepcopy
import os
from pathlib import Path

import pytest

from vnag.object import ToolError
from vnag.tools import file_tools
from vnag.tools.helpers import file_patch


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _patch(*lines: str) -> str:
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


def test_patch_rejects_nul_beyond_read_sample(workspace: Path) -> None:
    target = workspace / "note"
    original = b"row\n" * 2048 + b"\x00latebyte\n"
    target.write_bytes(original)
    assert "1: row" in file_tools.read("note", limit=1)

    patch = _patch("*** Add File: other", "+created", "*** Update File: note", "-row", "+new")
    with pytest.raises(ToolError, match="(?s)Patch rejected before any change.*binary file"):
        file_tools.apply_patch(patch)
    assert not (workspace / "other").exists()
    assert target.read_bytes() == original


def test_patch_requires_utf8_only_when_reading_text_for_changes(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n\xff")
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(_patch("*** Add File: other", "+created", "*** Update File: note", "-old", "+new"))
    assert f'cannot read "{target}": invalid UTF-8 text' in str(error.value)
    assert target.read_bytes() == b"old\n\xff"
    assert not (workspace / "other").exists()

    (workspace / "binary").write_bytes(b"\x00")
    file_tools.apply_patch(_patch("*** Add File: note", "+新", "*** Delete File: binary"))
    assert target.read_bytes() == "新\n".encode()
    assert not (workspace / "binary").exists()


@pytest.mark.parametrize(
    ("data", "old_string", "new_string", "expected"),
    [
        (b"one\r\ntwo\r\nthree\r\n", "one\ntwo", "uno\ndos", b"uno\r\ndos\r\nthree\r\n"),
        (b"one\r\ntwo", "two", "2\n3", b"one\r\n2\r\n3"),
        (b"one\r\ntwo", "one\r\ntwo", "1\r\n2\n", b"1\r\n2\r\n"),
        (b"one\r\ntwo", "one", "1\r", b"1\r\ntwo"),
        (b"one\r\ntwo\r\n", "two\n", "2", b"one\r\n2"),
        (b"one\r\ntwo\rthree", "one\ntwo", "1\n2", b"1\r\n2\rthree"),
    ],
)
def test_edit_normalizes_operands_and_restores_storage_style(
    workspace: Path, data: bytes, old_string: str, new_string: str, expected: bytes,
) -> None:
    target = workspace / "note"
    target.write_bytes(data)
    file_tools.edit("note", old_string, new_string)
    assert target.read_bytes() == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("\ufeffone\r\ntwo\r\nold\n", "one\r\ntwo\r\nnew\r\n"),
        ("one\r\nold\n", "one\nnew\n"),
        ("🙂" * 2047 + "\r\nsecond\nold\n", "🙂" * 2047 + "\r\nsecond\r\nnew\r\n"),
    ],
    ids=["crlf-majority", "tie", "utf16-sample"],
)
def test_patch_restores_dominant_newlines_in_first_4096_utf16_units(
    workspace: Path, original: str, expected: str,
) -> None:
    target = workspace / "note"
    target.write_bytes(original.encode())
    file_tools.apply_patch(_patch("*** Update File: note", "-old", "+new"))
    assert target.read_bytes() == expected.encode()


def test_edit_counts_multiline_matches_after_normalization(workspace: Path) -> None:
    target = workspace / "note"
    data = b"one\r\ntwo\r\none\ntwo\r\n"
    target.write_bytes(data)
    with pytest.raises(ToolError, match="matched 2 times.*replace_all"):
        file_tools.edit("note", "one\ntwo", "1\n2")
    assert target.read_bytes() == data

    file_tools.edit("note", "one\ntwo", "1\n2", replace_all=True)
    assert target.read_bytes() == b"1\r\n2\r\n" * 2


@pytest.mark.parametrize("action", ["write", "add", "move"])
def test_unconditional_publication_replaces_a_late_creator(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    source = workspace / "source"
    destination = workspace / "dest"
    source.write_bytes(b"initial\n")
    replace = os.replace
    published: list[Path] = []

    def create_before_replace(temporary: str | Path, target: Path) -> None:
        assert target == destination
        assert Path(temporary).read_bytes() == b"ours\n"
        target.write_bytes(b"theirs\n")
        replace(temporary, target)
        published.append(target)

    monkeypatch.setattr(os, "replace", create_before_replace)
    if action == "write":
        file_tools.write("dest", "ours\n")
    elif action == "add":
        file_tools.apply_patch(_patch("*** Add File: dest", "+ours"))
    else:
        file_tools.apply_patch(_patch("*** Update File: source", "*** Move to: dest", "-initial", "+ours"))

    assert published == [destination]
    assert destination.read_bytes() == b"ours\n"
    if action == "move":
        assert not source.exists()
    else:
        assert source.read_bytes() == b"initial\n"


def test_patch_rechecks_current_content_between_operations(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    write = file_patch.atomic_write_text

    def write_then_modify(path: Path, content: str) -> None:
        write(path, content)
        if path.name == "first":
            target.write_bytes(b"external\nold\n")

    monkeypatch.setattr(file_patch, "atomic_write_text", write_then_modify)
    file_tools.apply_patch(_patch("*** Add File: first", "+done", "*** Update File: note", "-old", "+new"))
    assert target.read_bytes() == b"external\nnew\n"


def test_patch_reuses_paths_and_simulates_updates_in_order(workspace: Path) -> None:
    source = workspace / "note"
    destination = workspace / "dest"
    source.write_bytes(b"initial\r\n")
    destination.write_bytes(b"previous\n")
    result = file_tools.apply_patch(_patch(
        "*** Update File: note", "-initial", "+middle",
        "*** Update File: ./note", "*** Move to: dest", "-middle", "+moved",
        "*** Update File: dest", "-moved", "+final",
        "*** Add File: note", "+recreated",
    ))

    assert result.splitlines() == [
        "Success. Updated the following files:", f"A {source}", f"M {source}", f"M {destination}", f"M {destination}",
    ]
    assert source.read_bytes() == b"recreated\n"
    assert destination.read_bytes() == b"final\r\n"


def test_patch_recreates_deleted_file_and_overwrites_earlier_add(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"initial\n")
    file_tools.apply_patch(_patch(
        "*** Delete File: note",
        "*** Add File: ./note", "+first",
        "*** Add File: note", "+second",
        "*** Update File: note", "-second", "+third",
        "*** Add File: transient", "+temporary", "*** Delete File: transient",
    ))
    assert target.read_bytes() == b"third\n"
    assert not (workspace / "transient").exists()


def test_patch_refusals_use_only_successfully_simulated_changes(workspace: Path) -> None:
    source = workspace / "note"
    source.write_bytes(b"old\n")
    patch = _patch(
        "*** Add File: other", "+new",
        "*** Update File: note", "*** Move to: ./note", "-old", "+new",
        "*** Delete File: note", "*** Delete File: ./note",
    )
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(patch)

    lines = str(error.value).splitlines()
    assert lines[0] == "Patch rejected before any change (2 problems):"
    assert f"operation 2 (move {source}, patch line 4)" in lines[1] and "to itself" in lines[1]
    assert f"operation 4 (delete {source}, patch line 9)" in lines[2] and "not found" in lines[2]
    assert list(workspace.iterdir()) == [source]
    assert source.read_bytes() == b"old\n"


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_patch_updates_through_link_but_rejects_unlinking_its_target(workspace: Path) -> None:
    target = workspace / "note"
    link = workspace / "link"
    target.write_bytes(b"old\n")
    link.symlink_to(target)
    file_tools.apply_patch(_patch("*** Update File: link", "-old", "+new"))

    for operation in (
        ("*** Delete File: link",),
        ("*** Update File: link", "*** Move to: dest", "-new", "+moved"),
    ):
        with pytest.raises(ToolError, match="symbolic link"):
            file_tools.apply_patch(_patch("*** Add File: other", "+created", *operation))
        assert link.is_symlink()
        assert target.read_bytes() == b"new\n"
        assert not (workspace / "other").exists()
        assert not (workspace / "dest").exists()


@pytest.mark.parametrize(
    ("hunk", "message"),
    [
        ([], "requires at least one hunk"),
        (["@@", "@@", "+new"], "must contain"),
        (["@@", "*** End of File"], "must contain"),
        (["@@", "unmarked"], "Expected a context"),
        (["@@", "-tail", "*** End of File", "+late"], "Expected '@@'"),
        (["@@ missing", "+new"], "context.*does not match.*missing"),
        (["@@", "-head", "-tail", "-extra"], "oldLines.*does not match"),
        (["@@", "-tail", "+new", "@@", "-head", "*** End of File"], "oldLines.*does not match"),
        (["-tail", "+first", "@@", "-tail", "+second"], "oldLines.*does not match"),
        (["-tail", "+first", "@@", "-first", "+second", "*** End of File"], "oldLines.*does not match"),
        (["-missing", "-", "+new", "+"], "oldLines.*does not match"),
        (["-tail", "-", "-", "+new"], "oldLines.*does not match"),
    ],
)
def test_invalid_hunk_aborts_earlier_add(workspace: Path, hunk: list[str], message: str) -> None:
    target = workspace / "existing"
    target.write_bytes(b"head\r\ntail")
    patch = _patch("*** Add File: other", "+new", "*** Update File: existing", *hunk)
    with pytest.raises(ToolError, match=message):
        file_tools.apply_patch(patch)
    assert list(workspace.iterdir()) == [target]
    assert target.read_bytes() == b"head\r\ntail"


def test_patch_mismatch_reports_hunk_line_and_bounded_preview(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    patch = _patch("*** Update File: note", "@@", "-" + "🙂" * 81, "+new", "*** Update File: note", "-old", "+last")
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(patch)

    assert str(error.value).endswith("hunk at patch line 3 (oldLines) does not match — " + "🙂" * 80 + "…")
    assert target.read_bytes() == b"old\n"


@pytest.mark.parametrize(("first", "second"), [("file", "file/child"), ("file/child", "file")])
def test_patch_stops_when_an_earlier_write_blocks_the_next_path(workspace: Path, first: str, second: str) -> None:
    patch = _patch(f"*** Add File: {first}", "+one", f"*** Add File: {second}", "+two")
    result = file_tools.apply_patch(patch)
    assert result.startswith(f"Patch stopped after 1 of 2 operations.\nCompleted:\nA {workspace / first}\nFailed:")
    assert f"operation 2 (add {workspace / second}, patch line 4)" in result
    assert (workspace / first).read_bytes() == b"one\n"


def test_patch_eof_anchors_last_duplicate_and_preserves_line_endings(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\r\nmiddle\r\nold")
    patch = _patch(
        "*** Update File: note",
        "-old", "+new", "*** End of File", "", "@@", "+added",
    )
    file_tools.apply_patch(patch)
    assert target.read_bytes() == b"old\r\nmiddle\r\nnew\r\nadded\r\n"


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r\r\n"])
def test_patch_normalizes_transport_line_endings(workspace: Path, ending: str) -> None:
    patch = _patch(
        "*** Add File: note", "+first", "+second  ",
        "*** Update File: note", "@@ first", "-second  ", "+last\rword ",
    )
    file_tools.apply_patch(patch.replace("\n", ending))
    assert (workspace / "note").read_bytes() == b"first\nlast\rword \n"


@pytest.mark.parametrize(
    ("before", "body", "after"),
    [
        ("x \nx\n", ["-x", "+X"], "x \nX\n"),
        (" x\nx \n", ["-x", "+X"], " x\nX\n"),
        ("x–y\n x-y \n", ["-x-y", "+X"], "x–y\nX\n"),
        ("fn “甲”\na—b\n", ['@@ fn "甲"', "-a-b", "+新"], "fn “甲”\n新\n"),
        ("x\n", ["-x", "+first", "@@", "-x", "+second", "*** End of File"], "first\n"),
        ("a\n", ["-a", "+b", ""], "b\n"),
        ("a\n", ["-a", "-", "+b"], "b\n"),
        ("", ["-", "+b"], "b\n"),
        ("a\n", ["@@ a", "-", "+b"], "a\nb\n"),
        ("  context\r\nold\n", [" context", "-old", "+new"], "context\nnew\n"),
        ("a\r\nb\r\n", ["-a", "+A"], "A\nb\r\n"),
        ("a\r\n", ["+b"], "a\r\nb\n"),
        ("a\rb\n", ["-a\rb", "+c"], "c\n"),
    ],
)
def test_apply_hunks_matches_original_lf_lines_without_mutating_input(before: str, body: list[str], after: str) -> None:
    [operation] = file_patch.parse_patch(_patch("*** Update File: a", *body))
    original = deepcopy(operation.hunks)
    assert file_patch.apply_hunks(before, operation.hunks) == after
    assert operation.hunks == original


@pytest.mark.parametrize(("before", "after"), [("", ""), ("a", "a\n"), ("a\n", "a\n"), ("a\n\n", "a\n")])
def test_apply_hunks_reconstructs_text_even_without_hunks(before: str, after: str) -> None:
    assert file_patch.apply_hunks(before, []) == after


@pytest.mark.parametrize(
    ("original", "body", "expected"),
    [
        (b"one\ntwo\n", [" one", "+between"], b"one\nbetween\ntwo\n"),
        (b"one\ntwo\n", ["-", "+changed"], b"changed\none\ntwo\n"),
        (b"one\ntwo\n\n", ["-one", "+ONE"], b"ONE\ntwo\n"),
        (b"one\ntwo\n", ["@@ one", "+between"], b"one\ntwo\nbetween\n"),
        (b"one\ntwo", ["@@ one", "+last", "@@", "-two", "+TWO"], b"one\nTWO\nlast\n"),
        (b"one\ntwo", ["@@ two", "+last", "@@", "-two", "*** End of File"], b"one\nlast\n"),
        (b"first", ["+last"], b"first\nlast\n"),
        (b"line", ["-line"], b""),
        (b"\n", ["-", "+text"], b"text\n"),
        (b"\r\n", ["-", "+text"], b"text\r\n"),
        (b"\n", ["+text"], b"text\n"),
        (b"start\n\n", ["+a", "@@", "+b"], b"start\na\nb\n"),
        (b"old\n", ["-old", "+new", "+", "@@", "+last"], b"new\n\nlast\n"),
        (b"start\nend\n", ["@@ end", "-end", "+new", "*** End of File"], b"start\nnew\n"),
        (b"head\r\ntail", ["-tail", "+first", "@@", "-tail", "+second", "*** End of File"], b"head\r\nfirst\r\n"),
        (b"old\n", ["@@", "-old", "+new", "-"], b"new\n"),
        (b"old\n", ["@@", "-old", "+new", " "], b"new\n"),
        (b"old\nnext\n", ["-old", "-", "+new", "+"], b"new\nnext\n"),
        (b"old\n\nnext\n", ["-old", "-", "+new"], b"new\nnext\n"),
    ],
)
def test_patch_last_line_boundaries(
    workspace: Path, original: bytes, body: list[str], expected: bytes,
) -> None:
    target = workspace / "note"
    target.write_bytes(original)
    patch = _patch("*** Update File: note", *body)
    file_tools.apply_patch(patch)
    assert target.read_bytes() == expected


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ("", "line 1:.*Begin Patch"),
        (" \t\u0085\n\u3000", "line 2:.*Begin Patch"),
        ("\ufeff*** Begin Patch\n*** End Patch", "line 1:.*Begin Patch"),
        ("\n<<EOF\n*** Bad\n*** Add File: file\n*** End Patch\nEOF", "line 3:.*Begin Patch"),
        ("*** Begin Patch\n*** Add File: file\n+partial", "line 3:.*End Patch"),
        (_patch("+orphan"), "line 2:.*header"),
        (_patch("*** Add File: file", "unmarked"), "line 3:.*header"),
        (_patch("*** Environment ID: env"), "line 2:.*unsupported"),
    ],
)
def test_patch_reports_original_syntax_error_line(workspace: Path, patch: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        file_tools.apply_patch(patch)
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("kind", ["Add", "Update", "Delete"])
def test_patch_rejects_version_headers_before_any_change(workspace: Path, kind: str) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    patch = _patch(
        "*** Add File: other", "+created", f"*** {kind} File: note", "*** Expected Version: " + "0" * 64,
    )
    with pytest.raises(ToolError, match="Invalid patch at line 5:"):
        file_tools.apply_patch(patch)
    assert list(workspace.iterdir()) == [target]
    assert target.read_bytes() == b"old\n"


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
@pytest.mark.parametrize("link_name", ["destination", "source", "delete"])
def test_patch_rechecks_move_and_delete_links_at_commit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, link_name: str,
) -> None:
    source = workspace / "source"
    source.write_bytes(b"old\n")
    other = workspace / "other"
    other.write_bytes(b"old\n")
    replace = os.replace

    def replace_then_link(temp: str, target: Path) -> None:
        replace(temp, target)
        if target.name == "first":
            if link_name == "destination":
                (workspace / "dest").symlink_to(source)
            else:
                source.unlink()
                source.symlink_to(other)

    monkeypatch.setattr(os, "replace", replace_then_link)
    operation = ("*** Delete File: source",) if link_name == "delete" else (
        "*** Update File: source", "*** Move to: dest", "-old", "+new",
    )
    report = file_tools.apply_patch(_patch("*** Add File: first", "+done", *operation))
    assert "Patch stopped after 1 of 2 operations." in report and "Failed:" in report
    assert source.read_bytes() == other.read_bytes() == b"old\n"
    assert (workspace / "first").read_bytes() == b"done\n"


def test_patch_distinguishes_initial_binary_read_from_edit_of_an_earlier_add(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"\x00foo\n")
    update = ("*** Update File: note", "-\x00foo", "+ok")
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(_patch(*update))
    assert f'cannot read "{target}": binary file' in str(error.value)
    report = file_tools.apply_patch(_patch("*** Add File: note", "+\x00foo", *update))
    assert "Patch stopped after 1 of 2 operations." in report
    assert f'cannot edit "{target}": binary file' in report
    assert target.read_bytes() == b"\x00foo\n"
