from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import errno
import os
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from vnag.engine import AgentEngine
from vnag.interaction import ToolContext, use_tool_context
from vnag.object import ToolError
from vnag.patch import PatchHunk
from vnag.policy import PathPolicy, use_path_policy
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


@pytest.mark.parametrize("data", [b"old\r\n", b"abcd", b"abcde", b"\x00binary", b"h\xffi"])
def test_registered_patch_deletes_without_decoding_source(workspace: Path, data: bytes) -> None:
    target = workspace / "note"
    target.write_bytes(data)
    assert file_tools.apply_patch_tool.execute({"input": _patch("*** Delete File: note")}) == (
        f"Success. Updated the following files:\nD {target}"
    )
    assert not target.exists()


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


@pytest.mark.parametrize("changes_during_update", [False, True], ids=["commit-mismatch", "stale"])
def test_registered_patch_stops_after_intervening_change(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, changes_during_update: bool,
) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    write = file_patch.atomic_write_text
    read = file_patch.read_for_update

    def write_then_modify(path: Path, content: str) -> None:
        write(path, content)
        if path.name == "first" and not changes_during_update:
            target.write_bytes(b"external\n")

    def read_then_modify(path: Path, *, preflight: bool = False) -> str:
        original = read(path, preflight=preflight)
        if changes_during_update and not preflight:
            target.write_bytes(b"external\n")
        return original

    monkeypatch.setattr(file_patch, "atomic_write_text", write_then_modify)
    monkeypatch.setattr(file_patch, "read_for_update", read_then_modify)
    patch = _patch(
        "*** Add File: first", "+done", "*** Update File: note", "@@", "-old", "+new",
        "*** Add File: last", "+unreached",
    )
    reason = (
        "file changed since it was read — re-read the file, then retry" if changes_during_update
        else "hunk at patch line 5 (oldLines) does not match"
    )
    assert file_tools.apply_patch_tool.execute({"input": patch}) == (
        f"Patch stopped after 1 of 3 operations.\nCompleted:\nA {workspace / 'first'}\nFailed:\n"
        f'- operation 2 (update {target}, patch line 4): cannot patch "{target}": {reason}\n'
        f"Not executed:\n- operation 3 (add {workspace / 'last'})"
    )
    assert (workspace / "first").read_bytes() == b"done\n"
    assert target.read_bytes() == b"external\n"
    assert not (workspace / "last").exists()


def test_patch_move_reloads_source_after_preflight(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = workspace / "source"
    destination = workspace / "destination"
    source.write_bytes(b"old\n")
    original_publish = file_patch._publish
    original_read = file_patch.read_for_update
    reads: list[tuple[Path, bool]] = []

    def read(current_source: Path, *, preflight: bool = False) -> str:
        reads.append((current_source, preflight))
        return original_read(current_source, preflight=preflight)

    def publish(item: file_patch._Operation, current_source: Path, target: Path | None) -> None:
        assert current_source == source and target == destination
        current_source.write_bytes(b"old\nexternal\n")
        original_publish(item, current_source, target)

    monkeypatch.setattr(file_patch, "_publish", publish)
    monkeypatch.setattr(file_patch, "read_for_update", read)
    result = file_tools.apply_patch(_patch(
        "*** Update File: source", "*** Move to: destination", "-old", "+new",
    ))

    assert result == f"Success. Updated the following files:\nM {destination}"
    assert reads == [(source, True), (source, False)]
    assert destination.read_bytes() == b"new\nexternal\n"
    assert not source.exists()


def test_patch_opposite_moves_wait_for_current_publication(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = workspace / "a"
    second = workspace / "b"
    first.write_bytes(b"left\n")
    second.write_bytes(b"right\n")
    entered = Event()
    waiting = Event()
    release = Event()
    replace = os.replace

    def replace_after_release(source: str | Path, destination: str | Path) -> None:
        if destination == second:
            entered.set()
            assert release.wait(5)
        replace(source, destination)

    def waiting_check() -> bool:
        waiting.set()
        return False

    def move_back() -> str:
        with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, waiting_check)):
            return file_tools.apply_patch(_patch("*** Update File: b", "*** Move to: a", " left"))

    monkeypatch.setattr(os, "replace", replace_after_release)
    with ThreadPoolExecutor(max_workers=2) as pool:
        forward = pool.submit(file_tools.apply_patch, _patch("*** Update File: a", "*** Move to: b", " left"))
        assert entered.wait(5)
        backward = pool.submit(move_back)
        try:
            assert waiting.wait(5) and not backward.done()
        finally:
            release.set()
        assert forward.result(timeout=5) == f"Success. Updated the following files:\nM {second}"
        assert backward.result(timeout=5) == f"Success. Updated the following files:\nM {first}"

    assert first.read_bytes() == b"left\n"
    assert not second.exists()


@pytest.mark.parametrize("operation", ["delete", "move"])
def test_patch_stops_on_cancel_at_last_delete_or_move_checkpoint(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    source = workspace / "source"
    destination = workspace / "destination"
    source.write_bytes(b"old\n")
    destination.write_bytes(b"existing\n")
    cancelled = Event()
    identity = file_patch._identity
    patched_text = file_patch._patched_text

    def capture_identity(path: Path) -> tuple[int, ...] | None:
        state = identity(path)
        if operation == "delete" and path == source:
            cancelled.set()
        return state

    def patch_then_cancel(item: file_patch._Operation, before: str, *, preflight: bool) -> str:
        updated = patched_text(item, before, preflight=preflight)
        if not preflight:
            cancelled.set()
        return updated

    move = _patch("*** Update File: source", "*** Move to: destination", "-old", "+new")
    patch = _patch("*** Delete File: source") if operation == "delete" else move
    with monkeypatch.context() as mock, use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)):
        mock.setattr(file_patch, "_identity", capture_identity)
        mock.setattr(file_patch, "_patched_text", patch_then_cancel)
        result = file_tools.apply_patch(patch)

    assert cancelled.is_set()
    assert result.startswith("Patch stopped after 0 of 1 operations.\nOutcome unknown:\n")
    assert f"{operation} aborted" in result
    assert source.read_bytes() == b"old\n"
    assert destination.read_bytes() == b"existing\n"
    assert not list(workspace.glob(".*.tmpdir"))
    assert file_tools.apply_patch(move) == f"Success. Updated the following files:\nM {destination}"
    assert destination.read_bytes() == b"new\n"
    assert not source.exists()


@pytest.mark.parametrize(
    ("operation", "directives"),
    [
        ("update", ("*** Update File: directory", "-old", "+new")),
        ("delete", ("*** Delete File: directory",)),
        ("add", ("*** Add File: directory", "+new")),
        ("move", ("*** Update File: source", "*** Move to: directory", "-old", "+new")),
    ],
)
def test_patch_preflight_rejects_nonregular_targets(
    workspace: Path, operation: str, directives: tuple[str, ...],
) -> None:
    source = workspace / "source"
    directory = workspace / "directory"
    source.write_bytes(b"old\n")
    directory.mkdir()

    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(_patch(*directives))
    shown_path = source if operation == "move" else directory
    assert str(error.value) == (
        "Patch rejected before any change (1 problems):\n"
        f'- operation 1 ({operation} {shown_path}, patch line 2): cannot modify "{directory}": not a regular file'
    )
    assert source.read_bytes() == b"old\n"
    assert directory.is_dir() and not list(directory.iterdir())


def test_patch_preflight_retains_move_source_when_destination_resolution_fails(workspace: Path) -> None:
    source = workspace / "source"
    blocked = workspace / "blocked"
    source.write_bytes(b"old\n")
    blocked.write_bytes(b"keep\n")

    with pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": _patch(
            "*** Update File: source", "*** Move to: ./blocked/child", "-old", "+new",
            "*** Update File: source", "-old", "+later",
        )})

    assert str(error.value).splitlines() == [
        "Error: Patch rejected before any change (1 problems):",
        f'- operation 1 (move {source}, patch line 2): cannot resolve "{blocked / "child"}": '
        "a parent path segment is not a directory",
    ]
    assert source.read_bytes() == b"old\n"
    assert blocked.read_bytes() == b"keep\n"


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


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
@pytest.mark.parametrize("kind", ["delete-add", "move-add", "delete-move-alias"])
def test_patch_keeps_live_link_when_its_target_is_temporarily_missing(workspace: Path, kind: str) -> None:
    target = workspace / "note"
    link = workspace / "link"
    source = workspace / "source"
    moved = workspace / "moved"
    target.write_bytes(b"old\n")
    source.write_bytes(b"from-source\n")
    link.symlink_to(target.name)

    match kind:
        case "delete-add":
            operations = ("*** Delete File: note", "*** Add File: link", "+rebuilt")
            expected_target = b"rebuilt\n"
            expected_result = f"Success. Updated the following files:\nA {link}\nD {target}"
        case "move-add":
            operations = (
                "*** Update File: note", "*** Move to: moved", "-old", "+moved",
                "*** Add File: link", "+rebuilt",
            )
            expected_target = b"rebuilt\n"
            expected_result = f"Success. Updated the following files:\nA {link}\nM {moved}"
        case _:
            operations = (
                "*** Delete File: note",
                "*** Update File: source", "*** Move to: link", "-from-source", "+moved-in",
            )
            expected_target = b"moved-in\n"
            expected_result = f"Success. Updated the following files:\nM {link}\nD {target}"

    assert file_tools.apply_patch(_patch(*operations)) == expected_result
    assert target.read_bytes() == expected_target
    assert link.is_symlink() and os.readlink(link) == target.name
    assert link.read_bytes() == expected_target
    if kind == "delete-add":
        assert source.read_bytes() == b"from-source\n" and not moved.exists()
    elif kind == "move-add":
        assert moved.read_bytes() == b"moved\n" and source.read_bytes() == b"from-source\n"
    else:
        assert not source.exists() and not moved.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_patch_add_replaces_link_that_was_already_dangling(workspace: Path) -> None:
    alias = workspace / "alias"
    alias.symlink_to("missing")
    file_tools.apply_patch(_patch("*** Add File: alias", "+created"))
    assert not alias.is_symlink() and alias.read_bytes() == b"created\n"
    assert not (workspace / "missing").exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_patch_reuses_link_after_creating_its_missing_target(workspace: Path) -> None:
    link = workspace / "alias"
    link.symlink_to("missing")
    report = file_tools.apply_patch(_patch(
        "*** Add File: missing", "+first", "*** Add File: alias", "+second",
        "*** Update File: missing", "-second", "+last",
    ))
    assert report.startswith("Success.")
    assert link.is_symlink() and link.readlink() == Path("missing")
    assert link.read_bytes() == (workspace / "missing").read_bytes() == b"last\n"


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_patch_rejects_retargeted_link_without_writing_either_file(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = workspace / "note"
    other = workspace / "other"
    link = workspace / "link"
    target.write_bytes(b"old\n")
    other.write_bytes(b"old\n")
    link.symlink_to(target.name)
    replace = os.replace

    def replace_then_retarget(temporary: str | Path, destination: Path) -> None:
        replace(temporary, destination)
        if destination.name == "first":
            link.unlink()
            link.symlink_to(other.name)

    monkeypatch.setattr(os, "replace", replace_then_retarget)
    report = file_tools.apply_patch(_patch(
        "*** Add File: first", "+done", "*** Update File: link", "-old", "+new",
    ))
    assert "Patch stopped after 1 of 2 operations." in report and "Failed:" in report
    assert "target changed" in report
    assert (workspace / "first").read_bytes() == b"done\n"
    assert target.read_bytes() == b"old\n" and other.read_bytes() == b"old\n"
    assert link.is_symlink() and os.readlink(link) == other.name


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


@pytest.mark.parametrize(
    ("marker", "pattern", "stage", "preview"),
    [
        ("@@", "missing", "oldLines", "missing"),
        ("@@", "🙂" * 81, "oldLines", "🙂" * 80 + "…"),
        ("@@ absent anchor", "old", "context", "absent anchor"),
    ],
)
def test_patch_mismatch_reports_hunk_line_and_bounded_preview(
    workspace: Path, marker: str, pattern: str, stage: str, preview: str,
) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    patch = _patch("*** Update File: note", marker, f"-{pattern}", "+new", "*** Update File: note", "-old", "+last")
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch(patch)

    assert str(error.value) == (
        "Patch rejected before any change (1 problems):\n"
        f'- operation 1 (update {target}, patch line 2): cannot patch "{target}": '
        f"hunk at patch line 3 ({stage}) does not match — {preview}"
    )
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
        ("foo\nbar\nbaz\nqux\n", ["@@", " foo", "-bar", "+BAR", "@@", " baz", "-qux", "+QUX"], "foo\nBAR\nbaz\nQUX\n"),
        ("a\nb\nc\nd\ne\nf\n", [" a", "-b", "+B", "@@", " c", " d", "-e", "+E", "@@", " f", "+g", "*** End of File"], "a\nB\nc\nd\nE\nf\ng\n"),
        ("a\nb\nc\n", ["+first", "+second", "@@", " a", "-b", "-c", "+replacement"], "a\nreplacement\nfirst\nsecond\n"),
        ("foo\nbar\nbaz\n", ["-foo", "+FOO", " bar"], "FOO\nbar\nbaz\n"),
        ("foo\nbar\nbaz\n", [" foo", " bar", "-baz", "+BAZ"], "foo\nbar\nBAZ\n"),
        ("foo\nbar\nbaz\n", ["+last", "*** End of File"], "foo\nbar\nbaz\nlast\n"),
        ("foo\nbar\nbaz\n", ["-bar", "-baz", "+done"], "foo\ndone\n"),
        ("foo   \nbar\t\t\n", ["-foo\t", "-bar ", "+done"], "done\n"),
        ("    foo   \n   bar\t\n", ["- foo", "-bar", "+done"], "done\n"),
        ("x \nx\n", ["-x", "+X"], "x \nX\n"),
        (" x\nx \n", ["-x", "+X"], " x\nX\n"),
        ("x–y\n x-y \n", ["-x-y", "+X"], "x–y\nX\n"),
        ("x\nx\nx\n", ["-x", "+first", "@@", "-x", "+second"], "first\nsecond\nx\n"),
        ("fn a\nx\nfn b\nx\n", ["@@ fn b", "-x", "+X"], "fn a\nx\nfn b\nX\n"),
        ("fn\nx\nfn\nx\n", ["@@ fn", "-x", "+first", "@@ fn", "-x", "+second"], "fn\nfirst\nfn\nsecond\n"),
        ("fn “甲”\na—b\n", ['@@ fn "甲"', "-a-b", "+新"], "fn “甲”\n新\n"),
        ("", ["+hello"], "hello\n"),
        ("a\nb\nc\n", ["-b"], "a\nc\n"),
        ("a", ["-a", "+b"], "b\n"),
        ("x\nx \n", ["-x", "+X", "*** End of File"], "x\nX\n"),
        ("x\n", ["-x", "+first", "@@", "-x", "+second", "*** End of File"], "first\n"),
        ("a\n", ["-a", "+b", ""], "b\n"),
        ("a\n", ["-a", "-", "+b"], "b\n"),
        ("", ["-", "+b"], "b\n"),
        ("a\n", ["@@ a", "-", "+b"], "a\nb\n"),
        ("  context\r\nold\n", [" context", "-old", "+new"], "context\nnew\n"),
        ("a\r\nb\r\n", ["-a", "+A"], "A\nb\r\n"),
        ("a\r\n", ["+b"], "a\r\nb\n"),
        ("a\rb\n", ["-a\rb", "+c"], "c\n"),
        ("你好🙂\n", [" 你好🙂", "+é"], "你好🙂\né\n"),
        (" " * 32_000 + "x–y\n", ["-x-y", "+done"], "done\n"),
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
        ("not a patch", "line 1:.*Begin Patch"),
        ("*** Begin Patch", "line 1:.*End Patch"),
        ("\ufeff*** Begin Patch\n*** End Patch", "line 1:.*Begin Patch"),
        ("\n<<EOF\n*** Bad\n*** Add File: file\n*** End Patch\nEOF", "line 3:.*Begin Patch"),
        ("*** Begin Patch\n*** Add File: file\n+partial", "line 3:.*End Patch"),
        ("<<EOF\nbad\n*** End Patch\nEOF", "line 2:.*Begin Patch"),
        ("<<EOF\n*** Begin Patch\nbad\nEOF", "line 3:.*End Patch"),
        ("<<EOF\n*** Begin Patch\n*** End Patch\nSTOP", "line 1:.*Begin Patch"),
        ("<<EOF\n*** End Patch\nEOF", "line 1:.*Begin Patch"),
        ("apply_patch <<EOF\n*** Begin Patch\n*** End Patch\nEOF", "line 1:.*Begin Patch"),
        ("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-a\n+b", "line 1:.*Begin Patch"),
        (_patch("+orphan"), "line 2:.*header"),
        (_patch(""), "line 2:.*header"),
        (_patch("*** Add File: "), "line 2:.*header"),
        (_patch("*** Unknown: a"), "line 2:.*header"),
        (_patch("*** Add File: file", "unmarked"), "line 3:.*header"),
        (_patch("*** Delete File: a", "+content"), "line 3:.*header"),
        (_patch("*** Move to: b"), "line 2:.*header"),
        (_patch("*** Update File: a"), "line 2:.*requires at least one hunk"),
        (_patch("*** Update File: a", "*** Move to: b"), "line 2:.*requires at least one hunk"),
        (_patch("*** Update File: a", "*** Move to: b", "*** Move to: c"), "line 4:.*context"),
        (_patch("*** Update File: a", "@@", "*** Move to: b"), "line 4:.*context"),
        (_patch("*** Update File: a", "unprefixed"), "line 3:.*context"),
        (_patch("*** Update File: a", "@@"), "line 4:.*must contain"),
        (_patch("*** Update File: a", "@@", "@@ next"), "line 4:.*must contain"),
        (_patch("*** Update File: a", "@@", "*** End of File"), "line 4:.*must contain"),
        (_patch("*** Update File: a", "@@", "*** Add File: b"), "line 4:.*must contain"),
        (_patch("*** Update File: a", "*** Delete File: b"), "line 2:.*requires at least one hunk"),
        (_patch("*** Update File: a", "+a", "*** End of File", "+b"), "line 5:.*Expected '@@'"),
        (_patch("*** End Patch", "+later"), "line 3:.*after"),
        (_patch("*** Environment ID: env"), "line 2:.*unsupported"),
        (_patch("*** Environment ID:"), "line 2:.*unsupported"),
        (_patch("*** Add File: a", "*** Environment ID: env"), "line 3:.*header"),
        (_patch("*** Update File: a", "+a", "*** Environment ID: env"), "line 4:.*context"),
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


@pytest.mark.parametrize(("opener", "closer"), [
    ("<<EOF", "EOF"),
    ("<<'EOF'", "EOF"),
    ('<<"EOF"', "EOF"),
    ("<<EOF", "suffixEOF"),
])
def test_patch_accepts_literal_heredocs(workspace: Path, opener: str, closer: str) -> None:
    path = "note-${REVISION}.txt"
    content = "revision=${REVISION}, label=`literal`"
    body = _patch(f"*** Add File: {path}", f"+{content}")
    file_tools.apply_patch(f"\n{opener}\n{body}\n{closer}\n")
    assert [entry.name for entry in workspace.iterdir()] == [path]
    assert (workspace / path).read_bytes() == f"{content}\n".encode()


def test_registered_patch_rejects_heredoc_opener_with_extra_carriage_return(workspace: Path) -> None:
    body = _patch("*** Add File: note", "+new").replace("\n", "\r\r\n")
    with pytest.raises(ToolError, match=r"Error: Invalid patch at line 1: Expected '\*\*\* Begin Patch'"):
        file_tools.apply_patch_tool.execute({"input": f"<<EOF\r\r\n{body}\r\r\nEOF"})
    assert not list(workspace.iterdir())


def test_patch_parser_trims_headers_without_rewriting_paths() -> None:
    [operation] = file_patch.parse_patch(
        "\u0085\n \t*** Begin Patch\n *** Add File: notes/./資料.txt \t\n"
        "+é e\u0301 \t\n*** End Patch\u0085"
    )
    assert operation.path == "notes/./資料.txt"
    assert operation.line_number == 3
    assert operation.content == "é e\u0301 \t\n"


def test_patch_parser_preserves_file_order_hunk_lines_and_context() -> None:
    operations = file_patch.parse_patch(_patch(
        "*** Add File: dir/a.txt", "+hello", "+",
        "*** Update File: dir/a.txt", "*** Move to: dir/b.txt",
        "@@ hello", "-hello", "+hi", "+there", " same", "-same", "+same",
        "@@", " last", "+tail", "*** End of File",
        "*** Delete File: /tmp/obsolete", "*** Add File: dir/a.txt",
    ))
    assert [(item.kind, item.path, item.line_number) for item in operations] == [
        ("add", "dir/a.txt", 2), ("update", "dir/a.txt", 5),
        ("delete", "/tmp/obsolete", 18), ("add", "dir/a.txt", 19),
    ]
    first, moved, _, last = operations
    assert first.content == "hello\n\n" and last.content == ""
    assert moved.move_to == "dir/b.txt"
    assert moved.hunks == [
        PatchHunk(7, "hello", ["hello", "same", "same"], ["hi", "there", "same", "same"]),
        PatchHunk(14, old_lines=["last"], new_lines=["last", "tail"], is_end_of_file=True),
    ]


def test_patch_parser_preserves_whitespace_and_unprefixed_empty_context() -> None:
    [operation] = file_patch.parse_patch(_patch("*** Update File: a", "-a\t ", "+b  ", "", " \t", "@@ anchor  ", "+c"))
    assert operation.kind == "update" and operation.path == "a" and operation.line_number == 2
    assert operation.hunks == [
        PatchHunk(3, old_lines=["a\t ", "", "\t"], new_lines=["b  ", "", "\t"]),
        PatchHunk(7, "anchor", new_lines=["c"]),
    ]


@pytest.mark.parametrize("space", ["\u0085", "\xa0", "\u2003", "\u3000"])
def test_patch_preserves_bom_and_unicode_spaces_in_content(workspace: Path, space: str) -> None:
    source = workspace / "before.txt"
    source.write_bytes("anchor\ufeff\n".encode())
    line = f"{space}字\ufeff{space}"
    body = "\n".join((
        f"{space}*** Begin Patch{space}", f"{space}*** Update File: before.txt{space}",
        f"*** Move to: after.txt{space}", f"@@ anchor\ufeff{space}", f"+{line}",
        f"*** End Patch{space}",
    ))
    file_tools.apply_patch(body)
    assert not source.exists()
    assert (workspace / "after.txt").read_bytes() == f"anchor\ufeff\n{line}\n".encode()


@pytest.mark.parametrize("space", ["\u0085", "\xa0", "\u2003", "\u3000"])
def test_patch_matches_unicode_whitespace_at_line_edges(workspace: Path, space: str) -> None:
    target = workspace / "note"
    target.write_bytes(f"{space}old{space}\n".encode())
    file_tools.apply_patch(_patch("*** Update File: note", "-old", "+new"))
    assert target.read_bytes() == b"new\n"


def test_patch_preserves_long_whitespace_in_add_and_update(workspace: Path) -> None:
    line = " " * 32_000 + "text \t "
    target = workspace / "before.txt"
    target.write_bytes(f"{line}\n".encode())
    file_tools.apply_patch(_patch(
        "*** Add File: created.txt", f"+{line}",
        "*** Update File: before.txt", f"-{line}", f"+{line}new ",
    ))
    assert (workspace / "created.txt").read_bytes() == f"{line}\n".encode()
    assert target.read_bytes() == f"{line}new \n".encode()


def test_patch_accepts_trimmed_and_repeated_end_markers(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"start\n")
    file_tools.apply_patch("*** Begin Patch\n*** Update File: note\n+ending\n \t*** End Patch \t\n")
    assert target.read_bytes() == b"start\nending\n"

    assert file_tools.apply_patch("*** Begin Patch\n*** End Patch\n \t\n*** End Patch") == (
        "Success. No operations in patch."
    )
    assert list(workspace.iterdir()) == [target]


@pytest.mark.parametrize(("symbol", "ascii_form"), [
    *[(character, "-") for character in "‐‑‒–—―−"],
    *[(character, "'") for character in "‘’‚‛"],
    *[(character, '"') for character in "“”„‟"],
    *[(character, " ") for character in "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"],
])
@pytest.mark.parametrize("reverse", [False, True], ids=["ascii-pattern", "unicode-pattern"])
def test_patch_matches_unicode_punctuation_in_both_directions(
    workspace: Path, symbol: str, ascii_form: str, *, reverse: bool,
) -> None:
    if reverse:
        symbol, ascii_form = ascii_form, symbol

    target = workspace / "note"
    target.write_bytes(f"left{symbol}right\n".encode())
    file_tools.apply_patch(_patch("*** Update File: note", f"-left{ascii_form}right", "+changed"))
    assert target.read_bytes() == b"changed\n"


@pytest.mark.parametrize(("source", "pattern"), [
    ("\ufeffx", "x"),
    ("e\u0301", "é"),
    ("before\u2000after", "before after"),
    ("one\rtwo", "one\n-two"),
])
def test_apply_hunks_does_not_normalize_distinct_unicode_or_lone_cr(source: str, pattern: str) -> None:
    [operation] = file_patch.parse_patch(_patch("*** Update File: note", f"-{pattern}", "+new"))
    original = deepcopy(operation.hunks)
    with pytest.raises(ToolError, match=r"hunk at patch line 3 \(oldLines\) does not match"):
        file_patch.apply_hunks(f"{source}\n", operation.hunks)
    assert operation.hunks == original


@pytest.mark.parametrize(("before", "body", "line", "stage", "pattern"), [
    ("one\n", ("-too", "-many", "-lines"), 3, "oldLines", "too"),
    ("a\n", ("@@ missing", "-a", "+b"), 3, "context", "missing"),
    ("fn\na\n", ("@@ fn", "-missing", "+b"), 3, "oldLines", "missing"),
    ("fn\na\n", ("-a", "+b", "@@ fn", "+c"), 5, "context", "fn"),
    ("a\nb\n", ("-b", "+B", "@@", "-a", "+A"), 5, "oldLines", "a"),
    ("a\n", ("-a", "+b", "@@", "-b", "+c"), 5, "oldLines", "b"),
    ("x\ny\n", ("-x", "+X", "*** End of File"), 3, "oldLines", "x"),
    ("a\n", ("-missing", "-", "+b", "+"), 3, "oldLines", "missing"),
])
def test_patch_failure_keeps_original_hunks_and_reports_the_first_mismatch(
    before: str, body: tuple[str, ...], line: int, stage: str, pattern: str,
) -> None:
    [operation] = file_patch.parse_patch(_patch("*** Update File: note", *body))
    original = deepcopy(operation.hunks)
    with pytest.raises(ToolError) as error:
        file_patch.apply_hunks(before, operation.hunks)
    assert str(error.value) == f"hunk at patch line {line} ({stage}) does not match — {pattern}"
    assert operation.hunks == original


def test_registered_patch_reports_unresolved_spelling_and_checks_later_operations(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    blocked = workspace / "blocked"
    blocked.write_bytes(b"keep\n")
    patch = _patch(
        "*** Update File: note", "-old", "+new",
        "*** Add File: ./blocked/child", "+never",
        "*** Update File: missing", "-old", "+new",
        "*** Add File: last", "+skipped",
    )

    unresolved = (f'- operation 2 (add ./blocked/child, patch line 5): cannot resolve "{blocked / "child"}": '
                  "a parent path segment is not a directory")
    with pytest.raises(ToolError) as direct:
        file_tools.apply_patch(patch)
    assert str(direct.value).splitlines() == [
        "Patch rejected before any change (2 problems):",
        unresolved,
        f'- operation 3 (update {workspace / "missing"}, patch line 7): cannot edit "{workspace / "missing"}": not found',
    ]

    with pytest.raises(ToolError) as registered:
        file_tools.apply_patch_tool.execute({"input": patch})
    assert str(registered.value).splitlines()[:2] == ["Error: Patch rejected before any change (2 problems):", unresolved]
    assert target.read_bytes() == b"old\n"
    assert blocked.read_bytes() == b"keep\n"
    assert not (workspace / "last").exists()


def test_patch_counts_leading_and_heredoc_lines_before_terminator(workspace: Path) -> None:
    body = _patch("*** Update File: a", "@@")
    with pytest.raises(ToolError, match="Invalid patch at line 7: Update hunk must contain"):
        file_tools.apply_patch_tool.execute({"input": f"\n \n<<'EOF'\n{body}\nEOF"})
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("absolute", [False, True], ids=["session-relative", "absolute"])
def test_read_uses_session_cwd_only_for_relative_paths(workspace: Path, absolute: bool) -> None:
    directory = workspace / "session"
    directory.mkdir()
    target = directory / "note.txt"
    target.write_bytes(b"one\ntwo\nthree")
    argument = str(target) if absolute else target.name
    policy = PathPolicy(workspace if absolute else directory)
    with use_path_policy(policy):
        assert file_tools.read_tool.execute({"file_path": argument}) == (
            f"<path>{target}</path>\n<type>file</type>\n<content>\n"
            "1: one\n2: two\n3: three\n\n(End of file - total 3 lines)\n</content>"
        )
    with use_path_policy(PathPolicy(workspace)), pytest.raises(ToolError, match="not found"):
        file_tools.read_tool.execute({"file_path": target.name})


@pytest.mark.parametrize("data", [b"\x00\x01\x02", b"a\xffb"])
def test_registered_write_replaces_binary_or_invalid_utf8_without_a_read(workspace: Path, data: bytes) -> None:
    target = workspace / "note.txt"
    target.write_bytes(data)
    assert file_tools.write_tool.execute({"file_path": target.name, "content": "valid text"}) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\nUpdated file\n</content>"
    )
    assert target.read_bytes() == b"valid text"


@pytest.mark.parametrize("kind", ["delete", "move"])
def test_patch_rejects_update_of_source_already_removed_in_simulation(workspace: Path, kind: str) -> None:
    source = workspace / "source"
    source.write_bytes(b"old\n")
    remove = ("*** Delete File: source",) if kind == "delete" else (
        "*** Update File: source", "*** Move to: destination", "@@", "-old", "+new",
    )
    patch = _patch(*remove, "*** Update File: source", "@@", "-old", "+later")

    with pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": patch})

    line = 3 if kind == "delete" else 7
    assert str(error.value) == (
        "Error: Patch rejected before any change (1 problems):\n"
        f'- operation 2 (update {source}, patch line {line}): cannot edit "{source}": not found'
    )
    assert source.read_bytes() == b"old\n"
    assert not (workspace / "destination").exists()


@pytest.mark.parametrize("kind", ["move", "delete"])
@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EPERM, errno.EIO])
def test_patch_retains_published_effects_after_source_removal_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, kind: str, error_number: int,
) -> None:
    source = workspace / "source"
    destination = workspace / "destination"
    source.write_bytes(b"old\n")
    destination.write_bytes(b"previous\n")
    unlink = Path.unlink

    def fail_removal(path: Path, *, missing_ok: bool = False) -> None:
        if path == source:
            raise OSError(error_number, "injected")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_removal)
    remove = ("*** Delete File: source",) if kind == "delete" else (
        "*** Update File: source", "*** Move to: destination", "@@", "-old", "+new",
    )
    report = file_tools.apply_patch_tool.execute({"input": _patch(
        "*** Add File: first", "+done", *remove, "*** Add File: last", "+unreached",
    )})

    move = f" -> {destination}" if kind == "move" else ""
    details = f"  destination {destination} was written; source {source} remains\n" if kind == "move" else ""
    assert report == (
        f"Patch stopped after 1 of 3 operations.\nCompleted:\nA {workspace / 'first'}\nFailed:\n"
        f'- operation 2 ({kind} {source}{move}, patch line 4): cannot delete "{source}": injected\n'
        f"{details}Not executed:\n- operation 3 (add {workspace / 'last'})"
    )
    assert (workspace / "first").read_bytes() == b"done\n"
    assert not (workspace / "last").exists()
    assert source.read_bytes() == b"old\n"
    assert destination.read_bytes() == (b"new\n" if kind == "move" else b"previous\n")


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0,
    reason="需要普通 POSIX 用户的目录权限",
)
def test_registered_patch_keeps_earlier_add_on_real_write_denial(workspace: Path) -> None:
    locked = workspace / "locked"
    locked.mkdir(mode=0o555)
    denied = locked / "denied"
    patch = _patch(
        "*** Add File: first", "+done", "*** Add File: locked/denied", "+forbidden", "*** Add File: last", "+unreached",
    )
    try:
        result = file_tools.apply_patch_tool.execute({"input": patch})
        assert result == (
            f"Patch stopped after 1 of 3 operations.\nCompleted:\nA {workspace / 'first'}\nFailed:\n"
            f'- operation 2 (add {denied}, patch line 4): cannot write "{denied}": permission denied\n'
            f"Not executed:\n- operation 3 (add {workspace / 'last'})"
        )
        assert (workspace / "first").read_bytes() == b"done\n"
        assert not list(locked.iterdir())
        assert not (workspace / "last").exists()
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize("action", ["add", "move"])
def test_registered_patch_reports_unknown_after_destination_publication(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    source = workspace / "source"
    destination = workspace / "dest"
    source.write_bytes(b"old\n")
    replace = os.replace

    def lose_reply(staged: str | Path, target: Path) -> None:
        assert target == destination
        replace(staged, target)
        raise OSError(errno.EIO, "reply lost")

    monkeypatch.setattr(os, "replace", lose_reply)
    operation = ("*** Add File: dest", "+new") if action == "add" else (
        "*** Update File: source", "*** Move to: dest", "@@", "-old", "+new",
    )
    report = file_tools.apply_patch_tool.execute({"input": _patch(*operation, "*** Add File: last", "+unreached")})
    paths = str(destination) if action == "add" else f"{source} -> {destination}"
    assert report == (
        "Patch stopped after 0 of 2 operations.\nOutcome unknown:\n"
        f'- operation 1 ({action} {paths}, patch line 2): cannot write "{destination}": reply lost'
        " — re-read the affected files before retrying\n"
        f"Not executed:\n- operation 2 (add {workspace / 'last'})"
    )
    assert source.read_bytes() == b"old\n"
    assert destination.read_bytes() == b"new\n"
    assert not (workspace / "last").exists()
    assert not list(workspace.glob(".*.tmpdir"))


@pytest.mark.parametrize("metadata_defect", [False, True], ids=["io-error", "unexpected-defect"])
def test_registered_patch_handles_metadata_error_while_checking_publication_failure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, metadata_defect: bool,
) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    read_identity = file_patch._identity
    publication_failed = False

    def fail_publication(_temporary: str, destination: Path) -> None:
        nonlocal publication_failed
        assert destination == target
        publication_failed = True
        raise OSError(errno.EIO, "write failed")

    def read_metadata(path: Path) -> tuple[int, ...] | None:
        if publication_failed and path == target:
            if metadata_defect:
                raise RuntimeError("stat defect")
            raise OSError(errno.EIO, "stat failed")
        return read_identity(path)

    monkeypatch.setattr(os, "replace", fail_publication)
    monkeypatch.setattr(file_patch, "_identity", read_metadata)
    patch = _patch("*** Update File: note", "-old", "+new", "*** Add File: last", "+unreached")
    if metadata_defect:
        with pytest.raises(RuntimeError, match="stat defect"):
            file_tools.apply_patch_tool.execute({"input": patch})
    else:
        assert file_tools.apply_patch_tool.execute({"input": patch}) == (
            "Patch stopped after 0 of 2 operations.\nOutcome unknown:\n"
            f'- operation 1 (update {target}, patch line 2): cannot write "{target}": write failed'
            " — re-read the affected files before retrying\n"
            f"Not executed:\n- operation 2 (add {workspace / 'last'})"
        )
    assert target.read_bytes() == b"old\n"
    assert not (workspace / "last").exists()


def test_patch_creates_empty_file(workspace: Path) -> None:
    target = workspace / "empty"
    assert file_tools.apply_patch_tool.execute({"input": _patch("*** Add File: empty")}) == (
        f"Success. Updated the following files:\nA {target}"
    )
    assert target.read_bytes() == b""


@pytest.mark.parametrize(
    ("before", "body", "after"),
    [
        (b"\ntail\n", ("",), b"\ntail\n"),
        (b"\ntail\n", (" ",), b"\ntail\n"),
        (b"head\n", ("+new",), b"head\nnew\n"),
        (b"old\ntail\n", ("-old",), b"tail\n"),
        (b"old\ntail\n", ("*** End of File", "-old", "+new"), b"new\ntail\n"),
    ],
)
def test_patch_first_hunk_without_marker(workspace: Path, before: bytes, body: tuple[str, ...], after: bytes) -> None:
    target = workspace / "note"
    target.write_bytes(before)
    assert file_tools.apply_patch_tool.execute({"input": _patch("*** Update File: note", *body)}) == (
        f"Success. Updated the following files:\nM {target}"
    )
    assert target.read_bytes() == after


def test_patch_keeps_indented_markers_in_context(workspace: Path) -> None:
    target = workspace / "note"
    markers = (
        "*** Add File: b", "*** Delete File: c", "*** Update File: d", "*** End Patch",
        "*** Move to: e", "*** End of File", "@@", "*** Environment ID: e",
    )
    contents = ("\n".join(markers) + "\n").encode()
    target.write_bytes(contents)
    patch = _patch("*** Update File: note", *(f" {marker}" for marker in markers), "+tail")
    assert file_tools.apply_patch_tool.execute({"input": patch}) == f"Success. Updated the following files:\nM {target}"
    assert target.read_bytes() == contents + b"tail\n"
    assert list(workspace.iterdir()) == [target]


def test_patch_keeps_eof_boundaries_before_next_hunk_and_file(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"head\ntail\n")
    obsolete = workspace / "obsolete"
    obsolete.write_bytes(b"old\n")
    patch = _patch(
        "*** Update File: note", "@@", "+last", "*** End of File", "", " \t",
        "@@ head", "+appended", "*** End of File", "*** Delete File: obsolete",
    )
    assert file_tools.apply_patch_tool.execute({"input": patch}) == (
        f"Success. Updated the following files:\nM {target}\nD {obsolete}"
    )
    assert target.read_bytes() == b"head\ntail\nlast\nappended\n"
    assert not obsolete.exists()


def test_patch_names_missing_move_source(workspace: Path) -> None:
    source = workspace / "missing"
    patch = _patch("*** Update File: missing", "*** Move to: destination", "@@", "-old", "+new")
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": patch})

    assert str(error.value) == (
        "Error: Patch rejected before any change (1 problems):\n"
        f'- operation 1 (move {source}, patch line 2): cannot move "{source}": not found'
    )
    assert not list(workspace.iterdir())


@pytest.mark.parametrize(
    "operation", [
        ("*** Update File: source", "-old", "+new"),
        ("*** Delete File: source",),
        ("*** Update File: source", "*** Move to: destination", "-old", "+new"),
    ], ids=["patch", "delete", "move"],
)
def test_patch_pre_cancelled_skips_each_operation_kind(workspace: Path, operation: tuple[str, ...]) -> None:
    source = workspace / "source"
    destination = workspace / "destination"
    source.write_bytes(b"old\n")
    destination.write_bytes(b"keep\n")

    with use_tool_context(ToolContext(Mock(spec=AgentEngine), None, lambda: True)), pytest.raises(ToolError, match="取消"):
        file_tools.apply_patch(_patch(*operation))

    assert source.read_bytes() == b"old\n"
    assert destination.read_bytes() == b"keep\n"


def test_patch_rejects_syntax_before_resolving_paths(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = PathPolicy(workspace)
    resolve = Mock(side_effect=AssertionError("无效补丁不应开始解析路径"))
    monkeypatch.setattr(policy, "resolve_file", resolve)
    with use_path_policy(policy), pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": "invalid"})

    assert str(error.value) == "Error: Invalid patch at line 1: Expected '*** Begin Patch'"
    resolve.assert_not_called()
    assert not list(workspace.iterdir())


def test_patch_updates_multiple_hunks_and_files_in_one_batch(workspace: Path) -> None:
    target = workspace / "note"
    created = workspace / "created"
    target.write_bytes(b"old\r\ntail\r\n")
    patch = _patch(
        "*** Update File: note", "@@", "-old", "+new", "@@", "-tail", "+end",
        "*** Add File: created", "+another",
    )

    assert file_tools.apply_patch_tool.execute({"input": patch}) == (
        f"Success. Updated the following files:\nA {created}\nM {target}"
    )
    assert target.read_bytes() == b"new\r\nend\r\n"
    assert created.read_bytes() == b"another\n"


@pytest.mark.parametrize(("existing", "operations", "markers", "written"), [
    pytest.param(b"old\n", (
        "*** Update File: ./note", "-old", "+new", "*** Update File: note", "-new", "+last",
    ), ("M", "M"), b"last\n", id="update-twice"),
    pytest.param(b"old\n", ("*** Delete File: note", "*** Add File: note", "+new"), ("A", "D"), b"new\n", id="delete-add"),
    pytest.param(None, (
        "*** Add File: note", "+new", "*** Update File: note", "-new", "+last",
    ), ("A", "M"), b"last\n", id="add-update"),
    pytest.param(None, ("*** Add File: note", "+new", "*** Add File: note", "+last"), ("A", "A"), b"last\n", id="add-twice"),
    pytest.param(None, ("*** Add File: note", "+new", "*** Delete File: note"), ("A", "D"), None, id="add-delete"),
])
def test_registered_patch_applies_repeated_operations_to_one_target(
    workspace: Path, existing: bytes | None, operations: tuple[str, ...], markers: tuple[str, ...], written: bytes | None,
) -> None:
    target = workspace / "note"
    if existing is not None:
        target.write_bytes(existing)

    assert file_tools.apply_patch_tool.execute({"input": _patch(*operations)}) == "\n".join([
        "Success. Updated the following files:", *(f"{marker} {target}" for marker in markers),
    ])
    if written is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == written


@pytest.mark.parametrize(
    "destination", [
        "source", "./source", pytest.param(
            "link", marks=pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限"),
        ),
    ], ids=["identical", "relative-alias", "symlink-alias"],
)
def test_patch_refuses_moves_to_its_own_alias_without_changes(workspace: Path, destination: str) -> None:
    source = workspace / "source"
    source.write_bytes(b"old\n")
    target = workspace / destination
    if destination == "link":
        target.symlink_to(source.name)
    patch = _patch("*** Update File: source", f"*** Move to: {destination}", "@@", "-old", "+new")

    with pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": patch})

    assert str(error.value) == (
        "Error: Patch rejected before any change (1 problems):\n"
        f'- operation 1 (move {source}, patch line 2): cannot move "{source}" to itself'
    )
    assert source.read_bytes() == target.read_bytes() == b"old\n"
    assert target.is_symlink() == (destination == "link")


def test_registered_patch_moves_crlf_into_new_directory(workspace: Path) -> None:
    source = workspace / "a"
    destination = workspace / "new" / "sub" / "b"
    source.write_bytes(b"old\r\n")
    patch = _patch("*** Update File: a", "*** Move to: new/sub/b", "-old", "+new")

    result = file_tools.apply_patch_tool.execute({"input": patch})
    assert result == f"Success. Updated the following files:\nM {destination}"
    assert destination.read_bytes() == b"new\r\n"
    assert not source.exists()


def test_registered_patch_stops_before_update_and_delete_in_read_only_mode(workspace: Path) -> None:
    source = workspace / "a"
    source.write_bytes(b"old\n")
    patch = _patch("*** Add File: b", "+new", "*** Update File: a", "-old", "+new", "*** Delete File: a")
    policy = PathPolicy(cwd=workspace, sandbox_mode="read-only")
    with use_path_policy(policy), pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": patch})

    assert str(error.value) == (
        "Error: Patch rejected before any change (1 problems):\n"
        f"- operation 1 (add {workspace / 'b'}, patch line 2): [sandbox: file access denied under read-only mode]\n"
        "[sandbox: escalation available — retry this exact operation once with sandbox_permissions "
        "(the narrowest wider mode that suffices) + justification; the approval prompt asks the user]"
    )
    assert list(workspace.iterdir()) == [source]
    assert source.read_bytes() == b"old\n"


def test_registered_patch_keeps_add_after_move_destination_denied(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = workspace / "root"
    root.mkdir()
    source = root / "a"
    source.write_bytes(b"old\n")
    outside = workspace / "outside"
    # 两个目录都在系统临时目录里，移除本用例的临时目录授权。
    monkeypatch.setattr("vnag.policy._temporary_roots", lambda: ())
    patch = _patch("*** Add File: b", "+new", "*** Update File: a", f"*** Move to: {outside}", "@@", "-old", "+new")
    with use_path_policy(PathPolicy(cwd=root, sandbox_mode="workspace-write")):
        result = file_tools.apply_patch_tool.execute({"input": patch})

    assert result.startswith(
        f"Patch stopped after 1 of 2 operations.\nCompleted:\nA {root / 'b'}\nFailed:\n"
        f"- operation 2 (move {source} -> {outside}, patch line 4): [sandbox: file access denied under workspace-write mode]"
    )
    assert (root / "b").read_bytes() == b"new\n"
    assert source.read_bytes() == b"old\n"
    assert not outside.exists()


def test_patch_identifies_invalid_move_destination_before_resolving_target(workspace: Path) -> None:
    source = workspace / "source"
    source.write_bytes(b"old\n")
    patch = _patch(
        "*** Add File: first", "+new",
        "*** Update File: source", "*** Move to: ./bad\x00name", "@@", "-old", "+new",
        "*** Update File: missing", "@@", "-old", "+new",
    )
    with pytest.raises(ToolError) as error:
        file_tools.apply_patch_tool.execute({"input": patch})

    message = str(error.value)
    assert f'(move {source}, patch line 4): cannot resolve move destination "./bad name"' in message
    assert "operation 3" in message and "\x00" not in message
    assert source.read_bytes() == b"old\n" and not (workspace / "first").exists()
