from hashlib import sha256
import os
from pathlib import Path

import pytest

from vnag.object import ToolError
from vnag.tools import file_tools


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _patch(*lines: str) -> str:
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


@pytest.mark.parametrize("data", [b"", b"\n", b"\r\n", b"\xef\xbb\xbftext\r\n", ("a" * 65_535 + "汉\nend").encode()])
def test_read_version_covers_original_bytes(workspace: Path, data: bytes) -> None:
    target = workspace / "note"
    target.write_bytes(data)
    expected = f"version: {sha256(data).hexdigest()}"
    assert file_tools.read("note", limit=1).split("\n")[1] == expected
    if data.endswith(b"end"):
        assert file_tools.read("note", offset=2).split("\n")[1] == expected
    file_tools.write("note", "ok", expected_version=sha256(data).hexdigest())
    assert target.read_bytes() == b"ok"


@pytest.mark.parametrize("replace_all", [False, True])
def test_successful_write_and_edit_return_versions_for_follow_up(workspace: Path, replace_all: bool) -> None:
    target = workspace / "note"
    count = 2 if replace_all else 1
    original = "\ufeff" + "旧\r\n" * count
    created = file_tools.write("note", original)
    assert target.read_bytes() == original.encode()
    assert created.split("\n")[-1] == f"version: {sha256(original.encode()).hexdigest()}"
    assert created.startswith("成功将内容写入")
    version = created.rsplit("version: ", 1)[1]

    changed = file_tools.edit("note", "旧", "新", expected_version=version, replace_all=replace_all)
    expected_content = ("\ufeff" + "新\r\n" * count).encode()
    assert target.read_bytes() == expected_content
    assert changed.split("\n")[-1] == f"version: {sha256(expected_content).hexdigest()}"
    assert f"{count} 处匹配" in changed.split("\n")[0]
    next_version = changed.rsplit("version: ", 1)[1]

    with pytest.raises(ToolError, match="版本.*重新读取") as error:
        file_tools.write("note", "late", expected_version=version)
    assert next_version not in str(error.value)
    assert target.read_bytes() == expected_content

    overwritten = file_tools.write("note", "", expected_version=next_version)
    assert overwritten.split("\n")[-1] == f"version: {sha256(b'').hexdigest()}"
    assert target.read_bytes() == b""


def test_write_returns_version_of_its_own_publication(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = (workspace / "note").resolve()
    link = os.link

    def publish_then_modify(temporary: Path, destination: Path) -> None:
        link(temporary, destination)
        if destination == target:
            assert destination.read_bytes() == b"ours"
            destination.write_bytes(b"theirs")

    monkeypatch.setattr(os, "link", publish_then_modify)
    result = file_tools.write("note", "ours")
    assert result.split("\n")[-1] == f"version: {sha256(b'ours').hexdigest()}"
    assert target.read_bytes() == b"theirs"


def test_reject_legacy_overwrite_and_unversioned_edit(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"before\n")
    with pytest.raises(ToolError, match="expected_version"):
        file_tools.write_tool.execute({"path": "note", "content": "late"})
    with pytest.raises(ToolError, match="expected_version"):
        file_tools.edit_tool.execute({"path": "note", "old_string": "before", "new_string": "late"})
    with pytest.raises(ToolError, match="重新读取"):
        file_tools.write("absent", "late", expected_version=sha256(b"").hexdigest())
    assert not (workspace / "absent").exists()
    assert target.read_bytes() == b"before\n"


@pytest.mark.parametrize("version", ["", "invalid", "0" * 64, sha256(b"before\n").hexdigest()])
def test_stale_content_precedes_replace_all_and_matching(workspace: Path, version: str) -> None:
    target = workspace / "note"
    target.write_bytes(b"before\r\n")
    with pytest.raises(ToolError, match="版本.*重新读取"):
        file_tools.write("note", "late", expected_version=version)
    for old in ("before", "missing"):
        with pytest.raises(ToolError, match="版本.*重新读取"):
            file_tools.edit("note", old, "late", expected_version=version, replace_all=True)
    assert target.read_bytes() == b"before\r\n"


@pytest.mark.parametrize("operation", ["update", "append", "move", "delete"])
@pytest.mark.parametrize("version", [None, "0" * 64])
def test_patch_version_conflict_aborts_entire_batch(workspace: Path, operation: str, version: str | None) -> None:
    source = workspace / "note"
    source.write_bytes(b"before\n")
    kind = "Delete" if operation == "delete" else "Update"
    lines = ["*** Add File: other", "+new", f"*** {kind} File: note"]
    if version is not None:
        lines.append(f"*** Expected Version: {version}")
    if operation == "move":
        lines.append("*** Move to: dest")
    if operation != "delete":
        lines.extend(["@@ before", "+end"] if operation == "append" else ["@@", "-before", "+after"])
    with pytest.raises(ToolError, match="重新读取"):
        file_tools.apply_patch(_patch(*lines))
    assert source.read_bytes() == b"before\n"
    assert list(workspace.iterdir()) == [source]


def test_patch_reuses_original_version_and_simulates_in_order(workspace: Path) -> None:
    source = workspace / "note"
    source.write_bytes(b"initial\n")
    version = "*** Expected Version: " + sha256(source.read_bytes()).hexdigest()
    first = ("*** Update File: note", version, "@@", "-initial", "+middle")
    second = ("@@", "-middle", "+final")
    for wrong in [(), ("*** Expected Version: " + sha256(b"middle\n").hexdigest(),), (version, version)]:
        with pytest.raises(ToolError):
            file_tools.apply_patch(_patch(*first, "*** Update File: ./note", *wrong, *second))
        assert source.read_bytes() == b"initial\n"
    file_tools.apply_patch(_patch(*first, "*** Update File: ./note", version, *second))
    assert source.read_bytes() == b"final\n"


def test_patch_no_recreation_or_move_to_vacated_path(workspace: Path) -> None:
    version = "*** Expected Version: " + sha256(b"old\n").hexdigest()
    for name in ("source", "other"):
        (workspace / name).write_bytes(b"old\n")
    for change in (
        ("*** Add File: ./source", "+new"),
        ("*** Update File: other", version, "*** Move to: source", "@@", "-old", "+new"),
    ):
        with pytest.raises(ToolError):
            file_tools.apply_patch(_patch("*** Delete File: source", version, *change))
        assert (workspace / "source").read_bytes() == (workspace / "other").read_bytes() == b"old\n"


@pytest.mark.parametrize("action", ["write", "add", "move"])
def test_publish_never_overwrites_a_late_creator(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    source = workspace / "source"
    source.write_bytes(b"initial\n")
    version = "*** Expected Version: " + sha256(source.read_bytes()).hexdigest()
    dest = workspace / "dest"
    link = os.link

    def publish(temporary: Path, target: Path) -> None:
        if target == dest:
            assert temporary.read_bytes() == b"ours\n"
            dest.write_bytes(b"theirs\n")
        link(temporary, target)

    monkeypatch.setattr(os, "link", publish)
    with pytest.raises(ToolError, match="dest"):
        if action == "write":
            file_tools.write("dest", "ours\n")
        else:
            change = ("*** Add File: dest", "+ours") if action == "add" else (
                "*** Update File: source", version, "*** Move to: dest", "@@", "-initial", "+ours",
            )
            file_tools.apply_patch(_patch("*** Add File: staged", "+previous", *change))
    assert source.read_bytes() == b"initial\n"
    assert dest.read_bytes() == b"theirs\n"
    assert set(workspace.iterdir()) == {source, dest}


def test_no_overwrite_fallback_without_hard_links(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(source: Path, target: Path) -> None:
        raise OSError("no hard links")

    monkeypatch.setattr(os, "link", unsupported)
    with pytest.raises(ToolError, match="no hard links"):
        file_tools.write("new", "text")
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("patch", [False, True])
def test_link_cleanup_failure_preserves_publication_status(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, patch: bool,
) -> None:
    target = workspace / "dest"
    unlink = Path.unlink

    def refuse_cleanup(path: Path, *, missing_ok: bool = False) -> None:
        if path.suffix == ".tmp":
            assert target.read_bytes() == b"text\n"
            raise OSError("无法删除临时链接")
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as context:
        context.setattr(Path, "unlink", refuse_cleanup)
        with pytest.raises(ToolError, match="回滚.*无法删除临时链接" if patch else "已创建.*无法删除临时链接"):
            if patch:
                file_tools.apply_patch(_patch("*** Add File: dest", "+text"))
            else:
                file_tools.write("dest", "text\n")

    if patch:
        assert not target.exists()
    else:
        assert target.read_bytes() == b"text\n"
    [temporary] = workspace.glob(".dest.*.tmp")
    assert temporary.read_bytes() == b"text\n"


def test_patch_new_files_have_no_baseline_version(workspace: Path) -> None:
    file_tools.apply_patch(_patch(
        "*** Add File: created", "+one",
        "*** Update File: created", "*** Move to: moved", "@@", "-one", "+two",
        "*** Update File: moved", "@@", "-two", "+three",
    ))
    assert (workspace / "moved").read_bytes() == b"three\n"
    assert not (workspace / "created").exists()
    with pytest.raises(ToolError, match="版本"):
        file_tools.apply_patch(_patch("*** Add File: other", "*** Expected Version: " + "0" * 64, "+x"))
    assert not (workspace / "other").exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows 不允许文件名带换行")
def test_version_line_cannot_be_displaced_by_path(workspace: Path) -> None:
    name = "first\rsecond\nthird"
    created = file_tools.write(name, "content")
    version = sha256(b"content").hexdigest()
    assert created.splitlines()[1:] == [f"version: {version}"]
    assert file_tools.read(name).splitlines()[1] == f"version: {version}"
    changed = file_tools.edit(name, "content", "updated", expected_version=version)
    assert changed.splitlines()[1:] == [f"version: {sha256(b'updated').hexdigest()}"]
    assert (workspace / name).read_bytes() == b"updated"


@pytest.mark.parametrize(
    ("hunk", "message"),
    [
        ([], "至少需要一个 hunk"),
        (["@@", "@@", "+new"], "hunk 不能为空"),
        (["@@", "*** End of File"], "hunk 不能为空"),
        (["@@", "unmarked"], "预期上下文"),
        (["@@", "-tail", "*** End of File", "+late"], "后预期为 '@@'"),
        (["@@ missing", "+new"], "未定位到上下文"),
        (["@@", "-head", "-tail", "-extra"], "hunk 匹配失败"),
        (["@@", "-tail", "+new", "@@", "-head", "*** End of File"], "hunk 匹配失败"),
    ],
)
def test_invalid_hunk_aborts_earlier_add(workspace: Path, hunk: list[str], message: str) -> None:
    target = workspace / "existing"
    target.write_bytes(b"head\r\ntail")
    version = sha256(target.read_bytes()).hexdigest()
    patch = _patch(
        "*** Add File: other", "+new", "*** Update File: existing",
        f"*** Expected Version: {version}", *hunk,
    )
    with pytest.raises(ToolError, match=message):
        file_tools.apply_patch(patch)
    assert list(workspace.iterdir()) == [target]
    assert target.read_bytes() == b"head\r\ntail"


@pytest.mark.parametrize(("first", "second"), [("file", "file/child"), ("file/child", "file")])
def test_patch_rejects_file_directory_conflict_before_creating_paths(
    workspace: Path, first: str, second: str,
) -> None:
    patch = _patch(f"*** Add File: {first}", "+one", f"*** Add File: {second}", "+two")
    with pytest.raises(ToolError, match="操作 2 .*结构冲突"):
        file_tools.apply_patch(patch)
    assert not list(workspace.iterdir())


def test_patch_eof_anchors_last_duplicate_and_preserves_line_endings(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\r\nmiddle\r\nold")
    version = sha256(target.read_bytes()).hexdigest()
    patch = _patch(
        "*** Update File: note", f"*** Expected Version: {version}",
        "-old", "+new", "*** End of File", "", "@@", "+added",
    )
    file_tools.apply_patch(patch)
    assert target.read_bytes() == b"old\r\nmiddle\r\nnew\r\nadded"


def test_patch_tolerates_trailing_empty_context_but_never_drops_a_deletion(workspace: Path) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    version = sha256(target.read_bytes()).hexdigest()
    lines = ("*** Update File: note", f"*** Expected Version: {version}", "@@", "-old", "+new")
    with pytest.raises(ToolError, match="hunk 匹配失败"):
        file_tools.apply_patch(_patch(*lines, "-"))
    assert target.read_bytes() == b"old\n"
    file_tools.apply_patch(_patch(*lines, " "))
    assert target.read_bytes() == b"new\n"


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ("", "第 1 行.*Begin Patch"),
        ("\n<<EOF\n*** Bad\n*** Add File: file\n*** End Patch\nEOF", "第 3 行.*Begin Patch"),
        ("*** Begin Patch\n*** Add File: file\n+partial", "第 3 行.*End Patch"),
        (_patch("+orphan"), "第 2 行.*预期 Add/Delete/Update"),
        (_patch("*** Add File: file", "unmarked"), "第 3 行.*新增文件行"),
    ],
)
def test_patch_reports_original_syntax_error_line(workspace: Path, patch: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        file_tools.apply_patch(patch)
    assert not list(workspace.iterdir())
