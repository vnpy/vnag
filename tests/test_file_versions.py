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


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[dict[Path, str | None]]:
    batches: list[dict[Path, str | None]] = []
    monkeypatch.setattr(file_tools, "record_file_versions", batches.append)
    monkeypatch.setattr(file_tools.file_patch, "record_file_versions", batches.append)
    return batches


def _patch(*lines: str) -> str:
    return "\n".join(("*** Begin Patch", *lines, "*** End Patch"))


def _version_lines(result: str) -> list[str]:
    return [line for line in result.split("\n") if line.startswith("version: ")]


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


def test_read_records_only_complete_untruncated_pages(workspace: Path, recorded: list[dict[Path, str | None]]) -> None:
    target = workspace / "note"
    for data in (b"", b"... (line truncated to 2000 chars)", b"x" * 2000 + b"\r\nlast"):
        target.write_bytes(data)
        file_tools.read("./note", limit=2)
        assert recorded.pop() == {target: sha256(data).hexdigest()}

    file_tools.read("note", limit=1)
    file_tools.read("note", offset=2)
    target.write_bytes(b"x" * 2001)
    assert "End of file" in file_tools.read("note")
    target.write_bytes((b"x" * 1000 + b"\n") * 60)
    assert "Output capped" in file_tools.read("note")
    assert recorded == [{target: None}] * 4


@pytest.mark.parametrize("replace_all", [False, True])
def test_successful_write_and_edit_return_versions_for_follow_up(
    workspace: Path, replace_all: bool, recorded: list[dict[Path, str | None]],
) -> None:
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
    assert recorded == [{target: version}, {target: next_version}, {target: sha256(b"").hexdigest()}]


@pytest.mark.parametrize(
    ("data", "old_string", "new_string", "expected"),
    [
        (b"one\r\ntwo\r\nthree\r\n", "one\ntwo", "uno\ndos", b"uno\r\ndos\r\nthree\r\n"),
        (b"one\r\ntwo", "two", "2\n3", b"one\r\n2\r\n3"),
        (b"one\r\ntwo", "one\r\ntwo", "1\r\n2\n", b"1\r\n2\r\n"),
        (b"one\r\ntwo", "one", "1\r", b"1\r\ntwo"),
        (b"one\r\ntwo\r\n", "two\n", "2", b"one\r\n2"),
        (b"one\ntwo", "one\ntwo", "1\r\n2", b"1\r\n2"),
        (b"one\r\ntwo\nthree", "two\nthree", "2\n3", b"one\r\n2\n3"),
    ],
)
def test_edit_preserves_line_endings(
    workspace: Path, data: bytes, old_string: str, new_string: str, expected: bytes,
) -> None:
    target = workspace / "note"
    target.write_bytes(data)
    file_tools.edit("note", old_string, new_string, expected_version=sha256(data).hexdigest())
    assert target.read_bytes() == expected


def test_edit_crlf_counts_multiline_matches(workspace: Path) -> None:
    target = workspace / "note"
    data = b"one\r\ntwo\r\n" * 2
    target.write_bytes(data)
    version = sha256(data).hexdigest()
    with pytest.raises(ToolError, match="匹配了 2 处"):
        file_tools.edit("note", "one\ntwo", "1\n2", expected_version=version)
    assert target.read_bytes() == data

    result = file_tools.edit("note", "one\ntwo", "1\n2", expected_version=version, replace_all=True)
    assert "全部 2 处" in result
    assert target.read_bytes() == b"1\r\n2\r\n" * 2


@pytest.mark.parametrize(
    ("data", "old_string", "new_string", "message"),
    [
        (b"one\r\ntwo", "one\nmissing", "other", "未在文件"),
        (b"one\r\ntwo", "one\r\ntwo", "one\ntwo", "不能相同"),
        (b"one\r\ntwo", "one\ntwo", "one\r\ntwo", "不能相同"),
        (b"one\ntwo", "one\r\ntwo", "other", "未在文件"),
        (b"one\r\ntwo\nthree", "one\ntwo", "other", r"重新读取.*CRLF.*\\r\\n"),
        (b"one\r\ntwo\rthree", "one\ntwo", "other", "未在文件"),
    ],
)
def test_edit_rejects_missing_or_unchanged_text(
    workspace: Path, data: bytes, old_string: str, new_string: str, message: str,
) -> None:
    target = workspace / "note"
    target.write_bytes(data)
    with pytest.raises(ToolError, match=message):
        file_tools.edit("note", old_string, new_string, expected_version=sha256(data).hexdigest())
    assert target.read_bytes() == data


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
    for old in ("before", "before\n", "missing"):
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
    result = file_tools.apply_patch(_patch(*first, "*** Update File: ./note", version, *second))
    assert source.read_bytes() == b"final\n"
    assert _version_lines(result) == [f"version: {sha256(source.read_bytes()).hexdigest()}  note"]


def test_patch_only_fills_missing_versions_for_plain_updates(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[Path, str | None]],
) -> None:
    source = workspace / "note"
    source.write_bytes(b"old\n")
    baseline = {source: sha256(b"old\n").hexdigest()}
    monkeypatch.setattr(file_tools.file_patch, "observed_version", baseline.get)
    update = "*** Update File: ./note"
    hunk = ("@@", "-old", "+middle")
    for operation in (
        ("*** Delete File: note",),
        (update, "*** Move to: moved", *hunk),
        (update, "*** Expected Version: ", *hunk),
        (update, "*** Expected Version: invalid", *hunk),
        (update, "*** Expected Version: " + "0" * 64, *hunk),
    ):
        with pytest.raises(ToolError, match="版本.*重新读取"):
            file_tools.apply_patch(_patch(*operation))
        assert source.read_bytes() == b"old\n"
    assert not recorded

    file_tools.apply_patch(_patch(update, *hunk, "*** Update File: note", "@@", "-middle", "+final"))
    with pytest.raises(ToolError, match="版本.*重新读取"):
        file_tools.apply_patch(_patch(update, "@@", "-final", "+late"))
    assert source.read_bytes() == b"final\n"
    assert recorded == [{source: sha256(b"final\n").hexdigest()}]


def test_patch_versions_follow_final_paths_and_support_edit(
    workspace: Path, recorded: list[dict[Path, str | None]],
) -> None:
    created = file_tools.write("note", "旧\r\n")
    version = created.split("\n")[1].removeprefix("version: ")
    result = file_tools.apply_patch(_patch(
        "*** Update File: note", f"*** Expected Version: {version}", "@@", "-旧", "+新",
        "*** Add File: extra", "+one",
        "*** Update File: extra", "*** Move to: new name", "@@", "-one", "+two",
        "*** Add File: transient", "+temporary", "*** Delete File: transient",
    ))

    assert result.split("\n")[:6] == [
        "补丁应用成功，已更新以下文件:", "A extra", "A transient", "M note", "M new name", "D transient",
    ]
    assert not (workspace / "extra").exists()
    assert not (workspace / "transient").exists()
    assert (workspace / "new name").read_bytes() == b"two\n"
    assert (workspace / "note").read_bytes() == "新\r\n".encode()
    lines = _version_lines(result)
    assert lines == [
        f"version: {sha256('新\r\n'.encode()).hexdigest()}  note",
        f"version: {sha256(b'two\n').hexdigest()}  new name",
    ]
    assert recorded == [
        {workspace / "note": version},
        {
            workspace / "note": sha256("新\r\n".encode()).hexdigest(),
            workspace / "new name": sha256(b"two\n").hexdigest(),
            workspace / "extra": None,
            workspace / "transient": None,
        },
    ]

    next_version = lines[0].split(" ", 2)[1]
    file_tools.edit("note", "新", "最终", expected_version=next_version)
    assert (workspace / "note").read_bytes() == "最终\r\n".encode()


def test_patch_returns_version_of_its_own_publication(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = workspace / "note"
    target.write_bytes(b"old\n")
    version = sha256(target.read_bytes()).hexdigest()
    replace = os.replace

    def replace_then_modify(source: Path, destination: Path) -> None:
        replace(source, destination)
        assert destination.read_bytes() == b"ours\n"
        destination.write_bytes(b"theirs\n")

    with monkeypatch.context() as context:
        context.setattr(os, "replace", replace_then_modify)
        result = file_tools.apply_patch(_patch(
            "*** Update File: note", f"*** Expected Version: {version}", "@@", "-old", "+ours",
        ))

    published = sha256(b"ours\n").hexdigest()
    assert _version_lines(result) == [f"version: {published}  note"]
    with pytest.raises(ToolError, match="版本.*重新读取"):
        file_tools.write("note", "late", expected_version=published)
    assert target.read_bytes() == b"theirs\n"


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
    workspace: Path, monkeypatch: pytest.MonkeyPatch, action: str, recorded: list[dict[Path, str | None]],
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
    affected = {dest}
    if action != "write":
        affected.add(workspace / "staged")
    if action == "move":
        affected.add(source)
    assert recorded == [dict.fromkeys(affected)]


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


def test_patch_new_files_have_no_baseline_version(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = {workspace / "moved": sha256(b"previous").hexdigest()}
    monkeypatch.setattr(file_tools.file_patch, "observed_version", baseline.get)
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
