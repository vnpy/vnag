from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import errno
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from threading import Event
import tracemalloc
from typing import Any, BinaryIO, cast
from unittest.mock import Mock
from uuid import UUID

import pytest

from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import ToolContext, use_tool_context
from vnag.local import LocalTool
from vnag.object import Delta, Profile, ToolCall, ToolError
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


@pytest.mark.parametrize("path", ["   ", "\ufeff", " \ufeff\t"])
def test_registered_text_tools_reject_blank_paths(allowed_root: Path, path: str) -> None:
    options = (
        (file_tools.read_tool, {}),
        (file_tools.write_tool, {"content": "new"}),
        (file_tools.edit_tool, {"old_string": "old", "new_string": "new"}),
    )
    for tool, arguments in options:
        with pytest.raises(ToolError) as error:
            tool.execute({"file_path": path, **arguments})
        assert str(error.value) == "Error: invalid arguments: file_path must be a non-empty string"
    assert not list(allowed_root.iterdir())


def test_registered_text_tools_accept_next_line_as_filename(allowed_root: Path) -> None:
    # U+0085 在 ECMAScript 中不属于可去除的空白，文件名应原样保留。
    name = "\u0085"
    file_tools.write_tool.execute({"file_path": name, "content": "old"})
    assert "1: old" in file_tools.read_tool.execute({"file_path": name})
    file_tools.edit_tool.execute({"file_path": name, "old_string": "old", "new_string": "new"})
    assert (allowed_root / name).read_bytes() == b"new"


def test_registered_file_validation_precedes_escalation(tmp_path: Path, allowed_root: Path) -> None:
    target = allowed_root / "note.txt"
    target.write_bytes(b"old")
    permission = {"sandbox_permissions": "workspace-write", "justification": "Update note.txt."}
    calls = [
        ToolCall(
            id="empty", name="edit",
            arguments={"file_path": target.name, "old_string": "", "new_string": "new", **permission},
        ),
        ToolCall(
            id="same", name="edit",
            arguments={"file_path": target.name, "old_string": "old", "new_string": "old", **permission},
        ),
    ]
    for tool_name, arguments in (
        ("write", {"file_path": "new.txt", "content": "new"}),
        ("edit", {"file_path": target.name, "old_string": "old", "new_string": "new"}),
    ):
        for reason in ({}, {"justification": ""}, {"justification": " \t\n"}):
            calls.append(ToolCall(
                id=f"call-{len(calls)}", name=tool_name,
                arguments={**arguments, "sandbox_permissions": "workspace-write", **reason},
            ))
    gateway = Mock(spec=BaseGateway)
    gateway.get_model_info.return_value = None
    gateway.list_models.return_value = []
    gateway.stream.side_effect = [
        iter([Delta(id="first", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)]),
        iter([Delta(id="last", content="完成", finish_reason=FinishReason.STOP)]),
    ]
    approve = Mock(return_value=True)
    home = tmp_path / "home"
    policy = PathPolicy(cwd=allowed_root, home_dir=home, sandbox_mode="read-only")
    with closing(AgentEngine(gateway, gateway_name="Offline", home_dir=home, path_policy=policy)) as engine:
        engine.init()
        agent = engine.create_agent(Profile(name="文件修改", prompt="测试", tools=["write", "edit"]), save=False)
        agent.set_model("offline")
        agent.approve_file_escalation = approve
        agent.invoke("编辑")

    approve.assert_not_called()
    results = gateway.stream.call_args.args[0].messages[-1].tool_results
    assert [result.content for result in results if result.is_error] == [
        "Error: invalid arguments: old_string must be a non-empty string",
        "Error: invalid arguments: old_string and new_string must differ",
        "Error: invalid escalation: sandbox_permissions requires a justification",
        "Error: invalid justification: expected a non-empty sentence",
        "Error: invalid justification: expected a non-empty sentence",
        "Error: invalid escalation: sandbox_permissions requires a justification",
        "Error: invalid justification: expected a non-empty sentence",
        "Error: invalid justification: expected a non-empty sentence",
    ]
    assert target.read_bytes() == b"old"
    assert not (allowed_root / "new.txt").exists()


@pytest.mark.parametrize(
    ("data", "paging", "body"),
    [
        (b"hello\nworld", {}, "1: hello\n2: world\n\n(End of file - total 2 lines)"),
        (b"hello\nworld\n", {}, "1: hello\n2: world\n\n(End of file - total 2 lines)"),
        (b"hello\r\nworld\r\n", {}, "1: hello\n2: world\n\n(End of file - total 2 lines)"),
        (b"", {}, "(End of file - total 0 lines)"),
        (b"one\ntwo\nthree", {}, "1: one\n2: two\n3: three\n\n(End of file - total 3 lines)"),
        (b"one\ntwo\nthree", {"offset": 2, "limit": 1},
         "2: two\n\n(Showing lines 2-2 of 3. Use offset=3 to continue.)"),
        (b"one\ntwo\nthree\nfour", {"offset": 2, "limit": 2},
         "2: two\n3: three\n\n(Showing lines 2-3 of 4. Use offset=4 to continue.)"),
    ],
)
def test_registered_read_renders_complete_window(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, data: bytes, paging: dict[str, int], body: str,
) -> None:
    monkeypatch.setattr(file_tools, "_READ_CHUNK_BYTES", 3)
    target = allowed_root / "note.txt"
    target.write_bytes(data)
    result = file_tools.read_tool.execute({"file_path": target.name, **paging})
    assert result == f"<path>{target}</path>\n<type>file</type>\n<content>\n{body}\n</content>"


@pytest.mark.parametrize(("field", "value"), [("offset", 0), ("offset", 1.5), ("limit", 0), ("limit", -3)])
def test_registered_read_rejects_invalid_paging(allowed_root: Path, field: str, value: float) -> None:
    with pytest.raises(ToolError) as error:
        file_tools.read_tool.execute({"file_path": "missing.txt", field: value})
    assert str(error.value) == f"Error: invalid arguments: {field} must be a positive integer"


def test_registered_read_reports_default_byte_and_line_caps(allowed_root: Path) -> None:
    target = allowed_root / "large.txt"
    prefix = "z" * 2000
    read = file_tools.read_tool
    target.write_bytes((prefix + "z" * (64 * 1024)).encode())
    assert read.execute({"file_path": target.name}).endswith(
        f"1: {prefix}... (line truncated to 2000 chars)\n\n(End of file - total 1 lines)\n</content>"
    )

    line = "y" * 100
    target.write_bytes("\n".join([line] * 2000).encode())
    assert read.execute({"file_path": target.name}).endswith(
        f"506: {line}\n\n(Output capped. Showing lines 1-506. Use offset=507 to continue.)\n</content>"
    )
    resume = read.execute({"file_path": target.name, "offset": 2000})
    assert f"2000: {line}\n\n(End of file - total 2000 lines)" in resume
    with pytest.raises(ToolError, match=r'offset 2001 is out of range.*\(2000 lines\)'):
        read.execute({"file_path": target.name, "offset": 2001})


def test_registered_read_validates_utf8_across_chunks(allowed_root: Path) -> None:
    target = allowed_root / "split.txt"
    prefix = b"x\n" * (file_tools._READ_CHUNK_BYTES // 2 - 1) + b"\n"
    line = file_tools._READ_CHUNK_BYTES // 2 + 1
    args = {"file_path": target.name, "offset": line, "limit": 1}
    for character in ("é", "€", "😀"):
        target.write_bytes(prefix + f"{character}\ufefflater".encode())
        result = file_tools.read_tool.execute(args)
        assert result == (
            f"<path>{target}</path>\n<type>file</type>\n<content>\n"
            f"{line}: {character}\ufefflater\n\n(End of file - total {line} lines)\n</content>"
        )
    for tail in (b"\xe2A", b"\xc3"):
        target.write_bytes(prefix + tail)
        with pytest.raises(ToolError) as error:
            file_tools.read_tool.execute(args)
        assert str(error.value) == f'Error: cannot read "{target}": invalid UTF-8 text'


def test_registered_read_preserves_interior_bom_when_initial_bom_crosses_chunks(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(file_tools, "_READ_CHUNK_BYTES", 1)
    target = allowed_root / "bom.txt"
    target.write_bytes("\ufeff€\n\ufeff😀\n".encode())
    assert file_tools.read_tool.execute({"file_path": target.name}) == (
        f"<path>{target}</path>\n<type>file</type>\n<content>\n"
        "1: €\n2: \ufeff😀\n\n(End of file - total 2 lines)\n</content>"
    )


@pytest.mark.parametrize(
    ("file_type", "diagnostic"),
    [("missing", "not found"), ("directory", "not a regular file"),
     ("binary", "binary file"), ("invalid_utf8", "invalid UTF-8 text")],
)
def test_registered_read_reports_file_errors(allowed_root: Path, file_type: str, diagnostic: str) -> None:
    target = allowed_root / "note.txt"
    if file_type == "directory":
        target.mkdir()
    if file_type in {"binary", "invalid_utf8"}:
        target.write_bytes(b"h\x00i" if file_type == "binary" else b"h\xffi")
    with pytest.raises(ToolError) as error:
        file_tools.read_tool.execute({"file_path": target.name})
    assert str(error.value) == f'Error: cannot read "{target}": {diagnostic}'


def test_registered_edit_reports_literal_match_results(allowed_root: Path) -> None:
    target = allowed_root / "note.txt"
    target.write_bytes(b"one\r\ntwo\r\na a a")
    assert "2: two" in file_tools.read_tool.execute({"file_path": target.name})
    edit = file_tools.edit_tool
    args = {"file_path": target.name, "new_string": "b"}
    for old_string, reason in (
        ("missing", f'old_string was not found in "{target}"'),
        ("a", f'old_string matched 3 times in "{target}"; provide a more specific old_string or set replace_all to true'),
    ):
        with pytest.raises(ToolError) as error:
            edit.execute({**args, "old_string": old_string})
        assert str(error.value) == f"Error: {reason}"
        assert target.read_bytes() == b"one\r\ntwo\r\na a a"

    assert edit.execute({**args, "old_string": "one\r\ntwo", "new_string": "one\nTWO"}) == (
        f"The file {target} has been updated successfully."
    )
    assert target.read_bytes() == b"one\r\nTWO\r\na a a"
    assert edit.execute({**args, "old_string": "a", "replace_all": True}) == (
        f"The file {target} has been updated. All occurrences were successfully replaced."
    )
    assert target.read_bytes() == b"one\r\nTWO\r\nb b b"


def test_registered_write_cleans_staging_when_target_becomes_directory(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = allowed_root / "occupied"
    replace = os.replace

    def occupy_then_replace(source: str, destination: Path) -> None:
        destination.mkdir()
        replace(source, destination)

    monkeypatch.setattr(os, "replace", occupy_then_replace)
    with pytest.raises(ToolError, match="cannot write"):
        file_tools.write_tool.execute({"file_path": target.name, "content": "new"})
    assert target.is_dir()
    assert list(allowed_root.iterdir()) == [target]


def test_registered_file_calls_follow_bound_workspace(tmp_path: Path, allowed_root: Path) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (allowed_root / "note.txt").write_bytes(b"default")
    target = session_dir / "note.txt"
    target.write_bytes(b"session")
    policy = PathPolicy(cwd=session_dir, home_dir=tmp_path / "home")

    with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline", home_dir=tmp_path / "home")) as engine:
        for tool in (file_tools.read_tool, file_tools.write_tool, file_tools.edit_tool):
            engine.register_tool(tool)
            assert engine.is_tool_concurrency_safe(tool.name) == (tool.name == "read")
        read = ToolCall(id="read", name="read", arguments={"file_path": "note.txt"})
        write = ToolCall(id="write", name="write", arguments={"file_path": "new.txt", "content": "hi"})
        edit = ToolCall(id="edit", name="edit", arguments={
            "file_path": "note.txt", "old_string": "session", "new_string": "edited",
        })
        assert "1: default" in engine.execute_tool(read).content
        current = engine.execute_tool(read, path_policy=policy)
        assert not current.is_error and f"<path>{target}</path>" in current.content and "1: session" in current.content
        with use_tool_context(ToolContext(engine, policy, Event().is_set)):
            assert not engine.execute_tool(write, path_policy=policy).is_error
        assert not engine.execute_tool(edit, path_policy=policy).is_error
        assert "1: default" in engine.execute_tool(read).content

    assert target.read_bytes() == b"edited"
    assert (session_dir / "new.txt").read_bytes() == b"hi"
    assert (allowed_root / "note.txt").read_bytes() == b"default"
    assert not (allowed_root / "new.txt").exists()


def test_write_creates_overwrites_utf8_and_rejects_directory(allowed_root: Path) -> None:
    assert "Created file" in file_tools.write("nested/note.txt", "ascii-only\n")
    assert "1: ascii-only" in file_tools.read("nested/note.txt")

    # 覆盖写入包含中文的 UTF-8 文本不因旧文件纯 ASCII 报错
    assert "Updated file" in file_tools.write("nested/note.txt", "中文内容\n第二行\n")
    assert "1: 中文内容\n2: 第二行" in file_tools.read("nested/note.txt")

    (allowed_root / "a_dir").mkdir()
    with pytest.raises(ToolError, match="not a regular file"):
        file_tools.write("a_dir", "cannot overwrite dir")


def test_edit_rejects_a_directory_without_touching_its_contents(allowed_root: Path) -> None:
    directory = allowed_root / "directory"
    directory.mkdir()
    child = directory / "keep.txt"
    child.write_bytes(b"before")

    with pytest.raises(ToolError, match="not a regular file"):
        file_tools.edit_tool.execute({"file_path": directory.name, "old_string": "before", "new_string": "after"})

    assert directory.is_dir()
    assert child.read_bytes() == b"before"


@pytest.mark.parametrize("operation", ["read", "edit"])
def test_file_tools_report_unreadable_content_without_exposing_raw_errno(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    target = allowed_root / "locked.txt"
    target.write_bytes(b"old\n")
    arguments = {"file_path": target.name}
    tool = file_tools.read_tool if operation == "read" else file_tools.edit_tool
    if operation == "edit":
        arguments.update(old_string="old", new_string="new")
    denied = Mock(side_effect=PermissionError(errno.EACCES, "Permission denied", str(target)))

    with monkeypatch.context() as mock, pytest.raises(ToolError) as error:
        mock.setattr(Path, "open", denied)
        tool.execute(arguments)

    denied.assert_called_once()
    assert str(error.value) == f'Error: cannot {operation} "{target}": permission denied'
    assert target.read_bytes() == b"old\n"


@requires_directory_permissions
@pytest.mark.parametrize("operation", ["read", "edit"])
def test_registered_read_reports_filesystem_permission_denial(allowed_root: Path, operation: str) -> None:
    target = allowed_root / "locked.txt"
    target.write_bytes(b"private")
    target.chmod(0)
    tool = file_tools.read_tool if operation == "read" else file_tools.edit_tool
    arguments = {"file_path": target.name}
    if operation == "edit":
        arguments.update(old_string="private", new_string="edited")
    try:
        with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline")) as engine:
            engine.register_tool(tool)
            result = engine.execute_tool(
                ToolCall(id=operation, name=operation, arguments=arguments)
            )
        assert result.is_error
        assert result.content == f'Error: cannot {operation} "{target}": permission denied'
    finally:
        target.chmod(0o600)
    assert target.read_bytes() == b"private"


@pytest.mark.skipif(os.name == "nt", reason="Windows 创建符号链接需要额外权限")
def test_registered_read_reports_symlink_loop_as_tool_error(allowed_root: Path) -> None:
    target = allowed_root / "loop"
    target.symlink_to(target)

    policy = PathPolicy(cwd=allowed_root)
    with pytest.raises(ToolError, match="symbolic link loop"):
        file_tools.ensure_regular_file(target, str(target), operation="read")
    with pytest.raises(ToolError, match="symbolic link loop"):
        policy.resolve_file(target, "read")
    with pytest.raises(ToolError, match="symbolic link loop"):
        file_tools.read(target.name)
    with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline")) as engine:
        engine.register_tool(file_tools.read_tool)
        result = engine.execute_tool(ToolCall(id="read", name="read", arguments={"file_path": target.name}))

    assert result.is_error
    assert result.content == f'Error: cannot resolve "{target}": symbolic link loop'


def test_file_home_prefix_only_expands_the_leading_segment(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = allowed_root.parent / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    (home / "note.txt").write_bytes(b"home note")
    for relative in ("~user/x.txt", "a/~/b.txt"):
        path = allowed_root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(b"workspace note")
        assert f"<path>{path}</path>" in file_tools.read(relative)

    policy = PathPolicy(cwd=allowed_root)
    assert policy.resolve_file("~", "read") == home
    assert stat.S_ISREG(policy.resolve_file("~/note.txt", "read").lstat().st_mode)
    assert f"<path>{home / 'note.txt'}</path>" in file_tools.read("~/note.txt")
    assert "1: home note" in file_tools.read("~/note.txt")


@pytest.mark.skipif(os.name == "nt", reason="POSIX 反斜杠字面量及符号链接遍历")
def test_file_posix_home_prefix_retains_physical_traversal(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = allowed_root.parent / "home"
    physical = home / "real"
    nested = physical / "sub"
    nested.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    (physical / "note.txt").write_bytes(b"beside link target")
    (home / "link").symlink_to(nested, target_is_directory=True)
    literal = allowed_root / r"~\note.txt"
    literal.write_bytes(b"literal")

    assert f"<path>{literal}</path>" in file_tools.read(literal.name)
    output = file_tools.read("~/link/../note.txt")
    assert f"<path>{physical / 'note.txt'}</path>" in output
    assert "1: beside link target" in output


@pytest.mark.parametrize("operation", ["read", "edit"])
@pytest.mark.parametrize("cancel_after", [None, "metadata", "chunk"])
def test_registered_read_and_edit_observe_cancellation_during_stream(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, operation: str, cancel_after: str | None,
) -> None:
    target = allowed_root / "note"
    original = b"one\ntwo\n" + b"next\n" * (64 * 1024)
    target.write_bytes(original)
    cancelled = Event()
    original_open = Path.open
    stat_module = file_tools if operation == "read" else file_patch
    original_stat = stat_module.ensure_regular_file
    opened: list[BinaryIO] = []

    def stat_then_cancel(path: Path, display_path: str, *, operation: str) -> os.stat_result:
        metadata = original_stat(path, display_path, operation=operation)
        if cancel_after == "metadata":
            cancelled.set()
        return metadata

    def open_observed(path: Path, mode: str) -> BinaryIO:
        stream = cast(BinaryIO, original_open(path, mode))
        opened.append(stream)
        if cancel_after == "chunk":
            read = stream.read

            def read_then_cancel(size: int) -> bytes:
                assert not cancelled.is_set(), "取消后不应继续读取下一块"
                chunk = read(size)
                assert chunk and stream.tell() < target.stat().st_size
                cancelled.set()
                return chunk

            monkeypatch.setattr(stream, "read", read_then_cancel)
        return stream

    tool = file_tools.read_tool if operation == "read" else file_tools.edit_tool
    arguments = {"file_path": target.name, "limit": 2} if operation == "read" else {
        "file_path": target.name, "old_string": "one", "new_string": "1",
    }
    with monkeypatch.context() as mock, use_tool_context(ToolContext(Mock(spec=AgentEngine), None, cancelled.is_set)):
        mock.setattr(stat_module, "ensure_regular_file", stat_then_cancel)
        mock.setattr(Path, "open", open_observed)
        if cancel_after:
            with pytest.raises(ToolError, match=f"^Error: {operation} aborted$"):
                tool.execute(arguments)
        else:
            expected = "1: one\n2: two\n" if operation == "read" else "updated successfully"
            assert expected in str(tool.execute(arguments))

    assert len(opened) == (0 if cancel_after == "metadata" else 1)
    assert all(stream.closed for stream in opened)
    contents = original.replace(b"one", b"1", 1) if operation == "edit" and not cancel_after else original
    assert target.read_bytes() == contents


def test_read_reports_file_replaced_by_directory_after_metadata(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = allowed_root / "swap"
    target.write_bytes(b"bytes")
    original_stat = file_tools.ensure_regular_file

    def stat_then_swap(path: Path, display_path: str, *, operation: str) -> os.stat_result:
        metadata = original_stat(path, display_path, operation=operation)
        path.unlink()
        path.mkdir()
        return metadata

    monkeypatch.setattr(file_tools, "ensure_regular_file", stat_then_swap)
    with pytest.raises(ToolError) as error:
        file_tools.read_tool.execute({"file_path": target.name})
    assert str(error.value) == f'Error: cannot read "{target}": not a regular file'
    assert target.is_dir()


@pytest.mark.parametrize("operation", ["read", "edit"])
def test_registered_file_tools_report_file_removed_after_metadata(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    target = allowed_root / "swap"
    target.write_bytes(b"bytes")
    stat_module = file_tools if operation == "read" else file_patch
    original_stat = stat_module.ensure_regular_file

    def stat_then_remove(path: Path, display_path: str, *, operation: str) -> os.stat_result:
        metadata = original_stat(path, display_path, operation=operation)
        path.unlink()
        return metadata

    monkeypatch.setattr(stat_module, "ensure_regular_file", stat_then_remove)
    tool = file_tools.read_tool if operation == "read" else file_tools.edit_tool
    arguments = {"file_path": target.name}
    if operation == "edit":
        arguments.update(old_string="bytes", new_string="new")
    with pytest.raises(ToolError) as error:
        tool.execute(arguments)
    assert str(error.value) == f'Error: cannot {operation} "{target}": not found'
    assert not target.exists()


@pytest.mark.parametrize(
    ("line", "line_length"),
    [("a", 200), ("中", 200), ("d", 14_000), ("e", 5000)],
)
def test_read_large_file_retains_only_the_requested_lines(
    allowed_root: Path, line: str, line_length: int,
) -> None:
    line *= line_length
    row = (line + "\r\n").encode()
    input_bytes = 32 * 1024 * 1024
    chunk = row * max(1, 64 * 1024 // len(row))
    with (allowed_root / "large").open("wb") as stream:
        for _ in range(input_bytes // len(chunk) + 1):
            stream.write(chunk)

    tracemalloc.start()
    try:
        result = file_tools.read("large", offset=2, limit=3)
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    expected = line if line_length <= 2000 else f"{line[:2000]}... (line truncated to 2000 chars)"
    assert result.splitlines()[3:6] == [f"{number}: {expected}" for number in (2, 3, 4)]
    assert retained < input_bytes // 4
    assert peak < input_bytes // 4


@pytest.mark.skipif(os.name == "nt", reason="POSIX 权限位")
def test_write_uses_private_staging_and_preserves_published_mode(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = allowed_root / "note"
    target.write_bytes(b"original")
    target.chmod(0o640)
    sync = os.fsync
    inspected: list[Path] = []

    def inspect_staging(fd: int) -> None:
        stage, = allowed_root.glob(".note.*.tmpdir")
        pending, = stage.iterdir()
        assert stage.is_dir() and stat.S_IMODE(stage.stat().st_mode) == 0o700
        assert pending == stage / "note.tmp"
        assert pending.is_file() and stat.S_IMODE(os.fstat(fd).st_mode) == 0o600
        inspected.append(stage)
        sync(fd)

    monkeypatch.setattr(os, "fsync", inspect_staging)
    original_umask = os.umask(0o777)
    try:
        assert "Updated file" in file_tools.write(target.name, "new contents")
    finally:
        os.umask(original_umask)
    assert len(inspected) == 1 and not inspected[0].exists()
    assert target.read_bytes() == b"new contents"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name == "nt", reason="POSIX 权限位")
def test_write_creates_owner_only_file(allowed_root: Path) -> None:
    file_tools.write("new.txt", "hello")
    target = allowed_root / "new.txt"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.read_bytes() == b"hello"


def test_write_never_reuses_an_existing_staging_directory(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_id = UUID("00000000-0000-4000-8000-000000000000")
    stage = allowed_root / f".note.{os.getpid()}.{fixed_id}.tmpdir"
    stage.mkdir()
    keep = stage / "precious"
    keep.write_bytes(b"keep")
    monkeypatch.setattr(file_patch, "uuid4", lambda: fixed_id)

    with pytest.raises(ToolError) as error:
        file_tools.write("note", "new contents")

    assert isinstance(error.value.__cause__, FileExistsError)
    assert str(error.value).startswith(f'cannot write "{allowed_root / "note"}": ')
    assert str(stage) not in str(error.value)
    assert keep.read_bytes() == b"keep"
    assert not (allowed_root / "note").exists()


def test_two_writes_use_distinct_current_process_staging_directories(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging: list[Path] = []
    sync = os.fsync

    def inspect_staging(fd: int) -> None:
        stage, = allowed_root.glob(".note.*.tmpdir")
        staging.append(stage)
        sync(fd)

    monkeypatch.setattr(os, "fsync", inspect_staging)
    file_tools.write("note", "one")
    file_tools.write("note", "two")

    assert len(set(staging)) == 2
    for stage in staging:
        assert stage.name.startswith(f".note.{os.getpid()}.")
        assert UUID(stage.name.removeprefix(f".note.{os.getpid()}.").removesuffix(".tmpdir")).version == 4
        assert not stage.exists()
    assert (allowed_root / "note").read_bytes() == b"two"


def test_atomic_write_reports_blocking_parent_without_replacing_it(allowed_root: Path) -> None:
    blocker = allowed_root / "blocker"
    blocker.write_bytes(b"file")
    target = blocker / "child"
    with pytest.raises(ToolError) as failure:
        file_patch.atomic_write_text(target, "content")
    assert str(failure.value).startswith(f'cannot write "{target}": ')
    assert isinstance(failure.value.__cause__, OSError)
    assert blocker.read_bytes() == b"file"


def test_file_tools_keep_physical_parent_traversal_and_refuse_missing_ancestors(allowed_root: Path) -> None:
    nested = allowed_root / "nested"
    nested.mkdir()
    target = allowed_root / "note.txt"
    with use_path_policy(PathPolicy(cwd=Path("."))):
        reply = file_tools.write("nested/../note.txt", "original\n")
        assert "Created file" in reply
        display_path = reply.splitlines()[0].removeprefix("<path>").removesuffix("</path>")
        assert Path(display_path).is_absolute()
        assert file_tools.read(display_path) == file_tools.read("nested/../note.txt")
        assert target.read_bytes() == b"original\n"

        with pytest.raises(ToolError, match="parent path segment is not a directory"):
            file_tools.write_tool.execute({"file_path": "note.txt/child", "content": "forbidden"})

        if os.name != "nt":
            with pytest.raises(ToolError, match="parent traversal crosses a missing directory"):
                file_tools.write_tool.execute({"file_path": "missing/deeper/../note.txt", "content": "forbidden"})
            assert not (allowed_root / "missing").exists()

    assert target.read_bytes() == b"original\n"
    assert list(nested.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows 符号链接需要额外权限")
def test_file_tools_resolve_parent_after_following_a_symlink(allowed_root: Path) -> None:
    physical = allowed_root / "physical"
    (physical / "nested").mkdir(parents=True)
    lexical = allowed_root / "lexical"
    lexical.mkdir()
    (lexical / "link").symlink_to(physical / "nested", target_is_directory=True)
    actual = physical / "note.txt"
    actual.write_bytes(b"physical")
    apparent = lexical / "note.txt"
    apparent.write_bytes(b"lexical")

    # 工作目录本身也可经符号链接再上行，缺失的末级文件应落在物理目录。
    linked_cwd = PathPolicy(cwd=lexical / "link" / "..")
    with use_path_policy(linked_cwd):
        assert "Created file" in file_tools.write("created.txt", "created")
    assert (physical / "created.txt").read_bytes() == b"created"
    assert not (lexical / "created.txt").exists()
    assert "1: created" in file_tools.read("lexical/link/../created.txt")

    relative = "lexical/link/../note.txt"
    assert "1: physical" in file_tools.read(relative)
    assert "Updated file" in file_tools.write(relative, "updated")

    assert actual.read_bytes() == b"updated"
    assert apparent.read_bytes() == b"lexical"


@requires_directory_permissions
@pytest.mark.parametrize("target_path", ["note", "missing/note", "existing"])
def test_write_reports_target_when_staging_is_denied(allowed_root: Path, target_path: str) -> None:
    locked = allowed_root / "locked"
    locked.mkdir()
    target = locked / target_path
    if target_path == "existing":
        target.write_bytes(b"old\n")
    locked.chmod(0o555)
    try:
        with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline")) as engine:
            engine.register_tool(file_tools.write_tool)
            result = engine.execute_tool(
                ToolCall(id="write", name="write", arguments={"file_path": f"locked/{target_path}", "content": "new\n"})
            )
        assert result.is_error
        assert result.content == f'Error: cannot write "{target}": permission denied'
        if target_path == "existing":
            assert target.read_bytes() == b"old\n"
        else:
            assert not list(locked.iterdir())
        assert not list(locked.glob(".*.tmpdir"))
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
        assert len(list(allowed_root.glob(".*.tmpdir"))) == 1
    finally:
        allowed_root.chmod(0o755)


@requires_directory_permissions
def test_write_reports_success_if_only_postpublication_cleanup_is_denied(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = allowed_root / "note"
    replace = os.replace

    def replace_then_revoke(source: str, destination: Path) -> None:
        replace(source, destination)
        allowed_root.chmod(0o555)

    monkeypatch.setattr(os, "replace", replace_then_revoke)
    try:
        assert "Created file" in file_tools.write(target.name, "committed")
        assert target.read_bytes() == b"committed"
        stage, = allowed_root.glob(".note.*.tmpdir")
        assert not list(stage.iterdir())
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


@pytest.mark.parametrize("operation", ["write", "move"])
def test_publication_failure_preserves_files_and_allows_retry(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    source = allowed_root / "source.txt"
    source.write_bytes(b"original\n")
    target = allowed_root / "target.txt"
    target.write_bytes(b"existing\n")
    patch = (
        "*** Begin Patch\n*** Update File: source.txt\n*** Move to: target.txt\n"
        "@@\n-original\n+new\n*** End Patch"
    )

    def publish() -> str:
        if operation == "write":
            return file_tools.write(target.name, "new\n")
        return file_tools.apply_patch(patch)

    def deny_replace(temporary: str | Path, destination: Path) -> None:
        assert destination == target
        assert Path(temporary).read_bytes() == b"new\n"
        raise PermissionError(errno.EACCES, "Permission denied", str(destination))

    with monkeypatch.context() as mock, pytest.raises(ToolError, match="permission denied"):
        mock.setattr(os, "replace", deny_replace)
        publish()

    assert target.read_bytes() == b"existing\n"
    assert source.read_bytes() == b"original\n"
    assert set(allowed_root.iterdir()) == {source, target}
    assert not file_patch._WRITE_LOCK.locked()

    assert publish()
    assert target.read_bytes() == b"new\n"
    if operation == "move":
        assert not source.exists()
    else:
        assert source.read_bytes() == b"original\n"


@requires_directory_permissions
def test_patch_delete_denied_preserves_source_and_allows_retry(allowed_root: Path) -> None:
    directory = allowed_root / "protected"
    directory.mkdir()
    target = directory / "source.txt"
    target.write_bytes(b"keep\n")
    patch = "*** Begin Patch\n*** Delete File: protected/source.txt\n*** End Patch"

    directory.chmod(0o555)
    try:
        with pytest.raises(ToolError) as error:
            file_tools.apply_patch(patch)
        assert "Patch rejected before any change" in str(error.value)
        assert f'cannot delete "{target}": {os.strerror(errno.EACCES)}' in str(error.value)
        assert target.read_bytes() == b"keep\n"
    finally:
        directory.chmod(0o755)

    result = file_tools.apply_patch(patch)
    assert f"D {target}" in result
    assert not target.exists()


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
    assert not list(allowed_root.glob(".*.tmpdir"))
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
    assert result == (
        "Patch stopped after 0 of 1 operations.\nFailed:\n"
        f'- operation 1 (move {source} -> {destination}, patch line 2): cannot delete "{source}": 源文件无法删除\n'
        f"  destination {destination} was written; source {source} remains"
    )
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
    with pytest.raises(ToolError) as error:
        file_tools.write_tool.execute({"file_path": str(target), "content": "blocked"})
    assert "[sandbox: file access denied under workspace-write mode]" in str(error.value)
    assert "retry this exact operation once with sandbox_permissions" in str(error.value)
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
        (file_tools.grep_tool, {"include": ""}, "pattern"),
        (file_tools.grep_tool, {"pattern": 1}, "pattern"),
        (file_tools.grep_tool, {"pattern": "x", "path": 1}, "path"),
        (file_tools.grep_tool, {"pattern": "x", "include": None}, "include"),
        (file_tools.grep_tool, {"pattern": "x", "include": False}, "include"),
        (file_tools.grep_tool, {"pattern": "x", "include": 1}, "include"),
        (file_tools.grep_tool, {"pattern": "x", "include": []}, "include"),
    ],
)
def test_search_rejects_invalid_argument_types(
    search: LocalTool, arguments: dict[str, Any], field: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(ToolError, match=field):
        search.execute(arguments)
    start.assert_not_called()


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
        "./src/*", "src//*.py", "src/.git/*", "子目录/*.py", "**/*.py", "src/../src/*.py", ".git/*.py",
    ],
)
def test_glob_skips_pruning_for_nonliteral_directory_prefixes(
    allowed_root: Path, pattern: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert file_tools.glob(pattern) == "No files found"
    assert "--glob=!**" not in spawn.call_args.args[0]


@pytest.mark.parametrize(
    ("depth", "width", "budget"), [(1, 8170, 8192), (1, 8171, 0), (1500, 1, 23), (16, 240, 262)],
)
def test_glob_rg_pruning_argument_budget(
    allowed_root: Path, monkeypatch: pytest.MonkeyPatch, depth: int, width: int, budget: int,
) -> None:
    pattern = ("a" * width + "/") * depth + "*.ts"
    spawn = Mock(wraps=subprocess.Popen)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    assert file_tools.glob_tool.execute({"pattern": pattern}) == "No files found"
    argv = spawn.call_args.args[0]
    pruning = argv[3:argv.index(f"--glob={pattern}")]
    assert sum(len(arg.encode()) + 1 for arg in pruning) == budget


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
        (3, "", False, r"grep search failed \(exit 3\)$"),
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
    assert not list(allowed_root.glob(".*.tmpdir"))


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


def test_registered_edit_reports_rejected_escalation_without_changes(tmp_path: Path, allowed_root: Path) -> None:
    target = allowed_root / "note"
    target.write_bytes(b"original")
    call = ToolCall(id="edit", name="edit", arguments={
        "file_path": target.name, "old_string": "original", "new_string": "edited",
        "sandbox_permissions": "danger-full-access", "justification": "Update note.",
    })
    gateway = Mock(spec=BaseGateway)
    gateway.get_model_info.return_value = None
    gateway.list_models.return_value = []
    gateway.stream.side_effect = [
        iter([Delta(id="first", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)]),
        iter([Delta(id="last", content="完成", finish_reason=FinishReason.STOP)]),
    ]
    approve = Mock(return_value=False)
    home = tmp_path / "home"
    policy = PathPolicy(cwd=allowed_root, home_dir=home)
    with closing(AgentEngine(gateway, gateway_name="Offline", home_dir=home, path_policy=policy)) as engine:
        engine.init()
        agent = engine.create_agent(Profile(name="文件修改", prompt="测试", tools=["edit"]), save=False)
        agent.set_model("offline")
        agent.approve_file_escalation = approve
        agent.invoke("编辑")

    approve.assert_called_once_with(call)
    result, = gateway.stream.call_args.args[0].messages[-1].tool_results
    assert result.is_error
    assert result.content == (
        'Error: the user rejected escalating this operation to "danger-full-access"; '
        "it stays denied, so stop and explain instead of working around it"
    )
    assert target.read_bytes() == b"original"
