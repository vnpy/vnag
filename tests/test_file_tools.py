from pathlib import Path
from typing import Any

import pytest

from vnag.tools import file_tools


@pytest.fixture
def allowed_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root: Path = tmp_path.resolve()
    monkeypatch.setattr(file_tools, "ALL_READ_PATHS", {root})
    monkeypatch.setattr(file_tools, "WRITE_ALLOWED_PATHS", {root})
    return root


def test_read_file_snippet_returns_line_numbers(allowed_root: Path) -> None:
    path: Path = allowed_root / "sample.txt"
    path.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    result: str = file_tools.read_file_snippet(str(path), offset=1, limit=2)

    assert result == "     2\tbeta\n     3\tgamma"


def test_read_file_snippet_rejects_binary_file(allowed_root: Path) -> None:
    path: Path = allowed_root / "data.bin"
    path.write_bytes(b"\x00\x01\x02")

    result: str = file_tools.read_file_snippet(str(path))

    assert result == "错误：二进制文件不可读（或包含空字节）。"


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
