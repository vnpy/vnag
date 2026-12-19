import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from vnag.ui.knowledge import (
    create_knowledge_base,
    delete_knowledge_base,
    list_knowledge_bases,
    load_knowledge_base,
)
from vnag.utility import TEMP_DIR, get_file_path, get_folder_path


def test_delete_knowledge_base_removes_actual_duckdb_vector_files() -> None:
    kb_name: str = "test_kb_delete_paths"
    create_knowledge_base(
        name=kb_name,
        embedder_type="OpenAI",
        embedder_setting={"api_key": "dummy"},
        description="路径删除验证",
    )

    vector_dir: Path = get_folder_path("duckdb_vector")
    actual_db: Path = vector_dir.joinpath(f"{kb_name}.duckdb")
    actual_wal: Path = vector_dir.joinpath(f"{kb_name}.duckdb.wal")
    legacy_db: Path = get_file_path(f"{kb_name}.duckdb")
    legacy_wal: Path = get_file_path(f"{kb_name}.duckdb.wal")

    for path in (actual_db, actual_wal, legacy_db, legacy_wal):
        path.write_bytes(b"placeholder")

    assert any(item["name"] == kb_name for item in list_knowledge_bases())
    assert load_knowledge_base(kb_name) is not None

    delete_knowledge_base(kb_name)

    assert load_knowledge_base(kb_name) is None
    assert not TEMP_DIR.joinpath("knowledge", f"{kb_name}.json").exists()
    assert not actual_db.exists()
    assert not actual_wal.exists()
    assert not legacy_db.exists()
    assert not legacy_wal.exists()


def test_ui_knowledge_and_widget_import_without_duckdb_or_numpy() -> None:
    pytest.importorskip("PySide6")
    pytest.importorskip("qdarkstyle")
    repo_root: Path = Path(__file__).resolve().parents[1]
    script: str = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "sys.modules['duckdb'] = None; "
        "sys.modules['numpy'] = None; "
        "import vnag.ui.knowledge; "
        "import vnag.ui.tools.knowledge_tools; "
        "import vnag.ui.widget"
    )

    with tempfile.TemporaryDirectory(prefix="vnag_no_rag_deps_") as tmp:
        Path(tmp).joinpath(".vnag").mkdir()
        proc: subprocess.CompletedProcess[str] = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
