import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from vnag import utility

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def test_import_vnag_has_no_side_effects(tmp_path: Path) -> None:
    work_dir: Path = tmp_path / "work"
    fake_home: Path = tmp_path / "home"
    work_dir.mkdir()
    fake_home.mkdir()

    probe_code: str = """
import json
import sys

before_path = list(sys.path)
import vnag
import vnag.constant
import vnag.event
import vnag.object
import vnag.utility
after_path = list(sys.path)

print(json.dumps({
    "version": vnag.__version__,
    "path_unchanged": before_path == after_path,
    "prompt_toolkit_loaded": "prompt_toolkit" in sys.modules,
    "rich_loaded": "rich" in sys.modules,
    "httpx_loaded": "httpx" in sys.modules,
    "loguru_loaded": "loguru" in sys.modules,
}))
"""

    env: dict[str, str] = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env["PYTHONPATH"] = str(_REPO_ROOT)

    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(proc.stdout)
    assert payload["version"] == "1.0.0a1"
    assert payload["path_unchanged"] is True
    assert payload["prompt_toolkit_loaded"] is False
    assert payload["rich_loaded"] is False
    assert payload["httpx_loaded"] is False
    assert payload["loguru_loaded"] is False

    # 导入期绝不能在当前目录或用户主目录创建任何文件或 .vnag 目录
    assert list(work_dir.iterdir()) == []
    assert list(fake_home.iterdir()) == []


def test_pyproject_freezes_python_and_six_core_dependencies() -> None:
    pyproject_path: Path = _REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]

    assert project["requires-python"] == ">=3.13"
    assert project["dependencies"] == [
        "pydantic",
        "httpx",
        "loguru",
        "pyyaml",
        "prompt_toolkit",
        "rich",
    ]
    assert "optional-dependencies" not in project


def test_utility_explicit_home_dir_and_file_helpers(tmp_path: Path) -> None:
    home_dir: Path = utility.resolve_home_dir(tmp_path / "custom_home")
    assert home_dir == (tmp_path / "custom_home").resolve()
    assert not home_dir.exists()

    config_file: Path = utility.get_file_path(home_dir, "settings.json")
    assert config_file == home_dir / "settings.json"
    assert not home_dir.exists()

    sessions_dir: Path = utility.get_folder_path(home_dir, "sessions")
    assert sessions_dir == home_dir / "sessions"
    assert not sessions_dir.exists()

    created_dir: Path = utility.get_folder_path(home_dir, "sessions", create=True)
    assert created_dir.is_dir()

    nested_dir: Path = utility.ensure_dir(home_dir / "a" / "b")
    assert nested_dir.is_dir()

    missing_json: Path = home_dir / "missing.json"
    assert utility.load_json(missing_json) == {}

    utility.save_json(config_file, {"model": "deepseek-chat", "effort": "high"})
    assert utility.load_json(config_file) == {
        "model": "deepseek-chat",
        "effort": "high",
    }

    list_json_file: Path = home_dir / "list.json"
    utility.save_json(list_json_file, [1, 2, 3])
    with pytest.raises(ValueError, match="对象"):
        utility.load_json(list_json_file)

    note_file: Path = home_dir / "notes" / "readme.txt"
    utility.write_text_file(note_file, "你好 VNAG 1.0")
    assert utility.read_text_file(note_file) == "你好 VNAG 1.0"
