"""零 API Key 最小离线示例回归冒烟测试。"""

import importlib.util
from pathlib import Path

import pytest


def test_minimal_offline_example_runs_without_key_or_home_pollution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """最小离线示例应在隔离 HOME 与工作目录下零网络跑通，且不触碰 ~/.vnag。"""
    fake_home: Path = tmp_path / "home"
    fake_home.mkdir()
    fake_cwd: Path = tmp_path / "workspace"
    fake_cwd.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.chdir(fake_cwd)

    example_path: Path = Path(__file__).resolve().parents[1] / "examples" / "agent" / "run_minimal_offline.py"
    spec = importlib.util.spec_from_file_location("_vnag_example_minimal_offline", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.main()

    output: str = capsys.readouterr().out
    assert "[工具开始] add_numbers" in output
    assert "[工具结束] add_numbers (success=True)" in output
    assert "42" in output
    assert not (fake_home / ".vnag").exists()
    assert not (fake_cwd / ".vnag").exists()
