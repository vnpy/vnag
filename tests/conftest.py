# 上游单测在运行前隔离 .vnag 运行目录与 HOME 环境变量，防止触碰真实 ~/.vnag，
# 同时守护 utility.py 保持零导入副作用。
# 切目录与环境变量隔离放在 pytest_configure 中，避免导入 conftest 期间提前 chdir 干扰 testpaths 展开。

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_ORIGINAL_CWD: str = os.getcwd()
_ORIGINAL_HOME_ENV: dict[str, str | None] = {}
_AGENT_TEMP: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(
    prefix="vnag_pytest_",
    ignore_cleanup_errors=True,
)
_ISOLATED: bool = False
WORKING_TEMP_DIR: Path = Path(_AGENT_TEMP.name)
HOME_TEMP_DIR: Path = WORKING_TEMP_DIR.joinpath("home")
VNAG_DIR: Path = WORKING_TEMP_DIR.joinpath(".vnag")

_repo_root_str: str = str(_REPO_ROOT)
if _repo_root_str not in sys.path:
    sys.path.insert(0, _repo_root_str)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """切到带空 .vnag 的临时目录并隔离 HOME 环境变量，防止触碰真实 ~/.vnag。"""
    global _ISOLATED
    if _ISOLATED:
        return

    HOME_TEMP_DIR.mkdir(exist_ok=True)
    VNAG_DIR.mkdir(exist_ok=True)

    for key in ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"):
        _ORIGINAL_HOME_ENV[key] = os.environ.get(key)

    home_str: str = str(HOME_TEMP_DIR)
    os.environ["HOME"] = home_str
    os.environ["USERPROFILE"] = home_str
    drive, tail = os.path.splitdrive(home_str)
    if drive:
        os.environ["HOMEDRIVE"] = drive
        os.environ["HOMEPATH"] = tail or "\\"

    os.chdir(_AGENT_TEMP.name)
    _ISOLATED = True

    import vnag.tracer as tracer_module
    import vnag.utility as utility_module

    assert utility_module.TEMP_DIR.resolve() == VNAG_DIR.resolve()
    tracer_module.setup_logging(enable_console=False)


def pytest_unconfigure(config: pytest.Config) -> None:
    """移除 loguru 文件句柄、恢复环境变量与工作目录并清理临时目录。"""
    loguru_mod = sys.modules.get("loguru")
    if loguru_mod is not None:
        logger = getattr(loguru_mod, "logger", None)
        if logger is not None:
            logger.remove()

    tracer_mod = sys.modules.get("vnag.tracer")
    if tracer_mod is not None:
        sink_map = getattr(tracer_mod, "_file_sink_map", None)
        if isinstance(sink_map, dict):
            sink_map.clear()

    if _ISOLATED:
        for key, value in _ORIGINAL_HOME_ENV.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        os.chdir(_ORIGINAL_CWD)
    _AGENT_TEMP.cleanup()
