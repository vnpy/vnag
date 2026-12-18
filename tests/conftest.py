# 上游单测隔离运行目录与日志，确保不会触碰真实用户目录 ~/.vnag。

import os
import sys
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_ORIGINAL_CWD: str = os.getcwd()
_HOME_ENV_KEYS: tuple[str, ...] = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")
_ORIGINAL_HOME_ENV: dict[str, str | None] = {}
_AGENT_TEMP: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(
    prefix="vnag_pytest_"
)
_ISOLATED: bool = False
WORKING_TEMP_DIR: Path = Path(_AGENT_TEMP.name)
VNAG_DIR: Path = WORKING_TEMP_DIR / ".vnag"

_repo_root_str: str = str(_REPO_ROOT)
if _repo_root_str not in sys.path:
    sys.path.insert(0, _repo_root_str)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    global _ISOLATED
    if _ISOLATED:
        return

    for key in _HOME_ENV_KEYS:
        _ORIGINAL_HOME_ENV[key] = os.environ.get(key)

    home_str: str = str(WORKING_TEMP_DIR)
    os.environ["HOME"] = home_str
    os.environ["USERPROFILE"] = home_str
    drive, tail = os.path.splitdrive(home_str)
    if drive:
        os.environ["HOMEDRIVE"] = drive
        os.environ["HOMEPATH"] = tail or "\\"

    VNAG_DIR.mkdir(exist_ok=True)
    os.chdir(_AGENT_TEMP.name)
    _ISOLATED = True


def pytest_unconfigure(config: pytest.Config) -> None:
    loguru_mod = sys.modules.get("loguru")
    if loguru_mod is not None:
        logger = getattr(loguru_mod, "logger", None)
        if logger is not None:
            logger.remove()

    if _ISOLATED:
        os.chdir(_ORIGINAL_CWD)
        for key, original in _ORIGINAL_HOME_ENV.items():
            if original is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original
        _ORIGINAL_HOME_ENV.clear()
    _AGENT_TEMP.cleanup()
