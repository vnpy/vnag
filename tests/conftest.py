# 上游单测在首次导入 vnag 之前隔离 .vnag 运行目录与日志。
# vnag.utility 在导入时按当前工作目录选择 .vnag，找不到时会回退并写入 ~/.vnag；
# 切目录与锁定放在 pytest_configure 中，避免导入 conftest 期间提前 chdir 干扰 testpaths 展开。

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_ORIGINAL_CWD: str = os.getcwd()
_AGENT_TEMP: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(
    prefix="vnag_pytest_"
)
_ISOLATED: bool = False
WORKING_TEMP_DIR: Path = Path(_AGENT_TEMP.name)
VNAG_DIR: Path = WORKING_TEMP_DIR.joinpath(".vnag")

_repo_root_str: str = str(_REPO_ROOT)
if _repo_root_str not in sys.path:
    sys.path.insert(0, _repo_root_str)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """切到带空 .vnag 的临时目录，并在首次导入业务模块前锁定路径与日志。"""
    global _ISOLATED
    if _ISOLATED:
        return

    VNAG_DIR.mkdir(exist_ok=True)
    os.chdir(_AGENT_TEMP.name)
    _ISOLATED = True

    import vnag.tracer as tracer_module
    import vnag.utility as utility_module

    assert utility_module.TEMP_DIR.resolve() == VNAG_DIR.resolve()
    tracer_module.setup_logging(enable_console=False)


def pytest_unconfigure(config: pytest.Config) -> None:
    """移除 loguru 文件句柄、恢复工作目录并清理临时目录。"""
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
        os.chdir(_ORIGINAL_CWD)
    _AGENT_TEMP.cleanup()
