"""PySide6 模块聚合、无控制台标准流兜底与 QApplication 初始化辅助。"""

import ctypes
from datetime import datetime
from pathlib import Path
import platform
import sys
from typing import TextIO

from PySide6 import QtCore, QtGui, QtWebEngineCore, QtWebEngineWidgets, QtWidgets

from ..utility import get_default_home_dir
from .setting import load_font_family, load_ui_font_px


# Windows 下通过 pythonw.exe 无控制台启动时 stdout/stderr 为 None，
# 直接打印或库写入会报错，因此统一重定向到临时目录下的日志文件兜底
if sys.executable.endswith("pythonw.exe"):
    pythonw_log_folder: Path = get_default_home_dir() / "pythonw_log"
    pythonw_log_folder.mkdir(parents=True, exist_ok=True)

    file_name: str = datetime.now().strftime("%Y%m%d_%H%M%S.log")
    file_path: Path = pythonw_log_folder.joinpath(file_name)

    f: TextIO = open(file_path, "w", buffering=1)  # noqa: SIM115  # 长期绑定至 sys.stdout/stderr，需贯穿进程生命周期保持打开
    sys.stdout = f
    sys.stderr = f


def create_qapp() -> QtWidgets.QApplication:
    """创建并配置全局 QApplication（Fusion + 现代中性暗灰主题、像素字号与图标）。"""
    from .style import apply_theme

    qapp: QtWidgets.QApplication = QtWidgets.QApplication(sys.argv)
    apply_theme(qapp, font_family=load_font_family(), font_px=load_ui_font_px())

    # 设置图标
    icon_path: Path = Path(__file__).parent / "logo.ico"
    icon: QtGui.QIcon = QtGui.QIcon(str(icon_path))
    qapp.setWindowIcon(icon)

    # Windows 下显式设置 AppUserModelID，使任务栏按独立应用分组并展示自定义图标而非归入 python.exe
    if "Windows" in platform.uname():
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            windll.shell32.SetCurrentProcessExplicitAppUserModelID("vnag")

    return qapp


__all__ = [
    "create_qapp",
    "QtCore",
    "QtGui",
    "QtWidgets",
    "QtWebEngineWidgets",
    "QtWebEngineCore",
]
