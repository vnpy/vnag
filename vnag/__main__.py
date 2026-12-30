"""VNAG PySide6 桌面图形界面启动入口。"""


def main() -> None:
    """仅在启动桌面时加载 Qt，保留其他模块导入失败的原始诊断。"""
    try:
        from vnag.gui.launcher import run_gui
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] in ("PySide6", "shiboken6"):
            raise SystemExit('未安装桌面依赖，请运行 pip install "vnag[gui]"') from None
        raise

    run_gui()


if __name__ == "__main__":
    main()
