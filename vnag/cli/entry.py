"""VNAG 统一命令行分发入口（`vnag acp` / `vnag cli` / `vnag ui`），保持零重依赖导入副作用。"""

import sys

from .. import __version__

_USAGE: str = (
    "用法: vnag <命令> [选项]\n\n"
    "可用命令:\n"
    "  acp   启动标准 ACP v1 stdio 服务端（接入 T3 Code、Zed 等客户端）\n"
    "  cli   启动终端交互界面或执行单次任务（需安装 vnag[tui]）\n"
    "  ui    启动 PySide6 桌面图形界面（需安装 vnag[ui]）\n\n"
    "选项:\n"
    "  -h, --help     显示本帮助信息\n"
    "  -V, --version  显示版本号\n"
)


def main(argv: list[str] | None = None) -> None:
    """按首个子命令延迟导入并分发至对应子系统入口。"""
    args: list[str] = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in ("-h", "--help"):
        sys.stdout.write(_USAGE)
        return

    if args[0] in ("-V", "--version"):
        sys.stdout.write(f"vnag {__version__}\n")
        return

    command: str = args[0]
    rest: list[str] = args[1:]

    match command:
        case "acp":
            from ..acp.cli import main as acp_main

            acp_main(rest)
        case "cli":
            from .app import main as cli_main

            old_argv: list[str] = sys.argv
            sys.argv = ["vnag cli", *rest]
            try:
                cli_main()
            finally:
                sys.argv = old_argv
        case "ui" | "gui":
            from ..__main__ import main as ui_main

            ui_main()
        case _:
            sys.stderr.write(f"未知命令: {command}\n\n{_USAGE}")
            raise SystemExit(2)
