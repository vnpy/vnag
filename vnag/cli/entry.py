"""VNAG 统一命令行分发入口（`vnag acp` / `vnag cli` / `vnag tui` / `vnag gui` / `vnag --task`），保持零重依赖导入副作用。"""

from argparse import Namespace
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Final, cast

from .. import __version__

if TYPE_CHECKING:
    from ..policy import PermissionMode

_USAGE: Final[str] = (
    "用法: vnag <命令> [选项]\n"
    "      vnag --task <任务内容> [选项]\n\n"
    "可用命令:\n"
    "  acp   启动标准 ACP v1 stdio 服务端（接入 T3 Code、Zed 等客户端）\n"
    "  cli   启动现代终端交互界面或执行无头单次/管道任务（交互模式需安装 vnag[tui]）\n"
    "  tui   启动现代 Textual 全屏终端交互界面（需安装 vnag[tui]）\n"
    "  gui   启动 PySide6 桌面图形界面（需安装 vnag[gui]，兼容 `vnag ui`）\n\n"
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

    # 顶层快捷无头任务：vnag --task "..." / vnag -t "..." 直接分发至零重依赖 CLI
    if command.startswith("-"):
        from .app import main as cli_main

        cli_main(args)
        return

    match command:
        case "acp":
            from ..acp.cli import main as acp_main

            acp_main(rest)
        case "cli":
            from .app import main as cli_main

            cli_main(rest)
        case "tui":
            from .app import main as cli_main

            cli_main(rest, force_tui=True)
        case "gui" | "ui":
            from ..__main__ import main as gui_main

            gui_main()
        case _:
            sys.stderr.write(f"未知命令: {command}\n\n{_USAGE}")
            raise SystemExit(2)


def run_interactive(
    args: Namespace, *, session_id: str, continue_last: bool, permission_mode: "PermissionMode | None",
) -> None:
    """参数校验并确定交互模式后才加载 Textual。"""
    try:
        from ..tui.app import run_tui
    except ImportError as exc:
        if exc.name and exc.name.split(".", 1)[0] in ("textual", "rich"):
            from ..host.bootstrap import EXIT_USAGE

            sys.stderr.write(
                "[vnag] 未安装 TUI 可选依赖，请先运行: pip install \"vnag[tui]\"\n"
            )
            raise SystemExit(EXIT_USAGE) from None
        raise

    resolved_cwd: Path | None = Path(args.cwd).expanduser().resolve() if args.cwd else None
    run_tui(
        home_dir=str(args.home_dir or ""),
        cwd=resolved_cwd,
        gateway=str(args.gateway or ""),
        model=str(args.model or ""),
        profile=str(args.profile or ""),
        reasoning=str(args.reasoning or ""),
        session_id=session_id,
        continue_last=continue_last,
        permission_mode=permission_mode or "auto_edits",
        project_instructions=cast(bool | None, args.project_instructions),
    )


if __name__ == "__main__":
    main()
