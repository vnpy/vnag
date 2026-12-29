"""`vnag cli` / `vnag tui` 参数解析与无头/交互分流入口（纯标准库，零 TUI 重依赖）。"""

import argparse
from pathlib import Path
import sys
from typing import cast

from .. import __version__
from .bootstrap import DEFAULT_CLI_PROFILE_NAME, VALID_PERMISSION_MODES
from .runner import EXIT_USAGE, OutputFormat, PermissionMode, run_headless_cli


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析 `vnag cli` 命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="vnag cli",
        description="VNAG 命令行工具：交互式现代 TUI 与无头单次/管道执行器",
    )
    parser.add_argument(
        "-t",
        "--task",
        default=None,
        help="无头单次执行任务文本；传 '-' 从标准输入读取任务",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        help="续接当前工作区最近一次持久化会话",
    )
    parser.add_argument(
        "-r",
        "--resume",
        default="",
        help="按会话 ID 恢复当前工作区的会话",
    )
    parser.add_argument(
        "--session-id",
        default="",
        help="按会话 ID 恢复已有会话（等价于 --resume，便于脚本化多轮续接）",
    )
    parser.add_argument(
        "--home-dir",
        default="",
        help="VNAG 运行数据目录（默认固定为 ~/.vnag，避免受工作区 .vnag 影响）",
    )
    parser.add_argument(
        "--cwd",
        default="",
        help="会话工作区目录（默认当前进程目录）",
    )
    parser.add_argument(
        "--gateway",
        default="",
        help="默认主网关名称（如 DeepSeek、OpenAI、Anthropic）",
    )
    parser.add_argument(
        "--model",
        default="",
        help="默认模型 ID（留空时从 cli_setting.json 或网关目录解析）",
    )
    parser.add_argument(
        "--profile",
        default="",
        help=f"Profile 名称（未保存偏好时默认使用{DEFAULT_CLI_PROFILE_NAME}）",
    )
    parser.add_argument(
        "--reasoning",
        default="",
        help="会话推理强度档位（如 low/medium/high/default）",
    )
    parser.add_argument(
        "--permission-mode",
        choices=VALID_PERMISSION_MODES,
        default=None,
        help="工具权限模式（交互 TUI 默认 auto_edits；无头模式默认 read_only，可选 auto_edits / full_auto）",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="等价于 --permission-mode full_auto（自动放行全部已授权工具）",
    )
    parser.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help="无头模式输出格式（text 或 json，默认 text）",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="无头模式下不落盘保存会话文件",
    )

    # 未传参数时保留 None，续接会话时须区分未选择和明确关闭。
    project_group = parser.add_mutually_exclusive_group()
    project_group.add_argument(
        "--project-instructions",
        action="store_const",
        const=True,
        help="信任当前工作区的 AGENTS.md，并将其用于本次会话的模型请求",
    )
    project_group.add_argument(
        "--no-project-instructions",
        dest="project_instructions",
        action="store_const",
        const=False,
        help="解除本次会话的 AGENTS.md 绑定",
    )

    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"vnag {__version__}",
    )
    return parser.parse_args(argv)


def _resolve_session_resume_args(args: argparse.Namespace) -> tuple[str, bool]:
    """校验并返回 `(session_id, continue_last)`；互斥或冲突参数时显式报错退出。"""
    resume_id: str = str(args.resume or "").strip()
    explicit_id: str = str(args.session_id or "").strip()
    continue_last: bool = bool(args.continue_last)

    if resume_id and explicit_id and resume_id != explicit_id:
        sys.stderr.write("[vnag] --resume 与 --session-id 指定了不同会话 ID，请仅保留其一\n")
        raise SystemExit(EXIT_USAGE)

    session_id: str = resume_id or explicit_id
    if continue_last and session_id:
        sys.stderr.write("[vnag] --continue 不能与 --resume / --session-id 同时使用\n")
        raise SystemExit(EXIT_USAGE)

    return session_id, continue_last


def _resolve_headless_prompt(args: argparse.Namespace) -> tuple[bool, str]:
    """判断是否进入无头模式并返回任务提示词（支持 --task、--task - 与管道 stdin）。"""
    if args.task is not None:
        if args.task == "-":
            return True, sys.stdin.read()
        return True, str(args.task)

    if not sys.stdin.isatty():
        return True, sys.stdin.read()

    return False, ""


def main(argv: list[str] | None = None, *, force_tui: bool = False) -> None:
    """CLI 主入口：无头单次/管道直接运行纯标准库 runner，交互模式按需延迟导入 Textual TUI。"""
    args: argparse.Namespace = parse_args(argv)
    session_id, continue_last = _resolve_session_resume_args(args)

    permission_mode: PermissionMode | None = cast(PermissionMode | None, args.permission_mode)
    if args.yes:
        if permission_mode is not None and permission_mode != "full_auto":
            sys.stderr.write(
                f"[vnag] --yes 与 --permission-mode {permission_mode} 冲突，请勿同时指定\n"
            )
            raise SystemExit(EXIT_USAGE)
        permission_mode = "full_auto"

    if force_tui:
        if args.task is not None:
            sys.stderr.write("[vnag] vnag tui 为交互模式，不支持 --task；无头任务请使用 vnag cli --task\n")
            raise SystemExit(EXIT_USAGE)
        is_headless, prompt_text = False, ""
    else:
        is_headless, prompt_text = _resolve_headless_prompt(args)

    if is_headless:
        effective_headless_mode: PermissionMode = permission_mode or "read_only"
        exit_code: int = run_headless_cli(
            prompt=prompt_text,
            home_dir=str(args.home_dir or ""),
            cwd=str(args.cwd or ""),
            gateway=str(args.gateway or ""),
            model=str(args.model or ""),
            profile=str(args.profile or ""),
            reasoning=str(args.reasoning or ""),
            session_id=session_id,
            continue_last=continue_last,
            permission_mode=effective_headless_mode,
            output_format=cast(OutputFormat, args.output),
            save=not bool(args.no_save),
            project_instructions=cast(bool | None, args.project_instructions),
        )
        if exit_code != 0:
            raise SystemExit(exit_code)
        return

    # 交互模式延迟导入 vnag.tui，确保无头管道与核心导入零 Textual 依赖
    try:
        from ..tui.app import run_tui
    except ImportError as exc:
        if exc.name and exc.name.split(".", 1)[0] in ("textual", "rich"):
            sys.stderr.write(
                "[vnag] 未安装 TUI 可选依赖，请先运行: pip install \"vnag[tui]\"\n"
            )
            raise SystemExit(EXIT_USAGE) from None
        raise

    resolved_cwd: Path | None = Path(args.cwd).expanduser().resolve() if args.cwd else None
    effective_tui_mode: PermissionMode = permission_mode or "auto_edits"
    run_tui(
        home_dir=str(args.home_dir or ""),
        cwd=resolved_cwd,
        gateway=str(args.gateway or ""),
        model=str(args.model or ""),
        profile=str(args.profile or ""),
        reasoning=str(args.reasoning or ""),
        session_id=session_id,
        continue_last=continue_last,
        permission_mode=effective_tui_mode,
        project_instructions=cast(bool | None, args.project_instructions),
    )
