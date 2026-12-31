"""`vnag acp` 命令行入口：fd 级 stdio 协议隔离、无头多网关注册与服务端启动。"""

import argparse
from contextlib import suppress
import io
import os
from pathlib import Path
import signal
import sys
from typing import Any, BinaryIO, cast

from .. import __version__
from ..host.bootstrap import (
    bootstrap_engine as _shared_bootstrap_engine,
    canonical_gateway_name as _canonical_gateway_name,
    load_saved_cli_model as _load_saved_cli_model,
    resolve_home_dir_arg,
    resolve_primary_gateway_name as _resolve_primary_gateway_name,
)
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..host.proxy import ProxyError
from ..tracer import setup_logging
from .config import DEFAULT_PROFILE_NAME, VALID_PERMISSION_MODES, PermissionMode
from .server import AcpServer
from .transport import StdioJsonRpcTransport


def main(argv: list[str] | None = None) -> None:
    """`vnag acp` 与 `python -m vnag.acp` 主入口。"""
    args: argparse.Namespace = parse_args(argv)
    read_stream, write_stream = isolate_stdio()

    home_dir: Path = resolve_home_dir_arg(args.home_dir)
    try:
        engine, primary_gateway = bootstrap_engine(home_dir=home_dir, gateway_name=args.gateway)
    except ProxyError as exc:
        read_stream.close()
        write_stream.close()
        _write_stderr(str(exc))
        raise SystemExit(2) from None

    default_model: str = str(args.model or "").strip() or _load_saved_cli_model(
        home_dir,
        explicit_gateway=args.gateway,
        primary_gateway=primary_gateway,
    )

    transport = StdioJsonRpcTransport(read_stream, write_stream)
    permission_mode: PermissionMode = cast(PermissionMode, args.permission_mode)
    server = AcpServer(
        engine,
        transport,
        default_gateway=primary_gateway,
        default_model=default_model,
        default_profile=args.profile,
        permission_mode=permission_mode,
        enable_image=bool(args.enable_image),
        owns_engine=True,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        raise _SignalShutdown()

    for signal_name in ("SIGINT", "SIGTERM"):
        sig_num = getattr(signal, signal_name, None)
        if sig_num is not None:
            with suppress(OSError, ValueError):
                signal.signal(sig_num, _on_signal)

    try:
        server.serve_forever()
    except (_SignalShutdown, KeyboardInterrupt):
        pass
    finally:
        server.shutdown()
        with suppress(OSError):
            read_stream.close()
        with suppress(OSError):
            write_stream.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析 `vnag acp` 命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="vnag acp",
        description="启动 VNAG 标准 ACP v1 stdio 服务端（支持 T3 Code、Zed 等 ACP 客户端）",
    )
    parser.add_argument(
        "--home-dir",
        default="",
        help="VNAG 运行数据目录（默认固定为 ~/.vnag，避免受工作区 .vnag 影响）",
    )
    parser.add_argument(
        "--gateway",
        default="",
        help="默认主网关名称（如 DeepSeek、OpenAI、Anthropic）",
    )
    parser.add_argument(
        "--model",
        default="",
        help="默认模型 ID（留空时从 cli_setting.json 或主网关模型目录解析）",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE_NAME,
        help=f"默认 Profile 名称（默认：{DEFAULT_PROFILE_NAME}）",
    )
    parser.add_argument(
        "--permission-mode",
        choices=VALID_PERMISSION_MODES,
        default="auto_edits",
        help="权限审批模式（默认 auto_edits 文件编辑自动放行，默认含系统临时目录；可选 ask / read_only / full_auto）",
    )
    parser.add_argument(
        "--enable-image",
        action="store_true",
        help="启用 ACP 内联图片 prompt 输入能力（需所选模型支持多模态图像）",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vnag {__version__}",
    )
    return parser.parse_args(argv)


def bootstrap_engine(
    *,
    home_dir: Path,
    gateway_name: str = "",
) -> tuple[AgentEngine, str]:
    """
    以固定可信 `home_dir` 初始化 ACP 窗口引擎并注册已配置的厂商网关。

    ACP 显式传 `mcp_configs={}` 避免全局 MCP 跨会话泄漏，仅由各会话挂载客户端 `mcpServers`。
    """
    return _shared_bootstrap_engine(
        home_dir=home_dir,
        gateway_name=gateway_name,
        mcp_configs={},
        on_warning=_write_stderr,
        background_tasks=True,
    )


def isolate_stdio() -> tuple[BinaryIO, BinaryIO]:
    """
    隔离进程标准输入输出以保障 ACP NDJSON 协议通道绝对纯净。

    复制原始 fd 0 / fd 1 并关闭继承标志，随后将 fd 1 重定向至 fd 2、fd 0 重定向至 devnull，
    确保任意 `print()`、`BaseGateway.write_log()`、第三方 SDK 或 C 扩展输出仅落入 stderr。
    """
    setup_logging(enable_console=False)

    with suppress(Exception):
        sys.stdout.flush()
    with suppress(Exception):
        sys.stderr.flush()

    proto_in_fd: int = os.dup(0)
    proto_out_fd: int = os.dup(1)
    os.set_inheritable(proto_in_fd, False)
    os.set_inheritable(proto_out_fd, False)

    # 重定向进程 fd 1 -> stderr、fd 0 -> devnull，阻断任何子进程或第三方噪音污染协议流
    os.dup2(2, 1)
    devnull_fd: int = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(devnull_fd, 0)
    finally:
        os.close(devnull_fd)

    sys.stdout = sys.stderr

    raw_in = os.fdopen(proto_in_fd, "rb", buffering=0)
    read_stream: BinaryIO = io.BufferedReader(raw_in)
    raw_out = os.fdopen(proto_out_fd, "wb", buffering=0)
    write_stream: BinaryIO = io.BufferedWriter(raw_out)
    return read_stream, write_stream


# --- 私有启动与诊断辅助 ---


class _SignalShutdown(BaseException):
    """进程信号触发的受控退出异常（避免在信号处理器内直接重入锁执行关闭）。"""


def _write_stderr(message: str) -> None:
    """将脱敏诊断信息写入 stderr，严禁触碰 stdout 协议通道。"""
    with suppress(OSError, ValueError):
        sys.stderr.write(f"[vnag-acp] {sanitize_diagnostic(message)}\n")
        sys.stderr.flush()


__all__ = [
    "bootstrap_engine",
    "isolate_stdio",
    "main",
    "parse_args",
    "_canonical_gateway_name",
    "_load_saved_cli_model",
    "_resolve_primary_gateway_name",
]
