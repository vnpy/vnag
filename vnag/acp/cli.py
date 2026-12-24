"""`vnag acp` 命令行入口：fd 级 stdio 协议隔离、无头多网关注册与服务端启动。"""

import argparse
from contextlib import suppress
import io
import os
from pathlib import Path
import signal
import sys
from typing import Any, BinaryIO

from .. import __version__
from ..engine import AgentEngine
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways import get_gateway_class, get_gateway_names
from ..tracer import setup_logging
from ..utility import get_default_home_dir, load_json
from .config import DEFAULT_PROFILE_NAME, PermissionMode
from .server import AcpServer
from .transport import StdioJsonRpcTransport


def main(argv: list[str] | None = None) -> None:
    """`vnag acp` 与 `python -m vnag.acp` 主入口。"""
    args: argparse.Namespace = parse_args(argv)
    read_stream, write_stream = isolate_stdio()

    home_dir: Path = (
        Path(args.home_dir).expanduser().resolve()
        if args.home_dir
        else get_default_home_dir().resolve()
    )

    engine, primary_gateway = bootstrap_engine(home_dir=home_dir, gateway_name=args.gateway)
    default_model: str = str(args.model or "").strip() or _load_saved_cli_model(
        home_dir,
        explicit_gateway=args.gateway,
        primary_gateway=primary_gateway,
    )

    transport = StdioJsonRpcTransport(read_stream, write_stream)
    permission_mode: PermissionMode = "full_auto" if args.permission_mode == "full_auto" else "ask"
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
        choices=("ask", "full_auto"),
        default="ask",
        help="权限审批模式（默认 ask 交由宿主裁决；full_auto 仅用于无交互自动客户端）",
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
    以固定可信 `home_dir` 无头初始化 `AgentEngine` 并自动注册所有已配置厂商网关。

    显式传入 `home_dir` 可防止进程落在含 `.vnag/` 或 `tools/*.py` 的仓库目录时被劫持运行目录。
    """
    primary_name: str = _resolve_primary_gateway_name(home_dir, gateway_name)
    primary_gateway: BaseGateway | None = _try_init_gateway(
        primary_name, home_dir=home_dir, require_init=False
    )
    if primary_gateway is None:
        fallback_cls: type[BaseGateway] = get_gateway_class("OpenAI")
        primary_gateway = fallback_cls()
        primary_gateway.init({})
        primary_name = "OpenAI"

    # 全局 MCP 留空（mcp_configs={}），避免全局 MCP 跨会话泄漏，仅由各会话挂载客户端 mcpServers
    engine: AgentEngine = AgentEngine(
        primary_gateway,
        gateway_name=primary_name,
        home_dir=home_dir,
        mcp_configs={},
    )

    for candidate in get_gateway_names():
        if candidate == primary_name:
            continue

        extra_gateway: BaseGateway | None = _try_init_gateway(
            candidate, home_dir=home_dir, require_init=True
        )
        if extra_gateway is not None:
            with suppress(Exception):
                engine.add_gateway(candidate, extra_gateway)

    engine.init()
    return engine, primary_name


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


# --- 私有启动与配置辅助 ---


class _SignalShutdown(BaseException):
    """进程信号触发的受控退出异常（避免在信号处理器内直接重入锁执行关闭）。"""


def _load_saved_cli_model(
    home_dir: Path,
    *,
    explicit_gateway: str,
    primary_gateway: str,
) -> str:
    """在未显式传 `--model` 时从 `cli_setting.json` 读取默认模型（显式指定 `--gateway` 时仅在网关一致时采用）。"""
    with suppress(Exception):
        cli_setting = load_json("cli_setting.json", home_dir=home_dir)
        saved_gateway: Any = cli_setting.get("gateway_name")
        saved_model: Any = cli_setting.get("model_name")
        gateway_matches: bool = not explicit_gateway.strip() or (
            isinstance(saved_gateway, str)
            and _canonical_gateway_name(saved_gateway) == primary_gateway
        )
        if gateway_matches and isinstance(saved_model, str) and saved_model.strip():
            return saved_model.strip()

    return ""


def _resolve_primary_gateway_name(home_dir: Path, explicit_gateway: str) -> str:
    """按 显式参数 > cli_setting > ui_setting > 首个已配置网关 > OpenAI 解析主网关名。"""
    if explicit_gateway.strip():
        return _canonical_gateway_name(explicit_gateway)

    with suppress(Exception):
        cli_setting = load_json("cli_setting.json", home_dir=home_dir)
        gateway_name: Any = cli_setting.get("gateway_name")
        if isinstance(gateway_name, str) and gateway_name.strip():
            return _canonical_gateway_name(gateway_name)

    with suppress(Exception):
        ui_setting = load_json("ui_setting.json", home_dir=home_dir)
        gateway_type: Any = ui_setting.get("gateway_type")
        if isinstance(gateway_type, str) and gateway_type.strip():
            return _canonical_gateway_name(gateway_type)

    for candidate in get_gateway_names():
        with suppress(Exception):
            config = load_json(f"connect_{candidate.lower()}.json", home_dir=home_dir)
            if isinstance(config, dict) and config:
                return candidate

    return "OpenAI"


def _try_init_gateway(
    gateway_name: str,
    *,
    home_dir: Path,
    require_init: bool,
) -> BaseGateway | None:
    """按指定运行目录加载 `connect_<gw>.json` 并初始化单个网关，失败返回 None 并写脱敏 stderr。"""
    try:
        setting: dict[str, Any] = load_json(f"connect_{gateway_name.lower()}.json", home_dir=home_dir)
    except Exception as exc:
        _write_stderr(f"读取网关 [{gateway_name}] 配置失败: {type(exc).__name__}: {exc}")
        return None

    if require_init and (not isinstance(setting, dict) or not setting):
        return None

    try:
        gateway_cls: type[BaseGateway] = get_gateway_class(gateway_name)
        gateway: BaseGateway = gateway_cls()
        initialized: bool = bool(gateway.init(setting if isinstance(setting, dict) else {}))
        if require_init and not initialized:
            return None
        return gateway
    except Exception as exc:
        _write_stderr(f"跳过网关 [{gateway_name}]: {type(exc).__name__}: {exc}")
        return None


def _canonical_gateway_name(raw: str) -> str:
    """按大小写无关匹配规范化网关名称，未匹配时原样返回。"""
    stripped: str = raw.strip()
    lowered: str = stripped.lower()
    for name in get_gateway_names():
        if name.lower() == lowered:
            return name
    return stripped


def _write_stderr(message: str) -> None:
    """将脱敏诊断信息写入 stderr，严禁触碰 stdout 协议通道。"""
    with suppress(OSError, ValueError):
        sys.stderr.write(f"[vnag-acp] {sanitize_diagnostic(message)}\n")
        sys.stderr.flush()
