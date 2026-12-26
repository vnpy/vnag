"""GUI AI 服务网关配置持久化与多网关实例化工厂。"""

from collections.abc import Iterable
import importlib.util
import os
from typing import Any, Final

from ..engine import AgentEngine
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways import get_gateway_class, get_gateway_names
from ..utility import load_json, save_json
from .setting import load_gateway_type

# 桌面环境可能导出的代理环境变量键与 SOCKS 协议前缀
_PROXY_ENV_KEYS: Final[tuple[str, ...]] = (
    "ALL_PROXY",
    "all_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
)
_ALL_PROXY_KEYS: Final[frozenset[str]] = frozenset({"ALL_PROXY", "all_proxy"})
_SOCKS_SCHEMES: Final[tuple[str, ...]] = ("socks5://", "socks5h://", "socks4://", "socks4a://")


def load_gateway_setting(gateway_type: str) -> dict[str, Any]:
    """从 connect_{gateway_type.lower()}.json 加载指定 gateway 的连接设置。"""
    filename: str = f"connect_{gateway_type.lower()}.json"
    return load_json(filename)


def save_gateway_setting(gateway_type: str, setting: dict[str, Any]) -> None:
    """将指定 gateway 的连接设置保存到 connect_{gateway_type.lower()}.json。"""
    filename: str = f"connect_{gateway_type.lower()}.json"
    save_json(filename, setting)


def create_gateway_by_type(
    gateway_type: str,
    setting: dict[str, Any] | None = None,
    *,
    require_init: bool = False,
) -> BaseGateway:
    """按指定厂商类型与连接配置实例化并初始化 Gateway；require_init=True 时初始化失败抛 ValueError。"""
    _normalize_socks_proxy_env()
    gateway_cls: type[BaseGateway] = get_gateway_class(gateway_type)
    config: dict[str, Any] = load_gateway_setting(gateway_type) if setting is None else dict(setting)
    gateway: BaseGateway = gateway_cls()
    ok: bool = bool(gateway.init(config))
    if require_init and not ok:
        raise ValueError(f"网关 [{gateway_type}] 初始化未通过，请检查必填连接参数")
    return gateway


def create_gateway() -> BaseGateway:
    """根据当前配置创建主 AI 服务接口实例（兼容首次启动尚未填密钥的空配置）。"""
    gateway_type: str = load_gateway_type()
    return create_gateway_by_type(gateway_type, require_init=False)


def register_configured_gateways(
    engine: AgentEngine,
    *,
    gateway_types: Iterable[str] | None = None,
) -> list[str]:
    """将磁盘上已保存有效配置且初始化通过的其余厂商网关注册进同一引擎（单网关失败不阻断启动）。"""
    registered: list[str] = []
    existing: set[str] = set(engine.list_gateways())
    candidates: Iterable[str] = get_gateway_names() if gateway_types is None else gateway_types

    for gateway_type in candidates:
        if gateway_type in existing:
            continue

        try:
            setting: Any = load_gateway_setting(gateway_type)
            if not isinstance(setting, dict) or not setting:
                continue
            gateway: BaseGateway = create_gateway_by_type(gateway_type, setting, require_init=True)
            engine.add_gateway(gateway_type, gateway)
            existing.add(gateway_type)
            registered.append(gateway_type)
        except Exception as exc:
            engine.gateway.write_log(
                sanitize_diagnostic(
                    f"跳过自动注册额外网关 [{gateway_type}]: {type(exc).__name__}: {exc}"
                )
            )

    return registered


def _normalize_socks_proxy_env() -> None:
    """
    兼容 Ubuntu/GNOME 桌面导出的 `socks://` 代理环境变量。

    - 已安装 `socksio` 时，将 `socks://` 规范化为 `httpx` 可识别的 `socks5://`；
    - 未安装 `socksio` 时，移除 `ALL_PROXY`/`all_proxy` 中的 SOCKS 兜底项，
      让 `httpx` 回退到 `HTTP_PROXY`/`HTTPS_PROXY` 或直连，避免 GUI 启动崩溃。
    """
    has_socksio: bool = importlib.util.find_spec("socksio") is not None
    for key in _PROXY_ENV_KEYS:
        value: str | None = os.environ.get(key)
        if not value:
            continue

        lowered: str = value.lower()
        if lowered.startswith("socks://"):
            if has_socksio:
                os.environ[key] = "socks5://" + value[len("socks://") :]
            elif key in _ALL_PROXY_KEYS:
                os.environ.pop(key, None)
        elif (
            not has_socksio
            and key in _ALL_PROXY_KEYS
            and lowered.startswith(_SOCKS_SCHEMES)
        ):
            os.environ.pop(key, None)
