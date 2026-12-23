"""GUI AI 服务网关配置持久化与多网关实例化工厂。"""

from collections.abc import Iterable
from typing import Any

from ..engine import AgentEngine
from ..gateway import BaseGateway, sanitize_diagnostic
from ..gateways import get_gateway_class, get_gateway_names
from ..utility import load_json, save_json
from .setting import load_gateway_type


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
    gateway_cls: type[BaseGateway] = get_gateway_class(gateway_type)
    cfg: dict[str, Any] = load_gateway_setting(gateway_type) if setting is None else dict(setting)
    gateway: BaseGateway = gateway_cls()
    ok: bool = bool(gateway.init(cfg))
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

    for gw_type in candidates:
        if gw_type in existing:
            continue
        try:
            setting: Any = load_gateway_setting(gw_type)
            if not isinstance(setting, dict) or not setting:
                continue
            gateway: BaseGateway = create_gateway_by_type(gw_type, setting, require_init=True)
            engine.add_gateway(gw_type, gateway)
            existing.add(gw_type)
            registered.append(gw_type)
        except Exception as exc:
            engine.gateway.write_log(
                sanitize_diagnostic(f"跳过自动注册额外网关 [{gw_type}]: {type(exc).__name__}: {exc}")
            )

    return registered
