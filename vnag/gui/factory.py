"""GUI AI 服务网关配置持久化与多网关实例化工厂。"""

from collections.abc import Iterable
from typing import Any

from ..engine import AgentEngine
from ..gateway import BaseGateway
from ..host.bootstrap import (
    create_gateway_by_type as create_gateway_by_type,
    load_gateway_setting as load_gateway_setting,
    register_configured_gateways as _register_configured_gateways,
)
from ..utility import save_json
from .setting import load_gateway_type


def save_gateway_setting(gateway_type: str, setting: dict[str, Any]) -> None:
    """将指定 gateway 的连接设置保存到 connect_{gateway_type.lower()}.json。"""
    filename: str = f"connect_{gateway_type.lower()}.json"
    save_json(filename, setting)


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
    return _register_configured_gateways(engine, gateway_types=gateway_types, on_warning=engine.gateway.write_log)
