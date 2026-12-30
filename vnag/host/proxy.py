"""四个宿主在网关初始化前共用的 SOCKS 代理检查。"""


from importlib.util import find_spec
import os
from typing import Any
from urllib.parse import urlsplit


class ProxyError(ValueError):
    """代理不可用时，主网关不能改走直连或回退到其他厂商。"""


def _normalize_proxy(value: str) -> str:
    """只处理 SOCKS 协议，诊断中不包含可能带凭据的地址。"""
    if not isinstance(value, str):
        raise ProxyError("代理地址应为字符串")
    if not value.lower().startswith("socks"):
        return value

    try:
        url = urlsplit(value)
        if url.scheme not in ("socks", "socks5", "socks5h") or not url.hostname or url.port == 0:
            raise ValueError
    except ValueError:
        raise ProxyError("SOCKS 地址或协议无效（不支持 SOCKS4），请使用 socks5:// 或 socks5h://") from None

    if find_spec("socksio") is None:
        raise ProxyError('SOCKS 代理缺少依赖，请运行 pip install "httpx[socks]"')

    return url._replace(scheme="socks5").geturl() if url.scheme == "socks" else value


def prepare_gateway_proxy(setting: dict[str, Any]) -> dict[str, Any]:
    """显式代理优先。使用环境代理时，全部检查通过后才改写旧协议前缀。"""
    if proxy := setting.get("proxy"):
        return {**setting, "proxy": _normalize_proxy(proxy)}

    changes = {
        key: _normalize_proxy(value) for key, value in os.environ.items()
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"} and value.lower().startswith("socks")
    }
    os.environ.update(changes)
    return setting
