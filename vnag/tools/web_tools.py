"""联网检索与网页正文抓取工具：统一提供 web_search 与 web_fetch。"""

from pathlib import Path
import threading
from typing import Any

import requests

from vnag.local import LocalTool
from vnag.object import ToolError
from vnag.tools._search import format_request_error, run_web_search
from vnag.utility import get_active_home_dir, load_json

SETTING_NAME: str = "tool_web.json"

_DEFAULT_SETTING: dict[str, str] = {
    "proxy": "",
}

# 默认配置（首次执行网页抓取工具时按需只读加载，不在导入期写盘）
setting: dict[str, str] = dict(_DEFAULT_SETTING)
_setting_loaded: bool = False
_setting_lock: threading.Lock = threading.Lock()


def _get_setting() -> dict[str, str]:
    """返回当前生效的网页工具配置；隔离上下文不共享全局状态。"""
    active_home: Path | None = get_active_home_dir()
    if active_home is not None:
        isolated: dict[str, str] = dict(_DEFAULT_SETTING)
        loaded: dict[str, Any] = load_json(SETTING_NAME, home_dir=active_home)
        for key, value in loaded.items():
            isolated[key] = "" if value is None else str(value)
        return isolated

    global _setting_loaded
    with _setting_lock:
        if _setting_loaded:
            return dict(setting)

    loaded = load_json(SETTING_NAME)
    with _setting_lock:
        if not _setting_loaded:
            for key, value in loaded.items():
                if not setting.get(key):
                    setting[key] = "" if value is None else str(value)
            _setting_loaded = True
        return dict(setting)


def _get_requests_proxies() -> dict[str, str] | None:
    """将当前代理配置转换为 requests 可接受的 proxies 参数。"""
    proxy: str = _get_setting().get("proxy", "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def web_search(
    query: str,
    count: int = 5,
    provider: str = "auto",
    freshness: str = "",
) -> dict[str, Any]:
    """
    执行联网搜索并返回结构化候选来源列表（包含标题、URL、摘要与来源提供方）。

    默认 `provider="auto"` 按 `.vnag/tool_search.json` 已配置的提供方自动路由并回退
    （支持 `serper`、`bocha`、`tavily`、`jina`；未配置任何搜索密钥时仍会尝试 `jina`）；
    `freshness` 仅对 `bocha` 生效（非空时 `auto` 优先尝试已配置的 `bocha`）。
    搜索结果仅用于发现候选来源，确认重要事实时请结合 `web_fetch` 阅读原文正文并交叉验证。
    """
    return run_web_search(
        query=query,
        count=count,
        provider=provider,
        freshness=freshness,
    )


def web_fetch(url: str) -> str:
    """
    通过 Jina Reader（`https://r.jina.ai/`）转发抓取指定网页 URL 并转换为适合阅读的 Markdown 正文。

    适用于在 `web_search` 发现候选来源后深读公开网页原文与交叉验证多个来源；
    因目标 URL 会经由第三方服务转发，请勿传入内网地址或含敏感凭据的链接。
    仅接受 `http://` 或 `https://` 网页链接；请求失败时显式报错且不回显代理或请求凭据。
    """
    cleaned_url: str = url.strip()
    if not cleaned_url or not cleaned_url.lower().startswith(("http://", "https://")):
        raise ToolError("url 必须是以 http:// 或 https:// 开头的有效网页链接。")

    try:
        jina_url: str = f"https://r.jina.ai/{cleaned_url}"
        response: requests.Response = requests.get(
            jina_url,
            timeout=30,
            proxies=_get_requests_proxies(),
        )
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as exc:
        raise ToolError(format_request_error("抓取网页内容", exc)) from None


# 注册工具
web_search_tool: LocalTool = LocalTool(web_search, concurrency_safe=True)

web_fetch_tool: LocalTool = LocalTool(web_fetch, concurrency_safe=True)
