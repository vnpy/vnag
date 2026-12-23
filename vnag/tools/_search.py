"""联网搜索底层配置加载、受控错误脱敏与多 Provider（Serper / Bocha / Tavily / Jina）路由辅助。"""

from collections.abc import Callable, Mapping
from pathlib import Path
import threading
from typing import Any, Final
from urllib.parse import quote

import requests

from vnag.object import ToolError
from vnag.utility import get_active_home_dir, load_json

SETTING_NAME: str = "tool_search.json"

_DEFAULT_SETTING: dict[str, str] = {
    "bocha_key": "",
    "tavily_key": "",
    "serper_key": "",
    "jina_key": "",
    "proxy": "",
}
_PROVIDER_KEY_FIELDS: Final[dict[str, str]] = {
    "serper": "serper_key",
    "bocha": "bocha_key",
    "tavily": "tavily_key",
    "jina": "",
}
_SUPPORTED_PROVIDERS: Final[frozenset[str]] = frozenset(_PROVIDER_KEY_FIELDS.keys())

# 默认配置（首次执行搜索时按需只读加载，不在导入期写盘）
setting: dict[str, str] = dict(_DEFAULT_SETTING)
_setting_loaded: bool = False
_setting_lock: threading.Lock = threading.Lock()


def _get_setting() -> dict[str, str]:
    """返回当前生效的搜索配置；隔离上下文不共享全局状态。"""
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


def _get_requests_proxies(
    config: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """将搜索代理配置转换为 requests 可接受的 proxies 参数。"""
    source: Mapping[str, str] = config if config is not None else _get_setting()
    proxy: str = source.get("proxy", "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def format_request_error(action: str, exc: Exception) -> str:
    """生成受控且不含原始异常正文、URL 或代理凭据的网络错误摘要。"""
    if isinstance(exc, requests.exceptions.HTTPError):
        response: requests.Response | None = exc.response
        status_code: int | None = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            return f"{action}失败: HTTP {status_code}"
        return f"{action}失败: HTTPError"
    if isinstance(exc, requests.exceptions.Timeout):
        return f"{action}失败: {type(exc).__name__}（请求超时）"
    if isinstance(exc, requests.exceptions.ProxyError):
        return f"{action}失败: ProxyError（代理连接失败）"
    if isinstance(exc, requests.exceptions.SSLError):
        return f"{action}失败: SSLError（TLS 握手失败）"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return f"{action}失败: {type(exc).__name__}（网络连接失败）"
    if isinstance(exc, requests.exceptions.RequestException):
        return f"{action}失败: {type(exc).__name__}"
    if isinstance(exc, ValueError):
        return f"{action}失败: 响应不是有效的 JSON"
    return f"{action}失败: {type(exc).__name__}"


def _bocha_search(
    query: str,
    count: int = 10,
    *,
    summary: bool = True,
    freshness: str = "noLimit",
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用博查 Web Search API 返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    api_key: str = current.get("bocha_key", "")
    if not api_key:
        return {"error": "未配置博查 API 密钥，请在 .vnag/tool_search.json 中配置"}

    url: str = "https://api.bochaai.com/v1/web-search"
    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, str | int | bool] = {
        "query": query,
        "summary": summary,
        "freshness": freshness,
        "count": count,
    }

    try:
        resp: requests.Response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
            proxies=_get_requests_proxies(current),
        )
        resp.raise_for_status()
        result: Any = resp.json()
        if not isinstance(result, dict):
            return {"error": "博查搜索响应格式无效"}
        return result
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {"error": format_request_error("博查搜索请求", exc)}


def _tavily_search(
    query: str,
    max_results: int = 10,
    *,
    search_depth: str = "basic",
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用 Tavily Search API 返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    api_key: str = current.get("tavily_key", "")
    if not api_key:
        return {"error": "未配置 Tavily API 密钥，请在 .vnag/tool_search.json 中配置"}

    url: str = "https://api.tavily.com/search"
    payload: dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth,
    }

    try:
        resp: requests.Response = requests.post(
            url,
            json=payload,
            timeout=30,
            proxies=_get_requests_proxies(current),
        )
        resp.raise_for_status()
        result: Any = resp.json()
        if not isinstance(result, dict):
            return {"error": "Tavily 搜索响应格式无效"}
        return result
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {"error": format_request_error("Tavily 搜索请求", exc)}


def _serper_search(
    query: str,
    num: int = 10,
    *,
    gl: str = "cn",
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用 Serper Google Search API 返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    api_key: str = current.get("serper_key", "")
    if not api_key:
        return {"error": "未配置 Serper API 密钥，请在 .vnag/tool_search.json 中配置"}

    url: str = "https://google.serper.dev/search"
    headers: dict[str, str] = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {"q": query, "num": num, "gl": gl}

    try:
        resp: requests.Response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
            proxies=_get_requests_proxies(current),
        )
        resp.raise_for_status()
        result: Any = resp.json()
        if not isinstance(result, dict):
            return {"error": "Serper 搜索响应格式无效"}
        return result
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {"error": format_request_error("Serper 搜索请求", exc)}


def _jina_search(
    query: str,
    *,
    with_content: bool = False,
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用 Jina Search API 返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    url: str = f"https://s.jina.ai/{quote(query)}"
    headers: dict[str, str] = {"Accept": "application/json"}

    api_key: str = current.get("jina_key", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if not with_content:
        headers["X-No-Content"] = "true"

    try:
        resp: requests.Response = requests.get(
            url,
            headers=headers,
            timeout=60,
            proxies=_get_requests_proxies(current),
        )
        resp.raise_for_status()
        result: Any = resp.json()
        if not isinstance(result, dict):
            return {"error": "Jina 搜索响应格式无效"}
        return result
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {"error": format_request_error("Jina 搜索请求", exc)}


def _as_text(value: Any) -> str:
    """将任意值转换为去首尾空白的文本。"""
    if value is None:
        return ""
    return str(value).strip()


def _build_result(
    *,
    title: Any,
    url: Any,
    snippet: Any,
    source: str,
    rank: int,
) -> dict[str, Any] | None:
    """构造统一的搜索结果项，缺少 URL 时丢弃。"""
    normalized_url: str = _as_text(url)
    if not normalized_url:
        return None

    return {
        "title": _as_text(title),
        "url": normalized_url,
        "snippet": _as_text(snippet),
        "source": source,
        "rank": rank,
    }


def _normalize_serper_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 Serper 响应；缺失或非列表的 organic 字段视为响应畸形。"""
    organic: Any = raw.get("organic")
    if not isinstance(organic, list):
        raise ValueError("Serper 搜索响应缺少有效的 organic 列表")

    normalized: list[dict[str, Any]] = []
    for item in organic:
        if not isinstance(item, dict):
            continue
        result: dict[str, Any] | None = _build_result(
            title=item.get("title"),
            url=item.get("link"),
            snippet=item.get("snippet"),
            source="serper",
            rank=len(normalized) + 1,
        )
        if result:
            normalized.append(result)
        if len(normalized) >= count:
            break
    return normalized


def _normalize_tavily_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 Tavily 响应；缺失或非列表的 results 字段视为响应畸形。"""
    results: Any = raw.get("results")
    if not isinstance(results, list):
        raise ValueError("Tavily 搜索响应缺少有效的 results 列表")

    normalized: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        result: dict[str, Any] | None = _build_result(
            title=item.get("title"),
            url=item.get("url"),
            snippet=item.get("content"),
            source="tavily",
            rank=len(normalized) + 1,
        )
        if result:
            normalized.append(result)
        if len(normalized) >= count:
            break
    return normalized


def _normalize_bocha_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化博查响应；异常业务状态码或缺失结果列表视为响应畸形。"""
    if "code" in raw and raw["code"] not in (200, "200", 0, "0"):
        raise ValueError("博查搜索返回异常状态码")

    data: Any = raw.get("data")
    if not isinstance(data, dict):
        raise ValueError("博查搜索响应缺少有效的 data 对象")

    web_pages: Any = data.get("webPages")
    if isinstance(web_pages, dict):
        candidates: Any = web_pages.get("value")
    elif isinstance(web_pages, list):
        candidates = web_pages
    else:
        candidates = None

    if not isinstance(candidates, list):
        raise ValueError("博查搜索响应缺少有效的 webPages 结果列表")

    normalized: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        result: dict[str, Any] | None = _build_result(
            title=item.get("name") or item.get("title"),
            url=item.get("url") or item.get("link"),
            snippet=item.get("snippet") or item.get("summary"),
            source="bocha",
            rank=len(normalized) + 1,
        )
        if result:
            normalized.append(result)
        if len(normalized) >= count:
            break
    return normalized


def _normalize_jina_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 Jina 响应；异常状态码或缺失结果列表视为响应畸形。"""
    if "code" in raw and raw["code"] not in (200, "200"):
        raise ValueError("Jina 搜索返回异常状态码")

    if "data" in raw:
        candidates: Any = raw["data"]
    elif "results" in raw:
        candidates = raw["results"]
    else:
        candidates = None

    if not isinstance(candidates, list):
        raise ValueError("Jina 搜索响应缺少有效的 data 列表")

    normalized: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        result: dict[str, Any] | None = _build_result(
            title=item.get("title"),
            url=item.get("url"),
            snippet=item.get("description") or item.get("content"),
            source="jina",
            rank=len(normalized) + 1,
        )
        if result:
            normalized.append(result)
        if len(normalized) >= count:
            break
    return normalized


def get_auto_providers(
    freshness: str,
    *,
    config: Mapping[str, str] | None = None,
) -> list[str]:
    """根据配置快照和时效参数返回 auto 模式下的 provider 尝试顺序。"""
    current_setting: Mapping[str, str] = config if config is not None else _get_setting()
    ordered: tuple[str, ...] = (
        ("bocha", "serper", "tavily", "jina")
        if freshness.strip()
        else ("serper", "bocha", "tavily", "jina")
    )
    return [
        provider_name
        for provider_name in ordered
        if not _PROVIDER_KEY_FIELDS[provider_name]
        or current_setting.get(_PROVIDER_KEY_FIELDS[provider_name])
    ]


def run_search_provider(
    query: str,
    count: int,
    provider_name: str,
    freshness: str,
    *,
    config: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], Callable[[dict[str, Any], int], list[dict[str, Any]]]]:
    """执行单个 provider 搜索并返回原始结果与规范化函数。"""
    if provider_name == "serper":
        return (
            _serper_search(query=query, num=count, config=config),
            _normalize_serper_results,
        )

    if provider_name == "tavily":
        return (
            _tavily_search(query=query, max_results=count, config=config),
            _normalize_tavily_results,
        )

    if provider_name == "bocha":
        effective_freshness: str = freshness or "noLimit"
        return (
            _bocha_search(
                query=query,
                count=count,
                summary=True,
                freshness=effective_freshness,
                config=config,
            ),
            _normalize_bocha_results,
        )

    if provider_name == "jina":
        return (
            _jina_search(query=query, with_content=False, config=config),
            _normalize_jina_results,
        )

    raise ToolError("不支持的 provider，可选值为 auto、serper、tavily、bocha、jina")


def run_web_search(
    query: str,
    count: int = 5,
    provider: str = "auto",
    freshness: str = "",
) -> dict[str, Any]:
    """执行统一联网搜索与自动回退路由，返回规范化候选来源；入参非法或全部失败时抛出 ToolError。"""
    cleaned_query: str = query.strip()
    if not cleaned_query:
        raise ToolError("query 不能为空。")
    if isinstance(count, bool) or count <= 0:
        raise ToolError("count 必须大于 0。")

    provider_name: str = provider.strip().lower() or "auto"
    cleaned_freshness: str = freshness.strip()
    config: dict[str, str] = _get_setting()

    if provider_name == "auto":
        attempted_providers: list[str] = []
        last_error: str = "未找到可用的搜索 provider"
        had_success: bool = False

        for auto_provider in get_auto_providers(cleaned_freshness, config=config):
            attempted_providers.append(auto_provider)
            raw, normalize = run_search_provider(
                query=cleaned_query,
                count=count,
                provider_name=auto_provider,
                freshness=cleaned_freshness,
                config=config,
            )
            if "error" in raw:
                last_error = _as_text(raw.get("error"))
                continue

            try:
                results: list[dict[str, Any]] = normalize(raw, count)
            except ValueError as exc:
                last_error = str(exc)
                continue

            had_success = True
            if results:
                return {
                    "query": cleaned_query,
                    "provider": auto_provider,
                    "results": results,
                    "attempted_providers": attempted_providers,
                }

            last_error = f"{auto_provider} 未返回可用结果"

        if had_success:
            return {
                "query": cleaned_query,
                "provider": "auto",
                "results": [],
                "attempted_providers": attempted_providers,
            }
        raise ToolError(last_error)

    if provider_name not in _SUPPORTED_PROVIDERS:
        raise ToolError("不支持的 provider，可选值为 auto、serper、tavily、bocha、jina")

    raw, normalize = run_search_provider(
        query=cleaned_query,
        count=count,
        provider_name=provider_name,
        freshness=cleaned_freshness,
        config=config,
    )
    if "error" in raw:
        raise ToolError(_as_text(raw.get("error")))

    try:
        results = normalize(raw, count)
    except ValueError as exc:
        raise ToolError(str(exc)) from None

    return {
        "query": cleaned_query,
        "provider": provider_name,
        "results": results,
    }
