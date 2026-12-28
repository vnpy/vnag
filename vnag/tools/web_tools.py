"""联网检索与网页正文抓取工具：统一提供 web_search 与 web_fetch。"""

from dataclasses import dataclass
from typing import Any, Final

import requests

from ..local import LocalTool
from ..object import ToolError
from .helpers.web_search import (
    _get_requests_proxies as _build_requests_proxies,
    _LazyStringSetting,
    format_redirect_error,
    format_request_error,
    get_search_setting,
    normalize_deepseek_base_url,
    run_web_search,
)

# 配置文件与抓取默认参数
SETTING_NAME: Final[str] = "tool_web.json"
_FETCH_TIMEOUT_SECONDS: Final[int] = 30  # 单次网页抓取超时上限（秒）
_FETCH_PROVIDERS: Final[frozenset[str]] = frozenset({"deepseek", "jina"})
_UNSUPPORTED_FETCH_PROVIDER_ERROR: Final[str] = (
    "不支持的 provider，可选值为 auto、deepseek、jina"
)

# 默认配置字段（空字符串表示未配置，缺失密钥时按需回退复用 tool_search.json）
_DEFAULT_SETTING: Final[dict[str, str]] = {
    "proxy": "",
    "deepseek_key": "",
    "deepseek_base_url": "",
    "jina_key": "",
}

# 默认配置（首次执行网页抓取工具时按需只读加载，不在导入期写盘）
_setting_store: _LazyStringSetting = _LazyStringSetting(SETTING_NAME, _DEFAULT_SETTING)
setting: dict[str, str] = _setting_store.values


def web_search(
    query: str,
    count: int = 5,
    provider: str = "auto",
    freshness: str = "",
) -> dict[str, Any]:
    """
    执行联网搜索并返回结构化候选来源列表（包含标题、URL、摘要与来源提供方）。

    默认 `provider="auto"` 按 `.vnag/tool_search.json` 已配置的提供方自动路由并回退
    （支持 `serper`、`bocha`、`tavily`、`deepseek`、`jina`；未配置任何搜索密钥时仍会尝试 `jina`）；
    `freshness` 仅对 `bocha` 生效（非空时 `auto` 优先尝试已配置的 `bocha`）。
    搜索结果仅用于发现候选来源，确认重要事实时请结合 `web_fetch` 阅读原文正文并交叉验证。
    """
    return run_web_search(
        query=query,
        count=count,
        provider=provider,
        freshness=freshness,
    )


def web_fetch(url: str, provider: str = "auto") -> str:
    """
    抓取指定网页 URL 并转为 Markdown 正文，适用于 `web_search` 发现来源后深读原文。

    默认 `provider="auto"` 在已配置 `deepseek_key` 时优先调用 DeepSeek Fetch，失败回退至 Jina Reader（`https://r.jina.ai/`）；
    也可显式指定 `deepseek` 或 `jina`。仅接受公开 `http://` 或 `https://` 链接，勿传内网或含凭据 URL。
    """
    cleaned_url: str = url.strip()
    if not cleaned_url or not cleaned_url.lower().startswith(("http://", "https://")):
        raise ToolError("url 必须是以 http:// 或 https:// 开头的有效网页链接。")

    provider_name: str = provider.strip().lower() or "auto"
    if provider_name != "auto" and provider_name not in _FETCH_PROVIDERS:
        raise ToolError(_UNSUPPORTED_FETCH_PROVIDER_ERROR)

    options: _FetchOptions = _resolve_fetch_options(provider_name)

    # 显式指定单一提供方：直接执行并严格报错，不回退
    if provider_name != "auto":
        content, error_message = _execute_fetch_provider(cleaned_url, provider_name, options)
        if content is None:
            raise ToolError(error_message)
        return content

    # auto 模式：已配置 deepseek_key 时优先尝试 DeepSeek Fetch，失败回退至 Jina Reader
    candidates: tuple[str, ...] = ("deepseek", "jina") if options.deepseek_key else ("jina",)
    last_error: str = "未找到可用的网页抓取 provider"

    for candidate in candidates:
        content, error_message = _execute_fetch_provider(cleaned_url, candidate, options)
        if content is not None:
            return content
        last_error = error_message

    raise ToolError(last_error)


# 注册工具
web_search_tool: LocalTool = LocalTool(web_search, concurrency_safe=True, read_only=True)

web_fetch_tool: LocalTool = LocalTool(web_fetch, concurrency_safe=True, read_only=True)


# 内部配置解析与提供方请求实现


@dataclass(frozen=True, slots=True)
class _FetchOptions:
    """单次网页抓取生效的代理与提供方凭据快照。"""

    proxies: dict[str, str] | None
    deepseek_key: str
    deepseek_base_url: str
    jina_key: str


def _get_setting() -> dict[str, str]:
    """返回当前生效的网页工具配置；隔离上下文不共享全局状态。"""
    return _setting_store.get(setting)


def _get_requests_proxies() -> dict[str, str] | None:
    """将当前代理配置转换为 requests 可接受的 proxies 参数。"""
    return _build_requests_proxies(_get_setting())


def _resolve_fetch_options(provider_name: str) -> _FetchOptions:
    """解析本次抓取生效的代理与鉴权快照；仅对当前路由所需且 tool_web.json 未填的密钥复用 tool_search.json。"""
    web_config: dict[str, str] = _get_setting()
    web_deepseek_key: str = web_config.get("deepseek_key", "").strip()
    web_deepseek_base_url: str = web_config.get("deepseek_base_url", "").strip()
    web_jina_key: str = web_config.get("jina_key", "").strip()

    need_deepseek: bool = provider_name in ("auto", "deepseek")
    need_jina: bool = provider_name in ("auto", "jina")
    need_search_fallback: bool = (need_deepseek and not web_deepseek_key) or (need_jina and not web_jina_key)
    search_config: dict[str, str] = get_search_setting() if need_search_fallback else {}

    # tool_web.json 显式提供 deepseek_key 时仅配对其自身 base_url，避免把独立密钥发往 tool_search.json 的自定义域名
    if web_deepseek_key:
        deepseek_key: str = web_deepseek_key
        deepseek_base_url: str = web_deepseek_base_url
    elif need_deepseek:
        deepseek_key = search_config.get("deepseek_key", "").strip()
        deepseek_base_url = web_deepseek_base_url or search_config.get("deepseek_base_url", "").strip()
    else:
        deepseek_key = ""
        deepseek_base_url = ""

    jina_key: str = web_jina_key or (search_config.get("jina_key", "").strip() if need_jina else "")
    return _FetchOptions(
        proxies=_build_requests_proxies(web_config),
        deepseek_key=deepseek_key,
        deepseek_base_url=normalize_deepseek_base_url(deepseek_base_url),
        jina_key=jina_key,
    )


def _execute_fetch_provider(
    url: str,
    provider_name: str,
    options: _FetchOptions,
) -> tuple[str | None, str]:
    """按名称分派至对应网页抓取提供方；失败返回 `(None, 脱敏错误摘要)`。"""
    match provider_name:
        case "deepseek":
            return _fetch_via_deepseek(url, options)
        case "jina":
            return _fetch_via_jina(url, options)
        case _:
            return None, _UNSUPPORTED_FETCH_PROVIDER_ERROR


def _fetch_via_deepseek(url: str, options: _FetchOptions) -> tuple[str | None, str]:
    """调用 DeepSeek Fetch API（POST /v1/tools/fetch）抓取页面 Markdown 正文。"""
    if not options.deepseek_key:
        return (
            None,
            "未配置 DeepSeek 网页抓取 API 密钥，请在 .vnag/tool_web.json 或 .vnag/tool_search.json 中配置",
        )

    try:
        response: requests.Response = requests.post(
            f"{options.deepseek_base_url}/v1/tools/fetch",
            timeout=_FETCH_TIMEOUT_SECONDS,
            proxies=options.proxies,
            headers={
                "Authorization": f"Bearer {options.deepseek_key}",
                "Content-Type": "application/json",
            },
            json={"url": url},
            allow_redirects=False,  # 禁止跨跳转泄露 Bearer 凭据
        )
        redirect_error: str | None = format_redirect_error("DeepSeek 抓取网页内容", response)
        if redirect_error is not None:
            return None, redirect_error

        response.raise_for_status()
        payload: Any = response.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        return None, format_request_error("DeepSeek 抓取网页内容", exc)

    if not isinstance(payload, dict):
        return None, "DeepSeek 抓取网页内容失败: 响应格式无效"

    content: Any = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        return None, "DeepSeek 抓取网页内容失败: 未返回有效正文"

    return content, ""


def _fetch_via_jina(url: str, options: _FetchOptions) -> tuple[str | None, str]:
    """经由 Jina Reader（https://r.jina.ai/）抓取网页 Markdown 正文。"""
    request_kwargs: dict[str, Any] = {
        "timeout": _FETCH_TIMEOUT_SECONDS,
        "proxies": options.proxies,
    }
    if options.jina_key:
        request_kwargs["headers"] = {"Authorization": f"Bearer {options.jina_key}"}

    try:
        response: requests.Response = requests.get(
            f"https://r.jina.ai/{url}",
            **request_kwargs,
        )
        response.raise_for_status()
        return response.text, ""
    except requests.exceptions.RequestException as exc:
        return None, format_request_error("抓取网页内容", exc)
