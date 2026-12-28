"""联网搜索底层配置加载、受控错误脱敏与多 Provider（Serper / Bocha / Tavily / DeepSeek / Jina）路由辅助。"""

from collections.abc import Callable, Mapping
from pathlib import Path
import threading
from typing import Any, Final, Literal
from urllib.parse import quote

import requests

from ...object import ToolError
from ...utility import get_active_home_dir, load_json

SETTING_NAME: Final[str] = "tool_search.json"

# DeepSeek 搜索默认端点与接口上限
_DEEPSEEK_DEFAULT_BASE_URL: Final[str] = "https://api.deepseek.com"
_DEEPSEEK_MAX_COUNT: Final[int] = 50  # DeepSeek Search API 单次最大返回条数上限

# 默认搜索配置与提供方密钥字段映射
_DEFAULT_SETTING: Final[dict[str, str]] = {
    "bocha_key": "",
    "tavily_key": "",
    "serper_key": "",
    "deepseek_key": "",
    "deepseek_base_url": _DEEPSEEK_DEFAULT_BASE_URL,
    "jina_key": "",
    "proxy": "",
}

_PROVIDER_KEY_FIELDS: Final[dict[str, str]] = {
    "serper": "serper_key",
    "bocha": "bocha_key",
    "tavily": "tavily_key",
    "deepseek": "deepseek_key",
    "jina": "",  # 密钥可选，无密钥时 auto 仍会尝试作为兜底提供方
}

_SUPPORTED_PROVIDERS: Final[frozenset[str]] = frozenset(_PROVIDER_KEY_FIELDS)
_UNSUPPORTED_PROVIDER_ERROR: Final[str] = (
    "不支持的 provider，可选值为 auto、serper、tavily、bocha、deepseek、jina"
)

# 网络异常脱敏映射：ProxyError / SSLError 继承自 ConnectionError，须置于父类之前匹配；显式保留固定异常类名
_REQUEST_ERROR_HINTS: Final[tuple[tuple[type[Exception], str | None, str], ...]] = (
    (requests.exceptions.Timeout, None, "请求超时"),
    (requests.exceptions.ProxyError, "ProxyError", "代理连接失败"),
    (requests.exceptions.SSLError, "SSLError", "TLS 握手失败"),
    (requests.exceptions.ConnectionError, None, "网络连接失败"),
)

# 原始响应规范化回调签名
type _Normalizer = Callable[[dict[str, Any], int], list[dict[str, Any]]]


class _LazyStringSetting:
    """按需只读加载的字符串配置缓存；隔离上下文不共享全局状态，锁仅包裹内存操作。"""

    def __init__(self, filename: str, defaults: Mapping[str, str]) -> None:
        """初始化默认配置字典与同步锁（不在构造期读盘）。"""
        self._filename: str = filename
        self._defaults: dict[str, str] = dict(defaults)
        self.values: dict[str, str] = dict(defaults)
        self._loaded: bool = False
        self._lock: threading.Lock = threading.Lock()

    def get(self, target: dict[str, str] | None = None) -> dict[str, str]:
        """返回当前生效配置快照；存在活跃隔离目录时直接按目录独立读取。"""
        # 隔离运行目录独立读盘，既不污染也不复用全局配置缓存
        active_home: Path | None = get_active_home_dir()
        if active_home is not None:
            isolated: dict[str, str] = dict(self._defaults)
            loaded: dict[str, Any] = load_json(self._filename, home_dir=active_home)
            for key, value in loaded.items():
                isolated[key] = "" if value is None else str(value)
            return isolated

        store: dict[str, str] = self.values if target is None else target
        with self._lock:
            if self._loaded:
                return dict(store)

        # 磁盘读取严格在锁外执行，避免 I/O 阻塞其他并发工具线程
        loaded = load_json(self._filename)
        with self._lock:
            if not self._loaded:
                for key, value in loaded.items():
                    # 仅回填空值字段，避免磁盘配置覆盖调用方已显式注入的内存覆盖项
                    if not store.get(key):
                        store[key] = "" if value is None else str(value)
                self._loaded = True
            return dict(store)


# 默认配置（首次执行搜索时按需只读加载，不在导入期写盘）
_setting_store: _LazyStringSetting = _LazyStringSetting(SETTING_NAME, _DEFAULT_SETTING)
setting: dict[str, str] = _setting_store.values


def _get_setting() -> dict[str, str]:
    """返回当前生效的搜索配置；隔离上下文不共享全局状态。"""
    return _setting_store.get(setting)


def get_search_setting() -> dict[str, str]:
    """返回当前生效的搜索配置快照，供同包网页抓取工具按需复用密钥与端点。"""
    return _get_setting()


def _get_requests_proxies(
    config: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """将搜索代理配置转换为 requests 可接受的 proxies 参数。"""
    source: Mapping[str, str] = config if config is not None else _get_setting()
    proxy: str = source.get("proxy", "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def normalize_deepseek_base_url(raw_base: str) -> str:
    """规范化 DeepSeek API 基础地址，兼容误带 /v1、/v1/tools 或 /anthropic 后缀的配置。"""
    cleaned: str = raw_base.strip().rstrip("/")
    if not cleaned:
        return _DEEPSEEK_DEFAULT_BASE_URL

    for suffix in ("/anthropic/v1", "/anthropic", "/v1/tools", "/v1"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break
    return cleaned or _DEEPSEEK_DEFAULT_BASE_URL


def _extract_status_code(response: Any) -> int | None:
    """安全提取响应对象中的整数 HTTP 状态码（排除 bool）。"""
    status_code: Any = getattr(response, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    return None


def format_redirect_error(action: str, response: Any) -> str | None:
    """在禁用重定向后收到 3xx 响应时返回脱敏错误摘要，否则返回 None。"""
    status_code: int | None = _extract_status_code(response)
    if status_code is not None and 300 <= status_code < 400:
        return f"{action}失败: HTTP {status_code}（拒绝重定向）"
    return None


def format_request_error(action: str, exc: Exception) -> str:
    """生成受控且不含原始异常正文、URL 或代理凭据的网络错误摘要。"""
    # 仅提取状态码或固定异常类别，严禁拼接 str(exc) 以防回显 URL、代理账密或请求密钥
    if isinstance(exc, requests.exceptions.HTTPError):
        status_code: int | None = _extract_status_code(exc.response)
        if status_code is not None:
            return f"{action}失败: HTTP {status_code}"
        return f"{action}失败: HTTPError"

    for exc_type, label, reason in _REQUEST_ERROR_HINTS:
        if isinstance(exc, exc_type):
            return f"{action}失败: {label or type(exc).__name__}（{reason}）"

    if isinstance(exc, requests.exceptions.RequestException):
        return f"{action}失败: {type(exc).__name__}"
    if isinstance(exc, ValueError):
        return f"{action}失败: 响应不是有效的 JSON"
    return f"{action}失败: {type(exc).__name__}"


def _request_search_json(
    label: str,
    method: Literal["get", "post"],
    url: str,
    *,
    config: Mapping[str, str],
    timeout: int,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    allow_redirects: bool | None = None,
) -> dict[str, Any]:
    """发送搜索 HTTP 请求并校验顶层 JSON 对象，受控脱敏全部网络与解析异常。"""
    request_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "proxies": _get_requests_proxies(config),
    }
    if headers is not None:
        request_kwargs["headers"] = headers
    if payload is not None:
        request_kwargs["json"] = payload
    if allow_redirects is not None:
        request_kwargs["allow_redirects"] = allow_redirects

    request_fn = requests.post if method == "post" else requests.get
    try:
        response: requests.Response = request_fn(url, **request_kwargs)
        if allow_redirects is False:
            redirect_error: str | None = format_redirect_error(f"{label}请求", response)
            if redirect_error is not None:
                return {"error": redirect_error}

        response.raise_for_status()
        result: Any = response.json()
        if not isinstance(result, dict):
            return {"error": f"{label}响应格式无效"}
        return result
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {"error": format_request_error(f"{label}请求", exc)}


# 各搜索提供方 HTTP 请求封装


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

    return _request_search_json(
        "博查搜索",
        "post",
        "https://api.bochaai.com/v1/web-search",
        config=current,
        timeout=30,  # 单位：秒
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload={
            "query": query,
            "summary": summary,
            "freshness": freshness,
            "count": count,
        },
    )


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

    return _request_search_json(
        "Tavily 搜索",
        "post",
        "https://api.tavily.com/search",
        config=current,
        timeout=30,  # 单位：秒
        payload={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
        },
    )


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

    return _request_search_json(
        "Serper 搜索",
        "post",
        "https://google.serper.dev/search",
        config=current,
        timeout=30,  # 单位：秒
        headers={
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        },
        payload={"q": query, "num": num, "gl": gl},
    )


def _deepseek_search(
    query: str,
    count: int = 10,
    *,
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用 DeepSeek Search API（POST /v1/tools/search）返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    api_key: str = current.get("deepseek_key", "").strip()
    if not api_key:
        return {"error": "未配置 DeepSeek 搜索 API 密钥，请在 .vnag/tool_search.json 中配置"}

    base_url: str = normalize_deepseek_base_url(current.get("deepseek_base_url", ""))
    return _request_search_json(
        "DeepSeek 搜索",
        "post",
        f"{base_url}/v1/tools/search",
        config=current,
        timeout=30,  # 单位：秒
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload={
            "query": query,
            "count": min(count, _DEEPSEEK_MAX_COUNT),
            "need_content": False,
        },
        allow_redirects=False,  # 禁止跨跳转泄露 Bearer 凭据
    )


def _jina_search(
    query: str,
    *,
    with_content: bool = False,
    config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """调用 Jina Search API 返回原始 JSON 数据。"""
    current: Mapping[str, str] = config if config is not None else _get_setting()
    headers: dict[str, str] = {"Accept": "application/json"}

    api_key: str = current.get("jina_key", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    # 默认仅抓取标题、URL 与摘要元数据，降低响应体积与延迟
    if not with_content:
        headers["X-No-Content"] = "true"

    return _request_search_json(
        "Jina 搜索",
        "get",
        f"https://s.jina.ai/{quote(query)}",
        config=current,
        timeout=60,  # 单位：秒（Jina 搜索响应偏慢，放宽超时）
        headers=headers,
    )


# 搜索响应规范化辅助


def _as_text(value: Any) -> str:
    """将任意值转换为去首尾空白的文本。"""
    if value is None:
        return ""
    return str(value).strip()


def _pick_field(item: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    """按候选字段顺序返回首个真值字段；全部为假值时保留末字段原始值。"""
    for key in keys[:-1]:
        value: Any = item.get(key)
        if value:
            return value
    return item.get(keys[-1])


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


def _collect_results(
    candidates: list[Any],
    count: int,
    *,
    source: str,
    title_keys: tuple[str, ...],
    url_keys: tuple[str, ...],
    snippet_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    """从原始结果列表中提取并规范化最多 count 条有效候选来源。"""
    normalized: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        result: dict[str, Any] | None = _build_result(
            title=_pick_field(item, title_keys),
            url=_pick_field(item, url_keys),
            snippet=_pick_field(item, snippet_keys),
            source=source,
            rank=len(normalized) + 1,
        )
        if result is not None:
            normalized.append(result)
            if len(normalized) >= count:
                break
    return normalized


def _normalize_serper_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 Serper 响应；缺失或非列表的 organic 字段视为响应畸形。"""
    organic: Any = raw.get("organic")
    if not isinstance(organic, list):
        raise ValueError("Serper 搜索响应缺少有效的 organic 列表")

    return _collect_results(
        organic,
        count,
        source="serper",
        title_keys=("title",),
        url_keys=("link",),
        snippet_keys=("snippet",),
    )


def _normalize_tavily_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 Tavily 响应；缺失或非列表的 results 字段视为响应畸形。"""
    results: Any = raw.get("results")
    if not isinstance(results, list):
        raise ValueError("Tavily 搜索响应缺少有效的 results 列表")

    return _collect_results(
        results,
        count,
        source="tavily",
        title_keys=("title",),
        url_keys=("url",),
        snippet_keys=("content",),
    )


def _normalize_bocha_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化博查响应；异常业务状态码或缺失结果列表视为响应畸形。"""
    if "code" in raw and raw["code"] not in (200, "200", 0, "0"):
        raise ValueError("博查搜索返回异常状态码")

    data: Any = raw.get("data")
    if not isinstance(data, dict):
        raise ValueError("博查搜索响应缺少有效的 data 对象")

    # 兼容博查响应中 webPages 为 {"value": [...]} 对象或直接返回列表两种结构
    web_pages: Any = data.get("webPages")
    if isinstance(web_pages, dict):
        candidates: Any = web_pages.get("value")
    elif isinstance(web_pages, list):
        candidates = web_pages
    else:
        candidates = None

    if not isinstance(candidates, list):
        raise ValueError("博查搜索响应缺少有效的 webPages 结果列表")

    return _collect_results(
        candidates,
        count,
        source="bocha",
        title_keys=("name", "title"),
        url_keys=("url", "link"),
        snippet_keys=("snippet", "summary"),
    )


def _normalize_deepseek_results(raw: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """校验并规范化 DeepSeek 搜索响应；缺失或非列表的 results 字段视为响应畸形。"""
    results: Any = raw.get("results")
    if not isinstance(results, list):
        raise ValueError("DeepSeek 搜索响应缺少有效的 results 列表")

    return _collect_results(
        results,
        count,
        source="deepseek",
        title_keys=("title",),
        url_keys=("url",),
        snippet_keys=("snippet", "summary"),
    )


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

    return _collect_results(
        candidates,
        count,
        source="jina",
        title_keys=("title",),
        url_keys=("url",),
        snippet_keys=("description", "content"),
    )


def get_auto_providers(
    freshness: str,
    *,
    config: Mapping[str, str] | None = None,
) -> list[str]:
    """根据配置快照和时效参数返回 auto 模式下的 provider 尝试顺序。"""
    current_setting: Mapping[str, str] = config if config is not None else _get_setting()
    # freshness 仅博查支持，非空时优先尝试博查；否则按 serper -> bocha -> tavily -> deepseek -> jina 顺序回退
    ordered: tuple[str, ...] = (
        ("bocha", "serper", "tavily", "deepseek", "jina")
        if freshness.strip()
        else ("serper", "bocha", "tavily", "deepseek", "jina")
    )
    return [
        provider_name
        for provider_name in ordered
        if not _PROVIDER_KEY_FIELDS[provider_name]
        or current_setting.get(_PROVIDER_KEY_FIELDS[provider_name], "").strip()
    ]


def run_search_provider(
    query: str,
    count: int,
    provider_name: str,
    freshness: str,
    *,
    config: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], _Normalizer]:
    """执行单个 provider 搜索并返回原始结果与规范化函数。"""
    match provider_name:
        case "serper":
            return (
                _serper_search(query=query, num=count, config=config),
                _normalize_serper_results,
            )
        case "tavily":
            return (
                _tavily_search(query=query, max_results=count, config=config),
                _normalize_tavily_results,
            )
        case "bocha":
            return (
                _bocha_search(
                    query=query,
                    count=count,
                    summary=True,
                    freshness=freshness or "noLimit",
                    config=config,
                ),
                _normalize_bocha_results,
            )
        case "deepseek":
            return (
                _deepseek_search(query=query, count=count, config=config),
                _normalize_deepseek_results,
            )
        case "jina":
            return (
                _jina_search(query=query, with_content=False, config=config),
                _normalize_jina_results,
            )
        case _:
            raise ToolError(_UNSUPPORTED_PROVIDER_ERROR)


def _execute_single_provider(
    query: str,
    count: int,
    provider_name: str,
    freshness: str,
    config: Mapping[str, str],
) -> tuple[list[dict[str, Any]] | None, str]:
    """执行单个 provider 并校验规范化；失败时返回 `(None, 错误信息)`。"""
    raw, normalize = run_search_provider(
        query=query,
        count=count,
        provider_name=provider_name,
        freshness=freshness,
        config=config,
    )
    if "error" in raw:
        return None, _as_text(raw.get("error"))

    try:
        return normalize(raw, count), ""
    except ValueError as exc:
        return None, str(exc)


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

    # 显式指定单一 provider：直接执行并严格报错，不回退
    if provider_name != "auto":
        if provider_name not in _SUPPORTED_PROVIDERS:
            raise ToolError(_UNSUPPORTED_PROVIDER_ERROR)

        results, error_message = _execute_single_provider(
            cleaned_query,
            count,
            provider_name,
            cleaned_freshness,
            config,
        )
        if results is None:
            raise ToolError(error_message)

        return {
            "query": cleaned_query,
            "provider": provider_name,
            "results": results,
        }

    # auto 模式：按配置快照顺序依次尝试，区分畸形失败与合法空列表
    attempted_providers: list[str] = []
    last_error: str = "未找到可用的搜索 provider"
    had_success: bool = False

    for auto_provider in get_auto_providers(cleaned_freshness, config=config):
        attempted_providers.append(auto_provider)
        results, error_message = _execute_single_provider(
            cleaned_query,
            count,
            auto_provider,
            cleaned_freshness,
            config,
        )
        if results is None:
            last_error = error_message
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

    # 至少有一个提供方成功响应但均为空结果时返回合法空列表，不视为工具错误
    if had_success:
        return {
            "query": cleaned_query,
            "provider": "auto",
            "results": [],
            "attempted_providers": attempted_providers,
        }
    raise ToolError(last_error)
