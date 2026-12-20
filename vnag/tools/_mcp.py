"""MCP 纯同步内部辅助：配置解析、官方 SDK 延迟导入、路由快照与结果格式化。"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from ..gateway import sanitize_diagnostic
from ..object import ToolError, ToolSchema
from ..utility import load_json


McpTransport = Literal["stdio", "streamable_http", "sse"]

_TRANSPORT_ALIASES: dict[str, McpTransport] = {
    "stdio": "stdio",
    "sse": "sse",
    "http": "streamable_http",
    "streamable-http": "streamable_http",
    "streamable_http": "streamable_http",
    "streamablehttp": "streamable_http",
}


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """单个 MCP 服务器的标准化连接配置。"""

    name: str
    transport: McpTransport
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] | None = None
    cwd: str | None = None
    url: str = ""
    headers: dict[str, str] | None = None
    timeout: float | None = None
    sse_read_timeout: float | None = None


@dataclass(frozen=True, slots=True)
class McpSdk:
    """延迟导入的官方 MCP SDK 组件集合。"""

    client_session: Any
    stdio_server_parameters: Any
    stdio_client: Any
    sse_client: Any
    streamable_http_client: Any


def validate_positive_timeout(value: Any, name: str) -> float:
    """校验超时参数为有限正数并返回 float。"""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} 必须为正数，实际为 {type(value).__name__}")
    result: float = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} 必须为有限正数，实际为 {value!r}")
    return result


def resolve_timeout(timeout: float | None, default: float) -> float:
    """解析可选超时参数：未指定时返回默认值，指定时校验为有限正数。"""
    return default if timeout is None else validate_positive_timeout(timeout, "timeout")


def _validate_str_dict(value: Any, field_name: str, server_name: str) -> dict[str, str] | None:
    """校验可选字符串字典字段并返回浅拷贝。"""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"MCP 服务 [{server_name}] 的 {field_name} 必须为对象")
    cleaned: dict[str, str] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"MCP 服务 [{server_name}] 的 {field_name} 键值必须为字符串")
        cleaned[k] = v
    return cleaned


def _resolve_transport(server_name: str, entry: dict[str, Any]) -> McpTransport:
    """根据显式 transport/type 字段或 command/url 推导 MCP 传输协议。"""
    raw_transport: Any = entry.get("transport") if "transport" in entry else entry.get("type")
    if raw_transport is not None:
        if not isinstance(raw_transport, str):
            raise ValueError(f"MCP 服务 [{server_name}] 的 transport 必须为字符串")
        normalized: McpTransport | None = _TRANSPORT_ALIASES.get(raw_transport.strip().lower())
        if normalized is None:
            raise ValueError(f"MCP 服务 [{server_name}] 使用了不支持的传输协议: {raw_transport!r}")
        return normalized

    if "command" in entry and entry["command"] is not None:
        return "stdio"
    if "url" in entry and entry["url"] is not None:
        raw_url: Any = entry["url"]
        if isinstance(raw_url, str) and urlparse(raw_url).path.rstrip("/").endswith("/sse"):
            return "sse"
        return "streamable_http"

    raise ValueError(f"MCP 服务 [{server_name}] 缺少 command 或 url 配置")


def parse_single_server_config(raw_name: Any, entry: Any) -> McpServerConfig:
    """解析并校验单个 MCP 服务器配置项。"""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("MCP 服务名称必须为非空字符串")
    server_name: str = raw_name.strip()
    if not isinstance(entry, dict):
        raise ValueError(f"MCP 服务 [{server_name}] 配置必须为 JSON 对象")

    transport: McpTransport = _resolve_transport(server_name, entry)

    if transport == "stdio":
        command: Any = entry.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"MCP stdio 服务 [{server_name}] 缺少有效的 command")
        raw_args: Any = entry.get("args", [])
        if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
            raise ValueError(f"MCP stdio 服务 [{server_name}] 的 args 必须为字符串列表")
        env: dict[str, str] | None = _validate_str_dict(entry.get("env"), "env", server_name)
        cwd: Any = entry.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError(f"MCP stdio 服务 [{server_name}] 的 cwd 必须为字符串")
        return McpServerConfig(
            name=server_name,
            transport="stdio",
            command=command,
            args=tuple(raw_args),
            env=env,
            cwd=cwd,
        )

    url: Any = entry.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"MCP 远程服务 [{server_name}] 缺少有效的 url")
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"MCP 远程服务 [{server_name}] 的 url 必须为合法 http/https 地址")
    headers: dict[str, str] | None = _validate_str_dict(
        entry.get("headers"), "headers", server_name
    )
    timeout: float | None = (
        validate_positive_timeout(entry["timeout"], f"MCP[{server_name}].timeout")
        if entry.get("timeout") is not None
        else None
    )
    sse_read_timeout: float | None = (
        validate_positive_timeout(
            entry["sse_read_timeout"], f"MCP[{server_name}].sse_read_timeout"
        )
        if entry.get("sse_read_timeout") is not None
        else None
    )
    return McpServerConfig(
        name=server_name,
        transport=transport,
        url=url,
        headers=headers,
        timeout=timeout,
        sse_read_timeout=sse_read_timeout,
    )


def parse_mcp_config(config_data: Any) -> dict[str, McpServerConfig]:
    """解析标准 mcp_config.json 字典为标准化服务器配置映射；空字典返回空映射。"""
    if not isinstance(config_data, dict):
        raise ValueError("mcp_config.json 顶层必须为 JSON 对象")
    if not config_data:
        return {}

    raw_servers: Any = config_data.get("mcpServers")
    if raw_servers is None:
        raise ValueError("mcp_config.json 缺少 mcpServers 字段")
    if not isinstance(raw_servers, dict):
        raise ValueError("mcp_config.json 的 mcpServers 必须为 JSON 对象")

    configs: dict[str, McpServerConfig] = {}
    for raw_name, entry in raw_servers.items():
        cfg: McpServerConfig = parse_single_server_config(raw_name, entry)
        configs[cfg.name] = cfg
    return configs


def import_mcp_sdk() -> McpSdk:
    """按需延迟导入官方 mcp SDK 客户端组件；缺失时给出明确安装指引。"""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamable_http_client
    except ModuleNotFoundError as exc:
        missing_root: str = (exc.name or "").split(".", 1)[0]
        if missing_root == "mcp":
            raise ImportError(
                "使用 MCP 服务需要安装可选依赖 mcp，请运行: pip install vnag[mcp]"
            ) from exc
        raise

    return McpSdk(
        client_session=ClientSession,
        stdio_server_parameters=StdioServerParameters,
        stdio_client=stdio_client,
        sse_client=sse_client,
        streamable_http_client=streamable_http_client,
    )


def is_mcp_tool_error(result: Any) -> bool:
    """判断 MCP CallToolResult 是否标记了服务端执行错误。"""
    return bool(getattr(result, "isError", False) or getattr(result, "is_error", False))


def format_mcp_tool_result(result: Any) -> str:
    """将官方 MCP CallToolResult 或兼容结果对象格式化为可读文本，无文本时保留结构化结果。"""
    if isinstance(result, str):
        return result

    content: Any = getattr(result, "content", None)
    structured: Any = getattr(result, "structuredContent", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        placeholder_parts: list[str] = []
        for item in content:
            text: Any = getattr(item, "text", None)
            if isinstance(text, str):
                text_parts.append(text)
                continue

            item_type: Any = getattr(item, "type", None)
            match item_type:
                case "resource":
                    resource: Any = getattr(item, "resource", None)
                    res_text: Any = getattr(resource, "text", None)
                    if isinstance(res_text, str):
                        text_parts.append(res_text)
                    else:
                        placeholder_parts.append(f"[resource: {getattr(resource, 'uri', '')}]")
                case "image" | "audio":
                    placeholder_parts.append(f"[{item_type}: {getattr(item, 'mimeType', '')}]")
                case "resource_link":
                    placeholder_parts.append(f"[resource_link: {getattr(item, 'uri', '')}]")
                case _:
                    text_parts.append(str(item))

        if text_parts:
            return "\n".join(text_parts + placeholder_parts)
        if structured is not None:
            structured_text: str = json.dumps(structured, ensure_ascii=False)
            return "\n".join([*placeholder_parts, structured_text]) if placeholder_parts else structured_text
        return "\n".join(placeholder_parts)

    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)

    return sanitize_diagnostic(str(result))


@dataclass(frozen=True, slots=True)
class ToolSnapshot:
    """整表替换式 MCP 工具路由快照，供并发读线程无锁读取。"""

    schemas: dict[str, ToolSchema]
    routes: dict[str, tuple[str, str]]
    aliases: dict[str, tuple[str, str]]
    active_servers: frozenset[str]
    ambiguous_aliases: frozenset[str]


EMPTY_SNAPSHOT: ToolSnapshot = ToolSnapshot(
    schemas={},
    routes={},
    aliases={},
    active_servers=frozenset(),
    ambiguous_aliases=frozenset(),
)


def build_server_schemas(
    server_name: str,
    mcp_tools: list[Any],
) -> tuple[tuple[ToolSchema, ...], tuple[str, ...]]:
    """将单个 MCP 服务返回的原始工具列表转换为带服务前缀的 ToolSchema 与原始名元组。"""
    schemas: list[ToolSchema] = []
    raw_names: list[str] = []
    for mcp_tool in mcp_tools:
        raw_name: str = str(mcp_tool.name)
        schemas.append(
            ToolSchema(
                name=f"{server_name}_{raw_name}",
                description=mcp_tool.description or "",
                parameters=getattr(mcp_tool, "inputSchema", None)
                or {"type": "object", "properties": {}},
            )
        )
        raw_names.append(raw_name)
    return tuple(schemas), tuple(raw_names)


def build_tool_snapshot(
    server_tools: dict[str, tuple[tuple[ToolSchema, ...], tuple[str, ...]]],
) -> ToolSnapshot:
    """根据活跃服务工具清单构建整表替换快照；发现重复暴露名时显式抛出 ValueError。"""
    schemas: dict[str, ToolSchema] = {}
    routes: dict[str, tuple[str, str]] = {}
    raw_candidates: dict[str, list[tuple[str, str]]] = {}

    for server_name, (srv_schemas, raw_names) in server_tools.items():
        for schema, raw_name in zip(srv_schemas, raw_names, strict=True):
            if schema.name in routes:
                prev_server, _ = routes[schema.name]
                raise ValueError(
                    f"MCP 工具暴露名 [{schema.name}] 冲突：同时来自服务 [{prev_server}] 与 [{server_name}]"
                )
            schemas[schema.name] = schema
            routes[schema.name] = (server_name, raw_name)
            raw_candidates.setdefault(raw_name, []).append((server_name, raw_name))

    aliases: dict[str, tuple[str, str]] = {}
    ambiguous: set[str] = set()
    for raw_name, targets in raw_candidates.items():
        if raw_name in routes:
            continue
        if len(targets) == 1:
            aliases[raw_name] = targets[0]
        else:
            ambiguous.add(raw_name)

    return ToolSnapshot(
        schemas=schemas,
        routes=routes,
        aliases=aliases,
        active_servers=frozenset(server_tools.keys()),
        ambiguous_aliases=frozenset(ambiguous),
    )


def resolve_tool_route(
    snapshot: ToolSnapshot,
    server_names: list[str],
    tool_name: str,
) -> tuple[str, str]:
    """将调用工具名解析为 (server_name, raw_tool_name)，阻断歧义别名与已连接服务的越权回退。"""
    if tool_name in snapshot.routes:
        return snapshot.routes[tool_name]
    if tool_name in snapshot.aliases:
        return snapshot.aliases[tool_name]
    if tool_name in snapshot.ambiguous_aliases:
        raise ToolError(f"MCP 工具别名 [{tool_name}] 存在多服务歧义，请使用带服务前缀的完整工具名")

    # 仅对当前未连接的配置服务按最长服务名严格 removeprefix 回退，以便输出明确未连接诊断
    disconnected: list[str] = [s for s in server_names if s not in snapshot.active_servers]
    for server_name in sorted(disconnected, key=len, reverse=True):
        prefix: str = f"{server_name}_"
        if tool_name.startswith(prefix):
            raw_name: str = tool_name.removeprefix(prefix)
            if raw_name:
                return server_name, raw_name

    if len(server_names) == 1 and server_names[0] not in snapshot.active_servers:
        return server_names[0], tool_name

    raise ToolError(f"未找到 MCP 工具 [{tool_name}]")


def build_http_client(config: McpServerConfig) -> Any:
    """按需延迟导入 httpx 并构造 Streamable HTTP 客户端，保留 SDK 默认 300s 读超时语义。"""
    if config.headers is None and config.timeout is None and config.sse_read_timeout is None:
        return None
    import httpx

    base_timeout: float = config.timeout if config.timeout is not None else 30.0
    read_timeout: float = config.sse_read_timeout if config.sse_read_timeout is not None else 300.0
    return httpx.AsyncClient(
        headers=config.headers,
        timeout=httpx.Timeout(base_timeout, read=read_timeout),
        follow_redirects=True,
    )


def build_sse_kwargs(config: McpServerConfig) -> dict[str, Any]:
    """根据标准化配置构造官方 sse_client 的可选关键字参数字典。"""
    candidates: tuple[tuple[str, Any], ...] = (
        ("headers", config.headers),
        ("timeout", config.timeout),
        ("sse_read_timeout", config.sse_read_timeout),
    )
    return {k: v for k, v in candidates if v is not None}


def load_server_config_override(
    config_path: str,
    home_dir: str | Path | None,
    server_name: str,
    fallback: McpServerConfig,
) -> McpServerConfig:
    """重连前仅解析磁盘 mcp_config.json 中目标服务条目；其他服务配置错误不阻断当前服务。"""
    try:
        disk_data: Any = load_json(config_path, home_dir=home_dir)
    except Exception as exc:
        raise ToolError(
            sanitize_diagnostic(f"读取 MCP 服务 [{server_name}] 配置失败: {type(exc).__name__}: {exc}")
        ) from None

    if not isinstance(disk_data, dict):
        raise ToolError(f"读取 MCP 服务 [{server_name}] 配置失败: mcp_config.json 顶层必须为 JSON 对象")
    if not disk_data:
        return fallback
    raw_servers: Any = disk_data.get("mcpServers")
    if not isinstance(raw_servers, dict):
        raise ToolError(f"读取 MCP 服务 [{server_name}] 配置失败: mcp_config.json 缺少有效的 mcpServers")
    if server_name not in raw_servers:
        raise ToolError(f"MCP 服务 [{server_name}] 已从配置文件移除")

    try:
        return parse_single_server_config(server_name, raw_servers[server_name])
    except Exception as exc:
        raise ToolError(
            sanitize_diagnostic(f"解析 MCP 服务 [{server_name}] 配置失败: {type(exc).__name__}: {exc}")
        ) from None
