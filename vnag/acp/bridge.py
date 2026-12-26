"""ACP 客户端 `mcpServers` 校验转换与每会话独立 MCP 隔离挂载。"""

from collections.abc import Sequence
import hashlib
import importlib.util
import os
import re
from typing import Any, Final
import unicodedata
from urllib.parse import urlparse

from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..mcp import McpManager, McpServerConfig, McpTransport
from .protocol import INVALID_PARAMS, AcpRpcError

_VALID_SERVER_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,32}$")  # 合法 MCP 工具前缀白名单
_CONTROL_CHARS_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")  # 禁止出现在服务名中的控制字符
_HEADER_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")  # RFC 9110 HTTP Header 名


def is_mcp_sdk_available() -> bool:
    """零副作用探测当前环境是否已安装官方可选依赖 `mcp`。"""
    return importlib.util.find_spec("mcp") is not None


def normalize_server_name(raw_name: Any) -> str:
    """将 ACP 人类可读服务名规范化为稳定、模型安全的短工具前缀（长度 ≤ 32）。"""
    if not isinstance(raw_name, str) or not raw_name.strip() or _CONTROL_CHARS_PATTERN.search(raw_name):
        raise AcpRpcError(INVALID_PARAMS, "mcpServers 包含非法的服务名称")

    if _VALID_SERVER_NAME_PATTERN.match(raw_name):
        return raw_name

    # 非 ASCII 或超长服务名折叠为安全 slug + 短摘要，兼顾可读性与确定性防碰撞
    normalized: str = unicodedata.normalize("NFKD", raw_name)
    slug: str = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized).strip("_")[:20] or "server"
    digest: str = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"[:32]


def parse_acp_mcp_servers(
    raw_servers: Sequence[dict[str, Any]],
    *,
    session_cwd: str,
) -> dict[str, McpServerConfig]:
    """校验并转换 ACP `mcpServers` 声明为内存 `McpServerConfig` 映射（绝不落盘或打印凭据）。"""
    configs: dict[str, McpServerConfig] = {}

    for index, entry in enumerate(raw_servers):
        if not isinstance(entry, dict):
            raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}] 必须为 JSON 对象")

        server_name: str = normalize_server_name(entry.get("name"))
        if server_name in configs:
            raise AcpRpcError(INVALID_PARAMS, f"mcpServers 包含重复的服务名称: {server_name}")

        raw_type: Any = entry.get("type")
        if raw_type is None or raw_type == "stdio":
            configs[server_name] = _parse_stdio_server(server_name, entry, index, session_cwd)
        elif raw_type in ("http", "sse"):
            configs[server_name] = _parse_remote_server(server_name, raw_type, entry, index)
        else:
            raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}] 使用了不支持的传输类型: {raw_type!r}")

    return configs


def mount_session_mcp(
    base_engine: AgentEngine,
    raw_servers: Sequence[dict[str, Any]],
    *,
    session_cwd: str,
) -> tuple[AgentEngine, McpManager | None, tuple[str, ...]]:
    """
    为单个 ACP 会话创建隔离的 MCP 管理器与引擎派生视图。

    未传 `mcpServers` 时仅派生空会话 MCP 视图以阻断跨会话污染；传入非空列表时
    在内存中直连并预检错误与工具名冲突，任一环节失败即立刻关闭连接并回滚。
    """
    if not raw_servers:
        empty_manager: McpManager = McpManager(configs={})
        view: AgentEngine = base_engine.with_mcp(empty_manager)
        return view, None, ()

    configs: dict[str, McpServerConfig] = parse_acp_mcp_servers(raw_servers, session_cwd=session_cwd)
    if not is_mcp_sdk_available():
        raise AcpRpcError(
            INVALID_PARAMS,
            "挂载客户端 mcpServers 需要安装可选依赖 mcp，请运行: pip install vnag[acp]",
        )

    manager: McpManager | None = None
    try:
        manager = McpManager(configs=configs)
        if not manager.wait_until_ready():
            raise AcpRpcError(INVALID_PARAMS, "客户端 MCP 服务启动超时或初始化失败")

        errors: dict[str, str] = manager.get_server_errors()
        if errors:
            summary: str = "; ".join(f"{name}: {message}" for name, message in sorted(errors.items()))
            raise AcpRpcError(INVALID_PARAMS, sanitize_diagnostic(f"客户端 MCP 服务启动失败: {summary}"))

        # 仅经 with_mcp 一次加载快照，并直接从生效视图提取挂载名，避免双次 list_tools 漂移
        view = base_engine.with_mcp(manager)
        mounted_names: tuple[str, ...] = tuple(sorted(view.get_mcp_schemas().keys()))
        return view, manager, mounted_names
    except AcpRpcError:
        if manager is not None:
            manager.close()
        raise
    except Exception as exc:
        if manager is not None:
            manager.close()
        raise AcpRpcError(
            INVALID_PARAMS,
            sanitize_diagnostic(f"挂载客户端 MCP 服务失败: {type(exc).__name__}: {exc}"),
        ) from exc


# --- 私有解析辅助 ---


def _parse_stdio_server(
    server_name: str,
    entry: dict[str, Any],
    index: int,
    session_cwd: str,
) -> McpServerConfig:
    """校验并构造 stdio 类型 MCP 服务配置（command 必须为绝对路径）。"""
    command: Any = entry.get("command")
    if not isinstance(command, str) or not command.strip():
        raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}] 缺少有效的 command")
    if not os.path.isabs(command):
        raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}].command 必须为绝对路径")

    raw_args: Any = entry.get("args", [])
    if not isinstance(raw_args, list) or not all(isinstance(arg, str) for arg in raw_args):
        raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}].args 必须为字符串列表")

    env: dict[str, str] | None = _parse_kv_entries(
        entry.get("env"),
        field_label=f"mcpServers[{index}].env",
        kind="env",
    )
    return McpServerConfig(
        name=server_name,
        transport="stdio",
        command=command,
        args=tuple(raw_args),
        env=env,
        cwd=session_cwd,
    )


def _parse_remote_server(
    server_name: str,
    raw_type: str,
    entry: dict[str, Any],
    index: int,
) -> McpServerConfig:
    """校验并构造 http（Streamable HTTP）或 sse 类型 MCP 服务配置。"""
    url: Any = entry.get("url")
    if not isinstance(url, str) or not url.strip():
        raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}] 缺少有效的 url")

    parsed_url = urlparse(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise AcpRpcError(INVALID_PARAMS, f"mcpServers[{index}].url 必须为合法 http/https 地址")

    headers: dict[str, str] | None = _parse_kv_entries(
        entry.get("headers"),
        field_label=f"mcpServers[{index}].headers",
        kind="header",
    )
    transport: McpTransport = "streamable_http" if raw_type == "http" else "sse"
    return McpServerConfig(
        name=server_name,
        transport=transport,
        url=url,
        headers=headers,
    )


def _parse_kv_entries(
    raw_entries: Any,
    *,
    field_label: str,
    kind: str,
) -> dict[str, str] | None:
    """将 ACP `[{name, value}]` 数组或兼容字典校验转为键值映射，拒绝重复键与非法字符。"""
    if raw_entries is None:
        return None

    pairs: list[tuple[Any, Any]]
    if isinstance(raw_entries, list):
        pairs = []
        for item in raw_entries:
            if not isinstance(item, dict) or "name" not in item or "value" not in item:
                raise AcpRpcError(INVALID_PARAMS, f"{field_label} 条目必须包含 name 和 value")
            pairs.append((item["name"], item["value"]))
    elif isinstance(raw_entries, dict):
        pairs = list(raw_entries.items())
    else:
        raise AcpRpcError(INVALID_PARAMS, f"{field_label} 必须为 name/value 列表")

    result: dict[str, str] = {}
    seen: set[str] = set()
    for raw_key, raw_value in pairs:
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            raise AcpRpcError(INVALID_PARAMS, f"{field_label} 的 name 和 value 必须为字符串")

        if kind == "header":
            if not _HEADER_NAME_PATTERN.match(raw_key) or "\r" in raw_value or "\n" in raw_value or "\x00" in raw_value:
                raise AcpRpcError(INVALID_PARAMS, f"{field_label} 包含非法的 HTTP 头字段")
            identity: str = raw_key.lower()  # HTTP 头名大小写无关去重
        else:
            if not raw_key or "=" in raw_key or "\x00" in raw_key or "\x00" in raw_value:
                raise AcpRpcError(INVALID_PARAMS, f"{field_label} 包含非法的环境变量条目")
            identity = raw_key

        if identity in seen:
            raise AcpRpcError(INVALID_PARAMS, f"{field_label} 包含重复键名: {raw_key}")

        seen.add(identity)
        result[raw_key] = raw_value

    return result or None
