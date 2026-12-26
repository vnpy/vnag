"""工具列表与 MCP 分组纯辅助函数（无 Qt 依赖，便于独立测试）。"""

from collections import defaultdict
from collections.abc import Mapping
from typing import Final

from ...object import ToolSchema

_UNGROUPED_MCP_LABEL: Final[str] = "未分组"


def sort_local_tool_schemas(
    local_tools: Mapping[str, ToolSchema],
) -> list[ToolSchema]:
    """按完整扁平工具名升序返回本地工具 Schema 列表，不拆分下划线。"""
    return sorted(local_tools.values(), key=lambda schema: schema.name)


def split_mcp_tool_name(name: str) -> tuple[str, str]:
    """将 MCP 工具名拆分为 `(服务名, 展示工具名)`，缺少有效分隔符时归入未分组。"""
    if "_" in name:
        server, tool_name = name.split("_", 1)
        if server and tool_name:
            return server, tool_name
    return _UNGROUPED_MCP_LABEL, name


def group_mcp_tool_schemas(
    mcp_tools: Mapping[str, ToolSchema],
) -> list[tuple[str, list[tuple[str, ToolSchema]]]]:
    """按 MCP 服务名升序分组，组内按完整工具名升序返回 `(展示名, Schema)` 列表。"""
    grouped: dict[str, list[tuple[str, ToolSchema]]] = defaultdict(list)
    for schema in mcp_tools.values():
        server, display_name = split_mcp_tool_name(schema.name)
        grouped[server].append((display_name, schema))

    return [
        (server, sorted(items, key=lambda pair: pair[1].name))
        for server, items in sorted(grouped.items())
    ]
