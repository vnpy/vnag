"""内置纯 httpx 推理线协议网关与声明式目录包。"""

from .catalog import (
    CompletionsDialect,
    GatewayPreset,
    MessagesDialect,
    get_model_info,
    get_preset,
    list_presets,
    list_static_models,
    merge_model_infos,
)
from .completion_gateway import CompletionGateway
from .messages_gateway import MessagesGateway

__all__ = [
    "CompletionGateway",
    "CompletionsDialect",
    "GatewayPreset",
    "MessagesDialect",
    "MessagesGateway",
    "get_model_info",
    "get_preset",
    "list_presets",
    "list_static_models",
    "merge_model_infos",
]
