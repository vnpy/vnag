from enum import StrEnum


class Role(StrEnum):
    """消息角色"""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class FinishReason(StrEnum):
    """流式响应结束原因"""
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    UNKNOWN = "unknown"
    ERROR = "error"


class DeltaEvent(StrEnum):
    """流式响应结构化事件"""
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    ASK_USER = "ask_user"
    WARNING = "warning"
    ERROR = "error"


class AttachmentKind(StrEnum):
    """附件类型"""
    IMAGE = "image"
    FILE = "file"
