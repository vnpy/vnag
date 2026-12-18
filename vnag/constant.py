"""框架核心枚举常量定义。"""

from enum import StrEnum


class Role(StrEnum):
    """
    对话消息角色。
    """

    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(StrEnum):
    """
    单次模型流式推理的结束原因。
    """

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    REFUSAL = "refusal"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class StopReason(StrEnum):
    """
    单轮 Agent 会话（Turn）的结束原因。
    """

    END_TURN = "end_turn"
    MAX_STEPS = "max_steps"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    CANCELLED = "cancelled"
    ERROR = "error"


class PermissionMode(StrEnum):
    """
    会话工具调用与文件系统权限模式。
    """

    READ_ONLY = "read-only"
    WORKSPACE_WRITE = "workspace-write"
    FULL_ACCESS = "full-access"
    UNATTENDED = "unattended"


class ErrorCode(StrEnum):
    """
    框架统一错误码（覆盖推理协议、回放校验与工具执行）。
    """

    # 模型推理与协议错误
    CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"
    EMPTY_RESPONSE = "empty_response"
    INVALID_TOOL_ARGUMENTS = "invalid_tool_arguments"
    CONTENT_REFUSED = "content_refused"
    UNSUPPORTED_REASONING_EFFORT = "unsupported_reasoning_effort"
    INVALID_REPLAY_STATE = "invalid_replay_state"
    AUTHENTICATION_ERROR = "authentication_error"
    PERMISSION_DENIED = "permission_denied"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    PROVIDER_ERROR = "provider_error"
    INVALID_REQUEST = "invalid_request"

    # 工具执行与会话控制错误
    UNKNOWN_TOOL = "unknown_tool"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    TOOL_OUTCOME_UNKNOWN = "tool_outcome_unknown"
    ABORTED_BEFORE_DISPATCH = "aborted_before_dispatch"
    ABORTED = "aborted"
    UNKNOWN_ERROR = "unknown_error"
