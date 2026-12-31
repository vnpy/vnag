"""框架核心枚举常量（消息角色、结束原因、流式事件、告警码与附件类型）。"""

from enum import StrEnum
from typing import Final

# ECMAScript trim 包括 BOM，但不把 U+0085 当作空白。
ECMASCRIPT_WHITESPACE: Final[str] = "\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"


class Role(StrEnum):
    """消息角色。"""

    SYSTEM = "system"  # 系统提示词，固定位于会话首条消息
    USER = "user"  # 用户输入；不设独立 Role.TOOL，工具执行结果统一以 Role.USER 回填
    ASSISTANT = "assistant"  # 模型回复（含正文、思考过程与 tool_calls）


class FinishReason(StrEnum):
    """流式响应结束原因。"""

    STOP = "stop"  # 正常自然结束
    LENGTH = "length"  # 达到 max_tokens 输出长度上限被截断
    TOOL_CALLS = "tool_calls"  # 请求调用工具（实际控制流以 tool_calls 是否非空为准）
    UNKNOWN = "unknown"  # 未识别或厂商自定义终止状态
    ERROR = "error"  # 网关或上游请求出错终止


class DeltaEvent(StrEnum):
    """流式响应结构化事件。"""

    TOOL_START = "tool_start"  # TaskAgent 产出（工具执行前），供 UI/CLI 展示调用进度
    TOOL_END = "tool_end"  # TaskAgent 产出（工具结算后），供 UI/CLI 展示成功或失败状态
    ASK_USER = "ask_user"  # 保留枚举（当前交互提问经 ask_handler 回调执行）
    WARNING = "warning"  # TaskAgent 产出（截断/压缩失败/迭代上限/熔断），供上层提示或致命判定
    ERROR = "error"  # 网关产出（推理异常），供 TaskAgent 终止本轮并供上层展示错误
    STEER = "steer"  # TaskAgent 产出（轮中转向消息已注入历史），供宿主刷新排队状态与对话流


class WarningCode(StrEnum):
    """流式运行告警码（`DeltaEvent.WARNING` 的 `payload["code"]`）。"""

    MAX_ITERATIONS = "max_iterations"  # 耗尽单轮最大推理-工具迭代次数上限
    PROTOCOL_ERROR_LIMIT = "protocol_error_limit"  # 连续整批工具调用触发协议错误熔断
    REPEAT_CALL_LIMIT = "repeat_call_limit"  # 连续相同工具调用达到硬上限熔断
    EMPTY_TOOL_CALLS = "empty_tool_calls"  # 返回 TOOL_CALLS 终态但未提供工具调用
    UNEXPECTED_FINISH_REASON = "unexpected_finish_reason"  # 模型以非预期结束原因结束
    LENGTH_TRUNCATION = "length_truncation"  # 达到 max_tokens 输出长度上限被截断
    COMPACTION_FAILED = "compaction_failed"  # 上下文滚动摘要压缩失败
    LLM_RETRY = "llm_retry"  # 首帧前瞬态故障触发退避重试
    STEER_DROPPED = "steer_dropped"  # 本轮提前终止导致已排队转向消息未注入


# 触发即判定执行未正常完成的致命告警码集合
FATAL_WARNING_CODES: Final[frozenset[str]] = frozenset({
    WarningCode.MAX_ITERATIONS,
    WarningCode.PROTOCOL_ERROR_LIMIT,
    WarningCode.REPEAT_CALL_LIMIT,
    WarningCode.EMPTY_TOOL_CALLS,
    WarningCode.UNEXPECTED_FINISH_REASON,
})


class AttachmentKind(StrEnum):
    """附件类型。"""

    IMAGE = "image"  # 图像附件（按各网关多模态协议编码为图片内容块）
    FILE = "file"  # 通用文件附件（如 PDF、文档等非图像载荷）


# Windows 系统保留设备名集合，供路径策略、存储命名与溢写目录统一跨平台拦截
WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset({
    "CON", "CONIN$", "CONOUT$", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
