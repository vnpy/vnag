"""框架核心枚举常量（消息角色、结束原因、流式事件与附件类型）。"""

from enum import StrEnum


class Role(StrEnum):
    """消息角色。"""

    SYSTEM = "system"  # 系统提示词，固定位于会话首条消息
    USER = "user"  # 用户输入；不设独立 Role.TOOL，工具执行结果统一以 Role.USER 回填
    ASSISTANT = "assistant"  # 模型回复（含正文、思考过程与 tool_calls）


class FinishReason(StrEnum):
    """流式响应结束原因。"""

    STOP = "stop"  # 正常自然结束
    LENGTH = "length"  # 达到 max_tokens 截断（无工具调用时按配额自动续写）
    TOOL_CALLS = "tool_calls"  # 请求调用工具（实际控制流以 tool_calls 是否非空为准）
    UNKNOWN = "unknown"  # 未识别或厂商自定义终止状态
    ERROR = "error"  # 网关或上游请求出错终止


class DeltaEvent(StrEnum):
    """流式响应结构化事件。"""

    TOOL_START = "tool_start"  # TaskAgent 产出（工具执行前），供 UI/CLI 展示调用进度
    TOOL_END = "tool_end"  # TaskAgent 产出（工具结算后），供 UI/CLI 展示成功或失败状态
    ASK_USER = "ask_user"  # CLI AskCoordinator 产出，通知交互层向用户展示提问并等待答复
    WARNING = "warning"  # TaskAgent 产出（截断/压缩失败/迭代上限/熔断），供上层提示或致命判定
    ERROR = "error"  # 网关产出（推理异常），供 TaskAgent 终止本轮并供上层展示错误
    STEER = "steer"  # TaskAgent 产出（轮中转向消息已注入历史），供宿主刷新排队状态与对话流


class AttachmentKind(StrEnum):
    """附件类型。"""

    IMAGE = "image"  # 图像附件（按各网关多模态协议编码为图片内容块）
    FILE = "file"  # 通用文件附件（如 PDF、文档等非图像载荷）
