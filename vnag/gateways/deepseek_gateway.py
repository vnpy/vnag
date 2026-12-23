"""DeepSeek 网关实现（基于 Chat Completions 兼容协议）。"""

from typing import Any

from ..object import Request
from .completion_gateway import CompletionGateway


class DeepseekGateway(CompletionGateway):
    """
    DeepSeek 网关。

    继承自 CompletionGateway，覆盖钩子方法以支持：
    - reasoning_content 格式的 thinking 提取
    - 请求中通过 thinking.type 与顶层 reasoning_effort 控制思考开关与档位（区别于 OpenRouter 的嵌套 reasoning.effort）
    - 回传 thinking 内容到后续请求（工具调用场景）

    参考文档：https://api-docs.deepseek.com/zh-cn/guides/thinking_mode

    注意事项：
    - DeepSeek 使用 reasoning_content 字段（字符串），而非 reasoning_details（数组）
    - 工具调用过程中必须回传 reasoning_content，否则 API 返回 400 错误
    - 普通多轮对话中，API 会自动忽略回传的 reasoning_content
    """

    default_name: str = "DeepSeek"

    default_setting: dict[str, Any] = {
        "base_url": "https://api.deepseek.com",
        "api_key": "",
        "proxy": "",
        "reasoning_effort": ["high", "max", "low", "off"],
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化 DeepSeek 网关实例并设置默认推理强度。"""
        super().__init__(gateway_name)
        self.reasoning_effort: str = "max"  # 网关级默认推理强度档位（high/max/low/off）

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        self.reasoning_effort = str(setting.get("reasoning_effort") or "max").strip()
        return super().init(setting)

    def _extract_thinking(self, message: Any) -> str:
        """
        从消息对象中提取 thinking 内容。

        DeepSeek 使用 reasoning_content 字段（与 content 同级）。
        """
        if hasattr(message, "reasoning_content") and message.reasoning_content:
            return str(message.reasoning_content)
        return ""

    def _extract_thinking_delta(self, delta: Any) -> str:
        """
        从流式 delta 对象中提取 thinking 增量。

        处理流式响应中的 reasoning_content 增量数据。
        """
        if hasattr(delta, "reasoning_content") and delta.reasoning_content:
            return str(delta.reasoning_content)
        return ""

    def _build_thinking_extra_body(self, effort: str) -> dict[str, Any] | None:
        """按目标推理强度构造 DeepSeek Chat Completions 的额外载荷（顶层 reasoning_effort + thinking）。"""
        normalized: str = effort.strip().lower()
        if not normalized:
            return None

        if normalized in {"off", "none"}:
            return {"thinking": {"type": "disabled"}}

        # 通用二值档位 "on" 仅开启思考，不附加顶层 reasoning_effort，由服务端沿用默认档位
        if normalized == "on":
            return {"thinking": {"type": "enabled"}}

        return {
            "thinking": {"type": "enabled"},
            "reasoning_effort": normalized,
        }

    def _get_extra_body(self) -> dict[str, Any] | None:
        """获取默认推理配置对应的额外参数。"""
        return self._build_thinking_extra_body(self.reasoning_effort)

    def _get_request_extra_body(self, request: Request) -> dict[str, Any] | None:
        """优先读取请求级 reasoning_effort，缺省回退网关默认配置。"""
        effort: str = request.reasoning_effort or self.reasoning_effort
        return self._build_thinking_extra_body(effort)

    def _convert_thinking_for_request(self, thinking: str) -> dict[str, Any] | None:
        """
        将 thinking 转换为请求格式。

        使用 DeepSeek 的 reasoning_content 格式回传 thinking 内容；
        空思考不注入字段，避免向未产出思考的消息写入空 reasoning_content。
        """
        if not thinking:
            return None
        return {"reasoning_content": thinking}
