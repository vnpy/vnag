"""阿里云百炼（OpenAI 兼容模式）网关实现。"""

from typing import Any

from ..object import Request
from .completion_gateway import CompletionGateway, _extract_reasoning_content


class BailianGateway(CompletionGateway):
    """
    阿里云百炼网关。

    继承自 CompletionGateway，覆盖钩子方法以支持：
    - reasoning_content 格式的 thinking 提取（Qwen3/QwQ 等模型）
    - 请求中通过顶层布尔字段 enable_thinking 控制思考模式开关（区别于 DeepSeek/火山/智谱的嵌套 thinking 对象）
    - 回传 thinking 内容到后续请求
    """

    default_name: str = "BaiLian"

    default_setting: dict[str, Any] = {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "",
        "proxy": "",
    }

    def _extract_thinking(self, message: Any) -> str:
        """从完整消息的 reasoning_content 提取思考文本。"""
        return _extract_reasoning_content(message)

    def _extract_thinking_delta(self, delta: Any) -> str:
        """从流式分片的 reasoning_content 提取思考增量。"""
        return _extract_reasoning_content(delta)

    def _get_extra_body(self) -> dict[str, Any] | None:
        """
        获取请求的额外参数。

        启用百炼平台的思考模式。
        """
        return {"enable_thinking": True}

    def _get_request_extra_body(self, request: Request) -> dict[str, Any] | None:
        """按请求推理强度决定百炼思考开关，off 时显式关闭，其余档位回退默认开启。"""
        if (request.reasoning_effort or "").strip().lower() == "off":
            return {"enable_thinking": False}
        return self._get_extra_body()

    def _convert_thinking_for_request(self, thinking: str) -> dict[str, Any] | None:
        """
        将 thinking 转换为请求格式。

        百炼平台在多轮对话中需要回传 reasoning_content 字段。
        """
        return {"reasoning_content": thinking}

