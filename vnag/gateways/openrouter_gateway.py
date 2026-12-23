"""OpenRouter 聚合网关实现（支持多模型推理细节与思考回传）。"""

import json
from typing import Any

from ..constant import Role
from ..object import Message, Request
from .completion_gateway import CompletionGateway


class OpenrouterGateway(CompletionGateway):
    """
    OpenRouter 网关。

    继承自 CompletionGateway，覆盖钩子方法以支持：
    - reasoning_details 格式的 thinking 提取
    - 请求中通过嵌套 reasoning.effort 透传推理档位
    - 回传 thinking / reasoning_details 内容到后续请求

    本类是唯一直接覆写 `_convert_messages()` 的派生网关：由于 OpenRouter 聚合多家上游模型，
    回传历史思考时需按模型差异切换 `reasoning_details` 字段（如 Gemini thought_signature）
    或 `content` 思考块数组（如 Claude extended thinking），无法仅靠单字段钩子完成。
    """

    default_name: str = "OpenRouter"

    default_setting: dict[str, Any] = {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "",
        "proxy": "",
        "reasoning_effort": ["high", "medium", "low", "off"],
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化 OpenRouter 网关实例并设置默认推理强度。"""
        super().__init__(gateway_name)
        self.reasoning_effort: str = "medium"  # 网关级默认推理档位（经 extra_body.reasoning.effort 透传）

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        self.reasoning_effort = str(setting.get("reasoning_effort") or "medium").strip()
        return super().init(setting)

    def _get_reasoning_data(self, obj: Any) -> list[dict[str, Any]] | None:
        """从对象中获取 reasoning_details 数据。"""
        # OpenRouter 以 reasoning_details 列表原样透传上游签名/加密块，直接浅拷贝保留全部键
        if hasattr(obj, "reasoning_details") and obj.reasoning_details:
            data: list[dict[str, Any]] = list(obj.reasoning_details)
            return data
        return None

    def _extract_thinking(self, message: Any) -> str:
        """从消息对象中提取 thinking 内容。"""
        reasoning_data = self._get_reasoning_data(message)
        if not reasoning_data:
            return ""

        thinking: str = ""
        for detail in reasoning_data:
            if isinstance(detail, dict) and detail.get("text"):
                thinking += detail["text"]
        return thinking

    def _extract_reasoning(self, message: Any) -> list[dict[str, Any]]:
        """从消息对象中提取 reasoning 数据。"""
        data: list[dict[str, Any]] | None = self._get_reasoning_data(message)
        return data if data else []

    def _extract_thinking_delta(self, delta: Any) -> str:
        """从流式 delta 对象中提取 thinking 增量。"""
        reasoning_data = self._get_reasoning_data(delta)
        if not reasoning_data:
            return ""

        thinking: str = ""
        for detail in reasoning_data:
            if isinstance(detail, dict) and detail.get("text"):
                thinking += detail["text"]
        return thinking

    def _extract_reasoning_delta(self, delta: Any) -> list[dict[str, Any]]:
        """从流式 delta 对象中提取 reasoning 增量数据。"""
        data: list[dict[str, Any]] | None = self._get_reasoning_data(delta)
        return data if data else []

    def _build_reasoning_extra_body(self, effort: str) -> dict[str, Any] | None:
        """按推理强度构造 OpenRouter 的 reasoning 额外参数；空值或 off 时省略。"""
        # OpenRouter 采用嵌套 reasoning.effort 协议，区别于 DeepSeek 的顶层 reasoning_effort
        normalized: str = effort.strip().lower()
        if not normalized or normalized == "off":
            return None
        return {"reasoning": {"effort": normalized}}

    def _get_extra_body(self) -> dict[str, Any] | None:
        """获取默认推理配置对应的额外参数。"""
        return self._build_reasoning_extra_body(self.reasoning_effort)

    def _get_request_extra_body(self, request: Request) -> dict[str, Any] | None:
        """优先读取请求级 reasoning_effort，缺省回退网关默认配置。"""
        effort: str = request.reasoning_effort or self.reasoning_effort
        return self._build_reasoning_extra_body(effort)

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """
        将内部 Message 格式转换为 OpenRouter API 格式。

        同时支持：
        - reasoning_details 格式（Gemini 需要 thought_signature）
        - content 数组格式（Claude extended thinking）
        """
        openai_messages: list[dict[str, Any]] = []

        for msg in messages:
            # 处理工具结果：拆分为多条 tool 消息
            if msg.tool_results:
                for tool_result in msg.tool_results:
                    openai_messages.append(
                        self._convert_tool_result_message(tool_result)
                    )
                continue

            message_dict: dict[str, Any] = {"role": msg.role.value}

            # 对于 assistant 消息
            if msg.role == Role.ASSISTANT:
                # 跳过无正文且无工具调用的未完成助手消息，避免发出非法空思考块
                if not msg.content and not msg.tool_calls:
                    continue

                # 三级回退拼装 assistant 历史内容：
                # 1. 优先保留结构化 reasoning_details（适配 Gemini thought_signature 等透传字段）
                if msg.reasoning:
                    if msg.content:
                        message_dict["content"] = msg.content
                    message_dict["reasoning_details"] = msg.reasoning

                # 2. 无结构化记录但存在 thinking 文本时，组装 content 思考块数组（适配 Claude extended thinking）
                elif msg.thinking:
                    content_parts: list[dict[str, Any]] = [
                        {
                            "type": "thinking",
                            "thinking": msg.thinking,
                        }
                    ]
                    if msg.content:
                        content_parts.append({
                            "type": "text",
                            "text": msg.content,
                        })
                    message_dict["content"] = content_parts

                # 3. 其余情况仅写普通文本正文
                elif msg.content:
                    message_dict["content"] = msg.content
            else:
                # system/user 消息沿用父类多模态内容构造逻辑
                content: str | list[dict[str, Any]] = self._build_chat_content(msg)
                if content:
                    message_dict["content"] = content

            # 处理 tool_calls
            if msg.tool_calls:
                message_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in msg.tool_calls
                ]

            openai_messages.append(message_dict)

        return openai_messages
