from typing import Any
from pathlib import Path
from collections.abc import Callable, Generator
import base64
import json
import mimetypes

import httpx
from openai import OpenAI, Stream
from openai.types import Model as OpenAIModel
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice

from vnag.gateway import BaseGateway, build_tool_call, non_neg_int
from vnag.gateways.catalog import merge_model_infos
from vnag.object import (
    FinishReason,
    Request,
    Response,
    Delta,
    Usage,
    Message,
    ToolCall,
    ToolResult,
    Attachment,
    ModelInfo,
)
from vnag.constant import Role, AttachmentKind


FINISH_REASON_MAP = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
}


def _extract_completion_usage(raw_usage: Any) -> Usage:
    """从 Chat Completions usage 提取非重叠四桶用量（支持缓存读写明细）。"""
    prompt_tokens: int = non_neg_int(getattr(raw_usage, "prompt_tokens", None))
    output_tokens: int = non_neg_int(getattr(raw_usage, "completion_tokens", None))
    cache_read: int = 0
    cache_write: int = 0

    details: Any = getattr(raw_usage, "prompt_tokens_details", None)
    if isinstance(details, dict):
        cache_read = non_neg_int(details.get("cached_tokens"))
        cache_write = non_neg_int(details.get("cache_write_tokens"))
    elif details is not None:
        cache_read = non_neg_int(getattr(details, "cached_tokens", None))
        cache_write = non_neg_int(getattr(details, "cache_write_tokens", None))

    if not cache_read:
        cache_read = non_neg_int(getattr(raw_usage, "prompt_cache_hit_tokens", None))

    return Usage(
        input_tokens=max(0, prompt_tokens - cache_read - cache_write),
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def parse_openai_model(model: OpenAIModel) -> ModelInfo:
    """解析 OpenAI 兼容 Models API 列表项"""
    model_id: str = model.id
    owned_by: str = model.owned_by or ""

    # id 含 '/' 时拆分 provider
    if "/" in model_id:
        provider, name = model_id.split("/", 1)
        return ModelInfo(id=model_id, provider=provider, name=name)
    # 否则用 owned_by
    else:
        return ModelInfo(id=model_id, provider=owned_by, name=model_id)


class CompletionGateway(BaseGateway):
    """
    OpenAI Chat Completions 兼容协议网关基类

    标准 OpenAI API 不返回 thinking/reasoning 内容。
    如需支持 thinking，请继承此类并覆盖相关钩子方法。
    """

    default_name: str = "Completion"

    default_setting: dict = {
        "base_url": "",
        "api_key": "",
        "proxy": "",
    }

    def __init__(self, gateway_name: str = "") -> None:
        """构造函数"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name = gateway_name

        self.client: OpenAI | None = None

    def _extract_thinking(self, message: Any) -> str:
        """
        从消息对象中提取 thinking 内容（子类可覆盖）

        标准 OpenAI API 不返回 thinking 内容，返回空字符串。
        """
        return ""

    def _extract_reasoning(self, message: Any) -> list[dict[str, Any]]:
        """
        从消息对象中提取 reasoning 数据（子类可覆盖）

        标准 OpenAI API 不返回 reasoning_details，返回空列表。
        """
        return []

    def _extract_thinking_delta(self, delta: Any) -> str:
        """
        从流式 delta 对象中提取 thinking 增量（子类可覆盖）

        标准 OpenAI API 不返回 thinking 内容，返回空字符串。
        """
        return ""

    def _extract_reasoning_delta(self, delta: Any) -> list[dict[str, Any]]:
        """
        从流式 delta 对象中提取 reasoning 增量数据（子类可覆盖）

        标准 OpenAI API 不返回 reasoning 内容，返回空列表。
        """
        return []

    def _get_extra_body(self) -> dict[str, Any] | None:
        """
        获取请求的额外参数（子类可覆盖）

        标准 OpenAI API 不需要额外参数，返回 None。
        """
        return None

    def _get_request_extra_body(self, request: Request) -> dict[str, Any] | None:
        """按请求获取额外参数（默认回退至 _get_extra_body，子类可按 request 覆写）。"""
        return self._get_extra_body()

    def _convert_thinking_for_request(self, thinking: str) -> dict[str, Any] | None:
        """
        将 thinking 转换为请求格式（子类可覆盖）

        标准 OpenAI API 不支持回传 thinking，返回 None。
        """
        return None

    def _resolve_attachment_source(self, attachment: Attachment) -> tuple[str, str]:
        """将附件来源统一转换为 URL 或 data URL。"""
        mime: str = ""

        if attachment.url and attachment.path:
            raise ValueError("附件 url 和 path 不能同时设置")

        if not attachment.url and not attachment.path:
            raise ValueError("附件必须设置 url 或 path")

        if attachment.url:
            mime = (
                attachment.mime
                or mimetypes.guess_type(attachment.url.split("?", maxsplit=1)[0])[0]
                or ""
            )
            return attachment.url, mime

        file_path: Path = Path(attachment.path)
        if not file_path.is_file():
            raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

        mime = attachment.mime or mimetypes.guess_type(file_path.name)[0] or ""
        if not mime:
            raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

        data: str = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{data}", mime

    def _resolve_attachment_name(self, attachment: Attachment) -> str:
        """推断文件附件的展示名称。"""
        if attachment.name:
            return attachment.name
        if attachment.path:
            return Path(attachment.path).name
        if attachment.url:
            return Path(attachment.url.split("?", maxsplit=1)[0]).name or "attachment"
        return "attachment"

    def _build_image_block(self, attachment: Attachment) -> dict[str, Any]:
        """将图片附件转换为 OpenAI-compatible 内容块。"""
        data_url, mime = self._resolve_attachment_source(attachment)

        if mime and not mime.startswith("image/"):
            raise ValueError(f"不支持的图片 MIME 类型: {mime}")

        return {
            "type": "image_url",
            "image_url": {"url": data_url},
        }

    def _build_file_block(self, attachment: Attachment) -> dict[str, Any]:
        """将文件附件转换为 OpenAI-compatible 内容块。"""
        file_data, _ = self._resolve_attachment_source(attachment)
        return {
            "type": "file",
            "file": {
                "filename": self._resolve_attachment_name(attachment),
                "file_data": file_data,
            },
        }

    def _build_attachment_block(self, attachment: Attachment) -> dict[str, Any]:
        """按附件类型分发到对应的构建函数。"""
        builders: dict[AttachmentKind, Callable[[Attachment], dict[str, Any]]] = {
            AttachmentKind.IMAGE: self._build_image_block,
            AttachmentKind.FILE: self._build_file_block,
        }
        builder: Callable[[Attachment], dict[str, Any]] | None = builders.get(
            attachment.kind
        )

        if not builder:
            raise ValueError(f"当前网关暂不支持附件类型: {attachment.kind.value}")

        return builder(attachment)

    def _build_chat_content(self, msg: Message) -> str | list[dict[str, Any]]:
        """构造 Chat Completions 兼容格式的 content 字段。"""
        if not msg.attachments:
            return msg.content

        if msg.role != Role.USER:
            raise ValueError("当前仅支持用户消息携带附件")

        content_parts: list[dict[str, Any]] = []
        if msg.content:
            content_parts.append({
                "type": "text",
                "text": msg.content,
            })

        for attachment in msg.attachments:
            content_parts.append(self._build_attachment_block(attachment))

        return content_parts

    def _convert_tool_result_message(self, tool_result: ToolResult) -> dict[str, Any]:
        """将单条工具结果转换为 Chat Completions tool 消息；显式拒绝不支持的工具附件。"""
        if tool_result.attachments:
            raise ValueError(
                f"{self.gateway_name} 网关不支持在工具结果中回传附件"
            )
        return {
            "role": "tool",
            "tool_call_id": tool_result.id,
            "content": tool_result.content,
        }

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """
        将内部 Message 格式转换为 OpenAI API 格式

        内部格式支持 tool_results，需要拆分为多条 tool 角色消息
        """
        openai_messages: list[dict[str, Any]] = []

        for msg in messages:
            # 处理工具结果：拆分为多条 tool 消息
            if msg.tool_results:
                for tool_result in msg.tool_results:
                    openai_messages.append(
                        self._convert_tool_result_message(tool_result)
                    )

            # 处理普通消息或带 tool_calls 的消息
            else:
                content: str | list[dict[str, Any]] = self._build_chat_content(msg)
                # 跳过仅有思考而无正文与工具调用的未完成 assistant 消息，避免违反协议要求
                if msg.role == Role.ASSISTANT and not content and not msg.tool_calls:
                    continue

                message_dict: dict[str, Any] = {"role": msg.role.value}
                if content:
                    message_dict["content"] = content

                if msg.tool_calls:
                    # 转换 tool_calls 为 OpenAI 格式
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

                # 仅对含有效思考内容的 assistant 消息回传思考字段，避免污染其他角色或空思考消息
                if msg.role == Role.ASSISTANT and msg.thinking:
                    thinking_data: dict[str, Any] | None = (
                        self._convert_thinking_for_request(msg.thinking)
                    )
                    if thinking_data:
                        message_dict.update(thinking_data)

                openai_messages.append(message_dict)

        return openai_messages

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        base_url: str = setting.get("base_url", "")
        api_key: str = setting.get("api_key", "")
        proxy: str = setting.get("proxy", "")

        if not base_url or not api_key:
            self.write_log("配置不完整，请检查以下配置项：")
            if not base_url:
                self.write_log("  - base_url: API地址未设置")
            if not api_key:
                self.write_log("  - api_key: API密钥未设置")
            return False

        # 如果设置了代理，则构建 httpx 客户端
        http_client: httpx.Client | None = httpx.Client(proxy=proxy) if proxy else None

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )

        return True

    def _build_create_params(
        self,
        request: Request,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """统一拼装 invoke() 与 stream() 的 Chat Completions 请求参数。"""
        create_params: dict[str, Any] = {
            "model": request.model,
            "messages": self._convert_messages(request.messages),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if stream:
            create_params["stream"] = True
            create_params["stream_options"] = {"include_usage": True}

        extra_body: dict[str, Any] | None = self._get_request_extra_body(request)
        if extra_body:
            create_params["extra_body"] = extra_body

        if request.tool_schemas:
            create_params["tools"] = [t.get_schema() for t in request.tool_schemas]

        return create_params

    def invoke(self, request: Request) -> Response:
        """常规调用接口：将已准备好的消息发送给模型并一次性产出文本。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="", usage=Usage())

        create_params: dict[str, Any] = self._build_create_params(request, stream=False)
        response: ChatCompletion = self.client.chat.completions.create(**create_params)

        if not response.choices:
            self.write_log("API 返回的响应中没有 choices，返回空响应")
            return Response(id=response.id or "", content="", usage=Usage())

        # 提取用量信息
        usage: Usage = (
            _extract_completion_usage(response.usage)
            if response.usage
            else Usage()
        )

        # 提取响应内容和结束原因
        choice: Choice = response.choices[0]
        finish_reason: FinishReason = FINISH_REASON_MAP.get(
            choice.finish_reason, FinishReason.UNKNOWN
        )

        # 提取 thinking 内容（通过钩子方法，子类可定制）
        thinking: str = self._extract_thinking(choice.message)

        # 提取 reasoning 数据（通过钩子方法，子类可定制）
        reasoning: list[dict[str, Any]] = self._extract_reasoning(choice.message)

        # 提取工具调用
        tool_calls: list[ToolCall] = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                if hasattr(tc, "function"):
                    tool_calls.append(
                        build_tool_call(
                            tc.id,
                            tc.function.name,
                            tc.function.arguments,
                        )
                    )

        # 构建返回的消息对象
        message = Message(
            role=Role.ASSISTANT,
            content=choice.message.content or "",
            thinking=thinking,
            reasoning=reasoning,
            tool_calls=tool_calls
        )

        return Response(
            id=response.id,
            content=choice.message.content or "",
            thinking=thinking,
            usage=usage,
            finish_reason=finish_reason,
            message=message
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """流式调用接口"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        create_params: dict[str, Any] = self._build_create_params(request, stream=True)
        stream: Stream[ChatCompletionChunk] = self.client.chat.completions.create(**create_params)

        response_id: str = ""
        # 用于累积 tool_calls（OpenAI 流式返回时可能分多次）
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}

        try:
            for chuck in stream:
                if not response_id:
                    response_id = chuck.id

                delta: Delta = Delta(id=response_id)
                should_yield: bool = False

                # 检查用量信息（流式尾事件可能只带 usage、不带 choices）
                if chuck.usage:
                    delta.usage = _extract_completion_usage(chuck.usage)
                    should_yield = True

                if not chuck.choices:
                    if should_yield:
                        yield delta
                    continue

                choice: ChunkChoice = chuck.choices[0]

                # 检查 thinking 增量（通过钩子方法，子类可定制）
                thinking_delta: str = self._extract_thinking_delta(choice.delta)
                if thinking_delta:
                    delta.thinking = thinking_delta
                    should_yield = True

                # 检查 reasoning 增量（通过钩子方法，子类可定制）
                reasoning_data: list[dict[str, Any]] = self._extract_reasoning_delta(choice.delta)
                if reasoning_data:
                    delta.reasoning = reasoning_data
                    should_yield = True

                # 检查内容增量
                delta_content: str | None = choice.delta.content
                if delta_content:
                    delta.content = delta_content
                    should_yield = True

                # 检查 tool_calls 增量
                if choice.delta.tool_calls:
                    for tc_chunk in choice.delta.tool_calls:
                        idx: int = tc_chunk.index

                        # 初始化或更新累积的 tool_call
                        if idx not in accumulated_tool_calls:
                            accumulated_tool_calls[idx] = {
                                "id": "",
                                "name": "",
                                "arguments": ""
                            }

                        if tc_chunk.id:
                            accumulated_tool_calls[idx]["id"] = tc_chunk.id

                        if tc_chunk.function:
                            if tc_chunk.function.name:
                                accumulated_tool_calls[idx]["name"] = tc_chunk.function.name
                            if tc_chunk.function.arguments:
                                accumulated_tool_calls[idx]["arguments"] += tc_chunk.function.arguments

                # 检查结束原因
                openai_finish_reason = choice.finish_reason
                if openai_finish_reason:
                    vnag_finish_reason: FinishReason = FINISH_REASON_MAP.get(
                        openai_finish_reason, FinishReason.UNKNOWN
                    )
                    delta.finish_reason = vnag_finish_reason
                    should_yield = True

                    # 只要流中累积到完整的 tool_calls，就向上传递
                    if accumulated_tool_calls:
                        tool_calls: list[ToolCall] = [
                            build_tool_call(
                                accumulated_tool_calls[idx]["id"],
                                accumulated_tool_calls[idx]["name"],
                                accumulated_tool_calls[idx]["arguments"],
                            )
                            for idx in sorted(accumulated_tool_calls)
                        ]

                        delta.tool_calls = tool_calls

                        accumulated_tool_calls.clear()

                        # 若 finish_reason 被错误地标记为 stop/unknown，将其修正为 tool_calls
                        if vnag_finish_reason not in {
                            FinishReason.TOOL_CALLS,
                            FinishReason.LENGTH,
                        }:
                            delta.finish_reason = FinishReason.TOOL_CALLS

                if should_yield:
                    yield delta
        finally:
            if hasattr(stream, "close"):
                stream.close()

    def list_models(self) -> list[ModelInfo]:
        """查询可用模型列表"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        models = self.client.models.list()
        infos: list[ModelInfo] = []
        for model in models:
            infos.append(parse_openai_model(model))

        return merge_model_infos(sorted(infos, key=lambda x: x.id))
