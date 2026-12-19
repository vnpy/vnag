from typing import Any
from pathlib import Path
from collections.abc import Generator
import base64
import mimetypes

import httpx
from anthropic import Anthropic, Stream
from anthropic.types import Message as AnthropicMessage, MessageStreamEvent

from vnag.constant import FinishReason, Role, AttachmentKind
from vnag.gateway import BaseGateway, build_tool_call
from vnag.object import Request, Response, Delta, Usage, Message, ToolCall, Attachment, ModelInfo


ANTHROPIC_FINISH_REASON_MAP = {
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
}

class AnthropicGateway(BaseGateway):
    """连接 Anthropic 官方 SDK 的网关，提供统一接口"""

    default_name: str = "Anthropic"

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
        self.client: Anthropic | None = None

    def _read_attachment_bytes(self, attachment: Attachment) -> tuple[bytes, str]:
        """读取本地附件内容并返回 (bytes, mime)。"""
        if attachment.url:
            raise ValueError("Anthropic 网关当前仅支持本地 path 附件")
        if not attachment.path:
            raise ValueError("附件必须设置 path")

        file_path: Path = Path(attachment.path)
        if not file_path.is_file():
            raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

        mime: str = attachment.mime or mimetypes.guess_type(file_path.name)[0] or ""
        if not mime:
            raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

        return file_path.read_bytes(), mime

    def _build_user_content(self, msg: Message) -> str | list[dict[str, Any]]:
        """构造 Anthropic user content。"""
        if not msg.attachments:
            return msg.content

        content_blocks: list[dict[str, Any]] = []
        if msg.content:
            content_blocks.append({
                "type": "text",
                "text": msg.content,
            })

        for attachment in msg.attachments:
            raw_bytes, mime = self._read_attachment_bytes(attachment)
            data: str = base64.b64encode(raw_bytes).decode("ascii")

            if attachment.kind == AttachmentKind.IMAGE:
                if not mime.startswith("image/"):
                    raise ValueError(f"Anthropic 不支持的图片 MIME 类型: {mime}")
                content_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": data,
                    },
                })
                continue

            if attachment.kind == AttachmentKind.FILE:
                if mime != "application/pdf":
                    raise ValueError("Anthropic 网关当前仅支持 PDF 文件附件")
                content_blocks.append({
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": data,
                    },
                })
                continue

            raise ValueError(f"当前网关暂不支持附件类型: {attachment.kind.value}")

        return content_blocks

    def _convert_messages(self, messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """将内部格式转换为 Anthropic 格式"""
        system_prompt: str = ""
        anthropic_messages: list[dict[str, Any]] = []

        for msg in messages:
            # 提取 system 消息
            if msg.role == Role.SYSTEM:
                system_prompt = msg.content
                continue

            # 处理工具结果：合并为一条 user 消息
            if msg.tool_results:
                content_blocks: list[dict[str, Any]] = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.id,
                        "content": tr.content,
                        "is_error": tr.is_error
                    }
                    for tr in msg.tool_results
                ]
                anthropic_messages.append({
                    "role": "user",
                    "content": content_blocks
                })

            # 处理 assistant 的工具调用
            elif msg.tool_calls:
                content_blocks = []

                # 如果有文本内容，先添加文本块
                if msg.content:
                    content_blocks.append({
                        "type": "text",
                        "text": msg.content
                    })

                # 添加工具调用块
                for tc in msg.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments
                    })

                anthropic_messages.append({
                    "role": "assistant",
                    "content": content_blocks
                })

            # 普通消息
            else:
                anthropic_messages.append({
                    "role": msg.role.value,
                    "content": self._build_user_content(msg)
                })

        return system_prompt, anthropic_messages

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        base_url: str | None = setting.get("base_url", None)
        api_key: str = setting.get("api_key", "")
        proxy: str = setting.get("proxy", "")

        if not api_key:
            self.write_log("配置不完整，请检查以下配置项：")
            self.write_log("  - api_key: API密钥未设置")
            return False

        # 如果设置了代理，则构建 httpx 客户端
        http_client: httpx.Client | None = httpx.Client(proxy=proxy) if proxy else None

        self.client = Anthropic(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )

        return True

    def invoke(self, request: Request) -> Response:
        """常规调用接口：将已准备好的消息发送给模型并一次性产出文本。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="LLM客户端未初始化", usage=Usage())

        if not request.max_tokens:
            self.write_log("max_tokens 为 Anthropic 必传参数")
            return Response(id="", content="max_tokens 不能为空", usage=Usage())

        # 使用新的消息转换方法
        system_prompt, anthropic_messages = self._convert_messages(request.messages)

        # 准备请求参数
        create_params: dict[str, Any] = {
            "model": request.model,
            "messages": anthropic_messages,
            "max_tokens": request.max_tokens,
            "system": system_prompt,
            "temperature": request.temperature,
        }

        # 添加工具定义（如果有）
        if request.tool_schemas:
            # 转换为 Anthropic 格式
            tools: list[dict[str, Any]] = [
                {
                    "name": schema.name,
                    "description": schema.description,
                    "input_schema": schema.parameters
                }
                for schema in request.tool_schemas
            ]
            create_params["tools"] = tools

        response: AnthropicMessage = self.client.messages.create(**create_params)

        usage: Usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

        # 提取文本内容和工具调用
        content: str = ""
        tool_calls: list[ToolCall] = []

        if response.content:
            for block in response.content:
                if hasattr(block, "text"):
                    content += block.text
                elif hasattr(block, "type") and block.type == "tool_use":
                    tool_calls.append(
                        build_tool_call(block.id, block.name, block.input)
                    )

        # 确定结束原因
        finish_reason: FinishReason = FinishReason.UNKNOWN
        if response.stop_reason:
            finish_reason = ANTHROPIC_FINISH_REASON_MAP.get(
                response.stop_reason, FinishReason.UNKNOWN
            )

        # 构建返回的消息对象
        message = Message(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=tool_calls
        )

        return Response(
            id=response.id,
            content=content,
            usage=usage,
            finish_reason=finish_reason,
            message=message
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """流式调用接口"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        if not request.max_tokens:
            self.write_log("max_tokens 为 Anthropic 必传参数")
            return

        # 使用新的消息转换方法
        system_prompt, anthropic_messages = self._convert_messages(request.messages)

        # 准备请求参数
        create_params: dict[str, Any] = {
            "model": request.model,
            "messages": anthropic_messages,
            "max_tokens": request.max_tokens,
            "stream": True,
            "system": system_prompt,
            "temperature": request.temperature,
        }

        # 添加工具定义（如果有）
        if request.tool_schemas:
            # 转换为 Anthropic 格式
            tools: list[dict[str, Any]] = [
                {
                    "name": schema.name,
                    "description": schema.description,
                    "input_schema": schema.parameters
                }
                for schema in request.tool_schemas
            ]
            create_params["tools"] = tools

        stream: Stream[MessageStreamEvent] = self.client.messages.create(**create_params)

        response_id: str = ""
        input_tokens: int = 0
        # 用于累积工具调用
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        current_block_index: int = -1

        try:
            for stream_event in stream:
                if stream_event.type == "message_start":
                    response_id = stream_event.message.id
                    input_tokens = stream_event.message.usage.input_tokens

                elif stream_event.type == "content_block_start":
                    # 记录当前内容块的索引
                    current_block_index = stream_event.index
                    if stream_event.content_block.type == "tool_use":
                        accumulated_tool_calls[current_block_index] = {
                            "id": stream_event.content_block.id,
                            "name": stream_event.content_block.name,
                            "input": "",
                            "initial_input": getattr(
                                stream_event.content_block, "input", None
                            ),
                        }

                elif stream_event.type == "content_block_delta":
                    if stream_event.delta.type == "text_delta":
                        yield Delta(
                            id=response_id,
                            content=stream_event.delta.text,
                        )
                    elif stream_event.delta.type == "input_json_delta":
                        # 累积工具调用的参数
                        if stream_event.index in accumulated_tool_calls:
                            accumulated_tool_calls[stream_event.index]["input"] += stream_event.delta.partial_json

                elif stream_event.type == "message_delta":
                    finish_reason: FinishReason = FinishReason.UNKNOWN
                    if stream_event.delta.stop_reason:
                        finish_reason = ANTHROPIC_FINISH_REASON_MAP.get(
                            stream_event.delta.stop_reason, FinishReason.UNKNOWN
                        )

                    delta = Delta(
                        id=response_id,
                        finish_reason=finish_reason,
                        usage=Usage(
                            input_tokens=input_tokens,
                            output_tokens=stream_event.usage.output_tokens,
                        ),
                    )

                    # 如果是工具调用结束，转换累积的工具调用
                    if finish_reason == FinishReason.TOOL_CALLS and accumulated_tool_calls:
                        tool_calls: list[ToolCall] = []
                        for idx in sorted(accumulated_tool_calls):
                            tc_data: dict[str, Any] = accumulated_tool_calls[idx]
                            raw_input: Any = tc_data["input"]
                            if not raw_input:
                                initial_input: Any = tc_data["initial_input"]
                                raw_input = "" if initial_input is None else initial_input

                            tool_calls.append(
                                build_tool_call(tc_data["id"], tc_data["name"], raw_input)
                            )

                        delta.tool_calls = tool_calls
                        accumulated_tool_calls.clear()

                    yield delta
        finally:
            if hasattr(stream, "close"):
                stream.close()

    def list_models(self) -> list[ModelInfo]:
        """通过 Anthropic GET /v1/models 查询可用模型列表"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        try:
            infos: list[ModelInfo] = []
            for model in self.client.models.list(limit=1000):
                model_id: str = model.id
                display: str = getattr(model, "display_name", None) or model_id
                infos.append(
                    ModelInfo(id=model_id, provider="anthropic", name=display)
                )
            return sorted(infos, key=lambda x: x.id)
        except Exception as e:
            self.write_log(f"查询模型列表失败: {e}")
            return []
