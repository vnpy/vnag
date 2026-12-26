"""OpenAI Chat Completions 兼容协议网关基类及模型列表解析辅助。"""

import base64
from collections.abc import Callable, Generator
from dataclasses import dataclass
import json
import mimetypes
from pathlib import Path
from typing import Any, Final, TYPE_CHECKING

import httpx
from openai import OpenAI, Stream
from openai.types import Model as OpenAIModel
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice

from ..constant import AttachmentKind, Role
from ..gateway import BaseGateway, build_tool_call, coerce_non_negative_int
from ..object import (
    Attachment,
    Delta,
    FinishReason,
    Message,
    ModelInfo,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from ..catalog import merge_model_infos


if TYPE_CHECKING:
    from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall


# OpenAI Chat Completions 常见 finish_reason 到内部 FinishReason 的映射
FINISH_REASON_MAP: Final[dict[str, FinishReason]] = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
}


@dataclass(slots=True)
class _PendingToolCall:
    """流式组装中的单个 Chat Completions tool_call 分片缓冲。"""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def merge_chunk(self, chunk: "ChoiceDeltaToolCall") -> None:
        """调用 ID 和名称取最后一个非空值，参数片段按到达顺序拼接。"""
        if chunk.id:
            self.id = chunk.id

        if not chunk.function:
            return

        if chunk.function.name:
            self.name = chunk.function.name
        if chunk.function.arguments:
            self.arguments += chunk.function.arguments

    def to_tool_call(self) -> ToolCall:
        """将已拼接的参数字符串交由 build_tool_call 校验产出标准 ToolCall。"""
        return build_tool_call(self.id, self.name, self.arguments)


class CompletionGateway(BaseGateway):
    """
    OpenAI Chat Completions 兼容协议网关基类。

    标准 OpenAI API 不返回 thinking/reasoning 内容。如需适配厂商扩展协议，请继承此类并按需
    覆写三类钩子：响应/流式思考提取（`_extract_*`）、额外请求体构造（`_get_*extra_body`）
    与历史思考回传（`_convert_thinking_for_request`）。
    """

    default_name: str = "Completion"

    default_setting: dict[str, Any] = {
        "base_url": "",
        "api_key": "",
        "proxy": "",
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化兼容协议网关实例，未传名称时回退至默认网关名。"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name = gateway_name

        self.client: OpenAI | None = None  # 经 init() 初始化后的同步 OpenAI 兼容客户端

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

    def invoke(self, request: Request) -> Response:
        """常规调用接口：发送消息并一次性返回正文、思考内容、工具调用与用量。"""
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

        # 提取工具调用（仅解析标准 function 类型，忽略不含 function 字段的非函数工具条目）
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
            tool_calls=tool_calls,
        )

        return Response(
            id=response.id,
            content=choice.message.content or "",
            thinking=thinking,
            usage=usage,
            finish_reason=finish_reason,
            message=message,
        )

    def stream(self, request: Request) -> Generator[Delta]:  # noqa: C901
        """流式调用兼容协议接口，按增量产出文本、思考内容、工具调用与用量。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        create_params: dict[str, Any] = self._build_create_params(request, stream=True)
        stream: Stream[ChatCompletionChunk] = self.client.chat.completions.create(**create_params)

        response_id: str = ""

        # 按分片 index 保留未完成的工具调用，等终态到达后再解析参数
        accumulated_tool_calls: dict[int, _PendingToolCall] = {}

        try:
            for chunk in stream:
                if not response_id:
                    response_id = chunk.id

                delta: Delta = Delta(id=response_id)
                should_yield: bool = False

                # 检查用量信息（流式尾事件可能只带 usage、不带 choices）
                if chunk.usage:
                    delta.usage = _extract_completion_usage(chunk.usage)
                    should_yield = True

                if not chunk.choices:
                    if should_yield:
                        yield delta
                    continue

                choice: ChunkChoice = chunk.choices[0]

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

                        pending: _PendingToolCall | None = accumulated_tool_calls.get(idx)
                        if pending is None:
                            pending = _PendingToolCall()
                            accumulated_tool_calls[idx] = pending

                        pending.merge_chunk(tc_chunk)

                # 检查结束原因
                openai_finish_reason = choice.finish_reason
                if openai_finish_reason:
                    vnag_finish_reason: FinishReason = FINISH_REASON_MAP.get(
                        openai_finish_reason, FinishReason.UNKNOWN
                    )
                    delta.finish_reason = vnag_finish_reason
                    should_yield = True

                    # 终态到达时将累积的分片按 index 排序解析为完整 ToolCall 并清空缓冲
                    if accumulated_tool_calls:
                        tool_calls: list[ToolCall] = [
                            accumulated_tool_calls[idx].to_tool_call()
                            for idx in sorted(accumulated_tool_calls)
                        ]

                        delta.tool_calls = tool_calls

                        accumulated_tool_calls.clear()

                        # 部分兼容端点产出 tool_calls 时仍上报 stop/unknown，此处统一修正为 TOOL_CALLS；
                        # 同时必须保留 LENGTH，避免掩盖输出截断导致的残缺参数
                        if vnag_finish_reason not in {
                            FinishReason.TOOL_CALLS,
                            FinishReason.LENGTH,
                        }:
                            delta.finish_reason = FinishReason.TOOL_CALLS

                if should_yield:
                    yield delta
        finally:
            # 调用方提前中断迭代或发生异常时主动关闭底层 HTTP 流，防止连接泄漏
            if hasattr(stream, "close"):
                stream.close()

    def list_models(self) -> list[ModelInfo]:
        """查询可用模型列表并合并内置能力元数据。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        models = self.client.models.list()
        infos: list[ModelInfo] = []
        for model in models:
            infos.append(parse_openai_model(model))

        return merge_model_infos(sorted(infos, key=lambda x: x.id))

    # --- 子类可扩展钩子 ---
    # 分为三类：响应/流式思考提取（_extract_*）、请求额外参数（_get_*extra_body）、历史思考回传（_convert_thinking_for_request）

    def _extract_thinking(self, message: Any) -> str:
        """
        从消息对象中提取 thinking 内容（子类可覆盖）。

        标准 OpenAI API 不返回 thinking 内容，返回空字符串。
        """
        return ""

    def _extract_reasoning(self, message: Any) -> list[dict[str, Any]]:
        """
        从消息对象中提取 reasoning 数据（子类可覆盖）。

        标准 OpenAI API 不返回 reasoning_details，返回空列表。
        """
        return []

    def _extract_thinking_delta(self, delta: Any) -> str:
        """
        从流式 delta 对象中提取 thinking 增量（子类可覆盖）。

        标准 OpenAI API 不返回 thinking 内容，返回空字符串。
        """
        return ""

    def _extract_reasoning_delta(self, delta: Any) -> list[dict[str, Any]]:
        """
        从流式 delta 对象中提取 reasoning 增量数据（子类可覆盖）。

        标准 OpenAI API 不返回 reasoning 内容，返回空列表。
        """
        return []

    def _get_extra_body(self) -> dict[str, Any] | None:
        """
        获取请求的额外参数（子类可覆盖）。

        标准 OpenAI API 不需要额外参数，返回 None。
        """
        return None

    def _get_request_extra_body(self, request: Request) -> dict[str, Any] | None:
        """按请求获取额外参数（默认回退至 _get_extra_body，子类可按 request 覆写）。"""
        return self._get_extra_body()

    def _convert_thinking_for_request(self, thinking: str) -> dict[str, Any] | None:
        """
        将 thinking 转换为请求格式（子类可覆盖）。

        标准 OpenAI API 不支持回传 thinking，返回 None。
        """
        return None

    # --- 协议载荷转换辅助 ---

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

        # 流式模式显式开启 include_usage，确保服务端在尾块回传完整 token 统计
        if stream:
            create_params["stream"] = True
            create_params["stream_options"] = {"include_usage": True}

        extra_body: dict[str, Any] | None = self._get_request_extra_body(request)
        if extra_body:
            create_params["extra_body"] = extra_body

        if request.tool_schemas:
            create_params["tools"] = [t.get_schema() for t in request.tool_schemas]

        return create_params

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """
        将内部 Message 格式转换为 OpenAI API 格式。

        内部格式支持 tool_results，需要拆分为多条 tool 角色消息。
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
                    # 转换 tool_calls 为 OpenAI 格式（Chat Completions 协议要求 arguments 为 JSON 字符串）
                    message_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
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

    def _resolve_attachment_source(self, attachment: Attachment) -> tuple[str, str]:
        """将附件来源统一转换为 URL 或 data URL。"""
        mime: str = ""

        if attachment.url and attachment.path:
            raise ValueError("附件 url 和 path 不能同时设置")

        if not attachment.url and not attachment.path:
            raise ValueError("附件必须设置 url 或 path")

        # 阶段 1：远程 URL 直接透传，并尽量从去掉查询串的路径推断 MIME
        if attachment.url:
            mime = (
                attachment.mime
                or mimetypes.guess_type(attachment.url.split("?", maxsplit=1)[0])[0]
                or ""
            )
            return attachment.url, mime

        # 阶段 2：本地文件校验存在性与 MIME 后编码为 base64 data URL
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


def parse_openai_model(model: OpenAIModel) -> ModelInfo:
    """解析 OpenAI 兼容 Models API 列表项。"""
    model_id: str = model.id
    owned_by: str = model.owned_by or ""

    # id 含 '/' 时拆分 provider，否则回退使用 owned_by
    if "/" in model_id:
        provider, name = model_id.split("/", 1)
        return ModelInfo(id=model_id, provider=provider, name=name)
    return ModelInfo(id=model_id, provider=owned_by, name=model_id)


def _extract_reasoning_content(payload: Any) -> str:
    """从兼容网关的完整消息或流式增量中读取 reasoning_content，缺失或为空时返回空串。"""
    if hasattr(payload, "reasoning_content") and payload.reasoning_content:
        return str(payload.reasoning_content)
    return ""


def _extract_completion_usage(raw_usage: Any) -> Usage:
    """从 Chat Completions usage 提取非重叠四桶用量（支持缓存读写明细）。"""
    prompt_tokens: int = coerce_non_negative_int(getattr(raw_usage, "prompt_tokens", None))
    output_tokens: int = coerce_non_negative_int(getattr(raw_usage, "completion_tokens", None))
    cache_read: int = 0
    cache_write: int = 0

    # 优先读取标准 prompt_tokens_details 中的缓存读写计数（兼容字典与模型对象）
    details: Any = getattr(raw_usage, "prompt_tokens_details", None)
    if isinstance(details, dict):
        cache_read = coerce_non_negative_int(details.get("cached_tokens"))
        cache_write = coerce_non_negative_int(details.get("cache_write_tokens"))
    elif details is not None:
        cache_read = coerce_non_negative_int(getattr(details, "cached_tokens", None))
        cache_write = coerce_non_negative_int(getattr(details, "cache_write_tokens", None))

    # 兼容 DeepSeek 等在 usage 顶层返回 prompt_cache_hit_tokens 的实现
    if not cache_read:
        cache_read = coerce_non_negative_int(getattr(raw_usage, "prompt_cache_hit_tokens", None))

    # Chat Completions 的 prompt_tokens 包含缓存部分，须扣除 cache_read 与 cache_write 得到非重叠输入桶
    return Usage(
        input_tokens=max(0, prompt_tokens - cache_read - cache_write),
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )
