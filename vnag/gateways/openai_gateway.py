from typing import Any
from pathlib import Path
from collections.abc import Generator
import base64
import json
import mimetypes

import httpx
from openai import OpenAI
from openai.types.responses import Response as OAIResponse
from openai.types.responses.response_stream_event import ResponseStreamEvent

from vnag.gateway import BaseGateway, build_tool_call, non_neg_int, sanitize_diagnostic
from vnag.gateways.catalog import merge_model_infos
from vnag.object import (
    FinishReason,
    Request,
    Response,
    Delta,
    Usage,
    Message,
    ToolCall,
    Attachment,
    ModelInfo,
)
from vnag.constant import Role, AttachmentKind, DeltaEvent
from vnag.tools._image import (
    ToolImageSnapshot,
    append_tool_image_notes,
    format_unavailable_tool_image_note,
    resolve_tool_image_bytes,
)


def _extract_responses_usage(raw_usage: Any) -> Usage:
    """将 OpenAI Responses API 的 usage 转换为非重叠四分桶 Usage。"""
    if raw_usage is None:
        return Usage()

    raw_input: int = non_neg_int(getattr(raw_usage, "input_tokens", None))
    output_tokens: int = non_neg_int(getattr(raw_usage, "output_tokens", None))
    details: Any = getattr(raw_usage, "input_tokens_details", None)
    cache_read: int = (
        non_neg_int(details.get("cached_tokens"))
        if isinstance(details, dict)
        else non_neg_int(getattr(details, "cached_tokens", None))
    )

    return Usage(
        input_tokens=max(0, raw_input - cache_read),
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
    )


def _resolve_incomplete_finish_reason(oai_resp: Any) -> FinishReason:
    """按 Responses API 的 incomplete_details.reason 分流 incomplete 结束原因。"""
    details: Any = getattr(oai_resp, "incomplete_details", None)
    if details is None:
        return FinishReason.LENGTH
    reason: Any = (
        details.get("reason")
        if isinstance(details, dict)
        else getattr(details, "reason", None)
    )
    if isinstance(reason, str) and reason.strip().lower() == "max_output_tokens":
        return FinishReason.LENGTH
    return FinishReason.UNKNOWN


def _format_failed_response_error(oai_resp: Any) -> str:
    """从 Responses API 的 response.failed 载荷中提取并脱敏错误诊断说明。"""
    err: Any = getattr(oai_resp, "error", None)
    if isinstance(err, dict):
        code: Any = err.get("code")
        message: Any = err.get("message")
    elif err is not None:
        code = getattr(err, "code", None)
        message = getattr(err, "message", None)
    else:
        code, message = None, None

    parts: list[str] = [str(p) for p in (code, message) if p]
    raw: str = ": ".join(parts) if parts else (str(err) if err else "OpenAI 响应失败 (response.failed)")
    return sanitize_diagnostic(raw)


def _build_responses_tool_call(item: Any) -> ToolCall:
    """将 Responses API function_call 项转换为 ToolCall，显式拦截未完成状态。"""
    tc: ToolCall = build_tool_call(item.call_id, item.name, item.arguments)
    item_status: Any = getattr(item, "status", None)
    if isinstance(item_status, str) and item_status.strip().lower() == "incomplete":
        if tc.parse_error:
            return tc
        return ToolCall(
            id=tc.id,
            name=tc.name,
            arguments={},
            raw_arguments=tc.raw_arguments,
            parse_error=sanitize_diagnostic(
                f"工具 [{tc.name}] 参数未完成 (status=incomplete)，已拒绝执行"
            ),
        )
    return tc


class OpenaiGateway(BaseGateway):
    """
    OpenAI Responses API 网关

    调用 OpenAI /v1/responses 端点，支持纯文本、function calling、
    流式输出及思考文本透传。

    reasoning 策略：
    - 按推理档位请求 reasoning，兼容 DeepSeek 的显式关闭方式
    - thinking 字段存放摘要或兼容端点返回的思考正文
    - 不回传 reasoning items（避免触发 OpenAI 对 item 邻接关系的严格校验）
    """

    default_name: str = "OpenAI"

    default_setting: dict = {
        "base_url": "",
        "api_key": "",
        "proxy": "",
        "reasoning_effort": ["high", "medium", "low", "minimal", "off"]
    }

    def __init__(self, gateway_name: str = "") -> None:
        """构造函数"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name = gateway_name

        self.client: OpenAI | None = None
        self._is_deepseek: bool = False
        self.reasoning_effort: str = "medium"

    def _resolve_attachment_source(self, attachment: Attachment) -> tuple[str, str]:
        """将附件转换为 Responses API 可接受的 URL 或 data URL。"""
        if attachment.url and attachment.path:
            raise ValueError("附件 url 和 path 不能同时设置")

        if not attachment.url and not attachment.path:
            raise ValueError("附件必须设置 url 或 path")

        if attachment.url:
            mime: str = (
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

    def _build_content_parts(
        self,
        text: str,
        attachments: list[Attachment],
        *,
        is_tool_result: bool = False,
    ) -> str | list[dict[str, Any]]:
        """构造 Responses API 多模态内容块列表；历史工具图片全部失效时降级为纯文本。"""
        attachment_parts: list[dict[str, Any]] = []
        unavailable_notes: list[str] = []

        for attachment in attachments:
            if attachment.kind == AttachmentKind.IMAGE:
                if is_tool_result and attachment.path:
                    if attachment.url:
                        raise ValueError("附件 url 和 path 不能同时设置")
                    snapshot: ToolImageSnapshot | None = resolve_tool_image_bytes(attachment)
                    if snapshot is None:
                        unavailable_notes.append(format_unavailable_tool_image_note(attachment))
                        continue
                    source: str = (
                        f"data:{snapshot.mime};base64,"
                        f"{base64.b64encode(snapshot.data).decode('ascii')}"
                    )
                else:
                    source, mime = self._resolve_attachment_source(attachment)
                    if mime and not mime.startswith("image/"):
                        raise ValueError(f"不支持的图片 MIME 类型: {mime}")
                attachment_parts.append({
                    "type": "input_image",
                    "image_url": source,
                })
                continue

            if attachment.kind == AttachmentKind.FILE:
                source, _ = self._resolve_attachment_source(attachment)
                if attachment.url:
                    attachment_parts.append({
                        "type": "input_file",
                        "file_url": source,
                    })
                else:
                    attachment_parts.append({
                        "type": "input_file",
                        "filename": self._resolve_attachment_name(attachment),
                        "file_data": source,
                    })
                continue

            raise ValueError(f"当前网关暂不支持附件类型: {attachment.kind.value}")

        combined_text: str = append_tool_image_notes(text, unavailable_notes)
        if not attachment_parts:
            return combined_text

        content_parts: list[dict[str, Any]] = []
        if combined_text:
            content_parts.append({
                "type": "input_text",
                "text": combined_text,
            })
        content_parts.extend(attachment_parts)
        return content_parts

    def _build_user_content(
        self, msg: Message
    ) -> str | list[dict[str, Any]]:
        """构造 Responses API 的 user content。"""
        if not msg.attachments:
            return msg.content

        if msg.role != Role.USER:
            raise ValueError("当前仅支持用户消息携带附件")

        return self._build_content_parts(msg.content, msg.attachments)

    def _convert_input(
        self, messages: list[Message]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        将内部 Message 列表转换为 Responses API 的 input 列表和 instructions。

        返回 (input_items, instructions)。
        """
        input_items: list[dict[str, Any]] = []
        instructions: str | None = None

        for msg in messages:
            if msg.role == Role.SYSTEM:
                instructions = msg.content
                continue

            if msg.tool_results:
                for tr in msg.tool_results:
                    output: str | list[dict[str, Any]] = (
                        self._build_content_parts(tr.content, tr.attachments, is_tool_result=True)
                        if tr.attachments
                        else tr.content
                    )
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": tr.id,
                        "output": output,
                    })
                continue

            if msg.tool_calls:
                # DeepSeek 要求工具调用组与结果之间不能插入助手正文。
                if msg.content:
                    input_items.append({
                        "role": msg.role.value,
                        "content": msg.content,
                    })
                for tc in msg.tool_calls:
                    input_items.append({
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    })
                continue

            content: str | list[dict[str, Any]] = self._build_user_content(msg)
            if msg.role == Role.ASSISTANT and not content:
                continue
            input_items.append({
                "role": msg.role.value,
                "content": content,
            })

        return input_items, instructions

    def _build_tools(self, request: Request) -> list[dict[str, Any]]:
        """将 ToolSchema 列表转换为 Responses API 工具格式。"""
        tools: list[dict[str, Any]] = []
        for ts in request.tool_schemas:
            tools.append({
                "type": "function",
                "name": ts.name,
                "description": ts.description,
                "parameters": ts.parameters,
            })
        return tools

    def _parse_response(self, oai_resp: OAIResponse) -> Response:
        """将 OAI Responses API 返回值解析为内部 Response 对象。"""
        content: str = ""
        thinking: str = ""
        tool_calls: list[ToolCall] = []

        for item in oai_resp.output or []:
            if item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        content += part.text

            elif item.type == "function_call":
                tool_calls.append(_build_responses_tool_call(item))

            elif item.type == "reasoning":
                parts: list[str] = [s.text for s in (item.summary or item.content or []) if s.text]
                if parts:
                    thinking = "\n".join(parts)

        status = oai_resp.status or ""
        if status == "failed":
            finish_reason: FinishReason = FinishReason.ERROR
        elif status == "incomplete":
            finish_reason = _resolve_incomplete_finish_reason(oai_resp)
        elif tool_calls:
            finish_reason = FinishReason.TOOL_CALLS
        elif status == "completed":
            finish_reason = FinishReason.STOP
        else:
            finish_reason = FinishReason.UNKNOWN

        usage: Usage = _extract_responses_usage(oai_resp.usage)

        message = Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
        )

        return Response(
            id=oai_resp.id,
            content=content,
            thinking=thinking,
            usage=usage,
            finish_reason=finish_reason,
            message=message,
        )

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

        self.reasoning_effort = setting.get("reasoning_effort", "medium")
        self._is_deepseek = httpx.URL(base_url).host == "api.deepseek.com"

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
        """构造 Responses API 请求参数，优先采用请求级 reasoning_effort。"""
        input_items, instructions = self._convert_input(request.messages)
        create_params: dict[str, Any] = {
            "model": request.model,
            "input": input_items,
        }
        if stream:
            create_params["stream"] = True

        effort: str = (request.reasoning_effort or self.reasoning_effort or "").strip().lower()
        if effort == "off" and self._is_deepseek:
            create_params["reasoning"] = {"effort": "none"}
        elif effort and effort != "off":
            create_params["reasoning"] = {
                "effort": effort,
                "summary": "detailed",
            }

        if instructions:
            create_params["instructions"] = instructions

        if request.temperature is not None:
            create_params["temperature"] = request.temperature

        if request.max_tokens is not None:
            create_params["max_output_tokens"] = request.max_tokens

        if request.tool_schemas:
            create_params["tools"] = self._build_tools(request)

        return create_params

    def invoke(self, request: Request) -> Response:
        """常规调用接口：发送消息并一次性返回结果。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="", usage=Usage())

        create_params: dict[str, Any] = self._build_create_params(request, stream=False)
        oai_resp: OAIResponse = self.client.responses.create(**create_params)

        return self._parse_response(oai_resp)

    def stream(self, request: Request) -> Generator[Delta]:
        """流式调用接口"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        create_params: dict[str, Any] = self._build_create_params(request, stream=True)
        response_id: str = ""
        thinking_sources: dict[str, str] = {}

        event: ResponseStreamEvent
        with self.client.responses.create(**create_params) as stream:
            for event in stream:
                if event.type == "response.created":
                    response_id = event.response.id
                    continue

                if event.type == "response.output_text.delta":
                    yield Delta(id=response_id, content=event.delta)

                elif event.type == "response.reasoning_summary_text.delta" or event.type == "response.reasoning_text.delta":
                    # 同一推理项只透传最先出现的文本流，避免重复展示摘要和正文。
                    item_id: str = getattr(event, "item_id", "")
                    if event.delta and thinking_sources.setdefault(item_id, event.type) == event.type:
                        yield Delta(id=response_id, thinking=event.delta)

                elif event.type == "response.output_item.done":
                    item = event.item
                    if item.type == "function_call":
                        tc: ToolCall = _build_responses_tool_call(item)
                        yield Delta(
                            id=response_id,
                            tool_calls=[tc],
                            finish_reason=FinishReason.TOOL_CALLS,
                        )

                elif event.type == "response.failed":
                    failed_resp: Any = getattr(event, "response", None)
                    failed_id: str = response_id or str(getattr(failed_resp, "id", "") or "")
                    failed_raw_usage: Any = getattr(failed_resp, "usage", None)
                    yield Delta(
                        id=failed_id,
                        event=DeltaEvent.ERROR,
                        payload={"message": _format_failed_response_error(failed_resp)},
                        finish_reason=FinishReason.ERROR,
                        usage=(
                            _extract_responses_usage(failed_raw_usage)
                            if failed_raw_usage is not None
                            else None
                        ),
                    )
                    return

                elif event.type == "response.completed" or event.type == "response.incomplete":
                    oai_resp: OAIResponse = event.response
                    status: str = oai_resp.status or ""
                    has_function_calls: bool = any(
                        item.type == "function_call" for item in (oai_resp.output or [])
                    )

                    if event.type == "response.incomplete" or status == "incomplete":
                        finish_reason: FinishReason = _resolve_incomplete_finish_reason(oai_resp)
                    elif has_function_calls:
                        finish_reason = FinishReason.TOOL_CALLS
                    else:
                        finish_reason = FinishReason.STOP

                    usage: Usage = _extract_responses_usage(oai_resp.usage)

                    yield Delta(
                        id=response_id,
                        finish_reason=finish_reason,
                        usage=usage,
                    )
                    return

    def list_models(self) -> list[ModelInfo]:
        """查询可用模型列表"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        models = self.client.models.list()
        infos: list[ModelInfo] = []
        for model in models:
            infos.append(
                ModelInfo(
                    id=model.id,
                    provider=model.owned_by or "",
                    name=model.id,
                )
            )
        return merge_model_infos(sorted(infos, key=lambda x: x.id))
