"""OpenAI Responses API 网关（同时兼容 DeepSeek `/responses` 端点）。"""

import base64
from collections.abc import Generator
import json
import mimetypes
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI
from openai.types.responses import Response as OAIResponse
from openai.types.responses.response_stream_event import ResponseStreamEvent

from ..constant import AttachmentKind, DeltaEvent, Role
from ..gateway import BaseGateway, build_tool_call, coerce_non_negative_int, sanitize_diagnostic
from ..object import (
    Attachment,
    Delta,
    FinishReason,
    Message,
    ModelInfo,
    Request,
    Response,
    ToolCall,
    Usage,
)
from ..tools.helpers.file_image import (
    ToolImageSnapshot,
    append_tool_image_notes,
    format_unavailable_tool_image_note,
    resolve_tool_image_bytes,
)
from ..catalog import merge_model_infos


def _extract_responses_usage(raw_usage: Any) -> Usage:
    """将 OpenAI Responses API 的 usage 转换为非重叠四分桶 Usage。"""
    if raw_usage is None:
        return Usage()

    raw_input: int = coerce_non_negative_int(getattr(raw_usage, "input_tokens", None))
    output_tokens: int = coerce_non_negative_int(getattr(raw_usage, "output_tokens", None))

    details: Any = getattr(raw_usage, "input_tokens_details", None)
    cache_read: int = (
        coerce_non_negative_int(details.get("cached_tokens"))
        if isinstance(details, dict)
        else coerce_non_negative_int(getattr(details, "cached_tokens", None))
    )

    # Responses API 的 input_tokens 已包含 cached_tokens，须扣除以换算为非重叠输入分桶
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

    # 仅 max_output_tokens 归为 LENGTH，其余不完整原因（如 content_filter）保留为 UNKNOWN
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
    # 输出截断可能让 function_call 停在 status="incomplete"，即便 JSON 表面合法也必须拒执行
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


def _resolve_response_finish_reason(
    status: str,
    oai_resp: Any,
    *,
    has_tool_calls: bool,
) -> FinishReason:
    """将 Responses API 终态 status 与工具调用信息统一映射为 FinishReason。"""
    if status == "failed":
        return FinishReason.ERROR
    # incomplete 优先于 has_tool_calls，避免响应被截断时仍按正常 TOOL_CALLS 继续派发
    if status == "incomplete":
        return _resolve_incomplete_finish_reason(oai_resp)
    if has_tool_calls:
        return FinishReason.TOOL_CALLS
    if status == "completed":
        return FinishReason.STOP
    return FinishReason.UNKNOWN


class OpenaiGateway(BaseGateway):
    """
    OpenAI Responses API 网关。

    调用 `/v1/responses` 端点，支持多模态附件、function calling、流式输出与思考文本透传；
    不回传 reasoning items，避免触发 OpenAI 对相邻 item 关系的严格校验。
    """

    default_name: str = "OpenAI"

    default_setting: dict[str, Any] = {
        "base_url": "",
        "api_key": "",
        "proxy": "",
        "reasoning_effort": ["high", "medium", "low", "minimal", "off"],
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化 OpenAI Responses 网关实例与默认推理档位。"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name: str = gateway_name

        self.client: OpenAI | None = None  # 经 init() 初始化后的同步 OpenAI SDK 客户端
        self._is_deepseek: bool = False  # 标识当前是否指向 DeepSeek /responses 兼容端点
        self.reasoning_effort: str = "medium"  # 网关级默认推理强度档位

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
            match attachment.kind:
                case AttachmentKind.IMAGE:
                    # 历史工具图片引用的本地快照可能已被清理，失效时降级为文字说明而非中断会话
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

                case AttachmentKind.FILE:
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

                case _:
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
            # Responses API 将 system 提示词放在顶层 instructions，不混入 input 项
            if msg.role == Role.SYSTEM:
                instructions = msg.content
                continue

            if msg.tool_results:
                for tool_result in msg.tool_results:
                    output: str | list[dict[str, Any]] = (
                        self._build_content_parts(tool_result.content, tool_result.attachments, is_tool_result=True)
                        if tool_result.attachments
                        else tool_result.content
                    )
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": tool_result.id,
                        "output": output,
                    })
                continue

            if msg.tool_calls:
                # 助手正文须排在 function_call 之前，避免 DeepSeek 校验工具调用组与结果相邻性失败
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

            # 跳过仅有思考而无正文与工具调用的空助手消息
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
            match item.type:
                case "message":
                    for part in item.content:
                        if part.type == "output_text":
                            content += part.text

                case "function_call":
                    tool_calls.append(_build_responses_tool_call(item))

                case "reasoning":
                    # 优先读取 OpenAI reasoning.summary，缺失时回退到 DeepSeek 等端点的 content 字段
                    parts: list[str] = [
                        summary_item.text
                        for summary_item in (item.summary or item.content or [])
                        if summary_item.text
                    ]

                    if parts:
                        thinking = "\n".join(parts)

        finish_reason: FinishReason = _resolve_response_finish_reason(
            oai_resp.status or "",
            oai_resp,
            has_tool_calls=bool(tool_calls),
        )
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

        # DeepSeek /responses 关闭思考须显式发送 effort="none"，OpenAI 官方端点 off 时省略 reasoning 字段；
        # 启用推理时统一附带 summary="detailed" 以请求可读思考摘要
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
        """流式调用 Responses API，按事件增量产出正文、思考文本、工具调用与终态。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        create_params: dict[str, Any] = self._build_create_params(request, stream=True)
        response_id: str = ""
        # 记录每个推理 item_id 首个到达的思考流事件类型，防止 summary 与原文双份输出
        thinking_sources: dict[str, str] = {}

        # 使用上下文管理器确保流正常结束或提前中断时自动关闭底层 HTTP 连接
        event: ResponseStreamEvent
        with self.client.responses.create(**create_params) as stream:
            for event in stream:
                match event.type:
                    case "response.created":
                        response_id = event.response.id

                    case "response.output_text.delta":
                        yield Delta(id=response_id, content=event.delta)

                    case "response.reasoning_summary_text.delta" | "response.reasoning_text.delta":
                        # 同一推理项只透传最先出现的文本流，避免重复展示摘要和正文
                        item_id: str = getattr(event, "item_id", "")
                        if event.delta and thinking_sources.setdefault(item_id, event.type) == event.type:
                            yield Delta(id=response_id, thinking=event.delta)

                    case "response.output_item.done":
                        # 单个 function_call 完整落定后立即以 TOOL_CALLS 增量上报
                        item = event.item
                        if item.type == "function_call":
                            tool_call: ToolCall = _build_responses_tool_call(item)
                            yield Delta(
                                id=response_id,
                                tool_calls=[tool_call],
                                finish_reason=FinishReason.TOOL_CALLS,
                            )

                    case "response.failed":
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

                    case "response.completed" | "response.incomplete":
                        # 终态事件携带最终 output 与 usage；事件名或响应 status 任一为 incomplete 均按未完成处理
                        oai_resp: OAIResponse = event.response
                        has_function_calls: bool = any(
                            output_item.type == "function_call"
                            for output_item in (oai_resp.output or [])
                        )
                        effective_status: str = (
                            "incomplete"
                            if event.type == "response.incomplete"
                            or (oai_resp.status or "") == "incomplete"
                            else "completed"
                        )
                        yield Delta(
                            id=response_id,
                            finish_reason=_resolve_response_finish_reason(
                                effective_status,
                                oai_resp,
                                has_tool_calls=has_function_calls,
                            ),
                            usage=_extract_responses_usage(oai_resp.usage),
                        )
                        return

            # 单个工具项完成后仍需整轮终态，流提前结束时让引擎丢弃未结算的调用。
            yield Delta(
                id=response_id,
                event=DeltaEvent.ERROR,
                payload={"message": "Responses 流缺少整轮终态"},
                finish_reason=FinishReason.ERROR,
            )

    def list_models(self) -> list[ModelInfo]:
        """查询当前端点可用模型列表并合并静态能力元数据。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        infos: list[ModelInfo] = [
            ModelInfo(
                id=model.id,
                provider=model.owned_by or "",
                name=model.id,
            )
            for model in self.client.models.list()
        ]
        return merge_model_infos(sorted(infos, key=lambda x: x.id))
