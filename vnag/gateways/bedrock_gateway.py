"""AWS Bedrock Converse API 网关（支持 Claude 自适应/固定预算思考、密文回放与多模态工具附件）。"""

import base64
from collections.abc import Generator
import mimetypes
import os
from pathlib import Path
import re
from typing import Any, Final

import boto3
from botocore.config import Config as BotoConfig

from ..constant import AttachmentKind, FinishReason, Role
from ..gateway import BaseGateway, build_tool_call, coerce_non_negative_int, sanitize_diagnostic
from ..object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from ..tools.helpers.file_image import (
    ToolImageSnapshot,
    append_tool_image_notes,
    format_unavailable_tool_image_note,
    resolve_tool_image_bytes,
)
from ..catalog import merge_model_infos


# Bedrock Converse stopReason 到内部 FinishReason 的映射
BEDROCK_FINISH_REASON_MAP: Final[dict[str, FinishReason]] = {
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
}

# 这些模型只接受 adaptive thinking；budget_tokens 会被拒绝。
# 子串同时覆盖 4.6/4.7/4.8 以及 5、5.1、5.5。
_ADAPTIVE_THINKING_MARKERS: Final[tuple[str, ...]] = (
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable-5",
    "claude-mythos-5",
)

# Fable / Mythos 连 disabled 也不接受，请求里仍要发 adaptive。
_ADAPTIVE_ONLY_MARKERS: Final[tuple[str, ...]] = (
    "claude-fable-5",
    "claude-mythos-5",
)

# Bedrock adaptive thinking 允许的 output_config.effort 档位白名单
_BEDROCK_VALID_EFFORTS: Final[frozenset[str]] = frozenset({
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
})

# Bedrock Converse 图片块支持的格式及单图大小/分辨率硬上限（3.75 MiB、8000 px）
_BEDROCK_IMAGE_FORMATS: Final[frozenset[str]] = frozenset({
    "png",
    "jpeg",
    "gif",
    "webp",
})
_BEDROCK_IMAGE_MAX_BYTES: Final[int] = 3_932_160
_BEDROCK_IMAGE_MAX_DIMENSION: Final[int] = 8000

# Bedrock document.name 合法字符清洗与连续空白折叠正则
_BEDROCK_DOC_NAME_INVALID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^0-9A-Za-z\s\-\(\)\[\]]+")
_BEDROCK_MULTI_SPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\s+")


def _extract_bedrock_usage(raw_usage: dict[str, Any] | None) -> Usage:
    """从 Bedrock Converse usage 字典提取非重叠四桶用量（inputTokens 不含缓存，不做减法）。"""
    if not isinstance(raw_usage, dict):
        return Usage()
    # Bedrock 返回的 inputTokens 与 cacheReadInputTokens/cacheWriteInputTokens 互不重叠，直接透传
    return Usage(
        input_tokens=coerce_non_negative_int(raw_usage.get("inputTokens")),
        output_tokens=coerce_non_negative_int(raw_usage.get("outputTokens")),
        cache_read_tokens=coerce_non_negative_int(raw_usage.get("cacheReadInputTokens")),
        cache_write_tokens=coerce_non_negative_int(raw_usage.get("cacheWriteInputTokens")),
    )


class BedrockGateway(BaseGateway):
    """连接 AWS Bedrock Converse API 的网关，支持思考块、密文回放与多模态工具结果。"""

    default_name: str = "Bedrock"

    default_setting: dict[str, Any] = {
        "region_name": "us-east-1",
        "api_key": "",
        "proxy": "",
        "thinking_mode": ["adaptive", "enabled", "disabled"],
        "thinking_effort": ["max", "xhigh", "high", "medium", "low"],
        "thinking_budget_tokens": 2000,
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化 Bedrock 网关实例与默认思考参数。"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name: str = gateway_name

        # 数据面客户端（bedrock-runtime，推理调用）与控制面客户端（bedrock，列举模型）
        self.client: Any | None = None
        self.meta_client: Any | None = None

        # 网关级默认思考配置（仅对 Bedrock 托管的 Anthropic 模型生效）
        self.thinking_mode: str = "adaptive"
        self.thinking_effort: str = "medium"
        self.thinking_budget_tokens: int = 2000

    def _read_attachment_bytes(self, attachment: Attachment) -> tuple[bytes, str]:
        """读取 Bedrock 本地附件并返回 (bytes, mime)。"""
        if attachment.url:
            raise ValueError("Bedrock 网关当前仅支持本地 path 附件")
        if not attachment.path:
            raise ValueError("附件必须设置 path")

        file_path: Path = Path(attachment.path)
        if not file_path.is_file():
            raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

        mime: str = attachment.mime or mimetypes.guess_type(file_path.name)[0] or ""
        if not mime:
            raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

        return file_path.read_bytes(), mime

    def _resolve_attachment_name(self, attachment: Attachment) -> str:
        """推断并清洗符合 Bedrock Converse 字符集与长度约束的文档名称。"""
        raw: str = attachment.name or (Path(attachment.path).stem if attachment.path else "")
        cleaned: str = _BEDROCK_DOC_NAME_INVALID_PATTERN.sub("-", raw)
        cleaned = _BEDROCK_MULTI_SPACE_PATTERN.sub(" ", cleaned).strip(" -")[:200].strip(" -")
        return cleaned or "attachment"

    def _build_attachment_blocks(
        self,
        attachments: list[Attachment],
        *,
        is_tool_result: bool = False,
    ) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """将本地附件列表编码为 Bedrock image / document 内容块，返回 `(blocks, has_document, unavailable_notes)`。"""
        content_blocks: list[dict[str, Any]] = []
        has_document: bool = False
        unavailable_notes: list[str] = []

        for attachment in attachments:
            match attachment.kind:
                case AttachmentKind.IMAGE:
                    if is_tool_result:
                        if attachment.url:
                            raise ValueError("Bedrock 网关当前仅支持本地 path 附件")
                        # 工具图片按 Bedrock 体积与分辨率硬上限缩放读取；快照缺失时降级为文本占位
                        snapshot: ToolImageSnapshot | None = resolve_tool_image_bytes(
                            attachment,
                            max_bytes=_BEDROCK_IMAGE_MAX_BYTES,
                            max_dimension=_BEDROCK_IMAGE_MAX_DIMENSION,
                        )
                        if snapshot is None:
                            unavailable_notes.append(format_unavailable_tool_image_note(attachment))
                            continue
                        raw_bytes, mime = snapshot.data, snapshot.mime
                    else:
                        raw_bytes, mime = self._read_attachment_bytes(attachment)

                    if not mime.startswith("image/"):
                        raise ValueError(f"Bedrock 不支持的图片 MIME 类型: {mime}")
                    image_format: str = mime.split("/", maxsplit=1)[1].lower()
                    # Bedrock Converse 图片格式枚举仅认 "jpeg"，不认 "jpg"
                    if image_format == "jpg":
                        image_format = "jpeg"
                    if image_format not in _BEDROCK_IMAGE_FORMATS:
                        raise ValueError(f"Bedrock 不支持的图片格式: {mime}")
                    content_blocks.append({
                        "image": {
                            "format": image_format,
                            # Converse API 直接接收原始 bytes，无需手动 base64 编码
                            "source": {"bytes": raw_bytes},
                        }
                    })

                case AttachmentKind.FILE:
                    raw_bytes, mime = self._read_attachment_bytes(attachment)
                    if mime != "application/pdf":
                        raise ValueError("Bedrock 网关当前仅支持 PDF 文件附件")
                    has_document = True
                    content_blocks.append({
                        "document": {
                            "format": "pdf",
                            "name": self._resolve_attachment_name(attachment),
                            "source": {"bytes": raw_bytes},
                        }
                    })

                case _:
                    raise ValueError(f"当前网关暂不支持附件类型: {attachment.kind.value}")

        return content_blocks, has_document, unavailable_notes

    def _build_content_blocks(
        self,
        text: str,
        attachments: list[Attachment],
        *,
        is_tool_result: bool = False,
    ) -> list[dict[str, Any]]:
        """构造 Bedrock 文本+附件内容块列表，含失效历史图片时追加占位说明。"""
        attachment_blocks, has_document, unavailable_notes = self._build_attachment_blocks(
            attachments,
            is_tool_result=is_tool_result,
        )
        combined_text: str = append_tool_image_notes(text, unavailable_notes)

        content_blocks: list[dict[str, Any]] = []
        if combined_text:
            content_blocks.append({"text": combined_text})
        content_blocks.extend(attachment_blocks)

        # Bedrock Converse 硬约束：携带 document 块的消息必须至少包含一个非空 text 块
        if has_document and not any("text" in block for block in content_blocks):
            content_blocks.insert(0, {"text": "请分析该文档。"})

        return content_blocks

    def _build_tool_result_content(self, tool_result: ToolResult) -> list[dict[str, Any]]:
        """构造 Bedrock Converse toolResult content blocks（无附件时保留单文本块以满足非空约束）。"""
        if not tool_result.attachments:
            return [{"text": tool_result.content}]
        return self._build_content_blocks(
            tool_result.content,
            tool_result.attachments,
            is_tool_result=True,
        )

    def _convert_messages(  # noqa: C901
        self, messages: list[Message]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        将内部格式转换为 Bedrock Converse 格式。

        返回 (system_prompts, bedrock_messages)。
        system 消息单独提取；其余转换为 content block 数组。
        """
        system_prompts: list[dict[str, Any]] = []
        bedrock_messages: list[dict[str, Any]] = []

        def _append_user_blocks(blocks: list[dict[str, Any]]) -> None:
            """追加 user 内容块，紧邻前一条 user 消息时合并以保证严格角色交替。"""
            if not blocks:
                return
            if bedrock_messages and bedrock_messages[-1]["role"] == "user":
                bedrock_messages[-1]["content"].extend(blocks)
            else:
                bedrock_messages.append({"role": "user", "content": blocks})

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_prompts.append({"text": msg.content})
                continue

            # 工具结果：合并为一条 user 消息
            if msg.tool_results:
                content_blocks: list[dict[str, Any]] = []
                for tool_result in msg.tool_results:
                    tool_result_block: dict[str, Any] = {
                        "toolUseId": tool_result.id,
                        "content": self._build_tool_result_content(tool_result),
                    }
                    # 仅工具执行失败时附带 status="error"（省略即默认成功）
                    if tool_result.is_error:
                        tool_result_block["status"] = "error"
                    content_blocks.append({"toolResult": tool_result_block})

                _append_user_blocks(content_blocks)
                continue

            # assistant 消息（可能同时包含 reasoning、text、toolUse）
            if msg.role == Role.ASSISTANT:
                content_blocks = []

                # 回传 reasoningContent（优先使用结构化 reasoning）
                if msg.reasoning:
                    for item in msg.reasoning:
                        reasoning_block = self._build_reasoning_content_block(
                            item
                        )
                        if reasoning_block:
                            content_blocks.append(reasoning_block)

                if msg.content:
                    content_blocks.append({"text": msg.content})

                for tc in msg.tool_calls:
                    content_blocks.append({
                        "toolUse": {
                            "toolUseId": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    })

                if content_blocks:
                    bedrock_messages.append({
                        "role": "assistant",
                        "content": content_blocks,
                    })
                continue

            _append_user_blocks(self._build_content_blocks(msg.content, msg.attachments))

        return system_prompts, bedrock_messages

    def _build_reasoning_content_block(
        self, item: dict[str, Any]
    ) -> dict[str, Any] | None:
        """
        把内部 reasoning item 还原成一个 Converse content block。

        reasoningText.text 在请求侧必填。扩展思考模型会返回只有 signature、
        或 text 为空的块；回放时补上空字符串，否则 botocore 会拒绝。
        redactedContent 与 reasoningText 是 tagged union，密文块不能再带 text。
        """
        has_signature: bool = bool(item.get("signature"))
        has_text: bool = "text" in item
        redacted: Any = item.get("redacted_content")
        has_redacted: bool = redacted is not None

        if has_redacted and not has_text and not has_signature:
            return {
                "reasoningContent": {
                    "redactedContent": self._decode_redacted(redacted),
                }
            }

        if not has_text and not has_signature:
            return None

        reasoning_text: dict[str, Any] = {"text": item.get("text") or ""}
        if has_signature:
            reasoning_text["signature"] = item["signature"]
        return {"reasoningContent": {"reasoningText": reasoning_text}}

    def _extract_reasoning_from_blocks(
        self, content_blocks: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        从 Bedrock 响应的 content blocks 中提取 reasoning 信息。

        返回 (thinking_text, reasoning_list)。
        thinking_text 用于 UI 展示；reasoning_list 保留完整结构供跨轮回传。
        """
        thinking: str = ""
        reasoning: list[dict[str, Any]] = []

        for idx, block in enumerate(content_blocks):
            if "reasoningContent" not in block:
                continue

            rc: dict[str, Any] = block["reasoningContent"]
            item: dict[str, Any] = {"index": idx, "type": "reasoning"}

            reasoning_text: dict[str, Any] | None = rc.get("reasoningText")
            if reasoning_text:
                text: str = reasoning_text.get("text", "")
                if text:
                    item["text"] = text
                    thinking += text

                signature: str = reasoning_text.get("signature", "")
                if signature:
                    item["signature"] = signature

            redacted: Any = rc.get("redactedContent")
            if redacted is not None:
                item["redacted_content"] = self._encode_redacted(redacted)

            reasoning.append(item)

        return thinking, reasoning

    def _encode_redacted(self, raw: Any) -> str:
        """密文存成可写入 JSON 的 ASCII 字符串。"""
        if isinstance(raw, str):
            return raw
        return base64.b64encode(bytes(raw)).decode("ascii")

    def _decode_redacted(self, value: Any) -> bytes:
        """回放时把 base64 还原成 Bedrock 要求的字节。"""
        if isinstance(value, str):
            return base64.b64decode(value)
        return bytes(value)

    def _append_reasoning_delta(
        self,
        pending: dict[int, dict[str, Any]],
        block_index: int,
        rc_delta: dict[str, Any],
    ) -> str:
        """把一段 reasoning 增量攒进未完成的块，并返回需要展示的文本。"""
        item: dict[str, Any] = pending.setdefault(
            block_index,
            {"index": block_index, "type": "reasoning"},
        )
        text: str = rc_delta.get("text", "")
        if text:
            item["text"] = item.get("text", "") + text

        signature: str = rc_delta.get("signature", "")
        if signature:
            item["signature"] = signature

        # 流式 redactedContent 可能分片下发，先以原始 bytes 累积拼接，待块闭合时再统一 base64 编码
        redacted: Any = rc_delta.get("redactedContent")
        if redacted is not None:
            raw: bytes = redacted.encode("utf-8") if isinstance(redacted, str) else bytes(redacted)
            buffer: bytearray = item.setdefault("_redacted", bytearray())
            buffer.extend(raw)
        return text

    def _finish_reasoning_block(
        self,
        pending: dict[int, dict[str, Any]],
        block_index: int,
    ) -> dict[str, Any] | None:
        """停块时交出完整推理项。密文只编码一次。"""
        item: dict[str, Any] | None = pending.pop(block_index, None)
        if item is None:
            return None

        raw: Any = item.pop("_redacted", None)
        if raw is not None:
            item["redacted_content"] = self._encode_redacted(raw)
        if any(key in item for key in ("text", "signature", "redacted_content")):
            return item
        return None

    def _model_has_marker(self, model_id: str, markers: tuple[str, ...]) -> bool:
        """判断模型 ID 是否命中任一能力标记。"""
        normalized_model_id: str = model_id.lower()
        return any(marker in normalized_model_id for marker in markers)

    def _supports_adaptive_thinking(self, model_id: str) -> bool:
        """判断模型是否支持 Claude adaptive thinking。"""
        return self._model_has_marker(model_id, _ADAPTIVE_THINKING_MARKERS)

    def _adaptive_only_thinking(self, model_id: str) -> bool:
        """Fable / Mythos 不接受 budget_tokens，也不接受 disabled。"""
        return self._model_has_marker(model_id, _ADAPTIVE_ONLY_MARKERS)

    def _adaptive_request_fields(
        self,
        thinking_type: str,
        *,
        effort: str | None = None,
    ) -> dict[str, Any]:
        """构造 adaptive 代际的 thinking 与 effort。effort 必须放在 output_config。"""
        fields: dict[str, Any] = {"thinking": {"type": thinking_type}}
        resolved_effort: str = self.thinking_effort if effort is None else effort
        if resolved_effort:
            fields["output_config"] = {"effort": resolved_effort}
        return fields

    def _get_additional_model_request_fields(
        self,
        model_id: str,
        *,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any] | None:
        """按模型能力与请求推理强度构造 Bedrock 的 thinking 配置。"""
        # 代际 1：非 Anthropic 托管模型不支持 Claude thinking 字段，直接忽略
        normalized_model_id: str = model_id.lower()
        if "anthropic" not in normalized_model_id:
            return None

        requested_effort: str = (reasoning_effort or "").strip().lower()
        adaptive_effort: str | None = (
            requested_effort if requested_effort in _BEDROCK_VALID_EFFORTS else None
        )

        # 代际 2：Fable / Mythos 仅接受 adaptive（连 disabled 亦不允许）
        if self._adaptive_only_thinking(normalized_model_id):
            return self._adaptive_request_fields("adaptive", effort=adaptive_effort)

        # 代际 3：Claude 4.6+ 自适应思考代际，按请求/默认配置切换 disabled 或 adaptive
        if self._supports_adaptive_thinking(normalized_model_id):
            if requested_effort == "off":
                return {"thinking": {"type": "disabled"}}
            if not requested_effort and self.thinking_mode == "disabled":
                return self._adaptive_request_fields("disabled")
            return self._adaptive_request_fields("adaptive", effort=adaptive_effort)

        # 代际 4：旧代际固定预算思考（off/disabled 时不发字段，启用时下发 budget_tokens）
        if requested_effort == "off" or (
            not requested_effort and self.thinking_mode == "disabled"
        ):
            return None

        return {
            "thinking": {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }
        }

    def resolve_thinking_budget(
        self,
        model: str,
        reasoning_effort: str | None = None,
    ) -> int | None:
        """返回旧代际 Bedrock Claude 启用的固定思考预算；非 Anthropic、adaptive 或关闭时返回 None。"""
        normalized_model_id: str = model.lower()
        if (
            "anthropic" not in normalized_model_id
            or self._adaptive_only_thinking(normalized_model_id)
            or self._supports_adaptive_thinking(normalized_model_id)
        ):
            return None

        requested_effort: str = (reasoning_effort or "").strip().lower()
        if requested_effort == "off" or (
            not requested_effort and self.thinking_mode == "disabled"
        ):
            return None

        return self.thinking_budget_tokens if self.thinking_budget_tokens > 0 else None

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        region_name: str = setting.get("region_name", "us-east-1")
        api_key: str = setting.get("api_key", "")
        proxy: str = setting.get("proxy", "")
        self.thinking_mode = setting.get("thinking_mode", "adaptive")
        self.thinking_effort = setting.get("thinking_effort", "medium")
        self.thinking_budget_tokens = int(setting.get("thinking_budget_tokens", 2000))

        if not region_name:
            self.write_log("配置不完整，请检查以下配置项：")
            self.write_log("  - region_name: 区域未设置")
            return False

        # 通过环境变量注入 Bedrock Bearer Token 认证（botocore 会自动读取 AWS_BEARER_TOKEN_BEDROCK）
        if api_key:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key

        # 思考模型可能在首个 token 前思考数分钟，默认 60 秒读超时会中断流式响应。
        config_kwargs: dict[str, Any] = {
            "connect_timeout": 60,
            "read_timeout": 600,
        }
        if proxy:
            config_kwargs["proxies"] = {"https": proxy}
        boto_config = BotoConfig(**config_kwargs)

        # 分别初始化数据面（bedrock-runtime）与控制面（bedrock）客户端
        try:
            self.client = boto3.client(
                service_name="bedrock-runtime",
                region_name=region_name,
                config=boto_config,
            )
            self.meta_client = boto3.client(
                service_name="bedrock",
                region_name=region_name,
                config=boto_config,
            )
        except Exception as e:
            self.write_log(sanitize_diagnostic(f"创建 Bedrock 客户端失败: {e}"))
            return False

        return True

    def _build_converse_params(self, request: Request) -> dict[str, Any]:
        """统一构造 converse() 与 converse_stream() 的请求参数。"""
        system_prompts, bedrock_messages = self._convert_messages(request.messages)
        converse_params: dict[str, Any] = {
            "modelId": request.model,
            "messages": bedrock_messages,
        }
        if system_prompts:
            converse_params["system"] = system_prompts

        additional_fields: dict[str, Any] | None = (
            self._get_additional_model_request_fields(
                request.model,
                reasoning_effort=request.reasoning_effort,
            )
        )
        if additional_fields:
            converse_params["additionalModelRequestFields"] = additional_fields

        inference_config: dict[str, Any] = {}
        if request.max_tokens:
            inference_config["maxTokens"] = request.max_tokens
        if request.temperature is not None:
            inference_config["temperature"] = request.temperature
        if request.top_p is not None:
            inference_config["topP"] = request.top_p
        if inference_config:
            converse_params["inferenceConfig"] = inference_config

        if request.tool_schemas:
            converse_params["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": schema.name,
                            "description": schema.description,
                            "inputSchema": {"json": schema.parameters},
                        }
                    }
                    for schema in request.tool_schemas
                ]
            }

        return converse_params

    def invoke(self, request: Request) -> Response:
        """常规调用接口：发送消息并一次性返回正文、思考与推理块、工具调用与用量。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="", usage=Usage())

        converse_params: dict[str, Any] = self._build_converse_params(request)
        response: dict[str, Any] = self.client.converse(**converse_params)

        usage: Usage = _extract_bedrock_usage(response.get("usage"))
        stop_reason: str = response.get("stopReason", "")
        finish_reason: FinishReason = BEDROCK_FINISH_REASON_MAP.get(
            stop_reason, FinishReason.UNKNOWN
        )

        output_message: dict[str, Any] = response.get("output", {}).get(
            "message", {}
        )
        content_blocks: list[dict[str, Any]] = output_message.get("content", [])

        content: str = ""
        tool_calls: list[ToolCall] = []
        thinking, reasoning = self._extract_reasoning_from_blocks(content_blocks)

        for block in content_blocks:
            if "text" in block:
                content += block["text"]
            elif "toolUse" in block:
                tool_use: dict[str, Any] = block["toolUse"]
                tool_calls.append(
                    build_tool_call(
                        tool_use.get("toolUseId", ""),
                        tool_use.get("name", ""),
                        tool_use.get("input", {}),
                    )
                )

        response_id: str = response.get("ResponseMetadata", {}).get("RequestId", "")
        message = Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            reasoning=reasoning,
            tool_calls=tool_calls,
        )

        return Response(
            id=response_id,
            content=content,
            thinking=thinking,
            usage=usage,
            finish_reason=finish_reason,
            message=message,
        )

    def stream(self, request: Request) -> Generator[Delta]:  # noqa: C901
        """流式调用 Bedrock ConverseStream，按块拼装工具参数与完整推理项。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        converse_params: dict[str, Any] = self._build_converse_params(request)
        response: dict[str, Any] = self.client.converse_stream(**converse_params)
        response_id: str = response.get("ResponseMetadata", {}).get("RequestId", "")

        # 按 contentBlockIndex 累积工具调用和未完成的推理块
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        pending_reasoning: dict[int, dict[str, Any]] = {}

        event_stream: Any = response.get("stream", [])
        for event in event_stream:
            match event:
                case {"contentBlockStart": start_data}:
                    block_index: int = start_data.get("contentBlockIndex", 0)
                    start_block: dict[str, Any] = start_data.get("start", {})
                    if "toolUse" in start_block:
                        tool_use_start: dict[str, Any] = start_block["toolUse"]
                        accumulated_tool_calls[block_index] = {
                            "id": tool_use_start.get("toolUseId", ""),
                            "name": tool_use_start.get("name", ""),
                            "input": "",
                        }

                case {"contentBlockDelta": delta_data}:
                    block_index = delta_data.get("contentBlockIndex", 0)
                    delta_block: dict[str, Any] = delta_data.get("delta", {})

                    if "text" in delta_block:
                        yield Delta(id=response_id, content=delta_block["text"])

                    elif "reasoningContent" in delta_block:
                        # reasoning 增量先攒在块内，文本仍实时交给界面
                        thinking_text: str = self._append_reasoning_delta(
                            pending_reasoning,
                            block_index,
                            delta_block["reasoningContent"],
                        )
                        if thinking_text:
                            yield Delta(id=response_id, thinking=thinking_text)

                    elif "toolUse" in delta_block and block_index in accumulated_tool_calls:
                        accumulated_tool_calls[block_index]["input"] += delta_block[
                            "toolUse"
                        ].get("input", "")

                case {"contentBlockStop": stop_block_data}:
                    # 推理块结束才交出完整项；未收到 stop 的半截块不回放
                    stop_index: int = stop_block_data.get("contentBlockIndex", 0)
                    finished: dict[str, Any] | None = self._finish_reasoning_block(
                        pending_reasoning,
                        stop_index,
                    )
                    if finished:
                        yield Delta(id=response_id, reasoning=[finished])

                case {"messageStop": stop_data}:
                    stop_reason: str = stop_data.get("stopReason", "")
                    finish_reason: FinishReason = BEDROCK_FINISH_REASON_MAP.get(
                        stop_reason, FinishReason.UNKNOWN
                    )
                    delta = Delta(id=response_id, finish_reason=finish_reason)

                    # 只要累积了工具调用就按 block_index 排序输出，绝不静默吞掉坏 JSON 或截断参数
                    if accumulated_tool_calls:
                        tool_calls: list[ToolCall] = []
                        for block_idx in sorted(accumulated_tool_calls):
                            tc_data: dict[str, Any] = accumulated_tool_calls[block_idx]
                            raw_input: str = tc_data["input"]
                            # 仅在正常 TOOL_CALLS 终态下将无参工具的空输入补全为 "{}"；LENGTH 截断时保留空串暴露解析错
                            if finish_reason == FinishReason.TOOL_CALLS and raw_input == "":
                                raw_input = "{}"
                            tool_calls.append(
                                build_tool_call(tc_data["id"], tc_data["name"], raw_input)
                            )
                        accumulated_tool_calls.clear()
                        delta.tool_calls = tool_calls

                    yield delta

                case {"metadata": meta_raw}:
                    meta: dict[str, Any] = meta_raw or {}
                    yield Delta(
                        id=response_id,
                        usage=_extract_bedrock_usage(meta.get("usage")),
                    )

    def list_models(self) -> list[ModelInfo]:
        """通过 Bedrock ListFoundationModels 查询支持文本输出的活跃模型列表。"""
        if not self.meta_client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        try:
            response: dict[str, Any] = self.meta_client.list_foundation_models(
                byOutputModality="TEXT",
            )
        except Exception as exc:
            self.write_log(sanitize_diagnostic(f"查询模型列表失败: {exc}"))
            return []

        summaries: list[dict[str, Any]] = response.get("modelSummaries", [])
        infos: list[ModelInfo] = []

        for summary in summaries:
            model_id: str = summary.get("modelId", "")
            if not model_id:
                continue

            # 跳过已进入 LEGACY 生命周期的弃用模型，避免返回不可调用条目
            lifecycle: dict[str, Any] = summary.get("modelLifecycle") or {}
            if lifecycle.get("status") == "LEGACY":
                continue

            provider: str = (summary.get("providerName") or "").lower()
            infos.append(ModelInfo(id=model_id, provider=provider, name=model_id))

        return merge_model_infos(sorted(infos, key=lambda x: x.id))
