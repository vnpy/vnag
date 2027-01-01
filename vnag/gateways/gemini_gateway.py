"""Google AI Studio Gemini API 网关（支持思考预算配置、thought_signature 跨轮回放与降级重试）。"""

import base64
from collections.abc import Generator
import json
import mimetypes
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import google.genai as genai
from google.genai import types

from ..constant import AttachmentKind, FinishReason, Role
from ..gateway import BaseGateway, coerce_non_negative_int, sanitize_diagnostic
from ..object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Request,
    Response,
    ToolCall,
    Usage,
)
from ..catalog import merge_model_infos


# Gemini Candidate.finish_reason 到内部 FinishReason 的映射
GEMINI_FINISH_REASON_MAP: Final[dict[str, FinishReason]] = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.UNKNOWN,
    "RECITATION": FinishReason.UNKNOWN,
}


# Gemini 2.5 系列推理档位到固定 thinking_budget token 数的映射
_GEMINI_EFFORT_BUDGETS: Final[dict[str, int]] = {
    "low": 1024,
    "medium": 8192,
    "high": 24576,
}


def _extract_gemini_usage(usage_metadata: Any) -> Usage:
    """从 Gemini usage_metadata 提取非重叠四桶用量（output 含 thoughts_token_count）。"""
    prompt_tokens: int = coerce_non_negative_int(getattr(usage_metadata, "prompt_token_count", None))
    candidates_tokens: int = coerce_non_negative_int(getattr(usage_metadata, "candidates_token_count", None))
    thoughts_tokens: int = coerce_non_negative_int(getattr(usage_metadata, "thoughts_token_count", None))
    cache_read: int = coerce_non_negative_int(getattr(usage_metadata, "cached_content_token_count", None))
    # 双口径换算：prompt_token_count 包含缓存命中量需扣除；
    # candidates_token_count 不含思考消耗，需加上 thoughts_token_count 汇总为 output_tokens
    return Usage(
        input_tokens=max(0, prompt_tokens - cache_read),
        output_tokens=candidates_tokens + thoughts_tokens,
        cache_read_tokens=cache_read,
    )


def _build_thinking_config(
    model: str,
    reasoning_effort: str | None,
) -> types.ThinkingConfig | None:
    """按模型与请求推理强度构造 Gemini ThinkingConfig。"""
    effort: str = (reasoning_effort or "").strip().lower()
    if effort == "off":
        # Flash 系列接受 thinking_budget=0 真正关闭思考；Pro 系列不支持 0 预算，省略配置避免 400
        if "flash" in model.lower():
            return types.ThinkingConfig(
                include_thoughts=False,
                thinking_budget=0,
            )
        return None

    budget: int | None = _GEMINI_EFFORT_BUDGETS.get(effort)
    if budget is not None:
        return types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=budget,
        )

    return types.ThinkingConfig(include_thoughts=True)


def _map_finish_reason(raw_reason: Any) -> FinishReason:
    """将 Gemini SDK 结束原因枚举或字符串映射为统一 FinishReason。"""
    if raw_reason is None:
        return FinishReason.UNKNOWN

    value: Any = getattr(raw_reason, "value", raw_reason)
    key: str = str(value).upper()
    # 兼容 "FinishReason.STOP" 等带枚举类前缀的字符串形态，剥离前缀后再查表
    if "." in key:
        key = key.rsplit(".", 1)[-1]
    return GEMINI_FINISH_REASON_MAP.get(key, FinishReason.UNKNOWN)


def _resolve_finish_reason(mapped: FinishReason, *, has_tool_calls: bool) -> FinishReason:
    """工具调用可随 STOP 返回，但不能覆盖 MAX_TOKENS 表示的截断。"""
    if has_tool_calls and mapped != FinishReason.LENGTH:
        return FinishReason.TOOL_CALLS
    return mapped


class GeminiGateway(BaseGateway):
    """连接 Google AI Studio Gemini API 的网关，支持思考配置、签名回放与函数调用。"""

    default_name: str = "Gemini"
    supports_tool_images: bool = False

    default_setting: dict[str, Any] = {
        "api_key": "",
        "proxy": "",
    }

    def __init__(self, gateway_name: str = "") -> None:
        """初始化 Gemini 网关实例。"""
        if not gateway_name:
            gateway_name = self.default_name
        self.gateway_name: str = gateway_name
        self.client: genai.Client | None = None

    def _read_attachment_bytes(self, attachment: Attachment) -> tuple[bytes, str]:
        """读取 Gemini 本地附件并返回 (bytes, mime)。"""
        if attachment.url:
            raise ValueError("Gemini 网关当前仅支持本地 path 附件")
        if not attachment.path:
            raise ValueError("附件必须设置 path")

        file_path: Path = Path(attachment.path)
        if not file_path.is_file():
            raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

        mime: str = attachment.mime or mimetypes.guess_type(file_path.name)[0] or ""
        if not mime:
            raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

        return file_path.read_bytes(), mime

    def _build_user_parts(self, msg: Message) -> list[types.Part]:
        """构造 Gemini user parts。"""
        parts: list[types.Part] = []
        if msg.content:
            parts.append(types.Part.from_text(text=msg.content))

        for attachment in msg.attachments:
            raw_bytes, mime = self._read_attachment_bytes(attachment)

            match attachment.kind:
                case AttachmentKind.IMAGE:
                    if not mime.startswith("image/"):
                        raise ValueError(f"Gemini 不支持的图片 MIME 类型: {mime}")
                case AttachmentKind.FILE:
                    if mime != "application/pdf":
                        raise ValueError("Gemini 网关当前仅支持 PDF 文件附件")
                case _:
                    raise ValueError(
                        f"当前网关暂不支持附件类型: {attachment.kind.value}"
                    )

            parts.append(types.Part.from_bytes(
                data=raw_bytes,
                mime_type=mime,
            ))

        return parts

    def _convert_messages(
        self, messages: list[Message]
    ) -> tuple[str, list[Any]]:
        """
        将内部格式转换为 Gemini 格式。

        返回 (system_instruction, contents)。
        system 消息合并为单个字符串；其余转换为 Content 列表。
        """
        system_parts: list[str] = []
        contents: list[Any] = []

        def _append_user_parts(parts: list[types.Part]) -> None:
            """追加 user parts，紧邻前一条 user 消息时合并以保证严格角色交替。"""
            if not parts:
                return
            if contents and contents[-1].role == "user":
                merged_parts: list[types.Part] = list(contents[-1].parts or [])
                merged_parts.extend(parts)
                contents[-1] = types.Content(role="user", parts=merged_parts)
            else:
                contents.append(types.Content(role="user", parts=parts))

        for msg in messages:
            if msg.role == Role.SYSTEM:
                if msg.content:
                    system_parts.append(msg.content)
                continue

            # 工具结果：转为 user 角色的 function_response parts
            if msg.tool_results:
                parts: list[types.Part] = []
                for tool_result in msg.tool_results:
                    if tool_result.attachments:
                        raise ValueError("Gemini 网关当前不支持在工具结果中回传附件")
                    # Gemini 协议按函数名关联 function_response，以 error/result 键区分执行状态
                    response_data: dict[str, Any] = (
                        {"error": tool_result.content}
                        if tool_result.is_error
                        else {"result": tool_result.content}
                    )
                    parts.append(types.Part.from_function_response(
                        name=tool_result.name,
                        response=response_data,
                    ))
                _append_user_parts(parts)
                continue

            # assistant 消息：Gemini 对应角色名为 "model"，采用两级恢复策略
            if msg.role == Role.ASSISTANT:
                parts = self._restore_assistant_parts(msg)
                if parts:
                    contents.append(types.Content(
                        role="model", parts=parts
                    ))
                continue

            # user 消息
            _append_user_parts(self._build_user_parts(msg))

        system_instruction: str = "\n\n".join(system_parts)
        return system_instruction, contents

    def _restore_assistant_parts(
        self, msg: Message
    ) -> list[types.Part]:
        """
        从 Message 恢复 assistant 的 Gemini parts。

        优先从 msg.reasoning 中恢复结构化 parts；
        若无则降级从 content / tool_calls 恢复。
        """
        # 检查是否存在 Gemini 结构化 parts
        gemini_items: list[dict[str, Any]] = [
            item for item in msg.reasoning
            if item.get("type") == "gemini_part"
        ]

        if gemini_items:
            gemini_items.sort(key=lambda x: x.get("index", 0))
            parts: list[types.Part] = []

            # 仅还原 text 与 function_call 并回贴 thought_signature；跳过 thought 块以免把思考正文当作模型输出
            for item in gemini_items:
                part_type: str = item.get("part_type", "")

                if part_type == "text":
                    text: str = item.get("text", "")
                    if text:
                        part = types.Part.from_text(text=text)
                        sig_str: str = item.get("thought_signature", "")
                        if sig_str:
                            part.thought_signature = base64.b64decode(
                                sig_str
                            )
                        parts.append(part)

                elif part_type == "function_call":
                    raw_args: Any = item.get("arguments")
                    if isinstance(raw_args, dict):
                        args: dict[str, Any] = raw_args
                    else:
                        # 兼容旧版本仅保存 JSON 字符串 data 的会话记录
                        raw_data: str = item.get("data", "")
                        try:
                            parsed: Any = json.loads(raw_data) if raw_data else {}
                            args = parsed if isinstance(parsed, dict) else {}
                        except json.JSONDecodeError:
                            args = {}
                    part = types.Part.from_function_call(
                        name=item.get("name", ""),
                        args=args,
                    )
                    if item.get("id") and part.function_call:
                        part.function_call.id = item["id"]
                    sig_str = item.get("thought_signature", "")
                    if sig_str:
                        part.thought_signature = base64.b64decode(sig_str)
                    parts.append(part)

            return parts

        # 降级恢复
        parts = []
        if msg.content:
            parts.append(types.Part.from_text(text=msg.content))

        for tc in msg.tool_calls:
            part = types.Part.from_function_call(
                name=tc.name,
                args=tc.arguments,
            )
            if part.function_call:
                part.function_call.id = tc.id
            parts.append(part)

        return parts

    def _convert_tools(
        self, tool_schemas: list[Any]
    ) -> list[types.Tool] | None:
        """将内部工具 schema 转换为 Gemini Tool 定义。"""
        if not tool_schemas:
            return None

        declarations: list[types.FunctionDeclaration] = []
        for schema in tool_schemas:
            declarations.append(types.FunctionDeclaration(
                name=schema.name,
                description=schema.description,
                parameters=schema.parameters,
            ))

        return [types.Tool(function_declarations=declarations)]

    def _build_config(
        self,
        request: Request,
        system_instruction: str,
        tools: list[types.Tool] | None,
        enable_thinking: bool = True,
    ) -> types.GenerateContentConfig:
        """构造 GenerateContentConfig。"""
        config_params: dict[str, Any] = {}

        if system_instruction:
            config_params["system_instruction"] = system_instruction
        if request.temperature is not None:
            config_params["temperature"] = request.temperature
        if request.top_p is not None:
            config_params["top_p"] = request.top_p
        if request.max_tokens:
            config_params["max_output_tokens"] = request.max_tokens

        if tools:
            config_params["tools"] = tools
            # 禁用 google-genai SDK 自动工具调用循环，交由上层 Agent 统一调度与持久化
            config_params["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )

        if enable_thinking:
            thinking_config: types.ThinkingConfig | None = _build_thinking_config(
                request.model,
                request.reasoning_effort,
            )
            if thinking_config is not None:
                config_params["thinking_config"] = thinking_config

        return types.GenerateContentConfig(**config_params)

    def resolve_thinking_budget(
        self,
        model: str,
        reasoning_effort: str | None = None,
    ) -> int | None:
        """返回 Gemini 指定推理档位对应的固定思考预算；off 或未显式固定档位时返回 None。"""
        effort: str = (reasoning_effort or "").strip().lower()
        if not effort or effort == "off":
            return None
        return _GEMINI_EFFORT_BUDGETS.get(effort)

    def _extract_response_parts(
        self, response: types.GenerateContentResponse
    ) -> tuple[
        str, str, list[dict[str, Any]], list[ToolCall], FinishReason, Usage
    ]:
        """
        从非流式响应中提取结构化数据。

        返回 (content, thinking, reasoning, tool_calls, finish_reason, usage)。
        """
        content: str = ""
        thinking: str = ""
        reasoning: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []

        candidate: types.Candidate | None = (
            response.candidates[0] if response.candidates else None
        )

        if candidate and candidate.content and candidate.content.parts:
            for idx, part in enumerate(candidate.content.parts):
                item: dict[str, Any] = {
                    "index": idx,
                    "type": "gemini_part",
                }

                # 提取 thought_signature
                sig: bytes | None = getattr(
                    part, "thought_signature", None
                )
                if sig:
                    item["thought_signature"] = base64.b64encode(
                        sig
                    ).decode("ascii")

                if part.function_call:
                    fc = part.function_call
                    fc_id: str = getattr(fc, "id", "") or ""
                    args: dict[str, Any] = dict(fc.args) if fc.args else {}
                    args_json: str = json.dumps(args, ensure_ascii=False)

                    item["part_type"] = "function_call"
                    item["id"] = fc_id
                    item["name"] = fc.name or ""
                    item["arguments"] = args
                    item["data"] = args_json

                    tool_calls.append(ToolCall(
                        id=fc_id,
                        name=fc.name or "",
                        arguments=args,
                    ))
                elif part.text is not None:
                    # 判断是否为 thought 文本
                    is_thought: bool = getattr(part, "thought", False)
                    if is_thought:
                        thinking += part.text
                        item["part_type"] = "thought"
                        item["text"] = part.text
                    else:
                        content += part.text
                        item["part_type"] = "text"
                        item["text"] = part.text

                reasoning.append(item)

        mapped_reason = _map_finish_reason(candidate.finish_reason) if candidate else FinishReason.UNKNOWN
        finish_reason = _resolve_finish_reason(mapped_reason, has_tool_calls=bool(tool_calls))

        # usage
        usage: Usage = (
            _extract_gemini_usage(response.usage_metadata)
            if response.usage_metadata
            else Usage()
        )

        return content, thinking, reasoning, tool_calls, finish_reason, usage

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化连接和内部服务组件，返回是否成功。"""
        api_key: str = setting.get("api_key", "")
        proxy: str = setting.get("proxy", "")

        if not api_key:
            self.write_log("配置不完整，请检查以下配置项：")
            self.write_log("  - api_key: API密钥未设置")
            return False

        try:
            # 固定使用 v1beta 以支持 thinking_config、thought_signature 等完整推理字段
            http_options_kwargs: dict[str, Any] = {"api_version": "v1beta"}
            if proxy:
                http_options_kwargs["client_args"] = {"proxy": proxy}
                http_options_kwargs["async_client_args"] = {"proxy": proxy}
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(**http_options_kwargs),
            )
        except Exception as exc:
            self.write_log(sanitize_diagnostic(f"创建 Gemini 客户端失败: {exc}"))
            return False

        return True

    def invoke(self, request: Request) -> Response:
        """常规调用接口：发送消息并一次性返回正文、思考、签名、工具调用与用量。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return Response(id="", content="", usage=Usage())

        system_instruction, contents = self._convert_messages(
            request.messages
        )
        tools: list[types.Tool] | None = self._convert_tools(
            request.tool_schemas
        )
        config: types.GenerateContentConfig = self._build_config(
            request, system_instruction, tools, enable_thinking=True
        )
        has_thinking_config: bool = config.thinking_config is not None

        try:
            response: types.GenerateContentResponse = (
                self.client.models.generate_content(
                    model=request.model,
                    contents=contents,
                    config=config,
                )
            )
        except Exception:
            if not has_thinking_config:
                raise
            # 部分模型不支持 thinking_config，去掉后重试一次
            config = self._build_config(
                request, system_instruction, tools, enable_thinking=False
            )
            response = self.client.models.generate_content(
                model=request.model,
                contents=contents,
                config=config,
            )

        (
            content, thinking, reasoning,
            tool_calls, finish_reason, usage
        ) = self._extract_response_parts(response)

        response_id: str = str(uuid4())  # Gemini API 不返回稳定响应 ID，由本地生成 UUID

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
        """流式调用 Gemini generate_content_stream，增量产出思考、正文、签名与工具调用。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return

        system_instruction, contents = self._convert_messages(
            request.messages
        )
        tools: list[types.Tool] | None = self._convert_tools(
            request.tool_schemas
        )
        config: types.GenerateContentConfig = self._build_config(
            request, system_instruction, tools, enable_thinking=True
        )
        has_thinking_config: bool = config.thinking_config is not None

        # 预取首块以便在尚未向调用方输出任何内容前捕获不支持 thinking_config 的报错并无损降级重试
        first_chunk: types.GenerateContentResponse | None = None
        try:
            stream_iter = iter(
                self.client.models.generate_content_stream(
                    model=request.model,
                    contents=contents,
                    config=config,
                )
            )
            first_chunk = next(stream_iter, None)
            if first_chunk is None:
                return
        except Exception:
            if not has_thinking_config:
                raise
            # 部分模型不支持 thinking_config，去掉后仅重试一次
            config = self._build_config(
                request, system_instruction, tools, enable_thinking=False
            )
            stream_iter = iter(
                self.client.models.generate_content_stream(
                    model=request.model,
                    contents=contents,
                    config=config,
                )
            )
            first_chunk = None

        # 本轮响应标识、工具调用汇总与终态/用量快照
        response_id: str = str(uuid4())
        accumulated_tool_calls: list[ToolCall] = []
        last_finish_reason: FinishReason | None = None
        last_usage: Usage | None = None

        # 流式 reasoning 块单调序号及连续文本/思考合并状态（类型切换或携带签名时开启新块）
        next_part_index: int = 0
        active_text_index: int | None = None
        active_text_type: str = ""
        active_text_signed: bool = False

        def _process_chunk(
            chunk: types.GenerateContentResponse,
        ) -> Generator[Delta]:
            """解析单个 Gemini 流式分片并增量产出思考、正文与结构化签名记录。"""
            nonlocal last_finish_reason
            nonlocal last_usage
            nonlocal next_part_index
            nonlocal active_text_index
            nonlocal active_text_type
            nonlocal active_text_signed

            # Gemini 每个 chunk 均可能携带累计 usage_metadata，仅保留最后快照避免上层重复累加
            if chunk.usage_metadata:
                last_usage = _extract_gemini_usage(chunk.usage_metadata)

            candidate: types.Candidate | None = (
                chunk.candidates[0] if chunk.candidates else None
            )
            if candidate and candidate.finish_reason is not None:
                last_finish_reason = _map_finish_reason(candidate.finish_reason)

            if not candidate or not candidate.content:
                return

            parts = candidate.content.parts or []
            for part in parts:
                # thought_signature 序列化
                sig: bytes | None = getattr(
                    part, "thought_signature", None
                )
                sig_b64: str = ""
                if sig:
                    sig_b64 = base64.b64encode(sig).decode("ascii")

                if part.function_call:
                    # 每个 function_call 分配独立单调索引，避免跨 chunk 覆盖或误拼 JSON
                    part_index: int = next_part_index
                    next_part_index += 1
                    active_text_index = None
                    active_text_type = ""
                    active_text_signed = False

                    fc = part.function_call
                    fc_id: str = getattr(fc, "id", "") or ""
                    fc_name: str = fc.name or ""
                    fc_args: dict[str, Any] = dict(fc.args) if fc.args else {}
                    fc_args_str: str = json.dumps(fc_args, ensure_ascii=False)

                    accumulated_tool_calls.append(ToolCall(
                        id=fc_id,
                        name=fc_name,
                        arguments=fc_args,
                    ))

                    # 同步写入 arguments 与 data，确保多轮回传恢复完整参数
                    reasoning_item: dict[str, Any] = {
                        "index": part_index,
                        "type": "gemini_part",
                        "part_type": "function_call",
                        "id": fc_id,
                        "name": fc_name,
                        "arguments": fc_args,
                        "data": fc_args_str,
                    }
                    if sig_b64:
                        reasoning_item["thought_signature"] = sig_b64

                    yield Delta(
                        id=response_id,
                        reasoning=[reasoning_item],
                    )

                elif part.text is not None:
                    is_thought: bool = getattr(part, "thought", False)
                    part_type: str = "thought" if is_thought else "text"

                    # 连续同类型文本/思考块复用同一索引供上层拼接；类型切换或已有签名时开启新块
                    if (
                        active_text_index is not None
                        and active_text_type == part_type
                        and not active_text_signed
                    ):
                        part_index = active_text_index
                    else:
                        part_index = next_part_index
                        next_part_index += 1
                        active_text_index = part_index
                        active_text_type = part_type
                        active_text_signed = False

                    if sig_b64:
                        active_text_signed = True

                    reasoning_item = {
                        "index": part_index,
                        "type": "gemini_part",
                        "part_type": part_type,
                        "text": part.text,
                    }
                    if sig_b64:
                        reasoning_item["thought_signature"] = sig_b64

                    if is_thought:
                        yield Delta(
                            id=response_id,
                            thinking=part.text,
                            reasoning=[reasoning_item],
                        )
                    else:
                        yield Delta(
                            id=response_id,
                            content=part.text,
                            reasoning=[reasoning_item],
                        )

        # 处理第一个 chunk（如果有）
        if first_chunk is not None:
            yield from _process_chunk(first_chunk)

        # 处理剩余 chunks
        for chunk in stream_iter:
            yield from _process_chunk(chunk)

        # 尾事件：工具调用、结束原因与最终一次性 usage 快照（无有效终态回退 UNKNOWN，不伪造 STOP）
        yield Delta(
            id=response_id,
            finish_reason=_resolve_finish_reason(
                last_finish_reason or FinishReason.UNKNOWN,
                has_tool_calls=bool(accumulated_tool_calls),
            ),
            tool_calls=accumulated_tool_calls or None,
            usage=last_usage,
        )

    def list_models(self) -> list[ModelInfo]:
        """通过 Gemini models.list 查询支持 generateContent 的模型列表并合并静态元数据。"""
        if not self.client:
            self.write_log("LLM客户端未初始化，请检查配置")
            return []

        try:
            model_names: set[str] = set()
            for model in self.client.models.list():
                # Gemini 模型资源名带 "models/" 前缀，剥离后再按 generateContent 能力筛选对话模型
                name: str = (model.name or "").removeprefix("models/")
                supported_actions: Any = getattr(model, "supported_actions", None) or []
                if name and "generateContent" in supported_actions:
                    model_names.add(name)

            if not model_names:
                return []
            return merge_model_infos([
                ModelInfo(id=name, provider="google", name=name)
                for name in sorted(model_names)
            ])
        except Exception as exc:
            self.write_log(sanitize_diagnostic(f"查询模型列表失败: {exc}"))
            return []
