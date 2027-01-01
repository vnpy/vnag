"""模型推理网关基类和跨协议共用的附件、工具参数与诊断处理。"""


from abc import ABC, abstractmethod
import base64
from collections.abc import Generator
import json
import mimetypes
from pathlib import Path
import re
from typing import Any, Final, Never

from .object import Attachment, Delta, ModelInfo, Request, Response, ToolCall, ToolError

_MAX_ARGUMENT_DEPTH: Final[int] = 128  # 工具参数嵌套深度上限（显式限制，不依赖解释器递归栈）

# 诊断文本脱敏与高置信公开凭据识别正则：覆盖认证头、常见凭据键值对、前缀令牌、JWT、私钥块、URL 口令与控制字符
_AUTH_SCHEME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?<![A-Za-z0-9])"""
    r"""((?:authorization\s{0,8}["']?\s{0,8}[:=]\s{0,8}["']?\s{0,8}(?:bearer|basic|token)|bearer)\s{1,8})"""
    r"""([^\s"',;&{}]+)"""
)
_CREDENTIAL_KV_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?<![A-Za-z0-9])((?:api[_-]?key|x-api-key|authorization|access[_-]?token|refresh[_-]?token|token|"""
    r"""aws[_-]?secret[_-]?access[_-]?key|secret[_-]?key|password|passwd)"""
    r"""\s{0,8}["']?\s{0,8}[:=]\s{0,8}["']?)(?!(?:bearer|basic|token)\s)([^\s"',;&{}]+)"""
)
_PREFIXED_SECRET_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])(?:(sk-)[a-zA-Z0-9._-]{6,}"
    r"|(sk_live_|sk_test_|rk_live_|rk_test_|whsec_|gh[pousr]_|github_pat_|glpat-|xox[baprs]-)[a-zA-Z0-9._-]{8,}"
    r"|(npm_|hf_)[a-zA-Z0-9]{30,}"
    r"|(AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9_])"
    r"|(AIza)[a-zA-Z0-9_-]{20,}"
    r"|(LTAI|AKID)[a-zA-Z0-9]{12,})"
    r"|(?<![A-Za-z0-9_-])(eyJ)[a-zA-Z0-9_-]{8,}\.eyJ[a-zA-Z0-9_-]{8,}\.[a-zA-Z0-9_-]{8,}"
)
_PEM_PRIVATE_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----"
    r"(?:(?:[ \t]*\r?\n[ \t]*(?:Proc-Type|DEK-Info):[^\r\n]+)+[ \t]*\r?\n)?"
    r"(?:[ \t]*\r?\n[ \t]*(?:[A-Za-z0-9+/=]{16,}|[A-Za-z0-9+/]{3,}=+)(?=[ \t]*(?:\r?\n|$)))*"
    r"(?:[ \t]*\r?\n[ \t]*-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----)?"
)
_URL_CREDENTIAL_PATTERN: Final[re.Pattern[str]] = re.compile(r"(://[^\s/:@]*:)([^\s/@]+)(@)")
_CONTROL_CHAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class BaseGateway(ABC):
    """模型推理网关抽象基类：将已准备好的 Request 发送至厂商接口并返回 Response 或流式 Delta。"""

    default_name: str = ""  # 网关默认注册名与配置标识（如 "openai"）
    default_setting: dict[str, Any] = {}  # 网关配置项模板，供 UI 表单与配置序列化参考
    supports_tool_images: bool = True  # 是否支持在工具结果中回传图片，派生网关继承父类设置

    @abstractmethod
    def init(self, setting: dict[str, Any]) -> bool:
        """使用厂商配置初始化底层客户端，返回是否就绪。"""
        ...

    @abstractmethod
    def invoke(self, request: Request) -> Response:
        """执行单次同步推理请求并返回完整 Response。"""
        ...

    @abstractmethod
    def stream(self, request: Request) -> Generator[Delta]:
        """执行流式推理请求，返回逐步产出 Delta 的生成器。"""
        ...

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """查询当前网关可用的模型列表。"""
        ...

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        """零网络开销查询单个已知模型的静态能力元数据，未知时返回 None。"""
        from .catalog import get_model_info

        provider: str = getattr(self, "gateway_name", "") or self.default_name
        return get_model_info(model_id, provider=provider)

    def write_log(self, text: str) -> None:
        """输出网关运行日志。"""
        print(text)


def resolve_attachment_source(attachment: Attachment) -> tuple[str, str]:
    """
    为 Chat Completions 和 Responses 解析附件，返回 (URL 或 data URL, MIME 类型)。

    远程 URL 原样交给服务端，不下载内容。本地文件必须先确定 MIME 类型才能构造 data URL。
    历史工具图片的鉴权和快照回放由 image 模块处理。
    """
    if attachment.url and attachment.path:
        raise ValueError("附件 url 和 path 不能同时设置")

    if attachment.url:
        # 查询参数可能带签名，仅在推断类型时去掉。
        mime = attachment.mime or mimetypes.guess_type(attachment.url.partition("?")[0])[0]
        return attachment.url, mime or ""

    if not attachment.path:
        raise ValueError("附件必须设置 url 或 path")

    file_path = Path(attachment.path)
    if not file_path.is_file():
        raise FileNotFoundError(f"附件文件不存在: {attachment.path}")

    mime = attachment.mime or mimetypes.guess_type(file_path.name)[0]
    if not mime:
        raise ValueError(f"无法推断附件 MIME 类型: {attachment.path}")

    encoded_data = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded_data}", mime


def resolve_attachment_name(attachment: Attachment) -> str:
    """优先使用显式文件名，否则取本地路径或去掉查询参数的 URL 末段。"""
    if attachment.name:
        return attachment.name

    if attachment.path:
        return Path(attachment.path).name

    return Path(attachment.url.partition("?")[0]).name or "attachment"


def coerce_non_negative_int(value: Any) -> int:
    """将厂商 usage 字段规范化为非负整数；缺失、布尔值、非整数或负数一律归零。"""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def has_secret_value(text: str) -> bool:
    """判断文本是否包含认证头、凭据键值或高置信公开凭据格式（前缀令牌、JWT、PEM 私钥块、URL 口令）。"""
    return bool(
        _PREFIXED_SECRET_PATTERN.search(text)
        or _PEM_PRIVATE_KEY_PATTERN.search(text)
        or _URL_CREDENTIAL_PATTERN.search(text)
        or _AUTH_SCHEME_PATTERN.search(text)
        or _CREDENTIAL_KV_PATTERN.search(text)
    )


def redact_diagnostic_text(text: str, *, strip: bool = True) -> str:
    """清理控制字符并对常见认证头、凭据键值与公开密钥格式执行脱敏（不截断长度）。"""
    # 替换孤立代理码位，保证后续 Pydantic JSON 序列化不会因非法 UTF-8 失败
    safe_text: str = text.encode("utf-8", errors="replace").decode("utf-8")
    cleaned: str = _PEM_PRIVATE_KEY_PATTERN.sub("[PRIVATE KEY REDACTED]", safe_text)
    cleaned = _CONTROL_CHAR_PATTERN.sub(" ", cleaned)
    if strip:
        cleaned = cleaned.strip()
    cleaned = _URL_CREDENTIAL_PATTERN.sub(r"\1***\3", cleaned)
    cleaned = _AUTH_SCHEME_PATTERN.sub(r"\1***", cleaned)
    cleaned = _CREDENTIAL_KV_PATTERN.sub(r"\1***", cleaned)
    return _PREFIXED_SECRET_PATTERN.sub(
        lambda m: f"{next(g for g in m.groups() if g is not None)}***",
        cleaned,
    )


def sanitize_diagnostic(
    text: str, *, max_len: int = ToolError.max_diagnostic_chars, strip: bool = True,
) -> str:
    """脱敏并截断错误诊断文本，确保合法 UTF-8 且避免凭据泄露或日志膨胀。"""
    cleaned: str = redact_diagnostic_text(text, strip=strip)

    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 3:
        return cleaned[: max(0, max_len)]
    return cleaned[: max_len - 3] + "..."


def parse_tool_arguments(tool_name: str, raw_arguments: str) -> dict[str, Any]:
    """
    严格解析并校验模型生成的工具调用原始 JSON 参数。

    参数必须是合法的标准 JSON 对象（dict），拒绝 NaN/Infinity（含溢出浮点数）、
    孤立代理码位、非对象类型、过深嵌套与空串；失败一律抛出脱敏限长后的 ToolError，
    不静默降级为空字典。
    """
    try:
        parsed: Any = json.loads(raw_arguments, parse_constant=_reject_json_constant)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError(sanitize_diagnostic(f"工具 [{tool_name}] 参数 JSON 解析失败: {exc}")) from exc

    if not isinstance(parsed, dict):
        raise ToolError(sanitize_diagnostic(f"工具 [{tool_name}] 参数必须是 JSON 对象，实际为 {type(parsed).__name__}"))

    _validate_arguments_dict(tool_name, parsed)
    return parsed


def build_tool_call(call_id: str, name: str, raw_arguments: Any) -> ToolCall:
    """
    根据网关原始工具调用参数构造标准化 ToolCall。

    厂商可能直接提供字典，也可能返回 JSON 文本。参数损坏时保留调用 ID 和解析错误，
    让引擎能向模型回传对应的失败结果，避免把坏参数当作一次无参调用。
    """
    try:
        if isinstance(raw_arguments, dict):
            _validate_arguments_dict(name, raw_arguments)
            arguments = raw_arguments
        elif isinstance(raw_arguments, str):
            arguments = parse_tool_arguments(name, raw_arguments)
        else:
            detail = f"工具 [{name}] 参数必须是 JSON 对象，实际为 {type(raw_arguments).__name__}"
            raise ToolError(sanitize_diagnostic(detail))

        return ToolCall(id=call_id, name=name, arguments=arguments)
    except ToolError as exc:
        raw_text: str = raw_arguments if isinstance(raw_arguments, str) else repr(raw_arguments)
        return ToolCall(
            id=call_id,
            name=name,
            arguments={},
            raw_arguments=sanitize_diagnostic(raw_text),
            parse_error=str(exc),
        )


def _reject_json_constant(token: str) -> Never:
    """拒绝非标准 JSON 常量（NaN / Infinity / -Infinity）。"""
    raise ValueError(f"包含非标准 JSON 常量: {token}")


def _validate_arguments_dict(tool_name: str, parsed: dict[str, Any]) -> None:
    """校验参数字典嵌套深度不超过上限，且仅包含有限标准 JSON 值与合法 UTF-8 字符。"""
    stack: list[tuple[dict[Any, Any] | list[Any] | tuple[Any, ...], int]] = [(parsed, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_ARGUMENT_DEPTH:
            raise ToolError(
                sanitize_diagnostic(f"工具 [{tool_name}] 参数嵌套深度超过上限 ({_MAX_ARGUMENT_DEPTH})")
            )
        children = current.values() if isinstance(current, dict) else current
        for item in children:
            if isinstance(item, (dict, list, tuple)):
                stack.append((item, depth + 1))

    try:
        # allow_nan=False 拦截 NaN/Infinity，.encode("utf-8") 同步拦截无法编码的孤立代理码位
        json.dumps(parsed, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError(sanitize_diagnostic(f"工具 [{tool_name}] 参数包含不可序列化值: {exc}")) from exc
