"""模型推理网关抽象基类与工具参数解析、错误诊断脱敏辅助。"""

from abc import ABC, abstractmethod
from collections.abc import Generator
import json
import re
from typing import Any, Final, Never

from .object import Delta, ModelInfo, Request, Response, ToolCall, ToolError

_MAX_DIAGNOSTIC_CHARS: Final[int] = 512  # 错误诊断脱敏后的最大字符数
_MAX_ARGUMENT_DEPTH: Final[int] = 128  # 工具参数嵌套深度上限（显式限制，不依赖解释器递归栈）

# 诊断文本脱敏正则：依次覆盖认证头/Bearer、常见凭据键值对、sk- 令牌与控制字符
_AUTH_SCHEME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(\b(?:authorization\s*["']?\s*[:=]\s*["']?\s*(?:bearer|basic|token)|bearer)\s+)([^\s"',;&{}]+)"""
)
_CREDENTIAL_KV_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(\b(?:api[_-]?key|x-api-key|authorization|access[_-]?token|refresh[_-]?token|token|aws[_-]?secret[_-]?access[_-]?key|secret[_-]?key)\s*["']?\s*[:=]\s*["']?)(?!(?:bearer|basic|token)\s)([^\s"',;&{}]+)"""
)
_SK_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b(sk-)[a-zA-Z0-9._-]{6,}")
_CONTROL_CHAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class BaseGateway(ABC):
    """模型推理网关抽象基类：将已准备好的 Request 发送至厂商接口并返回 Response 或流式 Delta。"""

    default_name: str = ""  # 网关默认注册名与配置标识（如 "openai"）
    default_setting: dict[str, Any] = {}  # 网关配置项模板，供 UI 表单与配置序列化参考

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


def coerce_non_negative_int(value: Any) -> int:
    """将厂商 usage 字段规范化为非负整数；缺失、布尔值、非整数或负数一律归零。"""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def redact_diagnostic_text(text: str) -> str:
    """清理控制字符并对常见认证头与凭据键值执行脱敏（不截断长度）。"""
    # 替换孤立代理码位，保证后续 Pydantic JSON 序列化不会因非法 UTF-8 失败
    safe_text: str = text.encode("utf-8", errors="replace").decode("utf-8")
    cleaned: str = _CONTROL_CHAR_PATTERN.sub(" ", safe_text).strip()
    cleaned = _AUTH_SCHEME_PATTERN.sub(r"\1***", cleaned)
    cleaned = _CREDENTIAL_KV_PATTERN.sub(r"\1***", cleaned)
    return _SK_TOKEN_PATTERN.sub(r"\1***", cleaned)


def sanitize_diagnostic(text: str, *, max_len: int = _MAX_DIAGNOSTIC_CHARS) -> str:
    """脱敏并截断错误诊断文本，确保合法 UTF-8 且避免凭据泄露或日志膨胀。"""
    cleaned: str = redact_diagnostic_text(text)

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

    合法 dict 或合法 JSON 对象字符串按常规参数填充；坏 JSON 或非法载荷
    写入脱敏限长后的 raw_arguments 与 parse_error，交由引擎以 is_error=True 回传自纠。
    """
    try:
        if isinstance(raw_arguments, dict):
            _validate_arguments_dict(name, raw_arguments)
            return ToolCall(id=call_id, name=name, arguments=raw_arguments)

        if isinstance(raw_arguments, str):
            arguments: dict[str, Any] = parse_tool_arguments(name, raw_arguments)
            return ToolCall(id=call_id, name=name, arguments=arguments)

        raise ToolError(sanitize_diagnostic(f"工具 [{name}] 参数必须是 JSON 对象，实际为 {type(raw_arguments).__name__}"))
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
