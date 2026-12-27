"""ACP v1 JSON-RPC 2.0 协议模型、错误码与能力解析辅助。"""

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

# 标准 ACP v1 协议版本与帧大小限制
PROTOCOL_VERSION: Final[int] = 1
MAX_FRAME_BYTES: Final[int] = 16 * 1024 * 1024  # 单帧上限 16 MiB（覆盖 5 MiB base64 图片及上下文）

# JSON-RPC 2.0 与 ACP 标准错误码
PARSE_ERROR: Final[int] = -32700  # 非法 JSON、非法 UTF-8 或超过单帧字节上限
INVALID_REQUEST: Final[int] = -32600  # 缺少合法 method 或 id 类型非法
METHOD_NOT_FOUND: Final[int] = -32601  # 服务端未实现的 ACP 方法
INVALID_PARAMS: Final[int] = -32602  # 参数校验失败、目录不匹配或状态冲突
INTERNAL_ERROR: Final[int] = -32603  # 模型请求失败、停机或内部异常
RESOURCE_NOT_FOUND: Final[int] = -32002  # 目标活跃会话或持久化会话不存在


class AcpRpcError(Exception):
    """可映射为标准 JSON-RPC 2.0 错误响应的协议异常。"""

    def __init__(self, code: int, message: str, *, data: Any = None) -> None:
        """记录 JSON-RPC 错误码、脱敏错误消息与可选附加数据。"""
        super().__init__(message)
        self.code: int = code
        self.message: str = message
        self.data: Any = data


class _ProtocolModel(BaseModel):
    """ACP 入站请求模型基类：容忍客户端携带的 v2 扩展或未知字段以保持前向兼容。"""

    model_config = ConfigDict(extra="ignore")


class InitializeParams(_ProtocolModel):
    """`initialize` 请求参数（接受任意整数协议版本，由服务端协商回 v1）。"""

    protocolVersion: int = PROTOCOL_VERSION
    clientCapabilities: dict[str, Any] = Field(default_factory=dict)
    clientInfo: dict[str, Any] | None = None


class NewSessionParams(_ProtocolModel):
    """`session/new` 请求参数。"""

    cwd: str
    mcpServers: list[dict[str, Any]] = Field(default_factory=list)


class RestoreSessionParams(_ProtocolModel):
    """`session/load` 与 `session/resume` 共用的会话恢复请求参数。"""

    sessionId: str
    cwd: str
    mcpServers: list[dict[str, Any]] = Field(default_factory=list)


class ListSessionsParams(_ProtocolModel):
    """`session/list` 请求参数。"""

    cwd: str | None = None
    cursor: str | None = None


class SessionIdParams(_ProtocolModel):
    """仅携带 `sessionId` 的请求或通知参数（`session/close`、`session/delete`、`session/cancel`）。"""

    sessionId: str


class SetConfigOptionParams(_ProtocolModel):
    """`session/set_config_option` 请求参数。"""

    sessionId: str
    configId: str
    value: Any


class PromptParams(_ProtocolModel):
    """`session/prompt` 请求参数。"""

    sessionId: str
    prompt: list[dict[str, Any]] = Field(default_factory=list)


class CancelRequestParams(_ProtocolModel):
    """JSON-RPC `$/cancel_request` 通知参数。"""

    requestId: int | str | None = None
    id: int | str | None = None


def extract_prompt_text(block: dict[str, Any]) -> str:
    """提取文本及嵌入资源的提示内容，拒绝不支持的非图片块。"""
    match block.get("type"):
        case "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise AcpRpcError(INVALID_PARAMS, "text 内容块缺少字符串 text 字段")
            return text
        case "resource_link":
            name = str(block.get("name") or "")
            uri = str(block.get("uri") or "")
            if not uri:
                raise AcpRpcError(INVALID_PARAMS, "resource_link 缺少 uri 字段")
            return f"\n[resource_link name={name!r} uri={uri!r}]\n"
        case "resource":
            resource = block.get("resource")
            if not isinstance(resource, dict):
                raise AcpRpcError(INVALID_PARAMS, "resource 内容块缺少 resource 对象")
            text = resource.get("text")
            if not isinstance(text, str):
                raise AcpRpcError(INVALID_PARAMS, "仅支持文本类型的 embedded resource")
            uri = str(resource.get("uri") or "")
            header = f"\n[resource uri={uri!r}]\n" if uri else "\n[resource]\n"
            return f"{header}{text}\n"
        case "audio":
            raise AcpRpcError(INVALID_PARAMS, "当前服务端不支持 audio 输入内容")
        case block_type:
            raise AcpRpcError(INVALID_PARAMS, f"不支持的 prompt 内容块类型: {block_type!r}")


def extract_permission_option(response: Any) -> str | None:
    """提取客户端选中的权限选项，忽略非法响应和未选中的结果。"""
    if not isinstance(response, dict):
        return None
    outcome: Any = response.get("outcome")
    if not isinstance(outcome, dict) or outcome.get("outcome") != "selected":
        return None
    selected_id: Any = outcome.get("optionId")
    return selected_id if isinstance(selected_id, str) else None


def supports_elicitation_form(client_capabilities: dict[str, Any]) -> bool:
    """判断客户端是否在 `initialize` 中声明对象类型的 `elicitation.form`（`{}` 为有效声明）。"""
    elicitation: Any = client_capabilities.get("elicitation")
    if not isinstance(elicitation, dict):
        return False

    return isinstance(elicitation.get("form"), dict)


def build_initialize_result(
    *,
    version: str,
    supports_image: bool,
    supports_mcp_http: bool,
    supports_mcp_sse: bool,
) -> dict[str, Any]:
    """构造标准 ACP v1 `initialize` 响应（严禁包含 v2 `info` 顶层键以免触发客户端误解析）。"""
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "agentInfo": {
            "name": "vnag",
            "title": "VeighNa Agent (VNAG)",
            "version": version,
        },
        "agentCapabilities": {
            "loadSession": True,
            "promptCapabilities": {
                "image": supports_image,
                "audio": False,  # 暂不支持音频输入块
                "embeddedContext": True,
            },
            "mcpCapabilities": {
                "http": supports_mcp_http,
                "sse": supports_mcp_sse,
            },
            "sessionCapabilities": {
                "list": {},
                "resume": {},
                "close": {},
                "delete": {},
            },
        },
        "authMethods": [],  # 凭据由本机 ~/.vnag/connect_*.json 管理，无需 ACP 握手认证
    }
