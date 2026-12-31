"""跨宿主共享的工具参数脱敏、预览正则与子任务状态标签。"""


from collections.abc import Callable, Iterator, Mapping
import json
import re
from typing import Any, Final

from ..gateway import redact_diagnostic_text
from ..object import ToolCall, ToolError, ToolResult
from ..patch import parse_patch
from ..spill import SHELL_RETRIEVAL_HINT

# 递归脱敏默认上限
DEFAULT_SANITIZE_MAX_DEPTH: Final[int] = 6   # 嵌套字典或列表的最大递归深度，超限时折叠为 "..."
DEFAULT_SANITIZE_MAX_ITEMS: Final[int] = 50  # 单个列表或元组最多保留的元素数量

# 工具参数脱敏与结果解析正则
SENSITIVE_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:api|private|access|session)[_-]?key|token|secret|password|passwd|authorization|cookie|credential|webhook)",
    re.IGNORECASE,
)  # 统一匹配三宿主工具预览与审批中的敏感凭据字段名
SHELL_TOOL_NAMES: Final[frozenset[str]] = frozenset({"bash", "pwsh", "run_shell"})  # 旧会话仍须展示 run_shell
TERMINAL_TAIL_PREVIEW_CHARS: Final[int] = 1_024  # 在宿主限长后保留状态尾标和附近输出
EXIT_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\[exit code:\s*(-?\d+)\]")  # 旧回执允许负退出码
_SHELL_JOB_ID: Final[str] = r"(?:bash|pwsh)-[A-Za-z0-9_-]+"
PATCH_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$",
    re.MULTILINE,
)  # 提取 apply_patch 补丁头中的受影响路径

# 子代理进度中文状态标签（TUI 与 ACP 共用）
SUBAGENT_PROGRESS_LABELS: Final[dict[str, str]] = {
    "started": "子任务运行中",
    "completed": "子任务已完成",
    "failed": "子任务失败",
    "cancelled": "子任务已取消",
}


def is_sensitive_key(key: str) -> bool:
    """判断参数键名是否命中敏感凭据字段规则。"""
    return bool(SENSITIVE_KEY_PATTERN.search(key))


def escalation_summary(call: ToolCall, title: str) -> str:
    """在单次文件授权标题中明示放宽范围和理由。"""
    mode = call.arguments["sandbox_permissions"]
    reason = " ".join(str(call.arguments["justification"]).split())
    return f"仅本次扩大文件权限到 {mode} · {title} · {redact_diagnostic_text(reason)}"


def patch_paths(text: str) -> Iterator[str]:
    """按补丁语法列出所有源和目标，旧格式与不完整输入退回文件头预览。"""
    try:
        operations = parse_patch(text)
    except ToolError:
        for match in PATCH_PATH_PATTERN.finditer(text):
            yield match.group(1)
        return

    for operation in operations:
        yield operation.path
        if operation.move_to:
            yield operation.move_to


def patch_stopped(name: str, content: str) -> bool:
    """部分提交带有已完成清单，宿主不能把整批操作标为成功。"""
    return name == "apply_patch" and content.startswith("Patch stopped after ")


def tool_failed(result: ToolResult) -> bool:
    """宿主用相同的终态展示实时结果和会话回放。"""
    return result.is_error or patch_stopped(result.name, result.content)


def shell_status(content: str, *, legacy: bool = True) -> str:
    """从 Shell 回执末尾恢复退出、超时、停止与后台作业状态。"""
    if legacy:
        return _legacy_shell_status(content)

    if content.endswith(f". {SHELL_RETRIEVAL_HINT})"):
        preview, _, footer = content.rpartition("\n\n")
        if preview and re.match(r"\(Omitted [0-9]+ bytes\. Full formatted result stored at: ", footer):
            content = preview
    if match := re.fullmatch(rf"started background job ({_SHELL_JOB_ID})", content):
        return f"background={match[1]}"
    body, newline, marker = content.rpartition("\n")
    if match := re.fullmatch(rf"\[still running after [\d.]+ms; moved to background job ({_SHELL_JOB_ID})\]", marker):
        return f"background={match[1]}"
    if not newline:
        return "exit=0"

    # 超时和停止可以附带底层退出状态。摘要优先解释命令为什么中断。
    status = "exit=0"
    if match := re.fullmatch(r"\[killed by signal: ([^\]\n]+)\]", marker):
        status = f"signal={match[1]}"
        marker = body.rpartition("\n")[2]
    elif match := re.fullmatch(r"\[exit code: (\d+|null)\]", marker):
        if match[1] != "null":
            status = f"exit={match[1]}"
        marker = body.rpartition("\n")[2]

    if re.fullmatch(r"\[timed out after [\d.]+ms\]", marker):
        return "timed out"
    if re.fullmatch(r"\[stopped: .+\]", marker):
        return "stopped"
    return status


def _legacy_shell_status(content: str) -> str:
    """解析 run_shell 追加的状态尾标，超时回执的末行是重试提示。"""
    marker = content[content.rfind("\n") + 1:]
    if match := EXIT_CODE_PATTERN.fullmatch(marker):
        return f"exit={match[1]}"
    if match := re.fullmatch(r"\[killed by signal: (SIG[A-Z0-9]+|\d+)\]", marker):
        return f"signal={match[1]}"
    if marker == "[cancelled; process tree terminated]":
        return "cancelled"
    if marker.startswith("[hint:") and re.search(
        r"(?:^|\n)\[timed out after \d+s; process tree terminated\]\n\[hint: [^\n]*\]\Z", content,
    ):
        return "timed out"
    return ""


def sanitize_tool_mapping(
    arguments: Mapping[str, Any],
    *,
    max_depth: int = DEFAULT_SANITIZE_MAX_DEPTH,
    max_items: int = DEFAULT_SANITIZE_MAX_ITEMS,
    format_string: Callable[[str], str] = redact_diagnostic_text,
) -> dict[str, Any]:
    """返回工具参数字典的脱敏副本，供 GUI、TUI 与 ACP 预览和审批展示共用。"""
    sanitized: Any = sanitize_tool_value(
        arguments,
        depth=0,
        max_depth=max_depth,
        max_items=max_items,
        format_string=format_string,
    )
    return sanitized if isinstance(sanitized, dict) else {}


def sanitize_tool_value(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = DEFAULT_SANITIZE_MAX_DEPTH,
    max_items: int = DEFAULT_SANITIZE_MAX_ITEMS,
    format_string: Callable[[str], str] = redact_diagnostic_text,
) -> Any:
    """递归脱敏嵌套映射、序列与字符串，并限制嵌套深度与列表长度。"""
    if depth >= max_depth:
        return "..."

    if isinstance(value, str):
        return format_string(value)

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key_text: str = str(raw_key)
            if is_sensitive_key(key_text):
                sanitized[key_text] = "***"
            else:
                sanitized[key_text] = sanitize_tool_value(
                    raw_value,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    format_string=format_string,
                )
        return sanitized

    if isinstance(value, list | tuple):
        items: list[Any] = [
            sanitize_tool_value(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                format_string=format_string,
            )
            for item in value[:max_items]
        ]
        if len(value) > max_items:
            omitted: int = len(value) - max_items
            items.append(f"... (省略其余 {omitted} 项，共 {len(value)} 项)")
        return items

    return value


def format_preview_value(
    value: Any,
    *,
    format_string: Callable[[str], str] = redact_diagnostic_text,
) -> str:
    """将单个参数值格式化为脱敏文本，嵌套容器先经结构化敏感键脱敏再序列化。"""
    if value is None:
        return ""

    if isinstance(value, str):
        return format_string(value)

    if isinstance(value, Mapping | list | tuple):
        sanitized: Any = sanitize_tool_value(value, format_string=format_string)
        try:
            return json.dumps(sanitized, ensure_ascii=False)
        except TypeError:
            return format_string(str(sanitized))

    return format_string(str(value))
