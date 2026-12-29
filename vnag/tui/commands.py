"""TUI 斜杠命令注册表、二级参数补全、`@` 工作区路径/图片附件解析与帮助文本构造。"""

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Final

from ..constant import AttachmentKind
from ..gateway import sanitize_diagnostic
from ..object import Attachment
from ..policy import PathPolicy

# 生成过程中仍允许执行的视图、后台任务管理和退出命令
LIVE_ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset({
    "/help",
    "/clear",
    "/copy",
    "/stats",
    "/agents",
    "/tasks",
    "/cancel",
    "/exit",
})

# 会话权限模式及中文说明（供二级补全与 `/permission` 选择器共享）
PERMISSION_MODE_OPTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("auto_edits", "工作区内文件编辑自动放行，Shell/MCP 弹窗审批"),
    ("ask", "写文件/Shell/MCP 操作前弹窗审批"),
    ("read_only", "仅放行本地只读、技能与待办工具，拒绝副作用"),
    ("full_auto", "自动放行当前 Profile 允许的全部工具"),
)

# 模型目录未声明推理档位时使用的默认回退档位
DEFAULT_REASONING_EFFORTS: Final[tuple[str, ...]] = ("low", "medium", "high")

# `@` 路径与图片扫描正则
_AT_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?:^|\s)@([^\s]*)$")
_AT_SCAN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"""(?:^|[\s(\[{"'（【「『])@(?:(?:"([^"\n]+)")|(?:'([^'\n]+)')|([^\s,;!?()\[\]{}"'，。；：！？（）【】「」『』]+))"""
)

# 工作区路径过滤与图片附件安全限制
_IGNORED_NAMES: Final[frozenset[str]] = frozenset({"__pycache__", "node_modules"})
_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_MAX_IMAGE_BYTES: Final[int] = 20 * 1024 * 1024  # 单张本地图片附件大小上限（20 MiB）


@dataclass(frozen=True, slots=True)
class SlashCommandSpec:
    """单个斜杠命令的元信息（用于补全面板展示与帮助生成）。"""

    name: str
    usage: str
    description: str


SLASH_COMMANDS: Final[tuple[SlashCommandSpec, ...]] = (
    SlashCommandSpec("/new", "/new", "新建对话会话（保留当前 Profile/模型配置）"),
    SlashCommandSpec("/sessions", "/sessions [id]", "浏览并切换历史会话"),
    SlashCommandSpec("/agents", "/agents [on|reload|off]", "查看、启用、重载或关闭工作区 AGENTS.md"),
    SlashCommandSpec("/model", "/model [id]", "选择或切换当前网关的模型"),
    SlashCommandSpec("/gateway", "/gateway [name]", "选择或切换已注册厂商网关"),
    SlashCommandSpec("/reasoning", "/reasoning [effort|default]", "设置或重置会话推理强度档位"),
    SlashCommandSpec("/permission", "/permission [mode]", "切换权限模式（auto_edits / ask / read_only / full_auto）"),
    SlashCommandSpec("/profile", "/profile [name]", "选择或按名称切换智能体 Profile"),
    SlashCommandSpec("/fork", "/fork [name]", "基于当前会话历史创建分支会话"),
    SlashCommandSpec("/compact", "/compact", "手动执行上下文滚动摘要压缩"),
    SlashCommandSpec("/reload", "/reload [mcp <server>]", "热刷新 Skills 目录或重连单个 MCP 服务"),
    SlashCommandSpec("/export", "/export [path]", "将当前会话导出为工作区 Markdown 文件"),
    SlashCommandSpec("/clear", "/clear", "清空屏幕对话视图（不删除会话历史）"),
    SlashCommandSpec("/copy", "/copy [n]", "复制最近一条助手回复（传数字复制第 n 个代码块）"),
    SlashCommandSpec("/title", "/title", "基于当前会话内容自动生成标题"),
    SlashCommandSpec("/stats", "/stats", "查看当前会话统计、Token 与上下文窗口占用"),
    SlashCommandSpec("/tasks", "/tasks [id]", "列出本会话的后台任务或查看结果"),
    SlashCommandSpec("/cancel", "/cancel <id>", "取消本会话的指定后台任务"),
    SlashCommandSpec("/help", "/help", "显示快捷键与斜杠命令帮助"),
    SlashCommandSpec("/exit", "/exit", "优雅退出 TUI 并释放引擎资源"),
)


def parse_slash_command(raw: str) -> tuple[str, str]:
    """将斜杠输入拆分为规范化的 `(命令名, 参数文本)`。"""
    stripped: str = raw.strip()
    parts: list[str] = stripped.split(maxsplit=1)
    command: str = parts[0].lower() if parts else ""
    argument: str = parts[1].strip() if len(parts) > 1 else ""
    return command, argument


def match_slash_commands(prefix: str) -> list[SlashCommandSpec]:
    """按输入前缀筛选匹配的斜杠命令列表（大小写无关）。"""
    cleaned: str = prefix.strip().lower()
    if not cleaned.startswith("/"):
        return []

    command_head: str = cleaned.split(maxsplit=1)[0]
    return [spec for spec in SLASH_COMMANDS if spec.name.startswith(command_head)]


def match_slash_commands_ranked(prefix: str, *, busy: bool) -> list[tuple[SlashCommandSpec, bool]]:
    """按运行态分区返回 `(命令元信息, 当前是否可执行)`：生成中不可用命令自动沉底置灰。"""
    matches: list[SlashCommandSpec] = match_slash_commands(prefix)
    if not busy:
        return [(spec, True) for spec in matches]

    allowed: list[tuple[SlashCommandSpec, bool]] = []
    dimmed: list[tuple[SlashCommandSpec, bool]] = []
    for spec in matches:
        if spec.name in LIVE_ALLOWED_COMMANDS:
            allowed.append((spec, True))
        else:
            dimmed.append((spec, False))

    return [*allowed, *dimmed]


def match_command_arguments(
    raw_text: str,
    *,
    gateways: list[str],
    profiles: list[str],
    reasoning_efforts: list[str],
    task_options: Callable[[str], list[tuple[str, str]]] | None = None,
    busy: bool = False,
) -> tuple[str, list[tuple[str, str]]] | None:
    """为配置参数和后台任务编号提供空格后二级补全。"""
    if "\n" in raw_text or not raw_text.startswith("/") or " " not in raw_text:
        return None

    head, rest = raw_text.split(" ", 1)
    command: str = head.lower()
    if " " in rest.lstrip() or (busy and command not in LIVE_ALLOWED_COMMANDS):
        return None

    candidates = _command_options(
        command, gateways=gateways, profiles=profiles, reasoning_efforts=reasoning_efforts, task_options=task_options,
    )
    needle = rest.strip().lower()
    filtered: list[tuple[str, str]] = [
        (value, description)
        for value, description in candidates
        if not needle or needle in value.lower()
    ]
    if needle and len(filtered) > 1:
        # 优先排序：精确匹配 > 前缀匹配 > 子串匹配
        filtered.sort(
            key=lambda item: (
                0 if item[0].lower() == needle else (1 if item[0].lower().startswith(needle) else 2)
            )
        )

    return (command, filtered) if filtered else None


def _command_options(
    command: str,
    *,
    gateways: list[str],
    profiles: list[str],
    reasoning_efforts: list[str],
    task_options: Callable[[str], list[tuple[str, str]]] | None,
) -> list[tuple[str, str]]:
    match command:
        case "/agents":
            return [("on", "信任并载入"), ("reload", "信任并换版"), ("off", "解除绑定")]
        case "/permission":
            return list(PERMISSION_MODE_OPTIONS)
        case "/reasoning":
            efforts = reasoning_efforts or list(DEFAULT_REASONING_EFFORTS)
            return [
                ("default", "继承网关/Profile 默认"),
                *((effort, f"推理强度 {effort}") for effort in efforts),
            ]
        case "/gateway":
            return [(gateway_name, "已注册厂商网关") for gateway_name in gateways]
        case "/profile":
            return [(profile_name, "可用智能体 Profile") for profile_name in profiles]
        case "/tasks" | "/cancel" if task_options is not None:
            return task_options(command)
        case _:
            return []


def extract_image_attachments(
    prompt: str,
    *,
    policy: PathPolicy,
) -> tuple[list[Attachment], list[str]]:
    """
    从用户输入中识别工作区内的 `@<image>` 或 `@"<path with spaces>"` 路径并校验为图片附件。

    不存在的字面文本静默跳过；越界、软链指向非图片、文件头损坏、读取失败或超限均拒绝并收集脱敏告警。
    """
    attachments: list[Attachment] = []
    warnings: list[str] = []
    seen_paths: set[str] = set()

    for match in _AT_SCAN_PATTERN.finditer(prompt):
        quoted: str | None = match.group(1) or match.group(2)
        raw_token: str = quoted if quoted is not None else match.group(3).rstrip(".:")
        if not raw_token or Path(raw_token).suffix.lower() not in _IMAGE_SUFFIXES:
            continue

        attachment, warning = _resolve_and_validate_image(
            raw_token,
            policy=policy,
            missing_is_warning=False,
        )
        if warning is not None:
            warnings.append(warning)
            continue
        if attachment is None or not attachment.path or attachment.path in seen_paths:
            continue

        attachments.append(attachment)
        seen_paths.add(attachment.path)

    return attachments, warnings


def revalidate_image_attachments(
    attachments: list[Attachment],
    *,
    policy: PathPolicy,
) -> tuple[list[Attachment], list[str]]:
    """复验复用路径上的本地图片附件，防止发送前文件被替换、删除或越界软链。"""
    validated: list[Attachment] = []
    warnings: list[str] = []
    seen_paths: set[str] = set()

    for attachment in attachments:
        if attachment.kind != AttachmentKind.IMAGE or not attachment.path:
            validated.append(attachment)
            continue

        checked, warning = _resolve_and_validate_image(
            attachment.path,
            policy=policy,
            missing_is_warning=True,
        )
        if warning is not None:
            warnings.append(warning)
            continue
        if checked is None or not checked.path or checked.path in seen_paths:
            continue

        validated.append(checked)
        seen_paths.add(checked.path)

    return validated, warnings


def extract_at_path_partial(text_before_cursor: str) -> tuple[int, str] | None:
    """从光标前文本末尾提取 `@<partial>` 片段，返回 `(@ 字符偏移, partial)`。"""
    match: re.Match[str] | None = _AT_TOKEN_PATTERN.search(text_before_cursor)
    if match is None:
        return None

    at_offset: int = match.start(1) - 1
    return at_offset, match.group(1)


def match_workspace_paths(cwd: Path, partial: str, *, limit: int = 30) -> list[str]:
    """
    基于工作区 `cwd` 匹配 `@` 相对路径候选项（目录追加 `/`）。

    拒绝绝对路径、`..` 穿越与越界符号链接，默认跳过隐藏目录/文件与 `__pycache__`。
    """
    normalized: str = partial.replace("\\", "/")
    if normalized.startswith("/") or ".." in Path(normalized).parts:
        return []

    resolved_cwd: Path = cwd.resolve()
    if "/" in normalized:
        dir_part, name_prefix = normalized.rsplit("/", 1)
        search_dir: Path = resolved_cwd / dir_part
    else:
        name_prefix = normalized
        search_dir = resolved_cwd

    with suppress(OSError, ValueError):
        resolved_dir: Path = search_dir.resolve()
        if not resolved_dir.is_relative_to(resolved_cwd) or not resolved_dir.is_dir():
            return []

        results: list[str] = []
        entries = sorted(
            resolved_dir.iterdir(),
            key=lambda entry: (not entry.is_dir(), entry.name.lower()),
        )
        for entry in entries:
            if entry.name.startswith(".") or entry.name in _IGNORED_NAMES:
                continue
            if name_prefix and not entry.name.lower().startswith(name_prefix.lower()):
                continue

            with suppress(OSError, ValueError):
                if not entry.resolve().is_relative_to(resolved_cwd):
                    continue
                relative_path: str = entry.relative_to(resolved_cwd).as_posix()
                if entry.is_dir():
                    relative_path += "/"
                results.append(relative_path)
                if len(results) >= limit:
                    break

        return results

    return []


def format_help_text() -> str:
    """生成 TUI 斜杠命令与常用快捷键帮助文本。"""
    lines: list[str] = ["可用斜杠命令:"]
    for spec in SLASH_COMMANDS:
        lines.append(f"  {spec.usage:<28} {spec.description}")

    lines.extend([
        "",
        "常用快捷键与输入增强:",
        "  Enter                        发送消息 / 确认补全项",
        "  Shift+Enter / Ctrl+J         输入框内换行",
        "  ↑ / ↓                        首行/末行翻阅历史输入（持久保存于 cli_history.txt）",
        "  / 与 @                       输入 / 补全命令与参数；输入 @ 补全工作区路径或自动挂载图片附件",
        "  Shift+Tab / Ctrl+R           循环切换推理强度档位 / 模糊搜索历史输入",
        "  ? / Ctrl+D                   空输入时快速打开帮助 / 优雅退出",
        "  Ctrl+C                       复制选区 / 中止生成 / 关闭弹窗 / 清空输入 / 连按退出",
        "  Esc                          关闭弹窗 / 关闭补全 / 中止生成 / 清选区 / 回输入框",
        "  Ctrl+O / Ctrl+T              折叠或展开工具卡片 / 思考过程块",
        "  Ctrl+L / Ctrl+Q              清空视图 / 优雅退出",
    ])
    return "\n".join(lines)


def _sniff_image_mime(path: Path) -> str | None:
    """读取文件前 16 字节魔数头校验真实图片格式，防止伪造扩展名或软链指向非图片文本。"""
    with path.open("rb") as file_obj:
        header: bytes = file_obj.read(16)

    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return None


def _resolve_and_validate_image(
    raw_path: str,
    *,
    policy: PathPolicy,
    missing_is_warning: bool,
) -> tuple[Attachment | None, str | None]:
    """经 `PathPolicy` 解析真实路径后复验目标后缀、大小与文件头魔数，任何异常均 fail-closed 拒绝。"""
    try:
        resolved: Path = policy.resolve(raw_path, mode="read")
    except (PermissionError, ValueError, OSError) as exc:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: {exc}")

    if not resolved.exists():
        if missing_is_warning:
            return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 文件不存在")
        return None, None

    if not resolved.is_file():
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 目标不是常规文件")

    if resolved.suffix.lower() not in _IMAGE_SUFFIXES:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 目标文件不是受支持的图片格式")

    try:
        file_size: int = resolved.stat().st_size
    except OSError as exc:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 无法读取文件信息 ({exc})")

    if file_size <= 0 or file_size > _MAX_IMAGE_BYTES:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 文件为空或超过 20MB 限制")

    try:
        mime: str | None = _sniff_image_mime(resolved)
    except OSError as exc:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 无法读取文件内容 ({exc})")

    if mime is None:
        return None, sanitize_diagnostic(f"已忽略图片 @{raw_path}: 文件头校验未通过（非有效图片）")

    return (
        Attachment(
            kind=AttachmentKind.IMAGE,
            name=resolved.name,
            mime=mime,
            path=str(resolved),
        ),
        None,
    )
