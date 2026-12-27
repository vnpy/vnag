"""PySide6 WebEngine 会话历史视图与附件格式化辅助模块。"""

import json
import os
from pathlib import Path
import re
from typing import Any, Final, NamedTuple
from urllib.parse import unquote
import uuid

from ..constant import Role
from ..gateway import redact_diagnostic_text
from ..object import Attachment
from ..policy import PathPolicy
from .qt import (
    QtCore,
    QtGui,
    QtWebEngineCore,
    QtWebEngineWidgets,
    QtWidgets,
)
from .setting import load_zoom_factor, save_zoom_factor
from .style import COLOR_CANVAS

# 安全文件打开过滤后缀（仅定位父目录不直接执行）与行号锚点正则
_NON_EXEC_OPEN_SUFFIXES: Final[frozenset[str]] = frozenset({
    ".exe", ".bat", ".cmd", ".com", ".msi", ".ps1",
    ".sh", ".bash", ".zsh", ".csh", ".ksh",
    ".py", ".pyw", ".rb", ".pl", ".vbs", ".appimage", ".run", ".bin",
})
_LINE_ANCHOR_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?:#L\d+(?:-L?\d+)?|:\d+(?::\d+)?)$")

# 工具参数脱敏敏感键、单行主参数优先级与展示字符上限
_SENSITIVE_ARG_TOKENS: Final[tuple[str, ...]] = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
    "session_key",
    "webhook",
)
_PRIMARY_ARG_KEYS: Final[tuple[str, ...]] = (
    "command",
    "path",
    "file_path",
    "pattern",
    "query",
    "url",
    "prompt",
    "skill",
    "name",
    "patch",
    "todos",
)
_MAX_SUMMARY_CHARS: Final[int] = 96
_MAX_DETAIL_JSON_CHARS: Final[int] = 4000


def resolve_safe_open_target(
    raw_path: str,
    *,
    path_policy: PathPolicy | None,
    workspace_cwd: Path | None,
) -> tuple[Path | None, bool]:
    """
    在工作区路径策略约束下解析本地文件打开目标，返回 `(打开路径, 是否改为打开所在目录)`。

    - 拒绝空路径、越界路径、`connect_*.json` 等受保护凭据文件与不存在目标；
    - 对可执行文件与脚本文件改为返回其父目录（只定位不执行），防止误触发系统执行。
    """
    cleaned: str = unquote(raw_path).strip()
    if not cleaned:
        return None, False

    if cleaned.startswith("file://"):
        cleaned = QtCore.QUrl(cleaned).toLocalFile()
    cleaned = _LINE_ANCHOR_PATTERN.sub("", cleaned).strip()
    if not cleaned:
        return None, False

    base_dir: Path | None = workspace_cwd or (path_policy.cwd if path_policy is not None else None)
    try:
        candidate: Path = Path(cleaned).expanduser()
        if not candidate.is_absolute():
            if base_dir is None:
                return None, False
            candidate = base_dir / candidate
        resolved: Path = candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return None, False

    if path_policy is not None:
        try:
            resolved = path_policy.resolve(resolved, mode="read")
        except (PermissionError, ValueError, OSError):
            return None, False
    elif base_dir is not None:
        try:
            resolved.relative_to(base_dir.resolve())
        except ValueError:
            return None, False

    if not resolved.exists():
        return None, False

    if resolved.is_file() and resolved.suffix.lower() in _NON_EXEC_OPEN_SUFFIXES:
        return resolved.parent, True
    return resolved, False


def format_tool_arguments(arguments: dict[str, Any] | None) -> tuple[str, str]:
    """
    将工具调用参数字典格式化为 `(单行摘要, 脱敏格式化 JSON 详情)`。

    参数为空时返回 `("", "")`，避免为无参工具渲染空详情折叠块。
    """
    if not arguments:
        return "", ""

    sanitized: Any = _sanitize_arg_value(arguments)
    if not isinstance(sanitized, dict) or not sanitized:
        return "", ""

    primary_key: str = ""
    for candidate in _PRIMARY_ARG_KEYS:
        if candidate in sanitized and sanitized[candidate] not in (None, ""):
            primary_key = candidate
            break

    parts: list[str] = []
    if primary_key:
        parts.append(_compact_scalar(sanitized[primary_key], limit=68))
        extras: list[str] = []
        for key, value in sanitized.items():
            if key == primary_key or value in (None, ""):
                continue
            if isinstance(value, (str, int, float, bool)):
                extras.append(f"{key}={_compact_scalar(value, limit=24)}")
            if len(extras) >= 2:
                break
        if extras:
            parts.append(f"({', '.join(extras)})")
        summary: str = " ".join(parts)
    else:
        kv_parts: list[str] = []
        for key, value in list(sanitized.items())[:3]:
            kv_parts.append(f"{key}={_compact_scalar(value, limit=28)}")
        summary = ", ".join(kv_parts)

    if len(summary) > _MAX_SUMMARY_CHARS:
        summary = summary[: _MAX_SUMMARY_CHARS - 1] + "…"

    try:
        detail_json: str = json.dumps(sanitized, ensure_ascii=False, indent=2)
    except TypeError:
        detail_json = str(sanitized)

    if len(detail_json) > _MAX_DETAIL_JSON_CHARS:
        detail_json = detail_json[:_MAX_DETAIL_JSON_CHARS] + "\n... (已截断)"

    return summary, detail_json


def _sanitize_arg_value(value: Any, *, key_name: str = "") -> Any:
    """递归脱敏工具参数中的敏感键与凭据片段，防止密钥进入对话视图。"""
    lowered_key: str = key_name.lower()
    if lowered_key and any(token in lowered_key for token in _SENSITIVE_ARG_TOKENS):
        return "***"
    if isinstance(value, dict):
        return {
            str(k): _sanitize_arg_value(v, key_name=str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_arg_value(item) for item in value]
    if isinstance(value, str):
        return redact_diagnostic_text(value)
    return value


def _compact_scalar(value: Any, *, limit: int = 64) -> str:
    """将单个参数值压缩为适合单行摘要展示的短文本。"""
    if isinstance(value, str):
        cleaned: str = " ".join(value.split())
    elif isinstance(value, list):
        cleaned = f"[{len(value)} 项]"
    elif isinstance(value, dict):
        cleaned = f"{{{len(value)} 项}}"
    else:
        cleaned = str(value)
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned


class QueuedMessage(NamedTuple):
    """WebEngine 页面尚未加载完成时暂存于统一操作队列中的单条历史消息快照。"""

    role: Role
    content: str
    thinking: str
    attachments: list[Attachment]
    input_tokens: int
    output_tokens: int
    fork_prefix_len: int = 0
    segments: list[dict[str, Any]] | None = None


def get_attachment_source(attachment: Attachment) -> str:
    """获取附件的规范化路径、URL 或名称来源文本。"""
    if attachment.path:
        return os.path.normpath(attachment.path)
    return attachment.url or attachment.name


def format_attachment_text(attachment: Attachment) -> str:
    """格式化附件的单行文本摘要（用于 Markdown 导出）。"""
    return f"[{attachment.kind.value}] {get_attachment_source(attachment)}"


def get_attachment_display_name(attachment: Attachment) -> str:
    """获取适合界面展示的附件短名称。"""
    if attachment.name:
        return attachment.name

    source: str = get_attachment_source(attachment)
    if not source:
        return "未命名附件"

    return Path(source).name or source


class HistoryPage(QtWebEngineCore.QWebEnginePage):
    """拦截历史消息中的链接点击（外链交外部浏览器，vnag://fork 与 vnag://open 走安全回调，其余默认拦截）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(int)
    file_open_requested: QtCore.Signal = QtCore.Signal(str)

    def acceptNavigationRequest(
        self,
        url: QtCore.QUrl | str,
        nav_type: QtWebEngineCore.QWebEnginePage.NavigationType,
        is_main_frame: bool,
    ) -> bool:
        """拦截外链、vnag://fork/<n>、vnag://open?p=<path>，并默认阻止未授权页面跳转。"""
        if isinstance(url, str):
            url = QtCore.QUrl(url)

        if nav_type == QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeReload:
            return False

        if url.scheme() == "vnag":
            if (
                is_main_frame
                and nav_type == QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
            ):
                host: str = url.host()
                if host == "fork":
                    raw_len: str = url.path().strip("/")
                    if raw_len.isascii() and raw_len.isdigit() and len(raw_len) <= 7:
                        prefix_len: int = int(raw_len)
                        if prefix_len > 0:
                            self.fork_requested.emit(prefix_len)
                elif host == "open":
                    query = QtCore.QUrlQuery(url)
                    target: str = query.queryItemValue(
                        "p",
                        QtCore.QUrl.ComponentFormattingOption.FullyDecoded,
                    )
                    if not target:
                        target = unquote(url.path().lstrip("/"))
                    if target:
                        self.file_open_requested.emit(target)
            return False

        if nav_type == QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked:
            if url.scheme() in {"http", "https"}:
                QtGui.QDesktopServices.openUrl(url)
            # 显式拒绝其它链接点击（如相对路径 .md 或 file://），防止把聊天页面导航走
            return False

        return bool(super().acceptNavigationRequest(url, nav_type, is_main_frame))


class HistoryWidget(QtWebEngineWidgets.QWebEngineView):
    """会话历史控件（流式期采用增量 delta 传输与分块预览，定稿全量渲染确保一致性）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(int)
    file_open_requested: QtCore.Signal = QtCore.Signal(str)
    zoom_changed: QtCore.Signal = QtCore.Signal(float)

    def __init__(self, profile_name: str, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化 WebEngine 会话历史页面、16ms 增量合并定时器与本地资源加载。"""
        super().__init__(parent)

        self.profile_name: str = profile_name
        history_page: HistoryPage = HistoryPage(self)
        history_page.fork_requested.connect(self.fork_requested)
        history_page.file_open_requested.connect(self.file_open_requested)
        # 禁用内置刷新与前进/后退动作，防止页面意外重载清空已渲染的会话历史
        for web_action in (
            QtWebEngineCore.QWebEnginePage.WebAction.Reload,
            QtWebEngineCore.QWebEnginePage.WebAction.ReloadAndBypassCache,
            QtWebEngineCore.QWebEnginePage.WebAction.Back,
            QtWebEngineCore.QWebEnginePage.WebAction.Forward,
        ):
            action = history_page.action(web_action)
            if action is not None:
                action.setEnabled(False)
                action.setVisible(False)
        self._history_page: HistoryPage | None = history_page
        self.setPage(history_page)

        # 使用深蓝灰画布底色，消除 WebEngine 首次加载前的白帧闪烁
        self.page().setBackgroundColor(QtGui.QColor(COLOR_CANVAS))

        # 流式请求相关状态
        self.full_content: str = ""
        self.full_thinking: str = ""
        self.msg_id: str = ""
        self.last_type: str = ""
        self._pending_content_deltas: list[str] = []
        self._pending_thinking_deltas: list[str] = []

        # 16ms 单次定时合并高频微小 delta，减少跨进程 runJavaScript IPC 频次
        self._flush_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(16)
        self._flush_timer.timeout.connect(self._flush_deltas)

        # 流式请求的 Token 使用量
        self.stream_input_tokens: int = 0
        self.stream_output_tokens: int = 0

        # 页面加载状态与统一有序操作队列：静态消息、摘要分隔卡与流式脚本共用单一队列，防止乱序
        self.page_loaded: bool = False
        self._pending_actions: list[QueuedMessage | str] = []

        # 连接页面加载完成与权限、缩放信号
        self.page().loadFinished.connect(self._on_load_finished)
        self.page().permissionRequested.connect(self._on_permission_requested)

        self._desired_zoom_factor: float = load_zoom_factor()
        super().setZoomFactor(self._desired_zoom_factor)
        self.page().zoomFactorChanged.connect(self._on_zoom_factor_changed)

        # 加载本地 HTML 文件
        current_path: str = os.path.dirname(os.path.abspath(__file__))
        html_path: str = os.path.join(current_path, "resources", "chat.html")
        self.load(QtCore.QUrl.fromLocalFile(html_path))

    def setZoomFactor(self, factor: float) -> None:
        """记录目标缩放倍数并应用到当前页面（加载完成后亦自动保持该缩放）。"""
        self._desired_zoom_factor = float(factor)
        super().setZoomFactor(self._desired_zoom_factor)

    # --- 页面生命周期与 JS 队列回放 ---

    def _run_js(self, script: str) -> None:
        """执行前端 JS；页面尚未加载完成时安全入队并在 loadFinished 后按序回放。"""
        if self._history_page is None:
            return
        if self.page_loaded:
            self.page().runJavaScript(script)
        else:
            self._pending_actions.append(script)

    def _on_permission_requested(self, permission: QtWebEngineCore.QWebEnginePermission) -> None:
        """处理页面权限请求，自动授予剪贴板读写权限以支持代码块复制。"""
        if permission.permissionType() == QtWebEngineCore.QWebEnginePermission.PermissionType.ClipboardReadWrite:
            permission.grant()

    def _on_zoom_factor_changed(self, zoom_factor: float) -> None:
        """响应页面缩放倍数变化、自动持久化并通知外部同步中轴宽度（忽略首帧未就绪重置）。"""
        if not self.page_loaded:
            return
        self._desired_zoom_factor = float(zoom_factor)
        save_zoom_factor(self._desired_zoom_factor)
        self.zoom_changed.emit(self._desired_zoom_factor)

    def _on_load_finished(self, success: bool) -> None:
        """页面加载完成后恢复持久缩放倍数，并按原到达顺序回放排队消息与脚本。"""
        if not success:
            return

        self.page_loaded = True
        if abs(self.zoomFactor() - self._desired_zoom_factor) > 1e-3:
            super().setZoomFactor(self._desired_zoom_factor)
        self.zoom_changed.emit(self._desired_zoom_factor)
        actions: list[QueuedMessage | str] = self._pending_actions
        self._pending_actions = []

        for action in actions:
            if isinstance(action, str):
                self.page().runJavaScript(action)
            elif action.segments is not None:
                self.append_assistant_segments(
                    action.segments,
                    input_tokens=action.input_tokens,
                    output_tokens=action.output_tokens,
                    fork_prefix_len=action.fork_prefix_len,
                )
            else:
                self.append_message(
                    action.role,
                    action.content,
                    action.thinking,
                    action.attachments,
                    action.input_tokens,
                    action.output_tokens,
                    action.fork_prefix_len,
                )

    # --- 历史清理、摘要分隔卡与静态消息追加 ---

    def _reset_pending_buffers(self) -> None:
        """停止合并定时器并清空未发送的增量与页面脚本缓冲。"""
        self._flush_timer.stop()
        self._pending_content_deltas.clear()
        self._pending_thinking_deltas.clear()
        self._pending_actions.clear()

    def clear(self) -> None:
        """清空会话历史与前端活跃流式状态。"""
        self._reset_pending_buffers()
        if self.page_loaded and self._history_page is not None:
            self.page().runJavaScript("clearHistory();")

    def scroll_history(self, *, to_end: bool) -> None:
        """切到相邻页后停在与上一页衔接的一端。"""
        self._run_js("scrollToBottom();" if to_end else "window.scrollTo(0, 0);")

    def cleanup(self) -> None:
        """停止合并定时器、清理缓冲并幂等释放 QWebEnginePage，防止退出期释放顺序冲突。"""
        self._reset_pending_buffers()
        self.stop()
        page: HistoryPage | None = self._history_page
        if page is not None:
            self._history_page = None
            self.page_loaded = False
            page.setParent(None)
            page.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(
                page,
                QtCore.QEvent.Type.DeferredDelete,
            )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """窗口关闭时释放页面资源，避免默认 WebEngineProfile 先于页面销毁。"""
        self.cleanup()
        super().closeEvent(event)

    def append_compaction_divider(self, summary: str) -> None:
        """在当前位置插入可折叠的上下文压缩摘要分隔卡（页面未就绪时按序入队）。"""
        self._run_js(f"appendCompactionDivider({json.dumps(summary)})")

    def append_message(
        self,
        role: Role,
        content: str,
        thinking: str = "",
        attachments: list[Attachment] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        fork_prefix_len: int = 0,
    ) -> None:
        """在会话历史视图中追加一条完整用户或助手消息。"""
        attachments = list(attachments or [])

        # 如果页面未加载完成，则按顺序记入统一操作队列
        if not self.page_loaded:
            self._pending_actions.append(QueuedMessage(
                role=role,
                content=content,
                thinking=thinking,
                attachments=attachments,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                fork_prefix_len=fork_prefix_len,
            ))
            return

        if role is Role.USER:
            escaped_content: str = (
                content.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\n", "<br>")
            )

            js_content: str = json.dumps(escaped_content)
            js_attachments: str = json.dumps([
                {
                    "kind": attachment.kind.value,
                    "name": attachment.name,
                    "mime": attachment.mime,
                    "source": get_attachment_source(attachment),
                }
                for attachment in attachments
            ], ensure_ascii=False)

            self.page().runJavaScript(
                f"appendUserMessage({js_content}, {js_attachments})"
            )
        elif role is Role.ASSISTANT:
            js_content = json.dumps(content)
            js_name: str = json.dumps(self.profile_name)
            js_thinking: str = json.dumps(thinking)
            self.page().runJavaScript(
                f"appendAssistantMessage({js_content}, {js_name}, {js_thinking}, "
                f"{input_tokens}, {output_tokens}, {int(fork_prefix_len)})"
            )

    # --- 流式增量合并与定稿渲染 ---

    def start_stream(self) -> None:
        """开始新的流式输出，重置单轮增量缓冲并在前端创建占位消息节点。"""
        self._flush_timer.stop()
        self._pending_content_deltas.clear()
        self._pending_thinking_deltas.clear()

        self.full_content = ""
        self.full_thinking = ""
        self.msg_id = f"msg-{uuid.uuid4().hex}"
        self.last_type = ""

        self.stream_input_tokens = 0
        self.stream_output_tokens = 0

        js_id: str = json.dumps(self.msg_id)
        js_name: str = json.dumps(self.profile_name)
        self._run_js(f"startAssistantMessage({js_id}, {js_name})")

    def _schedule_flush(self) -> None:
        """调度 16ms 合并刷新，将待发增量切片发送到前端。"""
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _flush_deltas(self) -> None:
        """将当前周期累积的 thinking / content 增量切片发往 WebEngine。"""
        if not self.msg_id:
            return
        js_id: str = json.dumps(self.msg_id)
        if self._pending_thinking_deltas:
            thinking_chunk: str = "".join(self._pending_thinking_deltas)
            self._pending_thinking_deltas.clear()
            self._run_js(f"appendThinkingDelta({js_id}, {json.dumps(thinking_chunk)})")
        if self._pending_content_deltas:
            content_chunk: str = "".join(self._pending_content_deltas)
            self._pending_content_deltas.clear()
            self._run_js(f"appendAssistantDelta({js_id}, {json.dumps(content_chunk)})")

    def append_assistant_segments(
        self,
        segments: list[dict[str, Any]],
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        fork_prefix_len: int = 0,
    ) -> None:
        """按时间顺序追加交错的思考、工具调用与正文分段助手消息。"""
        if not segments:
            return
        if not self.page_loaded:
            self._pending_actions.append(QueuedMessage(
                role=Role.ASSISTANT,
                content="",
                thinking="",
                attachments=[],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                fork_prefix_len=fork_prefix_len,
                segments=list(segments),
            ))
            return

        js_segments: str = json.dumps(segments, ensure_ascii=False)
        js_name: str = json.dumps(self.profile_name)
        self.page().runJavaScript(
            f"appendAssistantSegments({js_segments}, {js_name}, "
            f"{int(input_tokens)}, {int(output_tokens)}, {int(fork_prefix_len)})"
        )

    def append_tool_event(
        self,
        name: str,
        success: bool,
        args_summary: str = "",
        args_json: str = "",
    ) -> None:
        """在当前流式消息时间线末尾追加一次工具执行记录（含脱敏参数摘要与 JSON 详情）。"""
        if not self.msg_id:
            return
        # 先冲刷前置思考/正文增量，保证思考 -> 工具 -> 思考严格按执行时间线交错排列
        self._flush_timer.stop()
        self._flush_deltas()

        self.last_type = "tool"
        js_id: str = json.dumps(self.msg_id)
        js_name: str = json.dumps(name)
        js_ok: str = "true" if success else "false"
        js_summary: str = json.dumps(args_summary)
        js_detail: str = json.dumps(args_json)
        self._run_js(
            f"appendToolEvent({js_id}, {js_name}, {js_ok}, {js_summary}, {js_detail})"
        )

    def update_content(self, content_delta: str) -> None:
        """增量追加流式输出（仅发送新增 delta，不重传全文）。"""
        if not content_delta:
            return
        if self._pending_thinking_deltas:
            self._flush_timer.stop()
            self._flush_deltas()
        self.last_type = "content"
        self.full_content += content_delta
        self._pending_content_deltas.append(content_delta)
        self._schedule_flush()

    def update_thinking(self, thinking_delta: str) -> None:
        """增量追加思考过程输出（仅发送新增 delta，不重传全文）。"""
        if not thinking_delta:
            return
        if self._pending_content_deltas:
            self._flush_timer.stop()
            self._flush_deltas()
        chunk: str = thinking_delta
        # 多轮工具调用间若从正文或工具切回思考，自动插入空行分隔各轮思考片段
        if self.last_type and self.last_type != "thinking" and self.full_thinking:
            chunk = "\n\n" + chunk

        self.last_type = "thinking"
        self.full_thinking += chunk
        self._pending_thinking_deltas.append(chunk)
        self._schedule_flush()

    def update_usage(self, input_tokens: int, output_tokens: int) -> None:
        """更新当前流式输出的累计 Token 使用量。"""
        self.stream_input_tokens = input_tokens
        self.stream_output_tokens = output_tokens

    def finish_stream(
        self,
        fork_prefix_len: int = 0,
        *,
        elapsed_seconds: float = 0.0,
    ) -> str:
        """冲刷最后剩余增量并定稿当前流式消息（可选传入本轮耗时用于单行过程胶囊）。"""
        # 先停定时器再主动冲刷剩余增量，确保最后一批内容必先于 finishAssistantMessage 渲染
        self._flush_timer.stop()
        self._flush_deltas()

        if self.msg_id:
            js_id: str = json.dumps(self.msg_id)
            if elapsed_seconds > 0:
                self._run_js(
                    f"finishAssistantMessage({js_id}, "
                    f"{self.stream_input_tokens}, {self.stream_output_tokens}, "
                    f"{int(fork_prefix_len)}, {elapsed_seconds:.1f})"
                )
            else:
                self._run_js(
                    f"finishAssistantMessage({js_id}, "
                    f"{self.stream_input_tokens}, {self.stream_output_tokens}, "
                    f"{int(fork_prefix_len)})"
                )

        return self.full_content
