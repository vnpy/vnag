"""
PySide6 会话交互控件、WebEngine 增量历史视图及各类管理对话框。

模块按职责分为四个分区（共 12 个类与若干格式化辅助函数）：
1. 公共辅助与附件控件：辅助函数、QueuedMessage、AttachmentInputWidget、AttachmentChip、AttachmentPreviewWidget；
2. WebEngine 历史视图：HistoryPage、HistoryWidget；
3. 单会话交互主控件：AgentWidget；
4. 错误与管理对话框：ErrorDialog、ProfileDialog、ToolDialog、ModelDialog、GatewayDialog。
"""

import json
import mimetypes
import os
import uuid
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, cast

from ..constant import Role, AttachmentKind
from ..engine import AgentEngine
from ..profile import BUILTIN_PROFILE_NAMES, is_builtin_profile
from ..gateway import sanitize_diagnostic
from ..object import ToolSchema, Attachment, ModelInfo
from ..agent import Profile, TaskAgent
from ..compaction import is_continuation_message, validate_fork_prefix
from ..utility import get_folder_path
from ..gateways import GATEWAY_CLASSES, get_gateway_class
from ..gateways.catalog import get_model_info

from .qt import (
    QtCore,
    QtGui,
    QtWidgets,
    QtWebEngineCore,
    QtWebEngineWidgets
)
from .worker import StreamWorker
from .setting import (
    load_favorite_models,
    save_favorite_models,
    load_zoom_factor,
    save_zoom_factor,
    load_gateway_type,
    save_gateway_type,
    get_setting
)
from .factory import (
    create_gateway_by_type,
    load_gateway_setting,
    save_gateway_setting,
)
from ._tool_tree import group_mcp_tool_schemas, sort_local_tool_schemas


# --- 分区 1：公共辅助与附件输入预览控件 ---


_DEFAULT_EFFORT_CHOICES: tuple[str, ...] = ("off", "low", "medium", "high", "max")


def _tool_status(name: str, *, success: bool) -> str:
    """用行内代码保留工具名，避免 Markdown 排版替换连字符。"""
    status = "执行成功" if success else "执行失败"
    return f"\n\n{status} `{name}`\n\n"


class QueuedMessage(NamedTuple):
    """WebEngine 页面尚未加载完成时暂存于统一操作队列中的单条历史消息快照。"""

    role: Role
    content: str
    thinking: str
    attachments: list[Attachment]
    input_tokens: int
    output_tokens: int
    fork_prefix_len: int = 0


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


class AttachmentInputWidget(QtWidgets.QTextEdit):
    """支持文件拖拽与剪贴板图片/文件粘贴的多行文本输入框。"""

    attachment_paths_added: QtCore.Signal = QtCore.Signal(list)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化输入框并开启拖拽接收。"""
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        """处理拖拽进入事件。"""
        if self._extract_local_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        """处理拖拽移动事件。"""
        if self._extract_local_paths(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """处理拖拽释放事件。"""
        paths: list[str] = self._extract_local_paths(event.mimeData())
        if paths:
            self.attachment_paths_added.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def canInsertFromMimeData(self, source: QtCore.QMimeData) -> bool:
        """判断当前剪贴板数据是否包含可接受的本地文件或图片。"""
        return (
            bool(self._extract_local_paths(source))
            or source.hasImage()
            or super().canInsertFromMimeData(source)
        )

    def insertFromMimeData(self, source: QtCore.QMimeData) -> None:
        """处理粘贴或拖入的本地路径与图片数据。"""
        paths: list[str] = self._extract_local_paths(source)
        if paths:
            self.attachment_paths_added.emit(paths)
            return

        image_path: str | None = self._save_image_from_mime_data(source)
        if image_path:
            self.attachment_paths_added.emit([image_path])
            return

        super().insertFromMimeData(source)

    @staticmethod
    def _extract_local_paths(source: QtCore.QMimeData) -> list[str]:
        """从 MimeData 中提取本地文件路径列表。"""
        if not source.hasUrls():
            return []

        paths: list[str] = []
        for url in source.urls():
            if not url.isLocalFile():
                continue
            local_path: str = url.toLocalFile()
            if local_path:
                paths.append(local_path)
        return paths

    @staticmethod
    def _save_image_from_mime_data(source: QtCore.QMimeData) -> str | None:
        """将剪贴板图片保存为临时 PNG 文件并返回路径。"""
        if not source.hasImage():
            return None

        image_data = source.imageData()
        image: QtGui.QImage | None = None

        if isinstance(image_data, QtGui.QImage):
            image = image_data
        elif isinstance(image_data, QtGui.QPixmap):
            image = image_data.toImage()

        if image is None or image.isNull():
            return None

        attachment_folder: Path = get_folder_path("pasted_attachments")
        image_path: Path = attachment_folder.joinpath(f"pasted_{uuid.uuid4().hex}.png")
        if image.save(str(image_path), b"PNG"):
            return str(image_path)
        return None


class AttachmentChip(QtWidgets.QFrame):
    """单个待发送附件的轻量预览标签。"""

    remove_requested: QtCore.Signal = QtCore.Signal(int)

    def __init__(
        self,
        attachment: Attachment,
        index: int,
        parent: QtWidgets.QWidget | None = None
    ) -> None:
        """初始化单个附件预览标签及其移除按钮。"""
        super().__init__(parent)
        self.attachment: Attachment = attachment
        self.index: int = index

        self.setObjectName("attachmentChip")
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setStyleSheet("""
            QFrame#attachmentChip {
                background: transparent;
                border: none;
            }
            QLabel#attachmentTitle {
                background: transparent;
                border: none;
                padding: 0;
            }
            QToolButton {
                background: transparent;
                border: none;
                padding: 0;
            }
        """)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 2, 2)
        layout.setSpacing(4)

        name_label = QtWidgets.QLabel(self._elide_text(get_attachment_display_name(attachment), 180))
        name_label.setObjectName("attachmentTitle")
        name_label.setToolTip(get_attachment_source(attachment))

        remove_button = QtWidgets.QToolButton()
        remove_button.setText("×")
        remove_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        remove_button.setToolTip("移除此附件")
        remove_button.clicked.connect(lambda: self.remove_requested.emit(self.index))

        layout.addWidget(name_label)
        layout.addWidget(remove_button)

    def _elide_text(self, text: str, max_width: int) -> str:
        """将长文本按最大宽度右侧省略裁剪为单行展示。"""
        metrics: QtGui.QFontMetrics = self.fontMetrics()
        return metrics.elidedText(text, QtCore.Qt.TextElideMode.ElideRight, max_width)


class AttachmentPreviewWidget(QtWidgets.QWidget):
    """横向可滚动的待发送附件预览区容器。"""

    attachment_removed: QtCore.Signal = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化水平滚动附件预览容器并默认隐藏。"""
        super().__init__(parent)

        self.setVisible(False)

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.scroll_area.setMaximumHeight(48)

        self.content_widget = QtWidgets.QWidget()
        self.content_layout = QtWidgets.QHBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)
        self.scroll_area.setWidget(self.content_widget)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll_area)

    def set_attachments(self, attachments: list[Attachment]) -> None:
        """刷新待发送附件预览卡片列表。"""
        self._clear_content()
        if not attachments:
            self.setVisible(False)
            return

        for index, attachment in enumerate(attachments):
            chip = AttachmentChip(attachment, index, self.content_widget)
            chip.remove_requested.connect(self.attachment_removed)
            self.content_layout.addWidget(chip)

        self.content_layout.addStretch()
        self.setVisible(True)

    def _clear_content(self) -> None:
        """清空当前附件预览卡片内容。"""
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()


# --- 分区 2：WebEngine 会话历史视图 ---


class HistoryPage(QtWebEngineCore.QWebEnginePage):
    """拦截历史消息中的链接点击（外链交外部浏览器，vnag://fork/<n> 触发分叉信号）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(int)

    def acceptNavigationRequest(
        self,
        url: QtCore.QUrl | str,
        nav_type: QtWebEngineCore.QWebEnginePage.NavigationType,
        is_main_frame: bool
    ) -> bool:
        """拦截外链与自定义 vnag://fork/<prefix_len> 动作协议。"""
        if isinstance(url, str):
            url = QtCore.QUrl(url)

        if url.scheme() == "vnag":
            if (
                is_main_frame
                and nav_type == QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
                and url.host() == "fork"
            ):
                raw_len: str = url.path().strip("/")
                if raw_len.isascii() and raw_len.isdigit() and len(raw_len) <= 7:
                    prefix_len: int = int(raw_len)
                    if prefix_len > 0:
                        self.fork_requested.emit(prefix_len)
            return False

        if (
            nav_type == QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
            and url.scheme() in {"http", "https"}
        ):
            QtGui.QDesktopServices.openUrl(url)
            return False

        return super().acceptNavigationRequest(url, nav_type, is_main_frame)


class HistoryWidget(QtWebEngineWidgets.QWebEngineView):
    """会话历史控件（流式期采用增量 delta 传输与分块预览，定稿全量渲染确保一致性）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(int)

    def __init__(self, profile_name: str, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化 WebEngine 会话历史页面、16ms 增量合并定时器与本地资源加载。"""
        super().__init__(parent)

        self.profile_name: str = profile_name
        history_page: HistoryPage = HistoryPage(self)
        history_page.fork_requested.connect(self.fork_requested)
        self.setPage(history_page)

        # 设置页面背景色为透明，避免首次加载时闪烁
        self.page().setBackgroundColor(QtGui.QColor("transparent"))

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

        # 页面加载状态与统一有序操作队列：静态消息与流式脚本共用单一队列，防止分队回放时乱序
        self.page_loaded: bool = False
        self._pending_actions: list[QueuedMessage | str] = []

        # 连接页面加载完成信号
        self.page().loadFinished.connect(self._on_load_finished)

        # 连接权限请求信号，处理剪贴板权限
        self.page().permissionRequested.connect(self._on_permission_requested)

        # 加载并应用保存的缩放倍数
        zoom_factor: float = load_zoom_factor()
        self.setZoomFactor(zoom_factor)

        # 连接缩放变化信号，自动保存缩放倍数
        self.page().zoomFactorChanged.connect(self._on_zoom_factor_changed)

        # 加载本地HTML文件
        current_path: str = os.path.dirname(os.path.abspath(__file__))
        html_path: str = os.path.join(current_path, "resources", "chat.html")
        self.load(QtCore.QUrl.fromLocalFile(html_path))

    # --- 页面生命周期与 JS 队列回放 ---

    def _run_js(self, script: str) -> None:
        """执行前端 JS；页面尚未加载完成时安全入队并在 loadFinished 后按序回放。"""
        if self.page_loaded:
            self.page().runJavaScript(script)
        else:
            self._pending_actions.append(script)

    def _on_permission_requested(self, permission: QtWebEngineCore.QWebEnginePermission) -> None:
        """处理页面权限请求，自动授予剪贴板读写权限以支持代码块复制。"""
        if permission.permissionType() == QtWebEngineCore.QWebEnginePermission.PermissionType.ClipboardReadWrite:
            permission.grant()

    def _on_zoom_factor_changed(self, zoom_factor: float) -> None:
        """响应页面缩放倍数变化并自动持久化。"""
        save_zoom_factor(zoom_factor)

    def _on_load_finished(self, success: bool) -> None:
        """页面加载完成后输出欢迎语，并按原到达顺序回放排队消息与脚本。"""
        if not success:
            return

        self._show_welcome_message()

        # 设置页面加载完成标志，并严格按原顺序回放所有排队消息与脚本
        self.page_loaded = True
        actions: list[QueuedMessage | str] = self._pending_actions
        self._pending_actions = []

        for action in actions:
            if isinstance(action, str):
                self.page().runJavaScript(action)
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

    def _show_welcome_message(self) -> None:
        """向会话顶部追加助手欢迎消息。"""
        js_content: str = json.dumps(f"你好，我是{self.profile_name}，有什么能帮上你的吗？")
        js_name: str = json.dumps(self.profile_name)
        self.page().runJavaScript(f"appendAssistantMessage({js_content}, {js_name})")

    # --- 历史清理与静态消息追加 ---

    def _reset_pending_buffers(self) -> None:
        """停止合并定时器并清空未发送的增量与页面脚本缓冲。"""
        self._flush_timer.stop()
        self._pending_content_deltas.clear()
        self._pending_thinking_deltas.clear()
        self._pending_actions.clear()

    def clear(self) -> None:
        """清空会话历史与前端活跃流式状态。"""
        self._reset_pending_buffers()
        if self.page_loaded:
            self.page().runJavaScript("clearHistory();")
            self._show_welcome_message()

    def cleanup(self) -> None:
        """停止合并定时器并清理未发送缓冲（用于退出或销毁清理）。"""
        self._reset_pending_buffers()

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

        # 用户消息，不需要被渲染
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
        # AI消息，需要被渲染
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
        # 仅在定时器未运行时启动 16ms 节流窗口，合并高频小包以降低 runJavaScript 跨进程开销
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

    def update_content(self, content_delta: str) -> None:
        """增量追加流式输出（仅发送新增 delta，不重传全文）。"""
        if not content_delta:
            return
        self.last_type = "content"
        self.full_content += content_delta
        self._pending_content_deltas.append(content_delta)
        self._schedule_flush()

    def update_thinking(self, thinking_delta: str) -> None:
        """增量追加思考过程输出（仅发送新增 delta，不重传全文）。"""
        if not thinking_delta:
            return
        chunk: str = thinking_delta
        # 多轮工具调用间若从正文切回思考，自动插入空行分隔各轮思考片段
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

    def finish_stream(self, fork_prefix_len: int = 0) -> str:
        """冲刷最后剩余增量并定稿当前流式消息。"""
        # 先停定时器再主动冲刷剩余增量，确保最后一批内容必先于 finishAssistantMessage 渲染
        self._flush_timer.stop()
        self._flush_deltas()

        if self.msg_id:
            js_id: str = json.dumps(self.msg_id)
            self._run_js(
                f"finishAssistantMessage({js_id}, "
                f"{self.stream_input_tokens}, {self.stream_output_tokens}, {int(fork_prefix_len)})"
            )

        return self.full_content


# --- 分区 3：单会话交互主控件 ---


class AgentWidget(QtWidgets.QWidget):
    """会话控件（集成多网关、模型与推理强度切换、流式控制及从此处分叉入口）。"""

    fork_requested: QtCore.Signal = QtCore.Signal(str, int)

    def __init__(
        self,
        engine: AgentEngine,
        agent: TaskAgent,
        update_list: Callable[[], None],
        parent: QtWidgets.QWidget | None = None,
        *,
        thread_pool: QtCore.QThreadPool | None = None,
        on_stop_ask: Callable[[str], None] | None = None,
    ) -> None:
        """初始化会话控件、绑定引擎与智能体并加载网关、常用模型和历史记录。"""
        super().__init__(parent)

        # 引擎、智能体与后台流式执行依赖
        self.engine: AgentEngine = engine
        self.agent: TaskAgent = agent
        self.worker: StreamWorker | None = None
        self.update_list: Callable[[], None] = update_list
        self.thread_pool: QtCore.QThreadPool = (
            thread_pool if thread_pool is not None else QtCore.QThreadPool.globalInstance()
        )
        self._on_stop_ask: Callable[[str], None] | None = on_stop_ask

        # 流式期间的延迟模型刷新标记与运行中工具队列
        self._pending_reload_models: bool = False
        self._running_tools: list[str] = []

        # 待发送附件列表
        self.pending_attachments: list[Attachment] = []

        self.init_ui()
        self.refresh_gateways()
        self.load_favorite_models()
        self.display_history()

    # --- 界面初始化 ---

    def init_ui(self) -> None:
        """构建历史消息视图、附件与输入区以及底部模型/操作工具栏。"""
        screen: QtGui.QScreen | None = QtWidgets.QApplication.primaryScreen()
        available_height: int = screen.availableGeometry().height() if screen else 900

        button_width: int = 80
        button_height: int = 50

        # 1. 消息输入框与附件选取/预览控件
        self.input_widget: AttachmentInputWidget = AttachmentInputWidget()
        self.input_widget.setMaximumHeight(available_height // 4)
        self.input_widget.setPlaceholderText("在这里输入消息，按下回车或者点击按钮发送")
        self.input_widget.setAcceptRichText(False)
        self.input_widget.installEventFilter(self)
        self.input_widget.attachment_paths_added.connect(self.add_attachment_paths)

        self.attach_button: QtWidgets.QPushButton = QtWidgets.QPushButton("+ 附件")
        self.attach_button.clicked.connect(self.select_attachments)
        self.attach_button.setFixedHeight(button_height)

        self.attachment_preview_widget: AttachmentPreviewWidget = AttachmentPreviewWidget()
        self.attachment_preview_widget.attachment_removed.connect(self.remove_attachment)

        # 2. 会话历史视图与工具执行提示条
        self.history_widget: HistoryWidget = HistoryWidget(profile_name=self.agent.profile.name)
        self.history_widget.fork_requested.connect(self._on_history_fork_requested)

        self.tool_label: QtWidgets.QLabel = QtWidgets.QLabel()
        self.tool_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.tool_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.tool_label.hide()

        # 3. 发送、停止、重发、删除与分叉操作按钮
        self.send_button: QtWidgets.QPushButton = QtWidgets.QPushButton("发送")
        self.send_button.clicked.connect(self.send_message)
        self.send_button.setFixedWidth(button_width)
        self.send_button.setFixedHeight(button_height)

        self.stop_button: QtWidgets.QPushButton = QtWidgets.QPushButton("停止")
        self.stop_button.clicked.connect(self.stop_stream)
        self.stop_button.setFixedWidth(button_width)
        self.stop_button.setFixedHeight(button_height)
        self.stop_button.setVisible(False)

        self.resend_button: QtWidgets.QPushButton = QtWidgets.QPushButton("重发")
        self.resend_button.clicked.connect(self.resend_round)
        self.resend_button.setFixedWidth(button_width)
        self.resend_button.setFixedHeight(button_height)
        self.resend_button.setEnabled(False)

        self.delete_button: QtWidgets.QPushButton = QtWidgets.QPushButton("删除")
        self.delete_button.clicked.connect(self.delete_round)
        self.delete_button.setFixedWidth(button_width)
        self.delete_button.setFixedHeight(button_height)
        self.delete_button.setEnabled(False)

        self.fork_button: QtWidgets.QPushButton = QtWidgets.QPushButton("分叉")
        self.fork_button.setToolTip("基于当前会话创建新的分支会话")
        self.fork_button.clicked.connect(self._on_fork_button_clicked)
        self.fork_button.setFixedWidth(button_width)
        self.fork_button.setFixedHeight(button_height)
        self.fork_button.setEnabled(False)

        # 4. 网关、模型与推理强度选择器
        self.gateway_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.gateway_combo.setToolTip("当前会话使用的 AI 服务网关")
        self.gateway_combo.setFixedWidth(130)
        self.gateway_combo.setFixedHeight(50)
        self.gateway_combo.currentTextChanged.connect(self.on_gateway_changed)

        self.model_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.model_combo.setFixedWidth(280)
        self.model_combo.setFixedHeight(50)
        self.model_combo.currentTextChanged.connect(self.on_model_changed)

        self.effort_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.effort_combo.setToolTip("会话级推理强度（默认继承智能体/网关配置）")
        self.effort_combo.setFixedWidth(100)
        self.effort_combo.setFixedHeight(50)
        self.effort_combo.currentIndexChanged.connect(self.on_effort_changed)

        # 5. 组装底部控制栏与整体垂直布局
        hbox = QtWidgets.QHBoxLayout()
        hbox.addWidget(self.attach_button)
        hbox.addStretch()
        hbox.addWidget(self.gateway_combo)
        hbox.addWidget(self.model_combo)
        hbox.addWidget(self.effort_combo)
        hbox.addWidget(self.fork_button)
        hbox.addWidget(self.delete_button)
        hbox.addWidget(self.resend_button)
        hbox.addWidget(self.stop_button)
        hbox.addWidget(self.send_button)

        composer_vbox = QtWidgets.QVBoxLayout()
        composer_vbox.setContentsMargins(0, 0, 0, 0)
        composer_vbox.setSpacing(8)
        composer_vbox.addWidget(self.tool_label)
        composer_vbox.addWidget(self.attachment_preview_widget)
        composer_vbox.addWidget(self.input_widget)
        composer_vbox.addLayout(hbox)

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.addWidget(self.history_widget)
        vbox.addLayout(composer_vbox)

    # --- 历史渲染、分叉与 Markdown 导出 ---

    def _safe_fork_prefix_len(self, prefix_len: int) -> int:
        """校验给定前缀长度是否为合法工具平衡分叉点；不合法时返回 0。"""
        try:
            validate_fork_prefix(self.agent.messages, prefix_len)
        except ValueError:
            return 0
        return prefix_len

    def _on_history_fork_requested(self, prefix_len: int) -> None:
        """转发消息气泡的「从此处分叉」请求（流式输出期间忽略）。"""
        if self.worker is not None:
            return
        self.fork_requested.emit(self.agent.id, prefix_len)

    def _on_fork_button_clicked(self) -> None:
        """转发工具栏按钮的当前会话分叉请求。"""
        if self.worker is not None:
            return
        self.fork_requested.emit(self.agent.id, 0)

    def display_history(self) -> None:
        """显示当前会话的聊天记录（单遍追踪工具配对平衡边界以标记合法分叉点）。"""
        self.history_widget.clear()

        assistant_content: str = ""
        assistant_thinking: str = ""
        assistant_input_tokens: int = 0
        assistant_output_tokens: int = 0
        last_type: str = ""
        pending_tool_ids: list[str] = []
        balanced_so_far: bool = bool(
            self.agent.messages and self.agent.messages[0].role is Role.SYSTEM
        )

        def _flush_assistant(prefix_len: int) -> None:
            nonlocal assistant_content, assistant_thinking
            nonlocal assistant_input_tokens, assistant_output_tokens, last_type
            if not assistant_content and not assistant_thinking:
                return
            # 仅当截至 prefix_len 历史工具调用与结果已完全配对闭合时，才允许在此气泡挂载分叉入口
            fork_len: int = prefix_len if (balanced_so_far and not pending_tool_ids) else 0
            self.history_widget.append_message(
                Role.ASSISTANT,
                assistant_content,
                assistant_thinking,
                None,
                assistant_input_tokens,
                assistant_output_tokens,
                fork_len,
            )
            assistant_content = ""
            assistant_thinking = ""
            assistant_input_tokens = 0
            assistant_output_tokens = 0
            last_type = ""

        # 单遍按轮次归并连续助手/工具消息，并同步追踪工具调用配对状态
        for idx, message in enumerate(self.agent.messages):
            if message.role is Role.SYSTEM:
                continue

            if message.role is Role.USER:
                if message.tool_results:
                    for tr in message.tool_results:
                        assistant_content += _tool_status(tr.name, success=not tr.is_error)
                        if tr.id in pending_tool_ids:
                            pending_tool_ids.remove(tr.id)
                        else:
                            balanced_so_far = False
                    if pending_tool_ids and (message.content or message.attachments):
                        balanced_so_far = False
                    if not message.content and not message.attachments:
                        continue
                elif pending_tool_ids:
                    balanced_so_far = False

                # 跳过 LENGTH 自动续写注入的内部提示消息，不在界面上显示为用户发言
                if is_continuation_message(message):
                    continue

                if message.content or message.attachments:
                    _flush_assistant(idx)
                    self.history_widget.append_message(
                        Role.USER,
                        message.content,
                        attachments=message.attachments,
                    )
            elif message.role is Role.ASSISTANT:
                if pending_tool_ids:
                    balanced_so_far = False

                if message.thinking:
                    if last_type and last_type != "thinking" and assistant_thinking:
                        assistant_thinking += "\n\n"
                    assistant_thinking += message.thinking
                    last_type = "thinking"

                if message.content:
                    assistant_content += message.content
                    last_type = "content"

                if message.tool_calls:
                    pending_tool_ids = [tc.id for tc in message.tool_calls]
                    last_type = "tool"

                assistant_input_tokens += message.usage.total_input_tokens
                assistant_output_tokens += message.usage.output_tokens

        _flush_assistant(len(self.agent.messages))
        self.update_buttons()

    def build_markdown_text(self) -> str:
        """生成会话的 Markdown 纯文本（包含用户附件摘要，不含思考与工具信息）。"""
        parts: list[str] = [f"# {self.agent.name}\n\n"]
        assistant_content: str = ""

        for message in self.agent.messages:
            if message.role is Role.SYSTEM:
                continue
            elif message.role is Role.USER:
                if is_continuation_message(message):
                    continue
                if message.content or message.attachments:
                    if assistant_content:
                        parts.append(f"## 助手\n\n{assistant_content}\n\n")
                        assistant_content = ""
                    body_parts: list[str] = []
                    if message.content:
                        body_parts.append(message.content)
                    if message.attachments:
                        attachment_lines: str = "\n".join(
                            f"- {format_attachment_text(attachment)}"
                            for attachment in message.attachments
                        )
                        body_parts.append(f"附件:\n{attachment_lines}")
                    user_body: str = "\n\n".join(body_parts)
                    parts.append(f"## 用户\n\n{user_body}\n\n")
                else:
                    continue
            elif message.role is Role.ASSISTANT:
                if message.content:
                    assistant_content += message.content

        if assistant_content:
            parts.append(f"## 助手\n\n{assistant_content}\n\n")

        return "".join(parts).rstrip() + "\n"

    # --- 消息发送、中止与轮次操作 ---

    def send_message(self) -> None:
        """校验前置配置并启动后台 StreamWorker 发送当前输入与附件。"""
        if self.worker is not None:
            return

        # 仅当未保存 gateway_type 且当前网关未就绪时提醒配置 AI 服务
        gateway_name: str | None = self.agent.gateway_name or None
        if not get_setting("gateway_type") and not gateway_name and not self.engine.list_models():
            QtWidgets.QMessageBox.warning(
                self,
                "AI服务未配置",
                "请先在【菜单栏-功能-AI服务配置】配置AI服务"
            )
            return

        model: str = self.model_combo.currentText()
        if not model:
            QtWidgets.QMessageBox.warning(
                self,
                "模型未选择",
                "请先在【菜单栏-功能-模型浏览器】配置常用模型"
            )
            return

        text: str = self.input_widget.toPlainText().strip()
        attachments: list[Attachment] = list(self.pending_attachments)
        if not text and not attachments:
            return
        self.input_widget.clear()

        # 将用户输入添加到UI历史
        self.history_widget.append_message(Role.USER, text, attachments=attachments)
        self.clear_attachments()
        self.history_widget.start_stream()

        # 跨线程生命周期契约：连接 9 路 Queued 信号接收正文/思考/工具/告警/错误；
        # Worker 收尾固定按 usage -> 可选 title -> finished 发射，由 on_stream_finished 统一解锁界面并清空 self.worker
        worker: StreamWorker = StreamWorker(self.agent, text, attachments)
        worker.signals.content.connect(self.on_stream_content)
        worker.signals.thinking.connect(self.on_stream_thinking)
        worker.signals.usage.connect(self.on_stream_usage)
        worker.signals.finished.connect(self.on_stream_finished)
        worker.signals.error.connect(self.on_stream_error)
        worker.signals.title.connect(self.on_title_generated)
        worker.signals.tool_start.connect(self.on_tool_start)
        worker.signals.tool_end.connect(self.on_tool_end)
        worker.signals.warning.connect(self.on_warning)

        self.worker = worker
        self.send_button.setVisible(False)
        self.stop_button.setVisible(True)
        self.update_buttons()
        self.thread_pool.start(worker)

    def stop_stream(self) -> None:
        """先置位 Worker 与 Agent 的中止信号，再唤醒并关闭该会话挂起的交互提问弹窗。"""
        if self.worker:
            self.worker.stop()
        if self._on_stop_ask is not None:
            self._on_stop_ask(self.agent.id)

    def cleanup(self) -> None:
        """释放控件内定时器等非线程资源。"""
        self.history_widget.cleanup()

    def delete_round(self) -> None:
        """删除最后一轮对话并重绘历史。"""
        self.agent.delete_round()
        self.display_history()

    def resend_round(self) -> None:
        """撤回最后一轮对话并将原输入与附件回填至编辑区。"""
        prompt, attachments = self.agent.pop_round()

        self.input_widget.setText(prompt)
        self.pending_attachments = list(attachments)
        self.refresh_attachment_preview()

        self.display_history()

    def update_buttons(self) -> None:
        """按当前流式状态与历史内容同步功能按钮和下拉框可用状态。"""
        running: bool = self.worker is not None
        enabled: bool = (not running) and bool(self.agent.round_prompt or self.agent.round_attachments)
        self.resend_button.setEnabled(enabled)
        self.delete_button.setEnabled(enabled)
        self.fork_button.setEnabled(
            (not running) and len(self.agent.messages) > 1
        )
        self.gateway_combo.setEnabled(not running and self.gateway_combo.count() > 1)
        self.model_combo.setEnabled(not running)
        self.effort_combo.setEnabled(not running)

    # --- 附件管理与键盘输入事件 ---

    def select_attachments(self) -> None:
        """弹出文件对话框选择待发送附件。"""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "选择附件",
            "",
            "Images (*.png *.jpg *.jpeg *.gif *.webp *.bmp);;All files (*)",
        )
        if not paths:
            return

        self.add_attachment_paths(paths)

    def add_attachment_paths(self, paths: list[str]) -> None:
        """将本地路径列表去重并转换为附件加入待发送列表。"""
        existing_paths: set[str] = {
            attachment.path
            for attachment in self.pending_attachments
            if attachment.path
        }
        for path in paths:
            if path in existing_paths:
                continue

            mime: str = mimetypes.guess_type(path)[0] or ""
            kind: AttachmentKind = (
                AttachmentKind.IMAGE if mime.startswith("image/") else AttachmentKind.FILE
            )
            self.pending_attachments.append(Attachment(
                kind=kind,
                name=Path(path).name,
                mime=mime,
                path=path,
            ))
            existing_paths.add(path)

        self.refresh_attachment_preview()

    def clear_attachments(self) -> None:
        """清空待发送附件并隐藏预览区。"""
        self.pending_attachments.clear()
        self.refresh_attachment_preview()

    def remove_attachment(self, index: int) -> None:
        """按索引移除单个待发送附件。"""
        if index < 0 or index >= len(self.pending_attachments):
            return

        del self.pending_attachments[index]
        self.refresh_attachment_preview()

    def refresh_attachment_preview(self) -> None:
        """刷新附件预览区卡片与按钮提示文案。"""
        self.attachment_preview_widget.set_attachments(self.pending_attachments)
        attachment_count: int = len(self.pending_attachments)
        if attachment_count:
            self.attach_button.setToolTip(f"已添加 {attachment_count} 个附件")
        else:
            self.attach_button.setToolTip("添加图片或文件")

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """拦截输入框回车键以触发发送（Shift+Enter 保留换行，流式运行中不触发）。"""
        if obj is self.input_widget and event.type() == QtCore.QEvent.Type.KeyPress:
            # 将 QEvent 转换为 QKeyEvent
            key_event: QtGui.QKeyEvent = cast(QtGui.QKeyEvent, event)
            if (
                key_event.key() in [QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter]
                and not key_event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier
                and self.worker is None
            ):
                self.send_message()
                return True
        return super().eventFilter(obj, event)

    # --- 流式回调与工具状态展示 ---

    def on_stream_content(self, content: str) -> None:
        """处理数据流返回的 content 数据块。"""
        self.history_widget.update_content(content)

    def on_stream_thinking(self, thinking_delta: str) -> None:
        """处理数据流返回的 thinking 数据块。"""
        self.history_widget.update_thinking(thinking_delta)

    def on_stream_usage(self, input_tokens: int, output_tokens: int) -> None:
        """处理数据流返回的 Token 使用量。"""
        self.history_widget.update_usage(input_tokens, output_tokens)

    def on_stream_finished(self) -> None:
        """处理数据流结束事件（统一收口流式控件状态、可分叉前缀与延迟模型列表刷新）。"""
        self.worker = None

        # 中止时若仍有未闭合工具，或两批工具之间中止补写了错误结果但无对应界面信号，整页重绘以对齐持久化历史；
        # 正常收尾则直接定稿当前流式消息气泡，并按工具配对平衡边界决定是否显示分叉入口
        if self._running_tools or (self.agent.aborted and self.agent.messages and self.agent.messages[-1].tool_results):
            self._running_tools.clear()
            self.tool_label.hide()
            self.display_history()
        else:
            prefix_len: int = self._safe_fork_prefix_len(len(self.agent.messages))
            self.history_widget.finish_stream(fork_prefix_len=prefix_len)
        self.update_buttons()

        self.send_button.setVisible(True)
        self.stop_button.setVisible(False)

        # 流式期间被暂缓的常用模型列表刷新，在释放 worker 后再执行
        if self._pending_reload_models:
            self._pending_reload_models = False
            self.load_favorite_models()

    def on_stream_error(self, error_msg: str) -> None:
        """处理数据流错误事件（流收尾由随后的 finished 信号统一处理）。"""
        dialog = ErrorDialog("流式请求失败：", error_msg, self)
        dialog.exec()

    def _update_tool_label(self) -> None:
        """根据运行中工具列表刷新顶部工具提示条文案与显隐状态。"""
        self.tool_label.setText("正在执行 " + "、".join(self._running_tools))
        self.tool_label.setVisible(bool(self._running_tools))

    def on_tool_start(self, tool_name: str) -> None:
        """显示当前正在执行的工具。"""
        self._running_tools.append(tool_name)
        self._update_tool_label()

    def on_tool_end(self, tool_name: str, success: bool) -> None:
        """只展示工具名称与执行状态，不展示工具结果正文。"""
        # 并行调用可能同名，每次完成只移除其中一项以保留其余仍在运行的调用
        self._running_tools.remove(tool_name)
        self._update_tool_label()
        self.history_widget.update_content(_tool_status(tool_name, success=success))

    def on_warning(self, message: str) -> None:
        """处理系统警告事件并追加至当前回复视图。"""
        self.history_widget.update_content(f"\n[警告: {message}]\n")

    def on_title_generated(self, title: str) -> None:
        """处理首轮自动标题生成完成事件并刷新会话列表。"""
        self.agent.rename(title)

        # 通知主窗口更新列表
        self.update_list()

    # --- 网关、模型与推理强度选择 ---

    def refresh_gateways(self) -> None:
        """刷新可选 AI 服务网关下拉框并同步当前会话绑定网关。"""
        gateways: list[str] = self.engine.list_gateways()
        target: str = self.agent.gateway_name or self.engine.default_gateway_name

        self.gateway_combo.blockSignals(True)
        self.gateway_combo.clear()
        self.gateway_combo.addItems(gateways)
        if target in gateways:
            self.gateway_combo.setCurrentText(target)
        elif target:
            self.gateway_combo.addItem(target)
            self.gateway_combo.setCurrentText(target)
        elif gateways:
            self.gateway_combo.setCurrentIndex(0)
        self.gateway_combo.setEnabled(self.worker is None and self.gateway_combo.count() > 1)
        self.gateway_combo.blockSignals(False)

    def on_gateway_changed(self, gateway_name: str) -> None:
        """切换当前会话绑定的网关，并刷新该网关可用模型与推理强度选项。"""
        if not gateway_name:
            return
        effective_target: str | None = (
            None if gateway_name == self.engine.default_gateway_name else gateway_name
        )
        try:
            self.agent.set_gateway(effective_target)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "切换网关失败", str(exc))
            self.refresh_gateways()
            return

        self.load_favorite_models()

    def on_model_changed(self, model: str) -> None:
        """处理模型变更并刷新推理强度档位。"""
        if model:
            self.agent.set_model(model)
        self.refresh_reasoning_efforts()

    def on_effort_changed(self, index: int) -> None:
        """处理会话级推理强度切换并持久化。"""
        if index < 0:
            return
        value: str | None = self.effort_combo.itemData(index, QtCore.Qt.ItemDataRole.UserRole)
        self.agent.set_reasoning_effort(value)

    def _resolve_model_efforts(self, model_id: str) -> list[str]:
        """解析目标模型支持的推理强度档位列表。"""
        gateway_name: str | None = self.agent.gateway_name or None
        if model_id:
            try:
                for info in self.engine.list_models(gateway_name):
                    if info.id == model_id and info.reasoning_efforts:
                        return list(info.reasoning_efforts)
            except Exception:
                pass
            static_info: ModelInfo | None = get_model_info(model_id)
            if static_info is not None and static_info.reasoning_efforts:
                return list(static_info.reasoning_efforts)
        return list(_DEFAULT_EFFORT_CHOICES)

    def refresh_reasoning_efforts(self) -> None:
        """按当前模型能力刷新会话级推理强度下拉框。"""
        efforts: list[str] = self._resolve_model_efforts(self.model_combo.currentText())
        current_effort: str | None = self.agent.session.reasoning_effort
        if current_effort and current_effort not in efforts:
            efforts.append(current_effort)

        self.effort_combo.blockSignals(True)
        self.effort_combo.clear()
        self.effort_combo.addItem("默认", None)
        for level in efforts:
            self.effort_combo.addItem(level, level)

        selected_idx: int = 0
        if current_effort:
            found: int = self.effort_combo.findData(current_effort, QtCore.Qt.ItemDataRole.UserRole)
            if found >= 0:
                selected_idx = found
        self.effort_combo.setCurrentIndex(selected_idx)
        self.effort_combo.blockSignals(False)

    def load_favorite_models(self) -> None:
        """按当前会话网关加载可用常用模型并同步推理档位（流式运行中延迟至结束后刷新）。"""
        # 流式运行期间仅记脏标记，待 on_stream_finished 再刷新，避免运行中改动会话模型绑定
        if self.worker is not None:
            self._pending_reload_models = True
            return

        current_text: str = self.model_combo.currentText()
        gateway_name: str | None = self.agent.gateway_name or None

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        favorite_models: list[str] = load_favorite_models()

        try:
            available_ids: set[str] = {m.id for m in self.engine.list_models(gateway_name)}
        except Exception:
            available_ids = set()
        favorite_models = [m for m in favorite_models if m in available_ids]

        self.model_combo.addItems(favorite_models)

        if current_text in favorite_models:
            self.model_combo.setCurrentText(current_text)
        elif self.agent.model in favorite_models:
            self.model_combo.setCurrentText(self.agent.model)
        elif favorite_models:
            self.model_combo.setCurrentIndex(0)

        self.model_combo.blockSignals(False)

        if self.model_combo.currentText() != self.agent.model:
            self.on_model_changed(self.model_combo.currentText())
        else:
            self.refresh_reasoning_efforts()


# --- 分区 4：错误提示与各类管理对话框 ---


class ErrorDialog(QtWidgets.QDialog):
    """可滚动、可复制的错误信息对话框。"""

    def __init__(
        self,
        title: str,
        message: str,
        parent: QtWidgets.QWidget | None = None
    ) -> None:
        """初始化错误信息展示与一键复制对话框。"""
        super().__init__(parent)

        self.message: str = message

        self.setWindowTitle("错误")
        self.setMinimumSize(800, 600)

        layout = QtWidgets.QVBoxLayout(self)

        # 标题标签
        label = QtWidgets.QLabel(title)
        layout.addWidget(label)

        # 可滚动、可复制的文本框
        text_edit = QtWidgets.QPlainTextEdit()
        text_edit.setPlainText(message)
        text_edit.setReadOnly(True)
        layout.addWidget(text_edit)

        # 按钮区域
        button_layout = QtWidgets.QHBoxLayout()

        copy_button = QtWidgets.QPushButton("复制")
        copy_button.clicked.connect(self.copy_message)
        button_layout.addWidget(copy_button)

        close_button = QtWidgets.QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        button_layout.addWidget(close_button)

        layout.addLayout(button_layout)

    def copy_message(self) -> None:
        """复制错误信息到剪贴板。"""
        QtWidgets.QApplication.clipboard().setText(self.message)


class ProfileDialog(QtWidgets.QDialog):
    """智能体管理界面。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化智能体配置管理对话框。"""
        super().__init__(parent)

        self.engine: AgentEngine = engine
        self.profiles: dict[str, Profile] = {}

        self.init_ui()
        self.load_profiles()

    def init_ui(self) -> None:
        """初始化三栏表单与工具树布局。"""
        self.setWindowTitle("智能体配置")
        self.setMinimumSize(1000, 600)

        # 左侧列表
        self.profile_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        self.profile_list.itemClicked.connect(self.on_profile_selected)

        # 右侧表单
        self.name_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        self.name_line.setPlaceholderText("为此配置起个名字，例如：代码助手、翻译助理")

        self.prompt_text: QtWidgets.QTextEdit = QtWidgets.QTextEdit()
        self.prompt_text.setPlaceholderText("定义智能体的角色、目标与行为规范（System Prompt）")

        # 温度
        self.temperature_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        temperature_validator: QtGui.QDoubleValidator = QtGui.QDoubleValidator(0.0, 2.0, 1)
        temperature_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.temperature_line.setValidator(temperature_validator)
        self.temperature_line.setPlaceholderText("可选，范围 0.0 ~ 2.0，值越高回复越随机，通常建议 1.0")

        # 最大Token数
        self.tokens_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        max_tokens_validator: QtGui.QIntValidator = QtGui.QIntValidator(1, 10_000_000)
        self.tokens_line.setValidator(max_tokens_validator)
        self.tokens_line.setPlaceholderText("可选，限制单次回复的最大 Token 数量，请输入正整数")

        self.iterations_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.iterations_spin.setRange(1, 1000)
        self.iterations_spin.setSingleStep(1)
        self.iterations_spin.setValue(200)
        self.iterations_spin.setToolTip("智能体连续调用工具的最大轮数，建议保持默认值")

        self.compaction_threshold_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit()
        compaction_threshold_validator: QtGui.QIntValidator = QtGui.QIntValidator(0, 10_000_000)
        self.compaction_threshold_line.setValidator(compaction_threshold_validator)
        self.compaction_threshold_line.setPlaceholderText("可选，按最近一次请求的输入 token 触发会话压缩，0 表示关闭")

        self.compaction_turns_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.compaction_turns_spin.setRange(1, 50)
        self.compaction_turns_spin.setSingleStep(1)
        self.compaction_turns_spin.setValue(3)
        self.compaction_turns_spin.setToolTip("压缩后保留最近多少轮完整对话")

        # 技能开关
        self.skills_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("允许调用")
        self.skills_check.setToolTip("启用后，智能体可调用 skills/ 目录下的技能脚本")

        # 工具列表
        self.tool_tree: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tool_tree.setHeaderHidden(True)
        self.populate_tree()

        # 中间区域表单
        settings_form: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
        settings_form.addRow("名称", self.name_line)
        settings_form.addRow("提示", self.prompt_text)
        settings_form.addRow("温度", self.temperature_line)
        settings_form.addRow("Token", self.tokens_line)
        settings_form.addRow("迭代", self.iterations_spin)
        settings_form.addRow("压缩阈值", self.compaction_threshold_line)
        settings_form.addRow("保留轮数", self.compaction_turns_spin)
        settings_form.addRow("技能", self.skills_check)

        middle_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        middle_widget.setLayout(settings_form)

        # 三栏分割器
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.profile_list)
        splitter.addWidget(middle_widget)
        splitter.addWidget(self.tool_tree)
        splitter.setSizes([200, 500, 300])

        # 底部按钮
        self.add_button: QtWidgets.QPushButton = QtWidgets.QPushButton("新建")
        self.add_button.clicked.connect(self.new_profile)

        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存")
        self.save_button.clicked.connect(self.save_profile)

        self.delete_button: QtWidgets.QPushButton = QtWidgets.QPushButton("删除")
        self.delete_button.clicked.connect(self.delete_profile)

        buttons_hbox = QtWidgets.QHBoxLayout()
        buttons_hbox.addStretch()
        buttons_hbox.addWidget(self.add_button)
        buttons_hbox.addWidget(self.save_button)
        buttons_hbox.addWidget(self.delete_button)

        # 主布局
        main_vbox = QtWidgets.QVBoxLayout()
        main_vbox.addWidget(splitter)
        main_vbox.addLayout(buttons_hbox)
        self.setLayout(main_vbox)

    def load_profiles(self) -> None:
        """从引擎刷新智能体配置列表。"""
        self.profile_list.clear()

        self.profiles = {p.name: p for p in self.engine.get_all_profiles()}

        for profile in self.profiles.values():
            item: QtWidgets.QListWidgetItem = QtWidgets.QListWidgetItem(profile.name, self.profile_list)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, profile.name)

    def populate_tree(self) -> None:
        """填充本地工具（扁平展示）与 MCP 工具（按服务分组）勾选树。"""
        self.tool_tree.clear()

        group_flags = (
            QtCore.Qt.ItemFlag.ItemIsUserCheckable
            | QtCore.Qt.ItemFlag.ItemIsAutoTristate
        )

        def _make_group_item(
            parent: QtWidgets.QTreeWidget | QtWidgets.QTreeWidgetItem,
            label: str,
        ) -> QtWidgets.QTreeWidgetItem:
            group_item = QtWidgets.QTreeWidgetItem(parent, [label])
            group_item.setFlags(group_item.flags() | group_flags)
            group_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            return group_item

        def _make_tool_item(
            parent: QtWidgets.QTreeWidgetItem,
            tool_name: str,
        ) -> None:
            tool_item = QtWidgets.QTreeWidgetItem(parent, [tool_name])
            tool_item.setFlags(tool_item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            tool_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            tool_item.setData(0, QtCore.Qt.ItemDataRole.UserRole, tool_name)

        # 本地工具：扁平展示完整注册名，保留分类根节点全选/三态能力
        local_tools: dict[str, ToolSchema] = self.engine.get_local_schemas()
        if local_tools:
            local_root = _make_group_item(self.tool_tree, "本地工具")
            for schema in sort_local_tool_schemas(local_tools):
                _make_tool_item(local_root, schema.name)

        # MCP 工具：按服务分组，保留服务节点全选/三态能力
        mcp_tools: dict[str, ToolSchema] = self.engine.get_mcp_schemas()
        if mcp_tools:
            mcp_root = QtWidgets.QTreeWidgetItem(self.tool_tree, ["MCP工具"])
            for server, server_entries in group_mcp_tool_schemas(mcp_tools):
                server_item = _make_group_item(mcp_root, server)
                for _, schema in server_entries:
                    _make_tool_item(server_item, schema.name)

        self.tool_tree.expandAll()

    def new_profile(self) -> None:
        """清空表单并复位工具勾选树以新建智能体配置。"""
        self.profile_list.clearSelection()

        self.name_line.setReadOnly(False)
        self.name_line.clear()
        self.prompt_text.clear()

        self.temperature_line.clear()
        self.tokens_line.clear()
        self.iterations_spin.setValue(200)
        self.compaction_threshold_line.clear()
        self.compaction_turns_spin.setValue(3)
        self.skills_check.setChecked(False)

        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            item = iterator.value()
            item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            iterator += 1

        self.name_line.setFocus()

    def save_profile(self) -> None:
        """校验表单并新增或更新智能体配置。"""
        name: str = self.name_line.text()
        if not name:
            QtWidgets.QMessageBox.warning(self, "错误", "名称不能为空！")
            return

        if is_builtin_profile(self.profiles.get(name)):
            QtWidgets.QMessageBox.warning(self, "错误", "内置智能体配置不能修改！")
            return

        prompt: str = self.prompt_text.toPlainText()
        if not prompt:
            QtWidgets.QMessageBox.warning(self, "错误", "系统提示词不能为空！")
            return

        # 解析表单参数并收集已勾选的叶子工具项
        temp_text: str = self.temperature_line.text()
        max_tokens_text: str = self.tokens_line.text()
        compaction_threshold_text: str = self.compaction_threshold_line.text()

        selected_tools: list[str] = []
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            item: QtWidgets.QTreeWidgetItem = iterator.value()
            if item.checkState(0) == QtCore.Qt.CheckState.Checked:
                tool_name: str = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
                if tool_name:
                    selected_tools.append(tool_name)
            iterator += 1

        profile_fields: dict[str, Any] = {
            "prompt": prompt,
            "tools": selected_tools,
            "use_skills": self.skills_check.isChecked(),
            "temperature": float(temp_text) if temp_text else None,
            "max_tokens": int(max_tokens_text) if max_tokens_text else None,
            "max_iterations": self.iterations_spin.value(),
            "compaction_threshold": (
                int(compaction_threshold_text) if compaction_threshold_text else 0
            ),
            "compaction_turns": self.compaction_turns_spin.value(),
        }

        # 更新已有配置时使用 model_copy 保留表单未暴露的扩展字段，避免被覆盖丢失
        if name in self.profiles:
            updated: Profile = self.profiles[name].model_copy(
                update=profile_fields,
                deep=True,
            )
            self.engine.update_profile(updated)
        else:
            self.engine.add_profile(Profile(name=name, **profile_fields))

        self.load_profiles()
        QtWidgets.QMessageBox.information(
            self,
            "成功",
            f"{name} 智能体配置已保存！",
            QtWidgets.QMessageBox.StandardButton.Ok,
        )

    def delete_profile(self) -> None:
        """删除智能体配置（拦截内置预设，并校验自定义配置的会话引用）。"""
        item: QtWidgets.QListWidgetItem | None = self.profile_list.currentItem()
        if not item:
            return

        profile_name: str = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if is_builtin_profile(self.profiles.get(profile_name)):
            QtWidgets.QMessageBox.warning(self, "错误", "内置智能体配置不能删除！")
            return

        # 删除内置同名磁盘覆盖会自动回退内置预设，不影响既有会话；仅自定义配置校验引用
        if profile_name not in BUILTIN_PROFILE_NAMES:
            dependent_agents: list[str] = [
                meta.name for meta in self.engine.list_session_metas() if meta.profile == profile_name
            ]
            if dependent_agents:
                msg: str = "无法删除，以下智能体正在使用该配置: \n" + "\n".join(dependent_agents)
                QtWidgets.QMessageBox.warning(self, "删除失败", msg)
                return

        reply: QtWidgets.QMessageBox.StandardButton = QtWidgets.QMessageBox.question(
            self,
            "删除配置",
            "确定要删除该智能体配置吗？",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        self.engine.delete_profile(profile_name)
        self.load_profiles()
        self.new_profile()

    def on_profile_selected(self, item: QtWidgets.QListWidgetItem) -> None:
        """将选中的智能体配置内容回填至表单与工具树。"""
        self.name_line.setReadOnly(True)

        profile_name: str = item.data(QtCore.Qt.ItemDataRole.UserRole)
        profile: Profile = self.profiles[profile_name]

        self.name_line.setText(profile.name)
        self.prompt_text.setPlainText(profile.prompt)

        if profile.temperature is not None:
            self.temperature_line.setText(str(profile.temperature))
        else:
            self.temperature_line.clear()

        if profile.max_tokens is not None:
            self.tokens_line.setText(str(profile.max_tokens))
        else:
            self.tokens_line.clear()

        self.iterations_spin.setValue(profile.max_iterations)
        self.compaction_threshold_line.setText(str(profile.compaction_threshold))
        self.compaction_turns_spin.setValue(profile.compaction_turns)
        self.skills_check.setChecked(profile.use_skills)

        # 只操作叶子节点（工具项），让AutoTristate自动更新父节点
        iterator = QtWidgets.QTreeWidgetItemIterator(self.tool_tree)
        while iterator.value():
            tool_item: QtWidgets.QTreeWidgetItem = iterator.value()
            tool_name = tool_item.data(0, QtCore.Qt.ItemDataRole.UserRole)

            # 只处理有UserRole数据的叶子节点（工具项）
            if tool_name:
                if tool_name in profile.tools:
                    tool_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
                else:
                    tool_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

            iterator += 1


class ToolDialog(QtWidgets.QDialog):
    """显示可用工具与 JSON Schema 详情的浏览器对话框。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化工具浏览器对话框。"""
        super().__init__(parent)

        self._engine: AgentEngine = engine

        self.init_ui()

    def init_ui(self) -> None:
        """构建左侧工具分类树与右侧 JSON Schema 详情区布局。"""
        self.setWindowTitle("工具浏览器")
        self.setMinimumSize(800, 600)

        # 左侧树
        headers: list[str] = ["分类", "服务", "工具"]
        self.tree_widget: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree_widget.setColumnCount(len(headers))
        self.tree_widget.setHeaderLabels(headers)
        self.tree_widget.itemClicked.connect(self.on_item_clicked)
        self.tree_widget.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree_widget.customContextMenuRequested.connect(self.show_context_menu)

        # 右侧详情
        self.detail_widget: QtWidgets.QTextEdit = QtWidgets.QTextEdit()
        self.detail_widget.setReadOnly(True)

        # 分割器
        splitter: QtWidgets.QSplitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(self.tree_widget)
        splitter.addWidget(self.detail_widget)
        splitter.setSizes([250, 550])

        # 主布局
        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addWidget(splitter)
        self.setLayout(vbox)

        # 加载数据
        self.populate_tree()

    def populate_tree(self) -> None:
        """填充本地工具与按服务分组的 MCP 工具浏览树。"""
        self.tree_widget.clear()

        # 添加本地工具（直接展示完整扁平工具名）
        local_tools: dict[str, ToolSchema] = self._engine.get_local_schemas()
        if local_tools:
            local_root: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                self.tree_widget,
                ["本地工具", "", ""]
            )

            for schema in sort_local_tool_schemas(local_tools):
                item: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                    local_root,
                    ["", "", schema.name]
                )
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, schema)

            self.tree_widget.expandItem(local_root)

        # 添加MCP工具（按服务分组）
        mcp_tools: dict[str, ToolSchema] = self._engine.get_mcp_schemas()
        if mcp_tools:
            mcp_root: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                self.tree_widget,
                ["MCP工具", "", ""]
            )

            for server, server_entries in group_mcp_tool_schemas(mcp_tools):
                server_item: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                    mcp_root,
                    ["", server, ""]
                )
                for display_name, schema in server_entries:
                    item = QtWidgets.QTreeWidgetItem(
                        server_item,
                        ["", "", display_name]
                    )
                    item.setData(0, QtCore.Qt.ItemDataRole.UserRole, schema)

            self.tree_widget.expandItem(mcp_root)

        for i in range(self.tree_widget.columnCount()):
            self.tree_widget.resizeColumnToContents(i)

    def on_item_clicked(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        """响应树节点点击并在右侧展示对应工具的名称、描述与参数 Schema。"""
        schema: ToolSchema | None = item.data(0, QtCore.Qt.ItemDataRole.UserRole)

        if schema:
            text: str = (
                f"[名称]\n{schema.name}\n\n"
                f"[描述]\n{schema.description}\n\n"
                f"[参数]\n{json.dumps(schema.parameters, indent=4, ensure_ascii=False)}"
            )
            self.detail_widget.setText(text)

    def show_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示工具树的展开/折叠右键菜单。"""
        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        expand_action: QtGui.QAction = menu.addAction("全部展开")
        expand_action.triggered.connect(self.tree_widget.expandAll)

        collapse_action: QtGui.QAction = menu.addAction("全部折叠")
        collapse_action.triggered.connect(self.tree_widget.collapseAll)

        menu.exec(self.tree_widget.viewport().mapToGlobal(pos))


class ModelDialog(QtWidgets.QDialog):
    """按网关浏览全部可用模型并维护常用模型排序的对话框。"""

    def __init__(self, engine: AgentEngine, parent: QtWidgets.QWidget | None = None) -> None:
        """初始化模型浏览器对话框并绑定引擎实例。"""
        super().__init__(parent)

        self._engine: AgentEngine = engine

        self.init_ui()

    def init_ui(self) -> None:
        """构建网关切换栏、左侧全量模型树与右侧常用模型排序列表布局。"""
        self.setWindowTitle("模型浏览器")
        self.setMinimumSize(800, 600)

        # 左侧所有模型树
        headers: list[str] = ["厂商", "模型"]
        self.tree_widget: QtWidgets.QTreeWidget = QtWidgets.QTreeWidget()
        self.tree_widget.setColumnCount(len(headers))
        self.tree_widget.setHeaderLabels(headers)
        self.tree_widget.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree_widget.customContextMenuRequested.connect(self.show_context_menu)
        self.tree_widget.itemDoubleClicked.connect(self.add_model)

        # 右侧常用模型列表
        self.favorite_list: QtWidgets.QListWidget = QtWidgets.QListWidget()
        self.favorite_list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.favorite_list.customContextMenuRequested.connect(self.show_favorite_context_menu)

        # 中间按钮
        add_button: QtWidgets.QPushButton = QtWidgets.QPushButton(">")
        add_button.clicked.connect(self.add_model)
        add_button.setFixedWidth(40)

        remove_button: QtWidgets.QPushButton = QtWidgets.QPushButton("<")
        remove_button.clicked.connect(self.remove_model)
        remove_button.setFixedWidth(40)

        up_button: QtWidgets.QPushButton = QtWidgets.QPushButton("↑")
        up_button.clicked.connect(self.move_model_up)
        up_button.setFixedWidth(40)

        down_button: QtWidgets.QPushButton = QtWidgets.QPushButton("↓")
        down_button.clicked.connect(self.move_model_down)
        down_button.setFixedWidth(40)

        button_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        button_vbox.addStretch()
        button_vbox.addWidget(add_button)
        button_vbox.addWidget(remove_button)
        button_vbox.addSpacing(20)
        button_vbox.addWidget(up_button)
        button_vbox.addWidget(down_button)
        button_vbox.addStretch()

        # 分割器
        splitter: QtWidgets.QSplitter = QtWidgets.QSplitter()
        splitter.addWidget(self.tree_widget)

        button_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        button_widget.setLayout(button_vbox)
        button_widget.setFixedWidth(60)
        splitter.addWidget(button_widget)

        splitter.addWidget(self.favorite_list)
        splitter.setSizes([350, 50, 400])
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 4)

        # 底部按钮
        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存")
        self.save_button.clicked.connect(self.save_settings)

        buttons_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        buttons_hbox.addStretch()
        buttons_hbox.addWidget(self.save_button)

        # 顶部网关切换栏（支持多 Gateway 注册表按网关浏览模型）
        self.gateway_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.gateway_combo.addItems(self._engine.list_gateways())
        self.gateway_combo.currentTextChanged.connect(self.populate_models)

        gw_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        gw_hbox.addWidget(QtWidgets.QLabel("AI服务"))
        gw_hbox.addWidget(self.gateway_combo)
        gw_hbox.addStretch()

        # 主布局
        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout(self)
        vbox.addLayout(gw_hbox)
        vbox.addWidget(splitter)
        vbox.addLayout(buttons_hbox)

        self.populate_models()
        self.load_settings()

    def populate_models(self, _gateway_name: str = "") -> None:
        """按当前选中网关填充全量模型分类树。"""
        gateway_name: str | None = self.gateway_combo.currentText() or None
        by_provider: dict[str, list[ModelInfo]] = defaultdict(list)
        for info in self._engine.list_models(gateway_name):
            key: str = info.provider or "其他"
            by_provider[key].append(info)

        self.tree_widget.clear()
        for provider, infos in sorted(by_provider.items()):
            vendor_item: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                self.tree_widget,
                [provider, ""]
            )
            for info in sorted(infos, key=lambda x: x.name or x.id):
                display: str = info.name or info.id
                item: QtWidgets.QTreeWidgetItem = QtWidgets.QTreeWidgetItem(
                    vendor_item, ["", display]
                )
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, info.id)

        self.tree_widget.expandAll()

        for i in range(self.tree_widget.columnCount()):
            self.tree_widget.resizeColumnToContents(i)

    def load_settings(self) -> None:
        """加载已保存的常用模型列表。"""
        self.favorite_list.clear()
        favorite_models: list[str] = load_favorite_models()
        self.favorite_list.addItems(favorite_models)

    def save_settings(self) -> None:
        """持久化常用模型列表并关闭对话框。"""
        models: list[str] = []
        for i in range(self.favorite_list.count()):
            item: QtWidgets.QListWidgetItem = self.favorite_list.item(i)
            models.append(item.text())

        save_favorite_models(models)
        QtWidgets.QMessageBox.information(self, "成功", "常用模型配置已保存！", QtWidgets.QMessageBox.StandardButton.Ok)

        self.close()

    def add_model(self) -> None:
        """将左侧当前选中的模型添加到右侧常用列表。"""
        item: QtWidgets.QTreeWidgetItem = self.tree_widget.currentItem()
        if not item:
            return

        model_name: str | None = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not model_name:
            return

        current_models: list[str] = [
            self.favorite_list.item(i).text()
            for i in range(self.favorite_list.count())
        ]
        if model_name not in current_models:
            self.favorite_list.addItem(model_name)

    def remove_model(self) -> None:
        """从常用列表中移除当前选中模型。"""
        item: QtWidgets.QListWidgetItem = self.favorite_list.currentItem()
        if item:
            row: int = self.favorite_list.row(item)
            self.favorite_list.takeItem(row)

    def move_model_up(self) -> None:
        """将当前选中的常用模型上移一位。"""
        current_row: int = self.favorite_list.currentRow()
        if current_row > 0:
            item: QtWidgets.QListWidgetItem = self.favorite_list.takeItem(current_row)
            self.favorite_list.insertItem(current_row - 1, item)
            self.favorite_list.setCurrentRow(current_row - 1)

    def move_model_down(self) -> None:
        """将当前选中的常用模型下移一位。"""
        current_row: int = self.favorite_list.currentRow()
        if 0 <= current_row < self.favorite_list.count() - 1:
            item: QtWidgets.QListWidgetItem = self.favorite_list.takeItem(current_row)
            self.favorite_list.insertItem(current_row + 1, item)
            self.favorite_list.setCurrentRow(current_row + 1)

    def show_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示全量模型树的展开/折叠右键菜单。"""
        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        expand_action: QtGui.QAction = menu.addAction("全部展开")
        expand_action.triggered.connect(self.tree_widget.expandAll)

        collapse_action: QtGui.QAction = menu.addAction("全部折叠")
        collapse_action.triggered.connect(self.tree_widget.collapseAll)

        menu.exec(self.tree_widget.viewport().mapToGlobal(pos))

    def show_favorite_context_menu(self, pos: QtCore.QPoint) -> None:
        """显示常用模型列表的排序与移除右键菜单。"""
        item: QtWidgets.QListWidgetItem | None = self.favorite_list.itemAt(pos)
        if not item:
            return

        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        up_action: QtGui.QAction = menu.addAction("上移")
        up_action.triggered.connect(self.move_model_up)

        down_action: QtGui.QAction = menu.addAction("下移")
        down_action.triggered.connect(self.move_model_down)

        menu.addSeparator()

        remove_action: QtGui.QAction = menu.addAction("移除")
        remove_action.triggered.connect(self.remove_model)

        menu.exec(self.favorite_list.viewport().mapToGlobal(pos))


class GatewayDialog(QtWidgets.QDialog):
    """AI 服务网关连接参数配置与次要网关热注册对话框。"""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        engine: AgentEngine | None = None,
    ) -> None:
        """初始化网关配置对话框、预建各厂商表单页并加载当前默认网关。"""
        super().__init__(parent)

        self._engine: AgentEngine | None = engine
        self.setting_modified: bool = False
        self.hot_registered_gateway: str = ""
        self.hot_register_error: str = ""

        # 嵌套字典: {gateway_type: {key: QLineEdit | QComboBox}}
        self.setting_widgets: dict[str, dict[str, QtWidgets.QWidget]] = {}

        self.page_indices: dict[str, int] = {}      # Gateway类型到页面索引的映射

        self.init_ui()
        self.init_gateway_pages()
        self.load_current_setting()

    def init_ui(self) -> None:
        """构建网关类型下拉框、参数表单堆栈与保存/取消按钮布局。"""
        self.setWindowTitle("AI服务配置")
        self.setMinimumSize(600, 300)

        # Gateway 类型选择
        self.type_label: QtWidgets.QLabel = QtWidgets.QLabel("AI服务")

        self.type_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.type_combo.setFixedWidth(300)
        self.type_combo.addItems(sorted(GATEWAY_CLASSES.keys()))
        self.type_combo.currentTextChanged.connect(self.on_type_changed)

        type_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        type_hbox.addWidget(self.type_label)
        type_hbox.addWidget(self.type_combo)
        type_hbox.addStretch()

        # 配置字段容器 - 使用 QStackedWidget 预加载所有页面
        self.setting_label: QtWidgets.QLabel = QtWidgets.QLabel("配置参数")
        self.stack_widget: QtWidgets.QStackedWidget = QtWidgets.QStackedWidget()

        # 底部按钮
        self.save_button: QtWidgets.QPushButton = QtWidgets.QPushButton("保存")
        self.save_button.clicked.connect(self.save_setting)

        self.cancel_button: QtWidgets.QPushButton = QtWidgets.QPushButton("取消")
        self.cancel_button.clicked.connect(self.reject)

        button_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        button_hbox.addStretch()
        button_hbox.addWidget(self.save_button)
        button_hbox.addWidget(self.cancel_button)

        # 主布局
        main_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        main_vbox.addLayout(type_hbox)
        main_vbox.addWidget(QtWidgets.QLabel("   "))
        main_vbox.addWidget(self.setting_label)
        main_vbox.addWidget(self.stack_widget)
        main_vbox.addLayout(button_hbox)
        self.setLayout(main_vbox)

    def init_gateway_pages(self) -> None:
        """预先创建所有 Gateway 的配置页面。"""
        for gateway_type in sorted(GATEWAY_CLASSES.keys()):
            page_widget: QtWidgets.QWidget = QtWidgets.QWidget()
            page_layout: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
            page_widget.setLayout(page_layout)

            try:
                gateway_cls = get_gateway_class(gateway_type)
            except ImportError as exc:
                # 缺失可选厂商 SDK 时降级展示安装指引页，不阻断其他网关表单初始化
                hint_label: QtWidgets.QLabel = QtWidgets.QLabel(str(exc))
                hint_label.setWordWrap(True)
                page_layout.addRow(hint_label)
                self.page_indices[gateway_type] = self.stack_widget.addWidget(page_widget)
                continue

            # 获取默认配置和已保存配置
            default_setting: dict = gateway_cls.default_setting
            saved_setting: dict = load_gateway_setting(gateway_type)

            # 创建配置字段
            widgets: dict[str, QtWidgets.QWidget] = {}
            for key, default_value in default_setting.items():
                label: str = self.get_field_label(key)

                # 列表类型使用 QComboBox
                if isinstance(default_value, list):
                    combo_box: QtWidgets.QComboBox = QtWidgets.QComboBox()
                    combo_box.addItems(default_value)

                    # 使用已保存的值设置当前选项
                    saved_value: str = saved_setting.get(key, "")
                    if saved_value and saved_value in default_value:
                        combo_box.setCurrentText(saved_value)

                    page_layout.addRow(label, combo_box)
                    widgets[key] = combo_box
                # 其他类型使用 QLineEdit
                else:
                    line_edit: QtWidgets.QLineEdit = QtWidgets.QLineEdit()

                    # 使用已保存的值，否则使用默认值
                    value: str = saved_setting.get(key, default_value)
                    line_edit.setText(str(value) if value else "")

                    page_layout.addRow(label, line_edit)
                    widgets[key] = line_edit

            # 保存控件引用和页面索引
            self.setting_widgets[gateway_type] = widgets
            index: int = self.stack_widget.addWidget(page_widget)
            self.page_indices[gateway_type] = index

    def load_current_setting(self) -> None:
        """加载当前选中的默认 Gateway 类型并切换至对应表单页。"""
        gateway_type: str = load_gateway_type()

        if gateway_type and gateway_type in GATEWAY_CLASSES:
            self.type_combo.setCurrentText(gateway_type)
        else:
            # 默认选择第一个
            self.type_combo.setCurrentIndex(0)

        self.on_type_changed(self.type_combo.currentText())

    def on_type_changed(self, gateway_type: str) -> None:
        """Gateway 类型变更时切换对应的参数表单页。"""
        if gateway_type in self.page_indices:
            self.stack_widget.setCurrentIndex(self.page_indices[gateway_type])

    def get_field_label(self, key: str) -> str:
        """将网关配置字段键名映射为界面中文标签。"""
        labels: dict[str, str] = {
            "base_url": "API 地址",
            "api_key": "API 密钥",
            "reasoning_effort": "推理强度",
            "thinking_mode": "思考模式",
            "thinking_effort": "思考强度",
            "thinking_budget_tokens": "思考预算",
            "enable_cache": "提示词缓存",
            "proxy": "代理地址",
            "region_name": "区域",
        }
        return labels.get(key, key)

    def save_setting(self) -> None:
        """校验并持久化当前网关配置，运行中引擎未注册该厂商时尝试即时热注册。"""
        gateway_type: str = self.type_combo.currentText()

        # 获取当前 Gateway 的控件
        widgets: dict[str, QtWidgets.QWidget] | None = self.setting_widgets.get(
            gateway_type
        )
        if not widgets:
            return

        # 收集配置值
        setting: dict[str, str] = {}
        for key, widget in widgets.items():
            if isinstance(widget, QtWidgets.QComboBox):
                setting[key] = widget.currentText()
            elif isinstance(widget, QtWidgets.QLineEdit):
                setting[key] = widget.text().strip()

        # 验证必填字段
        gateway_cls = get_gateway_class(gateway_type)
        if gateway_cls:
            default_setting: dict = gateway_cls.default_setting
            for key in default_setting:
                # api_key 是必填项
                if key == "api_key" and not setting.get(key):
                    QtWidgets.QMessageBox.warning(
                        self,
                        "配置错误",
                        "API 密钥不能为空"
                    )
                    return

        # 保存配置
        save_gateway_type(gateway_type)
        save_gateway_setting(gateway_type, setting)

        # 若当前存在运行中引擎且该厂商尚未注册，严格校验 init() 后再即时热注册
        if self._engine is not None and gateway_type not in self._engine.list_gateways():
            try:
                gw = create_gateway_by_type(gateway_type, setting, require_init=True)
                self._engine.add_gateway(gateway_type, gw)
                self.hot_registered_gateway = gateway_type
                self.hot_register_error = ""
            except Exception as exc:
                self.hot_registered_gateway = ""
                self.hot_register_error = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")

        self.setting_modified = True
        self.accept()

    def was_modified(self) -> bool:
        """返回本次打开对话框期间是否已保存配置修改。"""
        return self.setting_modified
