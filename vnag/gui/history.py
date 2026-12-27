"""渲染历史记录，并按消息游标浏览已提交的会话分页。"""


from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import takewhile
from sqlite3 import DatabaseError
from typing import Any, Final

from ..compaction import has_user_input, is_internal_user_message
from ..constant import Role
from ..object import Message, Session, ToolCall, ToolResult
from ..window import WindowAgent, WindowEngine
from .chat import HistoryWidget, format_attachment_text, format_tool_arguments
from .qt import QtWidgets


_PAGE_ROWS: Final[int] = 100
_TOOL_BOUNDARY_ROWS: Final[int] = 32  # 跨页结果批次最多额外检查的消息数。
_MAX_PAGE_ROWS: Final[int] = _PAGE_ROWS + _TOOL_BOUNDARY_ROWS + 1


@dataclass(frozen=True, slots=True)
class _PagePosition:
    """数据库序号用于查询，零基位置用于展示和分叉。撤销后的序号空洞不占位置。"""

    first: int
    last: int
    start: int
    end: int


class HistoryPager(QtWidgets.QWidget):
    """以单页内容服务 WebEngine。翻页只保留游标和位置，换页时替换页面内容。"""

    def __init__(
        self, engine: WindowEngine, agent: WindowAgent, view: HistoryWidget,
        notice: Callable[[str], None], parent: QtWidgets.QWidget,
    ) -> None:
        """绑定当前会话、历史视图和浏览失败提示。"""
        super().__init__(parent)
        self._engine: WindowEngine = engine
        self._agent: WindowAgent = agent
        self._view: HistoryWidget = view
        self._notice: Callable[[str], None] = notice
        self._position: _PagePosition | None = None

        self._older = QtWidgets.QPushButton("更早", self)
        self._newer = QtWidgets.QPushButton("较新", self)
        self._label = QtWidgets.QLabel(self)
        self._older.clicked.connect(self._show_older)
        self._newer.clicked.connect(self._show_newer)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.addStretch()
        layout.addWidget(self._older)
        layout.addWidget(self._label)
        layout.addWidget(self._newer)
        layout.addStretch()

    def show_latest(self) -> bool:
        """读取最新一页，返回是否成功刷新。"""
        return self._show_page()

    def prepare_live(self) -> bool:
        """发起新轮次前先回到最新消息，让流式内容紧接已提交历史。"""
        position = self._position
        return bool(position and position.end == self._agent.message_count) or self.show_latest()

    def needs_refresh(self) -> bool:
        """当前显示区满时重新载入尾页。"""
        return self._position is not None and (
            self._agent.message_count - self._position.start > _MAX_PAGE_ROWS
        )

    def sync_controls(self, *, busy: bool) -> None:
        """正在更新会话时暂停翻页，保留页面和输入焦点。"""
        position = self._position
        if position is None:
            self.hide()
            return

        total = self._agent.message_count
        self._older.setEnabled(not busy and position.start > 0)
        self._newer.setEnabled(not busy and position.end < total)
        self._label.setText(f"消息 {position.start + 1}–{position.end} / {total}")
        self.setVisible(position.start > 0 or position.end < total)

    def settle_live_page(self) -> None:
        """流式追加结束后同步尾页末尾位置。该页向前浏览仍从原首条消息开始。"""
        if position := self._position:
            self._position = _PagePosition(position.first, position.last, position.start, self._agent.message_count)

    def _show_older(self) -> None:
        position = self._position
        if position is not None:
            self._show_page(before=position.first, stop=position.start)

    def _show_newer(self) -> None:
        position = self._position
        if position is not None:
            self._show_page(after=position.last, start=position.end)

    def _show_page(
        self, *, before: int | None = None, after: int | None = None, start: int = 0, stop: int | None = None,
    ) -> bool:
        revision = self._agent.storage_revision
        if revision is None:
            return False

        total = self._agent.message_count
        remaining = total - start
        latest = after is not None and 1 <= remaining <= _MAX_PAGE_ROWS
        try:
            rows = self._engine.read_history_page(
                self._agent.id, revision=revision, before=before, after=after,
                limit=remaining if latest else _PAGE_ROWS + 1,
            )
            if not latest:
                rows = self._place_boundary(rows, revision, older=after is None)
        except DatabaseError:
            self._notice("会话库暂时无法读取")
            return False
        except (ValueError, RuntimeError) as exc:
            self._notice(str(exc))
            return False

        if not rows:
            self._notice("该页没有已提交的会话消息")
            return False

        if after is None:
            stop = total if stop is None else stop
            start = stop - len(rows)

        self._position = _PagePosition(rows[0][0], rows[-1][0], start, start + len(rows))
        render_history(
            self._view, self._agent.session, [message for _, message in rows],
            start=start, total=total, offset=self._agent.history_offset,
        )
        self._view.scroll_history(to_end=after is None)
        self.sync_controls(busy=False)
        return True

    def _place_boundary(
        self, rows: list[tuple[int, Message]], revision: str, *, older: bool,
    ) -> list[tuple[int, Message]]:
        """扩展跨页的多条结果。旧数据遇到超长批次时仍保留分页上限。"""
        if len(rows) <= _PAGE_ROWS:
            return rows

        if older:
            if not rows[1][1].tool_results:
                return rows[1:]
            if not rows[0][1].tool_results:
                return rows

            earlier = self._engine.read_history_page(
                self._agent.id, revision=revision, before=rows[0][0], limit=_TOOL_BOUNDARY_ROWS,
            )
            for index in range(len(earlier) - 1, -1, -1):
                if not earlier[index][1].tool_results:
                    return [*earlier[index:], *rows]
            return rows

        if not rows[-1][1].tool_results:
            return rows[:-1]

        later = self._engine.read_history_page(
            self._agent.id, revision=revision, after=rows[-1][0], limit=_TOOL_BOUNDARY_ROWS,
        )
        return [*rows, *takewhile(_is_tool_result, later)]


def render_history(
    view: HistoryWidget,
    session: Session,
    messages: Sequence[Message],
    *,
    start: int = 0,
    total: int | None = None,
    offset: int | None = None,
) -> None:
    """重绘一页正文，工具参数与结果配对，分叉位置采用全局消息下标。"""
    if total is None:
        total = len(messages)
    if offset is None:
        offset = session.offset

    view.clear()
    replay = _HistoryReplay(view, balanced=bool(start or (messages and messages[0].role == Role.SYSTEM)))
    summary_boundary = offset if session.summary and 1 < offset <= total else -1
    for position, message in enumerate(messages, start):
        if position == summary_boundary:
            replay.flush(position)
            view.append_compaction_divider(session.summary)

        replay.add(position, message)

    end = start + len(messages)
    replay.flush(end)
    if end == summary_boundary == total:
        view.append_compaction_divider(session.summary)


def build_markdown_text(title: str, messages: Iterable[Message]) -> str:
    """生成会话的 Markdown 纯文本（包含用户附件摘要，不含思考与工具信息）。"""
    parts: list[str] = [f"# {title}\n\n"]
    assistant: list[str] = []

    for message in messages:
        if message.role is Role.ASSISTANT:
            if message.content:
                assistant.append(message.content)
            continue
        if not has_user_input(message):
            continue

        if assistant:
            parts.extend(("## 助手\n\n", "".join(assistant), "\n\n"))
            assistant.clear()

        body: list[str] = []
        if message.content:
            body.append(message.content)
        if message.attachments:
            attachment_lines = "\n".join(f"- {format_attachment_text(item)}" for item in message.attachments)
            body.append(f"附件:\n{attachment_lines}")
        parts.extend(("## 用户\n\n", "\n\n".join(body), "\n\n"))

    if answer := "".join(assistant):
        parts.extend(("## 助手\n\n", answer, "\n\n"))

    return "".join(parts).rstrip() + "\n"



def _is_tool_result(row: tuple[int, Message]) -> bool:
    return bool(row[1].tool_results)


class _HistoryReplay:
    """按出现顺序累积思考、回复与工具卡片，并暂存待配对调用。"""

    def __init__(self, view: HistoryWidget, *, balanced: bool) -> None:
        self._view = view
        self._balanced = balanced
        self._calls: list[ToolCall] = []
        self._segments: list[dict[str, Any]] = []  # WebEngine 的 JSON 渲染载荷
        self._input_tokens = 0
        self._output_tokens = 0

    def add(self, position: int, message: Message) -> None:
        """按角色追加一条非系统消息。"""
        if message.role == Role.ASSISTANT:
            self._append_assistant(message)
        elif message.role == Role.USER:
            self._append_user(position, message)

    def flush(self, prefix_len: int) -> None:
        """完成截至当前位置的助手气泡和分叉边界。"""
        if not self._segments:
            return

        fork_len = prefix_len if self._balanced and not self._calls else 0
        self._view.append_assistant_segments(
            self._segments, input_tokens=self._input_tokens,
            output_tokens=self._output_tokens, fork_prefix_len=fork_len,
        )
        self._segments = []
        self._input_tokens = 0
        self._output_tokens = 0

    def _append_assistant(self, message: Message) -> None:
        if self._calls:
            self._balanced = False

        self._append_text("thinking", message.thinking)
        self._append_text("content", message.content)
        self._calls = list(message.tool_calls)
        self._input_tokens += message.usage.total_input_tokens
        self._output_tokens += message.usage.output_tokens

    def _append_user(self, position: int, message: Message) -> None:
        for result in message.tool_results:
            self._append_result(result)

        if message.tool_results and not (message.content or message.attachments):
            return
        if self._calls:
            self._balanced = False
        if is_internal_user_message(message) or not (message.content or message.attachments):
            return

        self.flush(position)
        self._view.append_message(Role.USER, message.content, attachments=message.attachments)

    def _append_text(self, segment_type: str, content: str) -> None:
        if not content:
            return

        if self._segments and self._segments[-1]["type"] == segment_type:
            separator = "\n\n" if segment_type == "thinking" else ""
            self._segments[-1]["text"] += separator + content
        else:
            self._segments.append({"type": segment_type, "text": content})

    def _append_result(self, result: ToolResult) -> None:
        # 重复 ID 和空 ID 的同名委派均按调用顺序配对。
        call = next((item for item in self._calls if (item.id, item.name) == (result.id, result.name)), None)
        if call is None:
            self._balanced = False
        else:
            self._calls.remove(call)

        summary, detail = format_tool_arguments(call.arguments if call else None)
        item = {"name": result.name, "success": not result.is_error, "summary": summary, "detail": detail}
        if self._segments and self._segments[-1]["type"] == "tool":
            self._segments[-1]["items"].append(item)
        else:
            self._segments.append({"type": "tool", "items": [item]})
