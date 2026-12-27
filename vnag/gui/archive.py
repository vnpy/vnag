"""为缺少可执行工作目录或超出活动窗口预算的会话提供只读浏览。"""


from sqlite3 import DatabaseError

from ..compaction import is_internal_user_message
from ..constant import Role
from ..object import SessionMeta
from ..window import WindowEngine
from .qt import QtCore, QtWidgets


def show_archive(parent: QtWidgets.QWidget, engine: WindowEngine, meta: SessionMeta, reason: str) -> None:
    """逐页显示已提交的可见正文，不创建 TaskAgent 或绑定执行权限。"""
    revision = engine.session_store.version(meta.id, visible=True)
    if revision is None:
        return

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle(f"{meta.name} · 只读")
    dialog.resize(780, 600)
    layout = QtWidgets.QVBoxLayout(dialog)
    label = QtWidgets.QLabel(reason)
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    layout.addWidget(label)
    text = QtWidgets.QPlainTextEdit(readOnly=True)
    layout.addWidget(text)
    buttons = QtWidgets.QHBoxLayout()
    older = QtWidgets.QPushButton("上一页")
    newer = QtWidgets.QPushButton("下一页")
    buttons.addWidget(older)
    buttons.addWidget(newer)
    layout.addLayout(buttons)
    cursors: list[int | None] = [None]

    def render() -> None:
        try:
            rows = engine.read_history_page(meta.id, revision=revision, before=cursors[-1], limit=101)
        except (RuntimeError, ValueError, DatabaseError) as exc:
            text.setPlainText("会话库暂时无法读取" if isinstance(exc, DatabaseError) else str(exc))
            older.setEnabled(False)
            newer.setEnabled(False)
            return

        older.setEnabled(len(rows) > 100)
        older.setProperty("before", rows[-100][0] if len(rows) > 100 else None)
        newer.setEnabled(len(cursors) > 1)
        text.setPlainText("\n\n".join(
            f"{message.role.value}\n{message.content}" for _, message in rows[-100:]
            if message.content and message.role != Role.SYSTEM and not is_internal_user_message(message)
        ))

    def previous_page() -> None:
        cursors.append(older.property("before"))
        render()

    def next_page() -> None:
        cursors.pop()
        render()

    older.clicked.connect(previous_page)
    newer.clicked.connect(next_page)
    render()
    dialog.exec()
