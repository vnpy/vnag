"""交互工具共享模块：支持上下文级会话隔离回调与进程级兼容回调。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Final


@dataclass
class AskPayload:
    """ask_user 工具的交互载荷。"""

    question: str
    choices: list[str] | None = None
    allow_other: bool = False  # 仅在提供 choices 时生效，允许用户输入选项外自定义回复

    def to_dict(self) -> dict[str, Any]:
        """转换为可放入 Delta 的字典。"""
        return {
            "question": self.question,
            "choices": list(self.choices) if self.choices else None,
            "allow_other": self.allow_other,
        }


AskHandler = Callable[[AskPayload], str]  # 同步交互回调契约：接收提问载荷并返回用户文本答复

_UNSET: Final[object] = object()  # 哨兵值，区分上下文未绑定与显式绑定 None（屏蔽进程级默认回调）
_ask_handler: AskHandler | None = None  # 进程级回退处理器，供未绑定上下文的旧宿主使用
_active_ask_handler: ContextVar[AskHandler | None | object] = ContextVar(
    "vnag_active_ask_handler",
    default=_UNSET,
)


def set_ask_handler(handler: AskHandler | None) -> None:
    """设置进程级默认 ask_user 处理函数（保留以兼容旧宿主与无头调用）。"""
    global _ask_handler
    _ask_handler = handler


@contextmanager
def use_ask_handler(handler: AskHandler | None) -> Iterator[None]:
    """在当前调用上下文绑定会话级 ask_user 处理器，退出时精确恢复。"""
    token: Token[AskHandler | None | object] = _active_ask_handler.set(handler)
    try:
        yield
    finally:
        _active_ask_handler.reset(token)


def get_ask_handler() -> AskHandler | None:
    """获取当前生效的 ask_user 处理器（优先上下文绑定，缺省回退进程级默认）。"""
    active: AskHandler | None | object = _active_ask_handler.get()
    if active is not _UNSET:
        return active  # type: ignore[return-value]  # _UNSET 哨兵已排除，其余仅为 AskHandler | None
    return _ask_handler
