"""管理同步工具调用的上下文和交互提问的回调。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from .agent import TaskAgent
    from .engine import AgentEngine
    from .local import LocalTool
    from .object import ToolCall
    from .policy import PathPolicy


@dataclass(frozen=True, slots=True)
class ToolContext:
    """传递引擎视图、显式路径约束、取消检查和可选的授权复核。"""

    engine: "AgentEngine"
    path_policy: "PathPolicy | None"
    cancel_check: Callable[[], bool] | None
    permits: Callable[[str], bool] | None = None
    history: tuple[str, str] | None = None  # 当前会话编号与已提交版本
    local_tool: "LocalTool | None" = None  # 本次派发的实例，嵌套调用不能借用其回查授权


active_tool_context: ContextVar[ToolContext | None] = ContextVar("vnag_tool_context", default=None)

# 宿主可在审批期间自行调用工具，只有待分发的原始调用受本轮绑定约束。
active_dispatching_call: ContextVar[tuple["ToolCall", "TaskAgent"] | None] = ContextVar(
    "vnag_dispatching_call",
    default=None,
)


def get_cancel_check() -> Callable[[], bool] | None:
    """获取当前轮次及其祖先的取消检查，未绑定时返回 None。"""
    context = active_tool_context.get()
    return context.cancel_check if context else None


@contextmanager
def use_tool_context(context: ToolContext | None) -> Iterator[None]:
    """为同步工具和审批回调绑定调用上下文，退出后恢复外层绑定。"""
    token = active_tool_context.set(context)
    try:
        yield
    finally:
        active_tool_context.reset(token)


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


def is_ask_handler_disabled() -> bool:
    """判断当前调用上下文是否通过 use_ask_handler(None) 显式禁用了交互提问。"""
    return _active_ask_handler.get() is None


@contextmanager
def declare_ask_handler() -> Iterator[None]:
    """声明新建会话将在随后绑定交互处理器（仅用于首条系统提示词生成，退出即恢复）。"""
    def _unready(_payload: AskPayload) -> str:
        raise RuntimeError("交互处理器尚未完成绑定")

    with use_ask_handler(_unready):
        yield
