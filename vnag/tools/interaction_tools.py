"""与用户交互的本地工具。"""

from inspect import getdoc

from ..interaction import AskHandler, AskPayload, get_ask_handler
from ..local import LocalTool
from ..object import ToolError


def ask_user(
    question: str,
    choices: list[str] | None = None,
    allow_other: bool = False,
) -> str:
    """
    向用户提问，并返回用户输入的纯文本答案。

    `choices` 为空时表示开放式问题；有 `choices` 时表示选项式问题。
    选项式问题最终返回选中项原文，而不是编号。
    当 `allow_other=True` 时，用户也可以输入选项之外的其他内容。
    """
    # 直接调用仍返回本地诊断，宿主回调抛出的异常由调用方处理。
    try:
        handler, payload = _prepare_question(question, choices, allow_other=allow_other)
    except ToolError as exc:
        return str(exc)

    return handler(payload)


def _prepare_question(
    question: str, choices: list[str] | None, *, allow_other: bool,
) -> tuple[AskHandler, AskPayload]:
    """先校验题目和选项，再查找当前调用上下文的处理器。"""
    text = question.strip()
    if not text:
        raise ToolError("错误：问题内容不能为空。")

    options = [item.strip() for item in choices] if choices else None
    if options and "" in options:
        raise ToolError("错误：选项内容不能为空。")
    if options and len(options) < 2:
        raise ToolError("错误：选项模式至少需要 2 个选项。")

    handler = get_ask_handler()
    if handler is None:
        raise ToolError("ask_user 在当前环境不可用：未配置交互处理器")

    return handler, AskPayload(question=text, choices=options, allow_other=allow_other)


def _execute_ask_user(
    question: str, choices: list[str] | None = None, *, allow_other: bool = False,
) -> str:
    """注册工具把本地错误交给引擎处理，避免将提示当作用户回答。"""
    handler, payload = _prepare_question(question, choices, allow_other=allow_other)
    return handler(payload)


ask_user_tool: LocalTool = LocalTool(_execute_ask_user, name="ask_user", description=getdoc(ask_user) or "")
ask_user_tool.requires_ask_handler = True
