"""内置工作流工具：todo_write、ask_user_question 与 skill。"""

import json
import uuid
from collections.abc import Callable
from typing import Any, Final

from ..constant import ErrorCode
from ..event import PlanUpdated, QuestionAsked, QuestionItem, QuestionOption
from ..policy import AgentContext, ToolCallContext
from ..skill import SkillManager
from ..tool import LocalTool, ToolError, ToolOutput
from ._args import optional_bool, optional_str, require_str

_VALID_TODO_STATUSES: Final[frozenset[str]] = frozenset(
    {"pending", "in_progress", "completed"}
)

TODO_WRITE_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "todos": {
            "type": "array",
            "description": "The COMPLETE task list, replacing any previous list.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "What the task is — a short imperative line.",
                    },
                    "status": {
                        "type": "string",
                        "description": "pending (not started) | in_progress (now) | completed (done).",
                        "enum": ["pending", "in_progress", "completed"],
                    },
                },
                "required": ["content", "status"],
            },
        },
    },
    "required": ["todos"],
}

ASK_USER_QUESTION_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "description": "Questions to ask the user before continuing.",
            "items": {
                "type": "object",
                "additionalProperties": True,
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Stable id for this question; echoed in the answer.",
                    },
                    "question": {
                        "type": "string",
                        "description": "The specific question to ask the user.",
                    },
                    "header": {
                        "type": "string",
                        "description": (
                            'Optional short heading for the question, such as '
                            '"Confirm" or "Choose Mode".'
                        ),
                    },
                    "options": {
                        "type": "array",
                        "description": (
                            "Optional choices to show the user. If you recommend one, "
                            'put it first and append "(Recommended)" to that label.'
                        ),
                        "items": {
                            "type": "object",
                            "additionalProperties": True,
                            "properties": {
                                "label": {
                                    "type": "string",
                                    "description": "Short user-facing option label.",
                                },
                                "description": {
                                    "type": "string",
                                    "description": "One sentence explaining the tradeoff or impact.",
                                },
                            },
                            "required": ["label"],
                        },
                    },
                    "multi_select": {
                        "type": "boolean",
                        "description": (
                            "Whether the user may select more than one option. "
                            "Defaults to false."
                        ),
                    },
                },
                "required": ["id", "question"],
            },
        },
    },
    "required": ["questions"],
}

SKILL_PARAMETERS: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "The exact skill name from the available skills list.",
        },
    },
    "required": ["name"],
}


def _parse_todos(
    raw_todos: Any,
    *,
    allow_parallel_in_progress: bool,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """校验并规范化 todo_write 入参，返回条目列表与三态统计。"""
    if not isinstance(raw_todos, list):
        raise ToolError(
            "todos must be a list of todo items",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )

    entries: list[dict[str, str]] = []
    seen_contents: set[str] = set()
    counts: dict[str, int] = {"pending": 0, "in_progress": 0, "completed": 0}

    for idx, item in enumerate(raw_todos):
        if not isinstance(item, dict):
            raise ToolError(
                f"todos[{idx}] must be an object",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        extra_keys: set[str] = set(item) - {"content", "status"}
        if extra_keys:
            raise ToolError(
                f"todos[{idx}] contains unexpected fields: {sorted(extra_keys)}",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )

        cleaned: str = require_str(item, "content", label=f"todos[{idx}].content").strip()
        raw_status: str = require_str(
            item, "status", allow_empty=True, label=f"todos[{idx}].status"
        )
        if raw_status not in _VALID_TODO_STATUSES:
            raise ToolError(
                f"todos[{idx}].status must be one of pending, in_progress, completed",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        if cleaned in seen_contents:
            raise ToolError(
                f"todos[{idx}].content duplicates {cleaned!r}",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        seen_contents.add(cleaned)
        counts[raw_status] += 1
        entries.append({"content": cleaned, "status": raw_status})

    if not allow_parallel_in_progress and counts["in_progress"] > 1:
        raise ToolError(
            f"at most one task may be in_progress (got {counts['in_progress']})",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    return entries, counts


def _parse_questions(raw_questions: Any) -> list[QuestionItem]:
    """校验并构造 ask_user_question 的结构化 QuestionItem 列表。"""
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ToolError(
            "questions must be a non-empty list",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )

    items: list[QuestionItem] = []
    seen_ids: set[str] = set()
    for idx, raw_q in enumerate(raw_questions):
        if not isinstance(raw_q, dict):
            raise ToolError(
                f"questions[{idx}] must be an object",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        prefix: str = f"questions[{idx}]"
        cleaned_id: str = require_str(raw_q, "id", label=f"{prefix}.id").strip()
        if cleaned_id in seen_ids:
            raise ToolError(
                f"{prefix}.id duplicates {cleaned_id!r}",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
        seen_ids.add(cleaned_id)

        q_text: str = require_str(raw_q, "question", label=f"{prefix}.question").strip()
        header: str = optional_str(
            raw_q, "header", default="", allow_empty=True, label=f"{prefix}.header"
        )
        multi_select: bool = optional_bool(
            raw_q, "multi_select", label=f"{prefix}.multi_select"
        )

        options: list[QuestionOption] = []
        raw_options: Any = raw_q.get("options")
        if raw_options is not None:
            if not isinstance(raw_options, list):
                raise ToolError(
                    f"{prefix}.options must be a list",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                )
            for opt_idx, raw_opt in enumerate(raw_options):
                opt_prefix: str = f"{prefix}.options[{opt_idx}]"
                if not isinstance(raw_opt, dict):
                    raise ToolError(
                        f"{opt_prefix} must be an object",
                        code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                    )
                opt_label: str = require_str(
                    raw_opt, "label", label=f"{opt_prefix}.label"
                ).strip()
                opt_desc: str = optional_str(
                    raw_opt,
                    "description",
                    default="",
                    allow_empty=True,
                    label=f"{opt_prefix}.description",
                )
                options.append(QuestionOption(label=opt_label, description=opt_desc))

        items.append(
            QuestionItem(
                id=cleaned_id,
                question=q_text,
                header=header,
                options=options,
                multi_select=multi_select,
            )
        )
    return items


def create_workflow_tools(
    *,
    skills: SkillManager | None = None,
    on_todo_write: Callable[[AgentContext, list[dict[str, str]]], None] | None = None,
    allow_parallel_in_progress: bool = True,
) -> list[LocalTool]:
    """创建内置任务清单、交互提问与技能按需加载工具。"""

    async def _todo_write_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        entries, counts = _parse_todos(
            args.get("todos"),
            allow_parallel_in_progress=allow_parallel_in_progress,
        )

        # 先执行持久层回调，成功后再刷新会话内存状态并广播事件，避免失败留下脏状态
        if on_todo_write is not None:
            on_todo_write(ctx.agent, [dict(entry) for entry in entries])
        else:
            state_recorder: object = ctx.agent.state.get("todo_recorder")
            if callable(state_recorder):
                state_recorder([dict(entry) for entry in entries])

        ctx.agent.state["todos"] = [dict(entry) for entry in entries]
        ctx.agent.emit_event(
            PlanUpdated(
                session_id=ctx.agent.session_id,
                turn_id=ctx.agent.turn_id,
                entries=[dict(entry) for entry in entries],
            )
        )

        return ToolOutput(
            content=(
                f"Updated todo list: {counts['pending']} pending, "
                f"{counts['in_progress']} in progress, {counts['completed']} completed."
            ),
            meta={"todos": entries, "counts": counts},
        )

    async def _ask_user_question_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        items: list[QuestionItem] = _parse_questions(args.get("questions"))

        # 无交互提问通道时立即拒绝，避免无头会话或子代理无限期挂死
        if ctx.agent.ask_question is None:
            raise ToolError(
                "Cannot ask user questions: no interactive question handler is available.",
                code=ErrorCode.PERMISSION_DENIED,
            )

        event = QuestionAsked(
            session_id=ctx.agent.session_id,
            turn_id=ctx.agent.turn_id,
            request_id=f"q-{uuid.uuid4().hex[:12]}",
            questions=items,
        )
        answer: dict[str, Any] = await ctx.agent.ask_question(event)
        return ToolOutput(
            content=json.dumps(answer, ensure_ascii=False),
            meta={"request_id": event.request_id, "answer": answer},
        )

    async def _skill_handler(
        args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        skill_name: str = require_str(args, "name").strip()
        if skills is None:
            raise ToolError("Skill manager is not configured.")

        try:
            prompt_text: str = skills.execute_tool(skill_name)
        except KeyError as exc:
            raise ToolError(str(exc)) from exc

        return ToolOutput(content=prompt_text, meta={"skill": skill_name})

    todo_clause: str = (
        "While work remains, keep the todos being worked on `in_progress`, "
        "several only when work runs in parallel. "
        if allow_parallel_in_progress
        else "While work remains, keep exactly one todo `in_progress`. "
    )

    return [
        LocalTool(
            name="todo_write",
            description=(
                "Record and update a task list to plan multi-step work and show "
                "progress; skip it for trivial single-step tasks. Add one todo per "
                f"concrete step before you start. {todo_clause}"
                "Mark each todo `completed` as soon as it is done."
            ),
            parameters=TODO_WRITE_PARAMETERS,
            handler=_todo_write_handler,
            concurrency_safe=False,
            access="session",
        ),
        LocalTool(
            name="ask_user_question",
            description=(
                "Ask the user a concise question when you need confirmation, a "
                "choice, or missing information before proceeding. An answer item "
                "with empty selected and no custom means the user skipped that "
                "question: continue without it, do not ask it again, and do not "
                "treat the skip as permission."
            ),
            parameters=ASK_USER_QUESTION_PARAMETERS,
            handler=_ask_user_question_handler,
            concurrency_safe=False,
            access="session",
        ),
        LocalTool(
            name="skill",
            description=(
                "Load the full instructions for a skill. Call it before acting on "
                "a task that names or clearly matches a skill in the session skill catalog."
            ),
            parameters=SKILL_PARAMETERS,
            handler=_skill_handler,
            concurrency_safe=True,
            access="read",
        ),
    ]
