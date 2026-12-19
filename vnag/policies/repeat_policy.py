"""无状态重复工具调用提醒策略：按会话隔离计数并在连续重复阈值处附加引导提醒。"""

import json
import re
from collections.abc import Sequence
from typing import Any, Final

from ..object import ToolResultBlock
from ..policy import BasePolicy, ToolCallContext, ToolNext

DEFAULT_REPEAT_THRESHOLDS: Final[tuple[int, ...]] = (3, 5, 8)
DEFAULT_ARGUMENTS_PREVIEW_CHARS: Final[int] = 500
_REPEAT_STATE_KEY: Final[str] = "_policy_repeat"

_GENTLE_REMINDER: Final[str] = (
    "You are repeating the exact same tool call with identical arguments. "
    "Carefully analyze the previous result before calling again: if the task is "
    "not complete, try a different approach or different arguments instead of "
    "repeating the call."
)


def _compile_wildcard(pattern: str) -> re.Pattern[str]:
    """将仅含 `*` 通配符的工具名模式编译为全字匹配正则。"""
    escaped: str = re.escape(pattern).replace(r"\*", ".*")
    return re.compile(f"^{escaped}$")


def _canonicalize_arguments(arguments: dict[str, Any]) -> str:
    """对参数字典执行深度键排序序列化，消除字段顺序差异。"""
    return json.dumps(
        arguments,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def _preview_arguments(canonical: str, cap: int) -> str:
    if len(canonical) <= cap:
        return canonical
    return f"{canonical[:cap]}… (+{len(canonical) - cap} more chars)"


def _detailed_reminder(tool_name: str, count: int, canonical_preview: str) -> str:
    return (
        "Repeated tool call detected:\n"
        f"- tool: {tool_name}\n"
        f"- consecutive_calls: {count}\n"
        f"- arguments: {canonical_preview}\n"
        "The repeated calls are not making progress. Do not call this tool with "
        "these exact arguments again. Inspect the latest result and choose a "
        "different action, different arguments, or finish the task if enough "
        "evidence has been gathered."
    )


class RepeatToolPolicy(BasePolicy):
    """
    无状态连续重复调用检测与提醒策略。

    状态完全隔离保存在 ctx.agent.state 中，turn_id 变更时自动重置链计数；
    处于外层执行位置，因此连环触发审批拒绝的相同调用同样会被计数并提醒。
    """

    name: str = "repeat_tool"
    order: int = 5

    def __init__(
        self,
        *,
        thresholds: Sequence[int] = DEFAULT_REPEAT_THRESHOLDS,
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        restart_count_after: Sequence[str] = ("job_output", "job_list"),
        arguments_preview_chars: int = DEFAULT_ARGUMENTS_PREVIEW_CHARS,
    ) -> None:
        """校验并冻结重复阈值与通配符过滤规则。"""
        if not thresholds:
            raise ValueError("thresholds 不能为空")

        validated: list[int] = []
        seen: set[int] = set()
        for value in thresholds:
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(
                    f"thresholds 中的每一项都必须是 >= 2 的整数，实际为 {value!r}"
                )
            if value in seen:
                raise ValueError(f"thresholds 不能包含重复值: {value}")
            seen.add(value)
            validated.append(value)

        if (
            isinstance(arguments_preview_chars, bool)
            or not isinstance(arguments_preview_chars, int)
            or arguments_preview_chars < 1
        ):
            raise ValueError(
                f"arguments_preview_chars 必须是 >= 1 的整数，实际为 {arguments_preview_chars!r}"
            )

        self.thresholds: Final[tuple[int, ...]] = tuple(sorted(validated))
        self._threshold_set: Final[frozenset[int]] = frozenset(self.thresholds)
        self._include: Final[tuple[re.Pattern[str], ...]] = tuple(
            _compile_wildcard(item) for item in include
        )
        self._exclude: Final[tuple[re.Pattern[str], ...]] = tuple(
            _compile_wildcard(item) for item in exclude
        )
        self._restart_after: Final[tuple[re.Pattern[str], ...]] = tuple(
            _compile_wildcard(item) for item in restart_count_after
        )
        self.arguments_preview_chars: Final[int] = arguments_preview_chars

    def _is_tracked(self, tool_name: str) -> bool:
        if self._include and not any(pat.match(tool_name) for pat in self._include):
            return False
        return not any(pat.match(tool_name) for pat in self._exclude)

    def _matches_restart(self, tool_name: str) -> bool:
        return any(pat.match(tool_name) for pat in self._restart_after)

    def _get_session_state(self, ctx: ToolCallContext) -> dict[str, Any]:
        raw_state: object = ctx.agent.state.get(_REPEAT_STATE_KEY)
        if not isinstance(raw_state, dict) or raw_state.get("turn_id") != ctx.agent.turn_id:
            state: dict[str, Any] = {
                "turn_id": ctx.agent.turn_id,
                "key": None,
                "count": 0,
            }
            ctx.agent.state[_REPEAT_STATE_KEY] = state
            return state
        return raw_state

    def _advance_chain(
        self,
        state: dict[str, Any],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[int, str]:
        canonical: str = _canonicalize_arguments(arguments)
        call_key: tuple[str, str] = (tool_name, canonical)
        count: int = int(state.get("count", 0)) + 1 if state.get("key") == call_key else 1
        state["key"] = call_key
        state["count"] = count
        return count, canonical

    def _attach_reminder(
        self,
        result: ToolResultBlock,
        tool_name: str,
        count: int,
        canonical: str,
    ) -> ToolResultBlock:
        if count not in self._threshold_set:
            return result

        reminder: str = (
            _GENTLE_REMINDER
            if count == self.thresholds[0]
            else _detailed_reminder(
                tool_name,
                count,
                _preview_arguments(canonical, self.arguments_preview_chars),
            )
        )
        updated_meta: dict[str, Any] = dict(result.meta)
        updated_meta["repeat_count"] = count
        updated_meta["repeat_reminder"] = reminder
        updated_content: str = (
            f"{result.content}\n\n<system-reminder>\n{reminder}\n</system-reminder>"
        )
        return result.model_copy(
            update={"content": updated_content, "meta": updated_meta},
            deep=True,
        )

    async def on_tool_call(
        self,
        ctx: ToolCallContext,
        call_next: ToolNext,
    ) -> ToolResultBlock:
        """按请求序计数并执行下游工具调用，在命中阈值时附加系统提醒。"""
        is_restart_tool: bool = self._matches_restart(ctx.name)
        is_tracked: bool = self._is_tracked(ctx.name)

        # 普通受追踪工具在进入下游前按请求序递增计数，避免并发读取按完成序误判连续重复
        pre_count: int = 0
        pre_canonical: str = ""
        if not is_restart_tool and is_tracked:
            state = self._get_session_state(ctx)
            pre_count, pre_canonical = self._advance_chain(
                state, ctx.name, ctx.arguments
            )

        result: ToolResultBlock = await call_next(ctx)

        if is_restart_tool:
            state = self._get_session_state(ctx)
            if not result.is_error:
                state["key"] = None
                state["count"] = 0
                return result
            if not is_tracked:
                return result
            count, canonical = self._advance_chain(state, ctx.name, ctx.arguments)
            return self._attach_reminder(result, ctx.name, count, canonical)

        if not is_tracked:
            return result
        return self._attach_reminder(result, ctx.name, pre_count, pre_canonical)
