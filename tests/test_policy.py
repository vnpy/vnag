import asyncio
from pathlib import Path
from typing import Any

import pytest

from vnag.constant import ErrorCode, FinishReason, PermissionMode, Role
from vnag.event import AgentEvent, ApprovalRequested, QuestionAsked, TextDelta
from vnag.object import Message, Request, TextBlock, ToolResultBlock
from vnag.policy import (
    AgentContext,
    BasePolicy,
    LlmCallContext,
    LlmNext,
    PolicyManager,
    StepResult,
    ToolCallContext,
    ToolNext,
)


def _make_agent_context(
    tmp_path: Path,
    session_id: str,
    *,
    events: list[AgentEvent] | None = None,
    approval_decision: str | None = None,
) -> AgentContext:
    captured: list[AgentEvent] = events if events is not None else []

    async def _approve(req: ApprovalRequested) -> str:
        return approval_decision or "deny"

    return AgentContext(
        session_id=session_id,
        cwd=tmp_path,
        spill_dir=tmp_path / "spill",
        emit_event=captured.append,
        permission_mode=PermissionMode.WORKSPACE_WRITE,
        turn_id="t1",
        request_approval=_approve if approval_decision is not None else None,
    )


def test_policy_manager_onion_ordering_introspection_and_short_circuit(
    tmp_path: Path,
) -> None:
    async def _scenario() -> None:
        trace: list[str] = []

        class _OuterLlmPolicy(BasePolicy):
            name: str = "outer_llm"
            order: int = 10

            async def on_llm_call(
                self, ctx: LlmCallContext, call_next: LlmNext
            ) -> StepResult:
                trace.append("outer:before")
                res = await call_next(ctx)
                trace.append("outer:after")
                return res

        class _InnerLlmPolicy(BasePolicy):
            name: str = "inner_llm"
            order: int = 20

            async def on_llm_call(
                self, ctx: LlmCallContext, call_next: LlmNext
            ) -> StepResult:
                trace.append("inner:before")
                res = await call_next(ctx)
                trace.append("inner:after")
                return res

        class _ToolOnlyPolicy(BasePolicy):
            name: str = "tool_only"
            order: int = 5

            async def on_tool_call(
                self, ctx: ToolCallContext, call_next: ToolNext
            ) -> ToolResultBlock:
                trace.append(f"tool:{ctx.name}")
                return await call_next(ctx)

        class _ApprovalPolicy(BasePolicy):
            name: str = "approval"
            order: int = 15

            async def on_tool_call(
                self, ctx: ToolCallContext, call_next: ToolNext
            ) -> ToolResultBlock:
                if ctx.agent.request_approval is None:
                    return ToolResultBlock(
                        call_id=ctx.call_id,
                        name=ctx.name,
                        content="无交互通道，默认拒绝",
                        is_error=True,
                        error_code=ErrorCode.PERMISSION_DENIED,
                    )
                decision = await ctx.agent.request_approval(
                    ApprovalRequested(
                        session_id=ctx.agent.session_id,
                        turn_id=ctx.agent.turn_id,
                        request_id="req_1",
                        tool_name=ctx.name,
                    )
                )
                if decision != "allow_once":
                    return ToolResultBlock(
                        call_id=ctx.call_id,
                        name=ctx.name,
                        content="用户拒绝执行",
                        is_error=True,
                        error_code=ErrorCode.PERMISSION_DENIED,
                    )
                return await call_next(ctx)

        manager = PolicyManager()
        manager.add_policy(_InnerLlmPolicy())
        manager.add_policy(_OuterLlmPolicy())
        manager.add_policy(_ToolOnlyPolicy())
        manager.add_policy(_ApprovalPolicy())

        # 重名默认拒绝，开启 overwrite 可替换
        with pytest.raises(ValueError, match="冲突"):
            manager.add_policy(_OuterLlmPolicy())
        assert [p.name for p in manager.get_all_policies()] == [
            "tool_only",
            "outer_llm",
            "approval",
            "inner_llm",
        ]

        # 未覆写 on_llm_call 的策略不进入 LLM 链，洋葱顺序严格按 (order, seq)
        agent_ctx = _make_agent_context(tmp_path, "s1")
        llm_ctx = LlmCallContext(
            agent=agent_ctx,
            attempt_id="a1",
            request=Request(
                model="deepseek-chat",
                messages=[Message(role=Role.USER, blocks=[TextBlock(text="hi")])],
            ),
        )

        async def _final_llm(ctx: LlmCallContext) -> StepResult:
            trace.append("final_llm")
            return StepResult(
                attempt_id=ctx.attempt_id,
                message=Message(role=Role.ASSISTANT, blocks=[TextBlock(text="ok")]),
                finish_reason=FinishReason.STOP,
            )

        step: StepResult = await manager.run_llm_call(llm_ctx, _final_llm)
        assert step.finish_reason == FinishReason.STOP
        assert trace == [
            "outer:before",
            "inner:before",
            "final_llm",
            "inner:after",
            "outer:after",
        ]

        # 无交互通道时审批策略直接短路拒绝，不进入底层工具执行
        final_tool_called: bool = False

        async def _final_tool(ctx: ToolCallContext) -> ToolResultBlock:
            nonlocal final_tool_called
            final_tool_called = True
            return ToolResultBlock(call_id=ctx.call_id, name=ctx.name, content="ran")

        denied_ctx = ToolCallContext(
            agent=_make_agent_context(tmp_path, "s1", approval_decision=None),
            call_id="c1",
            name="bash",
            arguments={},
        )
        denied_res = await manager.run_tool_call(denied_ctx, _final_tool)
        assert denied_res.is_error is True
        assert denied_res.error_code == ErrorCode.PERMISSION_DENIED
        assert final_tool_called is False

        # 提供审批通道并放行后，正常执行底层工具
        allowed_ctx = ToolCallContext(
            agent=_make_agent_context(tmp_path, "s1", approval_decision="allow_once"),
            call_id="c2",
            name="bash",
            arguments={},
        )
        allowed_res = await manager.run_tool_call(allowed_ctx, _final_tool)
        assert allowed_res.is_error is False
        assert allowed_res.content == "ran"
        assert final_tool_called is True

    asyncio.run(_scenario())


def test_policy_tool_double_next_guard_and_snapshot_copy_isolation(
    tmp_path: Path,
) -> None:
    async def _scenario() -> None:
        class _DoubleCallPolicy(BasePolicy):
            name: str = "bad_double"
            order: int = 10

            async def on_tool_call(
                self, ctx: ToolCallContext, call_next: ToolNext
            ) -> ToolResultBlock:
                await call_next(ctx)
                return await call_next(ctx)

        class _CountPolicy(BasePolicy):
            name: str = "counter"
            order: int = 20

            async def on_tool_call(
                self, ctx: ToolCallContext, call_next: ToolNext
            ) -> ToolResultBlock:
                count = int(ctx.agent.state.get("calls", 0)) + 1
                ctx.agent.state["calls"] = count
                return await call_next(ctx)

        class _OverrideCounter(BasePolicy):
            name: str = "counter"
            order: int = 20

            async def on_tool_call(
                self, ctx: ToolCallContext, call_next: ToolNext
            ) -> ToolResultBlock:
                ctx.agent.state["calls"] = 999
                return await call_next(ctx)

        parent = PolicyManager()
        parent.add_policy(_CountPolicy())
        child = parent.copy()

        # 子快照可自由覆写或移除父级策略，绝不污染父级；父级后加策略不影响既有子快照
        child.add_policy(_OverrideCounter(), overwrite=True)
        parent.add_policy(_DoubleCallPolicy())

        assert parent.get_policy("bad_double") is not None
        assert child.get_policy("bad_double") is None

        async def _final_tool(ctx: ToolCallContext) -> ToolResultBlock:
            return ToolResultBlock(call_id=ctx.call_id, name=ctx.name, content="ok")

        # 父级上的重复调用 call_next 策略必须 fail-loud 拦截
        parent_agent = _make_agent_context(tmp_path, "s_parent")
        with pytest.raises(RuntimeError, match="重复触发"):
            await parent.run_tool_call(
                ToolCallContext(agent=parent_agent, call_id="c1", name="write", arguments={}),
                _final_tool,
            )

        # 子快照执行覆写后的策略并隔离状态
        child_agent = _make_agent_context(tmp_path, "s_child")
        res = await child.run_tool_call(
            ToolCallContext(agent=child_agent, call_id="c2", name="read", arguments={}),
            _final_tool,
        )
        assert res.content == "ok"
        assert child_agent.state["calls"] == 999

    asyncio.run(_scenario())


def test_policy_event_observation_exception_and_copy_isolation(
    tmp_path: Path,
) -> None:
    seen: list[str] = []

    class _ObservingPolicy(BasePolicy):
        name: str = "observer"

        def on_event(self, event: AgentEvent) -> None:
            if isinstance(event, TextDelta):
                seen.append(f"policy:{event.text}")
                event.text = "mutated_by_policy"

    def _failing_listener(event: AgentEvent) -> None:
        raise RuntimeError("listener exploded")

    def _healthy_listener(event: AgentEvent) -> None:
        if isinstance(event, TextDelta):
            seen.append(f"listener:{event.text}")

    manager = PolicyManager()
    manager.add_policy(_ObservingPolicy())
    manager.register_event("bad", _failing_listener)
    manager.register_event("good", _healthy_listener)

    original = TextDelta(session_id="s1", text="hello")
    manager.emit_event(original)

    # 策略篡改副本不影响后续监听器，且异常监听器不阻断其他监听器
    assert seen == ["policy:hello", "listener:hello"]
    assert original.text == "hello"

    assert manager.unregister_event("good") is True
    assert manager.unregister_event("good") is False
    manager.emit_event(TextDelta(session_id="s1", text="again"))
    assert seen == ["policy:hello", "listener:hello", "policy:again"]

    # AgentContext 提问通道签名校验
    async def _ask(req: QuestionAsked) -> dict[str, Any]:
        return {"q1": "yes"}

    ctx = AgentContext(
        session_id="s1",
        cwd=tmp_path,
        spill_dir=tmp_path / "spill",
        emit_event=lambda _ev: None,
        ask_question=_ask,
    )
    assert ctx.ask_question is _ask
