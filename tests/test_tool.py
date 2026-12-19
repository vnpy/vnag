import asyncio
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from vnag.constant import ErrorCode, PermissionMode
from vnag.engine import AgentEngine, BasePlugin, ExtensionConflictError, PluginContext
from vnag.event import AgentEvent, ApprovalRequested, ToolFinished, ToolStarted
from vnag.object import ToolCallBlock, ToolResultBlock
from vnag.policies.approval_policy import ApprovalPolicy
from vnag.policy import AgentContext, BasePolicy, PolicyManager, ToolCallContext
from vnag.tool import LocalTool, ToolBatchCancelled, ToolManager, tool


class _NestedOption(BaseModel):
    key: str
    tags: list[str] = Field(default_factory=list)


def _make_agent_ctx(
    tmp_path: Path,
    *,
    events: list[AgentEvent] | None = None,
    permission_mode: PermissionMode = PermissionMode.WORKSPACE_WRITE,
) -> AgentContext:
    sink: list[AgentEvent] = events if events is not None else []
    return AgentContext(
        session_id="sess-tool",
        cwd=tmp_path,
        spill_dir=tmp_path / "spill",
        emit_event=sink.append,
        permission_mode=permission_mode,
        turn_id="turn-1",
    )


def test_tool_decorator_lossless_schema_validation_and_context_injection(
    tmp_path: Path,
) -> None:
    @tool(concurrency_safe=True, guidance="Use search_items for structured queries.")
    def search_items(
        query: Annotated[str, "Search keywords"],
        tags: Annotated[list[str], "Filter tags"],
        limit: Annotated[int, Field(ge=1), Field(le=100), "Page limit"] = 10,
        mode: Literal["fast", "accurate"] = "fast",
        option: _NestedOption | None = None,
        ctx: ToolCallContext | None = None,
    ) -> str:
        """Query structured items."""
        del ctx
        return f"{query}:{','.join(tags)}:{limit}:{mode}:{option.key if option else 'none'}"

    @tool(concurrency_safe=True)
    def read_cwd(
        suffix: Annotated[str, "Relative file name"],
        ctx: ToolCallContext,
    ) -> str:
        """Inspect context cwd."""
        return str(ctx.agent.cwd / suffix)

    assert isinstance(search_items, LocalTool)
    schema = search_items.get_schema()
    assert schema.name == "search_items"
    assert schema.description == "Query structured items."
    props = schema.parameters["properties"]
    assert list(props.keys())[:5] == ["query", "tags", "limit", "mode", "option"]
    assert props["query"]["description"] == "Search keywords"
    assert props["tags"]["items"]["type"] == "string"
    assert props["limit"]["minimum"] == 1
    assert props["limit"]["maximum"] == 100
    assert props["limit"]["description"] == "Page limit"
    assert props["mode"]["enum"] == ["fast", "accurate"]
    assert "required" in schema.parameters
    assert schema.parameters["required"] == ["query", "tags"]

    # ToolCallContext 参数自动注入且绝不暴露给模型 JSON Schema
    cwd_schema = read_cwd.get_schema()
    assert list(cwd_schema.parameters["properties"].keys()) == ["suffix"]
    assert cwd_schema.parameters["required"] == ["suffix"]

    async def _run() -> None:
        manager = ToolManager()
        manager.add_tool(search_items)
        manager.add_tool(read_cwd)
        agent_ctx = _make_agent_ctx(tmp_path)

        results = await manager.execute_batch(
            [
                ToolCallBlock(
                    call_id="c1",
                    name="read_cwd",
                    arguments={"suffix": "demo.py"},
                ),
                ToolCallBlock(
                    call_id="c2",
                    name="search_items",
                    arguments={
                        "query": "vnag",
                        "tags": ["a", "b"],
                        "limit": 25,
                        "mode": "accurate",
                        "option": {"key": "k1", "tags": ["t1"]},
                    },
                ),
                ToolCallBlock(
                    call_id="c3",
                    name="search_items",
                    arguments={"query": "vnag", "tags": "not-a-list"},
                ),
                ToolCallBlock(
                    call_id="c4",
                    name="search_items",
                    arguments={"query": "vnag", "tags": ["a"], "limit": 999},
                ),
            ],
            agent_ctx,
        )
        assert results[0].is_error is False
        assert results[0].content == str(tmp_path / "demo.py")
        assert results[1].is_error is False
        assert results[1].content == "vnag:a,b:25:accurate:k1"
        assert results[2].is_error is True
        assert results[2].error_code == ErrorCode.INVALID_TOOL_ARGUMENTS
        assert results[3].is_error is True
        assert results[3].error_code == ErrorCode.INVALID_TOOL_ARGUMENTS

    asyncio.run(_run())


def test_tool_manager_deterministic_freeze_concurrency_and_write_barrier(
    tmp_path: Path,
) -> None:
    in_flight: int = 0
    max_observed: int = 0
    timeline: list[str] = []
    two_running = asyncio.Event()
    release_first_pair = asyncio.Event()
    started_tags: list[str] = []

    @tool(concurrency_safe=True, description="Read alpha.", guidance="Read alpha")
    async def read_alpha(tag: str) -> str:
        nonlocal in_flight, max_observed
        in_flight += 1
        max_observed = max(max_observed, in_flight)
        started_tags.append(tag)
        timeline.append(f"start:{tag}")
        if tag in ("r1", "r2"):
            if len([t for t in started_tags if t in ("r1", "r2")]) >= 2:
                two_running.set()
            await asyncio.wait_for(release_first_pair.wait(), timeout=2.0)
        in_flight -= 1
        timeline.append(f"end:{tag}")
        return f"read:{tag}"

    @tool(concurrency_safe=False, description="Write beta.", guidance="Write beta")
    async def write_beta(val: str) -> str:
        nonlocal in_flight
        # 写工具必须形成独占屏障，执行时不得有其他工具在途
        assert in_flight == 0
        in_flight += 1
        timeline.append(f"write:{val}")
        await asyncio.sleep(0)
        in_flight -= 1
        return f"wrote:{val}"

    manager = ToolManager()
    manager.add_tool(write_beta)
    manager.add_tool(read_alpha)

    # 无论注册或 allowlist 顺序如何，冻结可见工具均按名称确定排序
    schemas = manager.get_tool_schemas(allowlist=["write_beta", "read_alpha"])
    assert [s.name for s in schemas] == ["read_alpha", "write_beta"]
    assert manager.get_tool_guidance(allowlist=["read_alpha"]) == {
        "read_alpha": "Read alpha"
    }

    async def _run() -> None:
        agent_ctx = _make_agent_ctx(tmp_path)

        # 校验 max_concurrency 合法范围（1–10）
        with pytest.raises(ValueError):
            await manager.execute_batch([], agent_ctx, max_concurrency=11)

        # 同波次 3 个只读调用 + max_concurrency=2：确认第 3 个在前 2 个释放前未启动
        calls = [
            ToolCallBlock(call_id="1", name="read_alpha", arguments={"tag": "r1"}),
            ToolCallBlock(call_id="2", name="read_alpha", arguments={"tag": "r2"}),
            ToolCallBlock(call_id="3", name="read_alpha", arguments={"tag": "r3"}),
            ToolCallBlock(call_id="4", name="write_beta", arguments={"val": "w1"}),
            ToolCallBlock(call_id="5", name="missing_tool", arguments={}),
            ToolCallBlock(call_id="6", name="read_alpha", arguments={"tag": "r4"}),
        ]
        batch_task = asyncio.create_task(
            manager.execute_batch(calls, agent_ctx, max_concurrency=2)
        )
        await asyncio.wait_for(two_running.wait(), timeout=2.0)
        await asyncio.sleep(0)
        assert "r3" not in started_tags
        release_first_pair.set()

        results = await batch_task

        assert max_observed == 2
        assert [r.call_id for r in results] == ["1", "2", "3", "4", "5", "6"]
        assert results[0].content == "read:r1"
        assert results[1].content == "read:r2"
        assert results[2].content == "read:r3"
        assert results[3].content == "wrote:w1"
        assert results[4].is_error is True
        assert results[4].error_code == ErrorCode.UNKNOWN_TOOL
        assert results[5].content == "read:r4"

        write_pos = timeline.index("write:w1")
        assert timeline.index("end:r1") < write_pos
        assert timeline.index("end:r2") < write_pos
        assert timeline.index("end:r3") < write_pos
        assert timeline.index("start:r4") > write_pos

    asyncio.run(_run())


def test_tool_manager_cancellation_distinguishes_dispatched_vs_undispatched(
    tmp_path: Path,
) -> None:
    entered_write = asyncio.Event()
    never_set = asyncio.Event()
    dispatched_ids: list[str] = []

    @tool(concurrency_safe=True, description="Fast read.")
    async def fast_read() -> str:
        return "done"

    @tool(concurrency_safe=False, description="Slow write.")
    async def slow_write() -> str:
        entered_write.set()
        await never_set.wait()
        return "never"

    async def _run() -> None:
        manager = ToolManager()
        manager.add_tool(fast_read)
        manager.add_tool(slow_write)
        events: list[AgentEvent] = []
        agent_ctx = _make_agent_ctx(tmp_path, events=events)

        calls = [
            ToolCallBlock(call_id="c1", name="fast_read", arguments={}),
            ToolCallBlock(call_id="c2", name="slow_write", arguments={}),
            ToolCallBlock(call_id="c3", name="fast_read", arguments={}),
        ]

        task: asyncio.Task[list[ToolResultBlock]] = asyncio.create_task(
            manager.execute_batch(
                calls,
                agent_ctx,
                on_dispatch=lambda c: dispatched_ids.append(c.call_id),
            )
        )
        await asyncio.wait_for(entered_write.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(ToolBatchCancelled) as exc_info:
            await task

        settled: list[ToolResultBlock] = exc_info.value.results
        assert dispatched_ids == ["c1", "c2"]
        assert [r.call_id for r in settled] == ["c1", "c2", "c3"]
        assert settled[0].is_error is False
        assert settled[0].content == "done"
        assert settled[1].is_error is True
        assert settled[1].error_code == ErrorCode.TOOL_OUTCOME_UNKNOWN
        assert settled[2].is_error is True
        assert settled[2].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH

        started = [e for e in events if isinstance(e, ToolStarted)]
        finished = [e for e in events if isinstance(e, ToolFinished)]
        assert len(started) == 2
        assert [e.call_id for e in finished] == ["c1", "c2", "c3"]

    asyncio.run(_run())


def test_tool_manager_parallel_cancel_preserves_finally_and_async_dispatch_edges(
    tmp_path: Path,
) -> None:
    both_entered = asyncio.Event()
    never_set = asyncio.Event()
    cleanup_completed: list[str] = []
    entered_count: int = 0

    @tool(concurrency_safe=True, description="Async cleanup read.")
    async def guarded_read(tag: str) -> str:
        nonlocal entered_count
        entered_count += 1
        if entered_count >= 2:
            both_entered.set()
        try:
            await never_set.wait()
            return tag
        finally:
            # 模拟异步清理让步：不得被批次异常分支二次 cancel 打断
            await asyncio.sleep(0.02)
            cleanup_completed.append(tag)

    async def _run() -> None:
        manager = ToolManager()
        manager.add_tool(guarded_read)
        agent_ctx = _make_agent_ctx(tmp_path)

        # 1. 并行波次取消时，所有子任务的 async finally 必须完整运行且按原序标记 UNKNOWN
        task = asyncio.create_task(
            manager.execute_batch(
                [
                    ToolCallBlock(call_id="p1", name="guarded_read", arguments={"tag": "a"}),
                    ToolCallBlock(call_id="p2", name="guarded_read", arguments={"tag": "b"}),
                ],
                agent_ctx,
            )
        )
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(ToolBatchCancelled) as exc_info:
            await task
        assert sorted(cleanup_completed) == ["a", "b"]
        assert [r.error_code for r in exc_info.value.results] == [
            ErrorCode.TOOL_OUTCOME_UNKNOWN,
            ErrorCode.TOOL_OUTCOME_UNKNOWN,
        ]

        # 2. 异步 on_dispatch 挂起期间被取消 -> ABORTED_BEFORE_DISPATCH
        dispatch_entered = asyncio.Event()
        invoked: list[str] = []

        @tool(concurrency_safe=False, description="Simple op.")
        async def op_tool() -> str:
            invoked.append("ran")
            return "ok"

        manager.add_tool(op_tool)

        async def _blocking_dispatch(_call: ToolCallBlock) -> None:
            dispatch_entered.set()
            await never_set.wait()

        t_disp = asyncio.create_task(
            manager.execute_batch(
                [ToolCallBlock(call_id="d1", name="op_tool", arguments={})],
                agent_ctx,
                on_dispatch=_blocking_dispatch,
            )
        )
        await asyncio.wait_for(dispatch_entered.wait(), timeout=2.0)
        t_disp.cancel()
        with pytest.raises(ToolBatchCancelled) as exc_disp:
            await t_disp
        assert invoked == []
        assert exc_disp.value.results[0].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH

        # 3. on_dispatch 持久化抛错必须中止批次，不继续派发后续工具
        def _failing_dispatch(_call: ToolCallBlock) -> None:
            raise OSError("disk write error")

        with pytest.raises(OSError, match="disk write error"):
            await manager.execute_batch(
                [
                    ToolCallBlock(call_id="e1", name="op_tool", arguments={}),
                    ToolCallBlock(call_id="e2", name="op_tool", arguments={}),
                ],
                agent_ctx,
                on_dispatch=_failing_dispatch,
            )
        assert invoked == []

    asyncio.run(_run())


def test_tool_manager_cancellation_during_approval_is_aborted_before_dispatch(
    tmp_path: Path,
) -> None:
    waiting_approval = asyncio.Event()
    never_set = asyncio.Event()
    dispatched: list[str] = []

    @tool(concurrency_safe=False, access="execute", description="Run command.")
    async def run_cmd() -> str:
        return "ran"

    async def _block_approval(req: ApprovalRequested) -> str:
        del req
        waiting_approval.set()
        await never_set.wait()
        return "allow_once"

    async def _run() -> None:
        manager = ToolManager()
        manager.add_tool(run_cmd)
        policies = PolicyManager()
        policies.add_policy(ApprovalPolicy(tools=manager))

        agent_ctx = _make_agent_ctx(tmp_path)
        agent_ctx.request_approval = _block_approval

        task = asyncio.create_task(
            manager.execute_batch(
                [ToolCallBlock(call_id="c-apr", name="run_cmd", arguments={})],
                agent_ctx,
                policies=policies,
                on_dispatch=lambda c: dispatched.append(c.call_id),
            )
        )
        await asyncio.wait_for(waiting_approval.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(ToolBatchCancelled) as exc_info:
            await task

        assert dispatched == []
        assert len(exc_info.value.results) == 1
        assert exc_info.value.results[0].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH

    asyncio.run(_run())


def test_engine_plugin_context_staged_tools_and_atomic_rollback(
    tmp_path: Path,
) -> None:
    cleaned_resources: list[str] = []

    class _DummyPolicy(BasePolicy):
        name: str = "dummy_policy"

    @tool(concurrency_safe=True, description="Existing tool.")
    def existing_tool() -> str:
        return "old"

    @tool(concurrency_safe=True, description="Fresh tool.")
    def fresh_tool() -> str:
        return "new"

    class _GoodPlugin(BasePlugin):
        name: str = "good_plugin"

        async def setup(self, ctx: PluginContext) -> None:
            ctx.tools.add_tool(fresh_tool)
            ctx.resources.callback(cleaned_resources.append, "good_res")

    class _ConflictingToolPlugin(BasePlugin):
        name: str = "bad_conflict_plugin"

        async def setup(self, ctx: PluginContext) -> None:
            ctx.policies.add_policy(_DummyPolicy())
            ctx.tools.add_tool(existing_tool)
            ctx.resources.callback(cleaned_resources.append, "conflict_res")

    class _FailingSetupPlugin(BasePlugin):
        name: str = "failing_plugin"

        async def setup(self, ctx: PluginContext) -> None:
            @tool(concurrency_safe=True, description="Ghost tool.")
            def ghost_tool() -> str:
                return "ghost"

            ctx.tools.add_tool(ghost_tool)
            ctx.resources.callback(cleaned_resources.append, "failing_res")
            raise RuntimeError("boom")

    setup_entered = asyncio.Event()
    release_setup = asyncio.Event()

    class _SlowPlugin(BasePlugin):
        name: str = "slow_plugin"

        async def setup(self, ctx: PluginContext) -> None:
            @tool(concurrency_safe=True, description="Late tool.")
            def late_tool() -> str:
                return "late"

            ctx.tools.add_tool(late_tool)
            ctx.resources.callback(cleaned_resources.append, "slow_res")
            setup_entered.set()
            await release_setup.wait()

    async def _run() -> None:
        async with AgentEngine(home_dir=tmp_path / "home") as engine:
            engine.add_tool(existing_tool)

            # 1. 插件工具冲突时：策略零污染、工具零污染、暂存资源立即释放
            with pytest.raises(ExtensionConflictError, match="Tool 名称冲突"):
                await engine.add_plugin(_ConflictingToolPlugin())
            assert engine.policies.get_policy("dummy_policy") is None
            assert cleaned_resources == ["conflict_res"]

            # 2. 插件 setup 异常时：暂存工具零污染、资源立即释放
            with pytest.raises(RuntimeError, match="boom"):
                await engine.add_plugin(_FailingSetupPlugin())
            assert engine.get_tool("ghost_tool") is None
            assert cleaned_resources == ["conflict_res", "failing_res"]

            # 3. 正常插件装配成功，并在引擎关闭时 LIFO 释放资源与工具
            await engine.add_plugin(_GoodPlugin())
            assert engine.get_tool("fresh_tool") is fresh_tool
            assert [t.name for t in engine.get_all_tools()] == [
                "existing_tool",
                "fresh_tool",
            ]

        assert "good_res" in cleaned_resources
        assert engine.get_tool("fresh_tool") is None
        assert engine.get_tool("existing_tool") is None

        # 4. 插件 setup() 挂起期间引擎被并发关闭，恢复后不得合入并立即清理暂存资源
        engine2 = AgentEngine(home_dir=tmp_path / "home2")
        await engine2.init()
        add_task = asyncio.create_task(engine2.add_plugin(_SlowPlugin()))
        await asyncio.wait_for(setup_entered.wait(), timeout=2.0)
        await engine2.close()
        release_setup.set()
        with pytest.raises(RuntimeError, match="已关闭"):
            await add_task
        assert engine2.get_tool("late_tool") is None
        assert "slow_res" in cleaned_resources

    asyncio.run(_run())
