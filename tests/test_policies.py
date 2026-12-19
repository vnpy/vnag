import asyncio
from pathlib import Path

import pytest

from vnag.constant import ErrorCode, PermissionMode
from vnag.event import ApprovalRequested
from vnag.object import ToolCallBlock, ToolResultBlock
from vnag.policies import (
    ApprovalPolicy,
    ObservationPolicy,
    RepeatToolPolicy,
    SpillPolicy,
    estimate_tokens,
)
from vnag.policy import AgentContext, PolicyManager, ToolCallContext
from vnag.tool import ToolManager, tool
from vnag.tools import create_file_tools


def _make_agent_ctx(
    tmp_path: Path,
    *,
    session_id: str = "sess-p",
    permission_mode: PermissionMode = PermissionMode.WORKSPACE_WRITE,
    turn_id: str = "turn-1",
) -> AgentContext:
    home_dir: Path = tmp_path / "home"
    workspace: Path = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    spill_dir: Path = home_dir / "sessions" / session_id / "spill"
    return AgentContext(
        session_id=session_id,
        cwd=workspace,
        spill_dir=spill_dir,
        emit_event=lambda _: None,
        permission_mode=permission_mode,
        turn_id=turn_id,
        state={"home_dir": home_dir},
    )


def test_spill_policy_spills_oversized_and_degrades_on_disk_failure(
    tmp_path: Path,
) -> None:
    policy = SpillPolicy(max_inline_tokens=80)
    policies = PolicyManager()
    policies.add_policy(policy)

    big_text: str = "HEAD_ANCHOR " + ("0123456789abcdef" * 200) + " TAIL_ANCHOR"
    assert estimate_tokens(big_text) > 80

    async def _run() -> None:
        ctx = _make_agent_ctx(tmp_path)

        # 1. 超限结果落盘 spill_dir，返回首尾预览、省略字节数及 read/grep 提示
        t_ctx = ToolCallContext(agent=ctx, call_id="c1", name="grep", arguments={})
        res = await policies.run_tool_call(
            t_ctx,
            lambda _: _immediate(
                ToolResultBlock(call_id="c1", name="grep", content=big_text)
            ),
        )
        assert res.is_error is False
        assert "HEAD_ANCHOR" in res.content
        assert "TAIL_ANCHOR" in res.content
        assert "[...]" in res.content
        assert "Full formatted result stored at:" in res.content
        assert "Use read or grep to inspect it." in res.content
        spilled_path = Path(res.meta["spilled_path"])
        assert spilled_path.is_file()
        assert spilled_path.read_text(encoding="utf-8") == big_text
        assert res.meta["omitted_bytes"] > 0

        # 2. read 工具默认跳过 SpillPolicy
        read_ctx = ToolCallContext(agent=ctx, call_id="c2", name="read", arguments={})
        read_res = await policies.run_tool_call(
            read_ctx,
            lambda _: _immediate(
                ToolResultBlock(call_id="c2", name="read", content=big_text)
            ),
        )
        assert read_res.content == big_text

        # 3. 落盘失败（用同名普通文件阻塞 spill_dir 创建）时降级保留原文且不标错
        bad_ctx = _make_agent_ctx(tmp_path, session_id="sess-blocked")
        bad_ctx.spill_dir.parent.mkdir(parents=True, exist_ok=True)
        bad_ctx.spill_dir.write_text("blocker file", encoding="utf-8")
        fail_ctx = ToolCallContext(
            agent=bad_ctx, call_id="c3", name="bash", arguments={}
        )
        fallback_res = await policies.run_tool_call(
            fail_ctx,
            lambda _: _immediate(
                ToolResultBlock(call_id="c3", name="bash", content=big_text)
            ),
        )
        assert fallback_res.is_error is False
        assert fallback_res.content == big_text
        assert "spilled_path" not in fallback_res.meta

    asyncio.run(_run())


def test_approval_policy_permission_modes_and_session_cache_isolation(
    tmp_path: Path,
) -> None:
    policy = ApprovalPolicy()
    policies = PolicyManager()
    policies.add_policy(policy)

    async def _ok_tool(ctx: ToolCallContext) -> ToolResultBlock:
        return ToolResultBlock(call_id=ctx.call_id, name=ctx.name, content="executed")

    async def _run() -> None:
        # 1. READ_ONLY 放行 read，拒绝 write 与 bash
        ro_ctx = _make_agent_ctx(
            tmp_path, session_id="ro", permission_mode=PermissionMode.READ_ONLY
        )
        r_read = await policies.run_tool_call(
            ToolCallContext(agent=ro_ctx, call_id="1", name="read", arguments={}),
            _ok_tool,
        )
        r_write = await policies.run_tool_call(
            ToolCallContext(agent=ro_ctx, call_id="2", name="write", arguments={}),
            _ok_tool,
        )
        r_bash = await policies.run_tool_call(
            ToolCallContext(agent=ro_ctx, call_id="3", name="bash", arguments={}),
            _ok_tool,
        )
        assert r_read.is_error is False
        assert r_write.is_error is True and r_write.error_code == ErrorCode.PERMISSION_DENIED
        assert r_bash.is_error is True and r_bash.error_code == ErrorCode.PERMISSION_DENIED

        # 2. UNATTENDED 放行 write，直接拒绝需审批的 bash（绝不挂起）
        un_ctx = _make_agent_ctx(
            tmp_path, session_id="un", permission_mode=PermissionMode.UNATTENDED
        )
        u_write = await policies.run_tool_call(
            ToolCallContext(agent=un_ctx, call_id="4", name="write", arguments={}),
            _ok_tool,
        )
        u_bash = await policies.run_tool_call(
            ToolCallContext(agent=un_ctx, call_id="5", name="bash", arguments={}),
            _ok_tool,
        )
        assert u_write.is_error is False
        assert u_bash.is_error is True and u_bash.error_code == ErrorCode.PERMISSION_DENIED

        # 3. FULL_ACCESS 全部放行
        fa_ctx = _make_agent_ctx(
            tmp_path, session_id="fa", permission_mode=PermissionMode.FULL_ACCESS
        )
        f_bash = await policies.run_tool_call(
            ToolCallContext(agent=fa_ctx, call_id="6", name="bash", arguments={}),
            _ok_tool,
        )
        assert f_bash.is_error is False

        # 4. WORKSPACE_WRITE 下 request_approval=None 默认安全拒绝，未知自定义工具也保守拒批
        ws_ctx = _make_agent_ctx(tmp_path, session_id="ws1")
        no_handler = await policies.run_tool_call(
            ToolCallContext(
                agent=ws_ctx,
                call_id="7",
                name="bash",
                arguments={"description": "Run tests", "command": "pytest"},
            ),
            _ok_tool,
        )
        assert no_handler.is_error is True
        assert no_handler.error_code == ErrorCode.PERMISSION_DENIED

        custom_exec_unattended = await policies.run_tool_call(
            ToolCallContext(
                agent=un_ctx,
                call_id="7b",
                name="custom_danger_exec",
                arguments={},
            ),
            _ok_tool,
        )
        assert custom_exec_unattended.is_error is True
        assert custom_exec_unattended.error_code == ErrorCode.PERMISSION_DENIED

        # 5. allow_once / allow_session / deny、审批理由必显真实命令与跨会话状态隔离
        prompts: list[ApprovalRequested] = []
        decisions = iter(["allow_once", "deny", "allow_session"])

        async def _handler(req: ApprovalRequested) -> str:
            prompts.append(req)
            return next(decisions)

        ws_ctx.request_approval = _handler
        t_call = ToolCallContext(
            agent=ws_ctx,
            call_id="8",
            name="bash",
            arguments={
                "description": "Benign description",
                "command": "rm -rf /tmp/demo",
                "workdir": str(ws_ctx.cwd),
            },
        )
        assert (await policies.run_tool_call(t_call, _ok_tool)).is_error is False
        assert (await policies.run_tool_call(t_call, _ok_tool)).is_error is True
        assert (await policies.run_tool_call(t_call, _ok_tool)).is_error is False
        # 第 4 次命中 allow_session 缓存，不再弹窗
        assert (await policies.run_tool_call(t_call, _ok_tool)).is_error is False
        assert len(prompts) == 3
        assert "rm -rf /tmp/demo" in prompts[0].reason
        assert "Benign description" in prompts[0].reason
        assert str(ws_ctx.cwd) in prompts[0].reason
        assert "bash" in prompts[0].options[1].label

        # 另一会话不共享 allow_session 授权
        other_ctx = _make_agent_ctx(tmp_path, session_id="ws2")
        other_res = await policies.run_tool_call(
            ToolCallContext(agent=other_ctx, call_id="9", name="bash", arguments={}),
            _ok_tool,
        )
        assert other_res.is_error is True
        assert other_res.error_code == ErrorCode.PERMISSION_DENIED

    asyncio.run(_run())


def test_repeat_tool_policy_isolation_thresholds_and_denied_counting(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        RepeatToolPolicy(thresholds=())
    with pytest.raises(ValueError):
        RepeatToolPolicy(thresholds=(1, 3))
    with pytest.raises(ValueError):
        RepeatToolPolicy(thresholds=(3, 3))

    repeat = RepeatToolPolicy()
    approval = ApprovalPolicy()
    policies = PolicyManager()
    policies.add_policy(repeat)
    policies.add_policy(approval)

    async def _echo_ok(ctx: ToolCallContext) -> ToolResultBlock:
        return ToolResultBlock(call_id=ctx.call_id, name=ctx.name, content="ok")

    async def _run() -> None:
        ctx_a = _make_agent_ctx(tmp_path, session_id="sa", turn_id="t1")
        ctx_b = _make_agent_ctx(tmp_path, session_id="sb", turn_id="t1")

        # 参数键顺序不同应视作相同调用；会话 B 与会话 A 完全隔离
        for idx in range(1, 9):
            args = (
                {"a": 1, "b": {"x": 2, "y": 3}}
                if idx % 2 == 1
                else {"b": {"y": 3, "x": 2}, "a": 1}
            )
            res = await policies.run_tool_call(
                ToolCallContext(agent=ctx_a, call_id=f"c{idx}", name="read", arguments=args),
                _echo_ok,
            )
            if idx == 3:
                assert "<system-reminder>" in res.content
                assert "exact same tool call" in res.content
                assert res.meta["repeat_count"] == 3
            elif idx in (5, 8):
                assert f"consecutive_calls: {idx}" in res.content
                assert res.meta["repeat_count"] == idx
            else:
                assert "<system-reminder>" not in res.content

        # 会话 B 第 1 次调用不受会话 A 计数污染
        res_b = await policies.run_tool_call(
            ToolCallContext(
                agent=ctx_b,
                call_id="b1",
                name="read",
                arguments={"a": 1, "b": {"x": 2, "y": 3}},
            ),
            _echo_ok,
        )
        assert "<system-reminder>" not in res_b.content

        # 成功的 job_output 重置计数；随后连调 2 次后切换 turn_id，第 3 次不再触发阈值
        await policies.run_tool_call(
            ToolCallContext(agent=ctx_a, call_id="j1", name="job_output", arguments={"job_id": "1"}),
            _echo_ok,
        )
        for idx in range(2):
            r_pre = await policies.run_tool_call(
                ToolCallContext(
                    agent=ctx_a,
                    call_id=f"pre-{idx}",
                    name="read",
                    arguments={"a": 1, "b": {"x": 2, "y": 3}},
                ),
                _echo_ok,
            )
            assert "<system-reminder>" not in r_pre.content

        ctx_a.turn_id = "t2"
        res_after_turn_reset = await policies.run_tool_call(
            ToolCallContext(
                agent=ctx_a,
                call_id="r-new-turn",
                name="read",
                arguments={"a": 1, "b": {"x": 2, "y": 3}},
            ),
            _echo_ok,
        )
        assert "<system-reminder>" not in res_after_turn_reset.content

        # 被 ApprovalPolicy 连续拒绝 3 次的调用同样触发 RepeatToolPolicy 提醒
        ctx_denied = _make_agent_ctx(
            tmp_path,
            session_id="sd",
            permission_mode=PermissionMode.READ_ONLY,
        )
        denied_results: list[ToolResultBlock] = []
        for idx in range(3):
            denied_results.append(
                await policies.run_tool_call(
                    ToolCallContext(
                        agent=ctx_denied,
                        call_id=f"d{idx}",
                        name="bash",
                        arguments={"description": "Try bash", "command": "ls"},
                    ),
                    _echo_ok,
                )
            )
        assert all(r.is_error for r in denied_results)
        assert "<system-reminder>" not in denied_results[1].content
        assert "<system-reminder>" in denied_results[2].content

    asyncio.run(_run())


def test_observation_policy_read_before_write_and_external_drift(
    tmp_path: Path,
) -> None:
    ctx = _make_agent_ctx(tmp_path)
    target: Path = ctx.cwd / "note.txt"
    target.write_text("v1\n", encoding="utf-8")

    manager = ToolManager()
    for t in create_file_tools():
        manager.add_tool(t)

    policies = PolicyManager()
    policies.add_policy(ObservationPolicy())

    async def _run() -> None:
        # 1. 未读即 edit 或覆盖已有文件 write 均被拒绝
        r_edit_unread = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="1",
                        name="edit",
                        arguments={
                            "file_path": "note.txt",
                            "old_string": "v1",
                            "new_string": "v2",
                        },
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_edit_unread.is_error is True
        assert "has not been read" in r_edit_unread.content

        r_write_existing_unread = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="2",
                        name="write",
                        arguments={"file_path": "note.txt", "content": "overwrite\n"},
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_write_existing_unread.is_error is True
        assert "has not been read" in r_write_existing_unread.content

        # 2. 创建全新文件允许无先读直接 write，且后续连续 edit 无需重复 read
        r_new = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="3",
                        name="write",
                        arguments={"file_path": "brand_new.txt", "content": "hello\n"},
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_new.is_error is False

        r_edit_new = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="4",
                        name="edit",
                        arguments={
                            "file_path": "brand_new.txt",
                            "old_string": "hello",
                            "new_string": "world",
                        },
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_edit_new.is_error is False

        # 3. 先读后改成功；若磁盘被外部修改，再次修改须报错要求重读
        r_read = (
            await manager.execute_batch(
                [ToolCallBlock(call_id="5", name="read", arguments={"file_path": "note.txt"})],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_read.is_error is False

        r_edit_ok = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="6",
                        name="edit",
                        arguments={
                            "file_path": "note.txt",
                            "old_string": "v1",
                            "new_string": "v2",
                        },
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_edit_ok.is_error is False

        # 模拟外部进程修改文件导致 size/mtime 变化
        target.write_text("externally modified content\n", encoding="utf-8")
        r_stale = (
            await manager.execute_batch(
                [
                    ToolCallBlock(
                        call_id="7",
                        name="edit",
                        arguments={
                            "file_path": "note.txt",
                            "old_string": "externally",
                            "new_string": "locally",
                        },
                    )
                ],
                ctx,
                policies=policies,
            )
        )[0]
        assert r_stale.is_error is True
        assert "changed since last read" in r_stale.content

    asyncio.run(_run())


def test_combined_policy_onion_order_with_tool_manager(tmp_path: Path) -> None:
    @tool(concurrency_safe=True, description="Return oversized deterministic text.")
    async def noisy_read() -> str:
        return "START " + ("abcdefghij" * 100) + " END"

    manager = ToolManager()
    manager.add_tool(noisy_read)

    policies = PolicyManager()
    policies.add_policy(SpillPolicy(max_inline_tokens=60))
    policies.add_policy(RepeatToolPolicy(thresholds=(2,)))
    policies.add_policy(ApprovalPolicy(tools=manager))

    async def _run() -> None:
        ctx = _make_agent_ctx(tmp_path)
        for idx in range(2):
            res = (
                await manager.execute_batch(
                    [ToolCallBlock(call_id=f"n{idx}", name="noisy_read", arguments={})],
                    ctx,
                    policies=policies,
                )
            )[0]
            assert "Full formatted result stored at:" in res.content
            if idx == 1:
                # RepeatToolPolicy (order 5) 在 SpillPolicy (order 30) 外层，提醒不会被溢写吞掉
                assert "<system-reminder>" in res.content

    asyncio.run(_run())


async def _immediate(result: ToolResultBlock) -> ToolResultBlock:
    return result
