import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from vnag.constant import ErrorCode, Role, StopReason
from vnag.object import (
    Message,
    MessageSource,
    ReplayBlockMeta,
    ReplayEnvelope,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from vnag.session import (
    AssistantMessageRecord,
    InvalidForkBoundaryError,
    LogRepairedRecord,
    RenameRecord,
    Session,
    SessionCorruptedError,
    SessionError,
    SessionLockError,
    SessionStore,
    ToolDispatchedRecord,
    ToolResultRecord,
    TurnEndRecord,
)


def _assistant_with_tools(
    calls: list[tuple[str, str]],
    *,
    text: str = "执行工具调用。",
    provider: str = "deepseek",
    model: str = "deepseek-reasoner",
    thinking_sig: str | None = None,
    prefix_digest: str | None = None,
) -> Message:
    blocks: list[ThinkingBlock | TextBlock | ToolCallBlock] = []
    replay_blocks: list[ReplayBlockMeta] = []
    if thinking_sig is not None:
        blocks.append(ThinkingBlock(text="先分析问题"))
        replay_blocks.append(ReplayBlockMeta(kind="thinking", signature=thinking_sig))

    blocks.append(TextBlock(text=text))
    replay_blocks.append(ReplayBlockMeta(kind="text"))

    for call_id, name in calls:
        blocks.append(
            ToolCallBlock(
                call_id=call_id,
                name=name,
                arguments={"path": "a.py"},
                raw_arguments='{"path": "a.py"}',
            )
        )
        replay_blocks.append(ReplayBlockMeta(kind="tool_call"))

    replay = (
        ReplayEnvelope(
            protocol="messages",
            provider=provider,
            model=model,
            prefix_digest=prefix_digest,
            blocks=replay_blocks,
        )
        if thinking_sig is not None
        else None
    )
    return Message(
        role=Role.ASSISTANT,
        blocks=list(blocks),
        source=MessageSource(protocol="messages", provider=provider, model=model),
        replay=replay,
    )


def test_single_writer_file_lock_duplicate_create_and_header_validation(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")

    for bad_id in (
        "",
        ".",
        "..",
        "../escape",
        "a/b",
        "a\\b",
        "C:other",
        "bad\x00id",
        "CON",
        "trailing.",
    ):
        with pytest.raises(ValueError, match="session_id"):
            store.create(session_id=bad_id)

    sess_a: Session = store.create(
        session_id="sess_lock",
        profile="coder",
        name="初始标题",
        cwd=tmp_path,
    )
    try:
        sess_a.set_system_head("静态系统提示词")
        assert sess_a.writable is True
        assert sess_a.profile == "coder"
        assert sess_a.name == "初始标题"

        sess_a.rename("新会话标题")
        assert sess_a.name == "新会话标题"

        with pytest.raises(SessionLockError):
            store.open("sess_lock")

        ro_sess: Session = store.read("sess_lock")
        assert ro_sess.writable is False
        assert ro_sess.last_seq == 2
        assert ro_sess.name == "新会话标题"
        with pytest.raises(RuntimeError, match="只读"):
            ro_sess.start_turn("t1")
    finally:
        sess_a.close()

    raw_committed: bytes = (
        tmp_path / "sessions" / "sess_lock" / "events.jsonl"
    ).read_bytes()
    with pytest.raises(SessionError, match="已存在"):
        store.create(session_id="sess_lock")
    assert (
        tmp_path / "sessions" / "sess_lock" / "events.jsonl"
    ).read_bytes() == raw_committed

    with store.open("sess_lock") as sess_b:
        assert sess_b.writable is True
        assert sess_b.last_seq == 2
        assert sess_b.profile == "coder"
        assert sess_b.name == "新会话标题"
        assert store.list_sessions() == ["sess_lock"]

    # 伪造 header.session_id 与目录名不一致必须被 open/read 拒绝
    mismatch_dir: Path = tmp_path / "sessions" / "dir_a"
    mismatch_dir.mkdir(parents=True)
    header_json = json.dumps(
        {
            "type": "session_header",
            "schema_version": 1,
            "seq": 0,
            "session_id": "other_id",
            "created_at": "2026-12-18T00:00:00Z",
            "cache_key": "other_id",
        }
    )
    (mismatch_dir / "events.jsonl").write_text(header_json + "\n", encoding="utf-8")
    with pytest.raises(SessionCorruptedError, match="不一致"):
        store.read("dir_a")
    with pytest.raises(SessionCorruptedError, match="不一致"):
        store.open("dir_a")


def test_tail_corruption_schema_error_version_check_and_no_newline(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    with store.create(session_id="sess_tail", cwd=tmp_path) as sess:
        sess.set_system_head("System")
        sess.start_turn("t1")
        sess.add_user_message(
            Message(role=Role.USER, blocks=[TextBlock(text="hello")]), turn_id="t1"
        )
        sess.add_assistant_message(
            Message(role=Role.ASSISTANT, blocks=[TextBlock(text="world")]), turn_id="t1"
        )
        sess.end_turn("t1", StopReason.END_TURN)
        events_file: Path = sess.events_path

    # 1. 合法尾行缺失末尾换行符 -> 正常加载不误报修复，续写自动补换行
    events_file.write_bytes(events_file.read_bytes().rstrip(b"\n"))
    with store.open("sess_tail") as no_nl:
        assert no_nl.last_seq == 5
        assert not any(isinstance(r, LogRepairedRecord) for r in no_nl.records)
        no_nl.select_model("deepseek", "deepseek-chat")
    for line in events_file.read_text(encoding="utf-8").splitlines():
        json.loads(line)

    # 2. 语法完整但缺必填字段的尾行 -> 抛 SessionCorruptedError 且原文件一字节不动
    raw_valid: bytes = events_file.read_bytes()
    bad_schema_tail: bytes = (
        json.dumps(
            {
                "seq": 7,
                "ts": "2026-12-18T00:00:00Z",
                "type": "tool_dispatched",
                "call_id": "c1",
            }
        ).encode()
        + b"\n"
    )
    events_file.write_bytes(raw_valid + bad_schema_tail)
    raw_with_bad_schema: bytes = events_file.read_bytes()
    with pytest.raises(SessionCorruptedError, match="Schema 校验失败"):
        store.open("sess_tail")
    assert events_file.read_bytes() == raw_with_bad_schema

    # 3. 未换行半截 JSON 尾行 -> 只读不修改，持写锁恢复截断并追加 log_repaired
    corrupt_tail: bytes = b'{"seq": 7, "type": "user_message", "broken": '
    events_file.write_bytes(raw_valid + corrupt_tail)
    raw_before: bytes = events_file.read_bytes()

    ro: Session = store.read("sess_tail")
    assert ro.last_seq == 6
    assert events_file.read_bytes() == raw_before

    with store.open("sess_tail") as recovered:
        assert recovered.last_seq == 7
        last_rec = recovered.records[-1]
        assert isinstance(last_rec, LogRepairedRecord)
        assert last_rec.truncated_bytes == len(corrupt_tail)
        recovered.select_model("deepseek", "deepseek-chat", reasoning_effort="high")

    lines: list[str] = events_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 9
    for line in lines:
        json.loads(line)

    # 4. 不支持的未来 schema_version 明确报错
    future_dir: Path = tmp_path / "sessions" / "sess_v2"
    future_dir.mkdir(parents=True)
    (future_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "type": "session_header",
                "schema_version": 2,
                "seq": 0,
                "session_id": "sess_v2",
                "created_at": "2026-12-18T00:00:00Z",
                "cache_key": "sess_v2",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SessionCorruptedError, match="schema_version=2"):
        store.read("sess_v2")


def test_middle_line_corruption_fails_loud(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    with store.create(session_id="sess_mid") as sess:
        sess.set_system_head("System")
        sess.select_model("deepseek", "deepseek-chat")
        events_file: Path = sess.events_path

    lines: list[str] = events_file.read_text(encoding="utf-8").splitlines()
    lines[1] = "{not-valid-json"
    events_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SessionCorruptedError, match="第 2 行"):
        store.open("sess_mid")


@pytest.mark.parametrize(
    "crash_point",
    [
        "after_turn_start_empty",
        "after_assistant_message",
        "after_tool_dispatched",
        "after_partial_tool_result",
        "after_all_tool_results_before_turn_end",
    ],
)
def test_crash_gaps_all_commit_boundaries_and_idempotent_reopen(
    tmp_path: Path,
    crash_point: str,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    sid: str = f"gap_{crash_point}"
    with store.create(session_id=sid) as sess:
        sess.set_system_head("System")
        sess.start_turn("t1")
        if crash_point != "after_turn_start_empty":
            sess.add_user_message(
                Message(role=Role.USER, blocks=[TextBlock(text="run tools")]),
                turn_id="t1",
            )
            sess.add_assistant_attempt(
                "att_1",
                [TextBlock(text="流式中断半成品，不该进模型历史")],
                turn_id="t1",
                reason="network_drop",
            )
            sess.add_assistant_message(
                _assistant_with_tools([("c1", "bash"), ("c2", "write")]),
                turn_id="t1",
                attempt_id="att_2",
            )
        if crash_point in {
            "after_tool_dispatched",
            "after_partial_tool_result",
            "after_all_tool_results_before_turn_end",
        }:
            sess.mark_tool_dispatched("c1", "bash", turn_id="t1")
        if crash_point in {
            "after_partial_tool_result",
            "after_all_tool_results_before_turn_end",
        }:
            sess.add_tool_result(
                ToolResultBlock(call_id="c1", name="bash", content="ok1"),
                turn_id="t1",
            )
        if crash_point == "after_all_tool_results_before_turn_end":
            sess.add_tool_result(
                ToolResultBlock(call_id="c2", name="write", content="ok2"),
                turn_id="t1",
            )

    with store.open(sid) as recovered:
        assert isinstance(recovered.records[-1], TurnEndRecord)
        assert recovered.records[-1].stop_reason == StopReason.ERROR
        seq_after_first_recovery: int = recovered.last_seq

        if crash_point == "after_turn_start_empty":
            assert [m.role for m in recovered.get_messages()] == [Role.SYSTEM]
        else:
            tool_results: list[ToolResultRecord] = [
                rec for rec in recovered.records if isinstance(rec, ToolResultRecord)
            ]
            assert len(tool_results) == 2
            by_id: dict[str, ToolResultBlock] = {
                rec.result.call_id: rec.result for rec in tool_results
            }

            if crash_point == "after_assistant_message":
                assert by_id["c1"].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH
                assert by_id["c2"].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH
            elif crash_point == "after_tool_dispatched":
                assert by_id["c1"].error_code == ErrorCode.TOOL_OUTCOME_UNKNOWN
                assert by_id["c2"].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH
            elif crash_point == "after_partial_tool_result":
                assert by_id["c1"].is_error is False
                assert by_id["c2"].error_code == ErrorCode.ABORTED_BEFORE_DISPATCH
            elif crash_point == "after_all_tool_results_before_turn_end":
                assert by_id["c1"].is_error is False
                assert by_id["c2"].is_error is False

            msgs: list[Message] = recovered.get_messages()
            assert all("流式中断半成品" not in m.text for m in msgs)
            assert [m.role for m in msgs] == [
                Role.SYSTEM,
                Role.USER,
                Role.ASSISTANT,
                Role.TOOL,
                Role.TOOL,
            ]

    with store.open(sid) as reopened:
        assert reopened.last_seq == seq_after_first_recovery


def test_strict_state_machine_guards_and_deep_immutability(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")

    with store.create(session_id="sess_guards") as sess:
        sess.set_system_head("Static Head")
        # 禁止追加第二条 system_head 破坏冻结前缀
        with pytest.raises(ValueError, match="system_head"):
            sess.set_system_head("Changed Head")

        sess.start_turn("t1")
        # 禁止嵌套开启轮次与错配结束轮次
        with pytest.raises(ValueError, match="尚未闭合"):
            sess.start_turn("t2")
        with pytest.raises(ValueError, match="不匹配"):
            sess.end_turn("t_wrong", StopReason.END_TURN)

        # 同条助手消息内重复 call_id 拒绝
        with pytest.raises(ValidationError, match="重复 call_id"):
            sess.add_assistant_message(
                _assistant_with_tools([("dup", "read"), ("dup", "read")]),
                turn_id="t1",
            )

        asst_msg = _assistant_with_tools(
            [("c1", "read")],
            provider="anthropic",
            model="claude-sonnet-4-5",
            thinking_sig="sig-ant-1",
            prefix_digest="sha256:p1",
        )
        asst_rec = sess.add_assistant_message(asst_msg, turn_id="t1")

        # 外部篡改原始入参、append 返回值与 records 视图均不影响内存与后续读取
        asst_msg.blocks.clear()
        asst_rec.message.blocks.clear()
        snapshot_rec = sess.records[-1]
        assert isinstance(snapshot_rec, AssistantMessageRecord)
        snapshot_rec.message.blocks.clear()

        fresh_msgs = sess.get_messages()
        assert len(fresh_msgs[1].blocks) == 3
        assert fresh_msgs[1].replay is not None
        assert fresh_msgs[1].replay.blocks[0].signature == "sig-ant-1"

        # 未闭合时重复声明相同 call_id 拒绝
        with pytest.raises(ValueError, match="重复声明"):
            sess.add_assistant_message(
                _assistant_with_tools([("c1", "read")]),
                turn_id="t1",
            )

        # 未结算工具禁止提前闭合轮次
        with pytest.raises(ValueError, match="未结算工具调用"):
            sess.end_turn("t1", StopReason.END_TURN)

        # 错误工具名或轮次的 dispatch / result 拒绝
        with pytest.raises(ValueError, match="名称"):
            sess.mark_tool_dispatched("c1", "wrong_tool", turn_id="t1")
        with pytest.raises(ValueError, match="轮次"):
            sess.mark_tool_dispatched("c1", "read", turn_id="t_other")

        sess.mark_tool_dispatched("c1", "read", turn_id="t1")
        with pytest.raises(ValueError, match="重复写入 tool_dispatched"):
            sess.mark_tool_dispatched("c1", "read", turn_id="t1")

        tr_block = ToolResultBlock(call_id="c1", name="read", content="A" * 5000)
        tr_rec = sess.add_tool_result(tr_block, turn_id="t1")
        tr_block.content = "mutated_input"

        # 已结算后重复写入 result 或 dispatch 拒绝
        with pytest.raises(ValueError, match="孤立或重复"):
            sess.add_tool_result(
                ToolResultBlock(call_id="c1", name="read", content="again"),
                turn_id="t1",
            )
        with pytest.raises(ValueError, match="活动态"):
            sess.mark_tool_dispatched("c1", "read", turn_id="t1")

        t1_end = sess.end_turn("t1", StopReason.END_TURN)

        # 剪枝不改旧行且仅覆盖 get_messages() 视图
        raw_before: list[str] = sess.events_path.read_text(encoding="utf-8").splitlines()
        sess.prune_tool_result(tr_rec.seq, "c1", "A...<pruned>...A", 5000)
        raw_after: list[str] = sess.events_path.read_text(encoding="utf-8").splitlines()
        assert raw_after[: len(raw_before)] == raw_before

        tool_msgs = [m for m in sess.get_messages() if m.role == Role.TOOL]
        assert tool_msgs[0].tool_results[0].content == "A...<pruned>...A"
        assert tool_msgs[0].tool_results[0].meta["pruned"] is True
        stored_tr = [r for r in sess.records if isinstance(r, ToolResultRecord)][0]
        assert stored_tr.result.content == "A" * 5000

        # 压缩检查点投影
        sess.add_compaction(t1_end.seq, "<summary>第一轮已完成</summary>")
        sess.start_turn("t2")
        sess.add_user_message(
            Message(role=Role.USER, blocks=[TextBlock(text="第二轮任务")]),
            turn_id="t2",
        )
        sess.end_turn("t2", StopReason.END_TURN)

        compacted: list[Message] = sess.get_messages()
        assert [m.role for m in compacted] == [Role.SYSTEM, Role.USER, Role.USER]
        assert compacted[0].text == "Static Head"
        assert compacted[1].text == "<summary>第一轮已完成</summary>"
        assert compacted[2].text == "第二轮任务"


def test_fork_boundaries_call_id_reuse_and_exact_message_parity(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")

    with store.create(
        session_id="parent",
        profile="coder",
        name="主会话",
        cwd=tmp_path,
    ) as parent:
        parent.set_system_head("System Head")
        parent.append_runtime_context("<runtime-context>cwd=/repo</runtime-context>", "d1")
        parent.select_model("deepseek", "deepseek-chat", reasoning_effort="medium")
        parent.rename("主会话-改名后")

        t1_start = parent.start_turn("t1")
        parent.add_user_message(
            Message(role=Role.USER, blocks=[TextBlock(text="检查文件")]),
            turn_id="t1",
        )
        asst_tool = parent.add_assistant_message(
            _assistant_with_tools([("a", "read"), ("b", "grep")]),
            turn_id="t1",
        )
        td1 = parent.mark_tool_dispatched("a", "read", turn_id="t1")
        tr1 = parent.add_tool_result(
            ToolResultBlock(call_id="a", name="read", content="r1"),
            turn_id="t1",
        )
        tr2 = parent.add_tool_result(
            ToolResultBlock(call_id="b", name="grep", content="r2"),
            turn_id="t1",
        )
        expected_at_tr2: list[Message] = parent.get_messages()

        parent.add_assistant_message(
            Message(role=Role.ASSISTANT, blocks=[TextBlock(text="检查完毕")]),
            turn_id="t1",
        )
        t1_end = parent.end_turn("t1", StopReason.END_TURN)
        expected_at_t1_end: list[Message] = parent.get_messages()

        # Turn 2 复用相同 call_id="a"
        parent.start_turn("t2")
        parent.add_user_message(
            Message(role=Role.USER, blocks=[TextBlock(text="第二轮复用 call_id")]),
            turn_id="t2",
        )
        t2_asst = parent.add_assistant_message(
            _assistant_with_tools([("a", "read")], text="再次调用"),
            turn_id="t2",
        )
        parent.add_tool_result(
            ToolResultBlock(call_id="a", name="read", content="r3"),
            turn_id="t2",
        )
        t2_end = parent.end_turn("t2", StopReason.END_TURN)
        expected_at_t2_end: list[Message] = parent.get_messages()

        for bad_seq in (
            -1,
            parent.last_seq + 1,
            t1_start.seq,
            asst_tool.seq,
            td1.seq,
            tr1.seq,
            t2_asst.seq,
        ):
            with pytest.raises(InvalidForkBoundaryError):
                store.fork("parent", up_to_seq=bad_seq, require_closed_turn=False)

        with pytest.raises(InvalidForkBoundaryError, match="尚未闭合"):
            store.fork("parent", up_to_seq=tr2.seq)

        with store.fork("parent", up_to_seq=t1_end.seq, new_session_id="child_t1") as child:
            assert child.header.parent_session_id == "parent"
            assert child.header.seed_length == t1_end.seq
            assert child.header.fork_from_seq == t1_end.seq
            assert child.cache_key == parent.cache_key
            assert child.profile == "coder"
            assert child.name == "主会话-改名后"
            assert child.get_messages() == expected_at_t1_end

        with store.fork("parent", up_to_seq=t2_end.seq, new_session_id="child_t2") as child2:
            assert child2.get_messages() == expected_at_t2_end

        with store.fork(
            "parent",
            up_to_seq=tr2.seq,
            new_session_id="child_mid_balanced",
            require_closed_turn=False,
        ) as mid_child:
            assert mid_child.cache_key == parent.cache_key
            assert isinstance(mid_child.records[-1], TurnEndRecord)
            assert mid_child.get_messages() == expected_at_tr2

        with store.fork("parent", up_to_seq=0, new_session_id="child_zero") as zero_child:
            assert zero_child.last_seq == 0
            assert zero_child.cache_key == parent.cache_key
            assert zero_child.profile == "coder"
            assert any(isinstance(r, RenameRecord) for r in parent.records)

        # 验证手工写入孤立 tool_dispatched 会在读盘时被状态机直接拒绝
        orphan_line = (
            ToolDispatchedRecord(
                seq=parent.last_seq + 1,
                ts="2026-12-18T00:00:00Z",
                turn_id="t2",
                call_id="a",
                name="read",
            ).model_dump_json()
            + "\n"
        )
        with parent.events_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(orphan_line)

        with pytest.raises(SessionCorruptedError, match="未处于活动态"):
            store.read("parent")
