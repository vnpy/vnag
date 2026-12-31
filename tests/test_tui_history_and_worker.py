from contextlib import closing
from functools import partial
import os
from pathlib import Path
from queue import Queue
from threading import Thread
import time
from unittest.mock import Mock

import pytest

from vnag.constant import Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import AskPayload
from vnag.object import Message, Session, ToolCall, ToolResult
from vnag.policy import PathPolicy
from vnag.tui import history
from vnag.tui.worker import (
    ApproveRequested,
    AskUserRequested,
    InteractionGate,
    ToolCardFinished,
    ToolCardStarted,
    TuiTurnTracer,
    WorkerEvent,
    count_diff_changes,
)


def test_prompt_history_fresh_lock_preserves_disk_and_stale_lock_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = history.PromptHistory(tmp_path, max_entries=2)
    prompts.record("磁盘第一条")
    prompts.record("磁盘第二条")
    path = tmp_path / history.PROMPT_HISTORY_FILENAME
    saved = path.read_bytes()
    lock = path.with_suffix(path.suffix + ".lock")
    lock.touch()

    # 仍使用真实排它锁，仅令等待预算为零。
    file_lock = history._file_lock
    monkeypatch.setattr(history, "_file_lock", partial(file_lock, timeout=0.0))
    prompts.record("本终端暂存")
    prompts.record("本终端暂存")
    assert prompts.entries == ["磁盘第二条", "本终端暂存"]
    assert path.read_bytes() == saved
    assert lock.is_file()

    old = time.time() - 120
    os.utime(lock, (old, old))
    prompts.record("接续成功")
    assert not lock.exists()
    assert history.PromptHistory(tmp_path).entries == ["磁盘第二条", "接续成功"]
    assert prompts.entries == ["磁盘第二条", "接续成功"]


def test_history_and_live_cards_pair_legacy_empty_ids_in_order(tmp_path: Path) -> None:
    calls = [
        ToolCall(id="", name="read", arguments={"file_path": "一.txt"}),
        ToolCall(id="", name="read", arguments={"file_path": "二.txt"}),
        ToolCall(id="pending", name="glob", arguments={"pattern": "*.txt"}),
    ]
    completed = [
        ToolResult(id="", name="read", content="第一份正文"),
        ToolResult(id="", name="read", content="第二份读取失败", is_error=True),
        ToolResult(id="orphan", name="grep", content="没有对应调用"),
    ]
    session = Session(
        id="offline-history", profile="测试助手", name="配对测试",
        messages=[
            Message(role=Role.ASSISTANT, tool_calls=calls),
            Message(role=Role.USER, tool_results=completed),
        ],
    )
    entry, = history.project_session_history(session, cwd=tmp_path)
    assert [card.status for card in entry.tools] == ["completed", "failed", "pending"]
    assert "一.txt" in entry.tools[0].input_preview
    assert "二.txt" in entry.tools[1].input_preview
    assert [card.output_preview for card in entry.tools] == ["第一份正文", "第二份读取失败", ""]

    events: list[WorkerEvent] = []
    tracer = TuiTurnTracer(
        session_id=session.id, profile_name=session.profile,
        cwd=tmp_path, log_dir=tmp_path, post_event=events.append,
    )
    tracer.begin_turn(4)
    for call in calls:
        tracer.on_tool_start(call)
    for result in completed:
        tracer.on_tool_end(result)
    tracer.close_unfinished_cards()
    tracer.on_tool_end(ToolResult(id="pending", name="glob", content="迟到结果"))

    started = [event for event in events if isinstance(event, ToolCardStarted)]
    finished = [event for event in events if isinstance(event, ToolCardFinished)]
    assert len({event.card_id for event in started}) == 3
    assert [event.card_id for event in finished] == [event.card_id for event in started]
    assert [event.turn_id for event in finished] == [4, 4, 4]
    assert [event.success for event in finished] == [True, False, False]
    assert [event.output_preview for event in finished] == ["第一份正文", "第二份读取失败", "已中止"]


def test_cancel_pending_interactions_and_ignore_late_approval(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    events: Queue[WorkerEvent] = Queue()
    decisions: Queue[bool] = Queue()
    answers: Queue[str] = Queue()
    gate = InteractionGate(cwd=workspace, permission_mode="ask", post_event=events.put)
    prompt = AskPayload(question="是否继续本轮操作？")
    call = ToolCall(id="write-1", name="write", arguments={"file_path": "test.txt", "content": "离线样本"})
    gateway = Mock(spec=BaseGateway)

    with closing(AgentEngine(gateway, gateway_name="Offline", home_dir=home, mcp_configs={})) as engine:
        engine.init()
        profile = engine.get_profile("聊天助手")
        assert profile is not None
        agent = engine.create_agent(profile, path_policy=policy)
        approve = gate.create_approve_callback(agent)

        def record_approval(count: int = 1) -> None:
            for _ in range(count):
                decisions.put(approve(call))

        def record_answer() -> None:
            for _ in range(2):
                answers.put(gate.ask_user(prompt))

        gate.begin_turn(41)
        approvals = Thread(target=record_approval, args=(2,), daemon=True)
        questions = Thread(target=record_answer, daemon=True)
        approvals.start()
        questions.start()
        try:
            pending = [events.get(timeout=3), events.get(timeout=3)]
            approval, = [event for event in pending if isinstance(event, ApproveRequested)]
            question, = [event for event in pending if isinstance(event, AskUserRequested)]
            assert approval.turn_id == question.turn_id == 41
            assert gate.has_pending

            gate.cancel_all()
            # 等待中的请求和取消后同轮新发起的请求都必须立即返回。
            for _ in range(2):
                assert decisions.get(timeout=3) is False
                assert answers.get(timeout=3) == ""
            assert not gate.has_pending
            assert events.empty()
        finally:
            gate.cancel_all()
            approvals.join(3)
            questions.join(3)
        assert not approvals.is_alive() and not questions.is_alive()

        gate.begin_turn(42)
        assert not gate.resolve_approve(approval.request_id, approval.tool_name, "allow_always")
        assert not gate.resolve_ask(question.request_id, "迟到答复")
        next_approval = Thread(target=record_approval, daemon=True)
        next_approval.start()
        try:
            event = events.get(timeout=3)
            assert isinstance(event, ApproveRequested)
            assert event.turn_id == 42 and event.request_id != approval.request_id
            assert gate.resolve_approve(event.request_id, event.tool_name, "allow_once")
            assert decisions.get(timeout=3) is True
        finally:
            gate.cancel_all()
            next_approval.join(3)
        assert not next_approval.is_alive()


def test_undeliverable_worker_events_release_both_waiters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.worker import StreamTextChunk

    home = tmp_path / "runtime"
    gateway = Mock(spec=BaseGateway)
    with closing(AgentEngine(gateway, gateway_name="Offline", home_dir=home, mcp_configs={})) as engine:
        engine.init()
        profile = engine.get_profile("聊天助手")
        assert profile is not None
        agent = engine.create_agent(profile, path_policy=PathPolicy(cwd=tmp_path, home_dir=home))
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=tmp_path, permission_mode="ask")
        delivery = Mock(side_effect=[False, RuntimeError("界面已关闭"), False])
        monkeypatch.setattr(app, "post_message", delivery)
        gate = app._gate
        gate.begin_turn(1)
        approve = gate.create_approve_callback(agent)
        result: Queue[tuple[bool, str]] = Queue()

        def request_interaction() -> None:
            allowed = approve(ToolCall(id="edit", name="write", arguments={"file_path": "a", "content": "内容"}))
            answer = gate.ask_user(AskPayload(question="下一步？"))
            result.put((allowed, answer))

        waiter = Thread(target=request_interaction, daemon=True)
        waiter.start()
        try:
            assert result.get(timeout=3) == (False, "")
            app._post_worker_event(StreamTextChunk(turn_id=1, kind="content", text="迟到正文"))
            assert delivery.call_count == 3
            assert not gate.has_pending
        finally:
            gate.cancel_all()
            waiter.join(3)
        assert not waiter.is_alive()


def test_activity_rate_waits_for_minimum_elapsed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")
    from vnag.tui import status

    # 仅改变活动条的时钟，避免等待实际定时器或影响事件循环。
    clock = Mock()
    monkeypatch.setattr(status, "time", clock)
    activity = status.ActivityBar()
    monkeypatch.setattr(activity, "set_interval", Mock())
    clock.monotonic.return_value = 10.0
    activity.start()
    try:
        activity.add_output_tokens(12)
        clock.monotonic.return_value = 10.1
        activity.set_phase("生成中")
        assert "tok/s" not in str(activity.render())
        clock.monotonic.return_value = 10.5
        activity.set_queued_steers(2)
        text = str(activity.render())
        assert "24 tok/s" in text and "排队转向 2" in text
    finally:
        activity.stop()
    assert not activity.active


@pytest.mark.parametrize(
    ("old_line", "new_line"),
    [("old_a = 1", "new_a = 10"), ("-- item", "++ item"), ("--", "++")],
)
def test_history_and_live_cards_project_edit_and_apply_patch_diff_stats(
    tmp_path: Path, old_line: str, new_line: str,
) -> None:
    patch_text = "\n".join([
        "*** Begin Patch",
        "*** Update File: demo.py",
        "@@",
        f"-{old_line}",
        "-old_b = 2",
        f"+{new_line}",
        "*** End Patch",
    ])
    calls = [
        ToolCall(
            id="e1",
            name="edit",
            arguments={"file_path": "note.txt", "old_string": old_line, "new_string": f"{new_line}\ngamma"},
        ),
        ToolCall(id="p1", name="apply_patch", arguments={"input": patch_text}),
        ToolCall(id="r1", name="read", arguments={"file_path": "note.txt"}),
    ]
    results = [
        ToolResult(id="e1", name="edit", content="已修改"),
        ToolResult(id="p1", name="apply_patch", content="Patch stopped after 1 of 2 operations."),
        ToolResult(id="r1", name="read", content="alpha"),
    ]
    session = Session(
        id="diff-stats-history",
        profile="测试助手",
        name="编辑统计测试",
        messages=[
            Message(role=Role.ASSISTANT, tool_calls=calls),
            Message(role=Role.USER, tool_results=results),
        ],
    )
    entry, = history.project_session_history(session, cwd=tmp_path)
    assert [(card.name, card.status, card.is_diff, card.diff_stats) for card in entry.tools] == [
        ("edit", "completed", True, (2, 1)),
        ("apply_patch", "failed", True, (1, 2)),
        ("read", "completed", False, None),
    ]

    events: list[WorkerEvent] = []
    tracer = TuiTurnTracer(
        session_id=session.id, profile_name=session.profile,
        cwd=tmp_path, log_dir=tmp_path, post_event=events.append,
    )
    tracer.begin_turn(1)
    for call in calls:
        tracer.on_tool_start(call)
    assert [(event.name, event.is_diff, event.diff_stats) for event in events if isinstance(event, ToolCardStarted)] == [
        ("edit", True, (2, 1)),
        ("apply_patch", True, (1, 2)),
        ("read", False, None),
    ]


def test_diff_stats_count_header_like_lines_in_added_files() -> None:
    patch = "*** Begin Patch\n*** Add File: demo.txt\n+++ item\n+++\n*** End Patch"
    assert count_diff_changes(patch) == (2, 0)


def test_diff_stats_skip_unified_diff_file_headers_between_changes() -> None:
    diff_text = "\n".join([
        "diff --git a/one.txt b/one.txt",
        "--- a/one.txt",
        "+++ b/one.txt",
        "@@ -1 +1 @@",
        "--- item",
        "+++ item",
        "diff --git a/two.txt b/two.txt",
        "--- a/two.txt",
        "+++ b/two.txt",
        "@@ -1 +1 @@",
        "---",
        "+++",
    ])
    assert count_diff_changes(diff_text) == (2, 2)


def test_tui_file_escalation_requires_explicit_one_time_confirmation(tmp_path: Path) -> None:
    events: Queue[WorkerEvent] = Queue()
    gate = InteractionGate(cwd=tmp_path, permission_mode="auto_edits", post_event=events.put)
    call = ToolCall(id="x", name="write", arguments={
        "file_path": "../note", "content": "ok", "sandbox_permissions": "danger-full-access", "justification": "导出文件",
    })
    decisions: Queue[bool] = Queue()
    with closing(AgentEngine(Mock(spec=BaseGateway), gateway_name="Offline", home_dir=tmp_path / "home")) as engine:
        engine.init()
        profile = engine.get_profile("聊天助手")
        assert profile is not None
        agent = engine.create_agent(profile, path_policy=PathPolicy(cwd=tmp_path))
        approve = gate.create_approve_callback(agent, escalation=True)
        for answer in ("deny", "allow_once", "allow_always"):
            worker = Thread(target=lambda: decisions.put(approve(call)), daemon=True)
            worker.start()
            event = events.get(timeout=2)
            assert isinstance(event, ApproveRequested) and event.single_use
            assert "danger-full-access" in event.summary and "../note" in event.summary
            assert "导出文件" in event.summary
            assert gate.resolve_approve(event.request_id, call.name, answer)
            worker.join(timeout=2)
            assert decisions.get(timeout=2) is (answer == "allow_once")
