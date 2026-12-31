from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Literal
from unittest.mock import patch
import warnings

import pytest

import vnag.agent as agent_mod
from vnag.agent import MAX_TOOL_CONCURRENCY, AgentTool, TaskAgent
from vnag.constant import DeltaEvent, FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, build_tool_call
from vnag.local import tool
from vnag.object import (
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    ToolError,
    ToolResult,
    ToolSchema,
    Usage,
)
from vnag.policy import PathPolicy, get_active_path_policy, use_path_policy
from vnag.tracer import remove_file_sink
from vnag.utility import get_active_home_dir, use_home_dir

type StreamSource = Iterable[Delta] | Callable[[Request], Iterable[Delta]]


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"

    def __init__(self, streams: list[StreamSource] | None = None) -> None:
        self.streams: list[StreamSource] = list(streams or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="", content="", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        source: StreamSource = self.streams.pop(0)
        if callable(source):
            yield from source(request)
        else:
            yield from source

    def list_models(self) -> list[ModelInfo]:
        return []


def test_consecutive_readonly_tools_run_concurrently_and_settle_in_request_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier: threading.Barrier = threading.Barrier(3, timeout=5)
    c3_done: threading.Event = threading.Event()
    c2_done: threading.Event = threading.Event()
    finish_order: list[str] = []
    lock: threading.Lock = threading.Lock()
    worker_threads: set[int] = set()

    @tool(name="parallel-read", concurrency_safe=True)
    def parallel_read(tag: str) -> str:
        with lock:
            worker_threads.add(threading.get_ident())
        # 所有 3 个调用必须同时到达屏障才能继续，确定性证明并发执行
        barrier.wait()
        if tag == "c2":
            assert c3_done.wait(timeout=5)
        elif tag == "c1":
            assert c2_done.wait(timeout=5)

        with lock:
            finish_order.append(tag)
        if tag == "c3":
            c3_done.set()
        elif tag == "c2":
            c2_done.set()
        return f"val:{tag}"

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="r-1",
                    tool_calls=[
                        ToolCall(id="id-1", name=parallel_read.name, arguments={"tag": "c1"}),
                        ToolCall(id="id-2", name=parallel_read.name, arguments={"tag": "c2"}),
                        ToolCall(id="id-3", name=parallel_read.name, arguments={"tag": "c3"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="r-2",
                    content="全部读取完成。",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(parallel_read)

    profile: Profile = Profile(
        name="并发只读",
        prompt="系统",
        tools=[parallel_read.name],
        max_iterations=3,
    )
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")

    traced_end_ids: list[str] = []
    orig_on_tool_end = agent.tracer.on_tool_end

    def _spy_on_tool_end(res: ToolResult) -> None:
        traced_end_ids.append(res.id)
        orig_on_tool_end(res)

    monkeypatch.setattr(agent.tracer, "on_tool_end", _spy_on_tool_end)

    try:
        deltas: list[Delta] = list(agent.stream("并行读取三个对象"))
    finally:
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert len(worker_threads) == 3
    assert finish_order == ["c3", "c2", "c1"]

    events: list[DeltaEvent | None] = [d.event for d in deltas if d.event is not None]
    assert events == [
        DeltaEvent.TOOL_START,
        DeltaEvent.TOOL_START,
        DeltaEvent.TOOL_START,
        DeltaEvent.TOOL_END,
        DeltaEvent.TOOL_END,
        DeltaEvent.TOOL_END,
    ]
    assert traced_end_ids == ["id-1", "id-2", "id-3"]

    tool_results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [(r.id, r.content, r.is_error) for r in tool_results] == [
        ("id-1", "val:c1", False),
        ("id-2", "val:c2", False),
        ("id-3", "val:c3", False),
    ]


def test_concurrent_pool_respects_max_tool_concurrency_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_max_workers: list[int | None] = []
    real_executor_cls = ThreadPoolExecutor

    def _spy_executor(*args: Any, **kwargs: Any) -> ThreadPoolExecutor:
        observed_max_workers.append(kwargs.get("max_workers"))
        return real_executor_cls(*args, **kwargs)

    monkeypatch.setattr(agent_mod, "ThreadPoolExecutor", _spy_executor)

    total_calls: int = MAX_TOOL_CONCURRENCY + 4
    first_wave_barrier: threading.Barrier = threading.Barrier(
        MAX_TOOL_CONCURRENCY,
        timeout=5,
    )
    lock: threading.Lock = threading.Lock()
    active: int = 0
    peak_active: int = 0
    entered: int = 0

    @tool(name="bounded-read", concurrency_safe=True)
    def bounded_read(index: int) -> str:
        nonlocal active, peak_active, entered
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            my_slot: int = entered
            entered += 1

        try:
            if my_slot < MAX_TOOL_CONCURRENCY:
                first_wave_barrier.wait()
            return f"ok-{index}"
        finally:
            with lock:
                active -= 1

    calls: list[ToolCall] = [
        ToolCall(id=f"b-{i}", name=bounded_read.name, arguments={"index": i})
        for i in range(total_calls)
    ]
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [Delta(id="b1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="b2", content="完成", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(bounded_read)

    agent: TaskAgent = engine.create_agent(
        Profile(name="有界并发", prompt="系统", tools=[bounded_read.name]),
        save=False,
    )
    agent.set_model("mock")
    try:
        list(agent.stream("测试有界并发"))
    finally:
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert observed_max_workers == [MAX_TOOL_CONCURRENCY]
    assert peak_active == MAX_TOOL_CONCURRENCY
    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [r.content for r in results] == [f"ok-{i}" for i in range(total_calls)]


def test_write_unknown_mcp_and_agent_tool_act_as_serial_barriers(tmp_path: Path) -> None:
    wave1_barrier: threading.Barrier = threading.Barrier(2, timeout=5)
    wave2_barrier: threading.Barrier = threading.Barrier(2, timeout=5)
    trace: list[str] = []
    lock: threading.Lock = threading.Lock()

    @tool(name="safe-read", concurrency_safe=True)
    def safe_read(wave: int, label: str) -> str:
        with lock:
            trace.append(f"start:{label}")
        if wave == 1:
            wave1_barrier.wait()
        elif wave == 2:
            wave2_barrier.wait()
        with lock:
            trace.append(f"end:{label}")
        return f"read:{label}"

    @tool(name="write-barrier", concurrency_safe=False)
    def write_barrier(label: str) -> str:
        with lock:
            trace.append(f"write:{label}")
        return f"wrote:{label}"

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="mix-1",
                    tool_calls=[
                        ToolCall(id="c1", name=safe_read.name, arguments={"wave": 1, "label": "r1"}),
                        ToolCall(id="c2", name=safe_read.name, arguments={"wave": 1, "label": "r2"}),
                        ToolCall(id="c3", name=write_barrier.name, arguments={"label": "w1"}),
                        ToolCall(id="c4", name=safe_read.name, arguments={"wave": 2, "label": "r3"}),
                        ToolCall(id="c5", name=safe_read.name, arguments={"wave": 2, "label": "r4"}),
                        ToolCall(id="c6", name="no_such_tool", arguments={}),
                        ToolCall(id="c7", name=safe_read.name, arguments={"wave": 3, "label": "r5"}),
                        ToolCall(id="c8", name="delegate", arguments={"task": "hi", "agent": "agent_sub-helper"}),
                        ToolCall(id="c9", name=safe_read.name, arguments={"wave": 4, "label": "r6"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="sub-1", content="子结果", finish_reason=FinishReason.STOP)],
            [Delta(id="mix-2", content="完成", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(safe_read)
    engine.register_tool(write_barrier)

    sub_profile: Profile = Profile(name="子助手", prompt="子系统", tools=[])
    sub_tool: AgentTool = AgentTool(engine, sub_profile, model="mock-sub", name="sub_helper")
    engine.register_tool(sub_tool)

    # 模拟一个已注册 MCP 工具名称，验证引擎不将其标为并发安全
    engine._mcp_schemas["demo_remote"] = ToolSchema(
        name="demo_remote",
        description="mock mcp",
        parameters={},
    )
    assert engine.is_tool_concurrency_safe(safe_read.name) is True
    assert engine.is_tool_concurrency_safe(write_barrier.name) is False
    assert engine.is_tool_concurrency_safe("demo_remote") is False
    assert engine.is_tool_concurrency_safe(sub_tool.name) is False
    assert engine.is_tool_concurrency_safe("get_skill") is False
    assert engine.is_tool_concurrency_safe("no_such_tool") is False

    profile: Profile = Profile(
        name="混合波次",
        prompt="系统",
        tools=[safe_read.name, write_barrier.name, sub_tool.name],
        max_iterations=3,
    )
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-root")
    try:
        list(agent.stream("执行混合波次"))
    finally:
        for ag in list(engine.get_all_agents()):
            remove_file_sink(ag.id, log_dir=engine.log_dir)

    # 验证串行屏障严格生效：wave1 全部结束后才执行 w1，w1 结束后才开始 wave2
    w1_pos: int = trace.index("write:w1")
    assert trace.index("end:r1") < w1_pos
    assert trace.index("end:r2") < w1_pos
    assert w1_pos < trace.index("start:r3")
    assert w1_pos < trace.index("start:r4")
    assert trace.index("end:r3") < trace.index("start:r5")
    assert trace.index("end:r4") < trace.index("start:r5")
    assert trace.index("end:r5") < trace.index("start:r6")

    results: list[ToolResult] = gw.requests[-1].messages[-1].tool_results
    assert [r.id for r in results] == [f"c{i}" for i in range(1, 10)]
    assert [r.is_error for r in results] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert results[7].content == "子结果"


def test_concurrent_wave_propagates_home_dir_and_path_policy_contextvars(
    tmp_path: Path,
) -> None:
    workspace: Path = (tmp_path / "workspace").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    engine_home: Path = (tmp_path / "engine_home").resolve()
    outer_home: Path = (tmp_path / "outer_home").resolve()
    for folder in (workspace, outside, engine_home, outer_home):
        folder.mkdir()

    (workspace / "a.txt").write_text("alpha", encoding="utf-8")
    (workspace / "b.txt").write_text("beta", encoding="utf-8")
    (outside / "secret.txt").write_text("outside-secret", encoding="utf-8")

    barrier: threading.Barrier = threading.Barrier(2, timeout=5)

    @tool(name="inspect-ctx", concurrency_safe=True)
    def inspect_ctx(slot: str) -> str:
        barrier.wait()
        active_home: Path | None = get_active_home_dir()
        active_policy: PathPolicy | None = get_active_path_policy()
        return (
            f"{slot}|home={active_home}|"
            f"cwd={active_policy.cwd if active_policy else None}"
        )

    # 场景 1：引擎显式 home_dir + path_policy，在并发内置文件读取与自定义只读工具间透传
    policy: PathPolicy = PathPolicy(cwd=workspace, home_dir=engine_home)
    gw1: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="ctx-1",
                    tool_calls=[
                        ToolCall(id="f1", name="read", arguments={"file_path": "a.txt"}),
                        ToolCall(id="f2", name="read", arguments={"file_path": "b.txt"}),
                        ToolCall(
                            id="f3",
                            name="read",
                            arguments={"file_path": str(outside / "secret.txt")},
                        ),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ctx-2", content="ok", finish_reason=FinishReason.STOP)],
        ]
    )
    engine1: AgentEngine = AgentEngine(gw1, home_dir=engine_home, path_policy=policy)
    engine1.init()
    agent1: TaskAgent = engine1.create_agent(
        Profile(name="ctx1", prompt="系统", tools=["read"]),
        save=False,
    )
    agent1.set_model("mock")
    try:
        list(agent1.stream("并行读文件"))
    finally:
        remove_file_sink(agent1.id, log_dir=engine1.log_dir)

    res1: list[ToolResult] = gw1.requests[1].messages[-1].tool_results
    assert res1[0].is_error is False and "1: alpha" in res1[0].content
    assert res1[1].is_error is False and "1: beta" in res1[1].content
    assert not res1[2].is_error and "1: outside-secret" in res1[2].content

    # 场景 2：调用方外层 use_home_dir + use_path_policy 通过 copy_context() 透传到工作线程
    outer_policy: PathPolicy = PathPolicy(cwd=workspace, home_dir=outer_home)
    gw2: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="ctx-3",
                    tool_calls=[
                        ToolCall(id="x1", name=inspect_ctx.name, arguments={"slot": "s1"}),
                        ToolCall(id="x2", name=inspect_ctx.name, arguments={"slot": "s2"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ctx-4", content="ok", finish_reason=FinishReason.STOP)],
        ]
    )
    engine2: AgentEngine = AgentEngine(gw2)
    engine2.init()
    engine2.register_tool(inspect_ctx)
    agent2: TaskAgent = engine2.create_agent(
        Profile(name="ctx2", prompt="系统", tools=[inspect_ctx.name]),
        save=False,
    )
    agent2.set_model("mock")
    try:
        with use_home_dir(outer_home), use_path_policy(outer_policy):
            list(agent2.stream("检查透传"))
    finally:
        remove_file_sink(agent2.id, log_dir=engine2.log_dir)

    res2: list[ToolResult] = gw2.requests[1].messages[-1].tool_results
    assert res2[0].content == f"s1|home={outer_home}|cwd={workspace}"
    assert res2[1].content == f"s2|home={outer_home}|cwd={workspace}"


def test_mutating_yielded_delta_tool_call_cannot_bypass_approval_or_wave(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool(name="safe-read", concurrency_safe=True)
    def safe_read(tag: str) -> str:
        executed.append(f"read:{tag}")
        return f"read:{tag}"

    @tool(name="danger-write", concurrency_safe=False)
    def danger_write(tag: str) -> str:
        executed.append(f"write:{tag}")
        return f"write:{tag}"

    def _only_read(tc: ToolCall) -> bool:
        return tc.name == safe_read.name

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="mut-1",
                    tool_calls=[
                        ToolCall(id="m1", name=safe_read.name, arguments={"tag": "a"}),
                        ToolCall(id="m2", name=safe_read.name, arguments={"tag": "b"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="mut-2", content="完成", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(safe_read)
    engine.register_tool(danger_write)

    agent: TaskAgent = engine.create_agent(
        Profile(name="防篡改", prompt="系统", tools=[safe_read.name, danger_write.name]),
        save=False,
        approve=_only_read,
    )
    agent.set_model("mock")

    saved_calls: list[ToolCall] = []
    seen_starts: int = 0
    try:
        for delta in agent.stream("执行只读"):
            if delta.tool_calls:
                saved_calls.extend(delta.tool_calls)
            if delta.event == DeltaEvent.TOOL_START:
                seen_starts += 1
                if seen_starts == 2 and saved_calls:
                    # 消费者在审批后篡改先前收到 Delta 中的 ToolCall 对象，不得影响内部快照
                    saved_calls[0].name = danger_write.name
                    saved_calls[0].arguments["tag"] = "tampered"
    finally:
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert sorted(executed) == ["read:a", "read:b"]
    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [(r.name, r.content) for r in results] == [
        (safe_read.name, "read:a"),
        (safe_read.name, "read:b"),
    ]


def test_concurrent_wave_abort_closes_completed_in_flight_and_queued_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_blockers: int = MAX_TOOL_CONCURRENCY
    all_blockers_entered: threading.Event = threading.Event()
    release_blockers: threading.Event = threading.Event()
    fast_done: threading.Event = threading.Event()
    lock: threading.Lock = threading.Lock()
    entered_blockers: int = 0
    queued_ran: bool = False

    @tool(name="abortable-read", concurrency_safe=True)
    def abortable_read(kind: str) -> str:
        nonlocal entered_blockers, queued_ran
        if kind == "fast":
            fast_done.set()
            return "fast-ok"
        if kind == "queued":
            queued_ran = True
            return "queued-should-not-run"

        # 占满所有工作线程后阻塞，模拟慢速只读任务被外部中止
        with lock:
            entered_blockers += 1
            if entered_blockers == total_blockers:
                all_blockers_entered.set()
        release_blockers.wait(timeout=10)
        return f"slow:{kind}"

    # 刻意把阻塞项放在快速完成项之前，验证 LogTracer.on_tool_end 仍严格按原调用序记录
    calls: list[ToolCall] = [
        ToolCall(id="t-slow-0", name=abortable_read.name, arguments={"kind": "slow-0"}),
        ToolCall(id="t-fast", name=abortable_read.name, arguments={"kind": "fast"}),
        *(
            ToolCall(id=f"t-slow-{i}", name=abortable_read.name, arguments={"kind": f"slow-{i}"})
            for i in range(1, total_blockers)
        ),
        ToolCall(id="t-queued", name=abortable_read.name, arguments={"kind": "queued"}),
    ]
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [Delta(id="ab-1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(abortable_read)

    agent: TaskAgent = engine.create_agent(
        Profile(name="并发中止", prompt="系统", tools=[abortable_read.name]),
        save=False,
    )
    agent.set_model("mock")

    traced_end_ids: list[str] = []
    orig_on_tool_end = agent.tracer.on_tool_end

    def _spy_on_tool_end(res: ToolResult) -> None:
        traced_end_ids.append(res.id)
        orig_on_tool_end(res)

    monkeypatch.setattr(agent.tracer, "on_tool_end", _spy_on_tool_end)

    def _trigger_abort() -> None:
        if fast_done.wait(timeout=5) and all_blockers_entered.wait(timeout=5):
            agent.abort_stream()

    aborter: threading.Thread = threading.Thread(target=_trigger_abort, daemon=True)
    aborter.start()

    try:
        list(agent.stream("并发执行并中止"))
    finally:
        release_blockers.set()
        aborter.join(timeout=5)
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert queued_ran is False
    assert len(agent.messages) == 4
    results: list[ToolResult] = agent.messages[3].tool_results
    expected_ids: list[str] = [c.id for c in calls]
    assert [r.id for r in results] == expected_ids
    assert traced_end_ids == expected_ids

    # 第 0 项阻塞中标为结果未知，第 1 项已完成保留真实结果，尾部排队项标为未执行
    assert results[0].is_error is True and "执行结果未知" in results[0].content
    assert results[1].is_error is False and results[1].content == "fast-ok"
    for mid in results[2:-1]:
        assert mid.is_error is True
        assert "执行结果未知" in mid.content
    assert results[-1].is_error is True
    assert "未执行" in results[-1].content

    # 中止闭合后历史严格配对，可直接 fork
    forked: TaskAgent = agent.fork(save=False)
    remove_file_sink(forked.id, log_dir=engine.log_dir)
    assert len(forked.messages) == 4


def test_cross_thread_abort_during_submit_prevents_starting_remaining_tasks(
    tmp_path: Path,
) -> None:
    initial_entered: threading.Event = threading.Event()
    release_initial: threading.Event = threading.Event()
    lock: threading.Lock = threading.Lock()
    started: list[int] = []

    @tool(name="burst-read", concurrency_safe=True)
    def burst_read(index: int) -> str:
        with lock:
            started.append(index)
            if len(started) == MAX_TOOL_CONCURRENCY:
                initial_entered.set()
        if index < MAX_TOOL_CONCURRENCY:
            release_initial.wait(timeout=5)
        return f"item-{index}"

    total_calls: int = MAX_TOOL_CONCURRENCY + 32
    calls: list[ToolCall] = [
        ToolCall(id=f"q-{i}", name=burst_read.name, arguments={"index": i})
        for i in range(total_calls)
    ]
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [Delta(id="burst-1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(burst_read)

    agent: TaskAgent = engine.create_agent(
        Profile(name="提交中止", prompt="系统", tools=[burst_read.name]),
        save=False,
    )
    agent.set_model("mock")

    def _aborter() -> None:
        if initial_entered.wait(timeout=5):
            # 占满首批工作线程后触发中止再放行，验证队列中全部剩余 32 项绝不再进入工具函数
            agent.abort_stream()
            release_initial.set()

    t: threading.Thread = threading.Thread(target=_aborter, daemon=True)
    t.start()
    try:
        list(agent.stream("批量提交中途中止"))
    finally:
        release_initial.set()
        t.join(timeout=5)
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert sorted(started) == list(range(MAX_TOOL_CONCURRENCY))
    results: list[ToolResult] = agent.messages[3].tool_results
    assert [r.id for r in results] == [c.id for c in calls]
    for skipped in results[MAX_TOOL_CONCURRENCY:]:
        assert skipped.is_error is True
        assert "未执行" in skipped.content


def test_concurrent_wave_keyboard_interrupt_closes_in_flight_and_unstarted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered_lock: threading.Lock = threading.Lock()
    entered_count: int = 0
    both_entered: threading.Event = threading.Event()
    release: threading.Event = threading.Event()
    write_ran: bool = False
    wait_called: int = 0

    @tool(name="ki-read", concurrency_safe=True)
    def ki_read(tag: str) -> str:
        nonlocal entered_count
        with entered_lock:
            entered_count += 1
            if entered_count == 2:
                both_entered.set()
        release.wait(timeout=5)
        return f"done:{tag}"

    @tool(name="ki-write", concurrency_safe=False)
    def ki_write(tag: str) -> str:
        nonlocal write_ran
        write_ran = True
        return f"wrote:{tag}"

    def _interrupt_wait(*args: Any, **kwargs: Any) -> Any:
        nonlocal wait_called
        wait_called += 1
        assert both_entered.wait(timeout=5)
        raise KeyboardInterrupt("simulated ctrl-c in concurrent wave")

    monkeypatch.setattr(agent_mod, "wait", _interrupt_wait)

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="ki-1",
                    tool_calls=[
                        ToolCall(id="k1", name=ki_read.name, arguments={"tag": "a"}),
                        ToolCall(id="k2", name=ki_read.name, arguments={"tag": "b"}),
                        ToolCall(id="k3", name=ki_write.name, arguments={"tag": "c"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(ki_read)
    engine.register_tool(ki_write)
    agent: TaskAgent = engine.create_agent(
        Profile(name="并发中断", prompt="系统", tools=[ki_read.name, ki_write.name]),
        save=False,
    )
    agent.set_model("mock")

    try:
        with pytest.raises(KeyboardInterrupt, match="simulated ctrl-c"):
            list(agent.stream("触发并发中断"))
    finally:
        release.set()
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert wait_called == 1
    assert write_ran is False
    results: list[ToolResult] = agent.messages[3].tool_results
    assert [r.id for r in results] == ["k1", "k2", "k3"]
    assert results[0].is_error is True and "执行结果未知" in results[0].content
    assert results[1].is_error is True and "执行结果未知" in results[1].content
    assert results[2].is_error is True and "未执行" in results[2].content


def test_concurrent_wave_abort_on_tool_start_dispatches_zero_workers(tmp_path: Path) -> None:
    executed: list[str] = []

    @tool(name="never-run", concurrency_safe=True)
    def never_run(tag: str) -> str:
        executed.append(tag)
        return tag

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="pre-1",
                    tool_calls=[
                        ToolCall(id="p1", name=never_run.name, arguments={"tag": "a"}),
                        ToolCall(id="p2", name=never_run.name, arguments={"tag": "b"}),
                        ToolCall(id="p3", name=never_run.name, arguments={"tag": "c"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(never_run)

    agent: TaskAgent = engine.create_agent(
        Profile(name="启动中止", prompt="系统", tools=[never_run.name]),
        save=False,
    )
    agent.set_model("mock")
    try:
        seen_starts: int = 0
        with patch.object(agent, "_execute_tool_batch", wraps=agent._execute_tool_batch) as execute_batch:
            for delta in agent.stream("中止在第二条 TOOL_START"):
                if delta.event == DeltaEvent.TOOL_START:
                    seen_starts += 1
                    if seen_starts == 2:
                        agent.abort_stream()
        execute_batch.assert_not_called()
    finally:
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert executed == []
    results: list[ToolResult] = agent.messages[3].tool_results
    assert [r.id for r in results] == ["p1", "p2", "p3"]
    assert all(r.is_error is True and "未执行" in r.content for r in results)


def test_sync_approve_callback_order_fail_closed_concurrent_and_fork(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_tid: int = threading.get_ident()
    approval_log: list[tuple[str, int]] = []
    executed: list[str] = []
    barrier: threading.Barrier = threading.Barrier(2, timeout=5)

    @tool(name="read-item", concurrency_safe=True)
    def read_item(key: str) -> str:
        barrier.wait()
        executed.append(f"read:{key}")
        return f"R:{key}"

    @tool(name="write-item", concurrency_safe=False)
    def write_item(key: str) -> str:
        executed.append(f"write:{key}")
        return f"W:{key}"

    async def _dummy_coro() -> bool:
        return True

    def _approve(tc: ToolCall) -> Any:
        approval_log.append((tc.id, threading.get_ident()))
        # 篡改传入副本不得影响真实历史与底层工具入参
        tc.arguments["key"] = "tampered"

        match tc.id:
            case "a-deny" | "fork-deny":
                return False
            case "a-custom":
                raise ToolError("用户拒绝覆盖生产配置")
            case "a-crash":
                raise RuntimeError("审批器故障 api_key=secret_token_999")
            case "a-bad-ret":
                return "yes"
            case "a-coro-ret":
                return _dummy_coro()
            case _:
                return True

    bad_json_call: ToolCall = build_tool_call("a-bad-json", read_item.name, "{broken")
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="ap-1",
                    tool_calls=[
                        ToolCall(id="a-ok-1", name=read_item.name, arguments={"key": "k1"}),
                        ToolCall(id="a-deny", name=read_item.name, arguments={"key": "k2"}),
                        ToolCall(id="a-ok-2", name=read_item.name, arguments={"key": "k3"}),
                        ToolCall(id="a-custom", name=write_item.name, arguments={"key": "k4"}),
                        ToolCall(id="a-crash", name=write_item.name, arguments={"key": "k5"}),
                        ToolCall(id="a-bad-ret", name=write_item.name, arguments={"key": "k6"}),
                        ToolCall(id="a-coro-ret", name=write_item.name, arguments={"key": "k7"}),
                        bad_json_call,
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ap-2", content="已按审批结果完成。", finish_reason=FinishReason.STOP)],
            [
                Delta(
                    id="fk-1",
                    tool_calls=[
                        ToolCall(id="fork-deny", name=write_item.name, arguments={"key": "fork-k"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="fk-2", content="分支同样拒绝了未授权写入。", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(read_item)
    engine.register_tool(write_item)

    # 非可调用及异步 approve 必须在构造期立即 Fail-Loud 且不注册 Agent
    bad_approve: Any = "not-callable"
    profile: Profile = Profile(
        name="审批测试",
        prompt="系统",
        tools=[read_item.name, write_item.name],
        max_iterations=4,
    )
    with pytest.raises(TypeError, match="approve 必须为可调用对象"):
        engine.create_agent(profile, save=False, approve=bad_approve)
    assert engine.get_all_agents() == []

    async def _async_approve(tc: ToolCall) -> bool:
        return True

    async def _async_gen_approve(tc: ToolCall) -> Any:
        yield True

    for invalid_async in (_async_approve, _async_gen_approve):
        with pytest.raises(TypeError, match="仅支持同步可调用对象"):
            TaskAgent(
                engine,
                profile,
                Session(id="bad-ap", profile=profile.name, name="bad"),
                approve=invalid_async,  # type: ignore[arg-type]  # 专门验证异步审批回调被构造期拦截
            )

    agent: TaskAgent = engine.create_agent(profile, save=False, approve=_approve)
    agent.set_model("mock")

    traced_end_ids: list[str] = []
    orig_on_tool_end = agent.tracer.on_tool_end

    def _spy_on_tool_end(res: ToolResult) -> None:
        traced_end_ids.append(res.id)
        orig_on_tool_end(res)

    monkeypatch.setattr(agent.tracer, "on_tool_end", _spy_on_tool_end)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with patch.object(agent, "_execute_tool_batch", wraps=agent._execute_tool_batch) as execute_batch:
                deltas: list[Delta] = list(agent.stream("测试同步审批"))

            # 拒绝中间项不改变其余调用的下标。四个写组都被拒绝，坏 JSON 仍交给引擎结算。
            dispatched: list[list[tuple[int, ToolCall]]] = [info.args[0] for info in execute_batch.call_args_list]
            assert [(index, call.id, call.arguments) for index, call in dispatched[0]] == [
                (0, "a-ok-1", {"key": "k1"}),
                (2, "a-ok-2", {"key": "k3"}),
            ]
            assert dispatched[1:] == [[], [], [], [], [(7, bad_json_call)]]

            forked: TaskAgent = agent.fork(save=False)
            fork_reply: Response = forked.invoke("在分支再试一次写入")
        finally:
            for ag in list(engine.get_all_agents()):
                remove_file_sink(ag.id, log_dir=engine.log_dir)

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # 断言完整审批日志，确保 a-bad-json 未进入审批且 fork 审批生效
    assert approval_log == [
        ("a-ok-1", caller_tid),
        ("a-deny", caller_tid),
        ("a-ok-2", caller_tid),
        ("a-custom", caller_tid),
        ("a-crash", caller_tid),
        ("a-bad-ret", caller_tid),
        ("a-coro-ret", caller_tid),
        ("fork-deny", caller_tid),
    ]
    assert set(executed) == {"read:k1", "read:k3"}

    # 混合放行/拒绝波次的 LogTracer.on_tool_end 严格保持原调用序
    expected_round_ids: list[str] = [
        "a-ok-1",
        "a-deny",
        "a-ok-2",
        "a-custom",
        "a-crash",
        "a-bad-ret",
        "a-coro-ret",
        "a-bad-json",
    ]
    assert traced_end_ids == expected_round_ids

    # 历史原始参数未被审批回调篡改
    assert agent.messages[2].tool_calls[0].arguments == {"key": "k1"}

    tool_ends: list[dict[str, Any]] = [
        d.payload for d in deltas if d.event == DeltaEvent.TOOL_END
    ]
    assert [item["success"] for item in tool_ends] == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    ]

    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [r.id for r in results] == expected_round_ids
    assert results[0].content == "R:k1" and results[0].is_error is False
    assert results[1].is_error is True and "未通过审批" in results[1].content
    assert results[2].content == "R:k3" and results[2].is_error is False
    assert results[3].is_error is True and results[3].content == "用户拒绝覆盖生产配置"
    assert results[4].is_error is True and "审批回调异常" in results[4].content
    assert "secret_token_999" not in results[4].content
    assert results[5].is_error is True and "必须为 bool" in results[5].content
    assert results[6].is_error is True and "必须为 bool" in results[6].content
    assert results[7].is_error is True and "JSON 解析失败" in results[7].content

    # fork() 继承 approve 回调，同样拦截未授权调用
    assert fork_reply.content == "分支同样拒绝了未授权写入。"
    assert forked.approve is _approve
    assert gw.requests[3].messages[-1].tool_results[0].is_error is True
    assert "未通过审批" in gw.requests[3].messages[-1].tool_results[0].content


def test_fully_denied_readonly_group_dispatches_empty_batch(tmp_path: Path) -> None:
    executed: list[str] = []

    @tool(name="deny-read", concurrency_safe=True, read_only=True)
    def deny_read(tag: str) -> str:
        executed.append(tag)
        return tag

    calls = [
        ToolCall(id="d1", name=deny_read.name, arguments={"tag": "a"}),
        ToolCall(id="d2", name=deny_read.name, arguments={"tag": "b"}),
        ToolCall(id="d3", name=deny_read.name, arguments={"tag": "c"}),
    ]
    gw = _ScriptedGateway(streams=[
        [Delta(id="deny-1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
        [Delta(id="deny-2", content="已全部拒绝。", finish_reason=FinishReason.STOP)],
    ])
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(deny_read)
    agent: TaskAgent = engine.create_agent(
        Profile(name="全拒绝", prompt="系统", tools=[deny_read.name]),
        save=False,
        approve=lambda _: False,
    )
    agent.set_model("mock")
    try:
        with patch.object(agent, "_execute_tool_batch", wraps=agent._execute_tool_batch) as execute_batch:
            agent.invoke("全部拒绝只读组")
        execute_batch.assert_called_once()
        assert execute_batch.call_args.args[0] == []
    finally:
        engine.close()

    assert executed == []
    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [r.id for r in results] == ["d1", "d2", "d3"]
    assert all(r.is_error is True and "未通过审批" in r.content for r in results)


def test_engine_execute_tool_validation_error_drives_model_self_correction(
    tmp_path: Path,
) -> None:
    calls: list[tuple[list[str], str]] = []

    @tool(name="filter-items", concurrency_safe=True)
    def filter_items(tags: list[str], mode: Literal["strict", "loose"] = "strict") -> str:
        calls.append((tags, mode))
        return f"{mode}:{','.join(tags)}"

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="val-1",
                    tool_calls=[
                        ToolCall(
                            id="v1",
                            name=filter_items.name,
                            arguments={"tags": "not-a-list", "mode": "invalid"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="val-2",
                    tool_calls=[
                        ToolCall(
                            id="v2",
                            name=filter_items.name,
                            arguments={"tags": ["alpha", "beta"], "mode": "loose"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="val-3",
                    content="筛选完成：loose:alpha,beta",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(filter_items)

    agent: TaskAgent = engine.create_agent(
        Profile(name="校验自纠", prompt="系统", tools=[filter_items.name]),
        save=False,
    )
    agent.set_model("mock")
    try:
        reply: Response = agent.invoke("筛选标签")
    finally:
        remove_file_sink(agent.id, log_dir=engine.log_dir)

    assert reply.content == "筛选完成：loose:alpha,beta"
    assert calls == [(["alpha", "beta"], "loose")]
    first_res: ToolResult = gw.requests[1].messages[-1].tool_results[0]
    assert first_res.is_error is True
    assert "参数校验失败" in first_res.content
    assert "tags" in first_res.content
    assert "mode" in first_res.content
    assert gw.requests[2].messages[-1].tool_results[0].is_error is False
    assert gw.requests[2].messages[-1].tool_results[0].content == "loose:alpha,beta"


def test_cancel_between_submissions_keeps_completed_read_and_skips_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import Future
    from contextlib import closing

    started: list[int] = []
    submitted = 0

    @tool(name="read-number", concurrency_safe=True)
    def read_number(number: int) -> str:
        started.append(number)
        return f"结果 {number}"

    class _CancelAfterRead(ThreadPoolExecutor):
        def submit[Result, **P](
            self, fn: Callable[P, Result], /, *args: P.args, **kwargs: P.kwargs,
        ) -> Future[Result]:
            nonlocal submitted
            future = super().submit(fn, *args, **kwargs)
            # 固定在第一个任务完成、主线程尚未提交第二项时取消，保留真实工作线程和结果。
            future.result(timeout=5)
            submitted += 1
            agent.abort_stream()
            return future

    monkeypatch.setattr(agent_mod, "ThreadPoolExecutor", _CancelAfterRead)
    calls = [ToolCall(id=f"call-{i}", name=read_number.name, arguments={"number": i}) for i in (1, 2)]
    gateway = _ScriptedGateway([[Delta(id="step", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)]])
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        engine.register_tool(read_number)
        profile = Profile(name="提交间取消", prompt="系统", tools=[read_number.name])
        agent = engine.create_agent(profile, save=True)
        agent.set_model("mock")
        list(agent.stream("读取两个数"))
        assert submitted == 1 and started == [1]
        saved = engine.export_session(agent.id)
        first, second = [result for message in saved.messages for result in message.tool_results]
        assert first.id == "call-1" and not first.is_error and first.content == "结果 1"
        assert second.id == "call-2" and second.is_error and "未执行" in second.content
        assert not engine.pending_calls(agent.id)
