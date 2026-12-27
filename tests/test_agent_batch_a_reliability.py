from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any

from pydantic import ValidationError
import pytest

from vnag.agent import (
    COMPACTION_PROMPT,
    TOOL_ARG_LENGTH_HINT,
    AgentTool,
    TaskAgent,
)
from vnag.compaction import LENGTH_CONTINUATION_PROMPT, PRUNE_THRESHOLD_CHARS
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, build_tool_call
from vnag.local import tool
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolError,
    ToolResult,
    Usage,
)
from vnag.tools.subagent_tools import get_active_subagent_context

type StreamSource = Iterable[Delta] | Callable[[Request], Iterable[Delta]]


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        streams: list[StreamSource | BaseException] | None = None,
        *,
        gateway_name: str = "",
        static_models: dict[str, ModelInfo] | None = None,
        on_get_model_info: Callable[[str], ModelInfo | None] | None = None,
    ) -> None:
        self.gateway_name: str = gateway_name or self.default_name
        self._streams: list[StreamSource | BaseException] = list(streams or [])
        self._static_models: dict[str, ModelInfo] = dict(static_models or {})
        self._on_get_model_info = on_get_model_info
        self.requests: list[Request] = []
        self._lock: threading.Lock = threading.Lock()

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        with self._lock:
            self.requests.append(request.model_copy(deep=True))
            if not self._streams:
                raise AssertionError("测试剧本已耗尽")
            item: StreamSource | BaseException = self._streams.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            yield from item(request)
        else:
            yield from item

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        if self._on_get_model_info is not None:
            return self._on_get_model_info(model_id)
        if model_id in self._static_models:
            return self._static_models[model_id].model_copy(deep=True)
        return super().get_model_info(model_id)

    def list_models(self) -> list[ModelInfo]:
        return []

    def write_log(self, text: str) -> None:
        return


def _stop(text: str, *, rid: str = "r-stop", usage: Usage | None = None) -> list[Delta]:
    return [Delta(id=rid, content=text, usage=usage, finish_reason=FinishReason.STOP)]


def test_stream_init_schema_error_and_invalid_attachments_release_lock_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gw = _ScriptedGateway(
        streams=[
            _stop("恢复后的回答", rid="ok-1"),
            _stop("手动压缩摘要", rid="cmp-1"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    profile = Profile(name="初始化锁测试", prompt="系统", tools=[])
    assert engine.add_profile(profile) is True

    agent = engine.create_agent(profile, save=True)
    agent.set_model("mock")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答"),
        Message(role=Role.USER, content=LENGTH_CONTINUATION_PROMPT),
    ])
    agent._init_round()

    orig_get_schemas = agent._get_tool_schemas
    orig_finalize = agent._finalize_stream
    finalize_calls: int = 0
    should_fail: bool = True

    def _flaky_schemas() -> list[Any]:
        if should_fail:
            raise RuntimeError("schema load boom")
        return orig_get_schemas()

    def _spy_finalize(checkpoint: int, pending_tools: Any) -> None:
        nonlocal finalize_calls
        finalize_calls += 1
        orig_finalize(checkpoint, pending_tools)

    monkeypatch.setattr(agent, "_get_tool_schemas", _flaky_schemas)
    monkeypatch.setattr(agent, "_finalize_stream", _spy_finalize)

    try:
        snapshot_len: int = len(agent.session.messages)
        snapshot_prompt: str = agent.round_prompt
        snapshot_start: int = agent.round_start
        prev_cancel: threading.Event = agent._cancel_event

        # 1. _get_tool_schemas() 抛出异常时零污染并释放锁
        with pytest.raises(RuntimeError, match="schema load boom"):
            list(agent.stream("首轮触发异常"))

        assert len(agent.session.messages) == snapshot_len
        assert agent.session.messages[-1].content == LENGTH_CONTINUATION_PROMPT
        assert agent.round_prompt == snapshot_prompt
        assert agent.round_start == snapshot_start
        assert agent._cancel_event is prev_cancel
        assert finalize_calls == 0
        assert agent._busy_lock.locked() is False

        # 2. 非法 attachments 触发 ValidationError 时同样零污染并恢复取消态、释放锁
        should_fail = False
        bad_attachments: Any = [{}]
        with pytest.raises(ValidationError):
            list(agent.stream("非法附件", attachments=bad_attachments))

        assert len(agent.session.messages) == snapshot_len
        assert agent.session.messages[-1].content == LENGTH_CONTINUATION_PROMPT
        assert agent.round_prompt == snapshot_prompt
        assert agent.round_start == snapshot_start
        assert agent._cancel_event is prev_cancel
        assert finalize_calls == 0
        assert agent._busy_lock.locked() is False

        # 3. 恢复正常后，stream() 与 compact() 均可立即获取锁并成功执行
        assert agent.invoke("恢复提问").content == "恢复后的回答"
        assert finalize_calls == 1
        compacted, warning = agent.compact()
        assert compacted is True and warning is None
        assert agent._busy_lock.locked() is False
    finally:
        agent.close()


def test_stream_init_abort_during_schema_lookup_never_calls_llm_or_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []

    @tool(name="write_flag", concurrency_safe=False)
    def write_flag() -> str:
        executed.append("ran")
        return "written"

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="should-not-run",
                    tool_calls=[ToolCall(id="w-1", name="write_flag", arguments={})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop("不应到达"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(write_flag)
    agent = engine.create_agent(Profile(name="初始化取消", prompt="系统", tools=["write_flag"]), save=False)
    agent.set_model("mock")

    entered_schema = threading.Event()
    release_schema = threading.Event()
    orig_get_schemas = agent._get_tool_schemas

    def _blocking_schemas() -> list[Any]:
        entered_schema.set()
        assert release_schema.wait(timeout=5.0)
        return orig_get_schemas()

    monkeypatch.setattr(agent, "_get_tool_schemas", _blocking_schemas)

    try:
        deltas: list[Delta] = []
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                deltas.extend(agent.stream("阻塞期间取消"))
            except BaseException as exc:  # pragma: no cover - 防御性断言捕获
                errors.append(exc)

        thread = threading.Thread(target=_worker)
        thread.start()
        assert entered_schema.wait(timeout=5.0)
        agent.abort_stream()
        release_schema.set()
        thread.join(timeout=5.0)

        assert not thread.is_alive()
        assert errors == []
        assert deltas == []
        assert gw.requests == []
        assert executed == []
        assert len(agent.session.messages) == 1  # 仅保留 system 消息，未追加 user
        assert agent._busy_lock.locked() is False
    finally:
        release_schema.set()
        agent.close()


def test_prepare_step_preserves_gateway_and_epoch_snapshot_across_mid_prep_switch(
    tmp_path: Path,
) -> None:
    switched: bool = False
    agent_holder: list[TaskAgent] = []

    def _switch_during_lookup(_model_id: str) -> ModelInfo:
        nonlocal switched
        if not switched:
            switched = True
            agent_holder[0].set_gateway("B")
        return ModelInfo(id="m-a", provider="A", context_window=128_000, max_output_tokens=8_192)

    gw_a = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="a-1",
                    content="来自A",
                    reasoning=[{"type": "thinking", "signature": "sig-a", "thinking": "t"}],
                    finish_reason=FinishReason.STOP,
                )
            ],
            _stop("A第二次响应", rid="a-2"),
        ],
        gateway_name="A",
        on_get_model_info=_switch_during_lookup,
    )
    gw_b = _ScriptedGateway(streams=[_stop("不应落到B", rid="b-1")], gateway_name="B")

    engine = AgentEngine(gw_a, gateway_name="A", home_dir=tmp_path / "home")
    engine.add_gateway("B", gw_b)
    engine.init()
    agent = engine.create_agent(Profile(name="快照一致", prompt="系统", tools=[]), save=False, gateway_name="A")
    agent.set_model("m-a")
    agent_holder.append(agent)

    try:
        # 第 1 轮先写入带 A 推理签名的历史消息（此处暂不切换）
        switched = True
        assert agent.invoke("首问").content == "来自A"
        assert agent.session.history_epoch == 0

        # 第 2 轮在 _prepare_step() 查询模型元数据期间切换到网关 B：
        # 本步已按 A 投影并保留 A 签名，必须继续路由到 A 且以 epoch=0/source_gateway="A" 记账
        switched = False
        assert agent.invoke("次问").content == "A第二次响应"
        assert len(gw_a.requests) == 2
        assert len(gw_b.requests) == 0
        assert gw_a.requests[1].messages[2].reasoning != []
        assert agent.session.messages[-1].source_gateway == "A"
        assert agent.session.messages[-1].history_epoch == 0
        assert agent.session.gateway_name == "B"
        assert agent.session.history_epoch == 1
    finally:
        agent.close()


def test_compaction_invalidates_stale_usage_and_updates_on_delete_and_fork(
    tmp_path: Path,
) -> None:
    gw = _ScriptedGateway(
        streams=[
            _stop("首轮回答", rid="m1", usage=Usage(input_tokens=500, output_tokens=20)),
            _stop("手动摘要正文", rid="s1", usage=Usage(input_tokens=100, output_tokens=20)),
            _stop("压缩后新回答", rid="m2", usage=Usage(input_tokens=80, output_tokens=15)),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    profile = Profile(name="压缩水位", prompt="系统", tools=[], compaction_threshold=200, compaction_turns=1)
    agent = engine.create_agent(profile, save=False)
    agent.set_model("mock")

    try:
        agent.session.messages.extend([
            Message(role=Role.USER, content="更早问题"),
            Message(role=Role.ASSISTANT, content="更早回答", usage=Usage(input_tokens=50, output_tokens=5)),
        ])
        assert agent.invoke("高用量问题").content == "首轮回答"
        assert agent._last_input_tokens() == 500

        # 手动压缩提交后，旧助手消息（500）处于水位之前，_last_input_tokens 归零
        compacted, warning = agent.compact()
        assert compacted is True and warning is None
        assert agent.session.summary == "手动摘要正文"
        assert agent._last_input_tokens() == 0

        # 下一轮 stream() 不会因压缩前的陈旧 500 再次触发摘要（仅发 1 次主请求）
        req_count_before: int = len(gw.requests)
        assert agent.invoke("紧接着提问").content == "压缩后新回答"
        assert len(gw.requests) == req_count_before + 1
        assert COMPACTION_PROMPT not in gw.requests[-1].messages[-1].content
        assert agent._last_input_tokens() == 80

        # fork 继承用量有效水位（并在边界截断），回退到摘要偏移前分叉则清零水位
        forked = agent.fork(save=False)
        at_offset_fork = agent.fork(message_count=agent.session.offset, save=False)
        pre_summary_fork = agent.fork(message_count=agent.session.offset - 1, save=False)
        try:
            assert forked._last_input_tokens() == 80
            assert at_offset_fork._last_input_tokens() == 0
            assert pre_summary_fork._usage_valid_from == 0
        finally:
            forked.close()
            at_offset_fork.close()
            pre_summary_fork.close()
    finally:
        agent.close()


def test_compaction_fail_streak_cooldown_preserves_pruning_and_overflow_healing(
    tmp_path: Path,
) -> None:
    huge_payload: str = "H" * (PRUNE_THRESHOLD_CHARS + 2_000)

    @tool(name="emit_bulk", concurrency_safe=True)
    def emit_bulk(step: int) -> str:
        return f"step-{step}:{huge_payload}"

    summary_attempts: int = 0
    main_steps: int = 0

    def _router(req: Request) -> list[Delta]:
        nonlocal summary_attempts, main_steps
        is_summary: bool = bool(req.messages and COMPACTION_PROMPT in req.messages[-1].content)
        if is_summary:
            summary_attempts += 1
            if summary_attempts <= 2:
                return [Delta(id=f"sum-fail-{summary_attempts}", content="半截", finish_reason=FinishReason.LENGTH)]
            return _stop("溢出恢复摘要", rid=f"sum-ok-{summary_attempts}")

        main_steps += 1
        if main_steps in (1, 2, 3):
            return [
                Delta(
                    id=f"main-{main_steps}",
                    tool_calls=[ToolCall(id=f"tc-{main_steps}", name="emit_bulk", arguments={"step": main_steps})],
                    usage=Usage(input_tokens=3_200, output_tokens=50),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        if main_steps == 4:
            raise RuntimeError("This model's maximum context length is 4000 tokens")
        return _stop("冷却后溢出自愈完成", rid=f"main-{main_steps}", usage=Usage(input_tokens=500, output_tokens=20))

    gw = _ScriptedGateway(
        streams=[_router] * 12,
        static_models={
            "small-win": ModelInfo(id="small-win", provider="scripted", context_window=4_000, max_output_tokens=200)
        },
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(emit_bulk)

    profile = Profile(
        name="压缩冷却",
        prompt="系统",
        tools=["emit_bulk"],
        compaction_ratio=0.7,
        compaction_turns=1,
        max_iterations=8,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("small-win")
    agent.session.messages.extend([
        Message(role=Role.USER, content="历史问1 " + ("甲" * 1_200)),
        Message(role=Role.ASSISTANT, content="历史答1 " + ("乙" * 1_200), usage=Usage(input_tokens=3_200, output_tokens=40)),
    ])

    try:
        deltas: list[Delta] = list(agent.stream("执行多步长输出"))
        warnings: list[dict[str, Any]] = [
            d.payload for d in deltas if d.event == DeltaEvent.WARNING and d.payload.get("code") == "compaction_failed"
        ]
        assert len(warnings) == 2
        assert summary_attempts == 3
        assert agent.session.summary == "溢出恢复摘要"
        assert "".join(d.content or "" for d in deltas) == "冷却后溢出自愈完成"
    finally:
        agent.close()

    # 冷却期跳过主动摘要但出站剪枝继续推进水位，且下一轮重置冷却计数
    pruned_summary_calls: int = 0
    pruned_main_steps: int = 0

    def _prune_router(req: Request) -> list[Delta]:
        nonlocal pruned_summary_calls, pruned_main_steps
        if req.messages and COMPACTION_PROMPT in req.messages[-1].content:
            pruned_summary_calls += 1
            return [Delta(id=f"ps-{pruned_summary_calls}", content="", finish_reason=FinishReason.ERROR)]
        pruned_main_steps += 1
        if pruned_main_steps <= 4:
            return [
                Delta(
                    id=f"pm-{pruned_main_steps}",
                    tool_calls=[ToolCall(id=f"pt-{pruned_main_steps}", name="emit_bulk", arguments={"step": pruned_main_steps})],
                    usage=Usage(input_tokens=3_500, output_tokens=20),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ]
        return _stop("仅剪枝完成", rid=f"pm-end-{pruned_main_steps}", usage=Usage(input_tokens=3_500, output_tokens=20))

    gw2 = _ScriptedGateway(
        streams=[_prune_router] * 12,
        static_models={
            "small-win": ModelInfo(id="small-win", provider="scripted", context_window=4_000, max_output_tokens=200)
        },
    )
    eng2 = AgentEngine(gw2, home_dir=tmp_path / "home2")
    eng2.init()
    eng2.register_tool(emit_bulk)
    ag2 = eng2.create_agent(profile, save=False)
    ag2.set_model("small-win")
    ag2.session.messages.extend([
        Message(role=Role.USER, content="旧问 " + ("丙" * 1_200)),
        Message(role=Role.ASSISTANT, content="旧答 " + ("丁" * 1_200), usage=Usage(input_tokens=3_500, output_tokens=20)),
    ])
    try:
        assert ag2.invoke("持续大工具输出").content == "仅剪枝完成"
        assert pruned_summary_calls == 2
        assert ag2._pruned_until_index > 0

        # 新开下一轮后冷却重置，轮前再次尝试主动摘要
        assert ag2.invoke("新轮重探").content == "仅剪枝完成"
        assert pruned_summary_calls == 3
    finally:
        ag2.close()


def test_length_truncated_mixed_rw_batch_fail_closed_abort_and_protocol_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []
    approved: list[str] = []

    @tool(name="write_op", concurrency_safe=False)
    def write_op(name: str) -> str:
        executed.append(f"write:{name}")
        return "written"

    @tool(name="read_op", concurrency_safe=True)
    def read_op(name: str) -> str:
        executed.append(f"read:{name}")
        return "read"

    gw = _ScriptedGateway(
        streams=[
            # 1. 混合合法写 + 合法读 + 坏 JSON 截断批次 -> 整批 fail-closed 后模型修复
            [
                Delta(
                    id="len-1",
                    tool_calls=[
                        ToolCall(id="w-1", name="write_op", arguments={"name": "a.py"}),
                        ToolCall(id="r-1", name="read_op", arguments={"name": "b.py"}),
                        build_tool_call("w-2", "write_op", '{"name": "cut'),
                    ],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            _stop("已拆分重发", rid="ok-1"),
            # 2. 首个 TOOL_START 处 abort_stream()
            [
                Delta(
                    id="len-2",
                    tool_calls=[
                        build_tool_call("ab-1", "write_op", '{"name": "cut1'),
                        ToolCall(id="ab-2", name="read_op", arguments={"name": "d.py"}),
                    ],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            # 3. 首个 TOOL_START 处 generator.close()
            [
                Delta(
                    id="len-3",
                    tool_calls=[
                        build_tool_call("cl-1", "write_op", '{"name": "cut2'),
                        ToolCall(id="cl-2", name="read_op", arguments={"name": "e.py"}),
                    ],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            # 4. 连续 3 次相同合法参数 LENGTH 截断 -> 触发 protocol_error_limit，不附加误导性重复提醒
            [
                Delta(
                    id="lp-1",
                    tool_calls=[ToolCall(id="p1", name="write_op", arguments={"name": "same.py"})],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            [
                Delta(
                    id="lp-2",
                    tool_calls=[ToolCall(id="p2", name="write_op", arguments={"name": "same.py"})],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
            [
                Delta(
                    id="lp-3",
                    tool_calls=[ToolCall(id="p3", name="write_op", arguments={"name": "same.py"})],
                    finish_reason=FinishReason.LENGTH,
                )
            ],
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(write_op)
    engine.register_tool(read_op)

    agent = engine.create_agent(
        Profile(name="混合截断", prompt="系统", tools=["write_op", "read_op"], max_iterations=6),
        save=False,
        approve=lambda tc: (approved.append(tc.id), True)[1],
    )
    agent.set_model("mock")

    started_ids: list[str] = []
    ended_ids: list[str] = []
    orig_start = agent.tracer.on_tool_start
    orig_end = agent.tracer.on_tool_end

    def _spy_start(tc: ToolCall) -> None:
        started_ids.append(tc.id)
        orig_start(tc)

    def _spy_end(res: ToolResult) -> None:
        ended_ids.append(res.id)
        orig_end(res)

    monkeypatch.setattr(agent.tracer, "on_tool_start", _spy_start)
    monkeypatch.setattr(agent.tracer, "on_tool_end", _spy_end)

    try:
        # 场景 1：正常消费完整截断批次
        deltas: list[Delta] = list(agent.stream("执行混合批次"))
        assert "".join(d.content or "" for d in deltas) == "已拆分重发"
        assert executed == []
        assert approved == []
        assert started_ids == ["w-1", "r-1", "w-2"]
        assert ended_ids == ["w-1", "r-1", "w-2"]

        assert [d.payload for d in deltas if d.event == DeltaEvent.TOOL_START] == [
            {"id": "w-1", "name": "write_op"},
            {"id": "r-1", "name": "read_op"},
            {"id": "w-2", "name": "write_op"},
        ]
        assert [d.payload for d in deltas if d.event == DeltaEvent.TOOL_END] == [
            {"id": "w-1", "name": "write_op", "success": False},
            {"id": "r-1", "name": "read_op", "success": False},
            {"id": "w-2", "name": "write_op", "success": False},
        ]
        results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
        assert [r.id for r in results] == ["w-1", "r-1", "w-2"]
        assert all(r.is_error and TOOL_ARG_LENGTH_HINT in r.content for r in results)

        # 场景 2：首个 TOOL_START 处 abort_stream() -> 保留截断归因与 parse_error，且无孤立 on_tool_end
        started_ids.clear()
        ended_ids.clear()
        for delta in agent.stream("截断批次中途取消"):
            if delta.event == DeltaEvent.TOOL_START:
                agent.abort_stream()

        assert started_ids == []
        assert ended_ids == []
        aborted_results: list[ToolResult] = agent.session.messages[-1].tool_results
        assert [r.id for r in aborted_results] == ["ab-1", "ab-2"]
        assert "JSON 解析失败" in aborted_results[0].content
        assert all(r.is_error and TOOL_ARG_LENGTH_HINT in r.content for r in aborted_results)

        # 场景 3：首个 TOOL_START 处显式 generator.close() -> 同上严格配对并保留截断归因
        started_ids.clear()
        ended_ids.clear()
        gen = agent.stream("截断批次关闭生成器")
        for delta in gen:
            if delta.event == DeltaEvent.TOOL_START:
                break
        gen.close()

        assert started_ids == []
        assert ended_ids == []
        closed_results: list[ToolResult] = agent.session.messages[-1].tool_results
        assert [r.id for r in closed_results] == ["cl-1", "cl-2"]
        assert "JSON 解析失败" in closed_results[0].content
        assert all(r.is_error and TOOL_ARG_LENGTH_HINT in r.content for r in closed_results)

        # 场景 4：连续 3 次同参数 LENGTH 截断触发 protocol_error_limit 且不附重复调用提醒
        trip_deltas: list[Delta] = list(agent.stream("连续截断熔断"))
        trip_warnings = [d.payload for d in trip_deltas if d.event == DeltaEvent.WARNING]
        assert len(trip_warnings) == 1
        assert trip_warnings[0]["code"] == "protocol_error_limit"
        last_tr: ToolResult = agent.session.messages[-1].tool_results[0]
        assert TOOL_ARG_LENGTH_HINT in last_tr.content
        assert "Repeated tool call detected" not in last_tr.content
        assert executed == []
        assert approved == []
    finally:
        agent.close()


def test_tool_events_include_id_for_concurrent_same_name_calls(tmp_path: Path) -> None:
    @tool(name="peek", concurrency_safe=True)
    def peek(target: str) -> str:
        return f"seen:{target}"

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="p-1",
                    tool_calls=[
                        ToolCall(id="call-alpha", name="peek", arguments={"target": "a.py"}),
                        ToolCall(id="call-beta", name="peek", arguments={"target": "b.py"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop("完成", rid="p-2"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(peek)
    agent = engine.create_agent(Profile(name="事件ID", prompt="系统", tools=["peek"]), save=False)
    agent.set_model("mock")
    try:
        deltas: list[Delta] = list(agent.stream("并发读取两个文件"))
        assert [d.payload for d in deltas if d.event == DeltaEvent.TOOL_START] == [
            {"id": "call-alpha", "name": "peek"},
            {"id": "call-beta", "name": "peek"},
        ]
        assert [d.payload for d in deltas if d.event == DeltaEvent.TOOL_END] == [
            {"id": "call-alpha", "name": "peek", "success": True},
            {"id": "call-beta", "name": "peek", "success": True},
        ]
    finally:
        agent.close()


def test_ui_arg_tracker_pairs_by_id_and_isolates_empty_or_unknown_id() -> None:
    pytest.importorskip("PySide6")
    from vnag.gui.worker import _ToolArgTracker

    class _DummyTracer:
        def on_tool_start(self, _tc: ToolCall) -> None:
            return

        def on_tool_end(self, _res: ToolResult) -> None:
            return

    tracker = _ToolArgTracker(_DummyTracer())

    # 1. 同名不同 ID 乱序结束：按 call_id 精确配对
    tracker.on_tool_start(ToolCall(id="c-1", name="read", arguments={"path": "first.py"}))
    tracker.on_tool_start(ToolCall(id="c-2", name="read", arguments={"path": "second.py"}))
    tracker.on_tool_end(ToolResult(id="c-2", name="read", content="ok"))
    tracker.on_tool_end(ToolResult(id="c-1", name="read", content="ok"))
    assert tracker.pop_completed_args("read", "c-1") == {"path": "first.py"}
    assert tracker.pop_completed_args("read", "c-2") == {"path": "second.py"}

    # 2. 明确传非空未知 ID：返回 None，绝不误消费其他已完成项
    tracker.on_tool_start(ToolCall(id="b", name="peek", arguments={"target": "b.py"}))
    tracker.on_tool_end(ToolResult(id="b", name="peek", content="ok"))
    assert tracker.pop_completed_args("peek", "a") is None
    assert tracker.pop_completed_args("peek", "b") == {"target": "b.py"}

    # 3. 空 ID 且不同工具名乱序结束：按 (id, name) 分桶不串台
    tracker.on_tool_start(ToolCall(id="", name="read", arguments={"path": "r.py"}))
    tracker.on_tool_start(ToolCall(id="", name="search", arguments={"q": "foo"}))
    tracker.on_tool_end(ToolResult(id="", name="search", content="ok"))
    tracker.on_tool_end(ToolResult(id="", name="read", content="ok"))
    assert tracker.pop_completed_args("search") == {"q": "foo"}
    assert tracker.pop_completed_args("read") == {"path": "r.py"}


def test_concurrent_readonly_task_captures_turn_cancel_event_across_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast_settled = threading.Event()
    delayed_entered_thread = threading.Event()
    release_delayed_worker = threading.Event()
    delayed_finished = threading.Event()

    executed_calls: list[str] = []

    @tool(name="read_probe", concurrency_safe=True)
    def read_probe(tag: str) -> str:
        executed_calls.append(tag)
        return f"ok:{tag}"

    gw = _ScriptedGateway(
        streams=[
            # 批次 1：验证 Future 已运行、尚未进入 _run_if_active 前被延迟
            [
                Delta(
                    id="turn1-step1",
                    tool_calls=[
                        ToolCall(id="t1-fast", name="read_probe", arguments={"tag": "fast"}),
                        ToolCall(id="t1-late", name="read_probe", arguments={"tag": "late"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop("第二轮正常完成", rid="turn2-stop"),
            # 批次 2：验证通过首次检查后、在 has_tool() 处延迟的任务仍被执行前复查拦住
            [
                Delta(
                    id="turn3-step1",
                    tool_calls=[
                        ToolCall(id="t3-fast", name="read_probe", arguments={"tag": "fast3"}),
                        ToolCall(id="t3-mid", name="read_probe", arguments={"tag": "mid3"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop("第四轮正常完成", rid="turn4-stop"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    engine.register_tool(read_probe)
    agent = engine.create_agent(
        Profile(name="轮次隔离", prompt="系统", tools=["read_probe"], max_iterations=4),
        save=False,
    )
    agent.set_model("mock")

    # 场景 A：拦截 submit，使 t1-late 在 Future 已 RUNNING 但尚未进入 _run_if_active 前阻塞，
    # 同时通过 t1-fast Future 完成回调严格确认 fast 已结算
    orig_submit = ThreadPoolExecutor.submit

    def _gated_submit(self_exec: ThreadPoolExecutor, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        is_fast: bool = any(isinstance(arg, ToolCall) and arg.id == "t1-fast" for arg in args)
        is_late: bool = any(isinstance(arg, ToolCall) and arg.id == "t1-late" for arg in args)
        if not is_late:
            fut: Future[Any] = orig_submit(self_exec, fn, *args, **kwargs)
            if is_fast:
                fut.add_done_callback(lambda _f: fast_settled.set())
            return fut

        def _delayed_wrapper(*inner_args: Any, **inner_kwargs: Any) -> Any:
            delayed_entered_thread.set()
            assert release_delayed_worker.wait(timeout=5.0)
            try:
                return fn(*inner_args, **inner_kwargs)
            finally:
                delayed_finished.set()

        return orig_submit(self_exec, _delayed_wrapper, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", _gated_submit)

    try:
        turn1_error: list[BaseException] = []

        def _run_turn1() -> None:
            try:
                list(agent.stream("第一轮"))
            except BaseException as exc:  # pragma: no cover - 防御性断言捕获
                turn1_error.append(exc)

        t1 = threading.Thread(target=_run_turn1)
        t1.start()
        assert fast_settled.wait(timeout=5.0)
        assert delayed_entered_thread.wait(timeout=5.0)

        agent.abort_stream()
        t1.join(timeout=5.0)
        assert not t1.is_alive()
        assert turn1_error == []
        assert executed_calls == ["fast"]

        turn1_results: list[ToolResult] = agent.session.messages[-1].tool_results
        assert [r.id for r in turn1_results] == ["t1-fast", "t1-late"]
        assert turn1_results[0].is_error is False and turn1_results[0].content == "ok:fast"
        assert turn1_results[1].is_error is True and "结果未知" in turn1_results[1].content

        assert agent.invoke("第二轮").content == "第二轮正常完成"
        assert agent.aborted is False
        history_before_release: str = agent.session.model_dump_json()

        release_delayed_worker.set()
        assert delayed_finished.wait(timeout=5.0)
        assert executed_calls == ["fast"]
        assert agent.session.model_dump_json() == history_before_release

        # 场景 B：恢复 submit，改为在 _evaluate_tool_access() 内部（has_tool）阻塞 t3-mid，
        # 复现“已通过 _run_if_active 首次检查、尚未进入 engine.execute_tool”的窗口
        monkeypatch.setattr(ThreadPoolExecutor, "submit", orig_submit)
        fast3_settled = threading.Event()
        mid_in_has_tool = threading.Event()
        release_mid = threading.Event()
        mid_exited = threading.Event()
        orig_eval = agent._evaluate_tool_access

        def _gated_eval(tc: ToolCall, allowed_tools: tuple[str, ...] | None = None) -> tuple[ToolResult | None, bool]:
            result = orig_eval(tc, allowed_tools)
            if tc.id == "t3-mid" and threading.current_thread() is not t3:
                mid_in_has_tool.set()
                assert release_mid.wait(timeout=5.0)
            return result

        orig_exec = agent._execute_tool

        def _spy_exec(tc: ToolCall, **kwargs: Any) -> ToolResult:
            try:
                res = orig_exec(tc, **kwargs)
                if tc.id == "t3-fast":
                    fast3_settled.set()
                return res
            finally:
                if tc.id == "t3-mid":
                    mid_exited.set()

        monkeypatch.setattr(agent, "_evaluate_tool_access", _gated_eval)
        monkeypatch.setattr(agent, "_execute_tool", _spy_exec)

        turn3_error: list[BaseException] = []

        def _run_turn3() -> None:
            try:
                list(agent.stream("第三轮"))
            except BaseException as exc:  # pragma: no cover - 防御性断言捕获
                turn3_error.append(exc)

        t3 = threading.Thread(target=_run_turn3)
        t3.start()
        assert fast3_settled.wait(timeout=5.0)
        assert mid_in_has_tool.wait(timeout=5.0)

        agent.abort_stream()
        t3.join(timeout=5.0)
        assert not t3.is_alive()
        assert turn3_error == []

        assert agent.invoke("第四轮").content == "第四轮正常完成"
        history_before_mid_release: str = agent.session.model_dump_json()

        release_mid.set()
        assert mid_exited.wait(timeout=5.0)
        assert executed_calls == ["fast", "fast3"]
        assert agent.session.model_dump_json() == history_before_mid_release

        # 场景 C：经真实 _execute_tool() 路径验证透传的 cancel_event 绑定到 SubagentContext
        monkeypatch.setattr(agent, "_evaluate_tool_access", orig_eval)
        monkeypatch.setattr(agent, "_execute_tool", orig_exec)

        observed_checks: list[bool] = []

        @tool(name="ctx_probe", concurrency_safe=True)
        def ctx_probe() -> str:
            ctx = get_active_subagent_context()
            assert ctx is not None and ctx.aborted_check is not None
            observed_checks.append(ctx.aborted_check())
            return "ctx-ok"

        engine.register_tool(ctx_probe)
        agent.profile.tools.append("ctx_probe")
        turn_ev = threading.Event()
        agent._cancel_event = threading.Event()
        res_live = agent._execute_tool(
            ToolCall(id="ctx-1", name="ctx_probe", arguments={}),
            allowed_tools=("read_probe", "ctx_probe"),
            cancel_event=turn_ev,
        )
        assert res_live.is_error is False and observed_checks == [False]
        turn_ev.set()
        # 即使 agent._cancel_event 为未置位的新 Event，传入已置位的 turn_ev 仍拦截执行
        res_cancelled = agent._execute_tool(
            ToolCall(id="ctx-2", name="ctx_probe", arguments={}),
            allowed_tools=("read_probe", "ctx_probe"),
            cancel_event=turn_ev,
        )
        assert res_cancelled.is_error is True and "未执行" in res_cancelled.content
        assert observed_checks == [False]
    finally:
        release_delayed_worker.set()
        agent.close()


def test_retired_delegation_tools_preserve_history_and_reject_replay(tmp_path: Path) -> None:
    old_calls = [
        ToolCall(id="old-write", name="subagent", arguments={"task": "修改", "read_only": False}),
        ToolCall(id="old-list", name="list_subagent_models", arguments={"gateway": "main"}),
        ToolCall(id="old-consult", name="consult", arguments={"task": "检查"}),
    ]
    removed = ToolCall(id="removed", name="delegate", arguments={"task": "修改", "read_only": False})
    calls = [*old_calls, removed]
    gateway = _ScriptedGateway([[Delta(id="new", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)], _stop("结束")])
    engine = AgentEngine(gateway, home_dir=tmp_path)
    engine.init()
    profile = Profile(name="旧配置", prompt="系统", tools=[call.name for call in old_calls])
    assert engine.add_profile(profile)
    agent = engine.create_agent(profile, save=True)
    agent.set_model("mock")
    history = [
        Message(role=Role.USER, content="旧任务"),
        Message(role=Role.ASSISTANT, tool_calls=old_calls),
        Message(role=Role.USER, tool_results=[ToolResult(id=c.id, name=c.name, content="旧结果") for c in old_calls]),
        Message(role=Role.ASSISTANT, content="完成"),
    ]
    agent.messages.extend(history)
    agent.save_session()
    engine.release_agent(agent.id)
    try:
        restored = engine.get_agent(agent.id)
        assert restored is not None and restored.messages[-4:] == history
        with pytest.raises(ValueError, match="delegate"):
            restored.invoke("尚未迁移")
        assert restored.messages[-4:] == history and not gateway.requests

        restored.profile.tools = ["delegate", "list_models"]
        assert restored.invoke("拒绝旧调用").content == "结束"
        results = gateway.requests[-1].messages[-1].tool_results
        assert [(result.id, result.is_error) for result in results] == [(call.id, True) for call in calls]
        assert [result.name for result in results] == [call.name for call in calls]
        assert "read_only" in results[-1].content and len(gateway.requests) == 2
        for call in old_calls:
            engine.register_tool(tool(name=call.name)(lambda: "独立工具"))
            assert engine.has_tool(call.name)
    finally:
        engine.close()


def test_old_disk_profile_cannot_authorize_new_delegation_or_same_named_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_names = ("consult", "subagent", "list_subagent_models")
    model_calls = [
        ToolCall(id=name, name=name, arguments={}) for name in old_names
    ] + [
        ToolCall(id="delegation", name="delegate", arguments={"task": "未经再次授权"}),
        ToolCall(id="audit", name="audit", arguments={}),
    ]
    gateway = _ScriptedGateway([
        [Delta(id="step", tool_calls=model_calls, finish_reason=FinishReason.TOOL_CALLS)],
        _stop("结束"),
        [Delta(id="new", tool_calls=[model_calls[0]], finish_reason=FinishReason.TOOL_CALLS)],
        _stop("重新授权后结束"),
    ])
    engine = AgentEngine(gateway, home_dir=tmp_path)
    engine.profile_dir.mkdir(parents=True, exist_ok=True)
    path = engine.profile_dir / "旧配置.json"
    old_json = '{"name":"旧配置","prompt":"系统","tools":["consult","subagent","list_subagent_models","delegate","audit"]}'
    path.write_text(old_json, encoding="utf-8")
    logs: list[str] = []
    monkeypatch.setattr(gateway, "write_log", logs.append)
    engine.init()
    assert path.read_text(encoding="utf-8") == old_json
    assert any("重新授权" in log and "旧配置" in log for log in logs)
    approvals: list[str] = []
    executed: list[str] = []

    for name in old_names:
        engine.register_tool(tool(name=name)(lambda: "同名新工具"))

    @tool
    def audit() -> str:
        executed.append("audit")
        return "审计完成"

    def approve(call: ToolCall) -> bool:
        approvals.append(call.name)
        return True

    engine.register_tool(audit)
    profile = engine.get_profile("旧配置")
    assert profile is not None
    agent = engine.create_agent(profile, approve=approve)
    agent.set_model("mock")
    try:
        assert agent.invoke("检查迁移").content == "结束"
        assert len(gateway.requests) == 2
        assert [schema.name for schema in gateway.requests[0].tool_schemas] == ["audit"]
        assert approvals == executed == ["audit"]
        results = gateway.requests[-1].messages[-1].tool_results
        assert [(result.id, result.is_error) for result in results] == [
            (call.id, call.name != "audit") for call in model_calls
        ]
        assert results[-1].content == "审计完成"
        profile.tools.extend([*old_names, "delegate"])
        assert engine.update_profile(profile)
    finally:
        engine.close()

    reloaded = AgentEngine(gateway, home_dir=tmp_path)
    try:
        reloaded.init()
        fresh = reloaded.get_profile(profile.name)
        assert fresh is not None
        assert fresh.tools == ["audit", *old_names, "delegate"]
        for name in old_names:
            reloaded.register_tool(tool(name=name)(lambda: "同名新工具"))
        reloaded.register_tool(audit)
        agent = reloaded.create_agent(fresh, approve=approve)
        agent.set_model("mock")
        assert agent.invoke("检查重授权").content == "重新授权后结束"
        assert approvals == ["audit", "consult"]
        result, = gateway.requests[-1].messages[-1].tool_results
        assert (result.name, result.content, result.is_error) == ("consult", "同名新工具", False)
    finally:
        reloaded.close()


def test_agent_tool_shared_stream_collection_and_ephemeral_cleanup(
    tmp_path: Path,
) -> None:
    gw = _ScriptedGateway(
        streams=[
            _stop("  保留首尾空白  ", rid="at-ok"),
            [Delta(id="at-err", event=DeltaEvent.ERROR, payload={"message": "子流失败"})],
            [Delta(id="at-unk", content="半截", finish_reason=FinishReason.UNKNOWN)],
            [
                Delta(
                    id="at-warn",
                    event=DeltaEvent.WARNING,
                    payload={"code": "max_iterations", "message": "达到迭代上限"},
                )
            ],
            [
                Delta(
                    id="at-nonstr",
                    event=DeltaEvent.WARNING,
                    payload={"code": "max_iterations", "message": 4096},
                )
            ],
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()

    sub_profile = Profile(name="子助手", prompt="系统", tools=[])
    agent_tool = AgentTool(engine, sub_profile, model="mock", name="helper")

    assert agent_tool.run("正常调用") == "  保留首尾空白  "
    assert engine.get_all_agents() == []

    with pytest.raises(ToolError, match="子流失败"):
        agent_tool.run("错误事件")
    with pytest.raises(ToolError, match="非预期结束原因"):
        agent_tool.run("未知终态")
    with pytest.raises(ToolError, match="达到迭代上限"):
        agent_tool.run("致命告警")
    with pytest.raises(ToolError, match="4096"):
        agent_tool.run("非字符串告警载荷")
    assert engine.get_all_agents() == []
