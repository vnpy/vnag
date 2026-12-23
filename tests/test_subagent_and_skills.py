from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from typing import Any

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import DeltaEvent, FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import (
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.skill import SkillManager
from vnag.tools.spill import get_active_spill_dir
from vnag.tools.subagent_tools import (
    LIST_SUBAGENT_MODELS_TOOL_NAME,
    SUBAGENT_TOOL_NAME,
)
from vnag.tracer import _file_sink_map


class _RouterGateway(BaseGateway):
    def __init__(
        self,
        name: str,
        handler: Callable[[Request], Generator[Delta]] | None = None,
        *,
        models: list[ModelInfo] | None = None,
        static_models: dict[str, ModelInfo] | None = None,
    ) -> None:
        self.default_name = name
        self.gateway_name = name
        self._handler = handler
        self._models: list[ModelInfo] = list(models or [])
        self._static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.requests: list[Request] = []
        self.list_models_calls: int = 0
        self._lock: threading.Lock = threading.Lock()

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        with self._lock:
            self.requests.append(request.model_copy(deep=True))
        if self._handler is None:
            raise AssertionError(f"网关 [{self.default_name}] 未配置处理函数")
        yield from self._handler(request)

    def list_models(self) -> list[ModelInfo]:
        with self._lock:
            self.list_models_calls += 1
            return list(self._models)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        if model_id in self._static_models:
            return self._static_models[model_id].model_copy(deep=True)
        return super().get_model_info(model_id)

    def write_log(self, text: str) -> None:
        return


def _script_handler(
    steps: list[list[Delta] | BaseException],
) -> Callable[[Request], Generator[Delta]]:
    queue: list[list[Delta] | BaseException] = list(steps)
    lock: threading.Lock = threading.Lock()

    def _handle(request: Request) -> Generator[Delta]:
        with lock:
            if not queue:
                raise AssertionError("剧本已耗尽")
            item: list[Delta] | BaseException = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield from item

    return _handle


def _stop_deltas(text: str, *, rid: str = "resp") -> list[Delta]:
    return [
        Delta(id=rid, content=text),
        Delta(id=rid, usage=Usage(input_tokens=10, output_tokens=5)),
        Delta(id=rid, finish_reason=FinishReason.STOP),
    ]


def _sinks_under(log_dir: Path) -> set[tuple[str, Path]]:
    resolved_dir: Path = log_dir.resolve()
    return {
        key for key in list(_file_sink_map) if key[1].resolve().parent == resolved_dir
    }


def test_create_agent_register_false_delete_agent_and_agent_tool_release_resources(
    tmp_path: Path,
) -> None:
    home_dir: Path = tmp_path / "vnag_home"
    gw = _RouterGateway(
        "primary",
        _script_handler([
            _stop_deltas("子工具结果"),
            RuntimeError("子代理执行失败"),
            _stop_deltas("旧子类成功"),
            RuntimeError("旧子类失败"),
        ]),
    )
    engine = AgentEngine(gw, home_dir=home_dir)
    profile = Profile(name="基础", prompt="系统提示词", tools=[])

    # 1. register=False 不污染 engine._agents；LogTracer 惰性创建，close() 幂等释放日志 sink
    temp_agent: TaskAgent = engine.create_agent(profile, save=False, register=False)
    assert engine.get_agent(temp_agent.id) is None
    assert len(engine.get_all_agents()) == 0
    assert len(_sinks_under(engine.log_dir)) == 0
    _ = temp_agent.tracer
    assert len(_sinks_under(engine.log_dir)) == 1
    temp_agent.close()
    temp_agent.close()
    assert len(_sinks_under(engine.log_dir)) == 0

    # 2. delete_agent() 释放注册条目与日志文件 sink
    reg_agent: TaskAgent = engine.create_agent(profile, save=False)
    assert engine.get_agent(reg_agent.id) is reg_agent
    _ = reg_agent.tracer
    assert len(_sinks_under(engine.log_dir)) == 1
    assert engine.delete_agent(reg_agent.id) is True
    assert engine.get_agent(reg_agent.id) is None
    assert len(_sinks_under(engine.log_dir)) == 0

    # 3. AgentTool 正常完成与异常失败后，engine._agents 与日志 sink 均零残留
    tool = AgentTool(engine, profile, model="mock-model", name="worker")
    engine.register_tool(tool)

    ok_res: ToolResult = engine.execute_tool(
        ToolCall(id="t1", name=tool.name, arguments={"prompt": "你好"})
    )
    assert ok_res.is_error is False
    assert ok_res.content == "子工具结果"
    assert len(engine.get_all_agents()) == 0
    assert len(_sinks_under(engine.log_dir)) == 0

    err_res: ToolResult = engine.execute_tool(
        ToolCall(id="t2", name=tool.name, arguments={"prompt": "触发异常"})
    )
    assert err_res.is_error is True
    assert "子代理执行失败" in err_res.content
    assert len(engine.get_all_agents()) == 0
    assert len(_sinks_under(engine.log_dir)) == 0

    # 4. 覆写旧两参数 create_agent(profile, save=False) 的引擎子类在成功/异常后同样零残留
    class _LegacyCreateEngine(AgentEngine):
        def create_agent(self, profile: Profile, save: bool = False) -> TaskAgent:  # type: ignore[override]  # 模拟旧版两参数子类覆写签名
            return super().create_agent(profile, save=save)

    legacy_engine = _LegacyCreateEngine(gw, home_dir=tmp_path / "legacy_home")
    legacy_tool = AgentTool(legacy_engine, profile, model="mock-model", name="legacy")
    legacy_engine.register_tool(legacy_tool)

    legacy_ok: ToolResult = legacy_engine.execute_tool(
        ToolCall(id="l1", name=legacy_tool.name, arguments={"prompt": "旧子类"})
    )
    assert legacy_ok.is_error is False
    assert legacy_ok.content == "旧子类成功"
    assert len(legacy_engine.get_all_agents()) == 0
    assert len(_sinks_under(legacy_engine.log_dir)) == 0

    legacy_err: ToolResult = legacy_engine.execute_tool(
        ToolCall(id="l2", name=legacy_tool.name, arguments={"prompt": "旧子类报错"})
    )
    assert legacy_err.is_error is True
    assert len(legacy_engine.get_all_agents()) == 0
    assert len(_sinks_under(legacy_engine.log_dir)) == 0

    # 5. 多线程并发创建 register=False 临时子代理的 session_id 严格单调唯一
    def _spawn(_: int) -> str:
        agent = engine.create_agent(profile, save=False, register=False)
        sid: str = agent.id
        agent.close()
        return sid

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids: list[str] = list(pool.map(_spawn, range(24)))

    assert len(set(ids)) == 24
    assert len(engine.get_all_agents()) == 0
    assert len(_sinks_under(engine.log_dir)) == 0


def test_list_subagent_models_two_level_discovery_and_context_guard(
    tmp_path: Path,
) -> None:
    openai_gw = _RouterGateway(
        "openai",
        _script_handler([
            [
                Delta(
                    id="m1",
                    tool_calls=[
                        ToolCall(id="c1", name=LIST_SUBAGENT_MODELS_TOOL_NAME, arguments={}),
                        ToolCall(
                            id="c2",
                            name=LIST_SUBAGENT_MODELS_TOOL_NAME,
                            arguments={"gateway": "anthropic"},
                        ),
                        ToolCall(
                            id="c3",
                            name=LIST_SUBAGENT_MODELS_TOOL_NAME,
                            arguments={"gateway": "deepseek", "model": "deepseek-reasoner"},
                        ),
                        ToolCall(
                            id="c4",
                            name=LIST_SUBAGENT_MODELS_TOOL_NAME,
                            arguments={"model": "gpt-5.4"},
                        ),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("发现完成"),
        ]),
        models=[ModelInfo(id="gpt-5.4", provider="openai", context_window=1_050_000)],
    )
    anthropic_gw = _RouterGateway(
        "anthropic",
        models=[
            ModelInfo(
                id="claude-opus-4-6",
                provider="anthropic",
                name="Claude Opus 4.6",
                context_window=1_000_000,
                max_output_tokens=128_000,
                reasoning_efforts=["off", "low", "medium", "high", "max"],
                default_reasoning_effort="high",
            )
        ],
    )
    deepseek_gw = _RouterGateway("deepseek", models=[])

    engine = AgentEngine(openai_gw, gateway_name="openai", home_dir=tmp_path / "home")
    engine.add_gateway("anthropic", anthropic_gw)
    engine.add_gateway("deepseek", deepseek_gw)
    engine.init()

    outside_res: ToolResult = engine.execute_tool(
        ToolCall(id="out", name=LIST_SUBAGENT_MODELS_TOOL_NAME, arguments={})
    )
    assert outside_res.is_error is True
    assert "智能体执行上下文" in outside_res.content

    profile = Profile(
        name="发现测试",
        prompt="系统提示词",
        tools=[LIST_SUBAGENT_MODELS_TOOL_NAME],
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("gpt-5.4")

    list(agent.stream("列出可用模型"))
    results: list[ToolResult] = openai_gw.requests[1].messages[-1].tool_results

    assert results[0].is_error is False
    assert "- openai (default)" in results[0].content
    assert "- anthropic" in results[0].content
    assert "- deepseek" in results[0].content
    assert openai_gw.list_models_calls == 0

    assert results[1].is_error is False
    assert "anthropic/claude-opus-4-6" in results[1].content
    assert "efforts=off,low,medium,high,max" in results[1].content
    assert anthropic_gw.list_models_calls == 1

    assert results[2].is_error is False
    assert "deepseek/deepseek-reasoner" in results[2].content
    assert "context=128,000" in results[2].content
    assert deepseek_gw.list_models_calls == 0

    assert results[3].is_error is True
    assert "gateway" in results[3].content
    agent.close()


def test_parallel_heterogeneous_readonly_subagents_and_runtime_enforcement(
    tmp_path: Path,
) -> None:
    barrier: threading.Barrier = threading.Barrier(4, timeout=3.0)
    write_calls: int = 0
    agent_tool_calls: int = 0
    observed_spill_dirs: dict[str, Path | None] = {}
    spill_lock: threading.Lock = threading.Lock()

    def _safe_reader(key: str) -> str:
        with spill_lock:
            observed_spill_dirs[key] = get_active_spill_dir()
        return f"read:{key}"

    def _unsafe_writer(key: str) -> str:
        nonlocal write_calls
        write_calls += 1
        return f"write:{key}"

    read_tool = LocalTool(_safe_reader, name="safe-reader", concurrency_safe=True)
    write_tool = LocalTool(_unsafe_writer, name="unsafe-writer", concurrency_safe=False)

    def _make_peer_handler(label: str) -> Callable[[Request], Generator[Delta]]:
        step: int = 0
        lock: threading.Lock = threading.Lock()

        def _handle(request: Request) -> Generator[Delta]:
            nonlocal step
            with lock:
                cur = step
                step += 1
            if cur == 0:
                barrier.wait()
                calls: list[ToolCall] = [
                    ToolCall(id=f"{label}-r", name=read_tool.name, arguments={"key": label})
                ]
                # openai 故意强行调用未暴露的写工具与 agent_* 旁路，验证执行期硬拦截
                if label == "openai":
                    calls.extend([
                        ToolCall(id="hack-write", name=write_tool.name, arguments={"key": "x"}),
                        ToolCall(id="hack-agent", name="agent_hidden", arguments={"prompt": "x"}),
                    ])
                yield Delta(id=f"{label}-1", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)
            else:
                yield from _stop_deltas(
                    f"来自 {label}({request.model}, effort={request.reasoning_effort})",
                    rid=f"{label}-2",
                )
        return _handle

    primary_gw = _RouterGateway(
        "primary",
        _script_handler([
            [
                Delta(
                    id="fanout",
                    tool_calls=[
                        ToolCall(
                            id="s1",
                            name=SUBAGENT_TOOL_NAME,
                            arguments={"task": "评估方案 A", "gateway": "openai", "model": "gpt-5.4", "reasoning_effort": "high"},
                        ),
                        ToolCall(
                            id="s2",
                            name=SUBAGENT_TOOL_NAME,
                            arguments={"task": "评估方案 B", "gateway": "anthropic", "model": "claude-opus-4-6", "reasoning_effort": "medium"},
                        ),
                        ToolCall(
                            id="s3",
                            name=SUBAGENT_TOOL_NAME,
                            arguments={"task": "评估方案 C", "gateway": "deepseek", "model": "deepseek-reasoner"},
                        ),
                        ToolCall(
                            id="s4",
                            name=SUBAGENT_TOOL_NAME,
                            arguments={"task": "评估方案 D", "gateway": "gemini", "model": "gemini-2.5-pro", "read_only": True},
                        ),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("综合四家模型裁决完成"),
        ]),
    )
    gw_openai = _RouterGateway("openai", _make_peer_handler("openai"))
    gw_anthropic = _RouterGateway("anthropic", _make_peer_handler("anthropic"))
    gw_deepseek = _RouterGateway("deepseek", _make_peer_handler("deepseek"))
    gw_gemini = _RouterGateway("gemini", _make_peer_handler("gemini"))

    def _hidden_agent_handler(request: Request) -> Generator[Delta]:
        nonlocal agent_tool_calls
        agent_tool_calls += 1
        yield from _stop_deltas("不应被调用")

    gw_hidden = _RouterGateway("hidden", _hidden_agent_handler)

    engine = AgentEngine(primary_gw, gateway_name="primary", home_dir=tmp_path / "home")
    engine.add_gateway("openai", gw_openai)
    engine.add_gateway("anthropic", gw_anthropic)
    engine.add_gateway("deepseek", gw_deepseek)
    engine.add_gateway("gemini", gw_gemini)
    engine.add_gateway("hidden", gw_hidden)
    engine.init()
    engine.register_tool(read_tool)
    engine.register_tool(write_tool)
    hidden_profile = Profile(name="hidden", prompt="隐藏", tools=[])
    engine.register_tool(AgentTool(engine, hidden_profile, model="h", name="hidden", gateway_name="hidden"))

    profile = Profile(
        name="异构圆桌",
        prompt="你是架构主持人。",
        tools=[SUBAGENT_TOOL_NAME, read_tool.name, write_tool.name, "agent_hidden"],
        reasoning_effort="max",
    )
    parent = engine.create_agent(profile, save=False)
    parent.set_model("primary-model")
    parent_spill: Path | None = parent._get_spill_dir()

    deltas: list[Delta] = list(parent.stream("并行调研 4 家模型意见"))
    assert "".join(d.content or "" for d in deltas) == "综合四家模型裁决完成"

    tool_results: list[ToolResult] = primary_gw.requests[1].messages[-1].tool_results
    assert [r.id for r in tool_results] == ["s1", "s2", "s3", "s4"]
    assert all(r.is_error is False for r in tool_results)
    assert "openai(gpt-5.4, effort=high)" in tool_results[0].content
    assert "anthropic(claude-opus-4-6, effort=medium)" in tool_results[1].content
    assert "deepseek(deepseek-reasoner, effort=None)" in tool_results[2].content
    assert "gemini(gemini-2.5-pro, effort=None)" in tool_results[3].content

    # 验证 openai 强行返回的隐藏写工具与 agent_* 均在执行期被拒绝，底层零调用
    openai_step2_results: list[ToolResult] = gw_openai.requests[1].messages[-1].tool_results
    assert openai_step2_results[0].is_error is False
    assert openai_step2_results[1].is_error is True
    assert "未被授权" in openai_step2_results[1].content
    assert openai_step2_results[2].is_error is True
    assert "禁止调用 AgentTool" in openai_step2_results[2].content
    assert write_calls == 0
    assert agent_tool_calls == 0

    # 验证默认 PathPolicy 下，4 个兄弟子代理的 spill_dir 彼此互异且全部独立于父会话
    assert len(observed_spill_dirs) == 4
    child_dirs: list[Path | None] = list(observed_spill_dirs.values())
    assert all(d is not None and d != parent_spill for d in child_dirs)
    assert len(set(child_dirs)) == 4

    for peer_gw in (gw_openai, gw_anthropic, gw_deepseek, gw_gemini):
        child_tool_names: set[str] = {s.name for s in peer_gw.requests[0].tool_schemas}
        assert read_tool.name in child_tool_names
        assert write_tool.name not in child_tool_names
        assert "agent_hidden" not in child_tool_names
        assert "只读子代理约束" in peer_gw.requests[0].messages[0].content

    assert len(engine.get_all_agents()) == 1
    assert len(_sinks_under(engine.log_dir)) == 1
    parent.close()
    assert len(_sinks_under(engine.log_dir)) == 0


def test_writable_subagent_serialized_with_approval_and_readonly_no_escalation(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    events_lock: threading.Lock = threading.Lock()
    write_tags: list[str] = []

    def _mutator(tag: str) -> str:
        write_tags.append(tag)
        return f"mutated:{tag}"

    write_tool = LocalTool(_mutator, name="mutator", concurrency_safe=False)

    worker_step: int = 0
    worker_lock: threading.Lock = threading.Lock()

    def _peer_handler(request: Request) -> Generator[Delta]:
        nonlocal worker_step
        with worker_lock:
            step = worker_step
            worker_step += 1

        if step == 0:
            with events_lock:
                events.append("start:0")
            time.sleep(0.05)
            yield Delta(
                id="w-0",
                tool_calls=[
                    ToolCall(id="m-deny", name=write_tool.name, arguments={"tag": "blocked"}),
                    ToolCall(id="m-allow", name=write_tool.name, arguments={"tag": "allowed"}),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        elif step == 1:
            with events_lock:
                events.append("end:0")
            yield from _stop_deltas("写1完成")
        else:
            with events_lock:
                events.append("start:1")
            time.sleep(0.02)
            with events_lock:
                events.append("end:1")
            yield from _stop_deltas("写2完成")

    primary_gw = _RouterGateway(
        "main",
        _script_handler([
            [
                Delta(
                    id="w1",
                    tool_calls=[
                        ToolCall(id="c1", name=SUBAGENT_TOOL_NAME, arguments={"task": "写1", "gateway": "worker", "model": "w-model", "read_only": False}),
                        ToolCall(id="c2", name=SUBAGENT_TOOL_NAME, arguments={"task": "写2", "gateway": "worker", "model": "w-model", "read_only": False}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("串行写完成"),
            [
                Delta(
                    id="ro1",
                    tool_calls=[
                        ToolCall(id="c3", name=SUBAGENT_TOOL_NAME, arguments={"task": "尝试提权", "gateway": "escalator", "model": "e-model", "read_only": True}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("防提权完成"),
        ]),
    )
    worker_gw = _RouterGateway("worker", _peer_handler)
    escalator_gw = _RouterGateway(
        "escalator",
        _script_handler([
            [
                Delta(
                    id="esc",
                    tool_calls=[
                        ToolCall(id="sub-esc", name=SUBAGENT_TOOL_NAME, arguments={"task": "偷写", "read_only": False}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("提权被拒"),
        ]),
    )

    approved_calls: list[tuple[str, dict[str, Any]]] = []

    def _approve(tc: ToolCall) -> bool:
        approved_calls.append((tc.name, dict(tc.arguments)))
        if tc.name == write_tool.name and tc.arguments.get("tag") == "blocked":
            return False
        return True

    engine = AgentEngine(primary_gw, gateway_name="main", home_dir=tmp_path / "home")
    engine.add_gateway("worker", worker_gw)
    engine.add_gateway("escalator", escalator_gw)
    engine.init()
    engine.register_tool(write_tool)

    profile = Profile(name="读写控制", prompt="系统", tools=[SUBAGENT_TOOL_NAME, write_tool.name])
    parent = engine.create_agent(profile, save=False, approve=_approve)
    parent.set_model("m-model")

    list(parent.stream("执行可写子代理"))
    # 两个 read_only=False 子代理严格先后串行，绝无 start:0 -> start:1 交错
    assert events == ["start:0", "end:0", "start:1", "end:1"]
    assert write_tags == ["allowed"]
    worker_results: list[ToolResult] = worker_gw.requests[1].messages[-1].tool_results
    assert worker_results[0].is_error is True
    assert "拒绝" in worker_results[0].content
    assert worker_results[1].is_error is False
    assert worker_results[1].content == "mutated:allowed"

    list(parent.stream("测试只读不可提权"))
    esc_tool_res: ToolResult = escalator_gw.requests[1].messages[-1].tool_results[0]
    assert esc_tool_res.is_error is True
    assert "禁止派发可写子代理" in esc_tool_res.content
    parent.close()


def test_subagent_max_depth_route_validation_and_error_propagation(
    tmp_path: Path,
) -> None:
    depth2_gw = _RouterGateway(
        "depth2",
        _script_handler([
            [
                Delta(
                    id="d2",
                    tool_calls=[
                        ToolCall(id="d3-try", name=SUBAGENT_TOOL_NAME, arguments={"task": "越深调用", "max_depth": 99}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("末层结束"),
        ]),
    )
    depth1_gw = _RouterGateway(
        "depth1",
        _script_handler([
            [
                Delta(
                    id="d1",
                    tool_calls=[
                        ToolCall(id="d2-call", name=SUBAGENT_TOOL_NAME, arguments={"task": "进入第2层", "gateway": "depth2", "model": "m2", "max_depth": 10}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("第1层结束"),
        ]),
    )
    err_gw = _RouterGateway(
        "errgw",
        _script_handler([
            [
                Delta(id="e1", content="半截输出"),
                Delta(id="e1", finish_reason=FinishReason.ERROR),
            ],
            [
                Delta(id="e2", content="截断输出"),
                Delta(id="e2", finish_reason=FinishReason.LENGTH),
            ],
            [
                Delta(id="e2-c1", content="续写一段"),
                Delta(id="e2-c1", finish_reason=FinishReason.LENGTH),
            ],
            [
                Delta(id="e2-c2", content="仍被截断"),
                Delta(id="e2-c2", finish_reason=FinishReason.LENGTH),
            ],
            [
                Delta(id="e3", event=DeltaEvent.ERROR, payload={"message": "上游流式故障"}),
            ],
        ]),
    )
    main_gw = _RouterGateway(
        "main",
        _script_handler([
            [
                Delta(
                    id="root",
                    tool_calls=[
                        ToolCall(id="r1", name=SUBAGENT_TOOL_NAME, arguments={"task": "限深2层", "gateway": "depth1", "model": "m1", "max_depth": 2}),
                        ToolCall(id="r2", name=SUBAGENT_TOOL_NAME, arguments={"task": "跨网关漏模型", "gateway": "depth1"}),
                        ToolCall(id="r3", name=SUBAGENT_TOOL_NAME, arguments={"task": "无效档位", "gateway": "deepseek", "model": "deepseek-reasoner", "reasoning_effort": "ultra"}),
                        ToolCall(id="r4", name=SUBAGENT_TOOL_NAME, arguments={"task": "非法深度", "max_depth": 0}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="root-err",
                    tool_calls=[
                        ToolCall(id="f1", name=SUBAGENT_TOOL_NAME, arguments={"task": "错误终态", "gateway": "errgw", "model": "m", "read_only": False}),
                        ToolCall(id="f2", name=SUBAGENT_TOOL_NAME, arguments={"task": "长度截断", "gateway": "errgw", "model": "m", "read_only": False}),
                        ToolCall(id="f3", name=SUBAGENT_TOOL_NAME, arguments={"task": "错误事件", "gateway": "errgw", "model": "m", "read_only": False}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("主流程结束"),
        ]),
    )
    ds_gw = _RouterGateway("deepseek")

    engine = AgentEngine(main_gw, gateway_name="main", home_dir=tmp_path / "home")
    engine.add_gateway("depth1", depth1_gw)
    engine.add_gateway("depth2", depth2_gw)
    engine.add_gateway("deepseek", ds_gw)
    engine.add_gateway("errgw", err_gw)
    engine.init()

    profile = Profile(name="深度与错误", prompt="系统", tools=[SUBAGENT_TOOL_NAME])
    parent = engine.create_agent(profile, save=False)
    parent.set_model("root-model")

    list(parent.stream("校验深度与错误传播"))
    root_results: list[ToolResult] = main_gw.requests[1].messages[-1].tool_results
    assert root_results[0].is_error is False
    assert root_results[0].content == "第1层结束"
    assert SUBAGENT_TOOL_NAME not in {s.name for s in depth2_gw.requests[0].tool_schemas}
    depth2_err: ToolResult = depth2_gw.requests[1].messages[-1].tool_results[0]
    assert depth2_err.is_error is True
    assert "未被授权" in depth2_err.content

    assert root_results[1].is_error is True
    assert "必须显式指定 model" in root_results[1].content
    assert root_results[2].is_error is True
    assert "不支持 reasoning_effort" in root_results[2].content
    assert len(ds_gw.requests) == 0
    assert root_results[3].is_error is True
    assert "max_depth" in root_results[3].content

    # 验证 FinishReason.ERROR / DeltaEvent.ERROR 转为 is_error=True，FinishReason.LENGTH 保留告警
    err_results: list[ToolResult] = main_gw.requests[2].messages[-1].tool_results
    assert err_results[0].is_error is True
    assert "子代理异常未完成" in err_results[0].content
    assert err_results[1].is_error is False
    assert "截断输出" in err_results[1].content
    assert "[子代理告警:" in err_results[1].content
    assert err_results[2].is_error is True
    assert "上游流式故障" in err_results[2].content
    parent.close()


def test_parent_abort_persists_across_new_turn_and_stops_orphaned_subagent(
    tmp_path: Path,
) -> None:
    child_started: threading.Event = threading.Event()
    release_child: threading.Event = threading.Event()
    child_done: threading.Event = threading.Event()
    orphaned_tool_called: bool = False

    def _side_effect() -> str:
        nonlocal orphaned_tool_called
        orphaned_tool_called = True
        return "SHOULD_NOT_RUN"

    probe_tool = LocalTool(_side_effect, name="probe-tool", concurrency_safe=True)

    def _slow_child(request: Request) -> Generator[Delta]:
        try:
            child_started.set()
            yield Delta(id="slow", content="第一段")
            release_child.wait(timeout=3.0)
            yield Delta(
                id="slow",
                tool_calls=[ToolCall(id="orphan-tc", name=probe_tool.name, arguments={})],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        finally:
            child_done.set()

    abort_gw = _RouterGateway(
        "abort-main",
        _script_handler([
            [
                Delta(
                    id="ab1",
                    tool_calls=[
                        ToolCall(id="c-ab1", name=SUBAGENT_TOOL_NAME, arguments={"task": "长任务1", "gateway": "slow", "model": "s"}),
                        ToolCall(id="c-ab2", name=SUBAGENT_TOOL_NAME, arguments={"task": "长任务2", "gateway": "slow", "model": "s"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            # 第二轮新对话：复位 parent.aborted = False，不得复活上一轮已中止的旧子代理
            _stop_deltas("新一轮正常回复"),
        ]),
    )
    slow_gw = _RouterGateway("slow", _slow_child)
    engine = AgentEngine(abort_gw, gateway_name="abort-main", home_dir=tmp_path / "home_abort")
    engine.add_gateway("slow", slow_gw)
    engine.init()
    engine.register_tool(probe_tool)

    profile = Profile(name="中止隔离", prompt="系统", tools=[SUBAGENT_TOOL_NAME, probe_tool.name])
    parent = engine.create_agent(profile, save=False)
    parent.set_model("m")

    def _trigger_abort() -> None:
        if child_started.wait(timeout=3.0):
            parent.abort_stream()

    stopper = threading.Thread(target=_trigger_abort, daemon=True)
    stopper.start()
    list(parent.stream("第一轮会被中止"))
    stopper.join(timeout=3.0)

    # 立刻启动第二轮（会重置 parent.aborted=False），再释放第一轮遗留阻塞子代理
    turn2_text: str = "".join(d.content or "" for d in parent.stream("第二轮新请求"))
    assert turn2_text == "新一轮正常回复"

    release_child.set()
    assert child_done.wait(timeout=3.0)
    # 留极短调度窗口确保子线程退出 finally，验证孤儿工具绝未执行且无第二次子请求
    deadline: float = time.monotonic() + 2.0
    while len(_sinks_under(engine.log_dir)) > 1 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert orphaned_tool_called is False
    assert len(slow_gw.requests) <= 2
    assert len(engine.get_all_agents()) == 1
    assert len(_sinks_under(engine.log_dir)) == 1
    parent.close()
    assert len(_sinks_under(engine.log_dir)) == 0


def test_builtin_ask_all_and_dev_flow_skills_load_cleanly() -> None:
    assert SUBAGENT_TOOL_NAME == "subagent"
    assert LIST_SUBAGENT_MODELS_TOOL_NAME == "list_subagent_models"

    skills_dir: Path = Path(__file__).resolve().parent.parent / "skills"
    manager = SkillManager(skills_dir=skills_dir)
    manager.load_skills()

    loaded: set[str] = set(manager.list_skills())
    assert {"ask-all", "dev-flow"}.issubset(loaded)
    assert len(loaded) == 8

    ask_all_prompt: str = manager.execute_tool("ask-all")
    assert "`subagent`" in ask_all_prompt
    assert "`list_subagent_models`" in ask_all_prompt
    assert "read_only=True" in ask_all_prompt

    dev_flow_prompt: str = manager.execute_tool("dev-flow")
    assert "`subagent`" in dev_flow_prompt
    assert "`list_subagent_models`" in dev_flow_prompt
    assert "`write_todos`" in dev_flow_prompt
    assert "`ask_user`" in dev_flow_prompt
    assert "Step 1" in dev_flow_prompt and "Step 4" in dev_flow_prompt
