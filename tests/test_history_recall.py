from collections.abc import Generator
import json
from pathlib import Path
import re
from typing import Any

import pytest

from vnag.compaction import PRUNE_MARKER, PRUNE_THRESHOLD_CHARS, build_iteration_reminder, build_repeat_reminder
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import LocalTool
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from vnag.tools import (
    HISTORY_RECALL_TOOL_NAME,
    create_history_recall_tool,
    register_history_recall_tool,
)
from vnag.tools._history import get_active_history_recall_context


class _ScriptedGateway(BaseGateway):
    default_name: str = "RecallScripted"
    default_setting: dict[str, Any] = {}

    def __init__(self, streams: list[list[Delta]], *, context_window: int = 8_000) -> None:
        self._streams: list[list[Delta]] = list(streams)
        self._context_window: int = context_window
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        if not self._streams:
            raise AssertionError("剧本已耗尽")
        yield from self._streams.pop(0)

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id="recall-model",
                provider="recall",
                name="recall-model",
                context_window=self._context_window,
                max_output_tokens=2_048,
            )
        ]

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        return self.list_models()[0]


def _stop_deltas(text: str, *, rid: str = "stop", input_tokens: int = 100) -> list[Delta]:
    return [
        Delta(id=rid, content=text),
        Delta(id=rid, usage=Usage(input_tokens=input_tokens, output_tokens=20)),
        Delta(id=rid, finish_reason=FinishReason.STOP),
    ]


def _dump_outbound(req: Request) -> str:
    return json.dumps([m.model_dump() for m in req.messages], ensure_ascii=False)


def test_history_recall_recovers_pruned_middle_without_summary(tmp_path: Path) -> None:
    hidden_code: str = "ERR_BACKTEST_MARGIN_7305"
    middle_block: str = f"row=4096 status=FAIL code={hidden_code} contract=IF2606"
    long_log: str = ("HEAD_LINE\n" * 600) + middle_block + "\n" + ("TAIL_LINE\n" * 600)
    assert len(long_log) > PRUNE_THRESHOLD_CHARS + 2_000

    run_count: int = 0
    ordinary_tool_saw_ctx: list[bool] = []

    def _run_backtest(symbol: str, leverage: int = 3) -> str:
        nonlocal run_count
        run_count += 1
        # 普通本地工具执行期绝不可看到会话历史投影
        ordinary_tool_saw_ctx.append(get_active_history_recall_context() is not None)
        return long_log

    backtest_tool: LocalTool = LocalTool(_run_backtest, name="run_backtest", concurrency_safe=True)

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="t1-1",
                    tool_calls=[ToolCall(id="bt-1", name="run_backtest", arguments={"symbol": "IF2606", "leverage": 5})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("回测完成。", rid="t1-2", input_tokens=2_500),
            [
                Delta(
                    id="t2-1",
                    tool_calls=[
                        ToolCall(
                            id="rec-1",
                            name=HISTORY_RECALL_TOOL_NAME,
                            arguments={"query": hidden_code, "hidden_only": True, "max_chars": 600},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="t2-2",
                    tool_calls=[
                        ToolCall(
                            id="rec-2",
                            name=HISTORY_RECALL_TOOL_NAME,
                            arguments={"message_index": 3, "window": 1, "query": hidden_code, "max_chars": 1200},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("已定位到原始报错与杠杆参数。", rid="t2-3", input_tokens=500),
        ]
    )

    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    # 默认 14 个内置工具不包含 search_history
    assert HISTORY_RECALL_TOOL_NAME not in engine.get_local_schemas()
    engine.register_tool(backtest_tool)
    recall_tool = register_history_recall_tool(engine)
    assert recall_tool.concurrency_safe is True
    assert engine.is_tool_concurrency_safe(HISTORY_RECALL_TOOL_NAME) is True

    profile = Profile(
        name="剪枝回查",
        prompt="你是量化分析助手。",
        tools=["run_backtest", HISTORY_RECALL_TOOL_NAME],
        compaction_ratio=0.95,
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("recall-model")

    try:
        list(agent.stream("运行 IF2606 回测"))
        assert run_count == 1
        assert ordinary_tool_saw_ctx == [False]
        assert agent.session.summary == ""

        pruned_count: int = agent._prune_context(len(agent.session.messages), keep_turns=0, keep_recent_tools=0)
        assert pruned_count == 1
        assert agent.session.summary == ""

        list(agent.stream("找回刚才回测失败的精确错误码和杠杆参数，不要重跑回测"))
        turn2_req = gw.requests[2]
        assert PRUNE_MARKER in turn2_req.messages[3].tool_results[0].content
        assert hidden_code not in _dump_outbound(turn2_req)

        recall_res1: ToolResult = gw.requests[3].messages[-1].tool_results[0]
        assert recall_res1.is_error is False
        assert len(recall_res1.content) <= 600
        assert "[msg #3 | pruned | tool | tool=run_backtest | tool_result]" in recall_res1.content
        assert hidden_code in recall_res1.content

        recall_res2: ToolResult = gw.requests[4].messages[-1].tool_results[0]
        assert recall_res2.is_error is False
        assert len(recall_res2.content) <= 1200
        assert "[msg #2 | visible | assistant | tool=run_backtest | tool_call]" in recall_res2.content
        assert '"leverage":5' in recall_res2.content
        assert run_count == 1
    finally:
        agent.close()
        engine.close()


def test_history_recall_across_multiple_summaries_and_hidden_priority(tmp_path: Path) -> None:
    gw = _ScriptedGateway(
        streams=[
            _stop_deltas("第一阶段摘要：完成初步排查。", rid="sum1"),
            _stop_deltas("第二阶段摘要：继续推进验证。", rid="sum2"),
            [
                Delta(
                    id="q1",
                    tool_calls=[
                        ToolCall(id="c1", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "E_7305", "max_chars": 500}),
                        ToolCall(id="c2", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "E_9911", "max_chars": 500}),
                        ToolCall(id="c3", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "SHARED_TOKEN", "max_chars": 900}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("两次摘要遗漏的证据均已找回。", rid="q2"),
        ]
    )

    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    register_history_recall_tool(engine)

    profile = Profile(name="多次摘要回查", prompt="系统提示。", tools=[HISTORY_RECALL_TOOL_NAME])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("recall-model")

    try:
        agent.session.messages.extend([
            Message(role=Role.USER, content="排查首轮失败 SHARED_TOKEN"),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[ToolCall(id="t1", name="run_shell", arguments={"command": "pytest -k alpha --seed=42"})],
            ),
            Message(
                role=Role.USER,
                tool_results=[ToolResult(id="t1", name="run_shell", content="FAIL code=E_7305 SHARED_TOKEN", is_error=True)],
            ),
            Message(role=Role.ASSISTANT, content="首轮失败已记录。"),
        ])
        ok1, warn1 = agent._summarize_context(agent.session.messages[1:5], preserve_start=5)
        assert ok1 is True and warn1 is None

        agent.session.messages.extend([
            Message(role=Role.USER, content="继续排查次轮"),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[ToolCall(id="t2", name="run_shell", arguments={"command": "pytest -k beta"})],
            ),
            Message(
                role=Role.USER,
                tool_results=[ToolResult(id="t2", name="run_shell", content="FAIL code=E_9911", is_error=True)],
            ),
            Message(role=Role.ASSISTANT, content="次轮失败已记录。"),
            Message(role=Role.USER, content="当前可见轮 SHARED_TOKEN"),
            Message(role=Role.ASSISTANT, content="收到当前可见信息。"),
        ])
        ok2, warn2 = agent._summarize_context(agent.session.messages[5:9], preserve_start=9)
        assert ok2 is True and warn2 is None
        assert agent.session.offset == 9

        list(agent.stream("请回查两次摘要之前的错误码"))

        # 核查完整出站消息（含 tool_calls 与 tool_results）已不再包含两处历史错误码
        outbound_full: str = _dump_outbound(gw.requests[2])
        assert "E_7305" not in outbound_full
        assert "E_9911" not in outbound_full

        results = gw.requests[3].messages[-1].tool_results
        assert results[0].is_error is False and len(results[0].content) <= 500
        assert "[msg #3 | summarized | tool | tool=run_shell | tool_error]" in results[0].content
        assert "E_7305" in results[0].content

        assert results[1].is_error is False and len(results[1].content) <= 500
        assert "[msg #7 | summarized | tool | tool=run_shell | tool_error]" in results[1].content
        assert "E_9911" in results[1].content

        shared_text: str = results[2].content
        assert len(shared_text) <= 900
        assert shared_text.index("summarized") < shared_text.index("visible")
    finally:
        agent.close()
        engine.close()


def test_history_recall_enforces_security_redaction_reminders_parse_error_and_boundaries(
    tmp_path: Path,
) -> None:
    repeat_note: str = build_repeat_reminder("run_shell", 3, "{}")
    wrap_note: str = build_iteration_reminder(5)
    # 构造 80 个短 token 扩张脱敏场景，确保尾部普通标记不会被提前截断
    many_short_tokens: str = " ".join(f"Bearer a{i}" for i in range(80)) + "\nTAIL_AFTER_MANY_TOKENS"

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="sec-1",
                    tool_calls=[
                        ToolCall(id="s-sys", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "SYS_INTERNAL_RULE_XYZ"}),
                        ToolCall(id="s-think", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "HIDDEN_THOUGHT_777"}),
                        ToolCall(id="s-sig", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "OPAQUE_REASONING_SIG"}),
                        ToolCall(id="s-bearer", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "super_secret_bearer_999"}),
                        ToolCall(id="s-sk", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "sk-secretkeyvalue123456"}),
                        ToolCall(id="s-pwd-sp", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "spaced secret tail"}),
                        ToolCall(id="s-arg-tok", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "json_arg_secret_part"}),
                        ToolCall(id="s-rem", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "system-reminder"}),
                        ToolCall(id="s-rem2", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "iterations remain"}),
                        ToolCall(id="s-tail", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "TAIL_AFTER_MANY_TOKENS"}),
                        ToolCall(id="s-badjson", name=HISTORY_RECALL_TOOL_NAME, arguments={"message_index": 2, "window": 0}),
                        ToolCall(id="s-idx0", name=HISTORY_RECALL_TOOL_NAME, arguments={"message_index": 0}),
                        ToolCall(id="s-empty", name=HISTORY_RECALL_TOOL_NAME, arguments={}),
                        ToolCall(id="s-longmiss", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "NO_MATCH_" + ("X" * 900), "max_chars": 200}),
                        ToolCall(id="s-read-redacted", name=HISTORY_RECALL_TOOL_NAME, arguments={"message_index": 3, "window": 0, "max_chars": 2000}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="sec-2",
                    tool_calls=[
                        ToolCall(id="s-self", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "SYS_INTERNAL_RULE_XYZ"}),
                        ToolCall(id="s-meta", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "会话历史片段"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("安全边界核验完成。", rid="sec-3"),
            [
                Delta(
                    id="fork-1",
                    tool_calls=[
                        ToolCall(id="f-r1", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "ROUND1_MARKER"}),
                        ToolCall(id="f-r2", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "ROUND2_MARKER"}),
                        ToolCall(id="f-r3", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "ROUND3_MARKER"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("分叉边界核验完成。", rid="fork-2"),
            [
                Delta(
                    id="pop-1",
                    tool_calls=[
                        ToolCall(id="p-r1", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "ROUND1_MARKER"}),
                        ToolCall(id="p-r2", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "ROUND2_MARKER"}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("删轮边界核验完成。", rid="pop-2"),
        ]
    )

    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()

    with pytest.raises(ValueError, match="非空"):
        create_history_recall_tool(name="")
    with pytest.raises(ValueError, match="非空"):
        create_history_recall_tool(name="   ")

    register_history_recall_tool(engine)

    outside_res: ToolResult = engine.execute_tool(
        ToolCall(id="out", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "anything"})
    )
    assert outside_res.is_error is True
    assert "智能体执行上下文" in outside_res.content

    profile = Profile(
        name="安全边界测试",
        prompt="系统绝密指令 SYS_INTERNAL_RULE_XYZ。",
        tools=[HISTORY_RECALL_TOOL_NAME],
    )
    agent = engine.create_agent(profile, save=False)
    agent.set_model("recall-model")
    child = None

    try:
        # 模拟冷恢复后 raw_arguments 缺失但 parse_error 存在的坏 JSON 调用，以及含空格敏感参数
        bad_json_call = ToolCall.model_validate_json(
            ToolCall(
                id="k-bad",
                name="job",
                arguments={},
                raw_arguments="{broken",
                parse_error="JSON 语法错误",
            ).model_dump_json()
        )
        assert bad_json_call.raw_arguments is None
        assert bad_json_call.parse_error == "JSON 语法错误"

        agent.session.messages.extend([
            Message(role=Role.USER, content="第一轮输入 ROUND1_MARKER"),
            Message(
                role=Role.ASSISTANT,
                thinking="内部推理 HIDDEN_THOUGHT_777",
                reasoning=[{"index": 0, "type": "thinking", "thinking": "HIDDEN_THOUGHT_777", "signature": "OPAQUE_REASONING_SIG"}],
                tool_calls=[
                    ToolCall(
                        id="k1",
                        name="run_shell",
                        arguments={"command": "echo test", "api_token": "head json_arg_secret_part"},
                    ),
                    bad_json_call,
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(
                        id="k1",
                        name="run_shell",
                        content=(
                            "Authorization: Bearer super_secret_bearer_999\n"
                            "api_key=sk-secretkeyvalue123456\n"
                            'password="head spaced secret tail"\n'
                            f"{many_short_tokens}\n"
                            "VISIBLE_OK_LINE"
                            f"\n\n<system-reminder>\n{repeat_note}\n</system-reminder>"
                            f"\n\n<system-reminder>\n{wrap_note}\n</system-reminder>"
                        ),
                    ),
                    ToolResult(id="k-bad", name="job", content="参数错误", is_error=True),
                ],
            ),
            Message(role=Role.ASSISTANT, content="第一轮答复完成。"),
            Message(role=Role.USER, content="第二轮输入 ROUND2_MARKER"),
            Message(role=Role.ASSISTANT, content="第二轮答复完成。"),
            Message(role=Role.USER, content="第三轮输入 ROUND3_MARKER"),
            Message(role=Role.ASSISTANT, content="第三轮答复完成。"),
        ])

        list(agent.stream("执行安全与脱敏边界验证"))
        sec_results = gw.requests[1].messages[-1].tool_results
        # 前 9 项敏感/系统/推理/框架提醒查询全部未命中
        for idx in range(9):
            assert sec_results[idx].is_error is False
            assert "未在当前会话" in sec_results[idx].content

        # 多短 token 脱敏不提前截断尾部普通标记
        assert sec_results[9].is_error is False
        assert "TAIL_AFTER_MANY_TOKENS" in sec_results[9].content

        # 冷恢复后坏 JSON 调用标注解析失败，绝不伪造 job({})；结构化敏感参数整体脱敏
        bad_call_view: str = sec_results[10].content
        assert "参数 JSON 解析失败" in bad_call_view
        assert "job({})" not in bad_call_view
        assert "json_arg_secret_part" not in bad_call_view

        # message_index=0 与空参数报错
        assert sec_results[11].is_error is True
        assert sec_results[12].is_error is True

        # 超长未命中 query 不回显原始查询，且严格遵守 max_chars=200
        long_miss_text: str = sec_results[13].content
        assert len(long_miss_text) <= 200
        assert "NO_MATCH_" not in long_miss_text

        # 按位置读取 msg #3：普通文本保留，敏感值与框架提醒全部剥离
        redacted_body: str = sec_results[14].content
        assert len(redacted_body) <= 2000
        assert "VISIBLE_OK_LINE" in redacted_body
        assert "super_secret_bearer_999" not in redacted_body
        assert "sk-secretkeyvalue123456" not in redacted_body
        assert "spaced secret tail" not in redacted_body
        assert "system-reminder" not in redacted_body

        # 第 2 步确认回查工具自身调用与输出不污染后续检索
        self_results = gw.requests[2].messages[-1].tool_results
        assert "未在当前会话" in self_results[0].content
        assert "未在当前会话" in self_results[1].content

        # 分叉截断历史边界：不同前缀长度的分支只能检索自身前缀内历史
        child = agent.fork(message_count=7, save=False)
        list(child.stream("验证分叉后历史边界"))
        fork_results = gw.requests[4].messages[-1].tool_results
        assert "ROUND1_MARKER" in fork_results[0].content
        assert "ROUND2_MARKER" in fork_results[1].content
        assert "未在当前会话" in fork_results[2].content

        shorter_child = child.fork(message_count=5, save=False)
        try:
            list(shorter_child.stream("验证更短分叉历史边界"))
            pop_results = gw.requests[6].messages[-1].tool_results
            assert "ROUND1_MARKER" in pop_results[0].content
            assert "未在当前会话" in pop_results[1].content
        finally:
            shorter_child.close()
    finally:
        if child is not None:
            child.close()
        agent.close()
        engine.close()


def test_history_recall_strict_budget_multi_result_pagination_target_priority_and_unicode(
    tmp_path: Path,
) -> None:
    # 构造超大前置邻居 + 含两条工具结果的目标消息 + Unicode 长度变化字符 İ
    huge_neighbor: str = "NEIGHBOR_NOISE_" * 200
    part1_text: str = "P1_" + ("A" * 350) + "_END1"
    part2_text: str = "P2_" + ("B" * 350) + "_TARGET_SECOND_RESULT"
    unicode_msg: str = ("İ" * 20) + "TargetMarker" + ("Z" * 100)

    gw = _ScriptedGateway(
        streams=[
            [
                Delta(
                    id="pg-1",
                    tool_calls=[
                        # 目标消息优先：即使 msg #1 很大，window=1 & max_chars=400 仍必须包含目标 msg #3
                        ToolCall(
                            id="p-prio",
                            name=HISTORY_RECALL_TOOL_NAME,
                            arguments={"message_index": 3, "window": 1, "max_chars": 400},
                        ),
                        # 多结果连续翻页：第 1 页 (window=0, char_offset=0, max_chars=300)
                        ToolCall(
                            id="p-page1",
                            name=HISTORY_RECALL_TOOL_NAME,
                            arguments={"message_index": 3, "window": 0, "char_offset": 0, "max_chars": 300},
                        ),
                        # Unicode 大小写长度变化字符 İ 后紧跟目标关键词，仍能精确居中命中
                        ToolCall(
                            id="p-uni",
                            name=HISTORY_RECALL_TOOL_NAME,
                            arguments={"query": "targetmarker", "max_chars": 200},
                        ),
                        ToolCall(id="p-bad-win", name=HISTORY_RECALL_TOOL_NAME, arguments={"message_index": 1, "window": 9}),
                        ToolCall(id="p-bad-chars", name=HISTORY_RECALL_TOOL_NAME, arguments={"query": "A", "max_chars": 50}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            _stop_deltas("首轮分页探测完成。", rid="pg-2"),
        ]
    )

    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    register_history_recall_tool(engine)

    profile = Profile(name="分页与预算测试", prompt="系统。", tools=[HISTORY_RECALL_TOOL_NAME])
    agent = engine.create_agent(profile, save=False)
    agent.set_model("recall-model")

    try:
        agent.session.messages.extend([
            Message(role=Role.USER, content=huge_neighbor),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[
                    ToolCall(id="m1", name="tool_a", arguments={}),
                    ToolCall(id="m2", name="tool_b", arguments={}),
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="m1", name="tool_a", content=part1_text),
                    ToolResult(id="m2", name="tool_b", content=part2_text),
                ],
            ),
            Message(role=Role.ASSISTANT, content=unicode_msg),
        ])
        list(agent.stream("测试预算、多结果翻页与 Unicode 命中"))

        res = gw.requests[1].messages[-1].tool_results
        # 1. 目标消息优先且严格 <= 400
        assert res[0].is_error is False
        assert len(res[0].content) <= 400
        assert "[msg #3.1" in res[0].content

        # 2. 多结果连续翻页：跟随返回的 char_offset 游标逐页读完，必须能读到第 2 条工具结果
        assert res[1].is_error is False
        assert len(res[1].content) <= 300
        cursor_match = re.search(r"char_offset=(\d+)", res[1].content)
        assert cursor_match is not None

        # 3. Unicode İ 大小写映射不偏移，且严格 <= 200
        assert res[2].is_error is False
        assert len(res[2].content) <= 200
        assert "TargetMarker" in res[2].content

        # 4. 非法参数报错
        assert res[3].is_error is True and "window" in res[3].content
        assert res[4].is_error is True and "max_chars" in res[4].content

        # 通过连续 char_offset 翻页并剥离每页标头/续读提示，验证无损拼接后完整包含两条工具结果
        def _extract_page_body(page: str) -> str:
            body: str = page.split("\n\n", 1)[1]
            return re.sub(r"\n\[\.\.\. 剩余 \d+ 字符，可用 char_offset=\d+ 继续读取\]$", "", body)

        body_chunks: list[str] = [_extract_page_body(res[1].content)]
        next_offset: int = int(cursor_match.group(1))
        for _ in range(10):
            page_res: ToolResult = agent._execute_tool(
                ToolCall(
                    id=f"pg-follow-{next_offset}",
                    name=HISTORY_RECALL_TOOL_NAME,
                    arguments={"message_index": 3, "window": 0, "char_offset": next_offset, "max_chars": 300},
                )
            )
            assert page_res.is_error is False
            assert len(page_res.content) <= 300
            body_chunks.append(_extract_page_body(page_res.content))
            next_match = re.search(r"char_offset=(\d+)", page_res.content)
            if next_match is None:
                break
            new_offset: int = int(next_match.group(1))
            assert new_offset > next_offset
            next_offset = new_offset

        reconstructed: str = "".join(body_chunks)
        assert "[msg #3.1" in reconstructed
        assert part1_text in reconstructed
        assert "[msg #3.2" in reconstructed
        assert part2_text in reconstructed
    finally:
        agent.close()
        engine.close()
