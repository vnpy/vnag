from collections.abc import Generator, Iterator
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import (
    BaseGateway,
    build_tool_call,
    parse_tool_arguments,
    sanitize_diagnostic,
)
from vnag.gateways.bailian_gateway import BailianGateway
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.deepseek_gateway import DeepseekGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.local import LocalManager, LocalTool
from vnag.mcp import McpManager
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    ToolError,
    Usage,
)
from vnag.skill import SkillManager


class _ClosableStream:
    def __init__(self, items: list[Any]) -> None:
        self._items: list[Any] = list(items)
        self.chunks_read: int = 0
        self.closed: bool = False

    def __iter__(self) -> Iterator[Any]:
        for item in self._items:
            self.chunks_read += 1
            yield item

    def close(self) -> None:
        self.closed = True


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"

    def __init__(self, streams: list[Any] | None = None) -> None:
        self.streams: list[Any] = list(streams or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="", content="", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        source: Any = self.streams.pop(0)
        if callable(source):
            yield from source(request)
        else:
            yield from source

    def list_models(self) -> list[ModelInfo]:
        return []


def test_sanitize_diagnostic_redacts_secrets_is_idempotent_and_truncates() -> None:
    raw: str = (
        "req failed\x00\x07\ud800 "
        "Authorization: Bearer 12345 "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9 "
        "Authorization: Basic dXNlcjpwYXNz "
        "access_token=tok_access_99&keep=1 "
        "https://api.example.invalid/v1?token=qs_secret_88&page=2 "
        "AWS_SECRET_ACCESS_KEY=aws_sec_777 "
        "api_key=my_secret_value_123 "
        '{"x-api-key": "ant-secret-999999"} '
        "unexpected token '}' max_tokens=1024 "
        "key sk-proj-abcdef123456"
    )
    sanitized: str = sanitize_diagnostic(raw)

    assert "\x00" not in sanitized
    assert "\x07" not in sanitized
    assert "\ud800" not in sanitized
    for leaked in (
        "12345",
        "eyJhbGciOiJIUzI1NiJ9",
        "dXNlcjpwYXNz",
        "tok_access_99",
        "qs_secret_88",
        "aws_sec_777",
        "my_secret_value_123",
        "ant-secret-999999",
        "abcdef123456",
    ):
        assert leaked not in sanitized

    assert "Authorization: Bearer ***" in sanitized
    assert "Authorization: Basic ***" in sanitized
    assert "access_token=***&keep=1" in sanitized
    assert "?token=***&page=2" in sanitized
    assert "AWS_SECRET_ACCESS_KEY=***" in sanitized
    assert "unexpected token '}'" in sanitized
    assert "max_tokens=1024" in sanitized
    assert "sk-***" in sanitized

    # 重复脱敏必须幂等，不出现 Authorization: *** *** 退化
    assert sanitize_diagnostic(sanitized) == sanitized

    long_text: str = "x" * 600
    clipped: str = sanitize_diagnostic(long_text)
    assert len(clipped) == 512
    assert clipped.endswith("...")

    assert sanitize_diagnostic("abcdef", max_len=3) == "abc"
    assert sanitize_diagnostic("abcdef", max_len=2) == "ab"


@pytest.mark.parametrize(
    "raw_json",
    [
        "",
        "   ",
        "{bad",
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1e999}',
        '{"a": "\\ud800"}',
        '{"a": ' + "[" * 5000 + "]" * 5000 + "}",
        "[1, 2, 3]",
        '"hello"',
        "123",
        "null",
    ],
)
def test_parse_tool_arguments_rejects_invalid_payloads_and_stays_serializable(
    raw_json: str,
) -> None:
    with pytest.raises(ToolError):
        parse_tool_arguments("demo_tool", raw_json)

    tc: ToolCall = build_tool_call("call-1", "demo_tool", raw_json)
    assert tc.arguments == {}
    assert tc.raw_arguments is not None
    assert tc.parse_error is not None
    assert "demo_tool" in tc.parse_error

    # 验证异常载荷不会导致 Pydantic JSON 序列化崩溃（LogTracer / Session 依赖）
    serialized: str = Delta(id="d-1", tool_calls=[tc]).model_dump_json()
    assert '"parse_error"' in serialized
    assert '"raw_arguments"' not in serialized


def test_parse_tool_arguments_enforces_explicit_nesting_depth_limit() -> None:
    """嵌套深度限制须独立于解释器 C 递归栈，精确放行边界并拒绝超深字符串与字典。"""
    ok_raw: str = '{"a": ' + "[" * 128 + "]" * 128 + "}"
    parsed: dict[str, Any] = parse_tool_arguments("depth_tool", ok_raw)
    assert isinstance(parsed["a"], list)

    ok_call: ToolCall = build_tool_call("c-depth-ok", "depth_tool", parsed)
    assert ok_call.parse_error is None
    assert ok_call.arguments == parsed

    too_deep_raw: str = '{"a": ' + "[" * 129 + "]" * 129 + "}"
    with pytest.raises(ToolError, match="嵌套深度超过上限"):
        parse_tool_arguments("depth_tool", too_deep_raw)

    deep_list: list[Any] = []
    node: list[Any] = deep_list
    for _ in range(128):
        nxt: list[Any] = []
        node.append(nxt)
        node = nxt
    bad_call: ToolCall = build_tool_call("c-depth-bad", "depth_tool", {"a": deep_list})
    assert bad_call.arguments == {}
    assert bad_call.parse_error is not None
    assert "嵌套深度超过上限" in bad_call.parse_error


def test_build_tool_call_valid_non_string_and_secret_exclusion() -> None:
    assert parse_tool_arguments("calc", '{"x": 1}') == {"x": 1}
    assert parse_tool_arguments("noop", "{}") == {}

    ok_str: ToolCall = build_tool_call("c1", "calc", '{"x": 1}')
    assert ok_str == ToolCall(id="c1", name="calc", arguments={"x": 1})
    assert ok_str.raw_arguments is None
    assert ok_str.parse_error is None

    ok_dict: ToolCall = build_tool_call("c2", "calc", {"x": 2})
    assert ok_dict == ToolCall(id="c2", name="calc", arguments={"x": 2})
    assert ok_dict.raw_arguments is None
    assert ok_dict.parse_error is None

    bad_dict_inf: ToolCall = build_tool_call("c-inf", "calc", {"x": float("inf")})
    assert bad_dict_inf.arguments == {}
    assert bad_dict_inf.parse_error is not None

    bad_dict_surrogate: ToolCall = build_tool_call("c-sur", "calc", {"x": "\ud800"})
    assert bad_dict_surrogate.arguments == {}
    assert bad_dict_surrogate.parse_error is not None

    bad_type: ToolCall = build_tool_call("c3", "calc", [1, 2])
    assert bad_type.arguments == {}
    assert bad_type.raw_arguments == "[1, 2]"
    assert bad_type.parse_error is not None
    assert "list" in bad_type.parse_error

    # 含合成凭据的截断坏 JSON：raw_arguments 既在内存脱敏，又不进入日志与会话序列化
    secret_call: ToolCall = build_tool_call(
        "c-sec",
        "http_get",
        '{"headers": {"Authorization": "Bearer secret_jwt_value_999"',
    )
    assert secret_call.parse_error is not None
    assert secret_call.raw_arguments is not None
    assert "secret_jwt_value_999" not in secret_call.raw_arguments
    assert "secret_jwt_value_999" not in secret_call.parse_error

    delta_json: str = Delta(id="d", tool_calls=[secret_call]).model_dump_json()
    session: Session = Session(
        id="s1",
        profile="p",
        name="n",
        messages=[Message(role=Role.ASSISTANT, tool_calls=[secret_call])],
    )
    session_json: str = session.model_dump_json()
    for dumped in (delta_json, session_json):
        assert "secret_jwt_value_999" not in dumped
        assert "raw_arguments" not in dumped


def test_local_skill_mcp_managers_raise_tool_error(tmp_path: Path) -> None:
    local_mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty_tools")

    def _raise_tool_error() -> str:
        raise ToolError("明确业务错误")

    def _raise_runtime_error() -> str:
        raise RuntimeError(
            "上游失败 Authorization: Bearer secret_token_abcdef " + ("z" * 600)
        )

    biz_tool: LocalTool = LocalTool(_raise_tool_error, name="biz-err")
    rt_tool: LocalTool = LocalTool(_raise_runtime_error, name="rt-err")
    local_mgr.register_tool(biz_tool)
    local_mgr.register_tool(rt_tool)

    with pytest.raises(ToolError, match="未找到"):
        local_mgr.execute_tool("non_existent_tool", {})

    with pytest.raises(ToolError, match="明确业务错误"):
        local_mgr.execute_tool(biz_tool.name, {})

    with pytest.raises(ToolError) as exc_info:
        local_mgr.execute_tool(rt_tool.name, {})
    err_text: str = str(exc_info.value)
    assert "secret_token_abcdef" not in err_text
    assert "Authorization: Bearer ***" in err_text
    assert len(err_text) <= 512

    skill_mgr: SkillManager = SkillManager(skills_dir=tmp_path / "skills")
    with pytest.raises(ToolError, match="不能为空"):
        skill_mgr.execute_tool("")
    with pytest.raises(ToolError, match="不存在"):
        skill_mgr.execute_tool("missing-skill")

    mcp_mgr: McpManager = McpManager(home_dir=tmp_path)
    with pytest.raises(ToolError, match="未初始化"):
        mcp_mgr.execute_tool("remote_ping", {})


def test_mcp_manager_marks_error_results_and_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traceback

    import vnag.mcp as mcp_mod

    (tmp_path / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"demo": {"command": "fake-mcp"}}}),
        encoding="utf-8",
    )

    class _FakeMcpSession:
        async def list_tools(self, cursor: str | None = None) -> Any:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(name="ok_tool", description="ok", inputSchema={"type": "object", "properties": {}}),
                    SimpleNamespace(name="flag_err", description="err", inputSchema={"type": "object", "properties": {}}),
                    SimpleNamespace(name="camel_err", description="err", inputSchema={"type": "object", "properties": {}}),
                    SimpleNamespace(name="boom", description="boom", inputSchema={"type": "object", "properties": {}}),
                ],
                nextCursor=None,
            )

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            read_timeout_seconds: Any = None,
        ) -> Any:
            if name == "flag_err":
                return SimpleNamespace(is_error=True, content="bad input")
            if name == "camel_err":
                return SimpleNamespace(isError=True, content="camel bad input")
            if name == "boom":
                raise RuntimeError("failed with sk-live-987654321")
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")])

    async def _fake_open_session(stack: Any, config: Any, sdk: Any) -> Any:
        return _FakeMcpSession()

    dummy_sdk = mcp_mod.McpSdk(None, None, None, None, None)
    monkeypatch.setattr(mcp_mod, "import_mcp_sdk", lambda: dummy_sdk)
    monkeypatch.setattr(mcp_mod, "_open_mcp_session", _fake_open_session)

    with McpManager(home_dir=tmp_path) as mgr:
        assert mgr.execute_tool("demo_ok_tool", {}) == "ok"
        assert mgr.execute_tool("ok_tool", {}) == "ok"

        with pytest.raises(ToolError, match="flag_err"):
            mgr.execute_tool("flag_err", {})

        with pytest.raises(ToolError, match="camel_err"):
            mgr.execute_tool("camel_err", {})

        with pytest.raises(ToolError) as exc_info:
            mgr.execute_tool("boom", {})
        formatted_tb: str = "".join(traceback.format_exception(exc_info.value))
        assert "987654321" not in str(exc_info.value)
        assert "987654321" not in formatted_tb
        assert "sk-***" in str(exc_info.value)


def test_engine_execute_tool_error_contracts_and_parse_error_short_circuit(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    def _zero_arg_tool() -> str:
        executed.append("called")
        return "should-not-run"

    def _failing_tool() -> str:
        raise ToolError("拒绝访问 api_key=topsecret_12345")

    def _empty_error_tool() -> str:
        raise ToolError("")

    # 预置成功剧本，防止 AgentTool 参数校验缺失时误启动子代理并因空剧本假通过
    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[[Delta(id="sub-ok", content="子代理成功", finish_reason=FinishReason.STOP)]]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()

    zero_tool: LocalTool = LocalTool(_zero_arg_tool, name="zero-arg")
    fail_tool: LocalTool = LocalTool(_failing_tool, name="fail-tool")
    empty_err_tool: LocalTool = LocalTool(_empty_error_tool, name="empty-err")
    engine.register_tool(zero_tool)
    engine.register_tool(fail_tool)
    engine.register_tool(empty_err_tool)

    sub_profile: Profile = Profile(name="子代理", prompt="子提示", tools=[])
    agent_tool: AgentTool = AgentTool(
        engine=engine,
        profile=sub_profile,
        model="mock-sub",
        name="sub",
    )
    engine.register_tool(agent_tool)

    # 带 parse_error 时短路返回 is_error=True，且绝不误执行无参工具
    bad_call: ToolCall = build_tool_call("c-bad", zero_tool.name, "{broken")
    bad_result = engine.execute_tool(bad_call)
    assert bad_result.is_error is True
    assert "JSON 解析失败" in bad_result.content
    assert executed == []

    # parse_error 为空串时视作无解析错误，正常执行工具
    empty_parse_err_result = engine.execute_tool(
        ToolCall(id="c-ok-empty", name=zero_tool.name, arguments={}, parse_error="")
    )
    assert empty_parse_err_result.is_error is False
    assert empty_parse_err_result.content == "should-not-run"
    assert executed == ["called"]

    # 本地工具抛出空消息 ToolError("") 时，仍必须标为 is_error=True
    empty_err_result = engine.execute_tool(
        ToolCall(id="c-empty-err", name=empty_err_tool.name, arguments={})
    )
    assert empty_err_result.is_error is True
    assert empty_err_result.content == ""

    # 本地工具抛出 ToolError -> is_error=True 且脱敏
    fail_result = engine.execute_tool(
        ToolCall(id="c-fail", name=fail_tool.name, arguments={})
    )
    assert fail_result.is_error is True
    assert "topsecret_12345" not in fail_result.content
    assert "api_key=***" in fail_result.content

    # Skill 不存在与非法参数 -> is_error=True 且错误信息明确
    skill_missing = engine.execute_tool(
        ToolCall(id="c-sk1", name="get_skill", arguments={"skill_name": "nope"})
    )
    assert skill_missing.is_error is True
    assert "不存在" in skill_missing.content

    skill_bad_type = engine.execute_tool(
        ToolCall(id="c-sk2", name="get_skill", arguments={"skill_name": ["bad"]})
    )
    assert skill_bad_type.is_error is True
    assert "skill_name" in skill_bad_type.content

    # AgentTool 缺失有效字符串 prompt -> is_error=True，不触发子代理请求
    agent_bad_arg = engine.execute_tool(
        ToolCall(id="c-ag", name=agent_tool.name, arguments={})
    )
    assert agent_bad_arg.is_error is True
    assert "prompt" in agent_bad_arg.content
    assert gw.requests == []

    # 未知工具 -> is_error=True 且错误信息明确
    unknown = engine.execute_tool(
        ToolCall(id="c-unk", name="does_not_exist", arguments={})
    )
    assert unknown.is_error is True
    assert "未找到" in unknown.content


def _tool_fragment(index: int, *, call_id: str, name: str, arguments: str | int) -> SimpleNamespace:
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=function)


def _completion_chunk(*fragments: SimpleNamespace, finish_reason: str | None = None) -> SimpleNamespace:
    delta = SimpleNamespace(content=None, tool_calls=list(fragments))
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(id="cmpl-fragments", usage=None, choices=[choice])


def _stream_completion(
    monkeypatch: pytest.MonkeyPatch, stream: _ClosableStream
) -> Generator[Delta]:
    gateway = CompletionGateway()
    completions = SimpleNamespace(create=lambda **_params: stream)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(gateway, "client", client)
    request = Request(model="mock-model", messages=[Message(role=Role.USER, content="hi")])
    return gateway.stream(request)


def test_completion_stream_merges_interleaved_tool_fragments_at_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _ClosableStream([
        _completion_chunk(_tool_fragment(2, call_id="old", name="draft", arguments='{"n":')),
        _completion_chunk(_tool_fragment(0, call_id="", name="keep", arguments='{"m":1}')),
        _completion_chunk(
            _tool_fragment(2, call_id="final", name="last", arguments="2}"),
            SimpleNamespace(index=0, id="first", function=None),
            _tool_fragment(0, call_id="", name="", arguments=""),
        ),
        _completion_chunk(finish_reason="stop"),
        _completion_chunk(),
    ])
    deltas = _stream_completion(monkeypatch, stream)

    assert next(deltas) == Delta(
        id="cmpl-fragments",
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[
            ToolCall(id="first", name="keep", arguments={"m": 1}),
            ToolCall(id="final", name="last", arguments={"n": 2}),
        ],
    )
    assert stream.chunks_read == 4
    with pytest.raises(StopIteration):
        next(deltas)
    assert stream.closed is True


def test_completion_stream_rejects_invalid_fragment_before_next_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _ClosableStream([
        _completion_chunk(_tool_fragment(0, call_id="call", name="calc", arguments='{"n":')),
        _completion_chunk(_tool_fragment(0, call_id="", name="", arguments=42)),
        _completion_chunk(finish_reason="tool_calls"),
    ])
    deltas = _stream_completion(monkeypatch, stream)

    with pytest.raises(TypeError):
        next(deltas)
    assert stream.chunks_read == 2
    assert stream.closed is True


def test_completion_and_deepseek_gateway_bad_json_stream_close_and_thinking_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.gateways.completion_gateway as mod

    invoke_resp = SimpleNamespace(
        id="cmpl-1",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="tc-bad",
                            function=SimpleNamespace(name="calc", arguments="{bad"),
                        ),
                        SimpleNamespace(
                            id="tc-arr",
                            function=SimpleNamespace(name="calc", arguments="[1, 2]"),
                        ),
                    ],
                ),
            )
        ],
    )
    created_streams: list[_ClosableStream] = []

    def _make_chunks() -> list[Any]:
        return [
            SimpleNamespace(
                id="cmpl-2",
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="首块", tool_calls=None),
                        finish_reason=None,
                    )
                ],
            ),
            SimpleNamespace(
                id="cmpl-2",
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="tc-stream-bad",
                                    function=SimpleNamespace(
                                        name="calc",
                                        arguments='{"x": NaN}',
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
            ),
        ]

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **params: Any) -> Any:
            if params.get("stream"):
                stream = _ClosableStream(_make_chunks())
                created_streams.append(stream)
                return stream
            return invoke_resp

    monkeypatch.setattr(mod, "OpenAI", _FakeOpenAI)

    gw: CompletionGateway = CompletionGateway()
    assert gw.init({"base_url": "https://example.invalid/v1", "api_key": "k"}) is True

    req: Request = Request(
        model="mock-model",
        messages=[Message(role=Role.USER, content="hi")],
    )

    resp: Response = gw.invoke(req)
    assert resp.message is not None
    assert len(resp.message.tool_calls) == 2
    assert resp.message.tool_calls[0].id == "tc-bad"
    assert resp.message.tool_calls[0].raw_arguments == "{bad"
    assert resp.message.tool_calls[0].parse_error is not None
    assert resp.message.tool_calls[1].raw_arguments == "[1, 2]"
    assert resp.message.tool_calls[1].parse_error is not None

    deltas: list[Delta] = list(gw.stream(req))
    assert len(deltas) == 2
    assert deltas[1].tool_calls is not None
    assert deltas[1].tool_calls[0].id == "tc-stream-bad"
    assert deltas[1].tool_calls[0].raw_arguments == '{"x": NaN}'
    assert deltas[1].tool_calls[0].parse_error is not None
    assert created_streams[0].closed is True

    # 提前关闭生成器时，必须显式关闭底层 SDK Stream
    early_gen: Generator[Delta] = gw.stream(req)
    first_delta: Delta = next(early_gen)
    assert first_delta.content == "首块"
    assert created_streams[1].closed is False
    early_gen.close()
    assert created_streams[1].closed is True

    # 验证 DeepSeek / Bailian（依赖父类守卫）对角色过滤、空思考与纯思考中止消息的处理
    ds: DeepseekGateway = DeepseekGateway()
    assert ds._convert_thinking_for_request("") is None
    assert ds._convert_thinking_for_request("思考过程") == {
        "reasoning_content": "思考过程"
    }

    sample_messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统提示", thinking="误填的系统思考"),
        Message(role=Role.USER, content="你好", thinking="误填的用户思考"),
        Message(role=Role.ASSISTANT, content="普通回答", thinking=""),
        Message(role=Role.ASSISTANT, content="", thinking="仅思考后中止"),
        Message(role=Role.ASSISTANT, content="带思考回答", thinking="先推理"),
    ]
    for sub_gw in (ds, BailianGateway()):
        converted = sub_gw._convert_messages(sample_messages)
        # 仅思考无正文且无工具调用的 assistant 消息应被跳过，不发出缺 content 的非法消息
        assert len(converted) == 4
        assert "reasoning_content" not in converted[0]
        assert "reasoning_content" not in converted[1]
        assert "reasoning_content" not in converted[2]
        assert converted[3]["content"] == "带思考回答"
        assert converted[3]["reasoning_content"] == "先推理"


def test_openai_gateway_bad_json_preserves_parse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.gateways.openai_gateway as mod

    invoke_resp = SimpleNamespace(
        id="resp-1",
        status="completed",
        usage=SimpleNamespace(input_tokens=5, output_tokens=3),
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="fc-bad",
                name="lookup",
                arguments="{truncated",
            )
        ],
    )
    stream_events = [
        SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp-2")),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="function_call",
                call_id="fc-stream-bad",
                name="lookup",
                arguments="123",
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed",
                output=[SimpleNamespace(type="function_call")],
                usage=SimpleNamespace(input_tokens=6, output_tokens=4),
            ),
        ),
    ]

    class _FakeStreamContext:
        def __enter__(self) -> list[Any]:
            return stream_events

        def __exit__(self, *args: object) -> None:
            return None

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = SimpleNamespace(create=self._create)

        def _create(self, **params: Any) -> Any:
            if params.get("stream"):
                return _FakeStreamContext()
            return invoke_resp

    monkeypatch.setattr(mod, "OpenAI", _FakeOpenAI)

    gw: OpenaiGateway = OpenaiGateway()
    assert gw.init({"base_url": "https://example.invalid/v1", "api_key": "k"}) is True

    req: Request = Request(
        model="o4-mini",
        messages=[Message(role=Role.USER, content="hi")],
    )

    resp: Response = gw.invoke(req)
    assert resp.message is not None
    assert resp.message.tool_calls[0].raw_arguments == "{truncated"
    assert resp.message.tool_calls[0].parse_error is not None

    deltas: list[Delta] = list(gw.stream(req))
    tool_deltas = [d for d in deltas if d.tool_calls]
    assert len(tool_deltas) == 1
    assert tool_deltas[0].tool_calls is not None
    assert tool_deltas[0].tool_calls[0].raw_arguments == "123"
    assert tool_deltas[0].tool_calls[0].parse_error is not None


def test_anthropic_gateway_bad_json_empty_tool_input_and_stream_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    import vnag.gateways.anthropic_gateway as mod
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    invoke_resp = SimpleNamespace(
        id="msg-invoke",
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        content=[
            SimpleNamespace(type="tool_use", id="tu-bad", name="calc", input=["not-dict"])
        ],
    )
    created_streams: list[_ClosableStream] = []

    def _make_events() -> list[Any]:
        return [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    id="msg-stream",
                    usage=SimpleNamespace(input_tokens=10),
                ),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text="首段"),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=1,
                content_block=SimpleNamespace(
                    type="tool_use",
                    id="tu-empty",
                    name="get_date",
                    input={},
                ),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=2,
                content_block=SimpleNamespace(
                    type="tool_use",
                    id="tu-bad-json",
                    name="calc",
                    input={},
                ),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=2,
                delta=SimpleNamespace(type="input_json_delta", partial_json="{bad"),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="tool_use"),
                usage=SimpleNamespace(output_tokens=8),
            ),
        ]

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **params: Any) -> Any:
            if params.get("stream"):
                stream = _ClosableStream(_make_events())
                created_streams.append(stream)
                return stream
            return invoke_resp

    monkeypatch.setattr(mod, "Anthropic", _FakeAnthropic)

    gw: AnthropicGateway = AnthropicGateway()
    assert gw.init({"api_key": "k"}) is True

    req: Request = Request(
        model="claude-sonnet",
        messages=[Message(role=Role.USER, content="hi")],
        max_tokens=128,
    )

    resp: Response = gw.invoke(req)
    assert resp.message is not None
    assert resp.message.tool_calls[0].parse_error is not None
    assert resp.message.tool_calls[0].raw_arguments == "['not-dict']"

    deltas: list[Delta] = list(gw.stream(req))
    assert len(deltas) == 2
    assert deltas[1].tool_calls is not None
    assert len(deltas[1].tool_calls) == 2

    empty_tc, bad_tc = deltas[1].tool_calls
    assert empty_tc == ToolCall(id="tu-empty", name="get_date", arguments={})
    assert empty_tc.parse_error is None
    assert bad_tc.id == "tu-bad-json"
    assert bad_tc.raw_arguments == "{bad"
    assert bad_tc.parse_error is not None
    assert created_streams[0].closed is True

    # 提前关闭生成器时，必须显式关闭底层 SDK Stream
    early_gen: Generator[Delta] = gw.stream(req)
    first_delta: Delta = next(early_gen)
    assert first_delta.content == "首段"
    assert created_streams[1].closed is False
    early_gen.close()
    assert created_streams[1].closed is True


def test_task_agent_stream_abort_closes_stream_and_drops_unclosed_reasoning(
    tmp_path: Path,
) -> None:
    yielded_count: int = 0
    stream_closed: bool = False
    active_streams: list[Generator[Delta]] = []

    class _RetainingGateway(_ScriptedGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            gen: Generator[Delta] = super().stream(request)
            # 外部强引用避免 CPython 引用计数回收误触发 finally
            active_streams.append(gen)
            return gen

    def _long_stream(request: Request) -> Generator[Delta]:
        nonlocal yielded_count, stream_closed
        try:
            yielded_count = 1
            yield Delta(
                id="abort-1",
                content="第一段",
                thinking="部分思考",
                reasoning=[
                    {
                        "index": 0,
                        "type": "gemini_part",
                        "part_type": "function_call",
                        "function_call": {"name": "calc", "args": {"x": 1}},
                    }
                ],
            )
            yielded_count = 2
            yield Delta(id="abort-1", content="第二段")
            yield Delta(id="abort-1", finish_reason=FinishReason.STOP)
        finally:
            stream_closed = True

    gw: _RetainingGateway = _RetainingGateway(streams=[_long_stream])
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    profile: Profile = Profile(name="中止测试", prompt="系统", tools=[], max_iterations=3)
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")

    received: list[Delta] = []
    for delta in agent.stream("开始输出"):
        received.append(delta)
        agent.abort_stream()

    assert [d.content for d in received] == ["第一段"]
    assert all(d.event != DeltaEvent.WARNING for d in received)
    assert yielded_count == 1
    assert stream_closed is True
    assert len(active_streams) == 1
    assert agent.messages[-1].role == Role.ASSISTANT
    assert agent.messages[-1].content == "第一段"
    assert agent.messages[-1].thinking == "部分思考"
    assert agent.messages[-1].tool_calls == []
    # 不保留未完成的原生 reasoning 结构，避免 Gemini 等网关回放出未配对 function_call
    assert agent.messages[-1].reasoning == []


def test_task_agent_max_iterations_warning_only_when_exhausted(
    tmp_path: Path,
) -> None:
    def _echo(val: str) -> str:
        return f"ok:{val}"

    tool: LocalTool = LocalTool(_echo, name="echo-val")

    def _run_case(
        case_name: str,
        streams: list[list[Delta]],
        max_iterations: int,
        *,
        use_tool: bool = False,
    ) -> tuple[_ScriptedGateway, TaskAgent, list[Delta]]:
        gw: _ScriptedGateway = _ScriptedGateway(streams=streams)
        engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / case_name)
        engine.init()
        tools: list[str] = []
        if use_tool:
            engine.register_tool(tool)
            tools = [tool.name]
        agent: TaskAgent = engine.create_agent(
            Profile(
                name=case_name,
                prompt="系统",
                tools=tools,
                max_iterations=max_iterations,
            ),
            save=False,
        )
        agent.set_model("mock")
        return gw, agent, list(agent.stream("测试请求"))

    # 场景 1：max_iterations=1 正常 STOP 退出，不应误报上限警告
    gw1, agent1, deltas1 = _run_case(
        "single-stop",
        [[Delta(id="s1", content="一次答完", finish_reason=FinishReason.STOP)]],
        max_iterations=1,
    )
    assert len(gw1.requests) == 1
    assert deltas1[-1].finish_reason == FinishReason.STOP
    assert agent1.messages[-1].content == "一次答完"
    assert all(d.event != DeltaEvent.WARNING for d in deltas1)

    # 场景 2：max_iterations=2，第 1 轮调工具、第 2 轮 STOP 正常结束，不应误报上限警告
    gw2, agent2, deltas2 = _run_case(
        "two-step-stop",
        [
            [
                Delta(
                    id="s2-1",
                    tool_calls=[
                        ToolCall(id="tc-1", name=tool.name, arguments={"val": "a"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="s2-2", content="完成", finish_reason=FinishReason.STOP)],
        ],
        max_iterations=2,
        use_tool=True,
    )
    assert len(gw2.requests) == 2
    assert deltas2[-1].finish_reason == FinishReason.STOP
    assert agent2.messages[-1].content == "完成"
    assert all(d.event != DeltaEvent.WARNING for d in deltas2)

    # 场景 3：max_iterations=1，LENGTH 只应发出截断警告，不叠加迭代上限警告
    gw3, _, deltas3 = _run_case(
        "length-stop",
        [[Delta(id="s3", content="半截", finish_reason=FinishReason.LENGTH)]],
        max_iterations=1,
    )
    assert len(gw3.requests) == 1
    assert [
        d.payload["message"] for d in deltas3 if d.event == DeltaEvent.WARNING
    ] == ["模型输出因长度限制被截断"]

    # 场景 4：max_iterations=1，UNKNOWN 只应发出非预期结束警告，不叠加迭代上限警告
    gw4, _, deltas4 = _run_case(
        "unknown-stop",
        [[Delta(id="s4", content="异常终止", finish_reason=FinishReason.UNKNOWN)]],
        max_iterations=1,
    )
    assert len(gw4.requests) == 1
    assert [
        d.payload["message"] for d in deltas4 if d.event == DeltaEvent.WARNING
    ] == ["模型以非预期结束原因结束"]

    # 场景 5：max_iterations=2，连续两轮都继续调工具，耗尽上限应发出上限警告
    gw5, _, deltas5 = _run_case(
        "exhausted",
        [
            [
                Delta(
                    id="s5-1",
                    tool_calls=[
                        ToolCall(id="tc-1", name=tool.name, arguments={"val": "1"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s5-2",
                    tool_calls=[
                        ToolCall(id="tc-2", name=tool.name, arguments={"val": "2"})
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
        ],
        max_iterations=2,
        use_tool=True,
    )
    assert len(gw5.requests) == 2
    assert [
        d.payload["message"] for d in deltas5 if d.event == DeltaEvent.WARNING
    ] == ["达到最大迭代次数限制"]


def test_task_agent_execute_tool_fallback_sanitizes_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _demo() -> str:
        return "ok"

    demo_tool: LocalTool = LocalTool(_demo, name="demo")
    gw: _ScriptedGateway = _ScriptedGateway()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(demo_tool)
    agent: TaskAgent = engine.create_agent(
        Profile(name="兜底脱敏", prompt="系统", tools=[demo_tool.name]),
        save=False,
    )

    def _raise_raw(tool_call: ToolCall) -> Any:
        raise RuntimeError("engine crashed with Authorization: Bearer top_secret_val")

    monkeypatch.setattr(engine, "execute_tool", _raise_raw)
    result = agent._execute_tool(ToolCall(id="c-fb", name="demo", arguments={}))
    assert result.is_error is True
    assert "top_secret_val" not in result.content
    assert "Authorization: Bearer ***" in result.content


def test_task_agent_bad_json_tool_call_self_correction_loop(tmp_path: Path) -> None:
    calls: list[int] = []

    def _double(n: int) -> str:
        calls.append(n)
        return str(n * 2)

    tool: LocalTool = LocalTool(_double, name="double-num")
    bad_tc: ToolCall = build_tool_call("call-bad", tool.name, "{invalid json")
    good_tc: ToolCall = build_tool_call("call-ok", tool.name, '{"n": 21}')

    gw: _ScriptedGateway = _ScriptedGateway(
        streams=[
            [Delta(id="r1", tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r2", tool_calls=[good_tc], finish_reason=FinishReason.TOOL_CALLS)],
            [Delta(id="r3", content="结果是 42", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path)
    engine.init()
    engine.register_tool(tool)

    agent: TaskAgent = engine.create_agent(
        Profile(name="自纠", prompt="系统", tools=[tool.name], max_iterations=4),
        save=False,
    )
    agent.set_model("mock")

    deltas: list[Delta] = list(agent.stream("把 21 翻倍"))
    tool_end_events = [d.payload for d in deltas if d.event == DeltaEvent.TOOL_END]

    assert tool_end_events == [
        {"id": "call-bad", "name": tool.name, "success": False},
        {"id": "call-ok", "name": tool.name, "success": True},
    ]
    assert calls == [21]
    assert gw.requests[1].messages[-1].tool_results[0].is_error is True
    assert "JSON 解析失败" in gw.requests[1].messages[-1].tool_results[0].content
    assert agent.messages[-1].content == "结果是 42"
