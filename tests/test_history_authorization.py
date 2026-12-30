from collections.abc import Generator, Iterator
from contextlib import closing
import json
from pathlib import Path
from typing import Final

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway, has_secret_value, redact_diagnostic_text
from vnag.local import LocalTool
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, ToolCall, ToolError, ToolOutput, ToolResult
from vnag.policy import PathPolicy
from vnag.tools import history_tools
from vnag.tools.history_tools import create_history_tool
from vnag.window import WindowEngine


_TOOL: Final[str] = "search_history"
_QUERY: Final[str] = "实验编号"
_NOTE: Final[str] = "归档实验编号 ALPHA-271"
_OTHER_NOTE: Final[str] = "归档实验编号 BETA-582"


class _Gateway(BaseGateway):
    default_name: str = "HistoryScript"
    default_setting: dict[str, object] = {}

    def __init__(self) -> None:
        self.batches: list[list[Delta]] = []
        self.requests: list[Request] = []

    def init(self, setting: dict[str, object]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise AssertionError("本回归仅使用流式请求")

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        assert self.batches
        yield from self.batches.pop(0)

    def list_models(self) -> list[ModelInfo]:
        return []


@pytest.fixture
def history_engine(tmp_path: Path) -> Iterator[tuple[AgentEngine, _Gateway]]:
    gateway = _Gateway()
    with closing(AgentEngine(gateway, home_dir=tmp_path / "home", mcp_configs={})) as engine:
        engine.init()
        yield engine, gateway


def _reply() -> list[Delta]:
    return [Delta(id="reply", content="完成", finish_reason=FinishReason.STOP)]


def _call() -> ToolCall:
    return ToolCall(id="history", name=_TOOL, arguments={"query": _QUERY})


def _dispatch(call: ToolCall) -> list[Delta]:
    return [Delta(id=call.id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)]


def _prepare_agent(
    engine: AgentEngine, gateway: _Gateway, profile: Profile, *,
    save: bool = True, register: bool = True, note: str = _NOTE,
    path_policy: PathPolicy | None = None,
) -> TaskAgent:
    agent = engine.create_agent(profile, save=save, register=register, path_policy=path_policy)
    gateway.batches = [_reply()]
    assert agent.invoke(note).content == "完成"
    return agent


def _tool_result(request: Request, call_id: str = "history") -> ToolResult:
    (result,) = [item for item in request.messages[-1].tool_results if item.id == call_id]
    return result


def _assert_denied(result: ToolResult) -> None:
    assert result.is_error
    assert "ALPHA-271" not in result.content
    assert "BETA-582" not in result.content


@pytest.mark.parametrize("engine_class", [AgentEngine, WindowEngine])
def test_history_tool_reads_only_the_calling_persisted_session(
    tmp_path: Path, engine_class: type[AgentEngine],
) -> None:
    gateway = _Gateway()
    home = tmp_path / "home"
    policy = PathPolicy(cwd=tmp_path, home_dir=home)
    with closing(engine_class(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        engine.register_tool(create_history_tool())
        profile = Profile(name="授权回查", prompt="离线", tools=[_TOOL])
        assert engine.add_profile(profile)
        agent = _prepare_agent(engine, gateway, profile, path_policy=policy)
        _prepare_agent(engine, gateway, profile, note=_OTHER_NOTE, path_policy=policy)
        assert engine.release_agent(agent.id, disable_save=True)
        restored = engine.get_agent(agent.id, path_policy=policy)
        assert restored is not None
        assert restored.storage_revision is not None

        gateway.batches = [_dispatch(_call()), _reply()]
        assert restored.invoke("查找前面的编号").content == "完成"
        assert [schema.name for schema in gateway.requests[-2].tool_schemas] == [_TOOL]
        result = _tool_result(gateway.requests[-1])
        assert not result.is_error
        matches = json.loads(result.content)["matches"]
        assert [match["text"] for match in matches] == [_NOTE]
        assert _NOTE not in (engine.log_dir / f"{agent.id}.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("register, allow, save", [(False, True, True), (True, False, True), (True, True, False)])
def test_history_tool_requires_registration_profile_authorization_and_persisted_session(
    history_engine: tuple[AgentEngine, _Gateway], register: bool, allow: bool, save: bool,
) -> None:
    engine, gateway = history_engine
    assert _TOOL not in engine.get_local_schemas()
    if register:
        engine.register_tool(create_history_tool())

    profile = Profile(name="回查检查", prompt="离线", tools=[_TOOL] if allow else [])
    agent = _prepare_agent(engine, gateway, profile, save=save)
    gateway.batches = [_dispatch(_call()), _reply()]
    assert agent.invoke("检查权限").content == "完成"
    assert _TOOL not in {schema.name for schema in gateway.requests[-2].tool_schemas}
    _assert_denied(_tool_result(gateway.requests[-1]))


def test_committed_unregistered_sdk_agent_can_read_only_its_history(
    history_engine: tuple[AgentEngine, _Gateway],
) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    profile = Profile(name="临时 SDK 会话", prompt="离线", tools=[_TOOL])
    agent = _prepare_agent(engine, gateway, profile, register=False)
    try:
        assert agent.storage_revision is not None
        assert engine.get_agent(agent.id) is None
        gateway.batches = [_dispatch(_call()), _reply()]
        assert agent.invoke("回查当前临时会话").content == "完成"
        result = _tool_result(gateway.requests[-1])
        assert not result.is_error
        assert [match["text"] for match in json.loads(result.content)["matches"]] == [_NOTE]
    finally:
        agent.close()


@pytest.mark.parametrize("decision", ["approve", "refuse", "revoke"])
def test_history_approval_uses_exact_dispatch_and_rechecks_live_permissions(
    history_engine: tuple[AgentEngine, _Gateway], decision: str,
) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    profile = Profile(name="审批", prompt="离线", tools=[_TOOL])
    agent = _prepare_agent(engine, gateway, profile)
    bypasses: list[ToolResult] = []

    def approve(call: ToolCall) -> bool:
        bypasses.append(engine.execute_tool(call))
        if decision == "revoke":
            agent.profile.tools.remove(_TOOL)
        return decision != "refuse"

    _assert_denied(engine.execute_tool(_call()))
    agent.approve = approve
    gateway.batches = [_dispatch(_call()), _reply()]
    assert agent.invoke("检查审批").content == "完成"
    (bypass,) = bypasses
    _assert_denied(bypass)
    result = _tool_result(gateway.requests[-1])
    if decision == "approve":
        assert not result.is_error and _NOTE in result.content
    else:
        _assert_denied(result)
    _assert_denied(engine.execute_tool(_call()))


@pytest.mark.parametrize(("forwarder_name", "requires_history"), [
    ("forward_history", False), ("forward_history", True), (_TOOL, False), (_TOOL, True),
])
def test_nested_local_tool_cannot_borrow_history_dispatch(
    history_engine: tuple[AgentEngine, _Gateway], forwarder_name: str, *, requires_history: bool,
) -> None:
    engine, gateway = history_engine
    history = create_history_tool()
    bypasses: list[ToolResult] = []
    if forwarder_name != _TOOL:
        engine.register_tool(history)

    def forward(query: str) -> str | ToolOutput:
        if forwarder_name != _TOOL:
            bypasses.append(engine.execute_tool(_call()))
        # 即使外层工具使用同名注册，原回查实例也没有本次调用权。
        return history.execute({"query": query})

    forwarder = LocalTool(forward, name=forwarder_name, read_only=True)
    forwarder.requires_history = requires_history
    engine.register_tool(forwarder)
    tools = [_TOOL] if forwarder_name == _TOOL else [forwarder_name, _TOOL]
    profile = Profile(name="嵌套执行", prompt="离线", tools=tools)
    agent = _prepare_agent(engine, gateway, profile)
    with pytest.raises(ToolError):
        history.execute({"query": _QUERY})
    agent.approve = lambda call: call.name == forwarder_name
    wrapped = ToolCall(id="forward", name=forwarder_name, arguments={"query": _QUERY})
    gateway.batches = [_dispatch(wrapped), _reply()]
    assert agent.invoke("尝试转发").content == "完成"
    _assert_denied(_tool_result(gateway.requests[-1], "forward"))
    if forwarder_name != _TOOL:
        (bypass,) = bypasses
        _assert_denied(bypass)


def test_delegated_child_does_not_inherit_history_tool_authority(
    history_engine: tuple[AgentEngine, _Gateway],
) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    profile = Profile(name="委派回查检查", prompt="离线", tools=[_TOOL, "delegate"])
    agent = _prepare_agent(engine, gateway, profile)
    delegate = ToolCall(
        id="delegate", name="delegate", arguments={"task": "替父会话回查实验编号", "model": "offline-child"},
    )
    gateway.batches = [_dispatch(delegate), _dispatch(_call()), _reply(), _reply()]
    assert agent.invoke("委派检查").content == "完成"
    assert not gateway.batches

    parent, child, child_followup, parent_followup = gateway.requests[-4:]
    assert _TOOL in {schema.name for schema in parent.tool_schemas}
    assert _TOOL not in {schema.name for schema in child.tool_schemas}
    _assert_denied(_tool_result(child_followup))
    assert not _tool_result(parent_followup, "delegate").is_error


def _run_history(agent: TaskAgent, gateway: _Gateway, **arguments: object) -> str:
    gateway.batches = [_dispatch(ToolCall(id="history", name=_TOOL, arguments=arguments)), _reply()]
    assert agent.invoke("检查存档").content == "完成"
    result = _tool_result(gateway.requests[-1])
    assert not result.is_error, result.content
    assert len(result.content) <= 3000
    return result.content


def test_history_boundaries_and_literal_matches(
    history_engine: tuple[AgentEngine, _Gateway], monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    agent = _prepare_agent(engine, gateway, Profile(name="分页", prompt="离线", tools=[_TOOL]))
    agent.messages.extend([
        Message(role=Role.USER, content="İ" * 1000 + "Q.[x] 证据"),
        Message(role=Role.ASSISTANT, content="过大证据" * 70000),
    ])
    agent.messages.extend(Message(role=Role.USER, content=f'{i} 双字' + '"' * 500) for i in range(7))
    agent._commit_compaction("已检查旧数据", len(agent.messages) - 1)

    page = json.loads(_run_history(agent, gateway, query="双字"))
    assert [item["seq"] for item in page["matches"]] == [11, 10, 9, 8, 7]
    assert page["before"] == 7
    rest = json.loads(_run_history(agent, gateway, query="双字", before=7))
    assert [item["seq"] for item in rest["matches"]] == [6, 5]
    assert rest["skipped"] == 1 and rest["before"] is None
    assert "Q.[x] 证据" in _run_history(agent, gateway, query="q.[X]", before=4)

    monkeypatch.setattr(history_tools, "_MAX_ROWS", 2)
    partial = json.loads(_run_history(agent, gateway, query="无此内容", before=12))
    assert partial == {"matches": [], "range": [10, 12], "before": 10, "skipped": 0}
    assert json.loads(_run_history(agent, gateway, query="无此内容", before=2))["before"] is None


def test_history_projection_excludes_private_and_internal_fields(history_engine: tuple[AgentEngine, _Gateway]) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    agent = _prepare_agent(engine, gateway, Profile(name="可见字段", prompt="离线", tools=[_TOOL]))
    agent.messages.extend([
        Message(role=Role.USER, content='{"source": "host", "task_id": "job", "output": "隐藏通知"}'),
        Message(role=Role.ASSISTANT, content="普通答复", thinking="隐藏思考", reasoning=[{"signature": "隐藏签名"}]),
        Message(role=Role.USER, content="password=隐藏密码"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="q", name=_TOOL, arguments={"query": "隐藏请求"})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="q", name=_TOOL, content="隐藏结果")]),
    ])
    agent.save_session()
    assert json.loads(_run_history(agent, gateway, query="隐藏"))["matches"] == []
    for seq in (0, 3, 5, 6, 7, 100000):
        assert json.loads(_run_history(agent, gateway, seq=seq))["matches"] == []
    visible = _run_history(agent, gateway, seq=4)
    assert "普通答复" in visible and "隐藏" not in visible


def test_secret_detection_and_redaction_cover_common_tokens_and_drop_history_segments(
    history_engine: tuple[AgentEngine, _Gateway],
) -> None:
    import time

    samples: list[tuple[str, str]] = [
        ("请用sk-abcdef1234567890调用", "abcdef1234567890"),
        ("使用ghp_1234567890abcdefghij登录", "1234567890abcdefghij"),
        ("gho_1234567890abcdefghij", "1234567890abcdefghij"),
        ("ghs_1234567890abcdefghij", "1234567890abcdefghij"),
        ("ghu_1234567890abcdefghij", "1234567890abcdefghij"),
        ("ghr_1234567890abcdefghij", "1234567890abcdefghij"),
        ("KEY_sk-abcdef1234567890", "abcdef1234567890"),
        ("github_pat_11ABCDEFGH0123456789_xyz987", "11ABCDEFGH0123456789"),
        ("hf_" + "a1B2c3" * 6, "a1B2c3"),
        ("npm_" + "x9Y8z7" * 6, "x9Y8z7"),
        ("AKIAIOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        ("AIzaSyDummyKeyValue1234567890abcdef", "DummyKeyValue1234567890"),
        ("LTAI5tAbCdEf123456", "5tAbCdEf123456"),
        ("xoxb-1234567890-abcdef123456", "abcdef123456"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signaturePayload123", "signaturePayload123"),
        ("https://alice:topsecretpass@db.example.com/app", "topsecretpass"),
        ("redis://:redispass99@cache.internal:6379/0", "redispass99"),
        ("数据库password=mySuperSecret123", "mySuperSecret123"),
        ("DB_PASSWORD=mySuperSecret123", "mySuperSecret123"),
        ("OPENAI_API_KEY=xyzSecret99", "xyzSecret99"),
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----", "MIIEowIBAAKCAQEA"),
    ]
    for raw, secret_part in samples:
        assert has_secret_value(raw), raw
        redacted: str = redact_diagnostic_text(f"上下文 {raw} 结尾")
        assert secret_part not in redacted, raw
        assert "***" in redacted or "REDACTED" in redacted, raw

    # 未闭合截断私钥只吞 Base64 正文、保留后文；仅提及 PEM 头时不吞后续命令输出
    trunc_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG\n9w0BAQEFAASCBKcwggSj\n正常尾部日志"
    redacted_trunc = redact_diagnostic_text(trunc_pem)
    assert "MIIEvQIBADANBgkqhkiG" not in redacted_trunc and "正常尾部日志" in redacted_trunc

    grep_mention = "grep '-----BEGIN PRIVATE KEY-----' .\n普通行1\n普通行2"
    redacted_grep = redact_diagnostic_text(grep_mention)
    assert "普通行1\n普通行2" in redacted_grep

    # 常见代码标识符与 URL 不应误判为凭据
    safe_samples: tuple[str, ...] = (
        "普通量化策略回测日志：IF2606 收益 12.5%",
        "import hf_hub_download, hf_transfer",
        "npm_config_registry=https://registry.npmjs.org npm_lifecycle_event=build",
        "ASIA_PACIFIC_REGION = 'ap-east-1'",
        "task-abcdef1234567890",
        "http://localhost:8080/a@b",
        "torchbearer value123",
    )
    for safe in safe_samples:
        assert not has_secret_value(safe), safe
        assert redact_diagnostic_text(safe) == safe, safe

    # 线性时间防回溯守护（64 KiB 病理输入应在毫秒级完成）
    for pathological in (
        "eyJ-" * 16_000,
        "password" + " " * 64_000,
        "authorization" + " " * 64_000,
        ("-----BEGIN PRIVATE KEY----- " + "x" * 100) * 500,
    ):
        started = time.perf_counter()
        has_secret_value(pathological)
        redact_diagnostic_text(pathological)
        assert time.perf_counter() - started < 0.5

    # history_tools 复用共享凭据识别并保持整段丢弃语义（含中文紧邻凭据）
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    agent = _prepare_agent(engine, gateway, Profile(name="共享凭据过滤", prompt="离线", tools=[_TOOL]))
    agent.messages.extend([
        Message(role=Role.USER, content="记录标记 AUDIT_DROP_TAG 请用sk-abcdef1234567890调用"),
        Message(role=Role.USER, content="记录标记 AUDIT_DROP_TAG 使用ghp_1234567890abcdefghij登录"),
        Message(role=Role.USER, content="记录标记 AUDIT_DROP_TAG redis://:myValue99@host.internal/0"),
        Message(role=Role.USER, content="记录标记 AUDIT_DROP_TAG AKIAIOSFODNN7EXAMPLE"),
        Message(role=Role.USER, content="记录标记 AUDIT_SAFE_TAG hf_hub_download 普通说明"),
    ])
    agent.save_session()
    assert json.loads(_run_history(agent, gateway, query="AUDIT_DROP_TAG"))["matches"] == []
    safe_matches = json.loads(_run_history(agent, gateway, query="AUDIT_SAFE_TAG"))["matches"]
    assert len(safe_matches) == 1 and "hf_hub_download" in safe_matches[0]["text"]


@pytest.mark.parametrize("arguments", [
    {}, {"query": " "}, {"query": "a" * 129}, {"seq": False}, {"seq": "1"}, {"seq": -1},
    {"query": "值", "seq": 1}, {"seq": 1, "before": 2}, {"query": "值", "before": 0},
    {"query": "值", "sql": "SELECT 1"}, {"query": "值", "path": "."}, {"query": "值", "session_id": "other"},
])
def test_history_rejects_bad_requests(history_engine: tuple[AgentEngine, _Gateway], arguments: dict[str, object]) -> None:
    engine, gateway = history_engine
    engine.register_tool(create_history_tool())
    agent = _prepare_agent(engine, gateway, Profile(name="输入", prompt="离线", tools=[_TOOL]))
    gateway.batches = [_dispatch(ToolCall(id="history", name=_TOOL, arguments=arguments)), _reply()]
    assert agent.invoke("检查请求").content == "完成"
    _assert_denied(_tool_result(gateway.requests[-1]))


def test_session_transaction_rolls_back_only_failed_writes(tmp_path: Path) -> None:
    from vnag.storage import SessionStore

    store = SessionStore(tmp_path / "sessions.db", {}, pytest.fail)
    with store.transaction(write=True) as connection:
        connection.execute("INSERT INTO sessions VALUES ('keep','{}',0,'a',0,0)")
    with pytest.raises(RuntimeError, match="中止写入"), store.transaction(write=True) as connection:
        connection.execute("DELETE FROM sessions")
        raise RuntimeError("中止写入")
    with store.transaction() as connection:
        assert connection.execute("SELECT id FROM sessions").fetchall() == [("keep",)]


@pytest.mark.parametrize("save", [False, True])
def test_history_and_background_are_not_inferred_from_names(
    history_engine: tuple[AgentEngine, _Gateway], *, save: bool,
) -> None:
    from vnag.interaction import active_tool_context

    engine, gateway = history_engine

    def ordinary_tool(*, background: bool) -> str:
        context = active_tool_context.get()
        assert context is not None and context.history is None
        return "普通参数" if background else "未设置"

    engine.register_tool(LocalTool(ordinary_tool, name=_TOOL))
    agent = _prepare_agent(engine, gateway, Profile(name="普通工具", prompt="离线", tools=[_TOOL]), save=save)
    call = ToolCall(id="history", name=_TOOL, arguments={"background": True})
    gateway.batches = [_dispatch(call), _reply()]
    agent.invoke("检查同名工具")
    assert agent.log_content
    assert [schema.name for schema in gateway.requests[-2].tool_schemas] == [_TOOL]
    assert _tool_result(gateway.requests[-1]).content == "普通参数"
