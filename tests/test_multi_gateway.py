from collections.abc import Generator, Iterable
import json
from pathlib import Path
from typing import Any

import pytest

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import (
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    Usage,
)
from vnag.storage import SessionStore


class _MultiScriptedGateway(BaseGateway):
    default_name: str = "Scripted"

    def __init__(
        self,
        *,
        gateway_name: str = "",
        streams: list[Iterable[Delta]] | None = None,
        models: list[ModelInfo] | None = None,
        fail_list_models_error: str = "",
    ) -> None:
        if gateway_name:
            self.gateway_name: str = gateway_name
        self.streams: list[Iterable[Delta]] = list(streams or [])
        self.models: list[ModelInfo] = list(models or [])
        self.fail_list_models_error: str = fail_list_models_error
        self.requests: list[Request] = []
        self.list_models_calls: int = 0
        self.logs: list[str] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="", content="", usage=Usage())

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        yield from self.streams.pop(0)

    def list_models(self) -> list[ModelInfo]:
        self.list_models_calls += 1
        if self.fail_list_models_error:
            raise RuntimeError(self.fail_list_models_error)
        return list(self.models)

    def write_log(self, text: str) -> None:
        self.logs.append(text)


class _NamelessGateway(_MultiScriptedGateway):
    default_name: str = ""


def test_default_gateway_naming_and_constructor_validation(tmp_path: Path) -> None:
    gw_instance_name = _MultiScriptedGateway(gateway_name="Anthropic")
    engine_a = AgentEngine(gw_instance_name, home_dir=tmp_path / "a")
    assert engine_a.gateway is gw_instance_name
    assert engine_a.default_gateway_name == "Anthropic"
    assert engine_a.list_gateways() == ["Anthropic"]
    assert engine_a.get_gateway() is gw_instance_name
    assert engine_a.get_gateway("") is gw_instance_name
    assert engine_a.get_gateway("Anthropic") is gw_instance_name

    gw_default_name = _MultiScriptedGateway()
    engine_b = AgentEngine(gw_default_name, home_dir=tmp_path / "b")
    assert engine_b.default_gateway_name == "Scripted"
    assert engine_b.list_gateways() == ["Scripted"]

    gw_blank_instance_name = _MultiScriptedGateway(gateway_name="   ")
    engine_blank = AgentEngine(gw_blank_instance_name, home_dir=tmp_path / "blank")
    assert engine_blank.default_gateway_name == "Scripted"
    assert engine_blank.list_gateways() == ["Scripted"]

    gw_nameless = _NamelessGateway()
    engine_c = AgentEngine(gw_nameless, home_dir=tmp_path / "c")
    assert engine_c.default_gateway_name == "default"
    assert engine_c.list_gateways() == ["default"]
    assert engine_c.get_gateway("default") is gw_nameless

    engine_d = AgentEngine(
        gw_instance_name,
        gateway_name="anthropic-primary",
        home_dir=tmp_path / "d",
    )
    assert engine_d.default_gateway_name == "anthropic-primary"
    assert engine_d.list_gateways() == ["anthropic-primary"]
    assert engine_d.get_gateway("anthropic-primary") is gw_instance_name

    for invalid_name in ("", "   ", " OpenAI", "OpenAI "):
        with pytest.raises(ValueError, match="不合法"):
            AgentEngine(gw_instance_name, gateway_name=invalid_name, home_dir=tmp_path / "err")

    not_a_gateway: Any = object()
    with pytest.raises(TypeError, match="BaseGateway"):
        AgentEngine(not_a_gateway, home_dir=tmp_path / "type-err")

    # 兼容旧代码通过 engine.gateway 替换主网关，保持默认路由、显式主网关路由与模型缓存一致
    old_primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[[Delta(id="old", content="from-old", finish_reason=FinishReason.STOP)]],
        models=[ModelInfo(id="old-model", provider="anthropic")],
    )
    new_primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [Delta(id="n1", content="from-new-default", finish_reason=FinishReason.STOP)],
            [Delta(id="n2", content="from-new-explicit", finish_reason=FinishReason.STOP)],
        ],
        models=[ModelInfo(id="new-model", provider="anthropic")],
    )
    swap_engine = AgentEngine(old_primary, home_dir=tmp_path / "swap")
    assert [m.id for m in swap_engine.list_models()] == ["old-model"]

    swap_engine.gateway = new_primary
    assert swap_engine.gateway is new_primary
    assert swap_engine.get_gateway() is new_primary
    assert swap_engine.get_gateway("Anthropic") is new_primary
    assert [m.id for m in swap_engine.list_models()] == ["new-model"]

    req = Request(model="new-model", messages=[Message(role=Role.USER, content="hi")])
    assert [d.content for d in swap_engine.stream(req)] == ["from-new-default"]
    assert [d.content for d in swap_engine.stream(req, gateway_name="Anthropic")] == [
        "from-new-explicit"
    ]
    assert old_primary.requests == []
    assert len(new_primary.requests) == 2

    with pytest.raises(TypeError, match="BaseGateway"):
        swap_engine.gateway = not_a_gateway


def test_gateway_registry_add_get_list_and_fail_loud(tmp_path: Path) -> None:
    primary = _MultiScriptedGateway(gateway_name="Anthropic")
    deepseek = _MultiScriptedGateway(gateway_name="DeepSeek")
    openai = _MultiScriptedGateway(gateway_name="OpenAI")
    engine = AgentEngine(primary, home_dir=tmp_path)

    engine.add_gateway("DeepSeek", deepseek)
    engine.add_gateway("OpenAI", openai)

    assert engine.list_gateways() == ["Anthropic", "DeepSeek", "OpenAI"]
    assert engine.get_gateway() is primary
    assert engine.get_gateway(None) is primary
    assert engine.get_gateway("") is primary
    assert engine.get_gateway("Anthropic") is primary
    assert engine.get_gateway("DeepSeek") is deepseek
    assert engine.get_gateway("OpenAI") is openai

    # 重名注册（含主网关重名与次网关重名）一律 Fail-Loud 且不覆盖原网关
    other = _MultiScriptedGateway(gateway_name="Other")
    with pytest.raises(ValueError, match="已注册"):
        engine.add_gateway("Anthropic", other)
    with pytest.raises(ValueError, match="已注册"):
        engine.add_gateway("DeepSeek", other)
    assert engine.get_gateway("Anthropic") is primary
    assert engine.get_gateway("DeepSeek") is deepseek

    for invalid_name in ("", "   ", " DeepSeek", "DeepSeek "):
        with pytest.raises(ValueError, match="不合法"):
            engine.add_gateway(invalid_name, other)

    not_a_gateway: Any = _MultiScriptedGateway
    with pytest.raises(TypeError, match="BaseGateway"):
        engine.add_gateway("BadType", not_a_gateway)

    # 缺失网关在查询、模型列表、流式路由与创建智能体入口均立即 Fail-Loud
    req = Request(model="m", messages=[Message(role=Role.USER, content="hi")])
    profile = Profile(name="默认测试", prompt="系统", tools=[])
    for missing_name in ("Missing", "   "):
        with pytest.raises(ValueError, match="未注册"):
            engine.get_gateway(missing_name)
        with pytest.raises(ValueError, match="未注册"):
            engine.list_models(missing_name)
        with pytest.raises(ValueError, match="未注册"):
            engine.stream(req, gateway_name=missing_name)
        with pytest.raises(ValueError, match="未注册"):
            engine.create_agent(profile, save=True, gateway_name=missing_name)

    assert engine.get_all_agents() == []
    assert engine.list_persisted_sessions() == []


def test_list_models_per_gateway_cache_isolation_and_error_retry(tmp_path: Path) -> None:
    primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        models=[ModelInfo(id="claude-sonnet-4-6", provider="anthropic")],
    )
    sensitive_long_error: str = (
        "401 Unauthorized Authorization: Bearer sk-secretToken123456789 "
        "api_key=raw-secret-value " + ("X" * 800)
    )
    deepseek = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        models=[ModelInfo(id="deepseek-v4-pro", provider="deepseek")],
        fail_list_models_error=sensitive_long_error,
    )
    engine = AgentEngine(primary, home_dir=tmp_path)
    engine.add_gateway("DeepSeek", deepseek)

    # 主网关无参、空串与显式主网关名共享同一份缓存
    first_primary: list[ModelInfo] = engine.list_models()
    assert [m.id for m in first_primary] == ["claude-sonnet-4-6"]
    first_primary.clear()

    assert [m.id for m in engine.list_models("")] == ["claude-sonnet-4-6"]
    assert [m.id for m in engine.list_models("Anthropic")] == ["claude-sonnet-4-6"]
    assert primary.list_models_calls == 1

    # 次网关查询失败经脱敏限长打日志到对应次网关并返回空列表，不污染主网关缓存；恢复后重试成功
    assert engine.list_models("DeepSeek") == []
    assert deepseek.list_models_calls == 1
    assert len(deepseek.logs) == 1
    assert "查询模型列表失败" in deepseek.logs[0]
    assert "sk-secretToken123456789" not in deepseek.logs[0]
    assert "raw-secret-value" not in deepseek.logs[0]
    assert len(deepseek.logs[0]) <= 512
    assert primary.logs == []

    deepseek.fail_list_models_error = ""
    assert [m.id for m in engine.list_models("DeepSeek")] == ["deepseek-v4-pro"]
    assert [m.id for m in engine.list_models(gateway_name="DeepSeek")] == ["deepseek-v4-pro"]
    assert deepseek.list_models_calls == 2

    # 未知网关绝不被异常捕获吞为空列表
    with pytest.raises(ValueError, match="未注册"):
        engine.list_models("Unknown")


def test_engine_stream_routing_and_legacy_session_json_compat(tmp_path: Path) -> None:
    primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [Delta(id="p1", content="from-primary", finish_reason=FinishReason.STOP)],
            [Delta(id="p2", content="legacy-reply", finish_reason=FinishReason.STOP)],
        ],
    )
    deepseek = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        streams=[
            [Delta(id="d1", content="from-deepseek", finish_reason=FinishReason.STOP)],
        ],
    )
    engine = AgentEngine(primary, home_dir=tmp_path)
    engine.add_gateway("DeepSeek", deepseek)

    req = Request(model="m", messages=[Message(role=Role.USER, content="ping")])
    assert [d.content for d in engine.stream(req)] == ["from-primary"]
    assert [d.content for d in engine.stream(req, gateway_name="DeepSeek")] == ["from-deepseek"]
    assert len(primary.requests) == 1
    assert len(deepseek.requests) == 1

    # 模拟不含 gateway_name 字段的旧版 session JSON
    legacy_payload: dict[str, Any] = {
        "id": "legacy_20250101_000000",
        "profile": "开发助手",
        "name": "旧会话",
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "system", "content": "你是一个乐于助人的聊天助手。"},
            {"role": "user", "content": "历史问题"},
            {"role": "assistant", "content": "历史回答"},
        ],
    }
    session_file: Path = tmp_path / f"{legacy_payload['id']}.json"
    session_file.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")

    parsed: Session = Session.model_validate(legacy_payload)
    assert parsed.gateway_name == ""

    engine.init()
    assert engine.import_session(session_file) is True
    loaded: TaskAgent | None = engine.get_agent(legacy_payload["id"])
    assert loaded is not None
    assert loaded.gateway_name == ""
    assert loaded.invoke("续聊").content == "legacy-reply"
    assert len(primary.requests) == 2
    assert len(deepseek.requests) == 1


def test_task_agent_gateway_switch_epoch_projection_and_same_protocol_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig_primary: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "主网关思考", "signature": "sig-primary"}
    ]
    sig_secondary: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "次网关思考", "signature": "sig-secondary"}
    ]
    primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [
                Delta(
                    id="a1",
                    thinking="主网关思考",
                    reasoning=sig_primary,
                    content="主网关答复1",
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="a2",
                    content="主网关同网关答复2",
                    finish_reason=FinishReason.STOP,
                )
            ],
            [
                Delta(
                    id="a3",
                    content="切回主网关答复3",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ],
    )
    secondary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [
                Delta(
                    id="b1",
                    thinking="次网关思考",
                    reasoning=sig_secondary,
                    content="次网关答复1",
                    finish_reason=FinishReason.STOP,
                )
            ],
        ],
    )

    # 故意使用两个同协议同 gateway_name="Anthropic" 的实例，按注册表名区分来源与 epoch
    engine = AgentEngine(primary, gateway_name="anthropic-a", home_dir=tmp_path)
    engine.add_gateway("anthropic-b", secondary)
    profile = Profile(name="多网关切换", prompt="系统", tools=[])
    assert engine.add_profile(profile) is True

    agent: TaskAgent = engine.create_agent(profile, save=True)
    agent.set_model("claude-sonnet-4-6")
    assert agent.gateway_name == ""

    # 第 1 轮在默认主网关（有效标识 anthropic-a）
    assert agent.invoke("第一问").content == "主网关答复1"
    assert agent.messages[2].source_gateway == "anthropic-a"
    assert agent.messages[2].history_epoch == 0

    # 显式绑定到当前已生效的主网关名：有效网关未变化，不递增 history_epoch，签名保留
    agent.set_gateway("anthropic-a")
    assert agent.gateway_name == "anthropic-a"
    assert agent.session.history_epoch == 0
    assert agent.invoke("第二问").content == "主网关同网关答复2"
    assert primary.requests[1].messages[2].reasoning == sig_primary

    # 切换到同协议另一实例 anthropic-b：递增 history_epoch，出站剥离旧签名但持久历史完整
    agent.set_gateway("anthropic-b")
    assert agent.gateway_name == "anthropic-b"
    assert agent.session.history_epoch == 1

    # 重复设置同一网关幂等，不递增 epoch
    agent.set_gateway("anthropic-b")
    assert agent.session.history_epoch == 1

    # 尝试切换未注册网关时显式失败，内存状态和已提交的会话保持原值
    committed_before: Session = engine.export_session(agent.id)
    with pytest.raises(ValueError, match="未注册"):
        agent.set_gateway("NonExistent")
    with pytest.raises(ValueError, match="未注册"):
        agent.set_gateway("   ")
    assert agent.gateway_name == "anthropic-b"
    assert agent.session.history_epoch == 1
    assert engine.export_session(agent.id) == committed_before

    # 模拟写盘失败：异常向上传播，同时内存 gateway_name 与 history_epoch 完整回滚，与磁盘保持一致
    def _fail_save(_store: SessionStore, _session: Session, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(SessionStore, "save", _fail_save)
    with pytest.raises(OSError, match="disk full"):
        agent.set_gateway("anthropic-a")
    monkeypatch.undo()
    assert agent.gateway_name == "anthropic-b"
    assert agent.session.history_epoch == 1
    assert engine.export_session(agent.id) == committed_before

    assert agent.invoke("第三问").content == "次网关答复1"
    assert len(secondary.requests) == 1
    assert secondary.requests[0].messages[2].reasoning == []
    assert secondary.requests[0].messages[2].thinking == ""
    assert secondary.requests[0].messages[2].content == "主网关答复1"
    assert agent.messages[2].reasoning == sig_primary
    assert agent.messages[-1].source_gateway == "anthropic-b"
    assert agent.messages[-1].history_epoch == 1

    # 传 None 恢复回退默认主网关：有效网关从 anthropic-b 切回 anthropic-a，epoch 递增至 2，
    # 旧 epoch=0 签名不得复活，anthropic-b 签名同样被安全剥离
    agent.set_gateway(None)
    assert agent.gateway_name == ""
    assert agent.session.history_epoch == 2
    assert agent.invoke("第四问").content == "切回主网关答复3"
    assert len(primary.requests) == 3
    for msg in primary.requests[2].messages:
        if msg.role == Role.ASSISTANT:
            assert msg.reasoning == []
            assert msg.thinking == ""
    assert agent.messages[2].reasoning == sig_primary
    assert agent.messages[6].reasoning == sig_secondary


def test_mid_stream_gateway_switch_compaction_title_fork_and_reload(
    tmp_path: Path,
) -> None:
    sig_primary: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "流中思考", "signature": "sig-mid"}
    ]
    sig_ds: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "DS思考", "signature": "sig-ds"}
    ]
    primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [
                Delta(id="m1", thinking="流中思考", reasoning=sig_primary),
                Delta(
                    id="m1",
                    content="主网关流答复",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=40, output_tokens=10),
                ),
            ],
            [
                Delta(id="recover", content="切回主网关恢复", finish_reason=FinishReason.STOP),
            ],
        ],
    )
    deepseek = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        streams=[
            [
                Delta(
                    id="d1",
                    thinking="DS思考",
                    reasoning=sig_ds,
                    content="DeepSeek 第二轮答复",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=150, output_tokens=8),
                )
            ],
            [Delta(id="sum", content="DeepSeek 生成摘要", finish_reason=FinishReason.STOP)],
            [
                Delta(
                    id="d2",
                    content="DeepSeek 压缩后答复",
                    finish_reason=FinishReason.STOP,
                    usage=Usage(input_tokens=45, output_tokens=8),
                )
            ],
            [Delta(id="title", content="多网关会话标题", finish_reason=FinishReason.STOP)],
            [Delta(id="fork-reply", content="分支路由答复", finish_reason=FinishReason.STOP)],
            [Delta(id="reload-reply", content="重启后路由答复", finish_reason=FinishReason.STOP)],
        ],
    )

    engine = AgentEngine(primary, home_dir=tmp_path)
    engine.add_gateway("DeepSeek", deepseek)
    profile = Profile(
        name="全链路路由",
        prompt="系统提示",
        tools=[],
        compaction_threshold=100,
        compaction_turns=1,
    )
    assert engine.add_profile(profile) is True

    agent: TaskAgent = engine.create_agent(profile, save=True)
    agent.set_model("claude-sonnet-4-6")

    # 1. 流式暂停期间切换网关：当前步仍按发包快照记为 Anthropic / epoch=0
    gen = agent.stream("第一轮")
    first_delta: Delta = next(gen)
    assert first_delta.thinking == "流中思考"
    agent.set_gateway("DeepSeek")
    assert agent.session.history_epoch == 1
    list(gen)
    assert agent.messages[2].source_gateway == "Anthropic"
    assert agent.messages[2].history_epoch == 0

    # 2. 第二轮尚未触发压缩，直接把首轮带签名历史送往 DeepSeek：实测出站精确剥离首轮助手签名
    agent.set_model("deepseek-chat")
    assert agent.invoke("第二轮").content == "DeepSeek 第二轮答复"
    assert len(primary.requests) == 1
    assert len(deepseek.requests) == 1
    first_round_outbound: Message = next(
        m for m in deepseek.requests[0].messages
        if m.role == Role.ASSISTANT and m.content == "主网关流答复"
    )
    assert first_round_outbound.reasoning == []
    assert first_round_outbound.thinking == ""
    assert agent.messages[2].reasoning == sig_primary

    # 3. 第三轮因上轮 input_tokens=150 > 100 触发 Compaction，摘要与续聊均走 DeepSeek
    assert agent.invoke("第三轮").content == "DeepSeek 压缩后答复"
    assert len(primary.requests) == 1
    assert len(deepseek.requests) == 3
    assert agent.session.summary == "DeepSeek 生成摘要"

    # 压缩摘要请求保留前两轮助手正文并剥离原生思考/签名
    summary_assistants: list[Message] = [
        m for m in deepseek.requests[1].messages if m.role == Role.ASSISTANT
    ]
    assert [m.content for m in summary_assistants] == ["主网关流答复", "DeepSeek 第二轮答复"]
    assert all(m.reasoning == [] and m.thinking == "" for m in summary_assistants)

    # 压缩后的普通请求窗口由系统消息、摘要消息与当前用户消息构成
    assert [m.role for m in deepseek.requests[2].messages] == [
        Role.SYSTEM,
        Role.USER,
        Role.USER,
    ]
    assert "DeepSeek 生成摘要" in deepseek.requests[2].messages[1].content

    # 4. generate_title 路由至 DeepSeek 而非主网关
    assert agent.generate_title() == "多网关会话标题"
    assert len(deepseek.requests) == 4
    assert len(primary.requests) == 1

    # 5. fork 继承 gateway_name 并递增 history_epoch，子分支路由至 DeepSeek 且剥离旧签名
    child: TaskAgent = engine.fork_agent(agent.id, name="DS分支")
    assert child.gateway_name == "DeepSeek"
    assert child.session.gateway_name == "DeepSeek"
    assert child.session.history_epoch == agent.session.history_epoch + 1
    assert child.invoke("分支问题").content == "分支路由答复"
    assert len(deepseek.requests) == 5
    for msg in deepseek.requests[4].messages:
        if msg.role == Role.ASSISTANT:
            assert msg.reasoning == []

    # 6. 新引擎未注册 DeepSeek 时 init() 不崩溃；发包 Fail-Loud 且不残留孤儿用户消息
    reloaded_without_ds = AgentEngine(primary, home_dir=tmp_path)
    reloaded_without_ds.init()
    loaded_parent: TaskAgent | None = reloaded_without_ds.get_agent(agent.id)
    assert loaded_parent is not None
    assert loaded_parent.gateway_name == "DeepSeek"
    before_len: int = len(loaded_parent.messages)

    with pytest.raises(ValueError, match="未注册"):
        list(loaded_parent.stream("缺失网关时发送"))
    assert len(loaded_parent.messages) == before_len

    # 先 init() 再补注册 DeepSeek，已加载会话可直接路由成功
    reloaded_without_ds.add_gateway("DeepSeek", deepseek)
    assert loaded_parent.invoke("补注册后发送").content == "重启后路由答复"
    assert len(deepseek.requests) == 6

    # 未注册历史网关的分支会话可通过 set_gateway(None) 切回主网关恢复，并安全剥离旧签名
    reloaded_only_primary = AgentEngine(primary, home_dir=tmp_path)
    reloaded_only_primary.init()
    loaded_child: TaskAgent | None = reloaded_only_primary.get_agent(child.id)
    assert loaded_child is not None
    prev_epoch: int = loaded_child.session.history_epoch
    loaded_child.set_gateway(None)
    assert loaded_child.gateway_name == ""
    assert loaded_child.session.history_epoch == prev_epoch + 1
    assert loaded_child.invoke("回主网关继续").content == "切回主网关恢复"
    assert len(primary.requests) == 2


def test_agent_tool_optional_gateway_and_error_isolation(tmp_path: Path) -> None:
    primary = _MultiScriptedGateway(
        gateway_name="Anthropic",
        streams=[
            [Delta(id="p-sub", content="主网关子代理答复", finish_reason=FinishReason.STOP)],
        ],
    )
    deepseek = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        streams=[
            [Delta(id="d-sub", content="DeepSeek子代理答复", finish_reason=FinishReason.STOP)],
        ],
    )
    engine = AgentEngine(primary, home_dir=tmp_path)
    sub_profile = Profile(name="子助手", prompt="你是子助手", tools=[])

    # 1. 缺省 gateway_name 兼容走默认主网关
    default_tool = AgentTool(engine, sub_profile, "claude-sonnet-4-6", name="default-sub")
    assert default_tool.gateway_name == ""
    engine.register_tool(default_tool)

    # 2. 显式指定 gateway_name（支持先建工具再 add_gateway）
    ds_tool = AgentTool(
        engine,
        sub_profile,
        "deepseek-v4-pro",
        name="ds-sub",
        gateway_name="DeepSeek",
    )
    assert ds_tool.gateway_name == "DeepSeek"
    engine.register_tool(ds_tool)
    engine.add_gateway("DeepSeek", deepseek)

    # 3. 指定未注册网关：直接 run 抛 ValueError 且不残留脏智能体；经 execute_tool 转 is_error=True
    bad_tool = AgentTool(
        engine,
        sub_profile,
        "ghost-model",
        name="bad-sub",
        gateway_name="Ghost",
    )
    engine.register_tool(bad_tool)

    res_default = engine.execute_tool(
        ToolCall(id="c1", name=default_tool.name, arguments={"task": "查主网关"})
    )
    assert res_default.is_error is False
    assert res_default.content == "主网关子代理答复"
    assert len(primary.requests) == 1
    assert primary.requests[0].model == "claude-sonnet-4-6"

    res_ds = engine.execute_tool(
        ToolCall(id="c2", name=ds_tool.name, arguments={"task": "查DS网关"})
    )
    assert res_ds.is_error is False
    assert res_ds.content == "DeepSeek子代理答复"
    assert len(deepseek.requests) == 1
    assert deepseek.requests[0].model == "deepseek-v4-pro"

    agent_count_before_bad: int = len(engine.get_all_agents())
    with pytest.raises(ValueError, match="未注册"):
        bad_tool.run("不应创建子会话")
    assert len(engine.get_all_agents()) == agent_count_before_bad

    res_bad = engine.execute_tool(
        ToolCall(id="c3", name=bad_tool.name, arguments={"task": "查缺失网关"})
    )
    assert res_bad.is_error is True
    assert "Ghost" in res_bad.content
    assert "未注册" in res_bad.content
    assert len(engine.get_all_agents()) == agent_count_before_bad


def test_list_models_refresh_and_raise_on_error_contract(tmp_path: Path) -> None:
    import threading

    gateway = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        models=[ModelInfo(id="deepseek-v1", provider="deepseek")],
    )
    engine = AgentEngine(gateway, home_dir=tmp_path)

    # 1. 默认查询命中缓存
    assert [m.id for m in engine.list_models()] == ["deepseek-v1"]
    assert [m.id for m in engine.list_models()] == ["deepseek-v1"]
    assert gateway.list_models_calls == 1

    # 2. refresh=True 跳过缓存并更新最新列表
    gateway.models = [ModelInfo(id="deepseek-v2", provider="deepseek")]
    assert [m.id for m in engine.list_models(refresh=True)] == ["deepseek-v2"]
    assert [m.id for m in engine.get_cached_models() or []] == ["deepseek-v2"]
    assert gateway.list_models_calls == 2

    # 3. 刷新报错时默认返回 []、raise_on_error=True 向上抛错，且均保留既有可用缓存并脱敏记日志
    gateway.fail_list_models_error = "401 Unauthorized Bearer sk-refreshSecret123456"
    assert engine.list_models(refresh=True) == []
    assert [m.id for m in engine.get_cached_models() or []] == ["deepseek-v2"]
    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        engine.list_models(refresh=True, raise_on_error=True)
    assert [m.id for m in engine.get_cached_models() or []] == ["deepseek-v2"]
    assert len(gateway.logs) == 2
    assert all("查询模型列表失败" in line and "sk-refreshSecret123456" not in line for line in gateway.logs)

    # 4. 刷新正常返回空列表时清理陈旧缓存
    gateway.fail_list_models_error = ""
    gateway.models = []
    assert engine.list_models(refresh=True) == []
    assert engine.get_cached_models() is None

    # 5. 并发逆序返回：较慢的旧查询绝不能覆盖较新的刷新缓存，替换主网关同样使旧查询失效
    stale_entered = threading.Event()
    stale_release = threading.Event()
    call_seq = 0

    def _raced_list_models() -> list[ModelInfo]:
        nonlocal call_seq
        call_seq += 1
        if call_seq == 1:
            stale_entered.set()
            assert stale_release.wait(5.0)
            return [ModelInfo(id="stale-old", provider="deepseek")]
        return [ModelInfo(id="fresh-new", provider="deepseek")]

    gateway.list_models = _raced_list_models  # type: ignore[method-assign]
    old_thread = threading.Thread(target=lambda: engine.list_models(refresh=True))
    old_thread.start()
    assert stale_entered.wait(5.0)
    assert [m.id for m in engine.list_models(refresh=True)] == ["fresh-new"]
    stale_release.set()
    old_thread.join(timeout=5.0)
    assert [m.id for m in engine.get_cached_models() or []] == ["fresh-new"]

    # 替换主网关期间若有旧查询仍在途，其返回值不得写入新主网关缓存
    call_seq = 0
    stale_entered.clear()
    stale_release.clear()
    swap_thread = threading.Thread(target=lambda: engine.list_models(refresh=True))
    swap_thread.start()
    assert stale_entered.wait(5.0)
    engine.gateway = _MultiScriptedGateway(
        gateway_name="DeepSeek",
        models=[ModelInfo(id="swapped-model", provider="deepseek")],
    )
    stale_release.set()
    swap_thread.join(timeout=5.0)
    assert engine.get_cached_models() is None
    assert [m.id for m in engine.list_models()] == ["swapped-model"]
