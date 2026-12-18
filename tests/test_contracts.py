from collections.abc import AsyncIterator, Callable, Sequence
from enum import StrEnum
from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from vnag.constant import (
    ErrorCode,
    FinishReason,
    PermissionMode,
    Role,
    StopReason,
)
from vnag.event import (
    AgentEvent,
    ApprovalRequested,
    BaseEvent,
    FileChanged,
    FileDiff,
    PermissionOption,
    PlanUpdated,
    QuestionAsked,
    QuestionItem,
    QuestionOption,
    TextDelta,
    ThinkingDelta,
    ToolFinished,
    ToolStarted,
    ToolUpdated,
    TurnEnded,
    UsageReported,
)
from vnag.gateway import BaseGateway, project_messages_for_replay
from vnag.object import (
    BlockEndChunk,
    BlockStartChunk,
    BlockType,
    Chunk,
    ContentBlock,
    FinishChunk,
    ImageBlock,
    Message,
    MessageSource,
    ModelInfo,
    ModelRoute,
    Profile,
    ProtocolKind,
    ReplayBlockMeta,
    ReplayEnvelope,
    Request,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ToolArgsDeltaChunk,
    ToolCallBlock,
    ToolResultBlock,
    ToolSchema,
    Usage,
    UsageChunk,
)


def _make_signed_assistant_message(
    *,
    protocol: ProtocolKind = "messages",
    provider: str = "anthropic",
    model: str = "claude-sonnet-4-5",
    prefix_digest: str | None = "sha256:prefix-v1",
    signature: str | None = "sig-abc-123",
    redacted_data: str | None = None,
    encrypted_content: str | None = None,
    item_id: str | None = None,
    call_id: str = "call_1",
) -> Message:
    return Message(
        role=Role.ASSISTANT,
        blocks=[
            ThinkingBlock(
                text="" if redacted_data else "先检查测试目录。",
                redacted=bool(redacted_data),
            ),
            TextBlock(text="我来读取配置文件。"),
            ToolCallBlock(
                call_id=call_id,
                name="read",
                arguments={"file_path": "pyproject.toml"},
                raw_arguments='{"file_path": "pyproject.toml"}',
            ),
        ],
        source=MessageSource(
            protocol=protocol,
            provider=provider,
            model=model,
            response_model=model,
        ),
        replay=ReplayEnvelope(
            protocol=protocol,
            provider=provider,
            model=model,
            response_id="resp_001",
            prefix_digest=prefix_digest,
            blocks=[
                ReplayBlockMeta(
                    kind="thinking",
                    signature=signature,
                    redacted_data=redacted_data,
                    encrypted_content=encrypted_content,
                    item_id=item_id,
                ),
                ReplayBlockMeta(kind="text"),
                ReplayBlockMeta(
                    kind="tool_call",
                    thought_signature="tsig-1",
                    extra={"provider_hint": "native"},
                ),
            ],
        ),
        usage=Usage(
            input_tokens=100,
            cache_read_tokens=400,
            cache_write_tokens=50,
            output_tokens=60,
        ),
    )


def test_constant_enums_frozen() -> None:
    for enum_cls in (Role, FinishReason, StopReason, PermissionMode, ErrorCode):
        assert issubclass(enum_cls, StrEnum)

    assert {r.value for r in Role} == {
        "system",
        "developer",
        "user",
        "assistant",
        "tool",
    }

    required_errors: set[str] = {
        "context_window_exceeded",
        "empty_response",
        "invalid_tool_arguments",
        "content_refused",
        "unsupported_reasoning_effort",
        "invalid_replay_state",
        "unknown_tool",
        "tool_outcome_unknown",
        "aborted_before_dispatch",
        "aborted",
    }
    actual_errors: set[str] = {code.value for code in ErrorCode}
    assert required_errors.issubset(actual_errors)

    assert PermissionMode.WORKSPACE_WRITE == "workspace-write"
    assert StopReason.END_TURN == "end_turn"
    assert FinishReason.TOOL_CALLS == "tool_calls"


def test_content_blocks_json_roundtrip_and_strict_error_code() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(ContentBlock)
    blocks: list[ContentBlock] = [
        TextBlock(text="hello"),
        ThinkingBlock(text="reasoning", redacted=False),
        ThinkingBlock(text="", redacted=True),
        ToolCallBlock(
            call_id="tc_1",
            name="grep",
            arguments={"pattern": "AgentEvent"},
            raw_arguments='{"pattern": "AgentEvent"}',
        ),
        ToolResultBlock(
            call_id="tc_1",
            name="grep",
            content="Error: pattern invalid",
            is_error=True,
            error_code=ErrorCode.TOOL_EXECUTION_ERROR,
            meta={"spill_path": "/tmp/out.txt", "truncated": True},
        ),
        ImageBlock(
            mime="image/png",
            attachment_id="att_01",
            path="diagram.png",
            url="https://example.com/diagram.png",
        ),
    ]

    for block in blocks:
        raw: bytes = adapter.dump_json(block)
        restored = adapter.validate_json(raw)
        assert type(restored) is type(block)
        assert restored == block

    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "unknown", "text": "bad"})

    with pytest.raises(ValidationError):
        ToolResultBlock.model_validate(
            {
                "call_id": "tc_1",
                "name": "grep",
                "content": "err",
                "is_error": True,
                "error_code": "not_a_valid_error_code",
            }
        )


def test_usage_model_info_request_and_profile_contracts() -> None:
    usage = Usage(
        input_tokens=120,
        cache_read_tokens=800,
        cache_write_tokens=80,
        output_tokens=200,
    )
    assert usage.total_input_tokens == 1000
    assert usage.total_tokens == 1200
    assert Usage.model_validate_json(usage.model_dump_json()) == usage

    with pytest.raises(ValidationError):
        Usage(input_tokens=-1)

    model_info = ModelInfo(
        id="deepseek-reasoner",
        provider="deepseek",
        name="DeepSeek Reasoner",
        context_window=128_000,
        max_output_tokens=16_384,
        reasoning_efforts={"off": None, "medium": "medium", "high": "high"},
        default_reasoning_effort="high",
        compat={"replay_binding": "model_bound"},
    )
    assert ModelInfo.model_validate_json(model_info.model_dump_json()) == model_info

    schema = ToolSchema(
        name="read",
        description="读取文件",
        parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
    )
    req = Request(
        model="deepseek-reasoner",
        messages=[
            Message(role=Role.SYSTEM, blocks=[TextBlock(text="You are concise.")]),
            Message(role=Role.USER, blocks=[TextBlock(text="Read pyproject.toml")]),
        ],
        tool_schemas=[schema],
        temperature=0.2,
        top_p=0.95,
        max_tokens=4096,
        reasoning_effort="high",
        cache_key="sess-001",
    )
    assert Request.model_validate_json(req.model_dump_json()) == req

    profile = Profile(name="coder")
    assert profile.max_steps == 500
    assert Profile.model_validate_json(profile.model_dump_json()) == profile

    with pytest.raises(ValidationError):
        Profile(name="bad", max_steps=0)


def test_chunk_union_json_roundtrip() -> None:
    assert get_args(BlockType) == ("text", "thinking", "tool_call")

    adapter: TypeAdapter[Any] = TypeAdapter(Chunk)
    envelope = ReplayEnvelope(
        protocol="messages",
        provider="deepseek",
        model="deepseek-chat",
        response_id="resp_9",
        prefix_digest="sha256:abc",
        blocks=[
            ReplayBlockMeta(kind="thinking", signature="sig-ds-1"),
            ReplayBlockMeta(kind="text"),
        ],
    )
    chunks: list[Chunk] = [
        BlockStartChunk(
            index=0,
            block_type="tool_call",
            call_id="call_42",
            tool_name="read",
        ),
        TextDeltaChunk(index=1, text="部分回复"),
        ThinkingDeltaChunk(index=0, text="思考增量"),
        ToolArgsDeltaChunk(index=0, arguments_delta='{"file_path":'),
        BlockEndChunk(
            index=0,
            block=ThinkingBlock(text="完整思考"),
            replay_meta=ReplayBlockMeta(kind="thinking", signature="sig-ds-1"),
        ),
        UsageChunk(
            usage=Usage(
                input_tokens=10,
                cache_read_tokens=20,
                cache_write_tokens=5,
                output_tokens=15,
            )
        ),
        FinishChunk(finish_reason=FinishReason.TOOL_CALLS, replay=envelope),
    ]

    for chunk in chunks:
        raw: bytes = adapter.dump_json(chunk)
        restored = adapter.validate_json(raw)
        assert type(restored) is type(chunk)
        assert restored == chunk

    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "invalid_chunk"})


def test_message_and_replay_envelope_roundtrip_and_properties() -> None:
    msg: Message = _make_signed_assistant_message()
    restored: Message = Message.model_validate_json(msg.model_dump_json())

    assert restored == msg
    assert restored.text == "我来读取配置文件。"
    assert restored.thinking == "先检查测试目录。"
    assert len(restored.tool_calls) == 1
    assert restored.tool_calls[0].call_id == "call_1"
    assert restored.tool_results == []
    assert restored.replay is not None
    assert restored.replay.version == 1

    redacted_msg: Message = _make_signed_assistant_message(
        signature=None,
        redacted_data="ciphertext-blob",
    )
    assert redacted_msg.thinking == ""


def test_replay_cross_model_degradation_and_lossless_roundtrip_aba() -> None:
    original: Message = _make_signed_assistant_message(
        protocol="messages",
        provider="deepseek",
        model="deepseek-reasoner",
        signature="sig-ds-xyz",
    )
    snapshot_before: str = original.model_dump_json()

    projected_b: Message = original.project_for_replay(
        protocol="completions",
        provider="openai",
        model="gpt-5",
        replay_binding="model_bound",
    )
    assert projected_b.replay is None
    assert all(not isinstance(b, ThinkingBlock) for b in projected_b.blocks)
    assert projected_b.text == "我来读取配置文件。"
    assert len(projected_b.tool_calls) == 1
    assert projected_b.tool_calls[0].name == "read"

    assert original.model_dump_json() == snapshot_before

    projected_a: Message = original.project_for_replay(
        protocol="messages",
        provider="deepseek",
        model="deepseek-reasoner",
        replay_binding="model_bound",
    )
    assert projected_a == original
    assert projected_a is not original
    assert projected_a.replay is not None
    assert projected_a.replay.blocks[0].signature == "sig-ds-xyz"


def test_gateway_project_messages_for_replay_open_tool_turn_and_closed_turn() -> None:
    def _prefix_digest(messages: list[Message], schemas: Sequence[ToolSchema]) -> str:
        return f"digest:{len(messages)}:{'|'.join(m.text for m in messages)}"

    sys_msg = Message(role=Role.SYSTEM, blocks=[TextBlock(text="System")])
    user_1 = Message(role=Role.USER, blocks=[TextBlock(text="检查文件")])
    asst_1 = _make_signed_assistant_message(
        prefix_digest="digest:changed-old",
        signature="sig-step-1",
        call_id="c1",
    )
    tool_1 = Message(
        role=Role.TOOL,
        blocks=[ToolResultBlock(call_id="c1", name="read", content="r1")],
    )
    asst_2 = _make_signed_assistant_message(
        prefix_digest="digest:changed-old-2",
        signature="sig-step-2",
        call_id="c2",
    )
    tool_2 = Message(
        role=Role.TOOL,
        blocks=[ToolResultBlock(call_id="c2", name="read", content="r2")],
    )

    # 工具结果全部落盘后发起下一轮模型续调：仍处于开放工具轮次，保留最后 user 之后的助手签名
    open_sequence: list[Message] = [sys_msg, user_1, asst_1, tool_1, asst_2, tool_2]
    projected_open: list[Message] = project_messages_for_replay(
        open_sequence,
        protocol="messages",
        provider="anthropic",
        model="claude-sonnet-4-5",
        replay_binding="prefix_bound",
        preserve_open_tool_turn=True,
        prefix_digest_fn=_prefix_digest,
    )
    assert projected_open[2].replay is not None
    assert projected_open[2].replay.blocks[0].signature == "sig-step-1"
    assert projected_open[4].replay is not None
    assert projected_open[4].replay.blocks[0].signature == "sig-step-2"

    # 新一轮用户消息到达后，上一轮工具轮次已闭合：过期前缀签名必须剥离
    closed_sequence: list[Message] = [
        *open_sequence,
        Message(role=Role.ASSISTANT, blocks=[TextBlock(text="完成")]),
        Message(role=Role.USER, blocks=[TextBlock(text="下一轮")]),
    ]
    projected_closed: list[Message] = project_messages_for_replay(
        closed_sequence,
        protocol="messages",
        provider="anthropic",
        model="claude-sonnet-4-5",
        replay_binding="prefix_bound",
        preserve_open_tool_turn=True,
        prefix_digest_fn=_prefix_digest,
    )
    assert projected_closed[2].replay is None
    assert projected_closed[2].thinking == ""
    assert projected_closed[4].replay is None
    assert projected_closed[4].thinking == ""

    # 跨模型投影自动剥离，同时不修改入参对象
    projected_cross: list[Message] = project_messages_for_replay(
        open_sequence,
        protocol="completions",
        provider="openai",
        model="gpt-5",
        replay_binding="model_bound",
        preserve_open_tool_turn=True,
    )
    assert projected_cross[2].replay is None
    assert asst_1.replay is not None


def test_base_gateway_abstract_contract() -> None:
    with pytest.raises(TypeError):
        BaseGateway()  # type: ignore[abstract]

    class _MinimalGateway(BaseGateway):
        async def stream(self, request: Request) -> AsyncIterator[Chunk]:
            if False:
                yield  # pragma: no cover

        async def list_models(self) -> list[ModelInfo]:
            return []

    gw = _MinimalGateway()
    assert isinstance(gw, BaseGateway)


def test_replay_binding_modes_and_alignment_validation() -> None:
    unsigned_msg: Message = _make_signed_assistant_message(
        protocol="messages",
        provider="minimax",
        model="MiniMax-M2",
        signature=None,
    )
    assert not unsigned_msg.can_replay_native(
        "messages", "minimax", "MiniMax-M2", replay_binding="model_bound"
    )
    assert unsigned_msg.can_replay_native(
        "messages", "minimax", "MiniMax-M2", replay_binding="allow_empty"
    )
    assert not unsigned_msg.can_replay_native(
        "messages", "minimax", "MiniMax-M2", replay_binding="drop"
    )

    responses_msg: Message = _make_signed_assistant_message(
        protocol="responses",
        provider="openai",
        model="o4-mini",
        signature=None,
        encrypted_content="enc-blob-v1",
        item_id="rs_001",
    )
    assert responses_msg.can_replay_native(
        "responses", "openai", "o4-mini", replay_binding="model_bound"
    )
    degraded_resp: Message = responses_msg.project_for_replay(
        "messages", "deepseek", "deepseek-chat", replay_binding="model_bound"
    )
    assert degraded_resp.replay is None
    assert all(not isinstance(b, ThinkingBlock) for b in degraded_resp.blocks)

    completions_msg: Message = _make_signed_assistant_message(
        protocol="completions",
        provider="deepseek",
        model="deepseek-reasoner",
        signature=None,
    )
    assert completions_msg.can_replay_native(
        "completions", "deepseek", "deepseek-reasoner", replay_binding="model_bound"
    )

    malformed_redacted: Message = _make_signed_assistant_message(
        protocol="messages",
        provider="anthropic",
        model="claude-sonnet-4-5",
        signature="sig-only",
        redacted_data=None,
    )
    assert isinstance(malformed_redacted.blocks[0], ThinkingBlock)
    malformed_redacted.blocks[0].redacted = True
    assert not malformed_redacted.can_replay_native(
        "messages",
        "anthropic",
        "claude-sonnet-4-5",
        replay_binding="model_bound",
    )

    broken_msg: Message = _make_signed_assistant_message()
    assert broken_msg.replay is not None
    broken_msg.replay.blocks.pop()
    assert not broken_msg.has_valid_replay_alignment()
    assert not broken_msg.can_replay_native(
        "messages", "anthropic", "claude-sonnet-4-5", replay_binding="model_bound"
    )


def test_agent_events_json_roundtrip_and_no_callbacks() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(AgentEvent)
    diff = FileDiff(path="vnag/event.py", old_text=None, new_text="class TextDelta: ...")

    events: list[AgentEvent] = [
        TextDelta(session_id="s1", turn_id="t1", attempt_id="a1", text="hello"),
        ThinkingDelta(
            session_id="s1",
            turn_id="t1",
            attempt_id="a1",
            parent_tool_id="sub_1",
            text="plan",
        ),
        ToolStarted(
            session_id="s1",
            turn_id="t1",
            call_id="c1",
            name="read",
            title="读取文件",
            arguments={"file_path": "README.md"},
        ),
        ToolUpdated(
            session_id="s1",
            turn_id="t1",
            call_id="c1",
            output="line 1",
            diffs=[diff],
        ),
        ToolFinished(
            session_id="s1",
            turn_id="t1",
            call_id="c1",
            name="read",
            output="done",
            is_error=False,
            diffs=[diff],
        ),
        FileChanged(session_id="s1", turn_id="t1", diffs=[diff]),
        PlanUpdated(
            session_id="s1",
            turn_id="t1",
            entries=[{"content": "完成 Phase 0", "status": "in_progress"}],
        ),
        ApprovalRequested(
            session_id="s1",
            turn_id="t1",
            request_id="req_approve_1",
            tool_name="pwsh",
            reason="执行命令",
            options=[
                PermissionOption(id="allow_once", label="仅允许一次"),
                PermissionOption(id="deny", label="拒绝"),
            ],
            diffs=[diff],
        ),
        QuestionAsked(
            session_id="s1",
            turn_id="t1",
            request_id="req_ask_1",
            questions=[
                QuestionItem(
                    id="q1",
                    question="选择目标分支？",
                    header="分支",
                    options=[
                        QuestionOption(label="refactor", description="当前重构分支"),
                        QuestionOption(label="v1", description="新建分支"),
                    ],
                    multi_select=False,
                )
            ],
        ),
        UsageReported(
            session_id="s1",
            turn_id="t1",
            usage=Usage(
                input_tokens=50,
                cache_read_tokens=100,
                cache_write_tokens=10,
                output_tokens=30,
            ),
        ),
        TurnEnded(
            session_id="s1",
            turn_id="t1",
            attempt_id="a1",
            stop_reason=StopReason.END_TURN,
            diagnostic=None,
        ),
    ]

    for event in events:
        raw: bytes = adapter.dump_json(event)
        restored = adapter.validate_json(raw)
        assert type(restored) is type(event)
        assert restored == event

    union_type = get_args(AgentEvent)[0]
    event_classes = get_args(union_type)
    assert len(event_classes) == 11
    for cls in event_classes:
        assert issubclass(cls, BaseEvent)
        assert cls.__private_attributes__ == {}
        for field_info in cls.model_fields.values():
            assert field_info.annotation is not Callable

    default_change = FileChanged(session_id="s1", diffs=[diff])
    assert default_change.source == "native"
    assert FileChanged(session_id="s1", diffs=[diff], source="git_probe").source == "git_probe"
    with pytest.raises(ValidationError):
        FileChanged.model_validate(
            {"session_id": "s1", "diffs": [diff], "source": "driver"}
        )
    assert "native_session_id" not in TurnEnded.model_fields


def test_model_route_frozen_hashable_and_validation() -> None:
    route_a = ModelRoute(gateway="deepseek", model="deepseek-v4-pro")
    route_b = ModelRoute(gateway="deepseek", model="deepseek-v4-pro")
    route_c = ModelRoute(gateway="anthropic", model="claude-opus-4-6")

    assert route_a == route_b
    assert hash(route_a) == hash(route_b)
    assert {route_a, route_b, route_c} == {route_a, route_c}

    restored = ModelRoute.model_validate_json(route_a.model_dump_json())
    assert restored == route_a

    with pytest.raises(ValidationError):
        route_a.model = "other"

    with pytest.raises(ValidationError):
        ModelRoute(gateway="", model="deepseek-v4-pro")

    with pytest.raises(ValidationError):
        ModelRoute(gateway="deepseek", model="")
