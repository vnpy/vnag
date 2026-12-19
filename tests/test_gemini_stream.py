import base64
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.agent import TaskAgent
from vnag.constant import FinishReason, Role
from vnag.local import LocalTool
from vnag.object import Message, Profile, Request, Session, ToolCall, ToolResult, ToolSchema

types = pytest.importorskip("google.genai.types")
GeminiGateway = pytest.importorskip("vnag.gateways.gemini_gateway").GeminiGateway


class _ScriptedGeminiModels:
    def __init__(self, streams: list[list[Any]]) -> None:
        self._streams: list[list[Any]] = list(streams)
        self.calls: list[dict[str, Any]] = []

    def generate_content_stream(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return iter(self._streams.pop(0))

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._streams.pop(0)[0]


class _GatewayEngine:
    def __init__(self, gateway: GeminiGateway, tools: list[LocalTool]) -> None:
        self.gateway: GeminiGateway = gateway
        self.tools: dict[str, LocalTool] = {tool.name: tool for tool in tools}

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[ToolSchema]:
        schemas: list[ToolSchema] = []
        for name, tool in self.tools.items():
            if tools is None or name in tools:
                schemas.append(tool.get_schema())
        return schemas

    def get_skill_schema(self) -> None:
        return None

    def execute_tool(self, tool_call: ToolCall) -> ToolResult:
        tool: LocalTool = self.tools[tool_call.name]
        content: str = str(tool.function(**tool_call.arguments))
        return ToolResult(id=tool_call.id, name=tool_call.name, content=content)

    def stream(self, request: Request) -> Any:
        return self.gateway.stream(request)


def _chunk(
    parts: list[Any],
    finish_reason: Any = None,
    usage_metadata: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                finish_reason=finish_reason,
            )
        ],
        usage_metadata=usage_metadata,
    )


def _part(
    *,
    text: str | None = None,
    thought: bool = False,
    function_call: Any = None,
    thought_signature: bytes | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        thought=thought,
        function_call=function_call,
        thought_signature=thought_signature,
    )


def test_stream_preserves_distinct_indices_arguments_and_signatures_across_chunks() -> None:
    def lookup_price(symbol: str) -> str:
        """Query symbol price."""
        return f"{symbol}=100"

    def lookup_volume(symbol: str) -> str:
        """Query symbol volume."""
        return f"{symbol}=500"

    price_tool = LocalTool(lookup_price, name="lookup-price")
    volume_tool = LocalTool(lookup_volume, name="lookup-volume")

    round1_chunks = [
        _chunk([_part(text="先思考", thought=True)]),
        _chunk([_part(text="再决定", thought=True, thought_signature=b"sig-thought")]),
        _chunk([_part(text="马上查询", thought=False)]),
        _chunk([_part(text="两个指标。", thought=False, thought_signature=b"sig-text")]),
        _chunk([
            _part(
                function_call=SimpleNamespace(
                    id="fc-1",
                    name=price_tool.name,
                    args={"symbol": "IF2606"},
                ),
                thought_signature=b"sig-fc-1",
            )
        ]),
        _chunk([
            _part(
                function_call=SimpleNamespace(
                    id="fc-2",
                    name=volume_tool.name,
                    args={"symbol": "IF2606"},
                ),
                thought_signature=b"sig-fc-2",
            )
        ]),
    ]
    round2_chunks = [
        _chunk(
            [_part(text="查询完毕", thought=False)],
            finish_reason=types.FinishReason.STOP,
        )
    ]

    models = _ScriptedGeminiModels([round1_chunks, round2_chunks])
    gateway = GeminiGateway()
    gateway.client = SimpleNamespace(models=models)  # type: ignore[assignment]

    profile = Profile(
        name="Gemini 助手",
        prompt="使用工具查询。",
        tools=[price_tool.name, volume_tool.name],
        max_iterations=4,
    )
    session = Session(id="gemini-multi-chunk", profile=profile.name, name="test")
    agent = TaskAgent(
        _GatewayEngine(gateway, [price_tool, volume_tool]),  # type: ignore[arg-type]
        profile,
        session,
        save=False,
    )
    agent.set_model("gemini-2.5-pro")

    response = agent.invoke("查询 IF2606 价格和成交量")

    assert response.content == "马上查询两个指标。查询完毕"
    assert len(models.calls) == 2

    # 验证第一轮保存的 assistant.reasoning 不发生索引冲突且完整保留参数与签名。
    assistant_msg: Message = agent.messages[2]
    assert assistant_msg.role == Role.ASSISTANT
    assert assistant_msg.thinking == "先思考再决定"
    assert assistant_msg.content == "马上查询两个指标。"
    assert [item["index"] for item in assistant_msg.reasoning] == [0, 1, 2, 3]
    assert [item["part_type"] for item in assistant_msg.reasoning] == [
        "thought",
        "text",
        "function_call",
        "function_call",
    ]
    assert assistant_msg.reasoning[2]["arguments"] == {"symbol": "IF2606"}
    assert assistant_msg.reasoning[3]["arguments"] == {"symbol": "IF2606"}

    # 验证第二轮发给 Gemini 的历史模型消息完整还原 text 与两个 function_call 的参数和签名。
    round2_contents = models.calls[1]["contents"]
    model_content = next(c for c in round2_contents if c.role == "model")
    assert len(model_content.parts) == 3
    assert model_content.parts[0].text == "马上查询两个指标。"
    assert model_content.parts[0].thought_signature == b"sig-text"
    assert model_content.parts[1].function_call.name == price_tool.name
    assert dict(model_content.parts[1].function_call.args) == {"symbol": "IF2606"}
    assert model_content.parts[1].thought_signature == b"sig-fc-1"
    assert model_content.parts[2].function_call.name == volume_tool.name
    assert dict(model_content.parts[2].function_call.args) == {"symbol": "IF2606"}
    assert model_content.parts[2].thought_signature == b"sig-fc-2"


def test_restore_assistant_parts_falls_back_to_legacy_data_json() -> None:
    gateway = GeminiGateway()
    legacy_msg = Message(
        role=Role.ASSISTANT,
        reasoning=[
            {
                "index": 0,
                "type": "gemini_part",
                "part_type": "function_call",
                "id": "legacy-1",
                "name": "search",
                "data": '{"query": "vnag"}',
                "thought_signature": base64.b64encode(b"sig-legacy").decode("ascii"),
            }
        ],
    )

    parts = gateway._restore_assistant_parts(legacy_msg)

    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert parts[0].function_call.name == "search"
    assert dict(parts[0].function_call.args or {}) == {"query": "vnag"}
    assert parts[0].thought_signature == b"sig-legacy"


def test_stream_and_invoke_map_sdk_finish_reason_enum() -> None:
    max_tokens_chunk = _chunk(
        [_part(text="截断文本")],
        finish_reason=types.FinishReason.MAX_TOKENS,
    )
    models = _ScriptedGeminiModels([[max_tokens_chunk], [max_tokens_chunk]])
    gateway = GeminiGateway()
    gateway.client = SimpleNamespace(models=models)  # type: ignore[assignment]

    req = Request(
        model="gemini-2.5-pro",
        messages=[Message(role=Role.USER, content="写长文")],
    )
    stream_deltas = list(gateway.stream(req))
    assert stream_deltas[-1].finish_reason == FinishReason.LENGTH

    invoke_resp = gateway.invoke(req)
    assert invoke_resp.finish_reason == FinishReason.LENGTH
