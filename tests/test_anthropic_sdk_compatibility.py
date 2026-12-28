from collections.abc import Generator
from contextlib import closing
from importlib import import_module
import json
from pathlib import Path
from typing import Any, Final, TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest

from vnag.compaction import COMPACTION_PROMPT, TITLE_PROMPT
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.object import Message, Profile, Request

if TYPE_CHECKING:
    import httpx2

    from vnag.agent import TaskAgent
    from vnag.gateways.anthropic_gateway import AnthropicGateway


BASE_URL: Final[str] = "https://deepseek.invalid/anthropic"
MODEL: Final[str] = "deepseek-flash"
REPLY: Final[str] = "合成答复"


@pytest.fixture
def anthropic_wire() -> Generator[tuple["AnthropicGateway", list[dict[str, Any]]]]:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    # 新版 SDK 使用 httpx2，旧版仍接受 httpx。
    http = httpx if issubclass(anthropic.DefaultHttpxClient, httpx.Client) else import_module("httpx2")
    requests: list[dict[str, Any]] = []

    def serve(outbound: "httpx.Request | httpx2.Request") -> "httpx.Response | httpx2.Response":
        assert (outbound.method, outbound.url.host, outbound.url.path) == (
            "POST", "deepseek.invalid", "/anthropic/v1/messages",
        )
        body: dict[str, Any] = json.loads(outbound.content)
        requests.append(body)
        message = {
            "type": "message", "id": "test-message", "role": "assistant", "model": MODEL,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 0},
        }
        if not body.get("stream"):
            return http.Response(200, json={
                **message, "content": [{"type": "text", "text": REPLY}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 4},
            })

        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": REPLY}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 4}},
            {"type": "message_stop"},
        ]
        sse = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return http.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    gateway = AnthropicGateway()
    gateway.base_url = BASE_URL
    gateway.enable_cache = False
    with anthropic.DefaultHttpxClient(transport=http.MockTransport(serve), trust_env=False) as transport:
        with anthropic.Anthropic(
            base_url=BASE_URL, api_key="fixture-only", http_client=transport, max_retries=0,
        ) as client:
            gateway.client = client
            yield gateway, requests


@pytest.fixture
def anthropic_agent(
    anthropic_wire: tuple["AnthropicGateway", list[dict[str, Any]]], tmp_path: Path,
) -> Generator[tuple["TaskAgent", list[dict[str, Any]]]]:
    gateway, requests = anthropic_wire
    with closing(AgentEngine(gateway, home_dir=tmp_path, mcp_configs={})) as engine:
        agent = engine.create_agent(Profile(
            name="合成会话", prompt="系统提示", tools=[], reasoning_effort="high", compaction_turns=1,
        ))
        agent.set_model(MODEL)
        yield agent, requests


@pytest.mark.parametrize("stream", [False, True], ids=["invoke", "stream"])
def test_anthropic_sdk_sends_explicit_temperature_with_thinking(
    anthropic_wire: tuple["AnthropicGateway", list[dict[str, Any]]], stream: bool,
) -> None:
    gateway, requests = anthropic_wire
    request = Request(
        model=MODEL, messages=[Message(role=Role.USER, content="合成问题")],
        temperature=0.25, max_tokens=1024, reasoning_effort="high",
    )
    if stream:
        deltas = list(gateway.stream(request))
        assert "".join(delta.content or "" for delta in deltas) == REPLY
        assert deltas[-1].finish_reason is FinishReason.STOP
    else:
        response = gateway.invoke(request)
        assert response.content == REPLY and response.finish_reason is FinishReason.STOP

    sent, = requests
    assert sent.get("stream", False) is stream
    assert sent["temperature"] == 0.25
    assert sent["thinking"] == {"type": "enabled"}
    assert sent["output_config"] == {"effort": "high"}


@pytest.mark.parametrize("automatic", [False, True], ids=["manual", "automatic"])
def test_anthropic_sdk_sends_task_agent_compaction(
    anthropic_agent: tuple["TaskAgent", list[dict[str, Any]]], automatic: bool,
) -> None:
    agent, requests = anthropic_agent
    for question in ("第一个问题", "第二个问题"):
        assert FinishReason.STOP in [delta.finish_reason for delta in agent.stream(question)]

    assert len(requests) == 2
    assert all("temperature" not in sent and sent["stream"] for sent in requests)
    previous_offset = agent.session.offset
    if automatic:
        agent.profile.compaction_threshold = 50
        list(agent.stream("继续"))
        assert len(requests) == 4 and "temperature" not in requests[-1]
    else:
        assert agent.compact() == (True, None)
        assert len(requests) == 3
    assert agent.session.offset > previous_offset and agent.session.summary == REPLY

    summary = requests[2]
    assert summary["stream"] and summary["temperature"] == 1.0
    assert summary["messages"][-1]["content"] == COMPACTION_PROMPT
    assert summary["output_config"] == {"effort": "high"}


def test_anthropic_sdk_sends_task_agent_title(
    anthropic_agent: tuple["TaskAgent", list[dict[str, Any]]],
) -> None:
    agent, requests = anthropic_agent
    list(agent.stream("开始合成会话"))

    assert agent.generate_title() == REPLY
    _, title = requests
    assert title["stream"] and title["temperature"] == 1.0
    assert title["messages"][-1]["content"] == TITLE_PROMPT.format(max_length=20)


@pytest.mark.parametrize("proxy", ["", "http://proxy.invalid:8011"], ids=["direct", "proxy"])
def test_anthropic_sdk_initializes_gateway_client(proxy: str) -> None:
    anthropic = pytest.importorskip("anthropic")
    from vnag.gateways import anthropic_gateway

    gateway = anthropic_gateway.AnthropicGateway()
    with patch.object(anthropic_gateway, "DefaultHttpxClient", wraps=anthropic.DefaultHttpxClient) as factory:
        assert gateway.init({"base_url": BASE_URL, "api_key": "fixture-only", "proxy": proxy})
    assert gateway.client is not None
    gateway.client.close()
    if proxy:
        factory.assert_called_once_with(proxy=proxy)
    else:
        factory.assert_not_called()
