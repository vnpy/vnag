import asyncio
from contextlib import AsyncExitStack, nullcontext
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import vnag.mcp as mcp_mod


@pytest.mark.parametrize("transport", ["sse", "streamable_http"])
@pytest.mark.parametrize("overrides", [False, True])
def test_mcp_http_session_options(transport: mcp_mod.McpTransport, overrides: bool) -> None:
    config = mcp_mod.McpServerConfig(
        name="demo", transport=transport, url="http://example.invalid/mcp",
        headers={"X-Test": "1"} if overrides else None,
        timeout=5 if overrides else None, sse_read_timeout=75 if overrides else None,
    )
    session = AsyncMock()
    sdk = mcp_mod.McpSdk(
        client_session=Mock(return_value=nullcontext(session)),
        stdio_server_parameters=None,
        stdio_client=None,
        sse_client=Mock(return_value=nullcontext(("read", "write"))),
        streamable_http_client=Mock(return_value=nullcontext(("read", "write", None))),
    )

    async def connect() -> None:
        async with AsyncExitStack() as stack:
            assert await mcp_mod._open_mcp_session(stack, config, sdk) is session
            sdk.client_session.assert_called_once_with("read", "write")
            session.initialize.assert_awaited_once_with()

    asyncio.run(connect())
    if transport == "sse":
        options = {"headers": config.headers, "timeout": 5, "sse_read_timeout": 75} if overrides else {}
        sdk.sse_client.assert_called_once_with(config.url, **options)
        sdk.streamable_http_client.assert_not_called()
    else:
        sdk.sse_client.assert_not_called()
        client = sdk.streamable_http_client.call_args.kwargs["http_client"]
        sdk.streamable_http_client.assert_called_once_with(config.url, http_client=client)
        if overrides:
            assert client.headers["X-Test"] == "1"
            assert (client.timeout.connect, client.timeout.read) == (5, 75)
            assert client.is_closed
        else:
            assert client is None


def test_mcp_result_preserves_resources_and_structured_fallback() -> None:
    text = SimpleNamespace(type="resource", resource=SimpleNamespace(text="正文"))
    binary = SimpleNamespace(type="resource", resource=SimpleNamespace(uri="file:///demo"))
    link = SimpleNamespace(type="resource_link", uri="file:///reference")
    audio = SimpleNamespace(type="audio", mimeType="audio/wav")
    result = SimpleNamespace(content=[text, binary, link, audio], structuredContent={"count": 4})
    assert mcp_mod.format_mcp_tool_result(result).splitlines() == [
        "正文", "[resource: file:///demo]", "[resource_link: file:///reference]", "[audio: audio/wav]",
    ]
    assert mcp_mod.format_mcp_tool_result(SimpleNamespace(content=[])) == ""
    structured = SimpleNamespace(structuredContent={"地点": "上海"})
    assert json.loads(mcp_mod.format_mcp_tool_result(structured)) == {"地点": "上海"}
