from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from vnag.agent import TaskAgent
from vnag.constant import AttachmentKind, Role
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.litellm_gateway import LitellmGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.gateways.openrouter_gateway import OpenrouterGateway
from vnag.object import Attachment, Delta, Message, Profile, Request, Session


class FakeEngine:
    def __init__(self) -> None:
        self.last_request: Request | None = None

    def get_skill_catalog(self) -> str:
        return ""

    def get_tool_schemas(self, tools: list[str] | None = None) -> list[Any]:
        return []

    def get_skill_schema(self) -> None:
        return None

    def stream(self, request: Request) -> Generator[Delta]:
        self.last_request = request
        yield Delta(id="resp-1", content="已处理")


def test_message_defaults_keep_backward_compatible_shape() -> None:
    message = Message.model_validate({
        "role": "user",
        "content": "你好",
    })

    assert message.attachments == []


def test_agent_recognizes_attachment_only_round() -> None:
    engine: Any = FakeEngine()
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    session = Session(
        id="session-attachment-round",
        profile="助手",
        name="默认会话",
        messages=[
            Message(role=Role.SYSTEM, content="系统提示词"),
            Message(
                role=Role.USER,
                attachments=[
                    Attachment(
                        kind=AttachmentKind.IMAGE,
                        path="demo.png",
                    )
                ],
            ),
            Message(role=Role.ASSISTANT, content="已分析图片"),
        ],
    )

    agent = TaskAgent(engine, profile, session, save=False)

    assert agent.round_start == 1
    assert agent.round_prompt == ""
    assert len(agent.round_attachments) == 1
    assert agent.round_attachments[0].path == "demo.png"

    agent.delete_round()

    assert [message.role for message in agent.session.messages] == [Role.SYSTEM]


def test_agent_stream_keeps_attachments_for_resend() -> None:
    engine: Any = FakeEngine()
    profile = Profile(name="助手", prompt="系统提示词", tools=[])
    session = Session(
        id="session-stream-attachments",
        profile="助手",
        name="默认会话",
        messages=[Message(role=Role.SYSTEM, content="系统提示词")],
    )
    attachments = [
        Attachment(
            kind=AttachmentKind.FILE,
            path="report.pdf",
            name="report.pdf",
            mime="application/pdf",
        )
    ]

    agent = TaskAgent(engine, profile, session, save=False)

    list(agent.stream("请总结这个文件", attachments=attachments))

    assert engine.last_request is not None
    assert engine.last_request.messages[-1].attachments == attachments
    assert agent.round_prompt == "请总结这个文件"
    assert agent.round_attachments == attachments
    assert agent.messages[-2].attachments == attachments

    prompt, resent_attachments = agent.pop_round()

    assert prompt == "请总结这个文件"
    assert resent_attachments == attachments
    assert [message.role for message in agent.messages] == [Role.SYSTEM]


def test_completion_gateway_uses_image_url_for_remote_attachment() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.USER,
            content="请描述图片",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "text"
    assert converted[0]["content"][1]["type"] == "image_url"
    assert (
        converted[0]["content"][1]["image_url"]["url"]
        == "https://example.com/demo.png"
    )


def test_completion_gateway_reads_local_image_attachment(tmp_path: Path) -> None:
    gateway = CompletionGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")

    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "image_url"
    assert converted[0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_completion_gateway_uses_file_block_for_remote_attachment() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.FILE,
                    name="report.pdf",
                    url="https://example.com/report.pdf",
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["content"][0]["type"] == "file"
    assert converted[0]["content"][0]["file"]["filename"] == "report.pdf"
    assert (
        converted[0]["content"][0]["file"]["file_data"]
        == "https://example.com/report.pdf"
    )


def test_completion_gateway_reads_local_file_attachment(tmp_path: Path) -> None:
    gateway = CompletionGateway()
    file_path: Path = tmp_path / "report.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake data")

    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.FILE,
                    path=str(file_path),
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["content"][0]["type"] == "file"
    assert converted[0]["content"][0]["file"]["filename"] == "report.pdf"
    assert converted[0]["content"][0]["file"]["file_data"].startswith(
        "data:application/pdf;base64,"
    )


def test_completion_gateway_supports_attachment_only_user_message() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert len(converted[0]["content"]) == 1
    assert converted[0]["content"][0]["type"] == "image_url"


def test_completion_gateway_rejects_non_user_attachments() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.ASSISTANT,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                )
            ],
        )
    ]

    with pytest.raises(ValueError):
        gateway._convert_messages(messages)


def test_completion_gateway_rejects_attachment_with_both_url_and_path() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                    path="demo.png",
                )
            ],
        )
    ]

    with pytest.raises(ValueError):
        gateway._convert_messages(messages)


def test_completion_gateway_rejects_attachment_without_source() -> None:
    gateway = CompletionGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[Attachment(kind=AttachmentKind.FILE)],
        )
    ]

    with pytest.raises(ValueError):
        gateway._convert_messages(messages)


def test_openrouter_gateway_reuses_attachment_content_builder() -> None:
    gateway = OpenrouterGateway()
    messages = [
        Message(
            role=Role.USER,
            content="分析这些附件",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    name="report.pdf",
                    url="https://example.com/report.pdf",
                ),
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "text"
    assert converted[0]["content"][1]["type"] == "image_url"
    assert converted[0]["content"][2]["type"] == "file"


def test_litellm_gateway_reuses_attachment_content_builder() -> None:
    gateway = LitellmGateway()
    messages = [
        Message(
            role=Role.USER,
            content="分析这些附件",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    name="report.pdf",
                    url="https://example.com/report.pdf",
                ),
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "text"
    assert converted[0]["content"][1]["type"] == "image_url"
    assert converted[0]["content"][2]["type"] == "file"


def test_openai_gateway_builds_responses_api_multimodal_content() -> None:
    gateway = OpenaiGateway()
    messages = [
        Message(
            role=Role.USER,
            content="分析这些附件",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    name="report.pdf",
                    url="https://example.com/report.pdf",
                ),
            ],
        )
    ]

    converted, instructions = gateway._convert_input(messages)

    assert instructions is None
    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "input_text"
    assert converted[0]["content"][1]["type"] == "input_image"
    assert converted[0]["content"][2]["type"] == "input_file"


def test_anthropic_gateway_builds_multimodal_user_blocks(tmp_path: Path) -> None:
    pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    gateway = AnthropicGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")
    file_path: Path = tmp_path / "report.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake data")

    messages = [
        Message(
            role=Role.USER,
            content="请分析这些附件",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    path=str(file_path),
                ),
            ],
        )
    ]

    _, converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["type"] == "text"
    assert converted[0]["content"][1]["type"] == "image"
    assert converted[0]["content"][2]["type"] == "document"


def test_gemini_gateway_builds_multimodal_user_parts(tmp_path: Path) -> None:
    pytest.importorskip("google.genai")
    from vnag.gateways.gemini_gateway import GeminiGateway

    gateway = GeminiGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")
    file_path: Path = tmp_path / "report.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake data")

    messages = [
        Message(
            role=Role.USER,
            content="请分析这些附件",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    path=str(file_path),
                ),
            ],
        )
    ]

    _, converted = gateway._convert_messages(messages)

    parts = converted[0].parts
    assert len(parts) == 3
    assert parts[0].text == "请分析这些附件"
    assert parts[1].inline_data.mime_type == "image/png"
    assert parts[2].inline_data.mime_type == "application/pdf"


def test_bedrock_gateway_builds_multimodal_user_content(tmp_path: Path) -> None:
    pytest.importorskip("boto3")
    from vnag.gateways.bedrock_gateway import BedrockGateway

    gateway = BedrockGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")
    file_path: Path = tmp_path / "report.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake data")

    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                ),
                Attachment(
                    kind=AttachmentKind.FILE,
                    path=str(file_path),
                ),
            ],
        )
    ]

    _, converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"][0]["text"] == "请分析该文档。"
    assert "image" in converted[0]["content"][1]
    assert "document" in converted[0]["content"][2]


def test_ollama_gateway_keeps_attachment_only_image_message(tmp_path: Path) -> None:
    pytest.importorskip("ollama")
    from vnag.gateways.ollama_gateway import OllamaGateway

    gateway = OllamaGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")

    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                )
            ],
        )
    ]

    converted = gateway._convert_messages(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"] == ""
    assert converted[0]["images"] == [str(image_path)]


def test_ollama_gateway_rejects_file_attachment() -> None:
    pytest.importorskip("ollama")
    from vnag.gateways.ollama_gateway import OllamaGateway

    gateway = OllamaGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.FILE,
                    path="report.pdf",
                )
            ],
        )
    ]

    with pytest.raises(ValueError):
        gateway._convert_messages(messages)


def test_dashscope_gateway_builds_multimodal_user_content(tmp_path: Path) -> None:
    pytest.importorskip("dashscope")
    from vnag.gateways.dashscope_gateway import DashscopeGateway

    gateway = DashscopeGateway()
    image_path: Path = tmp_path / "chart.png"
    image_path.write_bytes(b"fake image bytes")

    messages = [
        Message(role=Role.SYSTEM, content="系统提示词"),
        Message(
            role=Role.USER,
            content="请描述图片",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(image_path),
                )
            ],
        ),
        Message(role=Role.ASSISTANT, content="好的"),
    ]

    converted = gateway._convert_multimodal_messages(messages)

    assert converted[0]["role"] == "system"
    assert converted[0]["content"][0]["text"] == "系统提示词"
    assert converted[1]["role"] == "user"
    assert converted[1]["content"][0]["text"] == "请描述图片"
    assert converted[1]["content"][1]["image"].startswith("file:///")
    assert converted[2]["role"] == "assistant"
    assert converted[2]["content"][0]["text"] == "好的"


def test_dashscope_gateway_prefers_multimodal_api_when_attachments_exist() -> None:
    pytest.importorskip("dashscope")
    from vnag.gateways.dashscope_gateway import DashscopeGateway

    gateway = DashscopeGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    url="https://example.com/demo.png",
                )
            ],
        )
    ]

    assert gateway._use_multimodal_api(messages) is True


def test_dashscope_gateway_rejects_non_image_attachment() -> None:
    pytest.importorskip("dashscope")
    from vnag.gateways.dashscope_gateway import DashscopeGateway

    gateway = DashscopeGateway()
    messages = [
        Message(
            role=Role.USER,
            attachments=[
                Attachment(
                    kind=AttachmentKind.FILE,
                    path="report.pdf",
                )
            ],
        )
    ]

    with pytest.raises(ValueError):
        gateway._convert_multimodal_messages(messages)
