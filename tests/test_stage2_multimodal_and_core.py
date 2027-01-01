import base64
from collections.abc import Generator
from contextlib import closing
import hashlib
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
import zlib

from PIL import GifImagePlugin, Image
import pytest

from vnag import image as _image
from vnag.agent import AgentTool, TaskAgent, default_profile as agent_default_profile
from vnag.compaction import (
    ATTACHMENT_ESTIMATE_TOKENS,
    PRUNE_ATTACHMENT_MARKER,
    PRUNE_MARKER,
    PRUNE_THRESHOLD_CHARS,
    count_prunable_attachments,
    estimate_message_tokens,
    prune_tool_results,
    select_attachment_cutoff,
)
from vnag.constant import AttachmentKind, DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine, default_profile
from vnag.gateway import BaseGateway
from vnag.gateways import get_gateway_class
from vnag.gateways.bailian_gateway import BailianGateway
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gateways.deepseek_gateway import DeepseekGateway
from vnag.gateways.minimax_gateway import MinimaxGateway
from vnag.gateways.moonshot_gateway import MoonshotGateway
from vnag.gateways.openai_gateway import OpenaiGateway
from vnag.gateways.openrouter_gateway import OpenrouterGateway
from vnag.gateways.volcengine_gateway import VolcengineGateway
from vnag.gateways.zhipu_gateway import ZhipuGateway
from vnag.local import LocalManager, LocalTool, tool
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    ToolCall,
    ToolError,
    ToolOutput,
    ToolResult,
)
from vnag.policy import PathAccessError, PathPolicy, get_active_path_policy, use_path_policy
from vnag.profile import (
    CODING_CORE_TOOLS,
    CODING_SYSTEM_PROMPT,
    IMAGE_READ_TOOL,
    build_coding_profile,
    default_profile as canonical_default_profile,
)
from vnag.tools import file_tools

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc: int = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def _make_png(width: int = 16, height: int = 12) -> bytes:
    ihdr: bytes = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows: bytes = b"".join(
        b"\x00" + (b"\x10\x20\x30" * max(1, width))
        for _ in range(max(1, height))
    )
    idat: bytes = zlib.compress(raw_rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _make_jpeg(width: int = 32, height: int = 24) -> bytes:
    app0_body: bytes = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    app0: bytes = b"\xff\xe0" + struct.pack(">H", len(app0_body) + 2) + app0_body
    sof_body: bytes = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    sof: bytes = b"\xff\xc0" + struct.pack(">H", len(sof_body) + 2) + sof_body
    return b"\xff\xd8" + app0 + b"\xff\xff" + sof + b"\xff\xda\x00\x02\xff\xd9"


def _make_gif(width: int = 10, height: int = 20) -> bytes:
    return b"GIF89a" + struct.pack("<HHBBB", width, height, 0, 0, 0) + b"\x3b"


def _make_webp_vp8(width: int = 40, height: int = 30) -> bytes:
    payload: bytes = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", width, height)
    chunk: bytes = b"VP8 " + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def _make_webp_vp8l(width: int = 64, height: int = 48) -> bytes:
    bits: int = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    payload: bytes = b"\x2f" + struct.pack("<I", bits)
    chunk: bytes = b"VP8L" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


def _encode_raster(
    image_format: str,
    width: int,
    height: int,
    *,
    color: tuple[int, ...] = (16, 32, 48),
    **save_options: Any,
) -> bytes:
    buffer: BytesIO = BytesIO()
    mode: str = "RGBA" if len(color) == 4 else "RGB"
    Image.new(mode, (width, height), color).save(buffer, format=image_format, **save_options)
    return buffer.getvalue()


def _png_with_ihdr(width: int, height: int) -> bytes:
    ihdr: bytes = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IEND", b"")


def _assert_image_not_cached(path: Path, raw: bytes) -> None:
    digest: str = hashlib.sha256(raw).hexdigest()
    assert _image._TOOL_IMAGE_CACHE.get(path.resolve(), digest) is None
    assert path.read_bytes() == raw


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | BaseException],
        *,
        static_models: dict[str, ModelInfo] | None = None,
    ) -> None:
        self.steps: list[list[Delta] | BaseException] = list(steps)
        self.static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise NotImplementedError

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request.model_copy(deep=True))
        if not self.steps:
            raise AssertionError("没有更多测试剧本")
        item: list[Delta] | BaseException = self.steps.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield from item

    def list_models(self) -> list[ModelInfo]:
        return []

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        if model_id in self.static_models:
            return self.static_models[model_id].model_copy(deep=True)
        return super().get_model_info(model_id)

    def write_log(self, text: str) -> None:
        return


def test_agent_tool_registration_and_tool_directory_layout(tmp_path: Path) -> None:
    assert AgentTool.__module__ == "vnag.agent"
    assert canonical_default_profile is default_profile
    assert canonical_default_profile is agent_default_profile

    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")
    assert all(not name.startswith("agent_") for name in mgr.tools)
    assert "read_image" in mgr.tools
    assert mgr.tools["read_image"].concurrency_safe is True

    # 中文 Profile 使用显式的 ASCII 角色 ID。
    gw: _ScriptedGateway = _ScriptedGateway(
        steps=[
            [Delta(id="direct", content="直接执行", finish_reason=FinishReason.STOP)],
            [Delta(id="registered", content="子代理答复", finish_reason=FinishReason.STOP)],
        ],
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    sub_profile: Profile = Profile(name="子助手", prompt="你是子助手", tools=[])
    with pytest.raises(ValueError, match="ASCII"):
        AgentTool(engine, sub_profile, model="mock-model")
    assert not engine.has_tool("agent_子助手")

    sub_tool = AgentTool(engine, sub_profile, model="mock-model", name="helper")
    assert sub_tool.run("检查") == "直接执行"
    engine.register_tool(sub_tool)
    engine.register_tool(sub_tool)
    with pytest.raises(ValueError, match="工具名称冲突"):
        engine.register_tool(AgentTool(engine, sub_profile, model="mock-model", name="helper"))

    local_tool = engine.get_local_tool(sub_tool.name)
    assert isinstance(local_tool, LocalTool) and local_tool is sub_tool
    assert engine.get_local_schemas()[sub_tool.name] == sub_tool.get_schema()
    assert "子助手" in local_tool.description
    assert not engine.is_tool_concurrency_safe(sub_tool.name)
    local_tool.concurrency_safe = True
    assert not engine.is_tool_concurrency_safe(sub_tool.name)

    result: ToolResult = engine.execute_tool(
        ToolCall(id="c1", name="agent_helper", arguments={"task": "检查"})
    )
    assert result.is_error is False
    assert result.content == "子代理答复"
    assert result.attachments == []
    assert engine.list_session_metas() == []
    engine.close()

    # vnag/tools/ 顶层包含 6 个默认工具模块、可选历史工厂与 __init__.py，仅工具内部使用的辅助模块放在 tools/helpers/
    core_dir: Path = _REPO_ROOT / "vnag"
    tools_py_files: set[str] = {p.name for p in (core_dir / "tools").glob("*.py")}
    assert tools_py_files == {
        "__init__.py",
        "file_tools.py",
        "terminal_tools.py",
        "web_tools.py",
        "todo_tools.py",
        "interaction_tools.py",
        "subagent_tools.py",
        "history_tools.py",
    }
    helper_py_files: set[str] = {p.name for p in (core_dir / "tools" / "helpers").glob("*.py")}
    assert helper_py_files == {
        "__init__.py",
        "file_patch.py",
        "file_search.py",
        "web_search.py",
    }

    assert (core_dir / "agent.py").is_file()


def test_tool_result_attachments_legacy_json_roundtrip_spill_and_data_url_rejection(
    tmp_path: Path,
) -> None:
    # 1. 旧版 JSON Session（无 ToolResult.attachments 与无 Attachment.sha256 键）100% 兼容反序列化
    legacy_payload: dict[str, Any] = {
        "id": "legacy-s1",
        "profile": "助手",
        "name": "旧会话",
        "messages": [
            {"role": "system", "content": "系统"},
            {
                "role": "user",
                "content": "查一下",
                "attachments": [
                    {"kind": "image", "name": "old.png", "mime": "image/png", "path": "/tmp/old.png"}
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "tc-1", "name": "demo", "arguments": {}}],
            },
            {
                "role": "user",
                "tool_results": [
                    {"id": "tc-1", "name": "demo", "content": "ok", "is_error": False}
                ],
            },
        ],
    }
    legacy_session: Session = Session.model_validate_json(json.dumps(legacy_payload))
    assert legacy_session.messages[1].attachments[0].sha256 == ""
    assert legacy_session.messages[3].tool_results[0].attachments == []

    # 2. 携带 Attachment 的 ToolResult 往返序列化仅存路径引用、不写入 base64
    img_path: Path = (tmp_path / "pic.png").resolve()
    img_path.write_bytes(_make_png(8, 6))
    att: Attachment = Attachment(
        kind=AttachmentKind.IMAGE,
        name="pic.png",
        mime="image/png",
        path=str(img_path),
    )
    tr: ToolResult = ToolResult(id="tc-2", name=IMAGE_READ_TOOL, content="ok", attachments=[att])
    dumped: str = tr.model_dump_json()
    assert str(img_path).replace("\\", "\\\\") in dumped or str(img_path) in dumped
    assert "iVBOR" not in dumped
    restored: ToolResult = ToolResult.model_validate_json(dumped)
    assert restored == tr

    # 3. LocalTool / Engine 透传 ToolOutput，Spill 仅溢写文本并保留 attachments
    @tool(name="big_with_image", concurrency_safe=True)
    def _big_with_image() -> ToolOutput:
        return ToolOutput(content="X" * 70_000, attachments=[att])

    @tool(name="plain_text", concurrency_safe=True)
    def _plain_text() -> str:
        return "plain-ok"

    @tool(name="inline_data_url", concurrency_safe=True)
    def _inline_data_url() -> ToolOutput:
        return ToolOutput(
            content="inline",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    name="inline.png",
                    mime="image/png",
                    url="data:image/png;base64,iVBORw0KGgo=",
                )
            ],
        )

    @tool(name="empty_source_att", concurrency_safe=True)
    def _empty_source_att() -> ToolOutput:
        return ToolOutput(content="bad", attachments=[Attachment(kind=AttachmentKind.IMAGE)])

    @tool(name="both_source_att", concurrency_safe=True)
    def _both_source_att() -> ToolOutput:
        return ToolOutput(
            content="bad",
            attachments=[
                Attachment(
                    kind=AttachmentKind.IMAGE,
                    path=str(img_path),
                    url="https://example.com/a.png",
                )
            ],
        )

    direct_out: str | ToolOutput = _big_with_image.execute({})
    assert isinstance(direct_out, ToolOutput)
    assert direct_out.attachments == [att]
    assert _plain_text.execute({}) == "plain-ok"

    # 4. 公开 ToolOutput 边界硬拒绝内联 data: URL 及缺失/双设来源，防止 base64 进入 Session 与日志
    with pytest.raises(ToolError, match="禁止内联 data: URL"):
        _inline_data_url.execute({})
    with pytest.raises(ToolError, match="必须且仅能设置 path 或 url 之一"):
        _empty_source_att.execute({})
    with pytest.raises(ToolError, match="必须且仅能设置 path 或 url 之一"):
        _both_source_att.execute({})

    gw: _ScriptedGateway = _ScriptedGateway(steps=[])
    spill_dir: Path = (tmp_path / "home" / "spill" / "s1").resolve()
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    for custom_tool in (_big_with_image, _plain_text, _inline_data_url, _empty_source_att, _both_source_att):
        engine.register_tool(custom_tool)

    spilled_res: ToolResult = engine.execute_tool(
        ToolCall(id="c-big", name=_big_with_image.name, arguments={}),
        spill_dir=spill_dir,
    )
    assert spilled_res.is_error is False
    assert "Omitted" in spilled_res.content
    assert spilled_res.attachments == [att]

    plain_res: ToolResult = engine.execute_tool(
        ToolCall(id="c-plain", name=_plain_text.name, arguments={}),
        spill_dir=spill_dir,
    )
    assert plain_res.content == "plain-ok"
    assert plain_res.attachments == []

    for bad_tool in (_inline_data_url, _empty_source_att, _both_source_att):
        bad_res: ToolResult = engine.execute_tool(
            ToolCall(id="c-bad", name=bad_tool.name, arguments={}),
            spill_dir=spill_dir,
        )
        assert bad_res.is_error is True
        assert bad_res.attachments == []
        assert "iVBORw0KGgo" not in bad_res.content


def test_read_image_checks_declared_format_only_on_initial_read(tmp_path: Path) -> None:
    raw = _make_png(5, 7)
    wrong = tmp_path / "wrong.JPG"
    wrong.write_bytes(raw)
    policy = PathPolicy(cwd=tmp_path)
    for name in (wrong.name, "wrong.JPG/", "wrong.JPG/."):
        with pytest.raises(ToolError, match=r"the \.jpg extension declares image/jpeg.*rename the file"):
            _image.read_image(name, policy)
    with pytest.raises(ToolError, match=r"the \.bmp extension does not declare a supported image format"):
        _image.read_image("missing.bmp", policy)
    if os.name == "nt":
        with pytest.raises(PathAccessError):
            _image.read_image("foo.", policy)
    else:
        with pytest.raises(ToolError, match=r"the \. extension does not declare a supported image format"):
            _image.read_image("foo.", policy)

    # 旧会话已经记录的附件仍按内容摘要回放。
    attachment = Attachment(
        kind=AttachmentKind.IMAGE, name=wrong.name, path=str(wrong),
        mime="image/png", sha256=hashlib.sha256(raw).hexdigest(),
    )
    snapshot = _image.resolve_tool_image_bytes(attachment, policy=policy)
    assert snapshot is not None and snapshot.data == raw


def test_read_image_explains_unrecognized_and_broken_images(tmp_path: Path) -> None:
    policy = PathPolicy(cwd=tmp_path)
    unsupported = {
        "empty": b"",
        "notes": b"plain text",
        "partial_png": b"\x89PN",
        "partial_jpeg": b"\xff\xd8",
        "invalid_gif_version": b"GIF90a",
        "not_webp": b"RIFF\0\0\0\0WAVE",
        "partial_riff": b"RIFF\0\0\0",
    }
    for name, data in unsupported.items():
        (tmp_path / name).write_bytes(data)
    corrupt = {
        "broken": _make_png(1, 1)[:16],
        "broken_jpeg": b"\xff\xd8\xff\xe0",
        "broken_gif87": b"GIF87a...",
        "broken_gif89": b"GIF89a...",
        "broken_webp": b"RIFF\0\0\0\0WEBPVP8 ",
        "empty.png": b"",
    }
    for name, data in corrupt.items():
        (tmp_path / name).write_bytes(data)
    with use_path_policy(policy):
        for name in unsupported:
            with pytest.raises(ToolError, match="the file content is not a supported image format"):
                file_tools.read_image_tool.execute({"file_path": name})
        for name in corrupt:
            with pytest.raises(ToolError, match="do not decode as a supported PNG/JPEG/WebP/GIF image"):
                file_tools.read_image_tool.execute({"file_path": name})
        with pytest.raises(ToolError, match=r"the \.txt extension does not declare a supported image format"):
            file_tools.read_image_tool.execute({"file_path": "notes.txt"})
        if os.name != "nt":
            with pytest.raises(ToolError, match=r"the \. extension does not declare a supported image format"):
                file_tools.read_image_tool.execute({"file_path": "foo."})


def test_read_image_rejects_complete_headers_with_damaged_payloads(tmp_path: Path) -> None:
    png = _make_png(3, 2)
    bad_crc = bytearray(png)
    bad_crc[-16] ^= 0xFF
    cases = {
        "truncated.png": png[:50],
        "broken": png[:50],
        "missing_data_crc.png": png[:-13],
        "bad_crc.png": bytes(bad_crc),
        # CRC 正确但像素无法解码，仅验证容器完整性会放过此文件。
        "invalid_pixels.png": png[:33] + _png_chunk(b"IDAT", b"damage") + _png_chunk(b"IEND", b""),
        "truncated.jpg": _encode_raster("JPEG", 8, 6)[:-6],
        "truncated.gif": _encode_raster("GIF", 6, 4)[:-6],
        "header.webp": _make_webp_vp8(7, 5),
        "header.gif": _make_gif(6, 4),
        "header.jpg": _make_jpeg(8, 6),
    }
    policy = PathPolicy(cwd=tmp_path)
    for name, payload in cases.items():
        path = tmp_path / name
        path.write_bytes(payload)
        # 这些文件都能读取尺寸，历史附件仍按原规则检查文件头。
        assert _image.load_tool_image_bytes(name, policy=policy)[1] == payload
        with pytest.raises(ToolError) as failure:
            _image.read_image(name, policy)
        assert str(failure.value) == (
            f'cannot read "{path}": the bytes do not decode as a supported PNG/JPEG/WebP/GIF image; '
            "the file may be truncated or corrupt"
        )
        _assert_image_not_cached(path, payload)


def test_read_image_accepts_complete_pixels_without_png_end_marker(tmp_path: Path) -> None:
    # 最后的 IEND 不承载像素，完整的 IDAT 数据仍可解码。
    png = _make_png(3, 2)
    for suffix_size in (1, 12):
        payload = png[:-suffix_size]
        path = tmp_path / f"pixels-{suffix_size}.png"
        path.write_bytes(payload)
        output = _image.read_image(path.name, PathPolicy(tmp_path))
        assert "3x2 px" in output.content
        assert output.attachments[0].sha256 == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(("size", "diagnostic"), [
    ((65_536, 1), "65535px limit"),
    ((1, 65_536), "65535px limit"),
    ((8_000, 8_001), "64000000-pixel"),
    ((65_536, 1_000), "64000000-pixel"),
])
def test_read_image_enforces_pixel_limits_before_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], diagnostic: str,
) -> None:
    path = tmp_path / "over.png"
    payload = _png_with_ihdr(*size)
    path.write_bytes(payload)
    decoder = Mock(side_effect=AssertionError("超限文件不应打开解码器"))
    monkeypatch.setattr(Image, "open", decoder)
    with pytest.raises(ToolError, match=diagnostic) as failure:
        _image.read_image(path.name, PathPolicy(tmp_path))
    assert "downscale the image and read the smaller copy" in str(failure.value)
    decoder.assert_not_called()
    _assert_image_not_cached(path, payload)


def test_read_image_accepts_exact_dimensions_and_pixel_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = PathPolicy(tmp_path)
    (tmp_path / "wide.png").write_bytes(_make_png(65_535, 1))
    assert "65535x1 px" in _image.read_image("wide.png", policy).content

    # 用小图验证像素数恰好达标，避免在单测中分配六千四百万像素。
    (tmp_path / "tiny.png").write_bytes(_make_png(3, 2))
    monkeypatch.setattr(_image, "IMAGE_MAX_PIXELS", 6)
    assert "3x2 px" in _image.read_image("tiny.png", policy).content
    monkeypatch.setattr(_image, "IMAGE_MAX_PIXELS", 5)
    with pytest.raises(ToolError, match="5-pixel"):
        _image.read_image("tiny.png", policy)


def test_read_image_checks_expanded_gif_canvas_before_loading_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GIF 首帧可使解码器扩大逻辑画布，文件头声明的 1×1 无法代表实际开销。
    gif = _encode_raster("GIF", 3, 2)
    data = gif[:6] + struct.pack("<HH", 1, 1) + gif[10:]
    path = tmp_path / "canvas.gif"
    path.write_bytes(data)
    policy = PathPolicy(tmp_path)
    assert _image.inspect_image_bytes(data) == ("image/gif", 1, 1)
    with monkeypatch.context() as guard:
        guard.setattr(_image, "IMAGE_MAX_PIXELS", 5)
        load = Mock(side_effect=AssertionError("实际画布超限时不应加载像素"))
        guard.setattr(GifImagePlugin.GifImageFile, "load", load)
        with pytest.raises(ToolError, match="5-pixel"):
            _image.read_image(path.name, policy)
        load.assert_not_called()
        _assert_image_not_cached(path, data)

    assert "3x2 px" in _image.read_image(path.name, policy).content


def test_read_image_replays_gif_header_dimensions_with_and_without_cache(tmp_path: Path) -> None:
    policy = PathPolicy(tmp_path)
    gif = _encode_raster("GIF", 8001, 1)
    data = gif[:6] + struct.pack("<HH", 1, 1) + gif[10:]
    path = tmp_path / "wide.gif"
    path.write_bytes(data)
    result = _image.read_image(path.name, policy)
    assert "8001x1 px" in result.content
    [attachment] = result.attachments

    # 回放沿用文件头尺寸，网关的单边限制不应受快照是否还在缓存影响。
    path.unlink()
    cached = _image.resolve_tool_image_bytes(attachment, policy=policy, max_dimension=8000)
    assert cached is not None and (cached.width, cached.height) == (1, 1)

    path.write_bytes(data)
    _image._TOOL_IMAGE_CACHE.clear()
    assert _image.resolve_tool_image_bytes(attachment, policy=policy, max_dimension=8000) == cached


def test_extensionless_image_size_limit_precedes_format_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _make_png(1, 1)
    (tmp_path / "photo").write_bytes(data)

    def unexpected_inspection(raw: bytes) -> tuple[str, int, int]:
        pytest.fail("超限图片不应进入格式识别")

    monkeypatch.setattr(_image, "inspect_image_bytes", unexpected_inspection)
    with pytest.raises(ToolError, match=f"{len(data)} bytes exceeds the {len(data) - 1}-byte limit"):
        _image.read_image("photo", PathPolicy(cwd=tmp_path), max_bytes=len(data) - 1)


def test_read_image_requires_file_path_for_new_calls(tmp_path: Path) -> None:
    tool = file_tools.read_image_tool
    assert tool.get_schema().parameters == {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Path to the image file, resolved by the filesystem backend."},
        },
        "required": ["file_path"],
    }
    (tmp_path / "photo.png").write_bytes(_make_png(2, 3))
    with use_path_policy(PathPolicy(cwd=tmp_path)):
        with pytest.raises(ToolError) as failure:
            tool.execute({"path": "photo.png"})
        assert str(failure.value) == 'Error: invalid arguments: missing required property "file_path"'
        assert tool.execute({"file_path": "photo.png"}) == file_tools.read_image(file_path="photo.png")


def test_registered_read_image_reports_missing_and_nonregular_targets(tmp_path: Path) -> None:
    directory = tmp_path / "folder.png"
    directory.mkdir()
    missing = tmp_path / "missing.png"
    gateway = _ScriptedGateway(steps=[])
    policy = PathPolicy(cwd=tmp_path, home_dir=tmp_path / "home")
    engine = AgentEngine(gateway, home_dir=tmp_path / "home", path_policy=policy)
    try:
        engine.init()
        for target, reason in ((missing, "not found"), (directory, "not a regular file")):
            result = engine.execute_tool(ToolCall(id=target.name, name=IMAGE_READ_TOOL, arguments={"file_path": target.name}))
            assert result.is_error and result.attachments == []
            assert result.content == f'Error: cannot read "{target}": {reason}'
    finally:
        engine.close()


@pytest.mark.parametrize("name", ["avatar", ".hidden", "\u0085"])
def test_registered_read_image_sniffs_extensionless_paths(tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    data = _make_png(1, 1)
    target.write_bytes(data)
    with use_path_policy(PathPolicy(cwd=tmp_path)):
        result = file_tools.read_image_tool.execute({"file_path": name})
    assert isinstance(result, ToolOutput)
    assert result.content == (
        f"<path>{target}</path>\n<type>image</type>\n<content>\n"
        f"image/png image, 1x1 px, {len(data)} bytes\n</content>"
    )
    image, = result.attachments
    assert image.name == name and image.mime == "image/png" and image.path == str(target)
    assert image.sha256 == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("name", ["   ", "\ufeff", " \t\ufeff"])
def test_registered_read_image_rejects_blank_path(tmp_path: Path, name: str) -> None:
    with use_path_policy(PathPolicy(cwd=tmp_path)), pytest.raises(
        ToolError, match=r"^Error: invalid arguments: file_path must be a non-empty string$",
    ):
        file_tools.read_image_tool.execute({"file_path": name})


def test_builtin_gateways_declare_whether_tool_images_are_supported() -> None:
    assert BaseGateway.supports_tool_images is True
    assert OpenaiGateway.supports_tool_images is True
    for gateway_cls in (
        CompletionGateway,
        DeepseekGateway,
        OpenrouterGateway,
        BailianGateway,
        MinimaxGateway,
        MoonshotGateway,
        VolcengineGateway,
        ZhipuGateway,
    ):
        assert gateway_cls.supports_tool_images is False


@pytest.mark.parametrize(
    ("gateway_name", "sdk"),
    [("Completion", "openai"), ("Gemini", "google.genai"), ("Ollama", "ollama")],
)
def test_session_read_image_checks_bound_gateway_before_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_name: str, sdk: str,
) -> None:
    pytest.importorskip(sdk)
    gateway = get_gateway_class(gateway_name)()
    assert gateway.default_name == gateway_name and not gateway.supports_tool_images
    profile = build_coding_profile(tmp_path, include_image_read=True)
    with closing(AgentEngine(_ScriptedGateway(steps=[]), home_dir=tmp_path / "home")) as engine:
        engine.init()
        engine.add_gateway("text", gateway)
        read = Mock(side_effect=AssertionError("不应进入图片读取"))
        monkeypatch.setattr(_image, "read_image", read)
        with closing(engine.create_agent(profile, save=False, gateway_name="text")) as agent:
            missing = agent._execute_tool(
                ToolCall(id="miss", name=IMAGE_READ_TOOL, arguments={"file_path": "missing.png"}),
            )
            assert missing.is_error and not missing.attachments
            assert missing.content == (
                'Error: cannot read "missing.png" as an image: gateway "text" does not support tool image results'
            )

            blank = agent._execute_tool(ToolCall(id="blank", name=IMAGE_READ_TOOL, arguments={"file_path": "   "}))
            assert blank.is_error and not blank.attachments
            assert blank.content == "Error: invalid arguments: file_path must be a non-empty string"
            read.assert_not_called()


def test_read_image_allows_supported_route_and_direct_calls(tmp_path: Path) -> None:
    (tmp_path / "receipt.png").write_bytes(_make_png(2, 2))
    policy = PathPolicy(tmp_path)
    call = ToolCall(id="direct", name=IMAGE_READ_TOOL, arguments={"file_path": "receipt.png"})
    profile = build_coding_profile(tmp_path, include_image_read=True)
    with closing(AgentEngine(CompletionGateway(), home_dir=tmp_path / "home", path_policy=policy)) as engine:
        engine.init()
        direct = engine.execute_tool(call)
        assert not direct.is_error and len(direct.attachments) == 1
        with use_path_policy(policy):
            assert len(file_tools.read_image(file_path="receipt.png").attachments) == 1

        engine.add_gateway("visual", OpenaiGateway())
        with closing(engine.create_agent(profile, save=False, gateway_name="visual")) as agent:
            accepted = agent._execute_tool(call)
            assert not accepted.is_error and len(accepted.attachments) == 1

        def custom_read(file_path: str) -> ToolOutput:
            return ToolOutput(content=f"custom:{file_path}")

        engine._local_manager.register_tool(
            LocalTool(custom_read, name=IMAGE_READ_TOOL, description="custom", read_only=True), overwrite=True,
        )
        with closing(engine.create_agent(profile, save=False)) as agent:
            custom = agent._execute_tool(call)
            assert not custom.is_error and custom.content == "custom:receipt.png" and not custom.attachments


def test_registered_text_read_rejects_png_and_reads_utf8(tmp_path: Path) -> None:
    (tmp_path / "red.png").write_bytes(_make_png(1, 1))
    (tmp_path / "note.txt").write_bytes(b"hello\nworld")
    policy = PathPolicy(cwd=tmp_path)
    with use_path_policy(policy):
        with pytest.raises(ToolError, match="binary file"):
            file_tools.read_tool.execute({"file_path": "red.png"})
        result = file_tools.read_tool.execute({"file_path": "note.txt"})
        assert "<type>file</type>\n<content>\n1: hello\n2: world" in result


def test_read_image_formats_validation_errors_and_security_boundaries(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    ws.mkdir()
    outside.mkdir()
    (ws / "subdir").mkdir()
    (ws / ".vnag").mkdir()

    samples: dict[str, tuple[bytes, str, str]] = {
        "a.png": (_make_png(16, 12), "image/png", "16x12"),
        "upper.PNG": (_make_png(5, 7), "image/png", "5x7"),
        "no_extension": (_make_png(5, 7), "image/png", "5x7"),
        ".hidden": (_make_png(5, 7), "image/png", "5x7"),
        "b.jpg": (_encode_raster("JPEG", 32, 24), "image/jpeg", "32x24"),
        "b_prog.jpeg": (_encode_raster("JPEG", 48, 36, progressive=True), "image/jpeg", "48x36"),
        "c87.gif": (_encode_raster("GIF", 10, 20), "image/gif", "10x20"),
        "c89.gif": (_encode_raster("GIF", 14, 18, transparency=0), "image/gif", "14x18"),
        "d_vp8.webp": (_encode_raster("WEBP", 40, 30), "image/webp", "40x30"),
        "d_vp8l.webp": (_encode_raster("WEBP", 64, 48, lossless=True), "image/webp", "64x48"),
        "d_vp8x.webp": (_encode_raster("WEBP", 120, 90, color=(16, 32, 48, 128)), "image/webp", "120x90"),
    }
    assert samples["c87.gif"][0].startswith(b"GIF87a") and samples["c89.gif"][0].startswith(b"GIF89a")
    assert [samples[name][0][12:16] for name in ("d_vp8.webp", "d_vp8l.webp", "d_vp8x.webp")] == [
        b"VP8 ", b"VP8L", b"VP8X",
    ]
    for fname, (payload, _, _) in samples.items():
        (ws / fname).write_bytes(payload)

    (ws / "actually_png.jpg").write_bytes(_make_png(5, 7))

    # 精确字节上限边界：恰好 IMAGE_MAX_BYTES 应通过，IMAGE_MAX_BYTES + 1 应拒绝
    base_png: bytes = _make_png(8, 8)
    exact_pad_len: int = _image.IMAGE_MAX_BYTES - len(base_png)
    (ws / "exact_limit.png").write_bytes(base_png + (b"\x00" * exact_pad_len))
    (ws / "over_limit.png").write_bytes(base_png + (b"\x00" * (exact_pad_len + 1)))

    # 伪造扩展名非图片、未知格式、不完整/截断/损坏文件头
    (ws / "fake.png").write_text("not an image", encoding="utf-8")
    (ws / "fake.jpg").write_bytes(b"%PDF-1.4\nhello")
    (ws / "empty.png").write_bytes(b"")
    (ws / "bad_png.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4)
    (ws / "trunc_png_24b.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" + struct.pack(">II", 2, 3)
    )
    (ws / "bad_crc_png.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
        + struct.pack(">IIBBBBB", 2, 3, 8, 2, 0, 0, 0)
        + b"\x00\x00\x00\x00"
    )
    (ws / "zero_png.png").write_bytes(_make_png(0, 10))
    (ws / "bad_jpg.jpg").write_bytes(b"\xff\xd8\xff\xe0\x00\x04\x00\x00\xff\xd9")
    (ws / "trunc_jpg_11b.jpg").write_bytes(b"\xff\xd8\xff\xc0\x00\x07\x08\x00\x03\x00\x02")
    (ws / "bad_sof_comp.jpg").write_bytes(
        b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x03\x00\x02\x03\x01\x11\x00"
    )
    (ws / "bad_gif.gif").write_bytes(b"GIF89a\x00\x00")
    (ws / "trunc_gif_10b.gif").write_bytes(b"GIF89a" + struct.pack("<HH", 2, 3))
    (ws / "bad_webp.webp").write_bytes(b"RIFF\x10\x00\x00\x00WEBPBAD!\x00\x00\x00\x00")
    (ws / "zero_len_webp.webp").write_bytes(
        b"RIFF\x00\x00\x00\x00WEBPVP8X\x00\x00\x00\x00" + (b"\x00" * 10)
    )
    (ws / "bmp_unsupported.bmp").write_bytes(b"BM" + b"\x00" * 30)

    # 安全边界样本：越界文件、越界符号链接、connect_*.json、.vnag 内部文件
    outside_img: Path = outside / "secret.png"
    outside_img.write_bytes(_make_png(8, 8))
    (ws / "connect_openai.json").write_bytes(_make_png(8, 8))
    (ws / ".vnag" / "hidden.png").write_bytes(_make_png(8, 8))
    escape_link: Path = ws / "escape.png"
    symlink_supported: bool = True
    try:
        os.symlink(outside_img, escape_link)
    except OSError:
        symlink_supported = False

    policy: PathPolicy = PathPolicy(cwd=ws)
    with use_path_policy(policy):
        for fname, (payload, expected_mime, expected_dim) in samples.items():
            out = file_tools.read_image_tool.execute({"file_path": fname})
            assert isinstance(out, ToolOutput)
            assert f"{expected_mime} image, {expected_dim} px, {len(payload)} bytes" in out.content
            assert str(ws / fname) in out.content
            assert len(out.attachments) == 1
            att: Attachment = out.attachments[0]
            assert att.kind == AttachmentKind.IMAGE
            assert att.name == fname
            assert att.mime == expected_mime
            assert att.path == str(ws / fname)
            assert att.url == ""
            assert att.sha256 == hashlib.sha256(payload).hexdigest()
            assert (ws / fname).read_bytes() == payload
            cached = _image._TOOL_IMAGE_CACHE.get(ws / fname, att.sha256)
            assert cached is not None and cached.data == payload

        exact_ok: ToolOutput = file_tools.read_image("exact_limit.png")
        assert exact_ok.attachments[0].mime == "image/png"
        assert f"{_image.IMAGE_MAX_BYTES} bytes" in exact_ok.content

        # 所有损坏、截断、伪造、空文件、不支持格式、超大文件、目录、缺失文件均抛 ToolError
        for bad_name in (
            "fake.png",
            "fake.jpg",
            "empty.png",
            "bad_png.png",
            "trunc_png_24b.png",
            "bad_crc_png.png",
            "zero_png.png",
            "bad_jpg.jpg",
            "trunc_jpg_11b.jpg",
            "bad_sof_comp.jpg",
            "bad_gif.gif",
            "trunc_gif_10b.gif",
            "bad_webp.webp",
            "zero_len_webp.webp",
            "bmp_unsupported.bmp",
            "over_limit.png",
            "subdir",
            "missing.png",
        ):
            with pytest.raises(ToolError):
                file_tools.read_image(bad_name)

        # PathPolicy 硬拒绝越界、凭据文件、运行目录与越界符号链接
        for blocked in (
            str(outside_img),
            "../outside/secret.png",
            "connect_openai.json",
            ".vnag/hidden.png",
        ):
            with pytest.raises(PathAccessError):
                file_tools.read_image(blocked)

        if symlink_supported:
            with pytest.raises(PathAccessError):
                file_tools.read_image(str(escape_link))

    # 通过 AgentEngine 执行时，越界与损坏文件统一收口为 is_error=True 且无附件
    gw: _ScriptedGateway = _ScriptedGateway(steps=[])
    engine: AgentEngine = AgentEngine(
        gw,
        home_dir=tmp_path / "home",
        path_policy=PathPolicy(cwd=ws, home_dir=tmp_path / "home"),
    )
    engine.init()
    try:
        for bad_target, reason in (
            ("fake.png", "the bytes do not decode as a supported PNG/JPEG/WebP/GIF image"),
            ("actually_png.jpg", "the .jpg extension declares image/jpeg"),
            ("over_limit.png", f"{_image.IMAGE_MAX_BYTES + 1} bytes exceeds the {_image.IMAGE_MAX_BYTES}-byte limit"),
            ("connect_openai.json", "禁止访问凭据配置文件"),
            (str(outside_img), "读取路径越界"),
        ):
            err_res = engine.execute_tool(
                ToolCall(id="e1", name=IMAGE_READ_TOOL, arguments={"file_path": bad_target})
            )
            assert err_res.is_error and not err_res.attachments
            assert reason in err_res.content
    finally:
        engine.close()


def test_read_image_concurrent_batch_overlaps_and_preserves_request_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    names: list[str] = ["img_0.png", "img_1.jpg", "img_2.gif", "img_3.webp"]
    (ws / names[0]).write_bytes(_make_png(11, 12))
    (ws / names[1]).write_bytes(_encode_raster("JPEG", 21, 22))
    (ws / names[2]).write_bytes(_encode_raster("GIF", 31, 32))
    (ws / names[3]).write_bytes(_encode_raster("WEBP", 41, 42, lossless=True))

    # 使用有界 Barrier 证明 img_0 与 img_1 真实并发重叠，而非退化为串行执行
    barrier: threading.Barrier = threading.Barrier(2, timeout=2.0)
    state_lock: threading.Lock = threading.Lock()
    active_count: int = 0
    max_active: int = 0
    orig_read_image = _image.read_image

    def _wrapped_read_image(
        file_path: str,
        policy: PathPolicy,
        *,
        max_bytes: int = _image.IMAGE_MAX_BYTES,
    ) -> ToolOutput:
        nonlocal active_count, max_active
        with state_lock:
            active_count += 1
            max_active = max(max_active, active_count)
        try:
            if file_path in {"img_0.png", "img_1.jpg"}:
                barrier.wait()
            return orig_read_image(file_path, policy, max_bytes=max_bytes)
        finally:
            with state_lock:
                active_count -= 1

    monkeypatch.setattr(_image, "read_image", _wrapped_read_image)

    gw: _ScriptedGateway = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="step-1",
                    tool_calls=[
                        ToolCall(id=f"call-{i}", name=IMAGE_READ_TOOL, arguments={"file_path": name})
                        for i, name in enumerate(names)
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="step-2", content="已对比 4 张图", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(
        gw,
        home_dir=tmp_path / "home",
        path_policy=PathPolicy(cwd=ws, home_dir=tmp_path / "home"),
    )
    engine.init()
    profile: Profile = build_coding_profile(ws, include_image_read=True)
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    try:
        resp: Response = agent.invoke("并行查看四张图")
    finally:
        agent.close()

    assert max_active >= 2
    assert resp.content == "已对比 4 张图"
    assert len(gw.requests) == 2
    results: list[ToolResult] = gw.requests[1].messages[-1].tool_results
    assert [r.id for r in results] == [f"call-{i}" for i in range(4)]
    assert [r.attachments[0].name for r in results] == names
    assert [r.attachments[0].mime for r in results] == [
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
    ]


class _EmptyStream:
    def __enter__(self) -> "_EmptyStream":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __iter__(self) -> Generator[Any]:
        return iter(())

    def close(self) -> None:
        return None


def _verify_gateway_post_read_tampering(
    *,
    kind: str,
    gw: BaseGateway,
    sdk_calls: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / f"ws_{kind}").resolve()
    outside: Path = (tmp_path / f"outside_{kind}").resolve()
    ws.mkdir()
    outside.mkdir()

    orig_bytes: bytes = _make_png(12, 10)
    orig_b64: str = base64.b64encode(orig_bytes).decode("ascii")
    chart: Path = ws / "chart.png"
    chart.write_bytes(orig_bytes)
    outside_bytes: bytes = _make_png(6, 6)
    outside_b64: str = base64.b64encode(outside_bytes).decode("ascii")
    outside_secret: Path = outside / "secret.png"
    outside_secret.write_bytes(outside_bytes)

    policy: PathPolicy = PathPolicy(cwd=ws, home_dir=tmp_path / f"home_{kind}")
    with use_path_policy(policy):
        out: ToolOutput = file_tools.read_image("chart.png")

    req: Request = Request(
        model="gpt-4o",
        max_tokens=512,
        messages=[
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(
                        id="c-img",
                        name=IMAGE_READ_TOOL,
                        content=out.content,
                        attachments=out.attachments,
                    )
                ],
            )
        ],
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / f"home_{kind}", path_policy=policy)

    # 阶段 1：缓存命中时，原地篡改为纯文本或超大文件仍重放原不可变快照（绝不发送篡改内容）
    chart.write_text("plaintext masquerading as png", encoding="utf-8")
    sdk_calls.clear()
    list(engine.stream(req))
    assert len(sdk_calls) == 1
    assert orig_b64 in json.dumps(sdk_calls[0])
    assert "plaintext masquerading" not in json.dumps(sdk_calls[0])

    chart.write_bytes(_make_png(8, 8) + (b"\x00" * _image.IMAGE_MAX_BYTES))
    sdk_calls.clear()
    list(engine.stream(req))
    assert len(sdk_calls) == 1
    assert orig_b64 in json.dumps(sdk_calls[0])

    # 替换为指向工作区外的符号链接：PathPolicy 先于缓存拦截，绝不泄露越界文件且优雅降级不崩会话
    chart.unlink()
    try:
        os.symlink(outside_secret, chart)
    except OSError:
        chart.write_bytes(orig_bytes)
    else:
        sdk_calls.clear()
        list(engine.stream(req))
        assert len(sdk_calls) == 1
        wire_json: str = json.dumps(sdk_calls[0])
        assert outside_b64 not in wire_json
        assert orig_b64 not in wire_json
        assert _image.UNAVAILABLE_IMAGE_MARKER in wire_json
        with pytest.raises(PathAccessError):
            _image.load_tool_image_bytes(str(chart), policy=policy)
        chart.unlink()
        chart.write_bytes(orig_bytes)

    # 阶段 2：清空缓存（模拟跨进程重载或淘汰）后，篡改文本、超大文件、不同新图均优雅降级且绝不放行新载荷
    _image._TOOL_IMAGE_CACHE.clear()
    tampered_new_png: bytes = _make_png(20, 14)
    tampered_new_b64: str = base64.b64encode(tampered_new_png).decode("ascii")
    tamper_cases: tuple[tuple[bytes, type[Exception] | None], ...] = (
        (b"plaintext masquerading as png", ToolError),
        (_make_png(8, 8) + (b"\x00" * _image.IMAGE_MAX_BYTES), ToolError),
        (tampered_new_png, None),
    )
    for tampered_bytes, direct_exc in tamper_cases:
        chart.write_bytes(tampered_bytes)
        sdk_calls.clear()
        list(engine.stream(req))
        assert len(sdk_calls) == 1
        wire_json = json.dumps(sdk_calls[0])
        assert orig_b64 not in wire_json
        assert tampered_new_b64 not in wire_json
        assert _image.UNAVAILABLE_IMAGE_MARKER in wire_json
        if kind == "openai":
            out_val: Any = sdk_calls[0]["input"][0]["output"]
            assert isinstance(out_val, str)
            assert _image.UNAVAILABLE_IMAGE_MARKER in out_val
        else:
            tr_val: Any = sdk_calls[0]["messages"][0]["content"][0]["content"]
            assert isinstance(tr_val, str)
            assert _image.UNAVAILABLE_IMAGE_MARKER in tr_val
        if direct_exc is not None:
            with pytest.raises(direct_exc):
                _image.load_tool_image_bytes(str(chart), policy=policy)


def test_gateway_outbound_revalidation_blocks_post_read_file_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_calls: list[dict[str, Any]] = []
    oai_gw: OpenaiGateway = OpenaiGateway()
    monkeypatch.setattr(
        oai_gw,
        "client",
        SimpleNamespace(
            responses=SimpleNamespace(
                create=lambda **kw: (sdk_calls.append(kw), _EmptyStream())[1]
            )
        ),
    )
    _verify_gateway_post_read_tampering(
        kind="openai",
        gw=oai_gw,
        sdk_calls=sdk_calls,
        tmp_path=tmp_path,
    )


def test_anthropic_gateway_outbound_revalidation_blocks_post_read_file_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    sdk_calls: list[dict[str, Any]] = []
    anth_gw: AnthropicGateway = AnthropicGateway()
    monkeypatch.setattr(
        anth_gw,
        "client",
        SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kw: (sdk_calls.append(kw), _EmptyStream())[1]
            )
        ),
    )
    _verify_gateway_post_read_tampering(
        kind="anthropic",
        gw=anth_gw,
        sdk_calls=sdk_calls,
        tmp_path=tmp_path,
    )


def test_compaction_pruning_strips_old_tool_images_preserves_recent_and_pairing(
    tmp_path: Path,
) -> None:
    att1: Attachment = Attachment(kind=AttachmentKind.IMAGE, name="old1.png", mime="image/png", path="/tmp/old1.png")
    att2: Attachment = Attachment(kind=AttachmentKind.IMAGE, name="recent2.png", mime="image/png", path="/tmp/recent2.png")
    att3: Attachment = Attachment(kind=AttachmentKind.IMAGE, name="recent3.png", mime="image/png", path="/tmp/recent3.png")

    # 1. Token 估算计入 ToolResult.attachments，剥离后 Token 估算显著下降
    msg_with_img: Message = Message(
        role=Role.USER,
        tool_results=[ToolResult(id="c1", name=IMAGE_READ_TOOL, content="已读取图片", attachments=[att1])],
    )
    pruned_msg: Message = prune_tool_results(msg_with_img, strip_attachments=True)
    assert pruned_msg.tool_results[0].attachments == []
    assert PRUNE_ATTACHMENT_MARKER in pruned_msg.tool_results[0].content
    assert "old1.png" in pruned_msg.tool_results[0].content
    assert msg_with_img.tool_results[0].attachments == [att1]
    assert (
        estimate_message_tokens(msg_with_img) - estimate_message_tokens(pruned_msg)
        >= ATTACHMENT_ESTIMATE_TOKENS - 64
    )

    # 同时超长文本 + 附件时，两项剪枝正确叠加
    huge_img_msg: Message = Message(
        role=Role.USER,
        tool_results=[
            ToolResult(
                id="c-huge",
                name="custom",
                content="H" + ("A" * (PRUNE_THRESHOLD_CHARS + 2000)) + "T",
                attachments=[att1],
            )
        ],
    )
    pruned_both: Message = prune_tool_results(huge_img_msg, prune_text=True, strip_attachments=True)
    assert PRUNE_MARKER in pruned_both.tool_results[0].content
    assert PRUNE_ATTACHMENT_MARKER in pruned_both.tool_results[0].content
    assert pruned_both.tool_results[0].attachments == []

    # 2. TaskAgent 多轮出站剪枝：剥离 Turn 1 旧图、保留 Turn 2 近期图、保留配对与 Thinking 签名且跳过滚动摘要
    thinking_blocks: list[dict[str, Any]] = [
        {"index": 0, "type": "thinking", "thinking": "看图思考", "signature": "sig-keep"}
    ]
    att_by_path: dict[str, Attachment] = {"old1.png": att1, "recent2.png": att2}
    mock_img_tool: str = "offline_read_img"

    def _read_img(path: str) -> ToolOutput:
        return ToolOutput(content=f"已读取 {path}", attachments=[att_by_path[path]])

    gw: _ScriptedGateway = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="s1",
                    thinking="看图思考",
                    reasoning=thinking_blocks,
                    tool_calls=[ToolCall(id="c1", name=mock_img_tool, arguments={"path": "old1.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s2",
                    tool_calls=[ToolCall(id="c2", name=mock_img_tool, arguments={"path": "recent2.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("This model's maximum context length is 4000 tokens"),
            [Delta(id="s3", content="溢出剪枝即完成", finish_reason=FinishReason.STOP)],
        ],
        static_models={
            "vision-win": ModelInfo(
                id="vision-win",
                provider="scripted",
                context_window=4_000,
                max_output_tokens=500,
            )
        },
    )
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.register_tool(LocalTool(_read_img, name=mock_img_tool, description="离线读图"))
    profile: Profile = Profile(
        name="视觉压缩",
        prompt="系统提示",
        tools=[mock_img_tool],
        compaction_ratio=None,
        compaction_turns=2,
    )
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("vision-win")
    try:
        deltas: list[Delta] = list(agent.stream("连续看两张图并总结"))
    finally:
        agent.close()

    # 溢出恢复仅剥离早期旧图附件，未触发滚动摘要且 history_epoch 保持 0，原签名与工具配对完整保留
    assert len(gw.requests) == 4
    assert agent.session.summary == ""
    assert agent.session.history_epoch == 0
    assert not any(d.event == DeltaEvent.WARNING for d in deltas)

    outbound: list[Message] = gw.requests[-1].messages
    assert outbound[2].reasoning == thinking_blocks
    assert outbound[2].tool_calls[0].id == "c1"
    assert outbound[3].tool_results[0].id == "c1"
    assert outbound[3].tool_results[0].attachments == []
    assert PRUNE_ATTACHMENT_MARKER in outbound[3].tool_results[0].content
    assert outbound[5].tool_results[0].id == "c2"
    assert outbound[5].tool_results[0].attachments == [att2]
    assert agent.session.messages[3].tool_results[0].attachments == [att1]

    # 3. 单轮多图（3 批顺序读图）中，select_attachment_prune_cutoff 保留最近 2 批、剥离最早 1 批
    single_turn_msgs: list[Message] = [
        Message(role=Role.SYSTEM, content="系统"),
        Message(role=Role.USER, content="连续读3张图"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="s1", name=IMAGE_READ_TOOL, arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="s1", name=IMAGE_READ_TOOL, content="1", attachments=[att1])]),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="s2", name=IMAGE_READ_TOOL, arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="s2", name=IMAGE_READ_TOOL, content="2", attachments=[att2])]),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="s3", name=IMAGE_READ_TOOL, arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="s3", name=IMAGE_READ_TOOL, content="3", attachments=[att3])]),
    ]
    cutoff: int = select_attachment_cutoff(single_turn_msgs, offset=1, keep_turns=2, keep_recent_images=2)
    assert cutoff == 5
    assert count_prunable_attachments(single_turn_msgs, 1, cutoff) == 1


def test_fork_and_delete_round_preserve_or_reset_attachment_watermarks(
    tmp_path: Path,
) -> None:
    att1: Attachment = Attachment(kind=AttachmentKind.IMAGE, name="old.png", mime="image/png", path="/tmp/old.png")
    att2: Attachment = Attachment(kind=AttachmentKind.IMAGE, name="new.png", mime="image/png", path="/tmp/new.png")

    gw: _ScriptedGateway = _ScriptedGateway(steps=[])
    engine: AgentEngine = AgentEngine(gw, home_dir=tmp_path / "home")
    profile: Profile = Profile(name="分叉水位", prompt="系统", tools=[])
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    agent.session.messages.extend([
        Message(role=Role.USER, content="T1"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c1", name=IMAGE_READ_TOOL, arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="c1", name=IMAGE_READ_TOOL, content="1", attachments=[att1])]),
        Message(role=Role.ASSISTANT, content="A1"),
        Message(role=Role.USER, content="T2"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="c2", name=IMAGE_READ_TOOL, arguments={})]),
        Message(role=Role.USER, tool_results=[ToolResult(id="c2", name=IMAGE_READ_TOOL, content="2", attachments=[att2])]),
        Message(role=Role.ASSISTANT, content="A2"),
        Message(role=Role.USER, content="T3"),
        Message(role=Role.ASSISTANT, content="A3"),
    ])
    agent._init_round()
    agent._prune_context(len(agent.session.messages), keep_turns=2, keep_recent_images=2)
    assert agent._pruned_attachments_until_index == 5

    # 1. 完整前缀 fork 继承附件剥离水位，子会话出站投影与父会话保持一致 [0, 1]
    full_fork: TaskAgent = agent.fork(save=False)
    try:
        parent_counts: list[int] = [
            len(m.tool_results[0].attachments) for m in agent._get_request_messages() if m.tool_results
        ]
        child_counts: list[int] = [
            len(m.tool_results[0].attachments) for m in full_fork._get_request_messages() if m.tool_results
        ]
        assert parent_counts == [0, 1]
        assert child_counts == [0, 1]
    finally:
        full_fork.close()

    # 2. 无摘要时的截短 fork 按 prefix_len 钳制水位
    short_fork: TaskAgent = agent.fork(message_count=5, save=False)
    try:
        assert short_fork._pruned_attachments_until_index == 5
        short_msgs: list[Message] = [m for m in short_fork._get_request_messages() if m.tool_results]
        assert short_msgs[0].tool_results[0].attachments == []
    finally:
        short_fork.close()

    # 3. 存在摘要且分叉点回退到摘要偏移之前（message_count=4 < offset=5）时，清空摘要并重置阶段一水位
    agent.session.summary = "早期摘要"
    agent.session.offset = 5
    agent._pruned_until_index = 9
    agent._pruned_attachments_until_index = 7
    pre_summary_fork: TaskAgent = agent.fork(message_count=4, save=False)
    try:
        assert pre_summary_fork.session.summary == ""
        assert pre_summary_fork.session.offset == 1
        assert pre_summary_fork._pruned_until_index == 0
        assert pre_summary_fork._pruned_attachments_until_index == 0
        pre_msgs: list[Message] = [m for m in pre_summary_fork._get_request_messages() if m.tool_results]
        assert pre_msgs[0].tool_results[0].attachments == [att1]
    finally:
        pre_summary_fork.close()

    agent.close()


def test_anthropic_gateway_tool_result_image_projection_and_thinking_coexistence(
    tmp_path: Path,
) -> None:
    pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    png_bytes: bytes = _make_png(12, 8)
    img_path: Path = tmp_path / "chart.png"
    img_path.write_bytes(png_bytes)
    expected_b64: str = base64.b64encode(png_bytes).decode("ascii")

    messages: list[Message] = [
        Message(role=Role.SYSTEM, content="系统提示"),
        Message(role=Role.USER, content="查看图表与文本"),
        Message(
            role=Role.ASSISTANT,
            content="",
            thinking="先读图和文件",
            reasoning=[
                {"index": 0, "type": "thinking", "thinking": "先读图和文件", "signature": "sig-abc"},
                {"index": 1, "type": "redacted_thinking", "data": "enc-xyz"},
            ],
            tool_calls=[
                ToolCall(id="tu-plain", name="read", arguments={"path": "a.txt"}),
                ToolCall(id="tu-img", name=IMAGE_READ_TOOL, arguments={"file_path": str(img_path)}),
            ],
        ),
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(id="tu-plain", name="read", content="hello", is_error=False),
                ToolResult(
                    id="tu-img",
                    name=IMAGE_READ_TOOL,
                    content="已读取图片: chart.png",
                    is_error=False,
                    attachments=[
                        Attachment(
                            kind=AttachmentKind.IMAGE,
                            name="chart.png",
                            mime="image/png",
                            path=str(img_path),
                        )
                    ],
                ),
            ],
        ),
    ]

    # 1. 官方 Anthropic 端点（含缓存断点与 Thinking 签名共存）
    gw: AnthropicGateway = AnthropicGateway()
    gw.enable_cache = True
    with use_path_policy(PathPolicy(cwd=tmp_path)):
        params: dict[str, Any] = gw._build_create_params(
            Request(model="claude-sonnet-4-6", messages=messages, max_tokens=1024),
            stream=True,
        )
    wire_msgs: list[dict[str, Any]] = params["messages"]
    assert wire_msgs[1]["content"][0] == {"type": "thinking", "thinking": "先读图和文件", "signature": "sig-abc"}
    assert wire_msgs[1]["content"][1] == {"type": "redacted_thinking", "data": "enc-xyz"}

    tool_blocks: list[dict[str, Any]] = wire_msgs[2]["content"]
    assert tool_blocks[0] == {
        "type": "tool_result",
        "tool_use_id": "tu-plain",
        "content": "hello",
        "is_error": False,
    }
    assert tool_blocks[1]["type"] == "tool_result"
    assert tool_blocks[1]["tool_use_id"] == "tu-img"
    assert tool_blocks[1]["is_error"] is False
    assert tool_blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert tool_blocks[1]["content"] == [
        {"type": "text", "text": "已读取图片: chart.png"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": expected_b64,
            },
        },
    ]

    # 2. DeepSeek `/anthropic` 端点（enable_cache=False）同样生成标准 base64 image 块
    ds_gw: AnthropicGateway = AnthropicGateway("DeepSeekAnthropic")
    ds_gw.base_url = "https://api.deepseek.com/anthropic"
    ds_gw.enable_cache = False
    with use_path_policy(PathPolicy(cwd=tmp_path)):
        ds_params: dict[str, Any] = ds_gw._build_create_params(
            Request(model="deepseek-chat", messages=messages, max_tokens=1024),
            stream=True,
        )
    ds_tool_block: dict[str, Any] = ds_params["messages"][2]["content"][1]
    assert "cache_control" not in ds_tool_block
    assert ds_tool_block["content"][1]["source"]["data"] == expected_b64

    # 3. 非法工具/用户附件（远程 URL、不支持的 image/bmp、非 PDF 文件、缺失文件）均显式报错
    bmp_path: Path = tmp_path / "a.bmp"
    bmp_path.write_bytes(b"BM" + b"\x00" * 30)
    txt_path: Path = tmp_path / "note.txt"
    txt_path.write_text("hello", encoding="utf-8")

    def _tr_msg(att: Attachment) -> list[Message]:
        return [Message(role=Role.USER, tool_results=[ToolResult(id="tu-bad", name="t", content="x", attachments=[att])])]

    with pytest.raises(ValueError, match="仅支持本地 path"):
        gw._convert_messages(_tr_msg(Attachment(kind=AttachmentKind.IMAGE, url="https://example.com/a.png")))
    with pytest.raises(ValueError, match="不支持的图片 MIME 类型"):
        gw._convert_messages(_tr_msg(Attachment(kind=AttachmentKind.IMAGE, path=str(bmp_path), mime="image/bmp")))
    with pytest.raises(ValueError, match="不支持的图片 MIME 类型"):
        gw._convert_messages([
            Message(role=Role.USER, content="hi", attachments=[Attachment(kind=AttachmentKind.IMAGE, path=str(bmp_path), mime="image/bmp")])
        ])
    with pytest.raises(ValueError, match="仅支持 PDF"):
        gw._convert_messages(_tr_msg(Attachment(kind=AttachmentKind.FILE, path=str(txt_path), mime="text/plain")))
    # 历史工具图片缺失时优雅降级（保留 tool_use_id 与原文本并追加占位提示），用户消息缺失仍严格报错
    _, degraded_msgs = gw._convert_messages(
        _tr_msg(Attachment(kind=AttachmentKind.IMAGE, name="missing.png", path=str(tmp_path / "missing.png"), mime="image/png"))
    )
    degraded_tr: dict[str, Any] = degraded_msgs[0]["content"][0]
    assert degraded_tr["tool_use_id"] == "tu-bad"
    assert isinstance(degraded_tr["content"], str)
    assert "x" in degraded_tr["content"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in degraded_tr["content"]
    assert "missing.png" in degraded_tr["content"]

    with pytest.raises(FileNotFoundError, match="附件文件不存在"):
        gw._convert_messages([
            Message(role=Role.USER, content="hi", attachments=[Attachment(kind=AttachmentKind.IMAGE, path=str(tmp_path / "missing.png"), mime="image/png")])
        ])


def test_openai_responses_gateway_tool_result_image_and_file_projection(tmp_path: Path) -> None:
    png_bytes: bytes = _make_png(10, 10)
    img_path: Path = tmp_path / "plot.png"
    img_path.write_bytes(png_bytes)
    expected_b64: str = base64.b64encode(png_bytes).decode("ascii")

    pdf_bytes: bytes = b"%PDF-1.4\ndemo"
    pdf_path: Path = tmp_path / "report.pdf"
    pdf_path.write_bytes(pdf_bytes)
    expected_pdf_b64: str = base64.b64encode(pdf_bytes).decode("ascii")

    gw: OpenaiGateway = OpenaiGateway()
    with use_path_policy(PathPolicy(cwd=tmp_path)):
        input_items, _ = gw._convert_input([
            Message(
                role=Role.USER,
                content="用户远程文件",
                attachments=[
                    Attachment(kind=AttachmentKind.FILE, name="remote.pdf", url="https://example.com/remote.pdf")
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="c-plain", name="read", content="plain-text"),
                    ToolResult(
                        id="c-img",
                        name=IMAGE_READ_TOOL,
                        content="已读取 plot.png",
                        attachments=[
                            Attachment(
                                kind=AttachmentKind.IMAGE,
                                name="plot.png",
                                mime="image/png",
                                path=str(img_path),
                            )
                        ],
                    ),
                    ToolResult(
                        id="c-pdf-local",
                        name="read_pdf",
                        content="本地 PDF",
                        attachments=[
                            Attachment(
                                kind=AttachmentKind.FILE,
                                name="report.pdf",
                                mime="application/pdf",
                                path=str(pdf_path),
                            )
                        ],
                    ),
                    ToolResult(
                        id="c-pdf-remote",
                        name="fetch_pdf",
                        content="远程 PDF",
                        attachments=[
                            Attachment(
                                kind=AttachmentKind.FILE,
                                name="remote.pdf",
                                mime="application/pdf",
                                url="https://example.com/tool-remote.pdf",
                            )
                        ],
                    ),
                ],
            ),
        ])

    # 远程 FILE 必须投影为 file_url（而非 file_data），本地 FILE 投影为 filename + file_data
    assert input_items[0] == {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "用户远程文件"},
            {"type": "input_file", "file_url": "https://example.com/remote.pdf"},
        ],
    }
    assert input_items[1] == {
        "type": "function_call_output",
        "call_id": "c-plain",
        "output": "plain-text",
    }
    assert input_items[2] == {
        "type": "function_call_output",
        "call_id": "c-img",
        "output": [
            {"type": "input_text", "text": "已读取 plot.png"},
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{expected_b64}",
            },
        ],
    }
    assert input_items[3] == {
        "type": "function_call_output",
        "call_id": "c-pdf-local",
        "output": [
            {"type": "input_text", "text": "本地 PDF"},
            {
                "type": "input_file",
                "filename": "report.pdf",
                "file_data": f"data:application/pdf;base64,{expected_pdf_b64}",
            },
        ],
    }
    assert input_items[4] == {
        "type": "function_call_output",
        "call_id": "c-pdf-remote",
        "output": [
            {"type": "input_text", "text": "远程 PDF"},
            {
                "type": "input_file",
                "file_url": "https://example.com/tool-remote.pdf",
            },
        ],
    }


@pytest.mark.parametrize(
    ("gateway_cls", "expected"),
    [
        (CompletionGateway, ""),
        (BailianGateway, "文本思考"),
        (DeepseekGateway, "文本思考"),
        (MoonshotGateway, "文本思考"),
        (VolcengineGateway, "文本思考"),
        (ZhipuGateway, "文本思考"),
        (MinimaxGateway, "分块思考"),
        (OpenrouterGateway, "分块思考"),
    ],
)
def test_completion_family_thinking_source(gateway_cls: type[CompletionGateway], expected: str) -> None:
    gateway = gateway_cls()
    payload = SimpleNamespace(reasoning_content="文本思考", reasoning_details=[{"text": "分块思考"}])
    assert gateway._extract_thinking(payload) == expected
    assert gateway._extract_thinking_delta(payload) == expected


@pytest.mark.parametrize(
    "gateway_cls",
    [
        CompletionGateway,
        DeepseekGateway,
        OpenrouterGateway,
        BailianGateway,
        MinimaxGateway,
        MoonshotGateway,
        VolcengineGateway,
        ZhipuGateway,
    ],
)
def test_completion_family_gateways_reject_tool_result_attachments_explicitly(
    gateway_cls: type[CompletionGateway],
    tmp_path: Path,
) -> None:
    img_path: Path = tmp_path / "x.png"
    img_path.write_bytes(_make_png(4, 4))

    gw: CompletionGateway = gateway_cls()
    messages: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(
                    id="c1",
                    name=IMAGE_READ_TOOL,
                    content="已读取 x.png",
                    attachments=[
                        Attachment(
                            kind=AttachmentKind.IMAGE,
                            name="x.png",
                            mime="image/png",
                            path=str(img_path),
                        )
                    ],
                )
            ],
        )
    ]

    with pytest.raises(ValueError, match="不支持在工具结果中回传附件"):
        gw._convert_messages(messages)

    plain_converted: list[dict[str, Any]] = gw._convert_messages([
        Message(
            role=Role.USER,
            tool_results=[ToolResult(id="c2", name="read", content="ok")],
        )
    ])
    assert plain_converted == [{"role": "tool", "tool_call_id": "c2", "content": "ok"}]


@pytest.fixture
def builtin_mime_types(monkeypatch: pytest.MonkeyPatch) -> None:
    # 使用标准库内置映射，避免系统文件和 Windows 注册表改变扩展名对应的类型。
    monkeypatch.setattr(mimetypes, "guess_type", mimetypes.MimeTypes().guess_type)


@pytest.mark.parametrize("url", ["https://cdn.example.com/photo.png?sig=abc&x=1", "https://cdn.example.com/blob"])
def test_user_image_url_keeps_query_and_allows_unknown_mime(url: str) -> None:
    image = Attachment(kind=AttachmentKind.IMAGE, url=url)
    message = Message(role=Role.USER, content="看图", attachments=[image])
    assert OpenaiGateway()._build_user_content(message) == [
        {"type": "input_text", "text": "看图"},
        {"type": "input_image", "image_url": url},
    ]
    assert CompletionGateway()._build_chat_content(message) == [
        {"type": "text", "text": "看图"},
        {"type": "image_url", "image_url": {"url": url}},
    ]


@pytest.mark.parametrize(
    ("url", "name", "expected_name"),
    [
        ("https://cdn.example.com/docs/spec.pdf?download=1", "", "spec.pdf"),
        ("https://cdn.example.com/download?x=1", "", "download"),
        ("https://cdn.example.com/docs/spec.pdf?download=1", "custom.pdf", "custom.pdf"),
    ],
)
def test_user_file_url_uses_protocol_specific_fields(url: str, name: str, expected_name: str) -> None:
    attachment = Attachment(kind=AttachmentKind.FILE, name=name, url=url)
    message = Message(role=Role.USER, content="看文件", attachments=[attachment])
    assert OpenaiGateway()._build_user_content(message) == [
        {"type": "input_text", "text": "看文件"},
        {"type": "input_file", "file_url": url},
    ]
    assert CompletionGateway()._build_chat_content(message) == [
        {"type": "text", "text": "看文件"},
        {"type": "file", "file": {"filename": expected_name, "file_data": url}},
    ]


@pytest.mark.usefixtures("builtin_mime_types")
@pytest.mark.parametrize(
    ("kind", "filename", "name", "mime", "expected_mime", "expected_name"),
    [
        (AttachmentKind.IMAGE, "chart.png", "", "", "image/png", ""),
        (AttachmentKind.IMAGE, "chart.png", "", "image/jpeg", "image/jpeg", ""),
        (AttachmentKind.FILE, "report.pdf", "", "", "application/pdf", "report.pdf"),
        (AttachmentKind.FILE, "report.pdf", "alias.pdf", "text/plain", "text/plain", "alias.pdf"),
        (AttachmentKind.FILE, "blob", "", "application/octet-stream", "application/octet-stream", "blob"),
    ],
)
def test_user_local_attachment_name_and_mime(
    tmp_path: Path,
    kind: AttachmentKind,
    filename: str,
    name: str,
    mime: str,
    expected_mime: str,
    expected_name: str,
) -> None:
    path = tmp_path / filename
    path.write_bytes(b"abc")
    data_url = f"data:{expected_mime};base64,YWJj"
    attachment = Attachment(kind=kind, name=name, mime=mime, path=str(path))
    message = Message(role=Role.USER, content="附件", attachments=[attachment])

    if kind == AttachmentKind.IMAGE:
        responses_part = {"type": "input_image", "image_url": data_url}
        chat_part = {"type": "image_url", "image_url": {"url": data_url}}
    else:
        responses_part = {"type": "input_file", "filename": expected_name, "file_data": data_url}
        chat_part = {"type": "file", "file": {"filename": expected_name, "file_data": data_url}}

    assert OpenaiGateway()._build_user_content(message) == [{"type": "input_text", "text": "附件"}, responses_part]
    assert CompletionGateway()._build_chat_content(message) == [{"type": "text", "text": "附件"}, chat_part]


@pytest.mark.usefixtures("builtin_mime_types")
@pytest.mark.parametrize(
    ("kind", "url", "filename", "mime", "error", "detail"),
    [
        (AttachmentKind.IMAGE, "https://example.com/a.png", "a.png", "", ValueError, "附件 url 和 path 不能同时设置"),
        (AttachmentKind.FILE, "", "", "", ValueError, "附件必须设置 url 或 path"),
        (AttachmentKind.FILE, "", "blob", "", ValueError, "无法推断附件 MIME 类型: {path}"),
        (AttachmentKind.IMAGE, "", "missing.png", "image/png", FileNotFoundError, "附件文件不存在: {path}"),
        (AttachmentKind.IMAGE, "", "notes.txt", "", ValueError, "不支持的图片 MIME 类型: text/plain"),
        (AttachmentKind.IMAGE, "", "chart.png", "text/plain", ValueError, "不支持的图片 MIME 类型: text/plain"),
        (
            AttachmentKind.IMAGE, "https://example.com/notes.pdf?x=image/png", "", "",
            ValueError, "不支持的图片 MIME 类型: application/pdf",
        ),
        (
            AttachmentKind.IMAGE, "https://example.com/photo.png", "", "application/pdf",
            ValueError, "不支持的图片 MIME 类型: application/pdf",
        ),
    ],
)
def test_user_attachment_errors_match_across_protocols(
    tmp_path: Path,
    kind: AttachmentKind,
    url: str,
    filename: str,
    mime: str,
    error: type[Exception],
    detail: str,
) -> None:
    for existing in ("blob", "notes.txt", "chart.png"):
        (tmp_path / existing).write_bytes(b"abc")

    path = str(tmp_path / filename) if filename else ""
    attachment = Attachment(kind=kind, mime=mime, url=url, path=path)
    message = Message(role=Role.USER, content="附件", attachments=[attachment])
    for build_content in (OpenaiGateway()._build_user_content, CompletionGateway()._build_chat_content):
        with pytest.raises(error) as caught:
            build_content(message)
        assert str(caught.value) == detail.format(path=path)


@pytest.mark.parametrize(
    ("name", "filename", "expected"),
    [
        ("Q1 Report (draft) [v2].pdf", "doc.pdf", "Q1 Report (draft) [v2]-pdf"),
        ("hello_world.pdf", "doc.pdf", "hello-world-pdf"),
        ("  spaced   name  ", "doc.pdf", "spaced name"),
        ("A" * 250, "doc.pdf", "A" * 200),
        ("A" * 199 + "-TAIL", "doc.pdf", "A" * 199),
        ("@@@", "doc.pdf", "attachment"),
        ("", "@@@.pdf", "attachment"),
        ("", "report.pdf", "report"),
    ],
)
def test_bedrock_document_name(tmp_path: Path, name: str, filename: str, expected: str) -> None:
    pytest.importorskip("boto3")
    from vnag.gateways.bedrock_gateway import BedrockGateway

    path = tmp_path / filename
    path.write_bytes(b"%PDF-1.4 demo")
    attachment = Attachment(kind=AttachmentKind.FILE, name=name, mime="application/pdf", path=str(path))
    message = Message(role=Role.USER, content="读文档", attachments=[attachment])

    _, converted = BedrockGateway()._convert_messages([message])
    assert converted[0]["content"] == [
        {"text": "读文档"},
        {"document": {"format": "pdf", "name": expected, "source": {"bytes": b"%PDF-1.4 demo"}}},
    ]


def test_bedrock_gateway_tool_result_image_projection(tmp_path: Path) -> None:
    pytest.importorskip("boto3")
    from vnag.gateways.bedrock_gateway import BedrockGateway

    png_bytes: bytes = _make_png(6, 6)
    img_path: Path = tmp_path / "b.png"
    img_path.write_bytes(png_bytes)

    jpg_bytes: bytes = _encode_raster("JPEG", 8, 8)
    jpg_path: Path = tmp_path / "c.jpg"
    jpg_path.write_bytes(jpg_bytes)

    pdf_bytes: bytes = b"%PDF-1.4\ndemo"
    pdf_path: Path = tmp_path / "report.v1.pdf"
    pdf_path.write_bytes(pdf_bytes)

    gw: BedrockGateway = BedrockGateway()
    policy: PathPolicy = PathPolicy(cwd=tmp_path)
    with use_path_policy(policy):
        _, converted = gw._convert_messages([
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="b1", name="read", content="ok"),
                    ToolResult(
                        id="b2",
                        name=IMAGE_READ_TOOL,
                        content="已读取 b.png",
                        attachments=[
                            Attachment(kind=AttachmentKind.IMAGE, name="b.png", mime="image/png", path=str(img_path)),
                            Attachment(kind=AttachmentKind.IMAGE, name="c.jpg", mime="image/jpg", path=str(jpg_path)),
                        ],
                    ),
                    ToolResult(
                        id="b3",
                        name="read_pdf",
                        content="",
                        attachments=[
                            Attachment(kind=AttachmentKind.FILE, name="report.v1.pdf", mime="application/pdf", path=str(pdf_path))
                        ],
                    ),
                ],
            )
        ])
    blocks: list[dict[str, Any]] = converted[0]["content"]
    assert blocks[0] == {"toolResult": {"toolUseId": "b1", "content": [{"text": "ok"}]}}
    assert blocks[1] == {
        "toolResult": {
            "toolUseId": "b2",
            "content": [
                {"text": "已读取 b.png"},
                {"image": {"format": "png", "source": {"bytes": png_bytes}}},
                {"image": {"format": "jpeg", "source": {"bytes": jpg_bytes}}},
            ],
        }
    }
    assert blocks[2] == {
        "toolResult": {
            "toolUseId": "b3",
            "content": [
                {"text": "请分析该文档。"},
                {"document": {"format": "pdf", "name": "report-v1-pdf", "source": {"bytes": pdf_bytes}}},
            ],
        }
    }

    # Bedrock 工具图片专属上限：> 3.75 MiB 或单边 > 8000 px 应显式拒绝
    over_bedrock_size: Path = tmp_path / "over_bedrock.png"
    over_bedrock_size.write_bytes(png_bytes + (b"\x00" * 3_932_160))
    wide_png: Path = tmp_path / "wide.png"
    wide_png.write_bytes(_make_png(8001, 10))
    with use_path_policy(policy):
        with pytest.raises(ToolError, match="图片文件过大"):
            gw._convert_messages([
                Message(
                    role=Role.USER,
                    tool_results=[
                        ToolResult(
                            id="b4",
                            name=IMAGE_READ_TOOL,
                            content="big",
                            attachments=[Attachment(kind=AttachmentKind.IMAGE, path=str(over_bedrock_size), mime="image/png")],
                        )
                    ],
                )
            ])

        with pytest.raises(ToolError, match="图片尺寸超出限制"):
            gw._convert_messages([
                Message(
                    role=Role.USER,
                    tool_results=[
                        ToolResult(
                            id="b5",
                            name=IMAGE_READ_TOOL,
                            content="wide",
                            attachments=[Attachment(kind=AttachmentKind.IMAGE, path=str(wide_png), mime="image/png")],
                        )
                    ],
                )
            ])

    # 即使经 read_image 写入不可变快照缓存并删除原件，Bedrock 专属 3.75 MiB / 8000 px 限制仍严格生效
    with use_path_policy(policy):
        cached_over: ToolOutput = file_tools.read_image(str(over_bedrock_size))
        cached_wide: ToolOutput = file_tools.read_image(str(wide_png))
    over_bedrock_size.unlink()
    wide_png.unlink()
    with use_path_policy(policy):
        with pytest.raises(ToolError, match="图片文件过大"):
            gw._convert_messages([
                Message(role=Role.USER, tool_results=[ToolResult(id="b6", name=IMAGE_READ_TOOL, content="big", attachments=cached_over.attachments)])
            ])
        with pytest.raises(ToolError, match="图片尺寸超出限制"):
            gw._convert_messages([
                Message(role=Role.USER, tool_results=[ToolResult(id="b7", name=IMAGE_READ_TOOL, content="wide", attachments=cached_wide.attachments)])
            ])

    # 缓存未命中且历史图片已删除/为空正文时，Bedrock 优雅降级保留 toolUseId 与有效非空 text 块
    _image._TOOL_IMAGE_CACHE.clear()
    with use_path_policy(policy):
        _, degraded_bedrock = gw._convert_messages([
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(
                        id="b8",
                        name=IMAGE_READ_TOOL,
                        content="",
                        attachments=[
                            Attachment(
                                kind=AttachmentKind.IMAGE,
                                name="gone.png",
                                mime="image/png",
                                path=str(tmp_path / "gone.png"),
                                sha256="a" * 64,
                            )
                        ],
                    )
                ],
            )
        ])
    degraded_b_tr: dict[str, Any] = degraded_bedrock[0]["content"][0]["toolResult"]
    assert degraded_b_tr["toolUseId"] == "b8"
    assert len(degraded_b_tr["content"]) == 1
    assert "text" in degraded_b_tr["content"][0]
    assert _image.UNAVAILABLE_IMAGE_MARKER in degraded_b_tr["content"][0]["text"]
    assert "gone.png" in degraded_b_tr["content"][0]["text"]


def test_gemini_gateway_rejects_tool_result_attachments_explicitly(tmp_path: Path) -> None:
    pytest.importorskip("google.genai")
    from vnag.gateways.gemini_gateway import GeminiGateway

    img_path: Path = tmp_path / "g.png"
    img_path.write_bytes(_make_png(4, 4))
    msgs: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(
                    id="g1",
                    name=IMAGE_READ_TOOL,
                    content="已读取 g.png",
                    attachments=[
                        Attachment(kind=AttachmentKind.IMAGE, name="g.png", mime="image/png", path=str(img_path))
                    ],
                )
            ],
        )
    ]
    with pytest.raises(ValueError, match="不支持在工具结果中回传附件"):
        GeminiGateway()._convert_messages(msgs)


def test_ollama_gateway_rejects_tool_result_attachments_explicitly(tmp_path: Path) -> None:
    pytest.importorskip("ollama")
    from vnag.gateways.ollama_gateway import OllamaGateway

    img_path: Path = tmp_path / "o.png"
    img_path.write_bytes(_make_png(4, 4))
    msgs: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(
                    id="o1",
                    name=IMAGE_READ_TOOL,
                    content="已读取 o.png",
                    attachments=[
                        Attachment(kind=AttachmentKind.IMAGE, name="o.png", mime="image/png", path=str(img_path))
                    ],
                )
            ],
        )
    ]
    with pytest.raises(ValueError, match="不支持在工具结果中回传附件"):
        OllamaGateway()._convert_messages(msgs)


def test_coding_profile_include_image_read_option_preserves_default_core(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()

    default_before: dict[str, Any] = default_profile.model_dump()
    coding: Profile = build_coding_profile(ws)
    coding_with_image: Profile = build_coding_profile(ws, include_image_read=True)
    coding_without_image: Profile = build_coding_profile(ws, include_image_read=False)

    assert len(CODING_CORE_TOOLS) == 11
    assert IMAGE_READ_TOOL == "read_image"
    assert IMAGE_READ_TOOL in CODING_CORE_TOOLS

    assert coding.tools == list(CODING_CORE_TOOLS)
    assert coding_with_image.tools == list(CODING_CORE_TOOLS)
    assert coding_without_image.tools == [name for name in CODING_CORE_TOOLS if name != IMAGE_READ_TOOL]
    assert CODING_SYSTEM_PROMPT in coding_with_image.prompt
    assert IMAGE_READ_TOOL not in coding_without_image.prompt.split("运行环境:", 1)[0]
    assert default_profile.model_dump() == default_before

    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")
    for tool_name in coding_with_image.tools:
        assert tool_name in mgr.tools


def test_overflow_recovery_strips_older_tool_images_within_single_active_turn(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    for idx in range(3):
        (ws / f"page_{idx}.png").write_bytes(_make_png(10 + idx, 10 + idx))

    gw: _ScriptedGateway = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="s1",
                    tool_calls=[ToolCall(id="c1", name=IMAGE_READ_TOOL, arguments={"file_path": "page_0.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s2",
                    tool_calls=[ToolCall(id="c2", name=IMAGE_READ_TOOL, arguments={"file_path": "page_1.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="s3",
                    tool_calls=[ToolCall(id="c3", name=IMAGE_READ_TOOL, arguments={"file_path": "page_2.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("prompt is too long: exceeds context window"),
            [Delta(id="s4", content="单轮溢出剥离旧图后成功", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(
        gw,
        home_dir=tmp_path / "home",
        path_policy=PathPolicy(cwd=ws, home_dir=tmp_path / "home"),
    )
    engine.init()
    profile: Profile = build_coding_profile(ws, include_image_read=True)
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")
    try:
        resp: Response = agent.invoke("顺序看三页文档")
    finally:
        agent.close()

    assert resp.content == "单轮溢出剥离旧图后成功"
    retry_msgs: list[Message] = gw.requests[-1].messages
    tool_msgs: list[Message] = [m for m in retry_msgs if m.tool_results]
    assert len(tool_msgs) == 3
    assert tool_msgs[0].tool_results[0].attachments == []
    assert PRUNE_ATTACHMENT_MARKER in tool_msgs[0].tool_results[0].content
    assert tool_msgs[1].tool_results[0].attachments == []
    assert PRUNE_ATTACHMENT_MARKER in tool_msgs[1].tool_results[0].content
    assert len(tool_msgs[2].tool_results[0].attachments) == 1
    assert tool_msgs[2].tool_results[0].attachments[0].name == "page_2.png"


def test_mixed_history_overflow_preserves_active_turn_signatures_and_skips_stale_ones(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    (ws / "p0.png").write_bytes(_make_png(8, 8))
    (ws / "p1.png").write_bytes(_make_png(9, 9))

    sig1: list[dict[str, Any]] = [{"index": 0, "type": "thinking", "thinking": "第一步思考", "signature": "sig-active-1"}]
    sig2: list[dict[str, Any]] = [{"index": 0, "type": "thinking", "thinking": "第二步思考", "signature": "sig-active-2"}]
    stale_sig: list[dict[str, Any]] = [{"index": 0, "type": "thinking", "thinking": "旧模型思考", "signature": "sig-stale"}]

    gw: _ScriptedGateway = _ScriptedGateway(
        steps=[
            [
                Delta(
                    id="a1",
                    thinking="第一步思考",
                    reasoning=sig1,
                    tool_calls=[ToolCall(id="c1", name=IMAGE_READ_TOOL, arguments={"file_path": "p0.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="a2",
                    thinking="第二步思考",
                    reasoning=sig2,
                    tool_calls=[ToolCall(id="c2", name=IMAGE_READ_TOOL, arguments={"file_path": "p1.png"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            RuntimeError("prompt is too long: exceeds context window"),
            # 滚动摘要请求返回旧轮次摘要
            [Delta(id="sum-1", content="旧轮次摘要文本", finish_reason=FinishReason.STOP)],
            # 摘要成功后的溢出重试请求
            [Delta(id="a3", content="混合历史溢出自愈成功", finish_reason=FinishReason.STOP)],
        ]
    )
    engine: AgentEngine = AgentEngine(
        gw,
        home_dir=tmp_path / "home",
        path_policy=PathPolicy(cwd=ws, home_dir=tmp_path / "home"),
    )
    engine.init()
    profile: Profile = build_coding_profile(ws, include_image_read=True)
    agent: TaskAgent = engine.create_agent(profile, save=False)
    agent.set_model("mock-model")

    # 预置旧轮次（含已被切换模型失效的旧签名消息）
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧轮次提问"),
        Message(
            role=Role.ASSISTANT,
            content="旧轮次答复",
            thinking="旧模型思考",
            reasoning=stale_sig,
            source_gateway="Scripted",
            source_model="other-model",
            history_epoch=0,
        ),
    ])

    try:
        resp: Response = agent.invoke("本轮连续读两张图")
    finally:
        agent.close()

    assert resp.content == "混合历史溢出自愈成功"
    assert agent.session.summary == "旧轮次摘要文本"
    assert agent.session.history_epoch == 1

    # 校验溢出重试发出的请求：旧轮次已压缩为摘要，本轮两处活跃 Thinking 签名完整保留，且旧图 p0 已剥离、新图 p1 保留
    retry_msgs: list[Message] = gw.requests[-1].messages
    assistant_msgs: list[Message] = [m for m in retry_msgs if m.role == Role.ASSISTANT]
    assert len(assistant_msgs) == 2
    assert assistant_msgs[0].reasoning == sig1
    assert assistant_msgs[1].reasoning == sig2

    tool_msgs: list[Message] = [m for m in retry_msgs if m.tool_results]
    assert len(tool_msgs) == 2
    assert tool_msgs[0].tool_results[0].attachments == []
    assert PRUNE_ATTACHMENT_MARKER in tool_msgs[0].tool_results[0].content
    assert len(tool_msgs[1].tool_results[0].attachments) == 1
    assert tool_msgs[1].tool_results[0].attachments[0].name == "p1.png"

    # 若活跃轮内存在因模型不匹配早已失效的签名，摘要成功时绝不复活该签名
    gw2: _ScriptedGateway = _ScriptedGateway(
        steps=[[Delta(id="sum-2", content="再次摘要", finish_reason=FinishReason.STOP)]]
    )
    engine2: AgentEngine = AgentEngine(gw2, home_dir=tmp_path / "home2")
    agent2: TaskAgent = engine2.create_agent(Profile(name="p", prompt="sys", tools=[]), save=False)
    agent2.set_model("new-model")
    agent2.session.messages.extend([
        Message(role=Role.USER, content="old"),
        Message(role=Role.ASSISTANT, content="old-a"),
        Message(role=Role.USER, content="active"),
        Message(
            role=Role.ASSISTANT,
            content="stale-in-active",
            thinking="不应复活",
            reasoning=stale_sig,
            source_gateway="Scripted",
            source_model="old-model",
            history_epoch=agent2.session.history_epoch,
        ),
    ])
    agent2._init_round()
    try:
        ok, warn = agent2._summarize_context(agent2.session.messages[1:3], 3)
        assert ok is True
        assert warn is None
        projected: list[Message] = agent2._get_request_messages()
        assert projected[-1].thinking == ""
        assert projected[-1].reasoning == []
    finally:
        agent2.close()


def test_completion_gateway_stream_raises_before_network_call_on_tool_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path: Path = tmp_path / "z.png"
    img_path.write_bytes(_make_png(4, 4))

    called: list[Any] = []
    gw: CompletionGateway = CompletionGateway()
    monkeypatch.setattr(
        gw,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: called.append(kw))
            )
        ),
    )

    req: Request = Request(
        model="gpt-4o",
        messages=[
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(
                        id="c1",
                        name=IMAGE_READ_TOOL,
                        content="已读取 z.png",
                        attachments=[
                            Attachment(
                                kind=AttachmentKind.IMAGE,
                                name="z.png",
                                mime="image/png",
                                path=str(img_path),
                            )
                        ],
                    )
                ],
            )
        ],
    )
    with pytest.raises(ValueError, match="不支持在工具结果中回传附件"):
        list(gw.stream(req))
    assert called == []


def test_tool_image_snapshot_mv_overwrite_rm_degradation_and_policy_isolation(
    tmp_path: Path,
) -> None:
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    ws_a.mkdir()
    ws_b.mkdir()
    policy_a: PathPolicy = PathPolicy(cwd=ws_a)
    policy_b: PathPolicy = PathPolicy(cwd=ws_b)

    png_v1: bytes = _make_png(16, 12)
    png_v2: bytes = _make_png(22, 18)
    png_keep: bytes = _make_png(10, 10)
    b64_v1: str = base64.b64encode(png_v1).decode("ascii")
    b64_v2: str = base64.b64encode(png_v2).decode("ascii")
    b64_keep: str = base64.b64encode(png_keep).decode("ascii")

    inv_path: Path = ws_a / "invoice.png"
    board_path: Path = ws_a / "board.png"
    keep_path: Path = ws_a / "keep.png"
    inv_path.write_bytes(png_v1)
    board_path.write_bytes(png_v1)
    keep_path.write_bytes(png_keep)

    with use_path_policy(policy_a):
        inv_out: ToolOutput = file_tools.read_image("invoice.png")
        board_out: ToolOutput = file_tools.read_image("board.png")
        keep_out: ToolOutput = file_tools.read_image("keep.png")

    inv_att: Attachment = inv_out.attachments[0]
    board_att: Attachment = board_out.attachments[0]
    keep_att: Attachment = keep_out.attachments[0]
    assert inv_att.sha256 == hashlib.sha256(png_v1).hexdigest()

    # 1. mv 移动原文件 + 原地覆写另一张图后，同进程重放命中不可变快照，发送的 base64 与移动/覆写前完全一致
    moved_dir: Path = ws_a / "processed"
    moved_dir.mkdir()
    inv_path.rename(moved_dir / "invoice.png")
    board_path.write_bytes(png_v2)

    oai_gw: OpenaiGateway = OpenaiGateway()
    with use_path_policy(policy_a):
        oai_items, _ = oai_gw._convert_input([
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="c-mv", name=IMAGE_READ_TOOL, content=inv_out.content, attachments=[inv_att]),
                    ToolResult(id="c-ow", name=IMAGE_READ_TOOL, content=board_out.content, attachments=[board_att]),
                ],
            )
        ])
    assert oai_items[0]["output"][1]["image_url"] == f"data:image/png;base64,{b64_v1}"
    assert oai_items[1]["output"][1]["image_url"] == f"data:image/png;base64,{b64_v1}"
    assert b64_v2 not in json.dumps(oai_items)

    # 2. 跨 PathPolicy 隔离：工作区 B 既不能凭工作区 A 路径、也不能凭伪造 sha256 + 自身路径命中工作区 A 快照
    forged_same_sha: Attachment = Attachment(
        kind=AttachmentKind.IMAGE,
        name="forged.png",
        mime="image/png",
        path=str(ws_b / "forged.png"),
        sha256=inv_att.sha256,
    )
    with use_path_policy(policy_b):
        assert _image.resolve_tool_image_bytes(inv_att) is None
        assert _image.resolve_tool_image_bytes(forged_same_sha) is None

    # 3. 清空缓存（模拟跨进程重载 Session）后：
    #    - 覆写为新图的 board.png 因 sha256 不匹配触发优雅降级（绝不把 png_v2 冒充旧图）；
    #    - 已移动/删除且原文为空的 invoice.png 仍产出有效非空占位文本；
    #    - 同条结果中 1 张失效 + 1 张有效时，保留有效图块并在文本部分追加占位说明。
    _image._TOOL_IMAGE_CACHE.clear()
    mixed_msgs: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(id="c-empty-rm", name=IMAGE_READ_TOOL, content="", attachments=[inv_att]),
                ToolResult(id="c-mismatch", name=IMAGE_READ_TOOL, content="原说明", attachments=[board_att]),
                ToolResult(id="c-mixed", name=IMAGE_READ_TOOL, content="混合结果", attachments=[inv_att, keep_att]),
            ],
        )
    ]

    with use_path_policy(policy_a):
        degraded_oai, _ = oai_gw._convert_input(mixed_msgs)
    assert degraded_oai[0]["call_id"] == "c-empty-rm"
    assert isinstance(degraded_oai[0]["output"], str) and degraded_oai[0]["output"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in degraded_oai[0]["output"]
    assert "invoice.png" in degraded_oai[0]["output"]

    assert degraded_oai[1]["call_id"] == "c-mismatch"
    assert isinstance(degraded_oai[1]["output"], str)
    assert "原说明" in degraded_oai[1]["output"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in degraded_oai[1]["output"]
    assert b64_v2 not in json.dumps(degraded_oai)

    assert degraded_oai[2]["call_id"] == "c-mixed"
    assert isinstance(degraded_oai[2]["output"], list)
    assert len(degraded_oai[2]["output"]) == 2
    assert "混合结果" in degraded_oai[2]["output"][0]["text"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in degraded_oai[2]["output"][0]["text"]
    assert degraded_oai[2]["output"][1]["image_url"] == f"data:image/png;base64,{b64_keep}"


def test_anthropic_tool_image_snapshot_mv_overwrite_and_rm_degradation(
    tmp_path: Path,
) -> None:
    pytest.importorskip("anthropic")
    from vnag.gateways.anthropic_gateway import AnthropicGateway

    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    policy: PathPolicy = PathPolicy(cwd=ws)

    png_v1: bytes = _make_png(16, 12)
    png_v2: bytes = _make_png(22, 18)
    png_keep: bytes = _make_png(10, 10)
    b64_v1: str = base64.b64encode(png_v1).decode("ascii")
    b64_v2: str = base64.b64encode(png_v2).decode("ascii")
    b64_keep: str = base64.b64encode(png_keep).decode("ascii")

    inv_path: Path = ws / "invoice.png"
    board_path: Path = ws / "board.png"
    keep_path: Path = ws / "keep.png"
    inv_path.write_bytes(png_v1)
    board_path.write_bytes(png_v1)
    keep_path.write_bytes(png_keep)

    with use_path_policy(policy):
        inv_out: ToolOutput = file_tools.read_image("invoice.png")
        board_out: ToolOutput = file_tools.read_image("board.png")
        keep_out: ToolOutput = file_tools.read_image("keep.png")

    inv_att: Attachment = inv_out.attachments[0]
    board_att: Attachment = board_out.attachments[0]
    keep_att: Attachment = keep_out.attachments[0]

    moved_dir: Path = ws / "processed"
    moved_dir.mkdir()
    inv_path.rename(moved_dir / "invoice.png")
    board_path.write_bytes(png_v2)

    anth_gw: AnthropicGateway = AnthropicGateway()
    with use_path_policy(policy):
        _, anth_msgs = anth_gw._convert_messages([
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="c-mv", name=IMAGE_READ_TOOL, content=inv_out.content, attachments=[inv_att]),
                    ToolResult(id="c-ow", name=IMAGE_READ_TOOL, content=board_out.content, attachments=[board_att]),
                ],
            )
        ])
    assert anth_msgs[0]["content"][0]["content"][1]["source"]["data"] == b64_v1
    assert anth_msgs[0]["content"][1]["content"][1]["source"]["data"] == b64_v1
    assert b64_v2 not in json.dumps(anth_msgs)

    _image._TOOL_IMAGE_CACHE.clear()
    mixed_msgs: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(id="c-empty-rm", name=IMAGE_READ_TOOL, content="", attachments=[inv_att]),
                ToolResult(id="c-mismatch", name=IMAGE_READ_TOOL, content="原说明", attachments=[board_att]),
                ToolResult(id="c-mixed", name=IMAGE_READ_TOOL, content="混合结果", attachments=[inv_att, keep_att]),
            ],
        )
    ]
    with use_path_policy(policy):
        _, degraded_anth = anth_gw._convert_messages(mixed_msgs)
    anth_blocks: list[dict[str, Any]] = degraded_anth[0]["content"]
    assert anth_blocks[0]["tool_use_id"] == "c-empty-rm"
    assert isinstance(anth_blocks[0]["content"], str) and anth_blocks[0]["content"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in anth_blocks[0]["content"]

    assert anth_blocks[1]["tool_use_id"] == "c-mismatch"
    assert isinstance(anth_blocks[1]["content"], str)
    assert "原说明" in anth_blocks[1]["content"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in anth_blocks[1]["content"]
    assert b64_v2 not in json.dumps(degraded_anth)

    assert anth_blocks[2]["tool_use_id"] == "c-mixed"
    assert isinstance(anth_blocks[2]["content"], list)
    assert len(anth_blocks[2]["content"]) == 2
    assert "混合结果" in anth_blocks[2]["content"][0]["text"]
    assert _image.UNAVAILABLE_IMAGE_MARKER in anth_blocks[2]["content"][0]["text"]
    assert anth_blocks[2]["content"][1]["source"]["data"] == b64_keep


def test_tool_image_cache_lru_eviction_and_concurrent_thread_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 条目数上限淘汰：访问最旧项应刷新其 LRU 顺序，淘汰真正最久未用项
    count_cache: _image._ToolImageCache = _image._ToolImageCache(max_items=2, max_bytes=1024 * 1024)
    p1: Path = tmp_path / "1.png"
    p2: Path = tmp_path / "2.png"
    p3: Path = tmp_path / "3.png"
    s1: _image.ToolImageSnapshot = _image.ToolImageSnapshot(b"a" * 100, "image/png", 1, 1, "1" * 64)
    s2: _image.ToolImageSnapshot = _image.ToolImageSnapshot(b"b" * 100, "image/png", 1, 1, "2" * 64)
    s3: _image.ToolImageSnapshot = _image.ToolImageSnapshot(b"c" * 100, "image/png", 1, 1, "3" * 64)
    count_cache.put(p1, s1)
    count_cache.put(p2, s2)
    assert count_cache.get(p1, s1.sha256) == s1
    count_cache.put(p3, s3)
    assert count_cache.get(p1, s1.sha256) == s1
    assert count_cache.get(p2, s2.sha256) is None
    assert count_cache.get(p3, s3.sha256) == s3
    assert count_cache._total_bytes == 200

    # 2. 总字节数上限淘汰与超单条总上限条目不冲刷既有缓存
    byte_cache: _image._ToolImageCache = _image._ToolImageCache(max_items=10, max_bytes=250)
    byte_cache.put(p1, s1)
    byte_cache.put(p2, s2)
    assert byte_cache._total_bytes == 200
    huge: _image.ToolImageSnapshot = _image.ToolImageSnapshot(b"z" * 300, "image/png", 1, 1, "9" * 64)
    byte_cache.put(tmp_path / "huge.png", huge)
    assert byte_cache.get(p1, s1.sha256) == s1
    assert byte_cache.get(p2, s2.sha256) == s2
    byte_cache.put(p3, s3)
    assert byte_cache.get(p1, s1.sha256) is None
    assert byte_cache.get(p2, s2.sha256) == s2
    assert byte_cache.get(p3, s3.sha256) == s3
    assert byte_cache._total_bytes == 200

    # 3. 多线程并发写入/读取/淘汰压力测试，验证无异常且字节与条目不变量恒成立
    small_cache: _image._ToolImageCache = _image._ToolImageCache(max_items=4, max_bytes=4096)
    monkeypatch.setattr(_image, "_TOOL_IMAGE_CACHE", small_cache)
    ws: Path = (tmp_path / "concurrent_ws").resolve()
    ws.mkdir()
    policy: PathPolicy = PathPolicy(cwd=ws)

    expected_by_idx: dict[int, tuple[bytes, str]] = {}
    for idx in range(8):
        raw: bytes = _make_png(4 + idx, 4 + idx)
        (ws / f"img_{idx}.png").write_bytes(raw)
        expected_by_idx[idx] = (raw, hashlib.sha256(raw).hexdigest())

    errors: list[BaseException] = []
    start_barrier: threading.Barrier = threading.Barrier(8, timeout=5.0)

    def _worker(worker_id: int) -> None:
        try:
            start_barrier.wait()
            for step in range(25):
                idx: int = (worker_id + step) % 8
                out: ToolOutput = _image.read_image(f"img_{idx}.png", policy)
                att: Attachment = out.attachments[0]
                snap: _image.ToolImageSnapshot | None = _image.resolve_tool_image_bytes(att, policy=policy)
                assert snap is not None
                exp_raw, exp_sha = expected_by_idx[idx]
                assert snap.data == exp_raw
                assert snap.sha256 == exp_sha
        except BaseException as exc:
            errors.append(exc)

    threads: list[threading.Thread] = [
        threading.Thread(target=_worker, args=(tid,)) for tid in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == []
    with small_cache._lock:
        assert len(small_cache._entries) <= 4
        assert small_cache._total_bytes <= 4096
        assert small_cache._total_bytes == sum(len(v.data) for v in small_cache._entries.values())


def test_unbound_policy_gateway_blocks_cross_workspace_and_supports_nested_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    (ws_b / "actions").mkdir(parents=True)
    ws_a.mkdir()

    secret_bytes: bytes = _make_png(14, 10)
    secret_b64: str = base64.b64encode(secret_bytes).decode("ascii")
    (ws_a / "secret.png").write_bytes(secret_bytes)

    local_bytes: bytes = _make_png(18, 12)
    local_b64: str = base64.b64encode(local_bytes).decode("ascii")
    (ws_b / "actions" / "chart.png").write_bytes(local_bytes)

    with use_path_policy(PathPolicy(cwd=ws_a)):
        secret_out: ToolOutput = file_tools.read_image("secret.png")
    secret_att: Attachment = secret_out.attachments[0]

    # 切到工作区 B 且不绑定上下文策略：直接调网关既不能命中工作区 A 缓存，清空缓存后也不能跨界读盘
    monkeypatch.chdir(ws_b)
    assert get_active_path_policy() is None
    oai_gw: OpenaiGateway = OpenaiGateway()
    req_msg: list[Message] = [
        Message(
            role=Role.USER,
            tool_results=[
                ToolResult(id="c-cross", name=IMAGE_READ_TOOL, content="from-a", attachments=[secret_att]),
                ToolResult(
                    id="c-rel",
                    name=IMAGE_READ_TOOL,
                    content="nested",
                    attachments=[Attachment(kind=AttachmentKind.IMAGE, name="chart.png", mime="image/png", path="actions/chart.png")],
                ),
            ],
        )
    ]

    items_cached, _ = oai_gw._convert_input(req_msg)
    assert isinstance(items_cached[0]["output"], str)
    assert _image.UNAVAILABLE_IMAGE_MARKER in items_cached[0]["output"]
    assert secret_b64 not in json.dumps(items_cached)
    assert items_cached[1]["output"][1]["image_url"] == f"data:image/png;base64,{local_b64}"

    _image._TOOL_IMAGE_CACHE.clear()
    items_disk, _ = oai_gw._convert_input(req_msg)
    assert isinstance(items_disk[0]["output"], str)
    assert _image.UNAVAILABLE_IMAGE_MARKER in items_disk[0]["output"]
    assert secret_b64 not in json.dumps(items_disk)
    assert items_disk[1]["output"][1]["image_url"] == f"data:image/png;base64,{local_b64}"


def test_engine_stream_does_not_leak_path_policy_across_yield_or_out_of_order_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    ws_a.mkdir()
    ws_b.mkdir()
    policy_a: PathPolicy = PathPolicy(cwd=ws_a, home_dir=tmp_path / "home_a")
    policy_b: PathPolicy = PathPolicy(cwd=ws_b, home_dir=tmp_path / "home_b")

    a_bytes: bytes = _make_png(12, 12)
    a_b64: str = base64.b64encode(a_bytes).decode("ascii")
    (ws_a / "a.png").write_bytes(a_bytes)
    with use_path_policy(policy_a):
        a_out: ToolOutput = file_tools.read_image("a.png")

    class _TwoStepGateway(BaseGateway):
        default_name: str = "TwoStep"
        default_setting: dict[str, Any] = {}

        def init(self, setting: dict[str, Any]) -> bool:
            return True

        def invoke(self, request: Request) -> Response:
            raise NotImplementedError

        def stream(self, request: Request) -> Generator[Delta]:
            yield Delta(id="d1", content="step-1")
            yield Delta(id="d2", content="step-2", finish_reason=FinishReason.STOP)

        def list_models(self) -> list[ModelInfo]:
            return []

    sdk_calls_b: list[dict[str, Any]] = []
    gw_b: OpenaiGateway = OpenaiGateway()
    monkeypatch.setattr(
        gw_b,
        "client",
        SimpleNamespace(
            responses=SimpleNamespace(
                create=lambda **kw: (sdk_calls_b.append(kw), _EmptyStream())[1]
            )
        ),
    )

    engine_a: AgentEngine = AgentEngine(_TwoStepGateway(), home_dir=tmp_path / "home_a", path_policy=policy_a)
    engine_b_ctx: AgentEngine = AgentEngine(gw_b, home_dir=tmp_path / "home_b")
    engine_b_explicit: AgentEngine = AgentEngine(_TwoStepGateway(), home_dir=tmp_path / "home_b", path_policy=policy_b)

    req_simple: Request = Request(model="m", messages=[Message(role=Role.USER, content="hi")])
    req_with_a_img: Request = Request(
        model="gpt-4o",
        messages=[
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="c-a", name=IMAGE_READ_TOOL, content="from-a", attachments=a_out.attachments)
                ],
            )
        ],
    )

    # 1. 在 B 上下文内启动 A 的显式策略流并暂停于首个 yield：上下文策略保持为 B，B 引擎仍阻断 A 的缓存图片
    with use_path_policy(policy_b):
        gen_a: Generator[Delta] = engine_a.stream(req_simple)
        assert next(gen_a).content == "step-1"
        assert get_active_path_policy() is policy_b

        sdk_calls_b.clear()
        list(engine_b_ctx.stream(req_with_a_img))
        assert len(sdk_calls_b) == 1
        assert a_b64 not in json.dumps(sdk_calls_b[0])
        assert _image.UNAVAILABLE_IMAGE_MARKER in json.dumps(sdk_calls_b[0])

        gen_a.close()
        assert get_active_path_policy() is policy_b

    # 2. 同线程交错启动 A、B 两路流，按非 LIFO 顺序（先 A 后 B）关闭，结束后上下文无任何策略残留
    assert get_active_path_policy() is None
    gen_1: Generator[Delta] = engine_a.stream(req_simple)
    gen_2: Generator[Delta] = engine_b_explicit.stream(req_simple)
    assert next(gen_1).content == "step-1"
    assert get_active_path_policy() is None
    assert next(gen_2).content == "step-1"
    assert get_active_path_policy() is None
    gen_1.close()
    assert get_active_path_policy() is None
    gen_2.close()
    assert get_active_path_policy() is None


def test_load_tool_image_bytes_rejects_mid_read_symlink_and_inode_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    outside: Path = (tmp_path / "outside").resolve()
    ws.mkdir()
    outside.mkdir()
    policy: PathPolicy = PathPolicy(cwd=ws)

    target: Path = ws / "target.png"
    other: Path = ws / "other.png"
    outside_secret: Path = outside / "secret.png"
    target.write_bytes(_make_png(10, 10))
    other.write_bytes(_make_png(14, 14))
    outside_secret.write_bytes(_make_png(8, 8))

    orig_ensure = _image.ensure_regular_file

    # 1. ensure_regular_file 通过后将路径替换为指向工作区外的符号链接：O_NOFOLLOW 拒绝打开
    if hasattr(os, "O_NOFOLLOW"):
        def _swap_to_symlink(abs_path: Path, display_path: str, *, operation: str) -> os.stat_result:
            st: os.stat_result = orig_ensure(abs_path, display_path, operation=operation)
            abs_path.unlink()
            os.symlink(outside_secret, abs_path)
            return st

        try:
            os.symlink(outside_secret, ws / "probe_link")
            (ws / "probe_link").unlink()
            symlink_ok: bool = True
        except OSError:
            symlink_ok = False

        if symlink_ok:
            monkeypatch.setattr(_image, "ensure_regular_file", _swap_to_symlink)
            with pytest.raises(ToolError, match="读取图片文件失败"):
                _image.load_tool_image_bytes("target.png", policy=policy)
            target.unlink()
            target.write_bytes(_make_png(10, 10))

    # 2. ensure_regular_file 通过后将目标替换为另一个独立普通文件（inode 变化）：fstat 身份校验拒绝
    if target.stat().st_ino != 0:
        def _swap_to_other_file(abs_path: Path, display_path: str, *, operation: str) -> os.stat_result:
            st: os.stat_result = orig_ensure(abs_path, display_path, operation=operation)
            other.replace(abs_path)
            return st

        monkeypatch.setattr(_image, "ensure_regular_file", _swap_to_other_file)
        with pytest.raises(ToolError, match="读取期间发生变化"):
            _image.load_tool_image_bytes("target.png", policy=policy)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (_make_gif(width=0), "GIF 图片尺寸无效"),
        (_make_webp_vp8()[:12], "WebP 文件头损坏"),
        (_make_webp_vp8()[:16] + struct.pack("<I", 11) + bytes(10), "WebP 块长度声明无效"),
        (_make_webp_vp8().replace(b"\x9d\x01\x2a", bytes(3)), "VP8"),
        (_make_webp_vp8l().replace(b"\x2f", b"\x00"), "VP8L"),
        (_make_webp_vp8l().replace(b"VP8L", b"VP8X"), "VP8X"),
        (_make_webp_vp8().replace(b"VP8 ", b"NONE"), "不支持的块格式"),
        (_make_webp_vp8(height=0), "WebP 图片尺寸无效"),
        (b"\xff\xd8\xff", "JPEG 文件头截断"),
        (b"\xff\xd8\xff\xe0\x00", "JPEG 段头截断"),
        (b"\xff\xd8\xff\xe0\x00\x01", "JPEG 段长度无效"),
        (b"\xff\xd8\xff\xe0\x00\x02", "缺少有效帧头"),
        (b"\xff\xd8\xff\xd0\x01", "JPEG 文件头损坏"),
        (_make_jpeg(width=0), "JPEG 图片尺寸无效"),
    ],
)
def test_image_header_rejects_bad_dimensions_and_broken_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, header: bytes, message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "input.png"
    path.write_bytes(header)
    with pytest.raises(ToolError, match=message):
        _image.load_tool_image_bytes(str(path))
    assert path.read_bytes() == header


@pytest.mark.parametrize(("size", "message"), [(0, "图片文件为空"), (257, "content exceeds the 256-byte limit")])
def test_image_read_rechecks_actual_bytes_after_size_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "input.gif"
    path.write_bytes(_make_gif())
    fstat = os.fstat
    seen: list[int] = []

    def resize_after_stat(fd: int) -> os.stat_result:
        original = fstat(fd)
        if os.path.samestat(original, path.stat()):
            seen.append(fd)
            path.write_bytes(bytes(size))
        return original

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", resize_after_stat)
        with pytest.raises(ToolError, match=message):
            _image.load_tool_image_bytes(str(path), max_bytes=256)
    fd, = seen
    with pytest.raises(OSError):
        fstat(fd)
