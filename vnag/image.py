"""
校验本地图片，为工具读取与网关回放提供同一份字节快照。

从 read_image 和 resolve_tool_image_bytes 看初读与回放。ACP 直接用 inspect_image_bytes 校验传入的字节。
工具初读时完整解码首帧，历史回放保留原有的文件头与摘要检查。
"""


from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from io import BytesIO
import os
from pathlib import Path
import stat
import struct
import threading
from typing import Final
import zlib

from .constant import ECMASCRIPT_WHITESPACE, AttachmentKind
from .object import Attachment, ToolError, ToolOutput
from .policy import PathAccessError, PathPolicy, ensure_regular_file, resolve_path_policy

# 工具初读时的单图上限，等于上限可以通过
IMAGE_MAX_BYTES: Final[int] = 5 * 1024 * 1024  # 单张图片最多 5 MiB
IMAGE_MAX_PIXELS: Final[int] = 64_000_000      # 解码总像素上限
IMAGE_MAX_DIMENSION: Final[int] = 65_535       # 单边像素上限

# 进程内 LRU 缓存容量与失效占位标记
IMAGE_CACHE_MAX_ITEMS: Final[int] = 32                # 最多保留 32 张快照
IMAGE_CACHE_MAX_BYTES: Final[int] = 64 * 1024 * 1024  # 快照的图片数据合计最多 64 MiB
UNAVAILABLE_IMAGE_MARKER: Final[str] = "[historical image attachment unavailable:"

# 扩展名声明的 MIME 类型
_IMAGE_TYPES: Final[dict[str, str]] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_INVALID_IMAGE: Final[str] = (
    "the bytes do not decode as a supported PNG/JPEG/WebP/GIF image; the file may be truncated or corrupt"
)


@dataclass(frozen=True, slots=True)
class ToolImageSnapshot:
    """不可变的本地工具图片字节与元数据快照。"""

    data: bytes
    mime: str
    width: int
    height: int
    sha256: str


class _UnknownImageFormatError(ToolError):
    """文件签名不属于支持的格式，区别于已识别格式但文件头损坏。"""


def read_image(
    file_path: str,
    policy: PathPolicy,
    *,
    max_bytes: int = IMAGE_MAX_BYTES,
) -> ToolOutput:
    """
    经 PathPolicy 读取本地图片，首帧解码成功后缓存原始字节，返回带路径与摘要的附件。

    图片字节只缓存在当前进程。会话保存路径、摘要和附件元数据，不写入图片的 base64。
    """
    if not file_path.strip(ECMASCRIPT_WHITESPACE):
        raise ToolError("invalid arguments: file_path must be a non-empty string")

    abs_path = policy.resolve(file_path, "read")
    extension = os.path.splitext(Path(file_path).name)[1].lower()
    declared = _IMAGE_TYPES.get(extension)
    if extension and declared is None:
        raise ToolError(
            f'cannot read "{file_path}": the {extension} extension does not declare a supported image format; '
            "read_image accepts PNG/JPEG/WebP/GIF files, including extension-less files in those formats"
        )

    raw = _read_image_file(abs_path, max_bytes)
    try:
        mime, width, height = inspect_image_bytes(raw)
    except ToolError as exc:
        if declared is None and isinstance(exc, _UnknownImageFormatError):
            reason = "the file content is not a supported image format; read_image accepts PNG/JPEG/WebP/GIF"
        else:
            reason = _INVALID_IMAGE
        raise ToolError(f'cannot read "{abs_path}": {reason}') from exc

    if declared is not None and declared != mime:
        raise ToolError(
            f'cannot read "{abs_path}": the {extension} extension declares {declared}, '
            "but the bytes use a different image format; rename the file to match its actual format "
            "if it is PNG/JPEG/WebP/GIF, or convert it to one of those formats"
        )

    decoded_width, decoded_height = _decode_image(raw, mime, width, height, abs_path)
    digest: str = hashlib.sha256(raw).hexdigest()

    # 快照沿用文件头尺寸，确保缓存命中和重新读盘时的网关限制一致。
    _TOOL_IMAGE_CACHE.put(
        abs_path,
        ToolImageSnapshot(
            data=raw,
            mime=mime,
            width=width,
            height=height,
            sha256=digest,
        ),
    )

    display_path: str = str(abs_path)
    return ToolOutput(
        content=(
            f"<path>{display_path}</path>\n<type>image</type>\n<content>\n"
            f"{mime} image, {decoded_width}x{decoded_height} px, {len(raw)} bytes\n</content>"
        ),
        attachments=[
            Attachment(
                kind=AttachmentKind.IMAGE,
                name=abs_path.name,
                mime=mime,
                path=display_path,
                sha256=digest,
            )
        ],
    )


def resolve_tool_image_bytes(
    attachment: Attachment,
    *,
    policy: PathPolicy | None = None,
    max_bytes: int = IMAGE_MAX_BYTES,
    max_dimension: int | None = None,
) -> ToolImageSnapshot | None:
    """
    按当前路径权限解析历史图片，优先回放工具当时读到的字节。

    路径越权时返回 None。缓存未命中时再读盘，文件失效或摘要不符也返回 None，由网关追加占位提示。
    取得有效图片后仍须检查网关的字节数与尺寸上限，超限时抛出 ToolError。
    """
    if not attachment.path:
        raise ValueError("附件必须设置 path")

    # 同一进程的会话共享缓存，查快照前必须按当前会话的权限重新鉴权。
    active_policy: PathPolicy = resolve_path_policy(policy)
    try:
        abs_path: Path = active_policy.resolve(attachment.path, "read")
    except PathAccessError:
        return None

    # 缓存命中时保留初读的内容，即使原文件已经被覆盖或删除。
    expected_sha256: str = attachment.sha256.strip().lower()
    if expected_sha256:
        cached: ToolImageSnapshot | None = _TOOL_IMAGE_CACHE.get(abs_path, expected_sha256)
        if cached is not None:
            _validate_image_limits(
                str(abs_path),
                len(cached.data),
                cached.width,
                cached.height,
                max_bytes=max_bytes,
                max_dimension=max_dimension,
            )
            return cached

    # 先按初读时的全局上限读取，核实原件后再检查网关自己的限制。
    try:
        disk_path, raw, mime, width, height = load_tool_image_bytes(
            attachment.path,
            policy=active_policy,
            max_bytes=IMAGE_MAX_BYTES,
        )
    except (ToolError, PathAccessError):
        return None

    # 已记录摘要时，不能把同一路径下的新内容当作历史图片。
    actual_sha256: str = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and actual_sha256 != expected_sha256:
        return None

    _validate_image_limits(
        str(disk_path),
        len(raw),
        width,
        height,
        max_bytes=max_bytes,
        max_dimension=max_dimension,
    )
    snapshot: ToolImageSnapshot = ToolImageSnapshot(
        data=raw,
        mime=mime,
        width=width,
        height=height,
        sha256=actual_sha256,
    )
    if expected_sha256:
        _TOOL_IMAGE_CACHE.put(disk_path, snapshot)

    return snapshot


def format_unavailable_tool_image_note(attachment: Attachment) -> str:
    """构造历史工具图片不可用时的占位说明文本。"""
    label: str = (
        attachment.name
        or (Path(attachment.path).name if attachment.path else "")
        or "image"
    )
    return f"{UNAVAILABLE_IMAGE_MARKER} {label} — file moved, removed, or modified]"


def append_tool_image_notes(text: str, notes: Sequence[str]) -> str:
    """将历史图片失效占位说明追加到工具结果文本之后。"""
    if not notes:
        return text

    joined: str = "\n".join(notes)
    return f"{text}\n\n{joined}" if text else joined


def load_tool_image_bytes(
    path: str,
    *,
    policy: PathPolicy | None = None,
    max_bytes: int = IMAGE_MAX_BYTES,
    max_dimension: int | None = None,
) -> tuple[Path, bytes, str, int, int]:
    """
    经 PathPolicy 受限读取并校验本地图片，返回 `(abs_path, raw_bytes, mime, width, height)`。

    按内容识别格式，允许旧会话回放已通过校验但名称与格式不一致的图片。
    打开文件后再次检查文件类型，在系统提供文件编号时核对打开前后的设备号与文件编号。
    """
    if not path:
        raise ValueError("附件必须设置 path")

    active_policy: PathPolicy = resolve_path_policy(policy)
    abs_path: Path = active_policy.resolve(path, "read")
    raw = _read_image_file(abs_path, max_bytes)
    if not raw:
        raise ToolError(f'图片文件为空: "{abs_path}"')
    mime, width, height = inspect_image_bytes(raw)
    _validate_image_limits(
        str(abs_path), len(raw), width, height, max_bytes=max_bytes, max_dimension=max_dimension,
    )
    return abs_path, raw, mime, width, height


def _read_image_file(abs_path: Path, max_bytes: int) -> bytes:
    """仅打开已获准的普通文件，复核文件身份与实际读取大小。"""
    display_path: str = str(abs_path)
    path_stat: os.stat_result = ensure_regular_file(abs_path, display_path, operation="read")

    # 平台支持时，禁止跟随末级符号链接，并避免在命名管道上阻塞。
    open_flags: int = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd: int = -1
    try:
        fd = os.open(abs_path, open_flags)
        fd_stat: os.stat_result = os.fstat(fd)
        if not stat.S_ISREG(fd_stat.st_mode):
            raise ToolError(f'cannot read "{display_path}": not a regular file')

        # 路径检查和打开之间文件可能被替换，需核对实际打开的文件。
        if (
            path_stat.st_ino
            and fd_stat.st_ino
            and (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino)
        ):
            raise ToolError(f'图片文件在读取期间发生变化: "{display_path}"')

        # 在分配缓冲区前按描述符大小拒绝超限文件。
        if fd_stat.st_size > max_bytes:
            raise ToolError(f'cannot read "{display_path}": {fd_stat.st_size} bytes exceeds the {max_bytes}-byte limit')

        # 文件对象接管描述符，避免 finally 重复关闭。多读一字节以便发现读取期间的文件增长。
        with os.fdopen(fd, "rb") as f:
            fd = -1
            raw: bytes = f.read(max_bytes + 1)
    except OSError as exc:
        raise ToolError(f'读取图片文件失败 "{display_path}": {exc}') from exc
    finally:
        if fd != -1:
            os.close(fd)

    if len(raw) > max_bytes:
        raise ToolError(f'cannot read "{display_path}": content exceeds the {max_bytes}-byte limit')

    return raw


def inspect_image_bytes(data: bytes) -> tuple[str, int, int]:
    """基于真实魔数与文件头校验图片字节，返回 `(mime, width, height)`。"""
    if data.startswith(_PNG_MAGIC):
        width, height = _parse_png(data)
        return "image/png", width, height

    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        width, height = _parse_jpeg(data)
        return "image/jpeg", width, height

    if data[:6] in (b"GIF87a", b"GIF89a"):
        width, height = _parse_gif(data)
        return "image/gif", width, height

    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        width, height = _parse_webp(data)
        return "image/webp", width, height

    raise _UnknownImageFormatError(
        "不支持或无法识别的图片格式（仅支持有效的 PNG、JPEG、GIF、WebP 文件）。"
    )


def _decode_image(data: bytes, mime: str, width: int, height: int, path: Path) -> tuple[int, int]:
    """从同一份读取结果解码首帧，返回实际画布大小。"""
    _check_image_dimensions(path, width, height)

    if mime == "image/png" and not _valid_png_pixel_checksums(data):
        raise ToolError(f'cannot read "{path}": {_INVALID_IMAGE}')

    from PIL import Image

    image_format: str = mime.removeprefix("image/").upper()
    try:
        with Image.open(BytesIO(data), formats=(image_format,)) as image:
            # GIF 首帧可能扩大文件头声明的画布，分配像素前需按实际尺寸复查。
            if image.size != (width, height):
                _check_image_dimensions(path, *image.size)

            image.load()
            return image.size
    except (OSError, ValueError, SyntaxError, EOFError, struct.error, Image.DecompressionBombError) as exc:
        raise ToolError(f'cannot read "{path}": {_INVALID_IMAGE}') from exc


def _check_image_dimensions(path: Path, width: int, height: int) -> None:
    """限制单边长度与解码后的总像素数。"""
    if width * height > IMAGE_MAX_PIXELS:
        reason = f"the image exceeds the {IMAGE_MAX_PIXELS}-pixel decoded-size limit"
    elif max(width, height) > IMAGE_MAX_DIMENSION:
        reason = f"at least one image side exceeds the {IMAGE_MAX_DIMENSION}px limit"
    else:
        return

    raise ToolError(f'cannot read "{path}": {reason}; downscale the image and read the smaller copy')


def _valid_png_pixel_checksums(data: bytes) -> bool:
    """Pillow 可解码 CRC 错误的 IDAT，单独校验像素数据块，不要求像素之后的 IEND 完整。"""
    view: memoryview = memoryview(data)
    offset: int = 33  # 文件签名和 IHDR 已由 _parse_png 校验
    while offset + 8 <= len(data):
        kind: bytes = data[offset + 4 : offset + 8]
        if kind == b"IEND":
            break

        size: int = struct.unpack_from(">I", data, offset)[0]
        crc_offset: int = offset + 8 + size
        if crc_offset + 4 > len(data):
            return False

        if kind == b"IDAT":
            expected_crc: int = struct.unpack_from(">I", data, crc_offset)[0]
            if zlib.crc32(view[offset + 4 : crc_offset]) != expected_crc:
                return False

        offset = crc_offset + 4

    return True


def _validate_image_limits(
    display_path: str,
    size: int,
    width: int,
    height: int,
    *,
    max_bytes: int,
    max_dimension: int | None,
) -> None:
    """核验图片字节数与单边像素尺寸上限，超限时抛出 ToolError。"""
    if size > max_bytes:
        raise ToolError(
            f'图片文件过大: "{display_path}" ({size} bytes，上限 {max_bytes} bytes)。'
        )
    if max_dimension is not None and (width > max_dimension or height > max_dimension):
        raise ToolError(
            f'图片尺寸超出限制: "{display_path}" ({width}x{height}，单边上限 {max_dimension} px)。'
        )


class _ToolImageCache:
    """进程内有界线程安全 LRU 图片快照缓存（同时受条目数与总字节数上限约束）。"""

    def __init__(
        self,
        *,
        max_items: int = IMAGE_CACHE_MAX_ITEMS,
        max_bytes: int = IMAGE_CACHE_MAX_BYTES,
    ) -> None:
        """初始化 LRU 容量上限与内部同步锁。"""
        self._max_items: int = max_items
        self._max_bytes: int = max_bytes
        self._lock: threading.Lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], ToolImageSnapshot] = OrderedDict()
        self._total_bytes: int = 0

    @staticmethod
    def _build_key(abs_path: Path, sha256: str) -> tuple[str, str]:
        """构造按平台大小写归一的 `(normcase_path, sha256)` 复合键。"""
        return os.path.normcase(str(abs_path)), sha256

    def get(self, abs_path: Path, sha256: str) -> ToolImageSnapshot | None:
        """命中时刷新 LRU 顺序并返回不可变快照；未命中返回 None。"""
        if not sha256:
            return None

        key: tuple[str, str] = self._build_key(abs_path, sha256)
        with self._lock:
            snapshot: ToolImageSnapshot | None = self._entries.get(key)
            if snapshot is not None:
                self._entries.move_to_end(key)
            return snapshot

    def put(self, abs_path: Path, snapshot: ToolImageSnapshot) -> None:
        """写入不可变快照，超限时按最久未用顺序淘汰旧条目。"""
        size: int = len(snapshot.data)
        if not snapshot.sha256 or self._max_items <= 0 or size > self._max_bytes:
            return

        key: tuple[str, str] = self._build_key(abs_path, snapshot.sha256)
        with self._lock:
            existing: ToolImageSnapshot | None = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes -= len(existing.data)

            while self._entries and (
                len(self._entries) >= self._max_items
                or self._total_bytes + size > self._max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= len(evicted.data)
            self._entries[key] = snapshot
            self._total_bytes += size

    def clear(self) -> None:
        """清空全部缓存条目与字节计数。"""
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


_TOOL_IMAGE_CACHE: Final[_ToolImageCache] = _ToolImageCache()


# PNG/JPEG 文件头魔数与段标记集合
_PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_PNG_BIT_DEPTHS: Final[frozenset[int]] = frozenset({1, 2, 4, 8, 16})
_PNG_COLOR_TYPES: Final[frozenset[int]] = frozenset({0, 2, 3, 4, 6})
# JPEG Start Of Frame 标记（排除 0xC4 DHT、0xC8 保留、0xCC DAC）
_JPEG_SOF_MARKERS: Final[frozenset[int]] = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
# JPEG 无长度载荷的独立标记：0x01 TEM 及 0xD0-0xD8（RST0-RST7 与 SOI）
_JPEG_STANDALONE_MARKERS: Final[frozenset[int]] = frozenset(
    {0x01, *range(0xD0, 0xD9)}
)


def _parse_png(data: bytes) -> tuple[int, int]:
    """校验 PNG 完整 IHDR 块（含字段合法性与 CRC32）并返回 `(width, height)`。"""
    if len(data) < 33 or data[8:16] != b"\x00\x00\x00\x0dIHDR":
        raise ToolError("PNG 文件头损坏或缺少完整 IHDR 块。")

    expected_crc: int = struct.unpack(">I", data[29:33])[0]
    if (zlib.crc32(data[12:29]) & 0xFFFFFFFF) != expected_crc:
        raise ToolError("PNG IHDR 校验和无效。")

    width, height = struct.unpack(">II", data[16:24])
    bit_depth, color_type, compression, filter_method, interlace = data[24:29]
    if (
        width <= 0
        or height <= 0
        or bit_depth not in _PNG_BIT_DEPTHS
        or color_type not in _PNG_COLOR_TYPES
        or compression != 0
        or filter_method != 0
        or interlace not in (0, 1)
    ):
        raise ToolError("PNG IHDR 头参数无效。")

    return width, height


def _parse_gif(data: bytes) -> tuple[int, int]:
    """校验 GIF 完整逻辑屏幕描述符并返回 `(width, height)`。"""
    if len(data) < 14:
        raise ToolError("GIF 文件头损坏或被截断。")

    width, height = struct.unpack("<HH", data[6:10])
    if width <= 0 or height <= 0:
        raise ToolError("GIF 图片尺寸无效。")

    return width, height


def _parse_webp(data: bytes) -> tuple[int, int]:
    """校验 WebP RIFF/块长度声明与 VP8/VP8L/VP8X 块头并返回 `(width, height)`。"""
    if len(data) < 20:
        raise ToolError("WebP 文件头损坏。")

    riff_size: int = struct.unpack("<I", data[4:8])[0]
    if riff_size < 12 or 8 + riff_size > len(data):
        raise ToolError("WebP RIFF 长度声明无效或文件截断。")

    chunk_type: bytes = data[12:16]
    chunk_size: int = struct.unpack("<I", data[16:20])[0]
    if chunk_size == 0 or 20 + chunk_size > len(data):
        raise ToolError("WebP 块长度声明无效或文件截断。")

    match chunk_type:
        case b"VP8 ":  # 有损格式
            if chunk_size < 10 or data[23:26] != b"\x9d\x01\x2a":
                raise ToolError("WebP (VP8) 文件头损坏。")
            raw_width, raw_height = struct.unpack("<HH", data[26:30])
            width, height = raw_width & 0x3FFF, raw_height & 0x3FFF
        case b"VP8L":  # 无损格式
            if chunk_size < 5 or data[20] != 0x2F:
                raise ToolError("WebP (VP8L) 文件头损坏。")
            bits: int = struct.unpack("<I", data[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
        case b"VP8X":  # 扩展格式（透明/动画/元数据）
            if chunk_size < 10:
                raise ToolError("WebP (VP8X) 文件头损坏。")
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
        case _:
            raise ToolError("WebP 文件头损坏或包含不支持的块格式。")

    if width <= 0 or height <= 0:
        raise ToolError("WebP 图片尺寸无效。")

    return width, height


def _parse_jpeg(data: bytes) -> tuple[int, int]:
    """扫描 JPEG 段头定位 SOF 帧（校验组件段长）并返回 `(width, height)`。"""
    # 跳过开头 2 字节 SOI 魔数（0xFF 0xD8）
    pos: int = 2
    length: int = len(data)

    while pos < length:
        if data[pos] != 0xFF:
            raise ToolError("JPEG 文件头损坏。")
        while pos < length and data[pos] == 0xFF:
            pos += 1
        if pos >= length:
            raise ToolError("JPEG 文件头截断。")

        marker: int = data[pos]
        pos += 1
        if marker == 0x00 or marker in _JPEG_STANDALONE_MARKERS:
            continue
        # 遇到 0xD9 EOI（流结束）或 0xDA SOS（熵编码扫描开始）时停止寻帧
        if marker in (0xD9, 0xDA):
            break

        if pos + 2 > length:
            raise ToolError("JPEG 段头截断。")
        segment_length: int = struct.unpack(">H", data[pos : pos + 2])[0]
        if segment_length < 2 or pos + segment_length > length:
            raise ToolError("JPEG 段长度无效或文件截断。")

        if marker in _JPEG_SOF_MARKERS:
            if segment_length < 11:
                raise ToolError("JPEG SOF 帧头损坏。")
            # SOF 偏移：+0..+1 段长、+2 精度、+3..+4 高、+5..+6 宽、+7 分量数（共 8 字节固定头）
            height, width, components = struct.unpack(">HHB", data[pos + 3 : pos + 8])
            # 每个色彩分量占 3 字节，校验段总长防止伪造或截断帧头
            if components < 1 or segment_length != 8 + 3 * components:
                raise ToolError("JPEG SOF 帧头组件结构无效。")
            if width <= 0 or height <= 0:
                raise ToolError("JPEG 图片尺寸无效。")

            return width, height

        pos += segment_length

    raise ToolError("JPEG 文件头损坏或缺少有效帧头。")
