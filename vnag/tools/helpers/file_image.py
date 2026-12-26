"""纯标准库本地图片校验、受限读取与进程内不可变字节快照缓存（支持 PNG、JPEG、GIF、WebP，零第三方依赖）。"""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import struct
import threading
from typing import Final
import zlib

from ...constant import AttachmentKind
from ...object import Attachment, ToolError, ToolOutput
from ...policy import PathAccessError, PathPolicy, resolve_path_policy
from .file_patch import ensure_regular_file

# 单图上限、进程内 LRU 缓存容量与失效占位标记
IMAGE_MAX_BYTES: Final[int] = 5 * 1024 * 1024  # 单位：字节（5 MiB）
IMAGE_CACHE_MAX_ITEMS: Final[int] = 32  # 单位：条目数
IMAGE_CACHE_MAX_BYTES: Final[int] = 64 * 1024 * 1024  # 单位：字节（64 MiB）
UNAVAILABLE_IMAGE_MARKER: Final[str] = "[historical image attachment unavailable:"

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

    raise ToolError(
        "不支持或无法识别的图片格式（仅支持有效的 PNG、JPEG、GIF、WebP 文件）。"
    )


@dataclass(frozen=True, slots=True)
class ToolImageSnapshot:
    """不可变的本地工具图片字节与元数据快照。"""

    data: bytes
    mime: str
    width: int
    height: int
    sha256: str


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


def load_tool_image_bytes(
    path: str,
    *,
    policy: PathPolicy | None = None,
    max_bytes: int = IMAGE_MAX_BYTES,
    max_dimension: int | None = None,
) -> tuple[Path, bytes, str, int, int]:
    """
    经 PathPolicy 受限读取并校验本地图片，返回 `(abs_path, raw_bytes, mime, width, height)`。

    工具初读与网关出站重放共用此受限入口；未绑定显式 PathPolicy 时复用 `resolve_path_policy()`
    默认锚定当前工作目录，持续硬拒绝 `~/.vnag`、工作区 `.vnag`、`connect_*.json` 与越界符号链接；
    打开阶段使用防跟随/非阻塞标志并经 `os.fstat` 核验普通文件与 `(st_dev, st_ino)` 一致性。
    """
    if not path:
        raise ValueError("附件必须设置 path")

    active_policy: PathPolicy = resolve_path_policy(policy)
    abs_path: Path = active_policy.resolve(path, "read")
    display_path: str = str(abs_path)
    path_stat: os.stat_result = ensure_regular_file(abs_path, display_path)

    # 打开阶段防符号链接跟随与 FIFO 阻塞，并基于实际 fd 核验身份与大小上限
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
            raise ToolError(f'路径 "{display_path}" 不是普通文件。')

        # 核验打开前后 (st_dev, st_ino) 一致，防止路径校验后到 open 之间的 TOCTOU 文件替换
        if (
            path_stat.st_ino
            and fd_stat.st_ino
            and (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino)
        ):
            raise ToolError(f'图片文件在读取期间发生变化: "{display_path}"')

        # 读入内存前按 fd 大小预检，拒绝空文件与超限大文件
        if fd_stat.st_size == 0:
            raise ToolError(f'图片文件为空: "{display_path}"')
        if fd_stat.st_size > max_bytes:
            raise ToolError(
                f'图片文件过大: "{display_path}" ({fd_stat.st_size} bytes，上限 {max_bytes} bytes)。'
            )

        # 移交 fd 所有权给文件对象（立即置 -1 避免 finally 重复关闭），限长多读 1 字节兜底检测并发增长
        with os.fdopen(fd, "rb") as f:
            fd = -1
            raw: bytes = f.read(max_bytes + 1)
    except OSError as exc:
        raise ToolError(f'读取图片文件失败 "{display_path}": {exc}') from exc
    finally:
        if fd != -1:
            os.close(fd)

    if not raw:
        raise ToolError(f'图片文件为空: "{display_path}"')
    if len(raw) > max_bytes:
        raise ToolError(
            f'图片文件过大: "{display_path}" (超过上限 {max_bytes} bytes)。'
        )

    # 解析真实魔数与像素头并复核字节数与单边尺寸上限
    mime, width, height = inspect_image_bytes(raw)
    _validate_image_limits(
        display_path,
        len(raw),
        width,
        height,
        max_bytes=max_bytes,
        max_dimension=max_dimension,
    )
    return abs_path, raw, mime, width, height


def resolve_tool_image_bytes(
    attachment: Attachment,
    *,
    policy: PathPolicy | None = None,
    max_bytes: int = IMAGE_MAX_BYTES,
    max_dimension: int | None = None,
) -> ToolImageSnapshot | None:
    """
    解析历史工具图片附件供网关出站重放：先经 PathPolicy 鉴权并查不可变快照缓存，未命中再回落读盘。

    当文件缺失、移动、损坏、越界或与 `attachment.sha256` 不一致时返回 None 供网关优雅降级；
    若图像本身有效（命中缓存或磁盘摘要匹配）但超出网关专属 `max_bytes` / `max_dimension` 上限，
    仍显式抛出 ToolError 防止静默超限。
    """
    if not attachment.path:
        raise ValueError("附件必须设置 path")

    # 阶段 1：按 PathPolicy 鉴权并解析规范路径
    active_policy: PathPolicy = resolve_path_policy(policy)
    try:
        abs_path: Path = active_policy.resolve(attachment.path, "read")
    except PathAccessError:
        return None

    # 阶段 2：优先查进程内不可变快照缓存，命中时直接复核网关专属限制并返回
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

    # 缓存未命中时按全局 5 MiB 上限读盘校验，先区分原件失效/篡改，再复核网关专属限制
    try:
        disk_path, raw, mime, width, height = load_tool_image_bytes(
            attachment.path,
            policy=active_policy,
            max_bytes=IMAGE_MAX_BYTES,
        )
    except (ToolError, PathAccessError):
        return None

    # 阶段 3：校验磁盘摘要防篡改、复核网关上限并回填缓存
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


def read_image(
    path: str,
    policy: PathPolicy,
    *,
    max_bytes: int = IMAGE_MAX_BYTES,
) -> ToolOutput:
    """
    经 PathPolicy 读取并校验本地图片文件，写入不可变快照缓存并返回带路径与摘要的 ToolOutput。

    仅在进程内有界 LRU 缓存不可变字节快照，Session 持久化仅保留规范路径与 sha256 摘要，不写入 base64。
    """
    abs_path, raw, mime, width, height = load_tool_image_bytes(
        path,
        policy=policy,
        max_bytes=max_bytes,
    )

    digest: str = hashlib.sha256(raw).hexdigest()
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
        content=f"已读取图片: {display_path}\n格式: {mime} ({width}x{height}, {len(raw)} bytes)",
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
