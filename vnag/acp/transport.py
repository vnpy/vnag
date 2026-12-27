"""纯同步线程安全 NDJSON stdio JSON-RPC 2.0 传输层。"""

from contextlib import suppress
from dataclasses import dataclass, field
import json
import threading
from typing import Any, BinaryIO, Never

from ..gateway import sanitize_diagnostic
from .protocol import (
    INTERNAL_ERROR,
    MAX_FRAME_BYTES,
    PARSE_ERROR,
    AcpRpcError,
)


@dataclass(slots=True)
class _PendingOutbound:
    """服务端发往客户端的在途 JSON-RPC 反向请求等待槽。"""

    event: threading.Event = field(default_factory=threading.Event)  # 主读线程收到响应或停机时置位
    result: Any = None  # 客户端正常返回时的 result 字段
    error: dict[str, Any] | None = None  # 客户端返回 JSON-RPC error 对象
    cancelled_reason: str | None = None  # 连接关闭或停机强醒时的取消原因


class StdioJsonRpcTransport:
    """
    基于字节流的线程安全 NDJSON JSON-RPC 2.0 传输通道。

    出站写入统一经 `_write_lock` 串行落盘并立即 flush；服务端反向请求（如
    `session/request_permission`、`elicitation/create`）使用独立字符串前缀 ID
    与客户端入站 ID 分域，通过条件事件表由主读线程唤醒等待中的工作线程。
    """

    def __init__(
        self,
        read_stream: BinaryIO,
        write_stream: BinaryIO,
        *,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        """初始化读写字节流、写锁与出站反向请求关联表。"""
        # 底层二进制协议通道与单帧大小保护阈值
        self._read_stream: BinaryIO = read_stream
        self._write_stream: BinaryIO = write_stream
        self._max_frame_bytes: int = max_frame_bytes

        # 并发锁与反向请求关联表（_write_lock 串行出站写；_pending_lock 保护在途等待槽）
        self._write_lock: threading.Lock = threading.Lock()
        self._pending_lock: threading.Lock = threading.Lock()
        self._pending: dict[str, _PendingOutbound] = {}  # vnag-<seq> -> 等待槽
        self._outbound_seq: int = 0  # 出站反向请求单调递增序号

        # 读写半关闭状态：EOF 先置 _read_closed，停机完成后再置 _write_closed
        self._read_closed: bool = False
        self._write_closed: bool = False

    @property
    def closed(self) -> bool:
        """传输通道读写是否均已关闭。"""
        return self._read_closed and self._write_closed

    @property
    def write_closed(self) -> bool:
        """判断出站通道是否已关闭。"""
        return self._write_closed

    def read_message(self) -> dict[str, Any] | None:
        """读取并解析下一条 NDJSON 帧；遇 EOF 返回 None，超长或非法 JSON 抛出 AcpRpcError。"""
        while True:
            raw_line: bytes = self._read_bounded_line()
            if not raw_line:
                self._read_closed = True
                return None

            stripped: bytes = raw_line.strip()
            if not stripped:
                continue

            try:
                text: str = stripped.decode("utf-8")
                parsed: Any = json.loads(text, parse_constant=_reject_json_constant)
            except (UnicodeDecodeError, ValueError) as exc:
                raise AcpRpcError(
                    PARSE_ERROR,
                    sanitize_diagnostic(f"无效的 JSON-RPC 帧: {exc}"),
                ) from exc

            if not isinstance(parsed, dict):
                raise AcpRpcError(PARSE_ERROR, "JSON-RPC 帧顶层必须为 JSON 对象")

            return parsed

    def send_response(self, msg_id: int | str, result: Any) -> bool:
        """发送 JSON-RPC 2.0 成功响应。"""
        return self._write_payload({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": result,
        })

    def send_error(
        self,
        msg_id: int | str | None,
        code: int,
        message: str,
        *,
        data: Any = None,
    ) -> bool:
        """发送 JSON-RPC 2.0 错误响应（对错误消息自动脱敏）。"""
        error_obj: dict[str, Any] = {
            "code": code,
            "message": sanitize_diagnostic(message),
        }
        if data is not None:
            error_obj["data"] = data

        return self._write_payload({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": error_obj,
        })

    def send_notification(self, method: str, params: dict[str, Any]) -> bool:
        """发送无 ID 的 JSON-RPC 2.0 单向通知（如 `session/update`）。"""
        return self._write_payload({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        })

    def send_request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
    ) -> Any:
        """发送服务端→客户端反向请求并同步阻塞等待响应，支持外部取消与超时保护。"""
        # 阶段 1：在发送前先登记等待槽，避免客户端极速回包时主读线程找不到目标槽
        with self._pending_lock:
            if self._read_closed or self._write_closed:
                raise AcpRpcError(INTERNAL_ERROR, "ACP 连接已关闭")

            self._outbound_seq += 1
            request_id: str = f"vnag-{self._outbound_seq}"
            slot = _PendingOutbound()
            self._pending[request_id] = slot

        try:
            # 阶段 2：写出反向请求帧
            written: bool = self._write_payload({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            })
            if not written:
                raise AcpRpcError(INTERNAL_ERROR, f"发送反向请求 {method} 失败：传输通道已断开")

            # 阶段 3：短步长轮询等待响应、会话取消或超时，保证取消响应及时
            remaining: float | None = timeout
            poll_step: float = 0.05
            while not slot.event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    raise AcpRpcError(INTERNAL_ERROR, "反向请求已随会话取消")
                if self._read_closed or self._write_closed:
                    raise AcpRpcError(INTERNAL_ERROR, "ACP 连接已关闭")

                wait_slice: float = poll_step if remaining is None else min(poll_step, remaining)
                if slot.event.wait(timeout=wait_slice):
                    break

                if remaining is not None:
                    remaining -= wait_slice
                    if remaining <= 0:
                        raise AcpRpcError(INTERNAL_ERROR, f"等待客户端响应 {method} 超时")

            # 阶段 4：按结果或错误返回给调用方（唤醒后仍复核取消态，防取消先到且响应紧随到达）
            if cancel_event is not None and cancel_event.is_set():
                raise AcpRpcError(INTERNAL_ERROR, "反向请求已随会话取消")
            if slot.cancelled_reason is not None:
                raise AcpRpcError(INTERNAL_ERROR, slot.cancelled_reason)
            if slot.error is not None:
                code_raw: Any = slot.error.get("code", INTERNAL_ERROR)
                code: int = (
                    code_raw
                    if isinstance(code_raw, int) and not isinstance(code_raw, bool)
                    else INTERNAL_ERROR
                )
                error_message: str = str(slot.error.get("message") or f"客户端拒绝了 {method}")
                raise AcpRpcError(code, error_message, data=slot.error.get("data"))

            return slot.result
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def resolve_response(
        self,
        msg_id: int | str,
        *,
        result: Any = None,
        error: dict[str, Any] | None = None,
    ) -> bool:
        """由主读线程调用：按出站请求 ID 一次性认领并唤醒等待中的反向请求线程，忽略重复回复。"""
        key: str = str(msg_id)
        with self._pending_lock:
            slot: _PendingOutbound | None = self._pending.pop(key, None)
            if slot is None or slot.event.is_set():
                return False

            slot.result = result
            slot.error = error
            slot.event.set()
            return True

    def cancel_all_pending(self, reason: str = "ACP 连接已关闭") -> None:
        """读通道关闭或停机时立即唤醒全部阻塞中的反向请求（仍允许写出已就绪的最终响应）。"""
        with self._pending_lock:
            self._read_closed = True
            for slot in self._pending.values():
                if not slot.event.is_set():
                    slot.cancelled_reason = reason
                    slot.event.set()

    def close(self) -> None:
        """幂等关闭读写状态并唤醒在途等待（不强行关闭调用方注入的底层流）。"""
        with suppress(Exception):
            self.cancel_all_pending("ACP 传输通道已关闭")
        with self._write_lock:
            self._write_closed = True

    def _read_bounded_line(self) -> bytes:
        """按上限分块读取单行 NDJSON，超限时丢弃该行剩余字节并抛出 PARSE_ERROR。"""
        limit: int = self._max_frame_bytes
        chunk: bytes = self._read_stream.readline(limit + 1)
        if not chunk:
            return b""
        if len(chunk) <= limit or chunk.endswith(b"\n"):
            return chunk

        # 单行超过帧上限：排空至本行换行符，防止残余字节污染下一帧解析
        while True:
            discard: bytes = self._read_stream.readline(65_536)
            if not discard or discard.endswith(b"\n"):
                break

        raise AcpRpcError(PARSE_ERROR, f"JSON-RPC 单帧超过上限 ({limit} 字节)")

    def _write_payload(self, payload: dict[str, Any]) -> bool:
        """在写锁保护下完整写出单行 UTF-8 NDJSON（循环兜底防无缓冲短写）并 flush。"""
        encoded: bytes = (
            json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")

        with self._write_lock:
            if self._write_closed:
                return False

            try:
                view = memoryview(encoded)
                written_total: int = 0
                while written_total < len(encoded):
                    written_bytes: int | None = self._write_stream.write(view[written_total:])
                    if not written_bytes:
                        self._write_closed = True
                        return False
                    written_total += written_bytes

                self._write_stream.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                self._write_closed = True
                return False


def _reject_json_constant(token: str) -> Never:
    """拒绝非标准 JSON 常量（NaN / Infinity / -Infinity）。"""
    raise ValueError(f"包含非标准 JSON 常量: {token}")
