"""第 15 章。用匿名管道和内存流在同一进程内完成 ACP stdio 对话。"""

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

from vnag.acp.server import AcpServer
from vnag.acp.transport import StdioJsonRpcTransport
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Request, Response, Usage
from vnag.tracer import setup_logging


class GreetingGateway(BaseGateway):
    """用两帧正文演示 ACP 增量通知。"""

    default_name: str = "offline"

    def init(self, setting: dict[str, Any]) -> bool:
        """无需外部服务。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """返回本地问候模型。"""
        return [ModelInfo(id="greeting")]

    def invoke(self, request: Request) -> Response:
        """为单步阻塞调用返回固定回复，示例主流程使用 stream()。"""
        return Response(id="title", content="离线问候", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """按顺序发送问候语和结束帧。"""
        yield Delta(id="reply", content="你好，")
        yield Delta(id="reply", content="ACP！", finish_reason=FinishReason.STOP)


class ReplyStream(BytesIO):
    """把服务端每次刷新的 NDJSON 字节交给客户端读取。"""

    def __init__(self) -> None:
        """创建线程间的回复队列。"""
        super().__init__()
        self.frames: Queue[bytes] = Queue()

    def flush(self) -> None:
        """传输层每写完一帧就刷新一次。"""
        self.frames.put(self.getvalue())
        self.seek(0)
        self.truncate()


def run_client(writer: BinaryIO, replies: ReplyStream, workspace: Path) -> None:
    """串行发送请求，在对应响应到来之前逐条展示通知。"""
    def request(number: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        frame = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
        writer.write((json.dumps(frame) + "\n").encode())
        writer.flush()
        while True:
            reply = json.loads(replies.frames.get(timeout=10))
            if reply.get("method") == "session/update":
                print("session/update", json.dumps(reply["params"]["update"], ensure_ascii=False))
                continue
            if reply.get("id") != number or "error" in reply:
                raise RuntimeError(f"{method} 收到意外回复 {reply}")
            result = reply.get("result")
            if not isinstance(result, dict):
                raise ValueError(f"{method} 缺少结果对象")
            return result

    handshake = request(1, "initialize", {"protocolVersion": 1})
    print("initialize", handshake["protocolVersion"])
    session = request(2, "session/new", {"cwd": str(workspace), "mcpServers": []})
    print("session/new", session["sessionId"])
    result = request(3, "session/prompt", {
        "sessionId": session["sessionId"],
        "prompt": [{"type": "text", "text": "你好"}],
    })
    print("session/prompt", json.dumps(result, ensure_ascii=False))


def run_server(engine: AgentEngine, workspace: Path) -> None:
    """客户端关闭管道写端后，服务端读到 EOF 并收尾。"""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader, ReplyStream() as replies, ThreadPoolExecutor(max_workers=1) as pool:
        # 写端必须先于线程池关闭，异常退出客户端时也要让服务端读到 EOF。
        with os.fdopen(write_fd, "wb") as writer:
            transport = StdioJsonRpcTransport(reader, replies)
            server = AcpServer(engine, transport, default_model="greeting", permission_mode="read_only")
            task = pool.submit(server.serve_forever)
            run_client(writer, replies, workspace)
        task.result()


def main() -> None:
    """隔离运行目录与会话工作区，并关闭控制台日志。"""
    setup_logging(enable_console=False)
    with TemporaryDirectory() as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        with closing(AgentEngine(GreetingGateway(), home_dir=Path(directory) / "home")) as engine:
            engine.init()
            run_server(engine, workspace)


if __name__ == "__main__":
    main()
