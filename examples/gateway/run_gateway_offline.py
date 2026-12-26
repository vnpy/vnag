"""第 3 章。用离线网关对比完整回复、增量帧和工具参数错误。"""

from collections.abc import Generator
from typing import Any

from vnag.constant import FinishReason, Role
from vnag.gateway import BaseGateway, build_tool_call
from vnag.object import Delta, Message, ModelInfo, Request, Response, Usage


class EchoGateway(BaseGateway):
    """把最后一条消息原样返回，无需连接模型服务。"""

    default_name: str = "offline"

    def init(self, setting: dict[str, Any]) -> bool:
        """离线网关无需配置。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """声明一个本地回显模型。"""
        return [ModelInfo(id="echo", provider=self.default_name)]

    def invoke(self, request: Request) -> Response:
        """一次返回完整正文和停止原因。"""
        return Response(
            id="reply", content=request.messages[-1].content,
            finish_reason=FinishReason.STOP, usage=Usage(),
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """逐字发送正文，最后一帧仅报告停止原因和用量。"""
        for character in request.messages[-1].content:
            yield Delta(id="reply", content=character)
        yield Delta(id="reply", finish_reason=FinishReason.STOP, usage=Usage())


def main() -> None:
    """对同一请求调用两种接口，再模拟厂商发来的残缺工具参数。"""
    gateway = EchoGateway()
    gateway.init({})
    request = Request(
        model=gateway.list_models()[0].id,
        messages=[Message(role=Role.USER, content="你好")],
    )
    print("invoke:", gateway.invoke(request).content)
    for delta in gateway.stream(request):
        print("Delta:", delta.content or delta.finish_reason)

    # 参数解析失败时必须检查 parse_error，不能把空 arguments 当作无参调用。
    call = build_tool_call("call-1", "read", '{"path":')
    if call.parse_error:
        print("ToolCall.parse_error:", call.parse_error)


if __name__ == "__main__":
    main()
