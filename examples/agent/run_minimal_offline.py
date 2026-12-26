"""
零 API Key 最小离线示例：演示 Profile → AgentEngine → TaskAgent.stream() 完整闭环。

无需配置任何大模型密钥或网络，全部运行目录隔离在临时目录中，不触碰用户真实的 `~/.vnag/`。
适合初学者第一次运行并按断点通读 `object.py → gateway.py → engine.py → agent.py`。
"""

from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vnag.constant import DeltaEvent, FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import tool
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy


@tool(concurrency_safe=True)
def add_numbers(a: int, b: int) -> str:
    """计算两个整数之和并返回字符串结果。"""
    return str(a + b)


class _DemoGateway(BaseGateway):
    """两步离线演示网关：首轮请求触发一次工具调用，二轮基于工具结果流式作答。"""

    default_name: str = "Demo"

    def init(self, setting: dict[str, Any]) -> bool:
        """离线示例无需外部连接，直接返回初始化成功。"""
        return True

    def invoke(self, request: Request) -> Response:
        """阻塞调用接口（离线示例主路径走 stream）。"""
        return Response(id="demo-0", content="离线演示完成。", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """根据最后一条消息是否含 tool_results 模拟两步 ReAct 流式响应。"""
        last_message = request.messages[-1]
        if last_message.tool_results:
            answer = f"工具 add_numbers 返回 {last_message.tool_results[0].content}，所以答案是 42。"
            yield Delta(id="demo-2", content=answer)
            yield Delta(id="demo-2", finish_reason=FinishReason.STOP, usage=Usage(input_tokens=30, output_tokens=18))
            return

        yield Delta(
            id="demo-1",
            tool_calls=[ToolCall(id="call-1", name="add_numbers", arguments={"a": 19, "b": 23})],
            finish_reason=FinishReason.TOOL_CALLS,
            usage=Usage(input_tokens=20, output_tokens=10),
        )

    def list_models(self) -> list[ModelInfo]:
        """返回演示用本地模型元数据。"""
        return [ModelInfo(id="demo-model", provider="demo", name="Demo Model", context_window=32_768)]


def main() -> None:
    """在隔离临时目录内运行一次完整的离线 ReAct 对话。"""
    gateway = _DemoGateway()
    gateway.init({})

    with TemporaryDirectory(prefix="vnag_minimal_offline_") as temp_dir:
        workspace = Path(temp_dir)
        home = workspace / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        engine = AgentEngine(gateway, home_dir=home, path_policy=policy)
        try:
            engine.init()
            engine.register_tool(add_numbers)

            profile = Profile(
                name="离线演示助手",
                prompt="你是一个简洁的演示助手，需要计算时请调用 add_numbers 工具。",
                tools=["add_numbers"],
            )
            agent = engine.create_agent(profile)
            agent.set_model("demo-model")

            for delta in agent.stream("请帮我计算 19 + 23"):
                if delta.event == DeltaEvent.TOOL_START:
                    print(f"[工具开始] {delta.payload.get('name')}")
                elif delta.event == DeltaEvent.TOOL_END:
                    print(f"[工具结束] {delta.payload.get('name')} (success={delta.payload.get('success')})")
                elif delta.content:
                    print(delta.content, end="", flush=True)
            print()
        finally:
            engine.close()


if __name__ == "__main__":
    main()
