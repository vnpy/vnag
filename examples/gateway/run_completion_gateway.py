"""演示使用 CompletionGateway 调用 OpenAI Chat Completions 兼容接口。"""

from typing import Any

from vnag.utility import load_json
from vnag.constant import Role
from vnag.object import Message, ModelInfo, Request, Response, ToolSchema
from vnag.gateways.completion_gateway import CompletionGateway


def main() -> None:
    """加载配置并依次演示模型列举、阻塞调用、工具调用与流式输出。"""
    # 读取配置文件
    setting: dict[str, Any] = load_json("connect_openai.json")
    if not setting:
        print("错误：未找到有效的 connect_openai.json 配置文件。")
        print("请在 .vnag 目录下创建该文件，并填入您的 OpenAI 兼容 API 配置。")
        return

    # 创建并初始化接口实例
    gateway: CompletionGateway = CompletionGateway()
    if not gateway.init(setting):
        print("错误：CompletionGateway 初始化失败，请检查 connect_openai.json 配置。")
        return

    # 列出支持模型
    model_infos: list[ModelInfo] = gateway.list_models()
    model_infos.sort(key=lambda x: x.id)
    for info in model_infos:
        print(info.id)

    # 创建请求对象
    request: Request = Request(
        model="gpt-4o",
        messages=[
            Message(role=Role.USER, content="Hello, World!"),
        ],
        temperature=0,
        max_tokens=100,
    )

    # 调用接口并输出结果
    response: Response = gateway.invoke(request)

    print(response.content)
    print(response.usage)

    # 定义工具
    get_weather_schema: ToolSchema = ToolSchema(
        name="get_current_weather",
        description="获取指定地点的当前天气情况",
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市和省份，例如：上海, 北京",
                },
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    )

    # 创建工具调用请求
    tool_request: Request = Request(
        model="gpt-4o",
        messages=[Message(role=Role.USER, content="上海今天天气如何?")],
        tool_schemas=[get_weather_schema],
    )

    # 调用接口
    tool_response: Response = gateway.invoke(tool_request)

    # 打印工具调用结果
    if tool_response.message and tool_response.message.tool_calls:
        print("工具调用:")
        for call in tool_response.message.tool_calls:
            print(f"  ID: {call.id}")
            print(f"  Name: {call.name}")
            if call.parse_error:
                print(f"  参数解析失败: {call.parse_error}")
            else:
                print(f"  Arguments: {call.arguments}")
    else:
        print("模型回复:")
        print(tool_response.content)

    print(f"用量统计: {tool_response.usage}")

    # 流式调用并输出结果
    stream_request: Request = Request(
        model="gpt-4o",
        messages=[
            Message(
                role=Role.USER,
                content="Give me an introduction of Python programming language"
            ),
        ],
        temperature=1,
        max_tokens=10000,
    )

    for chunk in gateway.stream(stream_request):
        if chunk.content:
            print(chunk.content, end="", flush=True)

        if chunk.finish_reason:
            print(f"\n结束原因: {chunk.finish_reason.value}")

        if chunk.usage:
            print(f"\n用量统计: {chunk.usage}")


if __name__ == "__main__":
    main()
