"""
演示通过 AgentTool 将子智能体封装为工具并供主智能体调用的 Multi-Agent 协作模式。

运行前请在 .vnag/connect_openai.json 中配置接口参数。
"""

from typing import Any

from vnag.agent import AgentTool, TaskAgent
from vnag.engine import AgentEngine
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.object import ModelInfo, Profile, ToolSchema
from vnag.utility import load_json


def _stream_print(agent: TaskAgent, prompt: str) -> None:
    """流式输出单轮助手回复。"""
    for delta in agent.stream(prompt):
        if delta.content:
            print(delta.content, end="", flush=True)
    print("\n")


def main() -> None:
    """初始化引擎并演示通过 AgentTool 实现主从多智能体协作。"""
    setting: dict[str, Any] = load_json("connect_openai.json")
    if not setting:
        print("错误：未找到有效的 connect_openai.json 配置文件。")
        print("请在 .vnag 目录下创建该文件，并填入您的 OpenAI API 配置。")
        return

    gateway = CompletionGateway()
    if not gateway.init(setting):
        print("错误：OpenAI 网关初始化失败，请检查 connect_openai.json 配置。")
        return

    engine = AgentEngine(gateway)
    try:
        engine.init()

        all_models: list[ModelInfo] = engine.list_models()
        print(f"可用模型数量: {len(all_models)}")
        for model in all_models[:10]:
            print(f"  - {model}")

        model_name: str = "qwen/qwen-max"

        # 创建专职翻译的子智能体并封装为 agent_translator 工具
        sub_profile = Profile(
            name="翻译助手",
            prompt="你是一个专业的翻译助手，擅长中英文互译。请根据用户的请求进行翻译，只返回翻译结果，不要添加额外的解释。",
            tools=[],
            temperature=0,
            max_tokens=2000,
            max_iterations=1,
        )
        translator_tool = AgentTool(
            engine=engine,
            profile=sub_profile,
            model=model_name,
            name="translator",
            description="专业翻译助手，可以进行中英文互译",
        )
        engine.register_tool(translator_tool)

        all_tools: list[ToolSchema] = engine.get_tool_schemas()
        print(f"\n注册 AgentTool 后可用工具数量: {len(all_tools)}")

        # 创建主控智能体并授权调用 agent_translator
        main_profile = Profile(
            name="主控智能体",
            prompt="你是一个智能助手，当用户需要翻译时，请调用翻译助手工具来完成任务。",
            tools=["agent_translator"],
            temperature=0,
            max_tokens=10000,
            max_iterations=5,
        )
        main_agent: TaskAgent = engine.create_agent(main_profile)
        main_agent.set_model(model_name)
        print(f"当前配置: {main_agent.profile.name} | 模型: {main_agent.model} | ID: {main_agent.id}")

        print("\n--- 中译英 ---\n")
        _stream_print(main_agent, "请帮我把这句话翻译成英文：人工智能正在改变世界。")

        print("\n--- 英译中 ---\n")
        _stream_print(
            main_agent,
            "请把这句话翻译成中文：The future belongs to those who believe in the beauty of their dreams.",
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
