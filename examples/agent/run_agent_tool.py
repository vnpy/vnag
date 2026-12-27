"""
演示宿主注册固定翻译角色，主智能体通过 delegate 派发翻译任务。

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
    """注册固定翻译角色并引导主智能体通过 delegate 调用。"""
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

        # 注册专职翻译角色，绑定固定 Profile 和模型。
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
        print(f"\n宿主本地工具目录数量: {len(all_tools)}")

        # 只授予固定角色权限，模型通过 delegate 选择该角色。
        main_profile = Profile(
            name="主控智能体",
            prompt="用户需要翻译时，调用 delegate，指定 agent 为 agent_translator，并在 task 里提供原文和目标语言。",
            tools=[translator_tool.name],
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
