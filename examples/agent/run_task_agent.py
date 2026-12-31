"""
演示 AgentEngine 和 TaskAgent 结合本地工具与 MCP 工具的核心用法。

运行前请在 .vnag/connect_openai.json 中配置接口参数，并按需在 .vnag/mcp_config.json 中配置 MCP 服务器。
"""

from typing import Any

from vnag.agent import TaskAgent
from vnag.engine import AgentEngine
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.object import ModelInfo, Profile, SessionMeta, ToolSchema
from vnag.profile import SHELL_TOOL
from vnag.utility import load_json


def _stream_print(agent: TaskAgent, prompt: str) -> None:
    """流式输出单轮助手回复。"""
    for delta in agent.stream(prompt):
        if delta.content:
            print(delta.content, end="", flush=True)
    print("\n")


def main() -> None:
    """初始化引擎并演示 TaskAgent 调用本地工具与 MCP 工具。"""
    # 缺失配置文件时 load_json 返回空字典，需同时校验配置与初始化结果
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

        # 列出当前可用模型、Profile、会话元数据（不解析全量历史）与工具，便于填写下方参数
        print("\n" + "=" * 50 + "\n现有资源列表\n" + "=" * 50)

        all_models: list[ModelInfo] = engine.list_models()
        print(f"\n可用模型数量: {len(all_models)}")
        for model in all_models:
            print(f"  - {model}")

        all_profiles: list[Profile] = engine.get_all_profiles()
        print(f"\n已有配置数量: {len(all_profiles)}")
        for profile_item in all_profiles:
            print(f"  - {profile_item.name}")

        all_metas: list[SessionMeta] = engine.list_session_metas()
        print(f"\n已有会话数量: {len(all_metas)}")
        for meta in all_metas:
            print(f"  - {meta.name} (ID: {meta.id})")

        all_tools: list[ToolSchema] = engine.get_tool_schemas()
        print(f"\n可用工具数量: {len(all_tools)}")
        for schema in all_tools:
            print(f"  - {schema.name}: {schema.description}")

        # 可根据上方列表调整目标配置与模型名称
        profile_name: str = "任务型智能体"
        model_name: str = "qwen/qwen-max"
        agent_id: str = ""

        profile = Profile(
            name=profile_name,
            prompt="你是一个智能的任务型助理，能够根据用户需求调用本地工具和MCP工具来完成任务。",
            tools=[
                "glob",
                "read",
                SHELL_TOOL,
                "job_list",
                "job_output",
                "job_kill",
                "filesystem_list_directory",
            ],
            temperature=0,
            max_tokens=10000,
            max_iterations=10,
        )
        if not engine.get_profile(profile.name):
            engine.add_profile(profile)

        agent: TaskAgent | None = engine.get_agent(agent_id) if agent_id else None
        if agent is None:
            if agent_id:
                print(f"未找到智能体 {agent_id}，创建新的智能体")
            agent = engine.create_agent(profile)

        agent.set_model(model_name)
        print(f"\n当前配置: {agent.profile.name} | 模型: {agent.model} | ID: {agent.id}")

        print("\n--- 测试调用本地工具 ---\n")
        _stream_print(agent, "查找当前目录下的 Python 文件并查看 Python 版本。")

        print("\n--- 测试调用 MCP 工具 ---\n")
        _stream_print(agent, "列出当前目录下的所有文件和文件夹。")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
