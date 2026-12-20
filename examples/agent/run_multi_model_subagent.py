"""演示单引擎多 Gateway 注册表与并发只读 subagent（实网模式可配合源码 skills/ 中的 ask-all / dev-flow）。"""

import argparse
from collections.abc import Generator
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Any

from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.utility import load_json


@contextmanager
def _isolated_env(root: Path) -> Generator[None]:
    """临时隔离用户主目录与当前工作目录，确保离线演示零触碰真实 ~/.vnag。"""
    keys: tuple[str, ...] = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")
    saved_env: dict[str, str | None] = {k: os.environ.get(k) for k in keys}
    saved_cwd: str = os.getcwd()
    try:
        os.environ["HOME"] = str(root)
        os.environ["USERPROFILE"] = str(root)
        drive, tail = os.path.splitdrive(str(root))
        if drive:
            os.environ["HOMEDRIVE"] = drive
            os.environ["HOMEPATH"] = tail or "\\"
        os.chdir(root)
        yield
    finally:
        os.chdir(saved_cwd)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _OfflineDemoGateway(BaseGateway):
    """用于 --offline 模式演示多网关并行只读 subagent 编排的离线桩网关。"""

    default_name: str = "OfflineDemo"
    default_setting: dict[str, Any] = {}

    def __init__(self, name: str, model_id: str, role_hint: str) -> None:
        """初始化离线桩网关名称、模型与回复风格。"""
        super().__init__()
        self.gateway_name = name
        self._model_id: str = model_id
        self._role_hint: str = role_hint

    def init(self, setting: dict[str, Any]) -> bool:
        """离线桩网关无需密钥，直接初始化成功。"""
        return True

    def invoke(self, request: Request) -> Response:
        """返回固定演示响应。"""
        return Response(
            id=f"{self.gateway_name}-invoke",
            content=f"[{self.gateway_name}/{request.model}] {self._role_hint}",
            usage=Usage(input_tokens=10, output_tokens=12),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """在主控首轮并发扇出两个只读子代理，次轮校验工具结果并汇总。"""
        if self.gateway_name != "primary":
            yield Delta(
                id=f"{self.gateway_name}-stream",
                content=f"[{self.gateway_name}/{request.model}] {self._role_hint}",
                usage=Usage(input_tokens=12, output_tokens=16),
                finish_reason=FinishReason.STOP,
            )
            return

        last_msg: Message = request.messages[-1]
        if not last_msg.tool_results:
            yield Delta(
                id="lead-1",
                tool_calls=[
                    ToolCall(
                        id="sub-1",
                        name="subagent-tools_subagent",
                        arguments={
                            "task": "从风险控制角度评估 ATR 跟踪止损的利弊",
                            "gateway": "risk_model",
                            "model": "deepseek-reasoner",
                            "read_only": True,
                        },
                    ),
                    ToolCall(
                        id="sub-2",
                        name="subagent-tools_subagent",
                        arguments={
                            "task": "从实盘滑点与执行角度评估 ATR 跟踪止损的利弊",
                            "gateway": "exec_model",
                            "model": "claude-sonnet",
                            "read_only": True,
                        },
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            return

        failed: list[str] = [
            f"{tr.name}: {tr.content}" for tr in last_msg.tool_results if tr.is_error
        ]
        if failed:
            yield Delta(
                id="lead-2",
                content="子代理调用失败：\n" + "\n".join(failed),
                usage=Usage(input_tokens=40, output_tokens=20),
                finish_reason=FinishReason.STOP,
            )
            return

        summary: str = "\n".join(f"- {tr.content}" for tr in last_msg.tool_results)
        yield Delta(
            id="lead-2",
            content=f"综合多模型并行圆桌意见：\n{summary}\n\n裁决：采用 2.2x ATR 跟踪止损并加入波动率过滤。",
            usage=Usage(input_tokens=40, output_tokens=30),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        """返回静态演示模型元数据。"""
        return [ModelInfo(id=self._model_id, provider=self.gateway_name, name=self._model_id)]


def run_offline_demo() -> None:
    """在隔离临时目录运行纯离线多网关并发只读 subagent 演示（不触碰 ~/.vnag）。"""
    with tempfile.TemporaryDirectory(prefix="vnag_multi_model_", ignore_cleanup_errors=True) as tmp_dir:
        base: Path = Path(tmp_dir)
        workspace: Path = base / "workspace"
        home_dir: Path = base / "vnag_home"
        workspace.mkdir(parents=True, exist_ok=True)

        with _isolated_env(workspace):
            primary = _OfflineDemoGateway("primary", "lead-model", "主控模型")
            risk_gw = _OfflineDemoGateway("risk_model", "deepseek-reasoner", "风控视角：能显著压缩震荡期尾部回撤。")
            exec_gw = _OfflineDemoGateway("exec_model", "claude-sonnet", "执行视角：建议按收盘确认触发以减少盘中毛刺滑点。")

            engine = AgentEngine(primary, gateway_name="primary", home_dir=home_dir)
            engine.add_gateway("risk_model", risk_gw)
            engine.add_gateway("exec_model", exec_gw)
            try:
                engine.init()
                print("已注册网关:", engine.list_gateways())

                profile = Profile(
                    name="多模型圆桌主控",
                    prompt="你是多模型协作主控，善用 subagent 并行收集多视角意见后做独立裁决。",
                    tools=[
                        "subagent-tools_list-subagent-models",
                        "subagent-tools_subagent",
                    ],
                    use_skills=False,
                    max_iterations=10,
                )
                agent = engine.create_agent(profile, save=False)
                agent.set_model("lead-model")

                for delta in agent.stream("请并行评估 ATR 跟踪止损方案"):
                    if delta.content:
                        print(delta.content, end="", flush=True)
                print()
            finally:
                engine.close()


def run_live_demo(model_name: str) -> None:
    """使用 .vnag 下的真实网关配置演示多模型 subagent（需在运行目录 skills/ 中提供 ask-all / dev-flow）。"""
    openai_setting: dict[str, Any] = load_json("connect_openai.json")
    if not openai_setting:
        print("未找到有效 .vnag/connect_openai.json；可先运行 `--offline` 体验离线多模型并发演示。")
        return

    primary = CompletionGateway()
    if not primary.init(openai_setting):
        print("主网关 OpenAI 初始化失败，请检查 .vnag/connect_openai.json 中的 api_key 与 base_url。")
        return

    engine = AgentEngine(primary, gateway_name="openai")

    # 如同时配置了 DeepSeek（connect_deepseek.json），自动注册为第二网关参与异构协作
    deepseek_setting: dict[str, Any] = load_json("connect_deepseek.json")
    if deepseek_setting:
        try:
            from vnag.gateways.deepseek_gateway import DeepseekGateway

            deepseek = DeepseekGateway()
            if deepseek.init(deepseek_setting):
                engine.add_gateway("deepseek", deepseek)
        except ImportError:
            pass

    try:
        engine.init()
        print("当前已注册网关:", engine.list_gateways())
        if not model_name:
            models: list[ModelInfo] = engine.list_models("openai")
            print("请通过 `--model <模型名>` 指定支持工具调用的聊天模型。")
            if models:
                print("可用模型示例:", [m.id for m in models[:10]])
            return

        profile = Profile(
            name="多模型研发与圆桌助手",
            prompt="你是技术架构助手，可使用 ask-all 或 dev-flow 技能编排多模型只读子代理。",
            tools=[
                "subagent-tools_list-subagent-models",
                "subagent-tools_subagent",
                "file-tools_read",
                "file-tools_glob",
                "file-tools_grep",
            ],
            use_skills=True,
            reasoning_effort="medium",
            max_iterations=20,
        )
        agent = engine.create_agent(profile, save=False)
        agent.set_model(model_name)

        for delta in agent.stream("请使用 ask-all 技能并行对比事件驱动与轮询两套架构方案，并给出结论。"):
            if delta.content:
                print(delta.content, end="", flush=True)
        print()
    finally:
        engine.close()


def main() -> None:
    """命令行入口：支持 --offline 离线演示与实网 --model 演示。"""
    parser = argparse.ArgumentParser(description="VNAG 多 Gateway 与并发只读 subagent 示例")
    parser.add_argument("--offline", action="store_true", help="使用内置离线桩网关直接演示")
    parser.add_argument("--model", default="", help="实网模式下指定支持工具调用的主模型名称")
    args = parser.parse_args()

    if args.offline:
        run_offline_demo()
    else:
        run_live_demo(args.model)


if __name__ == "__main__":
    main()
