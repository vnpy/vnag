"""演示多网关模型发现与并发只读 delegate，实网模式支持 ask-all 和 dev-flow 技能。"""

import argparse
from collections.abc import Generator
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, SubagentProgress, ToolCall, Usage
from vnag.tracer import setup_logging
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
    """为离线咨询返回固定的模型列表与回复。"""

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
        """由主控查询候选模型、并发咨询并汇总两路意见。"""
        if self.gateway_name != "primary":
            yield Delta(
                id=f"{self.gateway_name}-stream",
                content=f"[{self.gateway_name}/{request.model}] {self._role_hint}",
                usage=Usage(input_tokens=12, output_tokens=16),
                finish_reason=FinishReason.STOP,
            )
            return

        last_msg: Message = request.messages[-1]
        results = last_msg.tool_results
        if not results:
            yield Delta(
                id="lead-1",
                tool_calls=[
                    ToolCall(id=f"models-{gateway}", name="list_models", arguments={"gateway": gateway})
                    for gateway in ("risk_model", "exec_model")
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            return

        failed = [f"{result.name}: {result.content}" for result in results if result.is_error]
        if failed:
            yield Delta(
                id="lead-error",
                content="工具调用失败：\n" + "\n".join(failed),
                usage=Usage(input_tokens=40, output_tokens=20),
                finish_reason=FinishReason.STOP,
            )
            return

        if results[0].name == "list_models":
            yield Delta(
                id="lead-2",
                content="已查询两个候选网关的模型。\n",
                tool_calls=[
                    ToolCall(
                        id="delegate-1",
                        name="delegate",
                        arguments={
                            "task": "从风险控制角度评估 ATR 跟踪止损的利弊",
                            "gateway": "risk_model",
                            "model": "deepseek-reasoner",
                        },
                    ),
                    ToolCall(
                        id="delegate-2",
                        name="delegate",
                        arguments={
                            "task": "从实盘滑点与执行角度评估 ATR 跟踪止损的利弊",
                            "gateway": "exec_model",
                            "model": "claude-sonnet",
                        },
                    ),
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            )
            return

        summary: str = "\n".join(f"- {result.content}" for result in results)
        yield Delta(
            id="lead-3",
            content=f"综合多模型并行圆桌意见：\n{summary}\n\n裁决：采用 2.2x ATR 跟踪止损并加入波动率过滤。",
            usage=Usage(input_tokens=40, output_tokens=30),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        """返回静态演示模型元数据。"""
        return [ModelInfo(id=self._model_id, provider=self.gateway_name, name=self._model_id)]


def _print_subagent_progress(event: SubagentProgress) -> None:
    """把子任务状态写到 stderr，便于与主会话输出分别观察。"""
    print(
        f"子任务 {event.call_index + 1} {event.gateway}/{event.model} {event.status} {event.elapsed_ms} ms",
        file=sys.stderr,
        flush=True,
    )


def run_offline_demo(*, show_progress: bool = False) -> None:
    """在隔离临时目录运行纯离线多网关咨询演示。"""
    setup_logging(enable_console=False)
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
                    prompt="你是多模型协作主控，用 list_models 发现路由，再用 delegate 并行收集意见并独立裁决。",
                    tools=[
                        "list_models",
                        "delegate",
                    ],
                    use_skills=False,
                    max_iterations=10,
                )
                agent = engine.create_agent(
                    profile,
                    save=False,
                    on_subagent_progress=_print_subagent_progress if show_progress else None,
                )
                agent.set_model("lead-model")

                for delta in agent.stream("请并行评估 ATR 跟踪止损方案"):
                    if delta.content:
                        print(delta.content, end="", flush=True)
                print()
            finally:
                engine.close()


def run_live_demo(model_name: str) -> None:
    """用配置好的网关演示多模型咨询，运行目录需提供 ask-all 或 dev-flow 技能。"""
    from vnag.gateways.completion_gateway import CompletionGateway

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
                "list_models",
                "delegate",
                "read",
                "glob",
                "grep",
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
    """按参数运行离线演示或实网演示。"""
    parser = argparse.ArgumentParser(description="VNAG 多网关模型发现与并发只读咨询示例")
    parser.add_argument("--offline", action="store_true", help="使用内置离线桩网关直接演示")
    parser.add_argument("--show-progress", action="store_true", help="在离线演示中向 stderr 输出子任务进度")
    parser.add_argument("--model", default="", help="实网模式下指定支持工具调用的主模型名称")
    args = parser.parse_args()

    if args.offline:
        run_offline_demo(show_progress=args.show_progress)
    elif args.show_progress:
        parser.error("--show-progress 需要与 --offline 一起使用")
    else:
        run_live_demo(args.model)


if __name__ == "__main__":
    main()
