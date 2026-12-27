"""第 7 章。对照完整会话和模型实际收到的窗口，观察溢写、剪枝和滚动摘要。"""

from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vnag.agent import TaskAgent
from vnag.compaction import COMPACTION_PROMPT, PRUNE_MARKER, SUMMARY_PREFIX
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.local import tool
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy
from vnag.tracer import setup_logging


@tool(concurrency_safe=True)
def export_report() -> str:
    """生成一份超过默认内联预算的报告。"""
    return "报告开头\n" + "样本记录\n" * 5000 + "报告结尾"


class ReportGateway(BaseGateway):
    """用溢出异常和固定输入用量分别演示溢出剪枝与主动滚动摘要，并记录普通请求窗口。"""

    default_name: str = "offline"
    window: Request
    _overflow_simulated: bool = False

    def init(self, setting: dict[str, Any]) -> bool:
        """无需外部服务。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """返回本地报告模型。"""
        return [ModelInfo(id="report")]

    def invoke(self, request: Request) -> Response:
        """为单步阻塞调用返回固定回复，示例主流程使用 stream()。"""
        return Response(id="title", content="报告分析", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """首份报告先触发一次溢出剪枝，随后由固定阈值触发两轮滚动摘要。"""
        last = request.messages[-1]
        if last.content == COMPACTION_PROMPT:
            has_previous = request.messages[1].content.startswith(SUMMARY_PREFIX)
            summary = "已复核两份报告" if has_previous else "已导出两份报告"
            yield Delta(id="summary", content=summary, finish_reason=FinishReason.STOP)
            return

        if last.tool_results and last.tool_results[0].id == "导出甲" and not self._overflow_simulated:
            self._overflow_simulated = True
            raise RuntimeError("This model's maximum context length is 10000 tokens")

        self.window = request
        if last.content.startswith("导出"):
            call = ToolCall(id=last.content, name="export_report", arguments={})
            yield Delta(id="call", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
            return

        # 第二份报告与复核轮超过阈值后直接进入滚动摘要，不再改写压力期前缀。
        usage = Usage(input_tokens=6_000 if last.tool_results and last.tool_results[0].id == "导出甲" else 20_000)
        yield Delta(id="reply", content="已处理", usage=usage, finish_reason=FinishReason.STOP)


def show_spill(agent: TaskAgent, preview: str) -> None:
    """查看第一份报告的预览和原文大小，验证会话目录仅供工具读取。"""
    spill_dir = agent.get_spill_dir()
    if spill_dir is None or agent.path_policy is None:
        raise RuntimeError("缺少会话目录或工作区策略")
    policy = agent.path_policy.with_spill_dir(spill_dir)
    (report,) = spill_dir.glob("*.txt")
    body, notice = preview.rsplit("\n\n", 1)
    print("首尾预览:", body[:4], "...", body[-4:])
    print("只读回看:", notice)
    print(f"spill_dir={spill_dir} 原文={report.stat().st_size} 字节")
    print(f"报告权限 read={policy.is_allowed(report)} write={policy.is_allowed(report, 'write')}")


def show_views(agent: TaskAgent, window: Request) -> None:
    """对比本轮回复后的历史和回复前的出站窗口。"""
    stored = [result for message in agent.messages for result in message.tool_results]
    sent = [result for message in window.messages for result in message.tool_results]
    pruned = [result.id for result in sent if PRUNE_MARKER in result.content]
    print(f"持久化 agent.messages={len(agent.messages)} 条，报告数={len(stored)}")
    print(f"出站窗口={len(window.messages)} 条，已剪枝={pruned}")
    print(f"summary={agent.session.summary or '无'} offset={agent.session.offset}")


def run_demo(engine: AgentEngine, gateway: ReportGateway) -> None:
    """依次演示溢写落盘、首帧前溢出剪枝与主动滚动摘要。"""
    engine.register_tool(export_report)
    profile = Profile(
        name="报告助手", prompt="整理报告", tools=["export_report"],
        compaction_threshold=10_000, compaction_turns=1,
    )
    agent = engine.create_agent(profile, save=True)
    agent.set_model("report")
    for prompt in ("导出甲", "导出乙", "复核结果", "汇总进度"):
        print(f"\n{prompt} → {agent.invoke(prompt).content}")
        if prompt == "导出甲":
            show_spill(agent, agent.messages[3].tool_results[0].content)
        show_views(agent, gateway.window)


def main() -> None:
    """在临时目录中保存会话和溢写文件，退出时清理。"""
    setup_logging(enable_console=False)
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        home = workspace / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        gateway = ReportGateway()
        with closing(AgentEngine(gateway, home_dir=home, path_policy=policy)) as engine:
            engine.init()
            run_demo(engine, gateway)


if __name__ == "__main__":
    main()
