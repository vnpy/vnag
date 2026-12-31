"""第 12 章。把回答写入 stdout，把工具状态、写入结果和退出码写入 stderr。"""

from collections.abc import Generator
from contextlib import closing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Literal

from vnag.cli.runner import create_headless_approve, run_headless_agent
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy
from vnag.tracer import setup_logging


class WriteGateway(BaseGateway):
    """请求一次工作区写入，收到工具结果后给出最终回答。"""

    default_name: str = "offline"

    def init(self, setting: dict[str, Any]) -> bool:
        """无需外部服务。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """返回本地写入模型。"""
        return [ModelInfo(id="writer")]

    def invoke(self, request: Request) -> Response:
        """为单步阻塞调用返回固定回复，示例主流程使用 stream()。"""
        return Response(id="title", content="写入示例", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """工具被拒绝也可以正常作答，进程退出码由整轮执行状态决定。"""
        results = request.messages[-1].tool_results
        if results:
            answer = "未能写入笔记。" if results[0].is_error else "已保存笔记。"
            yield Delta(id="reply", content=answer, finish_reason=FinishReason.STOP)
            return

        call = ToolCall(id="1", name="write", arguments={"file_path": "note.txt", "content": "离线笔记"})
        yield Delta(id="tool", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)


def run_mode(engine: AgentEngine, workspace: Path, mode: Literal["read_only", "auto_edits"]) -> int:
    """将同一个宿主的审批策略和输出通道交给执行器。"""
    approve = create_headless_approve(engine, permission_mode=mode, stderr=sys.stderr, cwd=workspace)
    profile = Profile(name="笔记助手", prompt="保存笔记", tools=["write"])
    agent = engine.create_agent(profile, approve=approve)
    agent.set_model("writer")
    result = run_headless_agent(agent, "请保存笔记", stdout=sys.stdout, stderr=sys.stderr)
    saved = (workspace / "note.txt").is_file()
    print(f"{mode} 文件存在={saved} status={result.status} exit_code={result.exit_code}", file=sys.stderr)
    return result.exit_code


def main() -> int:
    """先以只读模式运行，再允许工作区编辑，任一轮失败则返回非零退出码。"""
    setup_logging(enable_console=False)
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        home = workspace / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        with closing(AgentEngine(WriteGateway(), home_dir=home, path_policy=policy)) as engine:
            engine.init()
            first = run_mode(engine, workspace, "read_only")
            second = run_mode(engine, workspace, "auto_edits")
            return first or second


if __name__ == "__main__":
    sys.exit(main())
