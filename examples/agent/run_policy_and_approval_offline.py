"""第 8 章。先检查路径边界，再用同一组工具请求观察四档审批和交互回调。"""

from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vnag.host.bootstrap import is_read_only_tool_call, is_workspace_edit_tool_call
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import AskPayload
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy, PermissionMode, evaluate_tool_permission, matches_workspace_policy
from vnag.tracer import setup_logging


def show_paths(policy: PathPolicy) -> None:
    """只校验路径，不打开任何凭据文件。"""
    for path in ("note.txt", "../outside.txt", "connect_demo.json", ".vnag/mcp_config.json"):
        print(f"{path} read={policy.is_allowed(path)} write={policy.is_allowed(path, 'write')}")


def answer_question(payload: AskPayload) -> str:
    """代替交互界面给出固定回答。"""
    print("ask_user:", payload.question)
    return "中文"


class NoteGateway(BaseGateway):
    """请求写入笔记并询问回复语言，随后回显两项工具的结果。"""

    default_name: str = "offline"

    def init(self, setting: dict[str, Any]) -> bool:
        """无需外部服务。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """返回本地笔记模型。"""
        return [ModelInfo(id="note")]

    def invoke(self, request: Request) -> Response:
        """为单步阻塞调用返回固定回复，示例主流程使用 stream()。"""
        return Response(id="title", content="笔记", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """每个模式写入独立文件，避免先前的成功写入影响观察。"""
        last = request.messages[-1]
        if last.tool_results:
            write, answer = last.tool_results
            text = f"write.is_error={write.is_error} 回答={answer.content}"
            yield Delta(id="reply", content=text, finish_reason=FinishReason.STOP)
            return

        calls = [
            ToolCall(id="1", name="write", arguments={"file_path": last.content, "content": "离线笔记"}),
            ToolCall(id="2", name="ask_user", arguments={"question": "用什么语言回复？"}),
        ]
        yield Delta(id="tools", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)


def run_mode(engine: AgentEngine, workspace: Path, mode: PermissionMode) -> None:
    """模拟宿主审批，遇到需要人工确认的写入时选择拒绝。"""
    def approve(call: ToolCall) -> bool:
        decision = evaluate_tool_permission(
            mode,
            is_read_only=is_read_only_tool_call(engine, call),
            is_workspace_edit=is_workspace_edit_tool_call(engine, call),
            workspace_matched=matches_workspace_policy(engine.path_policy, workspace),
            tool_name=call.name,
        )
        print(f"{mode} {call.name} → {decision}")
        return decision == "allow"

    profile = Profile(name="笔记助手", prompt="保存笔记并询问语言", tools=["write", "ask_user"])
    agent = engine.create_agent(profile, approve=approve, ask_handler=answer_question)
    agent.set_model("note")
    target = workspace / f"{mode}.txt"
    reply = agent.invoke(target.name)
    print(f"{mode} {reply.content} 文件存在={target.exists()}")


def main() -> None:
    """把工作区与运行目录分开，四种审批模式共享同一条路径边界。"""
    setup_logging(enable_console=False)
    with TemporaryDirectory() as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        home = Path(directory) / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        show_paths(policy)
        with closing(AgentEngine(NoteGateway(), home_dir=home, path_policy=policy)) as engine:
            engine.init()
            for mode in ("read_only", "ask", "auto_edits", "full_auto"):
                run_mode(engine, workspace, mode)


if __name__ == "__main__":
    main()
