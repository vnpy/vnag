"""
同一个主会话先受理编辑任务 A，再受理只读任务 B。B 先汇报。

从 main 看两个 delegate 调用的执行顺序，再看 TaskHost 如何在主会话空闲时投递结果。
全程使用临时目录和离线网关。
"""


from collections.abc import Generator
from contextlib import closing
import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any, Final

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import FinishReason
from vnag.engine import AgentEngine, TaskManager, TaskReport
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy
from vnag.tracer import setup_logging


CAPACITY: Final[int] = 2
TIMEOUT_SECONDS: Final[int] = 10
_STATUS_LABELS: Final[dict[str, str]] = {
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}


class TaskHost:
    """从宿主主线程受理请求并消费完成队列。"""

    def __init__(
        self, engine: AgentEngine, policy: PathPolicy, completed: SimpleQueue[TaskReport],
    ) -> None:
        """注册可写角色并打开主会话的委派权限。"""
        self.engine: AgentEngine = engine
        self._completed: SimpleQueue[TaskReport] = completed
        self._writable: bool = False
        editor_profile = Profile(name="editor", prompt="先读后改，沿用读取时的版本。", tools=["read", "edit"])
        editor = AgentTool(engine, editor_profile, model="editor", name="editor")
        engine.register_tool(editor)
        profile = Profile(
            name="Router", prompt="接受用户任务并后台委派，向用户汇报宿主提供的执行结果。",
            tools=["delegate", editor.name],
        )
        self.router: TaskAgent = engine.create_agent(profile, path_policy=policy, approve=self._approve)
        self.router.set_model("router")

    def _approve(self, call: ToolCall) -> bool:
        if call.name == "agent_editor":
            return self._writable
        # read 与 edit 只列在编辑角色的 Profile 中。后台审批可在任意线程直接返回。
        return call.name in {"delegate", "read", "edit"}

    def ask(self, prompt: str, *, writable: bool = False) -> Response:
        """宿主为本轮用户请求选择权限，默认只读。"""
        self._writable = writable
        try:
            request = {"source": "user", "task": prompt, "writable": writable}
            return self.router.invoke(json.dumps(request, ensure_ascii=False))
        finally:
            self._writable = False

    def report_next(self) -> tuple[TaskReport, Response]:
        """在主会话空闲时取出已完成的任务，并开一轮汇报。"""
        report = self._completed.get(timeout=TIMEOUT_SECONDS)
        return report, self.router.report_task(report.task_id)


class DemoGateway(BaseGateway):
    """用事件暂停编辑模型，其他模型仍然可以答复。"""

    default_name: str = "offline"

    def __init__(self) -> None:
        """在编辑模型拿到原文后暂停，等待宿主放行。"""
        self.edit_started: Event = Event()
        self.allow_edit: Event = Event()

    def init(self, setting: dict[str, Any]) -> bool:
        """离线网关无需外部服务。"""
        return True

    def list_models(self) -> list[ModelInfo]:
        """列出主会话、编辑角色和咨询模型。"""
        return [ModelInfo(id=name) for name in ("router", "editor", "expert")]

    def invoke(self, request: Request) -> Response:
        """提供固定的会话标题，实际对话走流式接口。"""
        return Response(id="title", content="配置变更", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        """按模型和本步工具结果决定下一次调用或回复。"""
        last = request.messages[-1]
        result = last.tool_results[0] if last.tool_results else None
        if result:
            if result.is_error and request.model != "router":
                yield Delta(id="failed", content=result.content, finish_reason=FinishReason.ERROR)
            elif result.name == "read":
                yield self._edit(result.content)
            else:
                text = "已更新配置" if result.name == "edit" else result.content
                yield Delta(id="reply", content=text, finish_reason=FinishReason.STOP)
            return

        match request.model:
            case "router":
                # 宿主分别封装用户输入和完成通知，模型无需从正文猜测来源。
                message = json.loads(last.content)
                if message["source"] == "user":
                    route = {"agent": "agent_editor"} if message["writable"] else {"model": "expert"}
                    yield _call(
                        "delegate", f"submit-{len(request.messages)}", task=message["task"], background=True, **route,
                    )
                else:
                    status = _STATUS_LABELS[message["status"]]
                    text = f"{status} {message['output']}".rstrip()
                    yield Delta(id="report", content=text, finish_reason=FinishReason.STOP)
            case "editor":
                yield _call("read", "snapshot", path="settings.ini")
            case "expert":
                yield Delta(id="advice", content="建议保留旧配置", finish_reason=FinishReason.STOP)
            case _:
                raise ValueError(f"未知模型 {request.model}")

    def _edit(self, snapshot: str) -> Delta:
        """保留 A 读取时的版本，等到 B 已汇报再发出编辑调用。"""
        version = snapshot.split("\n", 2)[1].removeprefix("version: ")
        self.edit_started.set()
        if not self.allow_edit.wait(TIMEOUT_SECONDS):
            raise TimeoutError("等待编辑放行超时")

        return _call(
            "edit", "change", path="settings.ini", expected_version=version,
            old_string="limit=5", new_string="limit=10",
        )


def _call(name: str, call_id: str, **arguments: str | bool) -> Delta:
    """让离线模型发出一次真实工具调用。"""
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return Delta(id=call_id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)


def main() -> None:
    """让 A 在读取后暂停，等 B 汇报完毕再继续修改。"""
    setup_logging(enable_console=False)
    gateway = DemoGateway()
    completed: SimpleQueue[TaskReport] = SimpleQueue()
    with TemporaryDirectory() as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        target = workspace / "settings.ini"
        target.write_bytes(b"limit=5\n")
        home = Path(directory) / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        manager = TaskManager(max_workers=CAPACITY, on_complete=completed.put)
        with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, task_manager=manager)) as engine:
            engine.init()
            host = TaskHost(engine, policy, completed)
            try:
                first = host.ask("将配置中的 limit 从 5 提高到 10", writable=True)
                first_id: str = json.loads(first.content)["task_id"]
                print("A 已受理 #1")
                if not gateway.edit_started.wait(TIMEOUT_SECONDS):
                    raise TimeoutError("编辑任务未读取配置")

                second = host.ask("提高 limit 前需要做哪些准备？")
                second_id: str = json.loads(second.content)["task_id"]
                print("B 已受理 #2")
                display_ids = {first_id: 1, second_id: 2}

                report, reply = host.report_next()
                print(f"#{display_ids[report.task_id]} {reply.content}")
            finally:
                gateway.allow_edit.set()

            report, reply = host.report_next()
            print(f"#{display_ids[report.task_id]} {reply.content}")
            print(target.read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    main()
