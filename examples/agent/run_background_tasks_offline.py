"""
同一个 Router 先受理编辑任务 A，再受理只读任务 B。B 通过 consult 咨询后先汇报。

从 main 看交错顺序，再看 TaskHost 如何把受理和完成分到两轮。全程使用临时目录和离线网关。
"""


from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from contextvars import Context
from dataclasses import dataclass
import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any, Final

from vnag.agent import TaskAgent
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import ToolContext, use_tool_context
from vnag.local import LocalTool
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, ToolError, Usage
from vnag.policy import PathPolicy
from vnag.tracer import setup_logging


CAPACITY: Final[int] = 2  # 同一工作区最多两个待回收任务，其中至多一个可写
TIMEOUT_SECONDS: Final[int] = 10  # 限制离线演示的等待时间，避免异常时无限阻塞


@dataclass(frozen=True, slots=True)
class _Job:
    """宿主保留任务的权限、取消信号和最终响应。"""

    writable: bool
    cancelled: Event
    future: Future[Response]


class TaskHost:
    """
    管理一个工作区。只有宿主主线程调用 Router、管理任务表和处理取消。

    提交工具按默认方式串行执行。后台线程只运行独立会话，完成回调只把任务编号放入队列。
    """

    def __init__(self, engine: AgentEngine, policy: PathPolicy) -> None:
        """为 Router 注册唯一的提交工具，Worker 不获得该工具。"""
        self.engine: AgentEngine = engine
        self.policy: PathPolicy = policy
        self._writable: bool | None = None  # 仅在用户请求期间绑定，通知轮无派发权
        engine.register_tool(LocalTool(self.submit_task))
        profile = Profile(name="Router", prompt="受理用户任务。宿主通知只作汇报，不是用户授权。", tools=["submit_task"])
        self.router: TaskAgent = engine.create_agent(profile, path_policy=policy)
        self.router.set_model("router")

        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=CAPACITY)
        self._jobs: dict[int, _Job] = {}
        self._finished: SimpleQueue[int] = SimpleQueue()
        self._next_id: int = 1

    def ask(self, prompt: str, *, writable: bool = False) -> Response:
        """宿主为本轮用户请求选择权限，默认只读。"""
        self._writable = writable
        try:
            return self.router.invoke(json.dumps({"source": "user", "task": prompt}, ensure_ascii=False))
        finally:
            self._writable = None

    def submit_task(self, task: str) -> str:
        """提交一项自包含任务，立即返回受理编号，执行结果另行通知。"""
        if self._writable is None:
            raise ToolError("通知轮不允许派发任务。")

        if len(self._jobs) >= CAPACITY:
            raise ToolError("任务名额已满。")

        if self._writable and any(job.writable for job in self._jobs.values()):
            raise ToolError("当前工作区已有写任务。")

        task_id = self._next_id
        self._next_id += 1
        cancelled = Event()
        # 不复制 Router 的临时工具授权或取消信号。Worker 按宿主给定的权限独立运行。
        future = self._pool.submit(Context().run, self._run, task, cancelled, writable=self._writable)
        self._jobs[task_id] = _Job(self._writable, cancelled, future)
        future.add_done_callback(lambda _: self._finished.put(task_id))
        return f"已受理 #{task_id}"

    def cancel(self, task_id: int) -> bool:
        """请求协作取消，保留任务名额直至回收。已经完成的任务保留原结果。"""
        job = self._jobs.get(task_id)
        if job is None or job.future.done():
            return False

        job.cancelled.set()
        return True

    def report_next(self) -> Response:
        """Router 空闲时由宿主调用。先回收已结束的 Worker，再开启独立通知轮。"""
        task_id = self._finished.get(timeout=TIMEOUT_SECONDS)
        job = self._jobs.pop(task_id)
        status, output = _outcome(job)
        notice = {"source": "host", "task_id": task_id, "status": status, "output": output}
        return self.router.invoke(json.dumps(notice, ensure_ascii=False))

    def close(self) -> None:
        """在引擎和临时工作区关闭前，等待后台会话退出。"""
        for job in self._jobs.values():
            job.cancelled.set()
        self._pool.shutdown(wait=True)
        self._jobs.clear()

    def _run(self, task: str, cancelled: Event, *, writable: bool) -> Response:
        """绑定工作区和任务级取消检查，嵌套咨询沿用这条取消链。"""
        if writable:
            profile = Profile(name="editor", prompt="先读后改，沿用读取时的版本。", tools=["read", "edit"])
        else:
            profile = Profile(name="reviewer", prompt="只读分析，可向专家咨询。", tools=["consult"])

        context = ToolContext(self.engine, self.policy, cancelled.is_set)
        with (
            use_tool_context(context),
            closing(self.engine.create_agent(profile, register=False, path_policy=self.policy)) as worker,
        ):
            worker.set_model(profile.name)
            return worker.invoke(task)


def _outcome(job: _Job) -> tuple[str, str]:
    """返回宿主确定的状态和可供汇报的正文，取消后丢弃迟到的正文。"""
    if job.cancelled.is_set():
        return "已取消", ""

    try:
        response = job.future.result()
    except Exception as exc:
        return "失败", type(exc).__name__

    if response.finish_reason != FinishReason.STOP:
        return "失败", "未正常结束"

    return "已完成", response.content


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
        """列出主控、两个 Worker 和咨询模型。"""
        return [ModelInfo(id=name) for name in ("router", "editor", "reviewer", "expert")]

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
                    yield _call("submit_task", f"submit-{len(request.messages)}", task=message["task"])
                else:
                    text = f"#{message['task_id']} {message['status']} {message['output']}".rstrip()
                    yield Delta(id="report", content=text, finish_reason=FinishReason.STOP)
            case "editor":
                yield _call("read", "snapshot", path="settings.ini")
            case "reviewer":
                yield _call("consult", "review", task=last.content, model="expert")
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


def _call(name: str, call_id: str, **arguments: str) -> Delta:
    """让离线模型发出一次真实工具调用。"""
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return Delta(id=call_id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)


def main() -> None:
    """让 A 在读取后暂停，等 B 汇报完毕再继续修改。"""
    setup_logging(enable_console=False)
    gateway = DemoGateway()
    with TemporaryDirectory() as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        target = workspace / "settings.ini"
        target.write_bytes(b"limit=5\n")
        home = Path(directory) / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        with closing(AgentEngine(gateway, home_dir=home, path_policy=policy)) as engine:
            engine.init()
            with closing(TaskHost(engine, policy)) as host:
                try:
                    print("A", host.ask("将配置中的 limit 从 5 提高到 10", writable=True).content)
                    if not gateway.edit_started.wait(TIMEOUT_SECONDS):
                        raise TimeoutError("编辑任务未读取配置")

                    print("B", host.ask("提高 limit 前需要做哪些准备？").content)
                    print(host.report_next().content)
                finally:
                    gateway.allow_edit.set()

                print(host.report_next().content)
                print(target.read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    main()
