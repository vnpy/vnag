import asyncio
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from vnag.agent import AgentTool, TaskAgent
from vnag.constant import AttachmentKind, FinishReason, Role
from vnag.engine import AgentEngine, TaskManager
from vnag.gateway import BaseGateway
from vnag.interaction import AskPayload
from vnag.object import (
    Attachment,
    Delta,
    Message,
    ModelInfo,
    Profile,
    Request,
    Response,
    Session,
    SubagentProgress,
    ToolCall,
    ToolError,
    ToolResult,
    Usage,
)
from vnag.policy import PathPolicy
from vnag.profile import SHELL_TOOL
from vnag.tui import clipboard as clipboard_mod
from vnag.tui.clipboard import copy_text, extract_code_blocks
from vnag.tui.commands import (
    extract_at_path_partial,
    format_help_text,
    match_slash_commands,
    match_slash_commands_ranked,
    match_user_skill_invocation,
    match_user_skills,
    match_workspace_paths,
    parse_slash_command,
)
from vnag.tui.history import (
    PromptHistory,
    detect_git_branch,
    export_session_markdown,
    project_session_history,
)
from vnag.tui.worker import (
    AskUserRequested,
    SteerInjected,
    StreamTextChunk,
    TodosUpdated,
    ToolCardFinished,
    ToolCardStarted,
    TurnFinished,
    TuiTurnTracer,
    format_tool_card_input,
    sanitize_tool_arguments,
    summarize_tool_call,
)


if TYPE_CHECKING:
    from vnag.tui.app import VnagApp


class _TuiFakeGateway(BaseGateway):
    default_name: str = "FakeGW"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        steps: list[list[Delta] | Exception] | None = None,
        *,
        gateway_name: str = "FakeGW",
        models: list[ModelInfo] | None = None,
        step_gate: threading.Event | None = None,
    ) -> None:
        self.gateway_name: str = gateway_name
        self._steps: list[list[Delta] | Exception] = list(steps or [])
        self._models: list[ModelInfo] = models or [
            ModelInfo(
                id="fake-model-a",
                provider=gateway_name.lower(),
                name="Fake Model A",
                context_window=100_000,
                max_output_tokens=8_192,
                reasoning_efforts=["low", "medium", "high"],
            ),
            ModelInfo(
                id="fake-model-b",
                provider=gateway_name.lower(),
                name="Fake Model B",
                context_window=200_000,
                max_output_tokens=8_192,
                reasoning_efforts=["low", "high"],
            ),
        ]
        self._step_gate: threading.Event | None = step_gate
        self.requests: list[Request] = []
        self._idx: int = 0

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(
            id="inv",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if self._step_gate is not None:
            self._step_gate.wait(timeout=5.0)
        if self._idx >= len(self._steps):
            yield Delta(
                id="fallback",
                content="默认回复",
                usage=Usage(input_tokens=10, output_tokens=5),
                finish_reason=FinishReason.STOP,
            )
            return
        step = self._steps[self._idx]
        self._idx += 1
        if isinstance(step, Exception):
            raise step
        yield from step

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)


def test_clipboard_extract_and_osc52_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    md = "前文\n```python\nprint(1)\n```\n中段\n```bash\necho hi\n```\n"
    assert extract_code_blocks(md) == ["print(1)", "echo hi"]

    copied: list[str] = []

    class _FakeApp:
        def copy_to_clipboard(self, text: str) -> None:
            copied.append(text)

    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 22 5.6.7.8 22")
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    ok, msg = copy_text("hello", app=_FakeApp())
    assert ok is True
    assert copied == ["hello"]
    assert "OSC 52" in msg


def test_slash_commands_match_parse_and_help() -> None:
    assert parse_slash_command("  /Model   gpt-5  ") == ("/model", "gpt-5")
    matches = [s.name for s in match_slash_commands("/co")]
    assert "/compact" in matches and "/copy" in matches
    help_text = format_help_text()
    for cmd in ("/new", "/sessions", "/model", "/gateway", "/reasoning", "/profile", "/fork", "/compact", "/clear", "/copy"):
        assert cmd in help_text
    for cmd in ("/tasks", "/cancel"):
        assert cmd in help_text and match_slash_commands_ranked(cmd, busy=True)[0][1]
    assert "/技能名 [问题]" in help_text


def test_user_skill_slash_match_keeps_host_priority_and_case() -> None:
    skills = {
        "ask-all": "并行征求意见",
        "Ask-All": "大小写不同的技能",
        "help": "与宿主命令冲突",
        "manual-only": "仅供点名",
    }
    assert match_user_skills("/ask", skills) == [("ask-all", "并行征求意见")]
    assert match_user_skills("/Ask", skills) == [("Ask-All", "大小写不同的技能")]
    assert match_user_skills("/h", skills) == []
    assert match_user_skills("/help", skills) == []
    assert match_user_skill_invocation("/ask-all 比较方案", skills) == "ask-all"
    assert match_user_skill_invocation("/Ask-All 比较方案", skills) == "Ask-All"
    assert match_user_skill_invocation("/help", skills) is None
    assert match_user_skill_invocation("/ask-allx", skills) is None
    assert match_user_skill_invocation("/manual-only", skills) == "manual-only"


def test_tui_tracer_diff_replace_all_nested_redaction_and_unfinished_closure(tmp_path: Path) -> None:
    events: list[Any] = []
    tracer = TuiTurnTracer(
        session_id="s1",
        profile_name="开发助手",
        cwd=tmp_path,
        log_dir=tmp_path / "logs",
        post_event=events.append,
    )
    tracer.begin_turn(1)

    # 递归脱敏覆盖顶层字段与列表嵌套字典
    safe = sanitize_tool_arguments(
        {
            "api_key": "sk-raw-123",
            "path": "a.py",
            "headers": [{"authorization": "Bearer secret-tok", "password": "pw", "ok": "v"}],
        }
    )
    assert safe["api_key"] == "***"
    assert safe["headers"][0]["authorization"] == "***"
    assert safe["headers"][0]["password"] == "***"
    assert safe["headers"][0]["ok"] == "v"

    assert summarize_tool_call("delegate", {"task": "检查边界", "model": "mock"}, cwd=tmp_path) == "mock: 检查边界"
    fixed = {"task": "检查边界", "agent": "agent_reviewer"}
    assert summarize_tool_call("delegate", fixed, cwd=tmp_path) == "agent_reviewer: 检查边界"
    assert summarize_tool_call("list_models", {}, cwd=tmp_path) == "已注册网关"

    # edit 拟议 Diff 且明确提示 replace_all=True
    edit_call = ToolCall(
        id="e1",
        name="edit",
        arguments={"file_path": "demo.py", "old_string": "a = 1\n", "new_string": "a = 2\n", "replace_all": True},
    )
    preview, is_diff = format_tool_card_input(edit_call, cwd=tmp_path)
    assert is_diff is True
    assert "replace_all=True" in preview
    assert "-a = 1" in preview and "+a = 2" in preview

    tracer.on_tool_start(edit_call)
    shell_call = ToolCall(id="sh1", name=SHELL_TOOL, arguments={"command": "pytest"})
    tracer.on_tool_start(shell_call)
    tracer.on_tool_end(ToolResult(id="e1", name="edit", content="已修改", is_error=False))
    tracer.close_unfinished_cards(reason="已中止")

    started = [e for e in events if isinstance(e, ToolCardStarted)]
    finished = [e for e in events if isinstance(e, ToolCardFinished)]
    assert len(started) == 2
    assert len(finished) == 2
    assert finished[0].card_id == started[0].card_id and finished[0].success is True
    assert finished[1].card_id == started[1].card_id and finished[1].success is False
    assert "已中止" in finished[1].output_preview


def test_project_session_history_respects_archive_offset_and_pairs_tools(tmp_path: Path) -> None:
    job_id = f"{SHELL_TOOL}-7"
    session = Session(
        id="hist-1",
        profile="开发助手",
        name="历史会话",
        summary="前期已初始化项目。",
        offset=3,
        messages=[
            Message(role=Role.SYSTEM, content="sys"),
            Message(role=Role.USER, content="已归档问题"),
            Message(role=Role.ASSISTANT, content="已归档回答"),
            Message(role=Role.USER, content="读取 foo.py"),
            Message(
                role=Role.ASSISTANT,
                thinking="先读文件",
                content="正在查看",
                tool_calls=[
                    ToolCall(id="r1", name="read", arguments={"file_path": "foo.py"}),
                    ToolCall(id="legacy", name="list_subagent_models", arguments={"gateway": "peer"}),
                    ToolCall(id="shell", name=SHELL_TOOL, arguments={"command": "run-check", "workdir": "src"}),
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="r1", name="read", content="1: x = 1", is_error=False),
                    ToolResult(id="legacy", name="list_subagent_models", content="旧模型清单"),
                    ToolResult(
                        id="shell",
                        name=SHELL_TOOL,
                        content=f"partial\n[still running after 250ms; moved to background job {job_id}]",
                    ),
                ],
            ),
            Message(role=Role.ASSISTANT, content="文件内容为 `x = 1`。"),
        ],
    )
    entries = project_session_history(session, cwd=tmp_path)
    # 已归档的前 2 条不重复回放，仅展示摘要 + offset 之后的活跃消息
    assert [e.kind for e in entries] == ["summary", "user", "assistant", "assistant"]
    assert "已压缩前 2 条" in entries[0].content
    assert entries[2].thinking == "先读文件"
    assert len(entries[2].tools) == 3
    assert entries[2].tools[0].status == "completed"
    assert "1: x = 1" in entries[2].tools[0].output_preview
    legacy = entries[2].tools[1]
    assert legacy.name == "list_subagent_models" and legacy.status == "completed"
    assert "旧模型清单" in legacy.output_preview
    terminal = entries[2].tools[2]
    assert terminal.status == "completed" and terminal.summary == f"run-check [background={job_id}]"
    assert terminal.input_preview == "[src] $ run-check"
    assert terminal.output_preview.endswith(f"moved to background job {job_id}]")


async def _wait_for(predicate: Any, pilot: Any, *, timeout: float = 4.0) -> None:
    loop = asyncio.get_running_loop()
    deadline: float = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.02)
    raise AssertionError("等待 TUI 状态收敛超时")


def test_tui_app_streaming_cards_toggles_composer_and_slash_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.status import StatusBar
    from vnag.tui.widgets import (
        AssistantMessageWidget,
        ComposerArea,
        NoticeWidget,
        ThinkingCard,
        ToolCard,
    )

    # 隔离本机原生剪贴板，避免测试覆盖用户系统剪贴板
    monkeypatch.setattr(clipboard_mod, "_try_native_clipboard", lambda _text: (False, ""))

    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    target_file: Path = ws / "app.py"
    target_file.write_text("value = 1\n", encoding="utf-8")
    home_dir: Path = (tmp_path / "home").resolve()

    gw_main = _TuiFakeGateway(
        gateway_name="MainGW",
        steps=[
            [
                Delta(id="s1", thinking="分析 app.py 修改方案"),
                Delta(
                    id="s1",
                    tool_calls=[
                        ToolCall(
                            id="e1",
                            name="edit",
                            arguments={
                                "file_path": "app.py",
                                "old_string": "value = 1",
                                "new_string": "value = 2",
                            },
                        )
                    ],
                    usage=Usage(input_tokens=40, output_tokens=15),
                    finish_reason=FinishReason.TOOL_CALLS,
                ),
            ],
            [
                Delta(
                    id="s2",
                    content="已完成修改：\n```python\nvalue = 2\n```\n",
                    usage=Usage(input_tokens=60, output_tokens=20),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [Delta(id="title1", content="修改 app 数值", finish_reason=FinishReason.STOP)],
            [
                Delta(
                    id="sum1",
                    content="目标：修改 app.py。\n状态：已改为 value = 2。",
                    usage=Usage(input_tokens=35, output_tokens=12),
                    finish_reason=FinishReason.STOP,
                )
            ],
            RuntimeError("title err api_key=raw-secret-title sk-title123456"),
        ],
    )
    gw_alt = _TuiFakeGateway(
        gateway_name="AltGW",
        models=[
            ModelInfo(
                id="alt-pro",
                provider="alt",
                name="Alt Pro",
                context_window=128_000,
                reasoning_efforts=["low", "high"],
            )
        ],
    )

    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw_main, gateway_name="MainGW", home_dir=home_dir, path_policy=policy)
    engine.add_gateway("AltGW", gw_alt)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="MainGW", path_policy=policy)
        agent.session.cwd = str(ws)
        agent.set_model("fake-model-a")

        app = VnagApp(
            engine=engine,
            agent=agent,
            home_dir=home_dir,
            cwd=ws,
            permission_mode="full_auto",
        )
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            status_bar = app.query_one(StatusBar)
            assert "MainGW/fake-model-a" in status_bar.metrics_text

            # 1. 发送对话：Thinking + edit ToolCard + 流式 Markdown
            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("把 app.py 中的 value 改为 2")
            await pilot.press("enter")
            await _wait_for(lambda: not app._runner.is_running and len(app.query(AssistantMessageWidget)) >= 1, pilot)

            assert target_file.read_text(encoding="utf-8") == "value = 2\n"
            thinking_cards = list(app.query(ThinkingCard))
            tool_cards = list(app.query(ToolCard))
            assert len(thinking_cards) == 1 and thinking_cards[0].collapsed is True
            assert len(tool_cards) == 1 and tool_cards[0].collapsed is True
            assert "✓" in str(tool_cards[0].title)

            # 2. Ctrl+O / Ctrl+T 一键折展
            await pilot.press("ctrl+o")
            assert tool_cards[0].collapsed is False
            await pilot.press("ctrl+t")
            assert thinking_cards[0].collapsed is False

            # 3. Tab 补全将光标置尾，继续输入追加在命令之后
            composer.load_text("/m")
            await pilot.pause()
            assert composer.slash_popup_visible is True
            await pilot.press("tab")
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert composer.text == "/model x"

            # 4. Composer 选中文本时 Ctrl+C 优先复制而不清空输入
            composer.select_all()
            await pilot.press("ctrl+c")
            await pilot.pause()
            assert app.clipboard == "/model x"
            assert composer.text == "/model x"
            composer.clear()

            # 5. PickerModal 空闲态按 Esc 正常关闭
            await app._dispatch_user_input("/gateway")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.press("escape")
            await _wait_for(lambda: not isinstance(app.screen, PickerModal), pilot)

            # 6. /copy 1 复制代码块
            await app._dispatch_user_input("/copy 1")
            await pilot.pause()
            assert app.clipboard == "value = 2"

            # 7. /compact 手动上下文压缩
            await app._dispatch_user_input("/compact")
            await _wait_for(lambda: not app._runner.is_running and bool(app.agent.session.summary), pilot)
            assert "value = 2" in app.agent.session.summary

            # 8. 后台 /title 报错脱敏且不阻塞 UI
            await app._dispatch_user_input("/title")
            await _wait_for(lambda: not app._runner.is_running, pilot)
            notice_texts = [str(w.render()) for w in app.query(NoticeWidget)]
            assert any("生成标题失败" in t for t in notice_texts)
            assert all("raw-secret-title" not in t and "sk-title123456" not in t for t in notice_texts)

            # 9. /reasoning /model /gateway /fork /profile（保留有效档位、过滤无效档位）/sessions /clear /new
            await app._dispatch_user_input("/reasoning high")
            assert app.agent.reasoning_effort == "high"

            await app._dispatch_user_input("/model fake-model-b")
            assert app.agent.model == "fake-model-b"

            await app._dispatch_user_input("/gateway AltGW")
            assert app.agent.gateway_name == "AltGW"
            assert app.agent.model == "alt-pro"

            orig_id: str = app.agent.id
            await app._dispatch_user_input("/fork 探索分支")
            assert app.agent.id != orig_id
            assert app.agent.parent_id == orig_id

            # 设置无效档位后切 Profile，验证保留网关与模型但丢弃无效档位
            custom_chat = Profile(name="纯对话", prompt="自定义纯对话", tools=[])
            engine.add_profile(custom_chat)
            app.agent.set_reasoning_effort("ultra")
            await app._dispatch_user_input("/profile 纯对话")
            assert app.agent.profile.name == "纯对话"
            assert app.agent.gateway_name == "AltGW"
            assert app.agent.model == "alt-pro"
            assert app.agent.session.reasoning_effort is None

            await app._dispatch_user_input(f"/sessions {orig_id}")
            assert app.agent.id == orig_id

            await app._dispatch_user_input("/clear")
            assert len(app.query(ToolCard)) == 0

            await app._dispatch_user_input("/new")
            new_agent = app.agent
            assert new_agent.id != orig_id
            assert "`ask_user`" in new_agent.messages[0].content
            assert "ask_user" in {s.name for s in new_agent._get_tool_schemas()}
            await app._dispatch_user_input("/fork 新建分叉")
            forked_new = app.agent
            assert forked_new.parent_id == new_agent.id
            assert new_agent.ask_handler is None
            await app._dispatch_user_input(f"/sessions {orig_id}")
            assert forked_new.ask_handler is None

        assert new_agent.ask_handler is None
        assert forked_new.ask_handler is None

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_delegate_progress_updates_own_card_and_restores_callback(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp, _WorkerEventMessage
    from vnag.tui.events import ToolCardProgress
    from vnag.tui.widgets import ComposerArea, ToolCard

    workspace = tmp_path / "ws"
    workspace.mkdir()
    home = tmp_path / "home"
    slow_can_finish = threading.Event()
    calls = [
        ToolCall(id="", name="delegate", arguments={"task": "慢任务", "gateway": "Slow", "model": "fake-model-a"}),
        ToolCall(id="", name="delegate", arguments={"task": "快任务", "gateway": "Fast", "model": "fake-model-a"}),
    ]
    gateway = _TuiFakeGateway([
        [Delta(id="dispatch", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
        [Delta(id="answer", content="汇总完成", finish_reason=FinishReason.STOP)],
    ])
    slow = _TuiFakeGateway(
        [[Delta(id="slow", content="慢任务结果", finish_reason=FinishReason.STOP)]],
        gateway_name="Slow", step_gate=slow_can_finish,
    )
    fast = _TuiFakeGateway(
        [[Delta(id="fast", content="快任务结果", finish_reason=FinishReason.STOP)]], gateway_name="Fast",
    )
    engine = AgentEngine(gateway, home_dir=home, mcp_configs={})
    engine.add_gateway("Slow", slow)
    engine.add_gateway("Fast", fast)
    engine.init()
    agent = engine.create_agent(Profile(name="review", prompt="系统", tools=["delegate"]))
    agent.set_model("fake-model-a")
    previous_events: list[SubagentProgress] = []
    previous_callback = previous_events.append
    agent.on_subagent_progress = previous_callback

    async def scenario() -> None:
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
        async with app.run_test(size=(120, 40)) as pilot:
            app.query_one(ComposerArea).load_text("执行审查")
            await pilot.press("enter")
            try:
                await _wait_for(
                    lambda: any("子任务已完成" in str(item.title) for item in app.query(ToolCard)), pilot,
                )
                slow_card, fast_card = app.query(ToolCard)
                assert "慢任务" in str(slow_card.title) and "子任务已完成" not in str(slow_card.title)
                assert "快任务" in str(fast_card.title) and "子任务已完成" in str(fast_card.title)
                assert "⟡" in str(fast_card.title) and len(gateway.requests) == 1
                app.post_message(_WorkerEventMessage(ToolCardProgress(0, fast_card.card_id, "迟到状态", 0.0)))
                await pilot.pause()
                assert "迟到状态" not in str(fast_card.title)
            finally:
                slow_can_finish.set()

            await _wait_for(lambda: not app._runner.is_running and "✓" in str(fast_card.title), pilot)
        assert agent.on_subagent_progress is previous_callback
        assert [result.content for result in gateway.requests[1].messages[-1].tool_results] == ["慢任务结果", "快任务结果"]

    try:
        asyncio.run(scenario())
    finally:
        slow_can_finish.set()
        engine.close()


def test_tui_background_tasks_are_manageable_during_foreground_turn(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea, NoticeWidget

    release_first = threading.Event()
    release_second = threading.Event()
    release_foreground = threading.Event()
    foreground_started = threading.Event()
    calls = [
        ToolCall(
            id=name, name="delegate",
            arguments={"task": name, "gateway": name, "model": "fake-model-a", "background": True},
        )
        for name in ("First", "Second")
    ]

    class _ForegroundGateway(_TuiFakeGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            if request.messages[-1].content == "继续前台":
                foreground_started.set()
                assert release_foreground.wait(10)
            yield from super().stream(request)

    gateway = _ForegroundGateway([
        [Delta(id="dispatch", tool_calls=calls, finish_reason=FinishReason.TOOL_CALLS)],
        [Delta(id="accepted", content="均已受理", finish_reason=FinishReason.STOP)],
        [Delta(id="foreground", content="前台完成", finish_reason=FinishReason.STOP)],
    ])
    first = _TuiFakeGateway(
        [[Delta(id="first", content="[bold]后台正文[/]", finish_reason=FinishReason.STOP)]],
        gateway_name="First",
        step_gate=release_first,
    )
    second = _TuiFakeGateway(
        [[Delta(id="second", content="已迟到的结果", finish_reason=FinishReason.STOP)]],
        gateway_name="Second",
        step_gate=release_second,
    )
    manager = TaskManager()
    engine = AgentEngine(gateway, home_dir=tmp_path / "home", mcp_configs={}, task_manager=manager)
    engine.add_gateway("First", first)
    engine.add_gateway("Second", second)
    engine.init()
    agent = engine.create_agent(Profile(name="review", prompt="系统", tools=["delegate"]))
    agent.set_model("fake-model-a")
    agent.rename("后台任务测试")

    async def scenario() -> None:
        app = VnagApp(engine=engine, agent=agent, home_dir=engine.home_dir, cwd=tmp_path)

        def notices() -> str:
            return "\n".join(str(widget.render()) for widget in app.query(NoticeWidget))

        async with app.run_test(size=(120, 40)) as pilot:
            await app._dispatch_user_input("后台任务")
            await _wait_for(lambda: not app._is_busy() and bool(first.requests and second.requests), pilot)
            reports = {report.target: report for report in manager.list_tasks(agent.id)}
            first_id = reports["First/fake-model-a"].task_id
            second_id = reports["Second/fake-model-a"].task_id
            assert all(report.status == "running" for report in reports.values())
            tool, = gateway.requests[0].tool_schemas
            assert tool.parameters["properties"]["background"]["type"] == "boolean"

            await app._dispatch_user_input("继续前台")
            await _wait_for(foreground_started.is_set, pilot)
            release_first.set()
            await _wait_for(lambda: first_id[:8] in notices() and "已完成" in notices(), pilot)
            assert "[bold]后台正文[/]" not in notices()
            assert app._runner.is_chat_running

            await app._dispatch_user_input(f"/Tasks {first_id[:8]}")
            assert "[bold]后台正文[/]" in notices()
            composer = app.query_one(ComposerArea)
            composer.load_text("/cancel ")
            await _wait_for(lambda: app._arg_cmd == "/cancel", pilot)
            assert [value for value, _ in app._arg_matches] == [second_id]

            await pilot.press("enter")
            await _wait_for(lambda: manager.status(agent.id, second_id).status == "cancelling", pilot)
            release_second.set()
            await _wait_for(lambda: manager.status(agent.id, second_id).status == "cancelled", pilot)
            await _wait_for(lambda: "已取消" in notices(), pilot)
            assert app._runner.is_chat_running
            assert "已迟到的结果" not in notices()

            release_foreground.set()
            await _wait_for(lambda: not app._is_busy(), pilot)
            assert len(gateway.requests) == 3
            assert [message.content for message in agent.messages if message.role == Role.USER and not message.tool_results] == [
                "后台任务",
                "继续前台",
            ]

    try:
        asyncio.run(scenario())
    finally:
        release_first.set()
        release_second.set()
        release_foreground.set()
        engine.close()


def test_tui_background_notices_match_current_session_binding(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.session import BackgroundTaskFinished
    from vnag.tui.widgets import NoticeWidget

    release = threading.Event()

    def run(cancelled: threading.Event) -> str:
        assert release.wait(5)
        assert not cancelled.is_set()
        return "旧会话的结果"

    manager = TaskManager()
    engine = AgentEngine(_TuiFakeGateway(), home_dir=tmp_path / "home", mcp_configs={}, task_manager=manager)
    engine.init()
    profile = Profile(name="review", prompt="系统", tools=["delegate"])
    assert engine.add_profile(profile)
    agent = engine.create_agent(
        profile, path_policy=PathPolicy(cwd=tmp_path, home_dir=engine.home_dir),
    )
    agent.session.cwd = str(tmp_path)
    agent.set_model("fake-model-a")
    original_approval = agent.background_approval

    async def scenario() -> None:
        app = VnagApp(engine=engine, agent=agent, home_dir=engine.home_dir, cwd=tmp_path)

        def notices() -> str:
            return "\n".join(str(widget.render()) for widget in app.query(NoticeWidget))

        async with app.run_test(size=(120, 40)) as pilot:
            hooks = app._hooks
            task = manager.submit(agent.id, run, workspace=tmp_path, writable=False)
            await app._dispatch_user_input("/new")
            assert app.agent.id != agent.id and agent.background_approval is original_approval

            await app._dispatch_user_input(f"/cancel {task.task_id[:8]}")
            assert manager.status(agent.id, task.task_id).status == "running"
            release.set()
            report = await asyncio.to_thread(manager.wait, agent.id, task.task_id, timeout=5)
            await pilot.pause()
            assert report.status == "completed"
            await app._dispatch_user_input("/tasks")
            assert "暂无后台任务" in notices()
            assert "旧会话的结果" not in notices()

            await app._dispatch_user_input(f"/sessions {agent.id}")
            assert app.agent is agent
            app.post_message(BackgroundTaskFinished(hooks, report))
            await pilot.pause()
            assert task.task_id[:8] not in notices()

            await app._dispatch_user_input(f"/tasks {task.task_id[:8]}")
            assert "旧会话的结果" in notices()

            await app._dispatch_user_input("/fork 分支")
            branch = app.agent
            assert branch.parent_id == agent.id
            await app._dispatch_user_input(f"/sessions {agent.id}")
            assert branch.background_approval is original_approval
        assert agent.background_approval is original_approval

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        engine.close()


def test_tui_window_restores_todos_counts_full_export_and_fork(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.status import TodoBar
    from vnag.tui.widgets import NoticeWidget
    from vnag.tui.worker import CompactFinished
    from vnag.window import WindowAgent, WindowEngine

    workspace = tmp_path / "workspace"
    other_workspace = tmp_path / "other"
    workspace.mkdir()
    other_workspace.mkdir()
    home = tmp_path / "home"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    call = ToolCall(
        id="tasks-1", name="write_todos",
        arguments={"todos": [{"content": "恢复旧待办", "status": "in_progress"}]},
    )
    session = Session(
        id="stored", profile="开发助手", name="已压缩历史", cwd=str(workspace),
        summary="历史摘要", offset=5,
        messages=[
            Message(role=Role.SYSTEM, content="原始提示"),
            Message(role=Role.USER, content="只在原文出现的提问"),
            Message(role=Role.ASSISTANT, tool_calls=[call], usage=Usage(input_tokens=8, output_tokens=2)),
            Message(role=Role.USER, tool_results=[ToolResult(id=call.id, name=call.name, content="已记录")]),
            Message(role=Role.ASSISTANT, content="旧答复", usage=Usage(input_tokens=12, output_tokens=3)),
            Message(role=Role.USER, content="最近的请求"),
            Message(role=Role.ASSISTANT, content="最近的答复", usage=Usage(input_tokens=7, output_tokens=4)),
        ],
    )
    with closing(WindowEngine(_TuiFakeGateway(), home_dir=home, mcp_configs={}, path_policy=policy)) as engine:
        engine.init()
        source = tmp_path / "legacy.json"
        source.write_text(session.model_dump_json(), encoding="utf-8")
        assert engine.import_session(source)
        source.write_text(
            session.model_copy(update={"id": "other", "cwd": str(other_workspace)}).model_dump_json(),
            encoding="utf-8",
        )
        assert engine.import_session(source)

        agent = engine.get_agent(session.id, path_policy=policy)
        assert isinstance(agent, WindowAgent)
        assert len(agent.messages) < len(session.messages)
        assert agent.total_tokens() == (27, 9)

        async def scenario() -> None:
            app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert "恢复旧待办" in str(app.query_one(TodoBar).render())
                assert "已压缩前 4 条历史消息" in str(app.query_one(NoticeWidget).render())
                await app._handle_compact_finished(CompactFinished(turn_id=1, compacted=True, warning=None, usage=Usage()))
                assert "已归档前 4 条历史消息" in str(list(app.query(NoticeWidget))[-1].render())
                await app._dispatch_user_input("/stats")
                notices = [str(widget.render()) for widget in app.query(NoticeWidget)]
                assert any("消息数: 7" in notice and "累计 Token: 36" in notice for notice in notices)

                await app._dispatch_user_input("/sessions other")
                assert app.agent is agent
                assert "会话属于其他工作区" in str(list(app.query(NoticeWidget))[-1].render())

                await app._dispatch_user_input("/export completed.md")
                markdown = (workspace / "completed.md").read_text(encoding="utf-8")
                assert "只在原文出现的提问" in markdown and "最近的答复" in markdown

                await app._dispatch_user_input("/fork 已分支")
                assert isinstance(app.agent, WindowAgent)
                assert app.agent.parent_id == agent.id
                assert engine.export_session(app.agent.id).messages == session.messages

        asyncio.run(scenario())


@pytest.mark.parametrize(
    ("owns_engine", "idle"), [(True, False), (True, True), (False, False)],
    ids=["launcher-busy", "launcher-idle", "embedded"],
)
def test_tui_background_teardown_respects_engine_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, owns_engine: bool, idle: bool,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui import app as tui_app

    release = threading.Event()
    started = threading.Event()

    def background(_cancelled: threading.Event) -> str:
        started.set()
        assert release.wait(5)
        return "后台结果"

    manager = TaskManager()
    gateway = _TuiFakeGateway()
    home = tmp_path / "home"
    engine = AgentEngine(gateway, home_dir=home, mcp_configs={}, task_manager=manager)
    engine.init()
    task = manager.submit("owner", background, workspace=tmp_path, writable=False)
    expected_status = "cancelling" if owns_engine else "running"
    waits: list[str] = []
    closes: list[bool] = []
    terminal_released = threading.Event()
    close_engine = engine.close

    def observe_close() -> None:
        closes.append(terminal_released.is_set())
        release.set()
        close_engine()

    def wait_idle(timeout: float) -> bool:
        waits.append(manager.status("owner", task.task_id).status)
        return idle

    def run_app(app: tui_app.VnagApp) -> None:
        if owns_engine:
            assert "`ask_user`" in app.agent.messages[0].content
            assert "ask_user" in {s.name for s in app.agent._get_tool_schemas()}

        async def scenario() -> None:
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                monkeypatch.setattr(app._runner, "wait_idle", wait_idle)
                with monkeypatch.context() as patch:
                    patch.setattr(type(app._runner), "is_running", property(lambda _: True))
                    await app.action_quit_app()
                    assert app._quit_timer is not None
                    assert manager.status("owner", task.task_id).status == expected_status

        asyncio.run(scenario())
        terminal_released.set()

    def bootstrap(*, background_tasks: bool, **_kwargs: Any) -> tuple[AgentEngine, str]:
        assert background_tasks
        return engine, engine.default_gateway_name

    monkeypatch.setattr(engine, "close", observe_close)
    try:
        assert started.wait(5)
        if owns_engine:
            monkeypatch.setattr(tui_app.VnagApp, "run", run_app)
            monkeypatch.setattr(tui_app, "setup_logging", lambda **_kwargs: None)
            monkeypatch.setattr(tui_app, "bootstrap_engine", bootstrap)
            tui_app.run_tui(home_dir=str(home), cwd=tmp_path, model="fake-model-a")
            with pytest.raises(ToolError, match="调度器已关闭"):
                manager.submit("other", background, workspace=tmp_path, writable=False)
        else:
            agent = engine.create_agent(Profile(name="review", prompt="系统", tools=["delegate"]))
            agent.set_model("fake-model-a")
            run_app(tui_app.VnagApp(engine=engine, agent=agent, home_dir=home, cwd=tmp_path))

        assert waits == [expected_status]
        assert closes == ([True] if idle else [])
        release.set()
        report = manager.wait("owner", task.task_id, timeout=5)
        assert report.status == ("cancelled" if owns_engine else "completed")
    finally:
        release.set()
        close_engine()


def test_tui_app_approve_cancel_isolation_ask_result_and_retry_attachments(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import ApproveModal, AskUserModal
    from vnag.tui.widgets import AssistantMessageWidget

    ws: Path = (tmp_path / "ws_modal").resolve()
    ws.mkdir()
    img_path: Path = ws / "demo.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    home_dir: Path = (tmp_path / "home_modal").resolve()

    gw = _TuiFakeGateway(
        steps=[
            # 第 1 轮：write 审批弹窗打开后按 Esc 取消，确认弹窗立刻关闭且不污染 _approved_tools
            [
                Delta(
                    id="m0",
                    tool_calls=[ToolCall(id="w0", name="write", arguments={"file_path": "blocked.txt", "content": "no"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="m0_end", content="写入被拒", finish_reason=FinishReason.STOP)],
            [Delta(id="t0", content="首轮", finish_reason=FinishReason.STOP)],
            # 第 2 轮：write 仍须弹出审批，按 a 允许，随后 ask_user 选 A方案 并核查真实 tool_results
            [
                Delta(
                    id="m1",
                    tool_calls=[ToolCall(id="w1", name="write", arguments={"file_path": "approved.txt", "content": "ok"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="m2",
                    tool_calls=[
                        ToolCall(id="ask1", name="ask_user", arguments={"question": "选择方案", "choices": ["A方案", "B方案"]}),
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="m3", content="第二轮完成", finish_reason=FinishReason.STOP)],
            # 第 3 轮：验证显式传入图片附件发送完整保留原附件
            [Delta(id="m4", content="附件发送成功", finish_reason=FinishReason.STOP)],
        ]
    )
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw, home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, path_policy=policy)
        agent.set_model("fake-model-a")

        app = VnagApp(
            engine=engine,
            agent=agent,
            home_dir=home_dir,
            cwd=ws,
            permission_mode="ask",
        )
        async with app.run_test(size=(120, 40)) as pilot:
            # 1. 弹出 ApproveModal -> Esc 拒绝关闭弹窗，再尝试迟到 resolve_approve("allow_always") 无效
            await app._dispatch_user_input("测试拒绝写入")
            await _wait_for(lambda: isinstance(app.screen, ApproveModal), pilot)
            await pilot.press("escape")
            await _wait_for(lambda: not isinstance(app.screen, ApproveModal), pilot)
            assert app._gate.resolve_approve("approve-1", "write", "allow_always") is False
            await _wait_for(lambda: not app._runner.is_running, pilot)
            assert not (ws / "blocked.txt").exists()
            assert app._gate.has_pending is False

            # 2. 第二轮 write 仍触发 ApproveModal（证明上轮未误授权），选 a 允许，再选 ask_user 第 1 项
            await app._dispatch_user_input("写入并提问")
            await _wait_for(lambda: isinstance(app.screen, ApproveModal), pilot)
            await pilot.press("a")

            await _wait_for(lambda: isinstance(app.screen, AskUserModal), pilot)
            await pilot.press("enter")
            await _wait_for(
                lambda: not app._runner.is_running
                and any("第二轮完成" in w.raw_text for w in app.query(AssistantMessageWidget)),
                pilot,
            )
            assert (ws / "approved.txt").read_text(encoding="utf-8") == "ok"
            # 核实下一轮发给网关的真实 tool_results 收到用户选择的 A方案
            ask_req = next(
                req for req in gw.requests
                if req.messages[-1].tool_results and req.messages[-1].tool_results[0].name == "ask_user"
            )
            assert ask_req.messages[-1].tool_results[0].content == "A方案"

            # 3. 显式携带图片附件发起新一轮，验证附件经复验后完整随请求发出
            att = Attachment(kind=AttachmentKind.IMAGE, name="demo.png", mime="image/png", path=str(img_path))
            await app._start_chat_turn("分析图片", attachments=[att])
            await _wait_for(
                lambda: not app._runner.is_running
                and any("附件发送成功" in w.raw_text for w in app.query(AssistantMessageWidget)),
                pilot,
            )
            last_req_user = gw.requests[-1].messages[-1]
            assert last_req_user.content == "分析图片"
            assert len(last_req_user.attachments) == 1
            assert last_req_user.attachments[0].name == "demo.png"

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_prompt_history_at_path_git_branch_and_export_markdown(tmp_path: Path) -> None:
    # 1. PromptHistory 兼容旧 FileHistory 多行 `+` 记录、多行 JSON、草稿暂存与多实例合并写
    home_dir: Path = tmp_path / "hist_home"
    home_dir.mkdir()
    (home_dir / "cli_history.txt").write_text(
        "# 2026-01-01\n+legacy line1\n+legacy line2\n# 2026-01-02\nplain line\n",
        encoding="utf-8",
    )
    hist = PromptHistory(home_dir)
    hist_peer = PromptHistory(home_dir)
    assert hist.entries == ["legacy line1\nlegacy line2", "plain line"]
    hist.record("第一行\n第二行")
    hist.record("第一行\n第二行")  # 相邻去重
    hist_peer.record("另一终端输入")  # 并发实例应先重读再合并，不覆盖前者

    assert hist.previous("当前草稿") == "第一行\n第二行"
    assert hist.previous("ignored") == "plain line"
    assert hist.next() == "第一行\n第二行"
    assert hist.next() == "当前草稿"

    reloaded = PromptHistory(home_dir)
    assert reloaded.entries == ["legacy line1\nlegacy line2", "plain line", "第一行\n第二行", "另一终端输入"]

    # 2. @ 路径匹配：支持目录与子目录，忽略隐藏项，拒绝穿越与越界符号链接
    ws: Path = (tmp_path / "ws_at").resolve()
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "README.md").write_text("# hi\n", encoding="utf-8")
    (ws / ".secret").write_text("hidden\n", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    outside: Path = tmp_path / "outside.txt"
    outside.write_text("out\n", encoding="utf-8")
    (ws / "escape_link.txt").symlink_to(outside)

    assert extract_at_path_partial("请分析 @src/m") == (4, "src/m")
    assert extract_at_path_partial("hello@world") is None
    root_matches: list[str] = match_workspace_paths(ws, "")
    assert "src/" in root_matches and "README.md" in root_matches
    assert ".secret" not in root_matches
    assert "__pycache__/" not in root_matches
    assert "escape_link.txt" not in root_matches
    assert match_workspace_paths(ws, "src/m") == ["src/main.py"]
    assert match_workspace_paths(ws, "../") == []
    assert match_workspace_paths(ws, "/etc/pass") == []

    # 3. detect_git_branch 支持常规分支、分离 HEAD 与 worktree .git 指针文件
    repo_dir: Path = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    (repo_dir / ".git" / "HEAD").write_text("ref: refs/heads/feat/tui-p3\n", encoding="utf-8")
    sub_dir: Path = repo_dir / "pkg" / "sub"
    sub_dir.mkdir(parents=True)
    assert detect_git_branch(sub_dir) == "feat/tui-p3"

    (repo_dir / ".git" / "HEAD").write_text("0123456789abcdef\n", encoding="utf-8")
    assert detect_git_branch(repo_dir) == "0123456"

    wt_dir: Path = tmp_path / "worktree"
    wt_dir.mkdir()
    real_git_dir: Path = tmp_path / "real_git_wt"
    real_git_dir.mkdir()
    (real_git_dir / "HEAD").write_text("ref: refs/heads/wt-branch\n", encoding="utf-8")
    (wt_dir / ".git").write_text(f"gitdir: {real_git_dir}\n", encoding="utf-8")
    assert detect_git_branch(wt_dir) == "wt-branch"

    # 4. export_session_markdown 全段脱敏并按嵌套反引号动态加宽围栏
    session = Session(
        id="exp-1",
        profile="开发助手",
        name="导出样例",
        gateway_name="MainGW",
        model="fake-model-a",
        reasoning_effort="high",
        summary="前置背景摘要 api_key=sk-summarysecret123",
        offset=1,
        messages=[
            Message(role=Role.SYSTEM, content="sys"),
            Message(role=Role.USER, content="请检查 demo.py，token=Bearer secret-user-tok"),
            Message(
                role=Role.ASSISTANT,
                thinking="先查看代码\n```python\nprint(1)\n```\nsk-thinksecret456",
                content="检查完毕，密钥 sk-bodysecret789。",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit",
                        arguments={"file_path": "demo.py", "old_string": "a = 1", "new_string": "a = 2"},
                    )
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[ToolResult(id="c1", name="edit", content="已修改", is_error=False)],
            ),
        ],
    )
    md: str = export_session_markdown(session, cwd=ws)
    assert "# 导出样例" in md
    assert "## 历史摘要" in md and "前置背景摘要" in md
    assert "<summary>思考过程</summary>" in md
    assert "````text" in md  # 思考含 ```，围栏自动升级为 4 反引号
    assert "```diff" in md and "+a = 2" in md
    assert "检查完毕" in md
    for leaked in ("sk-summarysecret123", "secret-user-tok", "sk-thinksecret456", "sk-bodysecret789"):
        assert leaked not in md


def test_tui_app_six_enhancements_e2e(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.status import StatusBar
    from vnag.tui.widgets import AssistantMessageWidget, ComposerArea, NoticeWidget

    ws: Path = (tmp_path / "ws_enh").resolve()
    (ws / ".git").mkdir(parents=True)
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/new\n", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "src" / "demo.py").write_text("x = 1\n", encoding="utf-8")
    home_dir: Path = (tmp_path / "home_enh").resolve()
    (home_dir / "connect_openai.json").parent.mkdir(parents=True, exist_ok=True)
    (home_dir / "connect_openai.json").write_text('{"api_key": "sk-never-touch"}', encoding="utf-8")

    gw = _TuiFakeGateway(
        gateway_name="MainGW",
        steps=[
            [
                Delta(
                    id="e1",
                    content="第一轮完成",
                    usage=Usage(input_tokens=20, cache_read_tokens=80, output_tokens=10),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [Delta(id="t1", content="增强测试", finish_reason=FinishReason.STOP)],
            [
                Delta(
                    id="e2",
                    content="第二轮完成",
                    usage=Usage(input_tokens=30, cache_read_tokens=70, output_tokens=10),
                    finish_reason=FinishReason.STOP,
                )
            ],
        ],
    )
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw, gateway_name="MainGW", home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="MainGW", path_policy=policy)
        agent.set_model("fake-model-a")

        app = VnagApp(
            engine=engine,
            agent=agent,
            home_dir=home_dir,
            cwd=ws,
            permission_mode="ask",
        )
        async with app.run_test(size=(150, 40)) as pilot:
            await pilot.pause()
            status_bar = app.query_one(StatusBar)
            assert "(new)" in status_bar.metrics_text

            # 1. 发送两轮并验证底栏缓存命中率 + 历史翻阅 ↑/↓ 与草稿恢复
            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("第一条问题")
            await pilot.press("enter")
            await _wait_for(lambda: not app._runner.is_running and len(app.query(AssistantMessageWidget)) >= 1, pilot)
            assert "cache 80%" in status_bar.metrics_text

            composer.load_text("第二条问题")
            await pilot.press("enter")
            await _wait_for(lambda: not app._runner.is_running and len(app.query(AssistantMessageWidget)) >= 2, pilot)

            composer.load_text("未发草稿")
            composer.move_cursor(composer.document.end)
            await pilot.press("up")
            await pilot.pause()
            assert composer.text == "第二条问题"
            await pilot.press("up")
            await pilot.pause()
            assert composer.text == "第一条问题"
            await pilot.press("down")
            await pilot.pause()
            assert composer.text == "第二条问题"
            await pilot.press("down")
            await pilot.pause()
            assert composer.text == "未发草稿"
            assert (home_dir / "cli_history.txt").is_file()

            # 2. @ 工作区路径补全：连续 Tab 验证目录下钻不追空格 + 文件自动追加空格
            composer.clear()
            composer.load_text("请分析 @s")
            composer.move_cursor(composer.document.end)
            await pilot.pause()
            assert composer.slash_popup_visible is True
            await pilot.press("tab")
            await pilot.pause()
            assert composer.text == "请分析 @src/"
            assert composer.slash_popup_visible is True
            await pilot.press("tab")
            await pilot.pause()
            assert composer.text == "请分析 @src/demo.py "
            assert composer.slash_popup_visible is False
            composer.clear()

            # 3. Shift+Tab 异步循环切换推理档位（默认 -> low -> medium -> high -> 默认）
            assert app.agent.reasoning_effort is None
            await pilot.press("shift+tab")
            await _wait_for(lambda: app.agent.reasoning_effort == "low", pilot)
            await pilot.press("shift+tab")
            await _wait_for(lambda: app.agent.reasoning_effort == "medium", pilot)
            await pilot.press("shift+tab")
            await _wait_for(lambda: app.agent.reasoning_effort == "high", pilot)
            await pilot.press("shift+tab")
            await _wait_for(lambda: app.agent.reasoning_effort is None, pilot)

            # 4. /permission 直接切换与选择器
            await app._dispatch_user_input("/permission read_only")
            assert app.permission_mode == "read_only"
            assert app._gate.permission_mode == "read_only"
            assert "read_only" in status_bar.metrics_text

            await app._dispatch_user_input("/permission")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.press("escape")
            await _wait_for(lambda: not isinstance(app.screen, PickerModal), pilot)

            # 5. /reload 热刷新 Skills 与 MCP 不存在服务报错
            skill_dir: Path = home_dir / "skills" / "tui-hot-skill"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: tui-hot-skill\ndescription: hot reload test\n---\nbody\n",
                encoding="utf-8",
            )
            await app._dispatch_user_input("/reload")
            await pilot.pause()
            notices = [str(w.render()) for w in app.query(NoticeWidget)]
            assert any("tui-hot-skill" in t for t in notices)

            await app._dispatch_user_input("/reload mcp missing-srv")
            await pilot.pause()
            notices = [str(w.render()) for w in app.query(NoticeWidget)]
            assert any("missing-srv" in t and "失败" in t for t in notices)

            # 6. /export 合法路径写出 Markdown；越界路径与凭据文件被 PathPolicy 拒绝
            await app._dispatch_user_input("/export out/chat.md")
            await pilot.pause()
            exported: Path = ws / "out" / "chat.md"
            assert exported.is_file()
            md_text: str = exported.read_text(encoding="utf-8")
            assert "第一条问题" in md_text and "第二轮完成" in md_text

            await app._dispatch_user_input("/export ../escape.md")
            await app._dispatch_user_input(f"/export {home_dir / 'connect_openai.json'}")
            await pilot.pause()
            assert not (tmp_path / "escape.md").exists()
            assert "sk-never-touch" in (home_dir / "connect_openai.json").read_text(encoding="utf-8")

            # 7. 输入 /exit 回车必须正常触发 App.exit() 退出，不得与 MessagePump._closing 冲突卡死
            composer.clear()
            composer.load_text("/exit")
            composer.move_cursor(composer.document.end)
            await pilot.pause()
            await pilot.press("enter")
            await _wait_for(lambda: app._exit is True, pilot)
            assert app._shutting_down is True

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_app_interactive_ux_details_autogrow_cursor_modal_scroll_and_warnings(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.containers import VerticalScroll
    from textual.widgets import Static

    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.widgets import ComposerArea, NoticeWidget

    ws: Path = (tmp_path / "ws_ux").resolve()
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
    home_dir: Path = (tmp_path / "home_ux").resolve()

    gw = _TuiFakeGateway(
        gateway_name="UxGW",
        steps=[
            [
                Delta(
                    id="long1",
                    content="\n".join(f"第 {i} 行内容" for i in range(1, 55)),
                    usage=Usage(input_tokens=100, output_tokens=50),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [Delta(id="t1", content="长会话", finish_reason=FinishReason.STOP)],
        ],
    )
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw, gateway_name="UxGW", home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="UxGW", path_policy=policy)
        agent.set_model("fake-model-a")

        app = VnagApp(
            engine=engine,
            agent=agent,
            home_dir=home_dir,
            cwd=ws,
            startup_warnings=["跳过网关 [Demo]: 示例启动告警"],
        )
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", ComposerArea)
            assert any("示例启动告警" in str(w.render()) for w in app.query(NoticeWidget))

            # 1. 多行输入自动增高（不超过 max-height=8）
            h1: int = composer.region.height
            await pilot.press("a", "ctrl+j", "b", "ctrl+j", "c", "ctrl+j", "d")
            await pilot.pause()
            assert composer.region.height > h1 and composer.region.height <= 8

            # 2. 光标移离 @ 片段时自动隐藏路径补全面板
            composer.clear()
            await pilot.press("a", "space", "@", "s")
            await pilot.pause()
            assert composer.slash_popup_visible is True
            await pilot.press("left", "left", "left")
            await pilot.pause()
            assert composer.slash_popup_visible is False

            # 3. PickerModal 打开时 Ctrl+C 关闭弹窗而不清空背后草稿
            composer.load_text("KEEP_DRAFT")
            await app._dispatch_user_input("/model")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.press("ctrl+c")
            await _wait_for(lambda: not isinstance(app.screen, PickerModal), pilot)
            assert composer.text == "KEEP_DRAFT"

            # 4. 多行历史条目支持连续 ↑/↓ 翻阅
            app._prompt_history.record("旧单行")
            app._prompt_history.record("多行1\n多行2\n多行3")
            composer.clear()
            await pilot.press("up")
            await pilot.pause()
            assert composer.text == "多行1\n多行2\n多行3"
            await pilot.press("up")
            await pilot.pause()
            assert composer.text == "旧单行"
            await pilot.press("down")
            await pilot.pause()
            assert composer.text == "多行1\n多行2\n多行3"
            await pilot.press("down")
            await pilot.pause()
            assert composer.text == ""

            # 5. 上滚出现回底提示条：点击回底与手动滚回底部均自动隐藏
            await app._dispatch_user_input("生成长输出")
            await _wait_for(lambda: not app._runner.is_running, pilot)
            scroll = app.query_one("#chat-scroll", VerticalScroll)
            hint = app.query_one("#jump-bottom", Static)
            scroll.scroll_home(animate=False)
            await pilot.pause()
            await app._append_notice("测试通知1")
            await pilot.pause()
            assert hint.has_class("-visible") is True
            await pilot.click(hint)
            await pilot.pause(0.1)
            assert hint.has_class("-visible") is False

            scroll.scroll_home(animate=False)
            await pilot.pause()
            await app._append_notice("测试通知2")
            await pilot.pause()
            assert hint.has_class("-visible") is True
            scroll.scroll_end(animate=False)
            await pilot.pause(0.1)
            assert hint.has_class("-visible") is False

            # 6. 焦点在对话区时按 Esc 恢复聚焦到输入框
            scroll.focus()
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert app.focused is composer

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_p33_banner_status_todo_activity_shortcuts_args_and_image_attachments(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import OptionList, Static

    from vnag.tui.app import VnagApp
    from vnag.tui.banner import WelcomeBanner
    from vnag.tui.commands import match_slash_commands_ranked
    from vnag.tui.modals import PickerModal
    from vnag.tui.status import ActivityBar, ContextBar, StatusBar, TodoBar
    from vnag.tui.widgets import ComposerArea, NoticeWidget, ToolCard

    ws: Path = (tmp_path / "ws_p33").resolve()
    ws.mkdir()
    (ws / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ws / "demo.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "outside.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    home_dir: Path = (tmp_path / "home_p33").resolve()
    skill_dir: Path = home_dir / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: sample skill\n---\nbody\n",
        encoding="utf-8",
    )

    # 运行中命令排序：允许命令置顶，禁止命令沉底
    ranked = match_slash_commands_ranked("/", busy=True)
    allowed_flags = [ok for _, ok in ranked]
    assert allowed_flags == sorted(allowed_flags, reverse=True)
    assert ranked[0][1] is True and ranked[-1][1] is False

    gw = _TuiFakeGateway(
        gateway_name="P33GW",
        steps=[
            # Turn 1: write_todos (1/2) + edit (+1 -1) + failed read (auto-expand!)
            [
                Delta(
                    id="p1",
                    tool_calls=[
                        ToolCall(
                            id="td1",
                            name="write_todos",
                            arguments={
                                "todos": [
                                    {"content": "梳理需求", "status": "completed"},
                                    {"content": "修改代码", "status": "in_progress"},
                                ]
                            },
                        ),
                        ToolCall(
                            id="ed1",
                            name="edit",
                            arguments={
                                "file_path": "demo.py",
                                "old_string": "x = 1",
                                "new_string": "x = 2",
                            },
                        ),
                        ToolCall(
                            id="rd1",
                            name="read",
                            arguments={"file_path": "missing_file.py"},
                        ),
                    ],
                    usage=Usage(input_tokens=80_000, output_tokens=200),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="p2",
                    content="已检查图片与代码",
                    usage=Usage(input_tokens=92_000, output_tokens=50),
                    finish_reason=FinishReason.STOP,
                )
            ],
            [Delta(id="title", content="P33测试", finish_reason=FinishReason.STOP)],
        ],
    )
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw, gateway_name="P33GW", home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="P33GW", path_policy=policy)
        agent.set_model("fake-model-a")

        # 1. 双档响应式封面：< 80 列隐藏骏马仅保留极简纯文字；>= 80 列展示 24×10 骏马 + 纯文字欢迎头
        narrow_app = VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=ws)
        async with narrow_app.run_test(size=(72, 24)) as pilot:
            await pilot.pause()
            assert len(narrow_app.query(WelcomeBanner)) == 1
            assert narrow_app.query_one("#welcome-art", Static).has_class("-hidden") is True
            assert "VeighNa Agent" in str(narrow_app.query_one("#welcome-title", Static).render())

        # 2. 宽屏完整交互测试
        app = VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=ws, permission_mode="full_auto")
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", ComposerArea)
            art_widget = app.query_one("#welcome-art", Static)
            assert art_widget.has_class("-hidden") is False
            assert len(str(art_widget.render()).splitlines()) == 10
            assert "VeighNa Agent" in str(app.query_one("#welcome-title", Static).render())
            assert "demo-skill" in str(app.query_one("#welcome-meta", Static).render())

            # 3. Shift+Tab 动态切换输入框推理强度边框 CSS 类
            await pilot.press("shift+tab")
            await _wait_for(lambda: app.agent.reasoning_effort == "low", pilot)
            assert composer.has_class("-effort-low") is True

            # 4. 二级参数补全（/permission ）+ 边框计数标题
            composer.load_text("/permission ")
            composer.move_cursor(composer.document.end)
            await pilot.pause()
            popup = app.query_one("#slash-popup", OptionList)
            assert composer.slash_popup_visible is True
            assert "(1/4)" in str(popup.border_title or "")
            await pilot.press("tab")
            await pilot.pause()
            assert composer.text == "/permission auto_edits"
            composer.clear()

            # 5. 发送含 @chart.png 与越界 @../outside.png 的消息：合法图片自动挂载，越界被拒
            composer.load_text("请分析 @chart.png 并忽略 @../outside.png")
            await pilot.press("enter")
            await _wait_for(lambda: not app._runner.is_running, pilot)
            assert app.query_one("#activity-bar", ActivityBar).active is False

            first_req_user = gw.requests[0].messages[-1]
            assert len(first_req_user.attachments) == 1
            assert first_req_user.attachments[0].name == "chart.png"
            assert any("已忽略图片" in str(w.render()) for w in app.query(NoticeWidget))

            # 6. TodoBar 联动 write_todos；edit 标题含 (+1 -1)；失败 read 卡自动展开
            todo_bar = app.query_one("#todo-bar", TodoBar)
            assert todo_bar.has_class("-visible") is True
            assert "1/2" in str(todo_bar.render()) and "修改代码" in str(todo_bar.render())

            cards = list(app.query(ToolCard))
            edit_card = next(c for c in cards if c.tool_name == "edit")
            read_card = next(c for c in cards if c.tool_name == "read")
            assert "(+1 -1)" in str(edit_card.title)
            assert read_card.collapsed is False

            # 7. 上下文占比 >= 90% 时 ContextBar 进入 -danger 预警态
            ctx_bar = app.query_one("#context-bar", ContextBar)
            assert ctx_bar.has_class("-danger") is True
            assert "↑" in app.query_one(StatusBar).metrics_text

            # 8. Ctrl+R 模糊检索历史回填输入框
            await pilot.press("ctrl+r")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.press("enter")
            await _wait_for(lambda: not isinstance(app.screen, PickerModal), pilot)
            assert "chart.png" in composer.text

            # 9. 非空输入框 Ctrl+D 向右删字不退出；空输入 ? 弹帮助，空输入 Ctrl+D 优雅退出
            composer.load_text("ab")
            composer.move_cursor((0, 0))
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert composer.text == "b" and app._exit is False

            composer.clear()
            before_notices: int = len(app.query(NoticeWidget))
            await pilot.press("question_mark")
            await pilot.pause()
            assert len(app.query(NoticeWidget)) > before_notices

            await pilot.press("ctrl+d")
            await _wait_for(lambda: app._exit is True, pilot)

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_p33_polish_edge_cases_security_todos_stale_events_and_narrow_bar(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.constant import AttachmentKind, Role
    from vnag.object import Attachment, Message, Session, ToolCall, ToolResult, Usage
    from vnag.tui.app import VnagApp, _WorkerEventMessage
    from vnag.tui.commands import (
        extract_image_attachments,
        match_command_arguments,
        revalidate_image_attachments,
    )
    from vnag.tui.history import extract_latest_todos
    from vnag.tui.status import ActivityBar, ContextBar
    from vnag.tui.widgets import ComposerArea, NoticeWidget
    from vnag.tui.worker import CompactFinished, TitleFinished

    ws: Path = (tmp_path / "ws_polish").resolve()
    ws.mkdir()
    home_dir: Path = (tmp_path / "home_polish").resolve()
    policy = PathPolicy(cwd=ws, home_dir=home_dir)

    # 1. 图片附件安全校验：合法 PNG + 引号含空格路径 + 中文标点紧接 + 拒绝软链非图/伪造魔数
    valid_png: bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    (ws / "chart.png").write_bytes(valid_png)
    sub_dir: Path = ws / "sub dir"
    sub_dir.mkdir()
    (sub_dir / "pic 1.png").write_bytes(valid_png)
    (ws / "fake.png").write_text("not really a png", encoding="utf-8")
    (ws / "note.txt").write_text("secret text", encoding="utf-8")
    symlink_png: Path = ws / "link.png"
    symlink_png.symlink_to(ws / "note.txt")

    atts, warns = extract_image_attachments(
        '先看 @chart.png，再看 @"sub dir/pic 1.png"，屏蔽 @fake.png 和 @link.png',
        policy=policy,
    )
    assert [a.name for a in atts] == ["chart.png", "pic 1.png"]
    assert len(warns) == 2

    # 2. /retry 附件复验：原文件被替换为伪造内容后被拦截
    (ws / "chart.png").write_text("corrupted", encoding="utf-8")
    rechecked, re_warns = revalidate_image_attachments(atts, policy=policy)
    assert [a.name for a in rechecked] == ["pic 1.png"]
    assert len(re_warns) == 1

    # 3. 二级参数匹配排序：精确 > 前缀 > 子串
    hit = match_command_arguments(
        "/gateway ai",
        gateways=["OpenAI", "ai-pro", "ai"],
        profiles=[],
        reasoning_efforts=[],
    )
    assert hit is not None
    assert [v for v, _ in hit[1]] == ["ai", "ai-pro", "OpenAI"]

    # 4. extract_latest_todos 批次配对：忽略失败、未闭合与重复/空 ID 污染
    session = Session(
        id="s_todo",
        profile="开发助手",
        name="待办测试",
        messages=[
            Message(role=Role.USER, content="start"),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="write_todos",
                        arguments={"todos": [{"content": "旧任务", "status": "in_progress"}]},
                    )
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[ToolResult(id="t1", name="write_todos", content="ok", is_error=False)],
            ),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="write_todos",
                        arguments={"todos": [{"content": "失败覆盖", "status": "pending"}]},
                    ),
                    ToolCall(
                        id="",
                        name="write_todos",
                        arguments={"todos": [{"content": "空ID失败", "status": "pending"}]},
                    ),
                ],
            ),
            Message(
                role=Role.USER,
                tool_results=[
                    ToolResult(id="t1", name="write_todos", content="err", is_error=True),
                    ToolResult(id="", name="write_todos", content="err", is_error=True),
                ],
            ),
            # 末尾未闭合的 write_todos 调用（无 ToolResult），不得生效
            Message(
                role=Role.ASSISTANT,
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="write_todos",
                        arguments={"todos": [{"content": "未闭合", "status": "pending"}]},
                    )
                ],
            ),
        ],
    )
    assert extract_latest_todos(session) == (("旧任务", "in_progress"),)

    # 5. ContextBar 未挂载调用不抛异常（NoActiveAppError 防护）
    unmounted_bar = ContextBar()
    unmounted_bar.update_usage(context_tokens=50_000, context_window=100_000)
    assert unmounted_bar._used == 50_000 and unmounted_bar._window == 100_000

    # 6. UI 侧验证：迟到 CompactFinished/TitleFinished 不误停新轮 ActivityBar；忙碌态禁用参数补全；36 列极窄 ContextBar 不溢出；/retry 拦截已删除附件
    (ws / "retry_pic.png").write_bytes(valid_png)
    gw = _TuiFakeGateway(
        gateway_name="PolishGW",
        steps=[
            [Delta(id="r1", content="第一轮", finish_reason=FinishReason.STOP)],
            [Delta(id="r2", content="重发成功", finish_reason=FinishReason.STOP)],
        ],
    )
    engine = AgentEngine(gw, gateway_name="PolishGW", home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="PolishGW", path_policy=policy)
        agent.set_model("fake-model-a")

        app = VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=ws)
        async with app.run_test(size=(36, 20)) as pilot:
            await pilot.pause()
            ctx_bar = app.query_one("#context-bar", ContextBar)
            ctx_bar.update_usage(context_tokens=95_000, context_window=100_000)
            await pilot.pause()
            assert len(str(ctx_bar.render())) <= 32

            # 模拟活跃轮次 99 正在运行，投递 turn_id=1 的迟到 Compact/Title 事件
            activity = app.query_one("#activity-bar", ActivityBar)
            app._active_turn_id = 99
            activity.start("思考中…")
            app._command_busy = True
            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("/permission ")
            composer.move_cursor(composer.document.end)
            await pilot.pause()
            assert composer.slash_popup_visible is False
            app._command_busy = False
            composer.clear()

            app.post_message(_WorkerEventMessage(CompactFinished(turn_id=1, compacted=True, warning=None, usage=Usage())))
            app.post_message(_WorkerEventMessage(TitleFinished(turn_id=1, title="迟到标题")))
            await pilot.pause()
            assert activity.active is True
            activity.stop()
            app._active_turn_id = 0

            # 先正常发带 @retry_pic.png 的轮次，随后删图再复用该附件对象发送，确认复验拦截且发告警
            att = Attachment(kind=AttachmentKind.IMAGE, name="retry_pic.png", mime="image/png", path=str(ws / "retry_pic.png"))
            await app._start_chat_turn("检查图片", attachments=[att])
            await _wait_for(lambda: not app._runner.is_running, pilot)
            assert len(gw.requests[0].messages[-1].attachments) == 1

            (ws / "retry_pic.png").unlink()
            await app._start_chat_turn("再次检查图片", attachments=[att])
            await _wait_for(lambda: len(gw.requests) >= 2 and not app._runner.is_running, pilot)
            assert len(gw.requests[1].messages[-1].attachments) == 0
            assert any("已忽略图片" in str(w.render()) for w in app.query(NoticeWidget))

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_polish_review_regressions(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea, NoticeWidget
    from vnag.tui.worker import count_diff_changes

    # 1. Diff 统计不误跳 `++counter;` 新增行，且对超长 Diff 在截断前统计
    diff_text: str = "--- a/demo.cpp\n+++ b/demo.cpp\n@@ -1 +1 @@\n-x;\n+++counter;\n"
    assert count_diff_changes(diff_text) == (1, 1)

    events: list[Any] = []
    tracer = TuiTurnTracer(
        session_id="s-diff",
        profile_name="开发助手",
        cwd=tmp_path,
        log_dir=tmp_path / "logs",
        post_event=events.append,
    )
    tracer.begin_turn(1)
    big_old: str = "\n".join(f"old_line_{idx}_" + ("a" * 80) for idx in range(100))
    big_new: str = "\n".join(f"new_line_{idx}_" + ("b" * 80) for idx in range(100))
    tracer.on_tool_start(
        ToolCall(
            id="big1",
            name="edit",
            arguments={"file_path": "big.txt", "old_string": big_old, "new_string": big_new},
        )
    )
    started = [e for e in events if isinstance(e, ToolCardStarted)]
    assert len(started) == 1
    assert started[0].diff_stats == (100, 100)

    # 2. UI 侧验证：/copy 非 ASCII 数字不崩溃、含空格路径补全自动加引号、纯附件失效 /retry 保留原轮、卸载还原 Agent 回调
    ws: Path = (tmp_path / "ws_reg").resolve()
    ws.mkdir()
    spaced_img: Path = ws / "my image.png"
    valid_png: bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    spaced_img.write_bytes(valid_png)
    home_dir: Path = (tmp_path / "home_reg").resolve()

    gw = _TuiFakeGateway(
        gateway_name="RegGW",
        steps=[[Delta(id="r1", content="```python\nx = 1\n```", finish_reason=FinishReason.STOP)]],
    )
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(gw, gateway_name="RegGW", home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="RegGW", path_policy=policy)
        agent.set_model("fake-model-a")

        orig_tracer = agent.tracer
        orig_approve = agent.approve
        orig_ask_handler = agent.ask_handler

        app = VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=ws)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", ComposerArea)

            # 含空格路径补全应输出带引号形式以便图片附件扫描识别
            composer.load_text("@my")
            composer.move_cursor(composer.document.end)
            await pilot.pause()
            await pilot.press("tab")
            await pilot.pause()
            assert composer.text == '@"my image.png" '
            composer.clear()

            # /copy 传入 Unicode 上标数字与超大数字均安全返回用法提示，不抛 ValueError
            app._last_assistant_text = "```python\nx = 1\n```"
            await app._dispatch_user_input("/copy ²")
            await app._dispatch_user_input("/copy " + ("9" * 5000))
            await pilot.pause()
            notices = [str(w.render()) for w in app.query(NoticeWidget)]
            assert any("用法: /copy" in text for text in notices)

            # 已移除的 /retry 命令按未知命令提示，不修改历史也不发送请求
            spaced_img.unlink()
            await app._dispatch_user_input("/retry")
            await pilot.pause()
            assert len(gw.requests) == 0
            notices = [str(w.render()) for w in app.query(NoticeWidget)]
            assert any("未知命令: /retry" in text for text in notices)

        # 退出 TUI 后，外部传入的 Agent 回调必须恢复原状
        assert agent.tracer is orig_tracer
        assert agent.approve is orig_approve
        assert agent.ask_handler is orig_ask_handler

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_tui_permission_auto_edits_get_skill_and_deny_always_gate(tmp_path: Path) -> None:
    from vnag.object import ToolError
    from vnag.tui.worker import ApproveDecision, ApproveRequested, InteractionGate

    ws: Path = (tmp_path / "ws_perm").resolve()
    ws.mkdir()
    other_ws: Path = (tmp_path / "other_ws_perm").resolve()
    other_ws.mkdir()
    home_dir: Path = (tmp_path / "home_perm").resolve()
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(_TuiFakeGateway(), home_dir=home_dir, path_policy=policy)
    engine.init()
    engine_no_policy = AgentEngine(_TuiFakeGateway(), home_dir=tmp_path / "home_no_policy")
    engine_no_policy.init()
    try:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        worker = AgentTool(engine, profile, "mock-model", name="worker")
        engine.register_tool(worker)
        agent = engine.create_agent(profile, save=False, path_policy=policy)

        events: list[object] = []
        next_decision: list[ApproveDecision] = ["deny", "deny", "deny_always", "deny", "deny"]

        def _post(ev: object) -> None:
            events.append(ev)
            if isinstance(ev, ApproveRequested):
                decision: ApproveDecision = next_decision.pop(0) if next_decision else "deny"
                gate.resolve_approve(ev.request_id, ev.tool_name, decision)

        gate = InteractionGate(cwd=ws, permission_mode="auto_edits", post_event=_post)
        gate.begin_turn(1)
        approve = gate.create_approve_callback(agent)

        # auto_edits 自动放行本地工作区编辑、get_skill 与咨询。
        assert approve(ToolCall(id="w1", name="write", arguments={"file_path": "a.txt", "content": "x"})) is True
        assert approve(ToolCall(id="e1", name="edit", arguments={"file_path": "a.txt", "old_string": "x", "new_string": "y"})) is True
        assert approve(ToolCall(id="p1", name="apply_patch", arguments={"input": ""})) is True
        assert approve(ToolCall(id="sk1", name="get_skill", arguments={"skill_name": "demo"})) is True
        assert approve(ToolCall(id="delegate", name="delegate", arguments={"task": "inspect"})) is True
        assert events == []

        # 命令与可写固定角色要经过审批。
        assert approve(ToolCall(id="sh1", name=SHELL_TOOL, arguments={"command": "echo hi"})) is False
        assert approve(ToolCall(id="role", name=worker.name, arguments={"task": "edit"})) is False
        assert len(events) == 2
        assert isinstance(events[0], ApproveRequested) and events[0].tool_name == SHELL_TOOL
        assert isinstance(events[1], ApproveRequested) and events[1].tool_name == worker.name

        # 切到 ask 对 write 选 deny_always 后，再切回 auto_edits 或 full_auto 仍须尊重显式永久拒绝
        gate.permission_mode = "ask"
        assert approve(ToolCall(id="w2", name="write", arguments={"file_path": "b.txt", "content": "x"})) is False
        assert len(events) == 3
        gate.permission_mode = "auto_edits"
        assert approve(ToolCall(id="w3", name="write", arguments={"file_path": "c.txt", "content": "x"})) is False
        assert len(events) == 3
        gate.permission_mode = "full_auto"
        assert approve(ToolCall(id="w4", name="write", arguments={"file_path": "d.txt", "content": "x"})) is False
        assert approve(ToolCall(id="sh2", name=SHELL_TOOL, arguments={"command": "echo ok"})) is True
        assert len(events) == 3

        # 外部直接构造的 Agent 若未绑定 PathPolicy 或工作区与 TUI cwd 不一致，auto_edits 不得静默放行
        gate.reset_session_memory()
        gate.permission_mode = "auto_edits"
        agent_no_policy = engine_no_policy.create_agent(profile, save=False)
        approve_no_policy = gate.create_approve_callback(agent_no_policy)
        assert approve_no_policy(ToolCall(id="np1", name="write", arguments={"file_path": "x.txt", "content": "x"})) is False
        assert len(events) == 4

        agent_other_ws = engine.create_agent(
            profile,
            save=False,
            path_policy=PathPolicy(cwd=other_ws, home_dir=home_dir),
        )
        approve_other_ws = gate.create_approve_callback(agent_other_ws)
        assert approve_other_ws(ToolCall(id="ow1", name="write", arguments={"file_path": "y.txt", "content": "y"})) is False
        assert len(events) == 5

        # read_only 放行 get_skill，但对 write 抛出 ToolError
        gate.permission_mode = "read_only"
        assert approve(ToolCall(id="sk2", name="get_skill", arguments={"skill_name": "demo"})) is True
        with pytest.raises(ToolError, match="只读权限模式"):
            approve(ToolCall(id="w5", name="write", arguments={"file_path": "e.txt", "content": "x"}))
    finally:
        engine_no_policy.close()
        engine.close()


def test_tui_app_default_permission_mode_is_auto_edits(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.status import StatusBar

    ws: Path = (tmp_path / "ws_def_perm").resolve()
    ws.mkdir()
    home_dir: Path = (tmp_path / "home_def_perm").resolve()
    policy = PathPolicy(cwd=ws, home_dir=home_dir)
    engine = AgentEngine(_TuiFakeGateway(), home_dir=home_dir, path_policy=policy)
    engine.init()

    async def _scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=False, path_policy=policy)
        agent.set_model("fake-model-a")

        app = VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=ws)
        assert app.permission_mode == "auto_edits"
        assert app._gate.permission_mode == "auto_edits"
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            status_bar = app.query_one(StatusBar)
            assert "auto_edits" in status_bar.metrics_text
            await app._dispatch_user_input("/permission ask")
            assert app.permission_mode == "ask"
            await app._dispatch_user_input("/permission auto_edits")
            assert app.permission_mode == "auto_edits"

    try:
        asyncio.run(_scenario())
    finally:
        engine.close()


def test_smart_ctrl_c_prioritizes_screen_selection_and_quits_on_second_press(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui import app as tui_app
    from vnag.tui.widgets import ComposerArea

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home_dir = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home_dir)
    engine = AgentEngine(
        _TuiFakeGateway(), gateway_name="FakeGW", home_dir=home_dir, path_policy=policy,
        mcp_configs={},
    )
    engine.init()

    async def exercise() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=False, gateway_name="FakeGW", path_policy=policy)
        agent.set_model("fake-model-a")
        app = tui_app.VnagApp(engine=engine, agent=agent, home_dir=home_dir, cwd=workspace)

        async with app.run_test(size=(80, 24)) as pilot:
            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("保留这份草稿")
            composer.move_cursor(composer.document.end)
            assert not composer.selected_text

            clipboard = Mock(return_value=(True, "已复制"))
            clear_selection = Mock()
            get_selected_text = Mock(return_value="屏幕选中文字")
            abort = Mock()
            runner_type = type(app._runner)
            monkeypatch.setattr(tui_app, "copy_text", clipboard)
            monkeypatch.setattr(app.screen, "get_selected_text", get_selected_text)
            monkeypatch.setattr(app.screen, "clear_selection", clear_selection)
            monkeypatch.setattr(app._runner, "abort_current", abort)
            monkeypatch.setattr(runner_type, "is_running", property(lambda _runner: True))
            await pilot.press("ctrl+c")
            clipboard.assert_called_once_with("屏幕选中文字", app=app)
            clear_selection.assert_called_once_with()
            abort.assert_not_called()
            assert composer.text == "保留这份草稿"

            get_selected_text.return_value = None
            await pilot.press("ctrl+c")
            abort.assert_called_once_with()
            assert composer.text == "保留这份草稿"

            monkeypatch.setattr(runner_type, "is_running", property(lambda _runner: False))
            await pilot.press("ctrl+c")
            assert composer.text == ""
            assert not app._shutting_down

            # 仅控制宿主快捷键计时，Textual 和 asyncio 继续使用真实时钟。
            clock = Mock()
            clock.monotonic.side_effect = [10.0, 10.1]
            monkeypatch.setattr(tui_app, "time", clock)
            await pilot.press("ctrl+c")
            assert not app._shutting_down
            await pilot.press("ctrl+c")
            assert app._shutting_down
            assert app._exit

    with closing(engine):
        asyncio.run(exercise())


def test_tui_truncated_compaction_can_retry_and_export_full_history(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import NoticeWidget
    from vnag.window import WindowEngine

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    blocked_export = workspace / "existing.md"
    blocked_export.mkdir()
    sentinel = blocked_export / "keep.txt"
    sentinel.write_text("原目录内容", encoding="utf-8")
    gateway = _TuiFakeGateway([
        [Delta(id="summary-truncated", content="未完整摘要", finish_reason=FinishReason.LENGTH)],
        [Delta(id="summary-complete", content="前轮方案已确认", finish_reason=FinishReason.STOP)],
    ])

    async def scenario(engine: WindowEngine) -> None:
        profile = Profile(name="压缩恢复测试", prompt="保留原始会话历史", tools=[], compaction_turns=1)
        assert engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True, path_policy=policy)
        agent.rename("归档恢复")
        agent.set_model("fake-model-a")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)

        def notices() -> str:
            return "\n".join(str(widget.render()) for widget in app.query(NoticeWidget))

        async with app.run_test(size=(100, 30)) as pilot:
            await app._dispatch_user_input("/compact")
            await _wait_for(lambda: not app._is_busy(), pilot)
            assert "没有可压缩的历史上下文" in notices()
            assert gateway.requests == []

            agent.messages.extend([
                Message(role=Role.USER, content="原始方案细节"),
                Message(role=Role.ASSISTANT, content="保留最初答复"),
                Message(role=Role.USER, content="确认当前方案"),
                Message(role=Role.ASSISTANT, content="最近一轮答复"),
            ])
            agent.save_session()
            original = engine.export_session(agent.id)
            revision = agent.storage_revision

            await app._dispatch_user_input("/compact")
            await _wait_for(lambda: not app._is_busy(), pilot)
            assert "上下文压缩失败" in notices() and "截断" in notices()
            assert engine.export_session(agent.id) == original
            assert agent.storage_revision == revision

            await app._dispatch_user_input("/compact")
            await _wait_for(lambda: not app._is_busy(), pilot)
            compressed = engine.export_session(agent.id)
            assert compressed.messages == original.messages
            assert compressed.summary == "前轮方案已确认"
            assert compressed.offset == 3
            assert compressed.history_epoch == original.history_epoch + 1
            assert len(gateway.requests) == 2

            await app._dispatch_user_input("/export existing.md")
            assert "导出失败" in notices()
            assert sentinel.read_text(encoding="utf-8") == "原目录内容"
            assert {entry.name for entry in workspace.iterdir()} == {"existing.md"}

            await app._dispatch_user_input("/export recovered.md")
            markdown = (workspace / "recovered.md").read_text(encoding="utf-8")
            assert all(text in markdown for text in ("前轮方案已确认", "原始方案细节", "最近一轮答复"))
            assert "未完整摘要" not in markdown
            assert engine.export_session(agent.id) == compressed

    with closing(WindowEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_busy_command_preserves_draft_and_quit_waits_for_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    entered = threading.Event()
    release = threading.Event()

    class _BlockingGateway(_TuiFakeGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            entered.set()
            assert release.wait(5)
            yield from super().stream(request)

    gateway = _BlockingGateway()

    async def scenario(engine: AgentEngine) -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, path_policy=policy)
        agent.set_model("fake-model-a")
        agent.rename("运行中")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
        exit_app = Mock(wraps=app.exit)
        monkeypatch.setattr(app, "exit", exit_app)
        notice = Mock(wraps=app.notify)
        monkeypatch.setattr(app, "notify", notice)

        async with app.run_test(size=(100, 30)) as pilot:
            try:
                composer = app.query_one(ComposerArea)
                composer.load_text("等待网关返回")
                await pilot.press("enter")
                await _wait_for(entered.is_set, pilot)
                assert app._runner.is_chat_running

                composer.load_text("/new")
                composer.move_cursor(composer.document.end)
                await _wait_for(lambda: composer.slash_popup_visible, pilot)
                await pilot.press("escape")
                assert not composer.slash_popup_visible
                assert composer.text == "/new" and not agent.aborted

                composer.load_text("/new 仍在运行")
                composer.move_cursor(composer.document.end)
                await pilot.press("enter")
                await _wait_for(
                    lambda: any("输入草稿已保留" in call.args[0] for call in notice.call_args_list),
                    pilot,
                )
                assert composer.text == "/new 仍在运行"
                assert app.agent is agent
                assert [meta.id for meta in engine.list_session_metas()] == [agent.id]
                assert app._prompt_history.entries == ["等待网关返回"]

                await pilot.press("ctrl+q")
                assert app._shutting_down and agent.aborted and app._runner.is_running
                assert not app._runner.wait_idle(timeout=0)
                timer = app._quit_timer
                assert timer is not None
                await app.action_quit_app()
                assert app._quit_timer is timer
                exit_app.assert_not_called()
            finally:
                release.set()

            # 必须在 run_test 自动卸载之前观察到应用自行退出。
            await _wait_for(lambda: exit_app.called, pilot, timeout=2.0)
            exit_app.assert_called_once_with()
            assert app._quit_timer is None and not app._runner.is_running

        assert app._foreground_idle_on_unmount
        assert not app._runner.is_running
        assert not app._gate.has_pending

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_history_search_deduplicates_but_restores_multiline_text(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input, OptionList

    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.widgets import ComposerArea

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    gateway = _TuiFakeGateway()
    previous = "首行 " + "长文本" * 80 + "\n唯一检索标记"

    async def scenario(engine: AgentEngine) -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, path_policy=policy)
        history = PromptHistory(home)
        for text in (previous, "另一条输入", previous):
            history.record(text)
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)

        async with app.run_test(size=(100, 30)) as pilot:
            composer = app.query_one(ComposerArea)
            composer.load_text("尚未提交的草稿")
            await pilot.press("ctrl+r")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            modal = app.screen
            options = modal.query_one("#picker-list", OptionList)
            assert options.option_count == 2
            assert "…" in str(options.get_option_at_index(0).prompt)
            await pilot.press("ctrl+r")
            assert app.screen is modal
            await pilot.press("escape")
            assert composer.text == "尚未提交的草稿"

            await pilot.press("ctrl+r")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            app.screen.query_one("#picker-filter", Input).value = "唯一检索标记"
            await _wait_for(lambda: app.screen.query_one("#picker-list", OptionList).option_count == 1, pilot)
            await pilot.press("enter")
            await _wait_for(lambda: composer.text == previous, pilot)
            assert gateway.requests == []
            assert PromptHistory(home).entries == [previous, "另一条输入", previous]

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_gateway_and_model_changes_recheck_persisted_reasoning(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input, OptionList

    from vnag.cli.bootstrap import get_cli_value
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.widgets import NoticeWidget

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    primary = _TuiFakeGateway(models=[ModelInfo(id="shared", reasoning_efforts=["high"])])
    peer = _TuiFakeGateway(
        gateway_name="Peer",
        models=[
            ModelInfo(id="shared", reasoning_efforts=["low"]),
            ModelInfo(id="detailed", reasoning_efforts=["high"]),
        ],
    )

    async def scenario(engine: AgentEngine) -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, path_policy=policy)
        agent.set_model("shared")
        agent.set_reasoning_effort("high")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)

        async with app.run_test(size=(100, 30)) as pilot:
            await app._dispatch_user_input("/gateway Peer")
            persisted = engine.export_session(agent.id)
            assert (persisted.gateway_name, persisted.model, persisted.reasoning_effort) == ("Peer", "shared", None)
            assert get_cli_value("gateway_name", home_dir=home) == "Peer"

            await app._dispatch_user_input("/reasoning")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            modal = app.screen
            options = modal.query_one("#picker-list", OptionList)
            assert options.option_count == 2
            await pilot.press("shift+tab")
            assert app.screen is modal and agent.session.reasoning_effort is None
            modal.query_one("#picker-filter", Input).value = "low"
            await _wait_for(lambda: options.option_count == 1, pilot)
            await pilot.press("enter")
            await _wait_for(lambda: agent.session.reasoning_effort == "low" and not app._is_busy(), pilot)

            await app._dispatch_user_input("/reasoning high")
            assert any("不支持推理档位" in str(widget.render()) for widget in app.query(NoticeWidget))
            assert engine.export_session(agent.id).reasoning_effort == "low"

            await app._dispatch_user_input("/model detailed")
            persisted = engine.export_session(agent.id)
            assert (persisted.gateway_name, persisted.model, persisted.reasoning_effort) == ("Peer", "detailed", None)
            assert get_cli_value("model_name", home_dir=home) == "detailed"
            await app._dispatch_user_input("/reasoning high")
            assert engine.export_session(agent.id).reasoning_effort == "high"
            await app._dispatch_user_input("/reasoning default")
            assert engine.export_session(agent.id).reasoning_effort is None

        assert primary.requests == peer.requests == []

    with closing(AgentEngine(primary, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.add_gateway("Peer", peer)
        engine.init()
        asyncio.run(scenario(engine))


def _pilot_agent(
    engine: AgentEngine, policy: PathPolicy, name: str, profile: Profile | None = None,
) -> TaskAgent:
    profile = profile or engine.get_profile("开发助手")
    assert profile is not None
    agent = engine.create_agent(profile, save=True, path_policy=policy)
    agent.session.cwd = str(policy.cwd)
    agent.set_model("fake-model-a")
    agent.rename(name)
    return agent


def test_tui_busy_pilot_steer_live_commands_and_compact_keeps_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.status import ActivityBar
    from vnag.tui.widgets import ComposerArea, NoticeWidget, UserMessageWidget

    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    chart = workspace / "chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    chat_entered = threading.Event()
    chat_release = threading.Event()
    compact_armed = threading.Event()
    compact_entered = threading.Event()
    compact_release = threading.Event()

    class _HoldGateway(_TuiFakeGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            last = request.messages[-1]
            if last.role == Role.USER and last.content == "首轮问题":
                chat_entered.set()
                assert chat_release.wait(8)
            elif compact_armed.is_set() and not compact_entered.is_set():
                compact_entered.set()
                assert compact_release.wait(8)
            yield from super().stream(request)

    gateway = _HoldGateway([
        [Delta(id="t1", content="第一段完成", finish_reason=FinishReason.STOP)],
        [Delta(id="t2", content="已按第一次转向继续", finish_reason=FinishReason.STOP)],
        [Delta(id="t3", content="已按图片转向继续", finish_reason=FinishReason.STOP)],
        [Delta(id="sum1", content="前轮已确认转向", finish_reason=FinishReason.STOP)],
    ])

    async def scenario(engine: AgentEngine) -> None:
        agent = _pilot_agent(engine, policy, "转向会话")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
        notice = Mock(wraps=app.notify)
        monkeypatch.setattr(app, "notify", notice)

        def notices() -> str:
            return "\n".join(str(widget.render()) for widget in app.query(NoticeWidget))

        def user_texts() -> list[str]:
            return [str(widget.render()) for widget in app.query(UserMessageWidget)]

        async with app.run_test(size=(120, 40)) as pilot:
            composer = app.query_one(ComposerArea)
            try:
                composer.load_text("首轮问题")
                await pilot.press("enter")
                await _wait_for(chat_entered.is_set, pilot)
                assert app._runner.is_chat_running

                # 运行中仍可执行帮助，非实时命令保留草稿且不切会话
                composer.load_text("/help")
                await pilot.press("enter")
                await _wait_for(lambda: "/new" in notices(), pilot)
                assert composer.text == ""
                assert app.agent is agent

                composer.load_text("/new 仍忙")
                await pilot.press("enter")
                await _wait_for(
                    lambda: any("输入草稿已保留" in str(call.args[0]) for call in notice.call_args_list),
                    pilot,
                )
                assert composer.text == "/new 仍忙"
                assert app.agent is agent

                # 键盘提交转向后清空输入，并把图片附件排入同一轮
                composer.load_text("改做模块B")
                await pilot.press("enter")
                await _wait_for(lambda: agent.pending_steers == 1 and composer.text == "", pilot)
                assert "排队转向 1" in str(app.query_one(ActivityBar).render())

                composer.load_text("再看 @chart.png")
                await pilot.press("enter")
                await _wait_for(lambda: agent.pending_steers == 2, pilot)
                chat_release.set()
                await _wait_for(lambda: not app._is_busy(), pilot, timeout=6.0)

                assert agent.pending_steers == 0
                assert [message.content for message in agent.messages if message.role == Role.USER] == [
                    "首轮问题",
                    "改做模块B",
                    "再看 @chart.png",
                ]
                assert any("改做模块B" in text for text in user_texts())
                assert any("再看 @chart.png" in text for text in user_texts())
                assert len(gateway.requests) == 3
                first_steer = gateway.requests[1].messages[-1]
                second_steer = gateway.requests[2].messages[-1]
                assert first_steer.content == "改做模块B"
                assert second_steer.content == "再看 @chart.png"
                assert len(second_steer.attachments) == 1
                assert second_steer.attachments[0].name == "chart.png"

                # 压缩占用前台时普通输入不能转向，草稿必须留下
                agent.messages.extend([
                    Message(role=Role.USER, content="请压缩旧上下文"),
                    Message(role=Role.ASSISTANT, content="旧答复"),
                    Message(role=Role.USER, content="保留最近一轮"),
                    Message(role=Role.ASSISTANT, content="最近答复"),
                    Message(role=Role.USER, content="再保留一轮"),
                    Message(role=Role.ASSISTANT, content="最终答复"),
                ])
                agent.save_session()
                compact_armed.set()
                await app._dispatch_user_input("/compact")
                await _wait_for(compact_entered.is_set, pilot)
                assert app._is_busy() and not app._runner.is_chat_running

                notices_before = len(notice.call_args_list)
                composer.load_text("压缩期间的草稿")
                await pilot.press("enter")
                await _wait_for(
                    lambda: any(
                        "输入草稿已保留" in str(call.args[0])
                        for call in notice.call_args_list[notices_before:]
                    ),
                    pilot,
                )
                assert composer.text == "压缩期间的草稿"
                assert agent.pending_steers == 0
                compact_release.set()
                await _wait_for(lambda: not app._is_busy(), pilot, timeout=6.0)
                assert "前轮已确认转向" in agent.session.summary
            finally:
                chat_release.set()
                compact_release.set()

        assert not app._runner.is_running
        assert not app._gate.has_pending

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_session_switch_keeps_draft_and_drops_late_turn_events(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input, OptionList

    from vnag.tui.app import VnagApp, _WorkerEventMessage
    from vnag.tui.modals import AskUserModal, PickerModal
    from vnag.tui.status import TodoBar
    from vnag.tui.widgets import AssistantMessageWidget, ComposerArea, UserMessageWidget

    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    entered = threading.Event()
    release = threading.Event()

    class _SwitchGateway(_TuiFakeGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            if request.messages[-1].content == "会话B提问":
                entered.set()
                assert release.wait(8)
            yield from super().stream(request)

    gateway = _SwitchGateway([
        [Delta(id="a1", content="会话A答复", finish_reason=FinishReason.STOP)],
        [Delta(id="b1", content="会话B答复", finish_reason=FinishReason.STOP)],
        [Delta(id="a2", content="回到A后续聊", finish_reason=FinishReason.STOP)],
    ])

    async def scenario(engine: AgentEngine) -> None:
        agent_a = _pilot_agent(engine, policy, "会话A")
        agent_b = _pilot_agent(engine, policy, "会话B")
        orig_tracer = agent_a.tracer
        orig_approve = agent_a.approve
        orig_ask = agent_a.ask_handler
        orig_ask_b = agent_b.ask_handler

        app = VnagApp(engine=engine, agent=agent_a, home_dir=home, cwd=workspace)
        async with app.run_test(size=(120, 40)) as pilot:
            composer = app.query_one(ComposerArea)
            composer.load_text("会话A提问")
            await pilot.press("enter")
            await _wait_for(
                lambda: not app._is_busy()
                and any("会话A答复" in widget.raw_text for widget in app.query(AssistantMessageWidget)),
                pilot,
            )
            finished_turn = app._active_turn_id
            composer.load_text("尚未发送的草稿")

            await app._dispatch_user_input("/sessions")
            await _wait_for(lambda: isinstance(app.screen, PickerModal), pilot)
            app.screen.query_one("#picker-filter", Input).value = "会话B"
            await _wait_for(
                lambda: app.screen.query_one("#picker-list", OptionList).option_count == 1,
                pilot,
            )
            await pilot.press("enter")
            await _wait_for(lambda: app.agent is agent_b, pilot)
            assert composer.text == "尚未发送的草稿"
            assert agent_a.tracer is orig_tracer
            assert agent_a.approve is orig_approve
            assert agent_a.ask_handler is orig_ask
            assert not any("会话A提问" in str(widget.render()) for widget in app.query(UserMessageWidget))

            # 切走后旧轮迟到事件不得改写当前会话视图与待办
            app.post_message(_WorkerEventMessage(StreamTextChunk(finished_turn, "content", "旧会话迟到正文")))
            app.post_message(_WorkerEventMessage(SteerInjected(finished_turn, "旧会话迟到转向")))
            app.post_message(_WorkerEventMessage(TodosUpdated(finished_turn, (("旧待办", "pending"),))))
            await pilot.pause()
            assert app.agent is agent_b
            assert composer.text == "尚未发送的草稿"
            assert not isinstance(app.screen, AskUserModal)
            assert "旧会话迟到正文" not in "".join(
                widget.raw_text for widget in app.query(AssistantMessageWidget)
            )
            assert "旧待办" not in str(app.query_one(TodoBar).render())
            assert not any("旧会话迟到转向" in str(widget.render()) for widget in app.query(UserMessageWidget))

            # 在新轮真正运行时投递旧事件，排除空闲态本身就不显示提问的影响。
            try:
                composer.load_text("会话B提问")
                await pilot.press("enter")
                await _wait_for(entered.is_set, pilot)
                assert finished_turn != app._active_turn_id
                assert app._turn_ui_pending and not app._gate.is_cancelled
                app.post_message(_WorkerEventMessage(TurnFinished(finished_turn, aborted=False, failed=False)))
                app.post_message(_WorkerEventMessage(
                    AskUserRequested(finished_turn, "ask-late", AskPayload(question="旧会话迟到提问")),
                ))
                await pilot.pause()
                assert app._turn_ui_pending and app._runner.is_chat_running
                assert not isinstance(app.screen, AskUserModal)
            finally:
                release.set()
            await _wait_for(
                lambda: not app._is_busy()
                and any("会话B答复" in widget.raw_text for widget in app.query(AssistantMessageWidget)),
                pilot,
            )
            request_b = gateway.requests[-1]
            assert request_b.messages[-1].content == "会话B提问"
            assert all(message.content != "会话A提问" for message in request_b.messages)

            await app._dispatch_user_input(f"/sessions {agent_a.id}")
            await _wait_for(lambda: app.agent is agent_a, pilot)
            assert any("会话A提问" in str(widget.render()) for widget in app.query(UserMessageWidget))
            composer.load_text("回到A继续")
            await pilot.press("enter")
            await _wait_for(lambda: not app._is_busy() and len(gateway.requests) >= 3, pilot)
            request_a = gateway.requests[-1]
            assert request_a.messages[-1].content == "回到A继续"
            assert any(message.content == "会话A提问" for message in request_a.messages)
            assert all(message.content != "会话B提问" for message in request_a.messages)

        assert agent_a.tracer is orig_tracer
        assert agent_b.ask_handler is orig_ask_b

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_ask_user_modal_choice_custom_text_cancel_and_abort(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input

    from vnag.tui.app import VnagApp
    from vnag.tui.modals import AskUserModal
    from vnag.tui.widgets import AssistantMessageWidget, ComposerArea

    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)

    def ask(call_id: str, question: str, **options: object) -> list[Delta]:
        call = ToolCall(id=call_id, name="ask_user", arguments={"question": question, **options})
        return [Delta(id=call_id, tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)]

    def reply(content: str) -> list[Delta]:
        return [Delta(id="ask-reply", content=content, finish_reason=FinishReason.STOP)]

    gateway = _TuiFakeGateway([
        ask("ask-choice", "选哪个方案", choices=["方案A", "方案B"]),
        reply("已采用方案B"),
        ask("ask-other", "还有别的想法吗", choices=["维持原方案", "改做模块B"], allow_other=True),
        reply("已记录自定义答复"),
        ask("ask-free", "请补充说明"),
        reply("已收到补充说明"),
        ask("ask-cancel", "是否继续", choices=["继续", "停止"]),
        reply("用户取消了提问"),
        # 中止不应带着工具结果续调模型，下一次模型请求来自用户的新一轮提问。
        ask("ask-abort", "中止前确认", choices=["确认", "放弃"]),
        ask("ask-again", "下一轮仍可提问", choices=["可以", "不行"]),
        reply("下一轮提问完成"),
    ])

    async def scenario(engine: AgentEngine) -> None:
        profile = Profile(name="提问助手", prompt="需要时向用户确认", tools=["ask_user"])
        assert engine.add_profile(profile)
        agent = _pilot_agent(engine, policy, "提问会话", profile)
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)

        async with app.run_test(size=(120, 40)) as pilot:
            composer = app.query_one(ComposerArea)

            async def open_ask(prompt: str) -> AskUserModal:
                composer.load_text(prompt)
                await pilot.press("enter")
                await _wait_for(lambda: isinstance(app.screen, AskUserModal), pilot)
                modal = app.screen
                assert isinstance(modal, AskUserModal)
                return modal

            async def check_reply(call_id: str, answer: str, text: str) -> None:
                await _wait_for(
                    lambda: not app._is_busy()
                    and any(text in widget.raw_text for widget in app.query(AssistantMessageWidget)),
                    pilot,
                )

                result, = gateway.requests[-1].messages[-1].tool_results
                assert (result.id, result.name, result.content) == (call_id, "ask_user", answer)

            # 方向键改到第二项后回车提交原文
            await open_ask("请选择方案")
            await pilot.press("down")
            await pilot.press("enter")
            await check_reply("ask-choice", "方案B", "已采用方案B")

            # 允许自定义时，空输入回车不关闭；提交按钮优先采用自定义文本
            modal = await open_ask("请补充方案")
            ask_input = modal.query_one("#ask-input", Input)
            ask_input.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, AskUserModal)
            ask_input.value = "改做模块C"
            await pilot.click("#btn-submit")
            await check_reply("ask-other", "改做模块C", "已记录自定义答复")

            # 无选项时走自由输入；Esc 取消后工具结果为空串，后续提问仍可用
            modal = await open_ask("请自由说明")
            free_input = modal.query_one("#ask-input", Input)
            free_input.value = "按现有接口继续"
            await pilot.press("enter")
            await check_reply("ask-free", "按现有接口继续", "已收到补充说明")

            await open_ask("请确认是否继续")
            await pilot.press("escape")
            await check_reply("ask-cancel", "", "用户取消了提问")
            assert not app._gate.has_pending

            await open_ask("请在中止前确认")
            await pilot.press("ctrl+c")
            await _wait_for(lambda: not app._is_busy() and not isinstance(app.screen, AskUserModal), pilot)
            assert not app._gate.has_pending
            abort_results = [
                result.content for message in agent.messages for result in message.tool_results
                if result.id == "ask-abort"
            ]
            assert abort_results == [""]
            assert gateway.requests[-1].messages[-1].content == "请在中止前确认"

            await open_ask("再问一次")
            await pilot.click("#btn-submit")
            await check_reply("ask-again", "可以", "下一轮提问完成")

        assert agent.ask_handler is None
        assert not app._runner.is_running

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


def test_tui_command_picker_unknown_session_and_busy_clear_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import AssistantMessageWidget, ComposerArea, NoticeWidget, ToolCard

    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    home = tmp_path / "runtime"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(clipboard_mod, "_try_native_clipboard", lambda _text: (False, ""))

    class _HoldGateway(_TuiFakeGateway):
        def stream(self, request: Request) -> Generator[Delta]:
            if request.messages[-1].content == "第二轮继续":
                entered.set()
                assert release.wait(8)
            yield from super().stream(request)

    gateway = _HoldGateway([
        [Delta(id="c1", content="```python\nvalue = 2\n```", finish_reason=FinishReason.STOP)],
        [Delta(id="c2", content="第二轮完成", finish_reason=FinishReason.STOP)],
        [Delta(id="c3", content="清屏后继续", finish_reason=FinishReason.STOP)],
    ])

    async def scenario(engine: AgentEngine) -> None:
        agent = _pilot_agent(engine, policy, "命令会话")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)

        def notices() -> str:
            return "\n".join(str(widget.render()) for widget in app.query(NoticeWidget))

        async with app.run_test(size=(120, 40)) as pilot:
            composer = app.query_one(ComposerArea)
            composer.load_text("先完成一轮")
            await pilot.press("enter")
            await _wait_for(
                lambda: not app._is_busy()
                and any("value = 2" in widget.raw_text for widget in app.query(AssistantMessageWidget)),
                pilot,
            )

            composer.load_text("/unknown-cmd")
            await pilot.press("enter")
            await _wait_for(lambda: "未知命令: /unknown-cmd" in notices(), pilot)

            composer.load_text("/sessions missing-session")
            await pilot.press("enter")
            await _wait_for(lambda: "未找到会话: missing-session" in notices(), pilot)
            assert app.agent is agent

            try:
                composer.load_text("第二轮继续")
                await pilot.press("enter")
                await _wait_for(entered.is_set, pilot)

                # 运行中 /clear 只清视图，/copy 仍复制上一轮代码块，历史留给下一请求
                composer.load_text("/copy 1")
                await pilot.press("enter")
                await _wait_for(lambda: app.clipboard == "value = 2", pilot)
                composer.load_text("/clear")
                await pilot.press("enter")
                await _wait_for(lambda: len(app.query(AssistantMessageWidget)) == 0, pilot)
                assert app._runner.is_chat_running
                assert any(message.content == "先完成一轮" for message in agent.messages)
                release.set()
                await _wait_for(lambda: not app._is_busy(), pilot, timeout=6.0)
                composer.load_text("清屏后提问")
                await pilot.press("enter")
                await _wait_for(lambda: not app._is_busy() and len(gateway.requests) == 3, pilot)
                assert [msg.content for msg in gateway.requests[-1].messages if msg.role == Role.USER] == [
                    "先完成一轮", "第二轮继续", "清屏后提问",
                ]
                assert len(app.query(ToolCard)) == 0
            finally:
                release.set()

        assert not app._runner.is_running

    with closing(AgentEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        asyncio.run(scenario(engine))


@pytest.mark.parametrize("draft", ["  保留空白\n第二行  ", "/comp"])
def test_pending_project_preserves_draft_until_explicit_resend(tmp_path: Path, draft: str) -> None:
    pytest.importorskip("textual")
    from vnag.instructions import ProjectInstructions
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.widgets import ComposerArea, NoticeWidget, UserMessageWidget
    from vnag.window import WindowEngine

    home = tmp_path / "home"
    policy = PathPolicy(cwd=tmp_path, home_dir=home)
    source = tmp_path / "AGENTS.md"
    source.write_text("original", encoding="utf-8")
    gateway = _TuiFakeGateway()
    with closing(WindowEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile
        agent = engine.create_agent(profile, save=True)
        agent.set_model("fake-model-a")
        agent.rename("冷恢复")
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        session_id = agent.id

    async def exercise(restored: TaskAgent) -> None:
        app = VnagApp(engine=engine, agent=restored, home_dir=home, cwd=tmp_path)
        before = engine.export_session(session_id)
        async with app.run_test(size=(100, 32)) as pilot:
            composer = app.query_one(ComposerArea)
            if draft == "/comp":
                composer.load_text(draft)
                await _wait_for(lambda: composer.slash_popup_visible, pilot)
                await pilot.press("enter", "enter")
                await _wait_for(lambda: restored.project_instructions is not None and not app._is_busy(), pilot)
                assert composer.text == draft and not app._prompt_history.entries
                await pilot.press("enter")
                await _wait_for(lambda: not app._is_busy() and bool(app._prompt_history.entries), pilot)
                assert app._prompt_history.entries[-1] == "/compact"
                assert any("正在执行上下文压缩" in str(item.render()) for item in app.query(NoticeWidget))
                return

            composer.load_text("/compact")
            await pilot.press("enter")
            assert isinstance(app.screen, PickerModal)
            await pilot.press("escape")
            assert composer.text == "/compact"
            composer.load_text(draft)
            await pilot.press("enter")
            assert isinstance(app.screen, PickerModal)
            await pilot.press("escape")
            await app._dispatch_user_input("/compact")
            await pilot.pause()
            assert isinstance(app.screen, PickerModal)
            await pilot.press("escape")
            assert not app._is_busy() and not gateway.requests
            assert not app.query(UserMessageWidget) and not app._prompt_history.entries
            assert composer.text == draft
            assert restored.messages == before.messages and engine.export_session(session_id) == before

            # 原版核验失败时仍需明确选择换版，确认本身不发送草稿。
            source.write_text("updated", encoding="utf-8")
            await pilot.press("enter", "enter")
            await _wait_for(
                lambda: any("AGENTS.md 已变更" in str(item.render()) for item in app.query(NoticeWidget)), pilot,
            )
            assert restored.project_instructions is None and composer.text == draft
            assert not gateway.requests and not app._prompt_history.entries
            assert engine.export_session(session_id) == before
            await pilot.press("enter", "down", "enter")
            await _wait_for(lambda: restored.project_instructions is not None and not app._is_busy(), pilot)
            assert composer.text == draft and not gateway.requests
            await pilot.press("enter")
            await _wait_for(lambda: gateway.requests and not app._is_busy(), pilot)
            assert len(gateway.requests) == len(app.query(UserMessageWidget)) == 1
            assert gateway.requests[0].messages[-1].content == draft.strip()
            assert "updated" in gateway.requests[0].messages[1].content
            assert not composer.text

    with closing(WindowEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        restored = engine.get_agent(session_id)
        assert restored and restored.session.project_source and restored.project_instructions is None
        asyncio.run(exercise(restored))


def test_tui_history_replay_restores_diff_stats_and_expands_failed_tool_card(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ToolCard

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    policy = PathPolicy(cwd=workspace, home_dir=home)
    calls = [
        ToolCall(
            id="edit-1",
            name="edit",
            arguments={"file_path": "demo.txt", "old_string": "old_line", "new_string": "new_line"},
        ),
        ToolCall(
            id="write-fail",
            name="write",
            arguments={"file_path": "blocked.txt", "content": "nope"},
        ),
    ]
    results = [
        ToolResult(id="edit-1", name="edit", content="已替换 1 处"),
        ToolResult(id="write-fail", name="write", content="当前只读模式禁止写入", is_error=True),
    ]
    session = Session(
        id="replay-tool-cards",
        profile="开发助手",
        name="历史工具卡测试",
        cwd=str(workspace),
        messages=[
            Message(role=Role.SYSTEM, content="系统提示"),
            Message(role=Role.USER, content="编辑并尝试写入"),
            Message(role=Role.ASSISTANT, tool_calls=calls),
            Message(role=Role.USER, tool_results=results),
            Message(role=Role.ASSISTANT, content="处理完成"),
        ],
    )
    source = tmp_path / "replay_cards.json"
    source.write_text(session.model_dump_json(), encoding="utf-8")

    with closing(AgentEngine(_TuiFakeGateway(), home_dir=home, mcp_configs={}, path_policy=policy)) as engine:
        engine.init()
        assert engine.import_session(source)
        agent = engine.get_agent(session.id, path_policy=policy)
        assert agent is not None

        async def scenario() -> None:
            app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                cards = list(app.query(ToolCard))
                assert len(cards) == 2
                edit_card, failed_card = cards
                assert edit_card._diff_stats == (1, 1)
                assert "(+1 -1)" in edit_card.title
                assert edit_card.collapsed is True
                assert "✗" in failed_card.title
                assert failed_card.collapsed is False

        asyncio.run(scenario())


def _write_user_skill(
    home: Path,
    name: str,
    description: str,
    body: str,
    *,
    user_invocable: bool = True,
    disable_model: bool = False,
) -> None:
    skill_dir = home / "skills" / name
    skill_dir.mkdir(parents=True)
    flags = ""
    if not user_invocable:
        flags += "user-invocable: false\n"
    if disable_model:
        flags += "disable-model-invocation: true\n"
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n{flags}---\n{body}\n",
        encoding="utf-8",
    )


def _widget_texts(app: "VnagApp") -> str:
    from textual.widgets import Static

    return "\n".join(str(widget.render()) for widget in app.query(Static))


def test_tui_reload_updates_welcome_skills(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea

    home = tmp_path / "home"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_user_skill(home, "old-guide", "旧指南", "旧正文")
    policy = PathPolicy(cwd=workspace, home_dir=home)
    engine = AgentEngine(_TuiFakeGateway(), home_dir=home, path_policy=policy)
    engine.init()

    async def scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, path_policy=policy)
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert "old-guide" in str(app.query_one("#welcome-meta").render())

            (home / "skills" / "old-guide" / "SKILL.md").unlink()
            _write_user_skill(home, "new-guide", "用户指南", "新正文", disable_model=True)
            _write_user_skill(home, "hidden", "模型指南", "隐藏正文", user_invocable=False)
            _write_user_skill(home, "help", "同名技能", "冲突正文")
            await app._dispatch_user_input("/reload")
            app.query_one("#composer", ComposerArea).load_text("/")
            await pilot.pause()

            candidates = [spec.name[1:] for spec in app._slash_matches if spec.is_skill]
            assert "new-guide" in candidates
            assert {"old-guide", "help", "hidden"}.isdisjoint(candidates)
            welcome = str(app.query_one("#welcome-meta").render())
            assert ", ".join(candidates) in welcome
            assert "old-guide" not in welcome

    with closing(engine):
        asyncio.run(scenario())


def test_tui_user_skill_candidates_typed_selected_conflict_and_closed(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import OptionList

    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea, NoticeWidget, UserMessageWidget

    home = (tmp_path / "home").resolve()
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    secret = "SECRET_SKILL_BODY_SHOULD_NOT_RENDER"
    _write_user_skill(home, "manual-only", "仅供用户点名的手册", secret, disable_model=True)
    _write_user_skill(home, "hidden-skill", "不对用户开放", "HIDDEN_BODY", user_invocable=False)
    _write_user_skill(home, "help", "冲突技能简介", "HELP_SKILL_BODY")
    _write_user_skill(home, "permission full_auto", "旧名称", "不能补全成切换权限命令")

    gateway = _TuiFakeGateway(
        steps=[
            [Delta(id="skill-1", content="已按手册处理", finish_reason=FinishReason.STOP)],
            [Delta(id="title-1", content="技能点名", finish_reason=FinishReason.STOP)],
            [Delta(id="skill-2", content="选中后完成", finish_reason=FinishReason.STOP)],
        ],
    )
    policy = PathPolicy(cwd=workspace, home_dir=home)
    engine = AgentEngine(gateway, gateway_name="SkillGW", home_dir=home, path_policy=policy)
    engine.init()

    async def scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None and profile.use_skills
        agent = engine.create_agent(profile, save=True, gateway_name="SkillGW", path_policy=policy)
        agent.set_model("fake-model-a")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace, permission_mode="full_auto")
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            welcome = str(app.query_one("#welcome-meta").render())
            assert "manual-only" in welcome
            assert "hidden-skill" not in welcome
            assert secret not in welcome
            assert "help" in agent.get_user_skills()
            skill_line = next(line for line in welcome.splitlines() if line.startswith("技能"))
            assert "help" not in skill_line.replace(",", " ").split()

            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("/")
            await pilot.pause()
            skill_names = [spec.name[1:] for spec in app._slash_matches if spec.is_skill]
            assert "manual-only" in skill_names
            assert "ask-all" in skill_names
            assert "hidden-skill" not in skill_names
            assert "help" not in skill_names
            assert "permission full_auto" not in skill_names
            popup = app.query_one("#slash-popup", OptionList)
            popup_text = "\n".join(str(popup.get_option_at_index(i).prompt) for i in range(popup.option_count))
            assert "[技能]" in popup_text and "仅供用户点名的手册" in popup_text
            assert secret not in popup_text

            composer.load_text("/manual-only 比较方案")
            await pilot.press("enter")
            await _wait_for(lambda: not app._is_busy() and bool(gateway.requests), pilot)
            bubbles = [str(widget.render()) for widget in app.query(UserMessageWidget)]
            assert any("/manual-only 比较方案" in text for text in bubbles)
            first, title = gateway.requests
            assert first.messages[-1].content == "/manual-only 比较方案"
            assert secret in first.messages[1].content
            assert not title.tool_schemas
            assert secret not in title.model_dump_json()
            assert secret not in _widget_texts(app)
            assert len(app.query(UserMessageWidget)) == 1

            composer.load_text("/manual")
            await pilot.pause()
            assert [spec.name for spec in app._slash_matches] == ["/manual-only"]
            await pilot.press("enter")
            await pilot.pause()
            assert composer.text == "/manual-only "
            assert len(app.query(UserMessageWidget)) == 1
            composer.load_text("/manual-only 继续比较")
            await pilot.press("enter")
            await _wait_for(lambda: not app._is_busy() and len(app.query(UserMessageWidget)) == 2, pilot)
            assert len(gateway.requests) == 3
            second = gateway.requests[-1]
            assert second.messages[-1].content == "/manual-only 继续比较"
            assert secret in second.messages[1].content
            assert any("/manual-only 继续比较" in str(widget.render()) for widget in app.query(UserMessageWidget))
            assert secret not in _widget_texts(app)

            # 补全或选择器投递的命令到达时，输入框可能已有下一份草稿。
            before_help = len(gateway.requests)
            history = list(app._prompt_history.entries)
            composer.load_text("下一轮草稿")
            app.submit_slash_command("/help")
            await pilot.pause()
            notices = [str(widget.render()) for widget in app.query(NoticeWidget)]
            assert any("可用斜杠命令" in text for text in notices)
            assert len(gateway.requests) == before_help
            assert composer.text == "下一轮草稿"
            assert list(app._prompt_history.entries) == history
            assert "HELP_SKILL_BODY" not in _widget_texts(app)

        closed_profile = Profile(name="纯对话", prompt="自定义纯对话", tools=[], use_skills=False)
        engine.add_profile(closed_profile)
        assert not closed_profile.use_skills
        closed_agent = engine.create_agent(closed_profile, save=True, gateway_name="SkillGW", path_policy=policy)
        closed_agent.set_model("fake-model-a")
        closed_app = VnagApp(engine=engine, agent=closed_agent, home_dir=home, cwd=workspace)
        async with closed_app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert closed_agent.get_user_skills() == {}
            assert "技能" not in str(closed_app.query_one("#welcome-meta").render())
            composer = closed_app.query_one("#composer", ComposerArea)
            composer.load_text("/")
            await pilot.pause()
            assert not any(spec.is_skill for spec in closed_app._slash_matches)
            await closed_app._dispatch_user_input("/manual-only 不应点名")
            await pilot.pause()
            notices = [str(widget.render()) for widget in closed_app.query(NoticeWidget)]
            assert any("未知命令: /manual-only" in text for text in notices)
            assert not closed_app.query(UserMessageWidget)

    with closing(engine):
        asyncio.run(scenario())


def test_tui_user_skill_busy_keeps_draft(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.tui.app import VnagApp
    from vnag.tui.widgets import ComposerArea, UserMessageWidget

    home = (tmp_path / "home").resolve()
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()
    secret = "BUSY_SKILL_BODY_HIDDEN"
    _write_user_skill(home, "manual-only", "忙态点名手册", secret, disable_model=True)
    release = threading.Event()
    gateway = _TuiFakeGateway(
        steps=[
            [Delta(id="hold", content="先占住一轮", finish_reason=FinishReason.STOP)],
            [Delta(id="title-hold", content="占位标题", finish_reason=FinishReason.STOP)],
            [Delta(id="skill", content="恢复后完成", finish_reason=FinishReason.STOP)],
        ],
        step_gate=release,
    )
    policy = PathPolicy(cwd=workspace, home_dir=home)
    engine = AgentEngine(gateway, gateway_name="BusyGW", home_dir=home, path_policy=policy)
    engine.init()

    async def busy_scenario() -> None:
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True, gateway_name="BusyGW", path_policy=policy)
        agent.set_model("fake-model-a")
        app = VnagApp(engine=engine, agent=agent, home_dir=home, cwd=workspace, permission_mode="full_auto")
        draft = "/manual-only 忙态草稿"
        async with app.run_test(size=(120, 40)) as pilot:
            composer = app.query_one("#composer", ComposerArea)
            composer.load_text("先开始一轮")
            await pilot.press("enter")
            await _wait_for(lambda: app._runner.is_chat_running, pilot)
            composer.load_text(draft)
            await pilot.press("enter")
            await pilot.pause()
            assert composer.text == draft
            assert agent.pending_steers == 0
            assert len(app.query(UserMessageWidget)) == 1
            assert secret not in _widget_texts(app)
            release.set()
            await _wait_for(lambda: not app._is_busy(), pilot)
            await pilot.press("enter")
            await _wait_for(lambda: not app._is_busy() and len(app.query(UserMessageWidget)) == 2, pilot)
            assert any(draft in str(widget.render()) for widget in app.query(UserMessageWidget))
            skill_request, = [
                request for request in gateway.requests
                if any(secret in message.content for message in request.messages)
            ]
            assert skill_request.messages[-1].content == draft

    try:
        asyncio.run(busy_scenario())
    finally:
        release.set()
        engine.close()


def test_tui_user_skill_pending_project_keeps_draft(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from vnag.instructions import ProjectInstructions
    from vnag.tui.app import VnagApp
    from vnag.tui.modals import PickerModal
    from vnag.tui.widgets import ComposerArea, UserMessageWidget
    from vnag.window import WindowEngine

    source = tmp_path / "AGENTS.md"
    source.write_text("project-rule", encoding="utf-8")
    gateway = _TuiFakeGateway(
        steps=[
            [Delta(id="pending-skill", content="确认后完成", finish_reason=FinishReason.STOP)],
            [Delta(id="pending-title", content="确认标题", finish_reason=FinishReason.STOP)],
        ],
    )
    home = tmp_path / "home"
    _write_user_skill(home, "manual-only", "待确认手册", "PENDING_SKILL_BODY", disable_model=True)
    policy = PathPolicy(cwd=tmp_path, home_dir=home)
    with closing(WindowEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=True)
        agent.set_model("fake-model-a")
        agent.bind_project_instructions(ProjectInstructions.load(agent))
        session_id = agent.id

    async def pending_scenario(restored: TaskAgent) -> None:
        app = VnagApp(engine=engine, agent=restored, home_dir=home, cwd=tmp_path)
        draft = "/manual-only 待确认草稿"
        async with app.run_test(size=(100, 32)) as pilot:
            composer = app.query_one(ComposerArea)
            composer.load_text(draft)
            await pilot.press("enter")
            assert isinstance(app.screen, PickerModal)
            await pilot.press("escape")
            assert composer.text == draft
            assert not gateway.requests and not app.query(UserMessageWidget)
            await pilot.press("enter", "enter")
            await _wait_for(lambda: restored.project_instructions is not None and not app._is_busy(), pilot)
            assert composer.text == draft and not gateway.requests
            await pilot.press("enter")
            await _wait_for(lambda: gateway.requests and not app._is_busy(), pilot)
            skill_request, = [
                request for request in gateway.requests
                if any("PENDING_SKILL_BODY" in message.content for message in request.messages)
            ]
            assert skill_request.messages[-1].content == draft
            assert len(app.query(UserMessageWidget)) == 1
            assert any(draft in str(widget.render()) for widget in app.query(UserMessageWidget))
            assert "PENDING_SKILL_BODY" not in _widget_texts(app)
            assert not composer.text

    with closing(WindowEngine(gateway, home_dir=home, path_policy=policy, mcp_configs={})) as engine:
        engine.init()
        restored = engine.get_agent(session_id)
        assert restored and restored.session.project_source and restored.project_instructions is None
        asyncio.run(pending_scenario(restored))
