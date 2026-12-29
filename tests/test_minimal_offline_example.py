from collections.abc import Generator
from contextlib import closing
import importlib.util
from pathlib import Path

import pytest

from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, Profile, Request, ToolResult


@pytest.mark.parametrize(
    ("first_number", "padded", "prompt", "expected"),
    [
        (None, False, "请帮我计算 19 + 23", "42"),
        (20, False, "请帮我计算 20 + 23", "43"),
        (None, True, "请帮我计算 19 + 23", "042"),
    ],
    ids=["default", "changed-input", "preserve-leading-zero"],
)
def test_minimal_offline_example_runs_without_key_or_home_pollution(
    first_number: int | None,
    padded: bool,
    prompt: str,
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_home: Path = tmp_path / "home"
    fake_home.mkdir()
    fake_cwd: Path = tmp_path / "workspace"
    fake_cwd.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.chdir(fake_cwd)

    example_path: Path = Path(__file__).resolve().parents[1] / "examples" / "agent" / "run_minimal_offline.py"
    spec = importlib.util.spec_from_file_location("_vnag_example_minimal_offline", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # 记录真实请求，让示例照常执行工具并把结果交给第二步。
    requests: list[Request] = []
    original_stream = module._DemoGateway.stream

    def record_stream(gateway: BaseGateway, request: Request) -> Generator[Delta]:
        requests.append(request)
        yield from original_stream(gateway, request)

    if first_number is not None:
        monkeypatch.setattr(module, "FIRST_NUMBER", first_number)
    if padded:
        # 前导零能区分原样回填和网关自行重算。
        monkeypatch.setattr(module.add_numbers, "function", lambda a, b: f"{a + b:03d}")

    monkeypatch.setattr(module._DemoGateway, "stream", record_stream)
    module.main()

    first, second = requests
    assert first.messages[-1].content == prompt
    assert second.messages[-1].tool_results == [ToolResult(id="call-1", name="add_numbers", content=expected)]

    assert capsys.readouterr().out.splitlines() == [
        "[工具开始] add_numbers",
        "[工具结束] add_numbers (success=True)",
        f"工具 add_numbers 返回 {expected}，所以答案是 {expected}。",
    ]
    assert not (fake_home / ".vnag").exists()
    assert not (fake_cwd / ".vnag").exists()


def test_minimal_offline_example_reports_denied_tool_without_answer(tmp_path: Path) -> None:
    from examples.agent.run_minimal_offline import _DemoGateway, add_numbers

    with closing(AgentEngine(_DemoGateway(), home_dir=tmp_path, mcp_configs={})) as engine:
        engine.init()
        engine.register_tool(add_numbers)
        profile = Profile(name="离线演示", prompt="使用加法工具", tools=["add_numbers"])
        agent = engine.create_agent(profile, approve=lambda call: False)
        agent.set_model("demo-model")

        frames = agent.stream("请帮我计算 19 + 23")
        answer = "".join(delta.content for delta in frames if delta.content)
        result, = agent.messages[-2].tool_results
        assert result.is_error and "未通过审批" in result.content
        assert answer == result.content
