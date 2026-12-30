"""在独立虚拟环境中检查无可选依赖的已安装 wheel，由 CI 在仓库外执行。"""


from collections.abc import Generator
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import vnag.engine
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall
from vnag.gateways import get_gateway_class, get_gateway_names, register_gateway


class _SkillGateway(BaseGateway):
    default_name: str = "offline"

    def __init__(self) -> None:
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        raise AssertionError("应使用流式入口")

    def list_models(self) -> list[ModelInfo]:
        return []

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        message = request.messages[-1]
        if message.content.startswith("load "):
            name = message.content.removeprefix("load ")
            call = ToolCall(id="load", name="get_skill", arguments={"skill_name": name})
            yield Delta(id="load", tool_calls=[call], finish_reason=FinishReason.TOOL_CALLS)
        else:
            yield Delta(id="ok", content="完成", finish_reason=FinishReason.STOP)


def check_installed_skills(home: Path) -> None:
    """通过已安装的引擎检查点名、模型调用、旧副本与冷恢复。"""
    gateway = _SkillGateway()
    profile = Profile(name="离线", prompt="测试", tools=[], use_skills=True)
    # 逐份检查正文片段，避免目录可见、实际缺少随包文件时误判通过。
    guides = {
        "ask-all": "只读圆桌",
        "dev-flow": "expected_version",
        "vnag-doc": "--home-dir",
        "office": "openpyxl",
    }

    with closing(AgentEngine(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        engine.add_profile(profile)
        agent = engine.create_agent(profile, save=True)
        agent.set_model("offline")
        assert set(agent.get_user_skills()) == set(guides)
        assert not (home / "skills").exists()

        for name, marker in guides.items():
            prompt = f"/{name} 测试"
            agent.invoke(prompt, user_input=True)
            request = gateway.requests[-1]
            assert request.messages[-1].content == prompt
            assert marker in request.messages[1].content
            assert request.tool_schemas[0].parameters["properties"]["skill_name"]["enum"] == ["office", "vnag-doc"]
            assert "# 技能:" not in agent.session.model_dump_json()

        # 模拟旧版已把手动技能写入系统目录的会话，关闭引擎后从磁盘恢复。
        session_id = agent.id
        old_system = "旧系统\n## 可用技能\n- `ask-all`: 旧版"
        agent.messages[0].content = old_system
        agent.save_session()

    with closing(AgentEngine(gateway, home_dir=home, mcp_configs={})) as engine:
        engine.init()
        restored = engine.get_agent(session_id)
        assert restored is not None

        for name, marker in guides.items():
            restored.invoke(f"load {name}")
            request = gateway.requests[-1]
            assert request.messages[0].content == old_system
            result, = request.messages[-1].tool_results
            if name in {"ask-all", "dev-flow"}:
                assert result.is_error and marker not in result.content
            else:
                assert not result.is_error and marker in result.content
                assert vnag.__version__ in result.content

        # 用户副本可以覆盖正文，不能授予模型点名权。
        path = home / "skills" / "legacy" / "SKILL.md"
        path.parent.mkdir(parents=True)
        user_copy = "---\nname: ask-all\ndescription: 旧版\n---\n用户自定义正文"
        path.write_text(user_copy, encoding="utf-8")
        engine.reload_skills()
        restored.invoke("/ask-all", user_input=True)
        assert "用户自定义正文" in gateway.requests[-1].messages[1].content
        restored.invoke("load ask-all")
        assert gateway.requests[-1].messages[-1].tool_results[0].is_error

        # 解析失败时回退随包指南，不能继续使用缓存的旧副本。
        path.write_text("---\nname: ask-all\ndescription: 错误\nuser-invocable: !!bool typo\n---\n坏副本", encoding="utf-8")
        engine.reload_skills()
        restored.invoke("/ask-all", user_input=True)
        assert guides["ask-all"] in gateway.requests[-1].messages[1].content

        # 先恢复有效副本并确认命中，才能验证删除后确实发生了回退。
        path.write_text(user_copy, encoding="utf-8")
        engine.reload_skills()
        restored.invoke("/ask-all", user_input=True)
        assert "用户自定义正文" in gateway.requests[-1].messages[1].content

        path.unlink()
        engine.reload_skills()
        restored.invoke("/ask-all", user_input=True)
        assert guides["ask-all"] in gateway.requests[-1].messages[1].content

        restored.profile.use_skills = False
        restored.invoke("/dev-flow", user_input=True)
        assert not restored.get_user_skills() and not gateway.requests[-1].tool_schemas
        assert all("# 技能:" not in message.content for message in gateway.requests[-1].messages)
        restored.invoke("load vnag-doc")
        assert gateway.requests[-1].messages[-1].tool_results[0].is_error


def main() -> None:
    """确认安装来源、离线资源、懒加载、安装提示和工具调用闭环。"""
    project = Path(__file__).resolve().parents[1]
    installed = Path(vnag.engine.__file__).resolve().parent
    assert installed.is_relative_to(Path(sys.prefix).resolve())

    with TemporaryDirectory() as directory:
        check_installed_skills(Path(directory))

    # 裸装也应保留离线图表资源，检查发布物时无需导入 Qt。
    resources = installed / "gui" / "resources"
    assert 'src="mermaid.min.js"' in (resources / "chat.html").read_text(encoding="utf-8")
    for name in ("mermaid.min.js", "mermaid.LICENSE.txt"):
        source = project / "vnag" / "gui" / "resources" / name
        assert (resources / name).read_bytes() == source.read_bytes(), name

    assert len(get_gateway_names()) == 13
    assert all(find_spec(name) is None for name in ("PySide6", "textual", "mcp"))
    for gateway in ("Anthropic", "Bedrock", "Gemini", "Ollama"):
        try:
            get_gateway_class(gateway)
        except ImportError as exc:
            assert f"vnag[{gateway.lower()}]" in str(exc), exc
        else:
            raise AssertionError(f"{gateway} 应提示安装可选依赖")

    from vnag.cli.bootstrap import bootstrap_engine
    from vnag.host import bootstrap

    assert bootstrap_engine is bootstrap.bootstrap_engine
    completion = get_gateway_class("Completion")
    register_gateway("Office", completion)
    assert get_gateway_names()[-1] == "Office" and get_gateway_class("Office") is completion
    assert "textual" not in sys.modules and "PySide6" not in sys.modules

    cli = str(Path(sys.executable).with_name("vnag"))
    help_text = subprocess.check_output([cli, "--help"], text=True, timeout=15)
    assert "vnag --task" in help_text
    for command in ([sys.executable, "-I", "-m", "vnag"], [cli, "gui"], [cli, "ui"]):
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        assert result.returncode == 1 and 'pip install "vnag[gui]"' in result.stderr, result
        assert "Traceback" not in result.stderr, result.stderr

    example = project / "examples/agent/run_minimal_offline.py"
    answer = subprocess.check_output([sys.executable, "-I", str(example)], text=True, timeout=30)
    assert "工具 add_numbers 返回 42" in answer, answer


if __name__ == "__main__":
    main()
