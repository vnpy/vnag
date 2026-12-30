"""在独立虚拟环境中检查无可选依赖的已安装 wheel，由 CI 在仓库外执行。"""


from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import vnag.engine
from vnag.gateways import get_gateway_class, get_gateway_names, register_gateway


def main() -> None:
    """确认安装来源、离线资源、懒加载、安装提示和工具调用闭环。"""
    project = Path(__file__).resolve().parents[1]
    installed = Path(vnag.engine.__file__).resolve().parent
    assert installed.is_relative_to(Path(sys.prefix).resolve())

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
