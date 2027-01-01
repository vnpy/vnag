from collections.abc import Generator
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

from vnag import utility
from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import (
    Delta,
    ModelInfo,
    Profile,
    Request,
    Response,
    ToolCall,
    Usage,
)
from vnag.policy import PathPolicy
from vnag.tools import web_tools
from vnag.tools.helpers import web_search as _search
from vnag.tracer import LogTracer, remove_file_sink

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

_EXPECTED_GATEWAY_NAMES: list[str] = [
    "OpenAI",
    "Completion",
    "Anthropic",
    "DeepSeek",
    "MiniMax",
    "BaiLian",
    "Ollama",
    "OpenRouter",
    "Moonshot",
    "ZhiPu",
    "Volcengine",
    "Bedrock",
    "Gemini",
]


def _isolated_env(fake_home: Path) -> dict[str, str]:
    env: dict[str, str] = os.environ.copy()
    home_str: str = str(fake_home)
    env["HOME"] = home_str
    env["USERPROFILE"] = home_str
    drive, tail = os.path.splitdrive(home_str)
    if drive:
        env["HOMEDRIVE"] = drive
        env["HOMEPATH"] = tail or "\\"
    env["PYTHONPATH"] = str(_REPO_ROOT)
    return env


def _run_probe(work_dir: Path, fake_home: Path, code: str) -> dict[str, Any]:
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", code],
        cwd=work_dir,
        env=_isolated_env(fake_home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    result: dict[str, Any] = json.loads(proc.stdout)
    return result


class _EchoGateway(BaseGateway):
    default_name: str = "Echo"
    default_setting: dict[str, Any] = {}

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(
            id="echo-resp",
            content="pong",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        yield Delta(id="echo-resp", content="pong")
        yield Delta(
            id="echo-resp",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="echo-model", provider="echo", name="echo-model")]


def test_core_and_tool_imports_have_no_side_effects(tmp_path: Path) -> None:
    work_dir: Path = tmp_path / "work"
    fake_home: Path = tmp_path / "home"
    work_dir.mkdir()
    fake_home.mkdir()

    probe_code: str = """
import json
import sys

before_path = list(sys.path)

import vnag
import vnag.image
import vnag.progress
import vnag.task

# 单独使用图片、进度和任务管理时，不应加载内置工具包。
assert "vnag.tools" not in sys.modules

import vnag.constant
import vnag.object
import vnag.utility
import vnag.gateway
import vnag.interaction
import vnag.tracer
import vnag.skill
import vnag.local
import vnag.mcp
import vnag.policy
import vnag.spill
import vnag.storage
import vnag.profile
import vnag.compaction
import vnag.subagent
import vnag.agent
import vnag.engine
import vnag.window
import vnag.gateways
import vnag.host.preview

# 导入全部核心模块、网关注册表与宿主预览模块时，不应加载内置工具包。
assert "vnag.tools" not in sys.modules

# 兼容属性读取与网关名称查询也必须保持零写盘、零模块加载
working_dir = str(vnag.utility.WORKING_DIR)
temp_dir = str(vnag.utility.TEMP_DIR)
profile_dir = str(vnag.utility.PROFILE_DIR)
session_dir = str(vnag.utility.SESSION_DIR)
gateway_names = vnag.gateways.get_gateway_names()
registry_keys = list(vnag.gateways.GATEWAY_CLASSES.keys())
has_bedrock = "Bedrock" in vnag.gateways.GATEWAY_CLASSES

# 导入带配置的内置工具也不得读写磁盘或自动落盘默认 JSON
import vnag.tools
import vnag.tools.helpers.web_search
import vnag.tools.file_tools
import vnag.tools.web_tools
import vnag.tools.todo_tools

after_path = list(sys.path)

heavy_modules = [
    "PIL",
    "PySide6",
    "qdarkstyle",
    "fastmcp",
    "mcp",
    "openai",
    "httpx",
    "anthropic",
    "boto3",
    "botocore",
    "google.genai",
    "ollama",
    "prompt_toolkit",
    "rich",
    "textual",
]
loaded_heavy = [name for name in heavy_modules if name in sys.modules]

print(json.dumps({
    "path_unchanged": before_path == after_path,
    "working_dir": working_dir,
    "temp_dir": temp_dir,
    "profile_dir": profile_dir,
    "session_dir": session_dir,
    "gateway_names": gateway_names,
    "registry_keys": registry_keys,
    "has_bedrock": has_bedrock,
    "loaded_heavy": loaded_heavy,
}))
"""

    payload: dict[str, Any] = _run_probe(work_dir, fake_home, probe_code)

    assert payload["path_unchanged"] is True
    assert payload["loaded_heavy"] == []
    assert payload["gateway_names"] == _EXPECTED_GATEWAY_NAMES
    assert payload["registry_keys"] == _EXPECTED_GATEWAY_NAMES
    assert payload["has_bedrock"] is True
    assert Path(payload["working_dir"]).resolve() == fake_home.resolve()
    assert Path(payload["temp_dir"]).resolve() == (fake_home / ".vnag").resolve()
    assert Path(payload["profile_dir"]).resolve() == (fake_home / ".vnag" / "profile").resolve()
    assert Path(payload["session_dir"]).resolve() == (fake_home / ".vnag" / "session").resolve()
    assert list(work_dir.iterdir()) == []
    assert list(fake_home.iterdir()) == []


def test_agent_engine_home_dir_isolates_all_state(tmp_path: Path) -> None:
    custom_home: Path = tmp_path / "isolated_home"
    default_database: Path = utility.TEMP_DIR / "sessions.db"
    default_modified_ns: int | None = default_database.stat().st_mtime_ns if default_database.exists() else None
    before_sys_path: list[str] = list(sys.path)
    before_modules: set[str] = set(sys.modules.keys())

    # 仅构造引擎与只读 init() 不应在磁盘创建 home_dir 或子目录，也不应污染 sys.path
    empty_engine = AgentEngine(_EchoGateway(), home_dir=custom_home)
    assert not custom_home.exists()
    assert list(sys.path) == before_sys_path

    empty_engine.init()
    assert not custom_home.exists()
    assert list(sys.path) == before_sys_path

    # 写入隔离目录下的自定义工具与技能
    tools_dir: Path = custom_home / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "custom_ping.py").write_text(
        "from vnag.local import LocalTool\n"
        "\n"
        "def ping_isolated(name: str) -> str:\n"
        "    return f'pong:{name}'\n"
        "\n"
        "ping_isolated_tool = LocalTool(ping_isolated)\n",
        encoding="utf-8",
    )

    skill_dir: Path = custom_home / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: isolated-demo\n"
        "description: 隔离目录技能\n"
        "---\n"
        "隔离技能正文。\n",
        encoding="utf-8",
    )

    agent_id: str = ""
    try:
        engine = AgentEngine(_EchoGateway(), home_dir=custom_home)
        engine.init()

        assert list(sys.path) == before_sys_path
        assert "ping_isolated" in engine.get_local_schemas()
        assert "isolated-demo" in engine.get_skill_catalog()
        assert not (custom_home / "profile").exists()
        assert not (custom_home / "session").exists()
        assert not (custom_home / "sessions.db").exists()
        assert not (custom_home / "log").exists()

        profile = Profile(
            name="隔离助手",
            prompt="你运行在隔离目录。",
            tools=["ping_isolated"],
        )
        assert engine.add_profile(profile) is True
        agent = engine.create_agent(profile, save=True)
        agent_id = agent.id

        response: Response = agent.invoke("hello")
        assert response.content == "pong"

        profile_file: Path = custom_home / "profile" / "隔离助手.json"
        database_file: Path = custom_home / "sessions.db"
        log_file: Path = custom_home / "log" / f"{agent.id}.log"

        assert profile_file.is_file()
        assert database_file.is_file()
        assert not (custom_home / "session").exists()
        assert engine.export_session(agent.id) == agent.session
        assert log_file.is_file()

        # 默认目录不受任何污染
        assert not (utility.PROFILE_DIR / "隔离助手.json").exists()
        assert (default_database.stat().st_mtime_ns if default_database.exists() else None) == default_modified_ns
        assert not (utility.TEMP_DIR / "log" / f"{agent.id}.log").exists()

        # 新建同 home_dir 引擎可完整恢复已落盘的 profile 与 session
        reloaded = AgentEngine(_EchoGateway(), home_dir=custom_home)
        reloaded.init()
        assert reloaded.get_profile("隔离助手") is not None
        assert reloaded.get_agent(agent.id) is not None
    finally:
        if agent_id:
            remove_file_sink(agent_id, log_dir=custom_home / "log")
        for mod_name in list(sys.modules.keys()):
            if mod_name not in before_modules and mod_name.startswith("_vnag_tools_"):
                sys.modules.pop(mod_name, None)


def test_home_dir_isolates_builtin_tools_and_mcp(tmp_path: Path) -> None:
    home_a: Path = tmp_path / "home_a"
    home_b: Path = tmp_path / "home_b"
    dir_a: Path = tmp_path / "data_a"
    dir_b: Path = tmp_path / "data_b"
    for folder in (home_a, home_b, dir_a, dir_b):
        folder.mkdir()

    file_a: Path = dir_a / "secret_a.txt"
    file_b: Path = dir_b / "secret_b.txt"
    file_a.write_text("alpha-content", encoding="utf-8")
    file_b.write_text("beta-content", encoding="utf-8")

    # 两个隔离目录配置相反的搜索密钥与代理；即使遗留旧 tool_filesystem.json 也不生效
    (home_a / "tool_filesystem.json").write_text(
        json.dumps({"read_allowed": [str(dir_b)], "write_allowed": [str(dir_b)]}),
        encoding="utf-8",
    )
    (home_b / "tool_filesystem.json").write_text(
        json.dumps({"read_allowed": [str(dir_a)], "write_allowed": []}),
        encoding="utf-8",
    )
    (home_a / "tool_search.json").write_text(
        json.dumps({"serper_key": "key-a", "bocha_key": None, "proxy": None}),
        encoding="utf-8",
    )
    (home_b / "tool_search.json").write_text(
        json.dumps({"bocha_key": "key-b", "proxy": "http://127.0.0.1:10002"}),
        encoding="utf-8",
    )
    (home_a / "tool_web.json").write_text(
        json.dumps({"proxy": None}),
        encoding="utf-8",
    )
    (home_b / "tool_web.json").write_text(
        json.dumps({"proxy": "http://127.0.0.1:20002"}),
        encoding="utf-8",
    )

    engine_a = AgentEngine(
        _EchoGateway(),
        home_dir=home_a,
        path_policy=PathPolicy(cwd=dir_a, home_dir=home_a),
    )
    engine_b = AgentEngine(
        _EchoGateway(),
        home_dir=home_b,
        path_policy=PathPolicy(cwd=dir_b, home_dir=home_b),
    )
    engine_a.init()
    engine_b.init()

    # 交替执行内置文件工具，两个引擎按各自 PathPolicy 鉴权并硬拒绝运行目录
    res_a_ok = engine_a.execute_tool(
        ToolCall(id="1", name="read", arguments={"file_path": str(file_a)})
    )
    res_a_other = engine_a.execute_tool(
        ToolCall(id="2", name="read", arguments={"file_path": str(file_b)})
    )
    res_b_ok = engine_b.execute_tool(
        ToolCall(id="3", name="read", arguments={"file_path": str(file_b)})
    )
    res_b_other = engine_b.execute_tool(
        ToolCall(id="4", name="read", arguments={"file_path": str(file_a)})
    )
    res_a_home = engine_a.execute_tool(
        ToolCall(
            id="5",
            name="read",
            arguments={"file_path": str(home_a / "tool_search.json")},
        )
    )

    assert res_a_ok.is_error is False
    assert "1: alpha-content" in res_a_ok.content
    assert not res_a_other.is_error and "1: beta-content" in res_a_other.content
    assert res_b_ok.is_error is False
    assert "1: beta-content" in res_b_ok.content
    assert not res_b_other.is_error and "1: alpha-content" in res_b_other.content
    assert res_a_home.is_error is True
    assert "运行目录" in res_a_home.content

    # 搜索/网页工具与兼容路径常量在上下文内同步对齐各自 home_dir，且 null 不退化为 "None"
    with utility.use_home_dir(home_a):
        assert utility.TEMP_DIR == home_a.resolve()
        assert _search.get_auto_providers("") == ["serper", "jina"]
        assert _search.get_requests_proxies() is None
        assert web_tools._get_requests_proxies() is None
    with utility.use_home_dir(home_b):
        assert utility.TEMP_DIR == home_b.resolve()
        assert _search.get_auto_providers("") == ["bocha", "jina"]
        assert _search.get_requests_proxies() == {
            "http": "http://127.0.0.1:10002",
            "https": "http://127.0.0.1:10002",
        }
        assert web_tools._get_requests_proxies() == {
            "http": "http://127.0.0.1:20002",
            "https": "http://127.0.0.1:20002",
        }

    # 验证 AgentEngine 将 home_dir 传递给 McpManager（子进程阻断 mcp）
    work_dir: Path = tmp_path / "mcp_work"
    fake_home: Path = tmp_path / "mcp_home"
    work_dir.mkdir()
    fake_home.mkdir()
    (home_b / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"demo": {"command": "echo"}}}),
        encoding="utf-8",
    )

    probe_mcp_wire: str = f"""
import json
import sys

sys.modules["mcp"] = None

from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway

class _StubGateway(BaseGateway):
    default_name = "Stub"
    default_setting = {{}}
    def init(self, setting): return True
    def invoke(self, request): raise NotImplementedError
    def stream(self, request): return iter(())
    def list_models(self): return []

engine_ok = AgentEngine(_StubGateway(), home_dir={str(home_a)!r})
assert engine_ok._mcp_manager.list_tools() == []

try:
    AgentEngine(_StubGateway(), home_dir={str(home_b)!r})
except ImportError as exc:
    mcp_error = str(exc)
else:
    raise AssertionError("AgentEngine should pass home_dir to McpManager")

print(json.dumps({{"mcp_error": mcp_error}}))
"""
    wire_payload: dict[str, Any] = _run_probe(work_dir, fake_home, probe_mcp_wire)
    assert "pip install vnag[mcp]" in wire_payload["mcp_error"]


def test_tracer_isolates_logs_for_same_session_id_across_dirs(tmp_path: Path) -> None:
    log_dir_a: Path = tmp_path / "home_a" / "log"
    log_dir_b: Path = tmp_path / "home_b" / "log"
    shared_id: str = "shared-session-id"

    tracer_a = LogTracer(shared_id, "profile-a", log_dir=log_dir_a)
    tracer_b = LogTracer(shared_id, "profile-b", log_dir=log_dir_b)
    try:
        tracer_a.on_llm_start(Request(model="model-alpha-only", messages=[]))
        tracer_b.on_llm_start(Request(model="model-beta-only", messages=[]))
        tracer_a.on_llm_start(Request(model="model-alpha-second", messages=[]))
    finally:
        remove_file_sink(shared_id, log_dir=log_dir_a)
        remove_file_sink(shared_id, log_dir=log_dir_b)

    log_text_a: str = (log_dir_a / f"{shared_id}.log").read_text(encoding="utf-8")
    log_text_b: str = (log_dir_b / f"{shared_id}.log").read_text(encoding="utf-8")
    assert "model-alpha-only" in log_text_a
    assert "model-alpha-second" in log_text_a
    assert "model-beta-only" not in log_text_a
    assert "model-beta-only" in log_text_b
    assert "model-alpha-only" not in log_text_b


def test_local_manager_default_mode_never_modifies_sys_path(
    tmp_path: Path,
) -> None:
    work_dir: Path = tmp_path / "work"
    fake_home: Path = tmp_path / "home"
    work_dir.mkdir()
    fake_home.mkdir()

    # 1. 默认目录下无 tools/ 时，LocalManager 不改 sys.path 且零写盘
    probe_empty: str = """
import json
import sys
from vnag.local import LocalManager

before_path = list(sys.path)
manager = LocalManager()
after_path = list(sys.path)

print(json.dumps({
    "path_unchanged": before_path == after_path,
    "tool_count": len(manager.list_tools()),
}))
"""
    payload_empty: dict[str, Any] = _run_probe(work_dir, fake_home, probe_empty)
    assert payload_empty["path_unchanged"] is True
    assert payload_empty["tool_count"] == 17
    assert list(work_dir.iterdir()) == []
    assert list(fake_home.iterdir()) == []

    # 2. 工作目录仅含 tools/__init__.py 定义工具时，默认模式保持向后兼容
    init_work: Path = tmp_path / "init_only_work"
    init_work.mkdir()
    (init_work / ".vnag").mkdir()
    init_tools: Path = init_work / "tools"
    init_tools.mkdir()
    (init_tools / "__init__.py").write_text(
        "from vnag.local import LocalTool\n"
        "\n"
        "def init_hello(name: str) -> str:\n"
        "    return f'init:{name}'\n"
        "\n"
        "init_hello_tool = LocalTool(init_hello)\n",
        encoding="utf-8",
    )

    probe_init_only: str = """
import json
from vnag.local import LocalManager

manager = LocalManager()
output = manager.execute_tool("init_hello", {"name": "ok"})
print(json.dumps({
    "loaded": "init_hello" in manager.tools,
    "output": output,
}))
"""
    payload_init: dict[str, Any] = _run_probe(init_work, fake_home, probe_init_only)
    assert payload_init["loaded"] is True
    assert payload_init["output"] == "init:ok"

    # 3. 默认目录与显式目录都无需把工作区加入模块搜索路径
    (work_dir / ".vnag").mkdir()
    user_tools: Path = work_dir / "tools"
    user_tools.mkdir()
    (user_tools / "demo_user.py").write_text(
        "from vnag.local import LocalTool\n"
        "\n"
        "def echo_user(msg: str) -> str:\n"
        "    return f'user:{msg}'\n"
        "\n"
        "echo_user_tool = LocalTool(echo_user)\n",
        encoding="utf-8",
    )

    probe_user: str = """
import json
import sys
from vnag.local import LocalManager

before_path = list(sys.path)
manager = LocalManager()
original = manager.get_tool("echo_user")
manager.load_tools()
output = manager.execute_tool("echo_user", {"msg": "ok"})
print(json.dumps({
    "same_tool": original is manager.get_tool("echo_user"),
    "output": output,
    "path_unchanged": before_path == sys.path,
}))
"""
    payload_user: dict[str, Any] = _run_probe(work_dir, fake_home, probe_user)
    assert payload_user["same_tool"] is True
    assert payload_user["output"] == "user:ok"
    assert payload_user["path_unchanged"] is True


def test_local_manager_isolates_default_workspace_imports(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    for name in ("A", "B"):
        folder = tmp_path / name / "tools"
        folder.mkdir(parents=True)
        (folder.parent / ".vnag").mkdir()
        (folder / "__init__.py").touch()
        (folder / "_shared.py").write_text(f"VALUE = {name!r}\n", encoding="utf-8")
        (folder / "Demo.py").write_text(
            "from vnag.local import tool\n"
            "from ._shared import VALUE\n"
            "@tool\n"
            "def workspace() -> str:\n"
            "    return VALUE\n",
            encoding="utf-8",
        )

    probe = """
import json
import os
from vnag.local import LocalManager

os.chdir("A")
first = LocalManager()
os.chdir("../B")
second = LocalManager()
print(json.dumps({
    "second": second.execute_tool("workspace", {}),
    "first": first.execute_tool("workspace", {}),
}))
"""
    assert _run_probe(tmp_path, fake_home, probe) == {"first": "A", "second": "B"}


def test_gateways_and_mcp_lazy_loading_and_missing_sdk_errors(tmp_path: Path) -> None:
    work_dir: Path = tmp_path / "work"
    fake_home: Path = tmp_path / "home"
    work_dir.mkdir()
    fake_home.mkdir()

    probe_code: str = """
import json
import sys
from pathlib import Path
from types import ModuleType

# 1. 阻断全部可选厂商 SDK 与 mcp，验证懒加载报错指引与核心网关可用性
blocked = {
    "anthropic": "Anthropic",
    "boto3": "Bedrock",
    "google": "Gemini",
    "ollama": "Ollama",
}
for pkg in blocked:
    sys.modules[pkg] = None
sys.modules["mcp"] = None

import vnag.gateways as gateways
from vnag.mcp import McpManager

names = gateways.get_gateway_names()
assert "Bedrock" in gateways.GATEWAY_CLASSES

errors = {}
for gw_name in blocked.values():
    try:
        gateways.get_gateway_class(gw_name)
    except ImportError as exc:
        errors[gw_name] = str(exc)
    else:
        raise AssertionError(f"{gw_name} should have raised ImportError")

# PEP 562 类名直接导入也应给出清晰安装提示
try:
    _ = gateways.BedrockGateway
except ImportError as exc:
    attr_error = str(exc)
else:
    raise AssertionError("BedrockGateway should have raised ImportError")

# 2. 存在 google 命名空间包但缺失 google.genai 时，仍应识别并给出 pip install vnag[gemini]
fake_google = ModuleType("google")
fake_google.__path__ = []
sys.modules["google"] = fake_google
sys.modules["google.genai"] = None
sys.modules.pop("vnag.gateways.gemini_gateway", None)
try:
    gateways.get_gateway_class("Gemini")
except ImportError as exc:
    gemini_ns_error = str(exc)
else:
    raise AssertionError("Gemini should have raised ImportError under namespace google")

# 3. 核心 OpenAI 族网关与未知名称回退正常加载且 default_name 匹配
core_checks = {
    name: gateways.get_gateway_class(name).default_name
    for name in ("OpenAI", "Completion", "DeepSeek")
}
fallback_cls = gateways.get_gateway_class("NoSuchGateway")

# 4. 无 mcp_config.json 时，即使未装 mcp 也不报错
empty_mcp_home = Path.cwd() / "empty_mcp"
empty_mcp = McpManager(home_dir=empty_mcp_home)
assert empty_mcp.list_tools() == []

# 5. 存在非空 mcp_config.json 且缺失 mcp 时，给出 pip install vnag[mcp] 提示
configured_mcp_home = Path.cwd() / "configured_mcp"
configured_mcp_home.mkdir()
(configured_mcp_home / "mcp_config.json").write_text(
    json.dumps({"mcpServers": {"demo": {"command": "echo"}}}),
    encoding="utf-8",
)
try:
    McpManager(home_dir=configured_mcp_home)
except ImportError as exc:
    mcp_error = str(exc)
else:
    raise AssertionError("McpManager should have raised ImportError when configured")

print(json.dumps({
    "names": names,
    "errors": errors,
    "attr_error": attr_error,
    "gemini_ns_error": gemini_ns_error,
    "core_checks": core_checks,
    "fallback_name": fallback_cls.default_name,
    "mcp_error": mcp_error,
}))
"""

    payload: dict[str, Any] = _run_probe(work_dir, fake_home, probe_code)

    assert payload["names"] == _EXPECTED_GATEWAY_NAMES
    assert "pip install vnag[anthropic]" in payload["errors"]["Anthropic"]
    assert "pip install vnag[bedrock]" in payload["errors"]["Bedrock"]
    assert "pip install vnag[gemini]" in payload["errors"]["Gemini"]
    assert "pip install vnag[ollama]" in payload["errors"]["Ollama"]
    assert "pip install vnag[bedrock]" in payload["attr_error"]
    assert "pip install vnag[gemini]" in payload["gemini_ns_error"]
    assert payload["core_checks"] == {
        "OpenAI": "OpenAI",
        "Completion": "Completion",
        "DeepSeek": "DeepSeek",
    }
    assert payload["fallback_name"] == "Completion"
    assert "pip install vnag[mcp]" in payload["mcp_error"]


def test_tool_configs_load_lazily_without_writing_files(tmp_path: Path) -> None:
    work_dir: Path = tmp_path / "work"
    fake_home: Path = tmp_path / "home"
    work_dir.mkdir()
    fake_home.mkdir()

    # 1. 无配置文件时：导入和调用工具均不得落盘生成默认配置；file_tools 锚定工作目录
    probe_no_cfg: str = """
import json
from vnag.object import ToolError
from vnag.policy import PathAccessError
from vnag.tools import file_tools, web_tools
from vnag.tools.helpers import web_search as _search

try:
    file_tools.read("missing.txt")
    missing_reported = False
except ToolError as exc:
    missing_reported = "not found" in str(exc)
try:
    file_tools.read(".vnag/outside.txt")
    home_denied = False
except PathAccessError:
    home_denied = True
search_providers = _search.get_auto_providers("")
web_proxies = web_tools._get_requests_proxies()

print(json.dumps({
    "missing_reported": missing_reported,
    "home_denied": home_denied,
    "search_providers": search_providers,
    "web_proxies": web_proxies,
}))
"""
    no_cfg_payload: dict[str, Any] = _run_probe(work_dir, fake_home, probe_no_cfg)
    assert no_cfg_payload["missing_reported"] is True
    assert no_cfg_payload["home_denied"] is True
    assert no_cfg_payload["search_providers"] == ["jina"]
    assert no_cfg_payload["web_proxies"] is None
    assert list(work_dir.iterdir()) == []
    assert list(fake_home.iterdir()) == []

    # 2. 导入前预置损坏 JSON：导入必须成功（真正未读取磁盘）；file_tools 不读取旧 tool_filesystem.json，
    #    _search / web_tools 首次调用报错并在修复后可自动恢复
    allowed_dir: Path = work_dir / "allowed"
    allowed_dir.mkdir()
    note_file: Path = allowed_dir / "note.txt"
    note_file.write_text("lazy-ok", encoding="utf-8")

    vnag_dir: Path = work_dir / ".vnag"
    vnag_dir.mkdir()
    fs_cfg: Path = vnag_dir / "tool_filesystem.json"
    search_cfg: Path = vnag_dir / "tool_search.json"
    web_cfg: Path = vnag_dir / "tool_web.json"
    for cfg_path in (fs_cfg, search_cfg, web_cfg):
        cfg_path.write_text("{broken-json", encoding="utf-8")

    probe_corrupt_then_recover: str = f"""
import json
from pathlib import Path

# 即使配置文件已损坏，导入阶段也绝不触发磁盘读取
from vnag.tools import file_tools, web_tools
from vnag.tools.helpers import web_search as _search

# file_tools 不再依赖 tool_filesystem.json，损坏旧文件不影响工作区内读取
file_content_before_fix = file_tools.read({str(note_file)!r})

errors_on_first_call = []
for fn in (
    lambda: _search.get_auto_providers(""),
    lambda: web_tools._get_requests_proxies(),
):
    try:
        fn()
    except json.JSONDecodeError:
        errors_on_first_call.append(True)
    else:
        errors_on_first_call.append(False)

# 修复配置文件后，同进程再次调用应能重新加载并生效
Path({str(search_cfg)!r}).write_text(
    json.dumps({{"serper_key": "dummy-token", "proxy": "http://127.0.0.1:7890"}}),
    encoding="utf-8",
)
Path({str(web_cfg)!r}).write_text(
    json.dumps({{"proxy": "http://127.0.0.1:7891"}}),
    encoding="utf-8",
)

providers = _search.get_auto_providers("")
web_proxies = web_tools._get_requests_proxies()

print(json.dumps({{
    "file_content_before_fix": file_content_before_fix,
    "errors_on_first_call": errors_on_first_call,
    "providers": providers,
    "web_proxies": web_proxies,
}}))
"""
    recover_payload: dict[str, Any] = _run_probe(
        work_dir,
        fake_home,
        probe_corrupt_then_recover,
    )
    assert "1: lazy-ok" in recover_payload["file_content_before_fix"]
    assert recover_payload["errors_on_first_call"] == [True, True]
    assert recover_payload["providers"] == ["serper", "jina"]
    assert recover_payload["web_proxies"] == {
        "http": "http://127.0.0.1:7891",
        "https": "http://127.0.0.1:7891",
    }


def test_pyproject_declares_python_313_and_optional_extras() -> None:
    pyproject_path: Path = _REPO_ROOT / "pyproject.toml"
    data: dict[str, Any] = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project: dict[str, Any] = data["project"]

    assert project["requires-python"] == ">=3.13"

    expected_core: set[str] = {
        "pydantic",
        "loguru",
        "pyyaml",
        "openai",
        "httpx",
        "requests",
        "Pillow",
        "ripgrep-bin==15.1.0",
    }
    assert set(project["dependencies"]) == expected_core

    extras: dict[str, list[str]] = project["optional-dependencies"]
    expected_extras: dict[str, list[str]] = {
        "gui": ["PySide6", "PySide6-Addons"],
        "ui": ["vnag[gui]"],
        "mcp": ["mcp>=1.24,<2"],
        "anthropic": ["anthropic"],
        "bedrock": ["boto3"],
        "gemini": ["google-genai"],
        "ollama": ["ollama"],
        "gateways": ["vnag[anthropic,bedrock,gemini,ollama]"],
        "tui": ["textual>=8.0.0"],
        "acp": ["vnag[mcp]"],
        "all": ["vnag[gui,mcp,tui,acp,gateways]"],
    }
    assert extras == expected_extras
    assert project["scripts"] == {
        "vnag": "vnag.cli.entry:main",
        "vnag-acp": "vnag.acp.cli:main",
    }


def test_gui_entrypoints_without_qt(tmp_path: Path) -> None:
    for entry in (
        'import runpy; runpy.run_module("vnag", run_name="__main__")',
        'from vnag.cli.entry import main; main(["gui"])',
        'from vnag.cli.entry import main; main(["ui"])',
    ):
        code = 'import sys; sys.modules["PySide6"] = None; ' + entry
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=tmp_path, env=_isolated_env(tmp_path),
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 1
        assert 'pip install "vnag[gui]"' in result.stderr
        assert "Traceback" not in result.stderr


def test_gui_internal_import_failure_is_visible(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", 'import sys, vnag.__main__; sys.modules["vnag.gui.launcher"] = None; vnag.__main__.main()'],
        cwd=tmp_path, env=_isolated_env(tmp_path), capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 1
    assert "ModuleNotFoundError" in result.stderr and "vnag.gui.launcher" in result.stderr
    assert "vnag[gui]" not in result.stderr
