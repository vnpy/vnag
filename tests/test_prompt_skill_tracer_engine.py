import asyncio
import importlib.metadata
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from vnag.constant import PermissionMode, Role, StopReason
from vnag.engine import (
    EXTENSION_GROUPS,
    AgentConfig,
    AgentEngine,
    BasePlugin,
    ExtensionConflictError,
    ExtensionLoadError,
    PluginContext,
    default_profile,
)
from vnag.event import ToolFinished, ToolStarted, TurnEnded
from vnag.gateway import BaseGateway
from vnag.object import Chunk, ModelInfo, ModelRoute, Profile, Request, ToolSchema
from vnag.policy import BasePolicy, PolicyManager
from vnag.prompt import (
    MAX_PROJECT_INSTRUCTIONS_BYTES,
    ORDER_GUIDELINES,
    ORDER_ROLE,
    PromptBuilder,
    RuntimeContext,
    build_runtime_context_message,
    load_project_instructions,
    render_runtime_context,
    runtime_context_digest,
)
from vnag.skill import SkillManager
from vnag.tracer import LogTracer


@dataclass
class _FakeEntryPoint:
    name: str
    group: str
    target: Any
    fail_on_load: bool = False

    def load(self) -> Any:
        if self.fail_on_load:
            raise RuntimeError("boom on load")
        return self.target


class _FakeGateway(BaseGateway):
    def __init__(self, label: str, *, fail_on_close: bool = False) -> None:
        self.label: str = label
        self.fail_on_close: bool = fail_on_close
        self.closed: bool = False

    async def stream(self, request: Request) -> AsyncIterator[Chunk]:
        if False:
            yield  # pragma: no cover

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id=f"{self.label}-model", provider=self.label)]

    async def close(self) -> None:
        self.closed = True
        if self.fail_on_close:
            raise RuntimeError(f"close error on {self.label}")


def test_prompt_builder_ordering_visibility_and_runtime_context(tmp_path: Path) -> None:
    agents_md: Path = tmp_path / "AGENTS.md"
    agents_md.write_text("中" * 30_000, encoding="utf-8")
    loaded: str | None = load_project_instructions(tmp_path)
    assert loaded is not None
    assert len(loaded.encode("utf-8")) <= MAX_PROJECT_INSTRUCTIONS_BYTES
    assert "Truncated: AGENTS.md" in loaded

    tiny_file: Path = tmp_path / "TINY.md"
    tiny_file.write_text("123456789", encoding="utf-8")
    tiny_loaded: str | None = load_project_instructions(
        tmp_path, filename="TINY.md", max_bytes=8
    )
    assert tiny_loaded == "12345678"

    builder = PromptBuilder()
    builder.add_section("rules", "规则段", order=ORDER_GUIDELINES)
    builder.add_section("role", "角色段", order=ORDER_ROLE)
    builder.add_tool_guidance(
        {
            "write": "写入前核对路径",
            "read": "优先分段读取",
            "hidden_tool": "不可见工具不应泄露",
        },
        visible_tools=["write", "read"],
    )
    builder.add_project_instructions(tmp_path)

    prompt_text: str = builder.build_system_prompt()
    assert (
        prompt_text.index("角色段")
        < prompt_text.index("规则段")
        < prompt_text.index("### read")
        < prompt_text.index("### write")
    )
    assert "hidden_tool" not in prompt_text
    assert "Project Instructions (AGENTS.md)" in prompt_text

    ctx_a = RuntimeContext(
        cwd=str(tmp_path),
        os_name="Windows",
        shell="pwsh",
        permission_mode=PermissionMode.WORKSPACE_WRITE,
        skill_catalog="- `quant`: 量化回测指南",
        extra={"branch": "refactor"},
    )
    rendered_a: str = render_runtime_context(ctx_a)
    assert rendered_a.startswith("<runtime-context>")
    assert rendered_a.endswith("</runtime-context>")
    assert "<available-skills>" in rendered_a
    assert "branch: refactor" in rendered_a

    msg_a = build_runtime_context_message(ctx_a)
    assert msg_a.role == Role.USER
    assert msg_a.text == rendered_a

    ctx_same = ctx_a.model_copy(deep=True)
    ctx_changed = ctx_a.model_copy(update={"shell": "bash"})
    assert runtime_context_digest(render_runtime_context(ctx_same)) == runtime_context_digest(
        rendered_a
    )
    assert runtime_context_digest(
        render_runtime_context(ctx_changed)
    ) != runtime_context_digest(rendered_a)


def test_skill_manager_loading_path_rewrite_and_security_boundaries(
    tmp_path: Path,
) -> None:
    skills_root: Path = tmp_path / "skills"
    skill_dir: Path = skills_root / "quant-review"
    (skill_dir / "scripts").mkdir(parents=True)
    helper_script: Path = skill_dir / "scripts" / "check.py"
    helper_script.write_text("print('ok')\n", encoding="utf-8")
    ref_doc: Path = skill_dir / "reference.md"
    ref_doc.write_text("# Ref\n", encoding="utf-8")
    guide_doc: Path = skill_dir / "guide.md"
    guide_doc.write_text("# Guide\n", encoding="utf-8")

    outside_doc: Path = skills_root / "outside.md"
    outside_doc.write_text("# Secret Outside\n", encoding="utf-8")

    skill_md: Path = skill_dir / "SKILL.md"
    skill_md.write_bytes(
        (
            "\ufeff---\r\n"
            "name: quant-review\r\n"
            "description: 量化代码检查\r\n"
            "metadata:\r\n"
            "  owner: team\r\n"
            "---\r\n"
            "运行 `scripts/check.py`。\r\n"
            "Please see reference.md.\r\n"
            "Read [详细指南](./guide.md) 或 see missing.md。\r\n"
            "Do not touch thread guide.md or [外部](../outside.md)。\r\n"
        ).encode()
    )

    bad_dir: Path = skills_root / "broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "SKILL.md").write_text("no frontmatter here", encoding="utf-8")

    mgr = SkillManager([skills_root])
    loaded = mgr.load_skills()
    assert [s.name for s in loaded] == ["quant-review"]
    assert mgr.list_skills() == ["quant-review"]

    schema: ToolSchema | None = mgr.get_tool_schema()
    assert schema is not None
    assert schema.name == "skill"
    assert schema.parameters["required"] == ["name"]
    assert "name" in schema.parameters["properties"]

    catalog: str = mgr.get_skill_catalog()
    assert "`quant-review`" in catalog
    assert "skill" in catalog

    prompt: str = mgr.execute_tool("quant-review")
    assert str(helper_script.resolve()) in prompt
    assert f"see `{ref_doc.resolve()}` (use read to access)." in prompt
    assert f"Read [详细指南](`{guide_doc.resolve()}`) (use read to access)" in prompt
    assert "read_file" not in prompt
    assert "see missing.md" in prompt
    assert "thread guide.md" in prompt
    assert "[外部](../outside.md)" in prompt
    assert str(outside_doc.resolve()) not in prompt

    with pytest.raises(KeyError, match="quant-review"):
        mgr.execute_tool("unknown-skill")


def test_log_tracer_isolation_redaction_and_partial_attach_rollback(
    tmp_path: Path,
) -> None:
    log_dir: Path = tmp_path / "logs"

    for bad_id in ("../escape", "C:evil", "a/b", "", "CON"):
        with pytest.raises(ValueError, match="session_id"):
            LogTracer(bad_id, log_dir=log_dir)

    policies = PolicyManager()
    tracer = LogTracer("sess_trace_1", "coder", log_dir=log_dir)
    assert not log_dir.exists()

    with tracer:
        tracer.attach(policies)
        assert tracer.attached is True

        policies.emit_event(
            ToolStarted(session_id="sess_trace_1", call_id="c1", name="read", title="读取")
        )
        policies.emit_event(
            ToolFinished(
                session_id="sess_trace_1",
                call_id="c1",
                name="read",
                output="Authorization: Bearer super-secret-token-999",
            )
        )
        policies.emit_event(
            ToolFinished(
                session_id="sess_trace_2",
                call_id="c_other",
                name="bash",
                output="other session secret",
            )
        )
        policies.emit_event(
            TurnEnded(
                session_id="sess_trace_1",
                turn_id="t1",
                stop_reason=StopReason.ERROR,
                diagnostic="HTTP 401 Authorization: Bearer top-secret-xyz sk-abcdef123456",
            )
        )

    assert tracer.attached is False
    content: str = tracer.log_path.read_text(encoding="utf-8")
    assert "coder" in content
    assert "tool_start call_id=c1 name=read" in content
    assert "tool_end call_id=c1 name=read is_error=False output_len=" in content
    assert "super-secret-token-999" not in content
    assert "top-secret-xyz" not in content
    assert "sk-abcdef123456" not in content
    assert "[REDACTED]" in content
    assert "other session secret" not in content

    policies.emit_event(
        TurnEnded(session_id="sess_trace_1", turn_id="t2", stop_reason=StopReason.CANCELLED)
    )
    assert "t2" not in tracer.log_path.read_text(encoding="utf-8")
    tracer.log_path.unlink()
    assert not tracer.log_path.exists()

    # 注册监听冲突失败时，已打开的日志文件 sink 必须立刻回滚释放句柄
    policies.register_event("tracer:sess_rollback", lambda _ev: None)
    rollback_tracer = LogTracer("sess_rollback", log_dir=log_dir)
    with pytest.raises(ValueError, match="冲突"):
        rollback_tracer.attach(policies)
    assert rollback_tracer.attached is False
    rollback_tracer.log_path.unlink()
    assert not rollback_tracer.log_path.exists()


def test_agent_engine_profiles_persistence_and_gateway_routing(tmp_path: Path) -> None:
    async def _scenario() -> None:
        home: Path = tmp_path / "vnag_home"
        skills_dir: Path = home / "skills" / "alpha"
        skills_dir.mkdir(parents=True)
        (skills_dir / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: 示例技能\n---\n步骤一\n",
            encoding="utf-8",
        )

        route_ds = ModelRoute(gateway="deepseek", model="deepseek-v4-pro")
        route_ant = ModelRoute(gateway="anthropic", model="claude-opus-4-6")
        route_util = ModelRoute(gateway="deepseek", model="deepseek-flash")
        route_unlisted = ModelRoute(gateway="openai", model="gpt-5.4")

        engine = AgentEngine(
            home_dir=home,
            allowed_subagent_routes=[route_ds, route_ant, route_ds],
            default_subagent_route=route_ds,
            utility_route=route_util,
            allowed_subagent_profiles=["reviewer"],
        )
        assert not (home / "profiles").exists()
        assert engine.allowed_subagent_routes == (route_ds, route_ant)
        assert engine.is_subagent_route_allowed(route_ant) is True
        assert engine.is_subagent_route_allowed(route_unlisted) is False

        strict_engine = AgentEngine(home_dir=tmp_path / "strict_home")
        assert strict_engine.is_subagent_route_allowed(route_ds, parent_route=route_ds) is True
        assert strict_engine.is_subagent_route_allowed(route_ant, parent_route=route_ds) is False

        gw_ds = _FakeGateway("deepseek")
        gw_ant = _FakeGateway("anthropic", fail_on_close=True)
        engine.add_gateway("deepseek", gw_ds)
        engine.add_gateway("anthropic", gw_ant)
        assert engine.get_gateway("deepseek") is gw_ds
        assert engine.get_gateway("missing") is None
        assert list(engine.get_all_gateways()) == ["anthropic", "deepseek"]
        assert engine.resolve_route_gateway(route_ds) is gw_ds
        with pytest.raises(KeyError, match="openai"):
            engine.resolve_route_gateway(route_unlisted)
        with pytest.raises(ExtensionConflictError):
            engine.add_gateway("deepseek", gw_ds)

        cfg = AgentConfig(cwd=tmp_path, gateway="deepseek", model="deepseek-v4-pro")
        assert cfg.permission_mode == PermissionMode.WORKSPACE_WRITE

        await engine.init()
        # init() 加载默认配置、技能但不创建空 profiles 目录
        assert engine.get_profile(default_profile.name) is not None
        assert engine.get_profile("missing") is None
        assert not (home / "profiles").exists()
        assert "alpha" in engine.get_skill_catalog()
        assert engine.get_skill_schema() is not None

        # Profile CRUD 持久化与安全名校验
        with pytest.raises(ValueError, match="Profile 名称"):
            engine.add_profile(Profile(name="../evil"))
        with pytest.raises(ValueError, match="Profile 名称"):
            engine.add_profile(Profile(name="CON"))

        assert engine.add_profile(Profile(name="reviewer", tools=["read", "grep"])) is True
        assert engine.add_profile(Profile(name="reviewer")) is False
        assert (home / "profiles" / "reviewer.json").is_file()

        assert engine.update_profile(Profile(name="reviewer", tools=["read"])) is True
        assert engine.update_profile(Profile(name="nonexistent")) is False
        loaded_reviewer = engine.get_profile("reviewer")
        assert loaded_reviewer is not None
        assert loaded_reviewer.tools == ["read"]
        assert [p.name for p in engine.get_all_profiles()] == ["reviewer", "聊天助手"]

        # 重启新引擎自动从 home/profiles/*.json 恢复配置
        async with AgentEngine(home_dir=home) as reloaded:
            reloaded_reviewer = reloaded.get_profile("reviewer")
            assert reloaded_reviewer is not None
            assert reloaded_reviewer.tools == ["read"]

        assert engine.delete_profile("reviewer") is True
        assert engine.delete_profile("reviewer") is False
        assert not (home / "profiles" / "reviewer.json").exists()

        # 删除未落盘的默认配置不会因文件不存在而崩溃
        assert engine.delete_profile(default_profile.name) is True

        # 文件名与内部 name 不一致时 init() 显式报错
        bad_home: Path = tmp_path / "bad_profile_home"
        (bad_home / "profiles").mkdir(parents=True)
        (bad_home / "profiles" / "mismatch.json").write_text(
            json.dumps(Profile(name="real_name").model_dump()),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="不一致"):
            await AgentEngine(home_dir=bad_home).init()

        with pytest.raises(RuntimeError, match="close error on anthropic"):
            await engine.close()
        assert gw_ds.closed is True
        assert gw_ant.closed is True
        assert engine.closed is True

        # 关闭后严禁继续注册或重新初始化
        with pytest.raises(RuntimeError, match="已关闭"):
            engine.add_gateway("late", _FakeGateway("late"))
        with pytest.raises(RuntimeError, match="已关闭"):
            await engine.init()

    asyncio.run(_scenario())


def test_agent_engine_plugin_true_staged_rollback_and_lifo_cleanup(
    tmp_path: Path,
) -> None:
    async def _scenario() -> None:
        events: list[str] = []

        class _EnginePolicy(BasePolicy):
            name: str = "engine_policy"
            order: int = 10

        class _PluginPolicy(BasePolicy):
            name: str = "plugin_policy"
            order: int = 20

        class _FailingPluginWithPolicy(BasePlugin):
            name: str = "failing_plugin"

            async def setup(self, ctx: PluginContext) -> None:
                assert ctx.home_dir == (tmp_path / "stage_home").resolve()
                ctx.policies.add_policy(_PluginPolicy())
                ctx.policies.register_event("bad_listener", lambda _ev: None)
                ctx.resources.callback(lambda: events.append("rollback:failing_res"))
                raise RuntimeError("setup boom")

        class _ConflictingPlugin(BasePlugin):
            name: str = "conflicting_plugin"

            async def setup(self, ctx: PluginContext) -> None:
                ctx.policies.add_policy(_EnginePolicy())
                ctx.resources.callback(lambda: events.append("rollback:conflict_res"))

        class _GoodPlugin(BasePlugin):
            name: str = "good_plugin"

            async def setup(self, ctx: PluginContext) -> None:
                ctx.policies.add_policy(_PluginPolicy())
                ctx.resources.push_async_callback(self._close)

            async def _close(self) -> None:
                events.append("close:good_plugin")

        engine = AgentEngine(home_dir=tmp_path / "stage_home")
        engine.add_policy(_EnginePolicy())
        await engine.init()

        # 1. 插件先注册策略与观察者再抛错：策略、观察者、资源全部回滚，零残留污染
        with pytest.raises(RuntimeError, match="setup boom"):
            await engine.add_plugin(_FailingPluginWithPolicy())
        assert events == ["rollback:failing_res"]
        assert engine.policies.get_policy("plugin_policy") is None
        assert engine.policies.unregister_event("bad_listener") is False
        assert "failing_plugin" not in engine.list_plugins()

        # 2. 插件注册的策略与引擎已有策略冲突：报错并回滚插件资源
        with pytest.raises(ExtensionConflictError, match="engine_policy"):
            await engine.add_plugin(_ConflictingPlugin())
        assert events == ["rollback:failing_res", "rollback:conflict_res"]
        assert "conflicting_plugin" not in engine.list_plugins()

        # 3. 正常插件装配成功，关闭时 LIFO 清理
        await engine.add_plugin(_GoodPlugin())
        assert engine.policies.get_policy("plugin_policy") is not None

        await engine.close()
        assert events == [
            "rollback:failing_res",
            "rollback:conflict_res",
            "close:good_plugin",
        ]
        assert engine.policies.get_policy("plugin_policy") is None
        assert engine.policies.get_policy("engine_policy") is None

    asyncio.run(_scenario())


def test_agent_engine_init_second_plugin_failure_rolls_back_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _scenario() -> None:
        events: list[str] = []

        class _PluginA(BasePlugin):
            name: str = "a_first"

            async def setup(self, ctx: PluginContext) -> None:
                events.append("setup:a")
                ctx.resources.callback(lambda: events.append("free:a"))

        class _PluginB(BasePlugin):
            name: str = "b_second_fail"

            async def setup(self, ctx: PluginContext) -> None:
                events.append("setup:b")
                ctx.resources.callback(lambda: events.append("free:b"))
                raise RuntimeError("b failed")

        fake_eps: dict[str, list[_FakeEntryPoint]] = {
            "vnag.plugins": [
                _FakeEntryPoint("b_second_fail", "vnag.plugins", _PluginB),
                _FakeEntryPoint("a_first", "vnag.plugins", _PluginA),
            ],
        }
        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda *, group: fake_eps.get(group, []),
        )

        gw = _FakeGateway("ds")
        engine = AgentEngine(home_dir=tmp_path / "fail_init_home")
        engine.add_gateway("ds", gw)
        engine.discover_extensions()

        with pytest.raises(RuntimeError, match="b failed"):
            async with engine:
                pass  # pragma: no cover

        assert events == ["setup:a", "setup:b", "free:b", "free:a"]
        assert gw.closed is True
        assert engine.closed is True
        assert engine.list_plugins() == []

    asyncio.run(_scenario())


def test_agent_engine_discover_extensions_atomic_sorted_and_fail_loud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _scenario() -> None:
        assert EXTENSION_GROUPS == ("vnag.plugins", "vnag.gateways", "vnag.vectors")

        setup_order: list[str] = []

        class _PluginAlpha(BasePlugin):
            name: str = "alpha"

            async def setup(self, ctx: PluginContext) -> None:
                setup_order.append(f"{self.name}:{ctx.runtime.is_background}")

        class _PluginBeta(BasePlugin):
            name: str = "beta"

            async def setup(self, ctx: PluginContext) -> None:
                setup_order.append(f"{self.name}:{ctx.runtime.is_background}")

        class _CustomGateway:
            pass

        class _DuckdbVector:
            pass

        fake_eps: dict[str, list[_FakeEntryPoint]] = {
            "vnag.plugins": [
                _FakeEntryPoint("beta", "vnag.plugins", _PluginBeta),
                _FakeEntryPoint("alpha", "vnag.plugins", _PluginAlpha),
            ],
            "vnag.gateways": [_FakeEntryPoint("custom", "vnag.gateways", _CustomGateway)],
            "vnag.vectors": [_FakeEntryPoint("duckdb", "vnag.vectors", _DuckdbVector)],
            "vnag.unregistered_group": [
                _FakeEntryPoint("ignored", "vnag.unregistered_group", object(), fail_on_load=True)
            ],
        }
        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda *, group: fake_eps.get(group, []),
        )

        engine = AgentEngine(home_dir=tmp_path / "ext_home")
        report = engine.discover_extensions()
        assert report.plugins == ("alpha", "beta")
        assert report.gateways == ("custom",)
        assert report.vectors == ("duckdb",)
        assert engine.get_gateway_factories()["custom"] is _CustomGateway
        assert engine.get_vector_factories()["duckdb"] is _DuckdbVector

        async with engine:
            assert setup_order == ["alpha:False", "beta:False"]
            # init() 之后禁止再次调用 discover_extensions()
            with pytest.raises(RuntimeError, match="init\\(\\) 之前"):
                engine.discover_extensions()

        # 1. 非可调用工厂 -> ExtensionLoadError 且零残留
        atomic_engine = AgentEngine(home_dir=tmp_path / "atomic_home")
        fake_eps["vnag.plugins"] = [_FakeEntryPoint("alpha", "vnag.plugins", _PluginAlpha)]
        fake_eps["vnag.gateways"] = [_FakeEntryPoint("not_callable", "vnag.gateways", object())]
        fake_eps["vnag.vectors"] = []
        with pytest.raises(ExtensionLoadError, match="可调用工厂"):
            atomic_engine.discover_extensions()
        assert atomic_engine.list_plugins() == []
        assert atomic_engine.get_gateway_factories() == {}

        # 2. 重复 entry_point 名称 -> fail-loud
        fake_eps["vnag.plugins"] = []
        fake_eps["vnag.gateways"] = []
        fake_eps["vnag.vectors"] = [
            _FakeEntryPoint("dup", "vnag.vectors", _DuckdbVector),
            _FakeEntryPoint("dup", "vnag.vectors", _DuckdbVector),
        ]
        with pytest.raises(ExtensionConflictError, match="重复名称"):
            AgentEngine(home_dir=tmp_path / "dup_home").discover_extensions()

        # 3. 未继承 BasePlugin -> fail-loud
        class _InvalidPlugin:
            name: str = "bad_plugin"

            async def setup(self, ctx: PluginContext) -> None:
                return None

        fake_eps["vnag.vectors"] = []
        fake_eps["vnag.plugins"] = [
            _FakeEntryPoint("bad_plugin", "vnag.plugins", _InvalidPlugin)
        ]
        with pytest.raises(ExtensionLoadError, match="BasePlugin"):
            AgentEngine(home_dir=tmp_path / "bad_contract_home").discover_extensions()

        # 4. 加载异常 -> fail-loud
        fake_eps["vnag.plugins"] = [
            _FakeEntryPoint("broken", "vnag.plugins", None, fail_on_load=True)
        ]
        with pytest.raises(ExtensionLoadError, match="加载扩展"):
            AgentEngine(home_dir=tmp_path / "err_home").discover_extensions()

    asyncio.run(_scenario())
