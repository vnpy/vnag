from collections.abc import Generator
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from vnag.agent import AgentTool
from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.policy import PathPolicy, use_path_policy
from vnag import profile as profile_mod
from vnag.profile import (
    AGENTIC_SYSTEM_PROMPT,
    AGENTIC_TOOLS,
    BUILTIN_PROFILE_NAMES,
    BUILTIN_PROFILES,
    CODING_CORE_TOOLS,
    CODING_SYSTEM_PROMPT,
    CORE_SYSTEM_PROMPT,
    IMAGE_READ_TOOL,
    _detect_resources,
    _format_resources,
    agentic_profile,
    build_agentic_profile,
    build_coding_profile,
    build_coding_prompt,
    build_runtime_context,
    build_system_prompt,
    build_tool_contracts,
    coding_profile,
    default_profile,
    is_builtin_profile,
    is_dynamic_prompt_profile,
    resolve_session_prompt,
)

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_EXPECTED_14_TOOLS: tuple[str, ...] = (
    "run_shell",
    "read",
    "write",
    "edit",
    "apply_patch",
    "glob",
    "grep",
    "read_image",
    "web_search",
    "web_fetch",
    "write_todos",
    "ask_user",
    "consult",
    "list_models",
)
_ALL_KNOWN_TOOL_NAMES: tuple[str, ...] = (*_EXPECTED_14_TOOLS, "get_skill")


def _mentions_tool(text: str, name: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


def _prompt_before_env(system_text: str) -> str:
    return system_text.split("运行环境:", 1)[0]


def _mentioned_known_tools(system_text: str) -> set[str]:
    contract_part: str = _prompt_before_env(system_text)
    return {name for name in _ALL_KNOWN_TOOL_NAMES if _mentions_tool(contract_part, name)}


class _MockGateway(BaseGateway):
    default_name: str = "Mock"
    default_setting: dict[str, Any] = {}

    def __init__(self, streams: list[list[Delta]] | None = None) -> None:
        self.streams: list[list[Delta]] = list(streams or [])
        self.requests: list[Request] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(
            id="mock-resp",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        self.requests.append(request)
        if self.streams:
            yield from self.streams.pop(0)
            return
        yield Delta(id="mock-stream", content="ok", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="mock-model", provider="mock", name="mock-model")]


def test_builtin_profiles_disk_override_edit_and_delete_restores_builtin(
    tmp_path: Path,
) -> None:
    assert AGENTIC_TOOLS == _EXPECTED_14_TOOLS
    assert [p.name for p in BUILTIN_PROFILES] == ["全能助手"]
    assert BUILTIN_PROFILE_NAMES == frozenset({"全能助手"})
    assert is_builtin_profile(default_profile) is False
    assert is_builtin_profile(coding_profile) is False
    assert is_builtin_profile(agentic_profile) is True
    assert is_builtin_profile(None) is False

    # 私有动态标记绝不泄露进 model_dump / JSON，JSON 重载后为 False
    assert "_dynamic_prompt" not in coding_profile.model_dump()
    assert "_dynamic_prompt" not in coding_profile.model_dump_json()
    reloaded_from_json = Profile.model_validate_json(coding_profile.model_dump_json())
    assert is_dynamic_prompt_profile(coding_profile) is True
    assert is_dynamic_prompt_profile(reloaded_from_json) is False
    assert is_builtin_profile(reloaded_from_json) is False

    # 1. 空隔离目录初始化只注册全能助手，零写盘，且内置对象禁止直接删除
    home_empty: Path = tmp_path / "home_empty"
    engine_empty = AgentEngine(_MockGateway(), home_dir=home_empty)
    engine_empty.init()
    assert not home_empty.exists()
    assert [p.name for p in engine_empty.get_all_profiles()] == ["全能助手"]
    assert engine_empty.delete_profile("聊天助手") is False
    assert engine_empty.delete_profile("开发助手") is False
    assert engine_empty.delete_profile("全能助手") is False
    assert engine_empty.get_profile("开发助手") is coding_profile
    assert agentic_profile.use_skills
    assert agentic_profile.tools == list(_EXPECTED_14_TOOLS)
    custom = Profile(name="全能助手", prompt="仅对话", tools=[])
    assert engine_empty.update_profile(custom)
    assert engine_empty.get_all_profiles() == [custom]
    assert engine_empty.delete_profile(custom.name)
    assert engine_empty.get_profile(custom.name) is agentic_profile
    engine_empty.close()

    # 2. 磁盘同名自定义覆盖：优先加载、不篡改 prompt、允许编辑保存，删除覆盖后原位恢复内置预设
    home_override: Path = tmp_path / "home_override"
    profile_dir: Path = home_override / "profile"
    profile_dir.mkdir(parents=True)
    custom_coding = Profile(
        name="开发助手",
        prompt="用户定制的开发提示词。",
        tools=["read"],
        max_iterations=30,
    )
    (profile_dir / "开发助手.json").write_text(
        custom_coding.model_dump_json(indent=4),
        encoding="utf-8",
    )

    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    engine_override = AgentEngine(_MockGateway(), home_dir=home_override)
    engine_override.init()
    loaded_coding = engine_override.get_profile("开发助手")
    assert loaded_coding is not None
    assert is_builtin_profile(loaded_coding) is False
    assert is_dynamic_prompt_profile(loaded_coding) is False
    assert loaded_coding.prompt == "用户定制的开发提示词。"

    ag = engine_override.create_agent(
        loaded_coding,
        save=False,
        path_policy=PathPolicy(cwd=ws, home_dir=home_override),
    )
    try:
        assert ag.messages[0].role == Role.SYSTEM
        assert ag.messages[0].content == "用户定制的开发提示词。"
    finally:
        ag.close()

    # 用户可编辑并保存磁盘覆盖配置
    edited = loaded_coding.model_copy(update={"prompt": "更新后的用户定制提示词。"}, deep=True)
    assert engine_override.update_profile(edited) is True
    assert engine_override.get_profile("开发助手") is edited
    assert "更新后的用户定制提示词。" in (profile_dir / "开发助手.json").read_text(encoding="utf-8")

    # 删除磁盘覆盖后自动恢复旧名称的兼容查找，且磁盘文件被删除
    assert engine_override.delete_profile("开发助手") is True
    assert not (profile_dir / "开发助手.json").exists()
    assert [p.name for p in engine_override.get_all_profiles()] == ["全能助手"]
    assert engine_override.get_profile("开发助手") is coding_profile
    # 旧名称没有对应的磁盘配置，无法再次删除
    assert engine_override.delete_profile("开发助手") is False
    engine_override.close()


@pytest.mark.parametrize("legacy", [default_profile, coding_profile])
def test_legacy_session_restores_original_tools_without_listing_profile(tmp_path: Path, legacy: Profile) -> None:
    engine = AgentEngine(_MockGateway(), home_dir=tmp_path)
    engine.init()
    try:
        session_id = engine.create_agent(legacy, save=True).id
    finally:
        engine.close()

    restored = AgentEngine(_MockGateway(), home_dir=tmp_path)
    restored.init()
    try:
        assert restored.get_all_profiles() == [agentic_profile]
        assert [meta.id for meta in restored.list_session_metas()] == [session_id]
        agent = restored.get_agent(session_id)
        assert agent is not None
        assert agent.profile is legacy
        assert agent.profile.tools == ([] if legacy is default_profile else list(CODING_CORE_TOOLS))
        assert not agent.profile.use_skills

        custom = Profile(name=legacy.name, prompt="自定义", tools=["read"])
        assert restored.add_profile(custom)
        assert restored.get_profile(legacy.name) is custom
        assert restored.get_all_profiles() == [agentic_profile, custom]
        assert restored.delete_profile(legacy.name)
        assert restored.get_profile(legacy.name) is legacy
        assert [meta.id for meta in restored.list_session_metas()] == [session_id]
    finally:
        restored.close()


def test_dynamic_tool_contracts_never_leak_unenabled_tools(tmp_path: Path) -> None:
    assert build_tool_contracts([]) == ""
    assert build_system_prompt([], include_runtime_context=False) == CORE_SYSTEM_PROMPT
    assert build_system_prompt(["custom_ext"], include_runtime_context=False) == CORE_SYSTEM_PROMPT
    assert _mentioned_known_tools(CORE_SYSTEM_PROMPT) == set()

    for single in _EXPECTED_14_TOOLS:
        prompt_text: str = build_system_prompt([single], include_runtime_context=False)
        assert _mentioned_known_tools(prompt_text) == {single}

    subsets: list[tuple[str, ...]] = [
        ("read", "run_shell"),
        ("web_search",),
        ("web_fetch",),
        ("web_search", "web_fetch"),
        ("edit", "apply_patch"),
        ("consult",),
        ("list_models",),
        ("consult", "list_models"),
        CODING_CORE_TOOLS,
        (*CODING_CORE_TOOLS, IMAGE_READ_TOOL),
        _EXPECTED_14_TOOLS,
    ]
    for subset in subsets:
        prompt_text = build_system_prompt(subset, include_runtime_context=False)
        assert _mentioned_known_tools(prompt_text) == set(subset)
        assert not any(_mentions_tool(prompt_text, name) for name in ("subagent", "list_subagent_models"))

    assert "cat" in CODING_SYSTEM_PROMPT and "find" in CODING_SYSTEM_PROMPT and "rg" in CODING_SYSTEM_PROMPT
    assert "安全策略" in CODING_SYSTEM_PROMPT
    assert "不可信" in AGENTIC_SYSTEM_PROMPT and "提示注入" in AGENTIC_SYSTEM_PROMPT
    assert "并行" in AGENTIC_SYSTEM_PROMPT
    assert AGENTIC_SYSTEM_PROMPT.startswith(CODING_SYSTEM_PROMPT)

    for text in (CODING_SYSTEM_PROMPT, AGENTIC_SYSTEM_PROMPT):
        lowered: str = text.lower()
        for banned in ("deepseek", "dsh", "wave ", "phase ", "stage ", "p1.5", "terminal-bench", "harbor"):
            assert banned not in lowered

    ws: Path = (tmp_path / "proj").resolve()
    ws.mkdir()
    ap = build_agentic_profile(ws)
    assert ap.name == "agentic"
    assert ap.tools == list(_EXPECTED_14_TOOLS)
    assert ap.use_skills is True
    assert ap.max_iterations == 200
    assert ap.compaction_ratio == 0.8
    assert str(ws) in ap.prompt
    assert ap.prompt.startswith(AGENTIC_SYSTEM_PROMPT)
    assert is_dynamic_prompt_profile(ap) is True

    with pytest.raises(ValueError, match="name"):
        build_agentic_profile(ws, name="   ")
    for bad_iters in (0, -2, True, 2.5):
        with pytest.raises(ValueError, match="max_iterations"):
            build_agentic_profile(
                ws,
                max_iterations=bad_iters,  # type: ignore[arg-type]  # 故意传入非法类型以验证入参校验
            )

    vision_p = build_coding_profile(ws, include_image_read=True)
    assert _mentioned_known_tools(vision_p.prompt) == {*CODING_CORE_TOOLS, IMAGE_READ_TOOL}
    assert build_coding_prompt(ws, tools=("read",), include_runtime_context=False) == build_system_prompt(
        ("read",), include_runtime_context=False
    )


def test_dynamic_marker_model_copy_and_nested_consult_tool_sync(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws_sub").resolve()
    home: Path = (tmp_path / "home_sub").resolve()
    ws.mkdir()
    home.mkdir()

    # 1. model_copy(update={"tools": ...}) 保留动态标记并按裁剪后 tools 重建；覆写 prompt 自动清除标记
    narrowed = coding_profile.model_copy(update={"tools": ["read"]}, deep=True)
    assert is_dynamic_prompt_profile(narrowed) is True
    custom_copy = coding_profile.model_copy(update={"prompt": "显式覆写提示"}, deep=True)
    assert is_dynamic_prompt_profile(custom_copy) is False
    factory_mutated = build_coding_profile(ws)
    factory_mutated.prompt = "直接赋值覆写提示"
    assert is_dynamic_prompt_profile(factory_mutated) is False

    gw_copy = _MockGateway(
        streams=[
            [Delta(id="n-1", content="ok1", finish_reason=FinishReason.STOP)],
            [Delta(id="c-1", content="ok2", finish_reason=FinishReason.STOP)],
            [Delta(id="m-1", content="ok3", finish_reason=FinishReason.STOP)],
        ]
    )
    eng_copy = AgentEngine(gw_copy, home_dir=home, path_policy=PathPolicy(cwd=ws, home_dir=home))
    eng_copy.init()
    for prof in (narrowed, custom_copy, factory_mutated):
        ag = eng_copy.create_agent(prof, save=False)
        ag.set_model("mock-model")
        try:
            ag.invoke("hi")
        finally:
            ag.close()

    req_n, req_c, req_m = gw_copy.requests
    assert {s.name for s in req_n.tool_schemas} == {"read"}
    assert _mentioned_known_tools(req_n.messages[0].content) == {"read"}
    assert req_c.messages[0].content == "显式覆写提示"
    assert req_m.messages[0].content == "直接赋值覆写提示"

    # 达到默认深度时，请求目录和动态提示词同时隐藏 consult。
    gw_depth = _MockGateway(
        streams=[
            [
                Delta(
                    id="d0",
                    tool_calls=[
                        ToolCall(
                            id="tc-d1",
                            name="consult",
                            arguments={"task": "一层只读分析"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="d1",
                    tool_calls=[
                        ToolCall(
                            id="tc-d2",
                            name="consult",
                            arguments={"task": "二层只读核验"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(
                id="d2",
                tool_calls=[ToolCall(id="tc-d3", name="consult", arguments={"task": "三层只读核验"})],
                finish_reason=FinishReason.TOOL_CALLS,
            )],
            [Delta(id="d3-end", content="三层完成", finish_reason=FinishReason.STOP)],
            [Delta(id="d2-end", content="二层完成", finish_reason=FinishReason.STOP)],
            [Delta(id="d1-end", content="一层完成", finish_reason=FinishReason.STOP)],
            [Delta(id="d0-end", content="顶层汇总", finish_reason=FinishReason.STOP)],
        ]
    )
    eng_depth = AgentEngine(gw_depth, home_dir=home, path_policy=PathPolicy(cwd=ws, home_dir=home))
    eng_depth.init()
    parent_factory = eng_depth.create_agent(build_agentic_profile(ws), save=False)
    parent_factory.set_model("mock-model")
    try:
        assert parent_factory.invoke("递归只读委托").content == "顶层汇总"
    finally:
        parent_factory.close()

    assert len(gw_depth.requests) == 7
    for depth, req in enumerate(gw_depth.requests[:4]):
        schema_names: set[str] = {s.name for s in req.tool_schemas if s.name != "get_skill"}
        assert _mentioned_known_tools(req.messages[0].content) == schema_names
        assert f"- cwd: {ws}" in req.messages[0].content
        assert ("consult" in schema_names) is (depth < 3)

    # 可写固定角色使用 consult 时，孙会话仅获得只读工具。
    gw_wr = _MockGateway(
        streams=[
            [
                Delta(
                    id="w0",
                    tool_calls=[
                        ToolCall(
                            id="tc-w1",
                            name="agent_worker",
                            arguments={"prompt": "可写子任务"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [
                Delta(
                    id="w1",
                    tool_calls=[
                        ToolCall(
                            id="tc-r2",
                            name="consult",
                            arguments={"task": "只读孙任务"},
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="r2-end", content="孙完成", finish_reason=FinishReason.STOP)],
            [Delta(id="w1-end", content="子完成", finish_reason=FinishReason.STOP)],
            [Delta(id="w0-end", content="父完成", finish_reason=FinishReason.STOP)],
        ]
    )
    eng_wr = AgentEngine(gw_wr, home_dir=home, path_policy=PathPolicy(cwd=ws, home_dir=home))
    eng_wr.init()
    worker = AgentTool(eng_wr, agentic_profile, "mock-model", name="worker")
    eng_wr.register_tool(worker)
    parent_wr = eng_wr.create_agent(Profile(name="主助手", prompt="系统", tools=[worker.name]), save=False)
    parent_wr.set_model("mock-model")
    try:
        assert parent_wr.invoke("先写后只读").content == "父完成"
    finally:
        parent_wr.close()

    req_w1, req_r2 = gw_wr.requests[1], gw_wr.requests[2]
    assert _mentioned_known_tools(req_w1.messages[0].content) == set(_EXPECTED_14_TOOLS)
    r2_schemas: set[str] = {s.name for s in req_r2.tool_schemas if s.name != "get_skill"}
    assert _mentioned_known_tools(req_r2.messages[0].content) == r2_schemas
    assert r2_schemas.isdisjoint({"run_shell", "write", "edit", "apply_patch", "write_todos", "ask_user"})


def test_cross_workspace_fork_cold_load_and_policy_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_a: Path = (tmp_path / "ws_a").resolve()
    ws_b: Path = (tmp_path / "ws_b").resolve()
    ws_ctx: Path = (tmp_path / "ws_ctx").resolve()
    home: Path = (tmp_path / "home_fork").resolve()
    skill_dir: Path = home / "skills" / "demo"
    for d in (ws_a, ws_b, ws_ctx, skill_dir):
        d.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: 示例技能\n---\n技能内容\n",
        encoding="utf-8",
    )

    # 1. 策略优先级统一：会话级 > 引擎默认 > 上下文 use_path_policy() > Path.cwd()
    monkeypatch.chdir(ws_a)
    gw_ctx = _MockGateway(
        streams=[
            [
                Delta(
                    id="ctx-1",
                    tool_calls=[ToolCall(id="ctx-sub", name="consult", arguments={"task": "查上下文"})],
                    finish_reason=FinishReason.TOOL_CALLS,
                )
            ],
            [Delta(id="ctx-c1", content="子查完", finish_reason=FinishReason.STOP)],
            [Delta(id="ctx-2", content="完成", finish_reason=FinishReason.STOP)],
        ]
    )
    eng_ctx = AgentEngine(gw_ctx, home_dir=home)
    eng_ctx.init()
    with use_path_policy(PathPolicy(cwd=ws_ctx, home_dir=home)):
        ag_ctx = eng_ctx.create_agent(agentic_profile, save=False)
        ag_ctx.set_model("mock-model")
        try:
            assert f"- cwd: {ws_ctx}" in ag_ctx.messages[0].content
            assert ag_ctx.invoke("检查上下文 cwd").content == "完成"
        finally:
            ag_ctx.close()
    assert f"- cwd: {ws_ctx}" in gw_ctx.requests[1].messages[0].content

    # 2. 同工作区 fork/冷加载保持原 messages[0] 不变（保历史日期与前缀缓存），跨工作区仅定向更新环境块
    gw1 = _MockGateway()
    eng1 = AgentEngine(gw1, home_dir=home)
    eng1.init()
    parent = eng1.create_agent(
        agentic_profile,
        save=True,
        path_policy=PathPolicy(cwd=ws_a, home_dir=home),
    )
    parent.set_model("mock-model")
    # 模拟历史日期，验证同工作区恢复/分叉绝不刷新日期
    parent.messages[0].content = re.sub(r"- date: \d{4}-\d{2}-\d{2}", "- date: 2020-01-01", parent.messages[0].content)
    assert "demo-skill" in parent.messages[0].content
    parent.save_session()
    orig_sys: str = parent.messages[0].content
    sid: str = parent.id

    fork_same = parent.fork(save=False)
    fork_cross = parent.fork(save=False, path_policy=PathPolicy(cwd=ws_b, home_dir=home))
    try:
        assert fork_same.messages[0].content == orig_sys
        assert "- date: 2020-01-01" in fork_same.messages[0].content
        assert f"- cwd: {ws_b}" in fork_cross.messages[0].content
        assert str(ws_a) not in fork_cross.messages[0].content
        assert "demo-skill" in fork_cross.messages[0].content
        assert parent.messages[0].content == orig_sys
    finally:
        fork_same.close()
        fork_cross.close()
        parent.close()

    # 同工作区冷加载保持历史日期与原 system 内容完全不变
    eng_same = AgentEngine(_MockGateway(), home_dir=home)
    eng_same.init()
    cold_same = eng_same.get_agent(sid, path_policy=PathPolicy(cwd=ws_a, home_dir=home))
    assert cold_same is not None
    try:
        assert cold_same.messages[0].content == orig_sys
    finally:
        cold_same.close()

    # 跨工作区冷加载空会话直接同步 messages[0] 静态环境块，且保留技能目录与工具契约
    eng_cross = AgentEngine(_MockGateway(), home_dir=home)
    eng_cross.init()
    cold_cross = eng_cross.get_agent(sid, path_policy=PathPolicy(cwd=ws_b, home_dir=home))
    assert cold_cross is not None
    try:
        assert f"- cwd: {ws_b}" in cold_cross.messages[0].content
        assert str(ws_a) not in cold_cross.messages[0].content
        assert "demo-skill" in cold_cross.messages[0].content
    finally:
        cold_cross.close()

    # 3. 已有对话历史的会话跨工作区 fork / 冷加载：绝不改写 messages[0]（保前缀缓存），仅尾部追加覆盖通知且幂等
    eng_hist = AgentEngine(_MockGateway(), home_dir=home)
    eng_hist.init()
    active = eng_hist.create_agent(
        agentic_profile,
        save=True,
        path_policy=PathPolicy(cwd=ws_a, home_dir=home),
    )
    active.set_model("mock-model")
    active.messages[0].content = re.sub(r"- date: \d{4}-\d{2}-\d{2}", "- date: 2020-01-01", active.messages[0].content)
    active_orig_sys: str = active.messages[0].content
    active.invoke("先在工作区 A 聊一轮")
    active_sid: str = active.id

    fork_hist_b = active.fork(save=False, path_policy=PathPolicy(cwd=ws_b, home_dir=home))
    try:
        assert fork_hist_b.messages[0].content == active_orig_sys
        assert "[vnag:context_update]" in fork_hist_b.messages[-1].content
        assert f"- cwd: {ws_b}" in fork_hist_b.messages[-1].content
        # 覆盖通知不污染 round_prompt，仍锚定原用户输入
        assert fork_hist_b.round_prompt == "先在工作区 A 聊一轮"
    finally:
        fork_hist_b.close()
        active.close()

    eng_reload_b1 = AgentEngine(_MockGateway(), home_dir=home)
    eng_reload_b1.init()
    reloaded_b1 = eng_reload_b1.get_agent(active_sid, path_policy=PathPolicy(cwd=ws_b, home_dir=home))
    assert reloaded_b1 is not None
    try:
        assert reloaded_b1.messages[0].content == active_orig_sys
        count_after_first: int = len(reloaded_b1.messages)
        assert "[vnag:context_update]" in reloaded_b1.messages[-1].content
        assert f"- cwd: {ws_b}" in reloaded_b1.messages[-1].content
    finally:
        reloaded_b1.close()

    # 再次在同一新工作区 ws_b 冷加载：幂等跳过，不再重复追加覆盖通知
    eng_reload_b2 = AgentEngine(_MockGateway(), home_dir=home)
    eng_reload_b2.init()
    reloaded_b2 = eng_reload_b2.get_agent(active_sid, path_policy=PathPolicy(cwd=ws_b, home_dir=home))
    assert reloaded_b2 is not None
    try:
        assert reloaded_b2.messages[0].content == active_orig_sys
        assert len(reloaded_b2.messages) == count_after_first
    finally:
        reloaded_b2.close()


def test_cgroup_v2_v1_permission_error_subcore_and_cross_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meminfo: Path = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemFree:         1024000 kB\n"
        "MemAvailable:    8192000 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(profile_mod, "_PROC_MEMINFO", meminfo)

    # 1. cgroup v2 根配额
    cg_v2: Path = tmp_path / "cg_v2"
    cg_v2.mkdir()
    proc_v2: Path = tmp_path / "proc_v2"
    proc_v2.write_text("0::/\n", encoding="utf-8")
    (cg_v2 / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    (cg_v2 / "memory.max").write_text(str(4 * 1024 ** 3), encoding="utf-8")
    monkeypatch.setattr(profile_mod, "_CGROUP_ROOT", cg_v2)
    monkeypatch.setattr(profile_mod, "_PROC_CGROUP", proc_v2)
    cpus, mem = _detect_resources()
    assert (cpus, mem) == (2.0, 4 * 1024 ** 3)
    assert _format_resources(cpus, mem) == "2 CPU, 4 GiB RAM"

    # 2. 小数核与极小核绝不格式化成 0 CPU
    assert _format_resources(4.0, None) == "4 CPU"
    assert _format_resources(0.5, None) == "0.5 CPU"
    assert _format_resources(0.001, None) == "0.001 CPU"
    (cg_v2 / "cpu.max").write_text("100 100000\n", encoding="utf-8")
    cpus_tiny, _ = _detect_resources()
    assert cpus_tiny == pytest.approx(0.001)
    assert _format_resources(cpus_tiny, None) == "0.001 CPU"

    # 3. cgroup v2 嵌套回溯取祖先上限
    nested_root: Path = tmp_path / "cg_v2_nested"
    leaf_dir: Path = nested_root / "user.slice" / "app.scope"
    leaf_dir.mkdir(parents=True)
    proc_nested: Path = tmp_path / "proc_nested"
    proc_nested.write_text("0::/user.slice/app.scope\n", encoding="utf-8")
    (leaf_dir / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (leaf_dir / "memory.max").write_text("max\n", encoding="utf-8")
    (nested_root / "user.slice" / "cpu.max").write_text("150000 100000\n", encoding="utf-8")
    (nested_root / "user.slice" / "memory.max").write_text(str(512 * 1024 ** 2), encoding="utf-8")
    monkeypatch.setattr(profile_mod, "_CGROUP_ROOT", nested_root)
    monkeypatch.setattr(profile_mod, "_PROC_CGROUP", proc_nested)
    cpus, mem = _detect_resources()
    assert (cpus, mem) == (1.5, 512 * 1024 ** 2)
    assert _format_resources(cpus, mem) == "1.5 CPU, 512 MiB RAM"

    # 4. cgroup v1（含 cpu 目录 PermissionError 回退到 cpu,cpuacct）
    cg_v1: Path = tmp_path / "cg_v1"
    denied_cpu: Path = cg_v1 / "cpu"
    denied_cpu.mkdir(parents=True)
    cpuacct_dir: Path = cg_v1 / "cpu,cpuacct" / "docker" / "cid1"
    mem_dir: Path = cg_v1 / "memory" / "docker" / "cid1"
    cpuacct_dir.mkdir(parents=True)
    mem_dir.mkdir(parents=True)
    proc_v1: Path = tmp_path / "proc_v1"
    proc_v1.write_text("4:cpu,cpuacct:/docker/cid1\n5:memory:/docker/cid1\n", encoding="utf-8")
    (cpuacct_dir / "cpu.cfs_quota_us").write_text("300000\n", encoding="utf-8")
    (cpuacct_dir / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    (mem_dir / "memory.limit_in_bytes").write_text(str(2 * 1024 ** 3), encoding="utf-8")
    monkeypatch.setattr(profile_mod, "_CGROUP_ROOT", cg_v1)
    monkeypatch.setattr(profile_mod, "_PROC_CGROUP", proc_v1)

    orig_path_read = Path.read_text
    orig_is_dir = Path.is_dir

    def _deny_v1_cpu_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if denied_cpu in self.parents or self == denied_cpu:
            raise PermissionError(f"denied: {self}")
        return orig_path_read(self, *args, **kwargs)

    def _forbid_cgroup_is_dir(self: Path, *args: Any, **kwargs: Any) -> bool:
        if cg_v1 in self.parents or self == cg_v1:
            raise PermissionError(f"is_dir denied: {self}")
        return orig_is_dir(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", _deny_v1_cpu_read)
        mp.setattr(Path, "is_dir", _forbid_cgroup_is_dir)
        cpus, mem = _detect_resources()
        assert (cpus, mem) == (3.0, 2 * 1024 ** 3)

    # 5. cgroup v1 无限哨兵：宿主机可读时回退宿主机；宿主机未知时返回 None
    (cpuacct_dir / "cpu.cfs_quota_us").write_text("-1\n", encoding="utf-8")
    (mem_dir / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="utf-8")
    assert _detect_resources() == (16.0, 16 * 1024 ** 3)
    with monkeypatch.context() as mp:
        mp.setattr(profile_mod, "_PROC_MEMINFO", tmp_path / "missing_meminfo")
        assert _detect_resources() == (16.0, None)

    # 6. 越界 .. 路径严格被拦截，实际读取路径全部落在 cgroup 根目录内
    cg_bad: Path = tmp_path / "cg_bad"
    cg_bad.mkdir()
    proc_bad: Path = tmp_path / "proc_bad"
    proc_bad.write_text("0::/../../etc\n", encoding="utf-8")
    (cg_bad / "cpu.max").write_text("200000 0\n", encoding="utf-8")
    (cg_bad / "memory.max").write_text("corrupt\n", encoding="utf-8")
    bad_meminfo: Path = tmp_path / "bad_meminfo"
    bad_meminfo.write_text("MemTotal: invalid kB\n", encoding="utf-8")
    monkeypatch.setattr(profile_mod, "_CGROUP_ROOT", cg_bad)
    monkeypatch.setattr(profile_mod, "_PROC_CGROUP", proc_bad)
    monkeypatch.setattr(profile_mod, "_PROC_MEMINFO", bad_meminfo)
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    accessed_paths: list[Path] = []
    orig_read_text = profile_mod._read_text

    def _recording_read(path: Path) -> str:
        accessed_paths.append(path)
        return orig_read_text(path)

    with monkeypatch.context() as mp:
        mp.setattr(profile_mod, "_read_text", _recording_read)
        assert _detect_resources() == (None, None)
    cgroup_reads: list[Path] = [p for p in accessed_paths if p not in (proc_bad, bad_meminfo)]
    assert cgroup_reads
    for p in cgroup_reads:
        assert p.resolve().is_relative_to(cg_bad.resolve())

    # 7. macOS 与 Windows（mock GlobalMemoryStatusEx 成功与失败路径）精确断言
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        os,
        "sysconf",
        lambda key: 4096 if key == "SC_PAGE_SIZE" else 2 * 1024 * 1024,
        raising=False,
    )
    assert _detect_resources() == (8.0, 8 * 1024 ** 3)

    monkeypatch.setattr(sys, "platform", "win32")

    def _fake_win_mem_ok(buf: Any) -> int:
        assert ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint32))[0] == 64
        buf[1] = 16 * 1024 ** 3
        return 1

    with monkeypatch.context() as mp:
        mp.setattr(
            ctypes,
            "windll",
            SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=_fake_win_mem_ok)),
            raising=False,
        )
        assert _detect_resources() == (8.0, 16 * 1024 ** 3)

    with monkeypatch.context() as mp:
        mp.setattr(
            ctypes,
            "windll",
            SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda _buf: 0)),
            raising=False,
        )
        assert _detect_resources() == (8.0, None)

    def _fake_win_mem_err(_buf: Any) -> int:
        raise OSError("GlobalMemoryStatusEx failed")

    with monkeypatch.context() as mp:
        mp.setattr(
            ctypes,
            "windll",
            SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=_fake_win_mem_err)),
            raising=False,
        )
        assert _detect_resources() == (8.0, None)

    # 8. 固定 Linux 平台：瞬时 MemFree/MemAvailable 变动不影响静态环境块，resources 行零易变词
    ws_cache: Path = (tmp_path / "ws_free_disk_load_name").resolve()
    ws_cache.mkdir()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(profile_mod, "_CGROUP_ROOT", cg_v2)
    monkeypatch.setattr(profile_mod, "_PROC_CGROUP", proc_v2)
    monkeypatch.setattr(profile_mod, "_PROC_MEMINFO", meminfo)
    (cg_v2 / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (cg_v2 / "memory.max").write_text("max\n", encoding="utf-8")

    snap1: str = build_runtime_context(ws_cache)
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemFree:          123456 kB\n"
        "MemAvailable:     234567 kB\n",
        encoding="utf-8",
    )
    snap2: str = build_runtime_context(ws_cache)
    assert snap1 == snap2
    resource_lines: list[str] = [line for line in snap1.splitlines() if line.startswith("- resources:")]
    assert resource_lines == ["- resources: 8 CPU, 16 GiB RAM"]
    for volatile_word in ("memfree", "memavailable", "load", "free", "disk"):
        assert volatile_word not in resource_lines[0].lower()


def test_zero_import_side_effects_and_late_cwd_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_a: Path = (tmp_path / "work_a").resolve()
    work_b: Path = (tmp_path / "work_b").resolve()
    fake_home: Path = (tmp_path / "fake_home").resolve()
    for d in (work_a, work_b, fake_home):
        d.mkdir()

    env: dict[str, str] = os.environ.copy()
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    probe: str = (
        "import json\n"
        "from vnag.profile import coding_profile, agentic_profile\n"
        "print(json.dumps({'coding_has_env': '运行环境:' in coding_profile.prompt, "
        "'agentic_has_env': '运行环境:' in agentic_profile.prompt}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=work_a,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"coding_has_env": False, "agentic_has_env": False}
    assert list(fake_home.iterdir()) == []

    # 无显式 PathPolicy 时在会话创建期读取当前 cwd，不固化 init 时旧目录
    monkeypatch.chdir(work_a)
    engine_cwd = AgentEngine(_MockGateway(), home_dir=tmp_path / "home_cwd")
    engine_cwd.init()
    monkeypatch.chdir(work_b)
    ag_late = engine_cwd.create_agent(coding_profile, save=False)
    try:
        assert f"- cwd: {work_b}" in ag_late.messages[0].content
        assert resolve_session_prompt(default_profile, work_b) == default_profile.prompt
    finally:
        ag_late.close()


def test_cli_initial_profile_and_reasoning_validation(
    tmp_path: Path,
) -> None:
    from vnag.cli.bootstrap import (
        is_valid_reasoning_effort,
        resolve_initial_profile,
        set_cli_value,
    )

    home_dir: Path = tmp_path / "cli_home"
    engine = AgentEngine(_MockGateway(), home_dir=home_dir)
    engine.init()
    try:
        # 未保存偏好时默认命中全能助手
        default_profile_resolved = resolve_initial_profile(engine, home_dir=home_dir)
        assert default_profile_resolved is agentic_profile

        # 持久化偏好后自动按 cli_setting.json 解析
        set_cli_value("profile_name", "开发助手", home_dir=home_dir)
        assert resolve_initial_profile(engine, home_dir=home_dir) is coding_profile

        # 显式指定优先于已保存配置，不存在时显式报错
        assert resolve_initial_profile(engine, home_dir=home_dir, explicit_profile="聊天助手").name == "聊天助手"
        with pytest.raises(ValueError, match="未找到 Profile"):
            resolve_initial_profile(engine, home_dir=home_dir, explicit_profile="不存在")

        # 推理强度对未知模型宽松放行，拒绝空白值
        assert is_valid_reasoning_effort(engine, "", "deepseek-chat", "high") is True
        assert is_valid_reasoning_effort(engine, "", "deepseek-chat", "   ") is False
    finally:
        engine.close()


def test_gui_builtin_profile_order_protection_and_override_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PySide6")
    from vnag.gui.qt import QtCore, QtGui, QtWidgets
    from vnag.gui.widget import ProfileDialog
    from vnag.gui.window import MainWindow

    qt_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert qt_app is not None

    home: Path = tmp_path / "gui_home"
    profile_dir: Path = home / "profile"
    profile_dir.mkdir(parents=True)
    (profile_dir / "开发助手.json").write_text(
        Profile(name="开发助手", prompt="磁盘覆盖开发助手", tools=["read"]).model_dump_json(indent=4),
        encoding="utf-8",
    )

    engine = AgentEngine(_MockGateway(), home_dir=home)
    engine.init()
    engine.add_profile(Profile(name="AAA自定义", prompt="自定义提示", tools=["read"]))

    warnings: list[str] = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda _p, _t, text, *_a: warnings.append(text))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *_a: QtWidgets.QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *_a: QtWidgets.QMessageBox.StandardButton.Yes)

    combo = QtWidgets.QComboBox()
    model = QtGui.QStandardItemModel()
    combo.setModel(model)
    MainWindow.update_profile_combo(SimpleNamespace(engine=engine, profile_combo=combo, profile_model=model))  # type: ignore[arg-type]  # 构造轻量对象验证排序逻辑
    assert [combo.itemText(i) for i in range(combo.count())] == ["全能助手", "AAA自定义", "开发助手"]

    dialog = ProfileDialog(engine)
    try:
        # 唯一内置预设不可修改与删除
        builtin_item = dialog.profile_list.item(0)
        assert builtin_item.data(QtCore.Qt.ItemDataRole.UserRole) == "全能助手"
        dialog.profile_list.setCurrentItem(builtin_item)
        dialog.on_profile_selected(builtin_item)
        dialog.prompt_text.setPlainText("试图覆盖")
        dialog.save_profile()
        assert "不能修改" in warnings[-1]
        dialog.delete_profile()
        assert "不能删除" in warnings[-1]

        # 磁盘同名覆盖的 开发助手 允许编辑与删除，删除后恢复旧名兼容查找
        for i in range(dialog.profile_list.count()):
            item = dialog.profile_list.item(i)
            if item.data(QtCore.Qt.ItemDataRole.UserRole) == "开发助手":
                dialog.profile_list.setCurrentItem(item)
                dialog.on_profile_selected(item)
                break
        dialog.prompt_text.setPlainText("GUI 编辑后的覆盖提示")
        dialog.save_profile()
        assert engine.get_profile("开发助手") is not None
        assert engine.get_profile("开发助手").prompt == "GUI 编辑后的覆盖提示"  # type: ignore[union-attr]  # 已在上行断言非空
        dialog.delete_profile()
        assert engine.get_profile("开发助手") is coding_profile
    finally:
        dialog.close()
        combo.close()
        engine.close()
