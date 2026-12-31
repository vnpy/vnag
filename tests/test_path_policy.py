from collections.abc import Generator
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from vnag.constant import FATAL_WARNING_CODES, FinishReason, WarningCode
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Request, Response, ToolCall, ToolError, Usage
from vnag.policy import (
    PathAccessError,
    PathPolicy,
    ensure_regular_file,
    evaluate_tool_permission,
    get_active_path_policy,
    is_same_directory,
    matches_workspace_policy,
    resolve_path_policy,
    use_path_policy,
)
from vnag.utility import get_default_home_dir
from vnag.profile import SHELL_TOOL


class _DummyGateway(BaseGateway):
    default_name: str = "Dummy"
    default_setting: dict[str, Any] = {}

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(
            id="dummy",
            content="ok",
            usage=Usage(),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        yield Delta(id="dummy", content="ok", finish_reason=FinishReason.STOP)

    def list_models(self) -> list[ModelInfo]:
        return []


def test_path_policy_allows_cwd_and_blocks_outside(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "hello.txt").write_text("ok", encoding="utf-8")
    (outside / "secret.txt").write_text("nope", encoding="utf-8")

    policy: PathPolicy = PathPolicy(cwd=workspace, home_dir=tmp_path / "engine_home")

    assert policy.resolve("hello.txt", "read") == (workspace / "hello.txt").resolve()
    assert policy.resolve("sub/new.py", "write") == (workspace / "sub" / "new.py").resolve()
    assert policy.is_allowed("hello.txt", "read") is True
    assert policy.is_allowed(outside / "secret.txt", "read") is False

    with pytest.raises(PathAccessError):
        policy.resolve(outside / "secret.txt", "read")
    with pytest.raises(PathAccessError):
        policy.resolve("../outside/secret.txt", "read")
    with pytest.raises(PathAccessError):
        policy.resolve(outside / "new.txt", "write")


def test_ensure_regular_file_checks_type_and_preserves_missing_hint(tmp_path: Path) -> None:
    target = tmp_path / "note"
    with pytest.raises(ToolError) as error:
        ensure_regular_file(target, "note", missing_hint="，请重新读取并核对路径。")
    assert str(error.value) == '文件不存在: "note"，请重新读取并核对路径。'

    target.write_bytes(b"text")
    assert ensure_regular_file(target, "note").st_size == 4
    with pytest.raises(ToolError, match="是目录而非文件"):
        ensure_regular_file(tmp_path, "workspace")

    # 命名管道必须在打开前被拒绝，否则读取会等待写入端。
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        with pytest.raises(ToolError, match="不是普通文件"):
            ensure_regular_file(pipe, "pipe")


def test_path_policy_spill_dir_readonly_exemption_and_runtime_dirs_hard_deny(
    tmp_path: Path,
) -> None:
    workspace: Path = tmp_path / "workspace"
    engine_home: Path = tmp_path / "custom_home"
    spill_dir: Path = engine_home / "sessions" / "sess-1" / "spill"
    local_vnag: Path = workspace / ".vnag"
    workspace.mkdir()
    spill_dir.mkdir(parents=True)
    local_vnag.mkdir()

    spill_file: Path = spill_dir / "abc-output.txt"
    spill_file.write_text("full output", encoding="utf-8")
    other_session_file: Path = engine_home / "sessions" / "sess-2" / "session.json"
    other_session_file.parent.mkdir(parents=True)
    other_session_file.write_text("{}", encoding="utf-8")
    local_mcp_cfg: Path = local_vnag / "mcp_config.json"
    local_mcp_cfg.write_text("{}", encoding="utf-8")

    default_home: Path = get_default_home_dir()
    default_home.mkdir(parents=True, exist_ok=True)
    default_cfg: Path = default_home / "settings.json"
    default_cfg.write_text("{}", encoding="utf-8")

    # 即使显式把 home_dir、~/.vnag 或工作区 .vnag 传入 read_allowlist，仍必须硬拒绝
    policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=engine_home,
        read_allowlist=(engine_home, default_home, local_vnag),
    )

    assert policy.resolve(spill_file, "read") == spill_file.resolve()
    with pytest.raises(PathAccessError, match="spill"):
        policy.resolve(spill_file, "write")

    for forbidden in (
        other_session_file,
        default_cfg,
        "~/.vnag/settings.json",
        local_mcp_cfg,
        ".vnag/tool_search.json",
    ):
        with pytest.raises(PathAccessError):
            policy.resolve(forbidden, "read")
        with pytest.raises(PathAccessError):
            policy.resolve(forbidden, "write")


def test_path_policy_rejects_spill_dir_equal_or_ancestor_of_denied_roots(
    tmp_path: Path,
) -> None:
    workspace: Path = tmp_path / "workspace"
    engine_home: Path = tmp_path / "engine_home"
    workspace.mkdir()
    engine_home.mkdir()

    # spill_dir 等于受保护运行目录（engine_home / cwd/.vnag / ~/.vnag）必须拒绝
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=engine_home, home_dir=engine_home)
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=workspace / ".vnag")
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=get_default_home_dir())

    # spill_dir 为受保护目录的祖先目录（如 cwd、engine_home 父目录、用户主目录）必须拒绝
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=workspace)
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=tmp_path, home_dir=engine_home)
    with pytest.raises(ValueError, match="spill_dir"):
        PathPolicy(cwd=workspace, spill_dir=Path.home())

    # 位于受保护目录内部的独立子目录合法
    valid_spill: Path = engine_home / "sessions" / "s1" / "spill"
    valid_policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=valid_spill,
        home_dir=engine_home,
    )
    assert valid_policy.spill_dir == valid_spill.resolve()

    # 派生 with_denied_root：已覆盖时直接复用当前实例，未覆盖时派生新实例且拒绝被 spill_dir 包含
    assert valid_policy.with_denied_root(engine_home) is valid_policy
    extra_home: Path = tmp_path / "extra_runtime"
    extra_home.mkdir()
    derived_policy: PathPolicy = valid_policy.with_denied_root(extra_home)
    assert derived_policy is not valid_policy
    assert extra_home.resolve() in derived_policy.denied_roots
    assert derived_policy.spill_dir == valid_policy.spill_dir

    nested_runtime: Path = valid_spill / "runtime"
    with pytest.raises(ValueError, match="spill_dir"):
        valid_policy.with_denied_root(nested_runtime)


def test_path_policy_rejects_bare_string_read_allowlist_and_non_path_inputs(
    tmp_path: Path,
) -> None:
    workspace: Path = tmp_path / "workspace"
    extra_ro: Path = tmp_path / "docs"
    unrelated: Path = tmp_path / "unrelated"
    workspace.mkdir()
    extra_ro.mkdir()
    unrelated.mkdir()
    (extra_ro / "guide.md").write_text("# Guide", encoding="utf-8")
    (unrelated / "other.txt").write_text("no", encoding="utf-8")

    # 拒绝直接传入裸 str / bytes / Path，避免按字符迭代放开整盘或根目录
    bad_allowlists: tuple[Any, ...] = (str(extra_ro), b"docs", extra_ro)
    for bad_allowlist in bad_allowlists:
        with pytest.raises(TypeError, match="read_allowlist"):
            PathPolicy(cwd=workspace, read_allowlist=bad_allowlist)

    policy: PathPolicy = PathPolicy(cwd=workspace, read_allowlist=(extra_ro,))
    assert policy.resolve(extra_ro / "guide.md", "read") == (extra_ro / "guide.md").resolve()
    with pytest.raises(PathAccessError):
        policy.resolve(unrelated / "other.txt", "read")

    # 拒绝动态工具载荷中常见的非 str/Path 类型，避免静默转成 "None"/"1" 等真实文件名
    bad_inputs: tuple[Any, ...] = (None, 1, False, [], {})
    for bad_input in bad_inputs:
        with pytest.raises(PathAccessError, match="str 或 Path"):
            policy.resolve(bad_input, "read")
        with pytest.raises(PathAccessError, match="str 或 Path"):
            policy.resolve(bad_input, "write")
        assert policy.is_allowed(bad_input, "read") is False


def test_path_policy_hard_denies_connect_credentials_and_git_hooks(
    tmp_path: Path,
) -> None:
    workspace: Path = tmp_path / "workspace"
    spill_dir: Path = tmp_path / "home" / "sessions" / "s1" / "spill"
    (workspace / ".git" / "hooks").mkdir(parents=True)
    spill_dir.mkdir(parents=True)

    cred_in_cwd: Path = workspace / "connect_openai.json"
    cred_in_cwd.write_text("{}", encoding="utf-8")
    cred_upper: Path = workspace / "sub" / "CONNECT_DEEPSEEK.JSON"
    cred_upper.parent.mkdir()
    cred_upper.write_text("{}", encoding="utf-8")
    cred_in_spill: Path = spill_dir / "connect_anthropic.json"
    cred_in_spill.write_text("{}", encoding="utf-8")
    hook_file: Path = workspace / ".git" / "hooks" / "pre-commit"
    hook_file.write_text("#!/bin/sh\n", encoding="utf-8")

    policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=tmp_path / "home",
    )

    for cred in (cred_in_cwd, cred_upper, cred_in_spill):
        with pytest.raises(PathAccessError, match="connect_"):
            policy.resolve(cred, "read")
        with pytest.raises(PathAccessError, match="connect_"):
            policy.resolve(cred, "write")

    # .git/hooks 允许工作区内读取，硬拒绝写入
    assert policy.resolve(hook_file, "read") == hook_file.resolve()
    with pytest.raises(PathAccessError, match="hooks"):
        policy.resolve(hook_file, "write")
    with pytest.raises(PathAccessError, match="hooks"):
        policy.resolve(".git/hooks/post-checkout", "write")


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "bad\x00name.txt",
        r"\\server\share\file.txt",
        "//server/share/file.txt",
        r"\/server\share\file.txt",
        r"/\server/share/file.txt",
        r"\\?\C:\Windows\System32",
        r"\\.\PhysicalDrive0",
        r"\??\C:\Windows\win.ini",
        r"\??/C:/Windows/win.ini",
        "C:",
        "C:relative.txt",
        "file.txt:hidden_stream",
        "C:/workspace/file.txt:$DATA",
        "CON",
        "CONIN$",
        "CONOUT$",
        "nul.txt",
        "NUL .txt",
        "sub/AUX.py",
        "nested/COM1",
        "nested/lpt9.log",
    ],
)
def test_path_policy_rejects_unc_device_ads_and_reserved_names(
    tmp_path: Path,
    bad_path: str,
) -> None:
    workspace: Path = tmp_path / "workspace"
    workspace.mkdir()
    policy: PathPolicy = PathPolicy(cwd=workspace)

    with pytest.raises(PathAccessError):
        policy.resolve(bad_path, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(bad_path, "write")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows isreserved 专项测试")
@pytest.mark.parametrize("win_reserved", ["COM\u00b9", "LPT\u00b2.txt", "trailing.", "trailing "])
def test_path_policy_uses_windows_isreserved(
    tmp_path: Path,
    win_reserved: str,
) -> None:
    workspace: Path = tmp_path / "workspace"
    workspace.mkdir()
    policy: PathPolicy = PathPolicy(cwd=workspace)

    with pytest.raises(PathAccessError):
        policy.resolve(win_reserved, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(win_reserved, "write")


def test_path_policy_blocks_escaping_and_sensitive_symlinks(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / ".git" / "hooks").mkdir(parents=True)

    secret: Path = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    cred: Path = workspace / "connect_openai.json"
    cred.write_text("{}", encoding="utf-8")
    hook: Path = workspace / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\n", encoding="utf-8")
    normal: Path = workspace / "normal.txt"
    normal.write_text("ok", encoding="utf-8")

    escape_link: Path = workspace / "escape_link.txt"
    broken_link: Path = workspace / "broken_escape.txt"
    cred_link: Path = workspace / "alias_cred.txt"
    hook_link: Path = workspace / "alias_hook.sh"
    in_link: Path = workspace / "in_link.txt"
    try:
        os.symlink(secret, escape_link)
        os.symlink(outside / "missing.txt", broken_link)
        os.symlink(cred, cred_link)
        os.symlink(hook, hook_link)
        os.symlink(normal, in_link)
    except OSError:
        pytest.skip("当前环境无创建符号链接权限")

    policy: PathPolicy = PathPolicy(cwd=workspace)
    assert policy.resolve(in_link, "read") == normal.resolve()
    assert policy.resolve(in_link, "write") == normal.resolve()

    with pytest.raises(PathAccessError):
        policy.resolve(escape_link, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(escape_link, "write")
    with pytest.raises(PathAccessError):
        policy.resolve(broken_link, "write")
    with pytest.raises(PathAccessError, match="connect_"):
        policy.resolve(cred_link, "read")
    with pytest.raises(PathAccessError, match="hooks"):
        policy.resolve(hook_link, "write")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction 专项测试")
def test_path_policy_blocks_windows_junction_escape(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")

    junction_dir: Path = workspace / "junc"
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction_dir), str(outside)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"无法创建 NTFS junction: {proc.stderr}")

    policy: PathPolicy = PathPolicy(cwd=workspace)
    with pytest.raises(PathAccessError):
        policy.resolve(junction_dir / "secret.txt", "read")
    with pytest.raises(PathAccessError):
        policy.resolve(junction_dir / "nested" / "new.txt", "write")


def test_path_policy_context_helpers_and_mode_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = tmp_path / "workspace"
    extra_ro: Path = tmp_path / "docs"
    workspace.mkdir()
    extra_ro.mkdir()
    doc: Path = extra_ro / "guide.md"
    doc.write_text("# Guide", encoding="utf-8")

    policy: PathPolicy = PathPolicy(
        cwd=workspace,
        home_dir=tmp_path / "home",
        read_allowlist=(extra_ro,),
    )
    assert policy.resolve(doc, "read") == doc.resolve()
    with pytest.raises(PathAccessError):
        policy.resolve(doc, "write")

    bad_mode: Any = "append"
    with pytest.raises(ValueError, match="不支持的路径访问模式"):
        policy.resolve("a.txt", bad_mode)
    with pytest.raises(ValueError, match="不支持的路径访问模式"):
        policy.is_allowed("a.txt", bad_mode)

    assert get_active_path_policy() is None
    with use_path_policy(policy):
        assert get_active_path_policy() is policy
        assert resolve_path_policy() is policy
    assert get_active_path_policy() is None

    invalid_policy: Any = "invalid"
    with pytest.raises(TypeError):
        with use_path_policy(invalid_policy):
            pass
    with pytest.raises(TypeError):
        resolve_path_policy(invalid_policy)

    monkeypatch.chdir(workspace)
    default_policy: PathPolicy = resolve_path_policy()
    assert default_policy.cwd == workspace.resolve()
    assert (workspace / ".vnag").resolve() in default_policy.denied_roots


def test_engine_path_policy_always_protects_engine_home_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    nested_runtime: Path = workspace / "runtime"
    other_home: Path = workspace / "other_home"
    spill_dir: Path = nested_runtime / "sessions" / "s1" / "spill"
    workspace.mkdir()
    outside.mkdir()
    nested_runtime.mkdir()
    other_home.mkdir()
    spill_dir.mkdir(parents=True)

    ok_file: Path = workspace / "ok.txt"
    ok_file.write_text("workspace-content", encoding="utf-8")
    outside_file: Path = outside / "secret.txt"
    outside_file.write_text("outside-secret", encoding="utf-8")
    runtime_cfg: Path = nested_runtime / "tool_search.json"
    runtime_cfg.write_text('{"serper_key": "secret-key"}', encoding="utf-8")
    other_cfg: Path = other_home / "session.json"
    other_cfg.write_text("{}", encoding="utf-8")
    spill_file: Path = spill_dir / "out.txt"
    spill_file.write_text("spill-ok", encoding="utf-8")

    bad_policy: Any = "bad"
    with pytest.raises(TypeError, match="PathPolicy"):
        AgentEngine(_DummyGateway(), path_policy=bad_policy)

    # 1. 显式传入 path_policy 但漏传 home_dir 时，引擎仍强制保护自身 home_dir 并保留原策略白名单/spill
    omitted_home_policy: PathPolicy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        read_allowlist=(outside,),
    )
    engine_omitted: AgentEngine = AgentEngine(
        _DummyGateway(),
        home_dir=nested_runtime,
        path_policy=omitted_home_policy,
    )
    engine_omitted.init()

    assert (
        "1: workspace-content"
        in engine_omitted.execute_tool(
            ToolCall(id="1", name="read", arguments={"file_path": "ok.txt"})
        ).content
    )
    assert (
        "1: outside-secret"
        in engine_omitted.execute_tool(
            ToolCall(id="2", name="read", arguments={"file_path": str(outside_file)})
        ).content
    )
    assert (
        "1: spill-ok"
        in engine_omitted.execute_tool(
            ToolCall(id="3", name="read", arguments={"file_path": str(spill_file)})
        ).content
    )
    res_runtime_r = engine_omitted.execute_tool(
        ToolCall(id="4", name="read", arguments={"file_path": str(runtime_cfg)})
    )
    res_runtime_w = engine_omitted.execute_tool(
        ToolCall(
            id="5",
            name="write",
            arguments={"file_path": str(runtime_cfg), "content": "pwn"},
        )
    )
    assert res_runtime_r.is_error is True
    assert "运行目录" in res_runtime_r.content
    assert res_runtime_w.is_error is True

    # 2. 显式 path_policy 声明了不同 home_dir 时，两者运行目录均受保护
    mismatched_engine: AgentEngine = AgentEngine(
        _DummyGateway(),
        home_dir=nested_runtime,
        path_policy=PathPolicy(cwd=workspace, home_dir=other_home),
    )
    mismatched_engine.init()
    assert (
        mismatched_engine.execute_tool(
            ToolCall(id="6", name="read", arguments={"file_path": str(runtime_cfg)})
        ).is_error
        is True
    )
    assert (
        mismatched_engine.execute_tool(
            ToolCall(id="7", name="read", arguments={"file_path": str(other_cfg)})
        ).is_error
        is True
    )

    # 3. 外部 use_path_policy() 激活且引擎未传 path_policy 时，仍强制补齐引擎自身 home_dir 保护
    monkeypatch.chdir(workspace)
    ctx_engine: AgentEngine = AgentEngine(_DummyGateway(), home_dir=nested_runtime)
    ctx_engine.init()
    with use_path_policy(PathPolicy(cwd=workspace)):
        res_ctx_ok = ctx_engine.execute_tool(
            ToolCall(id="8", name="read", arguments={"file_path": "ok.txt"})
        )
        res_ctx_deny = ctx_engine.execute_tool(
            ToolCall(id="9", name="read", arguments={"file_path": str(runtime_cfg)})
        )
    assert res_ctx_ok.is_error is False
    assert res_ctx_deny.is_error is True
    assert "运行目录" in res_ctx_deny.content


def test_unified_permission_evaluation_directory_matching_and_warning_codes(
    tmp_path: Path,
) -> None:
    ws: Path = (tmp_path / "ws").resolve()
    other: Path = (tmp_path / "other").resolve()
    ws.mkdir()
    other.mkdir()

    assert is_same_directory(ws, str(ws)) is True
    assert is_same_directory(ws, other) is False
    assert is_same_directory("", ws) is False

    policy: PathPolicy = PathPolicy(cwd=ws, home_dir=tmp_path / "home")
    assert matches_workspace_policy(policy, ws) is True
    assert matches_workspace_policy(policy, other) is False
    assert matches_workspace_policy(None, ws) is False

    # ask_user 与只读工具始终放行
    assert evaluate_tool_permission("read_only", is_read_only=False, is_workspace_edit=False, tool_name="ask_user") == "allow"
    assert evaluate_tool_permission("read_only", is_read_only=True, is_workspace_edit=False, tool_name="read") == "allow"
    # read_only 拒绝一切写/执行工具
    assert evaluate_tool_permission("read_only", is_read_only=False, is_workspace_edit=True, tool_name="edit") == "deny"
    # 永久拒绝优先于 full_auto 与 auto_edits
    assert evaluate_tool_permission(
        "full_auto", is_read_only=False, is_workspace_edit=True, tool_name="edit", denied_tools={"edit"}
    ) == "deny"
    # full_auto 与会话级永久允许放行
    assert evaluate_tool_permission("full_auto", is_read_only=False, is_workspace_edit=False, tool_name=SHELL_TOOL) == "allow"
    assert evaluate_tool_permission(
        "ask", is_read_only=False, is_workspace_edit=False, tool_name=SHELL_TOOL, approved_tools={SHELL_TOOL}
    ) == "allow"
    # auto_edits 仅放行命中同工作区 PathPolicy 的本地编辑工具
    assert evaluate_tool_permission(
        "auto_edits", is_read_only=False, is_workspace_edit=True, workspace_matched=True, tool_name="write"
    ) == "allow"
    assert evaluate_tool_permission(
        "auto_edits", is_read_only=False, is_workspace_edit=True, workspace_matched=False, tool_name="write"
    ) == "ask"
    assert evaluate_tool_permission(
        "auto_edits", is_read_only=False, is_workspace_edit=False, workspace_matched=True, tool_name=SHELL_TOOL
    ) == "ask"
    assert evaluate_tool_permission(
        "ask", is_read_only=False, is_workspace_edit=True, workspace_matched=True, tool_name="write"
    ) == "ask"

    # WarningCode 为 StrEnum，值稳定且致命集合与非致命项边界清晰
    assert WarningCode.LENGTH_TRUNCATION == "length_truncation"
    assert WarningCode.COMPACTION_FAILED == "compaction_failed"
    assert WarningCode.MAX_ITERATIONS in FATAL_WARNING_CODES
    assert WarningCode.REPEAT_CALL_LIMIT in FATAL_WARNING_CODES
    assert WarningCode.LENGTH_TRUNCATION not in FATAL_WARNING_CODES
    assert WarningCode.COMPACTION_FAILED not in FATAL_WARNING_CODES
    assert WarningCode.LLM_RETRY not in FATAL_WARNING_CODES
    assert WarningCode.STEER_DROPPED not in FATAL_WARNING_CODES
