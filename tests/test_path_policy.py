import os
import subprocess
import sys
from pathlib import Path

import pytest

from vnag.path_policy import PathAccessError, PathPolicy, resolve_path_policy
from vnag.policy import AgentContext
from vnag.utility import get_default_home_dir


def test_path_policy_allows_cwd_and_blocks_outside(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "hello.txt").write_text("ok", encoding="utf-8")
    (outside / "secret.txt").write_text("nope", encoding="utf-8")

    policy = PathPolicy(cwd=workspace, home_dir=tmp_path / "engine_home")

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


def test_path_policy_spill_dir_readonly_exemption_and_home_hard_deny(
    tmp_path: Path,
) -> None:
    workspace: Path = tmp_path / "workspace"
    engine_home: Path = tmp_path / "custom_home"
    spill_dir: Path = engine_home / "sessions" / "sess-1" / "spill"
    workspace.mkdir()
    spill_dir.mkdir(parents=True)

    spill_file: Path = spill_dir / "abc-output.txt"
    spill_file.write_text("full output", encoding="utf-8")
    other_session_file: Path = engine_home / "sessions" / "sess-2" / "events.jsonl"
    other_session_file.parent.mkdir(parents=True)
    other_session_file.write_text("{}", encoding="utf-8")

    default_home: Path = get_default_home_dir()
    default_home.mkdir(parents=True, exist_ok=True)
    default_cfg: Path = default_home / "settings.json"
    default_cfg.write_text("{}", encoding="utf-8")

    # 即使显式把 home_dir 或 ~/.vnag 传入 read_allowlist，仍必须硬拒绝
    policy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=engine_home,
        read_allowlist=(engine_home, default_home),
    )

    assert policy.resolve(spill_file, "read") == spill_file.resolve()
    with pytest.raises(PathAccessError, match="spill"):
        policy.resolve(spill_file, "write")

    with pytest.raises(PathAccessError):
        policy.resolve(other_session_file, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(default_cfg, "read")
    with pytest.raises(PathAccessError):
        policy.resolve("~/.vnag/settings.json", "read")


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

    policy = PathPolicy(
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
        "C:relative.txt",
        "file.txt:hidden_stream",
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
    policy = PathPolicy(cwd=workspace)

    with pytest.raises(PathAccessError):
        policy.resolve(bad_path, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(bad_path, "write")


def test_path_policy_blocks_escaping_symlink(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    outside: Path = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret: Path = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    link_path: Path = workspace / "escape_link.txt"
    broken_link: Path = workspace / "broken_escape.txt"
    try:
        os.symlink(secret, link_path)
        os.symlink(outside / "missing.txt", broken_link)
    except OSError:
        pytest.skip("当前环境无创建符号链接权限")

    policy = PathPolicy(cwd=workspace)
    with pytest.raises(PathAccessError):
        policy.resolve(link_path, "read")
    with pytest.raises(PathAccessError):
        policy.resolve(link_path, "write")
    with pytest.raises(PathAccessError):
        policy.resolve(broken_link, "write")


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

    policy = PathPolicy(cwd=workspace)
    with pytest.raises(PathAccessError):
        policy.resolve(junction_dir / "secret.txt", "read")
    with pytest.raises(PathAccessError):
        policy.resolve(junction_dir / "nested" / "new.txt", "write")


def test_path_policy_read_allowlist_and_resolve_helper(tmp_path: Path) -> None:
    workspace: Path = tmp_path / "workspace"
    extra_ro: Path = tmp_path / "docs"
    spill_dir: Path = tmp_path / "home" / "sessions" / "s1" / "spill"
    workspace.mkdir()
    extra_ro.mkdir()
    spill_dir.mkdir(parents=True)
    doc: Path = extra_ro / "guide.md"
    doc.write_text("# Guide", encoding="utf-8")

    policy = PathPolicy(
        cwd=workspace,
        spill_dir=spill_dir,
        home_dir=tmp_path / "home",
        read_allowlist=(extra_ro,),
    )
    assert policy.resolve(doc, "read") == doc.resolve()
    with pytest.raises(PathAccessError):
        policy.resolve(doc, "write")

    ctx = AgentContext(
        session_id="s1",
        cwd=workspace,
        spill_dir=spill_dir,
        emit_event=lambda _: None,
        state={"home_dir": tmp_path / "home"},
    )
    derived: PathPolicy = resolve_path_policy(ctx)
    assert derived.cwd == workspace.resolve()
    assert derived.spill_dir == spill_dir.resolve()
    assert derived.home_dir == (tmp_path / "home").resolve()
