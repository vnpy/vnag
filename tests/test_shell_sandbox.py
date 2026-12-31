import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from vnag import sandbox
from vnag.object import ToolError
from vnag.policy import FileSandboxMode, PathPolicy


def test_full_access_uses_the_original_command(tmp_path: Path) -> None:
    argv = ["bash", "-c", "true"]
    policy = PathPolicy(tmp_path, sandbox_mode="danger-full-access")
    assert sandbox.wrap_command(argv, policy) == argv
    assert sandbox.sandbox_diagnostic("bwrap: read-only file system", 1, policy) == ""


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_unavailable_backend_refuses_to_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", platform)
    monkeypatch.setattr(sandbox.sys, "prefix", str(tmp_path / "missing-environment"))
    monkeypatch.setattr(sandbox, "_linux_runner", lambda: ())
    with pytest.raises(ToolError, match='sandbox mode "read-only".*refusing to run the command unconfined'):
        sandbox.wrap_command(["bash", "-c", "true"], PathPolicy(tmp_path, sandbox_mode="read-only"))


@pytest.fixture
def windows_runner_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    prefix = tmp_path / "python"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package = prefix / "node_modules" / "@deepseek-ai" / "dsh-sandbox-windows-acl"
    runner = package / "lib" / "runner.js"
    runner.parent.mkdir(parents=True)
    runner.touch()
    manifest = {"name": "@deepseek-ai/dsh-sandbox-windows-acl", "version": "0.4.0-rc.1"}
    (package / "package.json").write_text(json.dumps(manifest), encoding="utf-8")
    node = prefix / "node.exe"
    node.touch()
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setattr(sandbox.sys, "prefix", str(prefix))
    monkeypatch.setattr(sandbox, "_windows_program_files", lambda: None)
    return workspace.resolve(), runner.resolve(), node.resolve()


@pytest.mark.parametrize("mode", ["read-only", "workspace-write"])
def test_windows_uses_pinned_runner_and_its_single_call_lifecycle(
    windows_runner_install: tuple[Path, Path, Path], mode: FileSandboxMode,
) -> None:
    workspace, runner, node = windows_runner_install
    command = ["pwsh", "-Command", "Get-Location"]
    assert sandbox.wrap_command(command, PathPolicy(workspace, sandbox_mode=mode)) == [
        str(node), str(runner), "--workspace", str(workspace), "--temp", tempfile.gettempdir(),
        "--mode", mode, "--", *command,
    ]


@pytest.mark.parametrize(
    "manifest_text",
    [
        '{"name":"@deepseek-ai/dsh-sandbox-windows-acl","version":"0.1.5-rc.2"}',
        '{"name":"wrong-package","version":"0.4.0-rc.1"}',
        "invalid json",
    ],
)
def test_windows_rejects_incompatible_runner_manifest(
    windows_runner_install: tuple[Path, Path, Path], manifest_text: str,
) -> None:
    workspace, runner, _ = windows_runner_install
    manifest = runner.parent.parent / "package.json"
    manifest.write_text(manifest_text, encoding="utf-8")
    with pytest.raises(ToolError, match="dsh-sandbox-windows-acl@0.4.0-rc.1"):
        sandbox.wrap_command(["pwsh", "-Command", "Get-Location"], PathPolicy(workspace))


@pytest.mark.skipif(os.name == "nt", reason="使用本机符号链接模拟 runner 指向工作区")
def test_windows_refuses_runner_redirected_into_workspace(windows_runner_install: tuple[Path, Path, Path]) -> None:
    workspace, runner, _ = windows_runner_install
    target = workspace / "runner.js"
    target.touch()
    runner.unlink()
    runner.symlink_to(target)
    with pytest.raises(ToolError, match="dsh-sandbox-windows-acl@0.4.0-rc.1"):
        sandbox.wrap_command(["pwsh", "-Command", "Get-Location"], PathPolicy(workspace))


def test_windows_does_not_resolve_node_in_workspace_or_path(
    windows_runner_install: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, _, node = windows_runner_install
    node.unlink()
    (workspace / "node.exe").touch()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("PATH", str(workspace))
    with pytest.raises(ToolError, match="Node.js was not found"):
        sandbox.wrap_command(["pwsh", "-Command", "Get-Location"], PathPolicy(workspace))


def test_windows_node_falls_back_to_program_files(
    tmp_path: Path, windows_runner_install: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, _, node = windows_runner_install
    node.unlink()
    program_files = tmp_path / "Program Files"
    system_node = program_files / "nodejs" / "node.exe"
    system_node.parent.mkdir(parents=True)
    system_node.touch()
    monkeypatch.setattr(sandbox, "_windows_program_files", program_files.resolve)
    wrapped = sandbox.wrap_command(["pwsh", "-Command", "Get-Location"], PathPolicy(workspace))
    assert Path(wrapped[0]) == system_node.resolve()


def test_windows_refuses_python_environment_inside_workspace(windows_runner_install: tuple[Path, Path, Path]) -> None:
    workspace, _, _ = windows_runner_install
    with pytest.raises(ToolError, match="Python environment is inside a writable workspace"):
        sandbox.wrap_command(["pwsh", "-Command", "Get-Location"], PathPolicy(workspace.parent))


def test_windows_runner_failure_takes_priority_over_denial(
    windows_runner_install: tuple[Path, Path, Path],
) -> None:
    workspace, _, _ = windows_runner_install
    policy = PathPolicy(workspace)
    stderr = "windows-acl-run: Access is denied."
    assert "[sandbox: file access denied under workspace-write mode]" in sandbox.sandbox_diagnostic(stderr, 1, policy)
    assert sandbox.sandbox_diagnostic(stderr, 0, policy) == ""
    with pytest.raises(ToolError, match="Runner failure: windows-acl-run: Access is denied"):
        sandbox.sandbox_diagnostic(stderr, 127, policy)


def test_linux_profile_adds_workspace_and_explicit_extra_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox, "_linux_runner", lambda: ("/usr/bin/bwrap",))
    workspace = tmp_path / "workspace"
    extra = tmp_path / "extra"
    workspace.mkdir()
    extra.mkdir()
    workspace = workspace.resolve()
    extra = extra.resolve()
    argv = ["/bin/bash", "-c", "true"]
    base = ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-pid", "--proc", "/proc", "--die-with-parent"]
    policy = PathPolicy(workspace, sandbox_mode="read-only", additional_writable_roots=[extra])

    assert sandbox.wrap_command(argv, policy) == [*base, "--", *argv]
    assert sandbox.wrap_command(argv, policy.with_file_access("workspace-write")) == [
        *base, "--tmpfs", "/tmp", "--bind", str(workspace), str(workspace), "--bind", str(extra), str(extra), "--", *argv,
    ]


@pytest.mark.skipif(os.name == "nt", reason="测试目录名包含双引号和反斜杠")
def test_seatbelt_profile_restricts_writes_and_escapes_literals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    monkeypatch.setattr(sandbox.os, "access", lambda path, mode: path == "/usr/bin/sandbox-exec" and mode == os.X_OK)
    workspace = tmp_path / 'quoted"\\root'
    workspace.mkdir()
    policy = PathPolicy(workspace)
    argv = ["/bin/bash", "-c", "true"]
    wrapped = sandbox.wrap_command(argv, policy)
    assert wrapped[:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert "(deny file-write*)" in wrapped[2]
    assert f'(subpath "{tmp_path.resolve()}/quoted\\"\\\\root")' in wrapped[2]
    assert wrapped[3:] == argv


@pytest.mark.parametrize("code", [0, 1, 2, 125, 126, 127, -15])
def test_partial_landlock_notice_is_not_a_runner_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int,
) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox, "_linux_runner", lambda: (sys.executable,))
    notice = "landlock-run: partial enforcement (older Landlock ABI)\n"
    assert sandbox.sandbox_diagnostic(notice, code, PathPolicy(tmp_path, sandbox_mode="read-only")) == ""


def test_landlock_runner_failure_requires_exit_code_and_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox, "_linux_runner", lambda: (sys.executable,))
    policy = PathPolicy(tmp_path, sandbox_mode="read-only")
    failure = "landlock-run: cannot open a grant root"
    assert sandbox.sandbox_diagnostic(failure, 1, policy) == ""
    with pytest.raises(ToolError, match="Runner failure: landlock-run: cannot open a grant root"):
        sandbox.sandbox_diagnostic(failure, 125, policy)


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="需要 Linux 或 macOS 文件沙箱")
@pytest.mark.parametrize(("mode", "writes"), [("read-only", False), ("workspace-write", True)])
def test_real_sandbox_reads_and_enforces_write_policy(tmp_path: Path, mode: FileSandboxMode, writes: bool) -> None:
    policy = PathPolicy(tmp_path, sandbox_mode=mode)
    (tmp_path / "input.txt").write_text("input", encoding="utf-8")
    command = ["/bin/bash", "-c", "cat input.txt; printf changed > output.txt"]
    try:
        wrapped = sandbox.wrap_command(command, policy)
    except ToolError as exc:
        if "no sandbox backend is usable on this host" in str(exc):
            pytest.skip(str(exc))
        raise

    completed = subprocess.run(
        wrapped, cwd=tmp_path, capture_output=True, encoding="utf-8",
        env={**os.environ, "LC_ALL": "C"}, timeout=10, check=False,
    )
    diagnostic = sandbox.sandbox_diagnostic(completed.stderr, completed.returncode, policy)
    assert completed.stdout == "input"
    if writes:
        assert completed.returncode == 0
        assert diagnostic == ""
        assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "changed"
    else:
        assert completed.returncode == 1
        assert diagnostic.startswith("[sandbox: file access denied under read-only mode]\n")
        assert "retry this exact command once with sandbox_permissions" in diagnostic
        assert not (tmp_path / "output.txt").exists()
