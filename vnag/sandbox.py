"""为本地 Shell 子进程选择系统文件沙箱，并识别沙箱诊断。"""


from collections.abc import Callable
from contextlib import suppress
import ctypes
from functools import cache
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .object import ToolError
    from .policy import PathPolicy

_BWRAP_PROFILE: Final[tuple[str, ...]] = (
    "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-pid", "--proc", "/proc", "--die-with-parent",
)
_LANDLOCK_PREFIX: Final[str] = "landlock-run: "
_LANDLOCK_PARTIAL: Final[str] = _LANDLOCK_PREFIX + "partial enforcement (older Landlock ABI)"
_LANDLOCK_FAILURE_EXIT: Final[int] = 125
_WINDOWS_RUNNER_NAME: Final[str] = "@deepseek-ai/dsh-sandbox-windows-acl"
_WINDOWS_RUNNER_VERSION: Final[str] = "0.4.0-rc.1"
_WINDOWS_RUNNER_PREFIX: Final[str] = "windows-acl-run: "
_WINDOWS_RUNNER_FAILURE_EXIT: Final[int] = 127
_ESCALATION_HINT: Final[str] = (
    "[sandbox: escalation available — retry this exact command once with sandbox_permissions "
    "(the narrowest wider mode that suffices) + justification; the approval prompt asks the user]"
)


def wrap_command(argv: list[str], policy: "PathPolicy") -> list[str]:
    """根据文件权限模式包装子进程参数。受限模式在无可用后端时拒绝执行。"""
    if policy.sandbox_mode == "danger-full-access":
        return argv

    if sys.platform == "linux":
        return _linux_command(argv, policy)

    if sys.platform == "darwin" and os.access("/usr/bin/sandbox-exec", os.X_OK):
        return _seatbelt_command(argv, policy)

    if sys.platform == "win32":
        return _windows_command(argv, policy)

    raise _sandbox_unavailable(policy.sandbox_mode)


def sandbox_diagnostic(stderr: str, returncode: int, policy: "PathPolicy") -> str:
    """识别受限进程的拒绝和执行器故障，用统一的回执交给 Shell 工具。"""
    mode = policy.sandbox_mode
    if mode == "danger-full-access" or returncode <= 0:
        return ""

    failure_prefix, denial_signatures = _diagnostic_signatures(returncode)
    if failure_prefix:
        for line in stderr.splitlines():
            lowered = line.lower()
            if lowered != _LANDLOCK_PARTIAL.lower() and failure_prefix in lowered:
                raise _sandbox_unavailable(mode, detail=line)

    lowered = stderr.lower()
    if any(signature in lowered for signature in denial_signatures):
        return f"[sandbox: file access denied under {mode} mode]\n{_ESCALATION_HINT}"
    return ""


def _diagnostic_signatures(returncode: int) -> tuple[str, tuple[str, ...]]:
    if sys.platform == "darwin":
        return "sandbox-exec: ", ("operation not permitted",)

    if sys.platform == "win32":
        failure = _WINDOWS_RUNNER_PREFIX if returncode == _WINDOWS_RUNNER_FAILURE_EXIT else ""
        return failure, ("access is denied", "access to the path", "permission denied", "operation not permitted")

    runner = _linux_runner()
    if runner and runner[0] == sys.executable:
        failure = _LANDLOCK_PREFIX if returncode == _LANDLOCK_FAILURE_EXIT else ""
        return failure, ("permission denied",)

    return "bwrap: ", ("read-only file system",)


def _sandbox_unavailable(mode: str, *, detail: str = "") -> "ToolError":
    """在调用进程中报告后端故障，启动器只依赖标准库。"""
    from .object import ToolError

    message = (
        f'sandbox mode "{mode}" is requested but no sandbox backend is usable on this host; '
        "refusing to run the command unconfined. Install bubblewrap or run a Landlock-enforcing "
        "kernel (Linux), ensure sandbox-exec is usable (macOS), or ensure the ACL "
        "restricted-token runner can start (Windows) — otherwise switch the consumer to danger-full-access."
    )
    return ToolError(f"{message} Runner failure: {detail}" if detail else message)


def _writable_roots(policy: "PathPolicy") -> tuple[Path, ...]:
    if policy.sandbox_mode != "workspace-write":
        return ()

    roots = (policy.cwd, *policy.additional_writable_roots)
    for root in roots:
        if root.resolve() != root or not root.is_dir():
            from .object import ToolError

            raise ToolError(f'sandbox writable root "{root}" must be an existing canonical directory')
    return tuple(dict.fromkeys(roots))


def _linux_command(argv: list[str], policy: "PathPolicy") -> list[str]:
    runner = _linux_runner()
    if not runner:
        raise _sandbox_unavailable(policy.sandbox_mode)

    roots = _writable_roots(policy)
    if runner[0] == sys.executable:
        grants = ["/dev/null"]
        if roots:
            grants.extend(dict.fromkeys(["/tmp", *map(str, roots)]))
        return [*runner, *grants, "--", *argv]

    arguments = [*runner, *_BWRAP_PROFILE]
    if roots:
        arguments.extend(("--tmpfs", "/tmp"))
        for root in roots:
            arguments.extend(("--bind", str(root), str(root)))
    return [*arguments, "--", *argv]


def _seatbelt_command(argv: list[str], policy: "PathPolicy") -> list[str]:
    forms = ["(version 1)", "(allow default)", "(deny file-write*)", '(allow file-write* (literal "/dev/null"))']
    if roots := _writable_roots(policy):
        granted = dict.fromkeys([*roots, Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve()])
        paths: list[str] = []
        for root in granted:
            escaped = str(root).replace("\\", "\\\\").replace('"', '\\"')
            paths.append(f'(subpath "{escaped}")')
        forms.append(f"(allow file-write* {' '.join(paths)})")
    return ["/usr/bin/sandbox-exec", "-p", " ".join(forms), *argv]


def _windows_command(argv: list[str], policy: "PathPolicy") -> list[str]:
    """使用预先安装的 ACL 启动器，由它为这次命令建立和回收临时授权。"""
    prefix = Path(sys.prefix).resolve()
    writable = (policy.cwd, *policy.additional_writable_roots)
    if any(prefix.is_relative_to(root) for root in writable):
        raise _sandbox_unavailable(policy.sandbox_mode, detail="the Python environment is inside a writable workspace")

    package = Path("node_modules") / _WINDOWS_RUNNER_NAME
    manifest = _trusted_file(prefix, package / "package.json", writable)
    runner = _trusted_file(prefix, package / "lib" / "runner.js", writable)
    if manifest is None or runner is None or not _valid_windows_manifest(manifest):
        raise _sandbox_unavailable(
            policy.sandbox_mode, detail=f"install {_WINDOWS_RUNNER_NAME}@{_WINDOWS_RUNNER_VERSION} under the Python environment",
        )

    node = _trusted_file(prefix, Path("node.exe"), writable)
    if node is None and (program_files := _windows_program_files()) is not None:
        node = _trusted_file(program_files, Path("nodejs/node.exe"), writable)
    if node is None:
        raise _sandbox_unavailable(policy.sandbox_mode, detail="Node.js was not found in the Python environment or Program Files")

    return [
        str(node), str(runner), "--workspace", str(policy.cwd), "--temp", tempfile.gettempdir(),
        "--mode", policy.sandbox_mode, "--", *argv,
    ]


def _trusted_file(root: Path, relative: Path, writable: tuple[Path, ...]) -> Path | None:
    with suppress(OSError):
        path = (root / relative).resolve(strict=True)
        if path.is_relative_to(root) and path.is_file() and not any(path.is_relative_to(item) for item in writable):
            return path
    return None


def _valid_windows_manifest(path: Path) -> bool:
    with suppress(OSError, ValueError):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return (
            isinstance(manifest, dict)
            and manifest.get("name") == _WINDOWS_RUNNER_NAME
            and manifest.get("version") == _WINDOWS_RUNNER_VERSION
        )
    return False


def _windows_program_files() -> Path | None:
    """从系统注册表读取安装位置，不以调用目录或 PATH 查找 Node.js。"""
    if sys.platform != "win32":
        return None

    import winreg

    with suppress(OSError), winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion",
        access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
    ) as key:
        value, _ = winreg.QueryValueEx(key, "ProgramFilesDir")
        if isinstance(value, str) and Path(value).is_absolute():
            return Path(value).resolve()
    return None


@cache
def _linux_runner() -> tuple[str, ...]:
    """真正在短生命周期进程启用沙箱，不能仅凭程序存在或内核版本。"""
    bwrap = shutil.which("bwrap", path=os.defpath)
    if bwrap is not None and _probe([bwrap, *_BWRAP_PROFILE, "--", "/bin/true"]):
        return (bwrap,)

    # 启动器以独立解释器限制自己，避免多线程宿主使用 preexec_fn，也不加载工作目录模块。
    landlock = (sys.executable, "-I", "-S", str(Path(__file__).resolve()))
    if _probe([*landlock, "--", "/bin/true"]):
        return landlock
    return ()


def _probe(argv: list[str]) -> bool:
    with suppress(OSError, subprocess.TimeoutExpired):
        completed = subprocess.run(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=5, check=False,
        )
        return completed.returncode == 0
    return False


# Linux Landlock UAPI。本启动器仅支持有本地 Bash 对照后端的 64 位架构。
_CREATE_RULESET: Final[int] = 444
_ADD_RULE: Final[int] = 445
_RESTRICT_SELF: Final[int] = 446
_QUERY_ABI: Final[int] = 1
_PATH_BENEATH: Final[int] = 1
_PR_SET_NO_NEW_PRIVS: Final[int] = 38
_LATEST_FILE_ABI: Final[int] = 5
_READ_ACCESS: Final[int] = (1 << 0) | (1 << 2) | (1 << 3)
_FILE_ACCESS: Final[int] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14) | (1 << 15)
if sys.platform == "linux":
    _LANDLOCK_OPEN_FLAGS: Final[int] = os.O_PATH | os.O_CLOEXEC
else:
    _LANDLOCK_OPEN_FLAGS: Final[int] = 0


class _LandlockRule(ctypes.Structure):
    """与内核 landlock_path_beneath_attr 的 packed 布局一致。"""

    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _checked_syscall(call: Callable[..., int], *args: object) -> int:
    result = call(*args)
    if result < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


def _handle_access(abi: int) -> int:
    # ABI 2 开始管制跨目录引用，ABI 3 管制截断，ABI 5 管制设备 ioctl。
    # ABI 4 的新增访问位属于网络字段，文件规则只处理第一组文件位。
    bits = 13 + int(abi >= 2) + int(abi >= 3) + int(abi >= _LATEST_FILE_ABI)
    return (1 << bits) - 1


def _grant(
    syscall: Callable[..., int], ruleset_fd: int, path: str, access: int,
) -> None:
    # 规则依据打开的文件描述符绑定物理路径，子进程继承的是规则而非路径字符串。
    fd = os.open(path, _LANDLOCK_OPEN_FLAGS)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            access &= _FILE_ACCESS
        rule = _LandlockRule(access, fd)
        _checked_syscall(syscall, _ADD_RULE, ruleset_fd, _PATH_BENEATH, ctypes.byref(rule), 0)
    finally:
        os.close(fd)


def _restrict_landlock(writable_paths: list[str]) -> int:
    """安装文件 allow-list 并返回内核实际支持的 Landlock ABI。"""
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"} or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError("unsupported Landlock architecture")

    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    abi = _checked_syscall(syscall, _CREATE_RULESET, None, ctypes.c_size_t(0), _QUERY_ABI)
    if abi < 1:
        raise OSError("landlock is not enforced by this kernel")

    access = _handle_access(abi)
    ruleset = ctypes.c_uint64(access)
    ruleset_fd = _checked_syscall(syscall, _CREATE_RULESET, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    try:
        _grant(syscall, ruleset_fd, "/", _READ_ACCESS)
        for path in writable_paths:
            _grant(syscall, ruleset_fd, path, access)
        _checked_syscall(libc.prctl, _PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        _checked_syscall(syscall, _RESTRICT_SELF, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)
    return abi


def _landlock_launcher(arguments: list[str]) -> int:
    """在独立进程设置 Landlock 后替换为用户命令，设置失败则在 exec 前退出。"""
    try:
        separator = arguments.index("--")
        command = arguments[separator + 1:]
        if not command:
            raise ValueError("missing command")

        if _restrict_landlock(arguments[:separator]) < _LATEST_FILE_ABI:
            print(_LANDLOCK_PARTIAL, file=sys.stderr, flush=True)
        os.execvp(command[0], command)
    except (OSError, ValueError) as exc:
        print(f"{_LANDLOCK_PREFIX}{exc}", file=sys.stderr)
        return _LANDLOCK_FAILURE_EXIT


if __name__ == "__main__":
    raise SystemExit(_landlock_launcher(sys.argv[1:]))
