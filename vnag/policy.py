"""
文件系统路径安全边界校验、工作区归属判定与四档工具权限纯决策策略。

文本文件与检索共用读取权限，附件读取使用 resolve，命令工作目录沿用检索的路径校验。
"""

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
import copy
import errno
from itertools import pairwise
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Final, Literal, Self

from .constant import ECMASCRIPT_WHITESPACE, WINDOWS_RESERVED_NAMES
from .interaction import active_dispatching_call
from .object import ToolError
from .utility import DEFAULT_HOME_DIR_NAME, get_default_home_dir, resolve_home_dir

FileSandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]
PathMode = Literal["read", "write"]
PermissionMode = Literal["ask", "auto_edits", "read_only", "full_auto"]
PermissionDecision = Literal["allow", "deny", "ask"]

VALID_PERMISSION_MODES: Final[tuple[PermissionMode, ...]] = (
    "auto_edits",
    "ask",
    "read_only",
    "full_auto",
)
WORKSPACE_EDIT_TOOLS: Final[frozenset[str]] = frozenset({"write", "edit", "apply_patch"})

_active_path_policy: ContextVar["PathPolicy | None"] = ContextVar("vnag_active_path_policy", default=None)  # 当前上下文绑定的活跃路径策略


class PathAccessError(PermissionError):
    """文件路径被 PathPolicy 安全策略拒绝。"""

    def __init__(self, path: str, reason: str) -> None:
        """记录被拒绝的原始路径与具体原因。"""
        self.path: str = path
        self.reason: str = reason
        super().__init__(f"路径访问被拒绝 ({path}): {reason}")


class PathPolicy:
    """
    文件系统与本地搜索工具的路径访问边界控制器。

    文本读取和检索默认允许工作区外的普通路径，写入限于工作区和系统临时目录。
    附件读取沿用工作区和显式读取白名单。凭据、运行目录与越界链接始终受保护。
    """

    def __init__(
        self,
        cwd: str | Path,
        *,
        spill_dir: str | Path | None = None,
        home_dir: str | Path | None = None,
        read_allowlist: Sequence[str | Path] = (),
        sandbox_mode: FileSandboxMode = "workspace-write",
        additional_writable_roots: Sequence[str | Path] = (),
    ) -> None:
        """初始化路径安全策略并规范化全部基准目录。"""
        if isinstance(read_allowlist, str | bytes | Path):
            raise TypeError("read_allowlist 必须为路径序列（如 tuple/list），不能直接传入单个字符串或路径")

        if sandbox_mode not in ("read-only", "workspace-write", "danger-full-access"):
            raise ValueError(f"不支持的文件沙箱模式: {sandbox_mode}")
        if isinstance(additional_writable_roots, str | bytes | Path):
            raise TypeError("additional_writable_roots 必须为路径序列")
        self._sandbox_mode: FileSandboxMode = sandbox_mode
        self.additional_writable_roots: Final[tuple[Path, ...]] = _deduplicate_roots(
            [_writable_root(root) for root in additional_writable_roots]
        )
        self.cwd: Final[Path] = _coerce_dir_input(cwd, "cwd")
        self._spill_dir: Path | None = _coerce_dir_input(spill_dir, "spill_dir") if spill_dir is not None else None
        self.default_home_dir: Final[Path] = _canonicalize_path(get_default_home_dir())  # 用户默认 ~/.vnag 目录，始终受保护
        self.home_dir: Final[Path | None] = _coerce_dir_input(home_dir, "home_dir") if home_dir is not None else None  # 引擎显式指定的隔离运行目录
        self.read_allowlist: Final[tuple[Path, ...]] = tuple(
            _coerce_dir_input(item, "read_allowlist 元素") for item in read_allowlist
        )

        # 始终保护用户 ~/.vnag、工作区局部 .vnag 与显式引擎 home_dir
        denied_candidates: list[Path] = [self.default_home_dir, _canonicalize_path(self.cwd / DEFAULT_HOME_DIR_NAME)]
        if self.home_dir is not None:
            denied_candidates.append(self.home_dir)
        self._denied_roots: tuple[Path, ...] = _deduplicate_roots(denied_candidates)

        _check_spill_dir(self._spill_dir, self._denied_roots)  # 防止 spill_dir 覆盖受保护根目录导致白名单越权

    @property
    def sandbox_mode(self) -> FileSandboxMode:
        """当前文本写入范围。"""
        return self._sandbox_mode

    def with_file_access(self, mode: Literal["workspace-write", "danger-full-access"]) -> Self:
        """为本次已获授权的文件操作复制策略，保留全部禁用目录和溢写边界。"""
        if mode not in ("workspace-write", "danger-full-access"):
            raise ValueError(f"不支持的写入模式: {mode}")
        derived = copy.copy(self)
        derived._sandbox_mode = mode
        return derived

    @property
    def spill_dir(self) -> Path | None:
        """返回当前会话允许只读访问的 spill 目录；未配置时返回 None。"""
        return self._spill_dir

    @property
    def denied_roots(self) -> tuple[Path, ...]:
        """返回受保护且硬拒绝的运行目录根路径元组。"""
        return self._denied_roots

    def with_spill_dir(self, spill_dir: str | Path | None) -> Self:
        """返回绑定指定会话只读 spill_dir 的策略副本；与现值相同时直接复用。"""
        resolved_spill: Path | None = _coerce_dir_input(spill_dir, "spill_dir") if spill_dir is not None else None
        _check_spill_dir(resolved_spill, self._denied_roots)
        if resolved_spill == self._spill_dir:
            return self

        derived: Self = copy.copy(self)
        derived._spill_dir = resolved_spill
        # 子会话卸载父会话的私有目录后，普通文件读取也不能访问该目录。
        if self._spill_dir is not None and resolved_spill is None:
            return derived.with_denied_root(self._spill_dir)
        return derived

    def with_denied_root(self, root: str | Path) -> Self:
        """返回额外硬拒绝指定运行目录的策略；已覆盖时直接复用当前实例。"""
        extra: Path = _coerce_dir_input(root, "denied_root")
        _check_spill_dir(self._spill_dir, (extra,))
        if any(_is_within(extra, existing) for existing in self._denied_roots):
            return self

        derived: Self = copy.copy(self)
        derived._denied_roots = _deduplicate_roots((*self._denied_roots, extra))
        return derived

    def resolve(self, path: str | Path, mode: PathMode = "read") -> Path:
        """校验并解析目标路径；命中安全红线、非法类型或越界时抛出 PathAccessError。"""
        if mode not in ("read", "write"):
            raise ValueError(f"不支持的路径访问模式: {mode!r}")
        if not isinstance(path, str | Path):
            raise PathAccessError(repr(path), f"路径必须为 str 或 Path，实际为 {type(path).__name__}")

        raw: str = str(path)
        if not raw.strip(ECMASCRIPT_WHITESPACE):
            raise PathAccessError(raw, "路径不能为空")
        _validate_raw_path(raw)

        # 1. 展开 ~ 并将相对路径锚定到 cwd，再通过 realpath 解析符号链接与 junction
        try:
            expanded: Path = Path(raw).expanduser()
        except RuntimeError as exc:
            raise PathAccessError(raw, f"无法展开用户路径: {exc}") from exc

        candidate: Path = expanded if expanded.is_absolute() else self.cwd / expanded
        resolved: Path = _canonicalize_path(candidate)

        self._check_protected(candidate, resolved, mode)
        if mode == "write" and (_contains_git_hooks(candidate) or _contains_git_hooks(resolved)):
            raise PathAccessError(raw, "禁止写入 .git/hooks 目录")

        if mode == "read" and self._spill_dir and _is_within(resolved, self._spill_dir):
            return resolved

        # 其它工具只允许访问工作区和显式只读白名单。
        if mode == "write":
            if _is_within(resolved, self.cwd):
                return resolved
            raise PathAccessError(raw, f"写入路径越界：目标 {resolved} 不在允许的工作区 {self.cwd} 内")

        if _is_within(resolved, self.cwd) or any(_is_within(resolved, root) for root in self.read_allowlist):
            return resolved
        raise PathAccessError(raw, f"读取路径越界：目标 {resolved} 不在允许的工作区或只读白名单内")

    def _check_protected(self, candidate: Path, resolved: Path, mode: PathMode) -> None:
        """解析前后都校验凭据名称，运行目录只开放当前会话的只读溢写文件。"""
        if _contains_connect_credential(candidate) or _contains_connect_credential(resolved):
            raise PathAccessError(str(candidate), "禁止访问凭据配置文件 connect_*.json")
        if self._spill_dir and _is_within(resolved, self._spill_dir):
            if mode == "read":
                return
            raise PathAccessError(str(candidate), "会话 spill 目录仅允许只读访问，禁止写入")
        for root in self._denied_roots:
            if _is_within(resolved, root):
                raise PathAccessError(str(candidate), f"禁止访问运行目录 {root}")

    def file_path(self, path: str | Path) -> Path:
        """以会话目录为基准展开文本工具路径，保留符号链接拼写供补丁诊断使用。"""
        if not isinstance(path, str | Path) or not str(path).strip(ECMASCRIPT_WHITESPACE):
            raise PathAccessError(str(path), "file_path must be a non-empty string")
        if "\x00" in str(path):
            raise PathAccessError(str(path), "file_path must not contain null bytes")
        if os.name == "nt":
            _validate_raw_path(str(path))
        candidate = Path(path)
        if candidate.parts and candidate.parts[0] == "~":
            candidate = candidate.expanduser()
        return self.cwd / candidate

    def _check_file_target(self, path: str | Path, candidate: Path, resolved: Path, mode: PathMode) -> None:
        """文本与检索都可显式访问外部路径，但不能借工作区内的链接越界。"""
        self._check_protected(candidate, resolved, mode)
        if _escapes_workspace(candidate, resolved, self.cwd):
            raise PathAccessError(str(path), "禁止通过越界符号链接或 junction 访问工作区外文件")

    def resolve_search(self, path: str | Path) -> Path:
        """只校验检索权限，保留字面量 ~，让检索进程报告不存在或不可遍历的路径。"""
        candidate = self.file_path(self.cwd / path)
        resolved = _canonicalize_path(candidate)
        self._check_file_target(path, candidate, resolved, "read")
        return resolved

    def resolve_file(self, path: str | Path, mode: PathMode) -> Path:
        """解析文本文件的实际路径。写入时按本次沙箱模式检查物理目录。"""
        if mode not in ("read", "write"):
            raise ValueError(f"不支持的路径访问模式: {mode!r}")
        candidate = self.file_path(path)
        resolved = _resolve_file_target(candidate)
        self._check_file_target(path, candidate, resolved, mode)
        if mode == "read" or self.sandbox_mode == "danger-full-access":
            return resolved
        if self.sandbox_mode == "workspace-write":
            roots = (self.cwd, *self.additional_writable_roots, *_temporary_roots())
            if any(_is_within(resolved, root) for root in roots):
                return resolved
        raise PathAccessError(
            str(path),
            f"[sandbox: file access denied under {self.sandbox_mode} mode]\n"
            "[sandbox: escalation available — retry this exact operation once with sandbox_permissions "
            "(the narrowest wider mode that suffices) + justification; the approval prompt asks the user]",
        )

    def is_allowed(self, path: str | Path, mode: PathMode = "read") -> bool:
        """判断路径是否被当前策略放行；被拒绝时返回 False，非法 mode 仍抛出 ValueError。"""
        try:
            self.resolve(path, mode)
        except PathAccessError:
            return False
        return True


def validate_path_policy(policy: PathPolicy | None, *, name: str = "path_policy") -> PathPolicy | None:
    """校验可选 PathPolicy 实例，非法类型立即抛出 TypeError。"""
    if policy is not None and not isinstance(policy, PathPolicy):
        raise TypeError(f"{name} 必须为 PathPolicy 实例，实际为 {type(policy).__name__}")
    return policy


def get_active_path_policy() -> PathPolicy | None:
    """返回当前上下文显式绑定的 PathPolicy；未绑定时返回 None。"""
    return _active_path_policy.get()


@contextmanager
def use_path_policy(policy: PathPolicy | None) -> Iterator[None]:
    """在当前调用上下文临时绑定 PathPolicy，退出时自动恢复。"""
    validate_path_policy(policy, name="policy")
    token: Token[PathPolicy | None] = _active_path_policy.set(policy)
    try:
        yield
    finally:
        _active_path_policy.reset(token)


def resolve_tool_policy(
    arguments: dict[str, Any], values: dict[str, Any], *,
    subject: Literal["operation", "command"] = "operation", strict_pair: bool = False,
) -> PathPolicy:
    """普通放行与单次提权分离，嵌套调用不能借用外层的审批。"""
    policy = resolve_path_policy()
    mode = values.pop("sandbox_permissions", None)
    justification = values.pop("justification", None)
    if mode is None:
        if justification is not None and (strict_pair or justification.strip(ECMASCRIPT_WHITESPACE)):
            raise ToolError("invalid escalation: justification is only valid together with sandbox_permissions")
        return policy

    if not strict_pair and mode == policy.sandbox_mode:
        return policy
    if justification is None:
        raise ToolError("invalid escalation: sandbox_permissions requires a justification")
    if not justification.strip(ECMASCRIPT_WHITESPACE):
        raise ToolError("invalid justification: expected a non-empty sentence")
    if mode == policy.sandbox_mode or policy.sandbox_mode == "danger-full-access":
        return policy

    dispatch = active_dispatching_call.get()
    if not dispatch or dispatch[0].arguments is not arguments or not (approve := dispatch[1].approve_file_escalation):
        raise ToolError(f'sandbox escalation to "{mode}" requires approval, but no approval service is composed')
    approved = approve(dispatch[0].model_copy(deep=True))
    if not isinstance(approved, bool):
        raise ToolError("unreachable variant in EscalationOutcome")
    if not approved:
        raise ToolError(
            f'the user rejected escalating this {subject} to "{mode}"; '
            "it stays denied, so stop and explain instead of working around it"
        )
    return policy.with_file_access(mode)


def resolve_path_policy(policy: PathPolicy | None = None) -> PathPolicy:
    """解析当前生效的 PathPolicy（显式传入 > 上下文绑定 > 锚定 Path.cwd() 的默认策略）。"""
    validated: PathPolicy | None = validate_path_policy(policy, name="policy")
    if validated is not None:
        return validated

    active: PathPolicy | None = _active_path_policy.get()
    if active is not None:
        return active

    return PathPolicy(cwd=Path.cwd(), home_dir=resolve_home_dir())


def ensure_regular_file(
    target: Path,
    display_path: str,
    *,
    missing_hint: str = "",
    operation: str = "",
) -> os.stat_result:
    """检查已获准访问的路径是否指向普通文件，返回打开前的文件状态。"""
    try:
        file_stat: os.stat_result = target.stat()
    except FileNotFoundError as exc:
        if operation == "edit":
            raise ToolError(
                f'cannot edit "{display_path}": file changed since it was read — re-read the file, then retry'
            ) from exc
        if operation:
            raise ToolError(f'cannot {operation} "{display_path}": not found') from exc
        raise ToolError(f'文件不存在: "{display_path}"{missing_hint}') from exc
    except OSError as exc:
        if operation and exc.errno == errno.ELOOP:
            raise ToolError(f'cannot {operation} "{display_path}": symbolic link loop') from exc
        raise ToolError(f'无法访问文件 "{display_path}": {exc}') from exc

    if operation and not stat.S_ISREG(file_stat.st_mode):
        raise ToolError(f'cannot {operation} "{display_path}": not a regular file')
    if stat.S_ISDIR(file_stat.st_mode):
        raise ToolError(f'路径 "{display_path}" 是目录而非文件。')

    if not stat.S_ISREG(file_stat.st_mode):
        raise ToolError(f'路径 "{display_path}" 不是普通文件。')

    return file_stat


def is_same_directory(left: str | Path, right: str | Path) -> bool:
    """规范化符号链接与路径大小写后比较两个目录是否指向同一物理路径。"""
    left_str: str = os.fspath(left)
    right_str: str = os.fspath(right)
    if not left_str or not right_str:
        return False

    with suppress(OSError, ValueError):
        return (
            os.path.normcase(os.path.realpath(left_str))
            == os.path.normcase(os.path.realpath(right_str))
        )
    return left_str == right_str


def matches_workspace_policy(policy: PathPolicy | None, expected_cwd: str | Path) -> bool:
    """判断给定 PathPolicy 是否已绑定且其物理工作区目录与预期目录一致。"""
    if policy is None:
        return False
    return is_same_directory(policy.cwd, expected_cwd)


def evaluate_tool_permission(
    mode: PermissionMode,
    *,
    is_read_only: bool,
    is_workspace_edit: bool,
    workspace_matched: bool = True,
    tool_name: str = "",
    approved_tools: Collection[str] = (),
    denied_tools: Collection[str] = (),
) -> PermissionDecision:
    """
    按四档权限模式评估单次工具调用的纯决策结果。

    判定优先级：
    1. `ask_user` 或只读工具直接放行（`"allow"`）；
    2. `read_only` 模式拒绝其余写/执行工具（`"deny"`）；
    3. 会话级永久拒绝优先于一切自动放行（`"deny"`）；
    4. `full_auto`、会话级永久允许，或 `auto_edits` 且命中已绑定同工作区 `PathPolicy` 的编辑工具放行；
    5. 其余工具回落人工审批（`"ask"`）。
    """
    if tool_name == "ask_user" or is_read_only:
        return "allow"
    if mode == "read_only":
        return "deny"
    if tool_name and tool_name in denied_tools:
        return "deny"
    if mode == "full_auto" or (tool_name and tool_name in approved_tools):
        return "allow"
    if mode == "auto_edits" and is_workspace_edit and workspace_matched:
        return "allow"
    return "ask"


def _strip_win32_prefix(path_str: str) -> str:
    """去除 Windows API 返回的长路径前缀（仅用于内部规范化，不放行外部输入）。"""
    if sys.platform == "win32" and path_str.startswith("\\\\?\\"):
        body: str = path_str[4:]
        return "\\\\" + body[4:] if body.upper().startswith("UNC\\") else body
    return path_str


def _resolve_file_target(candidate: Path) -> Path:
    """用最深的现有父目录拼接缺失段。末级悬空链接由写入直接替换。"""
    ancestor = candidate
    while True:
        try:
            resolved = ancestor.resolve(strict=True)
            break
        except FileNotFoundError:
            if ancestor.name in ("", ".."):  # 根目录没有文件名，不能继续回溯。
                raise PathAccessError(str(candidate), f'cannot resolve "{candidate}": parent traversal crosses a missing directory') from None
            ancestor = ancestor.parent
        except NotADirectoryError as exc:
            raise PathAccessError(str(candidate), f'cannot resolve "{candidate}": a parent path segment is not a directory') from exc
        except OSError as exc:
            if exc.errno != errno.ELOOP:
                raise
            raise ToolError(f'cannot resolve "{candidate}": symbolic link loop') from exc

    if ancestor == candidate:
        return resolved
    if not resolved.is_dir():
        raise PathAccessError(str(candidate), f'cannot resolve "{candidate}": a parent path segment is not a directory')
    return resolved / candidate.relative_to(ancestor)


def _escapes_workspace(candidate: Path, resolved: Path, cwd: Path) -> bool:
    """允许直接指定外部文件，但不能用工作区内的链接跳出边界。"""
    if _is_within(resolved, cwd) and not candidate.is_symlink():
        return False

    # 不能先用 abspath 折叠 “链接/..”，它可能并不指向链接所在目录。
    for segment in (candidate, *candidate.parents):
        if segment == cwd:
            break
        if not (segment.is_symlink() or segment.is_junction()):
            continue
        if _is_within(segment.parent.resolve(), cwd) and not _is_within(segment.resolve(), cwd):
            return True
    return False


def _writable_root(root: str | Path) -> Path:
    """额外写入授权必须明确指向已存在的绝对物理目录。"""
    path = Path(root)
    if not path.is_absolute() or not path.is_dir() or path.resolve() != path:
        raise ValueError(f"额外写入目录必须是已存在的绝对物理路径: {path}")
    return path


def _temporary_roots() -> tuple[Path, ...]:
    platform_temp = Path(tempfile.gettempdir()).resolve()
    if os.name == "nt" or platform_temp == Path("/tmp"):
        return (platform_temp,)
    return platform_temp, Path("/tmp").resolve()


def _canonicalize_path(path: Path) -> Path:
    """解析路径为规范绝对路径，支持穿透符号链接、Windows junction 及尚未创建的后缀。"""
    return Path(_strip_win32_prefix(os.path.realpath(str(path), strict=False)))


def _coerce_dir_input(value: str | Path, label: str) -> Path:
    """校验构造期目录入参为 str 或 Path 并规范化为绝对路径。"""
    if not isinstance(value, str | Path):
        raise TypeError(f"{label} 必须为 str 或 Path，实际为 {type(value).__name__}")
    return _canonicalize_path(Path(value).expanduser())


def _normcase_path(path: Path) -> Path:
    """按当前平台路径大小写约定归一化路径用于归属判定。"""
    return Path(os.path.normcase(str(path)))


def _is_within(target: Path, root: Path) -> bool:
    """判断规范化后的目标路径是否等于 root 或位于 root 目录之下。"""
    return _normcase_path(target).is_relative_to(_normcase_path(root))


def _deduplicate_roots(roots: Sequence[Path]) -> tuple[Path, ...]:
    """按平台路径大小写约定保序去重根目录集合。"""
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        key: Path = _normcase_path(root)
        if key not in seen:
            seen.add(key)
            deduped.append(root)
    return tuple(deduped)


def _check_spill_dir(spill_dir: Path | None, denied_roots: Sequence[Path]) -> None:
    """确保 spill_dir 不会等于或包含任一受保护运行目录（仅允许作为其内部独立子目录）。"""
    if spill_dir is None:
        return
    for denied_root in denied_roots:
        if _is_within(denied_root, spill_dir):
            raise ValueError(f"spill_dir ({spill_dir}) 不能等于或包含受保护的运行目录 ({denied_root})")


def _contains_connect_credential(path: Path) -> bool:
    """判断路径中任意层级是否包含 connect_*.json 凭据文件。"""
    return any(
        (lowered := part.lower()).startswith("connect_") and lowered.endswith(".json")
        for part in path.parts
    )


def _contains_git_hooks(path: Path) -> bool:
    """判断路径是否指向或位于 .git/hooks 目录之下。"""
    return any(
        parent == ".git" and child == "hooks"
        for parent, child in pairwise(part.lower() for part in path.parts)
    )


def _validate_raw_path(raw: str) -> None:
    """在触碰文件系统前拦截非法字符、UNC（含混合分隔符）、Win32 设备路径、ADS 与保留设备名。"""
    if "\x00" in raw:
        raise PathAccessError(raw, "路径不能包含 NUL 字节")

    # 统一分隔符后检查 UNC（拦截 \\server、//server、\/server、/\server）与设备/NT 命名空间前缀
    slash_normalized: str = raw.replace("\\", "/")
    if slash_normalized.startswith(("//", "/??/")):
        raise PathAccessError(raw, "禁止访问 UNC 共享路径或系统设备路径")

    # 拒绝 Windows 驱动器相对路径（如 C:foo.txt）与 NTFS 备用数据流（file.txt:stream）
    rest: str = slash_normalized
    if len(slash_normalized) >= 2 and slash_normalized[0].isalpha() and slash_normalized[1] == ":":
        if len(slash_normalized) == 2 or slash_normalized[2] != "/":
            raise PathAccessError(raw, "禁止使用模糊的驱动器相对路径")
        rest = slash_normalized[2:]

    if ":" in rest:
        raise PathAccessError(raw, "路径包含非法冒号或 NTFS 备用数据流语法")

    # 逐段拒绝 Windows 系统保留设备名（覆盖带扩展名、尾随空格如 "NUL .txt" 及平台保留名）
    for segment in rest.split("/"):
        if not segment or segment in (".", ".."):
            continue
        stem: str = segment.split(".", 1)[0].rstrip(" .").upper()
        if stem in WINDOWS_RESERVED_NAMES:
            raise PathAccessError(raw, f"禁止访问系统保留设备名: {segment}")
        if sys.platform == "win32" and os.path.isreserved(segment):
            raise PathAccessError(raw, f"禁止访问系统保留路径名: {segment}")
