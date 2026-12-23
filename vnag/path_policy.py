"""文件系统路径安全边界校验与上下文路径策略解析。"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
import copy
from itertools import pairwise
import os
from pathlib import Path
import sys
from typing import Final, Literal, Self

from .utility import DEFAULT_HOME_DIR_NAME, get_default_home_dir, resolve_home_dir

PathMode = Literal["read", "write"]

_WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "CON",
        "CONIN$",
        "CONOUT$",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_active_path_policy: ContextVar["PathPolicy | None"] = ContextVar(
    "vnag_active_path_policy",
    default=None,
)


class PathAccessError(PermissionError):
    """文件路径被 PathPolicy 安全策略拒绝。"""

    def __init__(self, path: str, reason: str) -> None:
        """记录被拒绝的原始路径与具体原因。"""
        self.path: str = path
        self.reason: str = reason
        super().__init__(f"路径访问被拒绝 ({path}): {reason}")


def _strip_win32_prefix(path_str: str) -> str:
    """去除 Windows API 返回的长路径前缀（仅用于内部规范化，不放行外部输入）。"""
    if sys.platform == "win32" and path_str.startswith("\\\\?\\"):
        body: str = path_str[4:]
        if body.upper().startswith("UNC\\"):
            return "\\\\" + body[4:]
        return body
    return path_str


def _canonicalize_path(path: Path) -> Path:
    """解析路径为规范绝对路径，支持穿透符号链接、Windows junction 及尚未创建的后缀。"""
    resolved_str: str = os.path.realpath(str(path), strict=False)
    return Path(_strip_win32_prefix(resolved_str))


def _coerce_dir_input(value: str | Path, label: str) -> Path:
    """校验构造期目录入参为 str 或 Path 并规范化为绝对路径。"""
    if not isinstance(value, (str, Path)):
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


def _check_spill_dir(
    spill_dir: Path | None,
    denied_roots: Sequence[Path],
) -> None:
    """确保 spill_dir 不会等于或包含任一受保护运行目录（仅允许作为其内部独立子目录）。"""
    if spill_dir is None:
        return
    for denied_root in denied_roots:
        if _is_within(denied_root, spill_dir):
            raise ValueError(
                f"spill_dir ({spill_dir}) 不能等于或包含受保护的运行目录 ({denied_root})"
            )


def _contains_connect_credential(path: Path) -> bool:
    """判断路径中任意层级是否包含 connect_*.json 凭据文件。"""
    return any(
        part.lower().startswith("connect_") and part.lower().endswith(".json")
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
    if not raw or not raw.strip():
        raise PathAccessError(raw, "路径不能为空")

    if "\x00" in raw:
        raise PathAccessError(raw, "路径不能包含 NUL 字节")

    # 统一分隔符后检查 UNC（拦截 \\server、//server、\/server、/\server）与设备/NT 命名空间前缀
    slash_normalized: str = raw.replace("\\", "/")
    if slash_normalized.startswith("//") or slash_normalized.startswith("/??/"):
        raise PathAccessError(raw, "禁止访问 UNC 共享路径或系统设备路径")

    # 拒绝 Windows 驱动器相对路径（如 C:foo.txt）与 NTFS 备用数据流（file.txt:stream）
    rest: str = slash_normalized
    if (
        len(slash_normalized) >= 2
        and slash_normalized[0].isalpha()
        and slash_normalized[1] == ":"
    ):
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
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PathAccessError(raw, f"禁止访问系统保留设备名: {segment}")
        if sys.platform == "win32" and os.path.isreserved(segment):
            raise PathAccessError(raw, f"禁止访问系统保留路径名: {segment}")


class PathPolicy:
    """
    文件系统与本地搜索工具的路径访问边界控制器。

    基于 realpath 解析强制校验路径归属：写入严格限定在 cwd，读取限定在 cwd、
    显式读取白名单以及当前会话只读 spill_dir；对用户与工作区 `.vnag` 运行目录、
    引擎 home_dir、connect_*.json 凭据文件、越界符号链接与 Windows junction、
    UNC/设备路径、NTFS ADS 以及 .git/hooks 写入执行硬拒绝。
    """

    def __init__(
        self,
        cwd: str | Path,
        *,
        spill_dir: str | Path | None = None,
        home_dir: str | Path | None = None,
        read_allowlist: Sequence[str | Path] = (),
    ) -> None:
        """初始化路径安全策略并规范化全部基准目录。"""
        if isinstance(read_allowlist, (str, bytes, Path)):
            raise TypeError(
                "read_allowlist 必须为路径序列（如 tuple/list），不能直接传入单个字符串或路径"
            )

        self.cwd: Final[Path] = _coerce_dir_input(cwd, "cwd")
        self._spill_dir: Path | None = (
            _coerce_dir_input(spill_dir, "spill_dir")
            if spill_dir is not None
            else None
        )
        self.default_home_dir: Final[Path] = _canonicalize_path(get_default_home_dir())
        self.home_dir: Final[Path | None] = (
            _coerce_dir_input(home_dir, "home_dir")
            if home_dir is not None
            else None
        )
        self.read_allowlist: Final[tuple[Path, ...]] = tuple(
            _coerce_dir_input(item, "read_allowlist 元素") for item in read_allowlist
        )

        # 始终保护用户 ~/.vnag、工作区局部 .vnag 与显式引擎 home_dir
        denied_candidates: list[Path] = [
            self.default_home_dir,
            _canonicalize_path(self.cwd / DEFAULT_HOME_DIR_NAME),
        ]
        if self.home_dir is not None:
            denied_candidates.append(self.home_dir)
        self._denied_roots: tuple[Path, ...] = _deduplicate_roots(denied_candidates)

        _check_spill_dir(self._spill_dir, self._denied_roots)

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
        resolved_spill: Path | None = (
            _coerce_dir_input(spill_dir, "spill_dir")
            if spill_dir is not None
            else None
        )
        _check_spill_dir(resolved_spill, self._denied_roots)
        if resolved_spill == self._spill_dir:
            return self

        derived: Self = copy.copy(self)
        derived._spill_dir = resolved_spill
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

        if not isinstance(path, (str, Path)):
            raise PathAccessError(
                repr(path),
                f"路径必须为 str 或 Path，实际为 {type(path).__name__}",
            )

        raw: str = str(path)
        _validate_raw_path(raw)

        # 1. 展开 ~ 并将相对路径锚定到 cwd，再通过 realpath 解析符号链接与 junction
        try:
            expanded: Path = Path(raw).expanduser()
        except RuntimeError as exc:
            raise PathAccessError(raw, f"无法展开用户路径: {exc}") from exc

        candidate: Path = expanded if expanded.is_absolute() else self.cwd / expanded
        resolved: Path = _canonicalize_path(candidate)

        # 2. 硬拒绝任意位置的 connect_*.json 凭据文件（解析前后均检查）
        if _contains_connect_credential(candidate) or _contains_connect_credential(
            resolved
        ):
            raise PathAccessError(raw, "禁止访问凭据配置文件 connect_*.json")

        # 3. 写入模式下硬拒绝 .git/hooks
        if mode == "write" and (
            _contains_git_hooks(candidate) or _contains_git_hooks(resolved)
        ):
            raise PathAccessError(raw, "禁止写入 .git/hooks 目录")

        # 4. 当前会话 spill_dir 为运行目录内唯一允许只读访问的白名单，严禁写入
        if self._spill_dir is not None and _is_within(resolved, self._spill_dir):
            if mode == "read":
                return resolved
            raise PathAccessError(raw, "会话 spill 目录仅允许只读访问，禁止写入")

        # 5. 硬拒绝 ~/.vnag、工作区 .vnag 与当前引擎 home_dir（不受显式白名单覆盖）
        for denied_root in self._denied_roots:
            if _is_within(resolved, denied_root):
                raise PathAccessError(raw, f"禁止访问运行目录 {denied_root}")

        # 6. 校验是否落在 cwd（或读取模式的显式白名单）内
        if mode == "write":
            if _is_within(resolved, self.cwd):
                return resolved
            raise PathAccessError(
                raw,
                f"写入路径越界：目标 {resolved} 不在允许的工作区 {self.cwd} 内",
            )

        if _is_within(resolved, self.cwd) or any(
            _is_within(resolved, root) for root in self.read_allowlist
        ):
            return resolved
        raise PathAccessError(
            raw,
            f"读取路径越界：目标 {resolved} 不在允许的工作区或只读白名单内",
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


def resolve_path_policy(policy: PathPolicy | None = None) -> PathPolicy:
    """解析当前生效的 PathPolicy（显式传入 > 上下文绑定 > 锚定 Path.cwd() 的默认策略）。"""
    validated: PathPolicy | None = validate_path_policy(policy, name="policy")
    if validated is not None:
        return validated

    active: PathPolicy | None = _active_path_policy.get()
    if active is not None:
        return active

    return PathPolicy(cwd=Path.cwd(), home_dir=resolve_home_dir())
