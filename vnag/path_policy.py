"""文件系统路径安全边界校验与会话级路径策略解析。"""

import os
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Final, Literal

from .policy import AgentContext
from .utility import get_default_home_dir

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


class PathAccessError(PermissionError):
    """文件路径被 PathPolicy 安全策略拒绝。"""

    def __init__(self, path: str, reason: str) -> None:
        """记录被拒绝的原始路径与具体原因。"""
        self.path: str = path
        self.reason: str = reason
        super().__init__(f"路径访问被拒绝 ({path}): {reason}")


def _strip_win32_extended_prefix(path_str: str) -> str:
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
    return Path(_strip_win32_extended_prefix(resolved_str))


def _normcase_path(path: Path) -> Path:
    """按当前平台路径大小写约定归一化路径用于归属判定。"""
    return Path(os.path.normcase(str(path)))


def _is_within(target: Path, root: Path) -> bool:
    """判断规范化后的目标路径是否等于 root 或位于 root 目录之下。"""
    return _normcase_path(target).is_relative_to(_normcase_path(root))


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

    # 统一分隔符后检查 UNC（拦截 \\server、//server、\/server、/\server）与 Win32 设备前缀
    slash_normalized: str = raw.replace("\\", "/")
    if slash_normalized.startswith("//") or raw.startswith("\\??\\"):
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
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PathAccessError(raw, f"禁止访问系统保留设备名: {segment}")
        if sys.platform == "win32" and os.path.isreserved(segment):
            raise PathAccessError(raw, f"禁止访问系统保留路径名: {segment}")


class PathPolicy:
    """
    文件系统与搜索工具的路径访问边界控制器。

    基于 realpath 解析强制校验路径归属：写入严格限定在 cwd，读取限定在 cwd、
    显式读取白名单以及当前会话只读 spill_dir；对用户运行目录、凭据文件、
    越界链接、设备路径与 .git/hooks 写入执行硬拒绝。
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
        self.cwd: Final[Path] = _canonicalize_path(Path(cwd).expanduser())
        self.spill_dir: Final[Path | None] = (
            _canonicalize_path(Path(spill_dir).expanduser())
            if spill_dir is not None
            else None
        )
        self.default_home_dir: Final[Path] = _canonicalize_path(get_default_home_dir())
        self.home_dir: Final[Path | None] = (
            _canonicalize_path(Path(home_dir).expanduser())
            if home_dir is not None
            else None
        )
        self.read_allowlist: Final[tuple[Path, ...]] = tuple(
            _canonicalize_path(Path(p).expanduser()) for p in read_allowlist
        )

        denied: list[Path] = [self.default_home_dir]
        if self.home_dir is not None and _normcase_path(
            self.home_dir
        ) != _normcase_path(self.default_home_dir):
            denied.append(self.home_dir)
        self._denied_roots: Final[tuple[Path, ...]] = tuple(denied)

    @property
    def denied_roots(self) -> tuple[Path, ...]:
        """返回受保护且硬拒绝的运行目录根路径元组。"""
        return self._denied_roots

    def resolve(self, path: str | Path, mode: PathMode = "read") -> Path:
        """校验并解析目标路径；命中安全红线或越界时抛出 PathAccessError。"""
        raw: str = str(path)
        _validate_raw_path(raw)

        # 1. 展开 ~ 并将相对路径锚定到 cwd，再通过 realpath 解析符号链接与 junction
        expanded: Path = Path(raw).expanduser()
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
        if self.spill_dir is not None and _is_within(resolved, self.spill_dir):
            if mode == "read":
                return resolved
            raise PathAccessError(raw, "会话 spill 目录仅允许只读访问，禁止写入")

        # 5. 硬拒绝 ~/.vnag 与当前引擎 home_dir（不受显式白名单覆盖）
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
        """无异常判断路径是否被当前策略放行。"""
        try:
            self.resolve(path, mode)
        except PathAccessError:
            return False
        return True


def resolve_path_policy(
    agent: AgentContext,
    *,
    override: PathPolicy | None = None,
    home_dir: Path | None = None,
) -> PathPolicy:
    """获取当前会话生效的 PathPolicy（优先显式覆盖，其次会话状态，否则按 cwd/spill_dir 构造）。"""
    if override is not None:
        return override

    cached: object = agent.state.get("path_policy")
    if isinstance(cached, PathPolicy):
        return cached

    effective_home: Path | None = home_dir
    if effective_home is None:
        state_home: object = agent.state.get("home_dir")
        if isinstance(state_home, Path):
            effective_home = state_home

    return PathPolicy(
        cwd=agent.cwd,
        spill_dir=agent.spill_dir,
        home_dir=effective_home,
    )
