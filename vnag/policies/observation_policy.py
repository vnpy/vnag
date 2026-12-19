"""无状态文件先读后写观察策略（默认关闭，需显式注册启用）。"""

import os
from pathlib import Path
from typing import Any, Final

from ..constant import ErrorCode
from ..object import ToolResultBlock
from ..path_policy import PathAccessError, PathMode, PathPolicy, resolve_path_policy
from ..policy import BasePolicy, ToolCallContext, ToolNext
from ..tool import ToolError
from ..tools.file_tools import PatchOperation, parse_patch

_OBSERVATION_STATE_KEY: Final[str] = "_policy_observation"


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path))


def _get_observed_map(ctx: ToolCallContext) -> dict[str, tuple[int, int] | None]:
    raw: object = ctx.agent.state.get(_OBSERVATION_STATE_KEY)
    if isinstance(raw, dict):
        return raw
    created: dict[str, tuple[int, int] | None] = {}
    ctx.agent.state[_OBSERVATION_STATE_KEY] = created
    return created


def _try_resolve(
    policy: PathPolicy,
    raw_path: Any,
    mode: PathMode,
) -> Path | None:
    """尽力按策略解析路径；入参非法或越界时返回 None，交由下游工具报规范错误。"""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        return policy.resolve(raw_path, mode)
    except PathAccessError:
        return None


def _check_fresh_observation(
    observed: dict[str, tuple[int, int] | None],
    resolved: Path,
    verb: str,
) -> str | None:
    """校验目标文件已在本会话读取且磁盘版本未发生外部漂移。"""
    key: str = _path_key(resolved)
    display: str = str(resolved)
    if key not in observed:
        return (
            f'cannot {verb} "{display}": file has not been read — '
            "read the file, then retry"
        )

    prior: tuple[int, int] | None = observed[key]
    if prior is None:
        return (
            f'cannot {verb} "{display}": file was previously absent — '
            "read the file, then retry"
        )

    if not resolved.is_file():
        return (
            f'cannot {verb} "{display}": file no longer exists — '
            "re-read the file, then retry"
        )

    try:
        st = resolved.stat()
    except OSError as exc:
        return f'cannot {verb} "{display}": stat failed ({exc})'

    if (st.st_mtime_ns, st.st_size) != prior:
        return (
            f'cannot {verb} "{display}": file changed since last read — '
            "re-read the file, then retry"
        )
    return None


class ObservationPolicy(BasePolicy):
    """
    先读后写/编辑文件版本观察守卫策略（默认不启用）。

    按会话隔离记录 read/write/edit/apply_patch 观测到的文件 (mtime_ns, size)；
    对已存在文件的覆盖写、edit 或 apply_patch 修改/删除强制要求先读且未漂移，
    允许无先读创建全新文件。
    """

    name: str = "observation"
    order: int = 20

    def __init__(
        self,
        *,
        path_policy: PathPolicy | None = None,
        home_dir: Path | None = None,
    ) -> None:
        """可选绑定自定义 PathPolicy 或引擎运行目录用于路径规范化。"""
        self._path_policy: PathPolicy | None = path_policy
        self._home_dir: Path | None = home_dir

    async def on_tool_call(
        self,
        ctx: ToolCallContext,
        call_next: ToolNext,
    ) -> ToolResultBlock:
        """写改工具前校验先读状态，读写成功后刷新会话观测版本。"""
        if ctx.name not in ("read", "write", "edit", "apply_patch"):
            return await call_next(ctx)

        observed: dict[str, tuple[int, int] | None] = _get_observed_map(ctx)
        policy: PathPolicy = resolve_path_policy(
            ctx.agent, override=self._path_policy, home_dir=self._home_dir
        )

        # 1. 写改前门禁检查（路径越界或参数缺失留给下游工具返回规范错误）
        denial: str | None = self._precheck(ctx, observed, policy)
        if denial is not None:
            return ToolResultBlock(
                call_id=ctx.call_id,
                name=ctx.name,
                content=f"Error: {denial}",
                is_error=True,
                error_code=ErrorCode.PERMISSION_DENIED,
            )

        # 2. 执行下游工具并基于返回元数据更新会话观测版本
        result: ToolResultBlock = await call_next(ctx)
        self._record_outcome(ctx, result, observed, policy)
        return result

    def _precheck(
        self,
        ctx: ToolCallContext,
        observed: dict[str, tuple[int, int] | None],
        policy: PathPolicy,
    ) -> str | None:
        if ctx.name in ("edit", "write"):
            resolved: Path | None = _try_resolve(
                policy, ctx.arguments.get("file_path"), "write"
            )
            if resolved is None:
                return None
            # 允许直接创建尚不存在的新文件；edit 或覆盖既有文件须先读取
            if ctx.name == "write" and not resolved.is_file():
                return None
            return _check_fresh_observation(observed, resolved, ctx.name)

        if ctx.name == "apply_patch":
            raw_patch: Any = ctx.arguments.get("input")
            if not isinstance(raw_patch, str) or not raw_patch.strip():
                return None
            try:
                ops: list[PatchOperation] = parse_patch(raw_patch)
            except ToolError:
                return None

            for op in ops:
                src: Path | None = _try_resolve(policy, op.path, "write")
                if src is None:
                    return None
                if op.kind in ("update", "delete") or (
                    op.kind == "add" and src.is_file()
                ):
                    err: str | None = _check_fresh_observation(observed, src, op.kind)
                    if err is not None:
                        return err

                if op.move_to is not None:
                    dest: Path | None = _try_resolve(policy, op.move_to, "write")
                    if dest is None:
                        return None
                    if dest.is_file() and dest != src:
                        err = _check_fresh_observation(observed, dest, "move")
                        if err is not None:
                            return err
        return None

    def _record_outcome(
        self,
        ctx: ToolCallContext,
        result: ToolResultBlock,
        observed: dict[str, tuple[int, int] | None],
        policy: PathPolicy,
    ) -> None:
        if result.is_error:
            # read 确认文件不存在时记录 absent 状态，避免误判为已存在
            if ctx.name == "read":
                resolved: Path | None = _try_resolve(
                    policy, ctx.arguments.get("file_path"), "read"
                )
                if resolved is not None and not resolved.exists():
                    observed[_path_key(resolved)] = None
            return

        if ctx.name in ("read", "write", "edit"):
            path_val: Any = result.meta.get("path")
            mtime_val: Any = result.meta.get("mtime_ns")
            size_val: Any = result.meta.get("size")
            if (
                isinstance(path_val, str)
                and isinstance(mtime_val, int)
                and isinstance(size_val, int)
            ):
                observed[_path_key(Path(path_val))] = (mtime_val, size_val)
            return

        if ctx.name == "apply_patch":
            states: Any = result.meta.get("file_states")
            if isinstance(states, dict):
                for path_str, state_val in states.items():
                    if not isinstance(path_str, str):
                        continue
                    if state_val is None:
                        observed[_path_key(Path(path_str))] = None
                    elif (
                        isinstance(state_val, dict)
                        and isinstance(state_val.get("mtime_ns"), int)
                        and isinstance(state_val.get("size"), int)
                    ):
                        observed[_path_key(Path(path_str))] = (
                            state_val["mtime_ns"],
                            state_val["size"],
                        )
