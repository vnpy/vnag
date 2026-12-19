"""内置工具共享的轻量入参校验辅助。"""

from collections.abc import Mapping
from typing import Any, overload

from ..constant import ErrorCode
from ..tool import ToolError


def require_str(
    args: Mapping[str, Any],
    key: str,
    *,
    allow_empty: bool = False,
    allow_whitespace: bool = False,
    label: str | None = None,
) -> str:
    """校验必填字符串参数，不满足时抛出 INVALID_TOOL_ARGUMENTS。"""
    name: str = label or key
    value: Any = args.get(key)
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string", code=ErrorCode.INVALID_TOOL_ARGUMENTS)
    if not allow_empty:
        if allow_whitespace:
            if len(value) == 0:
                raise ToolError(
                    f"{name} must be a non-empty string",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                )
        elif not value.strip():
            raise ToolError(
                f"{name} must be a non-empty string",
                code=ErrorCode.INVALID_TOOL_ARGUMENTS,
            )
    return value


@overload
def optional_str(
    args: Mapping[str, Any],
    key: str,
    *,
    default: str,
    allow_empty: bool = False,
    label: str | None = None,
) -> str: ...


@overload
def optional_str(
    args: Mapping[str, Any],
    key: str,
    *,
    default: None = None,
    allow_empty: bool = False,
    label: str | None = None,
) -> str | None: ...


def optional_str(
    args: Mapping[str, Any],
    key: str,
    *,
    default: str | None = None,
    allow_empty: bool = False,
    label: str | None = None,
) -> str | None:
    """校验可选字符串参数，缺省或为 None 时返回 default。"""
    name: str = label or key
    value: Any = args.get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string", code=ErrorCode.INVALID_TOOL_ARGUMENTS)
    if not allow_empty and not value.strip():
        raise ToolError(
            f"{name} must be a non-empty string when given",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    return value


def optional_bool(
    args: Mapping[str, Any],
    key: str,
    *,
    default: bool = False,
    label: str | None = None,
) -> bool:
    """校验可选布尔参数，拒绝非 bool 类型输入。"""
    name: str = label or key
    value: Any = args.get(key, default)
    if not isinstance(value, bool):
        raise ToolError(
            f"{name} must be a boolean",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    return value


def optional_positive_int(
    args: Mapping[str, Any],
    key: str,
    *,
    default: int,
) -> int:
    """校验可选正整数参数（兼容 JSON 整数浮点表示，拒绝布尔值与小数）。"""
    value: Any = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolError(
            f"{key} must be a positive integer",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    if isinstance(value, float) and not value.is_integer():
        raise ToolError(
            f"{key} must be a positive integer",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    result: int = int(value)
    if result < 1:
        raise ToolError(f"{key} must be >= 1", code=ErrorCode.INVALID_TOOL_ARGUMENTS)
    return result


def optional_ms(
    args: Mapping[str, Any],
    key: str,
    *,
    default_ms: int,
    max_ms: int,
) -> int:
    """校验可选正毫秒超时参数并钳制在 max_ms 上限内。"""
    value: Any = args.get(key)
    if value is None:
        return default_ms
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ToolError(
            f"{key} must be a positive number",
            code=ErrorCode.INVALID_TOOL_ARGUMENTS,
        )
    return min(int(value), max_ms)
