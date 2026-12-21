"""VNAG 内置工具包与场景化预设导出。"""

from .presets import (
    CODING_CORE_TOOLS,
    CODING_EXEC_TOOLS,
    CODING_SYSTEM_PROMPT,
    IMAGE_READ_TOOL,
    build_coding_profile,
    build_coding_prompt,
    build_runtime_context,
)

__all__ = [
    "CODING_CORE_TOOLS",
    "CODING_EXEC_TOOLS",
    "CODING_SYSTEM_PROMPT",
    "IMAGE_READ_TOOL",
    "build_coding_profile",
    "build_coding_prompt",
    "build_runtime_context",
]
