"""
VNAG 内置本地工具包。

`LocalManager` 会自动发现并加载本包内不以 `_` 开头的 `*_tools.py` 模块中导出的工具；
`_history.py`、`_image.py`、`_local_search.py`、`_patch.py` 与 `_search.py` 因前缀 `_` 被跳过自动发现，
仅作为包内底层实现辅助或按需显式注册工厂。
"""

from ._history import (
    HISTORY_RECALL_TOOL_NAME,
    create_history_recall_tool,
    register_history_recall_tool,
)

__all__ = [
    "HISTORY_RECALL_TOOL_NAME",
    "create_history_recall_tool",
    "register_history_recall_tool",
]
