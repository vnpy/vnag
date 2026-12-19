"""内置标准工具集合导出与统一装配入口。"""

from collections.abc import Callable
from pathlib import Path

from ..job import JobManager
from ..path_policy import PathPolicy
from ..policy import AgentContext
from ..skill import SkillManager
from ..tool import LocalTool
from .file_tools import create_file_tools
from .search_tools import create_search_tools
from .shell_tools import create_shell_tools
from .web_tools import (
    HttpxWebFetchProvider,
    WebFetchProvider,
    WebFetchResult,
    WebSearchProvider,
    WebSearchResult,
    WebSearchSource,
    create_web_tools,
)
from .workflow_tools import create_workflow_tools


def create_builtin_tools(
    *,
    path_policy: PathPolicy | None = None,
    home_dir: Path | None = None,
    jobs: JobManager | None = None,
    skills: SkillManager | None = None,
    search_provider: WebSearchProvider | None = None,
    fetch_provider: WebFetchProvider | None = None,
    on_todo_write: Callable[[AgentContext, list[dict[str, str]]], None] | None = None,
    include_edit: bool = True,
    include_apply_patch: bool = True,
    platform: str | None = None,
    allow_parallel_in_progress: bool = True,
) -> list[LocalTool]:
    """按统一配置装配全部内置文件、搜索、Shell、网络与工作流工具。"""
    tools: list[LocalTool] = []
    tools.extend(
        create_file_tools(
            include_edit=include_edit,
            include_apply_patch=include_apply_patch,
            path_policy=path_policy,
            home_dir=home_dir,
        )
    )
    tools.extend(
        create_search_tools(
            path_policy=path_policy,
            home_dir=home_dir,
        )
    )
    tools.extend(
        create_shell_tools(
            jobs=jobs,
            path_policy=path_policy,
            home_dir=home_dir,
            platform=platform,
        )
    )
    tools.extend(
        create_web_tools(
            search_provider=search_provider,
            fetch_provider=fetch_provider,
        )
    )
    tools.extend(
        create_workflow_tools(
            skills=skills,
            on_todo_write=on_todo_write,
            allow_parallel_in_progress=allow_parallel_in_progress,
        )
    )
    return tools


__all__ = [
    "create_builtin_tools",
    "create_file_tools",
    "create_search_tools",
    "create_shell_tools",
    "create_web_tools",
    "create_workflow_tools",
    "HttpxWebFetchProvider",
    "WebFetchProvider",
    "WebFetchResult",
    "WebSearchProvider",
    "WebSearchResult",
    "WebSearchSource",
]
