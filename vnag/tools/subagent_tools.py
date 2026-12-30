"""兼容旧导入路径与 LocalManager 自动发现锚点，核心委派运行时实现见 vnag.subagent。"""


# list_models 保持在 delegate 之前显式导入，确保 LocalManager 按模块定义顺序注册内置工具。
from ..subagent import (
    DEFAULT_MAX_SUBAGENT_DEPTH as DEFAULT_MAX_SUBAGENT_DEPTH,
    DELEGATE_TOOL_NAME as DELEGATE_TOOL_NAME,
    FATAL_WARNING_CODES as FATAL_WARNING_CODES,
    LIST_MODELS_TOOL_NAME as LIST_MODELS_TOOL_NAME,
    MAX_ACTIVE_SUBAGENTS as MAX_ACTIVE_SUBAGENTS,
    TASK_TOOLS as TASK_TOOLS,
    ChildStreamResult as ChildStreamResult,
    SubagentContext as SubagentContext,
    ToolDirectory as ToolDirectory,
    get_active_subagent_context as get_active_subagent_context,
    use_subagent_context as use_subagent_context,
    list_models as list_models,
    delegate as delegate,
    collect_child_stream as collect_child_stream,
    commit_task_notice as commit_task_notice,
    is_task_notice as is_task_notice,
    submit_background as submit_background,
    task_notice as task_notice,
    try_submit_background as try_submit_background,
    wait_for_tool_cleanup as wait_for_tool_cleanup,
)
