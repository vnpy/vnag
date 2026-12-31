"""把文件版本限制在当前会话实际送给模型的工具结果内。"""


from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .interaction import active_dispatching_call, active_tool_context
from .local import LocalTool
from .object import Request, ToolCall, ToolOutput, ToolResult, ToolSchema


@dataclass(slots=True)
class FileAccess:
    """同一步的各次调用只读同一份基线，各自记录本次结果。"""

    baseline: Mapping[Path, str]
    changes: dict[Path, str | None] = field(default_factory=dict)


def observed_version(path: Path) -> str | None:
    """只接受本步开始前已有的版本，不临时读取磁盘补齐。"""
    context = active_tool_context.get()
    if context is None or context.files is None:
        return None
    return context.files.baseline.get(path)


def record_file_versions(versions: dict[Path, str | None]) -> None:
    """按规范路径记录读取或发布的版本，删除或不可确认的路径用 None 失效。"""
    context = active_tool_context.get()
    if context is not None and context.files is not None:
        context.files.changes.update(versions)


def attach_file_versions(call: ToolCall, result: ToolResult, original: str | None) -> None:
    """只绑定本次派发的原始调用。失败或溢写后的回执仅使相关路径失效。"""
    dispatch = active_dispatching_call.get()
    if dispatch is None or dispatch[0] is not call:
        return
    _, agent, files = dispatch
    if files.changes:
        versions = files.changes if original == result.content else dict.fromkeys(files.changes)
        result.record_file_versions(agent.id, versions)


def visible_versions(request: Request, session_id: str) -> dict[Path, str]:
    """按实际请求顺序合并可信回执，摘要和剪枝掉的正文不能提供版本。"""
    if not any(tool.name in {"edit", "apply_patch"} for tool in request.tool_schemas):
        return {}

    versions: dict[Path, str] = {}
    for message in request.messages:
        for result in message.tool_results:
            for path, version in result.file_versions(session_id):
                if version is None:
                    versions.pop(path, None)
                else:
                    versions[path] = version
    return versions


class FileTool(LocalTool):
    """内置文件工具只在会话直接派发时接收本步的文件版本。"""


class EditTool(FileTool):
    """显式版本和独立调用沿用原函数，只有会话中省略版本才走观察校验。"""

    def __init__(self, function: Callable[..., str], observed_edit: Callable[..., str]) -> None:
        """按两个入口的参数分别建立校验器，避免把显式 null 当成省略。"""
        super().__init__(function)
        self._observed = LocalTool(observed_edit, name=self.name)

    def session_schema(self) -> ToolSchema:
        """仅放宽模型调用的编辑参数，保留 Python 函数和独立引擎的校验。"""
        schema = self.get_schema()
        schema.parameters["required"].remove("expected_version")
        return schema

    def execute(self, arguments: dict[str, Any]) -> str | ToolOutput:
        """仅在本次会话派发中允许省略版本，路径和基线统一在写锁内核对。"""
        context = active_tool_context.get()
        if (
            context is not None and context.files is not None and context.local_tool is self
            and isinstance(arguments, dict) and "expected_version" not in arguments
        ):
            return self._observed.execute(arguments)
        return super().execute(arguments)
