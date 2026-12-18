"""静态系统提示词组装器与动态 <runtime-context> 渲染器。"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field

from .constant import PermissionMode, Role
from .object import Message, TextBlock

ORDER_ROLE: int = 10
ORDER_GUIDELINES: int = 20
ORDER_TOOL_GUIDANCE: int = 30
ORDER_PROJECT_INSTRUCTIONS: int = 40
MAX_PROJECT_INSTRUCTIONS_BYTES: int = 65_536


@dataclass(frozen=True)
class PromptSection:
    """单个静态系统提示词分段（按 order 升序、name 字典序确定排列）。"""

    name: str
    content: str
    order: int = 100


class RuntimeContext(BaseModel):
    """易变运行时上下文事实快照，供独立 user-role <runtime-context> 渲染。"""

    cwd: str
    os_name: str
    shell: str
    permission_mode: PermissionMode = PermissionMode.WORKSPACE_WRITE
    skill_catalog: str = ""
    extra: dict[str, str] = Field(default_factory=dict)


def load_project_instructions(
    cwd: Path,
    *,
    filename: str = "AGENTS.md",
    max_bytes: int = MAX_PROJECT_INSTRUCTIONS_BYTES,
) -> str | None:
    """读取工作区项目指令文件（默认 AGENTS.md），超过字节上限时按 UTF-8 边界安全截断。"""
    if max_bytes <= 0:
        raise ValueError("max_bytes 必须大于 0")

    target: Path = cwd / filename
    if not target.is_file():
        return None

    # 仅读取 max_bytes + 1 字节，避免为截断而将超大文件全量读入内存
    with target.open("rb") as f:
        raw: bytes = f.read(max_bytes + 1)

    if not raw.strip():
        return None

    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace").strip()

    # 超出预算时按 UTF-8 字符边界安全截断，且保证结果总字节数不突破 max_bytes
    notice: str = f"\n\n[Truncated: {filename} exceeded {max_bytes} bytes limit]"
    notice_bytes: bytes = notice.encode("utf-8")
    if max_bytes < len(notice_bytes):
        return raw[:max_bytes].decode("utf-8", errors="ignore")

    body_budget: int = max_bytes - len(notice_bytes)
    truncated_body: str = raw[:body_budget].decode("utf-8", errors="ignore").rstrip()
    return f"{truncated_body}{notice}"


class PromptBuilder:
    """按 (order, name) 确定性组装冻结静态 System Head 的构建器。"""

    def __init__(self) -> None:
        """初始化空的静态分段表。"""
        self._sections: dict[str, PromptSection] = {}

    def add_section(
        self,
        name: str,
        content: str,
        *,
        order: int = 100,
    ) -> Self:
        """注册或替换命名静态提示词分段；空白内容将被忽略并移除已有同名分段。"""
        if not name.strip():
            raise ValueError("PromptSection 名称不能为空")

        cleaned: str = content.strip()
        if not cleaned:
            self._sections.pop(name, None)
            return self

        self._sections[name] = PromptSection(name=name, content=cleaned, order=order)
        return self

    def add_tool_guidance(
        self,
        guidance_by_tool: Mapping[str, str],
        *,
        visible_tools: Sequence[str] | None = None,
        order: int = ORDER_TOOL_GUIDANCE,
    ) -> Self:
        """仅将当前可见工具的 guidance 按工具名排序后注入静态 System Head。"""
        # 过滤未暴露给模型的工具指引，避免静态前缀泄露不可用工具说明
        allowed: set[str] | None = (
            set(visible_tools) if visible_tools is not None else None
        )
        lines: list[str] = []

        for tool_name in sorted(guidance_by_tool):
            if allowed is not None and tool_name not in allowed:
                continue
            guide: str = guidance_by_tool[tool_name].strip()
            if guide:
                lines.append(f"### {tool_name}\n{guide}")

        if not lines:
            self._sections.pop("tool_guidance", None)
            return self

        body: str = "## Tool Guidance\n\n" + "\n\n".join(lines)
        return self.add_section("tool_guidance", body, order=order)

    def add_project_instructions(
        self,
        cwd: Path,
        *,
        filename: str = "AGENTS.md",
        max_bytes: int = MAX_PROJECT_INSTRUCTIONS_BYTES,
        order: int = ORDER_PROJECT_INSTRUCTIONS,
    ) -> Self:
        """加载项目 AGENTS.md（上限 64 KiB）并注册为静态分段。"""
        content: str | None = load_project_instructions(
            cwd,
            filename=filename,
            max_bytes=max_bytes,
        )
        if content is None:
            self._sections.pop("project_instructions", None)
            return self

        body: str = f"## Project Instructions ({filename})\n\n{content}"
        return self.add_section("project_instructions", body, order=order)

    def list_sections(self) -> list[PromptSection]:
        """返回按 (order, name) 稳定排序后的全部有效静态分段。"""
        return sorted(
            self._sections.values(),
            key=lambda section: (section.order, section.name),
        )

    def build_system_prompt(self) -> str:
        """拼接全部静态分段并输出冻结系统提示词文本。"""
        return "\n\n".join(section.content for section in self.list_sections())


def render_runtime_context(ctx: RuntimeContext) -> str:
    """将动态运行时事实渲染为确定性的 <runtime-context> XML 块。"""
    # 基础运行时环境事实（固定字段顺序保证摘要稳定）
    lines: list[str] = [
        "<runtime-context>",
        f"cwd: {ctx.cwd}",
        f"os: {ctx.os_name}",
        f"shell: {ctx.shell}",
        f"permission_mode: {ctx.permission_mode.value}",
    ]

    # 附加自定义运行时键值（按键名排序）
    for key in sorted(ctx.extra):
        value: str = ctx.extra[key].strip()
        if value:
            lines.append(f"{key}: {value}")

    # Level 1 技能目录仅注入动态上下文，不污染静态 System Head
    catalog: str = ctx.skill_catalog.strip()
    if catalog:
        lines.append("")
        lines.append("<available-skills>")
        lines.append(catalog)
        lines.append("</available-skills>")

    lines.append("</runtime-context>")
    return "\n".join(lines)


def runtime_context_digest(rendered: str) -> str:
    """计算 <runtime-context> 渲染文本的 SHA-256 摘要，用于变更检测与去重。"""
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def build_runtime_context_message(ctx: RuntimeContext) -> Message:
    """构造独立 user-role 的 <runtime-context> 消息对象。"""
    return Message(
        role=Role.USER,
        blocks=[TextBlock(text=render_runtime_context(ctx))],
    )
