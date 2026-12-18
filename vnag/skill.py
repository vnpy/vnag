"""两级技能发现、解析与按需加载管理器。"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .object import ToolSchema

_logger: logging.Logger = logging.getLogger(__name__)

_FRONTMATTER_RE: re.Pattern[str] = re.compile(
    r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$",
    re.DOTALL,
)
_DIR_PATH_RE: re.Pattern[str] = re.compile(
    r"(python\s+|`)((?:scripts|examples|templates|reference)/[^\s`)]+)"
)
_DOC_REF_RE: re.Pattern[str] = re.compile(
    r"\b(see|read|refer to|check)(\s+)([a-zA-Z0-9_.-]+\.(?:md|txt|json|yaml|yml))([.,;\s]|$)",
    re.IGNORECASE,
)
_MARKDOWN_LINK_RE: re.Pattern[str] = re.compile(
    r"(?:\b(Read|See|Check|Refer to|Load|View)(\s+))?"
    r"\[(`?[^`\]]+`?)\]"
    r"\(((?:\./)?[^)]+\.(?:md|txt|json|yaml|yml|js|py|html))\)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Skill:
    """单个技能的元数据与重写后的正文定义。"""

    name: str
    description: str
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    skill_dir: Path = field(default_factory=Path)

    def to_prompt(self) -> str:
        """格式化为 Level 2 完整技能操作指南文本。"""
        return (
            f"# Skill: {self.name}\n\n"
            f"{self.description}\n\n"
            f"Directory: {self.skill_dir}\n\n"
            f"---\n\n{self.content}"
        )


class SkillManager:
    """技能发现与加载管理器；同名技能按目录先后由后者覆盖前者。"""

    TOOL_NAME: str = "skill"

    def __init__(self, search_dirs: Sequence[Path] = ()) -> None:
        """记录技能搜索目录列表，不立即扫描磁盘。"""
        self._search_dirs: tuple[Path, ...] = tuple(search_dirs)
        self._skills: dict[str, Skill] = {}

    def load_skills(
        self,
        search_dirs: Sequence[Path] | None = None,
    ) -> list[Skill]:
        """按确定路径顺序扫描目录中的 SKILL.md 并刷新技能缓存。"""
        targets: Sequence[Path] = (
            self._search_dirs if search_dirs is None else search_dirs
        )
        loaded: dict[str, Skill] = {}

        # 按目录先后顺序覆盖同名技能，目录内按排序路径保证扫描结果确定
        for directory in targets:
            if not directory.is_dir():
                continue
            for skill_file in sorted(directory.rglob("SKILL.md")):
                skill: Skill | None = self._parse_skill_file(skill_file)
                if skill is not None:
                    loaded[skill.name] = skill

        self._skills = loaded
        return [loaded[name] for name in sorted(loaded)]

    def get_skill(self, name: str) -> Skill | None:
        """按精确名称获取已加载的 Skill 对象。"""
        return self._skills.get(name)

    def list_skills(self) -> list[str]:
        """按字典序返回全部已加载技能名称。"""
        return sorted(self._skills)

    def get_skill_catalog(self) -> str:
        """生成 Level 1 技能目录文本供 <runtime-context> 动态注入；无技能时返回空串。"""
        if not self._skills:
            return ""

        lines: list[str] = [
            "Available skills (call `skill` tool with exact `name` when relevant):",
        ]
        for name in sorted(self._skills):
            skill: Skill = self._skills[name]
            lines.append(f"- `{skill.name}`: {skill.description}")

        return "\n".join(lines)

    def get_tool_schema(self) -> ToolSchema | None:
        """返回 `skill` 工具的 Schema；无可用技能时返回 None。"""
        if not self._skills:
            return None

        return ToolSchema(
            name=self.TOOL_NAME,
            description=(
                "Load the full instructions for a named skill from the available skills list."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact name of the skill to load.",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        )

    def execute_tool(self, name: str) -> str:
        """按名称执行 skill 工具并返回完整 Level 2 技能正文；不存在时抛出含候选列表的 KeyError。"""
        skill: Skill | None = self._skills.get(name)
        if skill is None:
            available: str = ", ".join(self.list_skills()) or "(none)"
            raise KeyError(f"Skill [{name}] 不存在，可用技能: {available}")
        return skill.to_prompt()

    def _parse_skill_file(self, path: Path) -> Skill | None:
        # 延迟导入 PyYAML 并使用 utf-8-sig 兼容带 BOM 的技能文件
        import yaml

        try:
            text: str = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            _logger.warning("读取技能文件失败 [%s]: %s", path, exc)
            return None

        # 提取并解析 YAML frontmatter 头部与正文
        match: re.Match[str] | None = _FRONTMATTER_RE.match(text)
        if match is None:
            _logger.warning("技能文件缺少 YAML frontmatter: %s", path)
            return None

        frontmatter_text: str = match.group(1)
        body: str = match.group(2).strip()

        try:
            raw_meta: Any = yaml.safe_load(frontmatter_text)
        except yaml.YAMLError as exc:
            _logger.warning("技能文件 YAML 解析失败 [%s]: %s", path, exc)
            return None

        # 校验必填元数据字段
        if not isinstance(raw_meta, dict):
            _logger.warning("技能文件 frontmatter 必须为键值映射: %s", path)
            return None

        raw_name: Any = raw_meta.get("name")
        raw_desc: Any = raw_meta.get("description")
        if (
            not isinstance(raw_name, str)
            or not raw_name.strip()
            or not isinstance(raw_desc, str)
            or not raw_desc.strip()
        ):
            _logger.warning("技能文件缺少非空 name 或 description: %s", path)
            return None

        extra_meta: Any = raw_meta.get("metadata", {})
        metadata: dict[str, Any] = extra_meta if isinstance(extra_meta, dict) else {}

        # 将正文中技能目录内实际存在的相对文件引用重写为绝对路径
        skill_dir: Path = path.parent.resolve()
        rewritten_body: str = _rewrite_skill_paths(body, skill_dir)
        return Skill(
            name=raw_name.strip(),
            description=raw_desc.strip(),
            content=rewritten_body,
            metadata=dict(metadata),
            skill_dir=skill_dir,
        )


def _resolve_inside_skill_dir(skill_dir: Path, rel_path: str) -> Path | None:
    """将相对路径解析为 skill_dir 内部存在的普通文件，拒绝绝对路径与目录穿越。"""
    candidate_rel = Path(rel_path)
    if candidate_rel.is_absolute() or candidate_rel.drive or candidate_rel.root:
        return None

    # 解析符号链接后强制校验目标位于技能目录内部且为普通文件
    target: Path = (skill_dir / candidate_rel).resolve()
    if not target.is_relative_to(skill_dir) or not target.is_file():
        return None
    return target


def _rewrite_skill_paths(content: str, skill_dir: Path) -> str:
    """将技能正文中位于技能目录内且实际存在的相对文件引用重写为绝对路径与 read 指引。"""

    def _replace_dir_path(match: re.Match[str]) -> str:
        prefix: str = match.group(1)
        rel_path: str = match.group(2)
        target: Path | None = _resolve_inside_skill_dir(skill_dir, rel_path)
        return f"{prefix}{target}" if target is not None else match.group(0)

    def _replace_doc_ref(match: re.Match[str]) -> str:
        verb: str = match.group(1)
        whitespace: str = match.group(2)
        filename: str = match.group(3)
        suffix: str = match.group(4)
        target: Path | None = _resolve_inside_skill_dir(skill_dir, filename)
        if target is not None:
            return f"{verb}{whitespace}`{target}` (use read to access){suffix}"
        return match.group(0)

    def _replace_markdown_link(match: re.Match[str]) -> str:
        verb: str = match.group(1) or ""
        whitespace: str = match.group(2) or ""
        link_text: str = match.group(3)
        clean_path: str = match.group(4).removeprefix("./")
        target: Path | None = _resolve_inside_skill_dir(skill_dir, clean_path)
        if target is not None:
            return f"{verb}{whitespace}[{link_text}](`{target}`) (use read to access)"
        return match.group(0)

    result: str = _DIR_PATH_RE.sub(_replace_dir_path, content)
    result = _DOC_REF_RE.sub(_replace_doc_ref, result)
    result = _MARKDOWN_LINK_RE.sub(_replace_markdown_link, result)
    return result
