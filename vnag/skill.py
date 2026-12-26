"""
技能数据模型与两级加载管理器。

Level 1 将精简技能目录注入系统提示词，Level 2 由模型按需调用 get_skill 加载完整操作指南。
"""

from collections.abc import Mapping
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import yaml

from .object import ToolError, ToolSchema
from .utility import get_working_dir

# SKILL.md 正文相对路径改写正则（子目录脚本、文档引用与 Markdown 链接）
_SCRIPT_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(python\s+|`)((?:scripts|examples|templates|reference)/[^\s`\)]+)"
)

_DOC_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(see|read|refer to|check)\s+([a-zA-Z0-9_-]+\.(?:md|txt|json|yaml))([.,;\s])", re.IGNORECASE
)

_MARKDOWN_LINK_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:(Read|See|Check|Refer to|Load|View)\s+)?\[(`?[^`\]]+`?)\]\(((?:\./)?[^)]+\.(?:md|txt|json|yaml|js|py|html))\)",
    re.IGNORECASE,
)

_CATALOG_HEADING: Final[str] = "## 可用技能"
_CATALOG_ITEM_PATTERN: Final[re.Pattern[str]] = re.compile(r"^- `([^`]+)`:\s*(.+)$")
_SKILL_TOOL_DESCRIPTION: Final[str] = "加载指定技能的完整操作指南。执行技能任务前必须先调用。"


@dataclass
class Skill:
    """技能数据模型。"""

    name: str
    description: str
    content: str = ""  # 已完成相对路径改写的技能正文
    metadata: dict[str, str] = field(default_factory=dict)
    skill_dir: str = ""  # 技能所在目录绝对路径，供正文脚本与资源定位

    def to_prompt(self) -> str:
        """将技能转换为提示词格式。"""
        return f"# 技能: {self.name}\n\n{self.description}\n\n工作目录: {self.skill_dir}\n\n---\n\n{self.content}"


class SkillManager:
    """技能管理器：负责技能的发现、按需加载与原子刷新。"""

    TOOL_NAME: str = "get_skill"

    def __init__(self, *, skills_dir: Path | None = None) -> None:
        """初始化技能管理器，支持显式指定隔离技能目录。"""
        self._skills_dir: Path | None = skills_dir  # 显式指定隔离目录；为 None 时回退工作区 skills/
        self._skills: dict[str, Skill] = {}  # 整表替换式技能缓存（名称 -> Skill）

    def _scan_skills(self) -> dict[str, Skill]:
        """扫描技能目录并返回全新的技能字典，不直接修改现有缓存。"""
        skills_dir: Path = self._skills_dir if self._skills_dir is not None else get_working_dir() / "skills"
        if not skills_dir.is_dir():
            return {}

        loaded: dict[str, Skill] = {}
        for skill_file in sorted(skills_dir.rglob("SKILL.md")):
            if skill := self._parse_skill_file(skill_file):
                loaded[skill.name] = skill
        return dict(sorted(loaded.items()))

    def load_skills(self) -> None:
        """扫描 skills/ 目录并原子替换已加载技能缓存。"""
        self.reload()

    def reload(self) -> list[str]:
        """显式重新扫描技能目录并原子重建技能缓存，返回刷新后的技能名称列表。"""
        new_skills: dict[str, Skill] = self._scan_skills()
        self._skills = new_skills  # 整表原子替换，避免刷新中途读到半成品缓存
        return list(new_skills.keys())

    def _parse_skill_file(self, path: Path) -> Skill | None:
        """解析 SKILL.md 文件，提取 YAML frontmatter 和正文。"""
        try:
            text: str = path.read_text(encoding="utf-8").lstrip("\ufeff")  # 兼容带 UTF-8 BOM 的 SKILL.md
            match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
            if not match:
                print(f"Skill [{path}] missing YAML frontmatter")
                return None

            try:
                frontmatter: object = yaml.safe_load(match.group(1))
            except yaml.YAMLError as e:
                print(f"Skill [{path}] YAML parse failed: {e}")
                return None

            if not isinstance(frontmatter, dict):
                print(f"Skill [{path}] frontmatter must be a mapping")
                return None

            name, description = frontmatter.get("name"), frontmatter.get("description")
            if not (isinstance(name, str) and name.strip() and isinstance(description, str) and description.strip()):
                print(f"Skill [{path}] missing required fields: name or description")
                return None

            raw_meta: object = frontmatter.get("metadata")
            metadata: dict[str, str] = (
                {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
            )
            skill_dir: Path = path.parent

            return Skill(
                name=name,
                description=description,
                content=self._process_skill_paths(match.group(2).strip(), skill_dir),
                metadata=metadata,
                skill_dir=str(skill_dir),
            )
        except Exception:
            print(f"Skill [{path}] load failed: {traceback.format_exc()}")
            return None

    def _process_skill_paths(self, content: str, skill_dir: Path) -> str:
        """将 SKILL.md 正文中实际存在的相对资源、文档与链接路径改写为绝对路径。"""
        def replace_dir_path(m: re.Match[str]) -> str:
            abs_path: Path = skill_dir / m.group(2)
            return f"{m.group(1)}{abs_path}" if abs_path.exists() else m.group(0)

        def replace_doc_path(m: re.Match[str]) -> str:
            abs_path: Path = skill_dir / m.group(2)
            return f"{m.group(1)}`{abs_path}` (use read to access){m.group(3)}" if abs_path.exists() else m.group(0)

        def replace_markdown_link(m: re.Match[str]) -> str:
            abs_path: Path = skill_dir / m.group(3).removeprefix("./")
            return f"{m.group(1) or ''}[{m.group(2)}](`{abs_path}`) (use read to access)" if abs_path.exists() else m.group(0)

        content = _SCRIPT_PATH_PATTERN.sub(replace_dir_path, content)
        content = _DOC_PATH_PATTERN.sub(replace_doc_path, content)
        return _MARKDOWN_LINK_PATTERN.sub(replace_markdown_link, content)

    def get_skill(self, name: str) -> Skill | None:
        """按名称获取 Skill 对象。"""
        return self._skills.get(name)

    def list_skills(self) -> list[str]:
        """返回所有已加载技能名称列表。"""
        return list(self._skills.keys())

    def get_skill_catalog(self) -> str:
        """生成 Level 1 元数据文本，用于注入 System Prompt。"""
        skills: dict[str, Skill] = self._skills
        if not skills:
            return ""

        lines: list[str] = [
            f"{_CATALOG_HEADING}\n",
            "你拥有以下专业技能，可在需要时通过 get_skill 工具加载完整操作指南：\n",
            *(f"- `{skill.name}`: {_normalize_skill_description(skill.description)}" for skill in skills.values()),
            "",
            "使用方式：",
            "1. 判断用户需求是否匹配某个技能",
            "2. 调用 get_skill(skill_name=\"xxx\") 加载完整操作指南",
            "3. 严格按照技能指令执行任务",
        ]
        return "\n".join(lines)

    def get_tool_schema(self, *, known_descriptions: Mapping[str, str] | None = None) -> ToolSchema | None:
        """返回 get_skill 工具的 ToolSchema：默认仅含短说明与名称枚举，传入已知目录时仅补充新增或改简介项。"""
        skills: dict[str, Skill] = self._skills
        if not skills:
            return None

        names: list[str] = list(skills.keys())
        description: str = _SKILL_TOOL_DESCRIPTION
        if known_descriptions is not None:
            changed: list[str] = []
            for skill in skills.values():
                normalized: str = _normalize_skill_description(skill.description)
                if known_descriptions.get(skill.name) != normalized:
                    changed.append(f"{skill.name}({normalized})")
            if changed:
                description = f"{description} 新增或更新技能: {'; '.join(changed)}"

        return ToolSchema(
            name=self.TOOL_NAME,
            description=description,
            parameters={
                "type": "object",
                "properties": {"skill_name": {"type": "string", "description": "要加载的技能名称", "enum": names}},
                "required": ["skill_name"],
            },
        )

    def execute_tool(self, skill_name: str) -> str:
        """执行 get_skill 工具调用，技能不存在时抛出 ToolError。"""
        if not isinstance(skill_name, str) or not skill_name:
            raise ToolError("技能名称不能为空")

        skills: dict[str, Skill] = self._skills
        skill: Skill | None = skills.get(skill_name)
        if not skill:
            raise ToolError(f"技能 [{skill_name}] 不存在。可用技能: {', '.join(skills.keys())}")
        return skill.to_prompt()


def parse_skill_catalog(text: str) -> dict[str, str]:
    """从系统提示词的 Level 1 技能目录段提取 `{技能名: 规范化简介}` 映射。"""
    if not text or _CATALOG_HEADING not in text:
        return {}

    parsed: dict[str, str] = {}
    in_section: bool = False
    for line in text.splitlines():
        stripped: str = line.strip()
        if stripped == _CATALOG_HEADING:
            in_section = True
            continue
        if not in_section:
            continue
        if stripped.startswith("## ") or stripped == "使用方式：":
            in_section = False
            continue
        if match := _CATALOG_ITEM_PATTERN.match(stripped):
            parsed[match.group(1)] = _normalize_skill_description(match.group(2))
    return parsed


def _normalize_skill_description(description: str) -> str:
    """折叠技能简介中的连续空白与换行，确保目录与增量说明比对一致。"""
    return " ".join(description.split())
