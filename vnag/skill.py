"""
SkillManager 合并随包和用户技能，分别处理用户点名与模型加载。

用户点名直接取得本轮指南。新生成的模型目录只列允许通过 get_skill 自主加载的技能。
"""


import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import yaml

from . import __version__
from .object import ToolError, ToolSchema
from .utility import get_working_dir


@dataclass
class Skill:
    """一份已解析的技能，分别记录用户点名和模型加载权限。"""

    name: str
    description: str
    content: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    skill_dir: str = ""  # 只有用户技能需要本地资源目录，随包指南不依赖外部文件

    # 旧文件未声明权限时默认允许两种入口，同名覆盖还要受随包权限约束。
    user_invocable: bool = field(default=True, kw_only=True)
    model_invocable: bool = field(default=True, kw_only=True)

    def to_prompt(self) -> str:
        """生成包含来源的完整指南，供本轮请求或工具结果使用。"""
        source = f"工作目录: {self.skill_dir}" if self.skill_dir else f"VNAG {__version__} 随包指南（只读）"
        return f"# 技能: {self.name}\n\n{self.description}\n\n{source}\n\n---\n\n{self.content}"


class SkillManager:
    """
    管理按名称排序的技能目录。

    刷新时先在局部合并两个来源，再替换整个目录。查询和模型调用不会看到合并中的数据。
    """

    TOOL_NAME: str = "get_skill"

    def __init__(self, *, skills_dir: Path | None = None) -> None:
        """可单独指定用户目录，未指定时在加载阶段解析当前工作区。"""
        self._skills_dir: Path | None = skills_dir
        self._skills: dict[str, Skill] = {}

    def load_skills(self) -> None:
        """加载随包技能和用户技能。"""
        self.reload()

    def reload(self) -> list[str]:
        """合并两个目录后一次替换缓存，返回全部技能名。"""
        merged = self._scan_skills(Path(__file__).parent / "skills", bundled=True)
        user_dir = self._skills_dir if self._skills_dir is not None else get_working_dir() / "skills"

        # 用户定义优先，但两种调用权限都只能收紧。
        for name, skill in self._scan_skills(user_dir).items():
            if original := merged.get(name):
                skill.user_invocable = skill.user_invocable and original.user_invocable
                skill.model_invocable = skill.model_invocable and original.model_invocable
            elif name in {"ask-all", "dev-flow"}:
                # 安装目录残缺时，旧副本仍只接受用户点名。
                skill.model_invocable = False

            merged[name] = skill

        # 返回本次扫描的结果，即使另一个线程随后又刷新了目录。
        skills = dict(sorted(merged.items()))
        self._skills = skills
        return list(skills)

    def get_skill(self, name: str) -> Skill | None:
        """按名称查询合并后的定义，供宿主检查，不按调用权限筛选。"""
        return self._skills.get(name)

    def list_skills(self) -> list[str]:
        """返回所有已加载技能名称列表。"""
        return list(self._skills)

    def get_user_skills(self) -> dict[str, str]:
        """返回可点名技能的名称与单行简介，供宿主补全。"""
        return {
            name: _normalize_skill_description(skill.description)
            for name, skill in self._skills.items()
            if skill.user_invocable
        }

    def resolve_user_skill(self, prompt: str) -> str:
        """按输入开头的完整名称返回指南。未命中或不允许点名时返回空串。"""
        skill = self._skills.get(parse_skill_name(prompt))
        if skill is None or not skill.user_invocable:
            return ""

        return skill.to_prompt()

    def get_skill_catalog(self) -> str:
        """生成新会话系统提示中的模型可用目录，只列名称与简介。"""
        skills = self._model_skills()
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
            "3. 在现有授权范围内按指南执行，已提供的指南无需重复加载",
        ]
        return "\n".join(lines)

    def get_tool_schema(self, *, known_descriptions: Mapping[str, str] | None = None) -> ToolSchema | None:
        """生成 get_skill 的工具声明。传入会话已知目录时，只补充新增或变更的简介。"""
        skills = self._model_skills()
        if not skills:
            return None

        names = list(skills)

        # 已有会话不重写首条系统消息，后续请求在工具说明里补齐差异。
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
        """按当前目录执行 get_skill，不存在或禁止模型调用时抛出 ToolError。"""
        if not isinstance(skill_name, str) or not skill_name:
            raise ToolError("技能名称不能为空")

        # 审批期间可能刷新目录，不能沿用发出请求时的名称枚举。
        skills = self._model_skills()
        skill = skills.get(skill_name)
        if skill is None:
            raise ToolError(f"技能 [{skill_name}] 不存在或不允许模型调用。可用技能: {', '.join(skills)}")

        return skill.to_prompt()

    def _model_skills(self) -> dict[str, Skill]:
        """目录、工具声明和实际执行共用同一条权限规则。"""
        return {name: skill for name, skill in self._skills.items() if skill.model_invocable}

    def _scan_skills(self, directory: Path, *, bundled: bool = False) -> dict[str, Skill]:
        """同一目录内沿用路径排序，后读的同名定义优先。"""
        loaded: dict[str, Skill] = {}
        root = directory.resolve()

        for path in sorted(directory.rglob("SKILL.md")):
            try:
                # 允许目录内的文件链接，禁止通过链接读取目录外的内容。
                if not path.is_file() or not path.resolve().is_relative_to(root):
                    continue

                skill = self._parse_skill_file(path, bundled=bundled)
            except Exception as exc:
                # YAML 构造器也可能抛出 KeyError 等异常。单文件失败不影响其他技能或 ACP 标准输出。
                print(f"Skill [{path}] load failed: {type(exc).__name__}", file=sys.stderr)
                continue

            loaded[skill.name] = skill

        return loaded

    def _parse_skill_file(self, path: Path, *, bundled: bool) -> Skill:
        """读取带 YAML 头的 UTF-8 文件，兼容带 BOM 的用户副本。"""
        text = path.read_text(encoding="utf-8-sig")
        match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
        if match is None or not (content := match.group(2).strip()):
            raise ValueError("缺少 YAML 头或技能正文")

        frontmatter = yaml.safe_load(match.group(1))
        if not isinstance(frontmatter, dict):
            raise ValueError("技能头必须是映射")

        name = frontmatter.get("name")
        description = frontmatter.get("description")
        if not (
            isinstance(name, str) and name.strip()
            and isinstance(description, str) and description.strip()
        ):
            raise ValueError("技能名称和简介不能为空")

        # 权限字段只接受布尔值，避免把字符串 "false" 当成真值。
        user_invocable = frontmatter.get("user-invocable", True)
        disable_model_invocation = frontmatter.get("disable-model-invocation", False)
        if not isinstance(user_invocable, bool) or not isinstance(disable_model_invocation, bool):
            raise ValueError("调用权限必须是布尔值")

        # 含空白的旧名称可继续按完整名称加载，不能补全成宿主命令和参数。
        name = name.strip()
        if any(char.isspace() for char in name):
            user_invocable = False

        metadata = frontmatter.get("metadata")
        return Skill(
            name=name,
            description=description,
            content=content if bundled else self._process_skill_paths(content, path.parent),
            metadata={str(key): str(value) for key, value in metadata.items()} if isinstance(metadata, dict) else {},
            skill_dir="" if bundled else str(path.parent),
            user_invocable=user_invocable,
            model_invocable=not disable_model_invocation,
        )

    def _process_skill_paths(self, content: str, skill_dir: Path) -> str:
        """展开用户指南中已有资源的路径，实际读取仍受文件工具权限约束。"""

        def replace_dir_path(match: re.Match[str]) -> str:
            path = skill_dir / match.group(2)
            return f"{match.group(1)}{path}" if path.exists() else match.group(0)

        def replace_doc_path(match: re.Match[str]) -> str:
            path = skill_dir / match.group(2)
            if not path.exists():
                return match.group(0)

            return f"{match.group(1)}`{path}` (use read to access){match.group(3)}"

        def replace_markdown_link(match: re.Match[str]) -> str:
            path = skill_dir / match.group(3).removeprefix("./")
            if not path.exists():
                return match.group(0)

            return f"{match.group(1) or ''}[{match.group(2)}](`{path}`) (use read to access)"

        content = _SCRIPT_PATH_PATTERN.sub(replace_dir_path, content)
        content = _DOC_PATH_PATTERN.sub(replace_doc_path, content)
        return _MARKDOWN_LINK_PATTERN.sub(replace_markdown_link, content)


def parse_skill_name(prompt: str) -> str:
    """取输入开头以空白分隔的 /名称，保留大小写，不匹配正文中的引用。"""
    text = prompt.lstrip()
    if not text.startswith("/"):
        return ""

    command = text.split(maxsplit=1)[0]
    return command[1:]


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

# 旧会话从系统消息还原目录，工具说明只补充新增或变化的简介。
_CATALOG_HEADING: Final[str] = "## 可用技能"
_CATALOG_ITEM_PATTERN: Final[re.Pattern[str]] = re.compile(r"^- `([^`]+)`:\s*(.+)$")
_SKILL_TOOL_DESCRIPTION: Final[str] = "按需加载指定技能的完整操作指南。用户已点名提供的指南无需重复加载。"


def _normalize_skill_description(description: str) -> str:
    """折叠技能简介中的连续空白与换行，确保目录与增量说明比对一致。"""
    return " ".join(description.split())
