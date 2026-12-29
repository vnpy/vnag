"""通过 ProjectInstructions 显式加载工作目录的项目约定，快照只用于业务请求。"""


from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
import stat
from typing import TYPE_CHECKING, Self

from .compaction import is_positive_int
from .constant import Role
from .object import Message, ProjectSource
from .policy import PathPolicy

if TYPE_CHECKING:
    from .agent import TaskAgent


@dataclass(frozen=True, slots=True, init=False)
class ProjectInstructions:
    """宿主确认后可绑定到同一工作目录的不可变快照。"""

    source: ProjectSource
    text: str = field(repr=False)

    def __init__(self, agent: "TaskAgent", *, max_bytes: int) -> None:
        """只从指定会话的工作区构造，正文和来源始终由同一份原始字节生成。"""
        if not is_positive_int(max_bytes):
            raise ValueError("AGENTS.md 的 max_bytes 必须为正整数")

        policy = _project_policy(agent)
        path = policy.cwd / "AGENTS.md"
        if policy.resolve(path) != path:
            raise ValueError("AGENTS.md 不允许路径重定向")

        # 只读一次。指纹保留 BOM 和原始换行，发给模型的正文去掉 UTF-8 BOM。
        data = _read_project_file(path, max_bytes)
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("AGENTS.md 必须使用 UTF-8 编码") from None

        if not text.strip():
            raise ValueError("AGENTS.md 不能为空")

        source = ProjectSource(root=str(policy.cwd), size=len(data), sha256=sha256(data).hexdigest())
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "text", text)

    @classmethod
    def load(cls, agent: "TaskAgent", *, max_bytes: int = 32_768) -> Self:
        """仅加载根文件，按原始字节计量和取指纹，不改变会话。"""
        return cls(agent, max_bytes=max_bytes)

    def validate(self, agent: "TaskAgent", *, replace: bool = False) -> None:
        """复核当前根目录与历史指纹，不重读可能已被编辑的文件。"""
        policy = _project_policy(agent)
        previous = agent.session.project_source
        if (
            not policy.cwd.is_dir()
            or policy.resolve(policy.cwd) != Path(self.source.root)
            or (previous and previous.root != self.source.root)
        ):
            raise ValueError("AGENTS.md 工作目录不匹配，请先解除旧绑定")

        if previous and previous != self.source and replace is not True:
            raise ValueError("AGENTS.md 已变更，请确认后换版或关闭项目指令")

    def attach(self, messages: list[Message]) -> list[Message]:
        """在系统提示后附加独立项目块，保留真实历史顺序。"""
        content = f'<project_instructions source="AGENTS.md">\n{self.text}\n</project_instructions>'
        return [messages[0], Message(role=Role.USER, content=content), *messages[1:]]


def _project_policy(agent: "TaskAgent") -> PathPolicy:
    """加载与恢复共用工作区边界，排除会话溢写目录的额外读权限。"""
    policy = agent.path_policy
    if policy is None:
        raise ValueError("加载 AGENTS.md 需要显式指定工作目录 PathPolicy")

    return policy.with_spill_dir(None).with_denied_root(agent.engine.home_dir)


def _read_project_file(path: Path, max_bytes: int) -> bytes:
    """仅从通过检查的普通文件读取，额外读一个字节以识别超限。"""
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or getattr(before, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("AGENTS.md 必须是工作目录中的普通文件")

    # 在支持的平台禁用链接跟随和管道阻塞。打开后再次核对文件身份，防止检查期间被替换。
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError("打开 AGENTS.md 期间文件已被替换")

        data = stream.read(max_bytes + 1)

    if len(data) > max_bytes:
        raise ValueError(f"AGENTS.md 超过 {max_bytes} 字节，请精简文件或调整 max_bytes")

    return data
