"""会话历史回放投影、输入历史持久化、Markdown 导出与纯文件 Git 分支探测。"""

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Final

from ..agent import TaskAgent
from ..compaction import is_internal_user_message
from ..constant import Role
from ..gateway import redact_diagnostic_text
from ..host.preview import tool_failed
from ..object import Session, ToolCall, ToolResult
from ..utility import write_text_atomic
from .worker import (
    build_tool_card_input,
    extract_todo_items,
    format_tool_card_output,
    summarize_tool_call,
    summarize_tool_result,
)

# 输入历史持久化配置
PROMPT_HISTORY_FILENAME: Final[str] = "cli_history.txt"
MAX_PROMPT_HISTORY: Final[int] = 500  # 历史文件最多保留的提交条数

# 跨进程历史文件锁参数
_LOCK_STALE_SECONDS: Final[float] = 10.0  # 锁文件超过该秒数视为残留并自动回收
_LOCK_POLL_INTERVAL_SECONDS: Final[float] = 0.01  # 锁竞争轮询间隔（秒）

# Markdown 导出与 Git 短 SHA 格式常量
_BACKTICK_RUN_PATTERN: Final[re.Pattern[str]] = re.compile(r"`+")
_GIT_SHORT_SHA_CHARS: Final[int] = 7


@dataclass(frozen=True, slots=True)
class HistoryToolItem:
    """历史回放中的单张工具卡片快照。"""

    name: str
    summary: str
    input_preview: str
    output_preview: str = ""
    status: str = "completed"  # completed | failed | pending
    is_diff: bool = False
    diff_stats: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """历史回放中的单条渲染单元。"""

    kind: str  # summary | user | assistant
    content: str = ""
    thinking: str = ""
    tools: list[HistoryToolItem] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _PendingToolRef:
    """历史投影期间尚未匹配到 `ToolResult` 的工具卡片位置索引。"""

    call: ToolCall
    entry_index: int
    tool_index: int


class PromptHistory:
    """
    TUI 输入历史管理器：支持 `↑`/`↓` 翻阅、草稿暂存还原与原子持久化。

    兼容旧版 `prompt_toolkit` `FileHistory` 的 `+` 多行记录、注释行与纯文本行；
    新记录使用单行 JSON 字符串以无损保留多行输入。
    """

    def __init__(self, home_dir: Path, *, max_entries: int = MAX_PROMPT_HISTORY) -> None:
        """从隔离的 `home_dir / cli_history.txt` 惰性加载既有输入历史。"""
        self._path: Path = home_dir / PROMPT_HISTORY_FILENAME
        self._max_entries: int = max(1, max_entries)
        self._entries: list[str] = self._load()
        self._cursor: int | None = None
        self._draft: str = ""

    @property
    def entries(self) -> list[str]:
        """返回历史条目只读副本（从旧到新）。"""
        return list(self._entries)

    def reset_navigation(self) -> None:
        """退出历史翻阅态，恢复普通草稿编辑。"""
        self._cursor = None
        self._draft = ""

    def previous(self, current_text: str) -> str | None:
        """向上翻阅上一条历史；已在最旧条目或无历史时返回 None。"""
        if not self._entries:
            return None

        if self._cursor is None:
            self._draft = current_text
            self._cursor = len(self._entries) - 1
            return self._entries[self._cursor]

        if self._cursor > 0:
            self._cursor -= 1
            return self._entries[self._cursor]

        return None

    def next(self) -> str | None:
        """向下翻阅下一条历史；回到末尾时还原进入翻阅前的草稿。"""
        if self._cursor is None:
            return None

        if self._cursor < len(self._entries) - 1:
            self._cursor += 1
            return self._entries[self._cursor]

        draft: str = self._draft
        self._cursor = None
        self._draft = ""
        return draft

    def record(self, text: str) -> None:
        """加锁重读最新磁盘记录、追加新提交文本（跳过相邻重复项）并原子持久化。"""
        cleaned: str = text.strip()
        self.reset_navigation()
        if not cleaned:
            return

        with _file_lock(self._path) as acquired:
            if not acquired:
                # 无法取得文件锁时仅更新内存历史，避免多终端无锁覆写磁盘文件
                if not self._entries or self._entries[-1] != cleaned:
                    self._entries.append(cleaned)
                    if len(self._entries) > self._max_entries:
                        self._entries = self._entries[-self._max_entries :]
                return

            disk_entries: list[str] = self._load()
            merged: list[str] = disk_entries if disk_entries else list(self._entries)
            if not merged or merged[-1] != cleaned:
                merged.append(cleaned)
                if len(merged) > self._max_entries:
                    merged = merged[-self._max_entries :]
                self._entries = merged
                self._save()
            else:
                self._entries = merged

    def _load(self) -> list[str]:
        """读取历史文件，兼容旧 `FileHistory` 的多行 `+` 记录、`#` 时间戳注释与 JSON 编码行。"""
        if not self._path.is_file():
            return []

        entries: list[str] = []
        legacy_plus_lines: list[str] = []

        def _flush_legacy() -> None:
            if legacy_plus_lines:
                joined: str = "\n".join(legacy_plus_lines).strip()
                if joined:
                    entries.append(joined)
                legacy_plus_lines.clear()

        with suppress(OSError):
            for raw_line in self._path.read_text(encoding="utf-8", errors="replace").splitlines():
                if raw_line.startswith("+"):
                    legacy_plus_lines.append(raw_line[1:])
                    continue

                _flush_legacy()
                if not raw_line or raw_line.startswith("#"):
                    continue

                if raw_line.startswith('"'):
                    try:
                        decoded = json.loads(raw_line)
                        if isinstance(decoded, str) and decoded.strip():
                            entries.append(decoded)
                            continue
                    except json.JSONDecodeError:
                        pass

                stripped: str = raw_line.strip()
                if stripped:
                    entries.append(stripped)

            _flush_legacy()

        return entries[-self._max_entries :]

    def _save(self) -> None:
        """将历史列表以单行 JSON 格式原子写入 `cli_history.txt`。"""
        with suppress(OSError):
            content: str = (
                "\n".join(json.dumps(item, ensure_ascii=False) for item in self._entries) + "\n"
            )
            write_text_atomic(self._path, content)


def extract_latest_todos(session: Session) -> tuple[tuple[str, str], ...]:
    """按助手调用/用户结果批次顺序配对，提取最近一次明确成功（非错误且已闭合）的 `write_todos` 快照。"""
    latest: tuple[tuple[str, str], ...] = ()
    messages = session.messages
    total: int = len(messages)

    for idx, message in enumerate(messages):
        if message.role != Role.ASSISTANT or not message.tool_calls:
            continue
        if idx + 1 >= total:
            continue

        next_message = messages[idx + 1]
        if next_message.role != Role.USER or not next_message.tool_results:
            continue

        # 在单组工具回填消息内按 id 或工具名建立 FIFO 匹配队列
        results_by_id: dict[str, list[ToolResult]] = {}
        results_by_name: dict[str, list[ToolResult]] = {}
        for result in next_message.tool_results:
            if result.id:
                results_by_id.setdefault(result.id, []).append(result)
            else:
                results_by_name.setdefault(result.name, []).append(result)

        for call in message.tool_calls:
            matched: ToolResult | None = None
            if call.id and results_by_id.get(call.id):
                matched = results_by_id[call.id].pop(0)
            elif not call.id and results_by_name.get(call.name):
                matched = results_by_name[call.name].pop(0)

            if call.name != "write_todos" or matched is None or matched.is_error:
                continue

            items = extract_todo_items(call.arguments)
            if items is not None:
                latest = items

    return latest


def detect_git_branch(cwd: Path) -> str:
    """纯文件读取探测当前目录所属 Git 分支名或分离 HEAD 短 SHA（不拉起子进程）。"""
    with suppress(OSError):
        current: Path = cwd.resolve()
        for candidate in (current, *current.parents):
            dot_git: Path = candidate / ".git"
            if not dot_git.exists():
                continue

            # worktree 与子模块的 `.git` 是指向真实 gitdir 的单行指针文件
            git_dir: Path = dot_git
            if dot_git.is_file():
                pointer: str = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
                if not pointer.startswith("gitdir:"):
                    return ""
                raw_dir: str = pointer[len("gitdir:") :].strip()
                git_dir = (
                    Path(raw_dir)
                    if Path(raw_dir).is_absolute()
                    else (candidate / raw_dir).resolve()
                )

            head_file: Path = git_dir / "HEAD"
            if not head_file.is_file():
                return ""

            head_text: str = head_file.read_text(encoding="utf-8", errors="ignore").strip()
            if head_text.startswith("ref: refs/heads/"):
                return head_text[len("ref: refs/heads/") :].strip()
            if head_text.startswith("ref:"):
                return head_text.rsplit("/", 1)[-1].strip()
            return head_text[:_GIT_SHORT_SHA_CHARS] if len(head_text) >= _GIT_SHORT_SHA_CHARS else head_text

    return ""


def _format_history_summary(summary: str, offset: int) -> str:
    """用完整历史偏移标注摘要覆盖的消息条数。"""
    archived_count = max(0, offset - 1)
    if archived_count:
        return f"[已压缩前 {archived_count} 条历史消息]\n{summary}"
    return summary


def project_active_session(
    agent: TaskAgent, *, cwd: Path,
) -> tuple[list[HistoryEntry], tuple[tuple[str, str], ...]]:
    """生成恢复界面的对话和待办，从活动窗口读取已保留的待办批次。"""
    entries = project_session_history(agent.session, cwd=cwd, history_offset=agent.history_offset)
    return entries, extract_latest_todos(agent.session)


def project_session_history(
    session: Session, *, cwd: Path, history_offset: int | None = None,
) -> list[HistoryEntry]:
    """按会话内偏移回放活跃消息。全局偏移仅用于标注摘要覆盖的历史条数。"""
    entries: list[HistoryEntry] = []

    has_summary: bool = bool(session.summary.strip())
    if has_summary:
        offset = session.offset if history_offset is None else history_offset
        header = _format_history_summary(session.summary.strip(), offset)
        entries.append(HistoryEntry(kind="summary", content=header))

    start_index: int = max(1, session.offset) if has_summary else 0
    pending_tools: list[_PendingToolRef] = []

    for message in session.messages[start_index:]:
        if message.role == Role.SYSTEM:
            continue

        if message.role == Role.USER:
            if message.tool_results:
                for result in message.tool_results:
                    _attach_tool_result(entries, pending_tools, result)
                pending_tools.clear()

            if message.content and not is_internal_user_message(message):
                entries.append(HistoryEntry(kind="user", content=message.content))
            continue

        if message.role == Role.ASSISTANT:
            tool_items: list[HistoryToolItem] = []
            entry_index: int = len(entries)
            for tool_index, call in enumerate(message.tool_calls):
                input_text, is_diff, diff_stats = build_tool_card_input(call, cwd=cwd)
                tool_items.append(
                    HistoryToolItem(
                        name=call.name,
                        summary=summarize_tool_call(call.name, call.arguments, cwd=cwd),
                        input_preview=input_text,
                        status="pending",
                        is_diff=is_diff,
                        diff_stats=diff_stats,
                    )
                )
                pending_tools.append(_PendingToolRef(call, entry_index, tool_index))

            if message.thinking or message.content or tool_items:
                entries.append(
                    HistoryEntry(
                        kind="assistant",
                        content=message.content,
                        thinking=message.thinking,
                        tools=tool_items,
                    )
                )

    return entries


def export_session_markdown(session: Session, *, cwd: Path, gateway_name: str = "") -> str:
    """将完整会话历史导出为可读、全段脱敏的 Markdown 文档（动态反引号围栏防嵌套截断）。"""
    effective_gateway_name: str = session.gateway_name or gateway_name or "-"
    safe_title: str = redact_diagnostic_text(session.name or "VNAG 会话")

    # 1. 文档元信息头
    lines: list[str] = [
        f"# {safe_title}",
        "",
        f"- **Session ID**: `{session.id}`",
        f"- **Profile**: `{session.profile}`",
        f"- **Model**: `{effective_gateway_name}/{session.model or '-'}`",
    ]
    if session.reasoning_effort:
        lines.append(f"- **Reasoning Effort**: `{session.reasoning_effort}`")
    if session.parent_id:
        lines.append(f"- **Parent Session**: `{session.parent_id}`")
    lines.append("")

    # 2. 历史压缩摘要（如存在）
    if session.summary.strip():
        safe_summary: str = redact_diagnostic_text(session.summary.strip())
        lines.extend(["## 历史摘要", "", safe_summary, ""])

    # 3. 完整遍历全部非系统消息并配对工具结果（面向归档，不受活跃 offset 限制）
    full_session_copy: Session = session.model_copy(update={"summary": "", "offset": 1})
    entries: list[HistoryEntry] = project_session_history(full_session_copy, cwd=cwd)

    for entry in entries:
        if entry.kind == "user":
            lines.extend(["## User", "", redact_diagnostic_text(entry.content), ""])
            continue

        if entry.kind != "assistant":
            continue

        lines.extend(["## Assistant", ""])

        if entry.thinking:
            safe_thinking: str = redact_diagnostic_text(entry.thinking.strip())
            fence: str = _markdown_fence(safe_thinking)
            lines.extend([
                "<details>",
                "<summary>思考过程</summary>",
                "",
                f"{fence}text",
                safe_thinking,
                fence,
                "",
                "</details>",
                "",
            ])

        if entry.content:
            lines.extend([redact_diagnostic_text(entry.content), ""])

        for tool in entry.tools:
            glyph: str = (
                "✓"
                if tool.status == "completed"
                else ("✗" if tool.status == "failed" else "⟡")
            )
            language: str = "diff" if tool.is_diff else "text"
            safe_input: str = redact_diagnostic_text(tool.input_preview)
            input_fence: str = _markdown_fence(safe_input)
            lines.extend([
                "<details>",
                f"<summary>{glyph} {tool.name} {redact_diagnostic_text(tool.summary)}</summary>",
                "",
                f"{input_fence}{language}",
                safe_input,
                input_fence,
                "",
            ])
            if tool.output_preview:
                safe_output: str = redact_diagnostic_text(tool.output_preview)
                output_fence: str = _markdown_fence(safe_output)
                lines.extend([f"{output_fence}text", safe_output, output_fence, ""])
            lines.extend(["</details>", ""])

    return "\n".join(lines).rstrip() + "\n"


@contextmanager
def _file_lock(target_path: Path, *, timeout: float = 1.0) -> Iterator[bool]:
    """跨平台轻量锁文件（`O_CREAT|O_EXCL`），返回是否成功取得锁，防止多终端并发覆写历史文件。"""
    lock_path: Path = target_path.with_name(f"{target_path.name}.lock")
    acquired_fd: int | None = None
    deadline: float = time.monotonic() + timeout

    with suppress(OSError):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                acquired_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                with suppress(OSError):
                    if time.time() - lock_path.stat().st_mtime > _LOCK_STALE_SECONDS:
                        lock_path.unlink(missing_ok=True)
                        continue
                if time.monotonic() >= deadline:
                    break
                time.sleep(_LOCK_POLL_INTERVAL_SECONDS)
            except OSError:
                break

    try:
        yield acquired_fd is not None
    finally:
        if acquired_fd is not None:
            with suppress(OSError):
                os.close(acquired_fd)
            with suppress(OSError):
                lock_path.unlink(missing_ok=True)


def _markdown_fence(text: str) -> str:
    """按正文中最长连续反引号动态生成更长的 Markdown 围栏，避免嵌套代码块提前闭合。"""
    longest: int = max((len(match.group(0)) for match in _BACKTICK_RUN_PATTERN.finditer(text)), default=0)
    return "`" * max(3, longest + 1)


def _attach_tool_result(
    entries: list[HistoryEntry],
    pending_tools: list[_PendingToolRef],
    result: ToolResult,
) -> None:
    """按 `(id, name)` 优先匹配并更新历史工具卡片的终态与输出预览。"""
    matched_pos: int | None = None
    if result.id:
        for idx, pending in enumerate(pending_tools):
            if pending.call.id == result.id and pending.call.name == result.name:
                matched_pos = idx
                break

    if matched_pos is None:
        for idx, pending in enumerate(pending_tools):
            if pending.call.name == result.name:
                matched_pos = idx
                break

    if matched_pos is None:
        return

    pending = pending_tools.pop(matched_pos)
    old_item: HistoryToolItem = entries[pending.entry_index].tools[pending.tool_index]
    summary_suffix: str = summarize_tool_result(pending.call.name, result)
    summary: str = f"{old_item.summary} {summary_suffix}".strip()

    entries[pending.entry_index].tools[pending.tool_index] = HistoryToolItem(
        name=old_item.name,
        summary=summary,
        input_preview=old_item.input_preview,
        output_preview=format_tool_card_output(result),
        status="failed" if tool_failed(result) else "completed",
        is_diff=old_item.is_diff,
        diff_stats=old_item.diff_stats,
    )
