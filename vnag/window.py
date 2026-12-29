"""官方宿主的活动窗口。完整历史始终由会话库持有，SDK 默认仍用 AgentEngine。"""


from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import sqlite3
from pathlib import Path
from time import time_ns
from typing import Final
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from .agent import TaskAgent
from .compaction import SummaryAnchor, has_user_input, is_context_update_message
from .engine import AgentEngine
from .object import Delta, Message, Session
from .policy import PathPolicy, is_same_directory
from .storage import SessionStore


MAX_TAIL_ROWS: Final[int] = 1024  # 不擅自截断未纳入摘要的消息
_MAX_STEERS: Final[int] = 3  # 与摘要中的最近转向要求保持一致


class _Checkpoint(BaseModel):
    """prefix 保存稀疏锚点序号，tail 之后是连续的活动历史。水位按全历史位置计。"""

    tail: int
    prefix: list[int]
    goal: int | None = None
    usage: int = 0
    text: int = 0
    attachments: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class _State:
    """只在提交成功后替换。rows 保留活动消息的序号和上次编码，用于检测原地修改。"""

    next_seq: int = 0
    omitted: int = 0
    rows: dict[int, str] = field(default_factory=dict)
    checkpoint: _Checkpoint | None = None


class WindowAgent(TaskAgent):
    """受宿主管理的会话。messages 只包含当前推理需要的消息，翻阅原文请使用分页接口。"""

    log_content = False
    _state: _State | None = None

    @property
    def message_count(self) -> int:
        """包含已压缩历史在内的全局消息条数。"""
        return len(self.messages) + (self._state.omitted if self._state else 0)

    @property
    def history_offset(self) -> int:
        """摘要在全历史中结束的位置，含系统消息。"""
        return self.message_count - len(self.messages) + self.session.offset

    def total_tokens(self) -> tuple[int, int]:
        """按完整历史累计输入、输出用量，排除重复驻留的锚点。"""
        checkpoint = self._state.checkpoint if self._state else None
        tail = self.messages[self.session.offset:] if checkpoint else self.messages
        return (
            (checkpoint.input_tokens if checkpoint else 0) + sum(m.usage.total_input_tokens for m in tail),
            (checkpoint.output_tokens if checkpoint else 0) + sum(m.usage.output_tokens for m in tail),
        )

    def fork(
        self, *, message_count: int | None = None, name: str | None = None,
        save: bool | None = None, path_policy: PathPolicy | None = None,
    ) -> TaskAgent:
        """分叉允许线性读取一次完整前缀，在同一版本上沿用 SDK 的工具配对与摘要校验。"""
        if not self._state or not self._state.omitted:
            return super().fork(message_count=message_count, name=name, save=save, path_policy=path_policy)

        with self.lease.writing(self.storage_revision):
            session = self.engine.export_session(self.id)

        parent = TaskAgent(
            self.engine, self.profile, session, approve=self.approve, ask_handler=self.ask_handler,
            path_policy=self.path_policy, on_subagent_progress=self.on_subagent_progress,
        )
        # SDK 按完整前缀裁剪水位，必须先还原全历史坐标。
        if point := self._state.checkpoint:
            parent._usage_valid_from = point.usage
            parent._pruned_until_index = point.text
            parent._pruned_attachments_until_index = point.attachments

        if self.project_instructions:
            parent.bind_project_instructions(self.project_instructions)
        parent.background_approval = self.background_approval
        return parent.fork(
            message_count=message_count, name=name, save=self.save if save is None else save, path_policy=path_policy,
        )

    def restore(self, state: _State) -> None:
        """绑定读取版本的窗口。旧库首次打开时从完整历史推导必要锚点。"""
        if not state.checkpoint:
            state.checkpoint = self._checkpoint(list(state.rows), state.next_seq)

        self._state = state
        self.save = True
        self._trim(reopening=True)

    def persist(self) -> str:
        """只写新增消息、显式更改和被撤销的尾部。事务外的状态保持到提交成功。"""
        previous = self._state or _State()
        bodies = [msg.model_dump_json(exclude_defaults=True) for msg in self.messages]
        keys = list(previous.rows)
        next_seq = previous.next_seq + max(0, len(bodies) - len(keys))
        keys = keys[:len(bodies)] + list(range(previous.next_seq, next_seq))
        rows = dict(zip(keys, bodies, strict=True))
        checkpoint = self._checkpoint(keys, next_seq)
        header = self.session.model_dump(exclude={"messages"})
        header.update(offset=self.history_offset, window=checkpoint.model_dump())
        encoded = json.dumps(header, ensure_ascii=False)
        revision = uuid4().hex

        with self.engine.session_store._transaction(write=True) as db:
            if self.storage_revision is None:
                db.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?)",
                           (self.id, encoded, time_ns(), revision, next_seq, self.message_count))
            else:
                changed = db.execute(
                    "UPDATE sessions SET header=?, updated_ns=?, revision=?, next_seq=?, count=? "
                    "WHERE id=? AND revision=?",
                    (encoded, time_ns(), revision, next_seq, self.message_count, self.id, self.storage_revision),
                )
                if changed.rowcount != 1:
                    raise RuntimeError("会话已变更或删除，请重新加载")

            db.executemany("DELETE FROM messages WHERE id=? AND seq=?",
                           ((self.id, key) for key in previous.rows.keys() - rows.keys()))
            db.executemany(
                "INSERT INTO messages VALUES (?,?,?) ON CONFLICT(id,seq) DO UPDATE SET body=excluded.body",
                ((self.id, key, body) for key, body in rows.items() if previous.rows.get(key) != body),
            )

        self._state = _State(next_seq, previous.omitted, rows, checkpoint)
        return revision

    def _checkpoint(self, keys: list[int], next_seq: int) -> _Checkpoint:
        offset = self.session.offset
        omitted = self.message_count - len(keys)
        if not 1 <= offset <= len(keys) or (omitted and not self.session.summary):
            raise ValueError("缺少有效的摘要边界")

        prefix = {0}
        goal = None
        anchor = self._summary_anchor
        if anchor and anchor.matches(self.session.summary, offset) and anchor.goal_index < offset:
            goal = keys[anchor.goal_index]
            prefix.add(goal)
            steers = [keys[i] for i in range(anchor.goal_index + 1, offset) if has_user_input(self.messages[i])]
            prefix.update(steers[-_MAX_STEERS:])

        self._include_context(prefix, keys, offset)

        prior = self._state.checkpoint if self._state else None
        start = 0 if not prior else sum(key < prior.tail for key in keys)
        advanced = self.messages[start:offset]
        return _Checkpoint(
            tail=keys[offset] if offset < len(keys) else next_seq, prefix=sorted(prefix), goal=goal,
            usage=self._usage_valid_from + omitted, text=self._pruned_until_index + omitted,
            attachments=self._pruned_attachments_until_index + omitted,
            input_tokens=(prior.input_tokens if prior else 0) + sum(m.usage.total_input_tokens for m in advanced),
            output_tokens=(prior.output_tokens if prior else 0) + sum(m.usage.output_tokens for m in advanced),
        )

    def _include_context(self, prefix: set[int], keys: list[int], offset: int) -> None:
        """保留最近的工作区通知和成功的待办批次。"""
        for index in range(offset - 1, 0, -1):
            if is_context_update_message(self.messages[index]):
                prefix.add(keys[index])
                break
        for index in range(offset - 1, 1, -1):
            if any(r.name == "write_todos" and not r.is_error for r in self.messages[index].tool_results):
                prefix.update((keys[index - 1], keys[index]))
                break

    def _trim(self, *, reopening: bool = False) -> None:
        """仅在轮次边界调整下标，避免使生成器尚在使用的回滚点失效。"""
        state = self._state
        if not state or not state.checkpoint:
            return

        point = state.checkpoint
        if not reopening and len(point.prefix) == self.session.offset:
            return

        # 转向拒写时，刚完成的助手回复可能尚未落库。只裁剪有序号的历史，尾部留待下次保存。
        saved = self.messages if reopening else self.messages[:len(state.rows)]
        messages = dict(zip(state.rows, saved, strict=True))
        unsaved = self.messages[len(saved):]
        retained = [*point.prefix, *(key for key in state.rows if key >= point.tail)]
        dropped = len(messages) - len(retained)
        state.omitted += dropped
        state.rows = {key: state.rows[key] for key in retained}
        self.session.messages = [messages[key] for key in retained]
        self.session.messages.extend(unsaved)
        self.session.offset -= dropped
        if reopening or self.round_start < dropped + self.session.offset:
            self._init_round()
        else:
            self.round_start -= dropped

        self._summary_anchor = (
            SummaryAnchor(self.session.summary, self.session.offset, retained.index(point.goal))
            if point.goal is not None else None
        )
        self._usage_valid_from = max(0, point.usage - state.omitted)
        self._pruned_until_index = max(0, point.text - state.omitted)
        self._pruned_attachments_until_index = max(0, point.attachments - state.omitted)

    def _ensure_system_message(self) -> None:
        """新建时随首条消息提交执行目录，旧会话保持原绑定。"""
        if not self.messages and self.path_policy is not None:
            self.session.cwd = str(self.path_policy.cwd)
        super()._ensure_system_message()

    def _prepare_turn(self) -> None:
        super()._prepare_turn()
        if self.path_policy and (
            not self.path_policy.cwd.is_dir() or not is_same_directory(self.session.cwd, self.path_policy.cwd)
        ):
            raise ValueError("会话工作目录已失效")

        self._trim()
        _check_tail(len(self.messages) - self.session.offset)

    def _steer_delta(self, response_id: str, message: Message, *, remaining: int, prefix_len: int) -> Delta:
        omitted = self.message_count - len(self.messages)
        return super()._steer_delta(response_id, message, remaining=remaining, prefix_len=prefix_len + omitted)


class WindowEngine(AgentEngine):
    """使用独立实例缓存的窗口引擎。get_agent 只恢复活动区，export_session 仍返回完整快照。"""

    agent_class = WindowAgent

    def read_history_page(
        self, session_id: str, *, revision: str, before: int | None = None,
        after: int | None = None, limit: int = 101,
    ) -> list[tuple[int, Message]]:
        """按指定版本向前或向后翻页。游标互斥，返回正序消息，不含游标本身。"""
        if before is not None and after is not None:
            raise ValueError("前后游标不可同时使用")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("每页消息数应为 1 至 1000 之间的整数")

        cursor = after if after is not None else (before if before is not None else 2**63 - 1)
        if isinstance(cursor, bool) or not isinstance(cursor, int) or not -1 <= cursor < 2**63:
            raise ValueError("分页游标应为有效的消息序号")

        order = "seq>? ORDER BY seq" if after is not None else "seq<? ORDER BY seq DESC"
        with self.session_store._transaction() as db:
            row = db.execute("SELECT revision FROM sessions WHERE id=?", (session_id,)).fetchone()
            if not row or row[0] != revision:
                raise RuntimeError("会话已变更或删除，请重新加载")

            rows = db.execute(
                f"SELECT seq,body FROM messages WHERE id=? AND {order} LIMIT ?",
                (session_id, cursor, limit),
            ).fetchall()

        if after is None:
            rows.reverse()
        return [(seq, _decode(body)) for seq, body in rows]

    def iter_history(self, session_id: str, *, revision: str) -> Iterator[Message]:
        """逐页复核版本，按时间正序回放完整原文，处理消息时不占用数据库事务。"""
        after = -1
        while page := self.read_history_page(session_id, revision=revision, after=after, limit=100):
            for _, message in page:
                yield message
            after = page[-1][0]

    def _persist(self, agent: TaskAgent) -> str:
        if isinstance(agent, WindowAgent):
            return agent.persist()
        return super()._persist(agent)

    def _restore_agent(self, session_id: str, policy: PathPolicy | None) -> WindowAgent | None:
        restored = _read_window(self.session_store, session_id)
        if restored is None:
            return None

        session, state = restored.session, restored.state
        profile = self.get_profile(session.profile)
        if profile is None:
            return None

        # 冷加载前复验与正文同一快照的目录，避免使用另一版本的列表元数据。
        bound = policy or self.path_policy
        if bound is not None and (
            not Path(session.cwd).is_absolute()
            or not bound.cwd.is_dir()
            or not is_same_directory(session.cwd, bound.cwd)
        ):
            raise ValueError("会话工作目录与当前执行目录不一致")

        # 动态工作区提示可能在构造期间追加，绑定序号后再保存。
        agent = WindowAgent(self, profile, session, path_policy=policy, storage_revision=restored.revision)
        appended = session.messages[len(state.rows):]
        del session.messages[len(state.rows):]
        agent.restore(state)
        if appended:
            agent.messages.extend(appended)
            agent.save_session()
        return agent


def _check_tail(size: int) -> None:
    if size > MAX_TAIL_ROWS:
        raise ValueError("活动历史超过 1024 条，请先使用完整 SDK 压缩，原文仍可翻页")
    if size < 0:
        raise ValueError("会话摘要边界无效")


def _decode(body: str) -> Message:
    try:
        return Message.model_validate_json(body)
    except ValidationError:
        raise ValueError("会话消息损坏") from None


@dataclass(slots=True)
class _Restored:
    """从同一数据库快照提取的窗口与版本。"""

    session: Session
    state: _State
    revision: str


def _read_prefix(db: sqlite3.Connection, key: str, point: _Checkpoint) -> dict[int, str]:
    prefix = point.prefix
    if not prefix or prefix[0] != 0 or len(prefix) > 8 or sorted(set(prefix)) != prefix:
        raise ValueError("会话锚点无效")
    if point.goal is not None and point.goal not in prefix:
        raise ValueError("缺少原始任务锚点")

    rows: dict[int, str] = {}
    for seq in prefix:
        found = db.execute("SELECT body FROM messages WHERE id=? AND seq=?", (key, seq)).fetchone()
        if not found or seq >= point.tail:
            raise ValueError("会话锚点缺失")
        rows[seq] = found[0]
    return rows


def _read_window(store: SessionStore, key: str) -> _Restored | None:
    with store._transaction() as db:
        row = db.execute("SELECT header, revision, count, next_seq FROM sessions WHERE id=?", (key,)).fetchone()
        if not row:
            return None

        header, revision, count, next_seq = row
        try:
            session = Session.model_validate_json(header)
            raw = json.loads(header).get("window")
            point = _Checkpoint.model_validate(raw) if raw else None
        except ValueError:
            raise ValueError("会话头损坏") from None

        if session.id != key or session.offset < 1 or (session.offset > 1 and not session.summary):
            raise ValueError("会话摘要边界无效")
        size = count - session.offset
        _check_tail(size)

        rows: dict[int, str] = {}
        if point:
            rows = _read_prefix(db, key, point)
            rows.update(db.execute(
                "SELECT seq,body FROM messages WHERE id=? AND seq>=? ORDER BY seq LIMIT ?",
                (key, point.tail, MAX_TAIL_ROWS + 1),
            ))
        else:
            # 旧 JSON 导入或完整 SDK 编辑后没有窗口元数据，首次打开需重算锚点。
            rows.update(db.execute("SELECT seq,body FROM messages WHERE id=? ORDER BY seq", (key,)))

    if len(rows) > count or len(rows) != (len(point.prefix) + size if point else count):
        raise ValueError("会话消息数不匹配")
    omitted = count - len(rows)
    session.offset -= omitted
    session.messages = [_decode(body) for body in rows.values()]
    return _Restored(session, _State(next_seq, omitted, rows, point), revision)
