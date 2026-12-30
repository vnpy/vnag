"""校验配置文件名，并以短事务保存会话头和有序消息。"""

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
from time import time_ns
from typing import BinaryIO, Final
from uuid import uuid4

from pydantic import ValidationError

from .compaction import validate_fork_prefix
from .constant import WINDOWS_RESERVED_NAMES
from .gateway import sanitize_diagnostic
from .object import Message, Profile, Session, SessionMeta
from .profile import LEGACY_PROFILES

_ILLEGAL_NAME_CHARS: Final[frozenset[str]] = frozenset('<>:"/\\|?*')  # 跨平台禁用的文件名非法字符集


def validate_profile_name(name: str) -> str:
    """校验 Profile 名称为单一合法文件名，防路径穿越与 Windows 保留设备名。"""
    if not name or not name.strip():
        raise ValueError("Profile 名称不能为空")
    if name != name.strip() or name.endswith(".") or name in (".", ".."):
        raise ValueError(f"Profile 名称不合法: {name!r}")
    if any(ord(ch) < 32 or ch in _ILLEGAL_NAME_CHARS for ch in name):
        raise ValueError(f"Profile 名称包含非法路径字符: {name!r}")

    stem: str = name.split(".", 1)[0].upper()
    if (sys.platform == "win32" and os.path.isreserved(name)) or stem in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Profile 名称不能使用系统保留设备名: {name!r}")
    return name


def session_to_meta(session: Session) -> SessionMeta:
    """从完整 Session 提取轻量列表元数据。"""
    return SessionMeta.model_validate(session, from_attributes=True)


def format_load_error(exc: Exception) -> str:
    """格式化会话解析错误摘要，严禁包含原始消息正文或用户对话内容。"""
    if isinstance(exc, ValidationError):
        items: list[str] = [
            f"{'.'.join(str(part) for part in err.get('loc', ())) or '<root>'}({err.get('type', 'invalid')})"
            for err in exc.errors(include_input=False, include_context=False, include_url=False)[:3]  # 剥离输入值防敏感对话泄露，最多取前 3 项
        ]
        return f"ValidationError: {'; '.join(items) if items else 'validation_error'}"
    return type(exc).__name__


class SessionStore:
    """每个运行目录一个 SQLite 库。每次操作独占短连接，按版本拒绝过期写入。"""

    def __init__(self, path: Path, profiles: dict[str, Profile], warn: Callable[[str], None]) -> None:
        """只记录路径，首次持久化时才建库。"""
        self.path: Path = path
        self.profiles: dict[str, Profile] = profiles
        self.warn: Callable[[str], None] = warn

        self.ephemeral: set[str] = set()  # 临时实例释放前，本引擎不再物化第二个实例
        self.damaged: dict[str, str] = {}  # 只隐藏解析失败的版本，修复后允许重读

    def pending(self, key: str, *, revision: str | None = None) -> list[tuple[str, str]]:
        """读取未结算调用。轮次开始前还要核对打开时的版本。"""
        if not self._ready() and revision is None:
            return []

        with self.transaction() as db:
            row = db.execute("SELECT header, revision FROM sessions WHERE id=?", (key,)).fetchone()

        if revision is not None and (not row or row[1] != revision):
            raise RuntimeError("会话已变更或删除，请重新加载")

        return [(i, name) for i, name in json.loads(row[0]).get("pending", [])] if row else []

    def mark(self, key: str, revision: str, calls: list[tuple[str, str]]) -> str:
        """派发前只追加调用标识和名称。空列表仅用于显式核对后的恢复。"""
        token = uuid4().hex
        with self.transaction(write=True) as db:
            row = db.execute("SELECT header FROM sessions WHERE id=? AND revision=?", (key, revision)).fetchone()
            if not row:
                raise RuntimeError("会话已变更或删除，请重新加载")

            header = json.loads(row[0])
            if calls:
                header.setdefault("pending", []).extend(calls)
            elif not header.pop("pending", None):
                raise RuntimeError("没有需要核对的工具调用")

            db.execute("UPDATE sessions SET header=?, revision=? WHERE id=?", (json.dumps(header), token, key))
        return token

    def _ready(self) -> bool:
        # 首次建库的写事务可能已创建空文件，读者不能抢先升级为写事务。
        return self.path.is_file() and self.path.stat().st_size > 0

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """独占短连接，正常退出提交，异常时回滚。写事务立即加锁并按需建库。"""
        if self.path.is_symlink():
            raise ValueError("会话库不能是符号链接")
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        with closing(sqlite3.connect(self.path, isolation_level=None)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if write and version == 0 and not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                db.execute(
                    "CREATE TABLE sessions(id TEXT PRIMARY KEY, header TEXT NOT NULL, updated_ns INTEGER NOT NULL,"
                    " revision TEXT NOT NULL, next_seq INTEGER NOT NULL, count INTEGER NOT NULL)"
                )
                db.execute("CREATE INDEX recent ON sessions(updated_ns, id)")
                db.execute(
                    "CREATE TABLE messages(id TEXT REFERENCES sessions(id) ON DELETE CASCADE,"
                    " seq INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(id, seq))"
                )
                db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise ValueError(f"不支持的会话库版本 {version}")

            yield db

    def _report(self, key: str, revision: str, exc: ValueError) -> None:
        self.damaged[key] = revision
        self.warn(sanitize_diagnostic(f"跳过损坏的会话 [{key}]: {format_load_error(exc)}"))

    def _visible(self, key: str, header: str, revision: str) -> SessionMeta | None:
        if key in self.ephemeral or self.damaged.get(key) == revision:
            return None
        try:
            validate_profile_name(key)
            meta = SessionMeta.model_validate_json(header)
            if meta.id != key:
                raise ValueError("会话 ID 不匹配")
        except ValueError as exc:
            self._report(key, revision, exc)
            return None
        return meta if meta.profile in self.profiles or meta.profile in LEGACY_PROFILES else None

    def entries(self, key: str | None = None) -> list[tuple[SessionMeta, int]]:
        """按最近更新时间列出可恢复的会话，列表不查询消息表。"""
        if not self._ready():
            return []

        sql = "SELECT id, header, updated_ns, revision FROM sessions"
        if key is not None:
            sql += " WHERE id=?"
        result: list[tuple[SessionMeta, int]] = []
        with self.transaction() as db:
            rows = db.execute(sql + " ORDER BY updated_ns DESC, id DESC", () if key is None else (key,)).fetchall()

        for session_id, header, updated, revision in rows:
            if (meta := self._visible(session_id, header, revision)) is not None:
                result.append((meta, updated))
        return result

    def version(self, key: str, *, visible: bool = False) -> str | None:
        """查询持久化版本，包括缺少配置或尚未释放的临时会话。"""
        if not self._ready():
            return None

        with self.transaction() as db:
            row = db.execute("SELECT header,revision FROM sessions WHERE id=?", (key,)).fetchone()
            if row and (not visible or self._visible(key, *row)):
                return str(row[1])
            return None

    def load(self, key: str) -> tuple[Session, str] | None:
        """从同一快照物化完整可变列表。正文损坏时保留原行并隐藏该版本。"""
        if not self._ready():
            return None

        with self.transaction() as db:
            row = db.execute("SELECT header, revision, count FROM sessions WHERE id=?", (key,)).fetchone()
            if not row:
                return None
            header, revision, count = row
            try:
                session = Session.model_validate_json(header)
                cursor = db.execute("SELECT body FROM messages WHERE id=? ORDER BY seq", (key,))
                session.messages = [Message.model_validate_json(body) for (body,) in cursor]
                if session.id != key or len(session.messages) != count:
                    raise ValueError("会话 ID 或消息数不匹配")
                return session, revision
            except ValueError as exc:
                self._report(key, revision, exc)
                return None

    def page(self, key: str, before: int | None, limit: int) -> list[tuple[int, Message]]:
        """按消息序号向前翻页，结果按时间正序排列。"""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("每页消息数应为 1 至 1000 之间的整数")
        if before is not None and (isinstance(before, bool) or not isinstance(before, int) or not 0 <= before < 2**63):
            raise ValueError("分页游标应为有效的消息序号")
        if not self._ready():
            return []

        with self.transaction() as db:
            row = db.execute("SELECT header,revision FROM sessions WHERE id=?", (key,)).fetchone()
            if not row or self._visible(key, *row) is None:
                return []
            rows = db.execute(
                "SELECT seq,body FROM messages WHERE id=? AND seq<? ORDER BY seq DESC LIMIT ?",
                (key, 2**63 - 1 if before is None else before, limit),
            ).fetchall()
        try:
            return [(seq, Message.model_validate_json(body)) for seq, body in reversed(rows)]
        except ValidationError as exc:
            self._report(key, row[1], exc)
            raise ValueError("会话消息损坏，无法读取该页") from None

    def _compare(self, key: str, bodies: list[str]) -> tuple[list[tuple[str, str, int]], int | None]:
        """在读事务中逐行对照 SDK 可变列表，写入时再校验版本。"""
        with self.transaction() as db:
            rows = db.execute("SELECT seq, body FROM messages WHERE id=? ORDER BY seq", (key,))
            updates = [(new, key, seq) for new, (seq, old) in zip(bodies, rows, strict=False) if new != old]
            # 先迭代新列表，耗尽后游标恰好指向撤销的第一条旧消息。
            removed = rows.fetchone()
        return updates, removed[0] if removed else None

    def save(self, session: Session, revision: str | None = None) -> str:
        """保持 SDK 任意原地编辑语义，比较完整历史，只提交变更行。"""
        key = session.id
        bodies = [msg.model_dump_json(exclude_defaults=True) for msg in session.messages]
        header = session.model_dump_json(exclude={"messages"})
        # SDK 允许直接编辑历史消息。先在读事务中对照正文，写入前再确认版本未变。
        updates, first_removed_seq = self._compare(key, bodies) if revision else ([], None)

        # 每次提交都生成新版本，同 ID 删除重建后也不允许旧实例保存。
        token = uuid4().hex
        with self.transaction(write=True) as db:
            row = db.execute("SELECT revision,next_seq,count FROM sessions WHERE id=?", (key,)).fetchone()
            if (row[0] if row else None) != revision:
                raise RuntimeError("会话已变更或删除，请重新加载")

            # count 是旧消息数。删除尾部后不复用已分配的序号，新消息仍从 next_seq 开始。
            next_seq, count = row[1:] if row else (0, 0)
            added_count = max(0, len(bodies) - count)
            values = (header, time_ns(), token, next_seq + added_count, len(bodies))
            if row:
                db.execute(
                    "UPDATE sessions SET header=?,updated_ns=?,revision=?,next_seq=?,count=? WHERE id=?", (*values, key)
                )
            else:
                db.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?)", (key, *values))

            if first_removed_seq is not None:
                db.execute("DELETE FROM messages WHERE id=? AND seq>=?", (key, first_removed_seq))
            db.executemany("UPDATE messages SET body=? WHERE id=? AND seq=?", updates)
            db.executemany(
                "INSERT INTO messages VALUES (?,?,?)",
                ((key, seq, body) for seq, body in enumerate(bodies[count:], next_seq)),
            )
        return token

    def delete(self, key: str, revision: str) -> None:
        """只删除指定版本的会话，关联消息随同事务删除。"""
        with self.transaction(write=True) as db:
            if not db.execute("DELETE FROM sessions WHERE id=? AND revision=?", (key, revision)).rowcount:
                raise RuntimeError("会话已变更或删除，请重新加载")

    def restore_updated_ns(self, key: str, revision: str, updated_ns: int) -> bool:
        """仅在会话版本未变时恢复 `updated_ns`（用于无头续接首步无应答失败回滚排序）。"""
        if not self._ready():
            return False

        with self.transaction(write=True) as db:
            changed = db.execute(
                "UPDATE sessions SET updated_ns=? WHERE id=? AND revision=?",
                (updated_ns, key, revision),
            )
            return changed.rowcount == 1

    def _read_json(self, path: Path) -> Session:
        """校验旧文件及其依赖，不执行迁移或改写原件。"""
        if (
            path.is_symlink() or path.suffix.lower() != ".json"
            or path.name.lower() == "_index.json" or path.name.lower().startswith("connect_")
        ):
            raise ValueError("请选择会话 JSON 正文")

        try:
            session = Session.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            raise ValueError(f"会话格式无效: {format_load_error(exc)}") from None

        validate_profile_name(session.id)
        if session.profile not in self.profiles and session.profile not in LEGACY_PROFILES:
            raise ValueError(f"缺少会话配置 [{session.profile}]")
        if session.parent_id and (session.parent_id == session.id or not self.version(session.parent_id)):
            raise ValueError("请先导入有效的父会话")

        size = len(session.messages)
        if not 1 <= session.offset <= size or (session.offset > 1 and not session.summary):
            raise ValueError("会话摘要边界无效")
        validate_fork_prefix(session.messages, size)
        if session.summary:
            validate_fork_prefix(session.messages, session.offset)
        return session

    def import_json(self, path: Path, *, dry_run: bool) -> bool:
        """导入单份旧 Session，内容相同可重试，同 ID 不同内容拒绝覆盖。"""
        session = self._read_json(path)
        if self.version(session.id) is not None:
            old = self.load(session.id)
            if old is None:
                raise ValueError("同 ID 会话已损坏，无法导入")
            if old[0] != session:
                raise ValueError("相同 ID 的会话内容冲突")
            return False

        if not dry_run:
            self.save(session)
        return True


class SessionLease:
    """按会话持有非阻塞文件锁，进程退出时由系统释放，模型推理期间不占 SQLite 写事务。"""

    def __init__(self, store: SessionStore, key: str) -> None:
        """仅在首次实际写入或执行时创建锁文件。"""
        self.store = store
        self.key = key
        self._file: BinaryIO | None = None
        self._owner: int | None = None

    def start(self, revision: str | None, *, recovering: bool = False) -> None:
        """锁定后检查旧版本和上次中断留下的调用，失败时释放锁。"""
        directory = self.store.path.parent / "locks"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / hashlib.sha256(self.key.encode()).hexdigest()
        if directory.is_symlink() or path.is_symlink():
            raise ValueError("会话锁不能是符号链接")

        # 锁文件不随解锁删除，避免其他进程仍持有旧文件时出现两把锁。
        handle = path.open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("当前会话已有任务正在执行") from exc

        self._file = handle
        self._owner = threading.get_ident()
        try:
            if revision and self.store.pending(self.key, revision=revision) and not recovering:
                raise RuntimeError("工具执行结果未知，请先核对 pending_calls 并调用 acknowledge_pending 后重新加载")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """释放当前轮次的执行权。"""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._owner = None

    @contextmanager
    def writing(self, revision: str | None, *, recovering: bool = False) -> Iterator[None]:
        """当前轮次可以提交自己的结果。轮外保存和删除需单独竞争执行权。"""
        if self._owner == threading.get_ident():
            yield
            return

        lease = SessionLease(self.store, self.key)
        lease.start(revision, recovering=recovering)
        try:
            yield
        finally:
            lease.close()
