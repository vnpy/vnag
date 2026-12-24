"""Profile 文件名安全校验与 Session 元数据索引存储辅助。"""

from collections.abc import Callable
from contextlib import suppress
import os
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, Field, ValidationError

from .gateway import sanitize_diagnostic
from .object import Profile, Session, SessionMeta
from .utility import write_text_atomic

if TYPE_CHECKING:
    from .agent import TaskAgent

SESSION_INDEX_FILENAME: Final[str] = "_index.json"  # 可重建会话元数据索引文件名
_SESSION_INDEX_VERSION: Final[int] = 1  # 索引格式版本，不匹配时自动全量重建

_WINDOWS_RESERVED_NAMES: Final[frozenset[str]] = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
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
    if (sys.platform == "win32" and os.path.isreserved(name)) or stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Profile 名称不能使用系统保留设备名: {name!r}")
    return name


def session_to_meta(session: Session) -> SessionMeta:
    """从完整 Session 提取轻量列表元数据。"""
    return SessionMeta(
        id=session.id,
        profile=session.profile,
        name=session.name,
        gateway_name=session.gateway_name,
        model=session.model,
        parent_id=session.parent_id,
        cwd=session.cwd,
    )


def format_load_error(exc: Exception) -> str:
    """格式化会话解析错误摘要，严禁包含原始消息正文或用户对话内容。"""
    if isinstance(exc, ValidationError):
        items: list[str] = [
            f"{'.'.join(str(part) for part in err.get('loc', ())) or '<root>'}({err.get('type', 'invalid')})"
            for err in exc.errors(include_input=False, include_context=False, include_url=False)[:3]  # 剥离输入值防敏感对话泄露，最多取前 3 项
        ]
        return f"ValidationError: {'; '.join(items) if items else 'validation_error'}"
    return type(exc).__name__


class _SessionIndexEntry(BaseModel):
    """单个会话文件的磁盘指纹与轻量元数据。"""

    mtime_ns: int  # 文件最后修改时间（纳秒），用于变更校验
    size: int  # 文件字节数，与 mtime_ns 共同构成磁盘指纹
    meta: SessionMeta  # 缓存的轻量元数据，避免列表阶段解析正文


class _SessionIndex(BaseModel):
    """session/_index.json 持久化结构，损坏或版本不匹配时可全量重建。"""

    version: int = _SESSION_INDEX_VERSION
    sessions: dict[str, _SessionIndexEntry] = Field(default_factory=dict)


class SessionIndexStore:
    """管理 session/ 目录下轻量可重建元数据索引与按需单会话读写。"""

    def __init__(self, session_dir: Path, *, lock: "threading.RLock | None" = None) -> None:
        """初始化索引存储（纯内存构造，不触碰磁盘）。"""
        self.session_dir: Path = session_dir
        self._lock: threading.RLock = lock if lock is not None else threading.RLock()  # 可重入锁，支持与宿主引擎共享写锁

        self._metas: dict[str, SessionMeta] = {}  # 当前进程可见会话元数据（session_id -> meta）
        self._paths: dict[str, Path] = {}  # 当前进程可见会话可信路径（session_id -> path）
        self._ephemeral_ids: set[str] = set()  # 免常驻列表曝光的临时会话 ID 集合
        self._index: _SessionIndex = _SessionIndex()  # 内存镜像，与 _index.json 保持同步

    @property
    def index_path(self) -> Path:
        """返回索引文件路径。"""
        return self.session_dir / SESSION_INDEX_FILENAME

    def _read_index(self) -> tuple[_SessionIndex, bool]:
        """读取已有索引文件；缺失、损坏或版本不匹配时返回空索引与重建标志。"""
        if not self.index_path.is_file():
            return _SessionIndex(), True
        try:
            index: _SessionIndex = _SessionIndex.model_validate_json(self.index_path.read_bytes())
        except Exception:
            return _SessionIndex(), True
        if index.version != _SESSION_INDEX_VERSION:
            return _SessionIndex(), True
        return index, False

    def _persist_index(self) -> None:
        """将索引以紧凑 JSON 原子写盘；无任何持久化条目时清理旧索引文件。"""
        if not self._index.sessions:
            with suppress(OSError):
                self.index_path.unlink(missing_ok=True)
            return

        with suppress(OSError):  # 索引属可重建缓存，落盘失败不阻断主流程
            write_text_atomic(self.index_path, self._index.model_dump_json())

    def sync(self, profiles: dict[str, Profile], *, warn: Callable[[str], None]) -> None:
        """校准索引：未变更文件复用缓存，新增/变更按需解析，跳过孤儿与损坏会话。"""
        warnings: list[str] = []
        with self._lock:
            self._metas.clear()
            self._paths.clear()
            self._index = _SessionIndex()

            if not self.session_dir.is_dir():
                return

            disk_files: list[Path] = sorted(
                path for path in self.session_dir.glob("*.json") if path.name != SESSION_INDEX_FILENAME
            )
            if not disk_files:
                self._persist_index()
                return

            cached, dirty = self._read_index()
            rebuilt: dict[str, _SessionIndexEntry] = {}

            for file_path in disk_files:
                try:
                    stat = file_path.stat()
                except OSError:
                    continue

                entry: _SessionIndexEntry | None = cached.sessions.get(file_path.name)
                if entry is None or entry.mtime_ns != stat.st_mtime_ns or entry.size != stat.st_size:  # 磁盘指纹变更时才反序列化正文
                    dirty = True
                    try:
                        session: Session = Session.model_validate_json(file_path.read_bytes())
                    except Exception as exc:
                        warnings.append(sanitize_diagnostic(f"跳过损坏的会话文件 [{file_path.name}]: {format_load_error(exc)}"))
                        continue
                    entry = _SessionIndexEntry(mtime_ns=stat.st_mtime_ns, size=stat.st_size, meta=session_to_meta(session))

                rebuilt[file_path.name] = entry

                # 孤儿会话仍写入索引缓存以避免下次重复解析，但不发布到当前可见列表
                meta: SessionMeta = entry.meta
                if meta.profile not in profiles:
                    warnings.append(sanitize_diagnostic(f"跳过孤儿会话 [{meta.id}]：关联配置 [{meta.profile}] 不存在"))
                    continue
                self._metas[meta.id] = meta
                self._paths[meta.id] = file_path

            if len(rebuilt) != len(cached.sessions):  # 条目总数变化说明存在移除或损坏文件，须回写索引
                dirty = True
            self._index = _SessionIndex(sessions=rebuilt)
            if dirty:
                self._persist_index()

        # 在释放索引锁后再触发外部日志回调，避免持锁执行回调
        for message in warnings:
            warn(message)

    def mark_ephemeral(self, session_id: str) -> None:
        """标记免常驻注册的临时会话 ID，落盘时仅更新缓存而不发布到当前引擎可见列表。"""
        with self._lock:
            self._ephemeral_ids.add(session_id)

    def clear_ephemeral(self, session_id: str) -> None:
        """清除临时会话标记。"""
        with self._lock:
            self._ephemeral_ids.discard(session_id)

    def save_agent_session(
        self,
        agent: "TaskAgent",
        *,
        write_fn: Callable[[str | Path, str], None] = write_text_atomic,
    ) -> None:
        """在锁保护下原子保存会话并同步索引，防止与 delete_agent 交错复活已删会话。"""
        with self._lock:
            if not agent.save:  # 锁内二次检查，防止与 delete_known_session 竞态复活已删会话
                return
            file_path: Path = self.session_dir / f"{agent.session.id}.json"
            write_fn(file_path, agent.session.model_dump_json(indent=4))
            self._record_saved(agent.session, file_path, visible=agent.session.id not in self._ephemeral_ids)

    def _record_saved(self, session: Session, file_path: Path, *, visible: bool) -> None:
        """持锁增量更新索引条目并落盘；仅 visible=True 时发布至当前引擎可见集合。"""
        try:
            stat = file_path.stat()
        except OSError:
            return

        meta: SessionMeta = session_to_meta(session)
        if visible:
            self._metas[session.id] = meta
            self._paths[session.id] = file_path

        self._index.sessions[file_path.name] = _SessionIndexEntry(mtime_ns=stat.st_mtime_ns, size=stat.st_size, meta=meta)
        self._persist_index()

    def hide_profile(self, profile_name: str) -> None:
        """当 Profile 被删除后，将依赖该 Profile 的未物化条目移出可见元数据（保留磁盘正文）。"""
        with self._lock:
            stale_ids: list[str] = [session_id for session_id, meta in self._metas.items() if meta.profile == profile_name]
            for session_id in stale_ids:
                self._metas.pop(session_id, None)
                self._paths.pop(session_id, None)

    def hide_session(self, session_id: str) -> None:
        """将单个失效会话移出当前进程可见索引（保留磁盘文件）。"""
        with self._lock:
            self._metas.pop(session_id, None)
            self._paths.pop(session_id, None)

    def contains(self, session_id: str) -> bool:
        """判断会话 ID 是否已存在于当前可见元数据索引中。"""
        with self._lock:
            return session_id in self._metas

    def get_meta(self, session_id: str) -> SessionMeta | None:
        """返回指定会话的元数据深拷贝（不触碰会话正文）。"""
        with self._lock:
            meta: SessionMeta | None = self._metas.get(session_id)
            return meta.model_copy(deep=True) if meta is not None else None

    def snapshot_metas(self) -> dict[str, SessionMeta]:
        """返回全部索引元数据的深拷贝快照。"""
        with self._lock:
            return {session_id: meta.model_copy(deep=True) for session_id, meta in self._metas.items()}

    def snapshot_entries(self) -> list[tuple[SessionMeta, int]]:
        """返回全部持久化可见会话的 `(SessionMeta, mtime_ns)` 快照。"""
        with self._lock:
            result: list[tuple[SessionMeta, int]] = []
            for session_id, meta in self._metas.items():
                path: Path | None = self._paths.get(session_id)
                entry: _SessionIndexEntry | None = self._index.sessions.get(path.name) if path is not None else None
                mtime_ns: int = entry.mtime_ns if entry is not None else 0
                result.append((meta.model_copy(deep=True), mtime_ns))
            return result

    def session_ids(self) -> list[str]:
        """返回索引中全部已知可见会话 ID 列表。"""
        with self._lock:
            return list(self._metas.keys())

    def _hide_and_warn(self, session_id: str, message: str, warn: Callable[[str], None] | None) -> None:
        """隐藏失效会话条目并输出脱敏诊断告警。"""
        self.hide_session(session_id)
        if warn is not None:
            warn(sanitize_diagnostic(message))

    def load_session(
        self,
        session_id: str,
        *,
        profiles: dict[str, Profile],
        warn: Callable[[str], None] | None = None,
    ) -> tuple[Session, Profile] | None:
        """在锁外按需读取并校验单会话 JSON 与关联 Profile；失效条目自动剔除并脱敏告警。"""
        with self._lock:
            file_path: Path | None = self._paths.get(session_id) if session_id in self._metas else None
            if file_path is None:
                return None

        try:
            raw_bytes: bytes = file_path.read_bytes()  # 锁外读取与解析正文，避免阻塞并发查询
        except FileNotFoundError:  # 文件已被外部删除，静默清理内存与索引条目
            with self._lock:
                self._metas.pop(session_id, None)
                self._paths.pop(session_id, None)
                self._index.sessions.pop(file_path.name, None)
                self._persist_index()
            return None
        except OSError as exc:
            self._hide_and_warn(session_id, f"读取会话文件失败 [{file_path.name}]: {format_load_error(exc)}", warn)
            return None

        try:
            session: Session = Session.model_validate_json(raw_bytes)
        except Exception as exc:
            self._hide_and_warn(session_id, f"跳过损坏的会话文件 [{file_path.name}]: {format_load_error(exc)}", warn)
            return None

        profile: Profile | None = profiles.get(session.profile)
        if profile is None:
            self._hide_and_warn(session_id, f"跳过孤儿会话 [{session.id}]：关联配置 [{session.profile}] 不存在", warn)
            return None

        return session, profile

    def delete_known_session(self, session_id: str, *, registered_agent: "TaskAgent | None") -> bool:
        """仅删除已知会话对应的可信磁盘文件：先删文件失败保状态，成功后再清索引并禁用原实例写盘。"""
        with self._lock:
            known_path: Path | None = self._paths.get(session_id)
            if registered_agent is None and session_id not in self._metas:
                return False

            target_path: Path | None = known_path
            if target_path is None and registered_agent is not None and registered_agent.save:
                target_path = self.session_dir / f"{registered_agent.session.id}.json"

            # 先删除磁盘文件；若发生权限/占用错误，直接向上抛出并完整保留内存状态供重试
            if target_path is not None:
                target_path.unlink(missing_ok=True)
            if registered_agent is not None:
                registered_agent.save = False

            self._metas.pop(session_id, None)
            self._paths.pop(session_id, None)
            self._ephemeral_ids.discard(session_id)

            removed_keys: list[str] = [
                file_name
                for file_name, entry in self._index.sessions.items()
                if (target_path is not None and file_name == target_path.name) or entry.meta.id == session_id
            ]
            if removed_keys:
                for key in removed_keys:
                    self._index.sessions.pop(key, None)
                self._persist_index()
            return True
