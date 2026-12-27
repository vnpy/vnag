"""
ACP v1 JSON-RPC 2.0 服务端主分发器与多会话生命周期管理。

初读建议先看 `AcpServer.serve_forever`（主读循环）、`_dispatch_frame`（四路分发）
与 `_handle_session_restore`（恢复期 `_busy_sessions` 独占与延迟发布）。
"""

import base64
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Final

from pydantic import ValidationError

from .. import __version__
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..object import ModelInfo, Profile, SessionMeta
from ..policy import is_same_directory
from .config import (
    DEFAULT_PROFILE_NAME,
    PermissionMode,
    resolve_default_model,
    resolve_profile,
)
from .bridge import is_mcp_sdk_available
from .protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    RESOURCE_NOT_FOUND,
    AcpRpcError,
    CancelRequestParams,
    InitializeParams,
    ListSessionsParams,
    NewSessionParams,
    PromptParams,
    RestoreSessionParams,
    SessionIdParams,
    SetConfigOptionParams,
    build_initialize_result,
    supports_elicitation_form,
)
from .session import AcpSession, session_attachment_dir, validate_session_cwd
from .transport import StdioJsonRpcTransport

_DEFAULT_LIST_PAGE_SIZE: Final[int] = 100  # `session/list` 默认单页最大返回条数
_CONTROL_WORKERS: Final[int] = 8  # 控制请求有界线程池大小（与独立 prompt 线程隔离）


class AcpServer:
    """
    标准 ACP v1 stdio 服务端。

    主读线程仅负责 NDJSON 帧解析、唤醒出站反向请求等待以及非阻塞取消分发；
    控制请求运行在有界线程池，每个 `session/prompt` 分配独立工作线程，
    确保长轮次推理、审批等待与控制指令不互相阻塞或死锁。
    """

    def __init__(
        self,
        engine: AgentEngine,
        transport: StdioJsonRpcTransport,
        *,
        default_gateway: str = "",
        default_model: str = "",
        default_profile: str = DEFAULT_PROFILE_NAME,
        permission_mode: PermissionMode = "auto_edits",
        enable_image: bool = False,
        owns_engine: bool = False,
        list_page_size: int = _DEFAULT_LIST_PAGE_SIZE,
    ) -> None:
        """初始化 ACP 服务端状态表与并发执行器。"""
        # 核心依赖与默认会话策略
        self._engine: AgentEngine = engine
        self._transport: StdioJsonRpcTransport = transport
        self._default_gateway: str = default_gateway or engine.default_gateway_name
        self._default_model: str = default_model
        self._default_profile: str = default_profile
        self._permission_mode: PermissionMode = permission_mode
        self._enable_image: bool = enable_image
        self._owns_engine: bool = owns_engine  # 仅 CLI 自建引擎为 True，shutdown 时一并关闭
        self._list_page_size: int = max(1, list_page_size)

        # 会话注册表与生命周期独占状态（统一由 _sessions_lock 保护）
        self._sessions_lock: threading.Lock = threading.Lock()
        self._sessions: dict[str, AcpSession] = {}  # 已发布可受理 prompt 的活跃会话
        self._busy_sessions: set[str] = set()  # 正在 load/resume/close/delete 的独占占位集
        self._prompt_threads: set[threading.Thread] = set()  # 活跃 prompt 独立工作线程
        self._control_futures: set[Future[None]] = set()  # 在途控制请求（EOF 时短暂排空）

        # 连接级缓存、协商能力与停机状态
        self._model_cache: dict[str, list[ModelInfo]] = {}  # 网关名 -> 已发现模型目录缓存
        self._supports_elicitation_form: bool = False
        self._closed: bool = False
        self._control_pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=_CONTROL_WORKERS,
            thread_name_prefix="vnag-acp-ctrl",
        )

    def serve_forever(self) -> None:
        """持续读取并分发 JSON-RPC 帧直至 stdin EOF，退出前执行停稳清理。"""
        try:
            while not self._closed:
                try:
                    message: dict[str, Any] | None = self._transport.read_message()
                except AcpRpcError as exc:
                    self._transport.send_error(None, exc.code, exc.message, data=exc.data)
                    continue

                if message is None:
                    break

                self._dispatch_frame(message)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """幂等停稳清理：先排空在途控制请求并取消在途轮次，再释放所有活跃会话与引擎资源。"""
        with self._sessions_lock:
            if self._closed:
                return
            in_flight_controls: list[Future[None]] = list(self._control_futures)

        # 在标记关闭前短暂排空已受理的控制请求（如管道批处理后紧跟 EOF 场景）
        if in_flight_controls:
            wait(in_flight_controls, timeout=5.0)

        with self._sessions_lock:
            if self._closed:
                return
            self._closed = True
            active_sessions: list[AcpSession] = list(self._sessions.values())
            self._sessions.clear()
            prompt_threads: list[threading.Thread] = list(self._prompt_threads)

        # 先强醒阻塞中的反向请求，再逐个关闭会话并等待 prompt 线程退出
        self._transport.cancel_all_pending("ACP 服务端正在关闭")
        for session in active_sessions:
            with suppress(Exception):
                session.close(wait_timeout=5.0)
        for thread in prompt_threads:
            thread.join(timeout=2.0)

        self._control_pool.shutdown(wait=False, cancel_futures=True)
        self._transport.close()
        if self._owns_engine:
            with suppress(Exception):
                self._engine.close()

    # --- JSON-RPC 帧分类与分发 ---

    def _dispatch_frame(self, frame: dict[str, Any]) -> None:
        """在主读线程上区分响应、通知与请求并路由执行（永不在此阻塞）。"""
        has_id: bool = "id" in frame and frame["id"] is not None
        has_method: bool = "method" in frame

        # 1. 客户端对服务端反向请求的响应（如 session/request_permission / elicitation/create）
        if has_id and not has_method:
            msg_id: Any = frame["id"]
            if isinstance(msg_id, int | str) and not isinstance(msg_id, bool):
                if "error" in frame and isinstance(frame["error"], dict):
                    self._transport.resolve_response(msg_id, error=frame["error"])
                else:
                    self._transport.resolve_response(msg_id, result=frame.get("result"))
            return

        method: Any = frame.get("method")
        if not isinstance(method, str) or not method:
            if has_id:
                self._transport.send_error(frame["id"], INVALID_REQUEST, "JSON-RPC 请求缺少有效的 method")
            return

        raw_params: Any = frame.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if has_id:
                self._transport.send_error(frame["id"], INVALID_PARAMS, "JSON-RPC params 必须为 JSON 对象")
            return

        # 2. 单向通知（按 JSON-RPC 2.0 规范永不回发响应）
        if not has_id:
            self._handle_notification(method, params)
            return

        msg_id = frame["id"]
        if not isinstance(msg_id, int | str) or isinstance(msg_id, bool):
            self._transport.send_error(None, INVALID_REQUEST, "JSON-RPC id 必须为整数或字符串")
            return

        # 3. `session/prompt` 在读线程立即占位并交给独立线程执行，防取消竞态且不饿死控制线程池
        if method == "session/prompt":
            self._start_prompt_request(msg_id, params)
            return

        # 4. 其他控制/生命周期请求提交至有界控制线程池，并登记以便 EOF 时有序排空
        future: Future[None] = self._control_pool.submit(self._run_control_request, msg_id, method, params)
        with self._sessions_lock:
            self._control_futures.add(future)
        future.add_done_callback(self._discard_control_future)

    def _discard_control_future(self, future: Future[None]) -> None:
        """控制请求完成后将其移出在途追踪集合。"""
        with self._sessions_lock:
            self._control_futures.discard(future)

    def _handle_notification(self, method: str, params: dict[str, Any]) -> None:
        """在主读线程非阻塞处理取消类通知，忽略未知通知。"""
        if method == "session/cancel":
            with suppress(ValidationError):
                parsed = SessionIdParams.model_validate(params)
                with self._sessions_lock:
                    session: AcpSession | None = self._sessions.get(parsed.sessionId)
                if session is not None:
                    session.cancel()
        elif method == "$/cancel_request":
            with suppress(ValidationError):
                parsed_cancel = CancelRequestParams.model_validate(params)
                target_id = parsed_cancel.requestId if parsed_cancel.requestId is not None else parsed_cancel.id
                if target_id is not None:
                    with self._sessions_lock:
                        candidates: list[AcpSession] = list(self._sessions.values())
                    for session in candidates:
                        if session.matches_inflight_request(target_id):
                            session.cancel()
                            break

    def _start_prompt_request(self, msg_id: int | str, params: dict[str, Any]) -> None:
        """校验 `session/prompt`、在读线程占位取消事件并派生专属工作线程执行。"""
        try:
            parsed: PromptParams = PromptParams.model_validate(params)
            session: AcpSession = self._require_session(parsed.sessionId)
            cancel_event: threading.Event = session.reserve_turn(msg_id)
        except ValidationError as exc:
            self._transport.send_error(msg_id, INVALID_PARAMS, f"参数校验失败: {exc.errors()[0]['msg']}")
            return
        except AcpRpcError as exc:
            self._transport.send_error(msg_id, exc.code, exc.message, data=exc.data)
            return

        def _worker() -> None:
            try:
                result: dict[str, Any] = session.execute_reserved_turn(parsed.prompt, cancel_event)
                self._transport.send_response(msg_id, result)
            except AcpRpcError as exc:
                self._transport.send_error(msg_id, exc.code, exc.message, data=exc.data)
            except Exception as exc:
                self._transport.send_error(
                    msg_id,
                    INTERNAL_ERROR,
                    sanitize_diagnostic(f"执行 session/prompt 异常: {type(exc).__name__}: {exc}"),
                )
            finally:
                with self._sessions_lock:
                    self._prompt_threads.discard(threading.current_thread())

        thread = threading.Thread(
            target=_worker,
            name=f"vnag-acp-prompt-{session.session_id[:12]}",
            daemon=True,
        )
        with self._sessions_lock:
            self._prompt_threads.add(thread)
        thread.start()

    def _run_control_request(self, msg_id: int | str, method: str, params: dict[str, Any]) -> None:
        """执行非 prompt 类控制请求并写回 JSON-RPC 响应。"""
        try:
            result = self._dispatch_control_method(method, params)
            sent = self._transport.send_response(msg_id, result)
        except ValidationError as exc:
            first_msg: str = str(exc.errors()[0].get("msg") or "invalid params")
            self._transport.send_error(msg_id, INVALID_PARAMS, f"参数校验失败: {first_msg}")
        except AcpRpcError as exc:
            self._transport.send_error(msg_id, exc.code, exc.message, data=exc.data)
        except Exception as exc:
            self._transport.send_error(
                msg_id,
                INTERNAL_ERROR,
                sanitize_diagnostic(f"处理 {method} 异常: {type(exc).__name__}: {exc}"),
            )
        else:
            if sent:
                self._announce_session_commands(method, result, params)

    def _announce_session_commands(self, method: str, result: dict[str, Any], params: dict[str, Any]) -> None:
        """会话请求返回后再发送命令发现通知，确保客户端已识别会话 ID。"""
        if self._engine.task_manager is None or method not in ("session/new", "session/load", "session/resume"):
            return

        session_id = result.get("sessionId", params.get("sessionId"))
        if not isinstance(session_id, str):
            return
        with self._sessions_lock:
            session = self._sessions.get(session_id)
        if session is not None:
            session.announce_task_commands()

    def _dispatch_control_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """将 ACP 控制方法路由至对应处理器。"""
        match method:
            case "initialize":
                return self._handle_initialize(InitializeParams.model_validate(params))
            case "authenticate":
                return {}
            case "session/new":
                return self._handle_session_new(NewSessionParams.model_validate(params))
            case "session/list":
                return self._handle_session_list(ListSessionsParams.model_validate(params))
            case "session/load":
                return self._handle_session_restore(RestoreSessionParams.model_validate(params), replay=True)
            case "session/resume":
                return self._handle_session_restore(RestoreSessionParams.model_validate(params), replay=False)
            case "session/close":
                return self._handle_session_close(SessionIdParams.model_validate(params))
            case "session/delete":
                return self._handle_session_delete(SessionIdParams.model_validate(params))
            case "session/set_config_option":
                return self._handle_set_config_option(SetConfigOptionParams.model_validate(params))
            case _:
                raise AcpRpcError(METHOD_NOT_FOUND, f"不支持的 ACP 方法: {method}")

    # --- 各 ACP 方法具体实现 ---

    def _handle_initialize(self, params: InitializeParams) -> dict[str, Any]:
        """协商协议版本回 v1 并记录客户端 `elicitation.form` 能力。"""
        self._supports_elicitation_form = supports_elicitation_form(params.clientCapabilities)
        mcp_ready: bool = is_mcp_sdk_available()
        return build_initialize_result(
            version=__version__,
            supports_image=self._enable_image,
            supports_mcp_http=mcp_ready,
            supports_mcp_sse=mcp_ready,
        )

    def _handle_session_new(self, params: NewSessionParams) -> dict[str, Any]:
        """创建新 ACP 会话并返回 `sessionId` 与完整 `configOptions`。"""
        self._assert_open()
        cwd: Path = validate_session_cwd(params.cwd)
        profile: Profile = resolve_profile(self._engine, self._default_profile)
        model_name: str = resolve_default_model(
            self._engine,
            self._default_gateway,
            preferred_model=self._default_model,
            cache=self._model_cache,
        )

        session: AcpSession = AcpSession.create_new(
            base_engine=self._engine,
            cwd=cwd,
            raw_mcp_servers=params.mcpServers,
            base_profile=profile,
            gateway_name=self._default_gateway,
            model_name=model_name,
            transport=self._transport,
            permission_mode=self._permission_mode,
            supports_elicitation_form=self._supports_elicitation_form,
            allow_image_prompts=self._enable_image,
            model_cache=self._model_cache,
        )

        close_due_to_shutdown: bool = False
        with self._sessions_lock:
            if self._closed:
                close_due_to_shutdown = True
            else:
                self._sessions[session.session_id] = session

        if close_due_to_shutdown:
            session.close()
            raise AcpRpcError(INTERNAL_ERROR, "服务端正在关闭")

        return {
            "sessionId": session.session_id,
            "configOptions": session.get_config_options(),
        }

    def _handle_session_list(self, params: ListSessionsParams) -> dict[str, Any]:
        """按更新时间倒序分页列出已持久化会话（排除探测期的未落盘内存会话）。"""
        self._assert_open()

        filter_cwd: str | None = None
        if params.cwd is not None:
            if not os.path.isabs(params.cwd):
                raise AcpRpcError(INVALID_PARAMS, f"cwd 必须为绝对路径: {params.cwd}")
            filter_cwd = params.cwd

        cursor: tuple[int, str] | None = _decode_cursor(params.cursor)
        entries = self._engine.list_persisted_sessions(sync=True)

        filtered: list[tuple[SessionMeta, int]] = []
        for meta, mtime_ns in entries:
            if not meta.cwd or not os.path.isabs(meta.cwd):
                continue
            if filter_cwd is not None and not is_same_directory(meta.cwd, filter_cwd):
                continue
            if cursor is not None:
                cursor_mtime_ns, cursor_session_id = cursor
                if mtime_ns > cursor_mtime_ns or (
                    mtime_ns == cursor_mtime_ns and meta.id >= cursor_session_id
                ):
                    continue
            filtered.append((meta, mtime_ns))

        page = filtered[: self._list_page_size]
        items: list[dict[str, Any]] = [
            self._build_session_list_item(meta, mtime_ns)
            for meta, mtime_ns in page
        ]

        response: dict[str, Any] = {"sessions": items}
        if len(filtered) > len(page) and page:
            last_meta, last_mtime_ns = page[-1]
            response["nextCursor"] = _encode_cursor(last_mtime_ns, last_meta.id)
        return response

    def _build_session_list_item(self, meta: SessionMeta, mtime_ns: int) -> dict[str, Any]:
        """将持久化会话元数据投影为标准 ACP `SessionInfo` 条目。"""
        info: dict[str, Any] = {
            "sessionId": meta.id,
            "cwd": meta.cwd,
        }
        if meta.name:
            info["title"] = meta.name
        if updated_at := _format_iso_timestamp(mtime_ns):
            info["updatedAt"] = updated_at

        info["_meta"] = {
            "vnag/profile": meta.profile,
            "vnag/gateway": meta.gateway_name or self._engine.default_gateway_name,
            "vnag/model": meta.model,
        }
        return info

    def _handle_session_restore(
        self,
        params: RestoreSessionParams,
        *,
        replay: bool,
    ) -> dict[str, Any]:
        """执行 `session/load`（带回放）或 `session/resume`（静默恢复），防止并发重复激活或删关竞态。"""
        self._assert_open()
        cwd: Path = validate_session_cwd(params.cwd)
        session_id: str = params.sessionId

        # 阶段 1：在锁内独占 _busy_sessions，阻止并发 load/resume/close/delete 重入同一会话
        with self._sessions_lock:
            if self._closed:
                raise AcpRpcError(INTERNAL_ERROR, "ACP 服务端已关闭")
            if session_id in self._sessions or session_id in self._busy_sessions:
                raise AcpRpcError(INVALID_PARAMS, f"会话已处于活跃或生命周期切换中: {session_id}")
            self._busy_sessions.add(session_id)

        session: AcpSession | None = None
        published: bool = False
        try:
            # 阶段 2：在锁外恢复实例并完成历史回放或状态同步（期间对 prompt 保持不可见）
            session = AcpSession.restore_existing(
                base_engine=self._engine,
                session_id=session_id,
                cwd=cwd,
                raw_mcp_servers=params.mcpServers,
                transport=self._transport,
                permission_mode=self._permission_mode,
                supports_elicitation_form=self._supports_elicitation_form,
                allow_image_prompts=self._enable_image,
                model_cache=self._model_cache,
            )
            if replay:
                session.replay_history()
            else:
                session.sync_resume_state()

            # 阶段 3：同一临界区内原子发布会话并解除独占占位
            with self._sessions_lock:
                if self._closed:
                    raise AcpRpcError(INTERNAL_ERROR, "服务端正在关闭")
                self._sessions[session_id] = session
                self._busy_sessions.discard(session_id)
                published = True
        finally:
            if not published:
                # 失败或停机时先在独占期内完成锁外关闭与实例释放，再解除 _busy_sessions 占用
                if session is not None:
                    with suppress(Exception):
                        session.close()
                with self._sessions_lock:
                    self._busy_sessions.discard(session_id)

        return {"configOptions": session.get_config_options()}

    def _handle_session_close(self, params: SessionIdParams) -> dict[str, Any]:
        """幂等关闭活跃会话（释放内存与 MCP 连接，保留磁盘历史供后续恢复）。"""
        self._assert_open()
        session_id: str = params.sessionId

        with self._sessions_lock:
            if session_id in self._busy_sessions:
                raise AcpRpcError(INVALID_PARAMS, f"会话正在执行其他生命周期操作: {session_id}")
            self._busy_sessions.add(session_id)
            session: AcpSession | None = self._sessions.pop(session_id, None)

        try:
            if session is not None:
                session.close()
        finally:
            with self._sessions_lock:
                self._busy_sessions.discard(session_id)

        return {}

    def _handle_session_delete(self, params: SessionIdParams) -> dict[str, Any]:
        """停止活跃会话，按版本删除已提交记录，再清理图片附件目录。"""
        self._assert_open()
        session_id: str = params.sessionId

        with self._sessions_lock:
            if session_id in self._busy_sessions:
                raise AcpRpcError(INVALID_PARAMS, f"会话正在执行其他生命周期操作: {session_id}")
            self._busy_sessions.add(session_id)
            session: AcpSession | None = self._sessions.pop(session_id, None)

        try:
            if session is not None:
                session.close(disable_save=True, release_agent=False)

            try:
                self._engine.delete_agent(session_id)
            except BaseException:
                if session is not None:
                    # 放弃旧缓存后，客户端可以重新加载另一端提交的版本。
                    self._engine.release_agent(session_id, disable_save=True)
                raise

            attachment_dir: Path | None = session_attachment_dir(self._engine.home_dir, session_id)
            if attachment_dir is not None and attachment_dir.exists():
                try:
                    shutil.rmtree(attachment_dir)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise AcpRpcError(
                        INTERNAL_ERROR,
                        sanitize_diagnostic(f"清理会话附件目录失败: {type(exc).__name__}: {exc}"),
                    ) from exc
        finally:
            with self._sessions_lock:
                self._busy_sessions.discard(session_id)

        return {}

    def _handle_set_config_option(self, params: SetConfigOptionParams) -> dict[str, Any]:
        """串行修改会话配置并返回最新完整 `configOptions`。"""
        self._assert_open()
        session: AcpSession = self._require_session(params.sessionId)
        return {"configOptions": session.set_config_option(params.configId, params.value)}

    def _require_session(self, session_id: str) -> AcpSession:
        """按 ID 查找活跃会话，缺失时抛出 RESOURCE_NOT_FOUND（-32002）。"""
        with self._sessions_lock:
            session: AcpSession | None = self._sessions.get(session_id)
        if session is None:
            raise AcpRpcError(RESOURCE_NOT_FOUND, f"未找到活跃会话: {session_id}")
        return session

    def _assert_open(self) -> None:
        """校验服务端尚未进入停机状态。"""
        if self._closed:
            raise AcpRpcError(INTERNAL_ERROR, "ACP 服务端已关闭")


# --- 分页游标与时间格式化辅助 ---


def _encode_cursor(mtime_ns: int, session_id: str) -> str:
    """将 `(mtime_ns, session_id)` 编码为不透明的 base64url 分页游标。"""
    raw: bytes = json.dumps([mtime_ns, session_id], separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(raw_cursor: str | None) -> tuple[int, str] | None:
    """解码并校验分页游标；格式非法时抛出 INVALID_PARAMS。"""
    if raw_cursor is None:
        return None

    if not raw_cursor or any(
        ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        for ch in raw_cursor
    ):
        raise AcpRpcError(INVALID_PARAMS, "session/list cursor 格式非法")

    try:
        padded: str = raw_cursor + ("=" * (-len(raw_cursor) % 4))
        decoded: Any = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if (
            not isinstance(decoded, list)
            or len(decoded) != 2
            or not isinstance(decoded[0], int)
            or isinstance(decoded[0], bool)
            or decoded[0] < 0
            or not isinstance(decoded[1], str)
            or not decoded[1]
        ):
            raise ValueError("invalid cursor tuple")
        return decoded[0], decoded[1]
    except Exception as exc:
        raise AcpRpcError(INVALID_PARAMS, "session/list cursor 格式非法") from exc


def _format_iso_timestamp(mtime_ns: int) -> str | None:
    """将纳秒时间戳格式化为 RFC 3339 UTC 字符串。"""
    if mtime_ns <= 0:
        return None

    timestamp: datetime = datetime.fromtimestamp(mtime_ns / 1_000_000_000, tz=UTC)
    return timestamp.isoformat().replace("+00:00", "Z")
