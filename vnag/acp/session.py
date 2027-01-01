"""
单个 ACP 会话生命周期、多模态内容准入、审批与表单提问桥接、流式执行与恢复回放。

初读建议先看 `AcpSession.create_new` / `restore_existing`（创建与恢复）、
`set_config_option`（配置切换）与 `execute_reserved_turn`（单轮流式执行）；
并发锁顺序约定见 `AcpSession` 类说明。
"""

import base64
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext, suppress
from functools import partial
import hashlib
import ntpath
import os
from pathlib import Path
import re
import threading
from typing import Any, Final, Self

from ..agent import TaskAgent
from ..host.bootstrap import is_read_only_tool_call, is_workspace_edit_tool_call
from ..host.preview import escalation_summary, tool_failed
from ..host.tasks import background_approval
from ..compaction import CONTEXT_UPDATE_PREFIX, is_context_update_message, is_internal_user_message, resolve_model_info
from ..constant import FATAL_WARNING_CODES, AttachmentKind, DeltaEvent, FinishReason, Role, WarningCode
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..interaction import AskPayload, declare_ask_handler, get_cancel_check
from ..mcp import McpManager
from ..object import Attachment, Message, ModelInfo, Profile, ToolCall, ToolError, Usage
from ..policy import (
    PathPolicy,
    PermissionDecision,
    evaluate_tool_permission,
    is_same_directory,
    matches_workspace_policy,
)
from ..profile import is_dynamic_prompt_profile, resolve_session_prompt
from ..image import IMAGE_MAX_BYTES, inspect_image_bytes
from ..window import WindowEngine
from .config import (
    PLAN_READ_ONLY_TOOLS,
    DEFAULT_REASONING_VALUE,
    MODE_CONFIG_ID,
    MODEL_CONFIG_ID,
    PERMISSION_CONFIG_ID,
    PLAN_MODE_EXIT_NOTICE,
    PLAN_MODE_SUFFIX,
    PROFILE_CONFIG_ID,
    PROJECT_INSTRUCTIONS_CONFIG_ID,
    REASONING_CONFIG_ID,
    VALID_PERMISSION_MODES,
    PermissionMode,
    SessionMode,
    apply_project_instructions_option,
    build_config_options,
    build_project_instructions_option,
    derive_session_profile,
)
from .bridge import mount_session_mcp
from .protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    RESOURCE_NOT_FOUND,
    AcpRpcError,
    extract_permission_option,
    extract_prompt_text,
)
from .tasks import subscribe_task_notices, task_command_output, task_commands_update
from .transport import StdioJsonRpcTransport
from .updates import (
    AcpTurnTracer,
    RecoverySummary,
    build_usage_payload,
    classify_tool_kind,
    describe_tool_call,
    extract_default_title,
    extract_latest_plan,
    extract_tool_locations,
    format_tool_output_text,
    iter_replay_messages,
    pop_matching_tool_call,
    sanitize_tool_input,
)

# 初筛 base64 字符集与填充格式（拒绝空白与非规范填充），后续由 b64decode 复核
_CANONICAL_BASE64_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$"
)

_IMAGE_MIME_TO_EXT: Final[dict[str, str]] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_PERMISSION_OPTIONS: Final[list[dict[str, str]]] = [
    {"optionId": "allow_once", "name": "允许本次", "kind": "allow_once"},
    {"optionId": "allow_always", "name": "本会话始终允许此类工具", "kind": "allow_always"},
    {"optionId": "reject_once", "name": "拒绝本次", "kind": "reject_once"},
    {"optionId": "reject_always", "name": "本会话始终拒绝此类工具", "kind": "reject_always"},
]


def session_attachment_dir(home_dir: Path, session_id: str) -> Path | None:
    """安全解析指定会话的持久化附件目录；拒绝非法名、保留设备名、符号链接与跨会话别名。"""
    if (
        not session_id
        or session_id in (".", "..")
        or "/" in session_id
        or "\\" in session_id
        or "\x00" in session_id
        or ":" in session_id
        or session_id[-1] in (" ", ".")
        or ntpath.isreserved(session_id)
    ):
        return None

    home_resolved: Path = home_dir.resolve()
    root_raw: Path = home_resolved / "acp_attachments"
    if root_raw.is_symlink():
        return None

    root_resolved: Path = root_raw.resolve()
    if root_resolved != root_raw:
        return None

    target_raw: Path = root_resolved / session_id
    if target_raw.is_symlink():
        return None

    target_resolved: Path = target_raw.resolve()
    if target_resolved != target_raw:
        return None

    return target_raw


def validate_session_cwd(raw_cwd: str) -> Path:
    """校验 ACP `cwd` 为已存在的绝对目录路径并返回其规范物理路径。"""
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        raise AcpRpcError(INVALID_PARAMS, "cwd 不能为空")
    if not os.path.isabs(raw_cwd):
        raise AcpRpcError(INVALID_PARAMS, f"cwd 必须为绝对路径: {raw_cwd}")

    resolved: Path = Path(os.path.realpath(raw_cwd))
    if not resolved.exists() or not resolved.is_dir():
        raise AcpRpcError(INVALID_PARAMS, f"cwd 目录不存在: {raw_cwd}")

    return resolved


class AcpSession:
    """
    单个活跃 ACP 会话的完整运行时封装。

    管理该会话专属的 `PathPolicy`、隔离 `McpManager`、派生 `Profile`、`TaskAgent`、
    串行配置切换、审批与表单提问桥接，以及带轮次取消令牌的流式执行闭环。

    锁顺序约定：
    - `_config_lock -> _turn_lock`（配置变更必须先持 `_config_lock` 再持 `_turn_lock`，禁止反向获取）；
    - `_emit_lock` 仅用于串行出站 `session/update` 与关闭静默边界，持锁期间绝不调用 `cancel()`，
      避免与 `_turn_lock` 交叉死锁。
    """

    def __init__(
        self,
        *,
        base_engine: AgentEngine,
        session_engine: AgentEngine,
        mcp_manager: McpManager | None,
        mcp_tool_names: tuple[str, ...],
        agent: TaskAgent,
        base_profile: Profile,
        cwd: Path,
        path_policy: PathPolicy,
        transport: StdioJsonRpcTransport,
        permission_mode: PermissionMode,
        supports_elicitation_form: bool,
        allow_image_prompts: bool,
        model_cache: dict[str, list[ModelInfo]],
        persisted: bool,
        mode: SessionMode = "default",
    ) -> None:
        """绑定会话核心对象、回调桥接与延迟日志 Tracer。"""
        # 引擎视图、隔离 MCP 与底层 TaskAgent
        self._base_engine: AgentEngine = base_engine
        self._session_engine: AgentEngine = session_engine
        self._mcp_manager: McpManager | None = mcp_manager
        self._mcp_tool_names: tuple[str, ...] = mcp_tool_names
        self.agent: TaskAgent = agent
        self._base_profile: Profile = base_profile
        self.cwd: Path = cwd
        self.path_policy: PathPolicy = path_policy

        # 连接级传输、能力协商与权限策略
        self._transport: StdioJsonRpcTransport = transport
        self._permission_mode: PermissionMode = permission_mode
        self._supports_elicitation_form: bool = supports_elicitation_form
        self._allow_image_prompts: bool = allow_image_prompts
        self._model_cache: dict[str, list[ModelInfo]] = model_cache

        # 会话模式、持久化标记与关闭后静默开关
        self._mode: SessionMode = mode
        self._persisted: bool = persisted
        self._closed: bool = False
        self._silence_updates: bool = False  # close() 完成后置 True，屏蔽迟到线程的 session/update
        self._emit_lock: threading.Lock = threading.Lock()

        # 本会话审批记忆（仅内存态，关闭即清空）
        self._approved_tools: set[str] = set()
        self._denied_tools: set[str] = set()

        # 并发锁与单会话在途轮次状态（锁序：_config_lock -> _turn_lock）
        self._config_lock: threading.Lock = threading.Lock()
        self._turn_lock: threading.Lock = threading.Lock()
        self._turn_active: bool = False
        self._turn_cancel: threading.Event | None = None
        self._turn_request_id: int | str | None = None
        self._pending_permissions: dict[object, threading.Event] = {}  # 在途审批 token -> 发起轮次的取消事件
        self._turn_done: threading.Event = threading.Event()
        self._turn_done.set()

        # 最近一次 configOptions 构建出的路由反查表与有效推理档位
        self._model_choice_map: dict[str, tuple[str, str]] = {}
        self._valid_efforts: list[str] = []

        # 绑定回调与延迟初始化 ACP Tracer（探测阶段不创建磁盘日志文件）
        self._tracer: AcpTurnTracer = AcpTurnTracer(
            session_id=agent.id,
            profile_name=base_profile.name,
            cwd=cwd,
            log_dir=base_engine.log_dir,
            emit_update=self._emit_update,
            context_window_getter=self._resolve_context_window,
            on_transport_error=self.cancel,
        )
        self.agent.approve = self._approve_tool
        self.agent.approve_file_escalation = partial(self._approve_tool, escalation=True)
        self.agent.ask_handler = self._handle_ask_user
        self.agent.on_subagent_progress = self._tracer.on_subagent_progress
        self.agent.background_approval = self._background_approval
        self.agent.tracer = self._tracer
        self._unsubscribe_tasks: Callable[[], None] | None = subscribe_task_notices(
            agent, partial(self._emit_update, cancel_on_failure=False),
        )

    @property
    def session_id(self) -> str:
        """返回会话唯一 ID。"""
        return self.agent.id

    def announce_task_commands(self) -> None:
        """发布当前会话的后台任务命令。"""
        if self.agent.engine.task_manager is not None:
            self._emit_update(task_commands_update(), cancel_on_failure=False)

    @classmethod
    def create_new(
        cls,
        *,
        base_engine: AgentEngine,
        cwd: Path,
        raw_mcp_servers: Sequence[dict[str, Any]],
        base_profile: Profile,
        gateway_name: str,
        model_name: str,
        transport: StdioJsonRpcTransport,
        permission_mode: PermissionMode,
        supports_elicitation_form: bool,
        allow_image_prompts: bool,
        model_cache: dict[str, list[ModelInfo]],
    ) -> Self:
        """新建 ACP 会话：初始不写盘也不建日志，待首个真实 prompt 时持久化。"""
        policy: PathPolicy = PathPolicy(cwd=cwd, home_dir=base_engine.home_dir)
        session_engine, mcp_manager, mcp_tool_names = mount_session_mcp(
            base_engine, raw_mcp_servers, session_cwd=str(cwd)
        )

        try:
            effective_profile: Profile = derive_session_profile(
                base_profile,
                cwd=cwd,
                allow_ask_user=supports_elicitation_form,
                mcp_tool_names=mcp_tool_names,
                plan_mode=False,
            )
            # 首次实际对话前不创建会话数据库。
            ask_scope = declare_ask_handler() if supports_elicitation_form else nullcontext()
            with ask_scope:
                agent: TaskAgent = session_engine.create_agent(
                    effective_profile,
                    save=False,
                    gateway_name=gateway_name,
                    path_policy=policy,
                    register=True,
                )
            agent.session.cwd = str(cwd)
            if model_name:
                agent.set_model(model_name)

            return cls(
                base_engine=base_engine,
                session_engine=session_engine,
                mcp_manager=mcp_manager,
                mcp_tool_names=mcp_tool_names,
                agent=agent,
                base_profile=base_profile,
                cwd=cwd,
                path_policy=policy,
                transport=transport,
                permission_mode=permission_mode,
                supports_elicitation_form=supports_elicitation_form,
                allow_image_prompts=allow_image_prompts,
                model_cache=model_cache,
                persisted=False,
            )
        except BaseException:
            if mcp_manager is not None:
                mcp_manager.close()
            raise

    @classmethod
    def restore_existing(
        cls,
        *,
        base_engine: AgentEngine,
        session_id: str,
        cwd: Path,
        raw_mcp_servers: Sequence[dict[str, Any]],
        transport: StdioJsonRpcTransport,
        permission_mode: PermissionMode,
        supports_elicitation_form: bool,
        allow_image_prompts: bool,
        model_cache: dict[str, list[ModelInfo]],
    ) -> Self:
        """从持久化存储恢复既有会话：校验目录一致、挂接本次 MCP 并完整重绑审批与提问回调。"""
        meta = base_engine.get_session_meta(session_id)
        if meta is None:
            raise AcpRpcError(RESOURCE_NOT_FOUND, f"会话不存在: {session_id}")
        if (
            meta.cwd and not is_same_directory(meta.cwd, str(cwd))
            or isinstance(base_engine, WindowEngine) and (not meta.cwd or not Path(meta.cwd).is_absolute())
        ):
            raise AcpRpcError(INVALID_PARAMS, f"会话工作目录不匹配: 期望 {meta.cwd or '未绑定'}，实际 {cwd}")

        policy: PathPolicy = PathPolicy(cwd=cwd, home_dir=base_engine.home_dir)
        session_engine, mcp_manager, mcp_tool_names = mount_session_mcp(
            base_engine, raw_mcp_servers, session_cwd=str(cwd)
        )

        try:
            agent: TaskAgent | None = session_engine.get_agent(session_id, path_policy=policy)
            if agent is None:
                raise AcpRpcError(RESOURCE_NOT_FOUND, f"无法加载会话: {session_id}")
            if agent.session.cwd and not is_same_directory(agent.session.cwd, str(cwd)):
                base_engine.release_agent(session_id)
                raise AcpRpcError(INVALID_PARAMS, f"会话工作目录不匹配: {cwd}")

            if not agent.session.cwd:
                agent.session.cwd = str(cwd)

            base_profile: Profile = base_engine.get_profile(agent.session.profile) or agent.profile
            restored_mode: SessionMode = _infer_session_mode(
                agent.messages, base_profile=base_profile, cwd=cwd,
            )
            session: Self = cls(
                base_engine=base_engine,
                session_engine=session_engine,
                mcp_manager=mcp_manager,
                mcp_tool_names=mcp_tool_names,
                agent=agent,
                base_profile=base_profile,
                cwd=cwd,
                path_policy=policy,
                transport=transport,
                permission_mode=permission_mode,
                supports_elicitation_form=supports_elicitation_form,
                allow_image_prompts=allow_image_prompts,
                model_cache=model_cache,
                persisted=True,
                mode=restored_mode,
            )
            # 恢复后同步派生 Profile 与系统提示词（适配跨客户端 elicitation.form 能力变化）
            session._refresh_agent_profile_locked()
            return session
        except BaseException:
            if mcp_manager is not None:
                mcp_manager.close()
            raise

    # --- 配置查询与变更 ---

    def get_config_options(self) -> list[dict[str, Any]]:
        """线程安全构建当前完整 `configOptions` 快照并更新内部路由映射表。"""
        with self._config_lock:
            return self._build_config_options_locked()

    def set_config_option(self, config_id: str, value: Any) -> list[dict[str, Any]]:
        """串行应用单个配置变更（与在途 prompt 互斥）并返回完整刷新后的 `configOptions`。"""
        if not isinstance(value, str):
            raise AcpRpcError(INVALID_PARAMS, f"配置项 {config_id} 的值必须为字符串")

        with self._config_lock:
            if not self._model_choice_map:
                self._build_config_options_locked()

            # 统一锁顺序 `_config_lock -> _turn_lock`，禁止轮次执行中热改模型/模式/Profile
            with self._turn_lock:
                if self._closed:
                    raise AcpRpcError(INVALID_PARAMS, f"会话已关闭: {self.session_id}")
                if self._turn_active:
                    raise AcpRpcError(
                        INVALID_PARAMS,
                        "对话轮次执行期间不支持切换会话配置，请等待当前轮次结束或先取消",
                    )

                if config_id == MODEL_CONFIG_ID:
                    self._apply_model_option_locked(value)
                elif config_id == REASONING_CONFIG_ID:
                    self._apply_reasoning_option_locked(value)
                elif config_id == MODE_CONFIG_ID:
                    self._apply_mode_option_locked(value)
                elif config_id == PERMISSION_CONFIG_ID:
                    self._apply_permission_option_locked(value)
                elif config_id == PROFILE_CONFIG_ID:
                    self._apply_profile_option_locked(value)
                elif config_id == PROJECT_INSTRUCTIONS_CONFIG_ID:
                    apply_project_instructions_option(self.agent, value)
                else:
                    raise AcpRpcError(INVALID_PARAMS, f"未知的配置项: {config_id}")

            return self._build_config_options_locked()

    # --- 历史回放与恢复状态同步 ---

    def replay_history(self) -> None:
        """用于 `session/load`：按时间顺序回放可见历史消息、附件、工具调用记录、最新待办与恢复摘要。"""
        recovery = RecoverySummary(self.cwd)
        pending_calls: list[tuple[str, ToolCall]] = []
        replay_seq: int = 0

        for message in iter_replay_messages(self.agent, self._transport):
            recovery.add(message)
            if message.role == Role.USER:
                self._replay_user_message(message, pending_calls)
            elif message.role == Role.ASSISTANT:
                pending_calls.clear()
                replay_seq = self._replay_assistant_message(message, pending_calls, replay_seq)

        if summary := recovery.render(self.agent.session.summary):
            self._emit_update({
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": summary},
            })

        self.sync_resume_state()

    def sync_resume_state(self) -> None:
        """用于 `session/resume`（及 `load` 收尾）：静默同步最新待办清单与上下文窗口占用。"""
        if plan_entries := extract_latest_plan(self.agent.messages):
            self._emit_update({"sessionUpdate": "plan", "entries": plan_entries})

        window: int = self._resolve_context_window()
        if window > 0:
            for message in reversed(self.agent.messages):
                if message.role == Role.ASSISTANT and message.usage.total_input_tokens > 0:
                    self._emit_update({
                        "sessionUpdate": "usage_update",
                        "used": message.usage.total_input_tokens,
                        "size": window,
                    })
                    break

    # --- 轮次准入、执行、取消与关闭 ---

    def reserve_turn(self, request_id: int | str) -> threading.Event:
        """
        在主读线程占位并登记本轮取消事件，确保同连接后续 `session/cancel` 可立即命中当前轮次。

        协议边界：标准 ACP v1（含 T3 Code 宿主）未定义轮中 `steer` RPC，单会话仅允许一个在途
        `session/prompt`（每个请求严格对应一份 `PromptResponse`）；宿主转向通过客户端排队或
        `session/cancel` 后重发新 `session/prompt` 完成，故此处维持单轮互斥，不将并发
        `session/prompt` 隐式转写为 `TaskAgent.steer()`，以免破坏 ACP 协议与 T3 Code 兼容。
        """
        with self._turn_lock:
            if self._closed:
                raise AcpRpcError(INVALID_PARAMS, f"会话已关闭: {self.session_id}")
            if self._turn_active:
                raise AcpRpcError(INVALID_PARAMS, "当前会话已有进行中的 prompt，不支持同会话并发执行")

            cancel_event = threading.Event()
            self._turn_active = True
            self._turn_cancel = cancel_event
            self._turn_request_id = request_id
            self._turn_done.clear()
            return cancel_event

    def matches_inflight_request(self, request_id: int | str) -> bool:
        """判断给定 JSON-RPC requestId 是否对应本会话当前在途 prompt。"""
        with self._turn_lock:
            return self._turn_active and self._turn_request_id == request_id

    def cancel(self) -> None:
        """非阻塞中止本会话当前在途 prompt 及阻塞中的审批/表单等待。"""
        with self._turn_lock:
            cancel_event: threading.Event | None = self._turn_cancel
            if cancel_event is not None:
                cancel_event.set()
            self._pending_permissions.clear()
        self.agent.abort_stream()

    def execute_reserved_turn(  # noqa: C901
        self,
        prompt_blocks: list[dict[str, Any]],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """在独立工作线程执行已占位的 prompt 轮次，返回标准 ACP `PromptResponse` 字典。"""
        was_profile_locked: bool = self._has_user_turns()
        try:
            prepared = self._prepare_prompt(prompt_blocks, cancel_event)
            if prepared is None:
                return {"stopReason": "cancelled" if cancel_event.is_set() else "end_turn"}
            prompt_text, attachments = prepared

            # 消费 TaskAgent 流式输出，推送文本和思考块并归类停机原因。
            self._tracer.begin_turn()
            total_usage: Usage = Usage()
            stop_reason: str = "end_turn"
            fatal_error: str | None = None

            delta_stream = self.agent.stream(prompt_text, attachments=attachments or None, user_input=True)
            try:
                for delta in delta_stream:
                    if cancel_event.is_set():
                        self.agent.abort_stream()
                        stop_reason = "cancelled"
                        break

                    if delta.usage is not None:
                        total_usage.add(delta.usage)

                    if delta.thinking:
                        self._emit_update({
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": delta.thinking},
                        })
                    if delta.content:
                        self._emit_update({
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": delta.content},
                        })

                    if delta.event == DeltaEvent.WARNING:
                        code: str = str(delta.payload.get("code") or "")
                        warning_message: str = sanitize_diagnostic(str(delta.payload.get("message") or ""))
                        if code == WarningCode.MAX_ITERATIONS:
                            stop_reason = "max_turn_requests"
                        elif code == WarningCode.LENGTH_TRUNCATION:
                            stop_reason = "max_tokens"
                        elif code in FATAL_WARNING_CODES and fatal_error is None:
                            fatal_error = warning_message or f"模型执行异常终止 ({code})"

                        if warning_message and fatal_error is None:
                            self._emit_update({
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": f"\n\n[提示] {warning_message}"},
                            })
                    elif delta.event == DeltaEvent.STEER:
                        steer_text: str = str(delta.payload.get("content") or "")
                        if steer_text:
                            self._emit_update({
                                "sessionUpdate": "user_message_chunk",
                                "content": {"type": "text", "text": steer_text},
                            })
                    elif delta.event == DeltaEvent.ERROR:
                        if fatal_error is None:
                            fatal_error = sanitize_diagnostic(str(delta.payload.get("message") or "模型请求失败"))
                    elif delta.finish_reason == FinishReason.ERROR and fatal_error is None:
                        fatal_error = "模型请求异常结束"

                    if cancel_event.is_set():
                        self.agent.abort_stream()
                        stop_reason = "cancelled"
                        break
            finally:
                # 先让核心补齐未完成的调用，再把仍未收到结束通知的工具标为取消。
                with suppress(Exception):
                    delta_stream.close()
                self._tracer.flush_unclosed_as_cancelled()

            # 仅显式取消返回 cancelled，避免把网关异常误报为取消。
            if cancel_event.is_set():
                return {"stopReason": "cancelled"}
            if fatal_error is not None:
                raise AcpRpcError(INTERNAL_ERROR, fatal_error)

            result: dict[str, Any] = {"stopReason": stop_reason}
            if usage_payload := build_usage_payload(total_usage):
                result["usage"] = usage_payload
            return result
        except AcpRpcError:
            if cancel_event.is_set():
                return {"stopReason": "cancelled"}
            raise
        except Exception as exc:
            if cancel_event.is_set():
                return {"stopReason": "cancelled"}
            raise AcpRpcError(
                INTERNAL_ERROR,
                sanitize_diagnostic(f"执行对话失败: {type(exc).__name__}: {exc}"),
            ) from exc
        finally:
            try:
                # 通知期间保持 _turn_active=True 且不持 _turn_lock，防新轮抢占 _turn_done 并遵守锁序
                self._notify_profile_locked_if_needed(was_profile_locked)
            finally:
                with self._turn_lock:
                    self._turn_active = False
                    self._turn_cancel = None
                    self._turn_request_id = None
                    self._pending_permissions.clear()
                    self._turn_done.set()

    def _notify_profile_locked_if_needed(self, was_profile_locked: bool) -> None:
        """首轮提交用户对话并锁定 Profile 后，主动向客户端推送收缩后的 `configOptions`。"""
        if was_profile_locked or self._closed or not self._has_user_turns():
            return
        self._emit_update(
            {
                "sessionUpdate": "config_option_update",
                "configOptions": self.get_config_options(),
            },
            cancel_on_failure=False,
        )

    def _prepare_prompt(
        self, prompt_blocks: list[dict[str, Any]], cancel_event: threading.Event,
    ) -> tuple[str, list[Attachment]] | None:
        """处理本地命令，或校验模型输入并提前保存首轮会话元数据。"""
        with self._turn_lock:
            if self._closed or cancel_event.is_set():
                cancel_event.set()
                return None

            # 本地命令沿用前台轮的互斥规则，在首次持久化之前返回。
            reply = task_command_output(self.agent, prompt_blocks)

        if reply is not None:
            self._emit_update({
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": format_tool_output_text(reply)},
            })
            return None

        if self.agent.session.project_source is not None and self.agent.project_instructions is None:
            raise AcpRpcError(INVALID_PARAMS, "请先在会话配置中启用或关闭项目指令（AGENTS.md）")

        prompt_text, attachments = self._admit_prompt_blocks(prompt_blocks)

        # 只有首条有效的模型输入才开启保存。锁内确认状态，写库放在锁外。
        with self._turn_lock:
            if self._closed or cancel_event.is_set():
                cancel_event.set()
                return None
            should_persist = not self._persisted
            if should_persist:
                self._persisted = True
                self.agent.save = True

        if should_persist:
            if self.agent.session.name in ("", "默认会话") and (snippet := extract_default_title(prompt_text)):
                self.agent.session.name = snippet
            self.agent.save_session()
        return prompt_text, attachments

    def close(self, *, wait_timeout: float = 5.0, disable_save: bool = False, release_agent: bool = True) -> None:
        """停止会话，等待前台收尾并释放 MCP。删除路径暂留实例以校验数据库版本。"""
        with self._turn_lock:
            if self._closed:
                return
            self._closed = True
            cancel_event: threading.Event | None = self._turn_cancel
            if cancel_event is not None:
                cancel_event.set()
            self._pending_permissions.clear()
            if disable_save:
                self.agent.save = False

        if self._unsubscribe_tasks is not None:
            self._unsubscribe_tasks()
        self.agent.abort_stream()

        finished: bool = self._turn_done.wait(timeout=wait_timeout)

        # 在 _emit_lock 串行边界内开启静默，保证 close 返回后迟到线程不再发出任何 session/update
        with self._emit_lock:
            self._silence_updates = True

        if release_agent:
            self._base_engine.release_agent(self.session_id, disable_save=disable_save or not finished)
        if self._mcp_manager is not None:
            with suppress(Exception):
                self._mcp_manager.close()
            self._mcp_manager = None

    # --- 配置查询与变更内部实现 ---

    def _effective_gateway_name(self) -> str:
        """返回当前会话实际生效的网关注册名。"""
        return self.agent.gateway_name or self._base_engine.default_gateway_name

    def _has_user_turns(self) -> bool:
        """判断会话是否已经存在用户对话消息。"""
        agent = self.agent
        # 已归档的对话可能只留下系统消息。
        return agent.message_count > len(agent.messages) or any(message.role == Role.USER for message in agent.messages)

    def _build_config_options_locked(self) -> list[dict[str, Any]]:
        """在 `_config_lock` 保护下构建最新配置选项列表并刷新反查缓存。"""
        options, choice_map, valid_efforts = build_config_options(
            engine=self._base_engine,
            current_gateway=self._effective_gateway_name(),
            current_model=self.agent.model,
            current_effort=self.agent.session.reasoning_effort,
            current_mode=self._mode,
            current_permission=self._permission_mode,
            current_profile_name=self._base_profile.name,
            profile_locked=self._has_user_turns(),
            model_cache=self._model_cache,
        )
        self._model_choice_map = choice_map
        self._valid_efforts = valid_efforts
        options.append(build_project_instructions_option(self.agent))
        return options

    # 以下 _apply_*_option_locked 方法须在持有 `_config_lock -> _turn_lock` 且无在途轮次时调用

    def _apply_model_option_locked(self, value: str) -> None:
        """切换网关/模型，同值重设保持幂等，并清理新模型不支持的旧推理档位。"""
        route: tuple[str, str] | None = self._model_choice_map.get(value)
        if route is None:
            raise AcpRpcError(INVALID_PARAMS, f"未知的模型选项: {value}")

        target_gateway, target_model = route
        if self.agent.project_instructions is not None and route != (self._effective_gateway_name(), self.agent.model):
            raise AcpRpcError(INVALID_PARAMS, "请先关闭项目指令（AGENTS.md），再切换模型或网关")

        # 同值重设保持严格幂等，避免重复递增 history_epoch 破坏缓存与推理签名
        if target_gateway != self._effective_gateway_name():
            self.agent.set_gateway(target_gateway)
        if target_model != self.agent.model:
            self.agent.set_model(target_model)

        new_info: ModelInfo | None = resolve_model_info(
            self._base_engine, target_gateway, target_model, allow_list_models=False
        )
        supported_efforts: list[str] = list(new_info.reasoning_efforts) if new_info else []
        if (
            self.agent.session.reasoning_effort
            and self.agent.session.reasoning_effort not in supported_efforts
        ):
            self.agent.set_reasoning_effort(None)

    def _apply_reasoning_option_locked(self, value: str) -> None:
        """切换当前模型的推理强度档位（`default` 或空串表示重置为模型默认）。"""
        if not self._valid_efforts:
            raise AcpRpcError(INVALID_PARAMS, "当前模型不支持配置推理强度")

        if value == DEFAULT_REASONING_VALUE or value == "":
            if self.agent.session.reasoning_effort is not None:
                self.agent.set_reasoning_effort(None)
        elif value in self._valid_efforts:
            if self.agent.session.reasoning_effort != value:
                self.agent.set_reasoning_effort(value)
        else:
            raise AcpRpcError(INVALID_PARAMS, f"当前模型不支持推理强度: {value}")

    def _apply_mode_option_locked(self, value: str) -> None:
        """切换 `default` / `plan` 会话模式并同步刷新派生 Profile 与系统提示词。"""
        if value not in ("default", "plan"):
            raise AcpRpcError(INVALID_PARAMS, f"不支持的模式: {value}")

        new_mode: SessionMode = "plan" if value == "plan" else "default"
        if new_mode != self._mode:
            self._mode = new_mode
            self._refresh_agent_profile_locked(mode_changed=True)

    def _apply_permission_option_locked(self, value: str) -> None:
        """
        切换当前会话运行期权限模式（不影响历史与前缀缓存）。

        该配置仅保存在内存会话实例中，不写入磁盘会话 JSON；经 `session/load` / `session/resume`
        冷恢复时将重置为服务端启动时的默认 `permission_mode`。
        """
        if value not in VALID_PERMISSION_MODES:
            raise AcpRpcError(INVALID_PARAMS, f"不支持的权限模式: {value}")

        self._permission_mode = value

    def _apply_profile_option_locked(self, value: str) -> None:
        """在首轮用户发言前切换基础 Profile，进入对话后拒绝变更以保护上下文一致性。"""
        if value == self._base_profile.name:
            return
        if self._has_user_turns():
            raise AcpRpcError(INVALID_PARAMS, "会话开始后不支持切换 Profile")

        new_profile: Profile | None = self._base_engine.get_profile(value)
        if new_profile is None:
            raise AcpRpcError(INVALID_PARAMS, f"未知的 Profile: {value}")

        self._base_profile = new_profile
        self.agent.session.profile = new_profile.name
        self._tracer.profile_name = new_profile.name
        self._refresh_agent_profile_locked()

    def _refresh_agent_profile_locked(self, *, mode_changed: bool = False) -> None:
        """
        按当前基础 Profile、能力与模式重算派生 Profile（调用方须持双锁或处于未发布初始化期）。

        尚无用户轮次时直接更新 `messages[0]`；已有对话后严格保持 `messages[0]` 与 `tool_schemas` 不可变以保护
        KV Prefix Cache，仅在显式切换 `default`/`plan` 模式时于历史末尾追加内部覆盖说明消息。
        """
        derived: Profile = derive_session_profile(
            self._base_profile,
            cwd=self.cwd,
            allow_ask_user=self._supports_elicitation_form,
            mcp_tool_names=self._mcp_tool_names,
            plan_mode=self._mode == "plan",
        )
        self.agent.profile = derived

        if not self._has_user_turns():
            system_text: str = derived.prompt
            if derived.use_skills and (catalog := self._base_engine.get_skill_catalog()):
                system_text += "\n\n" + catalog

            if self.agent.session.messages and self.agent.session.messages[0].role == Role.SYSTEM:
                self.agent.session.messages[0].content = system_text
            else:
                self.agent.session.messages.insert(0, Message(role=Role.SYSTEM, content=system_text))
            return

        if not mode_changed:
            return

        notice_body: str = PLAN_MODE_SUFFIX.strip() if self._mode == "plan" else PLAN_MODE_EXIT_NOTICE
        self.agent.session.messages.append(
            Message(role=Role.USER, content=f"{CONTEXT_UPDATE_PREFIX}\n{notice_body}")
        )
        self.agent.save_session()

    # --- 历史回放内部实现 ---

    def _replay_user_message(
        self,
        message: Message,
        pending_calls: list[tuple[str, ToolCall]],
    ) -> None:
        """回放单条用户消息（跳过内部模式/环境覆盖通知）及其对应的工具结果卡片闭合事件。"""
        if not is_internal_user_message(message):
            if message.content:
                self._emit_update({
                    "sessionUpdate": "user_message_chunk",
                    "content": {"type": "text", "text": message.content},
                })
            for attachment in message.attachments:
                self._replay_user_attachment(attachment)

        if message.tool_results:
            for result in message.tool_results:
                matched = pop_matching_tool_call(pending_calls, result)
                if matched is None:
                    continue

                acp_id: str = matched[0]
                self._emit_update({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": acp_id,
                    "status": "failed" if tool_failed(result) else "completed",
                    "content": [
                        {
                            "type": "content",
                            "content": {
                                "type": "text",
                                "text": format_tool_output_text(result.content, tool_name=result.name),
                            },
                        }
                    ],
                })
            pending_calls.clear()

    def _replay_assistant_message(
        self,
        message: Message,
        pending_calls: list[tuple[str, ToolCall]],
        replay_seq: int,
    ) -> int:
        """回放单条助手消息的思考、正文与工具调用，返回更新后的回放序号。"""
        if message.thinking:
            self._emit_update({
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": message.thinking},
            })
        if message.content:
            self._emit_update({
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": message.content},
            })

        for call in message.tool_calls:
            replay_seq += 1
            acp_id: str = f"replay-{replay_seq}"
            pending_calls.append((acp_id, call))

            update: dict[str, Any] = {
                "sessionUpdate": "tool_call",
                "toolCallId": acp_id,
                "title": describe_tool_call(call.name, call.arguments, cwd=self.cwd),
                "kind": classify_tool_kind(call),
                "status": "in_progress",
                "rawInput": sanitize_tool_input(call.arguments),
            }
            if locations := extract_tool_locations(call.name, call.arguments, cwd=self.cwd):
                update["locations"] = locations
            self._emit_update(update)

        return replay_seq

    def _replay_user_attachment(self, attachment: Attachment) -> None:
        """回放单个用户附件：仅读取位于当前会话安全附件目录内的图片，缺失时退回文本占位。"""
        if attachment.kind != AttachmentKind.IMAGE:
            self._emit_update({
                "sessionUpdate": "user_message_chunk",
                "content": {"type": "text", "text": f"[附件: {attachment.name or attachment.kind}]"},
            })
            return

        attach_root: Path | None = session_attachment_dir(self._base_engine.home_dir, self.session_id)
        with suppress(OSError, ValueError):
            if attach_root is not None and attachment.path:
                candidate: Path = Path(attachment.path).resolve()
                if (
                    candidate.is_relative_to(attach_root)
                    and candidate.is_file()
                    and candidate.stat().st_size <= IMAGE_MAX_BYTES
                ):
                    raw: bytes = candidate.read_bytes()
                    self._emit_update({
                        "sessionUpdate": "user_message_chunk",
                        "content": {
                            "type": "image",
                            "mimeType": attachment.mime or "image/png",
                            "data": base64.b64encode(raw).decode("ascii"),
                        },
                    })
                    return

        self._emit_update({
            "sessionUpdate": "user_message_chunk",
            "content": {"type": "text", "text": f"[图片附件不可用: {attachment.name or 'image'}]"},
        })

    # --- 内容准入、审批与表单提问回调 ---

    def _admit_prompt_blocks(
        self,
        blocks: list[dict[str, Any]],
    ) -> tuple[str, list[Attachment]]:
        """校验并转换 ACP `ContentBlock[]` 为 VNAG 纯文本 prompt 与持久化安全附件列表。"""
        text_parts: list[str] = []
        pending_images: list[tuple[bytes, str, str]] = []

        for block in blocks:
            if not isinstance(block, dict):
                raise AcpRpcError(INVALID_PARAMS, "prompt 内容块必须为 JSON 对象")

            if block.get("type") == "image":
                if not self._allow_image_prompts:
                    raise AcpRpcError(INVALID_PARAMS, "当前连接未启用内联图片输入能力")
                pending_images.append(self._decode_inline_image(block))
            else:
                text_parts.append(extract_prompt_text(block))

        combined_text: str = "".join(text_parts)
        if not combined_text.strip() and not pending_images:
            raise AcpRpcError(INVALID_PARAMS, "prompt 内容不能为空")
        # 避免外部用户输入伪装为内部上下文覆盖通知（影响回放过滤与冷恢复模式推导）
        if combined_text.startswith(f"{CONTEXT_UPDATE_PREFIX}\n"):
            combined_text = f" {combined_text}"

        # 全部内容块通过后才落盘，避免后续块拒绝时留下本轮已解码图片
        return combined_text, self._persist_inline_images(pending_images)

    @staticmethod
    def _decode_inline_image(block: dict[str, Any]) -> tuple[bytes, str, str]:
        """校验 base64、真实图片格式和 5 MiB 上限，返回图片字节、MIME 类型与摘要。"""
        mime: Any = block.get("mimeType")
        data_b64: Any = block.get("data")
        if not isinstance(mime, str) or mime not in _IMAGE_MIME_TO_EXT:
            raise AcpRpcError(INVALID_PARAMS, "image mimeType 仅支持 png/jpeg/webp/gif")
        if not isinstance(data_b64, str) or not data_b64 or not _CANONICAL_BASE64_PATTERN.match(data_b64):
            raise AcpRpcError(INVALID_PARAMS, "image data 必须为规范 RFC 4648 base64")

        # 先按 base64 长度做前置守卫，防超大载荷解码撑爆内存
        if len(data_b64) > (IMAGE_MAX_BYTES * 4 // 3) + 8:
            raise AcpRpcError(INVALID_PARAMS, f"图片大小超过上限 ({IMAGE_MAX_BYTES} 字节)")

        raw: bytes = base64.b64decode(data_b64, validate=True)
        if len(raw) > IMAGE_MAX_BYTES:
            raise AcpRpcError(INVALID_PARAMS, f"图片大小超过上限 ({IMAGE_MAX_BYTES} 字节)")

        try:
            detected_mime, _, _ = inspect_image_bytes(raw)
        except ToolError as exc:
            raise AcpRpcError(INVALID_PARAMS, f"无效图片数据: {exc}") from exc

        if detected_mime != mime:
            raise AcpRpcError(INVALID_PARAMS, f"图片声明格式 ({mime}) 与真实魔数 ({detected_mime}) 不符")

        return raw, detected_mime, hashlib.sha256(raw).hexdigest()

    def _persist_inline_images(
        self,
        images: Sequence[tuple[bytes, str, str]],
    ) -> list[Attachment]:
        """同一会话内按摘要复用图片，写入失败时只清理本批新建的文件。"""
        if not images:
            return []

        # 与 close() 共享 _turn_lock，防止关闭/删除完成后迟到准入线程重新创建附件目录
        with self._turn_lock, ExitStack() as rollback:
            if self._closed or (self._turn_cancel is not None and self._turn_cancel.is_set()):
                raise AcpRpcError(INVALID_PARAMS, "会话已关闭或当前轮次已取消")

            attach_dir: Path | None = session_attachment_dir(self._base_engine.home_dir, self.session_id)
            if attach_dir is None:
                raise AcpRpcError(INTERNAL_ERROR, "无法解析安全的会话附件目录")

            attach_dir.mkdir(parents=True, exist_ok=True)
            attachments: list[Attachment] = []
            for raw, detected_mime, digest in images:
                target_path = attach_dir / f"{digest}{_IMAGE_MIME_TO_EXT[detected_mime]}"
                if target_path.is_symlink() or not target_path.is_file():
                    with target_path.open("xb") as file:
                        rollback.callback(target_path.unlink, missing_ok=True)
                        file.write(raw)
                attachments.append(Attachment(
                    kind=AttachmentKind.IMAGE,
                    name=target_path.name,
                    mime=detected_mime,
                    path=str(target_path),
                    sha256=digest,
                ))
            rollback.pop_all()
            return attachments

    def _background_approval(self) -> Callable[[ToolCall], bool]:
        """后台任务沿用受理时的权限，切到 Plan 或关闭后拒绝后续操作。"""
        with self._turn_lock:
            mode = self._permission_mode
            denied_tools = frozenset(self._denied_tools)

        # 工作区匹配会解析真实路径，移到锁外以免阻塞前台取消。
        approval = background_approval(self.agent, permission_mode=mode, cwd=self.cwd, denied_tools=denied_tools)
        return lambda call: not self._closed and self._mode != "plan" and approval(call)

    def _approve_tool(self, tool_call: ToolCall, *, escalation: bool = False) -> bool:
        """桥接 `TaskAgent.approve`：执行 Plan 硬守卫、只读/工作区编辑策略或发起 `session/request_permission`。"""
        # ask_user 走独立 elicitation 表单通道，豁免工具审批防二次弹窗
        if tool_call.name == "ask_user":
            return True

        acp_id: str = self._tracer.current_tool_call_id(tool_call)
        is_read_only_local: bool = is_read_only_tool_call(self._session_engine, tool_call)

        # 只读声明不授予 Plan 权限，咨询和固定角色仍须在退出 Plan 后派发。
        if self._mode == "plan" and (not is_read_only_local or tool_call.name not in PLAN_READ_ONLY_TOOLS):
            raise ToolError("当前处于 plan 只读规划模式，只能执行规划白名单内的工具")

        # 本地只读安全工具、技能读取与待办清单直接放行
        if is_read_only_local:
            self._tracer.mark_in_progress(acp_id)
            return True

        parent_aborted = get_cancel_check()

        # 真实路径解析可能阻塞。先完成工作区检查，再持锁复核本轮是否仍能发起审批。
        is_edit = is_workspace_edit_tool_call(self._session_engine, tool_call)
        workspace_matched = matches_workspace_policy(self.agent.path_policy, self.cwd)

        approval_token: object = object()
        with self._turn_lock:
            if (
                self._closed
                or not self._turn_active
                or self._turn_cancel is None
                or self._turn_cancel.is_set()
                or (parent_aborted is not None and parent_aborted())
            ):
                return False

            mode: PermissionMode = self._permission_mode
            decision: PermissionDecision = evaluate_tool_permission(
                mode,
                is_read_only=False,
                is_workspace_edit=is_edit,
                workspace_matched=workspace_matched,
                tool_name=tool_call.name,
                approved_tools=self._approved_tools,
                denied_tools=self._denied_tools,
            )
            if decision == "deny":
                if mode == "read_only":
                    raise ToolError("当前处于只读权限模式，禁止执行写文件、命令执行或外部写操作")
                return False
            if escalation:
                decision = "ask"
            if decision != "allow":
                cancel_event: threading.Event = self._turn_cancel
                self._pending_permissions[approval_token] = cancel_event

        if decision == "allow":
            self._tracer.mark_in_progress(acp_id)
            return True

        return self._request_permission(
            tool_call, acp_id, cancel_event, approval_token, parent_aborted, escalation=escalation,
        )

    def _request_permission(
        self, tool_call: ToolCall, acp_id: str, cancel_event: threading.Event, approval_token: object,
        parent_aborted: Callable[[], bool] | None, *, escalation: bool,
    ) -> bool:
        """发送审批请求。单次扩大路径范围时，客户端不能代替用户选择永久授权。"""
        try:
            tool_payload: dict[str, Any] = {
                "toolCallId": acp_id,
                "title": describe_tool_call(tool_call.name, tool_call.arguments, cwd=self.cwd),
                "kind": classify_tool_kind(tool_call),
                "status": "pending",
                "rawInput": sanitize_tool_input(tool_call.arguments),
            }
            if locations := extract_tool_locations(tool_call.name, tool_call.arguments, cwd=self.cwd):
                tool_payload["locations"] = locations

            options = _PERMISSION_OPTIONS
            if escalation:
                tool_payload["title"] = escalation_summary(tool_call, tool_payload["title"])
                options = [option for option in options if option["kind"].endswith("_once")]
            response: Any = self._transport.send_request(
                "session/request_permission",
                {
                    "sessionId": self.session_id,
                    "toolCall": tool_payload,
                    "options": options,
                },
                cancel_event=cancel_event,
            )
        except AcpRpcError:
            with self._turn_lock:
                self._pending_permissions.pop(approval_token, None)
            return False
        except BaseException:
            with self._turn_lock:
                self._pending_permissions.pop(approval_token, None)
            raise

        if escalation and extract_permission_option(response) != "allow_once":
            response = None
        return self._commit_permission_decision(
            tool_call.name, acp_id, cancel_event, response, token=approval_token, sub_aborted=parent_aborted
        )

    def _commit_permission_decision(
        self,
        tool_name: str,
        acp_call_id: str,
        cancel_event: threading.Event,
        response: Any,
        *,
        token: object,
        sub_aborted: Callable[[], bool] | None = None,
    ) -> bool:
        """在 `_turn_lock` 内按严格 Fail-Closed 语义一次性认领审批结果并更新会话记忆，通知发送留在锁外。"""
        selected_id: str | None = extract_permission_option(response)
        with self._turn_lock:
            expected_cancel: threading.Event | None = self._pending_permissions.pop(token, None)
            if (
                expected_cancel is not cancel_event
                or self._closed
                or not self._turn_active
                or self._turn_cancel is not cancel_event
                or cancel_event.is_set()
                or (sub_aborted is not None and sub_aborted())
            ):
                return False

            # 永久拒绝具有最高优先级，且确保 _approved_tools 与 _denied_tools 严格互斥
            if selected_id == "reject_always":
                self._approved_tools.discard(tool_name)
                self._denied_tools.add(tool_name)
                return False
            if tool_name in self._denied_tools:
                return False

            if selected_id == "allow_once":
                allow: bool = True
            elif selected_id == "allow_always":
                self._approved_tools.add(tool_name)
                allow = True
            else:
                return False

        if allow:
            self._tracer.mark_in_progress(acp_call_id)
        return allow

    def _handle_ask_user(self, payload: AskPayload) -> str:
        """桥接 `TaskAgent.ask_handler`：支持 `elicitation.form` 时发原生表单，否则显式报不可用。"""
        if not self._supports_elicitation_form:
            raise ToolError("当前 ACP 客户端不支持交互表单提问，请直接在回复正文中向用户提问并结束本轮。")

        schema: dict[str, Any] = _build_elicitation_schema(payload)
        with self._turn_lock:
            cancel_event: threading.Event | None = self._turn_cancel

        try:
            response: Any = self._transport.send_request(
                "elicitation/create",
                {
                    "sessionId": self.session_id,
                    "mode": "form",
                    "message": payload.question,
                    "requestedSchema": schema,
                },
                cancel_event=cancel_event,
            )
        except AcpRpcError as exc:
            raise ToolError(f"用户交互提问未能完成（{exc.message}），请勿假定任何选项。") from None

        return _parse_elicitation_response(payload, response)

    def _emit_update(self, update: dict[str, Any], *, cancel_on_failure: bool = True) -> None:
        """发送会话通知，只有当前轮次的传输失败会触发取消。"""
        with self._emit_lock:
            if self._silence_updates or (not cancel_on_failure and self._closed):
                return
            sent: bool = self._transport.send_notification(
                "session/update",
                {"sessionId": self.session_id, "update": update},
            )

        # 务必在释放 _emit_lock 后再调用 cancel()，避免与 _turn_lock 交叉
        if not sent and cancel_on_failure:
            self.cancel()

    def _resolve_context_window(self) -> int:
        """零网络查询当前会话模型的上下文窗口大小，未知时返回 0。"""
        if not self.agent.model:
            return 0

        info: ModelInfo | None = resolve_model_info(
            self._base_engine,
            self._effective_gateway_name(),
            self.agent.model,
            allow_list_models=False,
        )
        return info.context_window if info is not None and info.context_window > 0 else 0


# --- 私有协议与格式化辅助 ---


def _infer_initial_system_mode(
    system_content: str,
    *,
    base_profile: Profile | None,
    cwd: Path | None,
    plan_marker: str,
) -> SessionMode:
    """结合基础 Profile 前缀推导首条系统消息的初始模式；静态预设失配时回退 Fail-Closed 子串匹配。"""
    if base_profile is not None and not is_dynamic_prompt_profile(base_profile):
        base_prompt: str = resolve_session_prompt(base_profile, cwd)
        if system_content.startswith(base_prompt + PLAN_MODE_SUFFIX):
            return "plan"
        # 允许 default 模式在 base_prompt 尾部拼接技能目录，同时校验尾部不含 plan_marker 以防磁盘截短导致 Fail-Open
        if system_content == base_prompt or (
            system_content.startswith(f"{base_prompt}\n\n")
            and plan_marker not in system_content[len(base_prompt):]
        ):
            return "default"

    return "plan" if plan_marker in system_content else "default"


def _infer_session_mode(
    messages: Sequence[Message],
    *,
    base_profile: Profile | None = None,
    cwd: Path | None = None,
) -> SessionMode:
    """从活动窗口历史推导 ACP 会话模式（系统提示 Plan 后缀与内部切换通知），不触发全量解码。"""
    if not messages:
        return "default"

    plan_marker: str = PLAN_MODE_SUFFIX.strip()
    mode_markers: dict[str, SessionMode] = {
        plan_marker: "plan",
        PLAN_MODE_EXIT_NOTICE.strip(): "default",
    }
    first: Message = messages[0]
    inferred: SessionMode = (
        _infer_initial_system_mode(
            first.content, base_profile=base_profile, cwd=cwd, plan_marker=plan_marker,
        )
        if first.role == Role.SYSTEM
        else "default"
    )
    for message in messages[1:]:
        if is_context_update_message(message):
            body: str = message.content[len(CONTEXT_UPDATE_PREFIX):].strip()
            inferred = mode_markers.get(body, inferred)
    return inferred


def _build_elicitation_schema(payload: AskPayload) -> dict[str, Any]:
    """根据 `AskPayload` 构造标准 ACP `elicitation/create` 表单 JSON Schema。"""
    if not payload.choices:
        return {
            "type": "object",
            "properties": {"answer": {"type": "string", "title": payload.question}},
            "required": ["answer"],
        }

    choice_prop: dict[str, Any] = {
        "type": "string",
        "title": payload.question,
        "oneOf": [{"const": item, "title": item} for item in payload.choices],
    }
    if payload.allow_other:
        # T3 Code 将可选 answer + answer_other 折叠渲染为支持自定义输入的单题
        return {
            "type": "object",
            "properties": {
                "answer": choice_prop,
                "answer_other": {"type": "string", "title": "其他（自定义回复）"},
            },
        }

    return {
        "type": "object",
        "properties": {"answer": choice_prop},
        "required": ["answer"],
    }


def _parse_elicitation_response(payload: AskPayload, response: Any) -> str:
    """校验客户端表单响应并提取用户答复；取消、拒绝或在禁止自定义回复时选项越界均抛出 `ToolError`。"""
    if not isinstance(response, dict) or response.get("action") != "accept":
        raise ToolError("用户取消或拒绝了提问，请勿假定任何选择；可说明假设后继续或直接向用户确认。")

    content: Any = response.get("content")
    if not isinstance(content, dict):
        raise ToolError("交互表单未返回有效答案，请勿假定任何选择。")

    other_text: Any = content.get("answer_other")
    if payload.allow_other and isinstance(other_text, str) and other_text.strip():
        return other_text.strip()

    answer_text: Any = content.get("answer")
    if isinstance(answer_text, str) and answer_text.strip():
        cleaned_answer: str = answer_text.strip()
        if payload.choices and not payload.allow_other and cleaned_answer not in payload.choices:
            raise ToolError("交互表单返回的选项不在允许列表中，请勿假定任何选择。")
        return cleaned_answer

    raise ToolError("用户未提供有效答复，请勿假定任何选择。")
