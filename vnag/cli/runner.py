"""无头单次/管道 CLI 执行器：零 TUI 重依赖，fd 级 stdout 纯净输出，默认只读安全策略。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout, suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any, Final, Literal, TextIO

from ..agent import TaskAgent
from ..constant import FATAL_WARNING_CODES, DeltaEvent, FinishReason, Role
from ..engine import AgentEngine
from ..gateway import sanitize_diagnostic
from ..interaction import AskPayload
from ..object import Message, Profile, ProjectSource, ToolCall, ToolError, Usage
from ..policy import (
    PathPolicy,
    PermissionDecision,
    PermissionMode as PermissionMode,
    evaluate_tool_permission,
    matches_workspace_policy,
)
from ..tracer import setup_logging
from ..host.bootstrap import (
    EXIT_USAGE as EXIT_USAGE,
    apply_agent_overrides,
    bootstrap_engine,
    configure_project_instructions,
    is_read_only_tool_call,
    is_workspace_edit_tool_call,
    resolve_home_dir_arg,
    resolve_initial_model,
    resolve_initial_profile,
    resolve_resumed_agent,
)

OutputFormat = Literal["text", "json"]

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_INTERRUPTED: Final[int] = 130


@dataclass
class HeadlessResult:
    """无头单次执行的聚合结果。"""

    ok: bool
    status: Literal["completed", "error", "aborted"]
    exit_code: int
    session_id: str = ""
    profile: str = ""
    gateway: str = ""
    model: str = ""
    content: str = ""
    thinking: str = ""
    usage: Usage = field(default_factory=Usage)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """导出面向脚本与 CI 消费的稳定 JSON 字典。"""
        return {
            "ok": self.ok,
            "status": self.status,
            "session_id": self.session_id,
            "profile": self.profile,
            "gateway": self.gateway,
            "model": self.model,
            "content": self.content,
            "thinking": self.thinking,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cache_read_tokens": self.usage.cache_read_tokens,
                "cache_write_tokens": self.usage.cache_write_tokens,
                "total_input_tokens": self.usage.total_input_tokens,
            },
            "warnings": self.warnings,
            "error": self.error,
        }


def _reject_headless_ask(_payload: AskPayload) -> str:
    """无头模式下拒绝 ask_user 交互提问，避免阻塞等待用户输入。"""
    raise ToolError("ask_user 在无头/非交互模式下不可用，无法等待用户输入")


def create_headless_approve(
    engine: AgentEngine,
    *,
    permission_mode: Literal["read_only", "auto_edits", "full_auto"],
    stderr: TextIO,
    cwd: Path | None = None,
) -> Callable[[ToolCall], bool]:
    """构造无头模式的同步工具审批回调：full_auto 全放行，auto_edits 放行路径策略允许的文件编辑，read_only 仅只读。"""
    def _approve(tool_call: ToolCall) -> bool:
        is_edit: bool = is_workspace_edit_tool_call(engine, tool_call)
        # CLI 总会传入解析后的工作目录。直接调用时省略 cwd，沿用引擎的路径策略，跳过目录一致性检查。
        workspace_matched: bool = (
            matches_workspace_policy(engine.path_policy, cwd) if cwd is not None else True
        )
        decision: PermissionDecision = evaluate_tool_permission(
            permission_mode,
            is_read_only=is_read_only_tool_call(engine, tool_call),
            is_workspace_edit=is_edit,
            workspace_matched=workspace_matched,
            tool_name=tool_call.name,
        )
        if decision == "allow":
            return True

        mode_label: str = "无头工作区编辑模式" if permission_mode == "auto_edits" else "无头只读模式"
        if permission_mode == "read_only" and is_edit:
            suggestion: str = "--permission-mode auto_edits（文件编辑，默认含系统临时目录）或 --permission-mode full_auto（或 -y）"
        else:
            suggestion = "--permission-mode full_auto（或 -y）"

        _write_stderr(
            stderr,
            f"无头模式已拒绝工具 [{tool_call.name}]：确认副作用后请追加 {suggestion}",
        )
        raise ToolError(
            f"工具 [{tool_call.name}] 需要更高执行权限；"
            f"当前处于{mode_label}，确认副作用后请使用 {suggestion}"
        )

    return _approve


@contextmanager
def _isolated_stdout_channel(
    stdout: TextIO | None,
    stderr: TextIO,
) -> Iterator[TextIO]:
    """
    为无头进程隔离原始 stdout 通道：将引导、执行与关闭期间的杂项输出全部导向 stderr。

    真实 CLI 进程（`stdout is None` 且具备真实 fd）使用 fd 级 dup/dup2 隔离，防止 C 扩展、
    子进程或直接写 fd 1 的诊断污染 `--output json`；测试注入内存 `StringIO` 时保持轻量重定向。
    """
    if stdout is not None:
        with redirect_stdout(stderr):
            yield stdout
        return

    try:
        out_fd: int = sys.stdout.fileno()
        err_fd: int = stderr.fileno()
    except (AttributeError, OSError, ValueError):
        original_stdout: TextIO = sys.stdout
        with redirect_stdout(stderr):
            yield original_stdout
        return

    with suppress(Exception):
        sys.stdout.flush()
    with suppress(Exception):
        stderr.flush()

    saved_out_fd: int = os.dup(out_fd)
    os.set_inheritable(saved_out_fd, False)
    result_stream: TextIO = os.fdopen(
        saved_out_fd,
        "w",
        encoding=getattr(sys.stdout, "encoding", None) or "utf-8",
        errors="replace",
        closefd=False,
    )
    os.dup2(err_fd, out_fd)
    old_py_stdout: TextIO = sys.stdout
    sys.stdout = stderr
    try:
        yield result_stream
    finally:
        with suppress(Exception):
            result_stream.flush()
        with suppress(Exception):
            stderr.flush()
        sys.stdout = old_py_stdout
        with suppress(OSError):
            os.dup2(saved_out_fd, out_fd)
        with suppress(OSError):
            result_stream.close()
        with suppress(OSError):
            os.close(saved_out_fd)


def run_headless_agent(  # noqa: C901
    agent: TaskAgent,
    prompt: str,
    *,
    output_format: OutputFormat = "text",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    install_signal_handlers: bool = True,
    discard_if_unanswered: bool = False,
) -> HeadlessResult:
    """
    在非 daemon 工作线程中消费同步 `TaskAgent.stream()` 并输出纯 stdout 结果。

    按「显式信号中断 > 运行错误 > 其他中止 > 成功」判定终态与退出码，确保普通异常稳定返回 1。
    """
    out_stream: TextIO = sys.stdout if stdout is None else stdout
    err_stream: TextIO = sys.stderr if stderr is None else stderr

    content_parts: list[str] = []
    thinking_parts: list[str] = []
    warnings: list[dict[str, Any]] = []
    total_usage: Usage = Usage()
    error_message: str | None = None
    interrupted: threading.Event = threading.Event()
    has_streamed_text: bool = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        interrupted.set()
        agent.abort_stream()

    old_handlers: dict[int, Any] = {}
    if install_signal_handlers and threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGINT", "SIGTERM"):
            sig_num = getattr(signal, sig_name, None)
            if sig_num is not None:
                with suppress(OSError, ValueError):
                    old_handlers[sig_num] = signal.getsignal(sig_num)
                    signal.signal(sig_num, _on_signal)

    def _worker() -> None:
        nonlocal error_message, has_streamed_text
        try:
            with redirect_stdout(err_stream):
                for delta in agent.stream(prompt, user_input=True):
                    if delta.thinking:
                        thinking_parts.append(delta.thinking)

                    if delta.content:
                        content_parts.append(delta.content)
                        if output_format == "text":
                            out_stream.write(delta.content)
                            out_stream.flush()
                            has_streamed_text = True

                    if delta.usage is not None:
                        total_usage.input_tokens += delta.usage.input_tokens
                        total_usage.output_tokens += delta.usage.output_tokens
                        total_usage.cache_read_tokens += delta.usage.cache_read_tokens
                        total_usage.cache_write_tokens += delta.usage.cache_write_tokens

                    if delta.event == DeltaEvent.TOOL_START:
                        tool_name: str = str(delta.payload.get("name", ""))
                        _write_stderr(err_stream, f"⟡ 执行工具: {tool_name}")
                    elif delta.event == DeltaEvent.TOOL_END:
                        tool_name = str(delta.payload.get("name", ""))
                        ok_flag: bool = bool(delta.payload.get("success", False))
                        mark: str = "✓" if ok_flag else "✗"
                        _write_stderr(err_stream, f"  {mark} {tool_name}")
                    elif delta.event == DeltaEvent.WARNING:
                        code: str = str(delta.payload.get("code", ""))
                        msg: str = sanitize_diagnostic(str(delta.payload.get("message", "")))
                        warnings.append({"code": code, "message": msg})
                        _write_stderr(err_stream, f"⚠ {msg}")
                        if code in FATAL_WARNING_CODES and error_message is None:
                            error_message = msg
                    elif delta.event == DeltaEvent.ERROR:
                        msg = sanitize_diagnostic(str(delta.payload.get("message") or "流式响应发生错误"))
                        error_message = msg
                        _write_stderr(err_stream, f"✗ {msg}")
                    elif delta.finish_reason == FinishReason.ERROR and error_message is None:
                        error_message = "模型响应异常终止"
        except Exception as exc:
            error_message = sanitize_diagnostic(f"{type(exc).__name__}: {exc}")
            _write_stderr(err_stream, f"✗ {error_message}")

    # 主线程接收信号，工作线程消费同步生成器并处理收尾。阻塞中的网关请求未必能立即退出。
    worker: threading.Thread = threading.Thread(target=_worker, name="vnag-cli-headless")
    worker.start()
    try:
        while worker.is_alive():
            worker.join(timeout=0.1)
    except KeyboardInterrupt:
        interrupted.set()
        agent.abort_stream()
        worker.join(timeout=5.0)
    finally:
        for sig_num, old_handler in old_handlers.items():
            with suppress(OSError, ValueError):
                signal.signal(sig_num, old_handler)

    content_text: str = "".join(content_parts)
    thinking_text: str = "".join(thinking_parts)

    # 显式信号中断优先；否则普通异常归类为 error(1)，避免核心异常收尾置 aborted 遮蔽真实错误
    if interrupted.is_set():
        status: Literal["completed", "error", "aborted"] = "aborted"
        exit_code: int = EXIT_INTERRUPTED
        ok = False
    elif error_message is not None:
        status = "error"
        exit_code = EXIT_ERROR
        ok = False
    elif agent.aborted:
        status = "aborted"
        exit_code = EXIT_INTERRUPTED
        ok = False
    else:
        status = "completed"
        exit_code = EXIT_OK
        ok = True

    session_id: str = _resolve_headless_session_id(
        agent,
        ok=ok,
        discard_if_unanswered=discard_if_unanswered,
        stderr=err_stream,
    )

    result = HeadlessResult(
        ok=ok,
        status=status,
        exit_code=exit_code,
        session_id=session_id,
        profile=agent.profile.name,
        gateway=agent.gateway_name or agent.engine.default_gateway_name,
        model=agent.model,
        content=content_text,
        thinking=thinking_text,
        usage=total_usage,
        warnings=warnings,
        error=error_message,
    )

    if output_format == "json":
        out_stream.write(json.dumps(result.to_json_dict(), ensure_ascii=False) + "\n")
        out_stream.flush()
    elif has_streamed_text and not content_text.endswith("\n"):
        out_stream.write("\n")
        out_stream.flush()

    return result


def run_headless_cli(
    *,
    prompt: str,
    home_dir: str = "",
    cwd: str = "",
    gateway: str = "",
    model: str = "",
    profile: str = "",
    reasoning: str = "",
    session_id: str = "",
    continue_last: bool = False,
    permission_mode: PermissionMode = "read_only",
    output_format: OutputFormat = "text",
    save: bool = True,
    project_instructions: bool | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """无头单次任务全流程：校验参数、隔离 stdout、引导引擎（支持会话续接）、执行任务并释放资源。"""
    err_stream: TextIO = sys.stderr if stderr is None else stderr

    if permission_mode == "ask":
        _write_stderr(
            err_stream,
            "无头模式不支持 --permission-mode ask；请使用 read_only（默认）、auto_edits 或 full_auto（或 -y）",
        )
        return EXIT_USAGE

    cleaned_prompt: str = prompt.strip()
    if not cleaned_prompt:
        _write_stderr(err_stream, "无头模式任务内容不能为空")
        return EXIT_USAGE

    setup_logging(enable_console=False)
    resolved_home: Path = resolve_home_dir_arg(home_dir)
    resolved_cwd: Path = Path(cwd).expanduser().resolve() if cwd.strip() else Path.cwd().resolve()
    if not resolved_cwd.is_dir():
        _write_stderr(err_stream, f"工作目录不存在或不是目录: {resolved_cwd}")
        return EXIT_USAGE

    policy = PathPolicy(cwd=resolved_cwd, home_dir=resolved_home)
    engine: AgentEngine | None = None
    with _isolated_stdout_channel(stdout, err_stream) as pure_stdout:
        try:
            engine, primary_gateway = bootstrap_engine(
                home_dir=resolved_home,
                gateway_name=gateway,
                path_policy=policy,
                on_warning=lambda msg: _write_stderr(err_stream, msg),
            )
            approve_fn = create_headless_approve(
                engine,
                permission_mode=permission_mode,
                stderr=err_stream,
                cwd=resolved_cwd,
            )
            resumed_agent: TaskAgent | None = resolve_resumed_agent(
                engine,
                session_id=session_id,
                explicit_gateway=primary_gateway if gateway.strip() else "",
                explicit_model=model,
                explicit_reasoning=reasoning,
                continue_last=continue_last,
                path_policy=policy,
                cwd=resolved_cwd,
            )
            if resumed_agent is not None:
                agent: TaskAgent = resumed_agent
                # 恢复的会话默认启用保存。先应用 --no-save，再处理可能写入历史的覆盖项。
                agent.save = save
                agent.approve = approve_fn
                agent.ask_handler = _reject_headless_ask
                _check_project_resume(agent, project_instructions)
                selected_model = model
            else:
                selected_profile: Profile = resolve_initial_profile(
                    engine,
                    home_dir=resolved_home,
                    explicit_profile=profile,
                )
                selected_model = resolve_initial_model(
                    engine,
                    home_dir=resolved_home,
                    explicit_gateway=gateway,
                    explicit_model=model,
                    primary_gateway=primary_gateway,
                )
                # 覆盖参数校验通过前不落盘，避免非法档位留下空会话并抢占 --continue。
                agent = engine.create_agent(
                    selected_profile,
                    save=False,
                    gateway_name=primary_gateway,
                    approve=approve_fn,
                    ask_handler=_reject_headless_ask,
                    path_policy=policy,
                )
                agent.session.cwd = str(resolved_cwd)

            project_baseline: _ResumedProjectBaseline | None = _read_resumed_project_baseline(
                engine,
                resumed_agent,
                save=save,
            )
            configure_project_instructions(agent, project_instructions)
            resumed_snapshot: _ResumedSessionSnapshot | None = _capture_resumed_snapshot(
                resumed_agent,
                baseline=project_baseline,
            )
            return _execute_headless_turn(
                engine,
                agent,
                resumed_snapshot=resumed_snapshot,
                is_new_session=(resumed_agent is None),
                save=save,
                home_dir=resolved_home,
                explicit_gateway=gateway if resumed_agent is not None else "",
                explicit_model=selected_model,
                explicit_reasoning=reasoning,
                primary_gateway=primary_gateway,
                prompt=cleaned_prompt,
                output_format=output_format,
                stdout=pure_stdout,
                stderr=err_stream,
            )
        except ValueError as exc:
            _write_stderr(err_stream, sanitize_diagnostic(str(exc)))
            return EXIT_USAGE
        except Exception as exc:
            _write_stderr(err_stream, sanitize_diagnostic(f"{type(exc).__name__}: {exc}"))
            return EXIT_ERROR
        finally:
            if engine is not None:
                with suppress(Exception):
                    engine.close()


@dataclass(frozen=True, slots=True)
class _ResumedProjectBaseline:
    """应用项目指令前记录的续接会话元信息，用于判断排序时间、版本与指令来源是否变化。"""

    project_source: ProjectSource | None
    updated_ns: int | None
    storage_revision: str | None


@dataclass(frozen=True, slots=True)
class _ResumedSessionSnapshot:
    """续接已有会话应用路由覆盖前的基线快照，供首步无应答失败时局部回滚路由、孤立输入与排序时间。"""

    gateway_name: str
    model: str
    reasoning_effort: str | None
    history_epoch: int
    message_count: int  # 含已裁剪历史的全局消息总数，避免 WindowAgent._trim() 后局部下标漂移
    history_offset: int
    summary: str
    project_source: ProjectSource | None
    updated_ns: int | None
    storage_revision: str | None


def _read_resumed_project_baseline(
    engine: AgentEngine,
    resumed_agent: TaskAgent | None,
    *,
    save: bool,
) -> _ResumedProjectBaseline | None:
    """在应用项目指令前记录续接会话原始排序时间、持久化版本与指令来源。"""
    if resumed_agent is None or not save:
        return None

    entries = engine.session_store.entries(resumed_agent.id)
    return _ResumedProjectBaseline(
        project_source=resumed_agent.session.project_source,
        updated_ns=entries[0][1] if entries else None,
        storage_revision=resumed_agent.storage_revision,
    )


def _capture_resumed_snapshot(
    resumed_agent: TaskAgent | None,
    *,
    baseline: _ResumedProjectBaseline | None,
) -> _ResumedSessionSnapshot | None:
    """在项目指令生效后、路由覆盖前记录续接会话基线，避免回滚误撤销项目指令推进的 history_epoch。"""
    if resumed_agent is None or baseline is None:
        return None

    return _ResumedSessionSnapshot(
        gateway_name=resumed_agent.session.gateway_name,
        model=resumed_agent.session.model,
        reasoning_effort=resumed_agent.session.reasoning_effort,
        history_epoch=resumed_agent.session.history_epoch,
        message_count=resumed_agent.message_count,
        history_offset=resumed_agent.history_offset,
        summary=resumed_agent.session.summary,
        project_source=baseline.project_source,
        updated_ns=baseline.updated_ns,
        storage_revision=baseline.storage_revision,
    )


def _execute_headless_turn(
    engine: AgentEngine,
    agent: TaskAgent,
    *,
    resumed_snapshot: _ResumedSessionSnapshot | None,
    is_new_session: bool,
    save: bool,
    home_dir: Path,
    explicit_gateway: str,
    explicit_model: str,
    explicit_reasoning: str,
    primary_gateway: str,
    prompt: str,
    output_format: OutputFormat,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """应用路由覆盖、执行无头单轮推理，并在中途写盘或结果输出异常时通过 finally 触发续接回滚。"""
    post_override_epoch: int = agent.session.history_epoch
    overrides_finished: bool = False
    turn_ok: bool = False
    try:
        apply_agent_overrides(
            engine,
            agent,
            home_dir=home_dir,
            explicit_gateway=explicit_gateway,
            explicit_model=explicit_model,
            explicit_reasoning=explicit_reasoning,
            primary_gateway=primary_gateway,
        )
        post_override_epoch = agent.session.history_epoch
        overrides_finished = True
        if is_new_session and save:
            agent.save = True
            agent.save_session()

        result: HeadlessResult = run_headless_agent(
            agent,
            prompt,
            output_format=output_format,
            stdout=stdout,
            stderr=stderr,
            discard_if_unanswered=(is_new_session and save),
        )
        turn_ok = result.ok
        return result.exit_code
    finally:
        # 若 apply_agent_overrides() 中途抛错，覆盖阶段产生的代际即当前 history_epoch
        rollback_epoch: int = (
            post_override_epoch if overrides_finished else agent.session.history_epoch
        )
        _rollback_unanswered_resumed_session(
            engine,
            agent,
            resumed_snapshot,
            post_override_epoch=rollback_epoch,
            ok=turn_ok,
            stderr=stderr,
        )


def _restore_resumed_route(
    agent: TaskAgent,
    snapshot: _ResumedSessionSnapshot,
    post_override_epoch: int,
) -> bool:
    """恢复续接会话在覆盖前记录的路由参数，并仅在未发生额外代际推进时还原 history_epoch。"""
    epoch_from_override: bool = (
        agent.session.history_epoch == post_override_epoch
        and agent.session.history_epoch != snapshot.history_epoch
    )
    route_changed: bool = (
        agent.session.gateway_name != snapshot.gateway_name
        or agent.session.model != snapshot.model
        or agent.session.reasoning_effort != snapshot.reasoning_effort
        or epoch_from_override
    )
    if not route_changed:
        return False

    agent.session.gateway_name = snapshot.gateway_name
    agent.session.model = snapshot.model
    agent.session.reasoning_effort = snapshot.reasoning_effort
    if epoch_from_override:
        agent.session.history_epoch = snapshot.history_epoch
    return True


def _rollback_unanswered_resumed_session(
    engine: AgentEngine,
    agent: TaskAgent,
    snapshot: _ResumedSessionSnapshot | None,
    *,
    post_override_epoch: int,
    ok: bool,
    stderr: TextIO,
) -> None:
    """续接失败且没有实质助手输出时，回滚失败路由、未应答轮次与排序时间。"""
    if snapshot is None or ok:
        return

    # 按全局消息增量切片，避免窗口裁剪改变本轮的起始下标。
    added_count: int = max(0, agent.message_count - snapshot.message_count)
    turn_start: int = max(0, len(agent.messages) - added_count)
    new_messages: list[Message] = agent.messages[turn_start:]
    if _has_assistant_output(new_messages):
        return

    route_changed: bool = _restore_resumed_route(agent, snapshot, post_override_epoch)
    uncompacted: bool = (
        agent.history_offset == snapshot.history_offset
        and agent.session.summary == snapshot.summary
    )
    # 保留压缩过的历史、工具结果以及未落在当前窗口里的消息。
    removed_turn: bool = (
        uncompacted
        and 0 < added_count == len(new_messages)
        and new_messages[0].role == Role.USER
        and not new_messages[0].tool_results
        and all(message.role == Role.ASSISTANT for message in new_messages[1:])
    )
    if removed_turn:
        del agent.messages[turn_start:]

    revision_changed: bool = agent.storage_revision != snapshot.storage_revision
    if not route_changed and not removed_turn and not revision_changed:
        return

    # 持久化回滚结果；仅当会话完整回到调用前状态时才恢复 updated_ns，保留显式压缩或指令变更排序
    try:
        if route_changed or removed_turn:
            agent.save_session()

        fully_reverted: bool = (
            uncompacted
            and agent.message_count == snapshot.message_count
            and agent.session.project_source == snapshot.project_source
        )
        if fully_reverted and snapshot.updated_ns is not None and agent.storage_revision is not None:
            with agent.lease.writing(agent.storage_revision):
                engine.session_store.restore_updated_ns(
                    agent.id, agent.storage_revision, snapshot.updated_ns
                )
    except Exception as exc:
        _write_stderr(stderr, f"回滚失败续接会话 [{agent.id}] 未完成: {type(exc).__name__}: {exc}")


def _resolve_headless_session_id(
    agent: TaskAgent,
    *,
    ok: bool,
    discard_if_unanswered: bool,
    stderr: TextIO,
) -> str:
    """清理首轮失败且没有实质助手输出的新会话，避免抢占后续续接。"""
    if not discard_if_unanswered or ok:
        return agent.id

    if _has_assistant_output(agent.messages):
        return agent.id

    try:
        if agent.engine.delete_agent(agent.id):
            return ""
    except Exception as exc:
        _write_stderr(stderr, f"清理失败新建会话 [{agent.id}] 未完成: {type(exc).__name__}: {exc}")
    return agent.id


def _has_assistant_output(messages: list[Message]) -> bool:
    """判断助手是否留下有效输出。空白正文和思考文本可能只是网关的占位。"""
    return any(
        message.role == Role.ASSISTANT
        and (
            message.content.strip()
            or message.thinking.strip()
            or message.reasoning
            or message.tool_calls
            or message.attachments
        )
        for message in messages
    )


def _check_project_resume(agent: TaskAgent, enabled: bool | None) -> None:
    """无头续接没有交互确认入口，必须由调用方选择核验或解除绑定。"""
    if enabled is None and agent.session.project_source is not None and agent.project_instructions is None:
        raise ValueError("该会话曾启用 AGENTS.md，请使用 --project-instructions 重新核验或 --no-project-instructions 解除绑定")


def _write_stderr(stream: TextIO, message: str) -> None:
    """将脱敏诊断信息写入 stderr。"""
    with suppress(OSError, ValueError):
        stream.write(f"[vnag] {sanitize_diagnostic(message)}\n")
        stream.flush()
