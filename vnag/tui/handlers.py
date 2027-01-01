"""VNAG TUI 斜杠命令处理模块：隔离会话、模型、网关、权限、导出与压缩等命令执行细节。"""

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from ..agent import TaskAgent
from ..host.bootstrap import (
    configure_project_instructions,
    is_valid_reasoning_effort,
    list_gateway_models,
    matches_session_workspace,
    resolve_resumed_agent,
    set_cli_value,
)
from ..host.tasks import handle_task_command
from ..compaction import resolve_model_info
from ..gateway import sanitize_diagnostic
from ..interaction import use_ask_handler
from ..object import ModelInfo, Profile, SessionMeta
from ..policy import PathPolicy
from ..utility import write_text_atomic
from ..window import WindowAgent
from .clipboard import copy_text, extract_code_blocks
from .commands import (
    DEFAULT_REASONING_EFFORTS,
    PERMISSION_MODE_OPTIONS,
    format_help_text,
    parse_slash_command,
)
from .history import export_session_markdown
from .modals import PickerModal, PickerOption
from .status import ActivityBar
from .worker import TuiPermissionMode

if TYPE_CHECKING:
    from .app import VnagApp

# 合法权限模式集合与 `/reload` 技能列表预览条数上限
_VALID_PERMISSION_MODES: Final[frozenset[str]] = frozenset(mode for mode, _ in PERMISSION_MODE_OPTIONS)
_MAX_RELOAD_SKILL_PREVIEW: Final[int] = 8


async def _dispatch_live_command(app: "VnagApp", command: str, argument: str) -> bool:
    """执行无需等待前台轮次结束的命令。"""
    match command:
        case "/help":
            await app._append_notice(format_help_text(), level="info")
        case "/clear":
            await app.action_clear_view()
        case "/copy":
            await _cmd_copy(app, argument)
        case "/stats":
            await _cmd_stats(app)
        case "/agents":
            await _cmd_project_instructions(app, argument)
        case "/tasks" | "/cancel":
            reply = handle_task_command(app.agent, f"{command} {argument}")
            await app._append_notice(reply or "当前引擎尚未启用后台任务。")
        case "/exit":
            await app.action_quit_app()
        case _:
            return False
    return True


async def dispatch_slash_command(app: "VnagApp", raw: str) -> None:
    """将命令分派至在途轮次管理或空闲会话操作。"""
    command, argument = parse_slash_command(raw)
    if await _dispatch_live_command(app, command, argument):
        return

    if app._is_busy():
        app.notify("当前轮次正在运行，请先按 Esc/Ctrl+C 中止后再执行该命令", severity="warning")
        return

    app._command_busy = True
    try:
        match command:
            case "/new":
                await _cmd_new_session(app)
            case "/sessions":
                await _cmd_sessions(app, argument)
            case "/model":
                await _cmd_model(app, argument)
            case "/gateway":
                await _cmd_gateway(app, argument)
            case "/reasoning":
                await _cmd_reasoning(app, argument)
            case "/permission":
                await _cmd_permission(app, argument)
            case "/profile":
                await _cmd_profile(app, argument)
            case "/fork":
                await _cmd_fork(app, argument)
            case "/compact":
                await _cmd_compact(app)
            case "/reload":
                await _cmd_reload(app, argument)
            case "/export":
                await _cmd_export(app, argument)
            case "/title":
                await _cmd_title(app)
            case _:
                await app._append_notice(
                    f"未知命令: {command}，输入 /help 查看可用命令",
                    level="warning",
                )
    finally:
        app._command_busy = False


def project_instructions_ready(app: "VnagApp") -> bool:
    """在消费草稿或启动压缩前核验项目状态。弹窗只变更授权，不代替用户发送。"""
    agent = app.agent
    if agent.session.project_source is None:
        return True

    snapshot = agent.project_instructions
    if snapshot is not None:
        try:
            snapshot.validate(agent)
        except (OSError, ValueError) as exc:
            app.notify(sanitize_diagnostic(str(exc)), severity="error")
        else:
            return True

    modal = PickerModal(
        title="确认工作区 AGENTS.md 后请重新提交",
        options=[
            PickerOption("on", "核验原版并启用"),
            PickerOption("reload", "确认采用当前文件版本"),
            PickerOption("off", "解除绑定"),
        ],
    )
    app.push_screen(modal, lambda action: app.submit_slash_command(f"/agents {action}") if action else None)
    return False


async def notify_project_instructions(app: "VnagApp", *, only_bound: bool = False) -> None:
    """报告当前 AGENTS.md 绑定状态，仅显示来源和指纹。"""
    source = app.agent.session.project_source
    if source is None:
        if not only_bound:
            await app._append_notice("未启用 AGENTS.md。输入 /agents on 信任并载入当前工作区的文件。")
        return

    root = sanitize_diagnostic(source.root)
    if app.agent.project_instructions is None:
        await app._append_notice(
            f"待核验 AGENTS.md · {root} · SHA-256 {source.sha256}\n"
            "输入 /agents on 核验原版，/agents reload 确认换版，或 /agents off 解除绑定。",
            level="warning",
        )
        return

    await app._append_notice(f"已启用 AGENTS.md · {root} · {source.size} 字节 · SHA-256 {source.sha256}")


async def _cmd_project_instructions(app: "VnagApp", argument: str) -> None:
    """由会话所有者显式确认载入、换版或解除项目指令。"""
    action = argument.lower()
    if not action:
        await notify_project_instructions(app)
        return

    if action not in ("on", "reload", "off"):
        await app._append_notice("用法 /agents [on|reload|off]", level="warning")
        return

    if app._is_busy():
        await app._append_notice("请在当前轮次结束后更改 AGENTS.md 绑定。", level="warning")
        return

    app._command_busy = True
    try:
        await asyncio.to_thread(
            configure_project_instructions, app.agent, enabled=action != "off", replace=action == "reload",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        await app._append_notice(sanitize_diagnostic(str(exc)), level="error")
    else:
        await notify_project_instructions(app)
    finally:
        app._command_busy = False


def _current_gateway_name(app: "VnagApp") -> str:
    """返回当前活动会话的有效网关名（未显式指定时回退到引擎默认网关）。"""
    return app.agent.gateway_name or app.engine.default_gateway_name


def _build_path_policy(app: "VnagApp") -> PathPolicy:
    """基于应用当前工作区与主目录构造路径安全策略。"""
    return PathPolicy(cwd=app.cwd, home_dir=app.home_dir)


def _create_session_agent(app: "VnagApp", profile: Profile) -> TaskAgent:
    """按目标 Profile 创建新会话，统一继承当前网关、模型、兼容推理档位与路径策略。"""
    gateway_name: str = _current_gateway_name(app)
    current_model: str = app.agent.model
    current_effort: str | None = app.agent.session.reasoning_effort

    # 创建期临时声明交互能力生成首条提示词，但不写入 agent.ask_handler，避免 SessionHooks 恢复或分叉时残留界面闸门。
    with use_ask_handler(app._gate.ask_user):
        next_agent: TaskAgent = app.engine.create_agent(
            profile,
            save=True,
            gateway_name=gateway_name,
            path_policy=_build_path_policy(app),
        )
    next_agent.session.cwd = str(app.cwd)
    if current_model:
        next_agent.set_model(current_model)
    if current_effort and is_valid_reasoning_effort(app.engine, gateway_name, current_model, current_effort):
        next_agent.set_reasoning_effort(current_effort)

    return next_agent


async def _cmd_new_session(app: "VnagApp") -> None:
    """新建会话，继承当前 Profile、网关、模型与推理档位。"""
    new_agent: TaskAgent = _create_session_agent(app, app.agent.profile)
    await app._switch_active_agent(new_agent, notice=f"已新建会话: {new_agent.id}")


async def _cmd_sessions(app: "VnagApp", arg: str) -> None:
    """按 ID 切换会话或弹出可过滤历史会话选择器。"""
    if arg:
        await _load_session_by_id(app, arg)
        return

    metas: list[SessionMeta] = [
        meta for meta in await asyncio.to_thread(app.engine.list_session_metas)
        if matches_session_workspace(meta.cwd, app.cwd)
    ]
    if not metas:
        await app._append_notice("当前工作区没有可继续的会话。", level="info")
        return

    options: list[PickerOption] = [
        PickerOption(
            value=meta.id,
            label=f"{meta.name or '默认会话'} ({meta.id})",
            detail=f"{meta.profile} · {meta.gateway_name or app.engine.default_gateway_name}/{meta.model or '-'}",
        )
        for meta in metas
    ]
    modal = PickerModal(title="切换历史会话", options=options, current_value=app.agent.id)
    app.push_screen(
        modal,
        lambda session_id: (
            app.submit_slash_command(f"/sessions {session_id}")
            if session_id and session_id != app.agent.id
            else None
        ),
    )


async def _load_session_by_id(app: "VnagApp", session_id: str) -> None:
    """加载指定历史会话并切换当前活动智能体。"""
    try:
        target = await asyncio.to_thread(
            resolve_resumed_agent, app.engine, session_id=session_id,
            path_policy=_build_path_policy(app), cwd=app.cwd,
        )
    except (ValueError, RuntimeError) as exc:
        await app._append_notice(sanitize_diagnostic(str(exc)), level="error")
        return

    if target is not None:
        await app._switch_active_agent(target, notice=f"已切换至会话: {target.name} ({target.id})")


async def _cmd_model(app: "VnagApp", arg: str) -> None:
    """直接切换模型或在后台线程发现当前网关可用模型后弹出选择器。"""
    gateway_name: str = _current_gateway_name(app)
    if arg:
        await _apply_model(app, arg)
        return

    models: list[ModelInfo] = await asyncio.to_thread(
        list_gateway_models,
        app.engine,
        gateway_name,
    )
    if app._shutting_down:
        return

    if not models:
        await app._append_notice(
            f"网关 [{gateway_name}] 未返回模型目录，请直接使用 /model <model_id> 指定。",
            level="info",
        )
        return

    options: list[PickerOption] = [
        PickerOption(
            value=model_info.id,
            label=model_info.id,
            detail=(
                f"ctx {model_info.context_window // 1000}k"
                if model_info.context_window >= 1000
                else (model_info.name or gateway_name)
            ),
        )
        for model_info in models
    ]
    modal = PickerModal(
        title=f"选择模型 · {gateway_name}",
        options=options,
        current_value=app.agent.model,
    )
    app.push_screen(
        modal,
        lambda model_id: app.submit_slash_command(f"/model {model_id}") if model_id else None,
    )


async def _apply_model(app: "VnagApp", model_id: str) -> None:
    """应用新模型、按需重置不兼容推理档位、刷新元数据并持久化到 `cli_setting.json`。"""
    if model_id != app.agent.model and app.agent.project_instructions is not None:
        await app._append_notice("请先用 /agents off 解除 AGENTS.md 绑定，再切换模型。", level="warning")
        return

    app.agent.set_model(model_id)
    gateway_name: str = _current_gateway_name(app)
    current_effort: str | None = app.agent.session.reasoning_effort
    if current_effort and not is_valid_reasoning_effort(app.engine, gateway_name, model_id, current_effort):
        app.agent.set_reasoning_effort(None)

    set_cli_value("gateway_name", gateway_name, home_dir=app.home_dir)
    set_cli_value("model_name", model_id, home_dir=app.home_dir)
    app._context_window, app._model_efforts = app._resolve_model_caps()
    app._refresh_hud()
    await app._append_notice(f"模型已切换为: {gateway_name}/{model_id}", level="info")


async def _cmd_gateway(app: "VnagApp", arg: str) -> None:
    """直接切换已注册网关或弹出多网关选择器。"""
    gateways: list[str] = app.engine.list_gateways()
    if arg:
        await _apply_gateway(app, arg)
        return

    options: list[PickerOption] = [
        PickerOption(value=gateway_name, label=gateway_name)
        for gateway_name in gateways
    ]
    modal = PickerModal(
        title="切换厂商网关",
        options=options,
        current_value=_current_gateway_name(app),
    )
    app.push_screen(
        modal,
        lambda gateway_name: (
            app.submit_slash_command(f"/gateway {gateway_name}")
            if gateway_name
            else None
        ),
    )


async def _apply_gateway(app: "VnagApp", gateway_name: str) -> None:
    """切换会话网关、在后台线程解析兼容默认模型与推理档位并持久化。"""
    if app.agent.project_instructions is not None:
        if gateway_name != _current_gateway_name(app):
            await app._append_notice("请先用 /agents off 解除 AGENTS.md 绑定，再切换网关。", level="warning")
        return

    try:
        app.agent.set_gateway(gateway_name)
    except Exception as exc:
        await app._append_notice(sanitize_diagnostic(f"切换网关失败: {exc}"), level="error")
        return

    models: list[ModelInfo] = await asyncio.to_thread(
        list_gateway_models,
        app.engine,
        gateway_name,
    )
    if app._shutting_down:
        return

    if models and app.agent.model not in {model_info.id for model_info in models}:
        app.agent.set_model(models[0].id)
        set_cli_value("model_name", models[0].id, home_dir=app.home_dir)

    current_effort: str | None = app.agent.session.reasoning_effort
    if current_effort and not is_valid_reasoning_effort(app.engine, gateway_name, app.agent.model, current_effort):
        app.agent.set_reasoning_effort(None)

    set_cli_value("gateway_name", gateway_name, home_dir=app.home_dir)
    app._context_window, app._model_efforts = app._resolve_model_caps()
    app._refresh_hud()
    await app._append_notice(
        f"网关已切换为: {gateway_name}（当前模型: {app.agent.model or '未设置'}）",
        level="info",
    )


async def _cmd_reasoning(app: "VnagApp", arg: str) -> None:
    """设置或弹窗选择当前模型的推理强度档位。"""
    gateway_name: str = _current_gateway_name(app)
    if arg:
        await _apply_reasoning(app, arg)
        return

    efforts: list[str] = ["default"]
    info: ModelInfo | None = resolve_model_info(app.engine, gateway_name, app.agent.model)
    if info is not None and info.reasoning_efforts:
        efforts.extend(info.reasoning_efforts)
    if len(efforts) == 1:
        efforts.extend(DEFAULT_REASONING_EFFORTS)

    options: list[PickerOption] = [
        PickerOption(
            value=value,
            label=value,
            detail="继承网关/Profile 默认" if value == "default" else "",
        )
        for value in efforts
    ]
    current: str = app.agent.session.reasoning_effort or "default"
    modal = PickerModal(title="选择推理强度档位", options=options, current_value=current)
    app.push_screen(
        modal,
        lambda effort: app.submit_slash_command(f"/reasoning {effort}") if effort else None,
    )


async def _apply_reasoning(app: "VnagApp", raw_effort: str) -> None:
    """校验并设置会话级 `reasoning_effort`。"""
    cleaned: str = raw_effort.strip()
    if cleaned.lower() == "default":
        app.agent.set_reasoning_effort(None)
        app._refresh_hud()
        await app._append_notice("推理强度已重置为默认。", level="info")
        return

    gateway_name: str = _current_gateway_name(app)
    if not is_valid_reasoning_effort(app.engine, gateway_name, app.agent.model, cleaned):
        await app._append_notice(f"模型 [{app.agent.model}] 不支持推理档位: {cleaned}", level="error")
        return

    app.agent.set_reasoning_effort(cleaned)
    app._refresh_hud()
    await app._append_notice(f"推理强度已设置为: {cleaned}", level="info")


async def _cmd_permission(app: "VnagApp", arg: str) -> None:
    """直接切换权限模式或弹出权限模式选择器。"""
    if arg:
        await _apply_permission(app, arg)
        return

    options: list[PickerOption] = [
        PickerOption(value=mode, label=mode, detail=description)
        for mode, description in PERMISSION_MODE_OPTIONS
    ]
    modal = PickerModal(
        title="切换会话权限模式",
        options=options,
        current_value=app.permission_mode,
    )
    app.push_screen(
        modal,
        lambda mode: app.submit_slash_command(f"/permission {mode}") if mode else None,
    )


async def _apply_permission(app: "VnagApp", raw_mode: str) -> None:
    """校验并更新当前会话与 `InteractionGate` 的权限模式。"""
    cleaned: str = raw_mode.strip().lower()
    if cleaned not in _VALID_PERMISSION_MODES:
        await app._append_notice(
            f"无效权限模式: {raw_mode}（可选: auto_edits / ask / read_only / full_auto）",
            level="error",
        )
        return

    typed_mode: TuiPermissionMode = cast(TuiPermissionMode, cleaned)
    app.permission_mode = typed_mode
    app._gate.permission_mode = typed_mode
    app._refresh_hud()
    await app._append_notice(f"权限模式已切换为: {typed_mode}", level="info")


async def _cmd_reload(app: "VnagApp", arg: str) -> None:
    """显式热刷新 Skills 目录（`/reload`）或重连单个 MCP 服务（`/reload mcp <server>`）。"""
    cleaned: str = arg.strip()
    if not cleaned or cleaned.lower() == "skills":
        try:
            names: list[str] = await asyncio.to_thread(app.engine.reload_skills)
        except Exception as exc:
            if not app._shutting_down:
                await app._append_notice(sanitize_diagnostic(f"刷新 Skills 失败: {exc}"), level="error")
            return

        if app._shutting_down:
            return

        app._refresh_after_skill_reload()

        preview: str = (
            f"（{', '.join(names[:_MAX_RELOAD_SKILL_PREVIEW])}"
            f"{'…' if len(names) > _MAX_RELOAD_SKILL_PREVIEW else ''}）"
            if names
            else ""
        )
        await app._append_notice(
            f"已刷新 Skills 目录，共 {len(names)} 项{preview}（下一轮对话生效）。",
            level="info",
        )
        return

    parts: list[str] = cleaned.split(maxsplit=1)
    if parts[0].lower() == "mcp":
        if len(parts) < 2 or not parts[1].strip():
            await app._append_notice("用法: /reload mcp <server_name>", level="warning")
            return

        server_name: str = parts[1].strip()
        try:
            schemas = await asyncio.to_thread(app.engine.reconnect_mcp_server, server_name)
        except Exception as exc:
            if not app._shutting_down:
                await app._append_notice(
                    sanitize_diagnostic(f"重连 MCP 服务 [{server_name}] 失败: {exc}"),
                    level="error",
                )
            return

        if app._shutting_down:
            return

        await app._append_notice(
            f"已重连 MCP 服务 [{server_name}]（可用工具 {len(schemas)} 个）。",
            level="info",
        )
        return

    await app._append_notice("用法: /reload（刷新 Skills）或 /reload mcp <server_name>", level="warning")


async def _cmd_export(app: "VnagApp", arg: str) -> None:
    """经 `PathPolicy` 写权限校验后，将当前会话导出为工作区 Markdown 文件。"""
    target_arg: str = arg.strip() or f"vnag_session_{app.agent.id}.md"
    policy: PathPolicy = _build_path_policy(app)
    try:
        resolved_path: Path = policy.resolve(target_arg, mode="write")
    except (PermissionError, ValueError, OSError) as exc:
        await app._append_notice(sanitize_diagnostic(f"导出路径被拒绝: {exc}"), level="error")
        return

    agent, cwd, gateway_name = app.agent, app.cwd, _current_gateway_name(app)

    def write_export() -> None:
        if isinstance(agent, WindowAgent) and agent.storage_revision is not None:
            session = agent.engine.export_session(agent.id)
        else:
            session = agent.session
        markdown = export_session_markdown(session, cwd=cwd, gateway_name=gateway_name)
        write_text_atomic(resolved_path, markdown)

    try:
        await asyncio.to_thread(write_export)
    except (OSError, RuntimeError, ValueError) as exc:
        if not app._shutting_down:
            await app._append_notice(sanitize_diagnostic(f"导出失败: {exc}"), level="error")
        return

    if app._shutting_down:
        return

    display_path: str = str(resolved_path)
    with suppress(ValueError):
        display_path = resolved_path.relative_to(app.cwd.resolve()).as_posix()
    await app._append_notice(f"已导出当前会话到: {display_path}", level="info")


async def _cmd_profile(app: "VnagApp", arg: str) -> None:
    """直接切换 Profile 或弹出 Profile 选择器。"""
    if arg:
        await _apply_profile(app, arg)
        return

    profiles: list[Profile] = app.engine.get_all_profiles()
    options: list[PickerOption] = [
        PickerOption(
            value=profile.name,
            label=profile.name,
            detail=f"{len(profile.tools)} 个工具" + (" · Skills" if profile.use_skills else ""),
        )
        for profile in profiles
    ]
    modal = PickerModal(
        title="切换智能体 Profile",
        options=options,
        current_value=app.agent.profile.name,
    )
    app.push_screen(
        modal,
        lambda name: app.submit_slash_command(f"/profile {name}") if name else None,
    )


async def _apply_profile(app: "VnagApp", profile_name: str) -> None:
    """按目标 Profile 创建新会话，继承当前网关、模型与兼容推理档位并持久化。"""
    profile: Profile | None = app.engine.get_profile(profile_name)
    if profile is None:
        available: str = ", ".join(item.name for item in app.engine.get_all_profiles())
        await app._append_notice(f"未找到 Profile: {profile_name}（可用: {available}）", level="error")
        return

    next_agent: TaskAgent = _create_session_agent(app, profile)
    set_cli_value("profile_name", profile.name, home_dir=app.home_dir)
    await app._switch_active_agent(next_agent, notice=f"已切换到 Profile: {profile.name}")


async def _cmd_fork(app: "VnagApp", arg: str) -> None:
    """创建分支会话并在切换后接管其界面钩子。"""
    try:
        child = await asyncio.to_thread(app._hooks.fork, name=arg or None, path_policy=_build_path_policy(app))
    except Exception as exc:
        await app._append_notice(sanitize_diagnostic(f"分叉会话失败: {exc}"), level="error")
        return

    await app._switch_active_agent(child, notice=f"已分叉至新会话: {child.name} ({child.id})")


async def _cmd_compact(app: "VnagApp") -> None:
    """在后台线程触发手动上下文压缩。"""
    if not project_instructions_ready(app):
        return

    await app._append_notice("正在执行上下文压缩…", level="info")
    app.query_one("#activity-bar", ActivityBar).start("压缩上下文中…")
    app._active_turn_id = app._runner.start_compact(app.agent)
    app._turn_ui_pending = True
    app._refresh_hud()


async def _cmd_copy(app: "VnagApp", arg: str) -> None:
    """复制最近一条助手正文或其中第 `n` 个围栏代码块（在后台线程调用原生剪贴板）。"""
    if not app._last_assistant_text:
        await app._append_notice("当前没有可复制的助手回复。", level="info")
        return

    target_text: str = app._last_assistant_text
    if arg:
        block_number: int | None = None
        if arg.isascii() and arg.isdigit():
            with suppress(ValueError):
                block_number = int(arg)

        if block_number is None or block_number < 1:
            await app._append_notice("用法: /copy 或 /copy <代码块序号(从 1 开始)>", level="warning")
            return

        blocks: list[str] = extract_code_blocks(app._last_assistant_text)
        index: int = block_number - 1
        if index >= len(blocks):
            await app._append_notice(f"最近回复中仅有 {len(blocks)} 个代码块。", level="warning")
            return
        target_text = blocks[index]

    ok, detail = await asyncio.to_thread(copy_text, target_text, app=app)
    if app._shutting_down:
        return
    await app._append_notice(detail, level="info" if ok else "warning")


async def _cmd_title(app: "VnagApp") -> None:
    """在后台线程生成并更新当前会话标题，避免阻塞 UI。"""
    await app._append_notice("正在生成会话标题…", level="info")
    app.query_one("#activity-bar", ActivityBar).start("生成标题中…")
    app._active_turn_id = app._runner.start_title(app.agent)
    app._turn_ui_pending = True
    app._refresh_hud()


async def _cmd_stats(app: "VnagApp") -> None:
    """展示当前会话 ID、消息数、摘要状态、Token 累计与上下文窗口占用。"""
    gateway_name: str = _current_gateway_name(app)
    window_str: str = (
        f"{app._context_tokens:,} / {app._context_window:,}"
        if app._context_window > 0
        else f"{app._context_tokens:,} / 未知"
    )
    cache_str: str = (
        f"  |  缓存命中: {app._cache_hit_rate:.0f}%"
        if app._cache_hit_rate is not None
        else ""
    )
    branch_str: str = f"  |  Git: {app._git_branch}" if app._git_branch else ""

    lines: list[str] = [
        f"会话: {app.agent.name} ({app.agent.id}){branch_str}",
        f"Profile: {app.agent.profile.name}  |  工具数: {len(app.agent.profile.tools)}",
        f"模型: {gateway_name}/{app.agent.model or '未设置'}  |  推理档位: {app.agent.reasoning_effort or '默认'}",
        (
            f"消息数: {app.agent.message_count}  |  压缩偏移: {app.agent.history_offset}"
            f"  |  累计 Token: {app._total_tokens:,} (↑{app._input_tokens:,} ↓{app._output_tokens:,})"
        ),
        f"最近步输入/窗口: {window_str}{cache_str}  |  权限模式: {app.permission_mode}",
    ]
    await app._append_notice("\n".join(lines), level="info")
