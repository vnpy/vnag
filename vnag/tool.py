"""工具抽象、无损 Schema 推导、并行/写屏障批次流水线与溢写落盘辅助。"""

import asyncio
import copy
import inspect
import secrets
import types
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Literal,
    Self,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, create_model
from pydantic.fields import FieldInfo

from .constant import ErrorCode
from .event import FileChanged, FileDiff, ToolFinished, ToolStarted
from .object import ToolCallBlock, ToolResultBlock, ToolSchema
from .path_policy import PathAccessError
from .policy import AgentContext, PolicyManager, ToolCallContext

ToolAccess = Literal["read", "write", "execute", "network", "session"]
type ToolHandler = Callable[
    [dict[str, Any], ToolCallContext],
    Awaitable["ToolOutput | str"],
]
type DispatchCallback = Callable[[ToolCallBlock], Awaitable[None] | None]


class ToolError(RuntimeError):
    """工具显式业务或参数错误，统一规范为带 ErrorCode 的失败工具结果。"""

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode = ErrorCode.TOOL_EXECUTION_ERROR,
    ) -> None:
        """记录错误消息与结构化错误码。"""
        self.code: ErrorCode = code
        super().__init__(message)


@dataclass(frozen=True)
class ToolOutput:
    """工具执行的标准结构化返回，支持携带扩展元数据与文件差异。"""

    content: str
    is_error: bool = False
    error_code: ErrorCode | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    diffs: tuple[FileDiff, ...] = ()


class ToolBatchCancelled(asyncio.CancelledError):
    """批次执行期间被取消时抛出的 CancelledError 子类，携带按请求序补齐的结算结果。"""

    def __init__(self, results: list[ToolResultBlock]) -> None:
        """保存已按原调用顺序补齐的完整工具结果列表。"""
        self.results: list[ToolResultBlock] = results
        super().__init__("工具批次执行已取消")


def _encode_spill_segment(raw: str) -> str:
    """将任意建议文件名编码为跨平台安全、防穿越的单个文件名片段。"""
    if not raw or raw in (".", ".."):
        return "output.txt"

    out: list[str] = []
    for ch in raw:
        if ch.isascii() and (ch.isalnum() or ch in "._-"):
            out.append(ch)
        else:
            out.append("_")

    cleaned: str = "".join(out).strip(" .")
    return cleaned or "output.txt"


def save_spill_text(
    spill_dir: Path,
    suggested_name: str,
    content: str,
) -> tuple[Path, int]:
    """将大段工具输出安全落盘至当前会话 spill_dir，返回 `(落盘路径, UTF-8 字节数)`。"""
    spill_dir.mkdir(parents=True, exist_ok=True)
    safe_name: str = _encode_spill_segment(suggested_name)
    token: str = secrets.token_hex(6)
    target: Path = (spill_dir / f"{token}-{safe_name}").resolve()
    encoded: bytes = content.encode("utf-8")

    # 使用独占创建模式避免并发工具覆盖同名溢写文件
    with target.open("xb") as f:
        f.write(encoded)
    return target, len(encoded)


def _strip_redundant_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """清理 Pydantic 生成的冗余 title 字段，保持对外 JSON Schema 简洁稳定。"""
    cleaned: dict[str, Any] = copy.deepcopy(schema)
    cleaned.pop("title", None)
    for section in ("properties", "$defs"):
        mapping: Any = cleaned.get(section)
        if isinstance(mapping, dict):
            for entry in mapping.values():
                if isinstance(entry, dict):
                    entry.pop("title", None)
    return cleaned


class _DispatchFailedError(RuntimeError):
    """写前派发回调失败的内部包装异常，用于立即中断批次并禁止继续派发后续工具。"""

    def __init__(self, original: Exception) -> None:
        self.original: Exception = original
        super().__init__(str(original))


def _extract_param_spec(
    param: inspect.Parameter,
    annotation: Any,
) -> tuple[Any, Any]:
    """保留 Annotated 中全部 Pydantic 约束元数据，仅将纯字符串描述合入 Field。"""
    has_default: bool = param.default is not inspect.Parameter.empty
    default_val: Any = param.default if has_default else ...

    if get_origin(annotation) is not Annotated:
        return (annotation, default_val)

    args: tuple[Any, ...] = get_args(annotation)
    base_type: Any = args[0]
    description: str | None = None
    kept_meta: list[Any] = []

    for meta in args[1:]:
        if isinstance(meta, str):
            if description is None:
                description = meta
            continue
        kept_meta.append(meta)

    if description is not None:
        # 仅在现有 FieldInfo 均未声明 description 时补充字符串描述，不覆盖显式 Field
        has_field_desc: bool = any(
            isinstance(item, FieldInfo) and item.description is not None
            for item in kept_meta
        )
        if not has_field_desc:
            kept_meta.append(Field(description=description))

    if not kept_meta:
        return (base_type, default_val)

    rebuilt_annotation: Any = Annotated[(base_type, *kept_meta)]
    return (rebuilt_annotation, default_val)


def _is_tool_context_annotation(annotation: Any) -> bool:
    """判断参数注解是否声明注入 ToolCallContext（兼容 Optional / Union 形式）。"""
    target: Any = annotation
    if get_origin(target) is Annotated:
        target = get_args(target)[0]
    if isinstance(target, type) and issubclass(target, ToolCallContext):
        return True

    origin: Any = get_origin(target)
    if origin is types.UnionType:
        non_none: list[Any] = [
            member for member in get_args(target) if member is not types.NoneType
        ]
        if len(non_none) == 1:
            return _is_tool_context_annotation(non_none[0])
    return False


def _format_validation_error(exc: ValidationError) -> str:
    """将 Pydantic 参数校验失败折叠为面向模型的简明修正提示。"""
    details: list[str] = []
    for err in exc.errors():
        loc: str = ".".join(str(part) for part in err.get("loc", ())) or "arguments"
        msg: str = str(err.get("msg", "invalid value"))
        details.append(f"{loc}: {msg}")
    return "; ".join(details)


class LocalTool:
    """
    本地工具定义与执行封装。

    内置工具直接绑定字面 JSON Schema；用户函数通过 @tool 自动利用 Pydantic
    TypeAdapter 推导无损 Schema 并执行参数校验。
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        concurrency_safe: bool = False,
        guidance: str = "",
        access: ToolAccess | None = None,
    ) -> None:
        """初始化工具元数据与异步执行句柄。"""
        if not name.strip():
            raise ValueError("Tool 名称不能为空")
        if not description.strip():
            raise ValueError(f"Tool [{name}] 缺少 description")

        self.name: str = name.strip()
        self.description: str = description.strip()
        self.parameters: dict[str, Any] = copy.deepcopy(parameters)
        self.handler: ToolHandler = handler
        self.concurrency_safe: bool = concurrency_safe
        self.guidance: str = guidance.strip()
        self.access: ToolAccess = (
            access if access is not None else ("read" if concurrency_safe else "write")
        )

    def get_schema(self) -> ToolSchema:
        """返回面向模型的纯描述性 ToolSchema 深拷贝。"""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=copy.deepcopy(self.parameters),
        )

    async def invoke(
        self,
        arguments: dict[str, Any],
        ctx: ToolCallContext,
    ) -> ToolOutput:
        """调用底层工具处理函数并将返回值归一为 ToolOutput。"""
        raw_result: ToolOutput | str = await self.handler(arguments, ctx)
        if isinstance(raw_result, ToolOutput):
            return raw_result
        return ToolOutput(content=str(raw_result))


@overload
def tool(
    func: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    concurrency_safe: bool = False,
    guidance: str = "",
    access: ToolAccess | None = None,
) -> LocalTool: ...


@overload
def tool(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    concurrency_safe: bool = False,
    guidance: str = "",
    access: ToolAccess | None = None,
) -> Callable[[Callable[..., Any]], LocalTool]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    concurrency_safe: bool = False,
    guidance: str = "",
    access: ToolAccess | None = None,
) -> LocalTool | Callable[[Callable[..., Any]], LocalTool]:
    """
    将普通同步或异步函数声明为 LocalTool 的装饰器。

    支持无参 `@tool` 或带参 `@tool(concurrency_safe=True, guidance=...)`，
    通过 Pydantic TypeAdapter 自动推导无损 JSON Schema 并校验入参，同时自动识别与注入
    声明为 `ToolCallContext` 的上下文参数。同步函数经 `asyncio.to_thread()` 在工作线程
    执行，取消时无法强制中断已进入线程的代码（调用方会收到 `TOOL_OUTCOME_UNKNOWN` 结算）。
    """

    def _decorator(fn: Callable[..., Any]) -> LocalTool:
        tool_name: str = (name or fn.__name__).strip()
        raw_doc: str = inspect.getdoc(fn) or ""
        tool_desc: str = (description or raw_doc or f"Execute {tool_name}.").strip()

        sig: inspect.Signature = inspect.signature(fn)
        hints: dict[str, Any] = get_type_hints(fn, include_extras=True)

        context_param: str | None = None
        field_specs: dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                raise TypeError(
                    f"工具函数 [{tool_name}] 自动推导 Schema 时不支持 *{param_name}"
                )

            ann: Any = hints.get(param_name, Any)
            if _is_tool_context_annotation(ann):
                if context_param is not None:
                    raise TypeError(
                        f"工具函数 [{tool_name}] 至多声明一个 ToolCallContext 参数"
                    )
                context_param = param_name
                continue

            field_specs[param_name] = _extract_param_spec(param, ann)

        args_model: Any = create_model(
            f"_{tool_name}_Args",
            __config__=ConfigDict(extra="forbid"),
            **field_specs,
        )
        validator: TypeAdapter[Any] = TypeAdapter(args_model)
        derived_schema: dict[str, Any] = _strip_redundant_titles(
            validator.json_schema()
        )
        is_async: bool = inspect.iscoroutinefunction(fn)

        async def _wrapped(
            arguments: dict[str, Any],
            ctx: ToolCallContext,
        ) -> ToolOutput | str:
            try:
                validated_model: Any = validator.validate_python(arguments)
            except ValidationError as exc:
                raise ToolError(
                    f"Invalid arguments for '{tool_name}': {_format_validation_error(exc)}",
                    code=ErrorCode.INVALID_TOOL_ARGUMENTS,
                ) from exc

            call_kwargs: dict[str, Any] = {
                field_name: getattr(validated_model, field_name)
                for field_name in field_specs
            }
            if context_param is not None:
                call_kwargs[context_param] = ctx

            if is_async:
                result: ToolOutput | str = await fn(**call_kwargs)
                return result
            result = await asyncio.to_thread(fn, **call_kwargs)
            return result

        return LocalTool(
            name=tool_name,
            description=tool_desc,
            parameters=derived_schema,
            handler=_wrapped,
            concurrency_safe=concurrency_safe,
            guidance=guidance,
            access=access,
        )

    if func is not None:
        return _decorator(func)
    return _decorator


def _error_result(
    call: ToolCallBlock,
    content: str,
    code: ErrorCode,
) -> ToolResultBlock:
    """构造带标准错误码的失败工具结果。"""
    return ToolResultBlock(
        call_id=call.call_id,
        name=call.name,
        content=content,
        is_error=True,
        error_code=code,
    )


def _emit_finished(
    agent_ctx: AgentContext,
    call: ToolCallBlock,
    result: ToolResultBlock,
    diffs: Sequence[FileDiff] = (),
) -> None:
    """向会话事件流发出单条 ToolFinished 事件。"""
    agent_ctx.emit_event(
        ToolFinished(
            session_id=agent_ctx.session_id,
            turn_id=agent_ctx.turn_id,
            call_id=call.call_id,
            name=call.name,
            output=result.content,
            is_error=result.is_error,
            diffs=list(diffs),
        )
    )


async def _reap_tasks(tasks: list[asyncio.Task[None]]) -> None:
    """向尚未收到取消请求的任务补发一次取消并屏蔽外部取消以等待清理完成。"""
    if not tasks:
        return
    for task in tasks:
        if not task.done() and task.cancelling() == 0:
            task.cancel()
    await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))


def _partition_waves(
    calls: Sequence[ToolCallBlock],
    frozen: dict[str, LocalTool],
) -> list[tuple[bool, list[tuple[int, ToolCallBlock]]]]:
    """将一批工具调用切分为连续只读并行波次与写/未知工具独占屏障。"""
    waves: list[tuple[bool, list[tuple[int, ToolCallBlock]]]] = []
    for idx, call in enumerate(calls):
        target: LocalTool | None = frozen.get(call.name)
        is_concurrent: bool = target is not None and target.concurrency_safe
        if is_concurrent and waves and waves[-1][0]:
            waves[-1][1].append((idx, call))
        else:
            waves.append((is_concurrent, [(idx, call)]))
    return waves


def _settle_cancelled_batch(
    calls: Sequence[ToolCallBlock],
    results: list[ToolResultBlock | None],
    dispatched: list[bool],
    agent_ctx: AgentContext,
) -> list[ToolResultBlock]:
    """按原调用顺序补齐取消批次中的每个工具结果并广播闭合事件。"""
    settled: list[ToolResultBlock] = []
    for idx, call in enumerate(calls):
        existing: ToolResultBlock | None = results[idx]
        if existing is not None:
            settled.append(existing)
            continue

        if dispatched[idx]:
            aborted: ToolResultBlock = _error_result(
                call,
                (
                    "Error: Tool execution was cancelled after dispatch; "
                    "its outcome is unknown. Do not blindly retry "
                    "side-effecting operations."
                ),
                ErrorCode.TOOL_OUTCOME_UNKNOWN,
            )
        else:
            aborted = _error_result(
                call,
                "Error: Tool call was aborted before dispatch.",
                ErrorCode.ABORTED_BEFORE_DISPATCH,
            )
        settled.append(aborted)
        _emit_finished(agent_ctx, call, aborted)
    return settled


class ToolManager:
    """
    工具注册表、确定排序可见视图与并发/屏障批次执行调度器。

    连续只读工具按上限并行执行，写工具与未知工具形成独占屏障，全部结果按原请求顺序提交；
    中途取消时严格区分未派发（ABORTED_BEFORE_DISPATCH）与已派发未结算（TOOL_OUTCOME_UNKNOWN）。
    """

    def __init__(self) -> None:
        """初始化空工具注册表。"""
        self._tools: dict[str, LocalTool] = {}

    def add_tool(self, local_tool: LocalTool, *, overwrite: bool = False) -> None:
        """注册命名工具；未开启 overwrite 时重名将抛出 ValueError。"""
        if not isinstance(local_tool, LocalTool):
            raise TypeError(
                f"工具必须为 LocalTool 实例，实际为 {type(local_tool).__name__}"
            )
        if not overwrite and local_tool.name in self._tools:
            raise ValueError(f"Tool 名称冲突: {local_tool.name}")
        self._tools[local_tool.name] = local_tool

    def remove_tool(self, name: str) -> bool:
        """按名称移除工具，不存在时返回 False。"""
        return self._tools.pop(name, None) is not None

    def get_tool(self, name: str) -> LocalTool | None:
        """按名称获取已注册工具，不存在时返回 None。"""
        return self._tools.get(name)

    def get_all_tools(self) -> list[LocalTool]:
        """按工具名字典序返回全部已注册工具列表。"""
        return [self._tools[name] for name in sorted(self._tools)]

    def copy(self) -> Self:
        """生成独立的工具表快照，供单会话或子代理按需增删而不影响父级。"""
        cloned: Self = type(self)()
        cloned._tools = dict(self._tools)
        return cloned

    def check_conflicts(self, staged: Self) -> None:
        """预检暂存工具表与当前表是否存在重名冲突，不修改任何状态。"""
        for tool_name in staged._tools:
            if tool_name in self._tools:
                raise ValueError(f"Tool 名称冲突: {tool_name}")

    def merge_from(self, staged: Self) -> list[str]:
        """将暂存工具表原子合入当前管理器，冲突时零污染抛错，成功返回新增名称列表。"""
        self.check_conflicts(staged)
        added: list[str] = []
        for tool_name in sorted(staged._tools):
            self._tools[tool_name] = staged._tools[tool_name]
            added.append(tool_name)
        return added

    def get_visible_tools(
        self,
        allowlist: Sequence[str] | None = None,
    ) -> tuple[LocalTool, ...]:
        """冻结并按工具名字典序返回当前可见工具元组。"""
        if allowlist is None:
            return tuple(self._tools[name] for name in sorted(self._tools))

        allowed: set[str] = set(allowlist)
        return tuple(
            self._tools[name] for name in sorted(self._tools) if name in allowed
        )

    def get_tool_schemas(
        self,
        allowlist: Sequence[str] | None = None,
    ) -> list[ToolSchema]:
        """返回冻结确定顺序的可见工具 ToolSchema 列表。"""
        return [item.get_schema() for item in self.get_visible_tools(allowlist)]

    def get_tool_guidance(
        self,
        allowlist: Sequence[str] | None = None,
    ) -> dict[str, str]:
        """返回当前可见且声明了非空 guidance 的工具指引映射。"""
        return {
            item.name: item.guidance
            for item in self.get_visible_tools(allowlist)
            if item.guidance
        }

    async def execute_batch(
        self,
        calls: Sequence[ToolCallBlock],
        agent_ctx: AgentContext,
        *,
        policies: PolicyManager | None = None,
        visible_tools: Sequence[str] | None = None,
        on_dispatch: DispatchCallback | None = None,
        max_concurrency: int = 10,
    ) -> list[ToolResultBlock]:
        """
        按并发/独占屏障规则执行一批工具调用，严格按原调用顺序返回结果。

        取消时等待已启动任务清理并按原序补全每个 call_id 的闭合结果，随后抛出
        ToolBatchCancelled（其 .results 区分未派发与派发后结果未知）。
        """
        if not 1 <= max_concurrency <= 10:
            raise ValueError("max_concurrency 必须位于 1 到 10 之间")
        if not calls:
            return []

        # 1. 步前冻结可见工具映射并切分为并行只读波次与独占屏障波次
        frozen: dict[str, LocalTool] = {
            item.name: item for item in self.get_visible_tools(visible_tools)
        }
        waves = _partition_waves(calls, frozen)
        results: list[ToolResultBlock | None] = [None] * len(calls)
        dispatched: list[bool] = [False] * len(calls)

        async def _execute_one(idx: int, call: ToolCallBlock) -> None:
            agent_ctx.emit_event(
                ToolStarted(
                    session_id=agent_ctx.session_id,
                    turn_id=agent_ctx.turn_id,
                    call_id=call.call_id,
                    name=call.name,
                    arguments=copy.deepcopy(call.arguments),
                )
            )

            target: LocalTool | None = frozen.get(call.name)
            if target is None:
                unknown: ToolResultBlock = _error_result(
                    call,
                    f"Error: Unknown tool '{call.name}'.",
                    ErrorCode.UNKNOWN_TOOL,
                )
                results[idx] = unknown
                _emit_finished(agent_ctx, call, unknown)
                return

            diffs_box: list[FileDiff] = []

            async def _final(inner_ctx: ToolCallContext) -> ToolResultBlock:
                # 先完成写前派发回调再置位 dispatched，确保持久化失败或回调期间取消不误报已派发
                if on_dispatch is not None:
                    try:
                        maybe = on_dispatch(call)
                        if inspect.isawaitable(maybe):
                            await maybe
                    except Exception as exc:
                        raise _DispatchFailedError(exc) from exc
                dispatched[idx] = True

                try:
                    output: ToolOutput = await target.invoke(
                        inner_ctx.arguments,
                        inner_ctx,
                    )
                except ToolError as exc:
                    return _error_result(call, f"Error: {exc}", exc.code)
                except PathAccessError as exc:
                    return _error_result(
                        call, f"Error: {exc}", ErrorCode.PERMISSION_DENIED
                    )
                except ValidationError as exc:
                    return _error_result(
                        call,
                        f"Error: Invalid arguments for '{call.name}': {_format_validation_error(exc)}",
                        ErrorCode.INVALID_TOOL_ARGUMENTS,
                    )
                except Exception as exc:
                    return _error_result(
                        call, f"Error: {exc}", ErrorCode.TOOL_EXECUTION_ERROR
                    )

                if output.diffs:
                    diffs_box.extend(output.diffs)

                return ToolResultBlock(
                    call_id=call.call_id,
                    name=call.name,
                    content=output.content,
                    is_error=output.is_error,
                    error_code=output.error_code,
                    meta=copy.deepcopy(output.meta),
                )

            tool_ctx = ToolCallContext(
                agent=agent_ctx,
                call_id=call.call_id,
                name=call.name,
                arguments=copy.deepcopy(call.arguments),
            )
            try:
                outcome: ToolResultBlock = (
                    await policies.run_tool_call(tool_ctx, _final)
                    if policies is not None
                    else await _final(tool_ctx)
                )
            except _DispatchFailedError as exc:
                raise exc.original from exc
            except Exception as exc:
                outcome = _error_result(
                    call, f"Error: {exc}", ErrorCode.TOOL_EXECUTION_ERROR
                )

            results[idx] = outcome
            if diffs_box and not outcome.is_error:
                agent_ctx.emit_event(
                    FileChanged(
                        session_id=agent_ctx.session_id,
                        turn_id=agent_ctx.turn_id,
                        diffs=list(diffs_box),
                    )
                )
            _emit_finished(agent_ctx, call, outcome, diffs_box)

        # 2. 按波次调度执行；捕获取消并等待已启动任务清理后按原序补齐中止状态
        active_tasks: list[asyncio.Task[None]] = []
        try:
            for is_concurrent, wave_items in waves:
                if not is_concurrent or len(wave_items) == 1:
                    for idx, call in wave_items:
                        await _execute_one(idx, call)
                    continue

                semaphore = asyncio.Semaphore(max_concurrency)

                async def _bounded_run(
                    item_idx: int,
                    item_call: ToolCallBlock,
                    sem: asyncio.Semaphore = semaphore,
                ) -> None:
                    async with sem:
                        await _execute_one(item_idx, item_call)

                active_tasks = [
                    asyncio.create_task(
                        _bounded_run(idx, call),
                        name=f"vnag-tool-{call.call_id}",
                    )
                    for idx, call in wave_items
                ]
                await asyncio.gather(*active_tasks)
                active_tasks = []
        except asyncio.CancelledError:
            await _reap_tasks(active_tasks)
            settled: list[ToolResultBlock] = _settle_cancelled_batch(
                calls, results, dispatched, agent_ctx
            )
            raise ToolBatchCancelled(settled) from None
        except BaseException:
            await _reap_tasks(active_tasks)
            raise

        return [item for item in results if item is not None]
