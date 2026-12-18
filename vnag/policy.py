"""无状态策略抽象基类、策略洋葱调度器与异常隔离事件观察者。"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from .constant import FinishReason, PermissionMode
from .event import AgentEvent, ApprovalRequested, QuestionAsked
from .object import Message, Request, ToolResultBlock

_logger: logging.Logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    """单会话或同进程子代理的隔离状态容器，供无状态策略读写状态与发起交互。"""

    session_id: str
    cwd: Path
    spill_dir: Path
    emit_event: Callable[[AgentEvent], None]
    permission_mode: PermissionMode = PermissionMode.WORKSPACE_WRITE
    turn_id: str = ""
    request_approval: Callable[[ApprovalRequested], Awaitable[str]] | None = None
    ask_question: Callable[[QuestionAsked], Awaitable[dict[str, Any]]] | None = None
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class LlmCallContext:
    """单步完整模型调用上下文。"""

    agent: AgentContext
    attempt_id: str
    request: Request


@dataclass
class StepResult:
    """单步聚合后的模型推理结果。"""

    attempt_id: str
    message: Message
    finish_reason: FinishReason


@dataclass
class ToolCallContext:
    """单次工具调用上下文。"""

    agent: AgentContext
    call_id: str
    name: str
    arguments: dict[str, Any]


type LlmNext = Callable[[LlmCallContext], Awaitable[StepResult]]
type ToolNext = Callable[[ToolCallContext], Awaitable[ToolResultBlock]]
type EventListener = Callable[[AgentEvent], None]


class BasePolicy:
    """
    无状态策略基类。

    子类按需覆写 on_llm_call、on_tool_call 或 on_event，未覆写的方法不会进入执行链。
    会话级状态必须保存在 ctx.agent.state 中，不在策略实例上保存可变会话状态。
    """

    name: str = ""
    order: int = 100

    async def on_llm_call(
        self,
        ctx: LlmCallContext,
        call_next: LlmNext,
    ) -> StepResult:
        """环绕单次模型调用，默认直接透传到下一层。"""
        return await call_next(ctx)

    async def on_tool_call(
        self,
        ctx: ToolCallContext,
        call_next: ToolNext,
    ) -> ToolResultBlock:
        """环绕单次工具调用，默认直接透传到下一层。"""
        return await call_next(ctx)

    def on_event(self, event: AgentEvent) -> None:
        """只读观察已发布的 AgentEvent，默认无操作。"""
        return None


class PolicyManager:
    """确定顺序的策略洋葱调度器与异常隔离事件观察者管理器。"""

    def __init__(self) -> None:
        """初始化空的策略表与事件观察者表。"""
        self._seq: int = 0
        self._policies: dict[str, tuple[int, int, BasePolicy]] = {}
        self._listeners: dict[str, tuple[int, EventListener]] = {}
        self._llm_chain: tuple[BasePolicy, ...] = ()
        self._tool_chain: tuple[BasePolicy, ...] = ()
        self._event_policies: tuple[BasePolicy, ...] = ()

    def add_policy(self, policy: BasePolicy, *, overwrite: bool = False) -> None:
        """注册命名策略；名称为空或未开启 overwrite 时重名将抛出 ValueError。"""
        if not isinstance(policy, BasePolicy):
            raise TypeError(
                f"策略必须继承 BasePolicy，实际为 {type(policy).__name__}"
            )
        if not policy.name.strip():
            raise ValueError("Policy 名称不能为空")
        if not overwrite and policy.name in self._policies:
            raise ValueError(f"Policy 名称冲突: {policy.name}")

        self._seq += 1
        self._policies[policy.name] = (policy.order, self._seq, policy)
        self._rebuild_chains()

    def remove_policy(self, name: str) -> bool:
        """按名称移除已注册策略，不存在时返回 False。"""
        removed = self._policies.pop(name, None)
        if removed is None:
            return False
        self._rebuild_chains()
        return True

    def get_policy(self, name: str) -> BasePolicy | None:
        """按名称获取已注册策略，不存在时返回 None。"""
        entry = self._policies.get(name)
        return entry[2] if entry is not None else None

    def get_all_policies(self) -> list[BasePolicy]:
        """按 (order, 注册序) 升序返回全部已注册策略列表。"""
        return [
            policy
            for _, _, policy in sorted(
                self._policies.values(),
                key=lambda item: (item[0], item[1]),
            )
        ]

    def register_event(
        self,
        name: str,
        listener: EventListener,
        *,
        overwrite: bool = False,
    ) -> None:
        """按唯一名称注册只读事件观察者；重名且未开启 overwrite 时抛出 ValueError。"""
        if not name.strip():
            raise ValueError("事件观察者名称不能为空")
        if not overwrite and name in self._listeners:
            raise ValueError(f"事件观察者名称冲突: {name}")

        self._seq += 1
        self._listeners[name] = (self._seq, listener)

    def unregister_event(self, name: str) -> bool:
        """按名称注销事件观察者，不存在时返回 False。"""
        return self._listeners.pop(name, None) is not None

    def copy(self) -> Self:
        """生成独立的策略与观察者快照，供单会话或子代理自由覆写而不影响父级。"""
        cloned: Self = type(self)()
        cloned._seq = self._seq
        cloned._policies = dict(self._policies)
        cloned._listeners = dict(self._listeners)
        cloned._rebuild_chains()
        return cloned

    def merge_from(self, staged: Self) -> tuple[list[str], list[str]]:
        """
        将暂存管理器中的策略与观察者原子合入当前管理器。

        若任意名称与当前已有项冲突，立即抛出 ValueError 且不做任何修改；
        合入成功时返回 `(新增策略名列表, 新增观察者名列表)` 便于逆序清理。
        """
        # 先全量检测策略名与观察者名冲突，保证冲突时零状态污染
        for policy_name in staged._policies:
            if policy_name in self._policies:
                raise ValueError(f"Policy 名称冲突: {policy_name}")
        for listener_name in staged._listeners:
            if listener_name in self._listeners:
                raise ValueError(f"事件观察者名称冲突: {listener_name}")

        # 按暂存注册顺序合入当前管理器并重建执行链
        added_policies: list[str] = []
        for _, _, policy in sorted(
            staged._policies.values(),
            key=lambda item: (item[0], item[1]),
        ):
            self._seq += 1
            self._policies[policy.name] = (policy.order, self._seq, policy)
            added_policies.append(policy.name)

        added_listeners: list[str] = []
        for listener_name, (_, listener) in sorted(
            staged._listeners.items(),
            key=lambda item: item[1][0],
        ):
            self._seq += 1
            self._listeners[listener_name] = (self._seq, listener)
            added_listeners.append(listener_name)

        if added_policies:
            self._rebuild_chains()
        return added_policies, added_listeners

    async def run_llm_call(self, ctx: LlmCallContext, final: LlmNext) -> StepResult:
        """按 (order, 注册序) 升序执行模型调用洋葱链（外层到内层）。"""
        current: LlmNext = final
        for policy in reversed(self._llm_chain):
            next_call: LlmNext = current

            async def _step(
                inner_ctx: LlmCallContext,
                _policy: BasePolicy = policy,
                _next: LlmNext = next_call,
            ) -> StepResult:
                return await _policy.on_llm_call(inner_ctx, _next)

            current = _step

        return await current(ctx)

    async def run_tool_call(
        self,
        ctx: ToolCallContext,
        final: ToolNext,
    ) -> ToolResultBlock:
        """按 (order, 注册序) 升序执行工具调用洋葱链，并阻止单层策略重入 call_next。"""
        current: ToolNext = final
        for policy in reversed(self._tool_chain):
            next_call: ToolNext = current

            async def _step(
                inner_ctx: ToolCallContext,
                _policy: BasePolicy = policy,
                _next: ToolNext = next_call,
            ) -> ToolResultBlock:
                invoked: bool = False

                async def _guarded_next(next_ctx: ToolCallContext) -> ToolResultBlock:
                    nonlocal invoked
                    if invoked:
                        raise RuntimeError(
                            f"策略 [{_policy.name}] 在单次工具调用中重复触发了 call_next"
                        )
                    invoked = True
                    return await _next(next_ctx)

                return await _policy.on_tool_call(inner_ctx, _guarded_next)

            current = _step

        return await current(ctx)

    def emit_event(self, event: AgentEvent) -> None:
        """同步派发只读事件副本给全部策略与观察者；单个回调异常隔离记录。"""
        # 先快照观察者列表，避免回调内增删监听影响本次遍历
        policy_targets: tuple[BasePolicy, ...] = self._event_policies
        listener_targets: list[tuple[str, EventListener]] = [
            (name, fn)
            for name, (_, fn) in sorted(
                self._listeners.items(),
                key=lambda item: item[1][0],
            )
        ]

        for policy in policy_targets:
            try:
                policy.on_event(event.model_copy(deep=True))
            except Exception:
                _logger.exception("策略 [%s] 观察事件执行异常", policy.name)

        for name, listener in listener_targets:
            try:
                listener(event.model_copy(deep=True))
            except Exception:
                _logger.exception("事件观察者 [%s] 执行异常", name)

    def _rebuild_chains(self) -> None:
        ordered: list[BasePolicy] = self.get_all_policies()
        self._llm_chain = tuple(
            policy
            for policy in ordered
            if type(policy).on_llm_call is not BasePolicy.on_llm_call
        )
        self._tool_chain = tuple(
            policy
            for policy in ordered
            if type(policy).on_tool_call is not BasePolicy.on_tool_call
        )
        self._event_policies = tuple(
            policy
            for policy in ordered
            if type(policy).on_event is not BasePolicy.on_event
        )
