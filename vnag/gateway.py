"""无状态推理网关抽象基类与出站消息回放投影。"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Sequence

from .constant import Role
from .object import (
    Chunk,
    Message,
    ModelInfo,
    ProtocolKind,
    ReplayBinding,
    Request,
    ToolSchema,
)


class BaseGateway(ABC):
    """无状态单次模型推理网关抽象基类。"""

    default_name: str = ""

    @abstractmethod
    def stream(self, request: Request) -> AsyncIterator[Chunk]:
        """执行单次无状态流式模型推理并按序产出 Chunk，不做隐式重试。"""

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """查询当前网关可用的模型元数据列表。"""

    async def close(self) -> None:
        """释放底层网络客户端与连接池资源（默认无操作）。"""
        return None


def project_messages_for_replay(
    messages: Sequence[Message],
    *,
    protocol: ProtocolKind,
    provider: str,
    model: str,
    replay_binding: ReplayBinding = "model_bound",
    tool_schemas: Sequence[ToolSchema] = (),
    preserve_open_tool_turn: bool = False,
    prefix_digest_fn: Callable[[list[Message], Sequence[ToolSchema]], str] | None = None,
) -> list[Message]:
    """
    按目标协议路由、前缀摘要绑定与开放工具轮次规则投影出站消息列表。

    返回全新的消息副本列表，不修改入参对象。当消息序列以工具结果结尾且
    preserve_open_tool_turn 为 True 时，位于最后一条用户消息之后、携带工具调用的
    助手消息将保留原生回放资格，以支持手动思考模式下的工具续调。
    """
    # 定位最后一条用户消息，判断是否处于待模型续调的开放工具轮次
    last_user_idx: int = -1
    for idx, msg in enumerate(messages):
        if msg.role == Role.USER:
            last_user_idx = idx
    in_open_tool_turn: bool = bool(messages) and messages[-1].role == Role.TOOL

    # 按序投影每条消息；非助手消息直接深拷贝，助手消息校验回放资格与前缀摘要
    projected: list[Message] = []
    for idx, msg in enumerate(messages):
        if msg.role != Role.ASSISTANT:
            projected.append(msg.model_copy(deep=True))
            continue

        keep_open: bool = (
            preserve_open_tool_turn
            and in_open_tool_turn
            and idx > last_user_idx
            and bool(msg.tool_calls)
        )
        digest: str | None = (
            prefix_digest_fn(projected, tool_schemas)
            if prefix_digest_fn is not None
            else None
        )
        projected.append(
            msg.project_for_replay(
                protocol,
                provider,
                model,
                replay_binding=replay_binding,
                current_prefix_digest=digest,
                preserve_open_tool_turn=keep_open,
            )
        )

    return projected
