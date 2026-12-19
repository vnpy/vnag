"""声明式协议方言配置、内置端点预设与静态模型能力元数据目录。"""

from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from ..object import ModelInfo, ProtocolKind, ReplayBinding

__all__ = [
    "CompletionsDialect",
    "GatewayPreset",
    "MessagesDialect",
    "get_model_info",
    "get_preset",
    "list_presets",
    "list_static_models",
    "merge_model_infos",
]


class _BaseDialect(BaseModel):
    """不可变协议方言配置基类，提供基于 ModelInfo.compat 的字段覆写。"""

    model_config = ConfigDict(frozen=True)

    def with_overrides(self, compat: Mapping[str, Any]) -> Self:
        """按 ModelInfo.compat 覆写匹配的方言字段并重新校验，返回新副本。"""
        if not compat:
            return self
        valid_fields: set[str] = set(type(self).model_fields)
        updates: dict[str, Any] = {
            key: value for key, value in compat.items() if key in valid_fields
        }
        if not updates:
            return self
        merged: dict[str, Any] = self.model_dump()
        merged.update(updates)
        return type(self).model_validate(merged)


class MessagesDialect(_BaseDialect):
    """Messages 线协议声明式方言配置（全部字段按协议机制命名）。"""

    auth: Literal["x-api-key", "bearer"] = "x-api-key"
    version_header: str | None = "2023-06-01"
    beta_headers: tuple[str, ...] = ()
    thinking_mode: Literal[
        "output_config",
        "adaptive",
        "budget",
        "toggle",
        "none",
    ] = "output_config"
    supported_efforts: tuple[str, ...] = ("off", "low", "medium", "high", "max")
    effort_budgets: dict[str, int] = Field(default_factory=dict)
    cache_control: Literal["none", "ephemeral_breakpoints"] = "none"
    replay_binding: ReplayBinding = "model_bound"
    allow_temperature_with_thinking: bool = True
    system_update: Literal["top_level", "user_reminder"] = "user_reminder"
    usage_cache_inclusive: bool = False
    unknown_block: Literal["error", "skip"] = "skip"
    default_max_tokens: int = Field(default=8192, gt=0)
    extra_headers: dict[str, str] = Field(default_factory=dict)


class CompletionsDialect(_BaseDialect):
    """Chat Completions 线协议声明式方言配置（全部字段按协议机制命名）。"""

    reasoning_mode: Literal[
        "none",
        "reasoning_effort",
        "thinking_object",
        "enable_thinking_flag",
        "reasoning_split_flag",
        "reasoning_object",
    ] = "none"
    reasoning_field: Literal["none", "reasoning_content", "reasoning_details"] = "none"
    supported_efforts: tuple[str, ...] = ("off", "low", "medium", "high", "max")
    thinking_extra: dict[str, Any] = Field(default_factory=dict)
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    include_usage: bool = True
    supports_developer_role: bool = False
    requires_reasoning_content_on_assistant: bool = False
    supports_prompt_cache_key: bool = False
    replay_binding: ReplayBinding = "model_bound"
    usage_cache_inclusive: bool = True
    extra_headers: dict[str, str] = Field(default_factory=dict)


class GatewayPreset(BaseModel):
    """单个端点的声明式预设定义（绑定基础地址、回放信任域与协议方言）。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    protocol: ProtocolKind
    provider: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    dialect: MessagesDialect | CompletionsDialect


_PRESET_ALIASES: Final[dict[str, str]] = {
    "moonshot": "kimi",
    "qwen": "bailian",
}

_TOGGLE_MESSAGES_DIALECT: Final[MessagesDialect] = MessagesDialect(
    thinking_mode="toggle",
    supported_efforts=("off", "on", "high"),
    replay_binding="allow_empty",
)

# 预设表仅声明相对方言默认值的差异字段，突出各端点协议特征
_PRESETS: Final[tuple[GatewayPreset, ...]] = (
    # Messages (/v1/messages) 预设
    GatewayPreset(
        name="deepseek",
        protocol="messages",
        provider="deepseek",
        base_url="https://api.deepseek.com/anthropic",
        dialect=MessagesDialect(
            thinking_mode="output_config",
            supported_efforts=("off", "low", "high", "max"),
        ),
    ),
    GatewayPreset(
        name="anthropic",
        protocol="messages",
        provider="anthropic",
        base_url="https://api.anthropic.com",
        dialect=MessagesDialect(
            thinking_mode="budget",
            effort_budgets={"low": 2048, "medium": 8192, "high": 16384, "max": 32768},
            cache_control="ephemeral_breakpoints",
            replay_binding="prefix_bound",
            allow_temperature_with_thinking=False,
            default_max_tokens=16384,
        ),
    ),
    GatewayPreset(
        name="minimax",
        protocol="messages",
        provider="minimax",
        base_url="https://api.minimaxi.com/anthropic",
        dialect=_TOGGLE_MESSAGES_DIALECT,
    ),
    GatewayPreset(
        name="zhipu",
        protocol="messages",
        provider="zhipu",
        base_url="https://open.bigmodel.cn/api/anthropic",
        dialect=_TOGGLE_MESSAGES_DIALECT,
    ),
    GatewayPreset(
        name="kimi",
        protocol="messages",
        provider="kimi",
        base_url="https://api.moonshot.cn/anthropic",
        dialect=_TOGGLE_MESSAGES_DIALECT,
    ),
    # Chat Completions (/v1/chat/completions) 预设
    GatewayPreset(
        name="openai",
        protocol="completions",
        provider="openai",
        base_url="https://api.openai.com/v1",
        dialect=CompletionsDialect(
            reasoning_mode="reasoning_effort",
            supported_efforts=("low", "medium", "high"),
            max_tokens_field="max_completion_tokens",
            supports_developer_role=True,
            supports_prompt_cache_key=True,
        ),
    ),
    GatewayPreset(
        name="deepseek",
        protocol="completions",
        provider="deepseek",
        base_url="https://api.deepseek.com/v1",
        dialect=CompletionsDialect(
            reasoning_mode="thinking_object",
            reasoning_field="reasoning_content",
            supported_efforts=("off", "low", "high", "max"),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="minimax",
        protocol="completions",
        provider="minimax",
        base_url="https://api.minimaxi.com/v1",
        dialect=CompletionsDialect(
            reasoning_mode="reasoning_split_flag",
            reasoning_field="reasoning_details",
            supported_efforts=("off", "on", "high"),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="zhipu",
        protocol="completions",
        provider="zhipu",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        dialect=CompletionsDialect(
            reasoning_mode="thinking_object",
            reasoning_field="reasoning_content",
            supported_efforts=("off", "on", "high"),
            thinking_extra={"clear_thinking": False},
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="kimi",
        protocol="completions",
        provider="kimi",
        base_url="https://api.moonshot.cn/v1",
        dialect=CompletionsDialect(
            reasoning_mode="none",
            reasoning_field="reasoning_content",
            supported_efforts=(),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="bailian",
        protocol="completions",
        provider="bailian",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        dialect=CompletionsDialect(
            reasoning_mode="enable_thinking_flag",
            reasoning_field="reasoning_content",
            supported_efforts=("off", "on", "high"),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="volcengine",
        protocol="completions",
        provider="volcengine",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        dialect=CompletionsDialect(
            reasoning_mode="thinking_object",
            reasoning_field="reasoning_content",
            supported_efforts=("off", "on", "high"),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
    GatewayPreset(
        name="openrouter",
        protocol="completions",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        dialect=CompletionsDialect(
            reasoning_mode="reasoning_object",
            reasoning_field="reasoning_details",
            supported_efforts=("off", "low", "medium", "high"),
            requires_reasoning_content_on_assistant=True,
        ),
    ),
)

_PRESET_INDEX: Final[dict[tuple[str, ProtocolKind], GatewayPreset]] = {
    (preset.name, preset.protocol): preset for preset in _PRESETS
}

# 常见思考档位映射复用常量
_EFFORTS_TOGGLE: Final[dict[str, str | None]] = {"off": None, "on": None, "high": None}
_EFFORTS_LMH: Final[dict[str, str | None]] = {"low": "low", "medium": "medium", "high": "high"}
_EFFORTS_OLHM: Final[dict[str, str | None]] = {"off": None, "low": "low", "high": "high", "max": "max"}
_EFFORTS_OLMH: Final[dict[str, str | None]] = {"off": None, "low": "low", "medium": "medium", "high": "high"}
_EFFORTS_OLMHM: Final[dict[str, str | None]] = {
    "off": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max",
}

# 已知主力型号的静态上下文窗口、输出上限、思考档位与 compat 覆写目录
_STATIC_MODELS: Final[tuple[ModelInfo, ...]] = (
    # DeepSeek
    ModelInfo(id="deepseek-v4-pro", provider="deepseek", name="DeepSeek-V4-Pro", context_window=1_048_576, max_output_tokens=65_536, reasoning_efforts=dict(_EFFORTS_OLHM), default_reasoning_effort="high"),
    ModelInfo(id="deepseek-flash", provider="deepseek", name="DeepSeek-V4.1-Flash", context_window=1_048_576, max_output_tokens=65_536, reasoning_efforts=dict(_EFFORTS_OLHM), default_reasoning_effort="max"),
    ModelInfo(id="deepseek-reasoner", provider="deepseek", name="DeepSeek Reasoner", context_window=128_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLHM), default_reasoning_effort="high"),
    ModelInfo(id="deepseek-chat", provider="deepseek", name="DeepSeek Chat", context_window=128_000, max_output_tokens=8_192, reasoning_efforts=dict(_EFFORTS_OLHM), default_reasoning_effort="off"),
    # Anthropic
    ModelInfo(id="claude-opus-4-6", provider="anthropic", name="Claude Opus 4.6", context_window=200_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLMHM), default_reasoning_effort="high", compat={"thinking_mode": "adaptive"}),
    ModelInfo(id="claude-sonnet-4-6", provider="anthropic", name="Claude Sonnet 4.6", context_window=200_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLMHM), default_reasoning_effort="high", compat={"thinking_mode": "adaptive"}),
    ModelInfo(id="claude-sonnet-4-5", provider="anthropic", name="Claude Sonnet 4.5", context_window=200_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLMHM), default_reasoning_effort="medium"),
    ModelInfo(id="claude-haiku-4-5", provider="anthropic", name="Claude Haiku 4.5", context_window=200_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLMH), default_reasoning_effort="off"),
    # OpenAI
    ModelInfo(id="gpt-5", provider="openai", name="GPT-5", context_window=400_000, max_output_tokens=128_000, reasoning_efforts=dict(_EFFORTS_LMH), default_reasoning_effort="medium"),
    ModelInfo(id="o3", provider="openai", name="o3", context_window=200_000, max_output_tokens=100_000, reasoning_efforts=dict(_EFFORTS_LMH), default_reasoning_effort="medium"),
    ModelInfo(id="o4-mini", provider="openai", name="o4-mini", context_window=200_000, max_output_tokens=100_000, reasoning_efforts=dict(_EFFORTS_LMH), default_reasoning_effort="medium"),
    ModelInfo(id="gpt-4o", provider="openai", name="GPT-4o", context_window=128_000, max_output_tokens=16_384, compat={"reasoning_mode": "none"}),
    # MiniMax
    ModelInfo(id="MiniMax-M2.5", provider="minimax", name="MiniMax M2.5", context_window=204_800, max_output_tokens=16_384, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    ModelInfo(id="MiniMax-M2", provider="minimax", name="MiniMax M2", context_window=204_800, max_output_tokens=16_384, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    # 智谱
    ModelInfo(id="glm-4.7", provider="zhipu", name="GLM-4.7", context_window=200_000, max_output_tokens=16_384, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    ModelInfo(id="glm-4.5", provider="zhipu", name="GLM-4.5", context_window=128_000, max_output_tokens=16_384, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    # Kimi / Moonshot
    ModelInfo(id="kimi-k2.5", provider="kimi", name="Kimi K2.5", context_window=262_144, max_output_tokens=32_768, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    ModelInfo(id="kimi-k2-thinking", provider="kimi", name="Kimi K2 Thinking", context_window=262_144, max_output_tokens=32_768),
    # 百炼
    ModelInfo(id="qwen3-max", provider="bailian", name="Qwen3 Max", context_window=262_144, max_output_tokens=32_768, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    ModelInfo(id="qwen3-coder-plus", provider="bailian", name="Qwen3 Coder Plus", context_window=1_000_000, max_output_tokens=65_536, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="off"),
    # 火山
    ModelInfo(id="doubao-seed-1-6", provider="volcengine", name="Doubao Seed 1.6", context_window=256_000, max_output_tokens=32_768, reasoning_efforts=dict(_EFFORTS_TOGGLE), default_reasoning_effort="on"),
    # OpenRouter
    ModelInfo(id="anthropic/claude-sonnet-4.5", provider="openrouter", name="Claude Sonnet 4.5 (OpenRouter)", context_window=200_000, max_output_tokens=64_000, reasoning_efforts=dict(_EFFORTS_OLMH), default_reasoning_effort="medium"),
    ModelInfo(id="deepseek/deepseek-r1", provider="openrouter", name="DeepSeek R1 (OpenRouter)", context_window=128_000, max_output_tokens=32_768, reasoning_efforts=dict(_EFFORTS_OLMH), default_reasoning_effort="high"),
)

_MODEL_INDEX: Final[dict[tuple[str, str], ModelInfo]] = {
    (item.provider, item.id): item for item in _STATIC_MODELS
}


def _normalize_preset_name(name: str) -> str:
    lowered: str = name.strip().lower()
    return _PRESET_ALIASES.get(lowered, lowered)


def get_preset(name: str, *, protocol: ProtocolKind) -> GatewayPreset:
    """按预设名与协议类型查找内置端点预设深拷贝，不存在时直接抛出 KeyError。"""
    canonical: str = _normalize_preset_name(name)
    preset: GatewayPreset | None = _PRESET_INDEX.get((canonical, protocol))
    if preset is None:
        raise KeyError(f"未找到协议 [{protocol}] 的内置预设: {name!r}")
    return preset.model_copy(deep=True)


def list_presets(*, protocol: ProtocolKind | None = None) -> list[GatewayPreset]:
    """列出全部内置端点预设深拷贝（可按协议过滤）。"""
    return [
        preset.model_copy(deep=True)
        for preset in _PRESETS
        if protocol is None or preset.protocol == protocol
    ]


def get_model_info(provider: str, model_id: str) -> ModelInfo | None:
    """按回放信任域 provider 与模型 ID 查询静态模型元数据副本，缺失时返回 None。"""
    canonical: str = _normalize_preset_name(provider)
    found: ModelInfo | None = _MODEL_INDEX.get((canonical, model_id))
    return found.model_copy(deep=True) if found is not None else None


def list_static_models(provider: str) -> list[ModelInfo]:
    """返回指定 provider 的全部内置静态模型元数据深拷贝列表。"""
    canonical: str = _normalize_preset_name(provider)
    return [
        item.model_copy(deep=True)
        for item in _STATIC_MODELS
        if item.provider == canonical
    ]


def merge_model_infos(
    dynamic: Sequence[ModelInfo],
    static: Sequence[ModelInfo],
) -> list[ModelInfo]:
    """
    将动态接口返回的模型列表与静态目录能力元数据合并。

    以动态列表为在线真源，逐项补全缺失的窗口上限、最大输出、思考档位与 compat 覆写，
    不原地修改入参对象。
    """
    static_map: dict[str, ModelInfo] = {item.id: item for item in static}
    merged: list[ModelInfo] = []

    for item in dynamic:
        base: ModelInfo | None = static_map.get(item.id)
        if base is None:
            merged.append(item.model_copy(deep=True))
            continue

        merged.append(
            ModelInfo(
                id=item.id,
                provider=item.provider or base.provider,
                name=item.name or base.name,
                context_window=item.context_window or base.context_window,
                max_output_tokens=item.max_output_tokens or base.max_output_tokens,
                reasoning_efforts=(
                    dict(item.reasoning_efforts)
                    if item.reasoning_efforts
                    else dict(base.reasoning_efforts)
                ),
                default_reasoning_effort=(
                    item.default_reasoning_effort
                    if item.default_reasoning_effort is not None
                    else base.default_reasoning_effort
                ),
                compat={**base.compat, **item.compat},
            )
        )

    return merged
