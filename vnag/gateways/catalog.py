"""
静态模型能力元数据目录与在线模型列表合并辅助。

多数厂商的 `/models` 接口仅返回模型 ID，缺少上下文窗口、最大输出与推理档位等能力元数据；
本模块维护离线主力模型目录、支持带日期后缀快照 ID 的基线回退匹配，
并提供在线列表与静态目录的无副作用合并能力。
"""

from collections.abc import Sequence
import re
from typing import Final

from ..object import ModelInfo

__all__ = [
    "get_model_info",
    "list_static_models",
    "merge_model_infos",
]

# 匹配末尾日期快照后缀（-YYYYMMDD 或 -YYYY-MM-DD），供未知快照 ID 回退到基线模型
_DATE_SUFFIX_PATTERN: Final[re.Pattern[str]] = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")

# 常见厂商别名归一化映射（如调用方传 moonshot/qwen/google 时统一对齐目录 provider）
_PROVIDER_ALIASES: Final[dict[str, str]] = {
    "moonshot": "kimi",
    "qwen": "bailian",
    "google": "gemini",
}

# 各厂商与代际模型支持的推理强度档位预设
_EFFORTS_BINARY: Final[tuple[str, ...]] = ("off", "on")
_EFFORTS_STANDARD: Final[tuple[str, ...]] = ("low", "medium", "high")
_EFFORTS_STANDARD_OFF: Final[tuple[str, ...]] = ("off", "low", "medium", "high")
_EFFORTS_OPENAI_GPT54: Final[tuple[str, ...]] = ("off", "low", "medium", "high", "xhigh")
_EFFORTS_DEEPSEEK: Final[tuple[str, ...]] = ("off", "low", "high", "max")
_EFFORTS_CLAUDE: Final[tuple[str, ...]] = ("off", "low", "medium", "high", "max")
_EFFORTS_CLAUDE_47: Final[tuple[str, ...]] = (
    "off",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

# 已知主力模型的静态窗口上限、输出上限与推理档位元数据目录
_STATIC_MODELS: Final[tuple[ModelInfo, ...]] = (
    # DeepSeek
    ModelInfo(
        id="deepseek-v4-pro",
        provider="deepseek",
        name="DeepSeek-V4-Pro",
        context_window=1_000_000,
        max_output_tokens=384_000,
        reasoning_efforts=list(_EFFORTS_DEEPSEEK),
        default_reasoning_effort="high",
    ),
    ModelInfo(
        id="deepseek-flash",
        provider="deepseek",
        name="DeepSeek-V4.1-Flash",
        context_window=1_000_000,
        max_output_tokens=384_000,
        reasoning_efforts=list(_EFFORTS_DEEPSEEK),
        default_reasoning_effort="max",
    ),
    ModelInfo(
        id="deepseek-reasoner",
        provider="deepseek",
        name="DeepSeek Reasoner",
        context_window=128_000,
        max_output_tokens=64_000,
        reasoning_efforts=list(_EFFORTS_DEEPSEEK),
        default_reasoning_effort="high",
    ),
    ModelInfo(
        id="deepseek-chat",
        provider="deepseek",
        name="DeepSeek Chat",
        context_window=128_000,
        max_output_tokens=8_192,
        reasoning_efforts=list(_EFFORTS_DEEPSEEK),
        default_reasoning_effort="off",
    ),

    # Anthropic
    ModelInfo(
        id="claude-opus-4-7",
        provider="anthropic",
        name="Claude Opus 4.7",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning_efforts=list(_EFFORTS_CLAUDE_47),
        default_reasoning_effort="high",
    ),
    ModelInfo(
        id="claude-opus-4-6",
        provider="anthropic",
        name="Claude Opus 4.6",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning_efforts=list(_EFFORTS_CLAUDE),
        default_reasoning_effort="high",
    ),
    ModelInfo(
        id="claude-sonnet-4-6",
        provider="anthropic",
        name="Claude Sonnet 4.6",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning_efforts=list(_EFFORTS_CLAUDE),
        default_reasoning_effort="high",
    ),
    ModelInfo(
        id="claude-sonnet-4-5",
        provider="anthropic",
        name="Claude Sonnet 4.5",
        context_window=200_000,
        max_output_tokens=64_000,
        reasoning_efforts=list(_EFFORTS_CLAUDE),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="claude-haiku-4-5",
        provider="anthropic",
        name="Claude Haiku 4.5",
        context_window=200_000,
        max_output_tokens=64_000,
        reasoning_efforts=list(_EFFORTS_STANDARD_OFF),
        default_reasoning_effort="off",
    ),

    # OpenAI
    ModelInfo(
        id="gpt-5.4",
        provider="openai",
        name="GPT-5.4",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning_efforts=list(_EFFORTS_OPENAI_GPT54),
        default_reasoning_effort="off",
    ),
    ModelInfo(
        id="gpt-5",
        provider="openai",
        name="GPT-5",
        context_window=400_000,
        max_output_tokens=128_000,
        reasoning_efforts=list(_EFFORTS_STANDARD),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="o3",
        provider="openai",
        name="o3",
        context_window=200_000,
        max_output_tokens=100_000,
        reasoning_efforts=list(_EFFORTS_STANDARD),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="o4-mini",
        provider="openai",
        name="o4-mini",
        context_window=200_000,
        max_output_tokens=100_000,
        reasoning_efforts=list(_EFFORTS_STANDARD),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="gpt-4o",
        provider="openai",
        name="GPT-4o",
        context_window=128_000,
        max_output_tokens=16_384,
    ),

    # Gemini
    ModelInfo(
        id="gemini-2.5-pro",
        provider="gemini",
        name="Gemini 2.5 Pro",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning_efforts=list(_EFFORTS_STANDARD),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="gemini-2.5-flash",
        provider="gemini",
        name="Gemini 2.5 Flash",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning_efforts=list(_EFFORTS_STANDARD_OFF),
        default_reasoning_effort="medium",
    ),

    # MiniMax
    ModelInfo(
        id="MiniMax-M2.5",
        provider="minimax",
        name="MiniMax M2.5",
        context_window=204_800,
        max_output_tokens=16_384,
    ),
    ModelInfo(
        id="MiniMax-M2",
        provider="minimax",
        name="MiniMax M2",
        context_window=204_800,
        max_output_tokens=16_384,
    ),

    # 智谱
    ModelInfo(
        id="glm-4.7",
        provider="zhipu",
        name="GLM-4.7",
        context_window=200_000,
        max_output_tokens=16_384,
        reasoning_efforts=list(_EFFORTS_BINARY),
        default_reasoning_effort="on",
    ),
    ModelInfo(
        id="glm-4.5",
        provider="zhipu",
        name="GLM-4.5",
        context_window=128_000,
        max_output_tokens=16_384,
        reasoning_efforts=list(_EFFORTS_BINARY),
        default_reasoning_effort="on",
    ),

    # Kimi / Moonshot
    ModelInfo(
        id="kimi-k2.5",
        provider="kimi",
        name="Kimi K2.5",
        context_window=262_144,
        max_output_tokens=32_768,
    ),
    ModelInfo(
        id="kimi-k2-thinking",
        provider="kimi",
        name="Kimi K2 Thinking",
        context_window=262_144,
        max_output_tokens=32_768,
    ),

    # 百炼
    ModelInfo(
        id="qwen3-max",
        provider="bailian",
        name="Qwen3 Max",
        context_window=262_144,
        max_output_tokens=32_768,
        reasoning_efforts=list(_EFFORTS_BINARY),
        default_reasoning_effort="on",
    ),
    ModelInfo(
        id="qwen3-coder-plus",
        provider="bailian",
        name="Qwen3 Coder Plus",
        context_window=1_000_000,
        max_output_tokens=65_536,
        reasoning_efforts=list(_EFFORTS_BINARY),
        default_reasoning_effort="off",
    ),

    # 火山
    ModelInfo(
        id="doubao-seed-1-6",
        provider="volcengine",
        name="Doubao Seed 1.6",
        context_window=256_000,
        max_output_tokens=32_768,
        reasoning_efforts=list(_EFFORTS_BINARY),
        default_reasoning_effort="on",
    ),

    # OpenRouter
    ModelInfo(
        id="anthropic/claude-sonnet-4.5",
        provider="openrouter",
        name="Claude Sonnet 4.5 (OpenRouter)",
        context_window=200_000,
        max_output_tokens=64_000,
        reasoning_efforts=list(_EFFORTS_STANDARD_OFF),
        default_reasoning_effort="medium",
    ),
    ModelInfo(
        id="deepseek/deepseek-r1",
        provider="openrouter",
        name="DeepSeek R1 (OpenRouter)",
        context_window=128_000,
        max_output_tokens=32_768,
        reasoning_efforts=list(_EFFORTS_STANDARD_OFF),
        default_reasoning_effort="high",
    ),
)

# 双级静态索引：优先按 (provider, id) 精确命中以区分跨平台同名模型，未命中时再按 id 兜底
_MODEL_BY_PROVIDER_ID: Final[dict[tuple[str, str], ModelInfo]] = {
    (item.provider, item.id): item for item in _STATIC_MODELS
}

_MODEL_BY_ID: Final[dict[str, ModelInfo]] = {
    item.id: item for item in _STATIC_MODELS
}


def _normalize_provider(provider: str) -> str:
    """规范化 provider 名称并处理常见厂商别名。"""
    lowered: str = provider.strip().lower()
    return _PROVIDER_ALIASES.get(lowered, lowered)


def _lookup_static_model(model_id: str, provider: str) -> ModelInfo | None:
    """精确按 `(provider, id)` 或 `id` 查找静态目录条目（不拷贝）。"""
    if provider:
        found: ModelInfo | None = _MODEL_BY_PROVIDER_ID.get((_normalize_provider(provider), model_id))
        if found is not None:
            return found

    return _MODEL_BY_ID.get(model_id)


def get_model_info(model_id: str, *, provider: str = "") -> ModelInfo | None:
    """按模型 ID（可选 provider）查询静态模型能力元数据深拷贝；未知时去除末尾日期后缀回退匹配。"""
    found: ModelInfo | None = _lookup_static_model(model_id, provider)
    if found is not None:
        return found.model_copy(deep=True)

    # 剥离末尾日期后缀后回退匹配基线模型，但返回值须保留带日期的原始快照 ID
    base_id: str = _DATE_SUFFIX_PATTERN.sub("", model_id)
    if base_id and base_id != model_id:
        found = _lookup_static_model(base_id, provider)
        if found is not None:
            return found.model_copy(update={"id": model_id}, deep=True)
    return None


def list_static_models(provider: str = "") -> list[ModelInfo]:
    """返回指定 provider（留空则全部）的静态模型能力元数据深拷贝列表。"""
    if not provider:
        return [item.model_copy(deep=True) for item in _STATIC_MODELS]

    canonical: str = _normalize_provider(provider)
    return [
        item.model_copy(deep=True)
        for item in _STATIC_MODELS
        if item.provider == canonical
    ]


def merge_model_infos(
    dynamic: Sequence[ModelInfo],
    static: Sequence[ModelInfo] | None = None,
) -> list[ModelInfo]:
    """
    将在线动态查询的模型列表与静态能力元数据合并。

    动态列表作为在线真源保留原有 id/provider/name，逐项补全缺失的上下文窗口、
    最大输出与推理档位元数据，不原地修改入参对象。
    """
    static_map: dict[str, ModelInfo] | None = (
        {item.id: item for item in static} if static is not None else None
    )
    merged: list[ModelInfo] = []

    for item in dynamic:
        # 显式提供 static 时按调用方目录精确查找；未提供时回退内置目录（含日期后缀匹配）
        base: ModelInfo | None = (
            static_map.get(item.id)
            if static_map is not None
            else get_model_info(item.id, provider=item.provider)
        )
        if base is None:
            merged.append(item.model_copy(deep=True))
            continue

        # 数值与字符串字段用 or 把 0/空串视为在线缺失并补全；
        # default_reasoning_effort 允许显式非 None 值（含空串），故仅在 is None 时回退
        merged.append(
            ModelInfo(
                id=item.id,
                provider=item.provider or base.provider,
                name=item.name or base.name,
                context_window=item.context_window or base.context_window,
                max_output_tokens=item.max_output_tokens or base.max_output_tokens,
                reasoning_efforts=(
                    list(item.reasoning_efforts)
                    if item.reasoning_efforts
                    else list(base.reasoning_efforts)
                ),
                default_reasoning_effort=(
                    item.default_reasoning_effort
                    if item.default_reasoning_effort is not None
                    else base.default_reasoning_effort
                ),
            )
        )

    return merged
