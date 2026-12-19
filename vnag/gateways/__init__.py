"""Gateway 懒加载注册表。"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import importlib
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from vnag.gateway import BaseGateway

    from .anthropic_gateway import AnthropicGateway
    from .bailian_gateway import BailianGateway
    from .bedrock_gateway import BedrockGateway
    from .completion_gateway import CompletionGateway
    from .dashscope_gateway import DashscopeGateway
    from .deepseek_gateway import DeepseekGateway
    from .gemini_gateway import GeminiGateway
    from .litellm_gateway import LitellmGateway
    from .minimax_gateway import MinimaxGateway
    from .moonshot_gateway import MoonshotGateway
    from .ollama_gateway import OllamaGateway
    from .openai_gateway import OpenaiGateway
    from .openrouter_gateway import OpenrouterGateway
    from .volcengine_gateway import VolcengineGateway
    from .zhipu_gateway import ZhipuGateway


@dataclass(frozen=True)
class _GatewaySpec:
    """单个网关模块的延迟加载元数据。"""

    module_name: str
    class_name: str
    extra: str
    packages: tuple[str, ...]


_OPENAI_PACKAGES: tuple[str, ...] = ("openai", "httpx")

_GATEWAY_SPECS: dict[str, _GatewaySpec] = {
    "OpenAI": _GatewaySpec("openai_gateway", "OpenaiGateway", "", _OPENAI_PACKAGES),
    "Completion": _GatewaySpec("completion_gateway", "CompletionGateway", "", _OPENAI_PACKAGES),
    "Anthropic": _GatewaySpec("anthropic_gateway", "AnthropicGateway", "anthropic", ("anthropic", "httpx")),
    "DashScope": _GatewaySpec("dashscope_gateway", "DashscopeGateway", "dashscope", ("dashscope",)),
    "DeepSeek": _GatewaySpec("deepseek_gateway", "DeepseekGateway", "", _OPENAI_PACKAGES),
    "MiniMax": _GatewaySpec("minimax_gateway", "MinimaxGateway", "", _OPENAI_PACKAGES),
    "BaiLian": _GatewaySpec("bailian_gateway", "BailianGateway", "", _OPENAI_PACKAGES),
    "Ollama": _GatewaySpec("ollama_gateway", "OllamaGateway", "ollama", ("ollama",)),
    "OpenRouter": _GatewaySpec("openrouter_gateway", "OpenrouterGateway", "", _OPENAI_PACKAGES),
    "Moonshot": _GatewaySpec("moonshot_gateway", "MoonshotGateway", "", _OPENAI_PACKAGES),
    "ZhiPu": _GatewaySpec("zhipu_gateway", "ZhipuGateway", "", _OPENAI_PACKAGES),
    "LiteLLM": _GatewaySpec("litellm_gateway", "LitellmGateway", "", _OPENAI_PACKAGES),
    "Volcengine": _GatewaySpec("volcengine_gateway", "VolcengineGateway", "", _OPENAI_PACKAGES),
    "Bedrock": _GatewaySpec("bedrock_gateway", "BedrockGateway", "bedrock", ("boto3", "botocore")),
    "Gemini": _GatewaySpec("gemini_gateway", "GeminiGateway", "gemini", ("google.genai",)),
}

_CLASS_TO_GATEWAY: dict[str, str] = {
    spec.class_name: gateway_name
    for gateway_name, spec in _GATEWAY_SPECS.items()
}


def _matches_declared_package(
    missing_name: str,
    declared_packages: tuple[str, ...],
) -> bool:
    """判断缺失模块名是否属于网关声明的依赖包（兼容命名空间子包如 google.genai）。"""
    if not missing_name:
        return False

    for pkg in declared_packages:
        if (
            missing_name == pkg
            or missing_name.startswith(f"{pkg}.")
            or pkg.startswith(f"{missing_name}.")
        ):
            return True
    return False


def _load_gateway_class(name: str) -> type["BaseGateway"]:
    """按名称延迟导入指定网关类，缺失可选 SDK 时给出安装指引。"""
    spec: _GatewaySpec = _GATEWAY_SPECS[name]
    try:
        module = importlib.import_module(f".{spec.module_name}", __name__)
    except ModuleNotFoundError as exc:
        missing_name: str = exc.name or ""
        if _matches_declared_package(missing_name, spec.packages):
            missing_root: str = missing_name.split(".", 1)[0]
            install_hint: str = (
                f"pip install vnag[{spec.extra}]"
                if spec.extra
                else f"pip install {missing_root}"
            )
            raise ImportError(
                f"加载 {name} 网关失败，缺少依赖 '{missing_name}'，请先安装: {install_hint}"
            ) from exc
        raise

    return cast(type["BaseGateway"], getattr(module, spec.class_name))


class _LazyGatewayRegistry(Mapping[str, type["BaseGateway"]]):
    """只读懒加载网关映射，查询名称时不触发子模块导入。"""

    def __getitem__(self, key: str) -> type["BaseGateway"]:
        """按网关名称按需导入并返回对应的 Gateway 类。"""
        if key not in _GATEWAY_SPECS:
            raise KeyError(key)
        return _load_gateway_class(key)

    def __iter__(self) -> Iterator[str]:
        """遍历全部已注册的网关名称（不触发模块导入）。"""
        return iter(_GATEWAY_SPECS)

    def __len__(self) -> int:
        """返回已注册的网关总数（不触发模块导入）。"""
        return len(_GATEWAY_SPECS)

    def __contains__(self, key: object) -> bool:
        """判断名称是否为已注册网关（不触发模块导入）。"""
        return key in _GATEWAY_SPECS


# Gateway 类型名称到类的懒加载只读映射（保持既有 GATEWAY_CLASSES 契约兼容）
GATEWAY_CLASSES: Mapping[str, type["BaseGateway"]] = _LazyGatewayRegistry()


def get_gateway_names() -> list[str]:
    """获取所有已注册的 gateway 名称列表（不触发子模块导入）。"""
    return list(_GATEWAY_SPECS.keys())


def get_gateway_class(name: str) -> type["BaseGateway"]:
    """根据名称懒加载并返回 gateway 类；名称不存在时回退至 CompletionGateway。"""
    if name in _GATEWAY_SPECS:
        return _load_gateway_class(name)
    return _load_gateway_class("Completion")


def __getattr__(name: str) -> type["BaseGateway"]:
    """支持按类名从 vnag.gateways 延迟导入单个网关类。"""
    gateway_name: str | None = _CLASS_TO_GATEWAY.get(name)
    if gateway_name is not None:
        return _load_gateway_class(gateway_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """返回模块公开导出符号列表（含全部懒加载网关类）。"""
    return sorted(set(globals().keys()) | set(_CLASS_TO_GATEWAY.keys()))


__all__ = [
    "GATEWAY_CLASSES",
    "get_gateway_names",
    "get_gateway_class",
    "OpenaiGateway",
    "CompletionGateway",
    "AnthropicGateway",
    "DashscopeGateway",
    "DeepseekGateway",
    "MinimaxGateway",
    "BailianGateway",
    "OllamaGateway",
    "OpenrouterGateway",
    "MoonshotGateway",
    "ZhipuGateway",
    "LitellmGateway",
    "VolcengineGateway",
    "BedrockGateway",
    "GeminiGateway",
]
