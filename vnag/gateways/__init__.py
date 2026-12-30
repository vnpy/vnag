"""
Gateway 懒加载注册表。

内置 13 个网关按协议基类分为两组：
- 6 个直接继承 BaseGateway 的原生协议网关：
  Completion、OpenAI、Anthropic、Bedrock、Gemini、Ollama
- 7 个继承 CompletionGateway 的派生厂商网关：
  BaiLian、DeepSeek、MiniMax、Moonshot、OpenRouter、Volcengine、ZhiPu

本模块仅在真正访问具体网关类时按需导入子模块，避免在启动或枚举名称时拉起
可选第三方 SDK（如 anthropic、boto3、google-genai、ollama）。
新增内置网关时须同步维护 TYPE_CHECKING 导入、_GATEWAY_SPECS 与 __all__。
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import importlib
import inspect
import re
from threading import Lock
from typing import Final, TYPE_CHECKING, cast

# 仅供静态类型检查可见，运行时不触发任何网关子模块与可选 SDK 的导入
if TYPE_CHECKING:
    from ..gateway import BaseGateway

    from .anthropic_gateway import AnthropicGateway
    from .bailian_gateway import BailianGateway
    from .bedrock_gateway import BedrockGateway
    from .completion_gateway import CompletionGateway
    from .deepseek_gateway import DeepseekGateway
    from .gemini_gateway import GeminiGateway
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

    module_name: str  # 相对模块名（不含前导点）
    class_name: str  # 模块内导出的 Gateway 类名
    extra: str  # 对应的可选安装组名（空串表示仅需基础依赖）
    packages: tuple[str, ...]  # 该网关声明依赖的第三方包前缀


_OPENAI_PACKAGES: Final[tuple[str, ...]] = ("openai", "httpx")

# 网关名称到延迟加载元数据的有序注册表：
# - 键序决定 get_gateway_names() 与界面列表顺序，严禁随意变更
# - 增删条目时须同步更新 TYPE_CHECKING 与 __all__
_GATEWAY_SPECS: Final[dict[str, _GatewaySpec]] = {
    "OpenAI": _GatewaySpec("openai_gateway", "OpenaiGateway", "", _OPENAI_PACKAGES),
    "Completion": _GatewaySpec("completion_gateway", "CompletionGateway", "", _OPENAI_PACKAGES),
    "Anthropic": _GatewaySpec("anthropic_gateway", "AnthropicGateway", "anthropic", ("anthropic", "httpx")),
    "DeepSeek": _GatewaySpec("deepseek_gateway", "DeepseekGateway", "", _OPENAI_PACKAGES),
    "MiniMax": _GatewaySpec("minimax_gateway", "MinimaxGateway", "", _OPENAI_PACKAGES),
    "BaiLian": _GatewaySpec("bailian_gateway", "BailianGateway", "", _OPENAI_PACKAGES),
    "Ollama": _GatewaySpec("ollama_gateway", "OllamaGateway", "ollama", ("ollama",)),
    "OpenRouter": _GatewaySpec("openrouter_gateway", "OpenrouterGateway", "", _OPENAI_PACKAGES),
    "Moonshot": _GatewaySpec("moonshot_gateway", "MoonshotGateway", "", _OPENAI_PACKAGES),
    "ZhiPu": _GatewaySpec("zhipu_gateway", "ZhipuGateway", "", _OPENAI_PACKAGES),
    "Volcengine": _GatewaySpec("volcengine_gateway", "VolcengineGateway", "", _OPENAI_PACKAGES),
    "Bedrock": _GatewaySpec("bedrock_gateway", "BedrockGateway", "bedrock", ("boto3", "botocore")),
    "Gemini": _GatewaySpec("gemini_gateway", "GeminiGateway", "gemini", ("google.genai",)),
}

# 类名到注册网关名的反查表，供模块级 __getattr__ 与 __dir__ 按需导出使用
_CLASS_TO_GATEWAY: Final[dict[str, str]] = {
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

    # 双向前缀匹配以兼容命名空间包：声明 google.genai 时，
    # 缺失顶层 google 或子包 google.genai.types 均应命中安装指引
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

        # 缺失模块不属于该网关声明的第三方依赖，保留原始异常便于排查内部导入问题
        raise

    return cast(type["BaseGateway"], getattr(module, spec.class_name))


# 运行时只登记显式提供的类。内置类名导入仍指向原实现。
_REGISTERED_GATEWAYS: Final[dict[str, type["BaseGateway"]]] = {}
_REGISTRY_LOCK: Final = Lock()


def register_gateway(name: str, gateway_cls: type["BaseGateway"], *, replace: bool = False) -> None:
    """
    为当前进程注册可由宿主无参构造的网关类型，建议在启动宿主前调用。

    名称用于生成小写配置文件名，不允许仅大小写不同的别名。
    显式替换只影响后续按名称创建的实例，不修改已运行的引擎。
    """
    from ..gateway import BaseGateway

    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("网关类型名仅允许英文字母、数字、下划线和连字符")
    if not isinstance(replace, bool):
        raise TypeError("replace 必须是布尔值")
    if not isinstance(gateway_cls, type) or not issubclass(gateway_cls, BaseGateway) or inspect.isabstract(gateway_cls):
        raise TypeError("网关类型必须是 BaseGateway 的具体子类")
    try:
        inspect.signature(gateway_cls).bind()
    except (TypeError, ValueError) as exc:
        raise TypeError("网关类型必须支持无参构造") from exc

    with _REGISTRY_LOCK:
        for existing in (*_GATEWAY_SPECS, *_REGISTERED_GATEWAYS):
            if existing.lower() == name.lower() and (not replace or existing != name):
                raise ValueError(f"网关类型 [{existing}] 已注册")
        _REGISTERED_GATEWAYS[name] = gateway_cls


def get_gateway_names() -> list[str]:
    """按内置顺序和外部注册顺序返回类型名快照，不导入厂商 SDK。"""
    with _REGISTRY_LOCK:
        return list(_GATEWAY_SPECS | _REGISTERED_GATEWAYS)


class _LazyGatewayRegistry(Mapping[str, type["BaseGateway"]]):
    """只读懒加载网关映射，查询名称时不触发子模块导入。"""

    def __getitem__(self, key: str) -> type["BaseGateway"]:
        """按注册名获取网关类，导入厂商模块期间不持锁。"""
        with _REGISTRY_LOCK:
            registered = _REGISTERED_GATEWAYS.get(key)
        return registered if registered is not None else _load_gateway_class(key)

    def __iter__(self) -> Iterator[str]:
        """遍历调用时已注册的网关名称。"""
        return iter(get_gateway_names())

    def __len__(self) -> int:
        """返回已注册的网关总数。"""
        return len(get_gateway_names())

    def __contains__(self, key: object) -> bool:
        """判断名称是否为已注册网关，不触发模块导入。"""
        with _REGISTRY_LOCK:
            return key in _GATEWAY_SPECS or key in _REGISTERED_GATEWAYS


GATEWAY_CLASSES: Final[Mapping[str, type["BaseGateway"]]] = _LazyGatewayRegistry()


def get_gateway_class(name: str) -> type["BaseGateway"]:
    """按注册名获取网关类，未知名称仍使用内置 CompletionGateway。"""
    if name in GATEWAY_CLASSES:
        return GATEWAY_CLASSES[name]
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


# 公开导出符号清单（增删网关类时须与 TYPE_CHECKING 及 _GATEWAY_SPECS 保持同步）
__all__ = [
    "GATEWAY_CLASSES",
    "register_gateway",
    "get_gateway_names",
    "get_gateway_class",
    "OpenaiGateway",
    "CompletionGateway",
    "AnthropicGateway",
    "DeepseekGateway",
    "MinimaxGateway",
    "BailianGateway",
    "OllamaGateway",
    "OpenrouterGateway",
    "MoonshotGateway",
    "ZhipuGateway",
    "VolcengineGateway",
    "BedrockGateway",
    "GeminiGateway",
]
