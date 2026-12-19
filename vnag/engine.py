"""核心协调引擎：Gateway 与 Profile 管理、策略插件装配与扩展发现。"""

import importlib.metadata
import json
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Self, cast

from pydantic import BaseModel, Field

from .constant import PermissionMode
from .gateway import BaseGateway
from .object import ModelRoute, Profile, ToolSchema
from .policy import BasePolicy, PolicyManager
from .runtime import AsyncRuntime
from .session import SessionStore
from .skill import SkillManager
from .tool import LocalTool, ToolManager
from .utility import resolve_home_dir, validate_safe_name

EXTENSION_GROUP_PLUGINS: Final[str] = "vnag.plugins"
EXTENSION_GROUP_GATEWAYS: Final[str] = "vnag.gateways"
EXTENSION_GROUP_VECTORS: Final[str] = "vnag.vectors"
EXTENSION_GROUPS: Final[tuple[str, str, str]] = (
    EXTENSION_GROUP_PLUGINS,
    EXTENSION_GROUP_GATEWAYS,
    EXTENSION_GROUP_VECTORS,
)

# 内置默认智能体配置
default_profile: Profile = Profile(
    name="聊天助手",
    prompt="你是一个乐于助人的聊天助手，请根据用户的问题回答。",
    tools=[],
)


class ExtensionError(RuntimeError):
    """扩展发现或加载基础异常。"""


class ExtensionConflictError(ExtensionError):
    """扩展入口点名称与已有注册项或其他扩展冲突。"""


class ExtensionLoadError(ExtensionError):
    """扩展加载失败或接口不满足契约。"""


class AgentConfig(BaseModel):
    """创建或打开 TaskAgent 时的会话配置模型。"""

    cwd: Path
    gateway: str = Field(min_length=1)
    model: str = Field(min_length=1)
    reasoning_effort: str | None = None
    profile: str | None = None
    permission_mode: PermissionMode = PermissionMode.WORKSPACE_WRITE
    session_id: str | None = None


@dataclass(frozen=True)
class DiscoveryReport:
    """单次 `discover_extensions()` 发现结果摘要。"""

    plugins: tuple[str, ...] = ()
    gateways: tuple[str, ...] = ()
    vectors: tuple[str, ...] = ()


@dataclass(frozen=True)
class PluginContext:
    """
    扩展插件装配上下文。

    插件在 setup() 中向局部 policies、tools 与 resources 注册能力，
    全部成功后再原子合入引擎，失败时局部回滚且不污染引擎既有状态。
    """

    home_dir: Path
    runtime: AsyncRuntime
    policies: PolicyManager
    tools: ToolManager
    resources: AsyncExitStack


class BasePlugin(ABC):
    """扩展包插件抽象基类（通过 vnag.plugins entry_point 发现或显式装配）。"""

    name: str = ""

    @abstractmethod
    async def setup(self, ctx: PluginContext) -> None:
        """在引擎初始化或显式添加时装配插件策略与异步资源。"""


def _validate_callable_factory(
    group: str,
    name: str,
    factory: Any,
) -> Callable[..., Any]:
    if not callable(factory):
        raise ExtensionLoadError(
            f"扩展 [{group}:{name}] 必须为可调用工厂或类，实际为 {type(factory).__name__}"
        )
    return cast(Callable[..., Any], factory)


def _instantiate_plugin(ep_name: str, loaded: Any) -> BasePlugin:
    # 支持直接导出 BasePlugin 实例，或导出无参子类/工厂函数由引擎实例化
    candidate: Any = loaded
    if isinstance(loaded, type) or (
        callable(loaded) and not isinstance(loaded, BasePlugin)
    ):
        try:
            candidate = loaded()
        except Exception as exc:
            raise ExtensionLoadError(f"实例化插件 [{ep_name}] 失败: {exc}") from exc

    if not isinstance(candidate, BasePlugin) or not candidate.name.strip():
        raise ExtensionLoadError(
            f"扩展 [{ep_name}] 必须继承 BasePlugin 并提供非空 name"
        )
    return candidate


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
    """通过同目录临时文件 + fsync + os.replace 原子写入 JSON，避免半写损坏。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class AgentEngine:
    """核心协调引擎，管理 Gateway、Profile、策略、插件与扩展发现。"""

    def __init__(
        self,
        home_dir: str | Path | None = None,
        *,
        runtime: AsyncRuntime | None = None,
        allowed_subagent_routes: Sequence[ModelRoute] = (),
        default_subagent_route: ModelRoute | None = None,
        utility_route: ModelRoute | None = None,
        allowed_subagent_profiles: Sequence[str] = (),
        skill_dirs: Sequence[Path] = (),
    ) -> None:
        """初始化引擎配置与核心子系统（构造期不创建目录或启动后台线程）。"""
        # 核心子系统实例
        self.home_dir: Final[Path] = resolve_home_dir(home_dir)
        self.profiles_dir: Final[Path] = self.home_dir / "profiles"
        self.policies: Final[PolicyManager] = PolicyManager()
        self.tools: Final[ToolManager] = ToolManager()
        self.sessions: Final[SessionStore] = SessionStore(self.home_dir / "sessions")
        self.skills: Final[SkillManager] = SkillManager(
            skill_dirs or (self.home_dir / "skills",)
        )
        self.resources: Final[AsyncExitStack] = AsyncExitStack()

        # 多模型子代理与旁路路由白名单（保序去重）
        self.allowed_subagent_routes: Final[tuple[ModelRoute, ...]] = tuple(
            dict.fromkeys(allowed_subagent_routes)
        )
        self.default_subagent_route: Final[ModelRoute | None] = default_subagent_route
        self.utility_route: Final[ModelRoute | None] = utility_route
        self.allowed_subagent_profiles: Final[tuple[str, ...]] = tuple(
            dict.fromkeys(allowed_subagent_profiles)
        )

        # 运行时绑定与注册表内部状态
        self._runtime: AsyncRuntime | None = runtime
        self._owns_runtime: bool = False
        self._gateways: dict[str, BaseGateway] = {}
        self._gateway_factories: dict[str, Callable[..., Any]] = {}
        self._vector_factories: dict[str, Callable[..., Any]] = {}
        self._profiles: dict[str, Profile] = {}
        self._pending_plugins: dict[str, BasePlugin] = {}
        self._installing_plugins: set[str] = set()
        self._active_plugins: dict[str, BasePlugin] = {}
        self._started: bool = False
        self._initializing: bool = False
        self._closed: bool = False

    @property
    def runtime(self) -> AsyncRuntime:
        """返回已绑定的 AsyncRuntime；未显式传入且未初始化时报错提示。"""
        if self._runtime is None:
            raise RuntimeError(
                "AgentEngine 尚未绑定 AsyncRuntime：请显式传入 runtime 或先调用 await engine.init()"
            )
        return self._runtime

    @property
    def closed(self) -> bool:
        """返回引擎是否已关闭。"""
        return self._closed

    # ---- Gateway 管理与路由解析 ----

    def add_gateway(self, name: str, gateway: BaseGateway) -> None:
        """注册命名推理网关；已关闭、类型不符、名称为空或重复时报错。"""
        self._ensure_open()
        if not isinstance(gateway, BaseGateway):
            raise TypeError(
                f"Gateway 必须继承 BaseGateway，实际为 {type(gateway).__name__}"
            )
        if not name.strip():
            raise ValueError("Gateway 名称不能为空")
        if name in self._gateways:
            raise ExtensionConflictError(f"Gateway 名称冲突: {name}")
        self._gateways[name] = gateway

    def get_gateway(self, name: str) -> BaseGateway | None:
        """按名称查询已注册 Gateway，不存在时返回 None。"""
        return self._gateways.get(name)

    def get_all_gateways(self) -> dict[str, BaseGateway]:
        """按字典序返回全部已注册 Gateway 的浅拷贝映射。"""
        return {name: self._gateways[name] for name in sorted(self._gateways)}

    def resolve_route_gateway(self, route: ModelRoute) -> BaseGateway:
        """解析 ModelRoute 对应的已注册 Gateway；未注册时直接抛出 KeyError。"""
        gateway: BaseGateway | None = self._gateways.get(route.gateway)
        if gateway is None:
            raise KeyError(f"Gateway [{route.gateway}] 未注册")
        return gateway

    def is_subagent_route_allowed(
        self,
        route: ModelRoute,
        *,
        parent_route: ModelRoute | None = None,
    ) -> bool:
        """校验子代理路由是否在白名单内；白名单为空时仅允许复用父会话当前路由。"""
        if not self.allowed_subagent_routes:
            return parent_route is not None and route == parent_route
        return route in self.allowed_subagent_routes

    # ---- Profile 管理与持久化 ----

    def add_profile(self, profile: Profile, *, save: bool = True) -> bool:
        """新增智能体配置并按需原子落盘；同名已存在时返回 False。"""
        self._ensure_open()
        safe_name: str = validate_safe_name(profile.name, label="Profile 名称")
        if safe_name in self._profiles:
            return False

        # Windows 文件系统大小写不敏感，落盘前拦截仅大小写不同的同名冲突
        if save and sys.platform == "win32":
            lowered: str = safe_name.lower()
            if any(existing.lower() == lowered for existing in self._profiles):
                raise ValueError(f"Profile 名称与已有配置存在大小写文件名冲突: {safe_name}")

        stored: Profile = profile.model_copy(deep=True)
        if save:
            self._save_profile(stored)
        self._profiles[safe_name] = stored
        return True

    def update_profile(self, profile: Profile, *, save: bool = True) -> bool:
        """更新已有智能体配置并按需原子落盘；不存在时返回 False。"""
        self._ensure_open()
        safe_name: str = validate_safe_name(profile.name, label="Profile 名称")
        if safe_name not in self._profiles:
            return False

        stored: Profile = profile.model_copy(deep=True)
        if save:
            self._save_profile(stored)
        self._profiles[safe_name] = stored
        return True

    def delete_profile(self, name: str) -> bool:
        """删除已有智能体配置及对应 JSON 文件；不存在时返回 False。"""
        self._ensure_open()
        if name not in self._profiles:
            return False

        self._profiles.pop(name)
        profile_path: Path = self._profile_path(name)
        profile_path.unlink(missing_ok=True)
        return True

    def get_profile(self, name: str) -> Profile | None:
        """按名称获取 Profile 深拷贝副本，不存在时返回 None。"""
        profile: Profile | None = self._profiles.get(name)
        return profile.model_copy(deep=True) if profile is not None else None

    def get_all_profiles(self) -> list[Profile]:
        """按名称字典序返回全部已注册 Profile 的深拷贝副本列表。"""
        return [
            self._profiles[name].model_copy(deep=True)
            for name in sorted(self._profiles)
        ]

    # ---- 策略与技能门面 ----

    def add_policy(self, policy: BasePolicy) -> None:
        """向引擎根 PolicyManager 挂载策略，并纳入引擎关闭时的 LIFO 清理。"""
        self._ensure_open()
        try:
            self.policies.add_policy(policy)
        except ValueError as exc:
            if "冲突" in str(exc):
                raise ExtensionConflictError(str(exc)) from exc
            raise

        policy_name: str = policy.name
        self.resources.callback(self.policies.remove_policy, policy_name)

    def remove_policy(self, name: str) -> bool:
        """从引擎根 PolicyManager 移除指定名称的策略。"""
        self._ensure_open()
        return self.policies.remove_policy(name)

    def add_tool(self, local_tool: LocalTool) -> None:
        """向引擎根 ToolManager 注册工具，并纳入引擎关闭时的 LIFO 清理。"""
        self._ensure_open()
        try:
            self.tools.add_tool(local_tool)
        except ValueError as exc:
            raise ExtensionConflictError(str(exc)) from exc

        tool_name: str = local_tool.name
        self.resources.callback(self.tools.remove_tool, tool_name)

    def remove_tool(self, name: str) -> bool:
        """从引擎根 ToolManager 移除指定名称的工具。"""
        self._ensure_open()
        return self.tools.remove_tool(name)

    def get_tool(self, name: str) -> LocalTool | None:
        """按名称查询已注册工具，不存在时返回 None。"""
        return self.tools.get_tool(name)

    def get_all_tools(self) -> list[LocalTool]:
        """按工具名字典序返回全部已注册工具列表。"""
        return self.tools.get_all_tools()

    def get_skill_catalog(self) -> str:
        """获取 Level 1 技能目录文本。"""
        return self.skills.get_skill_catalog()

    def get_skill_schema(self) -> ToolSchema | None:
        """获取 `skill` 工具的 Schema 定义；无可用技能时返回 None。"""
        return self.skills.get_tool_schema()

    # ---- 插件装配与扩展发现 ----

    async def add_plugin(self, plugin: BasePlugin) -> None:
        """显式装配扩展插件；setup() 抛错或策略名冲突时局部全量回滚且不污染引擎。"""
        self._ensure_open()
        if not isinstance(plugin, BasePlugin):
            raise TypeError(
                f"Plugin 必须继承 BasePlugin，实际为 {type(plugin).__name__}"
            )
        if not plugin.name.strip():
            raise ValueError("Plugin 名称不能为空")
        if (
            plugin.name in self._active_plugins
            or plugin.name in self._pending_plugins
            or plugin.name in self._installing_plugins
        ):
            raise ExtensionConflictError(f"Plugin 名称冲突: {plugin.name}")

        self._ensure_runtime_attached()
        self._installing_plugins.add(plugin.name)
        try:
            await self._setup_plugin_staged(plugin)
            self._active_plugins[plugin.name] = plugin
        finally:
            self._installing_plugins.discard(plugin.name)

    def list_plugins(self) -> list[str]:
        """按字典序返回已装配与待初始化的全部插件名称。"""
        return sorted(set(self._active_plugins) | set(self._pending_plugins))

    def get_gateway_factories(self) -> dict[str, Callable[..., Any]]:
        """返回已发现外部 Gateway 工厂的只读浅拷贝映射。"""
        return {
            name: self._gateway_factories[name]
            for name in sorted(self._gateway_factories)
        }

    def get_vector_factories(self) -> dict[str, Callable[..., Any]]:
        """返回已发现外部向量库后端工厂的只读浅拷贝映射。"""
        return {
            name: self._vector_factories[name]
            for name in sorted(self._vector_factories)
        }

    def discover_extensions(self) -> DiscoveryReport:
        """
        基于 entry_points 扫描 `vnag.plugins` / `vnag.gateways` / `vnag.vectors` 并原子合入。

        必须在 `init()` 之前调用；任意分组加载失败或重名时直接报错且不提交任何部分结果。
        """
        self._ensure_open()
        if self._started or self._initializing:
            raise RuntimeError("discover_extensions() 必须在 init() 之前调用")

        # 1. 初始化局部暂存容器，确保任意入口失败时零残留污染
        staged_plugins: dict[str, BasePlugin] = {}
        staged_factories: dict[str, dict[str, Callable[..., Any]]] = {
            EXTENSION_GROUP_GATEWAYS: {},
            EXTENSION_GROUP_VECTORS: {},
        }
        existing_factories: dict[str, tuple[str, dict[str, Callable[..., Any]]]] = {
            EXTENSION_GROUP_GATEWAYS: ("Gateway 扩展", self._gateway_factories),
            EXTENSION_GROUP_VECTORS: ("Vector 扩展", self._vector_factories),
        }

        # 2. 逐组按名称排序加载并校验冲突与契约
        for group in EXTENSION_GROUPS:
            sorted_eps = sorted(
                importlib.metadata.entry_points(group=group),
                key=lambda ep: ep.name,
            )
            seen_in_group: set[str] = set()

            for ep in sorted_eps:
                if ep.name in seen_in_group:
                    raise ExtensionConflictError(
                        f"entry_points 分组 [{group}] 存在重复名称: {ep.name}"
                    )
                seen_in_group.add(ep.name)

                try:
                    loaded: Any = ep.load()
                except Exception as exc:
                    raise ExtensionLoadError(
                        f"加载扩展 [{group}:{ep.name}] 失败: {exc}"
                    ) from exc

                if group == EXTENSION_GROUP_PLUGINS:
                    plugin = _instantiate_plugin(ep.name, loaded)
                    if (
                        plugin.name in self._active_plugins
                        or plugin.name in self._pending_plugins
                        or plugin.name in self._installing_plugins
                        or plugin.name in staged_plugins
                    ):
                        raise ExtensionConflictError(
                            f"Plugin 名称冲突: {plugin.name} (entry_point={ep.name})"
                        )
                    staged_plugins[plugin.name] = plugin
                else:
                    label, existing = existing_factories[group]
                    staged = staged_factories[group]
                    validated = _validate_callable_factory(group, ep.name, loaded)
                    if ep.name in existing or ep.name in staged:
                        raise ExtensionConflictError(f"{label}名称冲突: {ep.name}")
                    staged[ep.name] = validated

        # 3. 全部三组校验通过后一次性原子合入引擎注册表
        self._pending_plugins.update(staged_plugins)
        self._gateway_factories.update(staged_factories[EXTENSION_GROUP_GATEWAYS])
        self._vector_factories.update(staged_factories[EXTENSION_GROUP_VECTORS])

        return DiscoveryReport(
            plugins=tuple(sorted(staged_plugins)),
            gateways=tuple(sorted(staged_factories[EXTENSION_GROUP_GATEWAYS])),
            vectors=tuple(sorted(staged_factories[EXTENSION_GROUP_VECTORS])),
        )

    # ---- 引擎生命周期 ----

    async def init(self) -> None:
        """
        异步初始化引擎（幂等）：加载 Profile、技能并按序装配待启动插件。

        初始化期间任意插件装配失败均触发 fail-stop 完整回收。
        """
        self._ensure_open()
        if self._started:
            return
        if self._initializing:
            raise RuntimeError("AgentEngine 正在初始化，禁止重入调用 init()")

        self._initializing = True
        try:
            # 1. 加载默认配置与磁盘已有 profiles/*.json（不创建空目录）及技能目录
            self._load_profiles()
            self.skills.load_skills()

            # 2. 按插件名确定序逐个暂存装配，失败立即整机关闭回收全部已建资源
            self._ensure_runtime_attached()
            for name in sorted(self._pending_plugins):
                plugin = self._pending_plugins[name]
                await self._setup_plugin_staged(plugin)
                self._active_plugins[name] = plugin
                self._pending_plugins.pop(name, None)
        except BaseException:
            self._initializing = False
            await self.close()
            raise

        self._initializing = False
        self._started = True

    async def close(self) -> None:
        """幂等关闭引擎：按 LIFO 顺序清理插件与策略资源并逆序关闭全部已注册 Gateway。"""
        if self._closed:
            return
        self._closed = True
        self._started = False
        self._initializing = False

        # 1. 按 LIFO 顺序释放插件与策略资源
        errors: list[BaseException] = []
        try:
            await self.resources.aclose()
        except BaseException as exc:
            errors.append(exc)

        # 2. 逆序关闭全部已注册 Gateway（单个失败不阻断其余网关释放）
        for gateway in reversed(list(self._gateways.values())):
            try:
                await gateway.close()
            except BaseException as exc:
                errors.append(exc)

        # 3. 清空插件表并释放引擎自有运行时，最后上报首个清理异常
        self._active_plugins.clear()
        self._pending_plugins.clear()
        self._installing_plugins.clear()
        if self._owns_runtime and self._runtime is not None:
            self._runtime.close()

        if errors:
            primary: BaseException = errors[0]
            for extra in errors[1:]:
                primary.add_note(f"附加关闭异常: {type(extra).__name__}: {extra}")
            raise primary

    async def __aenter__(self) -> Self:
        """进入异步上下文管理器并自动执行 await engine.init()。"""
        await self.init()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """退出异步上下文管理器时自动执行 await engine.close() 回收资源。"""
        await self.close()

    # ---- 内部辅助 ----

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AgentEngine 已关闭")

    def _ensure_runtime_attached(self) -> None:
        if self._runtime is None:
            self._runtime = AsyncRuntime.attach()
            self._owns_runtime = True

    def _profile_path(self, name: str) -> Path:
        safe_name: str = validate_safe_name(name, label="Profile 名称")
        target: Path = (self.profiles_dir / f"{safe_name}.json").resolve()
        base: Path = self.profiles_dir.resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Profile 路径越界: {name!r}")
        return target

    def _save_profile(self, profile: Profile) -> None:
        target: Path = self._profile_path(profile.name)
        _write_json_atomic(target, profile.model_dump())

    def _load_profiles(self) -> None:
        # 保留初始化前已手工注册的 Profile，仅在缺失时注入默认配置（不自动写盘）
        self._profiles.setdefault(default_profile.name, default_profile.model_copy(deep=True))

        if not self.profiles_dir.is_dir():
            return

        for file_path in sorted(self.profiles_dir.glob("*.json")):
            with file_path.open("r", encoding="utf-8") as f:
                data: Any = json.load(f)
            profile: Profile = Profile.model_validate(data)
            safe_name: str = validate_safe_name(profile.name, label="Profile 名称")
            if safe_name != file_path.stem:
                raise ValueError(
                    f"Profile 文件名 ({file_path.name}) 与内部 name ({profile.name!r}) 不一致"
                )
            self._profiles[safe_name] = profile

    async def _setup_plugin_staged(self, plugin: BasePlugin) -> None:
        """使用独立暂存策略表、工具表与资源栈装配单个插件，确保失败或冲突时零污染回滚。"""
        staged_policies = PolicyManager()
        staged_tools = ToolManager()
        staged_resources = AsyncExitStack()
        ctx = PluginContext(
            home_dir=self.home_dir,
            runtime=self.runtime,
            policies=staged_policies,
            tools=staged_tools,
            resources=staged_resources,
        )

        try:
            await plugin.setup(ctx)
            # 插件异步装配期间引擎可能已被关闭，合入前复核运行状态以触发暂存资源释放
            self._ensure_open()
            try:
                self.tools.check_conflicts(staged_tools)
                added_policies, added_listeners = self.policies.merge_from(
                    staged_policies
                )
            except ValueError as exc:
                raise ExtensionConflictError(str(exc)) from exc
            added_tools = self.tools.merge_from(staged_tools)
        except BaseException:
            await staged_resources.aclose()
            raise

        # 按 LIFO 登记清理：关闭时依次释放插件资源栈、策略、观察者与工具
        for tool_name in added_tools:
            self.resources.callback(self.tools.remove_tool, tool_name)
        for listener_name in added_listeners:
            self.resources.callback(self.policies.unregister_event, listener_name)
        for policy_name in added_policies:
            self.resources.callback(self.policies.remove_policy, policy_name)
        self.resources.push_async_exit(staged_resources.pop_all())
