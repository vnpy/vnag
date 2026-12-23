"""本地工具封装、@tool 装饰器、Schema 推导与参数校验及模块发现管理器。"""

from collections.abc import Callable
import copy
from functools import reduce
import hashlib
import importlib
import importlib.util
import inspect
import operator
from pathlib import Path
import re
import sys
import traceback
from types import ModuleType, UnionType
from typing import Annotated, Any, Final, Literal, Union, get_args, get_origin, get_type_hints, overload

from pydantic import ConfigDict, Field, StrictBool, StrictFloat, StrictInt, TypeAdapter, ValidationError, create_model
from pydantic.fields import FieldInfo

from .gateway import sanitize_diagnostic
from .object import ToolError, ToolOutput, ToolSchema
from .utility import get_working_dir

_SENSITIVE_PARAM_PATTERN: re.Pattern[str] = re.compile(
    r"(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE)",
    re.IGNORECASE,
)
_TOOL_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]+$")
RESERVED_TOOL_NAMES: Final[frozenset[str]] = frozenset({"get_skill"})
_STRICT_SCALAR_MAP: dict[type[Any], Any] = {
    bool: StrictBool,
    int: StrictInt,
    float: StrictFloat,
}
_LIST_SCHEMA_KEYS: frozenset[str] = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_DICT_SCHEMA_KEYS: frozenset[str] = frozenset({"items", "additionalProperties"})


def is_async_callable(obj: Any) -> bool:
    """判断可调用对象是否为协程函数或异步生成器函数（含可调用实例的 __call__）。"""
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        return True
    if not callable(obj) or inspect.isroutine(obj) or isinstance(obj, type):
        return False
    call_method: Any = type(obj).__call__
    return inspect.iscoroutinefunction(call_method) or inspect.isasyncgenfunction(call_method)


def _harden_annotation(annotation: Any) -> Any:
    """收紧 bool/int/float 隐式互转，同时保留 JSON 字符串到 Path/Enum/BaseModel 的合法转换。"""
    if isinstance(annotation, type) and annotation in _STRICT_SCALAR_MAP:
        return _STRICT_SCALAR_MAP[annotation]

    origin: Any = get_origin(annotation)
    if origin is None or origin is Literal:
        return annotation

    args: tuple[Any, ...] = get_args(annotation)
    if origin is Annotated:
        return Annotated[(_harden_annotation(args[0]), *args[1:])]
    if origin in (Union, UnionType):
        return reduce(operator.or_, (_harden_annotation(arg) for arg in args))
    if origin in (list, set, frozenset, dict, tuple) and args:
        return origin[tuple(arg if arg is Ellipsis else _harden_annotation(arg) for arg in args)]
    return annotation


def _clean_derived_schema(
    schema: dict[str, Any],
    *,
    explicit_titles: frozenset[str],
) -> dict[str, Any]:
    """规整自动推导的 JSON Schema：展开非递归 $ref、const 转 enum、保留显式 title 并剥离敏感默认值。"""
    defs: dict[str, Any] = schema["$defs"] if isinstance(schema.get("$defs"), dict) else {}
    keep_defs: set[str] = set()

    def _clean(
        node: Any,
        visiting: frozenset[str],
        *,
        preserve_title: bool = False,
        is_root: bool = False,
    ) -> Any:
        if not isinstance(node, dict):
            return node

        ref: Any = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            ref_name: str = ref.removeprefix("#/$defs/")
            if ref_name in defs and ref_name not in visiting:
                target: Any = _clean(defs[ref_name], visiting | {ref_name})
                merged: dict[str, Any] = dict(target) if isinstance(target, dict) else {}
                for key, value in node.items():
                    if key == "$ref" or (key == "title" and not preserve_title):
                        continue
                    merged[key] = _clean(value, visiting)
                return merged
            keep_defs.add(ref_name)

        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key == "$defs" or (key == "title" and not preserve_title):
                continue
            if key == "const" and "enum" not in node:
                cleaned["enum"] = [value]
            elif key == "properties" and isinstance(value, dict):
                cleaned_props: dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    entry: Any = _clean(
                        prop_schema,
                        visiting,
                        preserve_title=is_root and prop_name in explicit_titles,
                    )
                    if isinstance(entry, dict) and _SENSITIVE_PARAM_PATTERN.search(prop_name):
                        entry.pop("default", None)
                    cleaned_props[prop_name] = entry
                cleaned[key] = cleaned_props
            elif key in _LIST_SCHEMA_KEYS and isinstance(value, list):
                cleaned[key] = [_clean(item, visiting) for item in value]
            elif key in _DICT_SCHEMA_KEYS and isinstance(value, dict):
                cleaned[key] = _clean(value, visiting)
            else:
                cleaned[key] = value
        return cleaned

    result: dict[str, Any] = _clean(schema, frozenset(), is_root=True)
    if keep_defs:
        result["$defs"] = {
            name: _clean(defs[name], frozenset({name}))
            for name in sorted(keep_defs)
            if name in defs
        }
    return result


def _extract_param_spec(
    param: inspect.Parameter,
    annotation: Any,
) -> tuple[Any, Any, bool]:
    """保留 Annotated 中的 Pydantic 约束元数据，合入首个字符串描述，并标记是否声明显式 title。"""
    default_val: Any = param.default if param.default is not inspect.Parameter.empty else ...
    is_field_default: bool = isinstance(param.default, FieldInfo)
    has_explicit_title: bool = is_field_default and param.default.title is not None
    has_explicit_desc: bool = is_field_default and param.default.description is not None

    hardened: Any = _harden_annotation(annotation)
    if get_origin(hardened) is not Annotated:
        return (hardened, default_val, has_explicit_title)

    args: tuple[Any, ...] = get_args(hardened)
    base_type: Any = args[0]
    description: str | None = None
    kept_meta: list[Any] = []

    for meta in args[1:]:
        if isinstance(meta, str):
            if description is None:
                description = meta
            continue
        if isinstance(meta, FieldInfo):
            has_explicit_title = has_explicit_title or meta.title is not None
            has_explicit_desc = has_explicit_desc or meta.description is not None
        kept_meta.append(meta)

    if description is not None and not has_explicit_desc:
        kept_meta.append(Field(description=description))

    if not kept_meta:
        return (base_type, default_val, has_explicit_title)
    return (Annotated[(base_type, *kept_meta)], default_val, has_explicit_title)


def _format_validation_error(exc: ValidationError) -> str:
    """将 Pydantic 参数校验失败折叠为面向模型的简明修正提示。"""
    return "; ".join(
        f"{'.'.join(str(part) for part in err.get('loc', ())) or 'arguments'}: {err.get('msg', 'invalid value')}"
        for err in exc.errors()
    )


def _build_args_validator(
    func: Callable[..., Any],
) -> tuple[TypeAdapter[Any], tuple[str, ...], dict[str, Any]]:
    """基于函数签名构造 Pydantic TypeAdapter 校验器、字段名元组与规整后的 JSON Schema。"""
    func_name: str = getattr(func, "__name__", type(func).__name__)
    sig: inspect.Signature = inspect.signature(func)
    hint_target: Any = (
        func if inspect.isroutine(func) or isinstance(func, type) else type(func).__call__
    )
    type_hints: dict[str, Any] = (
        get_type_hints(hint_target, include_extras=True)
        if getattr(hint_target, "__annotations__", None)
        else {}
    )

    field_specs: dict[str, Any] = {}
    explicit_titles: set[str] = set()
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"工具函数 [{func_name}] 自动推导 Schema 时不支持参数 {param}")
        if param_name.startswith("_"):
            raise TypeError(
                f"工具函数 [{func_name}] 自动推导 Schema 时不支持以下划线开头的参数 [{param_name}]"
            )

        spec_ann, spec_default, has_title = _extract_param_spec(param, type_hints.get(param_name, Any))
        field_specs[param_name] = (spec_ann, spec_default)
        if has_title:
            explicit_titles.add(param_name)

    args_model: Any = create_model(
        f"_{func_name}_Args",
        __config__=ConfigDict(extra="forbid", protected_namespaces=(), validate_default=True),
        **field_specs,
    )
    validator: TypeAdapter[Any] = TypeAdapter(args_model)
    derived_schema: dict[str, Any] = _clean_derived_schema(
        validator.json_schema(),
        explicit_titles=frozenset(explicit_titles),
    )
    return validator, tuple(field_specs.keys()), derived_schema


def generate_function_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """基于 Pydantic TypeAdapter 从函数签名生成 JSON Schema。"""
    _, _, derived_schema = _build_args_validator(func)
    return derived_schema


class LocalTool:
    """本地同步工具封装：自动推导 JSON Schema、执行入参校验并承载并发安全标记。"""

    def __init__(
        self,
        function: Callable[..., Any],
        name: str = "",
        description: str = "",
        parameters: dict[str, Any] | None = None,
        *,
        concurrency_safe: bool = False,
    ) -> None:
        """初始化本地工具，采用简洁扁平注册名（默认取函数名，支持显式指定 name）。"""
        if not callable(function):
            raise TypeError(f"LocalTool 的 function 必须为可调用对象，实际为 {type(function).__name__}")
        func_name: str = getattr(function, "__name__", type(function).__name__)
        if is_async_callable(function):
            raise TypeError(f"LocalTool 仅支持同步函数，不支持 async 协程或异步生成器 [{func_name}]")
        if not isinstance(name, str):
            raise TypeError(f"name 必须为 str，实际为 {type(name).__name__}")
        if not isinstance(concurrency_safe, bool):
            raise TypeError(f"concurrency_safe 必须为 bool，实际为 {type(concurrency_safe).__name__}")

        resolved_name: str = name if name != "" else func_name
        if not _TOOL_NAME_PATTERN.fullmatch(resolved_name):
            raise ValueError(
                f"工具名称不合法: {resolved_name!r}（仅允许 ASCII 字母、数字、下划线和连字符）"
            )
        if description == "":
            description = inspect.getdoc(function) or ""

        # 未提供显式 parameters 时自动构建 Pydantic Schema 与校验器；
        # 显式提供 parameters 时由调用方全权定义参数结构，兼容可调用实例与 **kwargs 动态函数。
        validator: TypeAdapter[Any] | None = None
        field_names: tuple[str, ...] = ()
        if parameters is None:
            validator, field_names, parameters = _build_args_validator(function)
        else:
            parameters = copy.deepcopy(parameters)

        self.name: str = resolved_name
        self.description: str = description
        self.parameters: dict[str, Any] = parameters
        self.function: Callable[..., Any] = function
        self.concurrency_safe: bool = concurrency_safe
        self._validator: TypeAdapter[Any] | None = validator
        self._field_names: tuple[str, ...] = field_names

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema 深拷贝。"""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=copy.deepcopy(self.parameters),
        )

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """调用前经 Pydantic TypeAdapter 校验并转换入参，失败时抛出脱敏 ToolError。"""
        if not isinstance(arguments, dict):
            raise ToolError(f"工具 [{self.name}] 参数必须为 JSON 对象，实际为 {type(arguments).__name__}")
        if self._validator is None:
            return dict(arguments)

        try:
            validated: Any = self._validator.validate_python(arguments)
        except ValidationError as exc:
            raise ToolError(
                sanitize_diagnostic(f"工具 [{self.name}] 参数校验失败: {_format_validation_error(exc)}")
            ) from exc
        except Exception as exc:
            raise ToolError(
                sanitize_diagnostic(f"工具 [{self.name}] 参数校验异常: {type(exc).__name__}: {exc}")
            ) from exc

        return {field_name: getattr(validated, field_name) for field_name in self._field_names}

    def execute(self, arguments: dict[str, Any]) -> str | ToolOutput:
        """校验入参并执行底层同步工具函数，透传 ToolOutput，异常与异步返回值均统一转为脱敏 ToolError。"""
        call_kwargs: dict[str, Any] = self.validate_arguments(arguments)
        try:
            result: Any = self.function(**call_kwargs)
        except ToolError as exc:
            raise ToolError(sanitize_diagnostic(str(exc))) from exc
        except Exception as exc:
            raise ToolError(
                sanitize_diagnostic(f"工具 [{self.name}] 执行失败: {type(exc).__name__}: {exc}")
            ) from exc

        if inspect.iscoroutine(result):
            result.close()
            raise ToolError(f"工具 [{self.name}] 仅支持同步返回，不支持返回协程对象")
        if inspect.isawaitable(result) or inspect.isasyncgen(result):
            raise ToolError(
                f"工具 [{self.name}] 仅支持同步返回，不支持返回异步对象 ({type(result).__name__})"
            )

        if isinstance(result, ToolOutput):
            for att in result.attachments:
                if att.url.strip().lower().startswith("data:"):
                    raise ToolError(f"工具 [{self.name}] 附件禁止内联 data: URL，请改用本地 path 引用")
                if bool(att.path.strip()) == bool(att.url.strip()):
                    raise ToolError(f"工具 [{self.name}] 附件必须且仅能设置 path 或 url 之一")
            return result
        return str(result)


@overload
def tool(
    function: Callable[..., Any],
    *,
    name: str = "",
    description: str = "",
    parameters: dict[str, Any] | None = None,
    concurrency_safe: bool = False,
) -> LocalTool: ...


@overload
def tool(
    function: None = None,
    *,
    name: str = "",
    description: str = "",
    parameters: dict[str, Any] | None = None,
    concurrency_safe: bool = False,
) -> Callable[[Callable[..., Any]], LocalTool]: ...


def tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str = "",
    description: str = "",
    parameters: dict[str, Any] | None = None,
    concurrency_safe: bool = False,
) -> LocalTool | Callable[[Callable[..., Any]], LocalTool]:
    """
    将同步函数声明为 LocalTool 的装饰器。

    支持无参 `@tool` 或带参 `@tool(concurrency_safe=True, name=..., description=...)`，
    采用简洁扁平注册名（默认取函数名），并自动启用 Pydantic TypeAdapter
    JSON Schema 推导与执行前入参校验。
    """
    def _decorator(fn: Callable[..., Any]) -> LocalTool:
        return LocalTool(
            fn,
            name=name,
            description=description,
            parameters=parameters,
            concurrency_safe=concurrency_safe,
        )

    if function is not None:
        return _decorator(function)
    return _decorator


class LocalManager:
    """本地工具管理器：负责本地工具的注册和执行"""

    def __init__(self, *, tools_dir: Path | None = None) -> None:
        """初始化本地工具管理器并加载内置与用户自定义工具。"""
        self._tools_dir: Path | None = tools_dir
        self.tools: dict[str, LocalTool] = {}

        self.load_tools()

    def register_function(
        self,
        function: Callable[..., Any],
        *,
        name: str = "",
        description: str = "",
        concurrency_safe: bool = False,
        overwrite: bool = False,
    ) -> None:
        """将同步函数封装为 LocalTool 并注册到管理器。"""
        local_tool: LocalTool = LocalTool(
            function,
            name=name,
            description=description,
            concurrency_safe=concurrency_safe,
        )
        self.register_tool(local_tool, overwrite=overwrite)

    def register_tool(self, tool: LocalTool, *, overwrite: bool = False) -> None:
        """注册工具；与保留工具名冲突或已存在同名非同一实例时默认抛出 ValueError。"""
        if tool.name in RESERVED_TOOL_NAMES:
            raise ValueError(
                f"本地工具名称冲突: [{tool.name}] 为引擎内置保留工具名，不允许注册"
            )
        existing: LocalTool | None = self.tools.get(tool.name)
        if existing is not None:
            if existing is tool:
                return
            if not overwrite:
                raise ValueError(
                    f"本地工具名称冲突: [{tool.name}] 已注册，不允许重复注册同名工具"
                )
        self.tools[tool.name] = tool

    def get_tool(self, tool_name: str) -> LocalTool | None:
        """按名称获取已注册的本地工具，不存在时返回 None。"""
        return self.tools.get(tool_name)

    def load_tools(self) -> None:
        """加载内置本地工具与用户目录自定义工具。"""
        builtin_files: list[Path] = self._iter_tool_files(
            Path(__file__).parent.joinpath("tools")
        )
        self._load_package_files(builtin_files, "vnag.tools")

        if self._tools_dir is not None:
            self._load_tools_from_files(self._tools_dir)
            return

        user_tools_dir: Path = get_working_dir().joinpath("tools")
        user_files: list[Path] = self._iter_tool_files(user_tools_dir)
        if not user_files:
            return

        # 仅当默认工作目录下存在用户工具文件时，才按需补齐 sys.path 供 tools.* 导入
        parent_str: str = str(user_tools_dir.parent)
        if parent_str not in sys.path:
            sys.path.append(parent_str)
            importlib.invalidate_caches()

        self._load_package_files(user_files, "tools")

    def _iter_tool_files(self, folder_path: Path) -> list[Path]:
        """返回目录中排序后的公开工具 Python 文件列表（跳过私有 `_*.py` 辅助模块，保留 `__init__.py`）。"""
        if not folder_path.is_dir():
            return []
        return [
            filepath
            for filepath in sorted(folder_path.glob("*.py"))
            if filepath.stem == "__init__" or not filepath.stem.startswith("_")
        ]

    def _register_module_tools(self, module: ModuleType) -> None:
        """按定义顺序扫描模块中暴露的 LocalTool 实例并注册，重名冲突显式抛错。"""
        for value in vars(module).values():
            if isinstance(value, LocalTool):
                self.register_tool(value)

    def _load_package_files(
        self,
        tool_files: list[Path],
        package_name: str,
    ) -> None:
        """按包名导入指定文件列表中的本地工具模块（兼容 `__init__.py` 导出的工具）。"""
        for filepath in tool_files:
            filename: str = filepath.stem
            target_module: str = (
                package_name if filename == "__init__" else f"{package_name}.{filename}"
            )
            self._load_tools_from_module(target_module)

    @staticmethod
    def _clear_synthetic_package(package_name: str) -> None:
        """清理隔离目录加载使用的合成包及其子模块在 sys.modules 中的残留项。"""
        prefix: str = f"{package_name}."
        for key in list(sys.modules.keys()):
            if key == package_name or key.startswith(prefix):
                sys.modules.pop(key, None)

    def _load_tools_from_files(self, folder_path: Path) -> None:
        """从隔离目录在统一合成包命名空间下加载本地工具，复用同轮相对导入模块且不改全局 sys.path。"""
        tool_files: list[Path] = self._iter_tool_files(folder_path)
        if not tool_files:
            return

        resolved_dir: str = str(folder_path.resolve())
        dir_key: str = hashlib.sha1(resolved_dir.encode("utf-8")).hexdigest()[:8]
        package_name: str = f"_vnag_tools_{dir_key}"
        self._clear_synthetic_package(package_name)

        has_init: bool = any(filepath.stem == "__init__" for filepath in tool_files)
        if not has_init:
            pkg_module: ModuleType = ModuleType(package_name)
            pkg_module.__path__ = [resolved_dir]
            pkg_module.__package__ = package_name
            sys.modules[package_name] = pkg_module

        for filepath in tool_files:
            filename: str = filepath.stem
            is_init: bool = filename == "__init__"
            module_name: str = package_name if is_init else f"{package_name}.{filename}"

            # 同轮由 __init__.py 或兄弟模块经相对导入已加载的子模块直接复用，避免重复实例化 LocalTool
            existing_module: ModuleType | None = sys.modules.get(module_name)
            if existing_module is not None:
                module: ModuleType = existing_module
            else:
                try:
                    spec = importlib.util.spec_from_file_location(
                        module_name,
                        filepath,
                        submodule_search_locations=[resolved_dir] if is_init else None,
                    )
                    if spec is None or spec.loader is None:
                        continue

                    module = importlib.util.module_from_spec(spec)
                    sys.modules[module_name] = module
                    spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(module_name, None)
                    msg: str = f"Local tool [{filepath}] load failed: {traceback.format_exc()}"
                    print(msg)
                    continue

            try:
                self._register_module_tools(module)
            except ValueError:
                self._clear_synthetic_package(package_name)
                raise

    def _load_tools_from_module(self, module_name: str) -> None:
        """从模块加载本地工具，导入错误记录后跳过，工具重名冲突显式向上抛错。"""
        try:
            module: ModuleType = importlib.import_module(module_name)
        except Exception:
            msg: str = f"Local tool [{module_name}] load failed: {traceback.format_exc()}"
            print(msg)
            return
        self._register_module_tools(module)

    def list_tools(self) -> list[ToolSchema]:
        """列出所有已注册的本地工具"""
        return [local_tool.get_schema() for local_tool in self.tools.values()]

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str | ToolOutput:
        """执行本地工具；工具缺失、入参校验失败或执行异常时抛出 ToolError。"""
        local_tool: LocalTool | None = self.tools.get(tool_name)
        if not local_tool:
            raise ToolError(f"工具 [{tool_name}] 未找到")

        return local_tool.execute(arguments)
