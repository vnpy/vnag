"""封装和发现本地工具，从函数签名生成工具 Schema 与参数校验器。"""


from collections.abc import Callable
import copy
from dataclasses import dataclass
from functools import reduce
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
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


RESERVED_TOOL_NAMES: Final[frozenset[str]] = frozenset({"get_skill"})

_SENSITIVE_PARAM_PATTERN: Final[re.Pattern[str]] = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE)", re.IGNORECASE)  # 导出 Schema 时剥离其默认值防凭据泄露
_TOOL_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")  # 兼容各厂商函数调用接口的扁平工具名字符集

_STRICT_SCALAR_MAP: Final[dict[type[Any], Any]] = {bool: StrictBool, int: StrictInt, float: StrictFloat}  # 阻止布尔值与数值误转，浮点参数仍接受整数
_LIST_SCHEMA_KEYS: Final[frozenset[str]] = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})  # 递归清洗时的数组型子 Schema 键
_DICT_SCHEMA_KEYS: Final[frozenset[str]] = frozenset({"items", "additionalProperties"})  # 递归清洗时的对象型子 Schema 键


def is_async_callable(obj: Any) -> bool:
    """判断可调用对象是否为协程函数或异步生成器函数（含可调用实例的 __call__）。"""
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        return True
    if not callable(obj) or inspect.isroutine(obj) or isinstance(obj, type):
        return False
    call_method: Any = type(obj).__call__
    return inspect.iscoroutinefunction(call_method) or inspect.isasyncgenfunction(call_method)


def generate_function_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """基于 Pydantic TypeAdapter 从函数签名生成 JSON Schema。"""
    _, _, derived_schema = _build_args_validator(func)
    return derived_schema


class LocalTool:
    """本地同步工具封装，支持 Schema 推导和入参校验，分别声明并发安全与只读权限。"""

    # 仅向持久化会话提供回查工具。启用后整轮关闭正文日志，执行时仍需复核授权。
    requires_history: bool = False
    requires_ask_handler: bool = False  # 仅在绑定交互提问处理器时向模型暴露

    def __init__(
        self,
        function: Callable[..., Any],
        name: str = "",
        description: str = "",
        parameters: dict[str, Any] | None = None,
        *,
        concurrency_safe: bool = False,
        read_only: bool = False,
    ) -> None:
        """校验同步函数并初始化本地工具：解析扁平名称与说明，缺省自动构建 Schema 与校验器。"""
        if not callable(function):
            raise TypeError(f"LocalTool 的 function 必须为可调用对象，实际为 {type(function).__name__}")
        func_name: str = getattr(function, "__name__", type(function).__name__)
        if is_async_callable(function):
            raise TypeError(f"LocalTool 仅支持同步函数，不支持 async 协程或异步生成器 [{func_name}]")
        if not isinstance(name, str):
            raise TypeError(f"name 必须为 str，实际为 {type(name).__name__}")
        if not isinstance(concurrency_safe, bool):
            raise TypeError(f"concurrency_safe 必须为 bool，实际为 {type(concurrency_safe).__name__}")
        if not isinstance(read_only, bool):
            raise TypeError(f"read_only 必须为 bool，实际为 {type(read_only).__name__}")

        resolved_name: str = name if name != "" else func_name
        if not _TOOL_NAME_PATTERN.fullmatch(resolved_name):
            raise ValueError(f"工具名称不合法: {resolved_name!r}（仅允许 ASCII 字母、数字、下划线和连字符）")

        if description == "":
            description = inspect.getdoc(function) or ""  # 未显式指定时取函数 docstring（自动去缩进）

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

        # 独立声明可并发性与只读权限，例如只读角色仍须串行执行。
        self.concurrency_safe: bool = concurrency_safe
        self.read_only: bool = read_only

        self._validator: TypeAdapter[Any] | None = validator  # 显式传入 parameters 时为 None，跳过自动校验
        self._field_names: tuple[str, ...] = field_names  # 校验后按原参数名提取回传底层函数的键序列

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema 深拷贝。"""
        return ToolSchema(name=self.name, description=self.description, parameters=copy.deepcopy(self.parameters))

    def _parse_fields(self, arguments: dict[str, Any], *, optional: tuple[str, ...] = ()) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ToolError("invalid arguments: expected an object")
        if any(isinstance(value, float) and not math.isfinite(value) for value in arguments.values()):
            raise ToolError("tool execution arguments must be losslessly JSON-serializable")

        values: dict[str, Any] = {}
        errors = [
            f'missing required property "{name}"' for name in self.parameters.get("required", ())
            if name not in arguments and name not in optional
        ]
        types = {str: "string", int: "number", float: "number", bool: "boolean"}
        for name, spec in self.parameters["properties"].items():
            if name not in arguments:
                continue
            value = arguments[name]
            if types.get(type(value)) != spec["type"]:
                errors.append(f'"{name}" must be a {spec["type"]}')
            elif "enum" in spec and value not in spec["enum"]:
                choices = json.dumps(spec["enum"], separators=(",", ":"))
                errors.append(f'"{name}" must be one of {choices}')
            else:
                values[name] = value

        if errors:
            raise ToolError("invalid arguments: " + "; ".join(errors))
        return values

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """调用前经 Pydantic TypeAdapter 校验并转换入参，失败时抛出脱敏 ToolError。"""
        if not isinstance(arguments, dict):
            raise ToolError(f"工具 [{self.name}] 参数必须为 JSON 对象，实际为 {type(arguments).__name__}")
        if self._validator is None:
            return dict(arguments)

        try:
            validated: Any = self._validator.validate_python(arguments)
        except ValidationError as exc:
            raise ToolError(sanitize_diagnostic(f"工具 [{self.name}] 参数校验失败: {_format_validation_error(exc)}")) from exc
        except Exception as exc:
            raise ToolError(sanitize_diagnostic(f"工具 [{self.name}] 参数校验异常: {type(exc).__name__}: {exc}")) from exc

        return {field_name: getattr(validated, field_name) for field_name in self._field_names}

    def execute(self, arguments: dict[str, Any]) -> str | ToolOutput:
        """调用同步工具，原样返回 ToolOutput，其余同步结果转为字符串。"""
        # 自动推导 Schema 时按函数签名校验和转换参数。显式提供 Schema 时由工具自行校验。
        validated_arguments = self.validate_arguments(arguments)
        try:
            result: Any = self.function(**validated_arguments)
        except ToolError as exc:
            raise ToolError(sanitize_diagnostic(str(exc))) from exc
        except Exception as exc:
            raise ToolError(sanitize_diagnostic(f"工具 [{self.name}] 执行失败: {type(exc).__name__}: {exc}")) from exc

        if inspect.iscoroutine(result):
            result.close()  # 主动关闭未消费协程，避免解释器发出 RuntimeWarning
            raise ToolError(f"工具 [{self.name}] 仅支持同步返回，不支持返回协程对象")
        if inspect.isawaitable(result) or inspect.isasyncgen(result):
            raise ToolError(f"工具 [{self.name}] 仅支持同步返回，不支持返回异步对象 ({type(result).__name__})")

        if isinstance(result, ToolOutput):
            # 校验工具附件契约：禁止内联 data: URL，且 path 与 url 必须二选一
            for attachment in result.attachments:
                if attachment.url.strip().lower().startswith("data:"):
                    raise ToolError(f"工具 [{self.name}] 附件禁止内联 data: URL，请改用本地 path 引用")
                if bool(attachment.path.strip()) == bool(attachment.url.strip()):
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
    read_only: bool = False,
) -> LocalTool: ...


@overload
def tool(
    function: None = None,
    *,
    name: str = "",
    description: str = "",
    parameters: dict[str, Any] | None = None,
    concurrency_safe: bool = False,
    read_only: bool = False,
) -> Callable[[Callable[..., Any]], LocalTool]: ...


def tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str = "",
    description: str = "",
    parameters: dict[str, Any] | None = None,
    concurrency_safe: bool = False,
    read_only: bool = False,
) -> LocalTool | Callable[[Callable[..., Any]], LocalTool]:
    """
    将同步函数声明为 LocalTool 的装饰器。

    缺省按函数签名生成 Schema 并在执行前校验参数。显式提供 parameters 时由工具自行校验。
    concurrency_safe 控制分批调度，read_only 声明只读权限。
    """
    def _decorator(fn: Callable[..., Any]) -> LocalTool:
        return LocalTool(
            fn, name=name, description=description, parameters=parameters,
            concurrency_safe=concurrency_safe, read_only=read_only,
        )

    return _decorator(function) if function is not None else _decorator


class LocalManager:
    """本地工具管理器：负责内置与自定义本地工具的发现、注册和执行。"""

    def __init__(self, *, tools_dir: Path | None = None) -> None:
        """初始化本地工具管理器并加载内置与用户自定义工具。"""
        self._tools_dir: Path | None = tools_dir
        self._loaded_tools_dir: Path | None = None
        self.tools: dict[str, LocalTool] = {}
        self.load_tools()

    def register_function(
        self,
        function: Callable[..., Any],
        *,
        name: str = "",
        description: str = "",
        concurrency_safe: bool = False,
        read_only: bool = False,
        overwrite: bool = False,
    ) -> None:
        """将同步函数封装为 LocalTool 并注册到管理器。"""
        self.register_tool(
            LocalTool(function, name, description, concurrency_safe=concurrency_safe, read_only=read_only),
            overwrite=overwrite,
        )

    def register_tool(self, tool: LocalTool, *, overwrite: bool = False) -> None:
        """注册工具；与保留工具名冲突或已存在同名非同一实例时默认抛出 ValueError。"""
        if tool.name in RESERVED_TOOL_NAMES:
            raise ValueError(f"本地工具名称冲突: [{tool.name}] 为引擎内置保留工具名，不允许注册")

        existing: LocalTool | None = self.tools.get(tool.name)
        if existing is tool:
            return
        if existing is not None and not overwrite:
            raise ValueError(f"本地工具名称冲突: [{tool.name}] 已注册，不允许重复注册同名工具")
        self.tools[tool.name] = tool

    def get_tool(self, tool_name: str) -> LocalTool | None:
        """按名称获取已注册的本地工具，不存在时返回 None。"""
        return self.tools.get(tool_name)

    def load_tools(self) -> None:
        """加载内置与用户工具，同一管理器重复加载已初始化的用户目录时保留原实例。"""
        for filepath in self._iter_tool_files(Path(__file__).parent / "tools"):
            module_name: str = "vnag.tools" if filepath.stem == "__init__" else f"vnag.tools.{filepath.stem}"
            try:
                module: ModuleType = importlib.import_module(module_name)
            except Exception:
                print(f"Local tool [{module_name}] load failed: {traceback.format_exc()}")
                continue
            self._register_module_tools(module)

        user_tools_dir: Path = self._tools_dir if self._tools_dir is not None else get_working_dir() / "tools"
        resolved: Path = user_tools_dir.resolve()
        if resolved != self._loaded_tools_dir:
            self._load_tools_from_files(resolved)

    def list_tools(self) -> list[ToolSchema]:
        """列出所有已注册的本地工具 Schema。"""
        return [local_tool.get_schema() for local_tool in self.tools.values()]

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str | ToolOutput:
        """执行本地工具；工具缺失、入参校验失败或执行异常时抛出 ToolError。"""
        local_tool: LocalTool | None = self.tools.get(tool_name)
        if not local_tool:
            raise ToolError(f"工具 [{tool_name}] 未找到")
        return local_tool.execute(arguments)

    def _iter_tool_files(self, folder_path: Path) -> list[Path]:
        """优先返回包初始化文件，其余公开模块按路径排序。"""
        if not folder_path.is_dir():
            return []
        return [
            filepath
            for filepath in sorted(folder_path.glob("*.py"), key=lambda path: (path.stem != "__init__", path))
            if filepath.stem == "__init__" or not filepath.stem.startswith("_")
        ]

    def _register_module_tools(self, module: ModuleType) -> None:
        """按定义顺序扫描模块中暴露的 LocalTool 实例并注册，重名冲突显式抛错。"""
        for value in vars(module).values():
            if isinstance(value, LocalTool):
                self.register_tool(value)

    @staticmethod
    def _clear_synthetic_package(package_name: str) -> None:
        """清理隔离目录加载使用的合成包及其子模块在 sys.modules 中的残留项。"""
        prefix: str = f"{package_name}."
        for key in list(sys.modules):
            if key == package_name or key.startswith(prefix):
                sys.modules.pop(key, None)

    def _load_tools_from_files(self, folder_path: Path) -> None:
        """从隔离目录在统一合成包命名空间下加载本地工具，复用同轮相对导入模块且不改全局 sys.path。"""
        tool_files: list[Path] = self._iter_tool_files(folder_path)
        if not tool_files:
            return

        resolved_dir: str = str(folder_path)
        dir_key: str = hashlib.sha1(resolved_dir.encode("utf-8")).hexdigest()[:8]
        package_name: str = f"_vnag_tools_{dir_key}"
        self._clear_synthetic_package(package_name)

        # 目录缺少 __init__.py 时注册内存虚拟包，使同目录工具模块支持相对导入且不污染 sys.path
        if tool_files[0].stem != "__init__":
            pkg_module: ModuleType = ModuleType(package_name)
            pkg_module.__path__ = [resolved_dir]
            pkg_module.__package__ = package_name
            sys.modules[package_name] = pkg_module

        for filepath in tool_files:
            is_init: bool = filepath.stem == "__init__"
            module_name: str = package_name if is_init else f"{package_name}.{filepath.stem}"

            # 同轮由 __init__.py 或兄弟模块经相对导入已加载的子模块直接复用，避免重复实例化 LocalTool
            module: ModuleType | None = sys.modules.get(module_name)
            if module is None:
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
                    print(f"Local tool [{filepath}] load failed: {traceback.format_exc()}")
                    continue

            try:
                self._register_module_tools(module)
            except ValueError:
                self._clear_synthetic_package(package_name)
                raise
        self._loaded_tools_dir = folder_path


# --- 从函数签名生成参数校验器与工具 Schema ---


def _harden_annotation(annotation: Any) -> Any:
    """收紧 bool/int/float 隐式互转，同时保留 JSON 字符串到 Path/Enum/BaseModel 的合法转换。"""
    # 仅替换基础标量，保留 Path/Enum/BaseModel 等类型的 Pydantic 原生 JSON 反序列化
    if isinstance(annotation, type) and annotation in _STRICT_SCALAR_MAP:
        return _STRICT_SCALAR_MAP[annotation]

    origin: Any = get_origin(annotation)
    if origin is None or origin is Literal:  # 非泛型或 Literal 常量枚举无需递归改写
        return annotation

    args: tuple[Any, ...] = get_args(annotation)
    if origin is Annotated:
        return Annotated[(_harden_annotation(args[0]), *args[1:])]
    if origin in (Union, UnionType):
        return reduce(operator.or_, (_harden_annotation(arg) for arg in args))
    if origin in (list, set, frozenset, dict, tuple) and args:
        return origin[tuple(arg if arg is Ellipsis else _harden_annotation(arg) for arg in args)]
    return annotation


def _clean_derived_schema(schema: dict[str, Any], *, explicit_titles: frozenset[str]) -> dict[str, Any]:  # noqa: C901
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

        # 内联展开非递归 $ref 以兼容不支持 $defs 的厂商协议，仅对循环引用保留 $defs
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
            if key == "$defs" or (key == "title" and not preserve_title):  # 剥离顶层 $defs 与 Pydantic 自动生成的冗余 title
                continue
            # 部分厂商不识别 JSON Schema const，统一降级为单元素 enum
            if key == "const" and "enum" not in node:
                cleaned["enum"] = [value]

            elif key == "properties" and isinstance(value, dict):
                cleaned_props: dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    entry: Any = _clean(prop_schema, visiting, preserve_title=is_root and prop_name in explicit_titles)
                    if isinstance(entry, dict) and _SENSITIVE_PARAM_PATTERN.search(prop_name):
                        entry.pop("default", None)  # 敏感参数默认值不随 Schema 暴露给模型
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
        result["$defs"] = {name: _clean(defs[name], frozenset({name})) for name in sorted(keep_defs) if name in defs}
    return result


@dataclass(frozen=True, slots=True)
class _ParameterSpec:
    """单个工具函数参数经注解解析与标量加固后的中间规格。"""

    annotation: Any
    default: Any
    has_explicit_title: bool = False


def _extract_param_spec(param: inspect.Parameter, annotation: Any) -> _ParameterSpec:
    """保留 Annotated 中的 Pydantic 约束元数据，合入首个字符串描述，并标记是否声明显式 title。"""
    default_val: Any = param.default if param.default is not inspect.Parameter.empty else ...
    is_field_default: bool = isinstance(param.default, FieldInfo)
    has_explicit_title: bool = is_field_default and param.default.title is not None
    has_explicit_desc: bool = is_field_default and param.default.description is not None

    hardened: Any = _harden_annotation(annotation)
    if get_origin(hardened) is not Annotated:
        return _ParameterSpec(annotation=hardened, default=default_val, has_explicit_title=has_explicit_title)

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
        return _ParameterSpec(annotation=base_type, default=default_val, has_explicit_title=has_explicit_title)
    return _ParameterSpec(
        annotation=Annotated[(base_type, *kept_meta)],
        default=default_val,
        has_explicit_title=has_explicit_title,
    )


def _format_validation_error(exc: ValidationError) -> str:
    """将 Pydantic 参数校验失败折叠为面向模型的简明修正提示。"""
    return "; ".join(
        f"{'.'.join(str(part) for part in err.get('loc', ())) or 'arguments'}: {err.get('msg', 'invalid value')}"
        for err in exc.errors()
    )


def _build_args_validator(func: Callable[..., Any]) -> tuple[TypeAdapter[Any], tuple[str, ...], dict[str, Any]]:
    """根据函数签名构建参数校验器、字段名元组与工具 JSON Schema。"""
    func_name: str = getattr(func, "__name__", type(func).__name__)
    sig: inspect.Signature = inspect.signature(func)
    hint_target: Any = func if inspect.isroutine(func) or isinstance(func, type) else type(func).__call__
    type_hints: dict[str, Any] = (
        get_type_hints(hint_target, include_extras=True)
        if getattr(hint_target, "__annotations__", None)
        else {}
    )

    field_specs: dict[str, Any] = {}
    explicit_titles: set[str] = set()
    unsupported_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param.kind in unsupported_kinds:
            raise TypeError(f"工具函数 [{func_name}] 自动推导 Schema 时不支持参数 {param}")
        if param_name.startswith("_"):
            raise TypeError(f"工具函数 [{func_name}] 自动推导 Schema 时不支持以下划线开头的参数 [{param_name}]")

        spec: _ParameterSpec = _extract_param_spec(param, type_hints.get(param_name, Any))
        field_specs[param_name] = (spec.annotation, spec.default)
        if spec.has_explicit_title:
            explicit_titles.add(param_name)

    args_model: Any = create_model(
        f"_{func_name}_Args",
        __config__=ConfigDict(extra="forbid", protected_namespaces=(), validate_default=True),  # 拒绝多余入参并解除 model_ 前缀限制
        **field_specs,
    )
    validator: TypeAdapter[Any] = TypeAdapter(args_model)
    derived_schema = _clean_derived_schema(validator.json_schema(), explicit_titles=frozenset(explicit_titles))
    return validator, tuple(field_specs.keys()), derived_schema
