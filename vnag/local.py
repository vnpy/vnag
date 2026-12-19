"""本地工具封装、Schema 推导与模块发现管理器。"""

from collections.abc import Callable
from typing import Any, Union, get_args, get_origin, get_type_hints
from pathlib import Path
from types import ModuleType, UnionType
import hashlib
import inspect
import importlib
import importlib.util
import sys
import traceback

from .gateway import sanitize_diagnostic
from .object import ToolError, ToolSchema
from .utility import get_working_dir


class LocalTool:
    """本地工具模板"""

    def __init__(
        self,
        function: Callable[..., Any],
        name: str = "",
        description: str = "",
        parameters: dict[str, Any] | None = None,
    ) -> None:
        """构造函数"""
        if name == "":
            name = function.__name__

        if description == "" and function.__doc__:
            description = function.__doc__

        if parameters is None:
            parameters = generate_function_schema(function)

        module: str = function.__module__.split(".")[-1]

        # 使用"-"替换"_"，和MCP保持一致
        name = name.replace("_", "-")
        module = module.replace("_", "-")

        self.name: str = f"{module}_{name}"
        self.description: str = description
        self.parameters: dict[str, Any] = parameters
        self.function: Callable[..., Any] = function

    def get_schema(self) -> ToolSchema:
        """获取工具的 Schema"""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.parameters
        )


class LocalManager:
    """本地工具管理器：负责本地工具的注册和执行"""

    def __init__(self, *, tools_dir: Path | None = None) -> None:
        """初始化本地工具管理器并加载内置与用户自定义工具。"""
        self._tools_dir: Path | None = tools_dir
        self.tools: dict[str, LocalTool] = {}

        self.load_tools()

    def register_function(self, function: Callable[..., Any]) -> None:
        """注册函数"""
        tool: LocalTool = LocalTool(function)
        self.register_tool(tool)

    def register_tool(self, tool: LocalTool) -> None:
        """注册工具"""
        self.tools[tool.name] = tool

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
        """返回目录中排序后的全部 Python 源文件列表。"""
        if not folder_path.is_dir():
            return []
        return sorted(folder_path.glob("*.py"))

    def _register_module_tools(self, module: ModuleType) -> None:
        """扫描模块中暴露的 LocalTool 实例并注册。"""
        for name in dir(module):
            value: Any = getattr(module, name)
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

    def _load_tools_from_files(self, folder_path: Path) -> None:
        """从隔离目录直接按文件路径加载本地工具，避免修改全局 sys.path。"""
        tool_files: list[Path] = self._iter_tool_files(folder_path)
        if not tool_files:
            return

        dir_key: str = hashlib.sha1(str(folder_path.resolve()).encode("utf-8")).hexdigest()[:8]

        for filepath in tool_files:
            filename: str = filepath.stem
            # 保持末段模块名与默认加载一致（__init__.py 归属 tools 包名）
            leaf_name: str = "tools" if filename == "__init__" else filename
            module_name: str = f"_vnag_tools_{dir_key}.{leaf_name}"
            try:
                spec = importlib.util.spec_from_file_location(module_name, filepath)
                if spec is None or spec.loader is None:
                    continue

                module: ModuleType = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                self._register_module_tools(module)
            except Exception:
                sys.modules.pop(module_name, None)
                msg: str = f"Local tool [{filepath}] load failed: {traceback.format_exc()}"
                print(msg)

    def _load_tools_from_module(self, module_name: str) -> None:
        """从模块加载本地工具"""
        try:
            module: ModuleType = importlib.import_module(module_name)
            self._register_module_tools(module)
        except Exception:
            msg: str = f"Local tool [{module_name}] load failed: {traceback.format_exc()}"
            print(msg)

    def list_tools(self) -> list[ToolSchema]:
        """列出所有已注册的本地工具"""
        return list([tool.get_schema() for tool in self.tools.values()])

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """执行本地工具；工具缺失或执行异常时抛出 ToolError。"""
        tool: LocalTool | None = self.tools.get(tool_name)
        if not tool:
            raise ToolError(f"工具 [{tool_name}] 未找到")

        try:
            result: Any = tool.function(**arguments)
            return str(result)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(
                sanitize_diagnostic(
                    f"工具 [{tool_name}] 执行失败: {type(exc).__name__}: {exc}"
                )
            ) from exc


def convert_python_type(python_type: Any) -> dict[str, Any]:
    """将 Python 类型转换为基础 JSON Schema 属性。"""
    type_mapping: dict[type[Any], str] = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }

    origin: Any = get_origin(python_type)
    if origin is not None:
        python_type = origin

    json_type: str = type_mapping.get(python_type, "string")
    return {"type": json_type}


def _split_optional(annotation: Any) -> tuple[Any, bool]:
    """拆分 Optional[T] 或 T | None。"""
    origin: Any = get_origin(annotation)
    if origin not in (Union, UnionType):
        return annotation, False

    args: tuple[Any, ...] = get_args(annotation)
    non_none_args: list[Any] = [
        arg for arg in args if arg is not type(None)
    ]
    is_nullable: bool = len(non_none_args) == 1 and len(non_none_args) != len(args)
    if not is_nullable:
        return annotation, False

    return non_none_args[0], True


def _get_param_schema(annotation: Any) -> dict[str, Any]:
    """根据类型注解生成参数 schema。"""
    base_type, nullable = _split_optional(annotation)

    if base_type is Any:
        schema: dict[str, Any] = {"type": "string"}
    elif get_origin(base_type) in (Union, UnionType):
        schema = {"type": "string"}
    else:
        schema = convert_python_type(base_type)

    if nullable:
        schema["nullable"] = True

    return schema


def generate_function_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """从函数签名生成参数schema"""
    sig: inspect.Signature = inspect.signature(func)
    type_hints: dict[str, Any] = get_type_hints(func) if func.__annotations__ else {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        # 获取类型
        param_type: Any = type_hints.get(param_name, Any)
        prop: dict[str, Any] = _get_param_schema(param_type)

        # 从默认值判断是否必需
        if param.default == inspect.Parameter.empty:
            required.append(param_name)

        properties[param_name] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required
    }
