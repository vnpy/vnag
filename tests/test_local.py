from enum import StrEnum
from pathlib import Path
import sys
from typing import Annotated, Any, Literal
import warnings

from pydantic import BaseModel, BeforeValidator, Field
import pytest

from vnag.local import (
    RESERVED_TOOL_NAMES,
    LocalManager,
    LocalTool,
    generate_function_schema,
    tool,
)
from vnag.object import ToolError, ToolSchema
from vnag.profile import SHELL_TOOL
from vnag.skill import SkillManager
from vnag.tools import file_tools
from vnag.gui.dialog.tree import (
    group_mcp_tool_schemas,
    sort_local_tool_schemas,
    split_mcp_tool_name,
)


class _ColorMode(StrEnum):
    RED = "red"
    BLUE = "blue"


class _FilterSpec(BaseModel):
    keyword: str
    limit: int = 10
    access_token: str = "fake-nested-token"


class _RecursiveNode(BaseModel):
    label: str
    children: list["_RecursiveNode"] = Field(default_factory=list)


def _sample_tool(
    path: Path,
    tags: list[str],
    expected_occurrences: int | None = None,
    replace_all: bool = True,
    alt_value: int | str = 1,
    mode: Literal["fast", "safe"] = "fast",
    only_mode: Literal["fixed"] = "fixed",
    color: _ColorMode = _ColorMode.RED,
    filters: _FilterSpec | None = None,
    page: Annotated[int, "页码", Field(ge=1)] = 1,
    explicit_title: Annotated[int, Field(title="自定义标题", description="显式描述"), "忽略描述"] = 2,
    field_default: Annotated[int, "忽略字符串"] = Field(default=3, description="默认值描述"),
    api_key: str = "fake-default-placeholder",
) -> str:
    return f"{path}:{tags}:{expected_occurrences}:{replace_all}:{alt_value}:{mode}:{only_mode}:{color}:{filters}:{page}:{explicit_title}:{field_default}:{api_key}"


def test_generate_function_schema_lossless_types_and_annotated() -> None:
    schema: dict[str, Any] = generate_function_schema(_sample_tool)
    properties: dict[str, Any] = schema["properties"]

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "title" not in schema
    assert "$defs" not in schema
    assert schema["required"] == ["path", "tags"]

    for prop_name, entry in properties.items():
        if prop_name == "explicit_title":
            assert entry["title"] == "自定义标题"
        else:
            assert "title" not in entry

    assert properties["path"] == {"type": "string", "format": "path"}
    assert properties["tags"] == {"type": "array", "items": {"type": "string"}}
    assert properties["replace_all"] == {"type": "boolean", "default": True}
    assert properties["expected_occurrences"] == {
        "anyOf": [{"type": "integer"}, {"type": "null"}],
        "default": None,
    }
    assert properties["alt_value"] == {
        "anyOf": [{"type": "integer"}, {"type": "string"}],
        "default": 1,
    }
    assert properties["mode"] == {
        "type": "string",
        "enum": ["fast", "safe"],
        "default": "fast",
    }
    # 单值 Literal 应归一为 enum 而非 const，以兼容 Gemini 等网关 SDK
    assert properties["only_mode"] == {
        "type": "string",
        "enum": ["fixed"],
        "default": "fixed",
    }
    # 非递归 StrEnum 与 BaseModel 应无损内联，不留 $defs/$ref
    assert properties["color"] == {
        "type": "string",
        "enum": ["red", "blue"],
        "default": "red",
    }
    assert properties["filters"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                    "access_token": {"type": "string"},
                },
                "required": ["keyword"],
            },
            {"type": "null"},
        ],
        "default": None,
    }
    assert properties["page"] == {
        "type": "integer",
        "minimum": 1,
        "description": "页码",
        "default": 1,
    }
    assert properties["explicit_title"] == {
        "type": "integer",
        "title": "自定义标题",
        "description": "显式描述",
        "default": 2,
    }
    assert properties["field_default"] == {
        "type": "integer",
        "description": "默认值描述",
        "default": 3,
    }
    # 顶层与嵌套模型中的敏感参数默认值均不得暴露在出站 JSON Schema 中，但运行时仍生效
    assert properties["api_key"] == {"type": "string"}
    assert "fake-default-placeholder" not in str(schema)
    assert "fake-nested-token" not in str(schema)
    sample_local: LocalTool = LocalTool(_sample_tool)
    assert "fake-default-placeholder" in sample_local.execute({"path": "a.txt", "tags": ["x"]})

    # 递归模型不死循环且保留 $defs
    def _walk_tree(root: _RecursiveNode) -> str:
        return root.label

    rec_schema: dict[str, Any] = generate_function_schema(_walk_tree)
    assert "$defs" in rec_schema
    assert "_RecursiveNode" in rec_schema["$defs"]


def test_generated_schema_compatible_with_gemini_sdk() -> None:
    genai_types = pytest.importorskip("google.genai.types")
    schema: dict[str, Any] = generate_function_schema(_sample_tool)
    decl = genai_types.FunctionDeclaration(
        name="sample_tool",
        description="demo",
        parameters=schema,
    )
    assert decl.name == "sample_tool"


def test_tool_decorator_flat_naming_and_conflict_guard(tmp_path: Path) -> None:
    @tool
    def plain_echo(text: str) -> str:
        """回显文本。"""
        return text

    @tool(name="read_items", description="读取条目", concurrency_safe=True, read_only=True)
    def _impl(items: list[int], *, model_name: str = "demo") -> str:
        return f"{model_name}:{sum(items)}"

    def legacy_fn(x: int, y: int = 2) -> int:
        return x + y

    legacy_tool: LocalTool = LocalTool(legacy_fn)
    legacy_safe_tool: LocalTool = LocalTool(legacy_fn, name="add_safe", concurrency_safe=True)

    assert isinstance(plain_echo, LocalTool)
    assert plain_echo.name == "plain_echo"
    assert plain_echo.description == "回显文本。"
    assert plain_echo.concurrency_safe is False
    assert plain_echo.read_only is False
    assert plain_echo.execute({"text": "hi"}) == "hi"

    assert isinstance(_impl, LocalTool)
    assert _impl.name == "read_items"
    assert _impl.description == "读取条目"
    assert _impl.concurrency_safe is True
    assert _impl.read_only is True
    assert _impl.parameters["properties"]["items"] == {
        "type": "array",
        "items": {"type": "integer"},
    }
    assert _impl.execute({"items": [1, 2, 3]}) == "demo:6"

    assert legacy_tool.name == "legacy_fn"
    assert legacy_tool.description == ""
    assert legacy_tool.concurrency_safe is False
    assert legacy_safe_tool.name == "add_safe"
    assert legacy_safe_tool.concurrency_safe is True
    assert legacy_safe_tool.read_only is False

    # get_schema 返回深拷贝，篡改副本不得污染工具定义
    schema_copy = _impl.get_schema()
    schema_copy.parameters["properties"]["injected"] = {"type": "string"}
    assert "injected" not in _impl.parameters["properties"]

    # 支持显式 parameters（含 **kwargs 动态函数、命名可调用实例及不可解析前向引用）
    def dynamic_fn(**kwargs: Any) -> str:
        return str(sorted(kwargs.items()))

    custom_params: dict[str, Any] = {
        "type": "object",
        "properties": {"k": {"type": "string"}},
        "required": ["k"],
    }
    dynamic_tool: LocalTool = LocalTool(dynamic_fn, name="dyn", parameters=custom_params)
    custom_params["properties"]["mutated"] = {"type": "string"}
    assert "mutated" not in dynamic_tool.parameters["properties"]
    assert dynamic_tool.execute({"k": "v"}) == "[('k', 'v')]"

    class _CallableRunner:
        def __call__(self, value: str) -> str:
            return f"called:{value}"

    callable_named: LocalTool = LocalTool(
        _CallableRunner(),
        name="runner",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
    )
    assert callable_named.name == "runner"
    assert callable_named.execute({"value": "ok"}) == "called:ok"

    callable_auto: LocalTool = LocalTool(_CallableRunner(), name="runner-auto")
    assert callable_auto.name == "runner-auto"
    assert callable_auto.parameters["properties"]["value"] == {"type": "string"}
    assert callable_auto.execute({"value": "auto"}) == "called:auto"

    def forward_ref_fn(x: Any) -> str:
        return str(x)

    forward_ref_fn.__annotations__["x"] = "MissingType"

    forward_tool: LocalTool = LocalTool(
        forward_ref_fn,
        name="fwd",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
    )
    assert forward_tool.execute({"x": "ok"}) == "ok"

    # 支持绑定方法、无参函数与无注解参数
    class _Counter:
        def inc(self, step: int = 1) -> str:
            return f"+{step}"

    bound_tool: LocalTool = LocalTool(_Counter().inc)
    assert bound_tool.name == "inc"
    assert bound_tool.execute({}) == "+1"

    def untyped_fn(a, b=10):  # type: ignore[no-untyped-def]  # 专门验证无类型注解旧函数的向后兼容
        return f"{a}-{b}"

    untyped_tool: LocalTool = LocalTool(untyped_fn)
    assert untyped_tool.execute({"a": "ok"}) == "ok-10"

    # 非法名称、匿名 lambda（未显式命名）、非法构造入参及异步可调用对象应立即 Fail-Loud
    for bad_name in ("   ", "bad name", "a/b", "pkg.tool", "中文工具"):
        with pytest.raises(ValueError, match="工具名称不合法"):
            LocalTool(legacy_fn, name=bad_name)
    with pytest.raises(ValueError, match="工具名称不合法"):
        LocalTool(lambda x: str(x))
    bad_name_type: Any = 123
    with pytest.raises(TypeError, match="name 必须为 str"):
        LocalTool(legacy_fn, name=bad_name_type)

    async def _async_tool(x: str) -> str:
        return x

    async def _async_gen_tool(x: str) -> Any:
        yield x

    class _AsyncCallable:
        async def __call__(self, x: str) -> str:
            return x

    for async_obj in (_async_tool, _async_gen_tool, _AsyncCallable()):
        with pytest.raises(TypeError, match="仅支持同步函数"):
            LocalTool(async_obj)
        with pytest.raises(TypeError, match="仅支持同步函数"):
            tool(async_obj)

    # 同步包装函数在运行期意外返回协程/异步生成器时应显式失败且不产生未等待协程警告
    def _returns_coro() -> Any:
        return _async_tool("x")

    def _returns_async_gen() -> Any:
        return _async_gen_tool("x")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ToolError, match="仅支持同步返回"):
            LocalTool(_returns_coro).execute({})
        with pytest.raises(ToolError, match="仅支持同步返回"):
            LocalTool(_returns_async_gen).execute({})
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    not_callable: Any = "not-a-fn"
    with pytest.raises(TypeError, match="可调用对象"):
        LocalTool(not_callable)

    bad_flag: Any = "true"
    with pytest.raises(TypeError, match="concurrency_safe 必须为 bool"):
        LocalTool(legacy_fn, concurrency_safe=bad_flag)
    with pytest.raises(TypeError, match="read_only 必须为 bool"):
        LocalTool(legacy_fn, read_only=bad_flag)

    def _varargs(*args: int) -> str:
        return str(args)

    def _varkw(**kwargs: int) -> str:
        return str(kwargs)

    def _posonly(x: int, /) -> str:
        return str(x)

    def _private_param(_key: str = "x") -> str:
        return _key

    for unsupported in (_varargs, _varkw, _posonly, _private_param):
        with pytest.raises(TypeError, match="不支持"):
            LocalTool(unsupported)

    # LocalManager 自动发现独立目录中通过 @tool 声明的扁平工具，且拦截重名冲突
    tools_dir: Path = tmp_path / "user_tools"
    tools_dir.mkdir()
    (tools_dir / "_helper.py").write_text(
        "from vnag.local import tool\n\n"
        "@tool\n"
        "def hidden_helper() -> str:\n"
        "    return 'ignored'\n",
        encoding="utf-8",
    )
    (tools_dir / "custom_queries.py").write_text(
        "from vnag.local import tool\n\n"
        "@tool(concurrency_safe=True)\n"
        "def query_tags(tags: list[str]) -> str:\n"
        '    """拼接标签。"""\n'
        "    return ','.join(tags)\n",
        encoding="utf-8",
    )
    before_modules: set[str] = set(sys.modules.keys())
    try:
        mgr: LocalManager = LocalManager(tools_dir=tools_dir)
        loaded: LocalTool | None = mgr.get_tool("query_tags")
        assert loaded is not None
        assert mgr.get_tool("hidden_helper") is None
        assert loaded.concurrency_safe is True
        assert loaded.parameters["properties"]["tags"] == {
            "type": "array",
            "items": {"type": "string"},
        }
        assert mgr.execute_tool("query_tags", {"tags": ["a", "b"]}) == "a,b"

        # 重复注册同一实例幂等放行；不同实例同名默认抛出 ValueError，显式 overwrite=True 可覆盖
        mgr.register_tool(loaded)
        other_query: LocalTool = LocalTool(lambda tags: "override", name="query_tags")
        with pytest.raises(ValueError, match="名称冲突"):
            mgr.register_tool(other_query)
        mgr.register_tool(other_query, overwrite=True)
        assert mgr.execute_tool("query_tags", {"tags": ["a"]}) == "override"

        # 自动扫描发现与内置工具重名时显式抛出 ValueError
        conflict_dir: Path = tmp_path / "conflict_tools"
        conflict_dir.mkdir()
        (conflict_dir / "shadow.py").write_text(
            "from vnag.local import tool\n\n"
            "@tool(name='read')\n"
            "def shadow_read() -> str:\n"
            "    return 'shadow'\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="名称冲突"):
            LocalManager(tools_dir=conflict_dir)
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name not in before_modules and mod_name.startswith("_vnag_tools_"):
                sys.modules.pop(mod_name, None)


def test_local_tool_pre_call_validation_coerces_valid_and_rejects_invalid() -> None:
    invoked: list[tuple[Any, ...]] = []

    @tool(concurrency_safe=True)
    def search_records(
        root: Path,
        tags: list[str],
        mode: Literal["fast", "safe"] = "fast",
        color: _ColorMode = _ColorMode.RED,
        filters: _FilterSpec | None = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 10,
        ratio: float = 1.0,
        enabled: bool = True,
    ) -> str:
        invoked.append((type(root), root, tags, mode, color, filters, limit, ratio, enabled))
        return f"{root.as_posix()}|{mode}|{color.value}|{limit}|{ratio}|{enabled}"

    # 合法 JSON 入参自动转换为 Path / StrEnum / BaseModel / float(int)
    ok: str = search_records.execute(
        {
            "root": "docs/api.md",
            "tags": ["v1", "core"],
            "mode": "safe",
            "color": "blue",
            "filters": {"keyword": "vnag"},
            "limit": 20,
            "ratio": 2,
            "enabled": False,
        }
    )
    assert ok == "docs/api.md|safe|blue|20|2.0|False"
    assert len(invoked) == 1
    assert isinstance(invoked[0][1], Path)
    assert invoked[0][4] is _ColorMode.BLUE
    assert isinstance(invoked[0][5], _FilterSpec)
    assert invoked[0][5].limit == 10

    # 非法入参（含 bool <-> int/float 误转与多余字段）在调用前拦截为 ToolError，不执行底层函数
    invoked.clear()
    invalid_cases: list[tuple[Any, str]] = [
        (["not", "dict"], "JSON 对象"),
        ({"tags": ["a"]}, "root"),
        ({"root": "a.txt", "tags": "not-a-list"}, "tags"),
        ({"root": "a.txt", "tags": [1, 2]}, "tags"),
        ({"root": "a.txt", "tags": ["a"], "mode": "turbo"}, "mode"),
        ({"root": "a.txt", "tags": ["a"], "color": "green"}, "color"),
        ({"root": "a.txt", "tags": ["a"], "limit": 0}, "limit"),
        ({"root": "a.txt", "tags": ["a"], "limit": True}, "limit"),
        ({"root": "a.txt", "tags": ["a"], "ratio": True}, "ratio"),
        ({"root": "a.txt", "tags": ["a"], "enabled": 1}, "enabled"),
        ({"root": "a.txt", "tags": ["a"], "enabled": "true"}, "enabled"),
        ({"root": "a.txt", "tags": ["a"], "unknown_param": "sk-secret-999999"}, "unknown_param"),
    ]
    for bad_args, expected_loc in invalid_cases:
        with pytest.raises(ToolError) as exc_info:
            search_records.execute(bad_args)
        msg: str = str(exc_info.value)
        assert expected_loc in msg
        assert "sk-secret-999999" not in msg

    assert invoked == []

    # 内置文件工具同样拦截 bool/int 隐式转换
    with pytest.raises(ToolError, match="offset"):
        file_tools.read_tool.execute({"path": "a.txt", "offset": True})
    with pytest.raises(ToolError, match="limit"):
        file_tools.read_tool.execute({"path": "a.txt", "limit": False})
    with pytest.raises(ToolError, match="replace_all"):
        file_tools.edit_tool.execute(
            {"file_path": "a.txt", "old_string": "a", "new_string": "b", "replace_all": 1}
        )

    # validate_default=True 拦截违背 Field 约束的默认值
    @tool
    def bad_default_tool(count: Annotated[int, Field(gt=0)] = 0) -> str:
        return str(count)

    with pytest.raises(ToolError, match="count"):
        bad_default_tool.execute({})

    # BeforeValidator 抛出非 ValidationError 与底层主动抛出带凭据的 ToolError 均统一转为脱敏 ToolError
    def _boom_validator(v: Any) -> Any:
        raise TypeError("custom validator boom api_key=fake_secret_777")

    @tool
    def custom_val_tool(x: Annotated[int, BeforeValidator(_boom_validator)]) -> str:
        return str(x)

    with pytest.raises(ToolError) as val_exc:
        custom_val_tool.execute({"x": 1})
    assert "fake_secret_777" not in str(val_exc.value)
    assert "api_key=***" in str(val_exc.value)

    @tool
    def secret_err_tool() -> str:
        raise ToolError("拒绝访问 api_key=fake_secret_888")

    with pytest.raises(ToolError) as biz_exc:
        secret_err_tool.execute({})
    assert "fake_secret_888" not in str(biz_exc.value)
    assert "api_key=***" in str(biz_exc.value)


def test_builtin_tools_exact_flat_names_and_concurrency_classification(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")

    expected_safe: set[str] = {
        # 文件与代码检索只读工具
        "read",
        "glob",
        "grep",
        "read_image",
        "job_list",
        # 联网检索与抓取
        "web_search",
        "web_fetch",
        # 只读咨询与模型发现
        "list_models",
        "delegate",
    }

    expected_unsafe: set[str] = {
        # 文件写入与编辑
        "write",
        "edit",
        "apply_patch",
        # 终端执行
        SHELL_TOOL,
        "job_kill",
        # 状态写入与用户交互
        "write_todos",
        "ask_user",
    }

    actual_safe: set[str] = {
        name for name, item in mgr.tools.items() if item.concurrency_safe
    }
    actual_unsafe: set[str] = {
        name for name, item in mgr.tools.items() if not item.concurrency_safe
    }

    assert len(mgr.tools) == 17
    assert actual_safe == expected_safe
    assert actual_unsafe == expected_unsafe | {"job_output"}
    assert set(mgr.tools.keys()) == expected_safe | expected_unsafe | {"job_output"}
    assert all(mgr.tools[name].read_only for name in expected_safe)
    assert all(not mgr.tools[name].read_only for name in expected_unsafe)
    assert mgr.tools["job_output"].read_only

    mgr.register_function(lambda: "snapshot", name="snapshot", read_only=True)
    registered = mgr.tools["snapshot"]
    assert registered.read_only is True
    assert registered.concurrency_safe is False
    assert registered.execute({}) == "snapshot"


def test_local_manager_reserved_names_and_isolated_package_reexport(tmp_path: Path) -> None:
    assert SkillManager.TOOL_NAME in RESERVED_TOOL_NAMES

    empty_mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")
    reserved_tool: LocalTool = LocalTool(lambda: "nope", name="get_skill")
    with pytest.raises(ValueError, match="保留工具名"):
        empty_mgr.register_tool(reserved_tool)
    with pytest.raises(ValueError, match="保留工具名"):
        empty_mgr.register_tool(reserved_tool, overwrite=True)

    # 1. 隔离目录尝试定义 get_skill 必须显式报错
    reserved_dir: Path = tmp_path / "reserved_tools"
    reserved_dir.mkdir()
    (reserved_dir / "bad.py").write_text(
        "from vnag.local import tool\n\n"
        "@tool(name='get_skill')\n"
        "def fake_skill() -> str:\n"
        "    return 'bad'\n",
        encoding="utf-8",
    )

    # 2. 隔离目录 __init__.py 相对导入重导出子模块工具，不应重复实例化误报冲突
    pkg_dir: Path = tmp_path / "pkg_tools"
    pkg_dir.mkdir()
    (pkg_dir / "_helper.py").write_text(
        "def fmt(items: list[str]) -> str:\n"
        "    return '|'.join(items)\n",
        encoding="utf-8",
    )
    (pkg_dir / "queries.py").write_text(
        "from vnag.local import tool\n"
        "from ._helper import fmt\n\n"
        "@tool(concurrency_safe=True)\n"
        "def query_tags(tags: list[str]) -> str:\n"
        "    return fmt(tags)\n\n"
        "@tool\n"
        "def extra_query(name: str) -> str:\n"
        "    return f'extra:{name}'\n",
        encoding="utf-8",
    )
    (pkg_dir / "__init__.py").write_text(
        "from .queries import query_tags\n"
        "__all__ = ['query_tags']\n",
        encoding="utf-8",
    )

    # 3. 隔离目录不同文件定义真实同名工具仍须抛 ValueError
    dup_dir: Path = tmp_path / "dup_tools"
    dup_dir.mkdir()
    (dup_dir / "a.py").write_text(
        "from vnag.local import tool\n\n"
        "@tool(name='dup_tool')\n"
        "def f1() -> str:\n"
        "    return '1'\n",
        encoding="utf-8",
    )
    (dup_dir / "b.py").write_text(
        "from vnag.local import tool\n\n"
        "@tool(name='dup_tool')\n"
        "def f2() -> str:\n"
        "    return '2'\n",
        encoding="utf-8",
    )

    before_modules: set[str] = set(sys.modules.keys())
    try:
        with pytest.raises(ValueError, match="保留工具名"):
            LocalManager(tools_dir=reserved_dir)

        pkg_mgr: LocalManager = LocalManager(tools_dir=pkg_dir)
        assert pkg_mgr.get_tool("query_tags") is not None
        assert pkg_mgr.get_tool("extra_query") is not None
        assert pkg_mgr.execute_tool("query_tags", {"tags": ["a", "b"]}) == "a|b"
        assert pkg_mgr.execute_tool("extra_query", {"name": "ok"}) == "extra:ok"

        with pytest.raises(ValueError, match="名称冲突"):
            LocalManager(tools_dir=dup_dir)
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name not in before_modules and mod_name.startswith("_vnag_tools_"):
                sys.modules.pop(mod_name, None)


def test_ui_tool_tree_helpers_support_flat_local_and_grouped_mcp_tools(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")
    local_map: dict[str, ToolSchema] = {s.name: s for s in mgr.list_tools()}

    sorted_local: list[ToolSchema] = sort_local_tool_schemas(local_map)
    names: list[str] = [s.name for s in sorted_local]
    assert len(names) == 17
    assert names == sorted(names)
    assert "read" in names
    assert SHELL_TOOL in names
    assert "apply_patch" in names
    assert {"delegate", "list_models"} <= set(names)

    mcp_map: dict[str, ToolSchema] = {
        "github_search_code": ToolSchema(name="github_search_code", description="search"),
        "github_list_issues": ToolSchema(name="github_list_issues", description="issues"),
        "db_query": ToolSchema(name="db_query", description="sql"),
        "solo": ToolSchema(name="solo", description="single"),
        "_leading": ToolSchema(name="_leading", description="edge"),
    }
    assert split_mcp_tool_name("github_search_code") == ("github", "search_code")
    assert split_mcp_tool_name("solo") == ("未分组", "solo")
    assert split_mcp_tool_name("_leading") == ("未分组", "_leading")

    grouped = group_mcp_tool_schemas(mcp_map)
    assert [server for server, _ in grouped] == ["db", "github", "未分组"]
    grouped_dict = {server: [(disp, s.name) for disp, s in items] for server, items in grouped}
    assert grouped_dict["db"] == [("query", "db_query")]
    assert grouped_dict["github"] == [
        ("list_issues", "github_list_issues"),
        ("search_code", "github_search_code"),
    ]
    assert grouped_dict["未分组"] == [
        ("_leading", "_leading"),
        ("solo", "solo"),
    ]


def test_ui_profile_and_tool_dialogs_with_flat_tools(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    from vnag.agent import AgentTool
    from vnag.engine import AgentEngine
    from vnag.gateway import BaseGateway
    from vnag.object import Delta, ModelInfo, Profile, Request, Response, Usage
    from vnag.gui.qt import QtCore, QtWidgets
    from vnag.gui.widget import ProfileDialog, ToolDialog

    class _DummyGateway(BaseGateway):
        default_name: str = "Dummy"

        def init(self, setting: dict[str, Any]) -> bool:
            return True

        def invoke(self, request: Request) -> Response:
            return Response(id="", content="", usage=Usage())

        def stream(self, request: Request) -> Any:
            yield Delta(id="1", content="ok")

        def list_models(self) -> list[ModelInfo]:
            return []

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    engine = AgentEngine(_DummyGateway(), home_dir=tmp_path)
    engine.init()
    engine._mcp_schemas["srv_ping"] = ToolSchema(name="srv_ping", description="ping")

    profile_dialog = ProfileDialog(engine)
    local_root = profile_dialog.tool_tree.topLevelItem(0)
    assert local_root is not None
    assert local_root.text(0) == "本地工具"
    local_labels = [local_root.child(i).text(0) for i in range(local_root.childCount())]
    assert "read" in local_labels
    assert SHELL_TOOL in local_labels
    assert len(local_labels) == 17

    tool_dialog = ToolDialog(engine)
    browser_local_root = tool_dialog.tree_widget.topLevelItem(0)
    assert browser_local_root is not None
    browser_names = [browser_local_root.child(i).text(0) for i in range(browser_local_root.childCount())]
    profile_names = [
        local_root.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole) for i in range(local_root.childCount())
    ]
    assert browser_names == profile_names
    assert "delegate（只读咨询）" in local_labels

    role = AgentTool(engine, Profile(name="代码审查员", prompt="审查代码", tools=[]), model="mock", name="reviewer")
    engine.register_tool(role)
    profile_dialog.populate_tree()
    tool_dialog.populate_tree()

    role_items = tool_dialog.tree_widget.findItems(
        "agent_reviewer", QtCore.Qt.MatchFlag.MatchExactly | QtCore.Qt.MatchFlag.MatchRecursive
    )
    assert len(role_items) == 1
    role_item = role_items[0]
    assert role_item.parent() == tool_dialog.tree_widget.topLevelItem(0)
    assert role_item.toolTip(0) == "调用智能体 [代码审查员] 处理任务"
    tool_dialog.tree_widget.setCurrentItem(role_item)
    assert "调用智能体 [代码审查员] 处理任务" in tool_dialog.detail_widget.toPlainText()

    enabled_tools = ["read", SHELL_TOOL, "srv_ping", "agent_reviewer"]
    engine.add_profile(Profile(name="开发", prompt="提示", tools=enabled_tools))
    profile_dialog.load_profiles()
    for i in range(profile_dialog.profile_list.count()):
        item = profile_dialog.profile_list.item(i)
        if item.data(QtCore.Qt.ItemDataRole.UserRole) == "开发":
            profile_dialog.on_profile_selected(item)
            break

    # 避免 PySide6 6.12 在工具树销毁后再释放仍引用它的迭代器。
    nodes = profile_dialog.tool_tree.findItems(
        "", QtCore.Qt.MatchFlag.MatchContains | QtCore.Qt.MatchFlag.MatchRecursive,
    )
    checked_tools: set[str] = {
        name for node in nodes
        if node.checkState(0) == QtCore.Qt.CheckState.Checked and (name := node.data(0, QtCore.Qt.ItemDataRole.UserRole))
    }
    assert checked_tools == set(enabled_tools)
    profiles_role_items = profile_dialog.tool_tree.findItems(
        "agent_reviewer（固定角色，按角色权限执行）",
        QtCore.Qt.MatchFlag.MatchExactly | QtCore.Qt.MatchFlag.MatchRecursive,
    )
    role_checkbox, = profiles_role_items
    assert role_checkbox.data(0, QtCore.Qt.ItemDataRole.UserRole) == role.name
    assert role_checkbox.checkState(0) == QtCore.Qt.CheckState.Checked

    profile_dialog.close()
    tool_dialog.close()
    engine.close()
