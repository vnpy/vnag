from enum import StrEnum
from pathlib import Path
import sys
from typing import Annotated, Any, Literal
import warnings

from pydantic import BaseModel, BeforeValidator, Field
import pytest

from vnag.local import LocalManager, LocalTool, generate_function_schema, tool
from vnag.object import ToolError
from vnag.tools import file_tools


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


def test_tool_decorator_and_local_tool_backward_compatibility(tmp_path: Path) -> None:
    @tool
    def plain_echo(text: str) -> str:
        """回显文本。"""
        return text

    @tool(name="read_items", description="读取条目", concurrency_safe=True)
    def _impl(items: list[int], *, model_name: str = "demo") -> str:
        return f"{model_name}:{sum(items)}"

    def legacy_fn(x: int, y: int = 2) -> int:
        return x + y

    legacy_tool: LocalTool = LocalTool(legacy_fn)
    legacy_safe_tool: LocalTool = LocalTool(legacy_fn, name="add_safe", concurrency_safe=True)

    assert isinstance(plain_echo, LocalTool)
    assert plain_echo.name == "test-local_plain-echo"
    assert plain_echo.description == "回显文本。"
    assert plain_echo.concurrency_safe is False
    assert plain_echo.execute({"text": "hi"}) == "hi"

    assert isinstance(_impl, LocalTool)
    assert _impl.name == "test-local_read-items"
    assert _impl.description == "读取条目"
    assert _impl.concurrency_safe is True
    assert _impl.parameters["properties"]["items"] == {
        "type": "array",
        "items": {"type": "integer"},
    }
    assert _impl.execute({"items": [1, 2, 3]}) == "demo:6"

    assert legacy_tool.name == "test-local_legacy-fn"
    assert legacy_tool.description == ""
    assert legacy_tool.concurrency_safe is False
    assert legacy_safe_tool.name == "test-local_add-safe"
    assert legacy_safe_tool.concurrency_safe is True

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
    assert callable_named.name == "test-local_runner"
    assert callable_named.execute({"value": "ok"}) == "called:ok"

    callable_auto: LocalTool = LocalTool(_CallableRunner(), name="runner-auto")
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
    assert bound_tool.name == "test-local_inc"
    assert bound_tool.execute({}) == "+1"

    def untyped_fn(a, b=10):  # type: ignore[no-untyped-def]  # 专门验证无类型注解旧函数的向后兼容
        return f"{a}-{b}"

    untyped_tool: LocalTool = LocalTool(untyped_fn)
    assert untyped_tool.execute({"a": "ok"}) == "ok-10"

    # 非法构造入参及异步可调用对象应立即 Fail-Loud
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

    # LocalManager 自动发现独立目录中通过 @tool 声明的工具
    tools_dir: Path = tmp_path / "user_tools"
    tools_dir.mkdir()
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
        loaded: LocalTool | None = mgr.get_tool("custom-queries_query-tags")
        assert loaded is not None
        assert loaded.concurrency_safe is True
        assert loaded.parameters["properties"]["tags"] == {
            "type": "array",
            "items": {"type": "string"},
        }
        assert mgr.execute_tool("custom-queries_query-tags", {"tags": ["a", "b"]}) == "a,b"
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

    # 写文件工具同样拦截 bool/int 隐式转换
    with pytest.raises(ToolError, match="start_line"):
        file_tools.replace_line_block_tool.execute(
            {"path": "a.txt", "start_line": True, "end_line": True, "new_content": "x"}
        )
    with pytest.raises(ToolError, match="replace_all"):
        file_tools.replace_content_tool.execute(
            {"path": "a.txt", "old_content": "a", "new_content": "b", "replace_all": 1}
        )
    with pytest.raises(ToolError, match="expected_occurrences"):
        file_tools.replace_content_tool.execute(
            {"path": "a.txt", "old_content": "a", "new_content": "b", "expected_occurrences": True}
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


def test_builtin_tools_concurrency_safe_classification(tmp_path: Path) -> None:
    mgr: LocalManager = LocalManager(tools_dir=tmp_path / "empty")

    expected_safe: set[str] = {
        # file_tools 只读与本地检索工具
        "file-tools_read",
        "file-tools_read-image",
        "file-tools_glob",
        "file-tools_grep",
        "file-tools_list-directory",
        "file-tools_read-file",
        "file-tools_read-file-snippet",
        "file-tools_check-file",
        "file-tools_glob-files",
        "file-tools_search-content",
        # search_tools 联网搜索
        "search-tools_bocha-search",
        "search-tools_tavily-search",
        "search-tools_serper-search",
        "search-tools_jina-search",
        "search-tools_search-web",
        "search-tools_search-and-read",
        # web_tools 网页抓取
        "web-tools_fetch-html",
        "web-tools_fetch-json",
        "web-tools_fetch-markdown",
        "web-tools_check-link",
        # datetime_tools 时间查询
        "datetime-tools_current-date",
        "datetime-tools_current-time",
        "datetime-tools_current-datetime",
        "datetime-tools_day-of-week",
        # terminal_tools 只读环境查询
        "terminal-tools_get-system-info",
        "terminal-tools_get-env-variable",
        "terminal-tools_which-command",
        # network_tools 有界只读查询（get-public-ip 无超时、ping 用 shell=True 保持串行）
        "network-tools_telnet",
        "network-tools_get-local-ip",
        "network-tools_get-mac-address",
        # todo_tools 只读查看
        "todo-tools_read-todos",
        # subagent_tools 按需模型发现与只读子代理（可写模式在 TaskAgent 降级为串行屏障）
        "subagent-tools_list-subagent-models",
        "subagent-tools_subagent",
    }

    expected_unsafe: set[str] = {
        # file_tools 写/删/改/补丁
        "file-tools_edit",
        "file-tools_apply-patch",
        "file-tools_write-file",
        "file-tools_delete-file",
        "file-tools_replace-content",
        "file-tools_replace-line-block",
        # 执行、子进程与无超时外部请求
        "terminal-tools_run-shell",
        "network-tools_ping",
        "network-tools_get-public-ip",
        "code-tools_execute-file",
        "code-tools_execute-code",
        # 状态写入与用户交互
        "todo-tools_init-todos",
        "todo-tools_update-todos",
        "interaction-tools_ask-user",
    }

    actual_safe: set[str] = {
        name for name, item in mgr.tools.items() if item.concurrency_safe
    }
    actual_unsafe: set[str] = {
        name for name, item in mgr.tools.items() if not item.concurrency_safe
    }

    assert actual_safe == expected_safe
    assert actual_unsafe == expected_unsafe
