from pathlib import Path
import re
import traceback
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests

from vnag.object import ToolError
from vnag.skill import SkillManager
from vnag.tools import todo_tools, web_tools
from vnag.tools.helpers import web_search as _search
from vnag.utility import use_home_dir

_LEGACY_TOOL_PREFIX_RE: re.Pattern[str] = re.compile(
    r"\b(?:file|terminal|code|todo|interaction|subagent|search|web|network|datetime)-tools_"
)


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("离线单测禁止触发真实网络请求")

    monkeypatch.setattr(requests, "get", _deny)
    monkeypatch.setattr(requests, "post", _deny)
    monkeypatch.setattr(requests, "request", _deny)


def _fake_response(
    *,
    json_data: Any = None,
    text: str = "",
    status_code: int = 200,
    http_error: Exception | None = None,
    json_error: Exception | None = None,
) -> Any:
    def _raise_for_status() -> None:
        if http_error is not None:
            raise http_error

    def _json() -> Any:
        if json_error is not None:
            raise json_error
        return json_data

    return SimpleNamespace(
        status_code=status_code,
        text=text,
        raise_for_status=_raise_for_status,
        json=_json,
    )


def test_example_skills_keep_flat_tool_names(tmp_path: Path) -> None:
    repo_root: Path = Path(__file__).resolve().parents[1]
    expected_skills: set[str] = {
        "search-then-read",
        "answer-with-sources",
        "clarify-before-action",
        "plan-and-track",
        "environment-tool-check",
        "mcp-tool-routing",
    }

    examples = repo_root / "examples" / "skills"
    assert {path.parent.name for path in examples.rglob("SKILL.md")} == expected_skills
    manager = SkillManager(skills_dir=examples)
    manager.load_skills()

    assert set(manager.list_skills()) == expected_skills | {"ask-all", "dev-flow", "office", "vnag-doc"}

    # 全部示例技能均不得残留旧模块前缀长名工具
    for skill_name in expected_skills:
        loaded_skill = manager.get_skill(skill_name)
        assert loaded_skill is not None
        assert _LEGACY_TOOL_PREFIX_RE.search(loaded_skill.content) is None

    skill = manager.get_skill("search-then-read")
    assert skill is not None
    assert "`web_search`" in skill.content
    assert "`web_fetch`" in skill.content
    assert "r.jina.ai" in skill.content
    assert "jina" in skill.content
    assert "bocha" in skill.content
    assert "deepseek" in skill.content
    assert "挑选 5 到 10 个高相关" in skill.content

    plan_skill = manager.get_skill("plan-and-track")
    assert plan_skill is not None
    assert "`write_todos`" in plan_skill.content

    env_skill = manager.get_skill("environment-tool-check")
    assert env_skill is not None
    assert "`bash`" in env_skill.content and "`pwsh`" in env_skill.content
    dev_flow = manager.get_skill("dev-flow")
    assert dev_flow is not None
    assert "`bash`" in dev_flow.content and "`pwsh`" in dev_flow.content
    assert all("`run_shell`" not in item.content for item in (env_skill, dev_flow))

    clarify_skill = manager.get_skill("clarify-before-action")
    assert clarify_skill is not None
    assert "`ask_user`" in clarify_skill.content

    catalog: str = manager.get_skill_catalog()
    for skill_name in expected_skills:
        assert skill_name in catalog
    assert "先搜索候选来源，再阅读正文并交叉验证" in catalog
    assert "证据来源" in catalog

    manager = SkillManager(skills_dir=tmp_path / "skills")
    assert expected_skills.isdisjoint(manager.reload())


def test_web_tool_descriptions_and_surface() -> None:
    assert web_tools.web_search_tool.name == "web_search"
    assert web_tools.web_fetch_tool.name == "web_fetch"
    assert web_tools.web_search_tool.concurrency_safe is True
    assert web_tools.web_fetch_tool.concurrency_safe is True

    for removed in ("fetch_html", "fetch_json", "fetch_markdown", "check_link"):
        assert not hasattr(web_tools, removed)

    search_desc: str = web_tools.web_search_tool.get_schema().description
    assert "候选来源" in search_desc
    assert "web_fetch" in search_desc
    assert "jina" in search_desc
    assert "bocha" in search_desc
    assert "deepseek" in search_desc

    fetch_desc: str = web_tools.web_fetch_tool.get_schema().description
    assert "web_search" in fetch_desc
    assert "r.jina.ai" in fetch_desc
    assert "deepseek" in fetch_desc
    assert "Markdown" in fetch_desc


@pytest.mark.parametrize(
    ("provider", "method", "expected_url", "expected_timeout", "raw_json"),
    [
        (
            "serper",
            "post",
            "https://google.serper.dev/search",
            30,
            {
                "organic": [
                    {
                        "title": "Serper Doc",
                        "link": "https://example.com/serper",
                        "snippet": "Serper snippet.",
                    }
                ]
            },
        ),
        (
            "bocha",
            "post",
            "https://api.bochaai.com/v1/web-search",
            30,
            {
                "code": 200,
                "data": {
                    "webPages": {
                        "value": [
                            {
                                "name": "Bocha Doc",
                                "url": "https://example.com/bocha",
                                "summary": "Bocha summary.",
                            }
                        ]
                    }
                },
            },
        ),
        (
            "tavily",
            "post",
            "https://api.tavily.com/search",
            30,
            {
                "results": [
                    {
                        "title": "Tavily Doc",
                        "url": "https://example.com/tavily",
                        "content": "Tavily content.",
                    }
                ]
            },
        ),
        (
            "deepseek",
            "post",
            "https://api.deepseek.com/v1/tools/search",
            30,
            {
                "results": [
                    {
                        "title": "DeepSeek Doc",
                        "url": "https://example.com/deepseek",
                        "snippet": "DeepSeek snippet.",
                    }
                ]
            },
        ),
        (
            "jina",
            "get",
            "https://s.jina.ai/vnag%20docs",
            60,
            {
                "code": 200,
                "data": [
                    {
                        "title": "Jina Doc",
                        "url": "https://example.com/jina",
                        "description": "Jina description.",
                    }
                ],
            },
        ),
    ],
)
def test_web_search_http_wire_contract_for_all_providers(
    tmp_path: Path,
    provider: str,
    method: str,
    expected_url: str,
    expected_timeout: int,
    raw_json: dict[str, Any],
) -> None:
    proxy_url: str = "http://127.0.0.1:7890"
    (tmp_path / "tool_search.json").write_text(
        '{"serper_key": "k-serper", "bocha_key": "k-bocha", '
        '"tavily_key": "k-tavily", "deepseek_key": "k-deepseek", "jina_key": "k-jina", '
        f'"proxy": "{proxy_url}"}}',
        encoding="utf-8",
    )
    resp = _fake_response(json_data=raw_json)

    with (
        use_home_dir(tmp_path),
        patch.object(requests, method, return_value=resp) as mocked_call,
    ):
        result = web_tools.web_search(
            "vnag docs",
            count=3,
            provider=provider,
            freshness=" oneWeek ",
        )

    assert result["provider"] == provider
    assert len(result["results"]) == 1
    assert result["results"][0]["source"] == provider
    assert result["results"][0]["rank"] == 1

    mocked_call.assert_called_once()
    call_args, call_kwargs = mocked_call.call_args
    assert call_args[0] == expected_url
    assert call_kwargs["timeout"] == expected_timeout
    assert call_kwargs["proxies"] == {"http": proxy_url, "https": proxy_url}

    if provider == "serper":
        assert call_kwargs["headers"]["X-API-KEY"] == "k-serper"
        assert call_kwargs["json"] == {"q": "vnag docs", "num": 3, "gl": "cn"}
    elif provider == "bocha":
        assert call_kwargs["headers"]["Authorization"] == "Bearer k-bocha"
        assert call_kwargs["json"] == {
            "query": "vnag docs",
            "summary": True,
            "freshness": "oneWeek",
            "count": 3,
        }
    elif provider == "tavily":
        assert "headers" not in call_kwargs
        assert call_kwargs["json"] == {
            "api_key": "k-tavily",
            "query": "vnag docs",
            "max_results": 3,
            "search_depth": "basic",
        }
    elif provider == "deepseek":
        assert call_kwargs["headers"]["Authorization"] == "Bearer k-deepseek"
        assert call_kwargs["headers"]["Content-Type"] == "application/json"
        assert call_kwargs["json"] == {
            "query": "vnag docs",
            "count": 3,
            "need_content": False,
        }
        assert call_kwargs["allow_redirects"] is False
    else:
        assert call_kwargs["headers"]["Accept"] == "application/json"
        assert call_kwargs["headers"]["Authorization"] == "Bearer k-jina"
        assert call_kwargs["headers"]["X-No-Content"] == "true"


def test_web_search_auto_routing_freshness_and_keyless_jina_fallback(tmp_path: Path) -> None:
    # 1. 未配置任何搜索密钥时 auto 模式仍尝试 jina
    (tmp_path / "tool_search.json").write_text("{}", encoding="utf-8")
    jina_ok = _fake_response(
        json_data={
            "data": [
                {
                    "title": "Keyless Jina",
                    "url": "https://example.com/keyless",
                    "description": "Works without key.",
                }
            ]
        }
    )
    with (
        use_home_dir(tmp_path),
        patch.object(requests, "get", return_value=jina_ok) as mocked_get,
    ):
        result = web_tools.web_search("keyless query", count=2)

    assert result["provider"] == "jina"
    assert result["attempted_providers"] == ["jina"]
    assert "Authorization" not in mocked_get.call_args.kwargs["headers"]

    # 2. freshness 仅对 bocha 生效：配置 serper + bocha 且传 freshness 时优先 bocha
    home_fresh: Path = tmp_path / "fresh"
    home_fresh.mkdir()
    (home_fresh / "tool_search.json").write_text(
        '{"serper_key": "k-s", "bocha_key": "k-b"}',
        encoding="utf-8",
    )
    bocha_ok = _fake_response(
        json_data={
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "Fresh News",
                            "url": "https://example.com/fresh",
                            "summary": "Recent update.",
                        }
                    ]
                }
            }
        }
    )
    with (
        use_home_dir(home_fresh),
        patch.object(requests, "post", return_value=bocha_ok) as mocked_post,
    ):
        fresh_res = web_tools.web_search("fresh news", count=2, freshness="  oneWeek  ")

    assert fresh_res["provider"] == "bocha"
    assert fresh_res["attempted_providers"] == ["bocha"]
    assert mocked_post.call_args.args[0] == "https://api.bochaai.com/v1/web-search"
    assert mocked_post.call_args.kwargs["json"]["freshness"] == "oneWeek"


def test_web_search_malformed_payload_fallback_and_legitimate_empty_list(tmp_path: Path) -> None:
    (tmp_path / "tool_search.json").write_text(
        '{"serper_key": "k-s", "tavily_key": "k-t"}',
        encoding="utf-8",
    )

    # 1. 单提供方畸形响应视为失败并回退到下一个提供方
    malformed_serper = _fake_response(json_data={"message": "quota exceeded"})
    good_tavily = _fake_response(
        json_data={
            "results": [
                {
                    "title": "Tavily Fallback",
                    "url": "https://example.com/t",
                    "content": "Recovered.",
                },
                {
                    "title": "Skip Missing URL",
                    "url": "",
                    "content": "Ignored.",
                },
            ]
        }
    )
    with (
        use_home_dir(tmp_path),
        patch.object(requests, "post", side_effect=[malformed_serper, good_tavily]),
    ):
        recovered = web_tools.web_search("fallback malformed", count=3)

    assert recovered["provider"] == "tavily"
    assert recovered["attempted_providers"] == ["serper", "tavily"]
    assert len(recovered["results"]) == 1

    # 2. 全部提供方畸形响应必须抛 ToolError，不得伪装成合法空列表
    malformed_tavily = _fake_response(json_data={"results": "not-a-list"})
    malformed_jina = _fake_response(json_data={"code": 500, "data": []})
    with (
        use_home_dir(tmp_path),
        patch.object(requests, "post", side_effect=[malformed_serper, malformed_tavily]),
        patch.object(requests, "get", return_value=malformed_jina),
    ):
        with pytest.raises(ToolError, match="Jina"):
            web_tools.web_search("all malformed")

    # 3. 合法空列表返回空 results，不抛 ToolError（即使后续回退失败也保留合法空结果语义）
    empty_serper = _fake_response(json_data={"organic": []})
    empty_tavily = _fake_response(json_data={"results": []})
    jina_503 = _fake_response(
        status_code=503,
        http_error=requests.exceptions.HTTPError(
            "503 Server Error",
            response=SimpleNamespace(status_code=503),
        ),
    )
    with (
        use_home_dir(tmp_path),
        patch.object(requests, "post", side_effect=[empty_serper, empty_tavily]),
        patch.object(requests, "get", return_value=jina_503),
    ):
        empty_res = web_tools.web_search("legit empty")

    assert empty_res == {
        "query": "legit empty",
        "provider": "auto",
        "results": [],
        "attempted_providers": ["serper", "tavily", "jina"],
    }


@pytest.mark.parametrize(
    ("provider", "method", "bad_payload"),
    [
        ("serper", "post", {"error_msg": "missing organic"}),
        ("bocha", "post", {"code": 401, "data": {"webPages": {"value": []}}}),
        ("bocha", "post", {"data": {"webPages": {}}}),
        ("bocha", "post", {"data": None}),
        ("bocha", "post", {"data": {"webPages": 1}}),
        ("jina", "get", []),
        ("tavily", "post", {"results": None}),
        ("deepseek", "post", {"results": None}),
        ("deepseek", "post", {"error_msg": "missing results"}),
        ("jina", "get", {"status": "no data key"}),
    ],
)
def test_web_search_explicit_provider_rejects_malformed_payload(
    tmp_path: Path,
    provider: str,
    method: str,
    bad_payload: dict[str, Any] | list[Any],
) -> None:
    (tmp_path / "tool_search.json").write_text(
        '{"serper_key": "k-s", "bocha_key": "k-b", "tavily_key": "k-t", "deepseek_key": "k-d", "jina_key": "k-j"}',
        encoding="utf-8",
    )
    with (
        use_home_dir(tmp_path),
        patch.object(requests, method, return_value=_fake_response(json_data=bad_payload)),
    ):
        with pytest.raises(ToolError):
            web_tools.web_search("check malformed", provider=provider)


def test_web_search_and_fetch_errors_never_leak_proxy_or_api_secrets(tmp_path: Path) -> None:
    proxy_secret: str = "proxy_secret_pw_999"
    token_secret: str = "upstream_token_888"
    body_secret: str = "raw_vendor_secret_777"

    (tmp_path / "tool_search.json").write_text(
        f'{{"serper_key": "k-s", "tavily_key": "k-t", '
        f'"proxy": "http://alice:{proxy_secret}@127.0.0.1:7890"}}',
        encoding="utf-8",
    )
    (tmp_path / "tool_web.json").write_text(
        f'{{"proxy": "http://alice:{proxy_secret}@127.0.0.1:7890"}}',
        encoding="utf-8",
    )

    proxy_exc = requests.exceptions.ProxyError(
        f"Cannot connect to proxy http://alice:{proxy_secret}@127.0.0.1:7890"
    )
    http_exc = requests.exceptions.HTTPError(
        f"401 Client Error for https://api.tavily.com/search?api_key={token_secret}: {body_secret}",
        response=SimpleNamespace(status_code=401, text=body_secret),
    )

    with use_home_dir(tmp_path):
        # 1. web_search 直接调用与 LocalTool.execute 两条路径均不泄露凭据
        with patch.object(requests, "post", side_effect=proxy_exc):
            with pytest.raises(ToolError) as direct_search_exc:
                web_tools.web_search("secret check", provider="serper")
            with pytest.raises(ToolError) as tool_search_exc:
                web_tools.web_search_tool.execute({"query": "secret check", "provider": "serper"})

        for exc_info in (direct_search_exc, tool_search_exc):
            msg: str = str(exc_info.value)
            tb: str = "".join(traceback.format_exception(exc_info.value))
            assert "ProxyError" in msg
            assert proxy_secret not in msg
            assert proxy_secret not in tb

        with patch.object(requests, "post", return_value=_fake_response(status_code=401, http_error=http_exc)):
            with pytest.raises(ToolError) as http_search_exc:
                web_tools.web_search("http check", provider="tavily")
            assert "HTTP 401" in str(http_search_exc.value)
            assert token_secret not in str(http_search_exc.value)
            assert body_secret not in str(http_search_exc.value)

        # 2. web_fetch 直接调用与 LocalTool.execute 两条路径均不泄露凭据
        with patch.object(requests, "get", side_effect=proxy_exc):
            with pytest.raises(ToolError) as direct_fetch_exc:
                web_tools.web_fetch("https://example.com/private")
            with pytest.raises(ToolError) as tool_fetch_exc:
                web_tools.web_fetch_tool.execute({"url": "https://example.com/private"})

        for exc_info in (direct_fetch_exc, tool_fetch_exc):
            msg = str(exc_info.value)
            tb = "".join(traceback.format_exception(exc_info.value))
            assert "ProxyError" in msg
            assert proxy_secret not in msg
            assert proxy_secret not in tb

        with patch.object(requests, "get", return_value=_fake_response(status_code=401, http_error=http_exc)):
            with pytest.raises(ToolError) as http_fetch_exc:
                web_tools.web_fetch("https://example.com/auth")
            tb = "".join(traceback.format_exception(http_fetch_exc.value))
            assert "HTTP 401" in str(http_fetch_exc.value)
            assert token_secret not in str(http_fetch_exc.value)
            assert body_secret not in str(http_fetch_exc.value)
            assert token_secret not in tb

        # 3. 非法入参校验
        with pytest.raises(ToolError, match="query"):
            web_tools.web_search("   ")
        with pytest.raises(ToolError, match="count"):
            web_tools.web_search("cursor", count=0)
        with pytest.raises(ToolError, match="不支持的 provider"):
            web_tools.web_search("cursor", provider="unknown")


def test_web_fetch_uses_jina_reader_proxy_and_validates_url(tmp_path: Path) -> None:
    (tmp_path / "tool_web.json").write_text(
        '{"proxy": "http://127.0.0.1:7890"}',
        encoding="utf-8",
    )
    fake_resp = _fake_response(text="# Example Page\n\nBody text.")

    with (
        use_home_dir(tmp_path),
        patch.object(requests, "get", return_value=fake_resp) as mocked_get,
    ):
        body: str = web_tools.web_fetch("https://example.com/doc")

    assert body == "# Example Page\n\nBody text."
    mocked_get.assert_called_once_with(
        "https://r.jina.ai/https://example.com/doc",
        timeout=30,
        proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"},
    )

    for bad_url in ("", "   ", "file:///etc/passwd", "example.com"):
        with pytest.raises(ToolError, match="http://"):
            web_tools.web_fetch(bad_url)

    with (
        use_home_dir(tmp_path),
        patch.object(requests, "get", side_effect=requests.exceptions.Timeout("read timed out")),
    ):
        with pytest.raises(ToolError, match="Timeout"):
            web_tools.web_fetch("https://example.com/slow")


@pytest.mark.parametrize("status", ["pending", "completed"])
def test_write_todos_rejects_duplicate_content_without_echoing_body(status: str) -> None:
    items = [{"content": "核对结果"}, {"content": " \ufeff核对结果 ", "status": status}]
    with pytest.raises(ToolError) as error:
        todo_tools.write_todos_tool.execute({"todos": items})
    assert str(error.value) == "第 2 条待办事项内容重复。"


def test_write_todos_preserves_case_and_allows_parallel_progress() -> None:
    first = todo_tools.TodoItem(content="  Plan  ", status="in_progress")
    second = todo_tools.TodoItem(content="plan", status="in_progress")
    rendered = todo_tools.write_todos([first, second])
    assert "共 2 项：已完成 0，进行中 2，待处理 0" in rendered
    assert rendered.endswith("1. [-] Plan\n2. [-] plan")
    assert first.content == "  Plan  "
    with pytest.raises(ToolError, match="第 1 条待办事项内容不能为空"):
        todo_tools.write_todos([todo_tools.TodoItem(content="\ufeff")])


def test_write_todos_stateless_declarative_validation() -> None:
    assert todo_tools.write_todos_tool.name == "write_todos"
    assert todo_tools.write_todos_tool.concurrency_safe is False
    for removed in ("init_todos", "update_todos", "read_todos", "get_todos", "_todo_store", "_todo_lock"):
        assert not hasattr(todo_tools, removed)

    schema = todo_tools.write_todos_tool.get_schema().parameters
    assert "$defs" not in schema
    assert schema["properties"]["todos"]["items"]["additionalProperties"] is False
    assert schema["properties"]["todos"]["items"]["properties"]["status"]["enum"] == [
        "pending",
        "in_progress",
        "completed",
    ]

    out = todo_tools.write_todos_tool.execute(
        {
            "todos": [
                {"content": "  分析需求  ", "status": "completed"},
                {"content": "修改源码", "status": "in_progress"},
                {"content": "执行回归"},
            ]
        }
    )
    assert isinstance(out, str)
    assert "共 3 项：已完成 1，进行中 1，待处理 1" in out
    assert "1. [x] 分析需求" in out
    assert "2. [-] 修改源码" in out
    assert "3. [ ] 执行回归" in out

    cleared = todo_tools.write_todos_tool.execute({"todos": []})
    assert cleared == "待办列表已清空。"

    with pytest.raises(ToolError, match="不能为空"):
        todo_tools.write_todos_tool.execute({"todos": [{"content": "   "}]})

    with pytest.raises(ToolError, match="status"):
        todo_tools.write_todos_tool.execute(
            {"todos": [{"content": "非法状态", "status": "done"}]}
        )

    with pytest.raises(ToolError, match="extra_field"):
        todo_tools.write_todos_tool.execute(
            {"todos": [{"content": "多余字段", "extra_field": 1}]}
        )

    # 确认单轮搜索仅读取一次配置快照
    with (
        patch.object(
            _search,
            "_get_setting",
            return_value={
                "serper_key": "k-s",
                "bocha_key": "",
                "tavily_key": "",
                "jina_key": "",
                "proxy": "",
            },
        ) as mocked_get_setting,
        patch.object(
            requests,
            "post",
            return_value=_fake_response(
                json_data={"organic": [{"title": "Once", "link": "https://example.com/1", "snippet": "ok"}]}
            ),
        ),
    ):
        web_tools.web_search("single config read")
    assert mocked_get_setting.call_count == 1


@pytest.mark.parametrize("provider", ["bocha", "tavily", "serper", "deepseek"])
def test_explicit_search_provider_missing_configuration_stops_before_request(tmp_path: Path, provider: str) -> None:
    with use_home_dir(tmp_path), pytest.raises(ToolError, match="未配置.*密钥"):
        web_tools.web_search("合成查询", provider=provider)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("payload", "provider", "method"),
    [
        ({"data": {"webPages": [None, {}, {"link": "https://one.invalid"}, {"url": "https://two.invalid"}]}},
         "bocha", "post"),
        ({"results": [None, {}, {"url": "https://one.invalid"}, {"url": "https://two.invalid"}]},
         "jina", "get"),
    ],
)
def test_search_skips_incomplete_records_before_applying_count(
    tmp_path: Path, payload: dict[str, Any], provider: str, method: str,
) -> None:
    (tmp_path / "tool_search.json").write_text('{"bocha_key":"test-only"}', encoding="utf-8")
    with use_home_dir(tmp_path), patch.object(requests, method, return_value=_fake_response(json_data=payload)):
        report = web_tools.web_search("合成查询", provider=provider, count=1)
    assert report["results"] == [
        {"title": "", "url": "https://one.invalid", "snippet": "", "rank": 1, "source": provider},
    ]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (requests.exceptions.Timeout("private"), "请求超时"),
        (requests.exceptions.SSLError("private"), "TLS 握手失败"),
        (requests.exceptions.ConnectionError("private"), "网络连接失败"),
        (requests.exceptions.HTTPError("private"), "HTTPError"),
        (requests.exceptions.TooManyRedirects("private"), "TooManyRedirects"),
    ],
)
def test_search_failures_report_category_without_exception_details(
    tmp_path: Path, error: Exception, reason: str,
) -> None:
    with use_home_dir(tmp_path), patch.object(requests, "get", side_effect=error):
        with pytest.raises(ToolError, match=reason) as failure:
            web_tools.web_search("合成查询", provider="jina")
    assert "private" not in str(failure.value)


def test_search_response_json_error_hides_private_details(tmp_path: Path) -> None:
    response = _fake_response(text="private body", json_error=ValueError("private error"))
    with use_home_dir(tmp_path), patch.object(requests, "get", return_value=response):
        with pytest.raises(ToolError, match="响应不是有效的 JSON") as failure:
            web_tools.web_search("合成查询", provider="jina")
    assert "private" not in str(failure.value)


def test_search_config_cache_respects_runtime_home_and_memory_overrides(tmp_path: Path) -> None:
    store = _search.LazyStringSetting("tool_search.json", {"proxy": "", "jina_key": ""})
    store.values["proxy"] = "in-memory"
    with patch.object(_search, "load_json", return_value={"proxy": "disk", "jina_key": None}) as load:
        snapshot = store.get()
        assert snapshot == {"proxy": "in-memory", "jina_key": ""}
        snapshot["proxy"] = "changed"
        assert store.get()["proxy"] == "in-memory"
        load.assert_called_once_with("tool_search.json")

    isolated = tmp_path / "tool_search.json"
    isolated.write_text('{"proxy": "isolated"}', encoding="utf-8")
    with use_home_dir(tmp_path):
        assert store.get()["proxy"] == "isolated"
        isolated.write_text('{"proxy": null}', encoding="utf-8")
        assert store.get()["proxy"] == ""
    assert store.get() == {"proxy": "in-memory", "jina_key": ""}


def test_deepseek_search_base_url_normalization_count_cap_and_summary_fallback(tmp_path: Path) -> None:
    assert _search.normalize_deepseek_base_url("") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("  https://api.deepseek.com/  ") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("https://api.deepseek.com/v1") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("https://api.deepseek.com/v1/tools/") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("https://api.deepseek.com/anthropic") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("https://api.deepseek.com/anthropic/v1") == "https://api.deepseek.com"
    assert _search.normalize_deepseek_base_url("https://proxy.example.com/ds/v1/") == "https://proxy.example.com/ds"

    (tmp_path / "tool_search.json").write_text(
        '{"deepseek_key": "  k-ds  ", "deepseek_base_url": "https://proxy.example.com/v1/"}',
        encoding="utf-8",
    )
    resp = _fake_response(
        json_data={
            "results": [
                {"title": "Skip Empty URL", "url": "", "snippet": "ignored"},
                {"title": "From Summary", "url": "https://example.com/1", "snippet": "", "summary": "Summary text."},
                {"title": "From Snippet", "url": "https://example.com/2", "snippet": "Snippet text.", "summary": "Alt"},
            ]
        }
    )

    with (
        use_home_dir(tmp_path),
        patch.object(requests, "post", return_value=resp) as mocked_post,
    ):
        result = web_tools.web_search("cme es specs", count=80, provider="deepseek")

    assert mocked_post.call_args.args[0] == "https://proxy.example.com/v1/tools/search"
    assert mocked_post.call_args.kwargs["headers"]["Authorization"] == "Bearer k-ds"
    assert mocked_post.call_args.kwargs["json"] == {
        "query": "cme es specs",
        "count": 50,
        "need_content": False,
    }
    assert mocked_post.call_args.kwargs["allow_redirects"] is False
    assert result["results"] == [
        {
            "title": "From Summary",
            "url": "https://example.com/1",
            "snippet": "Summary text.",
            "source": "deepseek",
            "rank": 1,
        },
        {
            "title": "From Snippet",
            "url": "https://example.com/2",
            "snippet": "Snippet text.",
            "source": "deepseek",
            "rank": 2,
        },
    ]


def test_web_search_auto_routing_deepseek_priority_fallback_and_error_redaction(tmp_path: Path) -> None:
    # 1. 同时配置 deepseek_key 与 jina_key 时优先尝试 deepseek
    home_ds = tmp_path / "ds_first"
    home_ds.mkdir()
    (home_ds / "tool_search.json").write_text(
        '{"deepseek_key": "k-ds", "jina_key": "k-jina"}',
        encoding="utf-8",
    )
    ds_ok = _fake_response(
        json_data={
            "results": [
                {"title": "DS Hit", "url": "https://example.com/ds", "snippet": "From DeepSeek."}
            ]
        }
    )
    with (
        use_home_dir(home_ds),
        patch.object(requests, "post", return_value=ds_ok) as mocked_post,
    ):
        res = web_tools.web_search("es futures", count=3)

    assert res["provider"] == "deepseek"
    assert res["attempted_providers"] == ["deepseek"]
    assert mocked_post.call_args.args[0] == "https://api.deepseek.com/v1/tools/search"

    # 2. deepseek 失败时自动回退至 jina，且显式指定 deepseek 出错不泄露密钥或正文
    secret_body = "deepseek_raw_secret_token_987"
    http_401 = requests.exceptions.HTTPError(
        f"401 Client Error: {secret_body}",
        response=SimpleNamespace(status_code=401, text=secret_body),
    )
    jina_ok = _fake_response(
        json_data={
            "code": 200,
            "data": [
                {"title": "Jina Fallback", "url": "https://example.com/jina", "description": "Recovered."}
            ],
        }
    )
    with (
        use_home_dir(home_ds),
        patch.object(requests, "post", return_value=_fake_response(status_code=401, http_error=http_401)),
        patch.object(requests, "get", return_value=jina_ok),
    ):
        recovered = web_tools.web_search("es futures", count=2)
    assert recovered["provider"] == "jina"
    assert recovered["attempted_providers"] == ["deepseek", "jina"]

    with (
        use_home_dir(home_ds),
        patch.object(requests, "post", return_value=_fake_response(status_code=401, http_error=http_401)),
    ):
        with pytest.raises(ToolError, match="HTTP 401") as exc_info:
            web_tools.web_search("es futures", provider="deepseek")
        assert secret_body not in str(exc_info.value)

    # 3. serper 与 deepseek 共存时 serper 优先于 deepseek
    home_serper = tmp_path / "serper_first"
    home_serper.mkdir()
    (home_serper / "tool_search.json").write_text(
        '{"serper_key": "k-s", "deepseek_key": "k-ds"}',
        encoding="utf-8",
    )
    serper_ok = _fake_response(
        json_data={
            "organic": [
                {"title": "Serper Hit", "link": "https://example.com/s", "snippet": "From Serper."}
            ]
        }
    )
    with (
        use_home_dir(home_serper),
        patch.object(requests, "post", return_value=serper_ok) as mocked_post,
    ):
        res_serper = web_tools.web_search("es futures", count=2)
    assert res_serper["provider"] == "serper"
    assert res_serper["attempted_providers"] == ["serper"]
    assert mocked_post.call_args.args[0] == "https://google.serper.dev/search"


def test_web_fetch_attaches_jina_key_from_tool_search_or_tool_web(tmp_path: Path) -> None:
    # 1. tool_web.json 未配 jina_key 时自动复用 tool_search.json 中的 jina_key
    (tmp_path / "tool_search.json").write_text('{"jina_key": "  k-from-search  "}', encoding="utf-8")
    (tmp_path / "tool_web.json").write_text('{"proxy": "http://127.0.0.1:7890"}', encoding="utf-8")
    fake_resp = _fake_response(text="# CME Specs")

    with (
        use_home_dir(tmp_path),
        patch.object(requests, "get", return_value=fake_resp) as mocked_get,
    ):
        assert web_tools.web_fetch("https://www.cmegroup.com/trading-hours") == "# CME Specs"

    mocked_get.assert_called_once_with(
        "https://r.jina.ai/https://www.cmegroup.com/trading-hours",
        timeout=30,
        proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"},
        headers={"Authorization": "Bearer k-from-search"},
    )

    # 2. tool_web.json 显式配置 jina_key 时优先于 tool_search.json
    (tmp_path / "tool_web.json").write_text('{"jina_key": "k-from-web", "proxy": ""}', encoding="utf-8")
    with (
        use_home_dir(tmp_path),
        patch.object(requests, "get", return_value=fake_resp) as mocked_get,
    ):
        assert web_tools.web_fetch("https://www.cmegroup.com/trading-hours") == "# CME Specs"

    mocked_get.assert_called_once_with(
        "https://r.jina.ai/https://www.cmegroup.com/trading-hours",
        timeout=30,
        proxies=None,
        headers={"Authorization": "Bearer k-from-web"},
    )


def test_web_fetch_deepseek_wire_contract_fallback_and_validation(tmp_path: Path) -> None:
    # 1. 复用 tool_search.json 中的 deepseek_key/base_url，同时使用 tool_web.json 独立代理
    home_shared = tmp_path / "shared"
    home_shared.mkdir()
    (home_shared / "tool_search.json").write_text(
        '{"deepseek_key": "  k-ds  ", "deepseek_base_url": "https://proxy.example.com/v1/", "jina_key": "k-jina"}',
        encoding="utf-8",
    )
    (home_shared / "tool_web.json").write_text(
        '{"proxy": "http://127.0.0.1:7890"}',
        encoding="utf-8",
    )
    ds_ok = _fake_response(json_data={"title": "Example", "content": "# Example\n\nBody from DeepSeek."})

    with (
        use_home_dir(home_shared),
        patch.object(requests, "post", return_value=ds_ok) as mocked_post,
    ):
        body = web_tools.web_fetch("https://example.com/doc")

    assert body == "# Example\n\nBody from DeepSeek."
    mocked_post.assert_called_once_with(
        "https://proxy.example.com/v1/tools/fetch",
        timeout=30,
        proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"},
        headers={
            "Authorization": "Bearer k-ds",
            "Content-Type": "application/json",
        },
        json={"url": "https://example.com/doc"},
        allow_redirects=False,
    )

    # 2. auto 模式下 DeepSeek 返回 404/空正文/重定向时自动回退至 Jina Reader
    http_404 = requests.exceptions.HTTPError(
        "404 Not Found",
        response=SimpleNamespace(status_code=404),
    )
    jina_ok = _fake_response(text="# Recovered via Jina")
    for failing_resp in (
        _fake_response(status_code=404, http_error=http_404),
        _fake_response(json_data={"content": "   "}),
        _fake_response(status_code=302, json_data={"content": "redirected"}),
    ):
        with (
            use_home_dir(home_shared),
            patch.object(requests, "post", return_value=failing_resp),
            patch.object(requests, "get", return_value=jina_ok) as mocked_get,
        ):
            assert web_tools.web_fetch("https://www.cmegroup.com/trading-hours") == "# Recovered via Jina"
        mocked_get.assert_called_once_with(
            "https://r.jina.ai/https://www.cmegroup.com/trading-hours",
            timeout=30,
            proxies={"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"},
            headers={"Authorization": "Bearer k-jina"},
        )

    # 3. 显式 provider="jina" 跳过 DeepSeek，不触发 POST 请求
    with (
        use_home_dir(home_shared),
        patch.object(requests, "get", return_value=jina_ok) as mocked_get,
    ):
        assert web_tools.web_fetch("https://www.cmegroup.com/trading-hours", provider="jina") == "# Recovered via Jina"
    mocked_get.assert_called_once()

    # 4. tool_web.json 显式覆盖 deepseek_key 时，不把独立密钥发往 tool_search.json 的自定义域名
    (home_shared / "tool_web.json").write_text('{"deepseek_key": "k-web-ds"}', encoding="utf-8")
    with (
        use_home_dir(home_shared),
        patch.object(requests, "post", return_value=ds_ok) as mocked_post,
    ):
        assert web_tools.web_fetch("https://example.com/isolated", provider="deepseek") == "# Example\n\nBody from DeepSeek."
    assert mocked_post.call_args.args[0] == "https://api.deepseek.com/v1/tools/fetch"
    assert mocked_post.call_args.kwargs["headers"]["Authorization"] == "Bearer k-web-ds"

    # 5. 显式 provider="deepseek" 的缺失密钥、3xx 重定向、畸形载荷、错误脱敏与非法 provider 校验
    empty_home = tmp_path / "empty_fetch"
    empty_home.mkdir()
    with use_home_dir(empty_home):
        with pytest.raises(ToolError, match="未配置.*密钥"):
            web_tools.web_fetch("https://example.com/no-key", provider="deepseek")
        with pytest.raises(ToolError, match="不支持的 provider"):
            web_tools.web_fetch("https://example.com/bad-provider", provider="unknown")
    assert not list(empty_home.iterdir())

    secret_body = "deepseek_fetch_secret_456"
    http_401 = requests.exceptions.HTTPError(
        f"401 Unauthorized: {secret_body}",
        response=SimpleNamespace(status_code=401, text=secret_body),
    )
    with use_home_dir(home_shared):
        with patch.object(requests, "post", return_value=_fake_response(status_code=302)):
            with pytest.raises(ToolError, match="拒绝重定向"):
                web_tools.web_fetch("https://example.com/redir", provider="deepseek")
        with patch.object(requests, "post", return_value=_fake_response(json_data=[])):
            with pytest.raises(ToolError, match="响应格式无效"):
                web_tools.web_fetch("https://example.com/bad-json", provider="deepseek")
        with patch.object(requests, "post", return_value=_fake_response(json_data={"content": ""})):
            with pytest.raises(ToolError, match="未返回有效正文"):
                web_tools.web_fetch("https://example.com/empty", provider="deepseek")
        with patch.object(requests, "post", return_value=_fake_response(status_code=401, http_error=http_401)):
            with pytest.raises(ToolError, match="HTTP 401") as fetch_exc:
                web_tools.web_fetch("https://example.com/unauth", provider="deepseek")
            assert secret_body not in str(fetch_exc.value)
        with patch.object(requests, "post", return_value=_fake_response(status_code=302)):
            with pytest.raises(ToolError, match="拒绝重定向"):
                web_tools.web_search("redirect check", provider="deepseek")

    # 6. tool_web.json 已提供当前显式 provider 所需密钥时，不触碰损坏的 tool_search.json；空白密钥在 auto 中跳过
    home_isolated = tmp_path / "isolated_web_only"
    home_isolated.mkdir()
    (home_isolated / "tool_search.json").write_text("{broken-json", encoding="utf-8")
    (home_isolated / "tool_web.json").write_text('{"deepseek_key": "k-web-only"}', encoding="utf-8")
    with (
        use_home_dir(home_isolated),
        patch.object(requests, "post", return_value=ds_ok),
    ):
        assert web_tools.web_fetch("https://example.com/web-only", provider="deepseek") == "# Example\n\nBody from DeepSeek."

    home_blank = tmp_path / "blank_search_key"
    home_blank.mkdir()
    (home_blank / "tool_search.json").write_text('{"deepseek_key": "   "}', encoding="utf-8")
    with use_home_dir(home_blank):
        assert _search.get_auto_providers("") == ["jina"]
