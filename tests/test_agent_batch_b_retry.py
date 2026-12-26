from collections.abc import Callable, Generator, Iterable
from datetime import UTC, datetime
from pathlib import Path
import ssl
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import requests

from vnag.agent import COMPACTION_PROMPT
from vnag.retry import (
    MAX_RETRY_DELAY_SECONDS,
    MAX_TRANSIENT_RETRIES,
    compute_retry_delay,
    is_context_overflow_error,
    is_transient_error,
    parse_retry_after,
)
from vnag.constant import DeltaEvent, FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, ToolCall, Usage
from vnag.tools.subagent_tools import FATAL_WARNING_CODES, SubagentContext, collect_child_stream, use_subagent_context

type StreamSource = Iterable[Delta] | Callable[[Request], Iterable[Delta]]


class _FakeHttpError(RuntimeError):
    """可配置状态码、载荷与响应头的轻量 SDK 异常测试桩。"""

    def __init__(
        self,
        message: str = "api error",
        *,
        status_code: int | None = None,
        code: str | int | None = None,
        body: dict[str, Any] | str | None = None,
        headers: dict[str, Any] | None = None,
        response: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.body = body
        self.headers = headers
        self.response = response


class _ScriptedGateway(BaseGateway):
    default_name: str = "Scripted"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        streams: list[StreamSource | BaseException] | None = None,
        *,
        static_models: dict[str, ModelInfo] | None = None,
    ) -> None:
        self.gateway_name: str = self.default_name
        self._streams: list[StreamSource | BaseException] = list(streams or [])
        self._static_models: dict[str, ModelInfo] = dict(static_models or {})
        self.requests: list[Request] = []
        self._lock: threading.Lock = threading.Lock()

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def invoke(self, request: Request) -> Response:
        return Response(id="inv", content="ok", usage=Usage(), finish_reason=FinishReason.STOP)

    def stream(self, request: Request) -> Generator[Delta]:
        with self._lock:
            self.requests.append(request.model_copy(deep=True))
            if not self._streams:
                raise AssertionError("测试剧本已耗尽")
            item: StreamSource | BaseException = self._streams.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            yield from item(request)
        else:
            yield from item

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        info: ModelInfo | None = self._static_models.get(model_id)
        return info.model_copy(deep=True) if info is not None else None

    def list_models(self) -> list[ModelInfo]:
        return list(self._static_models.values())

    def write_log(self, text: str) -> None:
        return


def _stop(text: str, *, rid: str = "r-stop", usage: Usage | None = None) -> list[Delta]:
    return [Delta(id=rid, content=text, usage=usage, finish_reason=FinishReason.STOP)]


def _transient_error(status_code: int = 503, *, retry_after: str = "0", msg: str = "service unavailable") -> _FakeHttpError:
    return _FakeHttpError(
        msg,
        status_code=status_code,
        response=SimpleNamespace(status_code=status_code, headers={"Retry-After": retry_after}),
    )


def test_is_transient_error_classification_matrix() -> None:
    # 1. 可重试 HTTP 状态码（408/429/5xx 含 529）及 Bedrock/Gemini 异常载荷
    for status in (408, 429, 500, 502, 503, 504, 529):
        assert is_transient_error(_FakeHttpError(f"HTTP {status}", status_code=status))
    assert is_transient_error(
        _FakeHttpError("throttled", response={"ResponseMetadata": {"HTTPStatusCode": 429}})
    )
    assert is_transient_error(_FakeHttpError("gemini unavailable", code=503))
    assert is_transient_error(_FakeHttpError("Rate limit exceeded: tokens per minute", status_code=429))
    # 提及升级 billing plan 的普通限流 429 不得误判为永久余额耗尽
    assert is_transient_error(
        _FakeHttpError("Rate limit exceeded (RPM). Visit your billing plan to upgrade.", status_code=429)
    )

    # 2. 典型网络/连接/超时异常与 httpx/requests/SDK 异常类
    for exc in (
        TimeoutError("read timed out"),
        ConnectionError("connection aborted"),
        ConnectionResetError("reset by peer"),
        httpx.ConnectTimeout("connect timeout"),
        httpx.ReadTimeout("read timeout"),
        httpx.ConnectError("connect failed"),
        httpx.RemoteProtocolError("peer closed connection"),
        requests.exceptions.ConnectionError("connection reset"),
        requests.exceptions.ReadTimeout("read timeout"),
    ):
        assert is_transient_error(exc)

    class APIConnectionError(Exception):
        pass

    class OverloadedError(Exception):
        pass

    assert is_transient_error(APIConnectionError("connection dropped"))
    assert is_transient_error(OverloadedError("server overloaded"))

    wrapped = RuntimeError("gateway wrapper")
    wrapped.__cause__ = TimeoutError("upstream timeout")
    assert is_transient_error(wrapped)

    # 3. 明确排除：普通 4xx 业务/鉴权/参数错误与冲突状态码链
    for status in (400, 401, 402, 403, 404, 422):
        assert not is_transient_error(_FakeHttpError(f"HTTP {status}", status_code=status))
    assert not is_transient_error(_FakeHttpError("gemini bad request", code=400))

    conflicting = _FakeHttpError("outer 500", status_code=500)
    conflicting.__context__ = _FakeHttpError("inner 401", status_code=401)
    assert not is_transient_error(conflicting)

    # 4. 明确排除：TLS/证书错误（含 httpx 文本、requests.SSLError 与 __cause__/__context__ 双分支）
    assert not is_transient_error(ssl.SSLError("tls handshake failed"))
    assert not is_transient_error(ssl.SSLCertVerificationError("certificate verify failed"))
    assert not is_transient_error(requests.exceptions.SSLError("requests ssl failure"))
    assert not is_transient_error(httpx.ConnectError("[SSL: WRONG_VERSION_NUMBER] wrong version number"))
    assert not is_transient_error(httpx.ConnectError("TLS handshake failed"))
    assert not is_transient_error(httpx.ConnectError("SSL: CERTIFICATE_VERIFY_FAILED"))

    tls_wrapped = httpx.ConnectError("connect error")
    tls_wrapped.__cause__ = ssl.SSLCertVerificationError("certificate verify failed")
    assert not is_transient_error(tls_wrapped)

    dual_branch = RuntimeError("outer")
    dual_branch.__cause__ = TimeoutError("timeout")
    dual_branch.__context__ = ssl.SSLError("cert mismatch")
    assert not is_transient_error(dual_branch)

    # 5. 明确排除：余额/配额耗尽（含已缓存 HTTP 响应体 JSON 与 429）
    for quota_exc in (
        _FakeHttpError("You exceeded your current quota, please check your plan and billing details.", status_code=429, code="insufficient_quota"),
        _FakeHttpError("rate limit", status_code=429, body={"error": {"code": "insufficient_quota"}}),
        _FakeHttpError("Your credit balance is too low to access the API.", status_code=429),
        _FakeHttpError("Insufficient Balance", status_code=429),
        _FakeHttpError("billing_hard_limit_reached", status_code=429),
        _FakeHttpError("monthly quota exhausted", status_code=429),
        _FakeHttpError("quota", status_code=429, code="quota_exhausted"),
    ):
        assert not is_transient_error(quota_exc)

    # httpx.HTTPStatusError 与 requests.HTTPError 的已缓存 JSON 响应体含 insufficient_quota -> 排除
    httpx_req = httpx.Request("POST", "https://api.example.com/v1/chat")
    httpx_resp_quota = httpx.Response(429, json={"error": {"code": "insufficient_quota"}}, request=httpx_req)
    assert not is_transient_error(httpx.HTTPStatusError("429", request=httpx_req, response=httpx_resp_quota))

    req_resp_quota = requests.Response()
    req_resp_quota.status_code = 429
    req_resp_quota._content = b'{"error":{"code":"insufficient_quota"}}'
    req_resp_quota.__dict__["_content_consumed"] = True
    assert not is_transient_error(requests.HTTPError("429", response=req_resp_quota))

    # 未读取流式 httpx.Response 绝不触发 ResponseNotRead
    class _UnreadStream(httpx.SyncByteStream):
        def __iter__(self) -> Generator[bytes]:
            raise AssertionError("不应主动读取未消费流")
            yield b""

    httpx_unread = httpx.Response(503, stream=_UnreadStream(), request=httpx_req)
    assert is_transient_error(httpx.HTTPStatusError("503", request=httpx_req, response=httpx_unread))

    # 6. 明确排除：上下文溢出（含 500 及 429 携带显式 context_length_exceeded 错误码）与普通非网络异常
    assert not is_transient_error(_FakeHttpError("context_length_exceeded", status_code=400))
    assert not is_transient_error(_FakeHttpError("This model's maximum context length is 128000 tokens", status_code=500))
    overflow_429 = _FakeHttpError("Error code: 429", status_code=429, code="context_length_exceeded")
    assert not is_context_overflow_error(overflow_429)
    assert not is_transient_error(overflow_429)
    assert not is_transient_error(RuntimeError("generic runtime error"))
    assert not is_transient_error(ValueError("bad value"))
    assert not is_transient_error(KeyboardInterrupt())


def test_real_sdk_in_stream_transient_errors() -> None:
    import openai

    # OpenAI APIError 流内 rate_limit_exceeded（无 status_code）
    oai_err = openai.APIError(
        "rate limit",
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        body={"code": "rate_limit_exceeded", "message": "slow down"},
    )
    assert is_transient_error(oai_err)

    # Anthropic HTTP 200 流内 overloaded_error
    anthropic = pytest.importorskip("anthropic")
    anth_200 = anthropic.APIStatusError(
        "overloaded",
        response=httpx.Response(200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")),
        body={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    assert is_transient_error(anth_200)
    anth_200_invalid = anthropic.APIStatusError(
        "invalid",
        response=httpx.Response(200, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")),
        body={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}},
    )
    assert not is_transient_error(anth_200_invalid)

    # Bedrock EventStreamError（throttlingException / internalServerException / serviceUnavailableException）
    botocore_exc = pytest.importorskip("botocore.exceptions")
    for err_code in ("throttlingException", "internalServerException", "serviceUnavailableException"):
        ev_err = botocore_exc.EventStreamError({"Error": {"Code": err_code, "Message": "retry"}}, "ConverseStream")
        assert is_transient_error(ev_err)
    ev_bad = botocore_exc.EventStreamError({"Error": {"Code": "validationException", "Message": "bad"}}, "ConverseStream")
    assert not is_transient_error(ev_bad)

    # Gemini ClientError(429) / ServerError(503) 底层 HttpResponse 默认 status_code=200
    genai_errors = pytest.importorskip("google.genai.errors")
    genai_client = pytest.importorskip("google.genai._api_client")
    g_429 = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "rate limit"}},
        genai_client.HttpResponse(headers={}),
    )
    g_503 = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "unavailable"}},
        genai_client.HttpResponse(headers={}),
    )
    g_400 = genai_errors.ClientError(
        400,
        {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad arg"}},
        genai_client.HttpResponse(headers={}),
    )
    assert is_transient_error(g_429)
    assert is_transient_error(g_503)
    assert not is_transient_error(g_400)


def test_parse_retry_after_and_compute_retry_delay_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. 秒数（整数、小数、0、大小写不敏感、Bedrock HTTPHeaders、异常链透传）
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "3"}))) == 3.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"retry-after": "1.5"}))) == 1.5
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"RETRY-AFTER": "0"}))) == 0.0
    assert parse_retry_after(_FakeHttpError(headers={"Retry-After": "4"})) == 4.0
    assert parse_retry_after(_FakeHttpError(response={"ResponseMetadata": {"HTTPHeaders": {"retry-after": "7"}}})) == 7.0

    outer = RuntimeError("outer")
    outer.__cause__ = _FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "2.5"}))
    assert parse_retry_after(outer) == 2.5

    # 2. HTTP-date（冻结时钟，零时区/locale 脆弱性，覆盖 IMF-fixdate / RFC850 / asctime / 过去 / 超上限）
    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "_FrozenDateTime":
            return cls(2026, 12, 25, 7, 0, 0, tzinfo=UTC if tz is not None else None)

    monkeypatch.setattr("vnag.retry.datetime", _FrozenDateTime)

    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "Fri, 25 Dec 2026 07:00:15 GMT"}))) == 15.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "Friday, 25-Dec-26 07:00:12 GMT"}))) == 12.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "Fri Dec 25 07:00:10 2026"}))) == 10.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "Fri, 25 Dec 2026 07:05:00 GMT"}))) == MAX_RETRY_DELAY_SECONDS
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "Fri, 25 Dec 2026 06:59:00 GMT"}))) == 0.0

    # 3. 上限封顶（默认 60s、自定义 <= 60s 生效、超过 60s 仍受 60s 硬上限约束）
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "120"}))) == 60.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "45"})), max_delay=10.0) == 10.0
    assert parse_retry_after(_FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "90"})), max_delay=90.0) == 60.0

    # 4. 非法值（含非标准数字写法 1_0 / +4 / 1e1）忽略并回退指数退避；超大 attempt 不触发 OverflowError
    for invalid in ("-5", "+4", "1_0", "1e1", "nan", "inf", "-inf", "not-a-date", "", "   ", True):
        bad_exc = _FakeHttpError(response=SimpleNamespace(headers={"Retry-After": invalid}))
        assert parse_retry_after(bad_exc) is None

    monkeypatch.setattr("vnag.retry.random.random", lambda: 0.5)  # factor = 0.75 + 0.25 = 1.0
    fallback_exc = _FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "invalid"}))
    assert compute_retry_delay(1, fallback_exc) == 1.0
    assert compute_retry_delay(2, fallback_exc) == 2.0
    assert compute_retry_delay(10, fallback_exc) == MAX_RETRY_DELAY_SECONDS
    assert compute_retry_delay(1025, fallback_exc) == MAX_RETRY_DELAY_SECONDS
    assert compute_retry_delay(1, _FakeHttpError(response=SimpleNamespace(headers={"Retry-After": "4.2"}))) == 4.2


def test_pre_first_delta_two_transient_failures_then_success_clean_history_and_invoke(
    tmp_path: Path,
) -> None:
    assert MAX_TRANSIENT_RETRIES == 2
    assert "llm_retry" not in FATAL_WARNING_CODES

    gw = _ScriptedGateway(
        streams=[
            _transient_error(429, retry_after="0", msg="rate limited"),
            _transient_error(503, retry_after="0", msg="backend overloaded"),
            _stop("重试后完整回复", rid="real-resp-1", usage=Usage(input_tokens=120, output_tokens=30)),
            _transient_error(502, retry_after="0", msg="bad gateway"),
            _transient_error(408, retry_after="0", msg="request timeout"),
            _stop("invoke恢复成功", rid="real-resp-2", usage=Usage(input_tokens=80, output_tokens=20)),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="瞬态重试", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")

    try:
        deltas: list[Delta] = list(agent.stream("测试流式重试"))
        warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING]
        assert len(warnings) == 2
        assert [w["code"] for w in warnings] == ["llm_retry", "llm_retry"]
        assert [w["attempt"] for w in warnings] == [1, 2]
        assert all(w["max_retries"] == 2 and w["delay"] == 0.0 and w["message"] for w in warnings)
        assert "".join(d.content or "" for d in deltas) == "重试后完整回复"
        assert len(gw.requests) == 3
        assert [(m.role, m.content) for m in agent.session.messages] == [
            (Role.SYSTEM, "系统"),
            (Role.USER, "测试流式重试"),
            (Role.ASSISTANT, "重试后完整回复"),
        ]
        assert agent.session.messages[-1].usage == Usage(input_tokens=120, output_tokens=30)
        assert agent.current_step is None
        assert agent._busy_lock.locked() is False

        resp: Response = agent.invoke("测试invoke重试")
        assert resp.finish_reason == FinishReason.STOP
        assert resp.id == "real-resp-2"
        assert resp.content == "invoke恢复成功"
        assert resp.usage == Usage(input_tokens=80, output_tokens=20)
        assert len(gw.requests) == 6
        assert len(agent.session.messages) == 5
    finally:
        agent.close()


def test_exceeding_max_transient_retries_raises_original_and_releases_lock(
    tmp_path: Path,
) -> None:
    third_error = _transient_error(529, retry_after="0", msg="still overloaded #3")
    gw = _ScriptedGateway(
        streams=[
            _transient_error(503, retry_after="0", msg="fail #1"),
            _transient_error(503, retry_after="0", msg="fail #2"),
            third_error,
            _stop("后续恢复成功", rid="after-fail"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="超限抛出", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")

    try:
        collected: list[Delta] = []
        with pytest.raises(_FakeHttpError) as exc_info:
            for delta in agent.stream("三次全失败"):
                collected.append(delta)

        assert exc_info.value is third_error
        assert len(gw.requests) == 3
        assert [d.payload["code"] for d in collected if d.event == DeltaEvent.WARNING] == ["llm_retry", "llm_retry"]
        assert [(m.role, m.content) for m in agent.session.messages] == [
            (Role.SYSTEM, "系统"),
            (Role.USER, "三次全失败"),
        ]
        assert agent.current_step is None
        assert agent._busy_lock.locked() is False
        assert agent.invoke("再次提问").content == "后续恢复成功"
    finally:
        agent.close()


def test_post_first_delta_and_tracer_errors_never_retry_and_preserve_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mid_stream_error = ConnectionResetError("connection reset mid-stream")

    def _partial_text_then_fail(_req: Request) -> Generator[Delta]:
        yield Delta(id="mid-1", content="已产出前半段")
        raise mid_stream_error

    def _partial_thinking_then_fail(_req: Request) -> Generator[Delta]:
        yield Delta(id="mid-2", thinking="思考片段")
        raise TimeoutError("mid-thinking timeout")

    gw = _ScriptedGateway(
        streams=[
            _partial_text_then_fail,
            _partial_thinking_then_fail,
            _stop("正常首帧但追踪器报错", rid="tracer-1"),
            _stop("不应发起请求", rid="never"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="首帧后不重试", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")

    try:
        # 1. 首帧正文后抛瞬态异常 -> 0 次重试且保留正文
        emitted: list[Delta] = []
        with pytest.raises(ConnectionResetError) as exc_info:
            for delta in agent.stream("中途断流"):
                emitted.append(delta)
        assert exc_info.value is mid_stream_error
        assert len(gw.requests) == 1
        assert not any(d.event == DeltaEvent.WARNING for d in emitted)
        assert agent.session.messages[-1].role == Role.ASSISTANT
        assert agent.session.messages[-1].content == "已产出前半段"
        assert agent._busy_lock.locked() is False

        # 2. 首帧仅含 thinking 后抛瞬态异常 -> 0 次重试且保留思考
        with pytest.raises(TimeoutError):
            list(agent.stream("思考中途断流"))
        assert len(gw.requests) == 2
        assert agent.session.messages[-1].thinking == "思考片段"
        assert agent._busy_lock.locked() is False

        # 3. 本地 tracer.on_llm_delta 在首帧抛 ConnectionError -> 绝不误当作模型故障重试
        orig_on_delta = agent.tracer.on_llm_delta

        def _boom_delta(_delta: Delta) -> None:
            raise ConnectionError("local log sink failed")

        monkeypatch.setattr(agent.tracer, "on_llm_delta", _boom_delta)
        with pytest.raises(ConnectionError, match="local log sink failed"):
            list(agent.stream("追踪器异常"))
        assert len(gw.requests) == 3
        assert agent._busy_lock.locked() is False
        monkeypatch.setattr(agent.tracer, "on_llm_delta", orig_on_delta)

        # 4. tracer.on_llm_start 内触发 abort_stream() -> 绝不发起网关请求
        monkeypatch.setattr(agent.tracer, "on_llm_start", lambda _req: agent.abort_stream())
        assert list(agent.stream("启动前中止")) == []
        assert len(gw.requests) == 3
        assert agent._busy_lock.locked() is False
    finally:
        agent.close()


def test_retry_wait_cancellation_ends_turn_without_draining_steers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    def cancel_during_wait(_signal: threading.Event, delay: float) -> bool:
        # 等待结果本身就足以终止本轮，即使共享信号尚未置位。
        waits.append(delay)
        return delay > 0

    gw = _ScriptedGateway([_transient_error(retry_after="2")])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="退避", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")
    monkeypatch.setattr(agent, "_wait_retry_delay", cancel_during_wait)
    try:
        stream = agent.stream("任务")
        warning = next(stream)
        assert warning.event == DeltaEvent.WARNING and warning.payload["code"] == "llm_retry"
        assert agent.steer("等待中转向")
        assert list(stream) == []
        assert waits == [0.0, 2.0]
        assert len(gw.requests) == 1
        assert [m.content for m in agent.messages] == ["系统", "任务"]
        assert agent.pending_steers == 0 and not agent._busy_lock.locked()
    finally:
        engine.close()


@pytest.mark.parametrize("interrupt", ["close", "throw"])
def test_interrupted_step_closes_gateway_before_saving_partial_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str,
) -> None:
    events: list[str] = []

    def reply(_request: Request) -> Generator[Delta]:
        try:
            yield Delta(id="partial", content="片段", thinking="思考")
            pytest.fail("中断后不应继续消费网关流")
        finally:
            events.append("close")

    gw = _ScriptedGateway([reply])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="中断", prompt="系统", tools=[]), save=True)
    agent.set_model("mock")
    save_session = agent.save_session

    def save() -> None:
        save_session()
        events.append(agent.messages[-1].content)

    monkeypatch.setattr(agent, "save_session", save)
    try:
        stream = agent.stream("任务")
        assert next(stream).content == "片段"
        assert events == ["任务"]
        if interrupt == "close":
            stream.close()
        else:
            error = TimeoutError("consumer")
            with pytest.raises(TimeoutError) as caught:
                stream.throw(error)
            assert caught.value is error
        assert events == ["任务", "close", "片段"]
        assert len(gw.requests) == 1
        assert agent.current_step is None and not agent._busy_lock.locked()
        assert [m.content for m in agent.messages] == ["系统", "任务", "片段"]
        assert agent.messages[-1].thinking == "思考"
    finally:
        engine.close()


def test_exhausted_tracer_reports_pending_steer_on_outer_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gw = _ScriptedGateway([[Delta(id="1", content="前"), Delta(id="1", content="后")]])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="追踪", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")
    labels = iter(["第一帧"])

    def trace(_delta: Delta) -> None:
        next(labels)

    monkeypatch.setattr(agent.tracer, "on_llm_delta", trace)
    try:
        stream = agent.stream("任务")
        assert next(stream).content == "前"
        assert agent.steer("尚未注入")
        with pytest.raises(RuntimeError, match="generator raised StopIteration") as caught:
            next(stream)
        assert isinstance(caught.value.__cause__, StopIteration)
        assert caught.value.__notes__ == ["本轮因异常终止，已丢弃 1 条尚未注入的轮中转向消息"]
        assert [m.content for m in agent.messages] == ["系统", "任务", "前后"]
        assert agent.pending_steers == 0 and not agent._busy_lock.locked()
    finally:
        engine.close()


def test_error_frame_takes_priority_over_later_stop_and_tool_calls(tmp_path: Path) -> None:
    gw = _ScriptedGateway([[
        Delta(id="error", event=DeltaEvent.ERROR, content="部分正文"),
        Delta(id="error", tool_calls=[ToolCall(id="1", name="unused", arguments={})], finish_reason=FinishReason.STOP),
    ]])
    engine = AgentEngine(gw, home_dir=tmp_path)
    agent = engine.create_agent(Profile(name="错误帧", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")
    try:
        frames = list(agent.stream("任务"))
        assert len(frames) == 2 and frames[0].event == DeltaEvent.ERROR
        assert frames[1].finish_reason == FinishReason.STOP
        assert len(gw.requests) == 1
        assert [m.content for m in agent.messages] == ["系统", "任务", "部分正文"]
        assert not agent.messages[-1].tool_calls
    finally:
        engine.close()


def test_backoff_wait_cancelled_by_abort_stream_close_and_parent_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vnag.agent as agent_mod

    # 1. 独立线程进入 30s 退避等待后由 abort_stream() 立即唤醒，不发第二次请求
    gw = _ScriptedGateway(
        streams=[
            _transient_error(503, retry_after="30", msg="long backoff"),
            _stop("绝不应发起第二次请求", rid="never"),
        ]
    )
    engine = AgentEngine(gw, home_dir=tmp_path / "home1")
    engine.init()
    agent = engine.create_agent(Profile(name="退避取消", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")

    entered_wait = threading.Event()
    got_warning = threading.Event()
    deltas: list[Delta] = []
    errors: list[BaseException] = []

    class _BarrierEvent(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            if timeout is not None and timeout >= 20.0:
                entered_wait.set()
            return super().wait(timeout)

    try:
        monkeypatch.setattr(agent_mod, "threading", SimpleNamespace(Event=_BarrierEvent, Lock=threading.Lock))

        def _worker() -> None:
            try:
                for delta in agent.stream("退避期间中止"):
                    deltas.append(delta)
                    if delta.event == DeltaEvent.WARNING and delta.payload.get("code") == "llm_retry":
                        got_warning.set()
            except BaseException as exc:  # pragma: no cover - 防御性断言
                errors.append(exc)

        worker = threading.Thread(target=_worker)
        worker.start()
        assert got_warning.wait(timeout=5.0)
        assert entered_wait.wait(timeout=5.0)
        agent.abort_stream()
        worker.join(timeout=5.0)

        assert not worker.is_alive()
        assert errors == []
        assert len(gw.requests) == 1
        assert [d.payload["code"] for d in deltas if d.event == DeltaEvent.WARNING] == ["llm_retry"]
        assert [(m.role, m.content) for m in agent.session.messages] == [
            (Role.SYSTEM, "系统"),
            (Role.USER, "退避期间中止"),
        ]
        assert agent.current_step is None
        assert agent._busy_lock.locked() is False
    finally:
        agent.close()

    # 2. 消费 WARNING 时立即 abort_stream() 或 generator.close() -> 零等待、零后续请求、锁释放
    monkeypatch.undo()
    gw2 = _ScriptedGateway(
        streams=[
            _transient_error(503, retry_after="30", msg="warn abort"),
            _transient_error(503, retry_after="30", msg="warn close"),
        ]
    )
    eng2 = AgentEngine(gw2, home_dir=tmp_path / "home2")
    eng2.init()
    ag2 = eng2.create_agent(Profile(name="告警即停", prompt="系统", tools=[]), save=False)
    ag2.set_model("mock")
    try:
        for delta in ag2.stream("收到告警即中止"):
            if delta.event == DeltaEvent.WARNING and delta.payload.get("code") == "llm_retry":
                ag2.abort_stream()
        assert len(gw2.requests) == 1
        assert ag2._busy_lock.locked() is False

        gen = ag2.stream("收到告警即关闭生成器")
        first = next(gen)
        assert first.event == DeltaEvent.WARNING and first.payload.get("code") == "llm_retry"
        gen.close()
        assert len(gw2.requests) == 2
        assert ag2._busy_lock.locked() is False
    finally:
        ag2.close()

    # 3. 子代理退避等待期间父会话中止 -> 立即感知退出，绝不发起第二次网关请求
    gw3 = _ScriptedGateway(
        streams=[
            _transient_error(503, retry_after="30", msg="subagent backoff"),
            _stop("父取消后绝不应调用", rid="never"),
        ]
    )
    eng3 = AgentEngine(gw3, home_dir=tmp_path / "home3")
    eng3.init()
    child_profile = Profile(name="子代理", prompt="系统", tools=[])
    child = eng3.create_agent(child_profile, save=False)
    child.set_model("mock")

    parent_cancelled = threading.Event()
    sub_entered_wait = threading.Event()
    sub_result: list[Any] = []
    orig_wait_retry = child._wait_retry_delay

    def _spy_wait(turn_cancel: threading.Event, delay: float) -> bool:
        if delay >= 20.0:
            sub_entered_wait.set()
        return orig_wait_retry(turn_cancel, delay)

    monkeypatch.setattr(child, "_wait_retry_delay", _spy_wait)
    parent_ctx = SubagentContext(
        engine=eng3,
        parent_profile=child_profile,
        parent_gateway_name="",
        parent_model="mock",
        aborted_check=parent_cancelled.is_set,
    )

    try:
        def _run_child() -> None:
            with use_subagent_context(parent_ctx):
                sub_result.append(collect_child_stream(child, "子任务", aborted_check=parent_cancelled.is_set))

        t = threading.Thread(target=_run_child)
        t.start()
        assert sub_entered_wait.wait(timeout=5.0)
        parent_cancelled.set()
        t.join(timeout=5.0)

        assert not t.is_alive()
        assert len(gw3.requests) == 1
        assert len(sub_result) == 1 and sub_result[0].content == ""
        assert child.aborted is True
        assert child._busy_lock.locked() is False
    finally:
        child.close()


def test_context_overflow_takes_priority_and_counters_are_independent_of_transient_retries(
    tmp_path: Path,
) -> None:
    overflow_500 = _FakeHttpError("This model's maximum context length is 4000 tokens", status_code=500)
    assert is_context_overflow_error(overflow_500)
    assert not is_transient_error(overflow_500)

    main_calls: int = 0
    summary_calls: int = 0

    def _router(req: Request) -> list[Delta]:
        nonlocal main_calls, summary_calls
        if req.messages and COMPACTION_PROMPT in req.messages[-1].content:
            summary_calls += 1
            return _stop("压缩后摘要", rid=f"sum-{summary_calls}")

        main_calls += 1
        if main_calls == 1:
            raise _transient_error(503, retry_after="0", msg="transient #1")
        if main_calls == 2:
            raise overflow_500
        if main_calls == 3:
            raise _transient_error(429, retry_after="0", msg="transient #2")
        return _stop("混排重试与溢出自愈全部成功", rid="ok-final", usage=Usage(input_tokens=200, output_tokens=25))

    gw = _ScriptedGateway(streams=[_router] * 8)
    engine = AgentEngine(gw, home_dir=tmp_path / "home")
    engine.init()
    agent = engine.create_agent(Profile(name="溢出优先与计数独立", prompt="系统", tools=[]), save=False)
    agent.set_model("mock")
    agent.session.messages.extend([
        Message(role=Role.USER, content="旧问 " + ("甲" * 200)),
        Message(role=Role.ASSISTANT, content="旧答 " + ("乙" * 200)),
    ])

    try:
        deltas: list[Delta] = list(agent.stream("新请求"))
        retry_warnings = [d.payload for d in deltas if d.event == DeltaEvent.WARNING and d.payload.get("code") == "llm_retry"]
        assert len(retry_warnings) == 2
        assert [w["attempt"] for w in retry_warnings] == [1, 2]
        assert summary_calls == 1
        assert main_calls == 4
        assert agent.session.summary == "压缩后摘要"
        assert "".join(d.content or "" for d in deltas) == "混排重试与溢出自愈全部成功"
    finally:
        agent.close()

    # 溢出自愈仅允许 1 次，第 2 次仍溢出绝不能落入普通瞬态重试
    second_overflow = _FakeHttpError("This model's maximum context length is 4000 tokens", status_code=500)
    gw2_main: int = 0

    def _double_overflow_router(req: Request) -> list[Delta]:
        nonlocal gw2_main
        if req.messages and COMPACTION_PROMPT in req.messages[-1].content:
            return _stop("一次摘要", rid="sum-once")
        gw2_main += 1
        if gw2_main == 1:
            raise overflow_500
        raise second_overflow

    gw2 = _ScriptedGateway(streams=[_double_overflow_router] * 5)
    eng2 = AgentEngine(gw2, home_dir=tmp_path / "home2")
    eng2.init()
    ag2 = eng2.create_agent(Profile(name="二次溢出不重试", prompt="系统", tools=[]), save=False)
    ag2.set_model("mock")
    ag2.session.messages.extend([
        Message(role=Role.USER, content="旧问"),
        Message(role=Role.ASSISTANT, content="旧答"),
    ])

    try:
        seen_deltas: list[Delta] = []
        with pytest.raises(_FakeHttpError) as exc_info:
            for delta in ag2.stream("两次溢出"):
                seen_deltas.append(delta)

        assert exc_info.value is second_overflow
        assert gw2_main == 2
        assert not any(d.event == DeltaEvent.WARNING and d.payload.get("code") == "llm_retry" for d in seen_deltas)
        assert ag2._busy_lock.locked() is False
    finally:
        ag2.close()
