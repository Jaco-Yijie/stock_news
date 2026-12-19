"""llm_provider 传输层与采样参数测试。

覆盖两个已确认的缺陷：
1. complete() 硬编码 temperature=0.3，导致 ReAct 决策循环不可复现；
2. _post_json 无重试，单次 429/超时即让整个板块降级到规则兜底。
全部使用 fake post / fake sleep，不触网。
"""
from __future__ import annotations

from typing import Any

import pytest
import requests

import llm_provider
from llm_provider import ChatCompletionsLLMVerifier, LLMProviderConfig


class FakeResponse:
    """可控状态码的假响应；不设 status_code 时视为成功，兼容无状态码的既有假对象。"""

    def __init__(self, content: Any = "", status_code: int | None = 200) -> None:
        self._content = content
        if status_code is not None:
            self.status_code = status_code

    def raise_for_status(self) -> None:
        status = getattr(self, "status_code", 200)
        if status >= 400:
            raise requests.exceptions.HTTPError(f"{status} 错误", response=self)

    def json(self) -> dict[str, Any]:
        if isinstance(self._content, dict):
            return self._content
        return {"choices": [{"message": {"content": self._content}}]}


def _verifier(
    script: list[Any],
    recorder: Any = None,
    **overrides: Any,
) -> tuple[ChatCompletionsLLMVerifier, list[dict], list[float]]:
    """script 元素可以是 FakeResponse、要抛出的异常，或 callable。"""
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []
    queue = list(script)

    def fake_post(url: str, **kwargs: Any) -> FakeResponse:
        calls.append({"url": url, "payload": kwargs["json"], "timeout": kwargs["timeout"]})
        item = queue.pop(0) if queue else FakeResponse("ok")
        if isinstance(item, Exception):
            raise item
        return item

    config_kwargs = dict(
        provider="deepseek",
        api_key="test-secret",
        endpoint="https://example.com/v1/chat/completions",
        model="test-model",
    )
    config_kwargs.update(overrides)
    verifier = ChatCompletionsLLMVerifier(
        LLMProviderConfig(**config_kwargs), post=fake_post, sleep=sleeps.append,
        recorder=recorder,
    )
    return verifier, calls, sleeps


# ---------- temperature：日报保持可发散，决策链路必须确定性 ----------

def test_complete_defaults_to_digest_temperature() -> None:
    """不传 temperature 时保持既有日报行为（0.3），不能顺手改动日报链路。"""
    verifier, calls, _ = _verifier([FakeResponse("归纳结果")])

    assert verifier.complete("系统", "用户") == "归纳结果"
    assert calls[0]["payload"]["temperature"] == llm_provider.DEFAULT_COMPLETE_TEMPERATURE


def test_complete_accepts_explicit_zero_temperature() -> None:
    """决策循环要求 temperature=0，否则同批候选两次运行结果不同。"""
    verifier, calls, _ = _verifier([FakeResponse("决策")])

    verifier.complete("系统", "用户", temperature=0.0)

    assert calls[0]["payload"]["temperature"] == 0.0


def test_complete_temperature_applies_to_doubao_responses_payload() -> None:
    """doubao /responses 分支同样要接受 temperature，不能只在 chat 分支生效。"""
    verifier, calls, _ = _verifier(
        [FakeResponse({"output_text": "结果"})],
        provider="doubao",
        endpoint="https://example.com/api/v3/responses",
    )

    verifier.complete("系统", "用户", temperature=0.0)

    assert calls[0]["payload"]["temperature"] == 0.0
    assert "input" in calls[0]["payload"]


def test_complete_zero_temperature_is_not_dropped_when_falsy() -> None:
    """0.0 是 falsy，不能写成 `if temperature:` 而把 0 吞掉回落到默认值。"""
    verifier, calls, _ = _verifier([FakeResponse("x")])

    verifier.complete("系统", "用户", temperature=0.0)

    assert "temperature" in calls[0]["payload"]
    assert calls[0]["payload"]["temperature"] == 0.0


# ---------- 重试：瞬时故障自愈，永久故障快速失败 ----------

def test_retries_on_503_then_succeeds() -> None:
    verifier, calls, _ = _verifier([
        FakeResponse("", status_code=503),
        FakeResponse("恢复后的结果"),
    ])

    assert verifier.complete("系统", "用户") == "恢复后的结果"
    assert len(calls) == 2


def test_retries_on_429_rate_limit() -> None:
    verifier, calls, _ = _verifier([
        FakeResponse("", status_code=429),
        FakeResponse("ok"),
    ])

    assert verifier.complete("系统", "用户") == "ok"
    assert len(calls) == 2


def test_retries_on_timeout_then_succeeds() -> None:
    verifier, calls, _ = _verifier([
        requests.exceptions.ReadTimeout("读超时"),
        FakeResponse("ok"),
    ])

    assert verifier.complete("系统", "用户") == "ok"
    assert len(calls) == 2


def test_retries_on_connection_error_then_succeeds() -> None:
    verifier, calls, _ = _verifier([
        requests.exceptions.ConnectionError("连接被重置"),
        FakeResponse("ok"),
    ])

    assert verifier.complete("系统", "用户") == "ok"
    assert len(calls) == 2


def test_does_not_retry_on_401_unauthorized() -> None:
    """认证失败重试只会白白放大延迟，必须立刻失败。"""
    verifier, calls, sleeps = _verifier([FakeResponse("", status_code=401)] * 4)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1
    assert sleeps == []


def test_does_not_retry_on_400_bad_request() -> None:
    verifier, calls, sleeps = _verifier([FakeResponse("", status_code=400)] * 4)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1
    assert sleeps == []


def test_does_not_retry_on_403() -> None:
    verifier, calls, _ = _verifier([FakeResponse("", status_code=403)] * 4)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1


def test_raises_http_error_after_retry_exhausted() -> None:
    verifier, calls, _ = _verifier([FakeResponse("", status_code=500)] * 6)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == llm_provider.DEFAULT_MAX_ATTEMPTS


def test_raises_timeout_after_retry_exhausted() -> None:
    verifier, calls, _ = _verifier([requests.exceptions.ConnectTimeout("连不上")] * 6)

    with pytest.raises(requests.exceptions.ConnectTimeout):
        verifier.complete("系统", "用户")

    assert len(calls) == llm_provider.DEFAULT_MAX_ATTEMPTS


def test_backoff_is_exponential_between_attempts() -> None:
    verifier, _, sleeps = _verifier([FakeResponse("", status_code=502)] * 6)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    base = llm_provider.DEFAULT_BACKOFF_SECONDS
    assert sleeps == [base, base * 2]


def test_max_attempts_is_configurable() -> None:
    verifier, calls, sleeps = _verifier([FakeResponse("", status_code=503)] * 6, max_attempts=1)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("attempts", [0, -1, -5])
def test_non_positive_max_attempts_is_clamped_to_one(attempts: int) -> None:
    """配置成 0 或负数时至少要发一次请求，不能变成"永远不调用"。"""
    verifier, calls, _ = _verifier([FakeResponse("", status_code=503)] * 6, max_attempts=attempts)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1


def test_negative_backoff_is_clamped_to_zero() -> None:
    """time.sleep(负数) 会抛 ValueError 盖掉真实的网络错误，必须夹到 0。"""
    verifier, calls, sleeps = _verifier([FakeResponse("", status_code=503)] * 6, backoff_seconds=-1.0)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 3
    assert sleeps == [0.0, 0.0]


def test_verify_also_retries_transient_failures() -> None:
    """verify 走同一条传输，分类复核也不该被一次抖动打断。"""
    verifier, calls, _ = _verifier([
        FakeResponse("", status_code=503),
        FakeResponse(
            '{"shouldKeep": true, "category": "半导体芯片", '
            '"confidence": 0.9, "reason": "相关"}'
        ),
    ])

    result = verifier.verify(
        {"标题": "某公司扩产芯片产能"},
        "半导体芯片",
        {"matchedKeywords": ["芯片"]},
    )

    assert result.should_keep is True
    assert len(calls) == 2


def test_both_branch_passes_timeout_through_on_retry() -> None:
    """重试时不能丢掉 timeout，否则日报会回落到 requests 的无限等待默认值。"""
    verifier, calls, _ = _verifier([
        FakeResponse("", status_code=503),
        FakeResponse("ok"),
    ], timeout=7, complete_timeout=42)

    verifier.complete("系统", "用户")

    assert [c["timeout"] for c in calls] == [42, 42]


# ---------- env 装配 ----------

def test_env_configures_retry_attempts_and_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_VERIFY_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_ENDPOINT", "https://example.com/v1/chat/completions")
    monkeypatch.setenv("DEEPSEEK_MODEL", "m")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("LLM_RETRY_BACKOFF", "0.1")

    verifier, _ = llm_provider.load_llm_verifier_from_env()

    assert verifier is not None
    assert verifier.max_attempts == 5
    assert verifier.backoff_seconds == pytest.approx(0.1)


@pytest.mark.parametrize("value", ["0", "-3", "abc", ""])
def test_invalid_attempt_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LLM_VERIFY_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_ENDPOINT", "https://example.com/v1/chat/completions")
    monkeypatch.setenv("DEEPSEEK_MODEL", "m")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", value)

    verifier, _ = llm_provider.load_llm_verifier_from_env()

    assert verifier is not None
    assert verifier.max_attempts == llm_provider.DEFAULT_MAX_ATTEMPTS


# ---------- Phase 0 埋点：usage / 耗时 / 重试 ----------

def _chat_with_usage(content: str, prompt: int, completion: int) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def test_recorder_captures_usage_model_version_latency_and_retry_flag() -> None:
    """每次 LLM 调用都要留下 model / prompt_version / 耗时 / usage / 是否重试。"""
    recorder = llm_provider.LLMCallRecorder()
    verifier, _, _ = _verifier(
        [FakeResponse(_chat_with_usage("ok", 120, 45))], recorder=recorder
    )

    assert verifier.complete("系统", "用户") == "ok"

    assert len(recorder.records) == 1
    record = recorder.records[0]
    assert record.model == "test-model"
    assert record.prompt_version == llm_provider.PROMPT_VERSION
    assert record.operation == "complete"
    assert record.prompt_tokens == 120
    assert record.completion_tokens == 45
    assert record.attempts == 1
    assert record.retried is False
    assert record.ok is True
    assert record.latency_ms >= 0


def test_recorder_marks_retried_call_and_keeps_successful_usage() -> None:
    """503 后重试成功：一次调用只记一条，attempts=2、retried=True，usage 取成功响应。"""
    recorder = llm_provider.LLMCallRecorder()
    verifier, calls, _ = _verifier([
        FakeResponse("", status_code=503),
        FakeResponse(_chat_with_usage("ok", 10, 5)),
    ], recorder=recorder)

    assert verifier.complete("系统", "用户") == "ok"

    assert len(calls) == 2
    assert len(recorder.records) == 1
    record = recorder.records[0]
    assert record.attempts == 2
    assert record.retried is True
    assert record.prompt_tokens == 10
    assert record.completion_tokens == 5
    assert record.ok is True


def test_recorder_records_permanent_failure_without_tokens() -> None:
    """永久失败也要留痕（耗时 + 尝试次数），否则重试率与失败率都会失真。"""
    recorder = llm_provider.LLMCallRecorder()
    verifier, calls, _ = _verifier([FakeResponse("", status_code=401)], recorder=recorder)

    with pytest.raises(requests.exceptions.HTTPError):
        verifier.complete("系统", "用户")

    assert len(calls) == 1
    assert len(recorder.records) == 1
    record = recorder.records[0]
    assert record.ok is False
    assert record.error == "HTTPError"
    assert record.attempts == 1
    assert record.retried is False
    assert record.prompt_tokens == 0 and record.completion_tokens == 0
    assert record.latency_ms >= 0


def test_recorder_reads_responses_api_usage() -> None:
    """doubao /responses 分支的 usage 字段叫 input_tokens / output_tokens。"""
    recorder = llm_provider.LLMCallRecorder()
    verifier, _, _ = _verifier(
        [FakeResponse({
            "output_text": "结果",
            "usage": {"input_tokens": 30, "output_tokens": 12},
        })],
        recorder=recorder,
        provider="doubao",
        endpoint="https://example.com/api/v3/responses",
    )

    verifier.complete("系统", "用户", temperature=0.0)

    record = recorder.records[0]
    assert record.prompt_tokens == 30
    assert record.completion_tokens == 12


def test_recorder_records_verify_calls_with_operation() -> None:
    recorder = llm_provider.LLMCallRecorder()
    verifier, _, _ = _verifier(
        [FakeResponse(_chat_with_usage(
            '{"shouldKeep": true, "category": "半导体芯片", "confidence": 0.9, "reason": "相关"}',
            80, 20,
        ))],
        recorder=recorder,
    )

    verifier.verify({"标题": "某公司扩产芯片产能"}, "半导体芯片", {"matchedKeywords": ["芯片"]})

    record = recorder.records[0]
    assert record.operation == "verify"
    assert record.prompt_tokens == 80
    assert record.completion_tokens == 20


def test_env_loaded_verifier_attaches_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """从环境装配的 verifier 必须默认带 recorder，否则线上埋点永远为空。"""
    monkeypatch.setenv("LLM_VERIFY_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_ENDPOINT", "https://example.com/v1/chat/completions")
    monkeypatch.setenv("DEEPSEEK_MODEL", "m")

    verifier, _ = llm_provider.load_llm_verifier_from_env()

    assert verifier is not None
    assert isinstance(verifier.recorder, llm_provider.LLMCallRecorder)
    assert verifier.recorder.records == []


def test_recorder_tolerates_missing_usage() -> None:
    recorder = llm_provider.LLMCallRecorder()
    verifier, _, _ = _verifier([FakeResponse("ok")], recorder=recorder)

    assert verifier.complete("系统", "用户") == "ok"

    record = recorder.records[0]
    assert record.prompt_tokens == 0 and record.completion_tokens == 0
    assert record.ok is True


@pytest.mark.parametrize("code", ["AccountOverdueError", "PermissionDenied"])
def test_doubao_blocks_followup_requests_only_for_overdue_accounts(code):
    verifier, calls, _ = _verifier(
        [FakeResponse({"error": {"code": code}}, status_code=403)], provider="doubao"
    )
    with pytest.raises(requests.HTTPError):
        verifier.complete("系统", "用户")
    if code == "AccountOverdueError":
        with pytest.raises(RuntimeError, match="欠费"):
            verifier.complete("系统", "用户")
        assert len(calls) == 1
    else:
        assert verifier.complete("系统", "用户") == "ok"
        assert len(calls) == 2
