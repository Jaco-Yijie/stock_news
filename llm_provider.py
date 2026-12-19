from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from classifier import LLMValidationResult, parse_llm_validation


PROMPT_VERSION = "news-classification-reverse-v1"
RULE_VERSION = "structured-rules-v1"
# 分类校验只要一小段 JSON，8 秒足够；日报要生成整段中文，
# 输入约 1500 token、输出 200+ token，8 秒必然读超时，单独放宽。
DEFAULT_TIMEOUT = 8
DEFAULT_COMPLETE_TIMEOUT = 90
DIGEST_MAX_TOKENS = 600
# 日报是自然语言归纳，保留一点发散度；决策链路必须显式覆盖成 0。
DEFAULT_COMPLETE_TEMPERATURE = 0.3

# 传输层重试：单次 429 或读超时不应该让整个板块降级到规则兜底。
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.5
# 只重试瞬时故障。401/403（鉴权）与 400/404（请求本身错）重试无意义，
# 只会把一次失败拖成 N 倍延迟。
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
RETRYABLE_EXCEPTIONS = (
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


PROVIDER_DEFAULTS = {
    "doubao": {
        "api_key_env": "DOUBAO_API_KEY",
        "endpoint_env": "DOUBAO_ENDPOINT",
        "model_env": "DOUBAO_MODEL",
    },
    "deepseek": {
        "api_key_env": "DEEPSEEK_API_KEY",
        "endpoint_env": "DEEPSEEK_ENDPOINT",
        "model_env": "DEEPSEEK_MODEL",
    },
}


@dataclass(frozen=True)
class LLMCallRecord:
    """一次 ChatLLM 调用（含其内部全部传输层重试）的账本记录。"""

    model: str
    prompt_version: str
    operation: str          # complete / verify
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    attempts: int           # 传输层实际尝试次数
    retried: bool           # attempts > 1
    ok: bool
    error: str | None = None


class LLMCallRecorder:
    """按调用顺序收集 LLMCallRecord，供成本/延迟统计与评测读取。"""

    def __init__(self) -> None:
        self.records: list[LLMCallRecord] = []

    def record(self, record: LLMCallRecord) -> None:
        self.records.append(record)


@dataclass(frozen=True)
class LLMProviderConfig:
    provider: str
    api_key: str
    endpoint: str
    model: str
    timeout: int = DEFAULT_TIMEOUT
    complete_timeout: int = DEFAULT_COMPLETE_TIMEOUT
    prompt_version: str = PROMPT_VERSION
    rule_version: str = RULE_VERSION
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS


class ChatCompletionsLLMVerifier:
    def __init__(
        self,
        config: LLMProviderConfig,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
        recorder: LLMCallRecorder | None = None,
    ) -> None:
        self.provider = config.provider
        self.model = config.model
        self.recorder = recorder
        self.endpoint = config.endpoint
        self.prompt_version = config.prompt_version
        self.rule_version = config.rule_version
        self.timeout = config.timeout
        self.complete_timeout = config.complete_timeout
        self.max_attempts = max(1, config.max_attempts)
        # 负的等待时间会让 time.sleep 抛 ValueError，把真正的网络错误盖掉。
        self.backoff_seconds = max(0.0, config.backoff_seconds)
        self._api_key = config.api_key
        self.account_overdue = False
        self._post = post or requests.post
        self._sleep = sleep or time.sleep

    def verify(
        self,
        news_item: dict[str, Any],
        category: str,
        evidence: dict[str, Any],
    ) -> LLMValidationResult:
        system_prompt = _system_prompt()
        user_prompt = _user_prompt(news_item, category, evidence)
        if self.provider == "doubao" and "/responses" in self.endpoint.casefold():
            payload = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            data = self._post_json(payload, operation="verify")
            return parse_llm_validation(_extract_responses_content(data))

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": 0,
        }
        if self.provider != "doubao":
            payload["response_format"] = {"type": "json_object"}
        data = self._post_json(payload, operation="verify")
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        return parse_llm_validation(content)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> str:
        """通用文本生成（用于日报归纳、Agent 决策等场景，不强制 JSON 输出）。

        生成整段中文比分类校验慢一个数量级，用 complete_timeout 而不是
        verify 的短超时；同时限制输出长度，避免模型跑长拖垮页面。

        temperature 默认 None 表示沿用日报的发散度（DEFAULT_COMPLETE_TEMPERATURE）。
        决策链路必须显式传 0.0：Planner/ReAct/Critic 一旦有采样噪声，
        同一批候选两次运行结果就不同，对比实验与 bad case 回放全部失效。
        注意 0.0 是 falsy，判定必须用 `is None`。
        """
        effective = (
            DEFAULT_COMPLETE_TEMPERATURE if temperature is None else temperature
        )
        if self.provider == "doubao" and "/responses" in self.endpoint.casefold():
            payload: dict[str, Any] = {
                "model": self.model,
                "input": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_output_tokens": DIGEST_MAX_TOKENS,
            }
            # 该分支原先不带 temperature；只在调用方显式指定时才下发，
            # 避免给未声明的网关参数。
            if temperature is not None:
                payload["temperature"] = effective
            return _extract_responses_content(
                self._post_json(
                    payload, timeout=self.complete_timeout, operation="complete"
                )
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": effective,
            "max_tokens": DIGEST_MAX_TOKENS,
        }
        data = self._post_json(payload, timeout=self.complete_timeout, operation="complete")
        return (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )

    def _post_json(
        self,
        payload: dict[str, Any],
        timeout: int | None = None,
        operation: str = "complete",
    ) -> dict[str, Any]:
        """发送一次 JSON 请求，对瞬时故障做指数退避重试，并把调用记入 recorder。

        只重试超时、连接类异常与 429/5xx；鉴权和请求格式错误立刻抛出。
        成功与失败都记一条：失败调用同样消耗了端到端延迟，漏记会让延迟
        与重试率失真。
        """
        if self.account_overdue:
            raise RuntimeError("豆包账户欠费，本次运行已停止请求")
        request_timeout = self.timeout if timeout is None else timeout
        last_attempt = self.max_attempts
        started = time.monotonic()
        attempts = 0
        try:
            for attempt in range(1, last_attempt + 1):
                attempts = attempt
                is_last = attempt >= last_attempt
                try:
                    response = self._post(
                        self.endpoint,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=request_timeout,
                    )
                except RETRYABLE_EXCEPTIONS:
                    if is_last:
                        raise
                    self._sleep(self._backoff_delay(attempt))
                    continue

                status = getattr(response, "status_code", None)
                if status in RETRYABLE_STATUS and not is_last:
                    self._sleep(self._backoff_delay(attempt))
                    continue

                if self.provider == "doubao" and status == 403:
                    try:
                        body = response.json()
                    except ValueError:
                        body = None
                    error = body.get("error") if isinstance(body, dict) else None
                    if isinstance(error, dict) and error.get("code") == "AccountOverdueError":
                        self.account_overdue = True
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("LLM provider 返回内容必须是 JSON 对象")
                prompt_tokens, completion_tokens = _extract_usage(data)
                self._record(
                    operation=operation, started=started, attempts=attempts,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    ok=True, error=None,
                )
                return data
        except Exception as exc:
            self._record(
                operation=operation, started=started, attempts=attempts,
                prompt_tokens=0, completion_tokens=0, ok=False,
                error=type(exc).__name__,
            )
            raise

        # for 循环在最后一次尝试后必然 return 或 raise，此处不可达。
        raise RuntimeError("LLM 重试循环异常终止")  # pragma: no cover

    def _record(
        self,
        *,
        operation: str,
        started: float,
        attempts: int,
        prompt_tokens: int,
        completion_tokens: int,
        ok: bool,
        error: str | None,
    ) -> None:
        if self.recorder is None:
            return
        self.recorder.record(LLMCallRecord(
            model=self.model,
            prompt_version=self.prompt_version,
            operation=operation,
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempts=attempts,
            retried=attempts > 1,
            ok=ok,
            error=error,
        ))

    def _backoff_delay(self, attempt: int) -> float:
        """第 attempt 次失败后的等待时间：backoff * 2^(attempt-1)。"""
        return self.backoff_seconds * (2 ** (attempt - 1))


def load_llm_verifier_from_env() -> tuple[ChatCompletionsLLMVerifier | None, str | None]:
    provider = os.getenv("LLM_VERIFY_PROVIDER", "disabled").strip().casefold()
    if not provider or provider == "disabled":
        return None, "LLM 反向校验未启用：LLM_VERIFY_PROVIDER=disabled。"

    defaults = PROVIDER_DEFAULTS.get(provider)
    if defaults is None:
        return None, f"LLM 反向校验未启用：未知 provider「{provider}」。"

    api_key_env = defaults["api_key_env"]
    api_key = os.getenv(api_key_env, "").strip()
    if not api_key:
        return None, f"LLM 反向校验未启用：缺少环境变量 {api_key_env}。"

    endpoint_env = defaults["endpoint_env"]
    endpoint = os.getenv(endpoint_env, "").strip()
    if not endpoint:
        return None, f"LLM 反向校验未启用：缺少环境变量 {endpoint_env}。"

    model_env = defaults["model_env"]
    model = os.getenv(model_env, "").strip()
    if not model:
        return None, f"LLM 反向校验未启用：缺少环境变量 {model_env}。"

    timeout = _env_int("LLM_VERIFY_TIMEOUT", DEFAULT_TIMEOUT)
    complete_timeout = _env_int("LLM_COMPLETE_TIMEOUT", DEFAULT_COMPLETE_TIMEOUT)
    max_attempts = _env_int("LLM_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS)
    backoff_seconds = _env_float("LLM_RETRY_BACKOFF", DEFAULT_BACKOFF_SECONDS)
    config = LLMProviderConfig(
        provider=provider,
        api_key=api_key,
        endpoint=endpoint,
        model=model,
        timeout=timeout,
        complete_timeout=complete_timeout,
        max_attempts=max_attempts,
        backoff_seconds=backoff_seconds,
    )
    return ChatCompletionsLLMVerifier(config, recorder=LLMCallRecorder()), None


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _clean_text(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _extract_responses_content(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    output = data.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for content_item in content:
                if not isinstance(content_item, dict):
                    continue
                text = content_item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        if parts:
            return "".join(parts)

    return ""


def _extract_usage(data: dict[str, Any]) -> tuple[int, int]:
    """兼容 chat completions（prompt/completion）与 responses（input/output）两种 usage。"""
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    prompt = usage.get("prompt_tokens")
    if prompt is None:
        prompt = usage.get("input_tokens", 0)
    completion = usage.get("completion_tokens")
    if completion is None:
        completion = usage.get("output_tokens", 0)
    return _as_token_count(prompt), _as_token_count(completion)


def _as_token_count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _system_prompt() -> str:
    return (
        "你是新闻分类反向校验器。只判断新闻是否真的属于给定分类，"
        "不要创造新分类。你必须只输出 JSON，不要输出解释文本。"
    )


def _user_prompt(
    news_item: dict[str, Any],
    category: str,
    evidence: dict[str, Any],
) -> str:
    prompt_payload = {
        "task": "判断这条新闻是否真的属于给定分类，而不是被泛词误匹配。",
        "outputSchema": {
            "shouldKeep": True,
            "category": "string",
            "confidence": 0.0,
            "reason": "string",
        },
        "rules": [
            "只能确认保留或反向否决。",
            "如果不属于给定分类，shouldKeep=false。",
            "不要输出 JSON 以外的任何文本。",
        ],
        "negativeExamples": [
            {"title": "中美元首会谈结束", "category": "美联储/利率", "shouldKeep": False},
            {"title": "印度卢比兑美元跌破", "category": "美联储/利率", "shouldKeep": False},
            {"title": "公司发布 Pro 版本", "category": "Vision Pro", "shouldKeep": False},
            {"title": "海马汽车连续亏损", "category": "苹果产业链", "shouldKeep": False},
        ],
        "category": category,
        "news": {
            "title": _clean_text(news_item.get("标题") or news_item.get("title"), 200),
            "summary": _clean_text(news_item.get("摘要") or news_item.get("summary"), 300),
            "content": _clean_text(news_item.get("新闻内容") or news_item.get("content"), 500),
            "link": _clean_text(news_item.get("原文链接") or news_item.get("link"), 300),
        },
        "evidence": evidence,
    }
    return json.dumps(prompt_payload, ensure_ascii=False)
