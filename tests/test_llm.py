import httpx
import pytest

from app import llm
from app.core.config import settings
from app.rag.types import Trace


class _Response:
    def __init__(self, status: int, body: dict, headers: dict | None = None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "boom",
                request=httpx.Request("POST", "https://x"),
                response=httpx.Response(self.status_code),
            )

    def json(self) -> dict:
        return self._body


def test_no_key_means_unavailable():
    with pytest.raises(llm.LLMUnavailableError):
        llm.GroqLLM().complete("s", "u", Trace())
    assert not llm.GroqLLM().available()


def test_success_counts_calls_and_tokens(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm.api_key.cache_clear()
    sent = {}

    def fake_post(url, headers, json, timeout):  # noqa: ANN001, ANN202, ARG001
        sent.update(json)
        return _Response(
            200, {"choices": [{"message": {"content": " hi "}}], "usage": {"total_tokens": 42}}
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    trace = Trace()
    assert llm.GroqLLM().complete("system", "user", trace) == "hi"
    assert trace.llm_calls == 1 and trace.llm_tokens == 42
    assert llm.GUARD in sent["messages"][0]["content"]
    assert sent["model"] == settings.GROQ_FAST_MODEL
    # Only gpt-oss models take reasoning_effort.
    assert ("reasoning_effort" in sent) == ("gpt-oss" in settings.GROQ_FAST_MODEL)
    llm.GroqLLM().complete("system", "user", trace, role="answer")
    assert sent["model"] == settings.GROQ_MODEL and sent["reasoning_effort"] == "low"
    llm.GroqLLM().complete("system", "user", trace, role="judge")
    assert sent["model"] == settings.GROQ_JUDGE_MODEL


def test_rate_limit_carries_retry_after(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm.api_key.cache_clear()
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Response(429, {}, {"retry-after": "12"}))
    with pytest.raises(llm.LLMRateLimitedError) as error:
        llm.GroqLLM().complete("s", "u", Trace())
    assert error.value.retry_after == 12
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Response(429, {}, {"retry-after": "soon"}))
    with pytest.raises(llm.LLMRateLimitedError) as error:
        llm.GroqLLM().complete("s", "u", Trace())
    assert error.value.retry_after == 30


def test_key_from_settings(monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("from-dotenv"))
    llm.api_key.cache_clear()
    assert llm.api_key() == "from-dotenv"


@pytest.mark.parametrize(
    "response",
    [
        _Response(429, {}),
        _Response(200, {"choices": []}),
        _Response(200, {"choices": [{"message": {"content": "  "}}]}),
    ],
)
def test_failures_are_unavailable(monkeypatch, response):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm.api_key.cache_clear()
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response)
    with pytest.raises(llm.LLMUnavailableError):
        llm.GroqLLM().complete("s", "u", Trace())


def test_daily_cap(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm.api_key.cache_clear()
    monkeypatch.setattr(settings, "DAILY_LLM_CALL_CAP", 0)
    with pytest.raises(llm.LLMUnavailableError, match="cap"):
        llm.GroqLLM().complete("s", "u", Trace())
    cap = llm.DailyCap()
    assert cap.take(1) and not cap.take(1)


def test_key_from_ssm(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY_PARAMETER", "/x/key")

    class FakeSSM:
        def get_parameter(self, Name, WithDecryption):  # noqa: ANN001, ANN202, N803
            assert Name == "/x/key" and WithDecryption
            return {"Parameter": {"Value": "from-ssm"}}

    monkeypatch.setattr("boto3.client", lambda service: FakeSSM())
    llm.api_key.cache_clear()
    assert llm.api_key() == "from-ssm"


def test_parse_json():
    assert llm.parse_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('here [{"q": 1}, {"q": 2}] done') == [{"q": 1}, {"q": 2}]
    with pytest.raises(ValueError):
        llm.parse_json("no json here")
