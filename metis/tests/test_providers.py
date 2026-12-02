import asyncio
import json

import httpx
import pytest

from metis import providers


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    async def nosleep(_):
        return None

    monkeypatch.setattr(providers, "_sleep", nosleep)


def use(monkeypatch, handler):
    monkeypatch.setattr(providers, "_transport", httpx.MockTransport(handler))


def test_anthropic_request_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-test")
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["headers"] = req.headers
        seen["url"] = str(req.url)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "hi"}], "stop_reason": "max_tokens",
                                         "usage": {"input_tokens": 5, "output_tokens": 7}})

    use(monkeypatch, handler)
    r = run(providers.call_model("anthropic/claude-haiku-5-5", "SYS", "USER", 123))
    b = seen["body"]
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert b["system"] == "SYS" and b["max_tokens"] == 123 and "temperature" not in b
    assert b["model"] == "claude-haiku-5-5"
    assert seen["headers"]["x-api-key"] == "k-test" and seen["headers"]["anthropic-version"] == "2023-06-01"
    assert (r.text, r.stop, r.input_tokens, r.output_tokens) == ("hi", "max_tokens", 5, 7)


def test_retries_on_429(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})

    use(monkeypatch, handler)
    r = run(providers.call_model("anthropic/m", "s", "u", 10))
    assert r.text == "ok" and len(calls) == 3 and r.input_tokens is None


def test_429_waits_as_long_as_the_provider_asks_then_stops(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    waits = []

    async def sleep(s):
        waits.append(s)

    use(monkeypatch, lambda req: httpx.Response(429, json={}, headers={"retry-after": "7"}))
    monkeypatch.setattr(providers, "_sleep", sleep)
    with pytest.raises(providers.ProviderError, match="--concurrency"):
        run(providers.call_model("anthropic/m", "s", "u", 10))
    assert len(waits) == providers.RATE_LIMIT_ATTEMPTS - 1 and all(7 <= w <= 8 for w in waits)


def test_429_wait_is_capped_and_ignores_bad_headers():
    for header, lo, hi in (("100000", 60, 61), ("nan", 2, 3), ("-5", 2, 3), ("soon", 2, 3)):
        w = providers._rate_limit_wait(httpx.Response(429, headers={"retry-after": header}), 0)
        assert lo <= w <= hi, header


def test_gives_up_after_three(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(503, json={})

    use(monkeypatch, handler)
    with pytest.raises(providers.ProviderError):
        run(providers.call_model("anthropic/m", "s", "u", 10))
    assert len(calls) == 3


def test_missing_key_names_env_var(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(providers.ProviderError, match="OPENAI_API_KEY"):
        run(providers.call_model("openai/gpt-5", "s", "u", 10))


def test_openai_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "yo"}, "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": 2, "completion_tokens": 3}})

    use(monkeypatch, handler)
    r = run(providers.call_model("openai/gpt-5", "S", "U", 50))
    b = seen["body"]
    assert b["max_completion_tokens"] == 50 and "temperature" not in b and "max_tokens" not in b
    assert b["messages"][0] == {"role": "system", "content": "S"}
    assert r.stop == "max_tokens" and r.input_tokens == 2 and seen["auth"] == "Bearer k"


def test_azure_and_compatible(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://x.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "ak")
    urls = []

    def handler(req):
        urls.append((str(req.url), req.headers.get("api-key"), json.loads(req.content)["model"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]})

    use(monkeypatch, handler)
    run(providers.call_model("azure/dep1", "s", "u", 5))
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:11434/v1/")
    run(providers.call_model("openai-compatible/llama3", "s", "u", 5))
    assert urls[0] == ("https://x.openai.azure.com/openai/v1/chat/completions", "ak", "dep1")
    assert urls[1][0] == "http://localhost:11434/v1/chat/completions" and urls[1][2] == "llama3"


def test_bedrock_without_boto3(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "boto3":
            raise ImportError
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(providers.ProviderError, match=r"thinkerwave-metis\[bedrock\]"):
        run(providers.call_model("bedrock/x.y", "s", "u", 5))


def test_unknown_prefix():
    with pytest.raises(providers.ProviderError):
        run(providers.call_model("mystery/x", "s", "u", 5))


def test_non_retryable_4xx_not_retried(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    use(monkeypatch, handler)
    with pytest.raises(providers.ProviderError, match="400"):
        run(providers.call_model("anthropic/m", "s", "u", 10))
    assert len(calls) == 1


def test_transport_error_is_retried(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) < 2:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})

    use(monkeypatch, handler)
    assert run(providers.call_model("anthropic/m", "s", "u", 10)).text == "ok" and len(calls) == 2


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors_do_not_echo_body(monkeypatch, status):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    use(monkeypatch, lambda req: httpx.Response(status, text="invalid key sk-LEAKED"))
    with pytest.raises(providers.ProviderError) as e:
        run(providers.call_model("anthropic/m", "s", "u", 10))
    assert "LEAKED" not in str(e.value) and "API key env var" in str(e.value) and str(status) in str(e.value)


def test_200_with_bad_json_is_provider_error(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    use(monkeypatch, lambda req: httpx.Response(200, text="<html>"))
    with pytest.raises(providers.ProviderError, match="valid JSON"):
        run(providers.call_model("anthropic/m", "s", "u", 10))



@pytest.mark.parametrize("model", ["openai-compatible/https://evil.example/v1|llama3",
                                   "openai-compatible/http://x|m", "openai-compatible/a|b"])
def test_compatible_model_with_a_url_is_rejected_and_sends_nothing(monkeypatch, model):
    sent = []
    use(monkeypatch, lambda req: sent.append(req) or httpx.Response(200, json={}))
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "user-secret")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1/v1")
    with pytest.raises(providers.ProviderError, match="OPENAI_COMPATIBLE_BASE_URL"):
        run(providers.call_model(model, "s", "u", 5))
    assert sent == []
    from metis.config import AgentConfig
    with pytest.raises(ValueError, match="contains a URL"):
        AgentConfig(task="classify support tickets into a priority", model=model)


@pytest.mark.real_preflight
def test_compatible_needs_base_url_env_and_prices_by_model_name(monkeypatch):
    from metis.errors import UsageError
    from metis.prices import PRICES, cost_usd

    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    with pytest.raises(UsageError, match="OPENAI_COMPATIBLE_BASE_URL"):
        providers.check_provider_env("openai-compatible/qwen3-235b")
    with pytest.raises(providers.ProviderError, match="OPENAI_COMPATIBLE_BASE_URL"):
        run(providers.call_model("openai-compatible/qwen3-235b", "s", "u", 5))
    reply = providers.ModelReply("x", "end_turn", 1_000_000, 0, "openai-compatible/qwen3-235b")
    assert cost_usd(reply, PRICES) == PRICES["qwen3-235b"][0]


def test_prices_match_the_paper():
    """Verified list prices (paper, Appendix: Prices). 0.1.0 to 0.1.2 had Haiku 5.5 ten times too high."""
    from metis.prices import PRICES

    assert PRICES["claude-haiku-5-5"] == (0.10, 0.50) and PRICES["claude-opus-5-5"] == (4.0, 20.0)
    assert PRICES["qwen3-235b"] == (0.36, 1.80) and PRICES["deepseek-v3.2"] == (0.74, 2.22)
