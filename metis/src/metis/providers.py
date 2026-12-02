"""Thin httpx model adapters. Keys come only from environment variables and are never logged."""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass

import httpx

_transport: httpx.AsyncBaseTransport | None = None  # tests inject a MockTransport
_sleep = asyncio.sleep  # tests patch this
ATTEMPTS = 3
# A rate limit (429) is the provider saying "slow down", not a failure: wait as long as it asks and try more times.
RATE_LIMIT_ATTEMPTS = 8
RATE_LIMIT_MAX_WAIT = 60.0
TIMEOUT = 300.0


class ProviderError(Exception):
    pass


# The environment variables each provider needs before the first call. Bedrock is checked for boto3 only:
# its credentials can come from profiles or instance roles, which cannot be checked without a call.
PROVIDER_ENV: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "azure": ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"),
    "bedrock": (),
    "openai-compatible": ("OPENAI_COMPATIBLE_BASE_URL",),
}


def url_in_model_problem(model: str) -> str | None:
    """A model string must never carry a URL: a cloned agent.yaml could then send your key to any server."""
    if "://" in model or "|" in model:
        return (f"model {model!r} contains a URL. For an OpenAI-compatible server write "
                "openai-compatible/<model> and set OPENAI_COMPATIBLE_BASE_URL in your environment")
    return None


def check_provider_env(model: str) -> None:
    """Pre-flight for ``provider/model``: the provider is known and its env vars are set. No network call.

    Raises UsageError (exit 2) naming the missing variable, so nothing is spent on a run that cannot work."""
    from metis.errors import UsageError

    problem = url_in_model_problem(model or "")
    if problem:
        raise UsageError(problem)
    prefix, _, rest = (model or "").partition("/")
    if not rest:
        raise UsageError(f"model {model!r} needs a provider prefix such as anthropic/, openai/, azure/, bedrock/")
    if prefix not in PROVIDER_ENV:
        raise UsageError(f"unknown provider prefix {prefix!r} in model {model!r}")
    for name in PROVIDER_ENV[prefix]:
        if not os.environ.get(name):
            raise UsageError(f"environment variable {name} is not set (needed for {model}); nothing was run")
    if prefix == "bedrock":
        try:
            import boto3  # noqa: F401
        except ImportError:
            raise UsageError("Bedrock needs boto3: pip install 'thinkerwave-metis[bedrock]'") from None


@dataclass
class ModelReply:
    text: str
    stop: str
    input_tokens: int | None
    output_tokens: int | None
    model: str


def _env(name: str, required: bool = True) -> str | None:
    val = os.environ.get(name)
    if not val and required:
        raise ProviderError(f"environment variable {name} is not set")
    return val or None


def _rate_limit_wait(resp: httpx.Response, tries: int) -> float:
    """Seconds to wait after a 429: the provider's Retry-After when it is usable, else 2, 4, 8 ... with jitter."""
    try:
        asked = float(resp.headers.get("retry-after", ""))
    except ValueError:
        asked = 0.0
    wait = asked if 0 < asked < float("inf") else 2.0 ** (tries + 1)
    return min(wait, RATE_LIMIT_MAX_WAIT) + random.uniform(0, 1)


async def _post(url: str, headers: dict, body: dict) -> dict:
    last = "no response"
    attempt = limited = 0
    while True:
        try:
            async with httpx.AsyncClient(transport=_transport, timeout=TIMEOUT) as client:
                resp = await client.post(url, headers=headers, json=body)
        except httpx.TransportError as exc:
            last = f"network error: {type(exc).__name__}"
        else:
            if resp.status_code < 400:
                try:
                    return resp.json()
                except ValueError:
                    raise ProviderError(f"response from {httpx.URL(url).host} was not valid JSON") from None
            if resp.status_code in (401, 403):  # never echo the body: it can repeat the credential
                raise ProviderError(
                    f"HTTP {resp.status_code} from {httpx.URL(url).host}: check your API key env var")
            if resp.status_code != 429 and resp.status_code < 500:
                raise ProviderError(f"HTTP {resp.status_code} from {httpx.URL(url).host}: {resp.text[:200]}")
            last = f"HTTP {resp.status_code}"
            if resp.status_code == 429:
                limited += 1
                if limited >= RATE_LIMIT_ATTEMPTS:
                    raise ProviderError(f"HTTP 429 (rate limit) from {httpx.URL(url).host} after {limited} attempts: "
                                        "run fewer calls at once with --concurrency, or raise the limit")
                await _sleep(_rate_limit_wait(resp, limited - 1))
                continue
        attempt += 1
        if attempt >= ATTEMPTS:
            raise ProviderError(f"{last} from {httpx.URL(url).host} after {ATTEMPTS} attempts")
        await _sleep(2.0 ** (attempt - 1))


def _stop(reason: str | None) -> str:
    if reason in ("max_tokens", "length"):
        return "max_tokens"
    return reason or "end_turn"


def _int(v: object) -> int | None:
    return v if isinstance(v, int) else None


async def _anthropic(model: str, system: str, user: str, max_tokens: int) -> ModelReply:
    headers = {"x-api-key": _env("ANTHROPIC_API_KEY") or "", "anthropic-version": "2023-06-01"}
    body = {"model": model, "max_tokens": max_tokens, "system": system,
            "messages": [{"content": user, "role": "user"}]}
    data = await _post("https://api.anthropic.com/v1/messages", headers, body)
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    usage = data.get("usage") or {}
    return ModelReply(text, _stop(data.get("stop_reason")), _int(usage.get("input_tokens")),
                      _int(usage.get("output_tokens")), model)


async def _chat(url: str, headers: dict, model: str, system: str, user: str, max_tokens: int) -> ModelReply:
    body = {"model": model, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"content": user, "role": "user"}]}
    data = await _post(url, headers, body)
    try:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("unexpected response shape from chat completions endpoint") from exc
    usage = data.get("usage") or {}
    return ModelReply(text, _stop(choice.get("finish_reason")), _int(usage.get("prompt_tokens")),
                      _int(usage.get("completion_tokens")), model)


async def _bedrock(model: str, system: str, user: str, max_tokens: int) -> ModelReply:
    try:
        import boto3
    except ImportError as exc:
        raise ProviderError("Bedrock needs boto3: pip install 'thinkerwave-metis[bedrock]'") from exc

    def _call() -> dict:
        client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION")
                              or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1")
        return client.converse(modelId=model, system=[{"text": system}],
                               messages=[{"content": [{"text": user}], "role": "user"}],
                               inferenceConfig={"maxTokens": max_tokens})

    last = ""
    for attempt in range(ATTEMPTS):
        try:
            data = await asyncio.to_thread(_call)
            break
        except Exception as exc:  # botocore errors; retry only throttling/5xx
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            last = type(exc).__name__
            if code not in ("ThrottlingException", "ServiceUnavailableException", "InternalServerException"):
                raise ProviderError(f"Bedrock error: {code or last}") from None
            if attempt < ATTEMPTS - 1:
                await _sleep(2.0**attempt)
    else:
        raise ProviderError(f"Bedrock throttled after {ATTEMPTS} attempts")
    parts = data.get("output", {}).get("message", {}).get("content", [])
    text = "".join(p.get("text", "") for p in parts)
    usage = data.get("usage") or {}
    return ModelReply(text, _stop(data.get("stopReason")), _int(usage.get("inputTokens")),
                      _int(usage.get("outputTokens")), model)


async def call_model(model: str, system: str, user: str, max_tokens: int) -> ModelReply:
    """Route ``provider/model`` to an adapter. Never sends temperature."""
    prefix, _, rest = model.partition("/")
    if not rest:
        raise ProviderError(f"model '{model}' needs a provider prefix such as anthropic/, openai/, azure/, bedrock/")
    if prefix == "anthropic":
        return await _anthropic(rest, system, user, max_tokens)
    if prefix == "openai":
        key = _env("OPENAI_API_KEY")
        return await _chat("https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {key}"},
                           rest, system, user, max_tokens)
    if prefix == "azure":
        endpoint = (_env("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        key = _env("AZURE_OPENAI_API_KEY")
        return await _chat(f"{endpoint}/openai/v1/chat/completions", {"api-key": key or ""},
                           rest, system, user, max_tokens)
    if prefix == "bedrock":
        return await _bedrock(rest, system, user, max_tokens)
    if prefix == "openai-compatible":
        # The base URL comes ONLY from the environment, never from agent.yaml: the key goes where it points.
        problem = url_in_model_problem(rest)
        if problem:
            raise ProviderError(problem)
        base = (_env("OPENAI_COMPATIBLE_BASE_URL") or "").rstrip("/")
        key = _env("OPENAI_COMPATIBLE_API_KEY", required=False)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return await _chat(f"{base}/chat/completions", headers, rest, system, user, max_tokens)
    raise ProviderError(f"unknown provider prefix '{prefix}'")
