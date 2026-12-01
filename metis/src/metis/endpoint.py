"""Endpoint mode: call the user's own agent, a Python function or an HTTP endpoint."""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from metis.cases import Case
from metis.config import AgentConfig
from metis.providers import ModelReply, ProviderError
from metis.trust import _import_callable, require_trust
from metis.wrapper import FIXED_SUFFIX, FREE_SUFFIX, parse_answer

TIMEOUT = 60.0
MAX_BODY = 1_000_000  # 1 MB
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

_transport: httpx.AsyncBaseTransport | None = None  # tests inject a MockTransport


def _resolve(host: str) -> list[str]:
    """All addresses a hostname resolves to. Tests replace this."""
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ProviderError(f"cannot resolve host {host!r}") from exc
    return [i[4][0].split("%")[0] for i in infos]


def _blocked(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
            or ip.is_reserved or ip.is_unspecified or not ip.is_global)


def check_url(url: str) -> tuple[httpx.URL, str | None]:
    """Validate an endpoint URL. Returns (url to connect to, sni/host name or None).

    Remote hosts are resolved here, every address must be public, and the connection is then made to
    the checked address so a second DNS lookup cannot point somewhere else.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or not host:
        raise ProviderError("endpoint must be an http(s) URL")
    if host in LOCAL_HOSTS:
        return httpx.URL(url), None
    if parts.scheme != "https":
        raise ProviderError("remote endpoints must use https (http is allowed only for localhost)")
    addrs = _resolve(host)
    if not addrs:
        raise ProviderError(f"cannot resolve host {host!r}")
    for addr in addrs:
        if _blocked(addr):
            raise ProviderError(f"refusing endpoint {host!r}: it resolves to a private or reserved address")
    return httpx.URL(url).copy_with(host=addrs[0]), host


async def _http_agent(url: str, payload: dict) -> dict:
    target, host = await asyncio.to_thread(check_url, url)
    headers: dict[str, str] = {"Accept-Encoding": "identity"}
    ext: dict = {}
    if host:
        headers["Host"] = host if target.port is None else f"{host}:{target.port}"
        ext["sni_hostname"] = host
    try:
        async with httpx.AsyncClient(transport=_transport, timeout=TIMEOUT, follow_redirects=False,
                                     trust_env=False) as client:
            async with client.stream("POST", target, json=payload, headers=headers, extensions=ext) as resp:
                if 300 <= resp.status_code < 400:
                    raise ProviderError(f"endpoint answered with a redirect (HTTP {resp.status_code}); not followed")
                if resp.status_code >= 400:
                    raise ProviderError(f"endpoint returned HTTP {resp.status_code}")
                if resp.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ProviderError("endpoint compressed its response; refusing (size cap is on raw bytes)")
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BODY:
                        raise ProviderError("endpoint response is larger than 1 MB")
    except httpx.HTTPError as exc:
        raise ProviderError(f"endpoint request failed: {type(exc).__name__}") from None
    try:
        data = json.loads(body)
    except ValueError:
        raise ProviderError("endpoint did not return valid JSON") from None
    if not isinstance(data, dict):
        raise ProviderError("endpoint JSON must be an object with an 'answer'")
    return data


def _int(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _reply(result: object, default_model: str) -> ModelReply:
    """Turn an agent result (str or dict) into a ModelReply; usage stays None when absent."""
    if isinstance(result, str):
        text = result
        if parse_answer(text)[2] == "unparsed":
            bare = text.strip()
            if bare and "\n" not in bare and len(bare) <= 200:  # a bare one-line answer
                text = json.dumps({"answer": bare, "reasoning": ""})
        return ModelReply(text, "end_turn", None, None, default_model)
    if not isinstance(result, dict):
        raise ProviderError("agent must return a string or a dict with 'answer'")
    answer = result.get("answer")
    out: dict = {}
    if isinstance(answer, (str, int, float)) and not isinstance(answer, bool):
        out["answer"] = str(answer)  # a missing or null answer stays out, so it scores as unparsed
        out["reasoning"] = str(result.get("reasoning") or "")
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    model = usage.get("model") if isinstance(usage.get("model"), str) else default_model
    return ModelReply(json.dumps(out), "end_turn", _int(usage.get("input_tokens")),
                      _int(usage.get("output_tokens")), model)


async def call_endpoint(cfg: AgentConfig, instruction: str, case: Case, *,
                        project_dir: Path | None = None, ci_trust: bool = False) -> ModelReply:
    """Run the user's agent on one case.

    Python agents and remote endpoints are trust-gated here: this raises ``TrustRequired`` unless
    ``project_dir`` is approved.
    """
    spec = cfg.agent or ""
    require_trust(Path(project_dir) if project_dir else Path.cwd(), cfg, ci_trust=ci_trust)
    instruction = instruction + (FIXED_SUFFIX if cfg.format == "fixed" else FREE_SUFFIX)
    try:
        return await asyncio.wait_for(_call(cfg, spec, instruction, case, project_dir, ci_trust), TIMEOUT)
    except asyncio.TimeoutError:
        raise ProviderError(f"agent did not answer within {int(TIMEOUT)} s") from None


async def _call(cfg: AgentConfig, spec: str, instruction: str, case: Case,
                project_dir: Path | None, ci_trust: bool) -> ModelReply:
    if spec.startswith(("http://", "https://")):
        data = await _http_agent(spec, {"instruction": instruction, "input": case.input, "case_id": case.id})
        return _reply(data, spec)
    project_dir = Path(project_dir) if project_dir else Path.cwd()
    require_trust(project_dir, cfg, ci_trust=ci_trust)
    fn = _import_callable(spec, project_dir)
    try:
        if inspect.iscoroutinefunction(fn):
            result = await fn(instruction, case.input)
        else:
            result = await asyncio.to_thread(fn, instruction, case.input)
    except Exception as exc:
        raise ProviderError(f"agent raised {type(exc).__name__}; see your agent's logs") from None
    return _reply(result, spec)
