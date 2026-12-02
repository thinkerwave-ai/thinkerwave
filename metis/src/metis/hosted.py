"""Client for the hosted Metis rewriter (``/api/v1/metis/...``).

Only `metis optimise` and `metis login` talk to ThinkerWave. The key comes from ``METIS_API_KEY`` or the
user config; ``METIS_API_BASE`` overrides the base URL (tests, staging). Neither the key nor the evidence is
ever logged. State tokens are opaque: they are sent back exactly as received.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from metis.scoring import Summary
from metis.userconfig import UserConfig

DEFAULT_BASE = "https://api.thinkerwave.ai"
PRICING_URL = "https://thinkmetis.io/pricing"
PILOT_URL = "https://thinkmetis.io/pilot"
PREFIX = "/api/v1/metis"
TIMEOUT = httpx.Timeout(30.0, read=900.0)  # a rewrite can take minutes
MAX_INSTRUCTION = 12000
MAX_CASE_INPUT = 2600
MAX_FAILURES = 7
FEATURES = ("ensemble", "private_cards", "resume")

_transport: httpx.AsyncBaseTransport | None = None  # tests inject a MockTransport
# open_session and close retry a lost or failed reply (no reply, 503 or any 5xx) twice, after these waits. The
# request is repeated byte for byte, so an open keeps its idempotency key: the server replays the session it may
# already have opened instead of reserving a second run.
RETRY_DELAYS = (2.0, 5.0)
_sleep = asyncio.sleep  # tests replace it


@dataclass
class FailureCase:
    case_input: str | None  # None when redacted
    expected: Any
    given_answers: list[str]
    reasoning: str


@dataclass
class Evidence:
    instruction: str
    summary: Summary
    failures: list[FailureCase]
    unstable_ids: list[str] = dataclasses.field(default_factory=list)
    tokens_per_case: float | None = None
    cheap: bool = False
    redacted: bool = False

    def to_json(self) -> dict:
        return asdict(self)


_CUT = "\n[...]\n"


def truncate_input(text: str) -> str:
    """At most 2,600 chars (the server's limit): the head and tail, about 1,300 each, around a marker."""
    if len(text) <= MAX_CASE_INPUT:
        return text
    room = MAX_CASE_INPUT - len(_CUT)
    head = room // 2
    return text[:head] + _CUT + text[-(room - head):]


@dataclass
class Session:
    id: str
    state_token: str | None
    caps: dict
    usage_line: str


@dataclass
class RewriteResult:
    candidates: list[str]
    state_tokens: list[str]
    generation: int | None = None


def api_base() -> str:
    """The base URL the hosted client will use (METIS_API_BASE, else the default), without /api/v1."""
    base = (os.environ.get("METIS_API_BASE") or DEFAULT_BASE).rstrip("/")
    return base[: -len("/api/v1")] if base.endswith("/api/v1") else base


def consent_lines(redact: bool, base_url: str | None = None) -> list[str]:
    inputs = ("Case inputs are NOT sent (--redact). The given answers and reasoning lines are still sent and "
              "may quote the input." if redact else
              "Case inputs ARE included (each cut to 2,600 characters). Pass --redact to send none.")
    host = httpx.URL(base_url or api_base()).host or (base_url or api_base())
    return [
        f"metis optimise sends the following to ThinkerWave's rewriter at {host}:",
        "  - when a session opens: the task line and model name from metis/agent.yaml;",
        "  - each generation: the current instruction; the training score (right, wrong, escalated, n, net,",
        "    precision, fitness); up to 7 failed cases, each with its case input, expected answer, the answers",
        "    given and one reasoning line; the ids of cases whose answers differ between runs; average tokens",
        "    per case; whether --cheap and --redact are set.",
        "  " + inputs,
        "  (Evidence fields: instruction, summary, failures[case_input, expected, given_answers, reasoning],",
        "  unstable_ids, tokens_per_case, cheap, redacted.)",
        "Your model calls go to your own provider with your own key; ThinkerWave never sees that key.",
    ]


def usage_line(usage: dict, runs: int) -> str:
    """What this run costs in included runs, from GET usage (nothing is reserved until a session opens)."""
    plan = usage.get("plan") or "unknown"
    left = usage.get("included_runs_left")
    left = left if isinstance(left, int) and not isinstance(left, bool) else 0
    payg_limit = usage.get("payg_limit")
    no_payg = isinstance(payg_limit, (int, float)) and not isinstance(payg_limit, bool) and payg_limit == 0
    if plan == "pilot" and 0 < left < runs:
        return (f"only {left} run(s) left in your pilot grant and this run needs {runs}; "
                f"contact ThinkerWave (plan: {plan})")
    if left == 0 and (plan == "pilot" or no_payg):
        return f"no runs left in your pilot grant; contact ThinkerWave (plan: {plan})"
    if left >= runs:
        return f"this run uses {runs} of your {left} included runs (plan: {plan})"
    if left > 0:
        return (f"this run uses your {left} remaining included run(s); the other {runs - left} will be billed "
                f"pay-as-you-go (plan: {plan})")
    return f"no included runs left (plan: {plan}): this run will be billed pay-as-you-go"


class HostedError(Exception):
    """An error reply from the hosted API, or no reply at all (status 0)."""

    def __init__(self, status: int, code: str, message: str = "") -> None:
        super().__init__(f"{status} {code}: {message}" if message else f"{status} {code}")
        self.status = status
        self.code = code
        self.message = message
        self.plan: str | None = None  # filled in by optimise for 402/403, from GET usage

    def friendly(self, plan: str | None = None) -> str:
        """A message for the person at the terminal, naming what to do next."""
        plan = plan or self.plan
        plan_txt = f" ({plan})" if plan else ""
        if self.status == 401:
            if self.code == "no_key":
                return (f"metis optimise needs a Metis API key, and it is in pilot: request access at {PILOT_URL}, "
                        "then run `metis login`.")
            return (f"Your Metis API key was not accepted. metis optimise is in pilot: request access at {PILOT_URL}, "
                    "then run `metis login`.")
        if self.status == 402 and plan == "pilot":
            return f"No runs left in your pilot grant ({self.code}); contact ThinkerWave."
        if self.status == 402:
            return (f"Your plan{plan_txt} has no optimise runs left ({self.code}). "
                    f"Upgrade or add a payment method at {PRICING_URL}")
        if self.code == "feature_not_in_plan":
            return f"That option is not in your plan{plan_txt}. See {PRICING_URL}"
        if self.code == "account_locked":
            return f"Your account is locked. See {PRICING_URL} or contact support."
        if self.status == 429 and self.code == "concurrency":
            return "Too many optimise runs are open at once on this account. Wait for one to finish."
        if self.code == "idempotency_conflict":
            return ("This optimise run's idempotency key was already used with other settings, or its session "
                    "is already closed. Start `metis optimise` again.")
        if self.status == 409:
            return "The rewrite session got out of step (stale state token). Start `metis optimise` again."
        if self.status == 410:
            return "The rewrite session expired. Start `metis optimise` again."
        if self.status == 413:
            return "The evidence sent to the rewriter was too large."
        if self.status in (0, 503):
            return "The Metis service is unavailable right now. Try again later."
        return f"The Metis service returned an error: {self}"


def api_key_from_env_or_config() -> str | None:
    return os.environ.get("METIS_API_KEY") or UserConfig.load().api_key


class HostedClient:
    def __init__(self, api_key: "str | None" = None, base_url: str | None = None) -> None:
        key = api_key or api_key_from_env_or_config()
        if not key:
            raise HostedError(401, "no_key", "no API key")
        self._key = key
        base = (base_url or api_base()).rstrip("/")
        if base.endswith("/api/v1"):  # people paste the API root; the prefix is added below
            base = base[: -len("/api/v1")]
        self.base_url = base

    def __repr__(self) -> str:  # never show the key
        return f"HostedClient(base_url={self.base_url!r})"

    async def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json"}
        try:
            async with httpx.AsyncClient(transport=_transport, timeout=TIMEOUT) as client:
                resp = await client.request(method, self.base_url + PREFIX + path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise HostedError(0, "network", type(exc).__name__) from None
        try:
            data = resp.json()
        except ValueError:
            data = None
        if resp.status_code >= 400:
            err = data.get("error") if isinstance(data, dict) else None
            code = str(err.get("code", "error")) if isinstance(err, dict) else "error"
            msg = str(err.get("message", "")) if isinstance(err, dict) else ""
            raise HostedError(resp.status_code, code, msg)
        if not isinstance(data, dict):
            raise HostedError(resp.status_code, "bad_reply", "the reply was not a JSON object")
        return data

    async def _call_retrying(self, method: str, path: str, body: dict | None = None) -> dict:
        """`_call`, repeated with the identical body after RETRY_DELAYS on no reply, 503 or another 5xx."""
        for delay in (*RETRY_DELAYS, None):
            try:
                return await self._call(method, path, body)
            except HostedError as exc:
                if delay is None or not (exc.status == 0 or exc.status >= 500):
                    raise
            await _sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def open_session(self, task: str, model: str, generations: int, candidates: int,
                           ensemble_index: int, idempotency_key: str) -> Session:
        try:
            d = await self._call_retrying("POST", "/sessions", {
                "task": task, "model": model, "generations": generations, "candidates": candidates,
                "ensemble_index": ensemble_index, "idempotency_key": idempotency_key})
        except HostedError as exc:
            if exc.status == 409:  # at open a 409 is always an idempotency conflict, never a stale token
                raise HostedError(409, "idempotency_conflict", exc.message) from None
            raise
        try:
            return Session(str(d["session_id"]), d.get("state_token"), dict(d.get("caps") or {}),
                           str(d.get("usage_line") or ""))
        except KeyError:
            raise HostedError(201, "bad_reply", "no session_id in the reply") from None

    async def rewrite(self, session_id: str, state_token: str | None, evidence: Evidence, *,
                      task: str) -> RewriteResult:
        """``task`` must be the exact task string sent to ``open_session``: the server binds the session to it
        (a different task is refused with 409 stale_token) and stores only a fingerprint, never the text."""
        d = await self._call("POST", f"/sessions/{session_id}/rewrite",
                             {"task": task, "state_token": state_token, "evidence": evidence.to_json()})
        cands, tokens = d.get("candidates"), d.get("state_tokens")
        if (not isinstance(cands, list) or not isinstance(tokens, list) or len(cands) != len(tokens)
                or not all(isinstance(x, str) for x in [*cands, *tokens])):
            raise HostedError(200, "bad_reply", "candidates and state_tokens do not match")
        gen = d.get("generation")
        return RewriteResult(cands, tokens, gen if isinstance(gen, int) else None)

    async def close(self, session_id: str, outcome: str) -> None:
        """Retried like open_session; a repeated close is harmless (the server answers 200 to a closed session)."""
        await self._call_retrying("POST", f"/sessions/{session_id}/close", {"outcome": outcome})

    async def usage(self) -> dict:
        """{plan, included_runs_left, resets_at, payg_spend_month, payg_limit, open_sessions, features}.

        ``features`` is normalised to {ensemble, private_cards, resume} booleans (missing means False)."""
        d = await self._call("GET", "/usage")
        raw = d.get("features") if isinstance(d.get("features"), dict) else {}
        d["features"] = {k: raw.get(k) is True for k in FEATURES}
        return d
