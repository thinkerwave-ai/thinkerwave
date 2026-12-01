"""Builds the user message and parses the agent's final JSON answer."""

from __future__ import annotations

import json

from metis.cases import Case
from metis.prices import PRICES, cost_usd  # noqa: F401  (re-exported)
from metis.providers import ModelReply, call_model  # noqa: F401  (re-exported)

FREE_SUFFIX = (
    "\n\nWork in whatever way your instructions call for. End your reply with ONE final line of JSON only: "
    '{"answer": "<answer>", "reasoning": "<one line>"}. If your rules do not single out one answer, answer "ESCALATE".'
)
FIXED_SUFFIX = (
    '\n\nReply with JSON only: {"answer": "<answer>", "reasoning": "<two or three lines>"}. '
    'If your rules do not single out one answer, answer "ESCALATE".'
)


def build_user_message(case: Case, fmt: str) -> str:
    body = case.input if isinstance(case.input, str) else json.dumps(case.input, ensure_ascii=False)
    return body + (FIXED_SUFFIX if fmt == "fixed" else FREE_SUFFIX)


def parse_answer(text: str) -> tuple[str, str, str]:
    """Return (answer, reasoning, status). Uses the last JSON object holding an "answer" key.

    status is "ok" or "unparsed"; an unparsed reply yields an empty answer, which scores as escalated.
    """
    decoder = json.JSONDecoder()
    found: dict | None = None
    pos = 0
    end_of_last = 0
    while (pos := text.find("{", pos)) != -1:
        if pos < end_of_last:  # inside an object already decoded
            pos += 1
            continue
        try:
            obj, end = decoder.raw_decode(text, pos)
        except ValueError:
            pos += 1
            continue
        if isinstance(obj, dict) and "answer" in obj:
            found = obj
        end_of_last = end
        pos = end
    if found is None or not isinstance(found["answer"], str):
        return "", "", "unparsed"
    return str(found["answer"]).strip(), str(found.get("reasoning", "")).strip(), "ok"
