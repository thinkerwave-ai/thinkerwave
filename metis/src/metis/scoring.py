"""Scorers and aggregate summaries.

Right is +1, escalated 0, wrong -1.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from metis.cases import Case
from metis.config import AgentConfig
from metis.errors import UsageError
from metis.trust import TrustRequired


def normalise(answer: str) -> str:
    """Strip and collapse runs of whitespace to one space (case is kept)."""
    return " ".join(str(answer).split())


def _key(answer: object) -> str:
    """Comparison key: normalised and casefolded."""
    return normalise(str(answer)).casefold()


def _render(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _finite(text: str) -> float | None:
    """The number ``text`` spells (plain decimal or exponent form), or None if it is not a finite number."""
    t = text.strip()
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", t):
        return None
    v = float(t)
    return v if math.isfinite(v) else None


def _parse_set(text: str) -> set[str]:
    text = text.strip()
    items: list = []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                items = parsed
        except json.JSONDecodeError:
            items = []
    if not items:
        items = text.split(",")
    return {_key(_render(i)) for i in items if _key(_render(i))}


def validate_scorer(spec: str) -> None:
    """Raise ValueError naming the scorer if it is not a form Metis accepts. No model is called."""
    if spec in ("exact", "set", "numeric"):
        return
    if spec.startswith("numeric:"):
        try:
            tol = float(spec.split(":", 1)[1])
        except ValueError:
            raise UsageError(f"bad numeric tolerance in scorer {spec!r}") from None
        if not math.isfinite(tol) or tol < 0:
            raise UsageError(f"numeric tolerance in scorer {spec!r} must be finite and not negative")
        return
    if spec.startswith("regex:"):
        try:
            re.compile(spec[len("regex:"):], re.IGNORECASE)
        except re.error as exc:
            raise UsageError(f"scorer {spec!r} is not a valid regex ({exc})") from None
        return
    if spec.startswith("python:"):
        module, sep, fn = spec[len("python:"):].rpartition(":")
        if not sep or not module or not fn:
            raise UsageError(f"scorer {spec!r} must look like python:pkg.mod:function")
        return
    raise UsageError(f"unknown scorer {spec!r}: use exact, set, numeric, numeric:<tol>, regex:<pattern> or python:mod:fn")


def verdict(
    answer: str,
    case: Case,
    cfg: AgentConfig,
    python_scorer: Callable[[str, object], bool] | None = None,
) -> bool | None:
    """True right, False wrong, None escalated (empty or the escalate token).

    A ``python:`` scorer runs only through ``python_scorer``, a callable that came from
    ``metis.trust.load_scorer`` (which checks trust). Without one, this raises ``TrustRequired``.
    The callable is called as ``fn(answer, expected)`` and returns a truthy value for right.
    """
    text = (answer or "").strip()
    if not text or text.casefold() == cfg.escalate_token.casefold():
        return None
    scorer = cfg.scorer
    if scorer == "exact":
        want = _render(case.expected)
        a, b = _finite(text), _finite(want)
        if a is not None and b is not None:  # "3" and "3.0" are the same answer
            return a == b
        return _key(text) == _key(want)
    if scorer == "set":
        expected = case.expected if isinstance(case.expected, list) else str(case.expected).split(",")
        return _parse_set(text) == {_key(_render(e)) for e in expected}
    if scorer.startswith("numeric"):
        tol = 0.0
        if ":" in scorer:
            try:
                tol = float(scorer.split(":", 1)[1])
            except ValueError:
                raise UsageError(f"bad numeric tolerance in scorer {scorer!r}") from None
        try:
            got = float(text.replace(",", ""))
            want = float(case.expected)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        return abs(got - want) <= tol
    if scorer.startswith("regex:"):
        return re.search(scorer[len("regex:"):], text, re.IGNORECASE) is not None
    if scorer.startswith("python:"):
        if python_scorer is None:
            raise TrustRequired("python scorers run your code and need trust approval (metis trust)")
        return bool(python_scorer(text, case.expected))
    raise UsageError(f"unknown scorer {scorer!r}")


@dataclass(frozen=True)
class Summary:
    right: int
    wrong: int
    escalated: int
    n: int
    net: int
    precision: float
    fitness: float


def summary(verdicts: list[bool | None]) -> Summary:
    right = sum(1 for v in verdicts if v is True)
    wrong = sum(1 for v in verdicts if v is False)
    esc = sum(1 for v in verdicts if v is None)
    n = len(verdicts)
    answered = right + wrong
    return Summary(
        right=right,
        wrong=wrong,
        escalated=esc,
        n=n,
        net=right - wrong,
        precision=right / answered if answered else 0.0,
        fitness=(right + 0.5 * esc) / n if n else 0.0,
    )


@dataclass(frozen=True)
class Consistency:
    same_answer_rate: float
    pass_k: float
    flipping_ids: list[str] = dataclasses.field(default_factory=list)


def consistency(
    answers_by_run: list[list[str]],
    verdicts_by_run: list[list[bool | None]],
    case_ids: list[str] | None = None,
) -> Consistency:
    """Agreement across repeated runs. Answers are compared after normalising."""
    if not answers_by_run:
        return Consistency(0.0, 0.0, [])
    n = len(answers_by_run[0])
    if len(verdicts_by_run) != len(answers_by_run) or any(len(r) != n for r in answers_by_run) \
            or any(len(r) != n for r in verdicts_by_run):
        raise ValueError("answers and verdicts must have the same number of runs and cases")
    if case_ids is not None and len(case_ids) != n:
        raise ValueError("case_ids must have one entry per case")
    ids = case_ids or [f"case{i + 1}" for i in range(n)]
    same = passed = 0
    flipping: list[str] = []
    for i in range(n):
        if len({_key(run[i]) for run in answers_by_run}) == 1:
            same += 1
        else:
            flipping.append(ids[i])
        if all(run[i] is True for run in verdicts_by_run):
            passed += 1
    return Consistency(same / n if n else 0.0, passed / n if n else 0.0, flipping)


def majority(verdicts: list[bool | None]) -> bool | None:
    """Strict plurality wins; a tie for the top counts as escalated."""
    counts = {True: 0, False: 0, None: 0}
    for v in verdicts:
        counts[v] += 1
    top = max(counts.values())
    winners = [k for k, c in counts.items() if c == top]
    return winners[0] if len(winners) == 1 else None


def outside_allowed(cfg: AgentConfig, results: list) -> tuple[int, list[str]] | None:
    """Answers not in ``allowed_answers`` (compared normalised and casefolded): (count, first 5 case ids).

    None when agent.yaml sets no allowed_answers. Such answers are still scored by the scorer; this only counts
    them. Error rows, unparsed or cut-off replies, empty answers and the escalate token never count."""
    if not cfg.allowed_answers:
        return None
    allowed = {_key(a) for a in cfg.allowed_answers}
    esc = _key(cfg.escalate_token)
    n, ids = 0, []
    for r in results:
        if r.status != "ok":
            continue
        k = _key(r.answer)
        if not k or k == esc or k in allowed:
            continue
        n += 1
        if r.case_id not in ids and len(ids) < 5:
            ids.append(r.case_id)
    return n, ids


def outside_line(found: tuple[int, list[str]] | None) -> str | None:
    if found is None:
        return None
    n, ids = found
    return f"answers outside allowed_answers: {n}" + (f" (e.g. {', '.join(ids)})" if ids else "")
