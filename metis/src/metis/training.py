"""Helpers for `metis optimise`: the train/holdout split, the spend budget, training-set scoring with the
consistency rule, the evidence sent to the rewriter, and the cost estimate."""

from __future__ import annotations

import dataclasses
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from metis.cases import Case
from metis.config import AgentConfig
from metis.errors import UsageError
from metis.hosted import MAX_FAILURES, Evidence, FailureCase, truncate_input
from metis.prices import PRICES, price_key
from metis.runner import BudgetStop, run_cases
from metis.rowpolicy import by_case, complete_ids, errors, first_error, is_error, scored
from metis.runs import CaseResult, load_results
from metis.scoring import Summary, normalise, summary

T = TypeVar("T")

MIN_TOTAL = 30
WEAK_TOTAL = 70
MAX_ANSWER_CHARS = 300
MAX_REASONING_CHARS = 500
MAX_UNSTABLE_IDS = 100
CONSISTENCY_NOTE = ("--consistency (cons_k=2, right only if every run is right) is experimental: "
                    "in our own experiment it did not help on Qwen3.")


def split_cases(cases: list[T], seed: int) -> tuple[list[T], list[T], str | None]:
    """Shuffle with ``seed``; train = 40 if n >= 90 else max(20, n - 50); holdout = the rest."""
    n = len(cases)
    if n < MIN_TOTAL:
        raise UsageError(f"optimise needs at least {MIN_TOTAL} labelled cases (you have {n}); "
                         "70 or more are recommended")
    order = list(cases)
    random.Random(seed).shuffle(order)
    n_train = 40 if n >= 90 else max(20, n - 50)
    warn = (f"only {n} cases: the proof on {n - n_train} holdout cases will be weak; 70 or more are "
            "recommended") if n < WEAK_TOTAL else None
    return order[:n_train], order[n_train:], warn


def estimate_calls(generations: int, candidates: int, n_train: int, cons_k: int, n_holdout: int,
                   *, vs: bool = False, ensemble: int = 1) -> int:
    """Model calls on the user's key for the whole run (an upper bound: early stops spend less)."""
    train = (ensemble * generations * candidates + 1) * n_train * cons_k
    proof = 2 * 3 * n_holdout + (3 * n_holdout if vs else 0) + (ensemble - 1) * n_holdout
    return train + proof


def estimate_usd(cfg: AgentConfig, calls: int, instruction: str, cases: list[Case]) -> float | None:
    """A rough dollar figure for ``calls`` calls on the project model, or None when the price is unknown."""
    if cfg.mode != "prompt" or not cfg.model:
        return None
    price = {**PRICES, **(cfg.prices or {})}.get(price_key(cfg.model))
    if price is None or not cases:
        return None
    mean_input = sum(len(_text(c.input)) for c in cases) / len(cases)
    tokens_in = (len(instruction) + mean_input + 400) / 4
    tokens_out = 150 if cfg.format == "fixed" else 600
    return calls * (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def _text(v: object) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


@dataclass
class Budget:
    """--max-spend / --max-calls across every run_cases call in one optimise run."""

    max_spend: float | None = None
    max_calls: int | None = None
    spent: float = 0.0
    calls: int = 0

    def left(self) -> tuple[int | None, float | None]:
        calls = None if self.max_calls is None else self.max_calls - self.calls
        spend = None if self.max_spend is None else self.max_spend - self.spent
        if (calls is not None and calls <= 0) or (spend is not None and spend <= 0):
            raise BudgetStop(self.spent, self.calls)
        return calls, spend

    def account(self, results: list[CaseResult]) -> None:
        self.calls += len(results)
        self.spent += sum(r.cost_usd for r in results if r.cost_usd is not None)


async def run_budgeted(cfg: AgentConfig, instruction: str, cases: list[Case], k: int, run_dir: Path,
                       budget: Budget, *, project_dir: Path, ci_trust: bool, concurrency: int
                       ) -> list[CaseResult]:
    """run_cases in run_dir (a new folder per evaluation), charged to ``budget``.

    Raises BudgetStop when the budget runs out (here, before any call, or inside run_cases)."""
    run_dir.mkdir(exist_ok=True, parents=True)
    calls, spend = budget.left()
    try:
        return await run_cases(cfg, instruction, cases, k, concurrency=concurrency, max_calls=calls,
                               max_spend=spend, run_dir=run_dir, project_dir=project_dir, ci_trust=ci_trust)
    finally:
        budget.account(load_results(run_dir))


@dataclass
class CaseOutcome:
    case: Case
    verdict: bool | None
    answers: list[str]
    reasonings: list[str]
    verdicts: list[bool | None]
    errored: bool = False  # a run failed at the provider: the outcome says nothing about the instruction


@dataclass
class TrainEval:
    summary: Summary
    outcomes: list[CaseOutcome]
    unstable_ids: list[str] = dataclasses.field(default_factory=list)
    tokens_per_case: float | None = None
    errors: int = 0  # incomplete cases (an errored or missing run), left out of ``summary``
    error_rows: int = 0
    first_error: str | None = None


def strict(verdicts: list[bool | None]) -> bool | None:
    """The consistency rule: right only if every run is right; wrong if any run is wrong; else escalated."""
    if verdicts and all(v is True for v in verdicts):
        return True
    if any(v is False for v in verdicts):
        return False
    return None


def score_train(cases: list[Case], results: list[CaseResult], k: int) -> TrainEval:
    """One outcome per case. k=1 uses the single verdict; k>=2 uses the strict rule.

    Follows the shared row policy (metis.rowpolicy): a case with an errored or missing run is incomplete,
    is left out of the summary (so it cannot move fitness either way) and is counted in ``errors``."""
    by = by_case(results)
    full = complete_ids([c.id for c in cases], results, k)
    outcomes: list[CaseOutcome] = []
    unstable: list[str] = []
    for c in cases:
        runs = by.get(c.id, {})
        ordered = scored(runs[i] for i in sorted(runs))
        verdicts = [r.verdict for r in ordered]
        complete = c.id in full
        v = strict(verdicts) if complete else None
        if complete and k > 1 and len({normalise(r.answer).casefold() for r in ordered}) > 1:
            unstable.append(c.id)
        outcomes.append(CaseOutcome(c, v, [r.answer for r in ordered], [r.reasoning for r in ordered], verdicts,
                                    not complete))
    ok = scored(results)
    toks = None
    if ok and all(r.input_tokens is not None and r.output_tokens is not None for r in ok):
        toks = sum(r.input_tokens + r.output_tokens for r in ok) / len(ok)  # type: ignore[operator]
    return TrainEval(summary([o.verdict for o in outcomes if not o.errored]), outcomes, unstable, toks,
                     errors=sum(o.errored for o in outcomes), error_rows=len(errors(results)),
                     first_error=first_error(results))


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def build_evidence(instruction: str, ev: TrainEval, *, redact: bool, cheap: bool,
                   rng: random.Random) -> Evidence:
    """Up to 7 failures: wrong cases first, then escalated (each group shuffled by ``rng``).

    Cases with an errored or missing run are left out: a provider failure is not evidence about the instruction."""
    wrong = [o for o in ev.outcomes if o.verdict is False and not o.errored]
    esc = [o for o in ev.outcomes if o.verdict is None and not o.errored]
    rng.shuffle(wrong)
    rng.shuffle(esc)
    failures: list[FailureCase] = []
    for o in (wrong + esc)[:MAX_FAILURES]:
        pick = next((i for i, v in enumerate(o.verdicts) if v is False), 0)
        reasoning = o.reasonings[pick] if o.reasonings else ""
        failures.append(FailureCase(
            case_input=None if redact else truncate_input(_text(o.case.input)),
            expected=o.case.expected,
            given_answers=[_clip(a, MAX_ANSWER_CHARS) for a in o.answers],
            reasoning=_clip(reasoning, MAX_REASONING_CHARS),
        ))
    return Evidence(instruction=instruction, summary=ev.summary, failures=failures,
                    unstable_ids=ev.unstable_ids[:MAX_UNSTABLE_IDS], tokens_per_case=ev.tokens_per_case,
                    cheap=cheap, redacted=redact)


def agree_summary(holdout: list[Case], member_results: list[list[CaseResult]]) -> Summary:
    """Answer only when every member gives the same parsed answer (run 0 of each); otherwise escalate.

    A case where any member's run errored or is missing is left out (shared row policy)."""
    maps = [{r.case_id: r for r in res if r.run == 0} for res in member_results]
    verdicts: list[bool | None] = []
    for c in holdout:
        rs = [m.get(c.id) for m in maps]
        if any(r is None or is_error(r) for r in rs):
            continue
        if any(r.status != "ok" for r in rs):  # type: ignore[union-attr]
            verdicts.append(None)
            continue
        keys = {normalise(r.answer).casefold() for r in rs}  # type: ignore[union-attr]
        verdicts.append(rs[0].verdict if len(keys) == 1 else None)  # type: ignore[union-attr]
    return summary(verdicts)
