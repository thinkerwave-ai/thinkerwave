"""Paired statistics for comparing two runs (stdlib only)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb


def paired_bootstrap_net(
    base: list[int], new: list[int], n: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-case change in score (new - base) with a 95% percentile interval.

    Scores are +1 right, 0 escalated, -1 wrong.
    """
    if len(base) != len(new):
        raise ValueError("base and new must have the same length")
    diffs = [b - a for a, b in zip(base, new)]
    m = len(diffs)
    if m == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=m)) / m for _ in range(n))
    lo = means[int(0.025 * n)]
    hi = means[min(n - 1, int(0.975 * n))]
    return sum(diffs) / m, lo, hi


def mcnemar_wrong(base_wrong: list[bool], new_wrong: list[bool]) -> float:
    """Exact two-sided McNemar p-value on discordant wrong-answer pairs."""
    if len(base_wrong) != len(new_wrong):
        raise ValueError("base and new must have the same length")
    b = sum(1 for x, y in zip(base_wrong, new_wrong) if x and not y)
    c = sum(1 for x, y in zip(base_wrong, new_wrong) if y and not x)
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(comb(total, k) for k in range(min(b, c) + 1)) / 2**total
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Proof:
    improvement: bool
    fewer_wrong: bool
    ci: tuple[float, float]
    p_wrong: float


def proven(base: list[int], new: list[int]) -> Proof:
    """Apply the proof rule to per-case scores in {+1, 0, -1}.

    improvement: the bootstrap 95% CI on net change excludes 0 on the positive side.
    fewer_wrong: McNemar p < 0.05 and the new run has fewer wrong answers.
    """
    _, lo, hi = paired_bootstrap_net(base, new)
    base_wrong = [s < 0 for s in base]
    new_wrong = [s < 0 for s in new]
    p = mcnemar_wrong(base_wrong, new_wrong)
    return Proof(
        improvement=lo > 0,
        fewer_wrong=p < 0.05 and sum(new_wrong) < sum(base_wrong),
        ci=(lo, hi),
        p_wrong=p,
    )
