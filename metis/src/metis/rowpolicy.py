"""The one result-row policy shared by check, compare, optimise (training and proof) and agree-or-escalate.

A row with status "error" means the call never produced an answer (provider down, missing key, agent or
scorer crashed). It says nothing about the instruction, so:

- error rows are left out of right / wrong / escalated, consistency, pass^k and flipping, and are reported
  separately as "errors: N";
- a case with any errored (or missing) run is "incomplete": it is left out of every per-case figure that
  needs all of its runs (consistency, pass^k, flipping, majority outcome, paired comparison).
"""

from __future__ import annotations

from collections.abc import Iterable

from metis.runs import CaseResult

ERROR = "error"


def is_error(r: CaseResult) -> bool:
    return r.status == ERROR


def scored(results: Iterable[CaseResult]) -> list[CaseResult]:
    """Rows that produced an answer (possibly unparsed or escalated): the only rows that are scored."""
    return [r for r in results if not is_error(r)]


def errors(results: Iterable[CaseResult]) -> list[CaseResult]:
    return [r for r in results if is_error(r)]


def first_error(results: Iterable[CaseResult]) -> str | None:
    """The first error's description (the exception type, or a Metis provider message), or None."""
    for r in results:
        if is_error(r):
            return r.error or "unknown error"
    return None


def all_failed(results: list[CaseResult]) -> bool:
    return bool(results) and all(is_error(r) for r in results)


def by_case(results: Iterable[CaseResult]) -> dict[str, dict[int, CaseResult]]:
    out: dict[str, dict[int, CaseResult]] = {}
    for r in results:
        out.setdefault(r.case_id, {})[r.run] = r
    return out


def complete_ids(case_ids: Iterable[str], results: Iterable[CaseResult], k: int) -> set[str]:
    """Cases with all k runs present and none of them errored."""
    runs = by_case(results)
    return {i for i in case_ids
            if len(runs.get(i, {})) >= k and all((j in runs[i]) and not is_error(runs[i][j]) for j in range(k))}
