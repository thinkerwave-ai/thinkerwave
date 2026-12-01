"""`metis check`: run every case k times, measure, and build a report for the reliability card."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

from metis.cases import Case, load_cases
from metis.config import AgentConfig, load_config
from metis.errors import UsageError
from metis.projectfiles import cases_path, instruction_path, read_text
from metis.runner import BudgetStop, preflight, run_cases
from metis.runs import (CaseResult, utc_now, changed_inputs, load_results, new_run_dir, read_inputs, resolve_run,
                        sha256_file, write_inputs)
from metis.rowpolicy import all_failed, by_case, complete_ids, errors, first_error, scored
from metis.scoring import (Consistency, Summary, consistency, majority, outside_allowed, summary,
                           validate_scorer)

MIN_CASES = 70


@dataclass
class CaseRow:
    case_id: str
    expected: str
    answers: list[str]  # answers of the runs that did not error
    right_runs: int
    wrong_runs: int
    escalated_runs: int
    flipping: bool
    majority: bool | None = None  # None also when the case is incomplete
    error_runs: int = 0
    complete: bool = True  # all k runs present and none errored (see metis.rowpolicy)


@dataclass
class CheckReport:
    model: str
    k: int
    n_cases: int
    summary: Summary
    consistency: Consistency
    cost_per_1k: float | None  # None means "not measured"
    latency_p50: float | None
    latency_p95: float | None
    per_case: list[CaseRow]
    unparsed: int = 0
    truncated: int = 0
    errors: int = 0
    first_error: str | None = None
    complete_cases: int = 0  # cases with all k runs and no error: the base of consistency and pass^k
    outside_allowed: tuple[int, list[str]] | None = None  # None when agent.yaml sets no allowed_answers
    incomplete: bool = False
    run_dir: Path | None = None
    vs_model: str | None = None
    vs_summary: Summary | None = None
    vs_cost_per_1k: float | None = None
    shared_errors: int | None = None  # None when no complete vs run to compare with
    vs_incomplete: bool = False
    vs_skipped: bool = False  # --vs was asked for but not run because the main run stopped early
    wrong_cases: int = 0  # cases whose majority outcome is wrong (denominator for shared_errors)
    warnings: list[str] = dataclasses.field(default_factory=list)
    task: str = ""  # agent.yaml task, shown (first 80 characters) on the card
    created_utc: str = dataclasses.field(default_factory=utc_now)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def cost_per_1k(results: list[CaseResult]) -> float | None:
    """1000 x mean cost per answered (non-error) result; None unless every one of them reports a cost."""
    ok = scored(results)
    if not ok or any(r.cost_usd is None for r in ok):
        return None
    return 1000 * sum(r.cost_usd for r in ok if r.cost_usd is not None) / len(ok)


def case_rows(cases: list[Case], results: list[CaseResult], k: int) -> list[CaseRow]:
    """One row per case that has any result, following the shared row policy (metis.rowpolicy)."""
    by = by_case(results)
    full = complete_ids([c.id for c in cases], results, k)
    rows: list[CaseRow] = []
    for c in cases:
        runs = by.get(c.id)
        if not runs:
            continue
        ordered = [runs[i] for i in sorted(runs)]
        ok = scored(ordered)
        verdicts = [r.verdict for r in ok]
        keys = {" ".join(r.answer.split()).casefold() for r in ok}
        complete = c.id in full
        rows.append(CaseRow(
            case_id=c.id,
            expected=_text(c.expected),
            answers=[r.answer for r in ok],
            right_runs=sum(v is True for v in verdicts),
            wrong_runs=sum(v is False for v in verdicts),
            escalated_runs=sum(v is None for v in verdicts),
            flipping=complete and len(keys) > 1,
            majority=majority(verdicts) if complete else None,
            error_runs=len(ordered) - len(ok),
            complete=complete,
        ))
    return rows


def _text(v: object) -> str:
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


def _consistency(cases: list[Case], results: list[CaseResult], k: int) -> tuple[Consistency, int]:
    """Consistency over complete cases only; also returns how many cases that is."""
    by = {(r.case_id, r.run): r for r in results}
    full_ids = complete_ids([c.id for c in cases], results, k)
    full = [c for c in cases if c.id in full_ids]
    if not full:
        return Consistency(0.0, 0.0, []), 0
    answers = [[by[(c.id, i)].answer for c in full] for i in range(k)]
    verdicts = [[by[(c.id, i)].verdict for c in full] for i in range(k)]
    return consistency(answers, verdicts, [c.id for c in full]), len(full)


async def check(
    project_dir: Path,
    *,
    k: int = 3,
    vs: str | None = None,
    max_spend: float | None = None,
    max_calls: int | None = None,
    concurrency: int = 10,
    ci_trust: bool = False,
    cases_file: str | None = None,
    resume: str | Path | None = None,
    shared_budget: bool = False,
) -> CheckReport:
    """Run the project's cases k times (and on `vs` if given) and return the report.

    max_spend and max_calls apply separately to the main run and to the vs run.
    If the main run stops early, the vs run is skipped and the report has no vs figures.
    A BudgetStop does not raise: the report is built from the finished results and marked incomplete.
    With ``shared_budget`` max_spend covers the main and vs runs together, and a reply whose cost cannot be
    measured stops the run (used by the MCP server). ``cases_file`` names a case file in metis/ (default
    cases.jsonl). ``resume`` reuses a check run folder:
    it is refused if agent.yaml, the instruction, the case file, k or vs changed since that run started.
    """
    project = Path(project_dir)
    cfg = load_config(project)
    validate_scorer(cfg.scorer)
    inst_file = instruction_path(project, cfg.instruction_file)
    instruction = read_text(inst_file)
    cpath = cases_path(project, cases_file)
    cases = load_cases(cpath)
    if not cases:
        raise UsageError(f"metis/{cpath.name} has no cases")
    preflight(cfg, project, ci_trust=ci_trust, models=(vs,))  # before any folder is made or call is paid

    inputs = {"kind": "check", "k": k, "vs": vs, "cases_file": cpath.name,
              "agent.yaml": sha256_file(project / "metis" / "agent.yaml"),
              "instruction": sha256_file(inst_file), "cases": sha256_file(cpath)}
    if resume is not None:
        run_dir = resolve_run(project, str(resume), "check")
        changed = changed_inputs(read_inputs(run_dir), inputs)
        if changed:
            raise UsageError(f"cannot resume {run_dir.name}: changed since it started: {', '.join(changed)}. "
                             "Start a new run instead.")
    else:
        run_dir = new_run_dir(project, "check")
        write_inputs(run_dir, inputs)
    incomplete = False
    try:
        results = await run_cases(cfg, instruction, cases, k, concurrency=concurrency, max_calls=max_calls,
                                  max_spend=max_spend, run_dir=run_dir, project_dir=project, ci_trust=ci_trust,
                                  require_cost=shared_budget)
    except BudgetStop:
        incomplete = True
        results = load_results(run_dir)
    if all_failed(results):
        raise UsageError(f"all runs failed: {first_error(results)}. Nothing was scored; results are in {run_dir}")

    vs_results: list[CaseResult] | None = None
    vs_incomplete = False
    vs_spend = max_spend
    if shared_budget and max_spend is not None:
        vs_spend = max_spend - sum(r.cost_usd or 0.0 for r in results)
        if vs and vs_spend <= 0:
            incomplete = True  # the shared limit was used up by the main run
    if vs and not incomplete:
        vs_cfg: AgentConfig = cfg.model_copy(update={"model": vs, "mode": "prompt", "agent": None})
        vs_dir = run_dir.with_name(run_dir.name + "-vs")
        vs_dir.mkdir(exist_ok=True, parents=True)  # reused on --resume
        try:
            vs_results = await run_cases(vs_cfg, instruction, cases, k, concurrency=concurrency,
                                         max_calls=max_calls, max_spend=vs_spend, run_dir=vs_dir,
                                         project_dir=project, ci_trust=ci_trust, require_cost=shared_budget)
        except BudgetStop:
            incomplete = vs_incomplete = True
            vs_results = load_results(vs_dir)

    rows = case_rows(cases, results, k)
    ok = scored(results)
    lat = [r.latency_s for r in ok]
    cons, n_complete = _consistency(cases, results, k)
    report = CheckReport(
        model=cfg.model or cfg.agent or "endpoint",
        k=k,
        n_cases=len(cases),
        summary=summary([r.verdict for r in ok]),
        consistency=cons,
        cost_per_1k=cost_per_1k(results),
        latency_p50=_percentile(lat, 0.5),
        latency_p95=_percentile(lat, 0.95),
        per_case=rows,
        unparsed=sum(r.status == "unparsed" for r in results),
        truncated=sum(r.status == "max_tokens" for r in results),
        errors=len(errors(results)),
        first_error=first_error(results),
        complete_cases=n_complete,
        outside_allowed=outside_allowed(cfg, results),
        task=cfg.task,
        incomplete=incomplete,
        run_dir=run_dir,
    )
    if vs and vs_results is not None:
        report.vs_model = vs
        report.vs_incomplete = vs_incomplete
        vr = vs_results or []
        report.vs_summary = summary([r.verdict for r in scored(vr)])
        report.vs_cost_per_1k = cost_per_1k(vr)
        vs_rows = case_rows(cases, vr, k)
        both = {r.case_id for r in rows if r.complete} & {r.case_id for r in vs_rows if r.complete}
        vs_wrong = {row.case_id for row in vs_rows if row.majority is False and row.case_id in both}
        mine = {row.case_id for row in rows if row.majority is False and row.case_id in both}
        report.wrong_cases = len(mine)
        report.shared_errors = None if vs_incomplete else len(mine & vs_wrong)
        if vs_incomplete:
            report.warnings.append("vs run incomplete: comparison not reliable")
    elif vs:
        report.vs_model, report.vs_skipped = vs, True
        report.warnings.append("vs run not performed (main run incomplete)")
    if len(cases) < MIN_CASES:
        report.warnings.append(
            f"fewer than {MIN_CASES} cases ({len(cases)}): small samples are noisy; add more labelled cases.")
    if incomplete or report.errors:
        why = "stopped at a spend or call limit" if incomplete else f"{report.errors} run(s) failed"
        report.warnings.append(f"{'incomplete' if incomplete else 'partial'}: {why}; resume with "
                               f"`{resume_command('check', run_dir)}` (it reruns only what is missing).")
    return report


def resume_command(kind: str, run_dir: Path) -> str:
    """The exact command that resumes ``run_dir`` (add --project when not run from the project folder)."""
    return f"metis {kind} --resume {run_dir.name}"
