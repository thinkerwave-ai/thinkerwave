"""`metis compare`: run the same cases under two variants (instruction or model) and compare them paired.

A case's outcome is the majority of its k runs (ties count as escalated), as in the "proven" rule.
Cases with a missing or errored run in either variant are left out and named in a warning.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path

from metis.cases import Case, load_cases
from metis.check import case_rows, cost_per_1k, resume_command
from metis.config import AgentConfig, load_config
from metis.errors import UsageError
from metis.projectfiles import cases_path, instruction_path, read_text
from metis.rowpolicy import complete_ids, errors
from metis.runner import BudgetStop, preflight, run_cases
from metis.runs import (CaseResult, utc_now, changed_inputs, load_results, new_run_dir, read_inputs, resolve_run,
                        sha256_file, write_inputs)
from metis.scoring import Summary, outside_allowed, summary, validate_scorer
from metis.stats import Proof, proven

MIN_CASES = 70
ALPHA = 0.05


@dataclass(frozen=True)
class Variant:
    """None for both fields means the project as configured. A model variant runs in prompt mode."""

    instruction_path: Path | None = None
    model: str | None = None


@dataclass
class CompareRow:
    case_id: str
    expected: str
    a_outcome: str  # "right" | "wrong" | "escalated"
    b_outcome: str
    a_answers: list[str]
    b_answers: list[str]
    change: str  # "fixed" | "broken" | "same"
    flipping: bool  # B's answers differ across its own runs


@dataclass
class CompareReport:
    a_label: str
    b_label: str
    axis: str  # "instruction" | "model" | "instruction and model"
    k: int
    n_cases: int  # cases compared (complete in both variants)
    a_summary: Summary  # over per-case majority outcomes
    b_summary: Summary
    a_cost_per_1k: float | None  # None means "not measured"
    b_cost_per_1k: float | None
    fixed: list[str]
    broken: list[str]
    flipping: list[str]
    dropped: list[str]  # cases left out: a run errored or is missing in one variant
    dropped_reason: dict[str, str]  # case id -> "run failed" (an error row) or "not run" (no rows)
    per_case: list[CompareRow]
    proof_b_over_a: Proof | None  # None when no case could be compared
    proof_a_over_b: Proof | None
    wrong_rise: bool  # B has more majority-wrong cases than A
    ci_fail: bool  # wrong_rise and McNemar p < 0.05: the gate for `compare --ci`
    unparsed: int = 0
    truncated: int = 0
    errors: int = 0
    incomplete: bool = False
    run_dir: Path | None = None
    warnings: list[str] = dataclasses.field(default_factory=list)
    a_outside_allowed: tuple[int, list[str]] | None = None  # None when agent.yaml sets no allowed_answers
    b_outside_allowed: tuple[int, list[str]] | None = None
    task: str = ""  # agent.yaml task, shown (first 80 characters) on the card
    created_utc: str = dataclasses.field(default_factory=utc_now)


_NAMES = {True: "right", False: "wrong", None: "escalated"}
_SCORE = {True: 1, None: 0, False: -1}


def _label(v: Variant, cfg: AgentConfig) -> str:
    inst = Path(v.instruction_path).name if v.instruction_path else cfg.instruction_file
    model = v.model or cfg.model or cfg.agent or "endpoint"
    if v.instruction_path and not v.model:
        return inst
    if v.model and not v.instruction_path:
        return model
    return f"{model} / {inst}"


def _read_instruction(project: Path, v: Variant, default: Path) -> str:
    """The project's own instruction goes through the confined resolver; a file named on the command line
    (or confined by the MCP server) is the caller's explicit choice."""
    if not v.instruction_path:
        return read_text(default)
    p = Path(v.instruction_path)
    if not p.is_absolute() and not p.exists() and (project / p).exists():
        p = project / p
    return read_text(p)


def _variant_cfg(cfg: AgentConfig, v: Variant) -> AgentConfig:
    if v.model is None:
        return cfg
    return cfg.model_copy(update={"model": v.model, "mode": "prompt", "agent": None})


@dataclass
class Paired:
    """Two variants' results on the same cases, paired case by case (majority of k runs per case)."""

    per_case: list[CompareRow]
    a_summary: Summary
    b_summary: Summary
    a_scores: list[int]  # +1 right, 0 escalated, -1 wrong, in per_case order
    b_scores: list[int]
    b_over_a: Proof | None  # None when no case could be compared
    a_over_b: Proof | None
    dropped: list[str]
    dropped_reason: dict[str, str]


def pair_results(cases: list[Case], res_a: list[CaseResult], res_b: list[CaseResult], k: int) -> Paired:
    """Pair two result sets: cases with a missing or errored run in either variant are dropped."""
    ids = [c.id for c in cases]
    usable = complete_ids(ids, res_a, k) & complete_ids(ids, res_b, k)
    kept = [c for c in cases if c.id in usable]
    rows_a = {r.case_id: r for r in case_rows(kept, res_a, k)}
    rows_b = {r.case_id: r for r in case_rows(kept, res_b, k)}
    per_case: list[CompareRow] = []
    for c in kept:
        ra, rb = rows_a[c.id], rows_b[c.id]
        change = ("fixed" if ra.majority is not True and rb.majority is True
                  else "broken" if ra.majority is True and rb.majority is not True else "same")
        per_case.append(CompareRow(c.id, ra.expected, _NAMES[ra.majority], _NAMES[rb.majority],
                                   ra.answers, rb.answers, change, rb.flipping))
    maj_a = [rows_a[i.case_id].majority for i in per_case]
    maj_b = [rows_b[i.case_id].majority for i in per_case]
    sc_a, sc_b = [_SCORE[m] for m in maj_a], [_SCORE[m] for m in maj_b]
    failed = {r.case_id for r in errors(res_a + res_b)}
    dropped = [c.id for c in cases if c.id not in usable]
    return Paired(
        per_case=per_case, a_summary=summary(maj_a), b_summary=summary(maj_b), a_scores=sc_a, b_scores=sc_b,
        b_over_a=proven(sc_a, sc_b) if per_case else None,
        a_over_b=proven(sc_b, sc_a) if per_case else None,
        dropped=dropped, dropped_reason={i: "run failed" if i in failed else "not run" for i in dropped},
    )


async def compare(
    project_dir: Path,
    a: Variant,
    b: Variant,
    k: int = 3,
    *,
    max_spend: float | None = None,
    max_calls: int | None = None,
    concurrency: int = 10,
    ci_trust: bool = False,
    cases_file: str | None = None,
    resume: str | Path | None = None,
    shared_budget: bool = False,
) -> CompareReport:
    """Run both variants k times on the project's cases and compare them case by case.

    max_spend and max_calls apply separately to each variant. If a variant stops early the report is
    marked incomplete and covers only the cases both variants finished. With ``shared_budget`` max_spend covers
    A and B together and an unmeasurable reply stops the run (used by the MCP server). ``cases_file`` names a case file in
    metis/; ``resume`` reuses a compare run folder and is refused if any input changed since it started.
    """
    project = Path(project_dir)
    if a == b:
        raise UsageError("A and B are the same: give different instructions or models")
    if k < 1:
        raise UsageError("k must be at least 1")
    cfg = load_config(project)
    validate_scorer(cfg.scorer)
    default_inst = instruction_path(project, cfg.instruction_file, must_exist=False)
    inst_a = _read_instruction(project, a, default_inst)
    inst_b = _read_instruction(project, b, default_inst)
    cpath = cases_path(project, cases_file)
    cases = load_cases(cpath)
    if not cases:
        raise UsageError(f"metis/{cpath.name} has no cases")
    for v in (a, b):  # before any folder is made or call is paid
        preflight(_variant_cfg(cfg, v), project, ci_trust=ci_trust)

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    inputs = {"kind": "compare", "k": k, "cases_file": cpath.name, "cases": sha256_file(cpath),
              "agent.yaml": sha256_file(project / "metis" / "agent.yaml"),
              "a_model": a.model, "b_model": b.model,
              "a_instruction": digest(inst_a), "b_instruction": digest(inst_b)}
    if resume is not None:
        run_dir = resolve_run(project, str(resume), "compare")
        changed = changed_inputs(read_inputs(run_dir), inputs)
        if changed:
            raise UsageError(f"cannot resume {run_dir.name}: changed since it started: {', '.join(changed)}. "
                             "Start a new run instead.")
    else:
        run_dir = new_run_dir(project, "compare")
        write_inputs(run_dir, inputs)
    incomplete = False
    finished: list[list[CaseResult]] = []
    for name, v, inst in (("a", a, inst_a), ("b", b, inst_b)):
        if incomplete:  # the first variant stopped early: do not spend on the second
            finished.append([])
            continue
        vdir = run_dir / name
        vdir.mkdir(exist_ok=True)  # reused on --resume
        spend = max_spend
        if shared_budget and max_spend is not None:
            spend = max_spend - sum(r.cost_usd or 0.0 for done in finished for r in done)
            if spend <= 0:
                incomplete = True
                finished.append(load_results(vdir) if vdir.exists() else [])
                continue
        try:
            res = await run_cases(_variant_cfg(cfg, v), inst, cases, k, concurrency=concurrency,
                                  max_calls=max_calls, max_spend=spend, run_dir=vdir,
                                  project_dir=project, ci_trust=ci_trust, require_cost=shared_budget)
        except BudgetStop:
            incomplete = True
            res = load_results(vdir)
        finished.append(res)
    res_a, res_b = finished

    pr = pair_results(cases, res_a, res_b, k)
    per_case, sa, sb, p_ba, p_ab = pr.per_case, pr.a_summary, pr.b_summary, pr.b_over_a, pr.a_over_b
    rise = sb.wrong > sa.wrong
    dropped, reasons = pr.dropped, pr.dropped_reason
    both = res_a + res_b
    axis = ("instruction and model" if (a.instruction_path != b.instruction_path and a.model != b.model)
            else "model" if a.model != b.model else "instruction")
    report = CompareReport(
        a_label=_label(a, cfg), b_label=_label(b, cfg),
        axis=axis, k=k, n_cases=len(per_case), a_summary=sa, b_summary=sb,
        a_cost_per_1k=cost_per_1k(res_a) if res_a else None,
        b_cost_per_1k=cost_per_1k(res_b) if res_b else None,
        fixed=[r.case_id for r in per_case if r.change == "fixed"],
        broken=[r.case_id for r in per_case if r.change == "broken"],
        flipping=[r.case_id for r in per_case if r.flipping],
        dropped=dropped, dropped_reason=reasons,
        per_case=per_case, proof_b_over_a=p_ba, proof_a_over_b=p_ab, wrong_rise=rise,
        ci_fail=bool(p_ba is not None and rise and p_ba.p_wrong < ALPHA),
        unparsed=sum(r.status == "unparsed" for r in both),
        truncated=sum(r.status == "max_tokens" for r in both),
        errors=len(errors(both)),
        incomplete=incomplete, run_dir=run_dir,
        a_outside_allowed=outside_allowed(cfg, res_a), b_outside_allowed=outside_allowed(cfg, res_b),
        task=cfg.task,
    )
    if rise and p_ba is not None and p_ba.p_wrong >= ALPHA:
        report.warnings.append(
            f"wrong answers rose ({sa.wrong} to {sb.wrong} cases) but the rise is not significant "
            f"(McNemar p={p_ba.p_wrong:.3f}); not failing the gate.")
    skipped = len(cases) - len(per_case)
    if skipped and not incomplete:
        report.warnings.append(f"{skipped} case(s) left out: a run errored or is missing in one variant.")
    if len(cases) < MIN_CASES:
        report.warnings.append(
            f"fewer than {MIN_CASES} cases ({len(cases)}): small samples are noisy; add more labelled cases.")
    if incomplete:
        report.warnings.append("incomplete: stopped at a spend or call limit; the comparison covers only "
                               "cases both variants finished.")
    if incomplete or report.errors:
        report.warnings.append(f"resume with `{resume_command('compare', run_dir)}` (it reruns only what is "
                               "missing or failed).")
    return report
