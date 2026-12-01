"""`metis optimise`: improve the instruction on training cases with the hosted rewriter, then prove it on
held-out cases. Runs on the user's machine with the user's own model key; the server only rewrites.

Never writes ``instruction.md``: the result is ``proposed_instruction.md`` in the run folder, for
`metis accept` to review and apply. Helpers live in ``metis.training``.
"""

from __future__ import annotations

import dataclasses
import logging
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from metis.card import _atomic_write
from metis.cases import Case, load_cases
from metis.check import case_rows, cost_per_1k
from metis.compare import Paired, pair_results
from metis.config import AgentConfig, load_config
from metis.errors import UsageError
from metis.projectfiles import cases_path, instruction_path, read_text
from metis.hosted import MAX_INSTRUCTION, HostedClient, HostedError, consent_lines, usage_line
from metis.optimise_files import PROOF_K, fit_dict, write_outputs
from metis.runner import BudgetStop, preflight
from metis.runs import CaseResult, load_results, new_run_dir, utc_now
from metis.scoring import Summary, outside_allowed, summary, validate_scorer
from metis.training import (CONSISTENCY_NOTE, Budget, TrainEval, agree_summary, build_evidence, estimate_calls,
                            estimate_usd, run_budgeted, score_train, split_cases)
from metis.trust import load_scorer
from metis.userconfig import UserConfig

log = logging.getLogger("metis")

GAP_WARN = 0.10


class NotStarted(UsageError):
    """The person declined at a prompt; nothing was spent."""


class ProviderErrors(UsageError):
    """Most baseline runs failed at the user's own provider; no session was opened (exit 2)."""


@dataclass
class SessionRun:
    index: int
    session_id: str
    idempotency_key: str
    selection_seed: int
    usage_line: str
    state_token: str | None = None
    history: list[dict] = dataclasses.field(default_factory=list)
    best_instruction: str = ""
    best_train: Summary | None = None
    best_generation: int = 0
    stop_reason: str = "not run"
    outcome: str = "abandoned"


@dataclass
class OptimiseReport:
    model: str
    n_train: int
    n_holdout: int
    split_seed: int
    generations: int
    candidates: int
    cons_k: int
    ensemble: int
    redacted: bool
    cheap: bool
    baseline_train: Summary
    best_train: Summary
    best_generation: int
    improved: bool  # a candidate beat the current instruction on the training cases
    sessions: list[SessionRun]
    paired: Paired | None  # holdout: a = current instruction, b = best
    baseline_cost_per_1k: float | None
    best_cost_per_1k: float | None
    vs_model: str | None
    vs_summary: Summary | None
    vs_cost_per_1k: float | None
    agree_summary: Summary | None  # ensemble: answer only when every member agrees
    incomplete: bool
    run_dir: Path
    usage_line: str
    estimated_calls: int
    calls: int
    spent: float
    warnings: list[str] = dataclasses.field(default_factory=list)
    outside_allowed: tuple[int, list[str]] | None = None  # proposed instruction on the holdout
    task: str = ""  # agent.yaml task, shown (first 80 characters) on the card
    created_utc: str = dataclasses.field(default_factory=utc_now)


def _ask(question: str) -> bool:
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


@dataclass
class _Ctx:
    cfg: AgentConfig
    project: Path
    run_dir: Path
    baseline: str
    train: list[Case]
    cons_k: int
    generations: int
    redact: bool
    cheap: bool
    budget: Budget
    client: HostedClient
    ci_trust: bool
    concurrency: int
    progress: Callable[[dict], None] | None = None  # told the run folder, then each finished generation

    async def run(self, instruction: str, cases: list[Case], k: int, sub: str,
                  cfg: AgentConfig | None = None) -> list[CaseResult]:
        return await run_budgeted(cfg or self.cfg, instruction, cases, k, self.run_dir / sub, self.budget,
                                  project_dir=self.project, ci_trust=self.ci_trust, concurrency=self.concurrency)

    async def train_eval(self, instruction: str, sub: str) -> TrainEval:
        (self.run_dir / sub).mkdir(parents=True)
        _atomic_write(self.run_dir / sub / "instruction.md", instruction)
        res = await self.run(instruction, self.train, self.cons_k, sub)
        return score_train(self.train, res, self.cons_k)



async def _rewrite(client: HostedClient, sid: str, token: str | None, evidence, task: str):  # noqa: ANN001
    try:
        return await client.rewrite(sid, token, evidence, task=task)
    except HostedError as exc:
        if exc.status != 502:
            raise
        log.warning("rewrite failed on the server; retrying once")
        return await client.rewrite(sid, token, evidence, task=task)


async def _evolve(ctx: _Ctx, s: SessionRun, base: TrainEval) -> None:
    """The generation loop for one session. Updates ``s`` as it goes, so a BudgetStop keeps the best so far."""
    rng = random.Random(s.selection_seed)
    cur_inst, cur_eval, token = ctx.baseline, base, s.state_token
    s.stop_reason = "finished"
    try:
        for gen in range(1, ctx.generations + 1):
            evidence = build_evidence(cur_inst, cur_eval, redact=ctx.redact, cheap=ctx.cheap, rng=rng)
            try:
                rw = await _rewrite(ctx.client, s.session_id, token, evidence, ctx.cfg.task)  # same task as open
            except HostedError as exc:
                if exc.status == 429 and exc.code == "cap_reached":
                    s.stop_reason = "cap_reached"
                    break
                if exc.status == 502:
                    s.history.append({"generation": gen, "skipped": "rewrite_failed"})
                    continue
                raise
            entry: dict = {"generation": gen, "candidates": [], "selected": None}
            scored: list[tuple[int, str, str, TrainEval]] = []
            for i, (text, tok) in enumerate(zip(rw.candidates, rw.state_tokens)):
                if not text.strip() or len(text) > MAX_INSTRUCTION:
                    entry["candidates"].append({"index": i, "skipped": "empty or over 12,000 characters"})
                    continue
                ev = await ctx.train_eval(text, f"train/s{s.index}-g{gen}-c{i}")
                scored.append((i, text, tok, ev))
                entry["candidates"].append({"index": i, **fit_dict(ev.summary)})
            if scored:
                i, text, tok, ev = max(scored, key=lambda c: (c[3].summary.fitness, -c[3].summary.wrong,
                                                               rng.random()))
                cur_inst, cur_eval, token = text, ev, tok
                entry["selected"] = i
                assert s.best_train is not None
                if ev.summary.fitness > s.best_train.fitness:
                    s.best_instruction, s.best_train, s.best_generation = text, ev.summary, gen
            elif rw.state_tokens:
                token = rw.state_tokens[0]
            entry["best_fitness"] = round(s.best_train.fitness, 4) if s.best_train else None
            s.history.append(entry)
            if ctx.progress:
                ctx.progress({"generation": gen, "of": ctx.generations, "best_fitness": entry["best_fitness"],
                              "calls": ctx.budget.calls, "spent": ctx.budget.spent})
        s.outcome = "completed"
    except BudgetStop:
        s.stop_reason, s.outcome = "spend or call limit", "completed"
        raise


async def _close_all(client: HostedClient, sessions: list[SessionRun]) -> None:
    for s in sessions:
        try:
            await client.close(s.session_id, s.outcome)
        except HostedError as exc:
            log.warning("could not close session %s: %s", s.session_id, exc.code)



async def optimise(
    project_dir: Path,
    *,
    generations: int | None = None,
    candidates: int = 2,
    consistency: bool = False,
    ensemble: int = 1,
    redact: bool = False,
    vs: str | None = None,
    cheap: bool = False,
    max_spend: float | None = None,
    max_calls: int | None = None,
    yes: bool = False,
    seed: int = 0,
    client: HostedClient | None = None,
    confirm: Callable[[str], bool] | None = None,
    out: Callable[[str], None] = print,
    concurrency: int = 10,
    ci_trust: bool = False,
    progress: Callable[[dict], None] | None = None,
) -> OptimiseReport:
    """Optimise the project's instruction. Before the "Start?" prompt only GET usage is called: no session is
    opened, so declining reserves nothing. The baseline training pass runs next, on the user's key, still with
    no session open; if more than half of its runs fail, ProviderErrors is raised and no session is opened.
    Each session then opens just before its own evolution; if an ensemble session after the first cannot open,
    the ensemble stops and the finished sessions are kept. Raises HostedError for service errors on the first
    session (open sessions are closed as abandoned), NotStarted if the person declines, and BudgetStop only if
    the limit hits during the baseline pass. Otherwise a spend or call limit gives a report marked incomplete."""
    project = Path(project_dir)
    cfg = load_config(project)
    validate_scorer(cfg.scorer)
    if cfg.mode == "prompt" and not cfg.model:
        raise UsageError("model is required in prompt mode")
    baseline = read_text(instruction_path(project, cfg.instruction_file))
    if len(baseline) > MAX_INSTRUCTION:
        raise UsageError(f"{cfg.instruction_file} is over {MAX_INSTRUCTION:,} characters; shorten it first")
    gens = generations or (8 if cfg.format == "fixed" else 6)
    if not 1 <= gens <= 10 or not 1 <= candidates <= 3 or not 1 <= ensemble <= 3:
        raise UsageError("generations must be 1-10, candidates 1-3 and ensemble 1-3")
    cases = load_cases(cases_path(project))
    train, holdout, weak = split_cases(cases, seed)
    cons_k = 2 if consistency else 1
    preflight(cfg, project, ci_trust=ci_trust, models=(vs,))  # before any call, prompt or session
    load_scorer(project, cfg, ci_trust=ci_trust)
    client = client or HostedClient()
    confirm = confirm or _ask

    usage = await client.usage()
    plan = usage.get("plan")
    if ensemble > 1 and not usage["features"]["ensemble"]:
        exc = HostedError(403, "feature_not_in_plan", "--ensemble")
        exc.plan = plan
        raise exc

    ucfg = UserConfig.load()
    scope = ucfg.optimise_consent(project)
    if scope is None or (scope == "redacted" and not redact):
        for line in consent_lines(redact, getattr(client, "base_url", None)):
            out(line)
        if not yes and not confirm("Send this for this project? [y/N] "):
            raise NotStarted("not started: nothing was sent")
        ucfg.set_optimise_consent(project, "redacted" if redact else "inputs")
        ucfg.save()

    est = estimate_calls(gens, candidates, len(train), cons_k, len(holdout), vs=bool(vs), ensemble=ensemble)
    vs_calls = PROOF_K * len(holdout) if vs else 0
    usd = estimate_usd(cfg, est - vs_calls, baseline, cases)
    if usd is not None and vs:
        vs_usd = estimate_usd(cfg.model_copy(update={"model": vs, "mode": "prompt", "agent": None}), vs_calls,
                              baseline, cases)
        usd = None if vs_usd is None else usd + vs_usd
    out(f"Split (seed {seed}): {len(train)} training cases, {len(holdout)} holdout cases.")
    cost = f", about ${usd:.2f} on your key (rough)" if usd is not None else ""
    out(f"Up to {est:,} model calls{cost}: {gens} generations x {candidates} candidates x "
        f"{len(train)} cases x {cons_k} run(s)" + (f" x {ensemble} sessions" if ensemble > 1 else "")
        + f", plus {PROOF_K} runs each of the current and best instruction on the holdout.")
    out("ThinkerWave: " + usage_line(usage, ensemble))
    if not yes and not confirm("Start? [y/N] "):
        raise NotStarted("not started: no model calls were made and no session was opened")

    model_name = cfg.model if cfg.mode == "prompt" and cfg.model else "endpoint"
    run_dir = new_run_dir(project, "optimise")
    ctx = _Ctx(cfg, project, run_dir, baseline, train, cons_k, gens, redact, cheap,
               Budget(max_spend, max_calls), client, ci_trust, concurrency, progress)
    if progress:
        progress({"run_dir": str(run_dir)})
    sessions: list[SessionRun] = []
    notes: list[str] = []
    incomplete = False
    # The baseline runs on the user's own key BEFORE any session opens: a broken key, model or endpoint must
    # never cost the person an optimise run. A BudgetStop here propagates with no session opened.
    base_eval = await ctx.train_eval(baseline, "train/baseline")
    rows = len(train) * cons_k
    if base_eval.error_rows * 2 > rows:
        raise ProviderErrors(f"provider errors: {base_eval.first_error} ({base_eval.error_rows} of {rows} "
                             "baseline runs failed). Fix the model or endpoint and run again; no optimise run "
                             "was used.")
    if base_eval.errors:
        notes.append(f"{base_eval.errors} training case(s) had a failed run in the baseline and were left out "
                     "of the training figures.")
    try:
        for e in range(ensemble):  # each session opens just before its own evolution
            key = uuid.uuid4().hex
            try:
                sess = await client.open_session(cfg.task, model_name, gens, candidates, e, key)
            except Exception as exc:  # noqa: BLE001  at e > 0 any failure keeps the sessions already finished
                if isinstance(exc, HostedError):
                    exc.plan = exc.plan or plan
                if e == 0:
                    raise
                why = exc.friendly() if isinstance(exc, HostedError) else type(exc).__name__
                notes.append(f"ensemble stopped after {e} of {ensemble} sessions: {why}")
                break
            s = SessionRun(e, sess.id, key, seed + 1000 * (e + 1), sess.usage_line, sess.state_token)
            sessions.append(s)
            if sess.usage_line:
                out(f"ThinkerWave: {sess.usage_line}")
            s.best_instruction, s.best_train = baseline, base_eval.summary
            s.history.append({"generation": 0, "instruction": "current", **fit_dict(base_eval.summary)})
            try:
                await _evolve(ctx, s, base_eval)
            except BudgetStop:
                incomplete = True
                break
    finally:
        await _close_all(client, sessions)

    assert base_eval is not None and sessions
    report = await _prove(ctx, sessions, base_eval, holdout, vs=vs, incomplete=incomplete, est=est,
                          seed=seed, ensemble=len(sessions), candidates=candidates)
    report.warnings += notes
    if weak:
        report.warnings.append(weak)
    write_outputs(report, ctx.baseline, cfg.instruction_file, train, holdout,
                  config={"model": cfg.model, "mode": cfg.mode, "format": cfg.format, "agent": cfg.agent})
    return report


async def _prove(ctx: _Ctx, sessions: list[SessionRun], base_eval: TrainEval, holdout: list[Case], *,
                 vs: str | None, incomplete: bool, est: int, seed: int, ensemble: int, candidates: int
                 ) -> OptimiseReport:
    best = max(sessions, key=lambda s: s.best_train.fitness if s.best_train else -1.0)
    assert best.best_train is not None
    results: dict[str, list[CaseResult]] = {}
    steps: list[tuple[str, str, int, AgentConfig]] = [("baseline", ctx.baseline, PROOF_K, ctx.cfg),
                                                      ("best", best.best_instruction, PROOF_K, ctx.cfg)]
    if vs:
        steps.append(("vs", ctx.baseline, PROOF_K,
                      ctx.cfg.model_copy(update={"model": vs, "mode": "prompt", "agent": None})))
    if ensemble > 1:
        steps += [(f"ens{s.index + 1}", s.best_instruction, 1, ctx.cfg) for s in sessions if s is not best]
    for name, inst, k, cfg in steps:
        if name == "best" and inst == ctx.baseline:  # nothing beat the current instruction: no second spend
            results[name] = results["baseline"]
            continue
        if incomplete:
            results[name] = []
            continue
        try:
            results[name] = await ctx.run(inst, holdout, k, f"proof/{name}", cfg)
        except BudgetStop:
            incomplete = True
            results[name] = load_results(ctx.run_dir / f"proof/{name}")
    paired = pair_results(holdout, results["baseline"], results["best"], PROOF_K) \
        if results["baseline"] and results["best"] else None
    vs_summary = vs_cost = None
    if vs and results.get("vs"):
        vs_summary = summary([r.majority for r in case_rows(holdout, results["vs"], PROOF_K)])
        vs_cost = cost_per_1k(results["vs"])
    agree = None
    if ensemble > 1 and not incomplete:
        members = [results["best"] if s is best else results[f"ens{s.index + 1}"] for s in sessions]
        agree = agree_summary(holdout, members)
    improved = best.best_instruction != ctx.baseline
    rep = OptimiseReport(
        model=ctx.cfg.model or ctx.cfg.agent or "endpoint", n_train=len(ctx.train), n_holdout=len(holdout),
        split_seed=seed, generations=ctx.generations, candidates=candidates, cons_k=ctx.cons_k,
        ensemble=ensemble, redacted=ctx.redact, cheap=ctx.cheap, baseline_train=base_eval.summary,
        best_train=best.best_train, best_generation=best.best_generation, improved=improved,
        sessions=sessions, paired=paired,
        baseline_cost_per_1k=cost_per_1k(results["baseline"]) if results["baseline"] else None,
        best_cost_per_1k=cost_per_1k(results["best"]) if results["best"] else None,
        vs_model=vs, vs_summary=vs_summary, vs_cost_per_1k=vs_cost, agree_summary=agree,
        incomplete=incomplete, run_dir=ctx.run_dir, usage_line=sessions[0].usage_line if sessions else "",
        estimated_calls=est, calls=ctx.budget.calls, spent=ctx.budget.spent,
        outside_allowed=outside_allowed(ctx.cfg, results["best"]),
        task=ctx.cfg.task,
    )
    w = rep.warnings
    if ctx.cons_k > 1:
        w.append(CONSISTENCY_NOTE)
    if ctx.redact:
        w.append("--redact: the rewriter saw no case inputs, which usually makes its rewrites weaker.")
    if not improved:
        w.append("no candidate beat the current instruction on the training cases; the proposal is unchanged.")
    if paired and improved:
        gap = best.best_train.fitness - paired.b_summary.fitness
        if gap > GAP_WARN:
            w.append(f"the best instruction scored {best.best_train.fitness:.2f} fitness on the training cases "
                     f"but {paired.b_summary.fitness:.2f} on the holdout: it may be fitted to the training "
                     "cases.")
    if paired and paired.dropped:
        w.append(f"{len(paired.dropped)} holdout case(s) left out of the proof: a run errored or is missing.")
    if any(s.stop_reason == "cap_reached" for s in sessions):
        w.append("the rewrite cap for this session was reached; stopped early.")
    if incomplete:
        w.append("incomplete: stopped at --max-spend or --max-calls.")
    return rep

