"""Run every case k times with bounded concurrency, spend and call limits, and resume."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from metis.cases import Case
from metis.config import AgentConfig
from metis import providers
from metis.endpoint import call_endpoint
from metis.errors import UsageError
from metis.prices import PRICES, cost_usd
from metis.providers import ProviderError, call_model
from metis.runs import CaseResult, append_result, load_results
from metis.scoring import validate_scorer, verdict
from metis.trust import TrustRequired, load_scorer, require_trust
from metis.wrapper import build_user_message, parse_answer

log = logging.getLogger("metis")


class BudgetStop(Exception):
    def __init__(self, spent: float, calls: int) -> None:
        super().__init__(f"stopped at the limit: {calls} calls, ${spent:.4f} spent; run again to resume")
        self.spent = spent
        self.calls = calls


def preflight(cfg: AgentConfig, project_dir: Path, *, ci_trust: bool, models: tuple[str | None, ...] = ()
              ) -> None:
    """Everything that must hold before the first paid call: the scorer is valid, prompt mode names a model,
    project code and remote endpoints are approved, and each model's provider env vars are set.

    ``models`` are extra prompt-mode models (``--vs``, compare variants). No network call is made."""
    validate_scorer(cfg.scorer)
    if cfg.mode == "prompt" and not cfg.model:
        raise UsageError("model is required in prompt mode")
    require_trust(Path(project_dir), cfg, ci_trust=ci_trust)
    wanted = [cfg.model] if cfg.mode == "prompt" else []
    for m in [*wanted, *models]:
        if m:
            providers.check_provider_env(m)


def _error_text(exc: BaseException) -> str:
    """A ProviderError's own message (Metis writes it and never puts a key in it); otherwise only the type."""
    if isinstance(exc, ProviderError):
        return f"ProviderError: {exc}"
    return type(exc).__name__


async def run_cases(
    cfg: AgentConfig,
    instruction: str,
    cases: list[Case],
    k: int,
    *,
    concurrency: int = 10,
    max_calls: int | None = None,
    max_spend: float | None = None,
    run_dir: Path,
    project_dir: Path | None = None,
    ci_trust: bool = False,
    require_cost: bool = False,
) -> list[CaseResult]:
    """Run each case k times. Results are appended to run_dir/results.jsonl as they finish.

    Pairs already in results.jsonl are skipped, so a rerun with the same run_dir resumes.
    Raises BudgetStop when max_calls or max_spend is reached (finished results are kept).

    Rows with status "error" are retried on resume; the latest row per (case_id, run) is returned.
    max_calls and max_spend are per invocation and reset on resume. max_spend can overshoot by up to
    `concurrency` in-flight calls. With ``require_cost`` a reply whose cost cannot be measured stops the run
    (BudgetStop), because max_spend could not be enforced. Use a fresh run_dir when the instruction or config changes:
    saved rows are reused as they are.
    """
    # Pre-flight: nothing below spends money until everything here passes.
    if k < 1 or concurrency < 1:
        raise UsageError("k and concurrency must be at least 1")
    project = Path(project_dir) if project_dir else Path.cwd()
    preflight(cfg, project, ci_trust=ci_trust)
    scorer_fn = load_scorer(project, cfg, ci_trust=ci_trust)

    prices = {**PRICES, **(cfg.prices or {})}
    done = {(r.case_id, r.run): r for r in load_results(run_dir) if r.status != "error"}
    pending = [(c, r) for c in cases for r in range(k) if (c.id, r) not in done]
    queue: asyncio.Queue = asyncio.Queue()
    for item in pending:
        queue.put_nowait(item)

    state = {"calls": 0, "spent": 0.0, "stop": False, "warned": False}
    new: list[CaseResult] = []

    async def one(case: Case, run: int) -> CaseResult:
        t0 = time.perf_counter()
        try:
            if cfg.mode == "endpoint":
                reply = await call_endpoint(cfg, instruction, case, project_dir=project, ci_trust=ci_trust)
            else:
                reply = await call_model(cfg.model, instruction, build_user_message(case, cfg.format),
                                         cfg.max_tokens)
        except (TrustRequired, UsageError):
            raise  # the project needs fixing: stop, do not record a row per case
        except Exception as exc:  # noqa: BLE001  any provider or agent failure is one "error" row
            log.warning("case %s run %d: call failed: %s", case.id, run, _error_text(exc))
            return CaseResult(case.id, run, "", "", "error", None, None, None, None,
                              time.perf_counter() - t0, _error_text(exc))
        latency = time.perf_counter() - t0
        cost = cost_usd(reply, prices)
        answer, reasoning, status = parse_answer(reply.text)
        if reply.stop == "max_tokens":
            status = "max_tokens"
        v = None
        if status == "ok":
            try:
                v = verdict(answer, case, cfg, scorer_fn)
            except (TrustRequired, UsageError):
                raise
            except Exception as exc:  # noqa: BLE001  a scorer crash is an "error" row, not a verdict
                log.warning("case %s run %d: scorer failed: %s", case.id, run, type(exc).__name__)
                return CaseResult(case.id, run, answer, reasoning, "error", None, reply.input_tokens,
                                  reply.output_tokens, cost, latency, f"scorer raised {type(exc).__name__}")
        return CaseResult(case.id, run, answer, reasoning, status, v, reply.input_tokens,
                          reply.output_tokens, cost, latency)

    async def worker() -> None:
        while not state["stop"]:
            if queue.empty():
                return
            if max_calls is not None and state["calls"] >= max_calls:
                state["stop"] = True
                return
            case, run = queue.get_nowait()
            state["calls"] += 1
            res = await one(case, run)
            append_result(run_dir, res)
            new.append(res)
            if res.cost_usd is not None:
                state["spent"] += res.cost_usd
            elif res.status != "error" and require_cost:
                log.warning("cost not measured for this reply; stopping because the spend cap must be enforced")
                state["stop"] = state["unmeasured"] = True
            elif res.status != "error" and not state["warned"]:
                state["warned"] = True
                log.warning("cost not measured for this model (unknown price or no usage reported); "
                            "max_spend cannot be enforced")
            if max_spend is not None and state["spent"] >= max_spend:
                state["stop"] = True

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, max(1, len(pending))))]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    if state["stop"] and (not queue.empty() or state.get("unmeasured")):
        raise BudgetStop(state["spent"], state["calls"])

    order = {c.id: i for i, c in enumerate(cases)}
    latest = {(r.case_id, r.run): r for r in [*done.values(), *new]}
    return sorted((r for r in latest.values() if r.case_id in order and r.run < k),
                  key=lambda r: (order[r.case_id], r.run))
