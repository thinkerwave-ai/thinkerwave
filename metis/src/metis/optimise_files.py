"""Files an optimise run writes into its run folder. Never touches instruction.md."""

from __future__ import annotations

import difflib
import hashlib
import json
from typing import TYPE_CHECKING

from metis.card import _atomic_write, _opt_proof, write_card_files
from metis.cases import Case
from metis.training import CONSISTENCY_NOTE

if TYPE_CHECKING:
    from metis.optimise import OptimiseReport

PROOF_K = 3


def fit_dict(s) -> dict:  # noqa: ANN001  (a Summary)
    return {"fitness": round(s.fitness, 4), "right": s.right, "wrong": s.wrong, "escalated": s.escalated}


def write_outputs(rep: OptimiseReport, baseline: str, instruction_file: str, train: list[Case],
                  holdout: list[Case], config: dict | None = None) -> None:
    """proposed_instruction.md (+ ensemble members), instruction.diff, the card files and optimise.json."""
    d = rep.run_dir
    best = max(rep.sessions, key=lambda s: s.best_train.fitness if s.best_train else -1.0)
    _atomic_write(d / "proposed_instruction.md", best.best_instruction)
    diff = difflib.unified_diff(baseline.splitlines(keepends=True),
                                best.best_instruction.splitlines(keepends=True),
                                fromfile=f"metis/{instruction_file}", tofile="proposed_instruction.md")
    _atomic_write(d / "instruction.diff", "".join(diff))
    if rep.ensemble > 1:
        for s in rep.sessions:
            _atomic_write(d / f"proposed_instruction.ens{s.index + 1}.md", s.best_instruction)
    write_card_files(rep, "optimise", d)
    p = rep.paired
    meta = {
        "kind": "optimise",
        "split_seed": rep.split_seed,
        "train_ids": [c.id for c in train],
        "holdout_ids": [c.id for c in holdout],
        "baseline_sha256": hashlib.sha256(baseline.encode("utf-8")).hexdigest(),
        "instruction_file": instruction_file,
        # what `metis accept` checks against the current agent.yaml: the proof holds only for this setup
        "config": config,
        "model": rep.model, "generations": rep.generations, "candidates": rep.candidates,
        "cons_k": rep.cons_k, "consistency_note": CONSISTENCY_NOTE if rep.cons_k > 1 else None,
        "ensemble": rep.ensemble, "redacted": rep.redacted, "cheap": rep.cheap,
        "incomplete": rep.incomplete, "estimated_calls": rep.estimated_calls,
        "calls": rep.calls, "spent_usd": rep.spent,
        "sessions": [{"index": s.index, "session_id": s.session_id, "idempotency_key": s.idempotency_key,
                      "selection_seed": s.selection_seed, "usage_line": s.usage_line,
                      "outcome": s.outcome, "stop_reason": s.stop_reason,
                      "best_generation": s.best_generation, "generations": s.history} for s in rep.sessions],
        "proof": None if p is None else {
            "k": PROOF_K, "n_cases": len(p.per_case), "dropped": p.dropped,
            "baseline": fit_dict(p.a_summary) | {"net": p.a_summary.net},
            "best": fit_dict(p.b_summary) | {"net": p.b_summary.net},
            "improvement": p.b_over_a.improvement if p.b_over_a else None,
            "fewer_wrong": p.b_over_a.fewer_wrong if p.b_over_a else None,
            "ci": list(p.b_over_a.ci) if p.b_over_a else None,
            "p_wrong": p.b_over_a.p_wrong if p.b_over_a else None,
            # the current instruction proven better than the proposal (a regression)
            "worse": bool(p.a_over_b and (p.a_over_b.improvement or p.a_over_b.fewer_wrong)),
        },
        "proof_lines": _opt_proof(rep),
        "warnings": rep.warnings,
    }
    _atomic_write(d / "optimise.json", json.dumps(meta, indent=2))
