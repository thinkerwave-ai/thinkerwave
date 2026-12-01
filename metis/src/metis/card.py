"""Reliability card: markdown, JSON and HTML renderings of a CheckReport, plus the per-case CSV."""

from __future__ import annotations

import csv
import html
import io
import json
import os
from pathlib import Path
from string import Template
from typing import Literal

from metis.check import CheckReport
from metis.compare import CompareReport
from metis.scoring import outside_line

SELF_REPORTED = ("These figures are self-reported: measured by you, on your own labelled cases, "
                 "and not independently audited.")
TITLES = {"check": "Reliability card", "optimise": "Optimisation card", "compare": "Comparison card"}


# Bounds the hosted cards endpoint enforces on the JSON card (control-plane/cp/metis/cards.py in the
# private Metis repo: MAX_SHORT, MAX_TASK, MAX_IDS, MAX_ID, MAX_WARNINGS, MAX_WARNING, MAX_STR).
# Keep in step with the server. Only the JSON card is trimmed; markdown and HTML stay full text.
MAX_SHORT = 200   # model / label / axis
MAX_TASK = 80
MAX_IDS = 1000    # entries per id list
MAX_ID = 64
MAX_WARNINGS = 10
MAX_WARNING = 300
MAX_STR = 2000    # first_error (the server accepts then discards it)
_ID_LISTS = ("flipping_ids", "fixed_ids", "broken_ids", "case_ids")


def _clip(v: object, n: int) -> object:
    if not isinstance(v, str) or len(v) <= n:
        return v
    return v[:n - 1] + "\u2026"


def _conform(node: object) -> object:
    """Trim a JSON card to the hosted endpoint's bounds (recursively, by field name)."""
    if isinstance(node, list):
        return [_conform(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict = {}
    for k, v in node.items():
        if k in _ID_LISTS and isinstance(v, list):
            v = [_clip(str(i), MAX_ID) for i in v[:MAX_IDS]]
        elif k == "warnings" and isinstance(v, list):
            v = [_clip(str(w), MAX_WARNING) for w in v[:MAX_WARNINGS]]
        elif k in ("model", "label", "axis"):
            v = _clip(v, MAX_SHORT)
        elif k == "task" and isinstance(v, str):
            t = " ".join(v.split())
            v = t if len(t) <= MAX_TASK else t[:MAX_TASK - 3] + "..."
        elif k == "first_error":
            v = _clip(v, MAX_STR)
        else:
            v = _conform(v)
        out[k] = v
    return out


def _dumps(data: dict) -> str:
    return json.dumps(_conform(data), indent=2)


def _about(r) -> list[str]:  # noqa: ANN001  (any report)
    """task (first 80 characters), date (UTC) and Metis version: on every card."""
    from metis import __version__

    task = " ".join(str(getattr(r, "task", "") or "").split())
    if len(task) > 80:
        task = task[:77] + "..."
    out = [f"task: {task}"] if task else []
    return out + [f"date: {getattr(r, 'created_utc', '')}", f"Metis {__version__}"]


def _about_json(r) -> dict:  # noqa: ANN001
    from metis import __version__

    return {"task": getattr(r, "task", ""), "created_utc": getattr(r, "created_utc", ""),
            "metis_version": __version__}


def _cost(v: float | None) -> str:
    return "not measured" if v is None else f"${v:.4f} per 1k cases"


def _secs(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}s"


def _lines(r: CheckReport) -> list[tuple[str, str]]:
    s, c = r.summary, r.consistency
    out = [
        ("model", r.model),
        ("cases", f"{r.n_cases} x {r.k} runs"),
        ("right / wrong / escalated", f"{s.right} / {s.wrong} / {s.escalated}"),
        ("net (right - wrong)", str(s.net)),
        ("precision", f"{s.precision:.1%}"),
        ("same answer every run", f"{c.same_answer_rate:.1%}"),
        (f"right in all {r.k} runs", f"{c.pass_k:.1%}"),
        ("cost", _cost(r.cost_per_1k)),
        ("latency p50 / p95", f"{_secs(r.latency_p50)} / {_secs(r.latency_p95)}"),
        ("unparsed replies", str(r.unparsed)),
        ("truncated", str(r.truncated)),
        ("errors", str(r.errors) + (" (runs that failed are left out of every figure above)" if r.errors else "")),
    ]
    if r.errors:
        out.insert(6, ("cases with every run complete", f"{r.complete_cases} of {r.n_cases} "
                       "(the base of the two consistency lines)"))
    allowed = outside_line(r.outside_allowed)
    if allowed:
        name, _, value = allowed.partition(": ")
        out.append((name, value))
    if r.vs_model and r.vs_summary:
        v = r.vs_summary
        out += [
            (f"vs {r.vs_model}: right / wrong / escalated", f"{v.right} / {v.wrong} / {v.escalated}"),
            (f"vs {r.vs_model}: net", str(v.net)),
            (f"vs {r.vs_model}: cost", _cost(r.vs_cost_per_1k)),
        ]
    return out


def _allowed_json(found: tuple[int, list[str]] | None) -> dict | None:
    return None if found is None else {"count": found[0], "case_ids": found[1]}


def _flipping(r: CheckReport) -> list[str]:
    return [row.case_id for row in r.per_case if row.flipping]


def _shared_line(r: CheckReport) -> str | None:
    if not (r.vs_model and r.vs_summary) or r.vs_incomplete or r.shared_errors is None:
        return None
    return (f"Of the {r.wrong_cases} cases this model gets wrong, the frontier model "
            f"({r.vs_model}) also fails {r.shared_errors} of them.")


def _md(r: CheckReport, kind: str) -> str:
    out = [f"# Metis {TITLES[kind]}" + (" (incomplete)" if r.incomplete else ""), "", SELF_REPORTED, ""]
    out += [f"- {x}" for x in _about(r)] + [""]
    for k, v in _lines(r):
        out.append(f"- {k}: {v}")
    shared = _shared_line(r)
    if shared:
        out += ["", shared]
    flips = _flipping(r)
    if flips:
        out += ["", "Cases that flip between runs: " + ", ".join(flips)]
    if r.warnings:
        out += [""] + [f"Warning: {w}" for w in r.warnings]
    return "\n".join(out) + "\n"


def _json(r: CheckReport, kind: str) -> str:
    s, c = r.summary, r.consistency
    data = {
        "kind": kind,
        "self_reported": True,
        **_about_json(r),
        "incomplete": r.incomplete,
        "model": r.model,
        "k": r.k,
        "n_cases": r.n_cases,
        "right": s.right, "wrong": s.wrong, "escalated": s.escalated,
        "net": s.net, "precision": s.precision,
        "same_answer_rate": c.same_answer_rate, "pass_k": c.pass_k,
        "flipping_ids": c.flipping_ids,
        "cost_per_1k": r.cost_per_1k,
        "latency_p50": r.latency_p50, "latency_p95": r.latency_p95,
        "unparsed": r.unparsed, "truncated": r.truncated, "errors": r.errors,
        "first_error": r.first_error, "complete_cases": r.complete_cases,
        "outside_allowed": _allowed_json(r.outside_allowed),
        "vs": ({"model": r.vs_model, "performed": False, "vs_incomplete": True} if r.vs_skipped
               else None if not r.vs_summary else {
            "model": r.vs_model, "performed": True, "vs_incomplete": r.vs_incomplete,
            "right": r.vs_summary.right, "wrong": r.vs_summary.wrong,
            "escalated": r.vs_summary.escalated, "net": r.vs_summary.net,
            "cost_per_1k": r.vs_cost_per_1k, "shared_errors": r.shared_errors,
            "wrong_cases": r.wrong_cases,
        }),
        "warnings": r.warnings,
    }
    return _dumps(data)


def _html(r: CheckReport, kind: str) -> str:
    e = html.escape
    rows = "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in _lines(r))
    extra = "".join(f"<p>{e(x)}</p>" for x in _about(r))
    shared = _shared_line(r)
    if shared:
        extra += f"<p>{e(shared)}</p>"
    flips = _flipping(r)
    if flips:
        extra += "<p>Cases that flip between runs: " + e(", ".join(flips)) + "</p>"
    for w in r.warnings:
        extra += f"<p class=\"warn\">Warning: {e(w)}</p>"
    title = f"Metis {TITLES[kind]}" + (" (incomplete)" if r.incomplete else "")
    tpl = Template((Path(__file__).parent / "templates" / "card.html").read_text(encoding="utf-8"))
    return tpl.substitute(title=e(title), note=e(SELF_REPORTED), rows=rows, extra=extra)


def _verdict(flag: bool, detail: str) -> str:
    return ("proven" if flag else "not proven yet") + f" ({detail})"


def _proof_lines(r: CompareReport) -> list[str]:
    out: list[str] = []
    if r.proof_b_over_a is None or r.proof_a_over_b is None:
        return ["Nothing to compare: no case finished in both variants."]
    if r.incomplete:
        part = f"on {r.n_cases} of {r.n_cases + len(r.dropped)} cases (incomplete) — not a proof"
        return [f"B scores higher than A (net): {part}", f"B has fewer wrong answers than A: {part}",
                f"A scores higher than B (net): {part}", f"A has fewer wrong answers than B: {part}"]
    for hi, lo, p in (("B", "A", r.proof_b_over_a), ("A", "B", r.proof_a_over_b)):
        out.append(f"{hi} scores higher than {lo} (net): "
                   + _verdict(p.improvement, f"95% CI on net change per case {p.ci[0]:+.3f} to {p.ci[1]:+.3f}"))
        out.append(f"{hi} has fewer wrong answers than {lo}: "
                   + _verdict(p.fewer_wrong, f"McNemar exact p={p.p_wrong:.3f}"))
    return out


def _compare_table(r: CompareReport) -> list[tuple[str, str, str]]:
    a, b = r.a_summary, r.b_summary
    return [
        ("right (case majority)", str(a.right), str(b.right)),
        ("wrong (case majority)", str(a.wrong), str(b.wrong)),
        ("escalated (case majority)", str(a.escalated), str(b.escalated)),
        ("net (right - wrong)", str(a.net), str(b.net)),
        ("precision", f"{a.precision:.1%}", f"{b.precision:.1%}"),
        ("cost", _cost(r.a_cost_per_1k), _cost(r.b_cost_per_1k)),
    ]


def _compare_lists(r: CompareReport) -> list[str]:
    def ids(v: list[str]) -> str:
        return ", ".join(v) if v else "none"
    return [f"Fixed by B ({len(r.fixed)}): {ids(r.fixed)}",
            f"Broken by B ({len(r.broken)}): {ids(r.broken)}",
            f"Cases that flip between runs in B ({len(r.flipping)}): {ids(r.flipping)}"]


def _compare_head(r: CompareReport) -> str:
    return f"{r.n_cases} cases x {r.k} runs, compared by {r.axis}; each case counts as its majority outcome"


def _compare_md(r: CompareReport) -> str:
    out = ["# Metis Comparison card" + (" (incomplete)" if r.incomplete else ""), "", SELF_REPORTED, ""]
    out += [f"- {x}" for x in _about(r)] + [
           f"- A: {r.a_label}", f"- B: {r.b_label}", f"- {_compare_head(r)}", "",
           "| | A | B |", "|---|---|---|"]
    out += [f"| {k} | {x} | {y} |" for k, x, y in _compare_table(r)]
    out += [""] + [f"- {x}" for x in _compare_lists(r)] + [""] + [f"- {x}" for x in _proof_lines(r)]
    out += ["", f"unparsed replies: {r.unparsed}; truncated: {r.truncated}; errors: {r.errors}"]
    out += [f"{x}" for x in _compare_allowed(r)]
    if r.warnings:
        out += [""] + [f"Warning: {w}" for w in r.warnings]
    return "\n".join(out) + "\n"


def _compare_allowed(r: CompareReport) -> list[str]:
    out = []
    for name, found in (("A", r.a_outside_allowed), ("B", r.b_outside_allowed)):
        line = outside_line(found)
        if line:
            out.append(f"{name}: {line}")
    return out


def _compare_json(r: CompareReport) -> str:
    def proof(p):
        return None if p is None else {"improvement": p.improvement, "fewer_wrong": p.fewer_wrong,
                                       "ci": list(p.ci), "p_wrong": p.p_wrong}
    def summ(s):
        return {"right": s.right, "wrong": s.wrong, "escalated": s.escalated, "net": s.net,
                "precision": s.precision}
    return _dumps({
        "kind": "compare", "self_reported": True, **_about_json(r), "incomplete": r.incomplete, "axis": r.axis,
        "k": r.k, "n_cases": r.n_cases,
        "a": {"label": r.a_label, **summ(r.a_summary), "cost_per_1k": r.a_cost_per_1k},
        "b": {"label": r.b_label, **summ(r.b_summary), "cost_per_1k": r.b_cost_per_1k},
        "fixed_ids": r.fixed, "broken_ids": r.broken, "flipping_ids": r.flipping,
        "b_over_a": proof(r.proof_b_over_a), "a_over_b": proof(r.proof_a_over_b),
        "wrong_rise": r.wrong_rise, "ci_fail": r.ci_fail,
        "unparsed": r.unparsed, "truncated": r.truncated, "errors": r.errors, "warnings": r.warnings,
        "a_outside_allowed": _allowed_json(r.a_outside_allowed),
        "b_outside_allowed": _allowed_json(r.b_outside_allowed),
    })


def _compare_html(r: CompareReport) -> str:
    e = html.escape
    rows = (f"<tr><th></th><th>A: {e(r.a_label)}</th><th>B: {e(r.b_label)}</th></tr>"
            + "".join(f"<tr><th>{e(k)}</th><td>{e(x)}</td><td>{e(y)}</td></tr>"
                      for k, x, y in _compare_table(r)))
    extra = "".join(f"<p>{e(x)}</p>" for x in _about(r)) + f"<p>{e(_compare_head(r))}</p>"
    extra += "".join(f"<p>{e(x)}</p>" for x in _compare_lists(r) + _proof_lines(r) + _compare_allowed(r))
    extra += "".join(f"<p class=\"warn\">Warning: {e(w)}</p>" for w in r.warnings)
    title = "Metis Comparison card" + (" (incomplete)" if r.incomplete else "")
    tpl = Template((Path(__file__).parent / "templates" / "card.html").read_text(encoding="utf-8"))
    return tpl.substitute(title=e(title), note=e(SELF_REPORTED), rows=rows, extra=extra)


# ---- optimise ----------------------------------------------------------------------------------

def _opt_head(r) -> list[str]:  # noqa: ANN001  (an OptimiseReport; imported lazily to avoid a cycle)
    out = [f"model: {r.model}",
           f"{r.n_train} training cases, {r.n_holdout} holdout cases (split seed {r.split_seed})",
           f"{r.generations} generations x {r.candidates} candidates, {r.cons_k} run(s) per training case"
           + (f", {r.ensemble} independent sessions" if r.ensemble > 1 else ""),
           f"training fitness (right + 0.5 x escalated) / n: current {r.baseline_train.fitness:.3f}, "
           f"best {r.best_train.fitness:.3f} (generation {r.best_generation})"]
    if r.paired is not None:
        out.append(f"holdout: {len(r.paired.per_case)} cases x 3 runs each; each case counts as its "
                   "majority outcome")
    allowed = outside_line(getattr(r, "outside_allowed", None))
    if allowed:
        out.append(f"proposed instruction on the holdout: {allowed}")
    return out


def _opt_table(r) -> tuple[list[str], list[tuple[str, ...]]]:  # noqa: ANN001
    cols = ["current", "proposed"]
    p = r.paired
    if p is None:
        return cols, []
    sums = [p.a_summary, p.b_summary]
    costs = [r.baseline_cost_per_1k, r.best_cost_per_1k]
    if r.vs_summary is not None:
        cols.append(f"{r.vs_model} (current instruction)")
        sums.append(r.vs_summary)
        costs.append(r.vs_cost_per_1k)
    if r.agree_summary is not None:
        cols.append(f"agree-or-escalate ({r.ensemble} instructions)")
        sums.append(r.agree_summary)
        costs.append(None)
    rows = [("right", *[str(s.right) for s in sums]),
            ("wrong", *[str(s.wrong) for s in sums]),
            ("escalated", *[str(s.escalated) for s in sums]),
            ("net (right - wrong)", *[str(s.net) for s in sums]),
            ("precision", *[f"{s.precision:.1%}" for s in sums]),
            ("cost", *[_cost(c) if i < 2 + (r.vs_summary is not None) else f"about {r.ensemble}x one call"
                       for i, c in enumerate(costs)])]
    return cols, rows


def _opt_proof(r) -> list[str]:  # noqa: ANN001
    p = r.paired
    if p is None or p.b_over_a is None:
        return ["No proof: the holdout runs did not finish."]
    b = p.b_over_a
    if r.incomplete:
        part = f"on {len(p.per_case)} of {r.n_holdout} cases (incomplete) — not a proof"
        return [f"Proposed scores higher than current (net): {part}",
                f"Proposed has fewer wrong answers than current: {part}"]
    out = ["Proposed scores higher than current (net): "
           + _verdict(b.improvement, f"95% CI on net change per case {b.ci[0]:+.3f} to {b.ci[1]:+.3f}"),
           "Proposed has fewer wrong answers than current: "
           + _verdict(b.fewer_wrong, f"McNemar exact p={b.p_wrong:.3f}")]
    if r.agree_summary is not None:
        a = r.agree_summary
        out.append(f"Agree-or-escalate: answer only when all {r.ensemble} instructions agree (one run each); "
                   f"precision {a.precision:.1%}, {a.escalated} of {a.n} escalated.")
    return out


def _opt_md(r) -> str:  # noqa: ANN001
    out = ["# Metis Optimisation card" + (" (incomplete)" if r.incomplete else ""), "", SELF_REPORTED, ""]
    out += [f"- {x}" for x in _about(r) + _opt_head(r)]
    cols, rows = _opt_table(r)
    if rows:
        out += ["", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        out += ["| " + " | ".join(row) + " |" for row in rows]
    out += [""] + [f"- {x}" for x in _opt_proof(r)]
    if r.warnings:
        out += [""] + [f"Warning: {w}" for w in r.warnings]
    out += ["", "instruction.md was not changed. Review proposed_instruction.md, then run `metis accept`."]
    return "\n".join(out) + "\n"


def _opt_json(r) -> str:  # noqa: ANN001
    def summ(s):
        return None if s is None else {"right": s.right, "wrong": s.wrong, "escalated": s.escalated,
                                       "net": s.net, "precision": s.precision, "fitness": s.fitness}
    p = r.paired
    b = p.b_over_a if p else None
    return _dumps({
        "kind": "optimise", "self_reported": True, **_about_json(r), "incomplete": r.incomplete, "model": r.model,
        "n_train": r.n_train, "n_holdout": r.n_holdout, "split_seed": r.split_seed,
        "generations": r.generations, "candidates": r.candidates, "cons_k": r.cons_k, "ensemble": r.ensemble,
        "train": {"current": summ(r.baseline_train), "best": summ(r.best_train),
                  "best_generation": r.best_generation},
        "holdout": None if p is None else {
            "n_cases": len(p.per_case), "k": 3, "current": summ(p.a_summary), "proposed": summ(p.b_summary),
            "current_cost_per_1k": r.baseline_cost_per_1k, "proposed_cost_per_1k": r.best_cost_per_1k},
        "proof": None if b is None else {"improvement": b.improvement, "fewer_wrong": b.fewer_wrong,
                                         "ci": list(b.ci), "p_wrong": b.p_wrong},
        "vs": None if r.vs_summary is None else {"model": r.vs_model, **summ(r.vs_summary),
                                                 "cost_per_1k": r.vs_cost_per_1k},
        "agree_or_escalate": summ(r.agree_summary),
        "outside_allowed": _allowed_json(getattr(r, "outside_allowed", None)),
        "warnings": r.warnings,
    })


def _opt_html(r) -> str:  # noqa: ANN001
    e = html.escape
    cols, rows = _opt_table(r)
    table = ("<tr><th></th>" + "".join(f"<th>{e(c)}</th>" for c in cols) + "</tr>"
             + "".join("<tr><th>" + e(row[0]) + "</th>" + "".join(f"<td>{e(x)}</td>" for x in row[1:])
                       + "</tr>" for row in rows))
    extra = "".join(f"<p>{e(x)}</p>" for x in _about(r) + _opt_head(r) + _opt_proof(r))
    extra += "".join(f"<p class=\"warn\">Warning: {e(w)}</p>" for w in r.warnings)
    extra += "<p>instruction.md was not changed. Review proposed_instruction.md, then run metis accept.</p>"
    title = "Metis Optimisation card" + (" (incomplete)" if r.incomplete else "")
    tpl = Template((Path(__file__).parent / "templates" / "card.html").read_text(encoding="utf-8"))
    return tpl.substitute(title=e(title), note=e(SELF_REPORTED), rows=table, extra=extra)


def render_card(report: CheckReport | CompareReport | object, kind: Literal["check", "optimise", "compare"]
                ) -> dict[str, str]:
    if kind == "compare":
        assert isinstance(report, CompareReport)
        return {"md": _compare_md(report), "json": _compare_json(report), "html": _compare_html(report)}
    if kind == "optimise" and not isinstance(report, CheckReport):
        return {"md": _opt_md(report), "json": _opt_json(report), "html": _opt_html(report)}
    assert isinstance(report, CheckReport)
    return {"md": _md(report, kind), "json": _json(report, kind), "html": _html(report, kind)}


def _cell(v: object) -> str:
    """Neutralise spreadsheet formulas: a leading = + - @ tab or CR gets a leading apostrophe."""
    t = str(v)
    return "'" + t if t[:1] in ("=", "+", "-", "@", "\t", "\r") else t


def _atomic_write(path: Path, text: str, newline: str | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline=newline, encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_card_files(report: CheckReport | CompareReport | object, kind: str, run_dir: Path) -> dict[str, str]:
    """Write card.md/json/html and cases.csv into run_dir, each atomically. Returns the card texts."""
    card = render_card(report, kind)  # type: ignore[arg-type]
    for ext in ("md", "json", "html"):
        _atomic_write(run_dir / f"card.{ext}", card[ext])
    if isinstance(report, CompareReport):
        write_compare_csv(report, run_dir / "cases.csv")
    elif kind == "optimise" and not isinstance(report, CheckReport):
        if report.paired is not None:  # holdout per case: A = current instruction, B = proposed
            write_compare_csv(report.paired, run_dir / "cases.csv")  # type: ignore[arg-type]
    else:
        write_cases_csv(report, run_dir / "cases.csv")
    return card


def write_compare_csv(report: CompareReport, path: Path) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case_id", "expected", "a_outcome", "b_outcome", "change", "a_answers", "b_answers",
                "flipping_in_b"])
    for r in report.per_case:
        join = lambda xs: "|".join(_cell(a.replace("|", "\\|")) for a in xs)  # noqa: E731
        w.writerow([_cell(r.case_id), _cell(r.expected), r.a_outcome, r.b_outcome, r.change,
                    join(r.a_answers), join(r.b_answers), "true" if r.flipping else "false"])
    _atomic_write(Path(path), buf.getvalue(), newline="")


def write_cases_csv(report: CheckReport, path: Path) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case_id", "expected", "answers", "right_runs", "wrong_runs", "escalated_runs", "flipping"])
    for row in report.per_case:
        answers = "|".join(_cell(a.replace("|", "\\|")) for a in row.answers)
        w.writerow([_cell(row.case_id), _cell(row.expected), answers, row.right_runs, row.wrong_runs,
                    row.escalated_runs, "true" if row.flipping else "false"])
    _atomic_write(Path(path), buf.getvalue(), newline="")
