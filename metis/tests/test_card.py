import json
import re

from metis.card import render_card, write_cases_csv
from metis.check import CaseRow, CheckReport, cost_per_1k
from metis.runs import CaseResult
from metis.scoring import Consistency, summary


def report(**kw):
    base = dict(
        model="m", k=3, n_cases=80, summary=summary([True, False, None]),
        consistency=Consistency(0.5, 0.25, ["c1"]), cost_per_1k=None, latency_p50=1.0, latency_p95=2.0,
        per_case=[CaseRow("c1", "A", ["A", "B", "ESCALATE"], 1, 1, 1, True)],
    )
    base.update(kw)
    return CheckReport(**base)


def res(cost, status="ok"):
    return CaseResult("c", 0, "A", "", status, True, None, None, cost, 0.1)


def test_card_cost_not_measured():
    r = report(cost_per_1k=cost_per_1k([res(None), res(0.001)]))
    assert r.cost_per_1k is None
    card = render_card(r, "check")
    assert "cost: not measured" in card["md"]
    assert json.loads(card["json"])["cost_per_1k"] is None


def test_cost_per_1k_values():
    assert cost_per_1k([res(0.001), res(0.003)]) == 2.0
    assert cost_per_1k([res(0.002), res(None, "error")]) == 2.0  # error rows are left out (row policy)


def test_card_self_reported():
    card = render_card(report(), "check")
    assert "self-reported" in card["md"] and "self-reported" in card["html"]


def test_card_warns_few_cases():
    r = report(n_cases=50, warnings=["fewer than 70 cases (50): noisy"])
    assert "fewer than 70 cases" in render_card(r, "check")["md"]


def test_card_status_counts_and_incomplete():
    md = render_card(report(unparsed=2, truncated=1, errors=4, incomplete=True), "check")["md"]
    for s in ("unparsed replies: 2", "truncated: 1", "errors: 4", "incomplete"):
        assert s in md


def test_card_no_deterministic_word():
    card = render_card(report(), "check")
    assert "determinis" not in card["md"].lower()
    assert "determinis" not in card["html"].lower()


def test_html_greys_only_and_escaped():
    r = report(model="<script>x</script>")
    h = render_card(r, "check")["html"]
    assert "<script>" not in h and "&lt;script&gt;" in h
    assert "http" not in h
    colours = re.findall(r"#([0-9a-fA-F]{6})\b", h)
    assert colours
    for c in colours:
        assert c[0:2].lower() == c[2:4].lower() == c[4:6].lower()


def test_cases_csv(tmp_path):
    p = tmp_path / "cases.csv"
    write_cases_csv(report(), p)
    lines = p.read_text().splitlines()
    assert lines[0] == "case_id,expected,answers,right_runs,wrong_runs,escalated_runs,flipping"
    assert lines[1] == "c1,A,A|B|ESCALATE,1,1,1,true"


def test_csv_formula_injection_and_pipes(tmp_path):
    import csv
    row = CaseRow("=A1", "-1", ['=HYPERLINK("http://x","y")', "a|b", "@x"], 0, 3, 0, True)
    p = tmp_path / "c.csv"
    write_cases_csv(report(per_case=[row]), p)
    cells = list(csv.reader(open(p, newline="")))[1]
    assert cells[0] == "'=A1" and cells[1] == "'-1"
    assert cells[2] == "'=HYPERLINK(\"http://x\",\"y\")|a\\|b|'@x"
    assert not list(tmp_path.glob("*.tmp"))


def test_no_vs_rows_when_vs_missing_or_incomplete():
    md = render_card(report(), "check")["md"]
    assert "vs " not in md and "frontier" not in md
    r = report(vs_model="big", vs_summary=summary([True]), vs_incomplete=True, shared_errors=None,
               wrong_cases=1, warnings=["vs run incomplete: comparison not reliable"])
    md = render_card(r, "check")["md"]
    assert "vs big: net" in md and "frontier" not in md and "comparison not reliable" in md


# ---- JSON card conforms to the hosted endpoint's bounds -------------------------------------------

def _walk_bounds(node, path=""):
    from metis import card as c
    if isinstance(node, dict):
        for k, v in node.items():
            if k in c._ID_LISTS:
                assert len(v) <= c.MAX_IDS and all(len(i) <= c.MAX_ID for i in v), k
            elif k == "warnings":
                assert len(v) <= c.MAX_WARNINGS and all(len(w) <= c.MAX_WARNING for w in v)
            elif k in ("model", "label", "axis"):
                assert len(v) <= c.MAX_SHORT, k
            elif k == "task":
                assert len(v) <= c.MAX_TASK
            else:
                _walk_bounds(v, f"{path}.{k}")
    elif isinstance(node, list):
        for x in node:
            _walk_bounds(x, path)


def test_json_card_trimmed_to_server_bounds():
    from metis import card as c
    r = report(model="m" * 500, task="t " * 200, warnings=["w" * 900] * 25,
               consistency=Consistency(0.5, 0.25, ["x" * 200 + str(i) for i in range(c.MAX_IDS + 50)]),
               outside_allowed=(3, ["y" * 100] * 3), vs_model="v" * 300)
    r.task = "t " * 200
    data = json.loads(render_card(r, "check")["json"])
    _walk_bounds(data)
    assert data["flipping_ids"][0].endswith("…") and len(data["flipping_ids"][0]) == c.MAX_ID
    assert len(data["flipping_ids"]) == c.MAX_IDS and len(data["warnings"]) == c.MAX_WARNINGS
    assert len(data["model"]) == c.MAX_SHORT and data["task"].endswith("...")
    # markdown keeps the full text (local only)
    assert "w" * 900 in render_card(r, "check")["md"]


def test_conform_covers_compare_shapes():
    from metis import card as c
    out = c._conform({"axis": "a" * 999, "a": {"label": "l" * 999},
                      "fixed_ids": ["i" * 99] * (c.MAX_IDS + 5), "b_outside_allowed": {"case_ids": ["z" * 99]}})
    _walk_bounds(out)
    assert len(out["fixed_ids"]) == c.MAX_IDS and len(out["a"]["label"]) == c.MAX_SHORT
