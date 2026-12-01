import asyncio
import json
import re
import xml.etree.ElementTree as ET

import pytest

from metis import runner
from metis.card import render_card, write_card_files
from metis.cli import main
from metis.compare import Variant, compare
from metis.errors import UsageError
from metis.junit import write_junit
from metis.providers import ModelReply

ESC = "ESCALATE"


def make_project(tmp_path, n=8, ids=None, yaml="task: classify support tickets into a priority\nmodel: cheap\n"):
    d = tmp_path / "metis"
    d.mkdir()
    (d / "agent.yaml").write_text(yaml)
    (d / "instruction.md").write_text("base")
    (d / "a.md").write_text("INST-A")
    (d / "b.md").write_text("INST-B")
    ids = ids or [str(i) for i in range(1, n + 1)]
    (d / "cases.jsonl").write_text("".join(
        json.dumps({"id": cid, "input": f"in{i}", "expected": "A"}) + "\n" for i, cid in enumerate(ids, 1)))
    return tmp_path


def install(monkeypatch, behaviour):
    """behaviour maps (model, system) -> {case number: answer}; unlisted cases answer A."""
    calls: dict[tuple, int] = {}

    async def fake(model, system, user, max_tokens):
        n = user.split("in")[1].split()[0]
        key = (model, system, n)
        calls[key] = calls.get(key, 0) + 1
        spec = behaviour.get((model, system), {}).get(n, "A")
        ans = spec[calls[key] - 1] if isinstance(spec, list) else spec
        return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn", 100, 10, model)
    monkeypatch.setattr(runner, "call_model", fake)


def run(proj, a, b, k=1, **kw):
    return asyncio.run(compare(proj, a, b, k, **kw))


def inst(name, proj):
    return Variant(instruction_path=proj / "metis" / name)


def test_fixed_broken_lists(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install(monkeypatch, {("cheap", "INST-A"): {"1": "B", "2": "B", "3": "B"},
                          ("cheap", "INST-B"): {"3": "B", "4": "B", "5": ESC}})
    r = run(proj, inst("a.md", proj), inst("b.md", proj))
    assert r.fixed == ["1", "2"]
    assert r.broken == ["4", "5"]  # 5: right -> escalated counts as broken
    assert r.n_cases == 8 and r.a_summary.wrong == 3 and r.b_summary.wrong == 2
    assert r.wrong_rise is False and r.ci_fail is False
    assert r.proof_b_over_a is not None and r.proof_a_over_b is not None


def test_case_outcome_is_majority_and_flipping_is_in_b(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=3)
    install(monkeypatch, {("cheap", "INST-A"): {"1": "B"},
                          ("cheap", "INST-B"): {"1": ["A", "A", "B"], "2": ["A", "B", "B"], "3": ["A", "B", ESC]}})
    r = run(proj, inst("a.md", proj), inst("b.md", proj), k=3)
    assert r.fixed == ["1"]  # majority right in B despite one wrong run
    assert r.broken == ["2", "3"]  # 2: majority wrong; 3: a three-way tie is escalated; A was right on both
    assert r.flipping == ["1", "2", "3"]
    rows = {x.case_id: x for x in r.per_case}
    assert rows["3"].b_outcome == "escalated"


def test_model_variants_and_fresh_run_dirs(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install(monkeypatch, {("big", "base"): {}, ("cheap", "base"): {"1": "B"}})
    r = run(proj, Variant(model="cheap"), Variant(model="big"))
    assert r.axis == "model" and r.fixed == ["1"]
    assert (r.run_dir / "a" / "results.jsonl").exists() and (r.run_dir / "b" / "results.jsonl").exists()


def test_identical_variants_rejected(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install(monkeypatch, {})
    with pytest.raises(UsageError):
        run(proj, Variant(), Variant())


def test_errored_cases_left_out(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=3)
    from metis.providers import ProviderError

    async def fake(model, system, user, max_tokens):
        if system == "INST-B" and "in2" in user:
            raise ProviderError("down")
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", 1, 1, model)
    monkeypatch.setattr(runner, "call_model", fake)
    r = run(proj, inst("a.md", proj), inst("b.md", proj))
    assert r.n_cases == 2 and r.errors == 1
    assert any("left out" in w for w in r.warnings)


def test_budget_stop_incomplete(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install(monkeypatch, {})
    r = run(proj, inst("a.md", proj), inst("b.md", proj), max_calls=3, concurrency=1)
    assert r.incomplete and r.ci_fail is False
    assert not (r.run_dir / "b" / "results.jsonl").exists()  # B was not started
    assert main(["compare", "--a-instruction", str(proj / "metis/a.md"), "--b-instruction",
                 str(proj / "metis/b.md"), "--k", "1", "--max-calls", "3", "--ci", "--project", str(proj)]) == 3


def cli(proj, *extra):
    return main(["compare", "--a-instruction", str(proj / "metis/a.md"), "--b-instruction",
                 str(proj / "metis/b.md"), "--k", "1", "--project", str(proj), *extra])


def test_ci_exit_codes(tmp_path, monkeypatch, capsys):
    proj = make_project(tmp_path)
    # B wrong on 6 cases A got right: p = 2 * (1/2)^6 = 0.031 < 0.05
    install(monkeypatch, {("cheap", "INST-B"): {str(i): "B" for i in range(1, 7)}})
    assert cli(proj, "--ci") == 1
    assert "FAIL" in capsys.readouterr().err
    assert cli(proj) == 0  # without --ci the outcome never fails the run

    # B wrong on 2 cases: p = 0.5, a rise that is not significant: pass with a warning
    install(monkeypatch, {("cheap", "INST-B"): {"1": "B", "2": "B"}})
    assert cli(proj, "--ci") == 0
    assert "warning: wrong answers rose" in capsys.readouterr().err

    # error: no agent.yaml
    assert main(["compare", "--a-model", "x", "--b-model", "y", "--ci", "--project", str(tmp_path / "nope")]) == 2
    # error: nothing to compare
    assert main(["compare", "--ci", "--project", str(proj)]) == 2


def test_fewer_wrong_never_fails_ci(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install(monkeypatch, {("cheap", "INST-A"): {str(i): "B" for i in range(1, 7)}})
    assert cli(proj, "--ci") == 0


def test_junit_valid(tmp_path, monkeypatch):
    ids = ["c<1>&", "b\"2'", "3", "4", "5"]
    proj = make_project(tmp_path, ids=ids)
    install(monkeypatch, {("cheap", "INST-A"): {"2": "B"}, ("cheap", "INST-B"): {"1": "B", "3": ESC, "2": ESC}})
    out = tmp_path / "out" / "junit.xml"
    assert cli(proj, "--junit", str(out)) == 0
    root = ET.parse(out).getroot()
    cases = root.findall("testcase")
    assert [c.get("name") for c in cases] == ids
    assert all(c.get("classname") == "metis.compare" for c in cases)
    failing = [c.get("name") for c in cases if c.find("failure") is not None]
    assert failing == ["c<1>&", "3"]  # broken only; case 2 wrong->escalated is not a failure
    assert root.get("tests") == "5" and root.get("failures") == "2"


def test_junit_strips_control_chars(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=2, ids=["a\x01b", "2"])
    install(monkeypatch, {})
    r = run(proj, inst("a.md", proj), inst("b.md", proj))
    p = tmp_path / "j.xml"
    write_junit(r, p)
    assert ET.parse(p).getroot().findall("testcase")[0].get("name") == "ab"


def test_compare_card(tmp_path, monkeypatch):
    proj = make_project(tmp_path, ids=["<script>x</script>", "2", "3", "4", "5", "6", "7", "8"])
    install(monkeypatch, {("cheap", "INST-A"): {"1": "B"}, ("cheap", "INST-B"): {"4": "B"}})
    r = run(proj, inst("a.md", proj), inst("b.md", proj))
    card = render_card(r, "compare")
    md, html = card["md"], card["html"]
    assert "self-reported" in md and "not proven yet" in md and "Comparison card" in md
    assert "Fixed by B (1): <script>x</script>" in md
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "background: #ffffff" in html and not re.search(r"\b(red|green|blue)\b", html.lower())
    data = json.loads(card["json"])
    assert data["fixed_ids"] == ["<script>x</script>"] and data["self_reported"] is True
    assert data["b_over_a"]["improvement"] is False
    write_card_files(r, "compare", r.run_dir)
    assert (r.run_dir / "cases.csv").read_text().startswith("case_id,expected,a_outcome")


def test_card_says_proven(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=10)
    install(monkeypatch, {("cheap", "INST-A"): {str(i): "B" for i in range(1, 9)}})
    r = run(proj, inst("a.md", proj), inst("b.md", proj))
    md = render_card(r, "compare")["md"]
    assert "B has fewer wrong answers than A: proven" in md
    assert "B scores higher than A (net): proven" in md


def install_errors(monkeypatch, bad_system, bad_cases=None, wrong_in_b=()):
    """B (system == bad_system) raises a provider error on bad_cases (None = all) and answers wrongly
    on wrong_in_b. A always answers right."""
    from metis.providers import ProviderError

    async def fake(model, system, user, max_tokens):
        n = user.split("in")[1].split()[0]
        if system == bad_system and (bad_cases is None or n in bad_cases):
            raise ProviderError("down")
        ans = "B" if system == bad_system and n in wrong_in_b else "A"
        return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn", 1, 1, model)
    monkeypatch.setattr(runner, "call_model", fake)


def test_ci_fails_when_cases_dropped(tmp_path, monkeypatch, capsys):
    proj = make_project(tmp_path)
    # B is wrong on 4 and 5 and errors on 1, 2, 3 (cases where A is right). Without the errors the
    # remaining wrong answers alone would not trip the gate (p = 0.5), and the dropped cases could hide more.
    install_errors(monkeypatch, "INST-B", {"1", "2", "3"}, wrong_in_b={"4", "5"})
    assert cli(proj, "--ci") == 2
    assert "compare incomplete: 3 cases had failed or missing runs; fix the provider errors and rerun" in capsys.readouterr().err
    assert cli(proj) == 0  # without --ci: warning on the card, exit 0


def test_ci_control_gate_follows_mcnemar_without_errors(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install_errors(monkeypatch, "INST-B", set(), wrong_in_b={str(i) for i in range(1, 7)})
    assert cli(proj, "--ci") == 1  # 6 broken, p = 0.031
    install_errors(monkeypatch, "INST-B", set(), wrong_in_b={"4", "5"})
    assert cli(proj, "--ci") == 0  # 2 broken, p = 0.5


def test_ci_fails_when_all_cases_error(tmp_path, monkeypatch, capsys):
    proj = make_project(tmp_path, n=4)
    install_errors(monkeypatch, "INST-B")
    assert cli(proj, "--ci") == 2
    assert "compare incomplete: 4 cases" in capsys.readouterr().err
    assert cli(proj) == 0


def test_junit_counts_dropped_as_errors(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=4)
    install_errors(monkeypatch, "INST-B", {"2"})
    out = tmp_path / "j.xml"
    assert cli(proj, "--junit", str(out)) == 0
    root = ET.parse(out).getroot()
    assert root.get("errors") == "1" and root.get("tests") == "4" and root.get("failures") == "0"
    dropped = [c for c in root.findall("testcase") if c.find("error") is not None]
    assert [c.get("name") for c in dropped] == ["2"]
    assert dropped[0].find("error").get("message") == "run failed"


def test_junit_budget_stop_marks_not_run_as_skipped(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=4)
    install(monkeypatch, {})
    out = tmp_path / "j.xml"
    assert cli(proj, "--junit", str(out), "--max-calls", "2") == 3
    root = ET.parse(out).getroot()
    assert root.get("errors") == "0" and root.get("skipped") == "4"
    cases = root.findall("testcase")
    assert len(cases) == 4
    assert all(c.find("skipped") is not None and c.find("skipped").get("message") == "not run" for c in cases)
    assert all(c.find("error") is None for c in cases)


def test_junit_failed_in_a_is_error_not_skipped(tmp_path, monkeypatch):
    proj = make_project(tmp_path, n=3)
    install_errors(monkeypatch, "INST-A", {"2"})  # an error in A drops the case as "run failed"
    out = tmp_path / "j.xml"
    assert cli(proj, "--junit", str(out)) == 0
    root = ET.parse(out).getroot()
    by = {c.get("name"): c for c in root.findall("testcase")}
    assert by["2"].find("error") is not None and by["2"].find("skipped") is None
    assert root.get("errors") == "1" and root.get("skipped") == "0"


def test_shared_budget_covers_a_and_b_together(tmp_path, monkeypatch):
    install(monkeypatch, {})
    proj = make_project(tmp_path, yaml="task: classify support tickets into a priority\nmodel: claude-haiku-5-5\n")
    # each call costs 100 x $1/M + 10 x $5/M = $0.00015; A alone (8 calls) costs $0.0012
    r = run(proj, inst("a.md", proj), inst("b.md", proj), max_spend=0.0015, concurrency=1, shared_budget=True)
    spent = sum(json.loads(x)["cost_usd"] for f in r.run_dir.glob("*/results.jsonl")
                for x in f.read_text().splitlines() if x.strip())
    assert r.incomplete and spent <= 0.0015 + 0.00015 + 1e-9
    separate = run(proj, inst("a.md", proj), inst("b.md", proj), max_spend=0.0015, concurrency=1)
    assert not separate.incomplete  # without sharing, each variant had its own $0.0015
