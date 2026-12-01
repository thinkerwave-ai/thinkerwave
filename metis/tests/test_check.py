import asyncio
import json

import pytest

from metis import check as check_mod
from metis.check import check
from metis.cli import main
from metis.providers import ModelReply


def make_project(tmp_path, n=5):
    d = tmp_path / "metis"
    d.mkdir()
    (d / "agent.yaml").write_text("task: classify support tickets into a priority\nmodel: cheap\n")
    (d / "instruction.md").write_text("Be careful.")
    (d / "cases.jsonl").write_text("".join(json.dumps({"id": str(i), "input": f"in{i}", "expected": "A"}) + "\n"
                                           for i in range(1, n + 1)))
    return tmp_path


def fake_for(wrong: dict[str, set[str]], usage=True):
    """wrong maps model -> set of case ids it answers wrongly."""
    async def fake(model, system, user, max_tokens):
        cid = user.split("in")[1].split()[0] if "in" in user else "0"
        ans = "B" if cid in wrong.get(model, set()) else "A"
        return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn",
                          100 if usage else None, 10 if usage else None, model)
    return fake


@pytest.fixture
def patched(monkeypatch):
    from metis import runner

    def install(wrong, usage=True):
        monkeypatch.setattr(runner, "call_model", fake_for(wrong, usage))
    return install


def test_vs_shared_errors(tmp_path, patched):
    proj = make_project(tmp_path)
    patched({"cheap": {"1", "2", "3"}, "claude-fable-5-2": {"2", "3", "4"}})
    r = asyncio.run(check(proj, k=1, vs="claude-fable-5-2"))
    assert r.shared_errors == 2 and r.wrong_cases == 3
    assert r.vs_summary.wrong == 3
    assert r.run_dir.with_name(r.run_dir.name + "-vs").is_dir()
    assert any("fewer than 70 cases" in w for w in r.warnings)
    from metis.card import render_card
    assert "also fails 2 of them" in render_card(r, "check")["md"]


def test_unpriced_model_is_not_measured(tmp_path, patched):
    patched({}, usage=False)
    r = asyncio.run(check(make_project(tmp_path), k=2))
    assert r.cost_per_1k is None and r.summary.right == 10


def test_budget_stop_marks_incomplete(tmp_path, patched):
    patched({})
    r = asyncio.run(check(make_project(tmp_path), k=3, max_calls=4, concurrency=1))
    assert r.incomplete and r.summary.n == 4


def test_cli_check_writes_files(tmp_path, patched, capsys):
    patched({})
    proj = make_project(tmp_path)
    code = main(["check", "--k", "2", "--project", str(proj)])
    out = capsys.readouterr().out
    assert code == 0
    assert out.rstrip().splitlines()[-1] == 'Run "metis optimise" to raise this.'
    run = next((proj / "metis" / "runs").glob("*-check"))
    for f in ("card.md", "card.json", "card.html", "cases.csv", "results.jsonl"):
        assert (run / f).exists()


def test_cli_budget_exit_3(tmp_path, patched, capsys):
    patched({})
    proj = make_project(tmp_path)
    assert main(["check", "--k", "3", "--max-calls", "2", "--project", str(proj)]) == 3
    run = next((proj / "metis" / "runs").glob("*-check"))
    assert "incomplete" in (run / "card.md").read_text()


def test_cli_usage_errors(tmp_path, capsys):
    assert main(["check", "--project", str(tmp_path)]) == 2
    assert main(["nope"]) == 2
    assert "error" in capsys.readouterr().err


def test_vs_skipped_when_main_incomplete(tmp_path, patched):
    patched({})
    r = asyncio.run(check(make_project(tmp_path), k=3, vs="claude-fable-5-2", max_calls=2, concurrency=1))
    assert r.incomplete and r.vs_summary is None and r.shared_errors is None
    from metis.card import render_card
    md = render_card(r, "check")["md"]
    assert "frontier" not in md and "vs claude" not in md


def test_vs_incomplete_keeps_partial_without_claim(tmp_path, patched, monkeypatch):
    from metis import runner
    patched({})
    real = runner.run_cases
    calls = {"n": 0}

    async def limited(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            kw["max_calls"] = 2
            kw["concurrency"] = 1
        return await real(*a, **kw)
    monkeypatch.setattr(check_mod, "run_cases", limited)
    r = asyncio.run(check(make_project(tmp_path), k=1, vs="claude-fable-5-2"))
    assert r.incomplete and r.vs_incomplete and r.vs_summary.n == 2 and r.shared_errors is None
    assert "vs run incomplete: comparison not reliable" in r.warnings
    from metis.card import render_card
    assert "frontier" not in render_card(r, "check")["md"]
