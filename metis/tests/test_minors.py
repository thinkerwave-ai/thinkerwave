"""The final-review minors: card header and wording, consent text, secret names, lazy Agent, exact scorer."""

import asyncio
import json

import pytest

from metis import runner
from metis.cases import Case
from metis.config import AgentConfig
from metis.providers import ModelReply
from metis.scoring import verdict


def make_project(tmp_path, n=5, task="classify support tickets into a priority " + "x" * 100):
    m = tmp_path / "metis"
    m.mkdir()
    (m / "agent.yaml").write_text(f"task: {task}\nmodel: cheap\n")
    (m / "instruction.md").write_text("Be careful.")
    (m / "cases.jsonl").write_text("".join(json.dumps({"id": str(i), "input": f"in{i}", "expected": "A"}) + "\n"
                                           for i in range(n)))
    return tmp_path


@pytest.fixture
def model(monkeypatch):
    async def fake(model, system, user, max_tokens):
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", 100, 10, model)
    monkeypatch.setattr(runner, "call_model", fake)


def test_check_card_has_task_date_version_and_skipped_vs(tmp_path, model):
    from metis import __version__
    from metis.card import render_card
    from metis.check import check

    r = asyncio.run(check(make_project(tmp_path), k=2, vs="x/big", max_calls=3, concurrency=1))
    card = render_card(r, "check")
    md = card["md"]
    assert "- task: classify support tickets into a priority xxx" in md
    assert len(next(x for x in md.splitlines() if x.startswith("- task:"))) <= len("- task: ") + 80
    assert "UTC" in md and f"Metis {__version__}" in md
    assert "vs run not performed (main run incomplete)" in md
    data = json.loads(card["json"])
    assert data["vs"] == {"model": "x/big", "performed": False, "vs_incomplete": True}
    assert data["metis_version"] == __version__ and data["task"].startswith("classify")


def test_compare_incomplete_proof_is_not_a_proof(tmp_path, model):
    from metis.card import render_card
    from metis.compare import Variant, compare

    proj = make_project(tmp_path)
    # A ($0.00015 a call) finishes; B ($0.0006 a call) stops after 3 of 5 cases at the $0.0013 limit
    r = asyncio.run(compare(proj, Variant(model="x/claude-haiku-5-5"), Variant(model="x/claude-opus-5-5"), 1,
                            max_spend=0.0013, concurrency=1))
    md = render_card(r, "compare")["md"]
    assert r.incomplete and "on 3 of 5 cases (incomplete) — not a proof" in md
    assert "proven (" not in md and "not proven yet (" not in md


def test_agree_cost_text_uses_the_ensemble_size():
    from metis.card import _opt_table
    from metis.scoring import summary

    class P:
        a_summary = b_summary = summary([True])

    class R:
        paired, baseline_cost_per_1k, best_cost_per_1k = P(), None, None
        vs_summary, agree_summary, ensemble = None, summary([True]), 2
    _, rows = _opt_table(R())
    assert rows[-1][-1] == "about 2x one call"


def test_consent_lines_name_the_host_and_redact_caveat(monkeypatch):
    from metis.hosted import consent_lines

    monkeypatch.setenv("METIS_API_BASE", "https://staging.example.test/api/v1")
    lines = "\n".join(consent_lines(True))
    assert "staging.example.test" in lines and "api.thinkerwave.ai" not in lines
    assert "given answers and reasoning lines are still sent and may quote the input" in lines
    assert "api.thinkerwave.ai" in "\n".join(consent_lines(False, "https://api.thinkerwave.ai"))


@pytest.mark.parametrize("name", [".netrc", ".npmrc", ".pypirc", ".git-credentials"])
def test_mcp_refuses_more_secret_names(name):
    pytest.importorskip("mcp")
    from metis.mcp_server import _secret_like

    assert _secret_like(("sub", name))


def test_from_metis_import_agent():
    from metis import Agent
    from metis.agent import Agent as Real

    assert Agent is Real
    import metis
    with pytest.raises(AttributeError):
        metis.NotAThing  # noqa: B018


@pytest.mark.parametrize("answer,expected,right", [("3.0", "3", True), ("3", 3.0, True), (" 1e3 ", "1000", True),
                                                   ("3.1", "3", False), ("C7", "c7 ", True), ("nan", "nan", True),
                                                   ("inf", "1e999", False)])
def test_exact_scorer_compares_numbers_numerically(answer, expected, right):
    cfg = AgentConfig(task="classify support tickets into a priority", model="m")
    assert verdict(answer, Case(id="a", input="x", expected=expected), cfg) is right


def test_trust_cli_shows_remote_url(tmp_path, monkeypatch, capsys):
    from metis.cli import main

    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    m = tmp_path / "metis"
    m.mkdir()
    (m / "agent.yaml").write_text("task: classify support tickets into a priority\nmode: endpoint\n"
                                  "agent: https://agent.example.com/answer\n")
    assert main(["trust", "--yes", "--project", str(tmp_path)]) == 0
    assert "https://agent.example.com/answer" in capsys.readouterr().out


def test_optimise_incomplete_proof_is_not_a_proof():
    from metis.card import _opt_proof

    class P:
        per_case = [1, 2, 3]
        b_over_a = object()

    class R:
        paired, incomplete, n_holdout, agree_summary = P(), True, 60, None
    assert _opt_proof(R()) == ["Proposed scores higher than current (net): on 3 of 60 cases (incomplete) — not a proof",
                               "Proposed has fewer wrong answers than current: on 3 of 60 cases (incomplete) — not a "
                               "proof"]
