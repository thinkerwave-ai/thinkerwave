"""I10: answers outside allowed_answers are still scored, and counted on the card."""

import asyncio
import json

from metis import runner
from metis.card import render_card
from metis.config import AgentConfig
from metis.providers import ModelReply
from metis.runs import CaseResult
from metis.scoring import outside_allowed

CFG = AgentConfig(task="classify support tickets into a priority", model="m",
                  allowed_answers=["Low", "Normal", "High"])


def row(cid, ans, status="ok"):
    return CaseResult(cid, 0, ans, "", status, None, None, None, None, 0.1)


def test_outside_allowed_counts_normalised_and_never_the_escalate_token():
    rows = [row("a", " low "), row("b", "URGENT"), row("c", "ESCALATE"), row("d", "maybe"), row("e", ""),
            row("f", "x", "error"), row("g", "y", "unparsed"), row("h", "z"), row("i", "q"), row("j", "w"),
            row("k", "v")]
    n, ids = outside_allowed(CFG, rows)
    assert n == 6 and ids == ["b", "d", "h", "i", "j"]
    assert outside_allowed(CFG.model_copy(update={"allowed_answers": None}), rows) is None


def test_check_card_shows_outside_answers_and_still_scores_them(tmp_path, monkeypatch):
    from metis.check import check
    m = tmp_path / "metis"
    m.mkdir()
    (m / "agent.yaml").write_text("task: classify support tickets into a priority\nmodel: cheap\n"
                                  "allowed_answers: [A, B]\nscorer: regex:^Z")
    (m / "instruction.md").write_text("x")
    (m / "cases.jsonl").write_text("".join(json.dumps({"id": f"c{i}", "input": f"in{i}", "expected": "A"}) + "\n"
                                           for i in range(3)))

    async def fake(model, system, user, max_tokens):
        ans = "Zed" if user.startswith("in0") else "A"
        return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn", 1, 1, model)
    monkeypatch.setattr(runner, "call_model", fake)
    r = asyncio.run(check(tmp_path, k=1))
    assert r.summary.right == 1  # "Zed" is outside allowed_answers but the regex scorer still marks it right
    card = render_card(r, "check")
    assert "answers outside allowed_answers: 1 (e.g. c0)" in card["md"]
    assert json.loads(card["json"])["outside_allowed"] == {"count": 1, "case_ids": ["c0"]}


def test_compare_card_shows_outside_answers_per_variant(tmp_path, monkeypatch):
    from metis.compare import Variant, compare
    m = tmp_path / "metis"
    m.mkdir()
    (m / "agent.yaml").write_text("task: classify support tickets into a priority\nmodel: cheap\n"
                                  "allowed_answers: [A, B]\n")
    (m / "instruction.md").write_text("x")
    (m / "cases.jsonl").write_text(json.dumps({"id": "c0", "input": "in0", "expected": "A"}) + "\n")

    async def fake(model, system, user, max_tokens):
        return ModelReply(json.dumps({"answer": "Q" if model == "x/b" else "A", "reasoning": "r"}),
                          "end_turn", 1, 1, model)
    monkeypatch.setattr(runner, "call_model", fake)
    r = asyncio.run(compare(tmp_path, Variant(model="x/a"), Variant(model="x/b"), 1))
    md = render_card(r, "compare")["md"]
    assert "A: answers outside allowed_answers: 0" in md and "B: answers outside allowed_answers: 1 (e.g. c0)" in md
