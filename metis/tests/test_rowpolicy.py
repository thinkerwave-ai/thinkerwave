"""I4 + I5: any failed call is an "error" row; error rows never count as right, wrong or escalated; a missing
provider key stops every paid command before anything is spent."""

import asyncio
import json

import pytest

from metis import runner
from metis.cli import EXIT_INTERNAL, main
from metis.config import AgentConfig
from metis.providers import ModelReply
from metis.runs import CaseResult
from metis.training import agree_summary, score_train
from metis.cases import Case

TASK = "task: classify support tickets into a priority\n"


def make_project(tmp_path, model="cheap", n=4):
    m = tmp_path / "proj" / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(TASK + f"model: {model}\n")
    (m / "instruction.md").write_text("Be careful.")
    (m / "cases.jsonl").write_text("".join(json.dumps({"id": f"c{i}", "input": f"in{i} x", "expected": "A"}) + "\n"
                                           for i in range(n)))
    return m.parent


def reply(ans, model="m"):
    return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn", 10, 2, model)


def test_any_exception_from_the_call_is_an_error_row_with_its_type(tmp_path, monkeypatch):
    async def boom(model, system, user, max_tokens):
        raise KeyError("secret-ish detail")
    monkeypatch.setattr(runner, "call_model", boom)
    cfg = AgentConfig(task="classify support tickets into a priority", model="cheap")
    res = asyncio.run(runner.run_cases(cfg, "i", [Case(id="a", input="x", expected="A")], 1, run_dir=tmp_path,
                                       project_dir=tmp_path))
    assert res[0].status == "error" and res[0].error == "KeyError" and "secret" not in res[0].error


def test_a_scorer_crash_is_an_error_row(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", lambda *a: asyncio.sleep(0, reply("A")))
    monkeypatch.setattr(runner, "load_scorer", lambda *a, **k: None)

    def bad(answer, case, cfg, fn):
        raise ZeroDivisionError
    monkeypatch.setattr(runner, "verdict", bad)
    cfg = AgentConfig(task="classify support tickets into a priority", model="cheap")
    res = asyncio.run(runner.run_cases(cfg, "i", [Case(id="a", input="x", expected="A")], 1, run_dir=tmp_path,
                                       project_dir=tmp_path))
    assert res[0].status == "error" and "ZeroDivisionError" in res[0].error and res[0].verdict is None


def test_cli_maps_an_unexpected_exception_to_exit_4(tmp_path, monkeypatch, capsys):
    import metis.check as chk

    async def broken(*a, **k):
        raise RuntimeError("bug")
    monkeypatch.setattr(chk, "check", broken)
    assert main(["check", "--project", str(make_project(tmp_path))]) == EXIT_INTERNAL == 4
    assert "internal error: RuntimeError" in capsys.readouterr().err


def test_check_leaves_error_rows_out_of_every_figure(tmp_path, monkeypatch):
    from metis.check import check

    async def fake(model, system, user, max_tokens):
        cid = user.split()[0]
        if cid == "in0" and fake.n0 == 0:  # case c0: first run fails, second answers wrong
            fake.n0 += 1
            raise TimeoutError
        return reply("B" if cid == "in0" else "A")
    fake.n0 = 0
    monkeypatch.setattr(runner, "call_model", fake)
    r = asyncio.run(check(make_project(tmp_path), k=2, concurrency=1))
    assert r.errors == 1 and r.first_error == "TimeoutError"
    assert (r.summary.right, r.summary.wrong, r.summary.escalated) == (6, 1, 0)  # 7 scored rows, error left out
    assert r.complete_cases == 3 and r.consistency.same_answer_rate == 1.0 and r.consistency.pass_k == 1.0
    row = next(x for x in r.per_case if x.case_id == "c0")
    assert not row.complete and row.majority is None and not row.flipping and row.error_runs == 1
    from metis.card import render_card
    md = render_card(r, "check")["md"]
    assert "cases with every run complete: 3 of 4" in md and "errors: 1 (runs that failed" in md


def test_check_exits_2_when_every_run_failed(tmp_path, monkeypatch, capsys):
    async def boom(*a):
        raise ConnectionError
    monkeypatch.setattr(runner, "call_model", boom)
    assert main(["check", "--k", "1", "--project", str(make_project(tmp_path))]) == 2
    assert "all runs failed: ConnectionError" in capsys.readouterr().err


def test_training_and_agree_leave_errored_cases_out():
    cases = [Case(id=i, input="x", expected="A") for i in ("a", "b", "c")]
    res = [CaseResult("a", 0, "A", "", "ok", True, 1, 1, 0.0, 0.1),
           CaseResult("b", 0, "", "", "error", None, None, None, None, 0.1, "KeyError"),
           CaseResult("c", 0, "B", "", "ok", False, 1, 1, 0.0, 0.1)]
    ev = score_train(cases, res, 1)
    assert (ev.summary.right, ev.summary.wrong, ev.summary.escalated, ev.summary.n) == (1, 1, 0, 2)
    assert ev.errors == 1 and ev.first_error == "KeyError"
    agree = agree_summary(cases, [res, res])
    assert agree.n == 2 and agree.escalated == 0


# ---- provider pre-flight (the reviewer's repro: no ANTHROPIC_API_KEY) --------------------------------

@pytest.fixture
def spy(monkeypatch):
    calls = []

    async def fake(model, system, user, max_tokens):
        calls.append(model)
        return reply("A", model)
    monkeypatch.setattr(runner, "call_model", fake)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return calls


@pytest.mark.real_preflight
def test_check_without_key_exits_2_naming_the_variable_and_spends_nothing(tmp_path, spy, capsys):
    proj = make_project(tmp_path, model="anthropic/claude-haiku-5-5")
    assert main(["check", "--project", str(proj)]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert spy == [] and not (proj / "metis" / "runs").exists()


@pytest.mark.real_preflight
def test_check_vs_without_its_key_exits_2_before_the_main_run(tmp_path, spy, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    proj = make_project(tmp_path, model="anthropic/claude-haiku-5-5")
    assert main(["check", "--vs", "openai/gpt-5", "--project", str(proj)]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err and spy == []


@pytest.mark.real_preflight
def test_compare_without_key_exits_2(tmp_path, spy, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    proj = make_project(tmp_path, model="anthropic/claude-haiku-5-5")
    assert main(["compare", "--a-model", "anthropic/claude-haiku-5-5", "--b-model", "openai/gpt-5",
                 "--project", str(proj)]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err and spy == []


@pytest.mark.real_preflight
def test_unprefixed_model_is_a_usage_error(tmp_path, spy, capsys):
    assert main(["check", "--project", str(make_project(tmp_path, model="claude-haiku-5-5"))]) == 2
    assert "provider prefix" in capsys.readouterr().err and spy == []


@pytest.mark.real_preflight
def test_optimise_without_key_opens_nothing(tmp_path, spy, monkeypatch):
    from metis.errors import UsageError
    from metis.optimise import optimise

    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    proj = make_project(tmp_path, model="anthropic/claude-haiku-5-5", n=40)

    class NoClient:
        def __getattr__(self, name):
            raise AssertionError(f"hosted call {name} made before the pre-flight")
    with pytest.raises(UsageError, match="ANTHROPIC_API_KEY"):
        asyncio.run(optimise(proj, client=NoClient(), yes=True, out=lambda s: None))
    assert spy == []


@pytest.mark.real_preflight
def test_labeler_draft_without_key_is_a_usage_error(monkeypatch):
    from metis import labeler
    from metis.errors import UsageError
    from metis.importers import Draft

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(UsageError, match="ANTHROPIC_API_KEY"):
        asyncio.run(labeler.suggest_answers([Draft(id="a", input="x")], "anthropic/claude-haiku-5-5"))
