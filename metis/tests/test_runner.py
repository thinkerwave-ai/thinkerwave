import asyncio
import json
import logging

import pytest

from metis import runner
from metis.cases import Case
from metis.config import AgentConfig
from metis.providers import ModelReply, ProviderError
from metis.runner import BudgetStop, run_cases
from metis.runs import new_run_dir

CFG = AgentConfig(task="classify support tickets into a priority", model="claude-haiku-5-5")


def cases(n=10):
    return [Case(id=f"c{i}", input=f"in{i}", expected="A") for i in range(n)]


def reply(answer="A", stop="end_turn", inp=100, out=10, text=None):
    t = text if text is not None else json.dumps({"answer": answer, "reasoning": "r"})
    return ModelReply(t, stop, inp, out, "claude-haiku-5-5")


class Fake:
    def __init__(self, fn=None):
        self.calls = 0
        self.fn = fn or (lambda n, user: reply())

    async def __call__(self, model, system, user, max_tokens):
        self.calls += 1
        n = self.calls
        await asyncio.sleep(0)
        r = self.fn(n, user)
        if isinstance(r, Exception):
            raise r
        return r


def go(coro):
    return asyncio.run(coro)


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(runner, "call_model", f)
    return f


def test_k_runs_per_case(fake, tmp_path):
    res = go(run_cases(CFG, "ins", cases(4), 3, run_dir=tmp_path))
    assert len(res) == 12 and {r.run for r in res} == {0, 1, 2}
    assert [(r.case_id, r.run) for r in res] == [(f"c{i}", j) for i in range(4) for j in range(3)]
    assert all(r.verdict is True and r.status == "ok" for r in res)


def test_max_calls_stops(fake, tmp_path):
    with pytest.raises(BudgetStop) as e:
        go(run_cases(CFG, "ins", cases(10), 1, max_calls=3, concurrency=4, run_dir=tmp_path))
    assert fake.calls == 3 and e.value.calls == 3
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 3


def test_max_spend_stops(fake, tmp_path):
    with pytest.raises(BudgetStop) as e:
        go(run_cases(CFG, "ins", cases(10), 1, max_spend=0.0003, concurrency=1, run_dir=tmp_path))
    assert 0 < e.value.spent and fake.calls < 10


def test_interrupted_run_is_resumable(monkeypatch, tmp_path):
    async def main():
        started = asyncio.Event()

        class Hang(Fake):
            async def __call__(self, *a):
                if self.calls >= 5:
                    self.calls += 1
                    started.set()
                    await asyncio.Event().wait()
                return await super().__call__(*a)

        monkeypatch.setattr(runner, "call_model", Hang())
        t = asyncio.create_task(run_cases(CFG, "ins", cases(10), 1, concurrency=1, run_dir=tmp_path))
        await started.wait()
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    go(main())
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 5
    f = Fake()
    monkeypatch.setattr(runner, "call_model", f)
    res = go(run_cases(CFG, "ins", cases(10), 1, run_dir=tmp_path))
    assert f.calls == 5 and len(res) == 10


def test_truncated_last_line_is_ignored(fake, tmp_path):
    go(run_cases(CFG, "ins", cases(3), 1, run_dir=tmp_path))
    path = tmp_path / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + "\n" + lines[2][:20])
    res = go(run_cases(CFG, "ins", cases(3), 1, run_dir=tmp_path))
    assert fake.calls == 3 + 1 and len(res) == 3
    for line in path.read_text().splitlines()[:2] + path.read_text().splitlines()[-1:]:
        json.loads(line)


def test_max_tokens_and_unparsed_escalate(monkeypatch, tmp_path):
    def fn(n, user):
        return reply(stop="max_tokens") if n == 1 else reply(text="no json here")

    monkeypatch.setattr(runner, "call_model", Fake(fn))
    res = go(run_cases(CFG, "ins", cases(2), 1, concurrency=1, run_dir=tmp_path))
    assert [(r.status, r.verdict) for r in res] == [("max_tokens", None), ("unparsed", None)]


def test_max_tokens_with_valid_json_still_escalated(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "call_model", Fake(lambda n, u: reply("A", stop="max_tokens")))
    res = go(run_cases(CFG, "ins", cases(1), 1, run_dir=tmp_path))
    assert res[0].status == "max_tokens" and res[0].verdict is None


def test_provider_error_counts_call_not_spend(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "call_model", Fake(lambda n, u: ProviderError("down")))
    with pytest.raises(BudgetStop) as e:
        go(run_cases(CFG, "ins", cases(5), 1, max_calls=2, concurrency=1, max_spend=1.0, run_dir=tmp_path))
    assert e.value.calls == 2 and e.value.spent == 0.0
    rows = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["error", "error"] and rows[0]["verdict"] is None


def test_unknown_cost_warns_once(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(runner, "call_model", Fake(lambda n, u: reply(inp=None, out=None)))
    with caplog.at_level(logging.WARNING, logger="metis"):
        res = go(run_cases(CFG, "ins", cases(4), 1, max_spend=1.0, run_dir=tmp_path))
    assert all(r.cost_usd is None for r in res)
    assert sum("cost not measured" in m for m in caplog.messages) == 1


@pytest.mark.parametrize("scorer", ["numericfoo", "numeric:-1", "numeric:nan", "regex:(", "bogus", "python:nofn"])
def test_bad_scorer_rejected_before_any_call(fake, tmp_path, scorer):
    cfg = CFG.model_copy(update={"scorer": scorer})
    with pytest.raises(ValueError, match="scorer|numeric|regex"):
        go(run_cases(cfg, "ins", cases(2), 1, run_dir=tmp_path))
    assert fake.calls == 0


def test_new_run_dir_never_reuses(tmp_path):
    a = new_run_dir(tmp_path, "check")
    b = new_run_dir(tmp_path, "check")
    assert a != b and a.parent == tmp_path / "metis" / "runs" and a.name.endswith("-check")


def test_endpoint_mode_uses_call_endpoint(monkeypatch, tmp_path):
    seen = {}

    async def fake_ep(cfg, instruction, case, *, project_dir=None, ci_trust=False):
        seen["pd"] = project_dir
        return reply("A")

    monkeypatch.setattr(runner, "call_endpoint", fake_ep)
    cfg = AgentConfig(task="classify support tickets into a priority", mode="endpoint", agent="http://localhost/x")
    res = go(run_cases(cfg, "ins", cases(1), 1, run_dir=tmp_path, project_dir=tmp_path))
    assert seen["pd"] == tmp_path and res[0].verdict is True


def test_resume_retries_errors(monkeypatch, tmp_path):
    cs = cases(3)
    monkeypatch.setattr(runner, "call_model",
                        Fake(lambda n, u: ProviderError("down") if "in1" in u else reply()))
    first = go(run_cases(CFG, "ins", cs, 1, concurrency=1, run_dir=tmp_path))
    assert [r.status for r in first] == ["ok", "error", "ok"]
    f = Fake()
    monkeypatch.setattr(runner, "call_model", f)
    res = go(run_cases(CFG, "ins", cs, 1, run_dir=tmp_path))
    assert f.calls == 1 and [r.status for r in res] == ["ok"] * 3
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 4
