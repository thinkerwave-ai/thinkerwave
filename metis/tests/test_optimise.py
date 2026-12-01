import asyncio
import json

import pytest

from metis import optimise as opt_mod
from metis import runner
from metis.cases import load_cases
from metis.cli import main
from metis.errors import UsageError
from metis.hosted import HostedError, RewriteResult, Session
from metis.optimise import optimise
from metis.providers import ModelReply
from metis.training import estimate_calls, split_cases
from metis.userconfig import UserConfig

YAML = "task: classify support tickets into a priority\nmodel: claude-haiku-5-5\n"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.delenv("METIS_API_KEY", raising=False)


def make_project(tmp_path, n=100, name="proj", inst="BASE", input_len=None):
    root = tmp_path / name
    m = root / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(YAML)
    (m / "instruction.md").write_text(inst)
    rows = []
    for i in range(n):
        text = f"in{i} " + ("x" * input_len if input_len else "ticket")
        rows.append(json.dumps({"id": f"c{i}", "input": text, "expected": "A"}))
    (m / "cases.jsonl").write_text("\n".join(rows) + "\n")
    return root


def install_model(monkeypatch, behaviour):
    """behaviour(instruction, case_number, call_number) -> answer. Records every call."""
    calls = []
    counts: dict = {}

    async def fake(model, system, user, max_tokens):
        i = int(user.split()[0][2:])
        counts[(system, i)] = counts.get((system, i), 0) + 1
        calls.append((model, system, i))
        ans = behaviour(system, i, counts[(system, i)])
        return ModelReply(json.dumps({"answer": ans, "reasoning": f"why {i}"}), "end_turn", 100, 20, model)
    monkeypatch.setattr(runner, "call_model", fake)
    return calls


def rule(base_wrong=(), better=()):
    """BASE is wrong on base_wrong; any other instruction is right except where `better` says otherwise."""
    def b(system, i, k):
        if system == "BASE":
            return "B" if i in base_wrong else "A"
        return "A"
    return b


class FakeClient:
    def __init__(self, candidates=None, tokens=None, open_errors=None, rewrite_errors=None, plan="starter",
                 features=None, runs_left=5):
        self.candidates = candidates or (lambda gen, sid: ["CAND-X", "CAND-Y"])
        self.tokens = tokens or (lambda gen, sid: [f"tok-{sid}-{gen}-0", f"tok-{sid}-{gen}-1"])
        self.open_errors = open_errors or {}
        self.rewrite_errors = rewrite_errors or {}
        self.opened, self.rewrites, self.closed = [], [], []
        self.rewrite_tasks: list = []
        self.plan = plan
        self.features = {"ensemble": True, "private_cards": False, "resume": False} if features is None else features
        self.runs_left = runs_left
        self.gen: dict = {}

    async def open_session(self, task, model, generations, candidates, ensemble_index, idempotency_key):
        self.opened.append(dict(task=task, model=model, generations=generations, candidates=candidates,
                                ensemble_index=ensemble_index, key=idempotency_key))
        if ensemble_index in self.open_errors:
            raise self.open_errors[ensemble_index]
        return Session(f"s{ensemble_index}", None, {"rewrites": generations}, "uses 1 of 5 included runs")

    async def rewrite(self, session_id, state_token, evidence, *, task):
        opened = [o for o in self.opened if f"s{o['ensemble_index']}" == session_id]
        assert opened and task == opened[-1]["task"], "rewrite must send the task sent at open"
        self.rewrite_tasks.append(task)
        self.rewrites.append((session_id, state_token, evidence))
        n = len([r for r in self.rewrites if r[0] == session_id])
        err = self.rewrite_errors.get((session_id, n))
        if err:
            raise err
        gen = self.gen[session_id] = self.gen.get(session_id, 0) + 1
        return RewriteResult(self.candidates(gen, session_id), self.tokens(gen, session_id), gen)

    async def close(self, session_id, outcome):
        self.closed.append((session_id, outcome))

    async def usage(self):
        return {"plan": self.plan, "included_runs_left": self.runs_left, "features": self.features}


def run(proj, client, **kw):
    kw.setdefault("yes", True)
    kw.setdefault("out", lambda s: None)
    return asyncio.run(optimise(proj, client=client, **kw))


# ---- split and estimate -------------------------------------------------------------------------

def test_split_sizes_and_seed():
    cases = [type("C", (), {"id": str(i)})() for i in range(100)]
    tr, ho, warn = split_cases(cases, 0)
    assert len(tr) == 40 and len(ho) == 60 and warn is None
    assert [c.id for c in split_cases(cases, 0)[0]] == [c.id for c in tr]
    assert [c.id for c in split_cases(cases, 1)[0]] != [c.id for c in tr]
    tr, ho, warn = split_cases(cases[:60], 0)
    assert (len(tr), len(ho)) == (20, 40) and "weak" in warn
    tr, ho, _ = split_cases(cases[:80], 0)
    assert (len(tr), len(ho)) == (30, 50)
    with pytest.raises(UsageError, match="30"):
        split_cases(cases[:29], 0)


def test_estimate_calls():
    assert estimate_calls(6, 2, 40, 1, 60) == 13 * 40 + 360
    assert estimate_calls(6, 2, 40, 2, 60, vs=True) == 13 * 80 + 360 + 180
    assert estimate_calls(6, 2, 40, 1, 60, ensemble=3) == 37 * 40 + 360 + 120


# ---- the brief's named tests ----------------------------------------------------------------------

def test_optimise_never_writes_instruction(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    inst = proj / "metis" / "instruction.md"
    before = (inst.read_bytes(), inst.stat().st_mtime_ns)
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    rep = run(proj, FakeClient())
    assert (inst.read_bytes(), inst.stat().st_mtime_ns) == before
    d = rep.run_dir
    proposed = (d / "proposed_instruction.md").read_text()
    assert proposed in ("CAND-X", "CAND-Y")  # equal fitness: the seeded tie-break picks one
    diff = (d / "instruction.diff").read_text()
    assert "-BASE" in diff and "+" + proposed in diff
    for f in ("card.md", "card.json", "card.html", "optimise.json", "cases.csv"):
        assert (d / f).exists(), f
    meta = json.loads((d / "optimise.json").read_text())
    assert meta["split_seed"] == 0 and meta["sessions"][0]["session_id"] == "s0"
    assert len(meta["train_ids"]) == 40 and len(meta["holdout_ids"]) == 60
    assert meta["sessions"][0]["generations"][0]["generation"] == 0
    assert rep.paired.b_over_a.improvement  # 30 of 60 fixed on the holdout
    card = (d / "card.md").read_text()
    assert "Optimisation card" in card and "self-reported" in card and "proven" in card
    assert "metis accept" in card


def test_redact_sends_no_inputs(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    install_model(monkeypatch, rule(base_wrong=set(range(100))))
    client = FakeClient(candidates=lambda g, s: ["BASE", "BASE"])
    run(proj, client, redact=True, generations=2)
    evs = [r[2] for r in client.rewrites]
    assert evs and all(e.redacted for e in evs)
    assert all(f.case_input is None for e in evs for f in e.failures)
    assert all(f.given_answers == ["B"] and f.expected == "A" for e in evs for f in e.failures)


def test_failures_wrong_first_then_escalated_max_7_truncated(tmp_path, monkeypatch):
    proj = make_project(tmp_path, input_len=5000)
    tr, _, _ = split_cases(load_cases(proj / "metis" / "cases.jsonl"), 0)
    nums = [int(c.id[1:]) for c in tr]
    wrong, esc = set(nums[:3]), set(nums[3:20])

    def b(system, i, k):
        return "B" if i in wrong else "ESCALATE" if i in esc else "A"
    install_model(monkeypatch, b)
    client = FakeClient()
    run(proj, client, generations=1)
    ev = client.rewrites[0][2]
    assert len(ev.failures) == 7
    assert [f.given_answers for f in ev.failures[:3]] == [["B"]] * 3
    assert all(f.given_answers == ["ESCALATE"] for f in ev.failures[3:])
    assert all(len(f.case_input) <= 2600 and "[...]" in f.case_input for f in ev.failures)
    assert ev.summary.wrong == 3 and ev.summary.escalated == 17 and ev.instruction == "BASE"


def test_consent_required_once_per_project(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    asked = []

    def confirm(q):
        asked.append(q)
        return True
    printed = []
    run(proj, FakeClient(), yes=False, confirm=confirm, out=printed.append, generations=1)
    assert len(asked) == 2  # consent, then the cost estimate
    text = "\n".join(printed)
    assert "case input" in text and "--redact" in text and "expected answer" in text
    assert UserConfig.load().optimise_consent(proj) == "inputs"

    asked.clear()
    run(proj, FakeClient(), yes=False, confirm=confirm, generations=1)
    assert len(asked) == 1  # only the estimate

    # a clone at another path carries no consent; declining starts nothing
    clone = make_project(tmp_path, name="clone")
    client = FakeClient()
    with pytest.raises(UsageError, match="not started"):
        run(clone, client, yes=False, confirm=lambda q: False)
    assert client.opened == [] and client.rewrites == []
    assert UserConfig.load().optimise_consent(clone) is None


def test_declining_estimate_opens_no_session(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    cfg = UserConfig.load()
    cfg.set_optimise_consent(proj, "inputs")
    cfg.save()
    printed = []
    client = FakeClient()
    with pytest.raises(UsageError, match="not started"):
        run(proj, client, yes=False, confirm=lambda q: False, out=printed.append)
    text = "\n".join(printed)
    assert "this run uses 1 of your 5 included runs (plan: starter)" in text and "model calls" in text
    assert client.opened == [] and client.closed == [] and client.rewrites == []


def test_usage_line_pay_as_you_go(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    printed = []
    with pytest.raises(UsageError):
        run(proj, FakeClient(runs_left=0), yes=False, confirm=lambda q: "Start" not in q, out=printed.append)
    assert any("pay-as-you-go" in x for x in printed)



def test_selection_uses_fitness(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    tr, _, _ = split_cases(load_cases(proj / "metis" / "cases.jsonl"), 0)
    nums = [int(c.id[1:]) for c in tr]
    # A: right 20, wrong 10, escalated 10 -> fitness 0.625; B: right 21, wrong 19 -> 0.525
    a_wrong, a_esc = set(nums[20:30]), set(nums[30:40])
    b_wrong = set(nums[21:40])

    def b(system, i, k):
        if system == "CAND-A":
            return "B" if i in a_wrong else "ESCALATE" if i in a_esc else "A"
        if system == "CAND-B":
            return "B" if i in b_wrong else "A"
        return "B"
    install_model(monkeypatch, b)
    client = FakeClient(candidates=lambda g, s: ["CAND-B", "CAND-A"])
    rep = run(proj, client, generations=2)
    assert client.rewrites[1][2].instruction == "CAND-A"
    assert client.rewrites[1][1] == "tok-s0-1-1"
    gen1 = rep.sessions[0].history[1]
    assert gen1["selected"] == 1
    assert [c["fitness"] for c in gen1["candidates"]] == [0.525, 0.625]


def test_state_token_passed_through_unchanged(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    weird = "v1.éß/+==  \n{\"x\":1}"
    client = FakeClient(candidates=lambda g, s: ["CAND-X"], tokens=lambda g, s: [weird + str(g)])
    run(proj, client, generations=3)
    assert [r[1] for r in client.rewrites] == [None, weird + "1", weird + "2"]


def test_best_kept_across_generations(tmp_path, monkeypatch):
    proj = make_project(tmp_path)

    def b(system, i, k):
        return {"GOOD": "A", "BASE": "B"}.get(system, "A" if i % 2 else "B")
    install_model(monkeypatch, b)
    seq = {1: ["GOOD"], 2: ["MEH"], 3: ["MEH2"]}
    rep = run(proj, FakeClient(candidates=lambda g, s: seq[g], tokens=lambda g, s: [f"t{g}"]), generations=3)
    assert (rep.run_dir / "proposed_instruction.md").read_text() == "GOOD"
    assert rep.sessions[0].best_generation == 1


def test_ensemble_opens_n_sessions(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    proj = make_project(tmp_path)
    client = FakeClient(candidates=lambda g, s: [f"ENS-{s}-{g}"], tokens=lambda g, s: [f"t{s}{g}"])
    rep = run(proj, client, ensemble=3, generations=2)
    assert [o["ensemble_index"] for o in client.opened] == [0, 1, 2]
    assert len({o["key"] for o in client.opened}) == 3
    # every rewrite carries agent.yaml's task, the same string each session was opened with
    assert {o["task"] for o in client.opened} == {"classify support tickets into a priority"}
    assert len(client.rewrite_tasks) == 6 and set(client.rewrite_tasks) == {"classify support tickets into a priority"}
    assert sorted(client.closed) == [("s0", "completed"), ("s1", "completed"), ("s2", "completed")]
    for j in (1, 2, 3):
        assert (rep.run_dir / f"proposed_instruction.ens{j}.md").exists()
    assert rep.agree_summary is not None and rep.agree_summary.wrong == 0
    assert "agree" in (rep.run_dir / "card.md").read_text()
    meta = json.loads((rep.run_dir / "optimise.json").read_text())
    seeds = [s["selection_seed"] for s in meta["sessions"]]
    assert len(set(seeds)) == 3 and meta["split_seed"] == 0


def test_ensemble_not_in_plan_is_friendly(tmp_path, monkeypatch, capsys):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    client = FakeClient(features={"ensemble": False, "private_cards": False, "resume": False})
    monkeypatch.setattr(opt_mod, "HostedClient", lambda: client)
    code = main(["optimise", "--ensemble", "3", "--yes", "--project", str(proj)])
    err = capsys.readouterr().err
    assert code == 2
    assert "starter" in err and "https://thinkerwave.ai/pricing" in err
    assert client.opened == [] and client.closed == [] and client.rewrites == []


def test_later_ensemble_session_refused_keeps_earlier_results(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    proj = make_project(tmp_path)
    client = FakeClient(candidates=lambda g, s: [f"ENS-{s}-{g}"], tokens=lambda g, s: [f"t{s}{g}"],
                        open_errors={2: HostedError(402, "limit_reached", "no")})
    rep = run(proj, client, ensemble=3, generations=1)
    assert [o["ensemble_index"] for o in client.opened] == [0, 1, 2]
    assert client.closed == [("s0", "completed"), ("s1", "completed")]
    assert (rep.run_dir / "proposed_instruction.ens1.md").exists()
    assert (rep.run_dir / "proposed_instruction.ens2.md").exists()
    assert not (rep.run_dir / "proposed_instruction.ens3.md").exists()
    assert any("stopped after 2 of 3" in w and "pricing" in w for w in rep.warnings)
    assert rep.agree_summary is not None



def test_402_message(tmp_path, monkeypatch, capsys):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    client = FakeClient(open_errors={0: HostedError(402, "limit_reached", "no runs left")})
    monkeypatch.setattr(opt_mod, "HostedClient", lambda: client)
    code = main(["optimise", "--yes", "--project", str(proj)])
    err = capsys.readouterr().err
    assert code == 2 and "starter" in err and "https://thinkerwave.ai/pricing" in err
    assert client.closed == []


def test_401_says_login(tmp_path, monkeypatch, capsys):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    code = main(["optimise", "--yes", "--project", str(proj)])  # no key anywhere
    assert code == 2 and "metis login" in capsys.readouterr().err


# ---- server errors in the loop ------------------------------------------------------------------

def test_cap_reached_stops_early(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong={1, 2, 3}))
    proj = make_project(tmp_path)
    client = FakeClient(rewrite_errors={("s0", 3): HostedError(429, "cap_reached")})
    rep = run(proj, client, generations=6)
    assert len(client.rewrites) == 3 and client.closed == [("s0", "completed")]
    assert rep.sessions[0].stop_reason == "cap_reached"


def test_rewrite_failed_retried_once_then_continues(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong={1, 2, 3}))
    proj = make_project(tmp_path)
    e502 = HostedError(502, "rewrite_failed")
    client = FakeClient(rewrite_errors={("s0", 1): e502, ("s0", 2): e502})
    rep = run(proj, client, generations=2)
    # gen 1: two failed attempts (skipped); gen 2: one good rewrite
    assert len(client.rewrites) == 3
    assert rep.sessions[0].history[1].get("skipped") == "rewrite_failed"
    assert client.closed == [("s0", "completed")]


@pytest.mark.parametrize("status,code", [(409, "stale_token"), (410, "expired"), (503, "unavailable")])
def test_session_errors_abort_and_close_abandoned(tmp_path, monkeypatch, status, code):
    install_model(monkeypatch, rule(base_wrong={1}))
    proj = make_project(tmp_path)
    client = FakeClient(rewrite_errors={("s0", 2): HostedError(status, code)})
    with pytest.raises(HostedError):
        run(proj, client, generations=4)
    assert client.closed == [("s0", "abandoned")]
    assert (proj / "metis" / "instruction.md").read_text() == "BASE"


# ---- consistency, budget, cheap -----------------------------------------------------------------

def test_consistency_strict_rule_and_unstable_ids(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    tr, _, _ = split_cases(load_cases(proj / "metis" / "cases.jsonl"), 0)
    flip = int(tr[0].id[1:])
    esc_then_right = int(tr[1].id[1:])

    def b(system, i, k):
        if system != "BASE":
            return "A"
        if i == flip:
            return "A" if k % 2 else "B"
        if i == esc_then_right:
            return "ESCALATE" if k % 2 else "A"
        return "A"
    calls = install_model(monkeypatch, b)
    client = FakeClient()
    rep = run(proj, client, consistency=True, generations=1)
    ev = client.rewrites[0][2]
    assert ev.summary.wrong == 1 and ev.summary.escalated == 1 and ev.summary.right == 38
    assert set(ev.unstable_ids) == {tr[0].id, tr[1].id}
    assert sum(1 for c in calls if c[1] == "BASE" and c[2] == flip) == 2  # a training case: 2 runs
    meta = json.loads((rep.run_dir / "optimise.json").read_text())
    assert meta["cons_k"] == 2 and "experimental" in meta["consistency_note"]


def test_max_calls_applies_across_the_whole_run(tmp_path, monkeypatch):
    calls = install_model(monkeypatch, rule(base_wrong={1}))
    proj = make_project(tmp_path)
    client = FakeClient()
    rep = run(proj, client, generations=6, max_calls=150)
    assert len(calls) <= 150 + 10  # in-flight overshoot at most the concurrency
    assert rep.incomplete
    assert client.closed and client.closed[0][1] == "completed"
    assert (rep.run_dir / "card.md").read_text().count("incomplete")


def test_cheap_flag_and_tokens_sent(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong={1}))
    proj = make_project(tmp_path)
    client = FakeClient()
    run(proj, client, cheap=True, generations=1)
    ev = client.rewrites[0][2]
    assert ev.cheap is True and ev.tokens_per_case == 120


def test_vs_runs_frontier_on_holdout(tmp_path, monkeypatch):
    calls = install_model(monkeypatch, rule(base_wrong={1}))
    proj = make_project(tmp_path)
    rep = run(proj, FakeClient(), generations=1, vs="claude-opus-5-5")
    vs_calls = [c for c in calls if c[0] == "claude-opus-5-5"]
    assert len(vs_calls) == 3 * 60 and all(c[1] == "BASE" for c in vs_calls)
    assert rep.vs_summary is not None and "claude-opus-5-5" in (rep.run_dir / "card.md").read_text()


def test_gap_warning(tmp_path, monkeypatch):
    proj = make_project(tmp_path)
    tr, _, _ = split_cases(load_cases(proj / "metis" / "cases.jsonl"), 0)
    train = {int(c.id[1:]) for c in tr}

    def b(system, i, k):
        if system == "OVERFIT":
            return "A" if i in train else "B"
        return "B" if i % 2 else "A"
    install_model(monkeypatch, b)
    rep = run(proj, FakeClient(candidates=lambda g, s: ["OVERFIT"], tokens=lambda g, s: ["t"]), generations=1)
    assert any("holdout" in w and "training" in w for w in rep.warnings)


def test_small_case_set_refused_and_warned(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    with pytest.raises(UsageError):
        run(make_project(tmp_path, n=20, name="tiny"), FakeClient())
    rep = run(make_project(tmp_path, n=50, name="small"), FakeClient(), generations=1)
    assert any("weak" in w for w in rep.warnings)


def test_cli_optimise_happy_path_and_budget_exit(tmp_path, monkeypatch, capsys):
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    proj = make_project(tmp_path)
    monkeypatch.setattr(opt_mod, "HostedClient", lambda: FakeClient())
    assert main(["optimise", "--yes", "--generations", "1", "--project", str(proj)]) == 0
    out = capsys.readouterr().out
    assert "Optimisation card" in out and "metis accept" in out and "uses 1 of 5" in out
    assert (proj / "metis" / "instruction.md").read_text() == "BASE"
    assert main(["optimise", "--yes", "--max-calls", "100", "--project", str(proj)]) == 3


def test_estimate_printed_with_dollars(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    printed = []
    run(proj, FakeClient(), generations=1, out=printed.append)
    line = next(x for x in printed if x.startswith("Up to "))
    assert f"{(2 + 1) * 40 + 360:,}" in line and "$" in line


def test_unchanged_proposal_is_not_rerun_on_holdout(tmp_path, monkeypatch):
    calls = install_model(monkeypatch, lambda system, i, k: "A" if system == "BASE" else "B")
    proj = make_project(tmp_path)
    rep = run(proj, FakeClient(), generations=1)
    assert not rep.improved
    assert (rep.run_dir / "proposed_instruction.md").read_text() == "BASE"
    holdout_base_calls = sum(1 for c in calls if c[1] == "BASE") - 40
    assert holdout_base_calls == 3 * 60
    assert any("unchanged" in w for w in rep.warnings)
    assert not rep.paired.b_over_a.improvement


def test_declined_start_leaves_no_run_folder(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    client = FakeClient()
    with pytest.raises(UsageError):
        run(proj, client, yes=False, confirm=lambda q: False)
    runs = proj / "metis" / "runs"
    if runs.exists():
        assert not list(runs.glob("*-optimise*"))
    assert client.opened == []


def test_redacted_consent_does_not_cover_inputs(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    asked, printed = [], []

    def confirm(q):
        asked.append(q)
        return True
    run(proj, FakeClient(), redact=True, yes=False, confirm=confirm, out=printed.append, generations=1)
    assert len(asked) == 2 and UserConfig.load().optimise_consent(proj) == "redacted"
    assert any("NOT sent" in x for x in printed)

    asked.clear()
    printed.clear()
    run(proj, FakeClient(), yes=False, confirm=confirm, out=printed.append, generations=1)
    assert len(asked) == 2  # asked again, now with inputs included
    assert any("ARE included" in x for x in printed)
    assert UserConfig.load().optimise_consent(proj) == "inputs"


def test_inputs_consent_covers_redact(tmp_path, monkeypatch):
    install_model(monkeypatch, rule())
    proj = make_project(tmp_path)
    cfg = UserConfig.load()
    cfg.set_optimise_consent(proj, "inputs")
    cfg.save()
    asked = []
    run(proj, FakeClient(), redact=True, yes=False, confirm=lambda q: asked.append(q) or True, generations=1)
    assert len(asked) == 1  # only "Start?"
    assert UserConfig.load().optimise_consent(proj) == "inputs"  # never downgraded


def test_errored_runs_not_sent_as_failures(tmp_path, monkeypatch):
    from metis.providers import ProviderError

    proj = make_project(tmp_path)
    tr, _, _ = split_cases(load_cases(proj / "metis" / "cases.jsonl"), 0)
    broken = int(tr[0].id[1:])
    wrong = int(tr[1].id[1:])

    async def fake(model, system, user, max_tokens):
        i = int(user.split()[0][2:])
        if system == "BASE" and i == broken:
            raise ProviderError("down")
        ans = "B" if (system == "BASE" and i == wrong) else "A"
        return ModelReply(json.dumps({"answer": ans, "reasoning": "r"}), "end_turn", 100, 20, model)
    monkeypatch.setattr(runner, "call_model", fake)
    client = FakeClient()
    run(proj, client, generations=1)
    ev = client.rewrites[0][2]
    assert len(ev.failures) == 1 and ev.failures[0].given_answers == ["B"]


# ---- I2 / I3: money paths ------------------------------------------------------------------------

def test_failing_provider_aborts_before_any_session(tmp_path, monkeypatch, capsys):
    from metis.providers import ProviderError

    async def broken(model, system, user, max_tokens):
        raise ProviderError("environment variable ANTHROPIC_API_KEY is not set")
    monkeypatch.setattr(runner, "call_model", broken)
    proj = make_project(tmp_path)
    client = FakeClient()
    with pytest.raises(opt_mod.ProviderErrors, match="provider errors: ProviderError: environment variable"):
        run(proj, client)
    assert client.opened == [] and client.closed == []
    monkeypatch.setattr(opt_mod, "HostedClient", lambda: client)
    assert main(["optimise", "--yes", "--project", str(proj)]) == 2
    assert "provider errors" in capsys.readouterr().err and client.opened == []


def test_baseline_runs_before_the_session_opens(tmp_path, monkeypatch):
    order = []
    install_model(monkeypatch, rule())
    real = runner.call_model

    async def spy(*a):
        order.append("call")
        return await real(*a)
    monkeypatch.setattr(runner, "call_model", spy)

    class Spy(FakeClient):
        async def open_session(self, *a):
            order.append("open")
            return await super().open_session(*a)
    run(make_project(tmp_path), Spy(), generations=1)
    assert order.index("open") == 40  # all 40 baseline training calls first


@pytest.mark.parametrize("status,code", [(429, "concurrency"), (503, "unavailable"), (0, "network")])
def test_ensemble_open_failure_after_the_first_keeps_finished_sessions(tmp_path, monkeypatch, status, code):
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    client = FakeClient(open_errors={1: HostedError(status, code, "")})
    rep = run(make_project(tmp_path), client, generations=1, ensemble=3)
    assert len(rep.sessions) == 1 and rep.ensemble == 1
    assert any("ensemble stopped after 1 of 3 sessions" in w for w in rep.warnings)
    assert (rep.run_dir / "proposed_instruction.md").exists() and (rep.run_dir / "card.md").exists()
    assert client.closed == [("s0", "completed")]


def test_optimise_json_records_setup_and_proof_lines_for_accept(tmp_path, monkeypatch):
    install_model(monkeypatch, rule(base_wrong=set(range(0, 100, 2))))
    proj = make_project(tmp_path)
    rep = run(proj, FakeClient(), generations=1)
    meta = json.loads((rep.run_dir / "optimise.json").read_text())
    assert meta["config"] == {"model": "claude-haiku-5-5", "mode": "prompt", "format": "free", "agent": None}
    assert meta["proof_lines"] and meta["proof"]["worse"] is False
    from metis.accept import accept
    out = []
    accept(proj, rep.run_dir.name, yes=True, out=out.append)
    assert any("Proof on the held-out cases" in x for x in out)
