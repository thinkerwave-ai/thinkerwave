import asyncio
import json
import os

import pytest

pytest.importorskip("mcp")

from metis import runner
from metis.mcp_server import INSTRUCTIONS, build_server
from metis.providers import ModelReply
from metis.userconfig import UserConfig

YAML = "task: classify support tickets into a priority\nmodel: claude-haiku-5-5\n"
KEY = "mk_live_SECRET123456"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("METIS_API_KEY", KEY)


def make_project(tmp_path, n=100, name="proj"):
    root = tmp_path / name
    m = root / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(YAML)
    (m / "instruction.md").write_text("BASE")
    rows = [json.dumps({"id": f"c{i}", "input": f"in{i} ticket", "expected": "A"}) for i in range(n)]
    (m / "cases.jsonl").write_text("\n".join(rows) + "\n")
    return root


class FakeClient:
    def __init__(self):
        self.opened = []

    async def usage(self):
        return {"plan": "starter", "included_runs_left": 5,
                "features": {"ensemble": True, "private_cards": False, "resume": False}}

    async def open_session(self, task, model, generations, candidates, ensemble_index, key):
        from metis.hosted import Session
        self.opened.append(key)
        return Session("s0", None, {}, "uses 1 of 5 included runs")

    async def rewrite(self, sid, token, evidence, *, task):
        from metis.hosted import RewriteResult
        return RewriteResult(["CAND-X", "CAND-Y"], ["t0", "t1"], 1)

    async def close(self, sid, outcome):
        pass


def install_model(monkeypatch):
    calls = []

    async def fake(model, system, user, max_tokens):
        calls.append(system)
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", 100, 20, model)
    monkeypatch.setattr(runner, "call_model", fake)
    return calls


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def proj(tmp_path):
    return make_project(tmp_path)


@pytest.fixture
def server(proj, clock):
    srv = build_server(proj, client_factory=FakeClient, now=clock)
    return srv


def call(server, name, args):
    res = asyncio.run(server.call_tool(name, args))
    return "".join(getattr(b, "text", "") for b in res.content)


def acall(server, name, args):
    return server.call_tool(name, args)


def set_cap(cap=None, consent="inputs", proj=None):
    u = UserConfig.load()
    if cap is not None:
        u.mcp_spend_cap_usd = cap
    if consent:
        u.set_optimise_consent(proj, consent)
    u.save()


def test_tool_list_has_no_publish_accept_login_trust(server):
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"metis_cases_import", "metis_check", "metis_compare", "metis_card",
                     "metis_optimise_estimate", "metis_optimise_start", "metis_status"}
    assert not any(w in n for n in names for w in ("publish", "accept", "login", "trust"))


def test_paths_confined(server, tmp_path):
    for bad in ("~/.ssh/id_rsa", "../.env", "/etc/passwd", "a/../../x"):
        out = call(server, "metis_cases_import", {"path": bad, "fmt": "jsonl", "input_field": "q"})
        assert "outside project" in out, bad
    secret = tmp_path / "secret.jsonl"
    secret.write_text('{"q": "x"}\n')
    link = tmp_path / "proj" / "link.jsonl"
    link.symlink_to(secret)
    out = call(server, "metis_cases_import", {"path": "link.jsonl", "fmt": "jsonl", "input_field": "q"})
    assert "outside project" in out
    out = call(server, "metis_compare", {"a_instruction": "../secret.jsonl", "b_instruction": "x"})
    assert "outside project" in out


def test_cases_import_inside_project(server, proj):
    log = proj / "log.jsonl"
    log.write_text("\n".join(json.dumps({"q": f"question {i}", "a": "A"}) for i in range(5)) + "\n")
    out = call(server, "metis_cases_import", {"path": "log.jsonl", "fmt": "jsonl", "input_field": "q",
                                              "answer_field": "a"})
    assert "5 drafts" in out and "metis cases label" in out
    assert list((proj / "metis" / "runs").glob("*-cases*/drafts.jsonl"))


def test_check_runs_and_returns_card(server, proj, monkeypatch):
    install_model(monkeypatch)
    set_cap(5.0, consent=None)
    out = call(server, "metis_check", {"k": 1})
    assert "right" in out.lower() and KEY not in out
    assert list((proj / "metis" / "runs").glob("*-check*/card.md"))


def test_check_respects_max_spend_and_cap(server, proj, monkeypatch):
    seen = {}

    async def fake_check(project, **kw):
        seen.update(kw)
        raise RuntimeError("stop")
    import metis.check as chk
    monkeypatch.setattr(chk, "check", fake_check)
    set_cap(1.0, proj=proj)
    out = call(server, "metis_check", {"k": 1, "max_spend": 50})
    assert "RuntimeError: stop" in out
    assert seen["max_spend"] == 1.0 and seen["ci_trust"] is False
    seen.clear()
    call(server, "metis_check", {"k": 1, "max_spend": 0.25})
    assert seen["max_spend"] == 0.25


def test_trust_required_message(tmp_path, clock, monkeypatch):
    proj = make_project(tmp_path, name="p2")
    (proj / "metis" / "agent.yaml").write_text(YAML + "scorer: python:mymod:fn\n")
    set_cap(5.0, consent=None)
    srv = build_server(proj, client_factory=FakeClient, now=clock)
    out = call(srv, "metis_check", {"k": 1})
    assert "metis trust" in out and "terminal" in out


def test_project_dir_env(proj, monkeypatch, clock):
    monkeypatch.setenv("METIS_PROJECT_DIR", str(proj))
    monkeypatch.chdir("/")
    srv = build_server(client_factory=FakeClient, now=clock)
    out = call(srv, "metis_cases_import", {"path": "../x", "fmt": "jsonl", "input_field": "q"})
    assert "outside project" in out


# ---- paid flow -------------------------------------------------------------------------------------

def test_paid_needs_estimate_token(server, proj):
    set_cap(5.0, proj=proj)
    out = call(server, "metis_optimise_start", {"confirm_token": "nope"})
    assert "no such estimate" in out


def test_estimate_contents(server, proj):
    set_cap(5.0, proj=proj)
    est = json.loads(call(server, "metis_optimise_estimate", {}))
    assert est["estimated_calls"] > 0 and "included runs" in est["usage_line"]
    assert est["confirm_token"] and est["consent_fields"] and "explicit yes" in est["next"]
    assert KEY not in json.dumps(est)


def test_mcp_spend_cap(server, proj):
    set_cap(None, proj=proj)  # cap stays 0
    est = json.loads(call(server, "metis_optimise_estimate", {}))
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "mcp_spend_cap_usd" in out and "metis.toml" in out
    assert UserConfig.load().mcp_spend_cap_usd == 0  # the server never writes it


def test_estimate_over_cap_refused(server, proj):
    set_cap(0.0001, proj=proj)
    est = json.loads(call(server, "metis_optimise_estimate", {}))
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "cap" in out and "exceeds" in out


def test_consent_never_granted_by_mcp(server, proj):
    set_cap(5.0, consent=None, proj=proj)
    est = json.loads(call(server, "metis_optimise_estimate", {}))
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "metis optimise" in out and "terminal" in out
    assert UserConfig.load().optimise_consent(proj) is None


def test_token_expires_and_is_bound_to_args(server, proj, clock):
    set_cap(5.0, proj=proj)
    est = json.loads(call(server, "metis_optimise_estimate", {"generations": 2}))
    # a changed argument means a different estimate: token for generations=2 cannot start generations=6
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"], "generations": 6})
    assert "different from the estimate" in out
    clock.t += 601
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "expired" in out


def test_start_runs_in_background_and_token_single_use(server, proj, monkeypatch, tmp_path):
    install_model(monkeypatch)
    set_cap(50.0, proj=proj)

    async def scenario():
        est = json.loads((await acall(server, "metis_optimise_estimate", {"generations": 1, "candidates": 1}))
                         .content[0].text)
        out = json.loads((await acall(server, "metis_optimise_start",
                                      {"confirm_token": est["confirm_token"]})).content[0].text)
        run = out["run"]
        again = (await acall(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})).content[0].text
        for _ in range(400):
            st = json.loads((await acall(server, "metis_status", {"run": run})).content[0].text)
            if st["state"] != "running":
                break
            await asyncio.sleep(0.05)
        return out, again, st

    out, again, st = asyncio.run(scenario())
    assert "run" in out and "already used" in again
    assert st["state"] == "done", st
    assert st["card_md"].endswith("card.md") and os.path.exists(st["card_md"])
    assert "metis accept" in st["next"]
    # instruction.md is untouched
    assert (proj / "metis" / "instruction.md").read_text() == "BASE"
    card = call(server, "metis_card", {"run": out["run"]})
    assert "self-reported" in card.lower()
    assert KEY not in card


def test_card_run_path_confined(server):
    assert "outside project" in call(server, "metis_card", {"run": "../../etc"})


def test_instructions_text():
    t = INSTRUCTIONS.lower()
    for needle in ("verbatim", "proven", "explicit yes", "consistency", "metis accept"):
        assert needle in t
    assert "determinis" not in t
    assert "never promise identical output" in t


def test_key_never_returned(proj, clock):
    class Leaky(FakeClient):
        async def usage(self):
            from metis.hosted import HostedError
            raise HostedError(500, "boom", f"bad key {KEY}")
    srv = build_server(proj, client_factory=Leaky, now=clock)
    out = call(srv, "metis_optimise_estimate", {})
    assert KEY not in out and "error" in out


def _estimate(server, **kw):
    return json.loads(call(server, "metis_optimise_estimate", kw))


def test_changed_agent_yaml_or_cases_refused(server, proj):
    set_cap(50.0, proj=proj)
    est = _estimate(server)
    (proj / "metis" / "agent.yaml").write_text(YAML + "format: fixed\n")
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "changed since the estimate" in out
    (proj / "metis" / "agent.yaml").write_text(YAML)
    est = _estimate(server)
    with open(proj / "metis" / "cases.jsonl", "a") as f:
        f.write(json.dumps({"id": "extra", "input": "more", "expected": "A"}) + "\n")
    out = call(server, "metis_optimise_start", {"confirm_token": est["confirm_token"]})
    assert "changed since the estimate" in out


def test_k_capped_and_vs_noted(server):
    assert "between 1 and 10" in call(server, "metis_check", {"k": 11})
    assert "between 1 and 10" in call(server, "metis_compare", {"a_model": "x", "b_model": "y", "k": 50})
    assert "`vs`" in INSTRUCTIONS


def test_consent_vanishing_after_precheck_is_never_written(proj, clock, monkeypatch):
    install_model(monkeypatch)
    set_cap(50.0, proj=proj)
    clients = []

    class Racy(FakeClient):
        def __init__(self):
            super().__init__()
            clients.append(self)

        async def usage(self):
            if len(clients) > 1:  # the start's client: consent disappears after the MCP pre-check
                u = UserConfig.load()
                u.data.pop("optimise_consent", None)
                u.save()
            return await super().usage()
    srv = build_server(proj, client_factory=Racy, now=clock)

    async def scenario():
        est = json.loads((await acall(srv, "metis_optimise_estimate", {"generations": 1, "candidates": 1}))
                         .content[0].text)
        run = json.loads((await acall(srv, "metis_optimise_start", {"confirm_token": est["confirm_token"]}))
                         .content[0].text)["run"]
        for _ in range(200):
            st = json.loads((await acall(srv, "metis_status", {"run": run})).content[0].text)
            if st["state"] != "running":
                return st
            await asyncio.sleep(0.05)
    st = asyncio.run(scenario())
    assert st["state"] == "failed" and "not started" in st["error"]
    assert UserConfig.load().optimise_consent(proj) is None
    assert clients[-1].opened == []


def test_provider_env_keys_scrubbed(proj, clock, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ZZZ999999")

    class Leaky(FakeClient):
        async def usage(self):
            raise RuntimeError("boom sk-ant-ZZZ999999")
    srv = build_server(proj, client_factory=Leaky, now=clock)
    out = call(srv, "metis_optimise_estimate", {})
    assert "sk-ant-ZZZ999999" not in out and "RuntimeError" in out


@pytest.mark.parametrize("name", [".env", ".env.local", "sub/.ssh/known", ".git/config", "a.pem", "k.KEY", "x.p12",
                                  "x.pfx", "id_rsa", "id_rsa.pub", "id_ed25519", "credentials.json", "credentials"])
def test_secret_like_files_refused_inside_project(server, proj, name):
    f = proj / name
    os.makedirs(f.parent, exist_ok=True)
    f.write_text('{"q": "x"}\n')
    for raw in (name, str(f)):
        out = call(server, "metis_cases_import", {"path": raw, "fmt": "jsonl", "input_field": "q"})
        assert "looks like a secret file" in out, (raw, out)
    out = call(server, "metis_compare", {"a_instruction": name, "b_instruction": "metis/instruction.md"})
    assert "looks like a secret file" in out


def test_symlink_to_secret_inside_project_refused(server, proj):
    (proj / ".env").write_text('{"q": "x"}\n')
    (proj / "plain.jsonl").symlink_to(proj / ".env")
    out = call(server, "metis_cases_import", {"path": "plain.jsonl", "fmt": "jsonl", "input_field": "q"})
    assert "looks like a secret file" in out


def test_ordinary_names_are_not_refused(server, proj):
    (proj / "envelope.jsonl").write_text('{"q": "x"}\n')
    out = call(server, "metis_cases_import", {"path": "envelope.jsonl", "fmt": "jsonl", "input_field": "q"})
    assert "secret" not in out


def test_crlf_instruction_is_read_with_newlines(server, proj, monkeypatch):
    from metis import training
    (proj / "metis" / "instruction.md").write_bytes(b"line one\r\nline two\r\n")
    seen = []
    real = training.estimate_usd
    monkeypatch.setattr(training, "estimate_usd", lambda cfg, n, baseline, cases: (seen.append(baseline), real(cfg, n, baseline, cases))[1])
    set_cap(5.0, proj=proj)
    call(server, "metis_optimise_estimate", {})
    assert seen and "\r" not in seen[0] and seen[0] == "line one\nline two\n"


@pytest.mark.parametrize("bad", ["/etc/hosts", "../../etc/hosts"])
def test_check_and_compare_refuse_instruction_outside_project(server, proj, monkeypatch, bad):
    calls = install_model(monkeypatch)
    set_cap(5.0, consent=None)
    (proj / "metis" / "agent.yaml").write_text(YAML + f"instruction_file: {json.dumps(bad)}\n")
    for tool, args in (("metis_check", {"k": 1}), ("metis_compare", {"a_model": "x/claude-haiku-5-5", "b_model": "x/gpt-5", "k": 1}),
                       ("metis_optimise_estimate", {})):
        out = call(server, tool, args)
        assert out.startswith("error") and "instruction_file" in out, (tool, out)
    assert calls == []


def test_check_refuses_symlinked_cases_and_secret_named_instruction(server, proj, monkeypatch, tmp_path):
    calls = install_model(monkeypatch)
    set_cap(5.0, consent=None)
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"id": "x", "input": "SECRET", "expected": "A"}) + "\n")
    cases = proj / "metis" / "cases.jsonl"
    cases.rename(proj / "metis" / "kept.jsonl")
    os.symlink(outside, cases)
    out = call(server, "metis_check", {"k": 1})
    assert "outside metis" in out and calls == []
    cases.unlink()
    (proj / "metis" / "kept.jsonl").rename(cases)
    (proj / "metis" / ".env").write_text("SECRET=1")
    (proj / "metis" / "agent.yaml").write_text(YAML + "instruction_file: .env\n")
    out = call(server, "metis_check", {"k": 1})
    assert "secret" in out and calls == []



# ---- I8: every spending tool needs the cap, measurable cost, and one budget per call -----------------

def test_check_and_compare_refused_while_cap_is_zero(server, proj, monkeypatch):
    calls = install_model(monkeypatch)
    for tool, args in (("metis_check", {"k": 1}),
                       ("metis_compare", {"a_model": "anthropic/claude-haiku-5-5", "b_model": "openai/gpt-5"})):
        out = call(server, tool, args)
        assert "mcp_spend_cap_usd is 0" in out and "spending through MCP is off" in out, tool
    assert calls == [] and not (proj / "metis" / "runs").exists()


def test_unmeasurable_cost_refused(server, proj, monkeypatch):
    calls = install_model(monkeypatch)
    set_cap(5.0, consent=None)
    assert "no price is known" in call(server, "metis_check", {"k": 1, "vs": "x/unpriced-model"})
    assert "no price is known" in call(server, "metis_compare", {"a_model": "x/unpriced", "b_model": "x/gpt-5"})
    (proj / "metis" / "agent.yaml").write_text(
        "task: classify support tickets into a priority\nmode: endpoint\nagent: http://localhost:9/x\n")
    assert "cannot measure" in call(server, "metis_check", {"k": 1})
    assert calls == []


def test_cap_is_one_budget_across_main_and_vs(server, proj, monkeypatch):
    install_model(monkeypatch)  # each call: 100 in + 20 out on claude-haiku-5-5 = $0.0002
    set_cap(0.01, consent=None)  # 50 calls: the main run (100 cases x 1) alone uses it up
    out = call(server, "metis_check", {"k": 1, "vs": "claude-opus-5-5"})
    assert "incomplete" in out
    assert not list((proj / "metis" / "runs").glob("*-check-vs/results.jsonl"))  # vs never got any budget
    spent = 0.0
    for f in (proj / "metis" / "runs").glob("*-check*/results.jsonl"):
        spent += sum(json.loads(x)["cost_usd"] or 0 for x in f.read_text().splitlines() if x.strip())
    assert spent <= 0.01 + 10 * 0.0002  # at most `concurrency` calls in flight past the cap


def test_unmeasured_reply_stops_the_call(server, proj, monkeypatch):
    async def fake(model, system, user, max_tokens):
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", None, None, model)
    monkeypatch.setattr(runner, "call_model", fake)
    set_cap(5.0, consent=None)
    out = call(server, "metis_check", {"k": 1})
    assert "incomplete" in out.lower()
