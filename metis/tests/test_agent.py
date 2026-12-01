import asyncio
import json

import httpx
import pytest

from metis import providers
from metis.agent import Agent, LockMismatch, write_lock
from metis.errors import UsageError

YAML = "task: classify support tickets into a priority\nmodel: anthropic/claude-sonnet-5-5\n"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def project(tmp_path, ensemble=("rules one", "rules two", "rules three")):
    m = tmp_path / "proj" / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(YAML)
    (m / "instruction.md").write_text("base rules")
    for i, text in enumerate(ensemble, 1):
        (m / f"instruction.ens{i}.md").write_text(text)
    return tmp_path / "proj"


def serve(monkeypatch, answers, usage=True):
    """Mock Anthropic: the reply depends on the system prompt. Any non-anthropic host fails the test."""
    seen = []

    def handler(req):
        seen.append(req.url.host)
        assert req.url.host == "api.anthropic.com", f"unexpected host {req.url.host}"
        body = json.loads(req.content)
        ans = answers[body["system"]]
        data = {"content": [{"type": "text", "text": f'{{"answer": "{ans}", "reasoning": "r"}}'}],
                "stop_reason": "end_turn"}
        if usage:
            data["usage"] = {"input_tokens": 1000, "output_tokens": 100}
        return httpx.Response(200, json=data)

    monkeypatch.setattr(providers, "_transport", httpx.MockTransport(handler))
    return seen


def test_no_lock_single_mode_works_agree_needs_ensemble(tmp_path, monkeypatch):
    p = project(tmp_path, ensemble=())
    serve(monkeypatch, {"base rules": "high"})
    a = Agent.load(p / "metis" / "agent.yaml")
    r = a.ask("ticket text")
    assert (r.answer, r.escalated, r.agreement) == ("high", False, 1.0) and r.cost_usd is not None
    with pytest.raises(UsageError, match="metis optimise --ensemble 3"):
        a.ask("ticket text", mode="agree")


def test_agent_refuses_hash_mismatch(tmp_path):
    p = project(tmp_path)
    lock = write_lock(p)
    assert json.loads(lock.read_text())["instruction_sha256"]
    Agent.load(p / "metis" / "agent.yaml")  # accepted state loads
    (p / "metis" / "instruction.md").write_text("tampered")
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_agent_refuses_ensemble_mismatch_and_missing(tmp_path):
    p = project(tmp_path)
    write_lock(p)
    f = p / "metis" / "instruction.ens2.md"
    f.write_text("changed")
    with pytest.raises(LockMismatch, match="instruction.ens2.md"):
        Agent.load(p / "metis" / "agent.yaml")
    f.unlink()
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_lock_format(tmp_path):
    p = project(tmp_path)
    data = json.loads(write_lock(p).read_text())
    assert set(data) == {"metis_version", "model", "mode", "format", "agent", "max_tokens", "escalate_token",
                         "scorer", "trust_fingerprint", "instruction_sha256", "ensemble"}
    assert [e["path"] for e in data["ensemble"]] == [f"metis/instruction.ens{i}.md" for i in (1, 2, 3)]
    assert data["model"] == "anthropic/claude-sonnet-5-5" and data["mode"] == "prompt"


def test_garbled_lock_is_usage_error(tmp_path):
    p = project(tmp_path)
    (p / "metis" / "agent.lock").write_text("{nope")
    with pytest.raises(UsageError, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_agree_mode_escalates_on_disagreement(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)
    serve(monkeypatch, {"rules one": "A", "rules two": "A", "rules three": "B"})
    r = Agent.load(p / "metis" / "agent.yaml").ask("t", mode="agree")
    assert r.escalated and r.answer is None and r.agreement == pytest.approx(0.667, abs=1e-3)
    assert r.cost_usd == pytest.approx(3 * (1000 * 2.0 + 100 * 10.0) / 1e6)


def test_agree_mode_answers_on_unanimity_after_normalising(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)
    serve(monkeypatch, {"rules one": "C7", "rules two": "c7 ", "rules three": " C7"})
    r = Agent.load(p / "metis" / "agent.yaml").ask("t", mode="agree", k=3)
    assert not r.escalated and r.answer == "C7" and r.agreement == 1.0


def test_agree_mode_member_escalating_escalates(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)
    serve(monkeypatch, {"rules one": "A", "rules two": "A", "rules three": "ESCALATE"})
    r = Agent.load(p / "metis" / "agent.yaml").ask("t", mode="agree")
    assert r.escalated and r.answer is None and r.agreement == pytest.approx(0.667, abs=1e-3)


def test_agree_mode_k_must_match(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)
    a = Agent.load(p / "metis" / "agent.yaml")
    with pytest.raises(UsageError, match="3 members"):
        a.ask("t", mode="agree", k=5)


def test_agree_mode_member_failure_escalates(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)

    def handler(req):
        if json.loads(req.content)["system"] == "rules three":
            return httpx.Response(400, text="bad")
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"answer": "A", "reasoning": "r"}'}],
                                         "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})

    monkeypatch.setattr(providers, "_transport", httpx.MockTransport(handler))
    r = Agent.load(p / "metis" / "agent.yaml").ask("t", mode="agree")
    assert r.escalated and r.cost_usd is None


def test_single_escalate_and_unknown_cost(tmp_path, monkeypatch):
    p = project(tmp_path, ensemble=())
    serve(monkeypatch, {"base rules": "ESCALATE"}, usage=False)
    r = Agent.load(p / "metis" / "agent.yaml").ask("t")
    assert r.escalated and r.answer is None and r.cost_usd is None


def test_ask_makes_no_thinkerwave_calls(tmp_path, monkeypatch):
    p = project(tmp_path)
    write_lock(p)
    seen = serve(monkeypatch, {"base rules": "A", "rules one": "A", "rules two": "A", "rules three": "A"})
    a = Agent.load(p / "metis" / "agent.yaml")
    a.ask("t")
    a.ask("t", mode="agree")
    assert len(seen) == 4 and set(seen) == {"api.anthropic.com"}  # the mock handler also asserts per request
    assert not any("thinkerwave" in h for h in seen)


def test_ask_inside_event_loop_points_to_aask(tmp_path, monkeypatch):
    p = project(tmp_path, ensemble=())
    serve(monkeypatch, {"base rules": "A"})
    a = Agent.load(p / "metis" / "agent.yaml")

    async def inside():
        with pytest.raises(RuntimeError, match="aask"):
            a.ask("t")
        return (await a.aask("t")).answer

    assert asyncio.run(inside()) == "A"


def _edit_yaml(p, old, new):
    f = p / "metis" / "agent.yaml"
    f.write_text(f.read_text().replace(old, new))


def test_lock_model_mode_format_mismatch(tmp_path):
    p = project(tmp_path)
    write_lock(p)
    _edit_yaml(p, "anthropic/claude-sonnet-5-5", "anthropic/claude-haiku-5-5")
    with pytest.raises(LockMismatch, match="model.*claude-haiku-5-5.*claude-sonnet-5-5.*metis accept"):
        Agent.load(p / "metis" / "agent.yaml")
    _edit_yaml(p, "anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5")
    Agent.load(p / "metis" / "agent.yaml")
    _edit_yaml(p, "model:", "format: fixed\nmodel:")
    with pytest.raises(LockMismatch, match="format.*'fixed'.*'free'.*metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


@pytest.mark.parametrize("drop", ["model", "mode", "format", "agent", "max_tokens", "escalate_token", "scorer",
                                  "ensemble", "instruction_sha256"])
def test_lock_missing_key_is_mismatch(tmp_path, drop):
    p = project(tmp_path)
    lock = write_lock(p)
    data = json.loads(lock.read_text())
    del data[drop]
    lock.write_text(json.dumps(data))
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_garbled_lock_is_lock_mismatch(tmp_path):
    p = project(tmp_path)
    (p / "metis" / "agent.lock").write_text("{nope")
    with pytest.raises(LockMismatch):
        Agent.load(p / "metis" / "agent.yaml")


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_agent_sends_same_user_message_as_runner(tmp_path, monkeypatch, fmt):
    from metis import runner
    from metis.cases import Case
    from metis.runs import new_run_dir
    p = project(tmp_path, ensemble=())
    _edit_yaml(p, "model:", f"format: {fmt}\nmodel:")
    users = []

    def handler(req):
        users.append(json.loads(req.content)["messages"][0]["content"])
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"answer": "A", "reasoning": "r"}'}],
                                         "stop_reason": "end_turn"})

    monkeypatch.setattr(providers, "_transport", httpx.MockTransport(handler))
    a = Agent.load(p / "metis" / "agent.yaml")
    a.ask("ticket text")
    asyncio.run(runner.run_cases(a.cfg, a.instruction, [Case(id="c", input="ticket text", expected="A")], 1,
                                 run_dir=new_run_dir(p, "t"), project_dir=p))
    assert len(users) == 2 and users[0] == users[1]


@pytest.mark.parametrize("line", ["max_tokens: 100", "escalate_token: PASS", "scorer: set",
                                  "mode: endpoint\nagent: http://localhost:9/x"])
def test_lock_enforces_runtime_settings(tmp_path, line):
    p = project(tmp_path)
    write_lock(p)
    y = p / "metis" / "agent.yaml"
    y.write_text(y.read_text() + line + "\n")
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(y)


def test_no_lock_warns_once(tmp_path):
    import warnings as w
    p = project(tmp_path)
    with w.catch_warnings(record=True) as seen:
        w.simplefilter("always")
        Agent.load(p / "metis" / "agent.yaml")
        Agent.load(p / "metis" / "agent.yaml")
    msgs = [str(x.message) for x in seen if "no agent.lock" in str(x.message)]
    assert len(msgs) == 1 and "unaccepted instruction" in msgs[0]


# ---- the accepted agent.lock is the production approval for an endpoint project ------------------

from metis import endpoint, trust  # noqa: E402


def endpoint_project(tmp_path, agent, module=None):
    p = tmp_path / "proj"
    (p / "metis").mkdir(parents=True)
    (p / "metis" / "agent.yaml").write_text(
        f"task: classify support tickets into a priority\nmode: endpoint\nagent: {agent}\n")
    (p / "metis" / "instruction.md").write_text("base rules")
    if module is not None:
        (p / "myagent.py").write_text(module)
    return p


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr(endpoint, "_resolve", lambda host: ["93.184.216.34"])
    monkeypatch.setattr(endpoint, "_transport", httpx.MockTransport(
        lambda req: httpx.Response(200, json={"answer": "high", "reasoning": "r"})))
    import sys
    yield
    sys.modules.pop("myagent", None)


URL = "https://agent.example.com/run"
MOD = "def run(i, x):\n    return 'high'\n"


def test_lock_approves_remote_endpoint_without_trust_record(tmp_path, remote):
    p = endpoint_project(tmp_path, URL)
    write_lock(p)  # METIS_CONFIG_DIR is empty: no per-path trust record
    assert Agent.load(p / "metis" / "agent.yaml").ask("t").answer == "high"


def test_lock_approves_python_agent_without_trust_record(tmp_path, remote):
    p = endpoint_project(tmp_path, "myagent:run", MOD)
    write_lock(p)
    assert Agent.load(p / "metis" / "agent.yaml").ask("t").answer == "high"


def test_changed_module_after_accept_is_lock_mismatch(tmp_path, remote):
    p = endpoint_project(tmp_path, "myagent:run", MOD)
    write_lock(p)
    (p / "myagent.py").write_text(MOD + "# edited\n")
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_changed_url_after_accept_is_lock_mismatch(tmp_path, remote):
    p = endpoint_project(tmp_path, URL)
    write_lock(p)
    y = p / "metis" / "agent.yaml"
    y.write_text(y.read_text().replace("agent.example.com", "evil.example.com"))
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(y)


def test_old_lock_without_fingerprint_is_lock_mismatch(tmp_path, remote):
    p = endpoint_project(tmp_path, URL)
    lock = write_lock(p)
    data = json.loads(lock.read_text())
    del data["trust_fingerprint"]
    lock.write_text(json.dumps(data))
    with pytest.raises(LockMismatch, match="metis accept"):
        Agent.load(p / "metis" / "agent.yaml")


def test_no_lock_and_no_trust_still_requires_trust(tmp_path, remote):
    for p in (endpoint_project(tmp_path, URL), ):
        with pytest.warns(UserWarning):
            a = Agent.load(p / "metis" / "agent.yaml")
        with pytest.raises(trust.TrustRequired):
            a.ask("t")


def test_cli_check_on_locked_project_still_requires_trust(tmp_path, remote):
    from metis.cli import main

    p = endpoint_project(tmp_path, URL)
    (p / "metis" / "cases.jsonl").write_text(json.dumps({"id": "1", "input": "x", "expected": "high"}) + "\n")
    write_lock(p)  # an accepted lock does not approve the CLI
    assert main(["check", "--project", str(p)]) == 2
