import asyncio
import http.client
import json

import pytest

from metis import labeler
from metis.cases import load_cases
from metis.errors import UsageError
from metis.importers import Draft
from metis.labeler import start_labeler, suggest_answers
from metis.providers import ModelReply, ProviderError


def _drafts():
    return [
        Draft(id="a", input="plain question", agent_answer="A"),
        Draft(id="b", input="<script>alert(1)</script>", agent_answer="B", suggested="S"),
        Draft(id="c", input="third", agent_answer="C", expected="E", label_source="correction"),
        Draft(id="d", input="fourth", agent_answer="D", suggested="never confirmed"),
    ]


class Client:
    def __init__(self, h):
        self.h = h

    def req(self, method, path, *, body=None, headers=None, host=None, token=True):
        c = http.client.HTTPConnection("127.0.0.1", self.h.port, timeout=5)
        hdrs = {"Host": host or f"127.0.0.1:{self.h.port}"}
        if token and method == "POST":
            hdrs["X-Metis-Token"] = self.h.token
        hdrs.update(headers or {})
        data = json.dumps(body).encode() if body is not None else None
        if data:
            hdrs["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=hdrs)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, dict(r.getheaders()), raw

    def decide(self, id, action, text=None, **kw):
        return self.req("POST", "/api/decision", body={"id": id, "action": action, "text": text}, **kw)


@pytest.fixture
def lab(tmp_path):
    handles = []

    def make(drafts=None, **kw):
        h = start_labeler(drafts if drafts is not None else _drafts(), tmp_path / "metis" / "cases.jsonl", **kw)
        handles.append(h)
        return h, Client(h)

    yield make
    for h in handles:
        h.shutdown()


def test_labeler_security(lab):
    h, c = lab()
    assert h.url.startswith(f"http://127.0.0.1:{h.port}/?t=") and len(h.token) >= 43
    assert h.server_address[0] == "127.0.0.1"
    # no token / wrong token
    assert c.req("GET", "/")[0] == 403
    assert c.req("GET", "/?t=wrong")[0] == 403
    assert c.req("GET", "/api/state")[0] == 403
    assert c.req("POST", "/api/finish", token=False, body={})[0] == 403
    assert c.req("POST", "/api/decision", headers={"X-Metis-Token": "wrong"}, body={})[0] == 403
    # token in a query string does not authorise the API
    assert c.req("GET", f"/api/state?t={h.token}")[0] == 403
    # bad host (DNS rebinding)
    assert c.req("GET", f"/?t={h.token}", host="evil.com")[0] == 403
    assert c.req("GET", f"/?t={h.token}", host=f"evil.com:{h.port}")[0] == 403
    assert c.req("POST", "/api/finish", host="evil.com", body={})[0] == 403
    # bad origin on POST, even with the right token
    st, _, _ = c.decide("a", "skip", headers={"Origin": "http://evil.com"})
    assert st == 403
    st, _, _ = c.decide("a", "skip", headers={"Origin": f"http://127.0.0.1:{h.port}.evil.com"})
    assert st == 403
    # allowed hosts and origins work
    st, hdr, page = c.req("GET", f"/?t={h.token}", host=f"localhost:{h.port}")
    assert st == 200
    assert c.decide("a", "skip", headers={"Origin": f"http://localhost:{h.port}"})[0] == 200
    assert c.decide("a", "skip", headers={"Origin": f"http://127.0.0.1:{h.port}"})[0] == 200
    assert c.decide("a", "skip")[0] == 200  # no Origin header at all


def test_page_headers_and_escaping(lab):
    h, c = lab()
    st, hdr, page = c.req("GET", f"/?t={h.token}")
    assert st == 200
    csp = hdr["Content-Security-Policy"]
    assert csp.startswith("default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-")
    assert csp.endswith("; connect-src 'self'")
    nonce = csp.split("'nonce-")[1].split("'")[0]
    assert len(nonce) >= 16 and f'nonce="{nonce}"' in page.decode()
    assert hdr["X-Content-Type-Options"] == "nosniff" and "text/html" in hdr["Content-Type"]
    text = page.decode()
    assert "innerHTML" not in text and "textContent" in text and "<script>alert" not in text
    # two pages, two nonces
    _, hdr2, _ = c.req("GET", f"/?t={h.token}")
    assert hdr2["Content-Security-Policy"] != csp
    # the untrusted text only travels as inert JSON
    st, hdr, state = c.req("GET", "/api/state", headers={"X-Metis-Token": h.token})
    assert st == 200 and hdr["Content-Type"].startswith("application/json")
    assert hdr["X-Content-Type-Options"] == "nosniff" and "Content-Security-Policy" in hdr
    assert b"<script>" not in state
    assert json.loads(state)["cases"][1]["input"] == "<script>alert(1)</script>"
    # error responses carry the headers too
    assert c.req("GET", "/")[1]["X-Content-Type-Options"] == "nosniff"


def test_unknown_path_and_bad_bodies(lab):
    h, c = lab()
    assert c.req("GET", "/nope", headers={"X-Metis-Token": h.token})[0] == 404
    assert c.req("POST", "/api/decision", body={"id": "zzz", "action": "skip"})[0] == 400
    assert c.decide("a", "explode")[0] == 400
    assert c.decide("a", "correct", text="  ")[0] == 400
    assert c.decide("a", "confirm")[0] == 200  # agent answer is the candidate
    assert c.decide("a", "correct", text="x" * 20001)[0] == 400
    try:  # the server refuses without reading the body, so the client may see a reset instead
        assert c.req("POST", "/api/decision", body={"id": "a", "action": "correct", "text": "y" * 2_000_000})[0] == 413
    except (ConnectionError, http.client.HTTPException):
        pass
    assert c.req("GET", "/api/state", headers={"X-Metis-Token": h.token})[0] == 200  # still serving


def test_save_on_finish_label_sources(lab, tmp_path):
    h, c = lab()
    assert c.decide("a", "confirm")[0] == 200          # agent answer, human-confirmed
    assert c.decide("b", "confirm")[0] == 200          # suggested -> confirmed-draft
    assert c.decide("c", "confirm")[0] == 200          # source correction kept
    # d: suggestion never confirmed -> skipped, not saved
    assert c.decide("d", "skip")[0] == 200
    st, _, body = c.req("POST", "/api/finish", body={})
    assert st == 200 and json.loads(body)["saved"] == 3
    assert h.done.wait(2)
    cases = {x.id: x for x in load_cases(tmp_path / "metis" / "cases.jsonl")}
    assert set(cases) == {"a", "b", "c"}
    assert (cases["a"].expected, cases["a"].label_source) == ("A", "human")
    assert (cases["b"].expected, cases["b"].label_source) == ("S", "confirmed-draft")
    assert (cases["c"].expected, cases["c"].label_source) == ("E", "correction")
    assert not list((tmp_path / "metis").glob("*.tmp")) and not list((tmp_path / "metis").glob(".*tmp*"))


def test_unconfirmed_drafts_not_saved(lab, tmp_path):
    h, c = lab([Draft(id="x", input="q", agent_answer="A", suggested="S"),
                Draft(id="y", input="q2", agent_answer="B", suggested="T")])
    assert c.decide("y", "correct", text="typed")[0] == 200
    st, _, body = c.req("POST", "/api/finish", body={})
    assert st == 200 and json.loads(body)["saved"] == 1
    cases = load_cases(tmp_path / "metis" / "cases.jsonl")
    assert [(x.id, x.expected, x.label_source) for x in cases] == [("y", "typed", "human")]
    assert "S" not in (tmp_path / "metis" / "cases.jsonl").read_text()


def test_finish_with_nothing_labelled(lab, tmp_path):
    h, c = lab([Draft(id="a", input="q", agent_answer="A", suggested="S")])
    st, _, body = c.req("POST", "/api/finish", body={})
    assert st == 409 and not h.done.is_set()
    assert not (tmp_path / "metis" / "cases.jsonl").exists()


def test_client_cannot_set_label_source(lab, tmp_path):
    h, c = lab()
    c.req("POST", "/api/decision", body={"id": "b", "action": "confirm", "label_source": "human", "expected": "evil"})
    c.req("POST", "/api/finish", body={})
    cs = load_cases(tmp_path / "metis" / "cases.jsonl")
    assert (cs[0].expected, cs[0].label_source) == ("S", "confirmed-draft")


def test_refuse_append_force(lab, tmp_path):
    out = tmp_path / "metis" / "cases.jsonl"
    out.parent.mkdir()
    out.write_text(json.dumps({"id": "a", "input": "old", "expected": "OLD"}) + "\n"
                   + json.dumps({"id": "z", "input": "zz", "expected": "Z"}) + "\n")
    with pytest.raises(UsageError):
        start_labeler(_drafts(), out)
    h, c = lab(existing="append")
    c.decide("a", "confirm")
    c.decide("b", "confirm")
    st, _, body = c.req("POST", "/api/finish", body={})
    res = json.loads(body)
    assert st == 200 and res["saved"] == 4 and res["added"] == 2 and res["kept_existing_duplicates"] == 1
    got = {x.id: x.expected for x in load_cases(out)}
    assert got == {"a": "OLD", "z": "Z", "b": "S", "c": "E"}  # c was pre-labelled
    h2, c2 = lab(existing="force")
    c2.decide("a", "confirm")
    c2.req("POST", "/api/finish", body={})
    assert [x.id for x in load_cases(out)] == ["a", "c"]  # c is pre-labelled
    assert load_cases(out)[0].expected == "A"


def test_file_appearing_after_start_is_not_overwritten(lab, tmp_path):
    h, c = lab()
    c.decide("a", "confirm")
    h_out = tmp_path / "metis" / "cases.jsonl"
    h_out.parent.mkdir(exist_ok=True)
    h_out.write_text(json.dumps({"id": "q", "input": "i", "expected": "e"}) + "\n")
    st, _, _ = c.req("POST", "/api/finish", body={})
    assert st == 409
    assert [x.id for x in load_cases(h_out)] == ["q"]


def test_start_labeler_returns_a_tokened_local_url(tmp_path):
    handle = labeler.start_labeler(_drafts(), tmp_path / "cases.jsonl")
    try:
        assert handle.url.startswith("http://127.0.0.1:") and "?t=" in handle.url
    finally:
        handle.shutdown()


# ---------- --draft-with ----------

def _reply(text, stop="end_turn", i=100, o=10, model="anthropic/claude-haiku-5-5"):
    return ModelReply(text, stop, i, o, model)


def test_suggest_answers_errors_give_no_suggestion(monkeypatch):
    calls = []

    async def fake(model, system, user, max_tokens):
        calls.append(user)
        if "bad" in user:
            raise ProviderError("boom")
        if "cut" in user:
            return _reply("partial", stop="max_tokens")
        return _reply("  yes  ")

    monkeypatch.setattr(labeler, "call_model", fake)
    ds = [Draft(id=str(i), input=t) for i, t in enumerate(["ok", "bad", "cut", "ok2"])]
    res = asyncio.run(suggest_answers(ds, "anthropic/claude-haiku-5-5"))
    assert [d.suggested for d in ds] == ["yes", None, None, "yes"]
    assert res.errors == 2 and res.suggested == 2 and not res.stopped


def test_suggest_answers_honours_max_spend(monkeypatch):
    async def fake(model, system, user, max_tokens):
        return _reply("a", i=1_000_000, o=0, model=model)  # $1 each at haiku $1/M input

    monkeypatch.setattr(labeler, "call_model", fake)
    ds = [Draft(id=str(i), input="q") for i in range(5)]
    res = asyncio.run(suggest_answers(ds, "anthropic/claude-haiku-5-5", max_spend=2.0))
    assert sum(d.suggested is not None for d in ds) == 2 and res.stopped


def test_suggest_answers_unknown_price_with_cap_refuses(monkeypatch):
    async def fake(*a):
        raise AssertionError("must not call")

    monkeypatch.setattr(labeler, "call_model", fake)
    with pytest.raises(UsageError):
        asyncio.run(suggest_answers([Draft(id="1", input="q")], "openai/mystery-model", max_spend=1.0))


def test_prelabelled_correction_saves_with_no_keypress(lab, tmp_path):
    h, c = lab([Draft(id="c1", input="q", agent_answer="x", expected="FIX", label_source="correction"),
                Draft(id="p1", input="q2", expected="EQ", label_source="human"),
                Draft(id="u", input="q3", agent_answer="y")])
    _, _, state = c.req("GET", "/api/state", headers={"X-Metis-Token": h.token})
    st = json.loads(state)
    assert st["prelabelled"] == 2 and st["decisions"]["c1"]["label_source"] == "correction"
    assert c.req("POST", "/api/finish", body={})[0] == 200
    got = {x.id: (x.expected, x.label_source) for x in load_cases(tmp_path / "metis" / "cases.jsonl")}
    assert got == {"c1": ("FIX", "correction"), "p1": ("EQ", "human")}


def test_prelabelled_can_be_changed_or_skipped(lab, tmp_path):
    h, c = lab([Draft(id="c1", input="q", expected="FIX", label_source="correction"),
                Draft(id="c2", input="q2", expected="G", label_source="correction")])
    c.decide("c1", "skip")
    c.decide("c2", "correct", text="mine")
    c.req("POST", "/api/finish", body={})
    assert [(x.id, x.expected, x.label_source) for x in load_cases(tmp_path / "metis" / "cases.jsonl")] == [
        ("c2", "mine", "human")]


def test_decisions_survive_a_killed_session(tmp_path):
    dec = tmp_path / "runs" / "decisions.jsonl"
    out = tmp_path / "metis" / "cases.jsonl"
    h = start_labeler(_drafts(), out, decisions_path=dec)
    c = Client(h)
    assert c.decide("a", "confirm")[0] == 200
    assert c.decide("b", "confirm")[0] == 200           # suggested, confirmed by the person
    assert c.decide("c", "correct", text="typed")[0] == 200
    assert c.decide("d", "skip")[0] == 200
    h.shutdown()                                         # "kill" before finish
    assert not out.exists()
    assert "never confirmed" not in dec.read_text()      # an unconfirmed suggestion is never written
    h2 = start_labeler(_drafts(), out, decisions_path=dec)
    try:
        c2 = Client(h2)
        st = json.loads(c2.req("GET", "/api/state", headers={"X-Metis-Token": h2.token})[2])
        assert st["decisions"]["a"]["label_source"] == "human"
        assert st["decisions"]["b"]["label_source"] == "confirmed-draft"
        assert st["decisions"]["c"]["text"] == "typed" and st["decisions"]["d"]["action"] == "skip"
        assert c2.req("POST", "/api/finish", body={})[0] == 200
    finally:
        h2.shutdown()
    assert {x.id for x in load_cases(out)} == {"a", "b", "c"}


def test_decisions_file_garbage_ignored(tmp_path):
    dec = tmp_path / "d.jsonl"
    dec.write_bytes(b'junk\n{"id": "zzz", "decision": {"action": "skip"}}\n'
                    b'{"id": "a", "decision": {"action": "correct", "text": " ", "label_source": "human"}}\n'
                    b'{"id": "a", "decision": {"action": "confirm", "text": "t", "label_source": "evil"}}\n\xff\n')
    h = start_labeler(_drafts(), tmp_path / "c.jsonl", decisions_path=dec)
    try:
        assert "a" not in h._server.decisions and "zzz" not in h._server.decisions
    finally:
        h.shutdown()


def test_suggest_first_error_and_config_stop(monkeypatch):
    async def fake(model, system, user, max_tokens):
        raise ProviderError("environment variable ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(labeler, "call_model", fake)
    ds = [Draft(id=str(i), input="q") for i in range(5)]
    res = asyncio.run(suggest_answers(ds, "anthropic/claude-haiku-5-5"))
    assert res.errors == 1 and "ANTHROPIC_API_KEY" in res.first_error and "configuration" in res.stopped


def test_suggest_keeps_first_error_and_continues(monkeypatch):
    n = []

    async def fake(model, system, user, max_tokens):
        n.append(1)
        if len(n) == 1:
            raise ProviderError("HTTP 500 from x after 3 attempts")
        return _reply("ok")

    monkeypatch.setattr(labeler, "call_model", fake)
    ds = [Draft(id=str(i), input="q") for i in range(3)]
    res = asyncio.run(suggest_answers(ds, "anthropic/claude-haiku-5-5"))
    assert res.first_error.startswith("HTTP 500") and res.suggested == 2 and res.stopped is None


def test_page_has_session_token_and_finish_confirm(lab):
    h, c = lab()
    page = c.req("GET", f"/?t={h.token}")[2].decode()
    assert "sessionStorage" in page and "window.confirm" in page and "pre-labelled" in page


def test_redacted_expected_is_not_prefilled(lab, tmp_path):
    h, c = lab([Draft(id="r", input="q", agent_answer="x", suggested="s", expected="[redacted]", label_source="correction"),
                Draft(id="ok", input="q2", expected="EQ", label_source="human")])
    st = json.loads(c.req("GET", "/api/state", headers={"X-Metis-Token": h.token})[2])
    assert st["prelabelled"] == 1 and "r" not in st["decisions"]
    assert {x["id"]: x["candidate"] for x in st["cases"]}["r"] is None
    assert c.decide("r", "confirm")[0] != 200  # needs a human answer
    c.req("POST", "/api/finish", body={})
    assert [x.id for x in load_cases(tmp_path / "metis" / "cases.jsonl")] == ["ok"]
