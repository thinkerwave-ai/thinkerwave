import asyncio
import json

import httpx
import pytest

from metis import hosted
from metis.hosted import Evidence, FailureCase, HostedClient, HostedError, truncate_input
from metis.scoring import summary
from metis.userconfig import UserConfig


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.delenv("METIS_API_KEY", raising=False)
    monkeypatch.setenv("METIS_API_BASE", "https://staging.example.test")


def mock(monkeypatch, handler):
    seen = []

    def h(req):
        seen.append(req)
        return handler(req)
    monkeypatch.setattr(hosted, "_transport", httpx.MockTransport(h))
    return seen


def ev():
    return Evidence("inst", summary([True, False]), [FailureCase("in", "A", ["B"], "r")], [], None, False, False)


def test_key_from_config_and_bearer_header_and_base(monkeypatch):
    cfg = UserConfig.load()
    cfg.api_key = "sk-secret"
    cfg.save()
    seen = mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "starter", "included_runs_left": 3}))
    c = HostedClient()
    assert "sk-secret" not in repr(c)
    assert asyncio.run(c.usage())["plan"] == "starter"
    assert seen[0].headers["authorization"] == "Bearer sk-secret"
    assert str(seen[0].url) == "https://staging.example.test/api/v1/metis/usage"


def test_env_key_wins(monkeypatch):
    monkeypatch.setenv("METIS_API_KEY", "env-key")
    seen = mock(monkeypatch, lambda r: httpx.Response(200, json={}))
    asyncio.run(HostedClient().usage())
    assert seen[0].headers["authorization"] == "Bearer env-key"


def test_no_key_is_401():
    with pytest.raises(HostedError) as e:
        HostedClient()
    assert e.value.status == 401 and "metis login" in e.value.friendly()


TASK_TEXT = "Classify each ticket as refund, bug or other."


def test_rewrite_sends_token_verbatim_and_parses(monkeypatch):
    token = "opaque.tok+en/==é"

    def h(req):
        body = json.loads(req.content)
        assert set(body) == {"task", "state_token", "evidence"}
        assert body["task"] == TASK_TEXT
        assert body["state_token"] == token
        assert body["evidence"]["failures"][0]["given_answers"] == ["B"]
        assert body["evidence"]["summary"]["fitness"] == 0.5
        return httpx.Response(200, json={"candidates": ["x", "y"], "state_tokens": ["t1", "t2"],
                                         "generation": 1, "rewrites_left": 5})
    mock(monkeypatch, h)
    r = asyncio.run(HostedClient("k").rewrite("s1", token, ev(), task=TASK_TEXT))
    assert r.candidates == ["x", "y"] and r.state_tokens == ["t1", "t2"]


def test_error_body_parsed(monkeypatch):
    mock(monkeypatch, lambda r: httpx.Response(402, json={"error": {"code": "limit_reached", "message": "no"}}))
    with pytest.raises(HostedError) as e:
        asyncio.run(HostedClient("k").usage())
    assert (e.value.status, e.value.code) == (402, "limit_reached")
    msg = e.value.friendly("starter")
    assert "starter" in msg and "https://thinkerwave.ai/pricing" in msg


def test_network_error_is_status_0(monkeypatch):
    def h(req):
        raise httpx.ConnectError("down")
    mock(monkeypatch, h)
    with pytest.raises(HostedError) as e:
        asyncio.run(HostedClient("k").usage())
    assert e.value.status == 0 and "unavailable" in e.value.friendly()


def test_mismatched_tokens_rejected(monkeypatch):
    mock(monkeypatch, lambda r: httpx.Response(200, json={"candidates": ["x"], "state_tokens": []}))
    with pytest.raises(HostedError, match="bad_reply"):
        asyncio.run(HostedClient("k").rewrite("s", None, ev(), task=TASK_TEXT))


def test_truncate_input():
    assert truncate_input("short") == "short"
    t = truncate_input("a" * 1300 + "MIDDLE" + "b" * 1300)
    assert len(t) == 2600 and t.startswith("a" * 1296 + "\n[...]\n") and t.endswith("b" * 1297)
    assert truncate_input("x" * 2600) == "x" * 2600


# ---- metis login ------------------------------------------------------------------------------

def test_login_stores_key_0600_and_prints_usage(monkeypatch, capsys, tmp_path):
    import io
    import stat

    from metis.cli import main
    from metis.userconfig import config_path

    seen = mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "team", "included_runs_left": 7}))
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-new-key\n"))
    assert main(["login", "--key-stdin"]) == 0
    out = capsys.readouterr()
    assert "team" in out.out and "7" in out.out
    assert "sk-new-key" not in out.out + out.err
    assert seen[0].headers["authorization"] == "Bearer sk-new-key"
    assert UserConfig.load().api_key == "sk-new-key"
    assert stat.S_IMODE(config_path().stat().st_mode) == 0o600


def test_login_rejected_key_not_saved(monkeypatch, capsys):
    import io

    from metis.cli import main

    mock(monkeypatch, lambda r: httpx.Response(401, json={"error": {"code": "invalid_key", "message": "x"}}))
    monkeypatch.setattr("sys.stdin", io.StringIO("bad\n"))
    assert main(["login", "--key-stdin"]) == 2
    assert UserConfig.load().api_key is None
    assert "not accepted" in capsys.readouterr().err


def test_login_uses_getpass(monkeypatch, capsys):
    import getpass

    from metis.cli import main

    mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "free", "included_runs_left": 0}))
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": "sk-typed")
    assert main(["login"]) == 0
    assert UserConfig.load().api_key == "sk-typed"


def test_usage_features_normalised(monkeypatch):
    mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "pro", "features": {"ensemble": True, "resume": "yes"}}))
    u = asyncio.run(HostedClient("k").usage())
    assert u["features"] == {"ensemble": True, "private_cards": False, "resume": False}
    mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "free"}))
    assert asyncio.run(HostedClient("k").usage())["features"]["ensemble"] is False


@pytest.mark.parametrize("base", [None, "https://api.thinkerwave.ai/api/v1", "https://api.thinkerwave.ai/api/v1/",
                                  "https://api.thinkerwave.ai/"])
def test_default_base_composes_to_usage_url(monkeypatch, base):
    if base is None:
        monkeypatch.delenv("METIS_API_BASE")
    else:
        monkeypatch.setenv("METIS_API_BASE", base)
    seen = mock(monkeypatch, lambda r: httpx.Response(200, json={"plan": "free", "included_runs_left": 1}))
    asyncio.run(HostedClient("k").usage())
    assert str(seen[0].url) == "https://api.thinkerwave.ai/api/v1/metis/usage"


# ── retries with the same idempotency key (hosted final review I5) ──

OPEN_OK = {"session_id": "ms_1", "state_token": None, "caps": {"rewrites": 5, "expires_at": "x"}, "usage_line": "u"}


def no_sleep(monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)
    monkeypatch.setattr(hosted, "_sleep", fake_sleep)
    return slept


def scripted(monkeypatch, replies):
    """Each reply is a status int (error body), an Exception (raised by the transport) or a dict (200/201 JSON)."""
    replies = list(replies)

    def h(req):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        if isinstance(r, dict):
            return httpx.Response(201, json=r)
        return httpx.Response(r, json={"error": {"code": "unavailable" if r == 503 else "x", "message": "m"}})
    return mock(monkeypatch, h)


def open_(c):
    return asyncio.run(c.open_session("task text here for the run", "m", 3, 2, 0, "idem-key-0001"))


@pytest.mark.parametrize("first", [503, 500, 502, httpx.ConnectError("down"), httpx.ReadTimeout("slow")])
def test_open_retries_same_key_then_succeeds(monkeypatch, first):
    slept = no_sleep(monkeypatch)
    seen = scripted(monkeypatch, [first, first, OPEN_OK])
    s = open_(HostedClient("k"))
    assert s.id == "ms_1" and len(seen) == 3
    keys = {json.loads(r.content)["idempotency_key"] for r in seen}
    assert keys == {"idem-key-0001"}, "every attempt carries the same idempotency key"
    assert [json.loads(r.content) for r in seen] == [json.loads(seen[0].content)] * 3, "identical bodies"
    assert slept == [2.0, 5.0], "backoff 2 s then 5 s"


def test_open_gives_up_after_two_retries(monkeypatch):
    slept = no_sleep(monkeypatch)
    seen = scripted(monkeypatch, [503, 503, 503, OPEN_OK])
    with pytest.raises(HostedError) as e:
        open_(HostedClient("k"))
    assert e.value.status == 503 and len(seen) == 3 and slept == [2.0, 5.0]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 409, 422, 429])
def test_open_does_not_retry_client_errors(monkeypatch, status):
    no_sleep(monkeypatch)
    seen = scripted(monkeypatch, [status, OPEN_OK])
    with pytest.raises(HostedError) as e:
        open_(HostedClient("k"))
    assert e.value.status == status and len(seen) == 1


def test_open_409_is_an_idempotency_conflict_message(monkeypatch):
    no_sleep(monkeypatch)
    mock(monkeypatch, lambda r: httpx.Response(409, json={"error": {"code": "idempotency_conflict", "message": "m"}}))
    with pytest.raises(HostedError) as e:
        open_(HostedClient("k"))
    msg = e.value.friendly()
    assert e.value.code == "idempotency_conflict"
    assert "idempotency" in msg.lower() and "stale" not in msg.lower()


def test_rewrite_409_still_says_stale_token():
    assert "stale state token" in HostedError(409, "stale_token").friendly()


@pytest.mark.parametrize("first", [503, 500, httpx.ConnectError("down")])
def test_close_retries_then_succeeds(monkeypatch, first):
    slept = no_sleep(monkeypatch)
    replies = [first, first, {}]
    seen = scripted(monkeypatch, replies)
    asyncio.run(HostedClient("k").close("ms_1", "completed"))
    assert len(seen) == 3 and slept == [2.0, 5.0]
    assert all(json.loads(r.content) == {"outcome": "completed"} for r in seen)


def test_close_gives_up_after_two_retries(monkeypatch):
    no_sleep(monkeypatch)
    seen = scripted(monkeypatch, [500, 500, 500])
    with pytest.raises(HostedError):
        asyncio.run(HostedClient("k").close("ms_1", "abandoned"))
    assert len(seen) == 3


def test_rewrite_is_not_retried(monkeypatch):
    no_sleep(monkeypatch)
    seen = scripted(monkeypatch, [503, {"candidates": [], "state_tokens": []}])
    with pytest.raises(HostedError):
        asyncio.run(HostedClient("k").rewrite("s1", None, ev(), task=TASK_TEXT))
    assert len(seen) == 1


def test_usage_line_pilot_grant():
    from metis.hosted import usage_line
    assert usage_line({"plan": "pilot", "included_runs_left": 0, "payg_limit": 0.0}, 1) == (
        "no runs left in your pilot grant; contact ThinkerWave (plan: pilot)")
    assert "pay-as-you-go" not in usage_line({"plan": "pilot", "included_runs_left": 1, "payg_limit": 0.0}, 3)
    assert "pilot grant" in usage_line({"plan": "pilot", "included_runs_left": 1, "payg_limit": 0.0}, 3)
    assert usage_line({"plan": "pilot", "included_runs_left": 5, "payg_limit": 0.0}, 1).startswith(
        "this run uses 1 of your 5 included runs")
    # No payg allowance and nothing left reads the same, whatever the plan label.
    assert "contact ThinkerWave" in usage_line({"plan": "none", "included_runs_left": 0, "payg_limit": 0}, 1)
    # A paying plan keeps the pay-as-you-go wording.
    assert "pay-as-you-go" in usage_line({"plan": "pro", "included_runs_left": 0, "payg_limit": 100.0}, 1)


def test_friendly_402_pilot():
    from metis.hosted import HostedError
    msg = HostedError(402, "limit_reached", "no").friendly("pilot")
    assert "pilot grant" in msg and "contact ThinkerWave" in msg and "pricing" not in msg
    assert "pricing" in HostedError(402, "limit_reached", "no").friendly("pro")
