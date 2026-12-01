import asyncio
import json
import sys

import httpx
import pytest

from metis import endpoint, trust
from metis.cases import Case
from metis.config import AgentConfig
from metis.providers import ProviderError

CASE = Case(id="c1", input="ticket", expected="high")


def run(coro):
    return asyncio.run(coro)


def cfg(agent, **kw):
    return AgentConfig(task="classify support tickets into a priority", mode="endpoint", agent=agent, **kw)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.setattr(endpoint, "_resolve", lambda host: ["93.184.216.34"])
    yield
    sys.modules.pop("myagent", None)


def use(monkeypatch, handler):
    monkeypatch.setattr(endpoint, "_transport", httpx.MockTransport(handler))


def ok(req):
    return httpx.Response(200, json={"answer": "high", "reasoning": "r"})


@pytest.mark.parametrize("url", [
    "http://10.0.0.5/x", "https://10.0.0.5/x", "https://169.254.169.254/",
    "http://api.example.com/x", "https://0.0.0.0/", "https://[fe80::1]/", "https://[::ffff:10.0.0.1]/",
])
def test_http_refused(monkeypatch, url):
    monkeypatch.setattr(endpoint, "_resolve",
                        lambda h: [h.strip("[]")] if h[0].isdigit() or ":" in h else ["93.184.216.34"])
    use(monkeypatch, ok)
    with pytest.raises(ProviderError):
        run(endpoint.call_endpoint(cfg(url), "ins", CASE, ci_trust=True))


@pytest.mark.parametrize("addr", ["10.1.2.3", "192.168.0.1", "172.16.0.9", "127.0.0.2", "169.254.1.1",
                                  "224.0.0.1", "240.0.0.1", "100.64.0.1", "::1", "fe80::1", "fc00::1",
                                  "ff02::1", "::ffff:10.0.0.1", "::ffff:127.0.0.1", "::"])
def test_any_bad_resolved_address_refuses(monkeypatch, addr):
    monkeypatch.setattr(endpoint, "_resolve", lambda h: ["93.184.216.34", addr])
    use(monkeypatch, ok)
    with pytest.raises(ProviderError, match="private or reserved"):
        run(endpoint.call_endpoint(cfg("https://evil.example.com/x"), "ins", CASE, ci_trust=True))


@pytest.mark.parametrize("url", ["http://localhost:8000/x", "http://127.0.0.1:9/x", "http://[::1]:9/x",
                                 "https://localhost/x"])
def test_local_hosts_allowed(monkeypatch, url):
    def boom(h):
        raise AssertionError("local hosts are not resolved")

    monkeypatch.setattr(endpoint, "_resolve", boom)
    use(monkeypatch, ok)
    assert run(endpoint.call_endpoint(cfg(url), "ins", CASE, ci_trust=True)).text


def test_remote_https_allowed_and_pinned(monkeypatch):
    seen = {}

    def handler(req):
        seen["host"] = req.url.host
        seen["hdr"] = req.headers["host"]
        seen["sni"] = req.extensions.get("sni_hostname")
        seen["body"] = json.loads(req.content)
        seen["timeout"] = req.extensions["timeout"]
        return httpx.Response(200, json={"answer": "high", "reasoning": "r"})

    use(monkeypatch, handler)
    r = run(endpoint.call_endpoint(cfg("https://api.example.com/v1/x"), "INS", CASE, ci_trust=True))
    assert seen["host"] == "93.184.216.34" and seen["hdr"] == "api.example.com" and seen["sni"] == "api.example.com"
    from metis.wrapper import FREE_SUFFIX
    assert seen["body"] == {"instruction": "INS" + FREE_SUFFIX, "input": "ticket", "case_id": "c1"}
    assert seen["timeout"]["read"] == 60.0 and endpoint.TIMEOUT == 60.0
    assert json.loads(r.text) == {"answer": "high", "reasoning": "r"}


def test_redirect_not_followed(monkeypatch):
    calls = []

    def handler(req):
        calls.append(str(req.url))
        return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

    use(monkeypatch, handler)
    with pytest.raises(ProviderError, match="redirect"):
        run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert len(calls) == 1


def test_body_over_1mb(monkeypatch):
    use(monkeypatch, lambda req: httpx.Response(200, content=b"x" * 1_200_000))
    with pytest.raises(ProviderError, match="1 MB"):
        run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))


def test_http_error_and_bad_json(monkeypatch):
    use(monkeypatch, lambda req: httpx.Response(500, text="secret"))
    with pytest.raises(ProviderError) as e:
        run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert "secret" not in str(e.value)
    use(monkeypatch, lambda req: httpx.Response(200, text="not json"))
    with pytest.raises(ProviderError, match="valid JSON"):
        run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))


def test_endpoint_usage_optional(monkeypatch):
    use(monkeypatch, ok)
    r = run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert r.input_tokens is None and r.output_tokens is None
    use(monkeypatch, lambda req: httpx.Response(200, json={
        "answer": "high", "usage": {"input_tokens": 5, "output_tokens": 7, "model": "m1"}}))
    r = run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert (r.input_tokens, r.output_tokens, r.model) == (5, 7, "m1")


def test_null_answer_is_unparsed(monkeypatch):
    from metis.wrapper import parse_answer

    use(monkeypatch, lambda req: httpx.Response(200, json={"answer": None}))
    r = run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert parse_answer(r.text)[2] == "unparsed"


def pyproject(tmp_path, body):
    p = tmp_path / "proj"
    (p / "metis").mkdir(parents=True)
    (p / "metis" / "agent.yaml").write_text(
        "task: classify support tickets into a priority\nmode: endpoint\nagent: myagent:run\n")
    (p / "myagent.py").write_text(body)
    return p


def test_python_agent_needs_trust(tmp_path):
    p = pyproject(tmp_path, "def run(i, x):\n    return 'high'\n")
    c = cfg("myagent:run")
    with pytest.raises(trust.TrustRequired):
        run(endpoint.call_endpoint(c, "i", CASE, project_dir=p))
    assert "myagent" not in sys.modules  # nothing imported before approval
    trust.approve_trust(p)
    r = run(endpoint.call_endpoint(c, "i", CASE, project_dir=p))
    assert json.loads(r.text)["answer"] == "high" and r.input_tokens is None


def test_ci_trust_runs_without_approval(tmp_path):
    p = pyproject(tmp_path, "def run(i, x):\n    return 'high'\n")
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))
    assert json.loads(r.text)["answer"] == "high"


def test_python_dict_and_async_and_thread(tmp_path):
    p = pyproject(tmp_path, (
        "import threading\n"
        "async def run(i, x):\n"
        "    return {'answer': 'high', 'reasoning': 'because', 'usage': {'input_tokens': 3, 'output_tokens': 4}}\n"
        "def sync(i, x):\n    return threading.current_thread().name\n"))
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))
    assert json.loads(r.text) == {"answer": "high", "reasoning": "because"} and r.input_tokens == 3
    t = run(endpoint.call_endpoint(cfg("myagent:sync"), "i", CASE, project_dir=p, ci_trust=True))
    assert t.text != "MainThread"


def test_python_agent_errors_wrapped(tmp_path):
    p = pyproject(tmp_path, "def run(i, x):\n    raise RuntimeError('boom')\n")
    with pytest.raises(ProviderError, match="RuntimeError; see your agent"):
        run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))


def test_proxy_env_ignored(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    seen = {}
    real = httpx.AsyncClient

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(endpoint.httpx, "AsyncClient", spy)
    use(monkeypatch, ok)
    run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
    assert seen["trust_env"] is False


def test_http_sends_suffix_and_identity_encoding(monkeypatch):
    from metis.wrapper import FIXED_SUFFIX, FREE_SUFFIX

    seen = []

    def handler(req):
        seen.append((json.loads(req.content)["instruction"], req.headers["accept-encoding"]))
        return httpx.Response(200, json={"answer": "high"})

    use(monkeypatch, handler)
    run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "INS", CASE))
    run(endpoint.call_endpoint(cfg("http://localhost:8000/x", format="fixed"), "INS", CASE))
    assert seen == [("INS" + FREE_SUFFIX, "identity"), ("INS" + FIXED_SUFFIX, "identity")]


def test_python_receives_suffix_and_bare_string_is_answer(tmp_path):
    from metis.wrapper import FREE_SUFFIX, parse_answer

    p = pyproject(tmp_path, "def run(i, x):\n    return i if x == 'echo' else 'high'\n")
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "INS", CASE, project_dir=p, ci_trust=True))
    assert parse_answer(r.text)[:1] == ("high",) and parse_answer(r.text)[2] == "ok"
    echo = Case(id="e", input="echo", expected="x")
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "INS", echo, project_dir=p, ci_trust=True))
    assert r.text.startswith("INS" + FREE_SUFFIX[:20])  # agent saw the suffix


def test_python_json_line_string_and_prose(tmp_path):
    from metis.wrapper import parse_answer

    p = pyproject(tmp_path, (
        "def run(i, x):\n"
        "    if x == 'ticket':\n        return 'thinking...\\n{\"answer\": \"low\", \"reasoning\": \"r\"}'\n"
        "    return 'It depends.\\nOn several things.'\n"))
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))
    assert parse_answer(r.text)[0] == "low"
    prose = Case(id="p", input="other", expected="x")
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "i", prose, project_dir=p, ci_trust=True))
    assert parse_answer(r.text)[2] == "unparsed"


def test_long_single_line_stays_unparsed(tmp_path):
    from metis.wrapper import parse_answer

    p = pyproject(tmp_path, "def run(i, x):\n    return 'word ' * 60\n")
    r = run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))
    assert parse_answer(r.text)[2] == "unparsed"


def test_overall_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(endpoint, "TIMEOUT", 0.05)
    p = pyproject(tmp_path, "import time\ndef run(i, x):\n    time.sleep(0.5)\n    return 'a'\n")
    with pytest.raises(ProviderError, match="did not answer"):
        run(endpoint.call_endpoint(cfg("myagent:run"), "i", CASE, project_dir=p, ci_trust=True))


def test_compressed_response_refused(monkeypatch):
    use(monkeypatch, lambda req: httpx.Response(200, content=b"{}", headers={"content-encoding": "gzip"}))
    with pytest.raises(ProviderError, match="compressed|DecodingError"):
        run(endpoint.call_endpoint(cfg("http://localhost:8000/x"), "i", CASE))
