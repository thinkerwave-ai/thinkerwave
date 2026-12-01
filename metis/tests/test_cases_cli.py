import http.client
import json
import threading
import time

from metis import cli, labeler
from metis.cases import load_cases


def _log(tmp_path, rows):
    p = tmp_path / "log.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def _import(tmp_path, capsys, extra=()):
    rows = [{"q": f"question {i}", "a": "A" if i % 5 else "B", "fix": "F" if i == 3 else None} for i in range(30)]
    rows[0]["q"] = "mail me at bob@example.com"
    code = cli.main(["cases", "import", str(_log(tmp_path, rows)), "--format", "jsonl", "--input-field", "q",
                     "--answer-field", "a", "--correction-field", "fix", "--project", str(tmp_path), *extra])
    return code, capsys.readouterr()


def test_import_cli_writes_drafts_and_warns(tmp_path, capsys):
    code, out = _import(tmp_path, capsys, ["--sample", "10"])
    assert code == 0
    drafts = list((tmp_path / "metis" / "runs").glob("*-cases*/drafts.jsonl"))
    assert len(drafts) == 1 and len(drafts[0].read_text().splitlines()) == 11  # 10 sampled + 1 correction
    assert "Read 30 rows, kept 11 drafts" in out.out
    assert "bob@example.com" not in out.out + out.err


def test_import_cli_personal_data_warning(tmp_path, capsys):
    code, out = _import(tmp_path, capsys)
    assert code == 0 and "possible personal data in input: 1 email" in out.err
    assert "bob@example.com" not in out.err + out.out
    code, out = _import(tmp_path, capsys, ["--redact-field", "q"])
    assert "personal data" not in out.err


def test_import_cli_errors_exit_2(tmp_path, capsys):
    p = _log(tmp_path, [{"q": "x"}])
    assert cli.main(["cases", "import", str(p), "--format", "jsonl", "--project", str(tmp_path)]) == 2
    assert cli.main(["cases", "import", str(tmp_path / "missing"), "--format", "jsonl", "--input-field", "q",
                     "--project", str(tmp_path)]) == 2
    assert cli.main(["cases", "import", str(p), "--format", "jsonl", "--input-field", "nope",
                     "--project", str(tmp_path)]) == 2
    assert cli.main(["cases", "import", str(p), "--format", "bogus"]) == 2


def _run_label(tmp_path, monkeypatch, argv, act):
    handles = []
    real = labeler.start_labeler

    def spy(*a, **k):
        h = real(*a, **k)
        handles.append(h)
        return h

    monkeypatch.setattr(labeler, "start_labeler", spy)
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("code", cli.main(argv)))
    t.start()
    for _ in range(100):
        if handles:
            break
        time.sleep(0.05)
    try:
        if handles:
            act(handles[0])
    finally:
        if handles:
            if t.is_alive() and "code" not in box:
                handles[0]._server.done.set()
        t.join(10)
    return box.get("code")


def _post(h, path, body):
    c = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5)
    c.request("POST", path, body=json.dumps(body), headers={"Host": f"127.0.0.1:{h.port}",
              "X-Metis-Token": h.token, "Content-Type": "application/json"})
    r = c.getresponse()
    r.read()
    return r.status


def test_label_cli_end_to_end(tmp_path, capsys, monkeypatch):
    _import(tmp_path, capsys, ["--sample", "5"])
    shown = []
    monkeypatch.setattr("webbrowser.open", lambda url: shown.append(url))

    def act(h):
        ids = [d for d in h._server.order]
        assert _post(h, "/api/decision", {"id": ids[0], "action": "confirm"}) == 200
        assert _post(h, "/api/decision", {"id": ids[1], "action": "correct", "text": "mine"}) == 200
        assert _post(h, "/api/finish", {}) == 200

    code = _run_label(tmp_path, monkeypatch, ["cases", "label", "--project", str(tmp_path)], act)
    assert code == 0 and len(shown) == 1 and "?t=" in shown[0]
    cases = load_cases(tmp_path / "metis" / "cases.jsonl")
    assert len(cases) == 2 and {c.label_source for c in cases} <= {"human", "correction"}
    out = capsys.readouterr().out
    assert "?t=" in out
    # second run refuses without --append/--force
    assert cli.main(["cases", "label", "--no-browser", "--project", str(tmp_path)]) == 2
    assert "--append" in capsys.readouterr().err
    assert cli.main(["cases", "label", "--append", "--force", "--project", str(tmp_path)]) == 2


def test_label_cli_no_browser_and_missing_drafts(tmp_path, capsys, monkeypatch):
    assert cli.main(["cases", "label", "--no-browser", "--project", str(tmp_path)]) == 2
    assert "metis cases import" in capsys.readouterr().err
    _import(tmp_path, capsys, ["--sample", "3"])
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    code = _run_label(tmp_path, monkeypatch, ["cases", "label", "--no-browser", "--project", str(tmp_path)],
                      lambda h: None)
    assert opened == [] and code == 0


def test_label_cli_draft_with(tmp_path, capsys, monkeypatch):
    _import(tmp_path, capsys, ["--sample", "3"])
    from metis.providers import ModelReply

    async def fake(model, system, user, max_tokens):
        return ModelReply("sugg", "end_turn", 10, 5, model)

    monkeypatch.setattr(labeler, "call_model", fake)
    seen = {}

    def act(h):
        seen["sug"] = [d.suggested for d in h._server.drafts.values()]
        d = h._server.order[0]
        assert _post(h, "/api/decision", {"id": d, "action": "confirm"}) == 200
        _post(h, "/api/finish", {})

    code = _run_label(tmp_path, monkeypatch, ["cases", "label", "--no-browser", "--draft-with",
                      "anthropic/claude-haiku-5-5", "--max-spend", "1", "--project", str(tmp_path)], act)
    assert code == 0
    assert all(s == "sugg" or s is None for s in seen["sug"])
    assert any(c.label_source in ("confirmed-draft", "correction") for c in load_cases(tmp_path / "metis" / "cases.jsonl"))


def test_label_cli_ctrl_c_prints_resume(tmp_path, capsys, monkeypatch):
    _import(tmp_path, capsys, ["--sample", "3"])
    capsys.readouterr()

    def boom(self, timeout=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(labeler.LabelerHandle, "wait", boom)
    code = cli.main(["cases", "label", "--no-browser", "--project", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 130 and "metis cases label --drafts" in err and "drafts.jsonl" in err


def test_label_cli_append_message(tmp_path, capsys, monkeypatch):
    _import(tmp_path, capsys, ["--sample", "3"])
    out = tmp_path / "metis" / "cases.jsonl"
    out.write_text(json.dumps({"id": "zz", "input": "i", "expected": "e"}) + "\n")
    capsys.readouterr()

    def act(h):
        _post(h, "/api/decision", {"id": h._server.order[0], "action": "correct", "text": "t"})
        assert _post(h, "/api/finish", {}) == 200

    code = _run_label(tmp_path, monkeypatch, ["cases", "label", "--no-browser", "--append",
                                              "--project", str(tmp_path)], act)
    assert code == 0 and "new, kept" in capsys.readouterr().out
