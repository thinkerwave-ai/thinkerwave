import json

import pytest

from metis.errors import UsageError
from metis.importers import (Draft, count_personal_data, get_path, import_logs, import_report, load_drafts,
                             sample, save_drafts)


def _w(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_correction_becomes_expected(tmp_path):
    p = _w(tmp_path, "l.jsonl", [{"q": "a", "a": "wrong", "fix": "right"}, {"q": "b", "a": "ok"}])
    d = import_logs(p, "jsonl", input_field="q", answer_field="a", correction_field="fix")
    assert d[0].expected == "right" and d[0].label_source == "correction" and d[0].agent_answer == "wrong"
    assert d[1].expected is None and d[1].label_source == "unlabelled"
    assert [x.id for x in d] == ["1", "2"]


def test_get_path_indexes():
    obj = {"a": {"messages": [{"c": "x"}, {"c": "y"}]}, "k.dot": 5}
    assert get_path(obj, "a.messages.-1.c") == "y"
    assert get_path(obj, "a.messages.0.c") == "x"
    assert get_path(obj, "k.dot") == 5
    with pytest.raises(KeyError):
        get_path(obj, "a.messages.9.c")


def test_stratified_sample():
    drafts = [Draft(id=str(i), input="x", agent_answer="A") for i in range(90)]
    drafts += [Draft(id=f"b{i}", input="x", agent_answer="B") for i in range(10)]
    s = sample(drafts, n=20, seed=0)
    assert len(s) == 20 and sum(d.agent_answer == "B" for d in s) >= 2
    assert sample(drafts, n=20, seed=0) == s
    assert len(sample(drafts, n=500)) == 100


def test_sample_keeps_rare_stratum():
    drafts = [Draft(id=str(i), input="x", agent_answer="A") for i in range(99)]
    drafts.append(Draft(id="r", input="x", agent_answer="R"))
    assert any(d.agent_answer == "R" for d in sample(drafts, n=10))


def test_import_warns_personal_data(tmp_path):
    p = _w(tmp_path, "l.jsonl", [{"q": "mail bob@example.com please", "a": "call 415 555 2671"}])
    rep = import_report(p, "jsonl", input_field="q", answer_field="a")
    text = " ".join(rep.warnings)
    assert "input" in text and "agent_answer" in text
    assert "bob@example.com" not in text and "2671" not in text
    with pytest.warns(UserWarning):
        import_logs(p, "jsonl", input_field="q", answer_field="a")


def test_count_personal_data():
    c = count_personal_data("a@b.co c@d.org 4111 1111 1111 1111 or (415) 555-2671 pi 3.14159265358979 ok 12345")
    assert c == {"email": 2, "card-like": 1, "phone-like": 1}
    assert count_personal_data("order 12345678 total 3.5") == {}


def test_redact_fields(tmp_path):
    p = _w(tmp_path, "l.jsonl", [{"q": "bob@example.com", "a": "fine"}])
    rep = import_report(p, "jsonl", input_field="q", answer_field="a", redact_fields=["q"])
    assert rep.drafts[0].input == "[redacted]" and rep.drafts[0].agent_answer == "fine"
    assert not rep.warnings
    d = import_logs(p, "jsonl", input_field="q", answer_field="a", redact_fields=["agent_answer"])
    assert d[0].agent_answer == "[redacted]"
    with pytest.raises(UsageError):
        import_logs(p, "jsonl", input_field="q", redact_fields=["nope"])


def test_malformed_rows_skipped_and_counted(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_bytes(b'{"q": "ok"}\nnot json\n[1,2]\n{"other": 1}\n\xff\xfe\n{"q": "ok2"}\n{"q": "  "}\n')
    rep = import_report(p, "jsonl", input_field="q")
    assert [d.input for d in rep.drafts] == ["ok", "ok2"]
    assert rep.skipped == 5 and any("5 rows skipped" in w for w in rep.warnings)


def test_duplicate_ids_skipped(tmp_path):
    p = _w(tmp_path, "l.jsonl", [{"id": "x", "q": "a"}, {"id": "x", "q": "b"}])
    rep = import_report(p, "jsonl", input_field="q", id_field="id")
    assert len(rep.drafts) == 1 and rep.skipped == 1


def test_csv(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("﻿id,question,answer,fix\nr1,hello,hi,\nr2,yo,wrong,right\n,blank,x,y\n", encoding="utf-8")
    d = import_logs(p, "csv", input_field="question", answer_field="answer", correction_field="fix",
                    id_field="id")
    assert [x.id for x in d] == ["r1", "r2", "3"]
    assert d[0].expected is None and d[1].expected == "right" and d[1].label_source == "correction"


def test_langsmith(tmp_path):
    p = _w(tmp_path, "ls.jsonl", [
        {"id": "run1", "inputs": {"question": "q1"}, "outputs": {"answer": "a1"},
         "feedback": [{"key": "correction", "value": "fixed"}, {"key": "other", "score": 1}]},
        {"id": "run2", "inputs": {"question": "q2"}, "outputs": {"answer": "a2"}, "feedback": []},
        {"id": "run3", "inputs": {}},
    ])
    rep = import_report(p, "langsmith", input_field="question", answer_field="answer")
    assert [d.id for d in rep.drafts] == ["run1", "run2"] and rep.skipped == 1
    assert rep.drafts[0].expected == "fixed" and rep.drafts[0].label_source == "correction"
    assert rep.drafts[1].agent_answer == "a2" and rep.drafts[1].expected is None


def test_langfuse_dotted_paths(tmp_path):
    p = _w(tmp_path, "lf.jsonl", [
        {"id": "t1", "input": {"messages": [{"content": "first"}, {"content": "last q"}]}, "output": "ans"},
        {"id": "t2", "input": "plain", "output": {"text": "x"}},
    ])
    d = import_logs(p, "langfuse", input_field="input.messages.-1.content")
    assert len(d) == 1 and d[0].input == "last q" and d[0].agent_answer == "ans"
    d = import_logs(p, "langfuse", input_field="input", answer_field="output")
    assert d[1].input == "plain" and json.loads(d[1].agent_answer) == {"text": "x"}


def test_openai_defaults(tmp_path):
    row = {"request": {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"},
                                    {"role": "assistant", "content": "x"},
                                    {"content": [{"type": "text", "text": "u2"}], "role": "user"},
                                    {"role": "assistant", "content": "tail"}]},
           "response": {"choices": [{"message": {"content": "reply"}}]}}
    p = _w(tmp_path, "o.jsonl", [row, {"request": {"messages": []}}])
    rep = import_report(p, "openai")
    assert len(rep.drafts) == 1 and rep.skipped == 1
    assert rep.drafts[0].input == "u2" and rep.drafts[0].agent_answer == "reply"
    d = import_logs(p, "openai", input_field="request.messages.1.content")
    assert d[0].input == "u1"


def test_dspy(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"question": "q", "answer": "a", "gold": "g"}, "junk", {"nope": 1}]))
    rep = import_report(p, "dspy", input_field="question", answer_field="answer", correction_field="gold")
    assert len(rep.drafts) == 1 and rep.skipped == 2 and rep.drafts[0].expected == "g"


def test_promptfoo(tmp_path):
    p = tmp_path / "pf.yaml"
    p.write_text("tests:\n  - vars: {text: hello}\n    assert:\n      - type: contains\n        value: z\n"
                 "      - type: equals\n        value: HELLO\n  - vars: {text: bye}\n  - vars: {}\n")
    rep = import_report(p, "promptfoo", input_field="text")
    assert len(rep.drafts) == 2 and rep.skipped == 1
    assert rep.drafts[0].expected == "HELLO" and rep.drafts[0].label_source == "human"
    assert rep.drafts[1].expected is None


def test_input_field_required(tmp_path):
    p = _w(tmp_path, "l.jsonl", [{"q": "a"}])
    with pytest.raises(UsageError):
        import_logs(p, "jsonl", input_field=None)


def test_drafts_roundtrip(tmp_path):
    d = [Draft(id="1", input="x", agent_answer="a")]
    save_drafts(d, tmp_path / "drafts.jsonl")
    assert load_drafts(tmp_path / "drafts.jsonl") == d


def test_sample_never_drops_labelled_drafts(tmp_path):
    rows = [{"q": f"q{i}", "a": "A", "fix": f"F{i}" if i < 6 else None} for i in range(40)]
    p = _w(tmp_path, "l.jsonl", rows)
    rep = import_report(p, "jsonl", input_field="q", answer_field="a", correction_field="fix", sample_n=5)
    assert sum(d.expected is not None for d in rep.drafts) == 6
    assert sum(d.expected is None for d in rep.drafts) == 5 and len(rep.drafts) == 11


def test_csv_large_field_and_malformed_row(tmp_path):
    p = tmp_path / "big.csv"
    p.write_text("q,a\n" + "x" * 200_000 + ",ans\nsmall,ok\n", encoding="utf-8")
    rep = import_report(p, "csv", input_field="q", answer_field="a")
    assert len(rep.drafts) == 2 and len(rep.drafts[0].input) == 200_000


def test_csv_replaced_bytes_warned(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_bytes(b"q,a\nca\xffse,ok\n")
    rep = import_report(p, "csv", input_field="q", answer_field="a")
    assert any("1 bytes were not valid UTF-8" in w for w in rep.warnings) and len(rep.drafts) == 1
