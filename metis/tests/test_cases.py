import json

import pytest

from metis.cases import Case, CaseFileError, load_cases


def _line(i, **kw):
    d = {"id": i, "input": f"in {i}", "expected": f"out {i}"}
    d.update(kw)
    return json.dumps(d)


def test_cases_roundtrip(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text("\n".join([_line("a", tags=["x"]), _line("b"), _line("c", label_source="model")]) + "\n")
    cases = load_cases(p)
    assert [c.id for c in cases] == ["a", "b", "c"]
    assert isinstance(cases[0], Case) and cases[0].tags == ["x"]
    assert cases[1].label_source == "human" and cases[2].label_source == "model"


def test_cases_rejects_bad_lines_with_line_numbers(tmp_path):
    p = tmp_path / "dup.jsonl"
    p.write_text("\n".join([_line("a"), _line("b"), _line("a")]) + "\n")
    with pytest.raises(CaseFileError) as exc:
        load_cases(p)
    assert exc.value.line == 3 and "duplicate id" in exc.value.reason

    p = tmp_path / "missing.jsonl"
    p.write_text(_line("a") + "\n" + json.dumps({"id": "b", "input": "x"}) + "\n")
    with pytest.raises(CaseFileError) as exc:
        load_cases(p)
    assert exc.value.line == 2

    p = tmp_path / "bytes.jsonl"
    p.write_bytes((_line("a") + "\n" + _line("b") + "\n" + _line("c") + "\n").encode() + b'{"id": "d\xff"}\n')
    with pytest.raises(CaseFileError) as exc:
        load_cases(p)
    assert exc.value.line == 4


def test_cases_bad_json_and_blank_lines(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(_line("a") + "\n\n{not json\n")
    with pytest.raises(CaseFileError) as exc:
        load_cases(p)
    assert exc.value.line == 3


def test_cases_accepts_utf8_bom(tmp_path):
    p = tmp_path / "bom.jsonl"
    p.write_bytes(b"\xef\xbb\xbf" + (_line("a") + "\n" + _line("b") + "\n").encode())
    assert [c.id for c in load_cases(p)] == ["a", "b"]


def test_cases_empty_loc_uses_msg(tmp_path, monkeypatch):
    from pydantic import ValidationError

    def boom(cls, obj, *a, **k):
        raise ValidationError.from_exception_data(
            "Case", [{"type": "value_error", "loc": (), "input": obj, "ctx": {"error": ValueError("boom")}}])

    monkeypatch.setattr(Case, "model_validate", classmethod(boom))
    p = tmp_path / "c.jsonl"
    p.write_text(_line("a") + "\n")
    with pytest.raises(CaseFileError) as exc:
        load_cases(p)
    assert exc.value.line == 1 and "boom" in exc.value.reason
