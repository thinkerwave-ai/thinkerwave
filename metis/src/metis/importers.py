"""Turn existing logs and test files into draft cases.

Every importer reads one file and produces ``Draft`` rows. Rows that cannot be read (bad JSON, not an
object, missing the input field, blank input, duplicate id) are skipped and counted, never fatal.

Field selection uses dotted paths with integer and negative indexes, e.g. ``input.messages.-1.content``.
A key that itself contains a dot is tried whole first. Non-string values are stored as JSON text.

Formats (``input_field`` is required unless a default is listed):

* ``jsonl``      one JSON object per line. ``input_field``, optional ``answer_field``, ``correction_field``
                 and ``id_field`` are dotted paths from the row root. Default id: the line number.
* ``csv``        header row, then one case per row. Fields are column names. Default id: the row number.
* ``langsmith``  JSONL export of runs. Input is ``inputs[input_field]``, answer is ``outputs[answer_field]``
                 (both dotted paths below ``inputs`` / ``outputs``). A correction is the ``value`` (or, if
                 that is not text, the ``comment``) of a ``feedback`` entry whose ``key`` is "correction".
                 Id: the run ``id``, else the line number.
* ``langfuse``   JSONL export of traces or observations. Dotted paths from the row root; defaults
                 ``input`` and ``output``. ``correction_field`` is optional. Id: ``id``, else line number.
* ``openai``     chat-completions log JSONL. Default input: the last ``user`` message in
                 ``request.messages`` (text parts joined if the content is a list). Default answer:
                 ``response.choices.0.message.content``. Passing a field overrides the default with a
                 dotted path. Id: ``id``, else line number.
* ``dspy``       a JSON list of Example dicts. Dotted paths from each dict's root.
* ``promptfoo``  tests YAML (``tests`` list). Input is ``tests[].vars.<input_field>``; the first ``assert``
                 of type ``equals`` gives ``expected`` (label_source "human"). ``answer_field`` and
                 ``correction_field`` are not used. ``id_field`` names a var; default ``test-<n>``.

A correction becomes ``expected`` with ``label_source="correction"``. Nothing imported is a final case:
the labelling page asks a person to confirm each one.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import random
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from metis.cases import CaseFileError
from metis.errors import UsageError

Format = Literal["jsonl", "csv", "langsmith", "langfuse", "openai", "dspy", "promptfoo"]
FORMATS: tuple[str, ...] = ("jsonl", "csv", "langsmith", "langfuse", "openai", "dspy", "promptfoo")
REDACTED = "[redacted]"
_DRAFT_FIELDS = {"input": "input", "agent_answer": "agent_answer", "answer": "agent_answer",
                 "expected": "expected", "correction": "expected"}


class Draft(BaseModel):
    id: str
    input: str
    agent_answer: str | None = None
    expected: str | None = None
    label_source: str = "unlabelled"
    suggested: str | None = None  # model suggestion, shown as "suggested, unconfirmed"; never saved unconfirmed


@dataclass
class ImportReport:
    drafts: list[Draft]
    read: int = 0
    skipped: int = 0
    skip_reasons: Counter = dataclasses.field(default_factory=Counter)
    warnings: list[str] = dataclasses.field(default_factory=list)


# ---------- dotted paths ----------

def get_path(obj: Any, path: str) -> Any:
    """Follow ``a.b.-1.c``; raises KeyError when any step is missing."""
    if isinstance(obj, dict) and path in obj:
        return obj[path]
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                raise KeyError(path)
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                raise KeyError(path) from None
        else:
            raise KeyError(path)
    return cur


def _text(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def _opt(row: Any, path: str | None) -> str | None:
    if not path:
        return None
    try:
        t = _text(get_path(row, path))
    except KeyError:
        return None
    return t if t and t.strip() else None


# ---------- personal data ----------

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})+")  # bounded: no slow scans
_DIGITS = re.compile(r"(?<!\d)\+?\(?\d(?:[ \-.()]{0,2}\d){8,}(?!\d)")


def count_personal_data(text: str | None) -> dict[str, int]:
    """Counts of email, phone-like (>= 9 digits) and card-like (13-19 digits) strings. Never the values."""
    if not text:
        return {}
    out: Counter = Counter()
    out["email"] = len(_EMAIL.findall(text))
    for m in _DIGITS.finditer(_EMAIL.sub(" ", text)):
        s = m.group(0)
        if s.count(".") == 1 and not re.search(r"[ \-()]", s):
            continue  # a decimal number, not a phone number
        n = sum(ch.isdigit() for ch in s)
        out["card-like" if 13 <= n <= 19 and "(" not in s else "phone-like"] += 1
    return {k: v for k, v in out.items() if v}


def scan_personal_data(drafts: list[Draft]) -> list[str]:
    """One warning line per field with matches: field name and counts only."""
    totals: dict[str, Counter] = {"input": Counter(), "agent_answer": Counter(), "expected": Counter()}
    for d in drafts:
        for name in totals:
            totals[name].update(count_personal_data(getattr(d, name)))
    lines = []
    for name, c in totals.items():
        if c:
            what = ", ".join(f"{n} {k}" for k, n in sorted(c.items()))
            lines.append(f"possible personal data in {name}: {what}. "
                         f"Use --redact-field {name} to replace it with {REDACTED}, or check before sharing.")
    return lines


# ---------- row adapters: each returns (id, input, answer, correction, expected) or raises KeyError ----------

@dataclass
class _Opts:
    input_field: str | None
    answer_field: str | None
    correction_field: str | None
    id_field: str | None


def _need_input(o: _Opts) -> str:
    if not o.input_field:
        raise UsageError("--input-field is required for this format")
    return o.input_field


def _generic(row: dict, o: _Opts, n: int) -> tuple:
    inp = _opt(row, _need_input(o))
    rid = _opt(row, o.id_field) or str(n)
    return rid, inp, _opt(row, o.answer_field), _opt(row, o.correction_field), None


def _csv_row(row: dict, o: _Opts, n: int) -> tuple:
    f = _need_input(o)
    g = lambda k: (row.get(k) or None) if k else None  # noqa: E731
    return (g(o.id_field) or str(n)), g(f), g(o.answer_field), g(o.correction_field), None


def _langsmith(row: dict, o: _Opts, n: int) -> tuple:
    inp = _opt(row.get("inputs"), _need_input(o))
    ans = _opt(row.get("outputs"), o.answer_field)
    corr = None
    fb = row.get("feedback")
    for e in fb if isinstance(fb, list) else []:
        if isinstance(e, dict) and e.get("key") == "correction":
            v = e.get("value") if isinstance(e.get("value"), str) and e["value"].strip() else e.get("comment")
            if isinstance(v, str) and v.strip():
                corr = v
                break
    return (_opt(row, o.id_field or "id") or str(n)), inp, ans, corr, None


def _langfuse(row: dict, o: _Opts, n: int) -> tuple:
    inp = _opt(row, o.input_field or "input")
    return ((_opt(row, o.id_field or "id") or str(n)), inp, _opt(row, o.answer_field or "output"),
            _opt(row, o.correction_field), None)


def _message_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        return "\n".join(parts) if parts else None
    return None


def _openai(row: dict, o: _Opts, n: int) -> tuple:
    if o.input_field:
        inp = _opt(row, o.input_field)
    else:
        inp = None
        msgs = get_path(row, "request.messages")
        for m in reversed(msgs if isinstance(msgs, list) else []):
            if isinstance(m, dict) and m.get("role") == "user":
                inp = _message_text(m.get("content"))
                break
    ans = _opt(row, o.answer_field or "response.choices.0.message.content")
    return (_opt(row, o.id_field or "id") or str(n)), inp, ans, _opt(row, o.correction_field), None


# ---------- file readers ----------

def _jsonl_rows(path: Path, rep: ImportReport) -> list[tuple[int, dict]]:
    out = []
    for n, chunk in enumerate(path.read_bytes().split(b"\n"), start=1):
        if n == 1 and chunk.startswith(b"\xef\xbb\xbf"):
            chunk = chunk[3:]
        if not chunk.strip():
            continue
        rep.read += 1
        try:
            obj = json.loads(chunk.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            _skip(rep, "malformed line")
            continue
        if not isinstance(obj, dict):
            _skip(rep, "not an object")
            continue
        out.append((n, obj))
    return out


def _skip(rep: ImportReport, why: str) -> None:
    rep.skipped += 1
    rep.skip_reasons[why] += 1


def _load_rows(path: Path, fmt: str, rep: ImportReport) -> list[tuple[int, Any]]:
    if fmt in ("jsonl", "langsmith", "langfuse", "openai"):
        return _jsonl_rows(path, rep)
    if fmt == "csv":
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("utf-8-sig", errors="replace")
            bad = text.count("\ufffd")
            rep.warnings.append(f"{bad} bytes were not valid UTF-8 and were replaced with U+FFFD")
        csv.field_size_limit(2**31 - 1)  # log fields can be large; the default is 128 KB
        reader = csv.DictReader(io.StringIO(text))
        rows, n, streak = [], 0, 0
        while True:
            n += 1
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error:
                rep.read += 1
                _skip(rep, "malformed row")
                streak += 1
                if streak > 1000:
                    break
                continue
            streak = 0
            rep.read += 1
            rows.append((n, row))
        return rows
    try:
        if fmt == "dspy":
            data = json.loads(path.read_bytes().decode("utf-8-sig"))
        else:
            data = yaml.safe_load(path.read_bytes().decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        raise UsageError(f"{path.name} is not valid {'JSON' if fmt == 'dspy' else 'YAML'}: "
                         f"{type(exc).__name__}") from None
    if fmt == "promptfoo" and isinstance(data, dict):
        data = data.get("tests")
    if not isinstance(data, list):
        raise UsageError(f"{path.name}: expected a list of "
                         f"{'examples' if fmt == 'dspy' else 'tests (a `tests:` list)'}")
    rep.read += len(data)
    return list(enumerate(data, start=1))


def _promptfoo(test: Any, o: _Opts, n: int) -> tuple:
    vars_ = test["vars"]
    inp = _opt(vars_, _need_input(o))
    expected = None
    for a in test.get("assert") or []:
        if isinstance(a, dict) and a.get("type") == "equals":
            expected = _text(a.get("value"))
            break
    rid = _opt(vars_, o.id_field) or f"test-{n}"
    return rid, inp, None, None, expected


_ADAPTERS = {"jsonl": _generic, "dspy": _generic, "csv": _csv_row, "langsmith": _langsmith,
             "langfuse": _langfuse, "openai": _openai, "promptfoo": _promptfoo}


def _redact_targets(redact_fields: list[str], o: _Opts) -> set[str]:
    targets: set[str] = set()
    for name in redact_fields:
        if name in _DRAFT_FIELDS:
            targets.add(_DRAFT_FIELDS[name])
        elif name and name == o.input_field:
            targets.add("input")
        elif name and name == o.answer_field:
            targets.add("agent_answer")
        elif name and name == o.correction_field:
            targets.add("expected")
        else:
            raise UsageError(f"unknown --redact-field {name!r}: use input, answer, correction, "
                             "or one of the source field names you passed")
    return targets


def import_report(path: Path, fmt: str, *, input_field: str | None = None, answer_field: str | None = None,
                  correction_field: str | None = None, id_field: str | None = None,
                  redact_fields: list[str] | None = None, sample_n: int | None = None,
                  seed: int = 0) -> ImportReport:
    """Import and also report counts and warnings. ``import_logs`` is the plain list version."""
    if fmt not in _ADAPTERS:
        raise UsageError(f"unknown format {fmt!r}: choose from {', '.join(FORMATS)}")
    o = _Opts(input_field, answer_field, correction_field, id_field)
    if fmt not in ("langfuse", "openai"):
        _need_input(o)
    targets = _redact_targets(list(redact_fields or []), o)
    rep = ImportReport(drafts=[])
    seen: set[str] = set()
    for n, row in _load_rows(Path(path), fmt, rep):
        try:
            if not isinstance(row, dict):
                raise TypeError
            rid, inp, ans, corr, expected = _ADAPTERS[fmt](row, o, n)
        except (KeyError, TypeError, AttributeError):
            _skip(rep, "unreadable row")
            continue
        if not inp or not inp.strip():
            _skip(rep, "no input")
            continue
        if rid in seen:
            _skip(rep, "duplicate id")
            continue
        seen.add(rid)
        if corr:
            expected, source = corr, "correction"
        else:
            source = "human" if expected else "unlabelled"
        rep.drafts.append(Draft(id=rid, input=inp, agent_answer=ans, expected=expected, label_source=source))
    if targets:
        for d in rep.drafts:
            for name in targets:
                if getattr(d, name) is not None:
                    setattr(d, name, REDACTED)
    if sample_n is not None:
        # Drafts that already carry an expected answer (corrections, promptfoo asserts) are always kept;
        # --sample N picks N from the unlabelled ones.
        keep = {d.id for d in sample([d for d in rep.drafts if d.expected is None], sample_n, seed)}
        rep.drafts = [d for d in rep.drafts if d.expected is not None or d.id in keep]
    if rep.skipped:
        why = ", ".join(f"{n} {k}" for k, n in sorted(rep.skip_reasons.items()))
        rep.warnings.append(f"{rep.skipped} rows skipped ({why}) of {rep.read} read")
    rep.warnings.extend(scan_personal_data(rep.drafts))
    return rep


def import_logs(path: Path, fmt: str, *, input_field: str | None = None, answer_field: str | None = None,
                correction_field: str | None = None, id_field: str | None = None,
                redact_fields: list[str] | None = None) -> list[Draft]:
    """Import drafts; any warning (skipped rows, personal data) is also raised as a UserWarning."""
    rep = import_report(path, fmt, input_field=input_field, answer_field=answer_field,
                        correction_field=correction_field, id_field=id_field, redact_fields=redact_fields)
    for w in rep.warnings:
        warnings.warn(w, UserWarning, stacklevel=2)
    return rep.drafts


# ---------- sampling ----------

def sample(drafts: list[Draft], n: int = 100, seed: int = 0) -> list[Draft]:
    """Up to n drafts, stratified by agent_answer so rare answers survive. Original order kept."""
    if n >= len(drafts):
        return list(drafts)
    if n <= 0:
        return []
    strata: dict[str, list[int]] = {}
    for i, d in enumerate(drafts):
        strata.setdefault(" ".join((d.agent_answer or "").split()).casefold(), []).append(i)
    total = len(drafts)
    quota = {k: n * len(v) // total for k, v in strata.items()}
    rest = n - sum(quota.values())
    for k in sorted(strata, key=lambda k: (-(n * len(strata[k]) % total), k))[:rest]:
        quota[k] += 1
    if n >= len(strata):  # every answer keeps at least one case
        for k in strata:
            while quota[k] == 0:
                donor = max(strata, key=lambda s: quota[s])
                quota[donor] -= 1
                quota[k] += 1
    rng = random.Random(seed)
    chosen: list[int] = []
    for k, idx in strata.items():
        chosen.extend(rng.sample(idx, min(quota[k], len(idx))))
    return [drafts[i] for i in sorted(chosen)]


# ---------- drafts file ----------

def save_drafts(drafts: list[Draft], path: Path) -> None:
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    Path(path).write_text("".join(d.model_dump_json() + "\n" for d in drafts), encoding="utf-8")


def load_drafts(path: Path) -> list[Draft]:
    out: list[Draft] = []
    seen: set[str] = set()
    for n, chunk in enumerate(Path(path).read_bytes().split(b"\n"), start=1):
        if not chunk.strip():
            continue
        try:
            d = Draft.model_validate_json(chunk.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise CaseFileError(n, "not a valid draft line") from None
        if d.id in seen:
            raise CaseFileError(n, f"duplicate id {d.id!r}")
        seen.add(d.id)
        out.append(d)
    return out
