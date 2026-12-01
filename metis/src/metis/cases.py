"""Labelled case files (JSONL)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError


class CaseFileError(Exception):
    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


class Case(BaseModel):
    id: str
    input: str | dict
    expected: str | list | float
    tags: list[str] = []
    label_source: str = "human"


def load_cases(path: Path) -> list[Case]:
    """Parse a JSONL case file, rejecting any bad line with its 1-based number."""
    cases: list[Case] = []
    seen: set[str] = set()
    raw = Path(path).read_bytes()
    for n, chunk in enumerate(raw.split(b"\n"), start=1):
        if n == 1 and chunk.startswith(b"\xef\xbb\xbf"):  # UTF-8 BOM from Excel/Notepad
            chunk = chunk[3:]
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError as e:
            raise CaseFileError(n, f"invalid UTF-8 ({e.reason})") from None
        if not text.strip():
            continue
        try:
            obj = json.loads(text.strip())
        except json.JSONDecodeError as e:
            raise CaseFileError(n, f"invalid JSON ({e.msg})") from None
        if not isinstance(obj, dict):
            raise CaseFileError(n, "case must be a JSON object")
        try:
            case = Case.model_validate(obj)
        except ValidationError as e:
            fields = ", ".join(str(err["loc"][0]) if err["loc"] else str(err["msg"]) for err in e.errors())
            raise CaseFileError(n, f"invalid case ({fields})") from None
        if case.id in seen:
            raise CaseFileError(n, f"duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases
