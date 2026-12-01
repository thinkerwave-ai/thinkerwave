"""Run folders: results.jsonl is append-only, one JSON line per result, so a run can resume."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class CaseResult:
    case_id: str
    run: int
    answer: str
    reasoning: str
    status: str  # "ok" | "unparsed" | "max_tokens" | "error"
    verdict: bool | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    latency_s: float
    error: str | None = None  # status "error" only: the exception type, or a Metis provider message


def utc_now() -> str:
    """The current time for cards, e.g. "2026-12-01 14:03 UTC"."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def new_run_dir(project_dir: Path, kind: str) -> Path:
    """metis/runs/<UTC yyyymmdd-HHMMSS>-<kind>/ ; never reuses an existing name."""
    base = Path(project_dir) / "metis" / "runs"
    base.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{kind}"
    n = 1
    while True:
        path = base / (name if n == 1 else f"{name}-{n}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            n += 1


def load_results(run_dir: Path) -> list[CaseResult]:
    """Read results.jsonl, skipping any line that is not a whole result (e.g. a crash mid-write).

    One row per (case_id, run): the last one written wins, so a retry supersedes an earlier error.
    """
    path = Path(run_dir) / "results.jsonl"
    if not path.exists():
        return []
    out: dict[tuple[str, int], CaseResult] = {}
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            r = CaseResult(**json.loads(line.decode("utf-8")))
        except (ValueError, TypeError):
            continue
        out[(r.case_id, r.run)] = r
    return list(out.values())


def append_result(run_dir: Path, result: CaseResult) -> None:
    """Append one JSON line and flush it to disk immediately."""
    path = Path(run_dir) / "results.jsonl"
    path.parent.mkdir(exist_ok=True, parents=True)
    line = json.dumps(asdict(result), ensure_ascii=False) + "\n"
    with open(path, "ab") as f:
        if f.tell() > 0:  # a crash can leave a last line with no newline: start a fresh line
            with open(path, "rb") as r:
                r.seek(-1, os.SEEK_END)
                if r.read(1) != b"\n":
                    f.write(b"\n")
        f.write(line.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


# ---- what a run was started with, so `--resume` can refuse a changed project ------------------------

INPUTS = "inputs.json"


def sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_inputs(run_dir: Path, data: dict) -> None:
    path = Path(run_dir) / INPUTS
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_inputs(run_dir: Path) -> dict:
    try:
        data = json.loads((Path(run_dir) / INPUTS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        from metis.errors import UsageError

        raise UsageError(f"{Path(run_dir).name} has no readable {INPUTS}, so it cannot be resumed safely; "
                         "start a new run")
    return data


def resolve_run(project_dir: Path, run: str, kind: str) -> Path:
    """A run folder directly in metis/runs/ whose name ends with ``-<kind>`` (by name or path)."""
    from metis.errors import UsageError

    runs = (Path(project_dir) / "metis" / "runs").resolve()
    p = Path(run)
    cand = (p if p.is_absolute() or p.exists() else runs / p).resolve()
    import re

    if (cand.parent != runs or not cand.is_dir()
            or not re.fullmatch(r"\d{8}-\d{6}-" + re.escape(kind) + r"(-\d+)?", cand.name)):
        raise UsageError(f"{run} is not a {kind} run folder in metis/runs/")
    return cand


def changed_inputs(recorded: dict, now: dict) -> list[str]:
    """Names of the recorded inputs that differ now (an empty list means the run can resume)."""
    keys = sorted(set(recorded) | set(now))
    return [k for k in keys if recorded.get(k) != now.get(k)]
