"""`metis accept`: review an optimise run's proposal as a diff and, on yes, make it the instruction.

The current instruction (and any ensemble members) is kept as ``instruction.<UTC timestamp>.md`` beside it,
then ``metis/agent.lock`` is rewritten. This is the only command that writes ``instruction.md``.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from metis.agent import write_lock
from metis.card import _atomic_write
from metis.config import load_config
from metis.errors import UsageError
from metis.projectfiles import ensemble_paths, instruction_path, read_text


def _ask(question: str) -> bool:
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _ask_full(question: str) -> bool:
    """Only the full word "yes" counts (used when the proposal is proven worse)."""
    try:
        return input(question).strip().lower() == "yes"
    except EOFError:
        return False


_SETUP = ("model", "mode", "format", "agent")


def _same_setup(meta: dict, cfg) -> None:  # noqa: ANN001  (an AgentConfig)
    """Refuse when agent.yaml no longer matches the setup the proposal was optimised and proven on."""
    rec = meta.get("config")
    if not isinstance(rec, dict) or any(k not in rec for k in _SETUP):
        raise UsageError("that optimise run does not record the agent.yaml it ran with, so its proof cannot be "
                         "checked against your current setup; run `metis optimise` again")
    diff = [f"{k}: optimised with {rec[k]!r}, agent.yaml now has {getattr(cfg, k)!r}"
            for k in _SETUP if rec[k] != getattr(cfg, k)]
    if diff:
        raise UsageError("agent.yaml changed since that optimise run, so its proof does not apply ("
                         + "; ".join(diff) + "). Restore it or run `metis optimise` again.")


def latest_optimise_run(project: Path) -> Path:
    runs = project / "metis" / "runs"
    found = sorted((p.parent for p in runs.glob("*-optimise*/proposed_instruction.md")), key=lambda p: p.name)
    if not found:
        raise UsageError('no optimise run found: run "metis optimise" first')
    return found[-1]


def _resolve_run(project: Path, run: str | Path | None) -> Path:
    if run is None:
        return latest_optimise_run(project)
    runs = (project / "metis" / "runs").resolve()
    p = Path(run)
    cand = p if (p.is_absolute() or p.exists()) else runs / p
    cand = cand.resolve()
    if cand.parent != runs or not (cand / "proposed_instruction.md").is_file():
        raise UsageError(f"{run} is not an optimise run folder in metis/runs/")
    return cand


def _free(mdir: Path, stem: str, suffix: str) -> Path:
    """``<stem><suffix>``, or ``<stem>-1<suffix>``, ``-2``... if that backup name is already taken."""
    path, n = mdir / f"{stem}{suffix}", 0
    while path.exists():
        n += 1
        path = mdir / f"{stem}-{n}{suffix}"
    return path


def _diff(old: str, new: str, a: str, b: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        fromfile=a, tofile=b))


def accept(project_dir: Path, run_dir: str | Path | None = None, *, yes: bool = False,
           confirm: Callable[[str], bool] | None = None, out: Callable[[str], None] = print) -> None:
    """Show the diff, ask, back up, write the instruction (and ensemble members), rewrite the lock.

    Does nothing (and asks nothing) when the proposal matches what is already there. Raises UsageError if
    declined.
    """
    project = Path(project_dir)
    cfg = load_config(project)
    mdir = project / "metis"
    run = _resolve_run(project, run_dir)
    inst_path = instruction_path(project, cfg.instruction_file, must_exist=False)
    current = read_text(inst_path) if inst_path.exists() else ""
    try:
        meta = json.loads((run / "optimise.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError
    except (OSError, ValueError):
        raise UsageError(f"optimise.json is missing or unreadable in {run.name}: without it the proof cannot "
                         "be checked; run `metis optimise` again") from None
    _same_setup(meta, cfg)
    proposed = (run / "proposed_instruction.md").read_text(encoding="utf-8")
    members = sorted(run.glob("proposed_instruction.ens*.md"))
    new_members = {f"instruction.ens{m.name[len('proposed_instruction.ens'):-3]}.md": m.read_text(encoding="utf-8")
                   for m in members}
    for name in new_members:
        if not name[len("instruction.ens"):-3].isdigit():
            raise UsageError(f"unexpected ensemble file in the run: {name}")
    old_members = ensemble_paths(project)

    retire = [p for p in old_members if p.name not in new_members]
    same = (proposed == current and not retire
            and all((mdir / n).is_file() and (mdir / n).read_text(encoding="utf-8") == t
                    for n, t in new_members.items()))
    if same:
        out(f"Proposal from {run.name}: (no change)")
        return

    out(f"Proposal from {run.name}:")
    d = _diff(current, proposed, f"metis/{cfg.instruction_file}", "proposed_instruction.md")
    out(d if d else "(no change to the instruction)")
    for name, text in new_members.items():
        old = (mdir / name).read_text(encoding="utf-8") if (mdir / name).is_file() else ""
        out(_diff(old, text, f"metis/{name}", f"proposed_{name}") or f"(no change to {name})")
    if retire:
        out("These ensemble files will be retired (kept as backups): " + ", ".join(p.name for p in retire))

    want = meta.get("baseline_sha256")
    if want and hashlib.sha256(current.encode("utf-8")).hexdigest() != want:
        out(f"warning: {cfg.instruction_file} changed since this optimise run; its proof was measured "
            "against the older version.")
    if meta.get("incomplete"):
        out("warning: that optimise run was incomplete (stopped at a spend or call limit).")
    lines = meta.get("proof_lines")
    if isinstance(lines, list) and lines:
        out("Proof on the held-out cases (from the card):")
        for line in lines:
            out(f"  - {line}")
    worse = bool((meta.get("proof") or {}).get("worse"))
    if worse:
        out("WARNING: on the held-out cases the CURRENT instruction is proven better than this proposal. "
            "Accepting it will likely make your agent worse.")
    if yes:
        if worse:
            out("warning: accepting a proposal proven worse because --yes was given.")
    elif worse:
        if not (confirm or _ask_full)(f"Type yes to write this worse proposal to metis/{cfg.instruction_file}: "):
            raise UsageError("not accepted: nothing was changed")
    elif not (confirm or _ask)(f"Write this to metis/{cfg.instruction_file}? [y/N] "):
        raise UsageError("not accepted: nothing was changed")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem, suffix = os.path.splitext(cfg.instruction_file)
    backup: Path | None = None
    if inst_path.exists():
        backup = _free(mdir, f"{stem}.{stamp}", suffix)
        _atomic_write(backup, current)
    for p in old_members:  # back up every current member; ones not replaced are retired
        _atomic_write(_free(mdir, f"instruction.{stamp}.{p.stem[len('instruction.'):]}", ".md"),
                      p.read_text(encoding="utf-8"))
    for p in retire:
        p.unlink()
    _atomic_write(inst_path, proposed)
    for name, text in new_members.items():
        _atomic_write(mdir / name, text)
    write_lock(project)
    out(f"Wrote metis/{cfg.instruction_file}" + (f" (previous kept as {backup.name})" if backup else "")
        + " and updated metis/agent.lock.")
