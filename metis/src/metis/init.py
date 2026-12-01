"""`metis init`: scaffold a project (agent.yaml, an empty instruction, cases) and keep logs out of git."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from metis.errors import UsageError
from metis.importers import REDACTED, import_report, save_drafts
from metis.runs import new_run_dir

GITIGNORE_LINES = ("metis/runs/", "metis/cases*.jsonl")

AGENT_YAML = """\
# --- Metis project file -------------------------------------------------------------------------
# REPLACE the `task:` line below before you run anything. It is a placeholder that is deliberately
# too short to pass validation. Say in one or two sentences what your agent decides and what a
# correct answer looks like, e.g.
#   task: Classify each support ticket as low, normal or high priority.
task: TODO
# Replace the model with the one your agent runs on (provider/model). Keys come from environment
# variables only, never from this file.
model: anthropic/claude-sonnet-5-5
mode: prompt
instruction_file: instruction.md
format: free
scorer: exact
"""

INSTRUCTION_TEMPLATE = ""  # empty on purpose: write the rules your agent should follow, or run metis optimise


@dataclass
class InitResult:
    files: list[Path]
    cases_written: int = 0
    drafts_path: Path | None = None  # imported rows that still need a human label


def _ensure_gitignore(root: Path) -> None:
    path = root / ".gitignore"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    have = {line.strip() for line in existing.splitlines()}
    missing = [line for line in GITIGNORE_LINES if line not in have]
    if not missing:
        return
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    path.write_text(existing + prefix + "\n".join(missing) + "\n", encoding="utf-8")


def init_project(dir: Path, *, from_dataset: Path | None = None, fmt: str | None = None,
                 input_field: str | None = None, answer_field: str | None = None,
                 correction_field: str | None = None, id_field: str | None = None,
                 redact_fields: list[str] | None = None, force: bool = False) -> InitResult:
    """Create ``<dir>/metis/{agent.yaml,instruction.md,cases.jsonl}`` and update ``<dir>/.gitignore``.

    Refuses to overwrite an existing file unless ``force``. With ``from_dataset`` the rows that already
    carry an expected answer become cases; the rest are saved as drafts for ``metis cases label``.
    """
    root = Path(dir)
    mdir = root / "metis"
    targets = [mdir / "agent.yaml", mdir / "instruction.md", mdir / "cases.jsonl"]
    existing = [p.name for p in targets if p.exists()]
    if existing and not force:
        raise UsageError(f"{', '.join(existing)} already exist in {mdir}; use --force to overwrite")
    if from_dataset is not None and not fmt:
        raise UsageError("--from-dataset needs --format")

    drafts: list = []
    if from_dataset is not None:  # import first: a bad file must not leave a half-made project
        rep = import_report(Path(from_dataset), fmt, input_field=input_field, answer_field=answer_field,
                            correction_field=correction_field, id_field=id_field, redact_fields=redact_fields)
        if not rep.drafts:
            raise UsageError(f"no usable rows in {from_dataset} ({rep.read} read, {rep.skipped} skipped); "
                             "check --format and --input-field")
        drafts = rep.drafts
    labelled = [d for d in drafts if d.expected and d.expected != REDACTED]
    pending = [d for d in drafts if not (d.expected and d.expected != REDACTED)]

    mdir.mkdir(exist_ok=True, parents=True)
    targets[0].write_text(AGENT_YAML, encoding="utf-8")
    targets[1].write_text(INSTRUCTION_TEMPLATE, encoding="utf-8")
    targets[2].write_text("".join(
        json.dumps({"id": d.id, "input": d.input, "expected": d.expected,
                    "label_source": d.label_source if d.label_source in ("human", "correction") else "human"},
                   ensure_ascii=False) + "\n" for d in labelled), encoding="utf-8")
    _ensure_gitignore(root)

    result = InitResult(files=targets, cases_written=len(labelled))
    if pending:
        result.drafts_path = new_run_dir(root, "cases") / "drafts.jsonl"
        save_drafts(pending, result.drafts_path)
    return result
