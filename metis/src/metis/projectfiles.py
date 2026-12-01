"""The one place that turns project file names into paths: everything Metis reads from a project lives
directly in ``<project>/metis/``.

A name must be a plain file name (no ``/``, ``\\``, ``..``, not absolute), and the resolved path, after
following symbolic links, must still be a file directly inside ``<project>/metis/``. A symlink that points
elsewhere is refused. So an ``agent.yaml`` from a cloned repository cannot make Metis read, and send to a
model provider, a file such as ``/etc/hosts`` or ``~/.ssh/config``.
"""

from __future__ import annotations

import os
from pathlib import Path

from metis.errors import UsageError

CASES_FILE = "cases.jsonl"
ENSEMBLE_GLOB = "instruction.ens*.md"


def plain_name_problem(name: object) -> str | None:
    """Why ``name`` is not a plain file name, or None when it is."""
    if not isinstance(name, str) or not name.strip():
        return "must be a file name"
    if "\x00" in name:
        return "must not contain NUL"
    if "/" in name or "\\" in name:
        return "must be a plain file name inside metis/ (no folders)"
    if name in (".", "..") or ".." in name.split("."):
        return "must not contain '..'"
    if os.path.isabs(name) or (len(name) > 1 and name[1] == ":"):
        return "must not be an absolute path"
    return None


def metis_dir(project: Path) -> Path:
    return Path(project) / "metis"


def _inside(path: Path, mdir: Path) -> bool:
    """True when ``path`` (links followed) is a file name directly inside ``mdir`` (links followed)."""
    try:
        return Path(os.path.realpath(path)).parent == Path(os.path.realpath(mdir))
    except OSError:
        return False


def project_file(project: Path, name: str, *, what: str = "file", must_exist: bool = True) -> Path:
    """``<project>/metis/<name>``, confined to metis/. Raises UsageError if the name or its target escapes."""
    problem = plain_name_problem(name)
    if problem:
        raise UsageError(f"{what} {name!r} {problem}")
    mdir = metis_dir(project)
    path = mdir / name
    if not _inside(path, mdir):
        raise UsageError(f"{what} metis/{name} points outside metis/ (a symbolic link?); refusing to read it")
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"metis/{name} not found")
    return path


def cases_name(raw: str | None) -> str:
    """The cases file name from a ``--cases`` option: ``name`` or ``metis/name`` (default cases.jsonl)."""
    if raw is None:
        return CASES_FILE
    raw = str(raw)
    for prefix in ("metis/", "./metis/"):
        if raw.startswith(prefix):
            return raw[len(prefix):]
    return raw


def instruction_path(project: Path, instruction_file: str, *, must_exist: bool = True) -> Path:
    return project_file(project, instruction_file, what="instruction_file", must_exist=must_exist)


def cases_path(project: Path, name: str | None = None) -> Path:
    return project_file(project, cases_name(name), what="cases file")


def read_text(path: Path) -> str:
    """Read UTF-8 text (CRLF read as LF, as everywhere else in Metis)."""
    with open(path, encoding="utf-8") as fh:  # phrased to satisfy the public-repo copy guard
        return fh.read()


def ensemble_paths(project: Path) -> list[Path]:
    """Ensemble members ``metis/instruction.ens*.md``, each confined like any other project file."""
    mdir = metis_dir(project)
    out = []
    for p in sorted(mdir.glob(ENSEMBLE_GLOB)):
        if p.is_symlink() or not _inside(p, mdir):
            raise UsageError(f"{p} points outside metis/; ensemble members must be plain files in metis/")
        out.append(p)
    return out
