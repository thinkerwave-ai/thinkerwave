"""Trust gate: user code runs, and a remote endpoint is called, only after the person approves it.

Approvals live in the user config file (see ``metis.userconfig``), never in the project, in one table::

    [trust]
    "/abs/path/to/project" = "<sha256 of agent.yaml + referenced python module files>"

Editing ``agent.yaml`` or a referenced module file changes the hash and so withdraws the approval.
Only the module files named in agent.yaml are hashed, not the modules they import. An endpoint URL that is
not on this machine is part of ``agent.yaml``, so approving the project approves exactly that URL: a cloned
repository cannot send your cases to a server of its choosing without you seeing the address first.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable
from pathlib import Path

from metis.config import AgentConfig, load_config
from metis.errors import UsageError
from metis.userconfig import (  # noqa: F401  (re-exported: the user config lives in userconfig)
    _parse_simple, config_dir, config_path, read_user_config, write_user_config,
)


_URL_SCHEMES = ("http://", "https://")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class TrustRequired(Exception):
    """User code would run but the project is not approved."""


# ---- what user code does this project reference? --------------------------------------------


def python_refs(cfg: AgentConfig) -> list[str]:
    """``pkg.mod:fn`` specs that would be imported and run."""
    refs: list[str] = []
    if cfg.mode == "endpoint" and cfg.agent and not cfg.agent.startswith(_URL_SCHEMES):
        refs.append(cfg.agent)
    if cfg.scorer.startswith("python:"):
        refs.append(cfg.scorer[len("python:"):])
    return refs


def remote_endpoint(cfg: AgentConfig) -> str | None:
    """The endpoint URL when it is not on this machine (it then needs approval), else None."""
    if cfg.mode != "endpoint" or not cfg.agent or not cfg.agent.startswith(_URL_SCHEMES):
        return None
    from urllib.parse import urlsplit

    try:
        host = urlsplit(cfg.agent).hostname or ""
    except ValueError:
        return cfg.agent
    return None if host in _LOCAL_HOSTS else cfg.agent


def needs_trust(cfg: AgentConfig) -> list[str]:
    """What an approval covers, for messages: python refs, then the remote endpoint URL."""
    out = list(python_refs(cfg))
    url = remote_endpoint(cfg)
    if url:
        out.append(url)
    return out


def _split_spec(spec: str) -> tuple[str, str]:
    module, sep, fn = spec.rpartition(":")
    if not sep or not module or not fn:
        raise UsageError(f"python reference {spec!r} must look like pkg.mod:function")
    return module, fn


def _module_file(project_dir: Path, module: str) -> Path | None:
    rel = Path(*module.split("."))
    for base in (project_dir, project_dir / "src"):
        for cand in (base / rel.with_suffix(".py"), base / rel / "__init__.py"):
            if cand.is_file():
                return cand
    return None


def fingerprint(project_dir: Path, cfg: AgentConfig) -> str:
    project_dir = Path(project_dir)
    h = hashlib.sha256()
    h.update((project_dir / "metis" / "agent.yaml").read_bytes())
    for spec in sorted(set(python_refs(cfg))):
        module, _ = _split_spec(spec)
        h.update(b"\0" + module.encode())
        parts = module.split(".")
        for i in range(1, len(parts)):  # parent packages run their __init__ on import
            init = _module_file(project_dir, ".".join(parts[:i]))
            h.update(b"\0pkg:" + parts[i - 1].encode() + (init.read_bytes() if init else b"\0missing"))
        f = _module_file(project_dir, module)
        h.update(f.read_bytes() if f else b"\0missing")
    return h.hexdigest()


def trusted_files(project_dir: Path, cfg: AgentConfig) -> list[Path]:
    """The files `fingerprint` covers: agent.yaml, then each referenced module and its parent packages."""
    project_dir = Path(project_dir)
    files = [project_dir / "metis" / "agent.yaml"]
    for spec in sorted(set(python_refs(cfg))):
        module, _ = _split_spec(spec)
        parts = module.split(".")
        for i in range(1, len(parts) + 1):
            f = _module_file(project_dir, ".".join(parts[:i]))
            if f is not None and f not in files:
                files.append(f)
    return files


def _key(project_dir: Path) -> str:
    return str(Path(project_dir).resolve())


def require_trust(project_dir: Path, cfg: AgentConfig, *, ci_trust: bool) -> None:
    """Raise ``TrustRequired`` if the project would run user code, or call a remote endpoint, without an
    approval on file."""
    if ci_trust or not needs_trust(cfg):
        return
    approved = read_user_config().get("trust", {}).get(_key(project_dir))
    try:
        current = fingerprint(project_dir, cfg)
    except OSError:
        current = None  # no agent.yaml under project_dir: nothing can be approved
    if approved is None or approved != current:
        parts = []
        if python_refs(cfg):
            parts.append("runs your own Python code (" + ", ".join(python_refs(cfg)) + ")")
        url = remote_endpoint(cfg)
        if url:
            parts.append(f"sends your cases to the remote endpoint {url}")
        raise TrustRequired(
            "this project " + " and ".join(parts) + ". "
            "Review it, then run `metis trust` to approve it (or pass --trust in CI)."
        )


def approve_trust(project_dir: Path) -> None:
    cfg = load_config(project_dir)
    data = read_user_config()
    data.setdefault("trust", {})[_key(project_dir)] = fingerprint(project_dir, cfg)
    write_user_config(data)


# ---- loading user code (always after the trust check) --------------------------------------


def _import_callable(spec: str, project_dir: Path) -> Callable:
    """Import ``pkg.mod:fn``. Call only after ``require_trust``; importing runs module code."""
    module, fn = _split_spec(spec)
    project_dir = Path(project_dir).resolve()
    added = [p for p in (str(project_dir / "src"), str(project_dir)) if p not in sys.path]
    for p in added:
        sys.path.insert(0, p)
    try:
        obj = getattr(importlib.import_module(module), fn)
    except (ImportError, AttributeError) as exc:
        raise UsageError(f"cannot load {spec!r}: {type(exc).__name__}: {exc}") from None
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)
    if not callable(obj):
        raise UsageError(f"{spec!r} is not callable")
    return obj


def load_scorer(project_dir: Path, cfg: AgentConfig, *, ci_trust: bool) -> Callable | None:
    """The resolved ``python:`` scorer (trust-checked), or None when the scorer is built in."""
    if not cfg.scorer.startswith("python:"):
        return None
    require_trust(project_dir, cfg, ci_trust=ci_trust)
    return _import_callable(cfg.scorer[len("python:"):], project_dir)
