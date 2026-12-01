"""The runtime agent: load a project's accepted instruction and ask it questions.

``Agent.load`` checks ``metis/agent.lock`` so a changed ``instruction.md`` (or ensemble member) is never run
without ``metis accept``. Nothing here talks to any ThinkerWave host: calls go to your own model provider
or your own endpoint, with your own keys.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from metis import __version__
from metis.cases import Case
from metis.config import AgentConfig, load_config
from metis.endpoint import call_endpoint
from metis.errors import UsageError
from metis.projectfiles import _inside, ensemble_paths, instruction_path
from metis.prices import PRICES, cost_usd
from metis.providers import ModelReply, ProviderError, call_model
from metis.scoring import normalise
from metis.trust import fingerprint, needs_trust
from metis.wrapper import build_user_message, parse_answer

LOCK_NAME = "agent.lock"
# agent.yaml settings that change what the accepted instruction does at run time: all are locked
LOCKED_FIELDS = ("model", "mode", "format", "agent", "max_tokens", "escalate_token", "scorer")
_warned_unlocked: set[str] = set()


class LockMismatch(UsageError):
    """instruction.md (or an ensemble member) is not what agent.lock accepted."""


@dataclass
class Answer:
    answer: str | None  # None when escalated
    escalated: bool
    agreement: float  # share of members giving the most common answer (single mode: 1.0 answered, 0.0 not)
    cost_usd: float | None  # None when any call's cost is unknown


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_lock(project_dir: Path) -> Path:
    """Record the current instruction and ensemble hashes in ``metis/agent.lock`` (used by `metis accept`)."""
    project = Path(project_dir)
    cfg = load_config(project)
    mdir = project / "metis"
    members = ensemble_paths(project)
    lock = {
        "metis_version": __version__,
        **{f: getattr(cfg, f) for f in LOCKED_FIELDS},
        # what `metis trust` fingerprints (agent.yaml, referenced python modules, remote endpoint URL):
        # an accepted lock is the production approval for it
        "trust_fingerprint": fingerprint(project, cfg),
        "instruction_sha256": _sha256(instruction_path(project, cfg.instruction_file)),
        "ensemble": [{"path": f"metis/{p.name}", "sha256": _sha256(p)} for p in members],
    }
    path = mdir / LOCK_NAME
    fd, tmp = tempfile.mkstemp(dir=mdir, prefix=".lock-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(lock, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _member_path(project: Path, rel: object) -> Path:
    """An ensemble path from the lock: must be ``metis/<file>`` with no ``..``, resolving inside metis/."""
    if not isinstance(rel, str) or rel.startswith(("/", "\\")) or "\\" in rel:
        raise LockMismatch(f"agent.lock names an ensemble path outside metis/: {rel!r}")
    parts = rel.split("/")
    if len(parts) != 2 or parts[0] != "metis" or parts[1] in ("", ".", ".."):
        raise LockMismatch(f"agent.lock names an ensemble path outside metis/: {rel!r}")
    path = project / rel
    if not _inside(path, project / "metis"):
        raise LockMismatch(f"agent.lock names an ensemble path outside metis/: {rel!r}")
    return path


def _mismatch(what: str) -> LockMismatch:
    return LockMismatch(f"{what} changed since it was accepted (metis/{LOCK_NAME}). "
                        "Review the change, then run `metis accept` to approve it.")


class Agent:
    def __init__(self, cfg: AgentConfig, project_dir: Path, instruction: str, ensemble: list[str],
                 trusted: bool = False) -> None:
        self.trusted = trusted  # True only after Agent.load verified a matching agent.lock
        self.cfg = cfg
        self.project_dir = project_dir
        self.instruction = instruction
        self.ensemble = ensemble

    @classmethod
    def load(cls, path: str | Path = "metis/agent.yaml") -> Agent:
        path = Path(path)
        project = path.resolve().parent.parent
        cfg = load_config(project)
        mdir = project / "metis"
        inst_path = instruction_path(project, cfg.instruction_file, must_exist=False)
        try:
            inst_bytes = inst_path.read_bytes()  # hash and decode the same bytes (no check/use gap)
        except FileNotFoundError:
            raise UsageError(f"{inst_path} not found; run `metis init` or write your instruction") from None
        instruction = inst_bytes.decode("utf-8")
        ensemble: list[str] = []
        trusted = False
        lock_path = mdir / LOCK_NAME
        if lock_path.exists():
            try:
                lock = json.loads(lock_path.read_text(encoding="utf-8"))
                want = lock["instruction_sha256"]
                members = [(m["path"], m["sha256"]) for m in lock["ensemble"]]
                locked = {k: lock[k] for k in LOCKED_FIELDS}
                if not isinstance(want, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                raise LockMismatch(f"metis/{LOCK_NAME} is missing fields or unreadable. "
                                   "Run `metis accept` to rewrite it.") from None
            if hashlib.sha256(inst_bytes).hexdigest() != want:
                raise _mismatch(cfg.instruction_file)
            for rel, sha in members:
                f = _member_path(project, rel)
                try:
                    data = f.read_bytes()
                except OSError:
                    raise _mismatch(rel) from None
                if hashlib.sha256(data).hexdigest() != sha:
                    raise _mismatch(rel)
                ensemble.append(data.decode("utf-8"))
            for field in LOCKED_FIELDS:
                now = getattr(cfg, field)
                if locked[field] != now:
                    raise LockMismatch(f"{field} in agent.yaml is {now!r} but the accepted lock has "
                                       f"{locked[field]!r}. Run `metis accept` to approve the change.")
            if needs_trust(cfg):
                # the lock approves the code/endpoint it recorded: any other code or URL is not approved
                try:
                    now_fp = fingerprint(project, cfg)
                except OSError:
                    now_fp = None
                if lock.get("trust_fingerprint") is None:
                    raise LockMismatch(f"metis/{LOCK_NAME} does not record the agent code or endpoint it "
                                       "approves. Run `metis accept` to rewrite it.")
                if lock["trust_fingerprint"] != now_fp:
                    raise _mismatch("the agent code or endpoint")
                trusted = True
        elif str(project.resolve()) not in _warned_unlocked:
            _warned_unlocked.add(str(project.resolve()))
            warnings.warn(f"no agent.lock in {mdir}: running unaccepted instruction {cfg.instruction_file} "
                          "(run `metis optimise` and `metis accept` to lock what you run)", stacklevel=2)
        return cls(cfg, project, instruction, ensemble, trusted)

    # ---- asking ------------------------------------------------------------------------------

    async def _one(self, instruction: str, input: str | dict) -> ModelReply:
        if self.cfg.mode == "endpoint":
            case = Case(id="ask", input=input, expected="")
            return await call_endpoint(self.cfg, instruction, case, project_dir=self.project_dir,
                                       ci_trust=self.trusted)
        if not self.cfg.model:
            raise UsageError("model is required in prompt mode")
        case = Case(id="ask", input=input, expected="")
        return await call_model(self.cfg.model, instruction, build_user_message(case, self.cfg.format),
                                self.cfg.max_tokens)

    def _read(self, reply: ModelReply) -> str | None:
        """The answer, or None if the reply was unparsed, cut off, or ESCALATE."""
        answer, _, status = parse_answer(reply.text)
        if status != "ok" or reply.stop == "max_tokens" or not answer:
            return None
        if normalise(answer).casefold() == normalise(self.cfg.escalate_token).casefold():
            return None
        return answer

    def _cost(self, replies: list[ModelReply | None]) -> float | None:
        prices = {**PRICES, **(self.cfg.prices or {})}
        costs = [cost_usd(r, prices) if r is not None else None for r in replies]
        return None if any(c is None for c in costs) else sum(costs)  # type: ignore[arg-type]

    async def aask(self, input: str | dict, *, mode: Literal["single", "agree"] = "single",
                   k: int | None = None) -> Answer:
        """Ask once (single) or ask every ensemble member (agree).

        In single mode a ``ProviderError`` propagates. In agree mode a member that fails (provider error or
        timeout) counts as not answered, so the result escalates. ``TrustRequired`` always propagates.
        """
        if mode == "single":
            reply = await self._one(self.instruction, input)
            ans = self._read(reply)
            return Answer(ans, ans is None, 0.0 if ans is None else 1.0, self._cost([reply]))
        if mode != "agree":
            raise UsageError(f"unknown mode {mode!r}: use 'single' or 'agree'")
        if not self.ensemble:
            raise UsageError("agree mode needs an ensemble from metis optimise --ensemble 3")
        if k is not None and k != len(self.ensemble):
            raise UsageError(f"k={k} but the accepted ensemble has {len(self.ensemble)} members; "
                             "omit k or re-run metis optimise --ensemble")

        async def member(instruction: str) -> ModelReply | None:
            try:
                return await self._one(instruction, input)
            except (ProviderError, asyncio.TimeoutError, TimeoutError):
                return None  # a failed member cannot vouch for an answer: it counts as not answering

        replies = await asyncio.gather(*(member(i) for i in self.ensemble))
        answers = [self._read(r) if r is not None else None for r in replies]
        given = [normalise(a).casefold() for a in answers if a is not None]
        if not given:
            return Answer(None, True, 0.0, self._cost(list(replies)))
        top = max(set(given), key=given.count)
        agreement = given.count(top) / len(replies)
        unanimous = len(given) == len(replies) and given.count(top) == len(replies)
        shown = next(a for a in answers if a is not None and normalise(a).casefold() == top)
        return Answer(shown if unanimous else None, not unanimous, agreement, self._cost(list(replies)))

    def ask(self, input: str | dict, *, mode: Literal["single", "agree"] = "single",
            k: int | None = None) -> Answer:
        """Sync wrapper over ``aask`` (same error behaviour); not callable inside a running event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aask(input, mode=mode, k=k))
        raise RuntimeError("Agent.ask cannot run inside a running event loop; use `await agent.aask(...)`")
