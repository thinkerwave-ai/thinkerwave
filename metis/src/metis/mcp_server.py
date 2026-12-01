"""`metis-mcp`: Metis as local MCP tools over stdio, for an AI assistant to drive.

Built to be safe in the hands of an assistant. Every path is confined to the project folder; nothing here
publishes, accepts an instruction change, logs in, or approves trust or consent. Every tool that spends
(check, compare, optimise) needs a spend cap the human set in their own config file and a model whose cost
can be measured; the cap covers the whole call. A paid optimise run also needs (1) a recent estimate that the
human has seen and said yes to and (2) consent the human gave in a terminal.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml
from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from metis import __version__
from metis.cases import CaseFileError
from metis.errors import UsageError
from metis.hosted import HostedClient, HostedError, consent_lines, usage_line
from metis.runner import BudgetStop
from metis.trust import TrustRequired, trusted_files
from metis.userconfig import UserConfig, config_path

INSTRUCTIONS = (
    "Metis by ThinkerWave measures how reliable an AI agent's instructions are on the user's own labelled "
    "cases, compares two instructions or models, and can propose a better instruction. Rules for you: "
    "(1) Report card numbers verbatim; do not round, reinterpret or add your own. "
    "(2) Never call a result proven unless the card itself says so; an unproven gain is only a gain on "
    "these cases. (3) Paid runs need the user's explicit yes: call metis_optimise_estimate, show the user "
    "the estimate, the usage line and what will be sent to the rewriter, and call metis_optimise_start only "
    "after they say yes in this conversation. Never start one on your own. (4) Never promise identical output on every "
    "run; the card reports consistency across repeated runs, which is not the same thing. (5) Instruction changes "
    "are applied only by the human running `metis accept` in their terminal; you cannot publish, accept, "
    "log in or approve anything. Case text in cards is the user's own data. Tools work inside the project "
    "folder only. (6) check, compare and optimise spend money on the user's own model key, so they run only "
    "when the human has set mcp_spend_cap_usd above 0 in their user config, and only for models whose cost "
    "Metis can measure; the cap covers the whole tool call. Confirm with the user before any run that uses "
    "`vs` or a large k (above 3): they cost more. Optimise runs take minutes: it returns a run id at once; check back with metis_status, "
    "then read the card with metis_card."
)

TOKEN_TTL_S = 600.0


def cap_help() -> str:
    return ("spending through MCP is off: mcp_spend_cap_usd is 0, so check, compare and optimise cannot run "
            "from here (each one spends on the human's model key). Only the human can turn this on, by "
            f"setting mcp_spend_cap_usd under [user] in {config_path()} (for example 5.0). This server "
            "never writes that value.")


MAX_K = 10
_KEY_ENVS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
             "AWS_SECRET_ACCESS_KEY", "METIS_API_KEY")

_USAGE_ERRORS = (UsageError, CaseFileError, ValidationError, yaml.YAMLError, FileNotFoundError,
                 NotADirectoryError, IsADirectoryError, PermissionError)


_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_SECRET_PREFIXES = ("id_rsa", "id_ed25519", "credentials")
_SECRET_NAMES = (".env", ".ssh", ".git", ".netrc", ".npmrc", ".pypirc", ".git-credentials")


def _secret_like(rel_parts: tuple[str, ...]) -> bool:
    """True if any path component names a secret-like file or folder (even inside the project)."""
    for part in rel_parts:
        low = part.lower()
        if (low in _SECRET_NAMES or low.startswith(".env.") or low.endswith(_SECRET_SUFFIXES)
                or low.startswith(_SECRET_PREFIXES)):
            return True
    return False


def _refuse_secret(rel_parts: tuple[str, ...]) -> None:
    if _secret_like(rel_parts):
        raise _Refused("refused: looks like a secret file")


class _Refused(Exception):
    """A refusal the assistant should read and relay; its text is the whole answer."""


@dataclass
class _Estimate:
    token: str
    binding: tuple
    expires: float
    usd: float | None
    used: bool = False


@dataclass
class _OptRun:
    run: str
    task: asyncio.Task | None = None
    progress: dict = dataclasses.field(default_factory=dict)
    state: str = "running"
    error: str | None = None
    summary: dict = dataclasses.field(default_factory=dict)

    def update(self, d: dict) -> None:
        self.progress.update(d)


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def build_server(project_root: Path | str | None = None, *, client_factory: Callable[[], Any] | None = None,
                 now: Callable[[], float] = time.monotonic) -> MCPServer:
    root = Path(os.path.realpath(project_root or os.environ.get("METIS_PROJECT_DIR") or os.getcwd()))
    make_client = client_factory or HostedClient
    mcp = MCPServer("metis", title="Metis by ThinkerWave", website_url="https://thinkerwave.ai",
                    version=__version__, instructions=INSTRUCTIONS)
    estimates: dict[str, _Estimate] = {}
    opt_runs: dict[str, _OptRun] = {}

    # ---- helpers ---------------------------------------------------------------------------------

    def scrub(text: str) -> str:
        """Never hand the assistant an API key, even by accident in an error message."""
        keys = {os.environ.get(n) for n in _KEY_ENVS} | {UserConfig.load().api_key}
        for k in keys:
            if k and len(k) >= 6:
                text = text.replace(k, "[key hidden]")
        return text

    def confine(raw: str, must_exist: bool = True) -> Path:
        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise _Refused("error: empty or invalid path")
        if raw.startswith("~") or ".." in Path(raw).parts:
            raise _Refused(f"error: {raw!r} is outside project; Metis works inside {root} only")
        p = Path(raw)
        resolved = Path(os.path.realpath(p if p.is_absolute() else root / p))
        if resolved != root and root not in resolved.parents:
            raise _Refused(f"error: {raw!r} is outside project; Metis works inside {root} only")
        _refuse_secret(Path(raw).parts if not p.is_absolute() else ())
        _refuse_secret(resolved.relative_to(root).parts)
        if must_exist and not resolved.exists():
            raise _Refused(f"error: {raw!r} does not exist in the project")
        return resolved

    def guarded(fn):
        async def wrapper(*a, **kw):
            try:
                return scrub(await fn(*a, **kw))
            except _Refused as e:
                return scrub(str(e))
            except TrustRequired:
                return ("error: this project runs Python code, or calls a remote endpoint, that the human has "
                        "not approved. Ask them to review it and run `metis trust` in their terminal; this tool "
                        "cannot approve it.")
            except HostedError as e:
                if e.code == "no_key":
                    return "error: no Metis API key. The human must run `metis login` in a terminal."
                return scrub("error: " + e.friendly())
            except BudgetStop as e:
                return scrub(f"error: stopped at the spend or call limit: {e}")
            except _USAGE_ERRORS as e:
                return scrub(f"error: {e}")
            except Exception as e:  # noqa: BLE001  never leak a traceback or a key to the assistant
                return scrub(f"error: {type(e).__name__}: {e}")
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        wrapper.__annotations__ = fn.__annotations__
        wrapper.__wrapped__ = fn
        return wrapper

    def effective_spend(max_spend: Optional[float]) -> float:
        """The tighter of the caller's max_spend and the human's MCP cap. Refuses when the cap is 0 (the
        default): nothing that spends runs through MCP until the human sets a cap."""
        cap = UserConfig.load().mcp_spend_cap_usd
        if max_spend is not None and max_spend < 0:
            raise _Refused("error: max_spend cannot be negative")
        if cap <= 0:
            raise _Refused("error: " + cap_help())
        return cap if max_spend is None else min(max_spend, cap)

    def require_measurable(cfg: Any, models: list[Optional[str]]) -> None:
        """Refuse unless every call's cost can be measured, so the spend cap can actually be enforced."""
        from metis.prices import PRICES, price_key

        if cfg.mode == "endpoint" and not all(models):
            raise _Refused("error: this project calls your own endpoint, whose cost Metis cannot measure, so "
                           "the MCP spend cap cannot be enforced. Ask the human to run it in a terminal.")
        table = {**PRICES, **(cfg.prices or {})}
        for m in models:
            m = m or cfg.model
            if not m or price_key(m) not in table:
                raise _Refused(f"error: no price is known for {m!r}, so its cost cannot be measured against the "
                               "MCP spend cap. The human can add it under `prices:` in agent.yaml, or run it "
                               "in a terminal.")

    def run_dir_for(run: str) -> Path:
        rec = opt_runs.get(run)
        if rec and rec.progress.get("run_dir"):
            return Path(rec.progress["run_dir"])
        runs = (root / "metis" / "runs").resolve()
        p = confine(str(runs / run) if not Path(run).is_absolute() and "/" not in run and "\\" not in run
                    else run)
        if p.parent != runs:
            raise _Refused(f"error: {run!r} is outside project run folders")
        return p

    def inside_root(p: Path) -> Path:
        r = Path(os.path.realpath(p))
        if r != root and root not in r.parents:
            raise _Refused(f"error: {p.name} resolves outside project")
        _refuse_secret(r.relative_to(root).parts)
        return r

    def project_inputs():  # noqa: ANN202  -> (AgentConfig, instruction path, cases path)
        """agent.yaml, the instruction and the cases, through the confined project-file resolver, and never
        a secret-like file name even inside metis/."""
        from metis.config import load_config
        from metis.projectfiles import cases_path, instruction_path

        inside_root(root / "metis" / "agent.yaml")
        cfg = load_config(root)
        inst = instruction_path(root, cfg.instruction_file)
        cases = cases_path(root)
        for p in (inst, cases):
            inside_root(p)
        return cfg, inst, cases

    def card_file(d: Path) -> Path | None:
        """card.md directly inside the (confined) run folder, else None."""
        rd = inside_root(d)
        c = Path(os.path.realpath(rd / "card.md"))
        if c.parent != rd:
            raise _Refused("error: card.md resolves outside its run folder")
        return c if c.is_file() else None

    # ---- cases, check, compare, card ---------------------------------------------------------------

    @mcp.tool()
    @guarded
    async def metis_cases_import(path: str, fmt: str, input_field: Optional[str] = None,
                                 answer_field: Optional[str] = None, correction_field: Optional[str] = None,
                                 id_field: Optional[str] = None, redact_field: Optional[list[str]] = None,
                                 sample: Optional[int] = None, seed: int = 0) -> str:
        """Turn a log or test file inside the project into DRAFT cases (nothing is final). `fmt` is one of
        jsonl, csv, langsmith, langfuse, openai, dspy, promptfoo; `input_field` is a dotted path to the input.
        The human must confirm each draft with `metis cases label` in their terminal."""
        from metis.importers import import_report, save_drafts
        from metis.runs import new_run_dir

        src = confine(path)
        if sample is not None and sample < 1:
            raise _Refused("error: sample must be at least 1")
        rep = import_report(src, fmt, input_field=input_field, answer_field=answer_field,
                            correction_field=correction_field, id_field=id_field,
                            redact_fields=redact_field or [], sample_n=sample, seed=seed)
        if not rep.drafts:
            raise UsageError(f"no usable rows in {path} ({rep.read} read, {rep.skipped} skipped); "
                             "check fmt and input_field")
        run_dir = new_run_dir(root, "cases")
        save_drafts(rep.drafts, run_dir / "drafts.jsonl")
        with_expected = sum(d.expected is not None for d in rep.drafts)
        lines = [f"Read {rep.read} rows, kept {len(rep.drafts)} drafts ({with_expected} with an expected "
                 "answer).", *[f"warning: {w}" for w in rep.warnings],
                 f"Saved to {run_dir / 'drafts.jsonl'}",
                 "Drafts are not cases yet: the human confirms or corrects each one by running "
                 "`metis cases label` in their terminal."]
        return "\n".join(lines)

    @mcp.tool()
    @guarded
    async def metis_check(k: int = 3, vs: Optional[str] = None, max_spend: Optional[float] = None) -> str:
        """Measure how reliable the agent is on the project's cases (k runs per case; `vs` also runs a
        stronger model). Spends on the human's own model key, so it needs the human's MCP spend cap
        (mcp_spend_cap_usd > 0) and models with a known price. `max_spend` is in USD for the whole call
        (main and vs together); the cap is a ceiling on it. Returns the card as markdown."""
        import metis.check as check_mod
        from metis.card import write_card_files

        if not 1 <= k <= MAX_K:
            raise _Refused(f"error: k must be between 1 and {MAX_K}")
        spend = effective_spend(max_spend)
        cfg, _, _ = project_inputs()
        require_measurable(cfg, [None] + ([vs] if vs else []))
        report = await check_mod.check(root, k=k, vs=vs, max_spend=spend, ci_trust=False, shared_budget=True)
        if report.run_dir is None:
            raise _Refused("error: the check produced no run folder")
        card = write_card_files(report, "check", report.run_dir)
        tail = "\nStopped at the spend or call limit: this card is incomplete." if report.incomplete else ""
        return f"{card['md']}\nSaved to {report.run_dir}{tail}"

    @mcp.tool()
    @guarded
    async def metis_compare(a_instruction: Optional[str] = None, b_instruction: Optional[str] = None,
                            a_model: Optional[str] = None, b_model: Optional[str] = None, k: int = 3,
                            max_spend: Optional[float] = None) -> str:
        """Compare two instruction files (paths inside the project) or two models on the same cases. Spends
        on the human's own model key, so it needs the human's MCP spend cap (mcp_spend_cap_usd > 0) and models
        with a known price. `max_spend` is in USD for the whole call (A and B together); the cap is a ceiling
        on it. Returns the card as markdown."""
        import metis.compare as compare_mod
        from metis.card import write_card_files

        a = compare_mod.Variant(confine(a_instruction) if a_instruction else None, a_model)
        b = compare_mod.Variant(confine(b_instruction) if b_instruction else None, b_model)
        if a == compare_mod.Variant() and b == compare_mod.Variant():
            raise _Refused("error: give a_instruction/b_instruction or a_model/b_model")
        if not 1 <= k <= MAX_K:
            raise _Refused(f"error: k must be between 1 and {MAX_K}")
        spend = effective_spend(max_spend)
        cfg, _, _ = project_inputs()
        require_measurable(cfg, [a_model, b_model])
        report = await compare_mod.compare(root, a, b, k, max_spend=spend, ci_trust=False, shared_budget=True)
        if report.run_dir is None:
            raise _Refused("error: the compare produced no run folder")
        card = write_card_files(report, "compare", report.run_dir)
        tail = "\nStopped at the spend or call limit: this card is incomplete." if report.incomplete else ""
        return f"{card['md']}\nSaved to {report.run_dir}{tail}"

    @mcp.tool()
    @guarded
    async def metis_card(run: str) -> str:
        """The card (markdown) of a finished run: a run id from metis_optimise_start, or a run folder name
        under metis/runs. Report its numbers verbatim."""
        card = card_file(run_dir_for(run))
        if card is None:
            raise _Refused(f"no card for {run!r} yet: the run is not finished, or it was never completed")
        return card.read_text(encoding="utf-8")

    # ---- paid optimise: estimate, then start -------------------------------------------------------

    def plan(generations: Optional[int], candidates: int, consistency: bool, redact: bool, vs: Optional[str],
             cheap: bool, seed: int) -> dict:
        from metis.projectfiles import read_text
        from metis.scoring import validate_scorer
        from metis.training import estimate_calls, estimate_usd, split_cases
        from metis.cases import load_cases
        from metis.optimise_files import PROOF_K
        from metis.trust import require_trust
        from metis.hosted import MAX_INSTRUCTION

        cfg, inst_path, cases_path = project_inputs()
        validate_scorer(cfg.scorer)
        if cfg.mode == "prompt" and not cfg.model:
            raise UsageError("model is required in prompt mode")
        baseline = read_text(inst_path)
        if len(baseline) > MAX_INSTRUCTION:
            raise UsageError(f"{cfg.instruction_file} is over {MAX_INSTRUCTION:,} characters; shorten it first")
        gens = generations or (8 if cfg.format == "fixed" else 6)
        if not 1 <= gens <= 10 or not 1 <= candidates <= 3:
            raise UsageError("generations must be 1-10 and candidates 1-3")
        cases = load_cases(cases_path)
        train, holdout, weak = split_cases(cases, seed)
        require_trust(root, cfg, ci_trust=False)
        agent_files = tuple(_sha(inside_root(f)) for f in trusted_files(root, cfg))
        cons_k = 2 if consistency else 1
        est = estimate_calls(gens, candidates, len(train), cons_k, len(holdout), vs=bool(vs))
        vs_calls = PROOF_K * len(holdout) if vs else 0
        usd = estimate_usd(cfg, est - vs_calls, baseline, cases)
        if usd is not None and vs:
            vs_usd = estimate_usd(cfg.model_copy(update={"model": vs, "mode": "prompt", "agent": None}),
                                  vs_calls, baseline, cases)
            usd = None if vs_usd is None else usd + vs_usd
        return {"generations": gens, "candidates": candidates, "consistency": consistency, "redact": redact,
                "vs": vs, "cheap": cheap, "seed": seed, "n_train": len(train), "n_holdout": len(holdout),
                "calls": est, "usd": usd, "weak": weak, "cons_k": cons_k,
                "files": (_sha(inst_path), _sha(cases_path), agent_files)}

    def binding_of(p: dict) -> tuple:
        return (p["generations"], p["candidates"], p["consistency"], p["redact"], p["vs"], p["cheap"],
                p["seed"], p["files"])

    def consent_problem(redact: bool) -> str | None:
        scope = UserConfig.load().optimise_consent(root)
        if scope is None or (scope == "redacted" and not redact):
            return ("the human has not yet agreed to what `metis optimise` sends for this project"
                    + (" with case inputs" if scope == "redacted" else "")
                    + ". This tool never grants consent: ask them to run `metis optimise` once in their "
                      "terminal, which shows the text and asks, then try again.")
        return None

    @mcp.tool()
    @guarded
    async def metis_optimise_estimate(generations: Optional[int] = None, candidates: int = 2,
                                      consistency: bool = False, redact: bool = False,
                                      vs: Optional[str] = None, cheap: bool = False, seed: int = 0) -> str:
        """Estimate a paid `metis optimise` run WITHOUT starting it: model calls, a rough dollar cost on the
        human's own key, what it uses from their ThinkerWave plan, and exactly what would be sent to the
        rewriter. Show all of this to the user and get an explicit yes before calling metis_optimise_start
        with the returned confirm_token."""
        p = plan(generations, candidates, consistency, redact, vs, cheap, seed)
        est_client = make_client()
        usage = await est_client.usage()
        ucfg = UserConfig.load()
        cap = ucfg.mcp_spend_cap_usd
        problems: list[str] = []
        if cap <= 0:
            problems.append(cap_help())
        elif p["usd"] is None:
            problems.append("the dollar cost cannot be estimated for this model, so it cannot be checked "
                            "against the spend cap; start will refuse.")
        elif p["usd"] > cap:
            problems.append(f"the estimate (${p['usd']:.2f}) exceeds the human's cap (${cap:.2f}); "
                            "start will refuse.")
        c = consent_problem(redact)
        if c:
            problems.append(c)
        tok = secrets.token_urlsafe(24)
        for t in [t for t, e in estimates.items() if e.expires < now() or e.used]:
            del estimates[t]
        estimates[tok] = _Estimate(tok, binding_of(p), now() + TOKEN_TTL_S, p["usd"])
        notes = [f"{p['n_train']} training cases, {p['n_holdout']} holdout cases (seed {seed})."]
        if p["weak"]:
            notes.append(p["weak"])
        return json.dumps({
            "estimated_calls": p["calls"],
            "estimated_usd": None if p["usd"] is None else round(p["usd"], 2),
            "estimate_note": "an upper bound on the human's own model key; rough",
            "generations": p["generations"], "candidates": p["candidates"],
            "usage_line": "ThinkerWave: " + usage_line(usage, 1),
            "consent_fields": consent_lines(redact, getattr(est_client, "base_url", None)),
            "notes": notes,
            "mcp_spend_cap_usd": cap,
            "blocked_until": problems,
            "confirm_token": tok,
            "expires_in_s": int(TOKEN_TTL_S),
            "next": "Show this to the user. Only after their explicit yes, call metis_optimise_start with "
                    "confirm_token. Nothing has been spent or sent yet.",
        })

    @mcp.tool()
    @guarded
    async def metis_optimise_start(confirm_token: str, generations: Optional[int] = None,
                                   candidates: Optional[int] = None, consistency: Optional[bool] = None,
                                   redact: Optional[bool] = None, vs: Optional[str] = None,
                                   cheap: Optional[bool] = None, seed: Optional[int] = None) -> str:
        """Start the paid optimise run in the background, ONLY after the user has seen the estimate and said
        yes. Pass the confirm_token from metis_optimise_estimate (single use, valid 10 minutes). Any other
        argument must match the estimate or be omitted. Returns a run id at once; poll metis_status."""
        from metis.optimise import optimise

        cap = UserConfig.load().mcp_spend_cap_usd
        if cap <= 0:
            raise _Refused("error: " + cap_help())
        est = estimates.get(confirm_token)
        if est is None:
            raise _Refused("error: no such estimate. Call metis_optimise_estimate, show it to the user, "
                           "and use the confirm_token it returns.")
        if est.used:
            raise _Refused("error: this confirm_token was already used; get a fresh estimate and a fresh yes.")
        if now() > est.expires:
            raise _Refused("error: the estimate expired (10 minutes). Get a fresh estimate and a fresh yes.")
        given = {"generations": generations, "candidates": candidates, "consistency": consistency,
                 "redact": redact, "vs": vs, "cheap": cheap, "seed": seed}
        g, c_, cons, red, vs_, ch, sd, files = est.binding
        bound = {"generations": g, "candidates": c_, "consistency": cons, "redact": red, "vs": vs_,
                 "cheap": ch, "seed": sd}
        if any(v is not None and v != bound[k] for k, v in given.items()):
            raise _Refused("error: the arguments are different from the estimate the user saw. "
                           "Call metis_optimise_estimate again with them.")
        p = plan(g, c_, cons, red, vs_, ch, sd)
        if binding_of(p) != est.binding:
            raise _Refused("error: the instruction, cases or agent.yaml (or code it references) changed since "
                           "the estimate. Call metis_optimise_estimate again.")
        if p["usd"] is not None and est.usd is not None and p["usd"] > est.usd + 0.005:
            raise _Refused("error: the cost is now higher than the estimate the user saw. "
                           "Call metis_optimise_estimate again.")
        if est.usd is None:
            raise _Refused("error: the dollar cost cannot be estimated for this model, so it cannot be "
                           "checked against mcp_spend_cap_usd. Ask the human to run `metis optimise` themselves.")
        if est.usd > cap:
            raise _Refused(f"error: the estimate (${est.usd:.2f}) exceeds the human's spend cap "
                           f"(mcp_spend_cap_usd = ${cap:.2f}). Only they can raise it, in {config_path()}.")
        problem = consent_problem(red)
        if problem:
            raise _Refused("error: " + problem)
        if any(r.state == "running" for r in opt_runs.values()):
            raise _Refused("error: an optimise run is already in progress; use metis_status.")
        est.used = True
        rec = _OptRun(run=secrets.token_hex(4))
        opt_runs[rec.run] = rec
        client = make_client()

        async def go() -> None:
            try:
                rep = await optimise(root, generations=g, candidates=c_, consistency=cons, redact=red,
                                     vs=vs_, cheap=ch, max_spend=cap, yes=False, seed=sd, client=client,
                                     confirm=lambda q: q.startswith("Start?"), out=lambda s: None, progress=rec.update)
                rec.summary = {"improved": rep.improved, "incomplete": rep.incomplete,
                               "calls": rep.calls, "spent_usd": round(rep.spent, 4),
                               "warnings": rep.warnings}
                rec.progress.update(run_dir=str(rep.run_dir), calls=rep.calls, spent=rep.spent)
                rec.state = "done"
            except asyncio.CancelledError:
                rec.state, rec.error = "failed", "cancelled"
                raise
            except Exception as exc:  # noqa: BLE001  report any failure through metis_status
                msg = exc.friendly() if isinstance(exc, HostedError) else f"{type(exc).__name__}: {exc}"
                rec.state, rec.error = "failed", scrub(msg)

        rec.task = asyncio.get_running_loop().create_task(go())
        return json.dumps({"run": rec.run, "state": "running",
                           "next": "Call metis_status with this run id every minute or so; it takes minutes."})

    @mcp.tool()
    @guarded
    async def metis_status(run: str) -> str:
        """Progress of an optimise run started here: generation, best fitness so far and spend; when done,
        the path of its card.md and a short summary. Read the card with metis_card."""
        rec = opt_runs.get(run)
        if rec is None:
            d = run_dir_for(run)
            card = card_file(d)
            return json.dumps({"state": "done" if card else "unknown", "run_dir": str(d),
                               "card_md": str(card) if card else None})
        out: dict[str, Any] = {"run": rec.run, "state": rec.state, "generation": rec.progress.get("generation"),
                               "of": rec.progress.get("of"), "best_fitness": rec.progress.get("best_fitness"),
                               "calls": rec.progress.get("calls"), "spent_usd": rec.progress.get("spent")}
        if rec.state == "done":
            d = Path(rec.progress["run_dir"])
            card = card_file(d)
            out.update(card_md=str(card) if card else None, summary=rec.summary,
                       next="Read the card with metis_card and report its numbers verbatim. The instruction "
                            "is unchanged: only the human running `metis accept` applies the proposal.")
        elif rec.state == "failed":
            out["error"] = rec.error
        return json.dumps(out)

    return mcp


def main() -> None:
    build_server().run()


if __name__ == "__main__":  # pragma: no cover
    main()
