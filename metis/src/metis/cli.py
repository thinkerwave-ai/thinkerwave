"""The `metis` command line. Subcommands are registered in `_SUBCOMMANDS`; each adds its parser and handler."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import ValidationError

from metis.cases import CaseFileError
from metis.errors import UsageError
from metis.trust import TrustRequired

# 0 ok; 1 only the CI gate (`compare --ci`); 2 usage, declined, unavailable or missing evidence;
# 3 stopped at a spend or call limit (resumable); 4 an internal error (a bug: please report it).
EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_BUDGET, EXIT_INTERNAL = 0, 1, 2, 3, 4

# Only these mean "fix your project or command line". Anything else is a bug and propagates.
_USAGE_ERRORS = (UsageError, CaseFileError, ValidationError, yaml.YAMLError, FileNotFoundError,
                 NotADirectoryError, IsADirectoryError, PermissionError)


def _fail(exc: Exception) -> int:
    print(f"error: {exc}", file=sys.stderr)  # TrustRequired's message already names `metis trust`
    return EXIT_USAGE


def _at_least_one(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _add_concurrency(p: argparse.ArgumentParser) -> None:
    p.add_argument("--concurrency", type=_at_least_one, default=10, metavar="N",
                   help="model calls at once (default 10); lower it if your provider rate-limits you")


def _add_check(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("check", help="measure how reliable the agent is on your cases")
    p.add_argument("--k", type=int, default=None, help="runs per case (default 3)")
    p.add_argument("--cases", metavar="FILE", help="case file in metis/ (default cases.jsonl), e.g. ci_cases.jsonl")
    p.add_argument("--resume", metavar="RUN", help="continue a stopped check run (a folder name in metis/runs/)")
    p.add_argument("--vs", metavar="MODEL", help="also run a stronger model on the same cases")
    p.add_argument("--max-spend", type=float, metavar="USD",
                   help="spend cap in USD, applied separately to the main run and to the --vs run")
    p.add_argument("--max-calls", type=int, metavar="N")
    _add_concurrency(p)
    p.add_argument("--project", default=".", metavar="DIR")
    p.add_argument("--trust", action="store_true",
                   help="run the project's own Python code without a saved approval (for CI)")
    p.set_defaults(func=_run_check)


def _run_check(args: argparse.Namespace) -> int:
    from metis.card import write_card_files
    from metis.check import check

    try:
        k, vs, cases = _resumed(args, "check", ("k", "vs", "cases_file"))
        if k < 1:
            raise UsageError("--k must be at least 1")
        report = asyncio.run(check(Path(args.project), k=k, vs=vs, max_spend=args.max_spend,
                                   max_calls=args.max_calls, concurrency=args.concurrency, ci_trust=args.trust, cases_file=cases,
                                   resume=args.resume))
    except (TrustRequired, *_USAGE_ERRORS) as exc:
        return _fail(exc)
    run_dir = report.run_dir
    assert run_dir is not None
    card = write_card_files(report, "check", run_dir)
    print(card["md"])
    print(f"Saved to {run_dir}")
    _print_resume(args, "check", run_dir, report.incomplete or bool(report.errors))
    print('Run "metis optimise" to raise this.')
    return EXIT_BUDGET if report.incomplete else EXIT_OK


def _resumed(args: argparse.Namespace, kind: str, fields: tuple[str, ...]) -> tuple:
    """k (and the other recorded inputs) for a run: from the command line, else from the resumed run, else
    the defaults. A value given on the command line that differs from the run is refused later."""
    from metis.runs import read_inputs, resolve_run

    rec: dict = {}
    if args.resume:
        rec = read_inputs(resolve_run(Path(args.project), args.resume, kind))
    given = {"k": args.k, "vs": getattr(args, "vs", None), "cases_file": args.cases}
    defaults = {"k": 3, "vs": None, "cases_file": None}
    return tuple(given[f] if given[f] is not None else rec.get(f, defaults[f]) for f in fields)


def _print_resume(args: argparse.Namespace, kind: str, run_dir: Path, partial: bool) -> None:
    if not partial:
        return
    cmd = f"metis {kind} --resume {run_dir.name}"
    if str(args.project) != ".":
        cmd += f" --project {args.project}"
    print(f"Partial run. Resume with: {cmd}")


def _add_compare(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("compare", help="compare two instructions or two models on the same cases")
    p.add_argument("--a-instruction", type=Path, metavar="FILE")
    p.add_argument("--b-instruction", type=Path, metavar="FILE")
    p.add_argument("--a-model", metavar="MODEL")
    p.add_argument("--b-model", metavar="MODEL")
    p.add_argument("--k", type=int, default=None, help="runs per case (default 3)")
    p.add_argument("--cases", metavar="FILE", help="case file in metis/ (default cases.jsonl), e.g. ci_cases.jsonl")
    p.add_argument("--resume", metavar="RUN", help="continue a stopped compare run (a folder name in metis/runs/)")
    p.add_argument("--ci", action="store_true",
                   help="exit 1 if wrong answers rise and McNemar p < 0.05")
    p.add_argument("--junit", type=Path, metavar="PATH", help="write JUnit XML here")
    p.add_argument("--max-spend", type=float, metavar="USD", help="spend cap in USD for each variant")
    p.add_argument("--max-calls", type=int, metavar="N", help="call cap for each variant")
    _add_concurrency(p)
    p.add_argument("--project", default=".", metavar="DIR")
    p.add_argument("--trust", action="store_true",
                   help="run the project's own Python code without a saved approval (for CI)")
    p.set_defaults(func=_run_compare)


def _run_compare(args: argparse.Namespace) -> int:
    from metis.card import write_card_files
    from metis.compare import Variant, compare
    from metis.junit import write_junit

    a = Variant(args.a_instruction, args.a_model)
    b = Variant(args.b_instruction, args.b_model)
    try:
        if a == Variant() and b == Variant():
            raise UsageError("give --a-instruction/--b-instruction or --a-model/--b-model")
        k, cases = _resumed(args, "compare", ("k", "cases_file"))
        report = asyncio.run(compare(Path(args.project), a, b, k, max_spend=args.max_spend,
                                     max_calls=args.max_calls, concurrency=args.concurrency, ci_trust=args.trust, cases_file=cases,
                                     resume=args.resume))
    except (TrustRequired, *_USAGE_ERRORS) as exc:
        return _fail(exc)
    run_dir = report.run_dir
    assert run_dir is not None
    card = write_card_files(report, "compare", run_dir)
    print(card["md"])
    print(f"Saved to {run_dir}")
    if report.incomplete or report.errors:
        resume = f"metis compare --resume {run_dir.name}"
        for flag, v in (("--a-instruction", args.a_instruction), ("--b-instruction", args.b_instruction),
                        ("--a-model", args.a_model), ("--b-model", args.b_model)):
            if v is not None:
                resume += f" {flag} {v}"
        if str(args.project) != ".":
            resume += f" --project {args.project}"
        print(f"Partial run. Resume with: {resume}")
    if args.junit:
        write_junit(report, args.junit)
        print(f"JUnit written to {args.junit}")
    if report.incomplete:
        return EXIT_BUDGET
    if args.ci:
        if report.dropped or report.n_cases == 0:
            print(f"compare incomplete: {len(report.dropped)} cases had failed or missing runs; "
                  "fix the provider errors and rerun", file=sys.stderr)
            return EXIT_USAGE
        if report.ci_fail:
            print("FAIL: wrong answers rose and the rise is significant (McNemar p < 0.05).", file=sys.stderr)
            return EXIT_GATE
        if report.wrong_rise:
            print("warning: wrong answers rose, but not significantly; passing.", file=sys.stderr)
    return EXIT_OK


def _add_trust(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("trust", help="approve the Python code this project runs, or its remote endpoint")
    p.add_argument("--yes", action="store_true", help="approve without asking")
    p.add_argument("--project", default=".", metavar="DIR")
    p.set_defaults(func=_run_trust)


def _run_trust(args: argparse.Namespace) -> int:
    from metis.config import load_config
    from metis.trust import approve_trust, needs_trust, python_refs, remote_endpoint, trusted_files

    project = Path(args.project)
    try:
        cfg = load_config(project)
        if not needs_trust(cfg):
            print("Nothing to approve: this project runs none of your own Python code and calls no remote "
                  "endpoint.")
            return EXIT_OK
        url = remote_endpoint(cfg)
        if url:
            print(f"Metis will send your cases and instruction to this remote endpoint: {url}")
        if python_refs(cfg):
            print("Metis will run this Python code on your machine.")
        print("Approving these files:")
        for f in trusted_files(project, cfg):
            print(f"  {f}")
        print("Changing any of them (including the endpoint URL in agent.yaml) withdraws the approval. "
              "Modules they import are not covered.")
        if not args.yes:
            try:
                answer = input("Approve? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Not approved.")
                return EXIT_USAGE
        approve_trust(project)
    except _USAGE_ERRORS as exc:
        return _fail(exc)
    print("Approved.")
    return EXIT_OK


def _add_cases(sub: argparse._SubParsersAction) -> None:
    from metis.importers import FORMATS

    p = sub.add_parser("cases", help="build a case file from your logs: import, sample, label")
    csub = p.add_subparsers(dest="cases_command", required=True)

    i = csub.add_parser("import", help="turn a log or test file into draft cases (nothing is final yet)")
    i.add_argument("path", type=Path)
    i.add_argument("--format", required=True, choices=FORMATS, dest="fmt")
    i.add_argument("--input-field", metavar="PATH", help="dotted path to the input, e.g. input.messages.-1.content")
    i.add_argument("--answer-field", metavar="PATH", help="the agent's answer in the log")
    i.add_argument("--correction-field", metavar="PATH", help="a human correction; becomes the expected answer")
    i.add_argument("--id-field", metavar="PATH")
    i.add_argument("--redact-field", action="append", default=[], metavar="NAME",
                   help="replace this field's values with [redacted] (input, answer, correction, or a "
                        "source field name you passed); repeatable")
    i.add_argument("--sample", type=int, metavar="N", help="keep N cases, spread across the agent's answers")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--project", default=".", metavar="DIR")
    i.set_defaults(func=_run_cases_import)

    lab = csub.add_parser("label", help="label drafts in a local browser page (127.0.0.1 only)")
    lab.add_argument("--drafts", type=Path, metavar="PATH", help="default: the newest imported drafts")
    lab.add_argument("--draft-with", metavar="MODEL", help="suggest an answer per case; you confirm each one")
    lab.add_argument("--max-spend", type=float, metavar="USD", help="spend cap for --draft-with; checked after each call, so it can be exceeded by one call")
    g = lab.add_mutually_exclusive_group()
    g.add_argument("--append", action="store_true", help="add to an existing cases.jsonl (existing ids win)")
    g.add_argument("--force", action="store_true", help="replace an existing cases.jsonl")
    lab.add_argument("--no-browser", action="store_true", help="print the URL but do not open a browser")
    lab.add_argument("--project", default=".", metavar="DIR")
    lab.set_defaults(func=_run_cases_label)


def _run_cases_import(args: argparse.Namespace) -> int:
    from metis.importers import import_report, save_drafts
    from metis.runs import new_run_dir

    if args.sample is not None and args.sample < 1:
        return _fail(UsageError("--sample must be at least 1"))
    try:
        rep = import_report(args.path, args.fmt, input_field=args.input_field, answer_field=args.answer_field,
                            correction_field=args.correction_field, id_field=args.id_field,
                            redact_fields=args.redact_field, sample_n=args.sample, seed=args.seed)
        if not rep.drafts:
            raise UsageError(f"no usable rows in {args.path} ({rep.read} read, {rep.skipped} skipped); "
                             "check --format and --input-field")
        run_dir = new_run_dir(Path(args.project), "cases")
        save_drafts(rep.drafts, run_dir / "drafts.jsonl")
    except _USAGE_ERRORS as exc:
        return _fail(exc)
    with_expected = sum(d.expected is not None for d in rep.drafts)
    print(f"Read {rep.read} rows, kept {len(rep.drafts)} drafts ({with_expected} with an expected answer).")
    for w in rep.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"Saved to {run_dir / 'drafts.jsonl'}")
    print('Run "metis cases label" to confirm or correct each one.')
    return EXIT_OK


def _latest_drafts(project: Path) -> Path:
    found = sorted((project / "metis" / "runs").glob("*-cases*/drafts.jsonl"), key=lambda p: p.parent.name)
    if not found:
        raise UsageError('no drafts found: run "metis cases import" first, or pass --drafts PATH')
    return found[-1]


def _run_cases_label(args: argparse.Namespace) -> int:
    import webbrowser

    from metis import labeler
    from metis.config import load_config
    from metis.importers import load_drafts

    project = Path(args.project)
    out = project / "metis" / "cases.jsonl"
    existing = "append" if args.append else "force" if args.force else "refuse"
    try:
        drafts_path = args.drafts or _latest_drafts(project)
        drafts = load_drafts(drafts_path)
        if not drafts:
            raise UsageError("the drafts file is empty")
        if args.max_spend is not None and not args.draft_with:
            raise UsageError("--max-spend only applies with --draft-with")
        if existing == "refuse" and out.exists():
            raise UsageError(f"{out} already exists; use --append to add to it or --force to replace it")
        if args.draft_with:
            try:
                cfg = load_config(project)
                task, prices = cfg.task, cfg.prices
            except _USAGE_ERRORS:
                task, prices = "", None
            print(f"Asking {args.draft_with} for a suggested answer per case (you confirm each one)...")
            rep = asyncio.run(labeler.suggest_answers(drafts, args.draft_with, max_spend=args.max_spend,
                                                      task=task, prices=prices))
            msg = f"{rep.suggested} suggestions, {rep.errors} cases without one"
            if args.max_spend is not None:
                msg += f", ${rep.spent:.4f} spent"
            print(msg + (f"; stopped: {rep.stopped}" if rep.stopped else ""))
            if rep.first_error:
                print(f"first provider error: {rep.first_error}")
        handle = labeler.start_labeler(drafts, out, existing=existing,
                                       decisions_path=drafts_path.parent / "decisions.jsonl")
    except _USAGE_ERRORS as exc:
        return _fail(exc)
    print(f"Labelling page (this machine only): {handle.url}")
    print("Keys: 1 confirm, 2 type an answer, s skip, Enter next, f finish and save. Ctrl-C quits without saving.")
    if not args.no_browser:
        try:
            webbrowser.open(handle.url)
        except Exception:  # noqa: BLE001  the URL is printed, so a missing browser is not an error
            pass
    try:
        while not handle.wait(0.5):
            pass
    except KeyboardInterrupt:
        handle.shutdown()
        print("\nInterrupted: cases.jsonl was not written. Your decisions so far are kept; resume with:\n"
              f"  metis cases label --drafts {drafts_path} --project {project}", file=sys.stderr)
        return 130
    result = handle.result or {}
    handle.shutdown()
    if existing == "append":
        print(f"Saved {result.get('added', 0)} new, kept {result.get('kept_existing_duplicates', 0)} existing "
              f"(duplicates kept existing) in {result.get('path', out)}; {result.get('saved', 0)} cases in total")
    else:
        print(f"Saved {result.get('saved', 0)} cases to {result.get('path', out)}")
    return EXIT_OK


def _add_init(sub: argparse._SubParsersAction) -> None:
    from metis.importers import FORMATS

    p = sub.add_parser("init", help="create metis/agent.yaml, instruction.md and cases.jsonl")
    p.add_argument("--from-dataset", type=Path, metavar="PATH", help="build cases from a log or test file")
    p.add_argument("--format", choices=FORMATS, dest="fmt", help="format of --from-dataset")
    p.add_argument("--input-field", metavar="PATH")
    p.add_argument("--answer-field", metavar="PATH")
    p.add_argument("--correction-field", metavar="PATH")
    p.add_argument("--id-field", metavar="PATH")
    p.add_argument("--redact-field", action="append", default=[], metavar="NAME")
    p.add_argument("--force", action="store_true", help="overwrite existing files, including cases.jsonl and instruction.md")
    p.add_argument("--project", default=".", metavar="DIR")
    p.set_defaults(func=_run_init)


def _run_init(args: argparse.Namespace) -> int:
    from metis.init import init_project

    try:
        res = init_project(Path(args.project), from_dataset=args.from_dataset, fmt=args.fmt,
                           input_field=args.input_field, answer_field=args.answer_field,
                           correction_field=args.correction_field, id_field=args.id_field,
                           redact_fields=args.redact_field, force=args.force)
    except _USAGE_ERRORS as exc:
        return _fail(exc)
    for f in res.files:
        print(f"wrote {f}")
    if args.from_dataset:
        print(f"{res.cases_written} cases with an expected answer saved.")
        if res.drafts_path:
            print(f"Other rows are drafts in {res.drafts_path}; run \"metis cases label\" to confirm them.")
    print("Next: replace the task line in metis/agent.yaml, then write metis/instruction.md.")
    return EXIT_OK


def _add_optimise(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("optimise", aliases=["optimize"],
                       help="improve the instruction with the hosted rewriter and prove it on held-out cases")
    p.add_argument("--generations", type=int, metavar="N", help="default 6 (8 for format: fixed)")
    p.add_argument("--candidates", type=int, default=2, metavar="N", help="rewrites tried per generation (default 2)")
    p.add_argument("--consistency", action="store_true",
                   help="run each training case twice; right only if both runs are right (experimental)")
    p.add_argument("--ensemble", type=int, default=1, choices=(1, 2, 3),
                   help="optimise N times independently for agree-or-escalate (plan feature)")
    p.add_argument("--redact", action="store_true", help="send no case inputs to the rewriter (weaker)")
    p.add_argument("--vs", metavar="MODEL", help="also run a stronger model with the current instruction")
    p.add_argument("--cheap", action="store_true", help="ask the rewriter to keep token use down")
    p.add_argument("--max-spend", type=float, metavar="USD", help="spend cap across the whole run")
    p.add_argument("--max-calls", type=int, metavar="N", help="model call cap across the whole run")
    _add_concurrency(p)
    p.add_argument("--seed", type=int, default=0, help="split seed (default 0)")
    p.add_argument("--yes", action="store_true", help="do not ask before sending or starting")
    p.add_argument("--project", default=".", metavar="DIR")
    p.add_argument("--trust", action="store_true",
                   help="run the project's own Python code without a saved approval (for CI)")
    p.set_defaults(func=_run_optimise)


def _run_optimise(args: argparse.Namespace) -> int:
    from metis.hosted import HostedError
    from metis.optimise import optimise
    from metis.runner import BudgetStop

    try:
        report = asyncio.run(optimise(
            Path(args.project), generations=args.generations, candidates=args.candidates,
            consistency=args.consistency, ensemble=args.ensemble, redact=args.redact, vs=args.vs,
            cheap=args.cheap, max_spend=args.max_spend, max_calls=args.max_calls, concurrency=args.concurrency, yes=args.yes, seed=args.seed,
            ci_trust=args.trust))
    except HostedError as exc:
        print(f"error: {exc.friendly()}", file=sys.stderr)
        return EXIT_USAGE
    except BudgetStop as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BUDGET
    except (TrustRequired, *_USAGE_ERRORS) as exc:
        return _fail(exc)
    print((report.run_dir / "card.md").read_text(encoding="utf-8"))
    print(f"Saved to {report.run_dir}")
    print("Review the change with `metis accept`.")
    return EXIT_BUDGET if report.incomplete else EXIT_OK


def _add_accept(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("accept", help="review an optimise proposal as a diff and make it the instruction")
    p.add_argument("run", nargs="?", metavar="RUN", help="run folder (default: the latest optimise run)")
    p.add_argument("--yes", action="store_true", help="accept without asking")
    p.add_argument("--project", default=".", metavar="DIR")
    p.set_defaults(func=_run_accept)


def _run_accept(args: argparse.Namespace) -> int:
    from metis.accept import accept

    try:
        accept(Path(args.project), args.run, yes=args.yes)
    except _USAGE_ERRORS as exc:
        return _fail(exc)
    return EXIT_OK


def _add_login(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("login", help="save your Metis API key (needed only for metis optimise)")
    p.add_argument("--key-stdin", action="store_true", help="read the key from standard input")
    p.set_defaults(func=_run_login)


def _run_login(args: argparse.Namespace) -> int:
    import getpass

    from metis.hosted import HostedClient, HostedError
    from metis.userconfig import UserConfig

    try:
        key = sys.stdin.readline().strip() if args.key_stdin else getpass.getpass("Metis API key: ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    if not key:
        print("error: no key given", file=sys.stderr)
        return EXIT_USAGE
    try:
        usage = asyncio.run(HostedClient(api_key=key).usage())
    except HostedError as exc:
        if exc.status == 401:
            print("error: that key was not accepted; nothing was saved.", file=sys.stderr)
            return EXIT_USAGE
        usage = None
        print(f"warning: could not check the key ({exc.friendly()}); saving it anyway.", file=sys.stderr)
    cfg = UserConfig.load()
    cfg.api_key = key
    cfg.save()
    print("Key saved to your user config (readable only by you).")
    if usage is not None:
        print(f"Plan: {usage.get('plan', 'unknown')}; included optimise runs left: "
              f"{usage.get('included_runs_left', 'unknown')}")
    return EXIT_OK


_SUBCOMMANDS: list[Callable[[argparse._SubParsersAction], None]] = [
    _add_init, _add_check, _add_compare, _add_trust, _add_cases, _add_optimise, _add_accept, _add_login]


def build_parser() -> argparse.ArgumentParser:
    from metis import __version__

    parser = argparse.ArgumentParser(prog="metis", description="Metis by ThinkerWave")
    parser.add_argument("--version", action="version", version=f"metis {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for add in _SUBCOMMANDS:
        add(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    try:
        return args.func(args)
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001  never let a bug look like a gate failure (exit 1)
        print(f"internal error: {type(exc).__name__}. This is a bug in Metis; please report it with the "
              "command you ran.", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
