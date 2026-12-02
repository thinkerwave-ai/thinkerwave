"""The docs and examples must match the program: commands exist, wording rules hold, paper numbers are exact."""

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from metis import __version__, cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted((ROOT / "docs").glob("*.md"))
EXPLAINER = ROOT / "docs" / "deterministic-vs-consistent.md"
ALL_MD = [ROOT / "README.md", ROOT / "npm" / "README.md", *DOCS, *sorted((ROOT / "examples").glob("*/README.md"))]


def _subcommands() -> set[str]:
    parser = cli.build_parser()
    action = next(a for a in parser._actions if a.dest == "command")
    return set(action.choices)


def _fenced_lines(text: str) -> list[str]:
    out, inside = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
        elif inside:
            out.append(line.strip())
    return out


def test_quickstart_commands_are_cli_subcommands():
    subs = _subcommands()
    found = set()
    for doc in (ROOT / "docs" / "quickstart.md", ROOT / "docs" / "endpoint-mode.md", ROOT / "README.md"):
        for line in _fenced_lines(doc.read_text(encoding="utf-8")):
            m = re.match(r"(?:npx thinkerwave-metis|metis)\s+([a-z][a-z-]*)", line)
            if m:
                found.add(m.group(1))
                assert m.group(1) in subs, f"{doc.name}: `{line}` is not a metis subcommand"
    assert {"init", "check", "compare", "optimise", "accept", "trust", "cases"} <= found


def test_quickstart_cases_subcommands_exist():
    parser = cli.build_parser()
    cases = next(a for a in parser._actions if a.dest == "command").choices["cases"]
    csubs = set(next(a for a in cases._actions if a.dest == "cases_command").choices)
    for line in _fenced_lines((ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")):
        m = re.match(r"metis cases\s+([a-z]+)", line)
        if m:
            assert m.group(1) in csubs


def test_documented_flags_exist():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "command").choices
    for line in _fenced_lines((ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")):
        m = re.match(r"metis ([a-z]+)((?: \S+)*)", line)
        if not m or m.group(1) == "cases":
            continue
        known = {o for a in sub[m.group(1)]._actions for o in a.option_strings}
        for flag in re.findall(r"(?<!\S)(--[a-z][a-z-]*)", m.group(2)):
            assert flag in known, f"`{line}` uses {flag}, which `metis {m.group(1)}` does not have"


def _strip_link_targets(text: str) -> str:
    return re.sub(r"\]\([^)]*\)", "](#)", text)


@pytest.mark.parametrize("path", ALL_MD, ids=lambda p: str(p.relative_to(ROOT)))
def test_only_the_explainer_uses_the_d_word(path):
    text = _strip_link_targets(path.read_text(encoding="utf-8"))
    if path == EXPLAINER:
        assert "determinis" in text.lower()  # the explainer is where the word belongs
    else:
        assert "determinis" not in text.lower()


def test_no_user_facing_source_uses_the_d_word():
    for p in (ROOT / "src" / "metis").rglob("*"):
        if p.is_file() and p.suffix in (".py", ".html"):
            assert "determinis" not in p.read_text(encoding="utf-8").lower(), p.name


def test_explainer_has_the_line():
    text = EXPLAINER.read_text(encoding="utf-8")
    assert "You can't make an LLM deterministic. You can make it right, repeatable, and honest when it isn't sure." in text


def test_readme_headline_and_tagline():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Fewer wrong answers from a cheap model's agent, from a few dozen labelled cases." in text
    assert "reliable enough" not in text and "Same answer on every run" not in text


def test_docs_name_the_paper_draft():
    for path in (ROOT / "examples" / "telelogs" / "README.md", ROOT / "examples" / "contractnli" / "README.md"):
        assert "from the metis paper (december 2026)" in path.read_text(encoding="utf-8").lower()


TELELOGS = {
    "baseline": dict(right=199, wrong=80, escalated=81, net=119, precision=0.713, usd_per_1k=1.50),
    "metis": dict(right=287, wrong=27, escalated=46, net=260, precision=0.914, usd_per_1k=1.99),
    "opus_5_5_baseline": dict(right=309, wrong=51, net=258, precision=0.858, usd_per_1k=26.09),
    "fable_5_2_baseline": dict(right=331, wrong=12, net=319, precision=0.965, usd_per_1k=86.55),
}
CONTRACTNLI = {
    "baseline": dict(right=268, wrong=92, net=176, precision=0.744, usd_per_1k=1.21),
    "metis": dict(right=301, wrong=59, net=242, precision=0.836, usd_per_1k=1.58),
    "opus_5_5_baseline": dict(right=291, wrong=68, net=223, precision=0.811, usd_per_1k=35.59),
    "fable_5_2_baseline": dict(right=304, wrong=56, net=248, precision=0.844, usd_per_1k=72.51),
}


@pytest.mark.parametrize("name,want", [("telelogs", TELELOGS), ("contractnli", CONTRACTNLI)])
def test_example_expected_numbers_equal_the_paper(name, want):
    data = json.loads((ROOT / "examples" / name / "expected.json").read_text(encoding="utf-8"))
    assert data["source"] == "from the Metis paper (December 2026), optimisation run 1 of 3"
    assert data["held_out_cases"] == 360
    got = {k: {f: v for f, v in row.items() if f != "model"} for k, row in data["results"].items()}
    assert got == want
    for row in got.values():  # the numbers agree with each other
        assert row["net"] == row["right"] - row["wrong"]
        assert row["precision"] == pytest.approx(row["right"] / (row["right"] + row["wrong"]), abs=0.0006)


@pytest.mark.parametrize("name", ["telelogs", "contractnli"])
def test_example_ships_no_dataset_rows(name):
    ex = ROOT / "examples" / name
    assert not list(ex.rglob("cases*.jsonl"))
    for f in ("README.md", "fetch.py", "expected.json", "metis/agent.yaml", "metis/instruction.md"):
        assert (ex / f).is_file(), f
    yaml_text = (ex / "metis" / "agent.yaml").read_text(encoding="utf-8")
    from metis.config import AgentConfig
    import yaml
    AgentConfig.model_validate(yaml.safe_load(yaml_text))


def _load_fetch(name):
    spec = importlib.util.spec_from_file_location(f"fetch_{name}", ROOT / "examples" / name / "fetch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_contractnli_fetch_converts_the_documented_shape():
    fetch = _load_fetch("contractnli")
    data = {"documents": [{"id": 1, "text": "The parties agree.", "annotation_sets": [{"annotations": {
        "nda-1": {"choice": "Entailment", "spans": [0]}, "nda-2": {"choice": "NotMentioned", "spans": []}}}]}],
        "labels": {"nda-1": {"hypothesis": "H one"}, "nda-2": {"hypothesis": "H two"}}}
    cases = fetch.build_cases(data, 10, 0)
    assert {c["id"]: c["expected"] for c in cases} == {"1-nda-1": "Entailment", "1-nda-2": "NotMentioned"}
    assert all("The parties agree." in c["input"] for c in cases)


def test_telelogs_fetch_finds_fields_or_says_why():
    fetch = _load_fetch("telelogs")
    cases = fetch.build_cases([{"id": 7, "question": "q?", "answer": "C7"}])
    assert cases == [{"id": "7", "input": "q?", "expected": "C7"}]
    with pytest.raises(ValueError, match="fields are"):
        fetch.build_cases([{"foo": "x", "bar": "y"}])


def test_version_flag():
    out = subprocess.run([sys.executable, "-m", "metis.cli", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == f"metis {__version__}"


def test_packaging_metadata():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["license"] == "Apache-2.0" and proj["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in proj.get("classifiers", []))
    assert (ROOT / "LICENSE").is_file()
    assert json.loads((ROOT / "npm" / "package.json").read_text())["version"] == proj["version"]


def _readme_table(path: Path) -> dict[str, dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    names = {"right": "right", "wrong": "wrong", "escalated": "escalated", "net": "net",
             "precision": "precision", "$ per 1k cases": "usd_per_1k"}
    out = {}
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        label = cells[0]
        key = ("metis" if "Metis instruction" in label else "opus_5_5_baseline" if "Opus" in label
               else "fable_5_2_baseline" if "Fable" in label else "baseline")
        row = {}
        for col, val in zip(header[1:], cells[1:]):
            if val != "n/a":
                row[names[col]] = float(val) if "." in val else int(val)
        out[key] = row
    return out


@pytest.mark.parametrize("name", ["telelogs", "contractnli"])
def test_example_readme_table_equals_expected_json(name):
    ex = ROOT / "examples" / name
    want = json.loads((ex / "expected.json").read_text(encoding="utf-8"))["results"]
    want = {k: {f: v for f, v in row.items() if f != "model"} for k, row in want.items()}
    assert _readme_table(ex / "README.md") == want


def test_explainer_and_readme_numbers_match_expected_json():
    tele = json.loads((ROOT / "examples" / "telelogs" / "expected.json").read_text())["results"]
    text = " ".join(EXPLAINER.read_text(encoding="utf-8").split())
    b, m = tele["baseline"], tele["metis"]
    assert f"{b['right']} right, {b['wrong']} wrong and {b['escalated']} escalated" in text
    assert f"{m['right']} right, {m['wrong']} wrong and {m['escalated']} escalated" in text
    assert "fell by two thirds" in text and round((b["wrong"] - m["wrong"]) / b["wrong"], 1) == 0.7
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    ratio = round(tele["opus_5_5_baseline"]["usd_per_1k"] / m["usd_per_1k"])
    assert f"1/{ratio} of the cost" in readme
    assert "not significantly different from Claude Opus 5.5" in readme
    assert "matched a frontier" not in readme and "half the wrong answers" not in readme


def test_telelogs_fetch_drops_the_token_on_a_cross_host_redirect():
    import urllib.request
    fetch = _load_fetch("telelogs")
    handler = fetch._SameHostRedirect()
    req = urllib.request.Request("https://huggingface.co/datasets/x", headers={"Authorization": "Bearer t"})
    other = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn.example.net/file")
    assert other is not None and other.get_header("Authorization") is None
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other")
    assert same.get_header("Authorization") == "Bearer t"


def test_readme_works_on_pypi():
    """PyPI renders README.md alone: relative links are dead there, and npx is not published."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.findall(r"\]\((?!https?://)[^)]+\)", text)
    assert "npx" not in text and "metis-mcp" in text


def test_plain_install_includes_the_mcp_server():
    """0.1.0 and 0.1.1 shipped a metis-mcp command that crashed because mcp was only an extra."""
    deps = re.search(r"^dependencies = \[(.*)\]$", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert deps and '"mcp>=' in deps.group(1)
