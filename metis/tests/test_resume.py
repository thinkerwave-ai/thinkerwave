"""I6: `--resume RUN` continues a stopped check/compare run and refuses a changed project."""

import json

from metis import runner
from metis.cli import main
from metis.providers import ModelReply

TASK = "task: classify support tickets into a priority\nmodel: cheap\n"


def make_project(tmp_path, n=5):
    m = tmp_path / "proj" / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(TASK)
    (m / "instruction.md").write_text("Be careful.")
    (m / "cases.jsonl").write_text("".join(json.dumps({"id": f"c{i}", "input": f"in{i} x", "expected": "A"}) + "\n"
                                           for i in range(n)))
    return m.parent


def install(monkeypatch):
    calls = []

    async def fake(model, system, user, max_tokens):
        calls.append((model, system, user.split()[0]))
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", 10, 2, model)
    monkeypatch.setattr(runner, "call_model", fake)
    return calls


def _run(capsys, argv):
    code = main(argv)
    return code, capsys.readouterr()


def test_check_resume_finishes_only_what_is_missing(tmp_path, monkeypatch, capsys):
    calls = install(monkeypatch)
    proj = make_project(tmp_path)
    code, out = _run(capsys, ["check", "--k", "2", "--max-calls", "4", "--project", str(proj)])
    assert code == 3 and len(calls) == 4
    run = next((proj / "metis" / "runs").glob("*-check"))
    assert f"Resume with: metis check --resume {run.name} --project {proj}" in out.out
    assert (run / "inputs.json").exists()
    code, out = _run(capsys, ["check", "--resume", run.name, "--project", str(proj)])  # k comes from the run
    assert code == 0 and len(calls) == 10
    assert len(list((proj / "metis" / "runs").glob("*-check*"))) == 1
    assert json.loads((run / "card.json").read_text())["right"] == 10


def test_check_resume_refuses_changed_inputs(tmp_path, monkeypatch, capsys):
    calls = install(monkeypatch)
    proj = make_project(tmp_path)
    _run(capsys, ["check", "--k", "2", "--max-calls", "4", "--project", str(proj)])
    run = next((proj / "metis" / "runs").glob("*-check")).name
    (proj / "metis" / "instruction.md").write_text("Changed.")
    code, out = _run(capsys, ["check", "--resume", run, "--project", str(proj)])
    assert code == 2 and "instruction" in out.err and len(calls) == 4
    (proj / "metis" / "instruction.md").write_text("Be careful.")
    code, out = _run(capsys, ["check", "--resume", run, "--k", "3", "--project", str(proj)])
    assert code == 2 and "k" in out.err
    code, out = _run(capsys, ["check", "--resume", "../../etc", "--project", str(proj)])
    assert code == 2 and "not a check run folder" in out.err


def test_compare_resume(tmp_path, monkeypatch, capsys):
    calls = install(monkeypatch)
    proj = make_project(tmp_path)
    argv = ["compare", "--a-model", "x/a", "--b-model", "x/b", "--k", "1", "--project", str(proj)]
    code, out = _run(capsys, argv + ["--max-calls", "3"])
    assert code == 3
    run = next((proj / "metis" / "runs").glob("*-compare")).name
    assert f"Resume with: metis compare --resume {run} --a-model x/a --b-model x/b --project {proj}" in out.out
    code, out = _run(capsys, ["compare", "--resume", run, "--a-model", "x/a", "--b-model", "x/c",
                              "--project", str(proj)])
    assert code == 2 and "b_model" in out.err
    code, out = _run(capsys, ["compare", "--resume", run, "--a-model", "x/a", "--b-model", "x/b",
                              "--project", str(proj)])
    assert code == 0 and len(calls) == 10


def test_cases_option_reads_a_ci_case_file_in_metis(tmp_path, monkeypatch, capsys):
    install(monkeypatch)
    proj = make_project(tmp_path)
    (proj / "metis" / "ci_cases.jsonl").write_text(json.dumps({"id": "z", "input": "in9 x", "expected": "A"}) + "\n")
    code, _ = _run(capsys, ["check", "--k", "1", "--cases", "ci_cases.jsonl", "--project", str(proj)])
    assert code == 0
    card = json.loads(next((proj / "metis" / "runs").glob("*-check/card.json")).read_text())
    assert card["n_cases"] == 1
    code, out = _run(capsys, ["check", "--cases", "../x.jsonl", "--project", str(proj)])
    assert code == 2
