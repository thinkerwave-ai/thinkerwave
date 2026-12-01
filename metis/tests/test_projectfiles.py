"""C1: an agent.yaml from a cloned repository must not make Metis read files outside metis/."""

import asyncio
import json
import os

import pytest

from metis import runner
from metis.cli import main
from metis.config import AgentConfig
from metis.errors import UsageError
from metis.projectfiles import cases_path, instruction_path, project_file
from metis.providers import ModelReply

TASK = "task: classify support tickets into a priority\n"


def make_project(tmp_path, yaml_extra="", n=5):
    m = tmp_path / "proj" / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(TASK + "model: cheap\n" + yaml_extra)
    (m / "instruction.md").write_text("Be careful.")
    (m / "cases.jsonl").write_text("".join(json.dumps({"id": str(i), "input": f"in{i}", "expected": "A"}) + "\n"
                                           for i in range(n)))
    return m.parent


@pytest.fixture
def model_calls(monkeypatch):
    seen = []

    async def fake(model, system, user, max_tokens):
        seen.append(system)
        return ModelReply(json.dumps({"answer": "A", "reasoning": "r"}), "end_turn", 1, 1, model)
    monkeypatch.setattr(runner, "call_model", fake)
    return seen


@pytest.mark.parametrize("bad", ["/etc/hosts", "../../etc/hosts", "../secret.md", "sub/instruction.md",
                                 "..\\x.md", "..", "a..b/../c", "C:\\x.md"])
def test_instruction_file_must_be_plain_name(bad):
    with pytest.raises(ValueError, match="instruction_file"):
        AgentConfig(task="classify support tickets into a priority", model="m", instruction_file=bad)


@pytest.mark.parametrize("bad", ["/etc/hosts", "../../etc/hosts"])
def test_check_cli_refuses_traversal_and_sends_nothing(tmp_path, model_calls, capsys, bad):
    proj = make_project(tmp_path, f"instruction_file: {json.dumps(bad)}\n")
    assert main(["check", "--k", "1", "--project", str(proj)]) == 2
    assert "instruction_file" in capsys.readouterr().err
    assert model_calls == []


def test_symlinked_instruction_outside_is_refused(tmp_path, model_calls, capsys):
    proj = make_project(tmp_path)
    outside = tmp_path / "private.txt"
    outside.write_text("SECRET")
    inst = proj / "metis" / "instruction.md"
    inst.unlink()
    os.symlink(outside, inst)
    with pytest.raises(UsageError, match="outside metis"):
        instruction_path(proj, "instruction.md")
    assert main(["check", "--k", "1", "--project", str(proj)]) == 2
    assert "outside metis" in capsys.readouterr().err
    assert all("SECRET" not in s for s in model_calls) and model_calls == []


def test_symlinked_cases_outside_is_refused(tmp_path, model_calls):
    proj = make_project(tmp_path)
    outside = tmp_path / "other.jsonl"
    outside.write_text(json.dumps({"id": "x", "input": "SECRET", "expected": "A"}) + "\n")
    cases = proj / "metis" / "cases.jsonl"
    cases.unlink()
    os.symlink(outside, cases)
    with pytest.raises(UsageError, match="outside metis"):
        cases_path(proj)
    assert main(["check", "--k", "1", "--project", str(proj)]) == 2
    assert model_calls == []


def test_symlink_inside_metis_is_fine(tmp_path):
    proj = make_project(tmp_path)
    (proj / "metis" / "real.md").write_text("x")
    os.symlink(proj / "metis" / "real.md", proj / "metis" / "alias.md")
    assert project_file(proj, "alias.md").name == "alias.md"


def test_compare_optimise_agent_accept_use_the_resolver(tmp_path, model_calls):
    from metis.accept import accept
    from metis.agent import Agent
    from metis.compare import Variant, compare
    from metis.optimise import optimise

    proj = make_project(tmp_path)
    outside = tmp_path / "private.txt"
    outside.write_text("SECRET")
    inst = proj / "metis" / "instruction.md"
    inst.unlink()
    os.symlink(outside, inst)
    with pytest.raises(UsageError, match="outside metis"):
        asyncio.run(compare(proj, Variant(model="a/x"), Variant(model="b/y"), 1))
    with pytest.raises(UsageError, match="outside metis"):
        asyncio.run(optimise(proj, client=object(), yes=True, out=lambda s: None))
    with pytest.raises(UsageError, match="outside metis"):
        Agent.load(proj / "metis" / "agent.yaml")
    run = proj / "metis" / "runs" / "20260101-000000-optimise"
    run.mkdir(parents=True)
    (run / "proposed_instruction.md").write_text("NEW")
    with pytest.raises(UsageError, match="outside metis"):
        accept(proj, run.name, yes=True, out=lambda s: None)
    assert outside.read_text() == "SECRET" and model_calls == []
