import hashlib
import json
import os

import pytest

from metis.accept import accept
from metis.agent import Agent, LockMismatch, write_lock
from metis.cli import main
from metis.errors import UsageError

YAML = "task: classify support tickets into a priority\nmodel: claude-haiku-5-5\n"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))


def project(tmp_path, inst="old rules\nline two\n"):
    m = tmp_path / "proj" / "metis"
    m.mkdir(parents=True)
    (m / "agent.yaml").write_text(YAML)
    (m / "instruction.md").write_text(inst)
    return tmp_path / "proj"


def opt_run(proj, name="20261201-120000-optimise", proposed="new rules\nline two\n", ensemble=(),
            baseline="old rules\nline two\n"):
    d = proj / "metis" / "runs" / name
    d.mkdir(parents=True)
    (d / "proposed_instruction.md").write_text(proposed)
    for i, t in enumerate(ensemble, 1):
        (d / f"proposed_instruction.ens{i}.md").write_text(t)
    (d / "optimise.json").write_text(json.dumps({
        "kind": "optimise", "instruction_file": "instruction.md", "incomplete": False,
        "ensemble": len(ensemble) or 1,
        "config": {"model": "claude-haiku-5-5", "mode": "prompt", "format": "free", "agent": None},
        "baseline_sha256": hashlib.sha256(baseline.encode()).hexdigest()}))
    return d


def test_accept_diff_and_backup(tmp_path):
    proj = project(tmp_path)
    opt_run(proj, name="20261130-000000-optimise", proposed="older proposal\n")
    opt_run(proj)  # the latest one is used by default
    out = []
    asked = []
    assert accept(proj, yes=False, confirm=lambda q: asked.append(q) or True, out=out.append) is None
    text = "\n".join(out)
    assert "-old rules" in text and "+new rules" in text and asked
    m = proj / "metis"
    assert (m / "instruction.md").read_text() == "new rules\nline two\n"
    backups = [p for p in m.glob("instruction.*.md")]
    assert len(backups) == 1 and backups[0].read_text() == "old rules\nline two\n"
    lock = json.loads((m / "agent.lock").read_text())
    assert lock["instruction_sha256"] == hashlib.sha256(b"new rules\nline two\n").hexdigest()
    assert Agent.load(m / "agent.yaml").instruction == "new rules\nline two\n"


def test_accept_declined_changes_nothing(tmp_path):
    proj = project(tmp_path)
    opt_run(proj)
    with pytest.raises(UsageError, match="not accepted"):
        accept(proj, confirm=lambda q: False, out=lambda s: None)
    m = proj / "metis"
    assert (m / "instruction.md").read_text() == "old rules\nline two\n"
    assert not (m / "agent.lock").exists() and len(list(m.glob("instruction.*.md"))) == 0


def test_accept_ensemble_writes_members_and_lock(tmp_path):
    proj = project(tmp_path)
    run = opt_run(proj, ensemble=("e1\n", "e2\n", "e3\n"))
    out = []
    accept(proj, run, yes=True, out=out.append)
    m = proj / "metis"
    assert [(m / f"instruction.ens{i}.md").read_text() for i in (1, 2, 3)] == ["e1\n", "e2\n", "e3\n"]
    assert "+e2" in "\n".join(out)
    lock = json.loads((m / "agent.lock").read_text())
    assert [e["path"] for e in lock["ensemble"]] == [f"metis/instruction.ens{i}.md" for i in (1, 2, 3)]
    assert Agent.load(m / "agent.yaml").ensemble == ["e1\n", "e2\n", "e3\n"]


def test_accept_single_retires_old_ensemble(tmp_path):
    proj = project(tmp_path)
    m = proj / "metis"
    (m / "instruction.ens1.md").write_text("stale member")
    opt_run(proj)
    accept(proj, yes=True, out=lambda s: None)
    assert not (m / "instruction.ens1.md").exists()
    assert any(p.read_text() == "stale member" for p in m.glob("instruction.*.ens1.md"))
    assert json.loads((m / "agent.lock").read_text())["ensemble"] == []


def test_accept_warns_if_instruction_changed_since_optimise(tmp_path):
    proj = project(tmp_path, inst="edited by hand\n")
    opt_run(proj)
    out = []
    accept(proj, yes=True, out=out.append)
    assert any("changed since" in line for line in out)


def test_accept_by_name_and_missing_run(tmp_path):
    proj = project(tmp_path)
    with pytest.raises(UsageError, match="metis optimise"):
        accept(proj, yes=True, out=lambda s: None)
    opt_run(proj, name="20261201-120000-optimise")
    accept(proj, "20261201-120000-optimise", yes=True, out=lambda s: None)
    assert (proj / "metis" / "instruction.md").read_text().startswith("new rules")
    with pytest.raises(UsageError):
        accept(proj, "../../etc", yes=True, out=lambda s: None)


def test_cli_accept(tmp_path, capsys):
    proj = project(tmp_path)
    opt_run(proj)
    assert main(["accept", "--yes", "--project", str(proj)]) == 0
    assert "+new rules" in capsys.readouterr().out
    assert main(["accept", "nope", "--yes", "--project", str(proj)]) == 2


# ---- lock path hardening (carried from Task 9) --------------------------------------------------

@pytest.mark.parametrize("bad", ["metis/../outside.md", "/etc/passwd", "outside.md", "metis/sub/../../x.md"])
def test_agent_load_rejects_ensemble_paths_outside_metis(tmp_path, bad):
    proj = project(tmp_path)
    (proj / "outside.md").write_text("x")
    write_lock(proj)
    lock_path = proj / "metis" / "agent.lock"
    lock = json.loads(lock_path.read_text())
    lock["ensemble"] = [{"path": bad, "sha256": hashlib.sha256(b"x").hexdigest()}]
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(LockMismatch):
        Agent.load(proj / "metis" / "agent.yaml")


def test_write_lock_refuses_member_outside_metis(tmp_path):
    proj = project(tmp_path)
    (tmp_path / "secret.md").write_text("x")
    os.symlink(tmp_path / "secret.md", proj / "metis" / "instruction.ens1.md")
    with pytest.raises(UsageError, match="outside"):
        write_lock(proj)


def test_accept_no_change_does_not_ask(tmp_path):
    proj = project(tmp_path)
    opt_run(proj, proposed="old rules\nline two\n")
    out = []
    accept(proj, confirm=lambda q: pytest.fail("should not ask"), out=out.append)
    assert any("(no change)" in x for x in out)
    m = proj / "metis"
    assert not (m / "agent.lock").exists() and not list(m.glob("instruction.*.md"))


def test_accept_backup_name_collision(tmp_path, monkeypatch):
    from datetime import datetime as real_dt

    import metis.accept as acc

    class Fixed(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 12, 1, 12, 0, 0, tzinfo=tz)
    monkeypatch.setattr(acc, "datetime", Fixed)
    proj = project(tmp_path)
    m = proj / "metis"
    (m / "instruction.20261201T120000Z.md").write_text("earlier backup")
    (m / "instruction.ens1.md").write_text("member")
    (m / "instruction.20261201T120000Z.ens1.md").write_text("earlier member backup")
    opt_run(proj)
    accept(proj, yes=True, out=lambda s: None)
    assert (m / "instruction.20261201T120000Z.md").read_text() == "earlier backup"
    assert (m / "instruction.20261201T120000Z-1.md").read_text() == "old rules\nline two\n"
    assert (m / "instruction.20261201T120000Z.ens1-1.md").read_text() == "member"


# ---- I7: proven = production ----------------------------------------------------------------------

@pytest.mark.parametrize("line,field", [("model: claude-opus-5-5", "model"), ("format: fixed", "format"),
                                        ("mode: endpoint\nagent: http://localhost:9/x", "mode")])
def test_accept_refuses_when_agent_yaml_changed_since_optimise(tmp_path, line, field):
    proj = project(tmp_path)
    opt_run(proj)
    y = proj / "metis" / "agent.yaml"
    y.write_text(YAML.replace("model: claude-haiku-5-5\n", "") + line + "\n"
                 + ("model: claude-haiku-5-5\n" if field != "model" else ""))
    with pytest.raises(UsageError, match=f"agent.yaml changed since that optimise run.*{field}"):
        accept(proj, yes=True, out=lambda s: None)
    assert (proj / "metis" / "instruction.md").read_text() == "old rules\nline two\n"


def test_accept_refuses_without_optimise_json(tmp_path):
    proj = project(tmp_path)
    d = opt_run(proj)
    (d / "optimise.json").unlink()
    with pytest.raises(UsageError, match="optimise.json is missing"):
        accept(proj, yes=True, out=lambda s: None)


def _worse(d):
    meta = json.loads((d / "optimise.json").read_text())
    meta["proof"] = {"worse": True}
    meta["proof_lines"] = ["Proposed scores higher than current (net): not proven yet (95% CI ...)"]
    (d / "optimise.json").write_text(json.dumps(meta))


def test_accept_prints_proof_lines_and_needs_full_yes_when_worse(tmp_path, monkeypatch, capsys):
    proj = project(tmp_path)
    _worse(opt_run(proj))
    monkeypatch.setattr("builtins.input", lambda q: "y")
    assert main(["accept", "--project", str(proj)]) == 2
    out = capsys.readouterr().out
    assert "Proof on the held-out cases" in out and "not proven yet" in out and "proven better" in out
    assert (proj / "metis" / "instruction.md").read_text() == "old rules\nline two\n"
    monkeypatch.setattr("builtins.input", lambda q: "yes")
    assert main(["accept", "--project", str(proj)]) == 0
    assert (proj / "metis" / "instruction.md").read_text() == "new rules\nline two\n"


def test_accept_yes_flag_on_a_worse_proposal_warns(tmp_path):
    proj = project(tmp_path)
    _worse(opt_run(proj))
    out = []
    accept(proj, yes=True, out=out.append)
    assert any("proposal proven worse because --yes" in x for x in out)
