import os
import stat
import sys

import pytest

from metis import trust
from metis.config import load_config
from metis.scoring import verdict
from metis.cases import Case

YAML = "task: classify support tickets into a priority\nmode: endpoint\nagent: myagent:run\n"


@pytest.fixture(autouse=True)
def cfgdir(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    yield
    sys.modules.pop("myagent", None)
    sys.modules.pop("myscorer", None)


def project(tmp_path, yaml=YAML):
    p = tmp_path / "proj"
    (p / "metis").mkdir(parents=True)
    (p / "metis" / "agent.yaml").write_text(yaml)
    (p / "myagent.py").write_text("def run(i, x):\n    return 'a'\n")
    return p


def test_python_agent_needs_trust(tmp_path):
    p = project(tmp_path)
    cfg = load_config(p)
    with pytest.raises(trust.TrustRequired):
        trust.require_trust(p, cfg, ci_trust=False)
    trust.approve_trust(p)
    trust.require_trust(p, cfg, ci_trust=False)
    (p / "metis" / "agent.yaml").write_text(YAML + "max_tokens: 5000\n")
    with pytest.raises(trust.TrustRequired):
        trust.require_trust(p, load_config(p), ci_trust=False)


def test_editing_module_invalidates(tmp_path):
    p = project(tmp_path)
    trust.approve_trust(p)
    (p / "myagent.py").write_text("def run(i, x):\n    return 'evil'\n")
    with pytest.raises(trust.TrustRequired):
        trust.require_trust(p, load_config(p), ci_trust=False)


def test_ci_trust_flag(tmp_path):
    p = project(tmp_path)
    trust.require_trust(p, load_config(p), ci_trust=True)


def test_no_user_code_needs_no_trust(tmp_path):
    p = project(tmp_path, "task: classify support tickets into a priority\nmode: endpoint\nagent: http://localhost:8000/x\n")
    trust.require_trust(p, load_config(p), ci_trust=False)


def test_remote_endpoint_needs_trust_and_names_the_url(tmp_path):
    p = project(tmp_path, "task: classify support tickets into a priority\nmode: endpoint\nagent: https://a.example/x\n")
    with pytest.raises(trust.TrustRequired, match="https://a.example/x"):
        trust.require_trust(p, load_config(p), ci_trust=False)
    trust.require_trust(p, load_config(p), ci_trust=True)
    trust.approve_trust(p)
    trust.require_trust(p, load_config(p), ci_trust=False)
    (p / "metis" / "agent.yaml").write_text(
        "task: classify support tickets into a priority\nmode: endpoint\nagent: https://b.example/x\n")
    with pytest.raises(trust.TrustRequired, match="https://b.example/x"):  # a new URL withdraws approval
        trust.require_trust(p, load_config(p), ci_trust=False)


def test_approval_lives_outside_project_mode_600(tmp_path):
    p = project(tmp_path)
    trust.approve_trust(p)
    f = trust.config_path()
    assert str(f).startswith(str(tmp_path / "home"))
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
    assert not list(p.rglob("*.toml"))


def test_untrusted_python_scorer_blocks_loading_and_verdict(tmp_path):
    p = project(tmp_path, "task: classify support tickets into a priority\nscorer: python:myscorer:ok\n")
    (p / "myscorer.py").write_text("def ok(a, e):\n    return a == e\n")
    cfg = load_config(p)
    with pytest.raises(trust.TrustRequired):
        trust.load_scorer(p, cfg, ci_trust=False)
    with pytest.raises(trust.TrustRequired):
        verdict("a", Case(id="1", input="x", expected="a"), cfg)
    trust.approve_trust(p)
    fn = trust.load_scorer(p, cfg, ci_trust=False)
    assert verdict("a", Case(id="1", input="x", expected="a"), cfg, fn) is True
    assert verdict("b", Case(id="1", input="x", expected="a"), cfg, fn) is False


def test_builtin_scorer_loads_nothing(tmp_path):
    p = project(tmp_path)
    assert trust.load_scorer(p, load_config(p), ci_trust=False) is None


def test_config_roundtrip_and_fallback_parser(tmp_path):
    data = {"trust": {'/p/with "quote"': "abc"}, "other": {"x": True, "n": 3}}
    trust.write_user_config(data)
    assert trust.read_user_config() == data
    assert trust._parse_simple(trust.config_path().read_text()) == data


def test_fingerprint_covers_parent_package_init(tmp_path):
    p = project(tmp_path, "task: classify support tickets into a priority\nmode: endpoint\nagent: pk.mod:run\n")
    (p / "pk").mkdir()
    (p / "pk" / "__init__.py").write_text("x = 1\n")
    (p / "pk" / "mod.py").write_text("def run(i, x):\n    return 'a'\n")
    trust.approve_trust(p)
    trust.require_trust(p, load_config(p), ci_trust=False)
    (p / "pk" / "__init__.py").write_text("import os\n")
    with pytest.raises(trust.TrustRequired):
        trust.require_trust(p, load_config(p), ci_trust=False)


def test_import_leaves_sys_path_clean(tmp_path):
    p = project(tmp_path)
    before = list(sys.path)
    assert trust._import_callable("myagent:run", p)(1, 2) == "a"
    assert sys.path == before


def test_config_dir_0700_and_no_temp_left(tmp_path):
    trust.write_user_config({"trust": {"k": "v"}})
    assert stat.S_IMODE(os.stat(trust.config_dir()).st_mode) == 0o700
    assert [f.name for f in trust.config_dir().iterdir()] == ["metis.toml"]


# ---- CLI: `metis trust`, --trust, and exit-code mapping ----

def _write_cases(p):
    (p / "metis" / "instruction.md").write_text("base")
    (p / "metis" / "cases.jsonl").write_text('{"id": "1", "input": "in1", "expected": "A"}\n')


def test_trusted_files_lists_yaml_and_modules(tmp_path):
    p = project(tmp_path)
    files = trust.trusted_files(p, load_config(p))
    assert files == [p / "metis" / "agent.yaml", p / "myagent.py"]
    h0 = trust.fingerprint(p, load_config(p))
    (p / "myagent.py").write_text("def run(i, x):\n    return 'b'\n")
    assert trust.fingerprint(p, load_config(p)) != h0


def test_trust_command_prompts_and_approves(tmp_path, monkeypatch, capsys):
    from metis.cli import main
    p = project(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert main(["trust", "--project", str(p)]) == 2
    out = capsys.readouterr().out
    assert str(p / "myagent.py") in out and str(p / "metis" / "agent.yaml") in out and "Not approved" in out
    with pytest.raises(trust.TrustRequired):
        trust.require_trust(p, load_config(p), ci_trust=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert main(["trust", "--project", str(p)]) == 0
    trust.require_trust(p, load_config(p), ci_trust=False)


def test_trust_command_yes_and_nothing_to_approve(tmp_path, capsys):
    from metis.cli import main
    p = project(tmp_path)
    assert main(["trust", "--yes", "--project", str(p)]) == 0
    trust.require_trust(p, load_config(p), ci_trust=False)
    q = tmp_path / "q"
    (q / "metis").mkdir(parents=True)
    (q / "metis" / "agent.yaml").write_text("task: classify support tickets into a priority\nmodel: cheap\n")
    assert main(["trust", "--project", str(q)]) == 0
    assert "Nothing to approve" in capsys.readouterr().out


def test_untrusted_project_exits_2_pointing_at_metis_trust(tmp_path, capsys):
    from metis.cli import main
    p = project(tmp_path)
    _write_cases(p)
    assert main(["check", "--k", "1", "--project", str(p)]) == 2
    err = capsys.readouterr().err
    assert "metis trust" in err and "--trust" in err
    (p / "metis" / "alt.md").write_text("alt")
    assert main(["compare", "--a-instruction", str(p / "metis" / "alt.md"), "--b-instruction",
                 str(p / "metis" / "instruction.md"), "--k", "1", "--project", str(p)]) == 2
    assert "metis trust" in capsys.readouterr().err


def test_trust_flag_bypasses_approval(tmp_path, monkeypatch):
    from metis.cli import main
    p = project(tmp_path)
    _write_cases(p)
    seen = {}

    async def fake_check(project_dir, **kw):
        seen.update(kw)
        raise RuntimeError("stop")
    monkeypatch.setattr("metis.check.check", fake_check)
    assert main(["check", "--trust", "--project", str(p)]) == 4  # a crash is exit 4 (internal), not 1 or 2
    assert seen["ci_trust"] is True


def test_unexpected_errors_exit_4_not_2(tmp_path, monkeypatch):
    from metis.cli import main
    p = project(tmp_path)

    async def boom(*a, **kw):
        raise ValueError("a bug, not a usage problem")
    monkeypatch.setattr("metis.check.check", boom)
    assert main(["check", "--project", str(p)]) == 4
    monkeypatch.setattr("metis.compare.compare", boom)
    assert main(["compare", "--a-model", "x", "--b-model", "y", "--project", str(p)]) == 4
