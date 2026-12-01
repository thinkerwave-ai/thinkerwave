import json
import os
import stat

import pytest
import yaml
from pydantic import ValidationError

from metis import cli
from metis.cases import load_cases
from metis.config import load_config
from metis.errors import UsageError
from metis.init import init_project
from metis.userconfig import UserConfig, config_path


@pytest.fixture(autouse=True)
def cfgdir(tmp_path, monkeypatch):
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))


def test_init_creates_files(tmp_path):
    init_project(tmp_path, from_dataset=None, fmt=None)
    m = tmp_path / "metis"
    text = (m / "agent.yaml").read_text()
    assert "REPLACE" in text and yaml.safe_load(text)["task"] == "TODO"
    assert (m / "instruction.md").read_text() == "" and (m / "cases.jsonl").read_text() == ""
    with pytest.raises(ValidationError):  # the placeholder task must be replaced before anything runs
        load_config(tmp_path)


def test_init_gitignore(tmp_path):
    (tmp_path / ".gitignore").write_text("node_modules/\nmetis/runs/")  # no trailing newline, one entry present
    init_project(tmp_path, from_dataset=None, fmt=None)
    lines = (tmp_path / ".gitignore").read_text().splitlines()
    assert lines == ["node_modules/", "metis/runs/", "metis/cases*.jsonl"]
    init_project(tmp_path, from_dataset=None, fmt=None, force=True)
    assert (tmp_path / ".gitignore").read_text().splitlines() == lines  # no duplicates


def test_init_creates_gitignore(tmp_path):
    init_project(tmp_path, from_dataset=None, fmt=None)
    assert (tmp_path / ".gitignore").read_text().splitlines() == ["metis/runs/", "metis/cases*.jsonl"]


def test_init_refuses_overwrite_unless_force(tmp_path):
    init_project(tmp_path, from_dataset=None, fmt=None)
    (tmp_path / "metis" / "instruction.md").write_text("my rules")
    with pytest.raises(UsageError, match="--force"):
        init_project(tmp_path, from_dataset=None, fmt=None)
    assert (tmp_path / "metis" / "instruction.md").read_text() == "my rules"
    init_project(tmp_path, from_dataset=None, fmt=None, force=True)
    assert (tmp_path / "metis" / "instruction.md").read_text() == ""


def test_init_from_dataset(tmp_path):
    rows = [{"q": "one", "fix": "A"}, {"q": "two", "fix": None}, {"q": "three", "fix": "[redacted]"}]
    data = tmp_path / "log.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    proj = tmp_path / "proj"
    res = init_project(proj, from_dataset=data, fmt="jsonl", input_field="q", correction_field="fix")
    cases = load_cases(proj / "metis" / "cases.jsonl")
    assert [(c.input, c.expected, c.label_source) for c in cases] == [("one", "A", "correction")]
    assert res.cases_written == 1 and res.drafts_path and res.drafts_path.exists()
    assert len(res.drafts_path.read_text().splitlines()) == 2


def test_init_bad_dataset_leaves_nothing(tmp_path):
    with pytest.raises(UsageError):
        init_project(tmp_path / "p", from_dataset=tmp_path / "x.jsonl", fmt=None)
    assert not (tmp_path / "p" / "metis").exists()


def test_init_cli(tmp_path, capsys):
    assert cli.main(["init", "--project", str(tmp_path)]) == 0
    assert (tmp_path / "metis" / "agent.yaml").exists()
    assert cli.main(["init", "--project", str(tmp_path)]) == 2
    assert "--force" in capsys.readouterr().err


def test_userconfig_mode_600():
    uc = UserConfig.load()
    uc.api_key = "sk-secret"
    uc.save()
    assert stat.S_IMODE(os.stat(config_path()).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(config_path().parent).st_mode) == 0o700
    assert "sk-secret" not in repr(UserConfig.load())
    assert UserConfig.load().api_key == "sk-secret"


def test_userconfig_defaults_and_optimise_consent(tmp_path):
    uc = UserConfig.load()
    assert uc.api_key is None and uc.mcp_spend_cap_usd == 0.0 and uc.optimise_consent(tmp_path) is None
    uc.set_optimise_consent(tmp_path, "redacted")
    uc.mcp_spend_cap_usd = 2.5
    uc.save()
    again = UserConfig.load()
    assert again.optimise_consent(tmp_path) == "redacted" and again.optimise_consent(tmp_path / "other") is None
    assert again.mcp_spend_cap_usd == 2.5
    assert str(tmp_path) not in config_path().read_text()  # consent is keyed by a hash, not the path
    assert "[consent]" not in config_path().read_text()


def test_existing_config_dir_is_tightened_to_0700(tmp_path):
    config_path().parent.mkdir(parents=True, mode=0o755)
    os.chmod(config_path().parent, 0o755)
    uc = UserConfig.load()
    uc.api_key = "k"
    uc.save()
    assert stat.S_IMODE(os.stat(config_path().parent).st_mode) == 0o700


def test_userconfig_keeps_trust_table():
    from metis import trust
    trust.write_user_config({"trust": {"/p": "abc"}})
    uc = UserConfig.load()
    uc.api_key = "k"
    uc.save()
    assert UserConfig.load().trust == {"/p": "abc"}
