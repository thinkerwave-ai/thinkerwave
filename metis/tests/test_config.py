from pathlib import Path

import pytest
from pydantic import ValidationError

from metis.config import AgentConfig, load_config

TASK = "Classify each support ticket into exactly one queue."


def _write(tmp_path: Path, text: str) -> Path:
    (tmp_path / "metis").mkdir()
    (tmp_path / "metis" / "agent.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_config_requires_task(tmp_path):
    _write(tmp_path, "mode: prompt\nmodel: some-model\n")
    with pytest.raises(ValidationError) as exc:
        load_config(tmp_path)
    assert "task" in str(exc.value)


def test_endpoint_mode_requires_agent(tmp_path):
    _write(tmp_path, f"task: {TASK!r}\nmode: endpoint\n")
    with pytest.raises(ValidationError) as exc:
        load_config(tmp_path)
    assert "agent" in str(exc.value)


def test_defaults_and_load(tmp_path):
    _write(tmp_path, f"task: {TASK!r}\nprices:\n  m: [3, 15]\n")
    cfg = load_config(tmp_path)
    assert cfg.mode == "prompt" and cfg.instruction_file == "instruction.md"
    assert cfg.format == "free" and cfg.scorer == "exact"
    assert cfg.escalate_token == "ESCALATE" and cfg.max_tokens == 8000
    assert cfg.prices == {"m": (3.0, 15.0)}


def test_task_length_bounds():
    with pytest.raises(ValidationError):
        AgentConfig(task="too short")
    with pytest.raises(ValidationError):
        AgentConfig(task="x" * 2001)


def test_user_config_with_crlf_line_endings_is_read(tmp_path, monkeypatch):
    from metis.userconfig import UserConfig, config_path
    monkeypatch.setenv("METIS_CONFIG_DIR", str(tmp_path / "home"))
    cfg = UserConfig.load()
    cfg.api_key = "k-123456"
    cfg.save()
    p = config_path()
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert UserConfig.load().api_key == "k-123456"
