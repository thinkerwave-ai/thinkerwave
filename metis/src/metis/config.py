"""Project configuration: metis/agent.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from metis.errors import UsageError
from metis.projectfiles import plain_name_problem
from metis.providers import url_in_model_problem


class AgentConfig(BaseModel):
    task: str = Field(min_length=20, max_length=2000)
    mode: Literal["prompt", "endpoint"] = "prompt"
    model: str | None = None
    agent: str | None = None  # endpoint mode: "pkg.mod:fn" or http(s)://...
    instruction_file: str = "instruction.md"
    format: Literal["free", "fixed"] = "free"
    scorer: str = "exact"
    escalate_token: str = "ESCALATE"
    allowed_answers: list[str] | None = None
    prices: dict[str, tuple[float, float]] | None = None  # USD per million tokens, in/out
    max_tokens: int = 8000

    @field_validator("instruction_file")
    @classmethod
    def _plain_instruction_file(cls, v: str) -> str:
        problem = plain_name_problem(v)
        if problem:
            raise ValueError(f"instruction_file {problem}; it names a file in metis/, e.g. instruction.md")
        return v

    @field_validator("model")
    @classmethod
    def _no_url_in_model(cls, v: str | None) -> str | None:
        problem = url_in_model_problem(v) if v else None
        if problem:
            raise ValueError(problem)
        return v

    @model_validator(mode="after")
    def _endpoint_needs_agent(self) -> AgentConfig:
        if self.mode == "endpoint" and not self.agent:
            raise ValueError("agent is required when mode is 'endpoint'")
        return self


def load_config(project_dir: Path) -> AgentConfig:
    """Read ``<project_dir>/metis/agent.yaml``."""
    path = Path(project_dir) / "metis" / "agent.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(data, dict) and str(data.get("task") or "").strip() == "TODO":
        raise UsageError(
            "metis/agent.yaml: replace the `task: TODO` line with one or two sentences saying what your agent "
            "decides, e.g. task: Classify each support ticket as low, normal or high priority."
        )
    return AgentConfig.model_validate(data)
