"""Metis by ThinkerWave."""

from metis.cases import Case, CaseFileError, load_cases
from metis.config import AgentConfig, load_config

__version__ = "0.1.3"

__all__ = ["Agent", "AgentConfig", "Case", "CaseFileError", "load_cases", "load_config", "__version__"]


def __getattr__(name: str):  # noqa: ANN202  lazy, so `import metis` stays light and import-cycle free
    if name in ("Agent", "Answer", "LockMismatch"):
        from metis import agent

        return getattr(agent, name)
    raise AttributeError(f"module 'metis' has no attribute {name!r}")
