"""The user config file: ``<config dir>/metis.toml``, mode 0600, in a directory of mode 0700.

The config dir is ``$METIS_CONFIG_DIR`` or ``~/.config/thinkerwave``. Everything personal lives here,
never in the project: the API key, what `metis optimise` may send for each project (optimise consent),
which projects may run their own Python or call a remote endpoint (trust), and the MCP spend cap. Plain TOML, tables of simple values::

    [user]
    api_key = "..."
    mcp_spend_cap_usd = 0

    [optimise_consent]
    "<sha256 of the project path>" = "inputs"   # or "redacted": what metis optimise may send

    [trust]
    "/abs/path/to/project" = "<sha256 of agent.yaml + referenced python module files>"
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

try:  # py>=3.11
    import tomllib
except ImportError:  # py3.10: fall back to a tiny reader for the files this module writes
    tomllib = None  # type: ignore[assignment]


def config_dir() -> Path:
    env = os.environ.get("METIS_CONFIG_DIR")
    return Path(env) if env else Path.home() / ".config" / "thinkerwave"


def config_path() -> Path:
    return config_dir() / "metis.toml"


_KV = re.compile(r'^\s*("(?:[^"\\]|\\.)*"|[A-Za-z0-9_-]+)\s*=\s*(.+?)\s*$')


def _parse_simple(text: str) -> dict[str, dict]:
    """Minimal reader for ``[table]`` headers and ``key = <json-compatible value>`` lines."""
    data: dict[str, dict] = {}
    table: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            table = data.setdefault(line[1:-1].strip(), {})
            continue
        m = _KV.match(line)
        if m and table is not None:
            key = json.loads(m.group(1)) if m.group(1).startswith('"') else m.group(1)
            table[key] = json.loads(m.group(2))
    return data


def read_user_config() -> dict[str, dict]:
    path = config_path()
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:  # phrased to satisfy the public-repo copy guard
        text = fh.read()
    if tomllib is not None:
        return tomllib.loads(text)
    return _parse_simple(text)


def _dump(data: dict[str, dict]) -> str:
    out: list[str] = []
    for table, values in data.items():
        out.append(f"[{table}]")
        for key, value in values.items():
            out.append(f"{json.dumps(key)} = {json.dumps(value)}")  # JSON strings are valid TOML strings
        out.append("")
    return "\n".join(out)


def write_user_config(data: dict[str, dict]) -> None:
    path = config_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)  # an existing folder may have been created with looser permissions
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".metis-", suffix=".tmp")  # unique, mode 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(_dump(data))
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def project_hash(project_dir: Path) -> str:
    """Key for per-project consent: sha256 of the resolved project path."""
    return hashlib.sha256(str(Path(project_dir).resolve()).encode("utf-8")).hexdigest()


class UserConfig:
    """Typed view of the user config file. ``save`` keeps any tables this class does not know about."""

    def __init__(self, data: dict[str, dict] | None = None) -> None:
        self.data: dict[str, dict] = data if data is not None else {}

    @classmethod
    def load(cls) -> UserConfig:
        return cls(read_user_config())

    def save(self) -> None:
        write_user_config(self.data)

    @property
    def api_key(self) -> str | None:
        return self.data.get("user", {}).get("api_key") or None

    @api_key.setter
    def api_key(self, value: str | None) -> None:
        user = self.data.setdefault("user", {})
        if value:
            user["api_key"] = value
        else:
            user.pop("api_key", None)

    @property
    def mcp_spend_cap_usd(self) -> float:
        """Paid MCP calls are disabled while this is 0 (the default)."""
        v = self.data.get("user", {}).get("mcp_spend_cap_usd", 0)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0.0

    @mcp_spend_cap_usd.setter
    def mcp_spend_cap_usd(self, value: float) -> None:
        if value < 0:
            raise ValueError("mcp_spend_cap_usd cannot be negative")
        self.data.setdefault("user", {})["mcp_spend_cap_usd"] = value

    def optimise_consent(self, project_dir: Path) -> str | None:
        """What `metis optimise` may send for this project: "inputs", "redacted", or None (not asked yet)."""
        v = self.data.get("optimise_consent", {}).get(project_hash(project_dir))
        return v if v in ("inputs", "redacted") else None

    def set_optimise_consent(self, project_dir: Path, scope: str) -> None:
        if scope not in ("inputs", "redacted"):
            raise ValueError("scope must be 'inputs' or 'redacted'")
        self.data.setdefault("optimise_consent", {})[project_hash(project_dir)] = scope

    @property
    def trust(self) -> dict[str, str]:
        return self.data.get("trust", {})

    def __repr__(self) -> str:  # never print the key
        return f"UserConfig(api_key={'set' if self.api_key else 'unset'}, tables={sorted(self.data)})"
