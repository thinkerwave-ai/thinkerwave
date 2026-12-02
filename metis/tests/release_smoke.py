"""Release check: install a BUILT wheel in a clean venv and start everything a user can start.

    python tests/release_smoke.py dist/thinkerwave_metis-X-py3-none-any.whl

No model calls (the project's agent is a local function). Exits non-zero on the first failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import venv
from pathlib import Path

AGENT = """def answer(instruction, case_input):
    return {"answer": "high" if "IMPROVED" in instruction else "low", "reasoning": "x"}
"""


def sh(args: list[str], cwd: Path, want: int, contains: str) -> None:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    out = p.stdout + p.stderr
    if p.returncode != want or contains not in out:
        sys.exit(f"FAIL {args[1:]} exit {p.returncode} (want {want}), expected {contains!r}:\n{out[-1500:]}")
    print("ok", " ".join(Path(a).name for a in args[:3]))


def mcp(exe: Path, cwd: Path) -> None:
    pipes = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.PIPE)
    p = subprocess.Popen([str(exe)], cwd=cwd, text=True, **pipes)
    timer = threading.Timer(60, p.kill)
    timer.start()
    try:
        assert p.stdin and p.stdout and p.stderr
        for m in ({"id": 1, "method": "initialize", "params": {
                      "protocolVersion": "2025-06-18", "capabilities": {},
                      "clientInfo": {"name": "smoke", "version": "1"}}},
                  {"method": "notifications/initialized"}, {"id": 2, "method": "tools/list"}):
            p.stdin.write(json.dumps({"jsonrpc": "2.0", **m}) + "\n")
            p.stdin.flush()
            if "id" in m:
                line = p.stdout.readline()
                if not line:
                    sys.exit("FAIL metis-mcp did not answer:\n" + p.stderr.read()[-1500:])
                reply = json.loads(line)
        names = [t["name"] for t in reply["result"]["tools"]]
        if "metis_check" not in names:
            sys.exit(f"FAIL metis-mcp tools: {names}")
        print("ok metis-mcp", len(names), "tools")
    finally:
        timer.cancel()
        p.kill()


def main(wheel: str) -> None:
    workdir = tempfile.TemporaryDirectory(prefix="metis-smoke-")
    with workdir as where:
        root = Path(where)
        venv.create(root / "v", with_pip=True)
        bin_ = root / "v" / ("Scripts" if sys.platform == "win32" else "bin")
        subprocess.run([str(bin_ / "python"), "-m", "pip", "-q", "install", str(Path(wheel).resolve())], check=True)
        metis = str(bin_ / "metis")
        proj = root / "p"
        proj.mkdir()
        sh([metis, "--version"], proj, 0, "metis ")
        sh([metis, "init"], proj, 0, "agent.yaml")
        sh([metis, "check"], proj, 2, "replace the `task: TODO` line")
        (proj / "smoke_agent.py").write_text(AGENT)
        m = proj / "metis"
        (m / "agent.yaml").write_text("task: Classify each ticket as low or high priority.\nmode: endpoint\n"
                                      "agent: smoke_agent:answer\ninstruction_file: instruction.md\nscorer: exact\n")
        (m / "instruction.md").write_text("Pick low or high.")
        (m / "better.md").write_text("IMPROVED: pick low or high.")
        (m / "cases.jsonl").write_text("".join(
            json.dumps({"id": f"t{i}", "input": f"ticket {i}", "expected": "high"}) + "\n" for i in range(70)))
        sh([metis, "check", "--trust"], proj, 0, "Metis Reliability card")
        sh([metis, "compare", "--b-instruction", "metis/better.md", "--trust"], proj, 0,
           "B has fewer wrong answers than A: proven")
        mcp(bin_ / "metis-mcp", proj)
    print("release smoke: all ok")


if __name__ == "__main__":
    main(sys.argv[1])
