"""run_python: agents run their own analysis code on the snapshot, in a locked-down child process.

Isolation, in layers:
- network: the child runs under `unshare -rn` (a private network namespace with no
  interfaces) when the machine allows it; an audit hook blocks sockets either way
- files: the audit hook allows only the temp workdir and Python's libraries, so the
  code can't read data/races or the cache (the future) or anything else
- no subprocesses, no ctypes, no deleting files (audit hook)
- resources: wall-clock timeout, CPU-time and memory limits, 1 MB output files
- data: only the lap-truncated snapshot is written into the workdir
Every run is logged by run_tool as a tool_call with the code and its output.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

from data.schema import LapSnapshot

RUNNER = Path(__file__).with_name("sandbox_runner.py")
TIMEOUT_S = 10
MEMORY_MB = 1024
MAX_OUTPUT = 4000      # characters of printed output sent back to the LLM


@lru_cache(maxsize=1)
def _can_unshare() -> bool:
    if not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def snapshot_data(snap: LapSnapshot) -> dict:
    def plain(obj):
        d = dataclasses.asdict(obj)
        return {k: (v.value if hasattr(v, "value") else [x.value for x in v] if isinstance(v, tuple) else v)
                for k, v in d.items()}
    return {
        "ego": snap.ego_driver, "lap": snap.lap, "total_laps": snap.total_laps,
        "laps": [plain(r) for r in snap.history],
        "drivers": [plain(d) for d in snap.drivers],
        "race_control": [plain(m) for m in snap.race_control],
    }


def run_python(snap: LapSnapshot, code: str, *, timeout: float = TIMEOUT_S, memory_mb: int = MEMORY_MB,
               library: list[dict] | None = None) -> dict:
    """Run `code` against the snapshot. Returns printed output, `result`, or the error."""
    with tempfile.TemporaryDirectory(prefix="pitwall_sandbox_") as work:
        data = snapshot_data(snap) | {"library": library or []}
        Path(work, "data.json").write_text(json.dumps(data))
        Path(work, "code.py").write_text(code)
        # The child sets its own memory/CPU/file-size limits first thing (thread-safe, unlike preexec_fn).
        cmd = [sys.executable, "-I", str(RUNNER), work, str(memory_mb), str(int(timeout) + 1)]
        if _can_unshare():
            cmd = ["unshare", "-rn"] + cmd
        env = {"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}  # no API keys
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=work, env=env)
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {timeout} s"}
    out, result = p.stdout, None
    if "\n__RESULT__" in out:
        out, raw = out.rsplit("\n__RESULT__", 1)
        result = json.loads(raw)
    reply: dict = {"stdout": out[-MAX_OUTPUT:]}
    if result is not None:
        reply["result"] = result
    if p.returncode != 0:
        err = p.stderr.strip().splitlines()
        reply["error"] = "\n".join(err[-6:])[-1500:] or f"exit code {p.returncode}"
    return reply
