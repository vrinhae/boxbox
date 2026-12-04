"""run_python: agents run their own analysis code on the snapshot, in a locked-down child process.

Isolation, in layers:
- files: the child runs under bubblewrap (`bwrap`) in a fresh filesystem holding only
  /usr, the Python install (read-only) and its temp workdir. The repo (data/races,
  logs, .env), the home directory and the FastF1 cache don't exist in there, so no
  library can read the future, whether it opens files from Python or from C (pyarrow).
- network, processes: bwrap unshares every namespace (no network interfaces)
- audit hook, as a second layer: blocks sockets, subprocesses, ctypes, deletes, and
  Python-level opens outside the workdir and Python's libraries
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
import sysconfig
import tempfile
from pathlib import Path

from data.schema import LapSnapshot

RUNNER = Path(__file__).with_name("sandbox_runner.py")
TIMEOUT_S = 10
MEMORY_MB = 1024
MAX_OUTPUT = 4000      # characters of printed output sent back to the LLM
BOX_WORK = "/work"     # the workdir's path inside the sandbox


class SandboxUnavailable(RuntimeError):
    pass


def _python_dirs() -> list[str]:
    """Everything the interpreter and its packages need, outside /usr."""
    paths = {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.realpath(sys.executable)),
             *sysconfig.get_paths().values()}
    dirs = sorted({os.path.realpath(p) for p in paths if p and os.path.isdir(p)})
    return [d for d in dirs if not d.startswith("/usr/") and d != "/usr"
            and not any(d.startswith(o + os.sep) for o in dirs if o != d)]


def _bwrap_cmd(work: str) -> list[str]:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable("run_python needs bubblewrap: sudo apt install bubblewrap")
    cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(d):
            cmd += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            cmd += ["--ro-bind", d, d]
    for f in ("/etc/ld.so.cache", "/etc/localtime"):
        cmd += ["--ro-bind-try", f, f]
    for d in _python_dirs():
        cmd += ["--ro-bind", d, d]
    return cmd + ["--bind", work, BOX_WORK, "--chdir", BOX_WORK,
                  "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                  "--setenv", "OMP_NUM_THREADS", "1"]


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
        "weather": [plain(w) for w in snap.weather],
    }


def run_python(snap: LapSnapshot, code: str, *, timeout: float = TIMEOUT_S, memory_mb: int = MEMORY_MB,
               library: list[dict] | None = None) -> dict:
    """Run `code` against the snapshot. Returns printed output, `result`, or the error."""
    with tempfile.TemporaryDirectory(prefix="pitwall_sandbox_") as work:
        data = snapshot_data(snap) | {"library": library or []}
        Path(work, "data.json").write_text(json.dumps(data))
        Path(work, "code.py").write_text(code)
        shutil.copy(RUNNER, Path(work, "runner.py"))     # the repo itself isn't visible inside
        # The child sets its own memory/CPU/file-size limits first thing (thread-safe, unlike preexec_fn).
        cmd = _bwrap_cmd(work) + [sys.executable, "-I", f"{BOX_WORK}/runner.py", BOX_WORK, str(memory_mb),
                                  str(int(timeout) + 1)]
        # Output goes to files in the workdir, so the child's 1 MB file-size limit caps it too
        # (a pipe has no limit); no stdin.
        out_f, err_f = Path(work, "stdout.txt"), Path(work, "stderr.txt")
        try:
            with out_f.open("w") as out_h, err_f.open("w") as err_h:
                p = subprocess.run(cmd, stdout=out_h, stderr=err_h, stdin=subprocess.DEVNULL,
                                   timeout=timeout, env={})   # no API keys
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {timeout} s"}
        stdout = out_f.read_text(errors="replace")
        p = subprocess.CompletedProcess(cmd, p.returncode, stdout, err_f.read_text(errors="replace"))
        # Past the 1 MB limit: Python ignores SIGXFSZ, so the write fails with EFBIG instead.
        if p.returncode != 0 and ("File too large" in p.stderr or p.returncode in (-25, 153)):
            return {"error": "output over 1 MB: print less, or return a summary in `result`"}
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
