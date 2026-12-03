"""Runs inside the sandbox child process. Not imported by anything; run_python starts it.

    python -I runner.py <workdir> <memory_mb> <cpu_seconds>

<workdir>/data.json holds the lap-truncated snapshot data, <workdir>/code.py the
agent's code. The code sees pandas as pd, numpy as np, and:
    laps          DataFrame, every completed lap so far (all drivers)
    drivers       DataFrame, standings at the current lap
    race_control  DataFrame, messages so far
    weather       DataFrame, one row per lap so far (air/track temp °C, humidity, rainfall); may be empty
    ego, lap, total_laps
plus any shared library functions. Setting `result = ...` returns it as JSON;
printed output comes back too.

It runs under bubblewrap, so the repo and home directory don't exist in here. As a
second layer, an audit hook blocks the network, subprocesses, and opening files outside
the workdir and Python's own libraries.
"""

import json
import os
import resource
import sys

WORK = os.path.realpath(sys.argv[1])
_MEM, _CPU = int(sys.argv[2]), int(sys.argv[3])
resource.setrlimit(resource.RLIMIT_AS, (_MEM * 2**20,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (_CPU, _CPU))
resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))
LIB_DIRS = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
BLOCKED = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.fork", "os.posix_spawn",
           "os.kill", "ctypes.", "shutil.rmtree", "os.remove", "os.rename", "os.rmdir", "pty.", "winreg.")

import numpy as np   # noqa: E402  imported before the hook so their own files load normally
import pandas as pd  # noqa: E402


def _make_hook(work: str, lib_dirs: tuple[str, ...], blocked: tuple[str, ...]):
    """The audit hook, with its settings held in the closure: agent code can't reach them by
    editing this module's globals (and bwrap holds the files even if it could)."""
    realpath, sep, fsdecode = os.path.realpath, os.sep, os.fsdecode
    wflags = os.O_WRONLY | os.O_RDWR | os.O_CREAT

    def allowed(path: str, writing: bool) -> bool:
        real = realpath(path)
        if real == work or real.startswith(work + sep):
            return True
        return not writing and any(real == d or real.startswith(d + sep) for d in lib_dirs)

    def hook(event, args):
        if event.startswith(blocked):
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = fsdecode(args[0])
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = any(c in mode for c in "wax+") or bool(flags & wflags)
            if not allowed(path, writing):
                raise PermissionError(f"sandbox: can't open {path}; only the snapshot data is available")
    return hook


def main() -> None:
    with open(os.path.join(WORK, "data.json")) as f:
        data = json.load(f)
    with open(os.path.join(WORK, "code.py")) as f:
        code = f.read()
    ns = {
        "pd": pd, "np": np,
        "laps": pd.DataFrame(data["laps"]), "drivers": pd.DataFrame(data["drivers"]),
        "race_control": pd.DataFrame(data["race_control"]),
        "weather": pd.DataFrame(data.get("weather", [])),
        "ego": data["ego"], "lap": data["lap"], "total_laps": data["total_laps"],
    }
    for src in data.get("library", []):          # shared functions, defined before the hook
        exec(compile(src["code"], f"<library:{src['name']}>", "exec"), ns)
    os.chdir(WORK)
    sys.addaudithook(_make_hook(WORK, tuple(sorted(LIB_DIRS)), BLOCKED))   # can't be removed once added
    exec(compile(code, "<agent code>", "exec"), ns)
    result = ns.get("result")
    if result is not None:
        sys.stdout.flush()
        print("\n__RESULT__" + json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
