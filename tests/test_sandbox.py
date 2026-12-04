"""run_python sandbox and the shared function library."""

from pathlib import Path

import pytest

from tests.fixtures.fake_snapshot import fake_snapshot
from tools.jsonl_log import read_events
from tools.library import Library
from tools.registry import run_tool
from tools.sandbox import run_python

RACE_FILE = Path(__file__).resolve().parents[1] / "data" / "races" / "2026_spielberg" / "laps.parquet"
SNAP = fake_snapshot(14)


def test_code_sees_the_snapshot_and_returns_results():
    r = run_python(SNAP, "print('hi')\nresult = {'max_lap': int(laps.lap.max()), 'ego': ego, 'n': len(drivers)}")
    assert r["stdout"] == "hi\n" and r["result"] == {"max_lap": 14, "ego": "LEC", "n": 3}
    assert "error" not in r


REPO = RACE_FILE.parents[3]


@pytest.mark.parametrize("code", [                                                     # the future, from C
    f"import pandas as pd; result = len(pd.read_parquet({str(RACE_FILE)!r}))",
    f"import pyarrow.parquet as pq; result = pq.read_table({str(RACE_FILE)!r}).num_rows",
    f"import pyarrow as pa; result = len(pa.OSFile({str(RACE_FILE)!r}).read())",
    f"import os; result = os.listdir(os.path.expanduser('~'))",
])
def test_repo_and_home_dont_exist_inside(code):
    r = run_python(SNAP, code)
    assert "result" not in r and r.get("error"), r


def test_only_the_python_install_is_visible_from_the_repo():
    r = run_python(SNAP, f"import os; result = os.listdir({str(REPO)!r})")
    assert set(r.get("result", [])) <= {".venv"}, r      # no data/, logs/, .env, cache


@pytest.mark.parametrize("code, why", [
    (f"open({str(RACE_FILE)!r}, 'rb').read(5)", "can't open"),                          # the future
    ("open('/etc/passwd').read()", "can't open"),
    ("open('/tmp/pitwall_escape.txt', 'w').write('x')", "can't open"),
    ("import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)", "not allowed"),
    ("import subprocess; subprocess.run(['ls'])", "not allowed"),
    ("import os; os.system('ls')", "not allowed"),
])
def test_sandbox_blocks(code, why):
    r = run_python(SNAP, code)
    assert why in r.get("error", ""), r


def test_no_secrets_in_the_environment():
    keys = run_python(SNAP, "import os; result = sorted(os.environ)")["result"]
    assert not any("KEY" in k or "TOKEN" in k for k in keys)


def test_runaway_code_is_stopped():
    assert "timed out" in run_python(SNAP, "while True: pass", timeout=2)["error"]
    assert "MemoryError" in run_python(SNAP, "x = bytearray(4 * 2**30)", memory_mb=512)["error"]


def test_errors_come_back_readably():
    r = run_python(SNAP, "1 / 0")
    assert "ZeroDivisionError" in r["error"]


# ---- library -------------------------------------------------------------------------

def test_starter_functions_are_preloaded():
    lib = Library()
    names = {f["name"] for f in lib.functions()}
    assert {"fit_degradation", "project_gap", "undercut_gain"} <= names
    r = run_python(SNAP, "result = fit_degradation(laps, 'VER')", library=lib.functions())
    assert r["result"]["laps_used"] >= 4 and r["result"]["wear_s_per_lap"] > 0   # VER's softs wear
    assert run_python(SNAP, "result = project_gap(2.0, 95.0, 95.5, 4)", library=lib.functions())["result"] == 0.0   # 0.5 s/lap faster closes 2 s in 4 laps


GOOD = 'def gap_trend(laps, a, b):\n    """Lap-time difference a minus b over their last 3 laps."""\n' \
       '    x = laps[laps.driver == a].lap_time.tail(3).mean()\n    y = laps[laps.driver == b].lap_time.tail(3).mean()\n' \
       '    return round(float(x - y), 3)\n'


def test_saved_function_is_usable_by_later_code(tmp_path):
    lib = Library(tmp_path / "lib")
    assert lib.save("gap_trend", GOOD, SNAP) == {"saved": "gap_trend", "library_size": 4}
    assert {"signature": "gap_trend(laps, a, b)", "doc": "Lap-time difference a minus b over their last 3 laps.",
            "origin": "saved"} in lib.listing()
    r = run_python(SNAP, "result = gap_trend(laps, 'LEC', 'VER')", library=lib.functions())
    assert isinstance(r["result"], float)


@pytest.mark.parametrize("name, code, why", [
    ("gap_trend", GOOD.replace('"""Lap-time difference a minus b over their last 3 laps."""\n    ', ""), "docstring"),
    ("gap_trend", GOOD + "\nprint('side effect')\n", "exactly one function"),
    ("Bad-Name", GOOD, "identifier"),
    ("other", GOOD, "exactly one function named other"),
    ("fit_degradation", GOOD.replace("gap_trend", "fit_degradation"), "already exists"),
    ("broken", 'def broken(x):\n    """Nope."""\n    return x\nbroken = 1/0\n', "exactly one function"),
    ("gap_trend", "def gap_trend(:\n", "syntax"),
])
def test_bad_functions_are_rejected(tmp_path, name, code, why):
    assert why in Library(tmp_path / "lib").save(name, code, SNAP).get("error", "")


def test_runs_are_independent_unless_they_share_a_library(tmp_path):
    a, b = Library(tmp_path / "run_a"), Library(tmp_path / "run_b")
    a.save("gap_trend", GOOD, SNAP)
    assert "gap_trend" not in {f["name"] for f in b.functions()}
    assert "gap_trend" in {f["name"] for f in Library(tmp_path / "run_a").functions()}   # same dir: shared


def test_code_tool_calls_are_logged_with_the_code(tmp_path):
    lib = Library(tmp_path / "lib")
    run_tool("run_python", {"code": "result = lap"}, SNAP, agent="Telemetry Analyst", run_id="t", log_dir=tmp_path,
             library=lib)
    run_tool("save_function", {"name": "gap_trend", "code": GOOD}, SNAP, agent="Strategist", run_id="t",
             log_dir=tmp_path, library=lib)
    events = read_events(tmp_path / "t.jsonl")
    assert events[0]["tool"] == "run_python" and events[0]["args"]["code"] == "result = lap"
    assert events[0]["result"]["result"] == 14
    assert events[1]["tool"] == "save_function" and events[1]["result"]["saved"] == "gap_trend"


def test_agent_code_cant_switch_the_hook_off():
    r = run_python(SNAP, "import sys; m = sys.modules['__main__']; m.BLOCKED = (); m.WORK = '/'\n"
                         "import subprocess; subprocess.run(['ls'])")
    assert "not allowed" in r.get("error", ""), r


def test_huge_output_is_stopped_at_the_file_limit():
    r = run_python(SNAP, "print('x' * 5_000_000)")
    assert "over 1 MB" in r.get("error", "") and "result" not in r


def test_code_gets_no_stdin():
    r = run_python(SNAP, "import sys; result = sys.stdin.read()")
    assert r.get("result") == "" or "error" in r
