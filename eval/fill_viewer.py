"""Run every driver in a race for the replay viewer: finishers to the flag, retirements up to their lap.

    python -m eval.fill_viewer 2026_budapest                                # every driver, free systems
    python -m eval.fill_viewer 2026_budapest --systems multi_agent          # needs an OpenRouter key
    python -m eval.fill_viewer 2026_budapest --driver PER --systems real multi_agent

Logs go to logs/viewer/ by default (viz/app.py -- --logs logs/viewer). A run that already has
a result there is skipped, so it's safe to rerun after a crash. These runs are for the viewer
and are never scored: eval.run is the evaluation.

- Classified finishers run the whole race.
- A driver who retired (results.parquet `dnf`) runs up to the lap they retired on; the viewer
  shows "no info" after that.
- DNS, DSQ, and retirements the simulator has no pace for (a lap-1 crash) are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.loader import read_race, read_weather
from eval.replay import load_system, replay, run_id_for
from sim.model import fit_race_model

RACES_DIR = Path("data/races")
FREE = ["real", "rule_based", "optimiser"]


def drivers_for(race_id: str, races_dir: Path | str = RACES_DIR, data=None) -> list[tuple[str, int | None]]:
    """[(driver, retire_after or None)] for everyone the simulator can run, in finishing order."""
    laps, rc, meta = data or read_race(race_id)
    model = fit_race_model(laps, meta, rc)
    results = pd.read_parquet(Path(races_dir) / race_id / "results.parquet")
    results = results.sort_values(["dnf", "position", "laps"], ascending=[True, True, False])
    last_lap = laps.groupby("driver")["lap"].max()
    out = []
    for r in results.itertuples():
        if r.dns or r.dsq or r.driver not in model.base or r.driver not in last_lap:
            continue
        out.append((r.driver, int(last_lap[r.driver]) if r.dnf else None))
    return out


def _done(path: Path) -> bool:
    if not path.exists():
        return False
    for line in reversed(path.read_text().splitlines()):
        try:
            if json.loads(line).get("final"):
                return True
        except json.JSONDecodeError:
            continue
    return False


def fill(race_id: str, systems: list[str], *, drivers: list[str] | None = None, log_dir: Path | str = "logs/viewer",
         seed: int = 0) -> list[dict]:
    data = read_race(race_id)
    weather = read_weather(race_id)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for driver, retire in drivers_for(race_id, data=data):
        if drivers and driver not in drivers:
            continue
        for system in systems:
            run_id = run_id_for(race_id, driver, system, seed)
            if _done(Path(log_dir) / f"{run_id}.jsonl"):
                continue
            kw = dict(laps=data[0], driver=driver) if system == "real" else {}
            try:
                r = replay(race_id, driver, load_system(system, **kw), seed=seed, log_dir=log_dir, data=data,
                           weather=weather, retire_after=retire)
            except Exception as e:             # one bad run shouldn't stop the rest
                print(f"{run_id}: FAILED {type(e).__name__}: {e}", flush=True)
                continue
            end = f"retired after lap {retire}" if retire else f"P{r['position']}"
            print(f"{run_id}: {end}, stops {r['stops']}", flush=True)
            results.append(r)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("race_id")
    p.add_argument("--systems", nargs="+", default=FREE)
    p.add_argument("--driver", nargs="+", help="only these drivers")
    p.add_argument("--log-dir", default="logs/viewer")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    fill(a.race_id, a.systems, drivers=a.driver, log_dir=a.log_dir, seed=a.seed)


if __name__ == "__main__":
    main()
