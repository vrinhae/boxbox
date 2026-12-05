"""Starting numbers for the agents' tyre model from last year's race at the same track.

Before any laps are run, fit_pace (tools/strategy.py) leans on its starting numbers: how much
faster or slower each tyre is, how fast it wears, fuel, and what a stop costs. Generic F1 values
are far off at some tracks (Monza 2026: hards wear half as fast and a stop costs 32 s, not 22 s),
and with an early red flag the tyre choice has to be made on those numbers alone. A real team
knows last year's race before the start, so we start from that: the same model fitted on the
whole of last year's race at this track. Tracks new this year (Madrid) keep the generic values.

    python -m tools.track_priors build data/cache/races2025      # fit every race folder there

writes tools/track_priors.json (the fitted numbers only; last year's laps are not committed).
A race that had wet tyres gives no stop cost (its stops were crossovers in changing grip).
A track's numbers are used only for a later season than the race they came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PRIORS_FILE = Path(__file__).with_name("track_priors.json")
MIN_COMPOUND_LAPS = 30      # a tyre needs this many clean laps last year to replace the generic numbers
DRY = ("SOFT", "MEDIUM", "HARD")


def track_of(race_id: str) -> tuple[int, str]:
    """(season, track) from a race id like "2026_monza"; season 0 if the id has none (test races)."""
    year, _, track = race_id.partition("_")
    return (int(year), track) if year.isdigit() else (0, race_id)


def load() -> dict:
    return json.loads(PRIORS_FILE.read_text()) if PRIORS_FILE.exists() else {}


def for_race(race_id: str, generic: dict, priors: dict | None = None) -> tuple[dict, str | None]:
    """(starting numbers, the race they came from or None) for a race: last year's numbers at this
    track where it gave enough laps, the generic ones elsewhere."""
    year, track = track_of(race_id)
    entry = (load() if priors is None else priors).get(track)
    out = {"offset": dict(generic["offset"]), "wear": dict(generic["wear"]),
           "fuel": generic["fuel"], "pit_loss": generic["pit_loss"]}
    if not entry or not year or track_of(entry["from"])[0] >= year:
        return out, None
    for c in DRY:
        if entry["laps_per_compound"].get(c, 0) >= MIN_COMPOUND_LAPS:
            out["wear"][c] = entry["wear"][c]
            if c != "MEDIUM":
                out["offset"][c] = entry["offset"][c]
    if entry["laps_per_compound"].get("MEDIUM", 0) < MIN_COMPOUND_LAPS:
        out["offset"] = dict(generic["offset"])        # offsets are relative to MEDIUM: need it seen
    out["fuel"] = entry["fuel"]
    if entry.get("pit_loss") is not None:
        out["pit_loss"] = entry["pit_loss"]
    return out, entry["from"]


def fit_race(race_id: str, races_dir: Path) -> dict:
    """The tyre model fitted on a whole race, with the generic starting numbers (none of its own)."""
    from data.loader import read_race
    from data.state import get_state
    from tools.analysis import pit_loss_seen
    from tools.strategy import fit_pace
    laps, _, meta = read_race(race_id, races_dir)
    last = laps.groupby("driver")["lap"].max()
    ego = str(last.idxmax())
    snap = get_state(race_id, int(last[ego]), ego, races_dir=races_dir)
    m = fit_pace(snap, track_priors=False)
    seen = pit_loss_seen(snap)
    wet = bool(laps["compound"].isin(["INTERMEDIATE", "WET"]).any())
    return {"from": race_id,
            "offset": {c: round(v, 3) for c, v in m.offset.items()},
            "wear": {c: round(v, 4) for c, v in m.wear.items()},
            "fuel": round(m.fuel, 4),
            # stops in a race that had wet tyres include crossover stops in changing grip: not a dry stop's cost
            "pit_loss": round(float(seen["median_loss_s"]), 1) if seen.get("stops_seen", 0) >= 2 and not wet else None,
            "wet_race": wet,
            "green_stops_seen": int(seen.get("stops_seen", 0)),
            "laps_per_compound": m.laps_per_compound}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["build"])
    p.add_argument("races_dir", type=Path)
    a = p.parse_args()
    out = load()
    for folder in sorted(a.races_dir.iterdir()):
        if (folder / "meta.json").exists():
            entry = fit_race(folder.name, a.races_dir)
            out[track_of(folder.name)[1]] = entry
            print(folder.name, json.dumps({k: entry[k] for k in ("wear", "offset", "pit_loss")}))
    PRIORS_FILE.write_text(json.dumps(dict(sorted(out.items())), indent=1) + "\n")
    print(f"wrote {PRIORS_FILE}")


if __name__ == "__main__":
    main()
