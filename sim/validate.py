"""Does the simulator reproduce real races? Replay every driver's real strategy and compare.

    python -m sim.validate 2026_spielberg 2026_budapest

For every classified finisher (lead lap or lapped) with a reliable pace model, their
real strategy is simulated from lap 2 to their last lap, penalties included, and
compared with their real time over the same laps. Then the simulated classification
(most laps first, then time) is compared with the official one in results.parquet.

Our car drives its real laps (sim/simulate.py), so the real strategy should come out at the
real time: this checks the bookkeeping (pit loss, penalties, traffic, safety cars) around them.
`--model-laps` checks the lap-time model itself instead: every lap of ours from the model, the
simulator before 2026-12-04 (median errors 1.6-10.7 s per race). No lap-to-lap noise either way.

Rival reactions are off by default here: with the real strategy, the real rivals' laps already
contain how they really reacted to it.

Reads results.parquet, which agents must never see; this is evaluation code.
"""

from __future__ import annotations

import argparse

import pandas as pd

from data.loader import RACES_DIR, read_race
from sim.model import fit_race_model
from sim.penalties import assign, time_penalties
from sim.simulate import real_strategy, simulate_laps, stop_laps


def validate(race_id: str, *, traffic: bool = True, reactive_rivals: bool = False,
             real_laps: bool = True) -> tuple[pd.DataFrame, dict]:
    laps, rc, meta = read_race(race_id)
    results = pd.read_parquet(RACES_DIR / race_id / "results.parquet")
    model = fit_race_model(laps, meta, rc)
    penalties = time_penalties(rc)
    finished = results[~results["dnf"] & ~results["dns"] & ~results["dsq"]]
    official = finished.set_index("driver")["position"]
    drivers = [d for d in official.index if d in model.base and d not in model.unreliable]

    rows, unsimulable = [], []
    for d in drivers:
        mine = laps[laps["driver"] == d].set_index("lap")
        last = int(mine.index.max())
        strategy = real_strategy(laps, d)
        # Real lap times already include penalties served at stops; add the ones paid at the flag.
        _, real_pending = assign(penalties, d, stop_laps(strategy))
        real = mine.loc[last, "lap_end"] - mine.loc[1, "lap_end"] + real_pending
        try:
            sim = simulate_laps(model, laps, d, strategy, to_lap=last, penalties=penalties,
                                traffic=traffic, reactive_rivals=reactive_rivals,
                                lap_noise=0.0, real_laps=real_laps).race_time
            # A penalty given after a lapped car's last lap (Zandvoort 2026 SAI) is past the run's end.
            sim += sum(p.seconds for p in penalties if p.driver == d and p.lap > last)
        except ValueError:          # stops on back-to-back laps (Spa 2026 HAD, PER): not simulable
            unsimulable.append(d)
            continue
        lap1 = mine.loc[1, "lap_end"]   # lap 1 is real in every run; the start decides it
        rows.append((d, last, real, sim, real_pending, lap1))
    df = pd.DataFrame(rows, columns=["driver", "laps", "real", "sim", "flag_pen", "lap1_end"])
    df["error"] = df["sim"] - df["real"]
    df["official"] = df["driver"].map(official).rank().astype(int)   # among drivers checked
    # Classification uses time from the start, so add back lap 1.
    df["real_pos"] = _classify(df.assign(t=df["lap1_end"] + df["real"]), "t")
    df["sim_pos"] = _classify(df.assign(t=df["lap1_end"] + df["sim"]), "t")
    summary = {
        "race_id": race_id,
        "drivers": len(df),
        "skipped": sorted(set(official.index) - set(drivers)),
        "unsimulable": unsimulable,
        "median_abs_error_s": float(df["error"].abs().median()),
        "max_abs_error_s": float(df["error"].abs().max()),
        "error_per_lap_s": float((df["error"].abs() / (df["laps"] - 1)).median()),
        "real_matches_official": int((df["real_pos"] == df["official"]).sum()),
        "order_spearman": float(df["official"].corr(df["sim_pos"], method="spearman")),
        "same_position": int((df["official"] == df["sim_pos"]).sum()),
        "within_1_position": int(((df["official"] - df["sim_pos"]).abs() <= 1).sum()),
    }
    return df.drop(columns="lap1_end").sort_values("official"), summary


def _classify(df: pd.DataFrame, time_col: str) -> pd.Series:
    """Positions by laps completed (more first), then time."""
    order = df.sort_values(["laps", time_col], ascending=[False, True]).index
    return pd.Series(range(1, len(df) + 1), index=order).reindex(df.index)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("race_id", nargs="+")
    p.add_argument("--no-traffic", action="store_true", help="let the ego drive through cars")
    p.add_argument("--reactive", action="store_true", help="let rivals cover the ego's stops")
    p.add_argument("--model-laps", action="store_true", help="the old simulator: every ego lap from the model")
    a = p.parse_args()
    for rid in a.race_id:
        df, s = validate(rid, traffic=not a.no_traffic, reactive_rivals=a.reactive, real_laps=not a.model_laps)
        print(f"===== {rid}: {s['drivers']} classified finishers checked (skipped, too few clean laps: {s['skipped']}; "
              f"stops on back-to-back laps: {s['unsimulable']})")
        print(df.round(1).to_string(index=False))
        n = s["drivers"]
        print(f"median |error| {s['median_abs_error_s']:.1f} s ({s['error_per_lap_s']:.3f} s/lap), max {s['max_abs_error_s']:.1f} s")
        print(f"real times + penalties reproduce the official order for {s['real_matches_official']}/{n}")
        print(f"sim vs official: Spearman {s['order_spearman']:.2f}, exact {s['same_position']}/{n}, "
              f"within 1 place {s['within_1_position']}/{n}")


if __name__ == "__main__":
    main()
