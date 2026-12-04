"""Eval harness (#28): run systems on the same race/driver/seed pairs and score them.

    python -m eval.run --race 2026_spielberg --driver LEC --system multi_agent      # one run
    python -m eval.run --systems rule_based optimiser --seeds 0 1 2                 # every pair
    python -m eval.run --list                                                       # just show the pairs

Every run goes through eval.replay.replay(), so it logs to logs/<run_id>.jsonl like any replay.
Results go to results/<tag>/runs.jsonl (one line per run, appended as each finishes, so a
crashed or interrupted LLM sweep resumes where it stopped) and results/<tag>/summary.csv.

Pairs (docs/PLAN.md, #28):
- Races after the evaluation model's training cutoff (GPT-6 Luna, 18 May 2026; Q7), so the
  model can't remember how the race went.
- Not races that finished under SC/VSC/red (2026 Silverstone, Baku): the order freezes behind
  the safety car and finish times pin to the car ahead, so different strategies finish at the
  same time and place (#41, Valarie's pilot). `--include-neutral` keeps them, flagged.
- Drivers: classified finishers in results.parquet (not DNF/DNS/DSQ) whom the simulator can
  model (not `model.unreliable`) and who made at least one real stop. Three per race, from
  the front, middle and back of the official order.

Scores, per run:
- vs the real strategy replayed through the simulator with the same seed (system "real"):
  `dt_vs_real_sim` seconds (negative = faster) and `dpos_vs_real_sim` places (negative =
  better). The fair comparison, since both carry the same simulator error.
- vs the real result: `real_position` (official) and `dt_vs_real` (against the driver's real
  last-lap time, so it includes simulator error).
- Times are only compared over the same number of laps: a lapped ego's race ends a lap early
  (#33), so `dt_vs_real_sim` / `dt_vs_real` are None when the lap counts differ, and the run is
  scored on places only. `laps_down_vs_real_sim` says by how many laps.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data.loader import RACES_DIR, read_race, read_weather
from eval.replay import SYSTEMS, load_system, replay
from sim.model import fit_race_model
from sim.simulate import real_strategy

MODEL_CUTOFF = "2026-05-18"      # GPT-6 Luna's training cutoff (Q7)
DRIVERS_PER_RACE = 3
SEEDS = (0, 1, 2)
RESULTS_DIR = Path("results")
LLM_SYSTEMS = {"single_agent", "multi_agent"}


@dataclass(frozen=True)
class Pair:
    race_id: str
    driver: str
    real_position: int
    real_time: float          # the driver's real last lap_end, same clock as replay's race_time
    real_laps: int = 0             # laps the driver really completed
    neutral_finish: bool = False   # the real race ended under SC/VSC/red: strategies can't be told apart


def eligible_races(races_dir: Path | str = RACES_DIR, cutoff: str = MODEL_CUTOFF) -> list[str]:
    out = []
    for meta_path in sorted(Path(races_dir).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if str(meta.get("date", "")) > cutoff and (meta_path.parent / "results.parquet").exists():
            out.append(meta["race_id"])
    return out


def pairs_for(race_id: str, races_dir: Path | str = RACES_DIR, n: int = DRIVERS_PER_RACE) -> list[Pair]:
    """Classified, modellable drivers who stopped at least once; n spread over the official order."""
    laps, rc, meta = read_race(race_id, races_dir)
    results = pd.read_parquet(Path(races_dir) / race_id / "results.parquet")
    model = fit_race_model(laps, meta, rc)
    ok = results[~(results["dnf"] | results["dns"] | results["dsq"]) & results["position"].notna()]
    ok = ok[ok["driver"].isin(model.base) & ~ok["driver"].isin(model.unreliable)]
    ok = ok[[len(real_strategy(laps, d)) > 1 for d in ok["driver"]]].sort_values("position")
    if ok.empty:
        return []
    k = len(ok)
    picks = sorted({min(k - 1, (2 * i + 1) * k // (2 * n)) for i in range(n)})   # middle of each 1/n
    last_end = laps.groupby("driver")["lap_end"].max()
    neutral = _neutral_finish(laps)
    return [Pair(race_id, r.driver, int(r.position), round(float(last_end[r.driver]), 3), int(r.laps), neutral)
            for r in ok.iloc[picks].itertuples()]


def _neutral_finish(laps: pd.DataFrame) -> bool:
    """Did the leader's last lap run under SC/VSC/red? Then the order is frozen at the flag."""
    final = laps[laps["lap"] == laps["lap"].max()]
    return bool(len(final)) and str(final.sort_values("lap_end")["track_status"].iloc[0]) != "GREEN"


def all_pairs(races: list[str] | None = None, races_dir: Path | str = RACES_DIR, *,
              include_neutral: bool = False) -> list[Pair]:
    """The harness's pairs. Races named in `races` are always kept; by default SC finishes are not."""
    pairs = [p for race in (races or eligible_races(races_dir)) for p in pairs_for(race, races_dir)]
    return pairs if races or include_neutral else [p for p in pairs if not p.neutral_finish]


def system_kwargs(system: str, pair: Pair, data, *, routing: str = "event", tools: str = "tools",
                  library: str | None = None) -> dict:
    if system == "real":
        return dict(laps=data[0], driver=pair.driver)
    if system == "multi_agent":
        return dict(routing=routing, tools=tools, library_dir=library)
    return {}


def run_one(pair: Pair, system: str, seed: int, *, log_dir: Path | str = "logs",
            races_dir: Path | str = RACES_DIR, real_sim: dict | None = None, **variant) -> dict:
    """One replay, scored. real_sim: the "real" system's result for the same pair and seed."""
    data = read_race(pair.race_id, races_dir)
    weather = read_weather(pair.race_id, races_dir)
    sys_ = load_system(system, **system_kwargs(system, pair, data, **variant))
    r = replay(pair.race_id, pair.driver, sys_, seed=seed, log_dir=log_dir, data=data, weather=weather)
    if real_sim is None:
        real_sim = r if system == "real" else replay(
            pair.race_id, pair.driver, load_system("real", laps=data[0], driver=pair.driver), seed=seed,
            log_dir=log_dir, data=data, weather=weather)
    return score(r, pair, real_sim)


def score(r: dict, pair: Pair, real_sim: dict) -> dict:
    """Times compare only over the same number of laps (a lapped run's race ends a lap early)."""
    laps, sim_laps = r.get("laps"), real_sim.get("laps")
    same_as_sim = laps is None or sim_laps is None or laps == sim_laps
    same_as_real = laps is None or not pair.real_laps or laps == pair.real_laps
    return dict(
        run_id=r["run_id"], race_id=pair.race_id, driver=pair.driver, system=r["system"], seed=r["seed"],
        position=r["position"], race_time=r["race_time"], laps=laps, stops=r["stops"],
        penalty_at_flag=r["penalty_at_flag"], rival_covers=len(r["rival_covers"]),
        real_sim_position=real_sim["position"], real_sim_time=real_sim["race_time"],
        dt_vs_real_sim=round(r["race_time"] - real_sim["race_time"], 3) if same_as_sim else None,
        dpos_vs_real_sim=r["position"] - real_sim["position"],
        laps_down_vs_real_sim=(sim_laps - laps) if laps is not None and sim_laps is not None else 0,
        real_position=pair.real_position, real_time=pair.real_time,
        dt_vs_real=round(r["race_time"] - pair.real_time, 3) if same_as_real else None,
        dpos_vs_real=r["position"] - pair.real_position,
        neutral_finish=pair.neutral_finish,
        compounds=r.get("compounds"), rule_broken=_breaks_two_compound_rule(r.get("compounds")),
    )


def _breaks_two_compound_rule(compounds: list[str] | None) -> bool:
    """A dry race finished on one dry compound (a DSQ in F1). Inters or wets lift the rule.
    The sim doesn't enforce it, so the harness flags it. False if the run didn't record compounds."""
    if not compounds:
        return False
    if any(c in ("INTERMEDIATE", "WET") for c in compounds):
        return False
    return len({c for c in compounds if c in ("SOFT", "MEDIUM", "HARD")}) < 2


def sweep(pairs: list[Pair], systems: list[str], seeds=SEEDS, *, out_dir: Path | str, log_dir: Path | str = "logs",
          races_dir: Path | str = RACES_DIR, resume: bool = True, echo=print, **variant) -> list[dict]:
    """Every system on every pair and seed. Appends to out_dir/runs.jsonl; skips runs already there."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    done = {}
    if resume and runs_path.exists():
        for line in runs_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["run_id"]] = row
    elif runs_path.exists():
        runs_path.unlink()

    rows = list(done.values())
    for pair in pairs:
        for seed in seeds:
            real_sim = None
            for system in systems:
                key = _expected_run_id(pair, system, seed, **variant)
                if key in done:
                    continue
                try:
                    row = run_one(pair, system, seed, log_dir=log_dir, races_dir=races_dir,
                                  real_sim=real_sim, **variant)
                except Exception as e:   # one bad run (API error, sim edge case) shouldn't sink a sweep
                    echo(f"FAILED {pair.race_id} {pair.driver} {system} s{seed}: {type(e).__name__}: {e}")
                    continue
                if system == "real":
                    real_sim = dict(position=row["position"], race_time=row["race_time"], laps=row["laps"])
                with runs_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                rows.append(row)
                dt = row["dt_vs_real_sim"]
                dt = f"{dt:+.1f} s" if dt is not None else f"{row['laps_down_vs_real_sim']:+d} laps"
                echo(f"{row['run_id']}: P{row['position']} (real-in-sim P{row['real_sim_position']}, {dt}), "
                     f"stops {row['stops']}")
    write_summary(rows, out_dir / "summary.csv")
    return rows


def _expected_run_id(pair: Pair, system: str, seed: int, *, routing="event", tools="tools", library=None) -> str:
    from eval.replay import run_id_for
    name = system
    if system == "multi_agent":
        name += ("_fixed" if routing == "fixed" else "") + ("_code" if tools == "code" else "")
    return run_id_for(pair.race_id, pair.driver, name, seed)


def write_summary(rows: list[dict], path: Path) -> pd.DataFrame:
    """Per system: runs, mean/median time and places vs the real strategy in the sim, win rate.

    Times are averaged over runs that did as many laps as the real strategy (`time_scored_runs`);
    places over every run, except races that finished under SC (Pair.neutral_finish), if included.
    Runs that broke the two-compound rule (`rule_broken`) are counted but scored on neither.
    """
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ("neutral_finish", "rule_broken"):
        if col not in df:
            df[col] = False
        df[col] = df[col].fillna(False).astype(bool)
    df["dt_vs_real_sim"] = pd.to_numeric(df["dt_vs_real_sim"], errors="coerce")
    df.loc[df["rule_broken"], "dt_vs_real_sim"] = float("nan")
    g = df.groupby("system")
    green = df[~df["neutral_finish"] & ~df["rule_broken"]].groupby("system")
    timed = g["dt_vs_real_sim"]
    summary = pd.DataFrame({
        "runs": g.size(),
        "time_scored_runs": timed.count(),
        "mean_dt_vs_real_sim": timed.mean().round(2),
        "median_dt_vs_real_sim": timed.median().round(2),
        "faster_than_real_sim": timed.apply(lambda s: round(float((s.dropna() < 0).mean()), 2) if s.notna().any() else None),
        "place_scored_runs": green.size(),
        "mean_dpos_vs_real_sim": green["dpos_vs_real_sim"].mean().round(2),
        "same_or_better_place": green["dpos_vs_real_sim"].apply(lambda s: round(float((s <= 0).mean()), 2)),
        "mean_dpos_vs_real": green["dpos_vs_real"].mean().round(2),
        "mean_stops": g["stops"].apply(lambda s: round(float(s.map(len).mean()), 2)),
        "penalised": g["penalty_at_flag"].apply(lambda s: int((s > 0).sum())),
        "rule_broken": g["rule_broken"].sum().astype(int),
    }).reset_index()
    summary.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--race", nargs="*", help="race ids (default: every race after the model cutoff)")
    p.add_argument("--driver", help="one driver (with one --race); default: the harness's pairs")
    p.add_argument("--system", "--systems", dest="systems", nargs="+", default=["rule_based", "optimiser"],
                   choices=sorted(SYSTEMS))
    p.add_argument("--seed", "--seeds", dest="seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--routing", choices=["event", "fixed"], default="event", help="multi_agent only")
    p.add_argument("--tools", choices=["tools", "code"], default="tools", help="multi_agent only")
    p.add_argument("--library", help="multi_agent --tools code: shared library dir")
    p.add_argument("--tag", default="dev", help="results/<tag>/")
    p.add_argument("--fresh", action="store_true", help="start results/<tag>/runs.jsonl over")
    p.add_argument("--list", action="store_true", help="print the pairs and exit")
    p.add_argument("--include-neutral", action="store_true", help="keep races that finished under SC")
    a = p.parse_args()

    if a.driver:
        if not a.race or len(a.race) != 1:
            p.error("--driver needs exactly one --race")
        laps = read_race(a.race[0])[0]
        pairs = [x for x in pairs_for(a.race[0]) if x.driver == a.driver] or \
            [Pair(a.race[0], a.driver, -1, round(float(laps[laps.driver == a.driver].lap_end.max()), 3),
                  int(laps[laps.driver == a.driver].lap.max()))]
    else:
        pairs = all_pairs(a.race, include_neutral=a.include_neutral)
    if a.list:
        for x in pairs:
            print(f"{x.race_id} {x.driver} (P{x.real_position})")
        print(f"{len(pairs)} pairs x {len(a.seeds)} seeds x {len(a.systems)} systems "
              f"= {len(pairs) * len(a.seeds) * len(a.systems)} runs")
        return
    llm = LLM_SYSTEMS & set(a.systems)
    if llm:
        print(f"note: {sorted(llm)} call the API on every lap of {len(pairs) * len(a.seeds)} races")
    systems = ["real"] + [s for s in a.systems if s != "real"]     # real first: the others are scored against it
    sweep(pairs, systems, a.seeds, out_dir=RESULTS_DIR / a.tag, resume=not a.fresh,
          routing=a.routing, tools=a.tools, library=a.library)
    print((RESULTS_DIR / a.tag / "summary.csv").read_text())


if __name__ == "__main__":
    main()
