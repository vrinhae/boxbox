"""How well does the Rival Modeler predict real teams' pit stops?

    python -m eval.rival_score logs/            # every multi-agent log in the folder

Each Rival Modeler reply gives, for cars near ours, `p_pit_next_3_laps` at the end of lap N.
The outcome is whether that car really changed tyres with an in-lap on lap N+1, N+2 or N+3. In
our replays every rival drives its real laps, so these are predictions about real stops, made
without seeing later laps. Two exceptions are left out: a rival that covered our stop (its stop
was moved: `rival_covers` in the log), from that stop on; and a car that retired before lap N+3.

Compared against two baselines that see the same moment:
- base rate: always the share of (car, lap) moments followed by a stop in our races;
- tyre model: logistic regression on tyre age, compound, laps left, stops made, one dry compound
  so far, and SC/VSC/red on lap N, fitted on the other races only (leave one race out).

Also scored: the Rival Modeler recalibrated (what it said mapped to how often stops followed,
fitted on the other races only), since an LLM can rank well while its numbers run hot.

Scores: Brier (mean squared error of the probability; lower is better), Brier skill against the
base rate (share of its error removed; 0 = no better), AUC (chance a moment followed by a stop is
ranked above one that isn't; 0.5 = guessing), calibration by bin, and how many real stops the
Rival Modeler saw coming (p >= 0.5 within the 3 laps before, among stops it was asked about).

Reads the races' real laps, which agents never see; this is evaluation code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.loader import read_race

HORIZON = 3
DRY = ("SOFT", "MEDIUM", "HARD")
NEUTRAL = {"SC", "VSC", "RED"}


def stop_laps(laps: pd.DataFrame) -> dict[str, set[int]]:
    """In-laps of every real tyre change: a new stint starts on the next lap."""
    out = {}
    for d, g in laps.sort_values("lap").groupby("driver"):
        st = g.set_index("lap")["stint"]
        out[d] = {int(lap) for lap in st.index[:-1] if st.get(lap + 1, st[lap]) != st[lap]}
    return out


def moments(race_id: str) -> pd.DataFrame:
    """Every (car, lap N) with the baseline's features and whether a stop followed."""
    laps, _, meta = read_race(race_id)
    total = int(meta["total_laps"])
    stops, last = stop_laps(laps), laps.groupby("driver")["lap"].max()
    rows = []
    for d, g in laps.sort_values("lap").groupby("driver"):
        used = set()
        for r in g.itertuples():
            if r.compound in DRY:
                used.add(r.compound)
            n = int(r.lap)
            if n + HORIZON > min(total, last[d]):
                continue
            rows.append(dict(race_id=race_id, driver=d, lap=n, tyre_age=float(r.tyre_age),
                             compound=r.compound, laps_left=total - n,
                             stops=sum(s < n for s in stops[d]), one_dry=len(used) <= 1,
                             neutral=r.track_status in NEUTRAL,
                             stopped=any(n < s <= n + HORIZON for s in stops[d])))
    return pd.DataFrame(rows)


def _features(m: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.ones(len(m)), m["tyre_age"] / 20, (m["tyre_age"] / 20) ** 2,
        *[(m["compound"] == c).astype(float) for c in ("SOFT", "HARD")],
        m["laps_left"] / 50, m["stops"], m["one_dry"].astype(float),
        (m["one_dry"] & (m["laps_left"] < 20)).astype(float), m["neutral"].astype(float)])


def _fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-2, iters: int = 50) -> np.ndarray:
    """Newton's method with a small ridge penalty (no intercept penalty)."""
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y) + pen * w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def tyre_model(all_moments: pd.DataFrame) -> pd.Series:
    """Leave-one-race-out predictions of the tyre model for every moment."""
    out = pd.Series(np.nan, index=all_moments.index)
    for race in all_moments["race_id"].unique():
        train, test = all_moments[all_moments.race_id != race], all_moments[all_moments.race_id == race]
        w = _fit_logistic(_features(train), train["stopped"].to_numpy(float))
        out[test.index] = 1 / (1 + np.exp(-_features(test) @ w))
    return out


def recalibrated(df: pd.DataFrame) -> pd.Series:
    """The Rival Modeler's probabilities mapped to how often stops really followed (logistic on
    the log-odds of what it said), fitted on the other races only."""
    out = pd.Series(np.nan, index=df.index)
    z = np.log(np.clip(df["p"], 0.01, 0.99) / (1 - np.clip(df["p"], 0.01, 0.99)))
    X = np.column_stack([np.ones(len(df)), z])
    for race in df["race_id"].unique():
        train = (df["race_id"] != race).to_numpy()
        w = _fit_logistic(X[train], df["stopped"].to_numpy(float)[train])
        out[~train] = 1 / (1 + np.exp(-X[~train] @ w))
    return out


def predictions(log: Path) -> list[dict]:
    """The Rival Modeler's probabilities in one run's log, with covered rivals' laps left out."""
    rows, covered = [], {}
    for line in log.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "lap_state":
            for c in e.get("rival_covers") or []:
                covered.setdefault(c["rival"], c["ego_stop"])
        if e.get("event") != "agent_msg" or e.get("agent") != "Rival Modeler" or not e.get("content"):
            continue
        try:
            threats = json.loads(e["content"]).get("threats", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        for t in threats:
            p = t.get("p_pit_next_3_laps")
            if isinstance(p, (int, float)) and t.get("driver"):
                rows.append(dict(run_id=e["run_id"], race_id=e["race_id"], lap=int(e["lap"]),
                                 driver=t["driver"], p=float(min(max(p, 0), 1))))
    # A rival that covered our stop has its stop moved from then on; the last reply on a lap counts.
    out = {}
    for r in rows:
        if r["driver"] in covered and r["lap"] >= covered[r["driver"]] - HORIZON:
            continue
        out[(r["run_id"], r["lap"], r["driver"])] = r
    return list(out.values())


def auc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score(log_dir: Path) -> dict:
    preds = [r for f in sorted(log_dir.glob("*_multi_agent*.jsonl")) for r in predictions(f)]
    if not preds:
        raise SystemExit(f"no Rival Modeler predictions in {log_dir}")
    races = sorted({r["race_id"] for r in preds})
    m = pd.concat([moments(r) for r in races], ignore_index=True)
    m["tyre_p"] = tyre_model(m)
    base = float(m["stopped"].mean())
    df = pd.DataFrame(preds).merge(m, on=["race_id", "driver", "lap"], how="inner")
    y = df["stopped"].to_numpy(float)
    df["recal_p"] = recalibrated(df)
    out = {"predictions": len(df), "runs": int(df["run_id"].nunique()), "races": races,
           "stop_share": round(float(y.mean()), 3), "base_rate_all_moments": round(base, 3)}
    for name, p in (("rival_modeler", df["p"].to_numpy()), ("rival_modeler_recalibrated", df["recal_p"].to_numpy()),
                    ("tyre_model", df["tyre_p"].to_numpy()),
                    ("base_rate", np.full(len(df), base))):
        brier = float(np.mean((p - y) ** 2))
        out[name] = dict(brier=round(brier, 4), auc=round(auc(p, y), 3))
    ref = out["base_rate"]["brier"]
    for name in ("rival_modeler", "rival_modeler_recalibrated", "tyre_model"):
        out[name]["skill_vs_base_rate"] = round(1 - out[name]["brier"] / ref, 3)
    bins = pd.cut(df["p"], [0, 0.1, 0.3, 0.5, 0.7, 1.0], include_lowest=True)
    out["calibration"] = [dict(bin=str(b), n=int(len(g)), said=round(float(g["p"].mean()), 2),
                               happened=round(float(g["stopped"].mean()), 2))
                          for b, g in df.groupby(bins, observed=True)]
    # Real stops it was asked about in the 3 laps before: did it say >= 0.5 at least once?
    stops = df[df["stopped"]].groupby(["run_id", "driver"])
    seen = []
    for (_, d), g in stops:
        laps = sorted(g["lap"])
        # group the moments by the stop they lead to (moments more than HORIZON apart are different stops)
        groups, cur = [], [laps[0]]
        for lap in laps[1:]:
            (cur.append(lap) if lap - cur[-1] <= HORIZON else (groups.append(cur), cur := [lap]))
        groups.append(cur)
        for grp in groups:
            seen.append(bool((g[g["lap"].isin(grp)]["p"] >= 0.5).any()))
    out["stops_asked_about"] = len(seen)
    out["stops_seen_coming"] = int(sum(seen))
    false = df[(df["p"] >= 0.5) & ~df["stopped"]]
    out["said_likely_but_no_stop"] = int(len(false))
    out["said_likely"] = int((df["p"] >= 0.5).sum())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log_dir", nargs="+", type=Path)
    a = p.parse_args()
    for d in a.log_dir:
        print(json.dumps(score(d), indent=1))


if __name__ == "__main__":
    main()
