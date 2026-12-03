"""Lap-time model fitted from one race: the simulator's picture of "the real world".

    lap_time = base[driver] + offset[compound] + wear[compound] * tyre_age
               + fuel_per_lap * laps_remaining

- base: the driver's pace on fresh mediums with an empty tank (car + driver).
- offset: compound pace relative to MEDIUM (negative = faster).
- wear: seconds lost per lap of tyre age (degradation).
- fuel_per_lap: seconds a lap of fuel costs; cars get faster as fuel burns off.
- pit_loss: extra time of a stop, measured on the in-lap plus the out-lap (most
  of it lands on the out-lap, because the timing line is before the pit box).
- pass_d50, pass_scale: how hard the track is to pass on. The chance that a car
  starting a lap within a second behind another gets past is
  1 / (1 + exp(-(pace_advantage - pass_d50) / pass_scale)), fitted from the real
  passes in the race. It covers how many real passing spots the track has
  without modelling corners.

The fit uses the whole race. That is fine here: the simulator plays the real
world, and agents never see it. Anything agents use must be fitted from laps
so far (see the lookahead rule in CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from sim.penalties import time_penalties

BASELINE = "MEDIUM"           # compound offsets are relative to this one
OUTLIER_S = 3.0               # drop clean laps this much slower than the driver's median
DRY_ORDER = ["SOFT", "MEDIUM", "HARD"]
MIN_LAPS_PER_COMPOUND = 15    # fewer clean laps than this and the compound isn't fitted
MIN_LAPS_PER_DRIVER = 10      # fewer and the driver's pace is flagged unreliable
BATTLE_GAP_S = 1.0            # a lap started this close behind another car is a passing chance
MIN_PASSES = 8                # fewer real passes than this and the pass curve falls back to defaults
DEFAULT_PASS_D50, DEFAULT_PASS_SCALE = 0.9, 0.25


@dataclass(frozen=True)
class RaceModel:
    race_id: str
    total_laps: int
    base: dict[str, float]
    offset: dict[str, float]
    wear: dict[str, float]
    fuel_per_lap: float
    pit_loss: float
    pit_in_share: float                 # fraction of pit_loss that lands on the in-lap
    fit_laps: int                       # clean laps the fit used
    rmse: float                         # in-sample error on those laps, seconds
    stops_used: int                     # pit stops pit_loss was measured from
    unreliable: list[str] = field(default_factory=list)  # drivers with too few clean laps
    notes: list[str] = field(default_factory=list)
    pass_d50: float = DEFAULT_PASS_D50     # s/lap faster for a 50% chance of passing this lap
    pass_scale: float = DEFAULT_PASS_SCALE # how quickly the chance rises around pass_d50
    battles_used: int = 0                  # laps the pass curve was fitted from

    def pass_chance(self, pace_advantage: float) -> float:
        """Chance a car this much faster (s/lap) gets past the car ahead within one lap."""
        return float(1 / (1 + np.exp(-(pace_advantage - self.pass_d50) / self.pass_scale)))

    def lap_time(self, driver: str, compound: str, tyre_age: int, lap: int) -> float:
        """Predicted green-flag lap time, without any pit loss."""
        if compound not in self.wear:
            raise ValueError(f"no fitted model for {compound} in {self.race_id}; fitted: {sorted(self.wear)}")
        return (self.base[driver] + self.offset[compound] + self.wear[compound] * tyre_age
                + self.fuel_per_lap * (self.total_laps - lap))


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Laps fit for a pace model: accurate, and not far off the driver's normal pace.
    Laps in traffic stay in: fitting from clean air only made every driver too fast
    (real races cost more than the simulator's traffic model takes off).

    The outlier cut catches what is_accurate misses, e.g. pit-lane visits without a
    tyre change (penalties) that OpenF1 doesn't mark as pit laps.
    """
    acc = laps[laps["is_accurate"] & laps["lap_time"].notna()].copy()
    median = acc.groupby("driver")["lap_time"].transform("median")
    return acc[acc["lap_time"] <= median + OUTLIER_S]


def fit_race_model(laps: pd.DataFrame, meta: dict, race_control: pd.DataFrame | None = None) -> RaceModel:
    """Fit the lap-time model. Pass race_control so stops that served a penalty
    don't inflate the measured pit loss."""
    total = int(meta["total_laps"])
    notes = []
    clean = clean_laps(laps)

    counts = clean["compound"].value_counts()
    compounds = sorted(c for c, n in counts.items() if n >= MIN_LAPS_PER_COMPOUND and c != "UNKNOWN")
    skipped = sorted(set(counts.index) - set(compounds))
    if skipped:
        notes.append(f"not fitted (too few clean laps): {skipped}")
    if BASELINE not in compounds:
        raise ValueError(f"{meta['race_id']}: no {BASELINE} laps to anchor the compound offsets")
    clean = clean[clean["compound"].isin(compounds)]
    drivers = sorted(clean["driver"].unique())

    # One least-squares fit for everything. Fuel and tyre age separate because
    # tyre age resets at every stop while laps remaining keeps falling.
    cols = [f"base:{d}" for d in drivers]
    cols += [f"offset:{c}" for c in compounds if c != BASELINE]
    cols += [f"wear:{c}" for c in compounds]
    cols += ["fuel"]
    X = np.zeros((len(clean), len(cols)))
    idx = {c: i for i, c in enumerate(cols)}
    for row, r in enumerate(clean.itertuples()):
        X[row, idx[f"base:{r.driver}"]] = 1
        if r.compound != BASELINE:
            X[row, idx[f"offset:{r.compound}"]] = 1
        X[row, idx[f"wear:{r.compound}"]] = r.tyre_age
        X[row, idx["fuel"]] = total - r.lap
    y = clean["lap_time"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rmse = float(np.sqrt(np.mean((X @ coef - y) ** 2)))

    base = {d: float(coef[idx[f"base:{d}"]]) for d in drivers}
    offset = {c: (0.0 if c == BASELINE else float(coef[idx[f"offset:{c}"]])) for c in compounds}
    wear = {c: float(coef[idx[f"wear:{c}"]]) for c in compounds}
    # A dry compound some cars ran, but too little to fit: any team could still fit it, so it
    # borrows the nearest fitted compound's numbers instead of being impossible to simulate.
    for c in skipped:
        if c in DRY_ORDER and c not in offset:
            near = min((f for f in compounds if f in DRY_ORDER),
                       key=lambda f: (abs(DRY_ORDER.index(f) - DRY_ORDER.index(c)), -DRY_ORDER.index(f)))
            offset[c], wear[c] = offset[near], wear[near]
            notes.append(f"{c} uses {near}'s offset and wear (too few clean laps to fit its own)")
    fuel = float(coef[idx["fuel"]])
    for c, w in wear.items():
        if w < 0:
            notes.append(f"{c} wear came out negative ({w:.3f} s/lap): track evolution or too little data")
    if not 0.0 < fuel < 0.12:
        notes.append(f"fuel effect {fuel:.3f} s/lap is outside the usual 0.02-0.08 range")

    per_driver = clean["driver"].value_counts()
    unreliable = sorted(d for d in laps["driver"].unique() if per_driver.get(d, 0) < MIN_LAPS_PER_DRIVER)
    if unreliable:
        notes.append(f"too few clean laps for a reliable pace: {unreliable}")

    model = RaceModel(meta["race_id"], total, base, offset, wear, fuel, 0.0, 0.0, len(clean), rmse, 0, unreliable, notes)
    skip = set()
    if race_control is not None:
        for p in time_penalties(race_control):
            stops = laps[(laps["driver"] == p.driver) & laps["pit_in"] & (laps["lap"] > p.lap)]["lap"]
            if len(stops):
                skip.add((p.driver, int(stops.min())))
    pit_loss, in_share, stops = _pit_loss(laps, model, skip)
    model = replace(model, pit_loss=pit_loss, pit_in_share=in_share, stops_used=stops)
    d50, scale, battles, passes = _pass_curve(laps, model)
    if passes < MIN_PASSES:
        notes.append(f"only {passes} real passes; pass curve uses defaults")
        d50, scale = DEFAULT_PASS_D50, DEFAULT_PASS_SCALE
    return replace(model, pass_d50=d50, pass_scale=scale, battles_used=battles)


def battles(laps: pd.DataFrame, model: RaceModel) -> pd.DataFrame:
    """Green laps a car started within BATTLE_GAP_S behind another on the same lap:
    the model's pace advantage of the car behind, and whether it got past by the line."""
    def usable(r):
        return (r.driver in model.base and r.driver not in model.unreliable and r.compound in model.wear
                and r.track_status == "GREEN" and not r.pit_in and not r.pit_out and r.lap > 1)

    rows = []
    start = laps.assign(start=laps["lap_end"] - laps["lap_time"])
    for lap, g in start.groupby("lap"):
        g = list(g.sort_values("start").itertuples())
        for a, b in zip(g, g[1:]):
            if b.start - a.start > BATTLE_GAP_S or not usable(a) or not usable(b):
                continue
            adv = (model.lap_time(a.driver, a.compound, a.tyre_age, lap)
                   - model.lap_time(b.driver, b.compound, b.tyre_age, lap))
            rows.append((lap, b.driver, a.driver, adv, b.lap_end < a.lap_end))
    return pd.DataFrame(rows, columns=["lap", "behind", "ahead", "advantage", "passed"])


def _pass_curve(laps: pd.DataFrame, model: RaceModel) -> tuple[float, float, int, int]:
    """Maximum-likelihood fit of the logistic pass curve (grid search; two parameters)."""
    b = battles(laps, model)
    if b.empty:
        return DEFAULT_PASS_D50, DEFAULT_PASS_SCALE, 0, 0
    x, y = b["advantage"].to_numpy(), b["passed"].to_numpy()
    best, best_ll = (DEFAULT_PASS_D50, DEFAULT_PASS_SCALE), -np.inf
    for d50 in np.arange(0.0, 2.51, 0.05):
        for scale in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            p = np.clip(1 / (1 + np.exp(-(x - d50) / scale)), 1e-6, 1 - 1e-6)
            ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
            if ll > best_ll:
                best, best_ll = (float(d50), scale), ll
    return best[0], best[1], len(b), int(y.sum())


def _pit_loss(laps: pd.DataFrame, model: RaceModel, skip: set = frozenset()) -> tuple[float, float, int]:
    """Median extra time of a green-flag tyre stop, (in-lap + out-lap) minus predicted,
    and the median share of it that lands on the in-lap."""
    by = laps.set_index(["driver", "lap"])
    losses, in_shares = [], []
    for r in laps[laps["pit_in"]].itertuples():
        out = by.loc[(r.driver, r.lap + 1)] if (r.driver, r.lap + 1) in by.index else None
        if out is None or out["stint"] == r.stint:          # retired, or no tyre change (penalty)
            continue
        if r.track_status != "GREEN" or out["track_status"] != "GREEN":
            continue                                          # SC/VSC stops are cheaper; measured separately later
        if r.driver not in model.base or r.compound not in model.wear or out["compound"] not in model.wear:
            continue
        if pd.isna(r.lap_time) or pd.isna(out["lap_time"]):
            continue
        if r.driver in model.unreliable or (r.driver, r.lap) in skip:
            continue
        in_extra = r.lap_time - model.lap_time(r.driver, r.compound, r.tyre_age, r.lap)
        out_extra = out["lap_time"] - model.lap_time(r.driver, out["compound"], out["tyre_age"], r.lap + 1)
        losses.append(in_extra + out_extra)
        in_shares.append(in_extra / (in_extra + out_extra))
    if not losses:
        return float("nan"), float("nan"), 0
    return float(np.median(losses)), float(np.clip(np.median(in_shares), 0, 1)), len(losses)
