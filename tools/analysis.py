"""Number-crunching tools for the analyst agents. Snapshot in, small dicts out: no lookahead.

stint_pace     tyre wear on a driver's current stint: slope, confidence, cliff flag
rival_summary  nearby cars: gap, tyres, recent pace, typical stint lengths so far
pit_loss_seen  what green-flag stops have cost in this race so far
"""

from __future__ import annotations

import numpy as np

from data.schema import Compound, LapSnapshot

FUEL_S_PER_LAP = 0.04   # assumed fuel burn-off gain per lap; typical F1 figure, not fitted
DRY = (Compound.SOFT, Compound.MEDIUM, Compound.HARD)


def _clean(laps):
    return [r for r in laps if r.is_accurate and r.lap_time is not None]


def stint_pace(snap: LapSnapshot, driver: str | None = None) -> dict:
    """Tyre wear on `driver`'s current stint (default: us) from clean laps so far."""
    driver = driver or snap.ego_driver
    me = snap.driver(driver)
    laps = [r for r in _clean(snap.laps_for(driver)) if r.stint == me.stint]
    out = {"driver": driver, "compound": me.compound.value, "tyre_age": me.tyre_age, "clean_laps": len(laps)}
    if len(laps) < 4:
        return out | {"note": "fewer than 4 clean laps on this set: too early to fit wear", "confidence": "none"}
    age = np.array([r.tyre_age for r in laps], float)
    t = np.array([r.lap_time for r in laps], float)
    # Laps get faster as fuel burns, which hides wear; add the assumed fuel gain back.
    corrected = t + FUEL_S_PER_LAP * (np.array([r.lap for r in laps]) - laps[0].lap)
    slope, intercept = np.polyfit(age, corrected, 1)
    resid = corrected - (slope * age + intercept)
    sd = float(resid.std(ddof=2)) if len(laps) > 2 else 0.0
    se = sd / float(np.sqrt(((age - age.mean()) ** 2).sum())) if len(laps) > 2 else float("inf")
    recent = resid[-3:].mean()
    cliff = len(laps) >= 7 and recent > max(2 * sd / np.sqrt(3), 0.3)
    confidence = "high" if se < 0.02 and len(laps) >= 8 else "medium" if se < 0.05 else "low"
    return out | {
        "wear_s_per_lap": round(float(slope), 3),
        "wear_std_error": round(float(se), 3),
        "confidence": confidence,
        "lap_time_sd": round(sd, 2),
        "last_3_vs_trend_s": round(float(recent), 2),
        "cliff": bool(cliff),
        "note": f"fuel-corrected with an assumed {FUEL_S_PER_LAP} s/lap",
    }


def _typical_stints(snap: LapSnapshot) -> dict[str, float]:
    """Median length of completed stints per compound in this race so far."""
    lengths: dict[str, list[int]] = {}
    for d in snap.drivers:
        laps = snap.laps_for(d.driver)
        for r in laps:
            if r.pit_in and r.compound in DRY:
                lengths.setdefault(r.compound.value, []).append(r.tyre_age)
    return {c: float(np.median(v)) for c, v in lengths.items()}


def rival_summary(snap: LapSnapshot, window: int = 4) -> dict:
    """Cars within `window` places of us: gap, tyres, stops, recent pace vs ours."""
    me = snap.ego
    def pace(code):
        laps = _clean(snap.laps_for(code))[-3:]
        return float(np.mean([r.lap_time for r in laps])) if laps else None

    my_pace = pace(me.driver)
    typical = _typical_stints(snap)
    running = [d for d in snap.drivers if not d.retired and d.position is not None]
    i = next(k for k, d in enumerate(running) if d.driver == me.driver)
    cars = []
    for d in running[max(0, i - window): i + window + 1]:
        if d.driver == me.driver:
            continue
        p = pace(d.driver)
        typ = typical.get(d.compound.value)
        cars.append({
            "driver": d.driver, "position": d.position,
            "gap_to_us_s": None if d.gap_to_leader is None or me.gap_to_leader is None
            else round(d.gap_to_leader - me.gap_to_leader, 1),        # negative = ahead of us
            "compound": d.compound.value, "tyre_age": d.tyre_age, "stops": d.pit_stops,
            "pace_vs_us_s": None if p is None or my_pace is None else round(p - my_pace, 2),  # negative = faster
            "laps_past_typical_stint": None if typ is None else round(d.tyre_age - typ, 1),
        })
    return {"us": me.driver, "our_position": me.position, "typical_stint_laps": typical, "cars": cars}


def pit_loss_seen(snap: LapSnapshot) -> dict:
    """Median time green-flag stops have cost so far (in-lap + out-lap vs that driver's normal pace)."""
    losses = []
    for d in snap.drivers:
        laps = snap.laps_for(d.driver)
        clean = [r.lap_time for r in _clean(laps)]
        if len(clean) < 5:
            continue
        normal = float(np.median(clean))
        by_lap = {r.lap: r for r in laps}
        for r in laps:
            out = by_lap.get(r.lap + 1)
            if r.pit_in and out and out.pit_out and r.lap_time and out.lap_time \
                    and r.track_status.value == "GREEN" and out.track_status.value == "GREEN":
                losses.append(r.lap_time + out.lap_time - 2 * normal)
    if not losses:
        return {"stops_seen": 0, "note": "no green-flag stops yet; assume about 22 s"}
    return {"stops_seen": len(losses), "median_loss_s": round(float(np.median(losses)), 1)}
