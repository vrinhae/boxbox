"""Number-crunching tools for the analyst agents. Snapshot in, small dicts out: no lookahead.

stint_pace     tyre wear on a driver's current stint: slope, confidence, cliff flag (clean-air laps only)
lap_flags      why a driver's laps may have been slow other than tyres: dirty air, battles, blue flags, yellows
rival_summary  nearby cars: gap, tyres, recent pace, typical stint lengths so far
pit_loss_seen  what green-flag stops have cost in this race so far
"""

from __future__ import annotations

import re

import numpy as np

from data.schema import Compound, LapSnapshot

TRAFFIC_GAP_S = 1.5     # started a lap this close behind a car and still behind it: in its dirty air
                        # (Madrid 2026 HUL lost 0.6-0.9 s/lap from 1.3 s back; also the undercut-range trigger)
BATTLE_GAP_S = 0.5      # swapped places with, or ran this close to, a car: fighting for position
LAPPING_GAP_S = 2.0     # crossed the line this soon after a car getting blue flags: held up lapping it
_BLUE = re.compile(r"BLUE FLAG FOR CAR \d+ \((\w+)\)")
_DELETED = re.compile(r"CAR \d+ \((\w+)\) (?:TIME \S+ )?LAP DELETED.*?\bLAP (\d+)\b")
INCIDENT_S = 5.0        # s over the stint's median lap: an incident, left out of the wear fit
CLIFF_MIN_S = 1.0       # s/lap above the trend: big enough to be the tyres (calls at 0.6 s matched real stops no better than chance)
FUEL_S_PER_LAP = 0.04   # assumed fuel burn-off gain per lap; typical F1 figure, not fitted
DRY = (Compound.SOFT, Compound.MEDIUM, Compound.HARD)


def _clean(laps):
    return [r for r in laps if r.is_accurate and r.lap_time is not None]


def _line_crossings(snap: LapSnapshot) -> dict[str, dict[int, float]]:
    """Each driver's time at the line after every lap, from the race start (cumulative lap times;
    the same for everyone at the start). Stops at a lap with no time: later gaps are unknown."""
    out: dict[str, dict[int, float]] = {}
    for r in sorted(snap.history, key=lambda r: (r.driver, r.lap)):
        ends = out.setdefault(r.driver, {})
        prev = ends.get(r.lap - 1, 0.0 if r.lap == 1 else None)
        if prev is not None and r.lap_time is not None:
            ends[r.lap] = prev + r.lap_time
    return out


NEUTRAL = {"SC": "safety car", "VSC": "virtual safety car", "RED": "red flag"}


def lap_flags(snap: LapSnapshot, driver: str | None = None) -> dict[int, list[str]]:
    """Reasons a driver's laps so far may have been slow other than the tyres, per lap:
    dirty air behind a car, a battle for position, lapping a car (it had blue flags), being
    lapped (blue flags for us), a yellow flag, a lap deleted for track limits (ran wide), or a
    safety car, VSC or red flag (the whole field slowed: no traffic is read from such a lap). Only laps with a reason are listed. Damage isn't reported in race control in our races:
    a slow lap in clean air with no reason here can be the tyres, damage or a mistake."""
    driver = driver or snap.ego_driver
    ends = _line_crossings(snap)
    mine = ends.get(driver, {})
    blue, yellow, deleted = {}, set(), set()
    for m in snap.race_control:
        msg = m.message.upper()
        if b := _BLUE.search(msg):
            blue.setdefault(m.lap, set()).add(b.group(1))
        elif "YELLOW" in msg and "CLEAR" not in msg:
            yellow.add(m.lap)
        if (d := _DELETED.search(msg)) and d.group(1) == driver:
            deleted.add(int(d.group(2)))
    status = {r.lap: r.track_status.value for r in snap.history if r.driver == driver}
    flags: dict[int, list[str]] = {}
    for lap in sorted(mine):
        if lap < 2 or lap - 1 not in mine:
            continue
        if status.get(lap) in NEUTRAL:
            flags[lap] = [f"{NEUTRAL[status[lap]]} (whole field slowed)"]
            continue
        start, end, why = mine[lap - 1], mine[lap], []
        # Cars ahead at the start of the lap on the same lap count, closest first.
        ahead = sorted(((start - e[lap - 1], d) for d, e in ends.items()
                        if d != driver and lap - 1 in e and e[lap - 1] < start and lap in e), key=lambda x: x[0])
        if ahead:
            gap, d = ahead[0]
            if gap <= TRAFFIC_GAP_S and end > ends[d][lap]:
                why.append(f"dirty air behind {d} ({gap:.1f} s at the start of the lap)")
        for d, e in ends.items():
            if d == driver or lap - 1 not in e or lap not in e:
                continue
            before, after = e[lap - 1] - start, e[lap] - end      # negative = they were ahead
            swapped = (before < 0) != (after < 0)
            if swapped and min(abs(before), abs(after)) <= TRAFFIC_GAP_S:
                why.append(f"battle with {d} (swapped places)")
            elif not swapped and max(abs(before), abs(after)) <= BATTLE_GAP_S and before > 0:
                why.append(f"battle with {d} (right behind us)")
        # A car getting blue flags that crossed the line just before us on an earlier lap of its own:
        # a lap down on us, so we were lapping it. (Cars on our lap get blue flags when both are lapped.)
        held = {d for d in blue.get(lap, ()) if d != driver
                and any(end - LAPPING_GAP_S < t < end for k, t in ends.get(d, {}).items() if k < lap)}
        why += [f"lapping {d} (blue flags)" for d in sorted(held)]
        if driver in blue.get(lap, ()):
            why.append("being lapped (blue flags for us)")
        if lap in yellow:
            why.append("yellow flag")
        if lap in deleted:
            why.append("lap deleted for track limits (ran wide)")
        if why:
            flags[lap] = why
    return flags


def stint_pace(snap: LapSnapshot, driver: str | None = None) -> dict:
    """Tyre wear on `driver`'s current stint (default: us) from clean laps so far.

    The wear fit uses every clean lap (traffic is part of racing, and mid-pack cars spend
    30-70% of laps within 1.5 s of a car). The cliff check uses only recent laps with no
    lap_flags reason (dirty air, a battle, blue flags, a yellow): counting those made traffic
    look like a cliff (Madrid 2026 HUL). Recent flagged laps are listed with the reason."""
    driver = driver or snap.ego_driver
    me = snap.driver(driver)
    laps = [r for r in _clean(snap.laps_for(driver)) if r.stint == me.stint]
    if laps:   # an incident lap (a spin, a stop on track) isn't tyre wear
        med = float(np.median([r.lap_time for r in laps]))
        laps = [r for r in laps if r.lap_time <= med + INCIDENT_S]
    flagged = lap_flags(snap, driver)
    out = {"driver": driver, "compound": me.compound.value, "tyre_age": me.tyre_age, "clean_laps": len(laps)}
    recent_flags = {str(r.lap): flagged[r.lap] for r in laps[-6:] if r.lap in flagged}
    extra = {"recent_laps_slowed_by_other_things": recent_flags} if recent_flags else {}
    if len(laps) < 4:
        return out | extra | {"note": "fewer than 4 clean laps on this set: too early to fit wear", "confidence": "none"}
    age = np.array([r.tyre_age for r in laps], float)
    t = np.array([r.lap_time for r in laps], float)
    # Laps get faster as fuel burns, which hides wear; add the assumed fuel gain back.
    corrected = t + FUEL_S_PER_LAP * (np.array([r.lap for r in laps]) - laps[0].lap)
    slope, intercept = np.polyfit(age, corrected, 1)
    resid = corrected - (slope * age + intercept)
    sd = float(resid.std(ddof=2)) if len(laps) > 2 else 0.0
    se = sd / float(np.sqrt(((age - age.mean()) ** 2).sum())) if len(laps) > 2 else float("inf")
    # Cliff: the last 2-3 clean-air laps (among the last 8) well above the trend.
    air = [k for k in range(max(0, len(laps) - 8), len(laps)) if laps[k].lap not in flagged][-3:]
    confidence = "high" if se < 0.02 and len(laps) >= 8 else "medium" if se < 0.05 else "low"
    out |= {"wear_s_per_lap": round(float(slope), 3), "wear_std_error": round(float(se), 3),
            "confidence": confidence, "lap_time_sd": round(sd, 2)}
    if len(air) < 2:
        return out | extra | {"cliff": None, "note": "fuel-corrected with an assumed "
                              f"{FUEL_S_PER_LAP} s/lap; too few recent laps in clean air to tell a cliff "
                              "from traffic (cliff: null)"}
    # Against the trend of the laps before them: fitting the trend with the tested laps in let a
    # real cliff bend the line and widen the noise, so it hid itself (+1.5/+2.5/+3.5 s went unseen).
    before = np.arange(len(laps)) < air[0]
    if before.sum() < 6:
        return out | extra | {"cliff": None, "note": "fuel-corrected with an assumed "
                              f"{FUEL_S_PER_LAP} s/lap; too few laps before the recent ones to judge a cliff"}
    b_slope, b_int = np.polyfit(age[before], corrected[before], 1)
    b_resid = corrected[before] - (b_slope * age[before] + b_int)
    b_sd = float(b_resid.std(ddof=2)) if before.sum() > 2 else 0.0
    recent = float(np.mean(corrected[air] - (b_slope * age[air] + b_int)))
    cliff = recent > max(2 * b_sd / np.sqrt(len(air)), CLIFF_MIN_S)
    return out | {"recent_clean_air_vs_trend_s": round(recent, 2), "cliff": bool(cliff),
                  "note": f"fuel-corrected with an assumed {FUEL_S_PER_LAP} s/lap; the cliff check uses "
                          "clean-air laps only"} | extra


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
