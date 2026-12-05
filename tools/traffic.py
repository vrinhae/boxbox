"""Traffic for the agents: how hard passing is here, who a stop would drop us behind, and whether
we're stuck behind a car now. Snapshot in, small dicts out: no lookahead.

passing(snap)                 battles seen so far in this race and the pace needed for an even chance to pass
rejoin(snap, in_lap, tyre)    where a stop on in_lap puts us at the end of the out-lap, and whether we'd be stuck
stuck_now(snap)               the car we've been stuck behind for the last laps, and what it costs us per lap

Gaps come from cumulative lap times (tools.analysis._line_crossings), the same for every car from
the start. A rejoin assumes nobody else stops before then and everyone keeps their recent pace.
"""

from __future__ import annotations

import math

import numpy as np

from data.schema import LapSnapshot
from tools.analysis import TRAFFIC_GAP_S, _line_crossings, lap_flags

BATTLE_GAP_S = 1.0          # a car starting a lap this close behind another is trying to pass it
DEFAULT_PASS_PACE_S = 0.9   # s/lap faster for an even chance to pass, until this race has shown enough battles
MIN_BATTLES, MIN_PASSES = 15, 4


def _records(snap: LapSnapshot) -> dict:
    return {(r.driver, r.lap): r for r in snap.history}


def _recent_pace(snap: LapSnapshot, driver: str, upto: int, recs: dict | None = None, n: int = 3) -> float | None:
    """Median of the driver's last n clean laps up to lap `upto`."""
    recs = recs or _records(snap)
    times = [recs[(driver, lap)].lap_time for lap in range(upto, 0, -1)
             if (driver, lap) in recs and recs[(driver, lap)].is_accurate and recs[(driver, lap)].lap_time]
    return float(np.median(times[:n])) if times else None


def passing(snap: LapSnapshot, model=None) -> dict:
    """Battles so far (a car starting a lap within 1 s behind another, both on normal green laps) and
    how often the car behind got past, by how much faster it was on the lap-time model fitted from the
    laps so far (car pace plus tyres; raw lap times are too noisy and made passing look easy). The pace
    needed for an even chance is fitted from them once there are enough, else a typical F1 figure."""
    from tools.strategy import DRY, fit_pace
    ends, recs = _line_crossings(snap), _records(snap)
    model = model or fit_pace(snap)

    def pace(d, lap):
        r = recs.get((d, lap + 1))
        if r is None or r.compound.value not in DRY:
            return None
        return model.lap_time(d, r.compound.value, r.tyre_age, lap + 1)

    adv, passed = [], []
    for lap in range(3, snap.lap + 1):
        order = sorted((e[lap - 1], d) for d, e in ends.items() if lap - 1 in e and lap in e)
        for (ta, a), (tb, b) in zip(order, order[1:]):
            ra, rb = recs.get((a, lap)), recs.get((b, lap))
            if tb - ta > BATTLE_GAP_S or not (ra and rb and ra.is_accurate and rb.is_accurate):
                continue
            pa, pb = pace(a, lap - 1), pace(b, lap - 1)
            if pa is None or pb is None:
                continue
            adv.append(pa - pb)                      # positive: the car behind is faster
            passed.append(ends[b][lap] < ends[a][lap])
    n, k = len(adv), int(sum(passed))
    out = {"battles_seen": n, "passes_seen": k}
    if n < MIN_BATTLES or k < MIN_PASSES:
        return out | {"pace_needed_for_even_chance_s": DEFAULT_PASS_PACE_S,
                      "source": "typical F1 figure: too few battles in this race yet"}
    x, y = np.array(adv), np.array(passed, float)
    best, best_ll = DEFAULT_PASS_PACE_S, -np.inf
    for d50 in np.arange(0.0, 2.51, 0.1):            # logistic with a fixed scale: one number from few battles
        p = np.clip(1 / (1 + np.exp(-(x - d50) / 0.3)), 1e-6, 1 - 1e-6)
        ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        if ll > best_ll:
            best, best_ll = float(d50), ll
    return out | {"pace_needed_for_even_chance_s": round(best, 1), "source": "this race's battles so far"}


def rejoin(snap: LapSnapshot, in_lap: int, compound: str, model=None, pass_pace: float | None = None) -> dict:
    """Where a stop at the end of `in_lap` onto `compound` puts us at the end of the out-lap: the car
    just ahead on track and the gap to it, the car just behind, and whether we'd likely be stuck
    (within dirty-air range of a car on our lap we're not fast enough to pass)."""
    from tools.strategy import DRY, NEUTRAL_PIT_FACTOR, fit_pace
    model = model or fit_pace(snap)
    pass_pace = DEFAULT_PASS_PACE_S if pass_pace is None else pass_pace
    me, n = snap.ego, snap.lap
    ends, recs = _line_crossings(snap), _records(snap)
    if n not in ends.get(me.driver, {}):
        return {"note": "our lap times so far are incomplete: can't place a rejoin"}
    cur = me.compound.value if me.compound.value in DRY else "MEDIUM"
    factor = NEUTRAL_PIT_FACTOR.get(snap.track_status.value, 1.0) if in_lap == n + 1 else 1.0
    out_lap = in_lap + 1
    ours = (ends[me.driver][n] + model.stint_time(me.driver, cur, n + 1, in_lap, me.tyre_age + 1)
            + model.stint_time(me.driver, compound, out_lap, out_lap, 1) + model.pit_loss * factor)
    running = {d.driver for d in snap.drivers if not d.retired}
    ahead = behind = None
    for d, e in ends.items():
        if d == me.driver or d not in running or not e:
            continue
        last = max(e)
        p = _recent_pace(snap, d, last, recs)
        if p is None:
            continue
        k = math.floor((ours - e[last]) / p)         # their crossings: e[last] + j * p, j = 0, 1, ...
        if k >= 0:
            t, lap = e[last] + k * p, last + k
            if ahead is None or ours - t < ahead[0]:
                ahead = (ours - t, d, lap, p)
        k = max(k + 1, 0)
        t, lap = e[last] + k * p, last + k
        if behind is None or t - ours < behind[0]:
            behind = (t - ours, d, lap, p)
    our_pace = model.lap_time(me.driver, compound, 2, min(out_lap + 1, snap.total_laps))
    res: dict = {"stop_lap": in_lap, "compound": compound}
    if ahead:
        gap, d, lap, p = ahead
        same_lap = lap == out_lap
        faster = p - our_pace                        # positive: we'd be faster than them
        res["rejoin_behind"] = {"driver": d, "gap_s": round(gap, 1),
                                "our_pace_advantage_s_per_lap": round(faster, 2),
                                "on_our_lap": same_lap if lap <= out_lap else "lapping us"}
        res["likely_stuck"] = bool(same_lap and gap <= TRAFFIC_GAP_S and faster < pass_pace)
        if lap < out_lap:
            res["rejoin_behind"]["note"] = "a lap or more down on us: blue flags, it lets us by"
    if behind:
        gap, d, lap, _ = behind
        res["rejoin_ahead_of"] = {"driver": d, "gap_s": round(gap, 1)}
    return res


def stuck_now(snap: LapSnapshot, model=None) -> dict | None:
    """If our last 2+ laps were in the dirty air of the same car: who, for how many laps, and how much
    slower we've been than our own clean-air pace on these tyres (the model's prediction)."""
    from tools.strategy import DRY, fit_pace
    flags = lap_flags(snap)
    me = snap.ego
    car, laps = None, 0
    for lap in range(snap.lap, 1, -1):
        who = next((w.split("dirty air behind ")[1].split(" ")[0] for w in flags.get(lap, [])
                    if w.startswith("dirty air behind ")), None)
        if who is None or (car is not None and who != car):
            break
        car, laps = who, laps + 1
    if laps < 2:
        return None
    model = model or fit_pace(snap)
    recs = _records(snap)
    cur = me.compound.value if me.compound.value in DRY else "MEDIUM"
    used = [lap for lap in range(snap.lap - laps + 1, snap.lap + 1)
            if (me.driver, lap) in recs and recs[(me.driver, lap)].is_accurate and recs[(me.driver, lap)].lap_time]
    got = [recs[(me.driver, lap)].lap_time for lap in used]
    clean = [model.lap_time(me.driver, cur, me.tyre_age - (snap.lap - lap), lap) for lap in used]
    loss = float(np.mean(got) - np.mean(clean)) if got else None
    return {"behind": car, "laps": laps,
            "losing_s_per_lap_vs_our_clean_pace": None if loss is None else round(loss, 2)}
