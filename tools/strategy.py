"""The agents' own race model and the `simulate` tool (#29). Snapshot in, predictions out: no lookahead.

sim/ is the world: its RaceModel is fitted on the whole race, so agents must never see it.
This module fits the same formula,

    lap_time = base[driver] + offset[compound] + wear[compound] * tyre_age + fuel * laps_remaining

on the clean laps in the snapshot only, pulled towards starting numbers where the race so far
says little: early on, or for a compound nobody has run yet. The starting numbers are last year's
race at this track (tools/track_priors.py) where we have it, else typical F1 values (PRIOR). Each
is worth PRIOR_LAPS laps of data, so the fit moves to this race's numbers as laps come in. Pit
loss is the median green-flag stop seen so far, else the starting number.

    simulate(snap, stops=[{"lap": 30, "compound": "HARD"}])      # the LLM tool
    best_plans(snap, fit_pace(snap))                             # every 0/1/2-stop plan, ranked (optimiser)

Traffic (tools/traffic.py): every plan's first stop says who we'd rejoin behind and whether we'd
likely be stuck, with how hard passing has been in this race; plan_search also says if we're stuck
behind a car now. Not modelled (said in every reply): traffic later in a stint, rivals reacting,
future safety cars.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from data.schema import Compound, LapSnapshot, TrackStatus
from tools.analysis import _typical_stints, pit_loss_seen, stint_pace
from tools.track_priors import for_race as track_priors_for
from tools.traffic import passing, rejoin, stuck_now

DRY = ("SOFT", "MEDIUM", "HARD")
PRIOR = {
    "offset": {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.5},   # s/lap vs MEDIUM
    "wear": {"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.04},   # s lost per lap of tyre age
    "fuel": 0.05,                                           # s/lap of fuel still on board
    "pit_loss": 22.0,                                       # s, in-lap + out-lap
}
PRIOR_LAPS = 20          # each prior counts as this many laps of data
OUTLIER_S = 3.0          # drop clean laps this much slower than the driver's median
NEUTRAL_PIT_FACTOR = {"SC": 0.5, "VSC": 0.6, "RED": 0.0}   # a stop under these costs this share (same as sim/)
ASSUMED_PIT_LOSS_ERROR = 0.25   # share a stop cost borrowed from last year or the generic value can be off by
                                # (2025 vs 2026 at our tracks: 0.4-7.7 s on about 19-32 s)


@dataclass(frozen=True)
class PaceModel:
    total_laps: int
    base: dict[str, float]
    offset: dict[str, float]
    wear: dict[str, float]
    fuel: float
    pit_loss: float
    clean_laps: int
    laps_per_compound: dict[str, int]
    confidence: str                      # "low" / "medium" / "high"
    notes: list[str] = field(default_factory=list)
    pit_loss_measured: bool = False      # from >= 2 green-flag stops in this race, not borrowed

    def lap_time(self, driver: str, compound: str, tyre_age: float, lap: float) -> float:
        base = self.base.get(driver, float(np.median(list(self.base.values()))))
        return base + self.offset[compound] + self.wear[compound] * tyre_age + self.fuel * (self.total_laps - lap)

    def stint_time(self, driver: str, compound: str, first_lap, last_lap, first_age):
        """Sum of lap times over laps first_lap..last_lap, tyre age first_age on the first (closed form).
        Works on numbers or numpy arrays (the optimiser scores thousands of plans at once)."""
        n = np.maximum(np.asarray(last_lap) - np.asarray(first_lap) + 1, 0)
        base = self.base.get(driver, float(np.median(list(self.base.values()))))
        ages = n * np.asarray(first_age) + n * (n - 1) / 2
        remaining = n * (self.total_laps - np.asarray(first_lap)) - n * (n - 1) / 2
        t = n * (base + self.offset[compound]) + self.wear[compound] * ages + self.fuel * remaining
        return float(t) if np.ndim(t) == 0 else t


def fit_pace(snap: LapSnapshot, track_priors: bool = True) -> PaceModel:
    """Fit the lap-time model on the snapshot's clean laps, pulled towards the starting numbers:
    last year's race at this track if we have it (track_priors), else the generic PRIOR."""
    total = snap.total_laps
    start, start_from = track_priors_for(snap.race_id, PRIOR) if track_priors else (PRIOR, None)
    laps = [r for r in snap.history if r.is_accurate and r.lap_time is not None and r.compound.value in DRY]
    by_driver: dict[str, list[float]] = {}
    for r in laps:
        by_driver.setdefault(r.driver, []).append(r.lap_time)
    med = {d: float(np.median(v)) for d, v in by_driver.items()}
    laps = [r for r in laps if r.lap_time <= med[r.driver] + OUTLIER_S]
    drivers = sorted({r.driver for r in laps})
    counts = {c: sum(r.compound.value == c for r in laps) for c in DRY}
    notes = []

    # Parameters: base per driver (no prior), offsets for SOFT and HARD, wear per compound, fuel.
    cols = [f"base:{d}" for d in drivers] + ["offset:SOFT", "offset:HARD"] + [f"wear:{c}" for c in DRY] + ["fuel"]
    idx = {c: i for i, c in enumerate(cols)}
    X = np.zeros((len(laps), len(cols)))
    y = np.array([r.lap_time for r in laps], float)
    for row, r in enumerate(laps):
        c = r.compound.value
        X[row, idx[f"base:{r.driver}"]] = 1
        if c != "MEDIUM":
            X[row, idx[f"offset:{c}"]] = 1
        X[row, idx[f"wear:{c}"]] = r.tyre_age
        X[row, idx["fuel"]] = total - r.lap

    prior = np.zeros(len(cols))
    weight = np.zeros(len(cols))
    typical_x2 = {"offset": 1.0, "wear": 15.0 ** 2, "fuel": (total / 2) ** 2}   # feature scale when no data
    for name, i in idx.items():
        kind, _, key = name.partition(":")
        if kind == "base":
            prior[i], weight[i] = med.get(key, 0.0), 1e-6       # tiny: only keeps the system solvable
            continue
        prior[i] = start["fuel"] if kind == "fuel" else start[kind][key]
        x2 = float(np.mean(X[:, i] ** 2)) if len(laps) and X[:, i].any() else 0.0
        weight[i] = PRIOR_LAPS * max(x2, typical_x2[kind])
    A = X.T @ X + np.diag(weight)
    theta = np.linalg.solve(A, X.T @ y + weight * prior) if len(cols) else prior

    base = {d: float(theta[idx[f"base:{d}"]]) for d in drivers}
    if not base:
        base = {snap.ego_driver: float(snap.ego.last_lap_time or 90.0)}
        notes.append("no clean laps yet: pace from our last lap time only")
    offset = {"MEDIUM": 0.0, "SOFT": float(theta[idx["offset:SOFT"]]), "HARD": float(theta[idx["offset:HARD"]])}
    wear = {c: max(float(theta[idx[f"wear:{c}"]]), 0.0) for c in DRY}   # tyres don't get faster with age
    fuel = float(np.clip(theta[idx["fuel"]], 0.0, 0.12))
    where = f"last year's race here ({start_from})" if start_from else "typical F1 values"
    for c in DRY:
        if counts[c] < 10:
            notes.append(f"{c}: {counts[c]} clean laps so far, mostly from {where}")

    seen = pit_loss_seen(snap)
    pit_loss = float(seen["median_loss_s"]) if seen.get("stops_seen", 0) >= 2 else start["pit_loss"]
    if seen.get("stops_seen", 0) < 2:
        notes.append(f"pit loss: fewer than 2 green-flag stops seen, assumed {start['pit_loss']:.0f} s "
                     f"from {where}")

    n = len(laps)
    confidence = "high" if n >= 150 and min(counts["MEDIUM"], max(counts["SOFT"], counts["HARD"])) >= 30 \
        else "medium" if n >= 40 else "low"
    return PaceModel(total, base, offset, wear, fuel, pit_loss, n, counts, confidence, notes,
                     pit_loss_measured=seen.get("stops_seen", 0) >= 2)


def _stops_cost(model: PaceModel, snap: LapSnapshot, stop_laps: list[int]) -> float:
    status = snap.track_status.value
    return sum(model.pit_loss * (NEUTRAL_PIT_FACTOR.get(status, 1.0) if lap == snap.lap + 1 else 1.0)
               for lap in stop_laps)


def plan_time(model: PaceModel, snap: LapSnapshot, driver: str, compound: str, tyre_age: int,
              stops: list[tuple[int, str]]) -> float:
    """Predicted time from now (end of snap.lap) to the flag for `driver` on `compound` aged `tyre_age`,
    stopping at the end of each in-lap in `stops` (new tyres from the lap after)."""
    t, first, comp, age = 0.0, snap.lap + 1, compound, tyre_age + 1
    for in_lap, new in sorted(stops):
        t += model.stint_time(driver, comp, first, in_lap, age)
        first, comp, age = in_lap + 1, new, 1
    t += model.stint_time(driver, comp, first, snap.total_laps, age)
    return t + _stops_cost(model, snap, [lap for lap, _ in stops])


def _needs_two(snap: LapSnapshot, used: set[str]) -> bool:
    wet = any(r.compound in (Compound.INTERMEDIATE, Compound.WET) for r in snap.history)
    return not wet and len(used) < 2


def _check_stops(snap: LapSnapshot, stops) -> list[tuple[int, str]]:
    if isinstance(stops, dict):
        stops = [stops]
    if not isinstance(stops, list):
        raise ValueError('stops must be a list like [{"lap": 30, "compound": "HARD"}]')
    out = []
    for s in stops:
        if not isinstance(s, dict) or "lap" not in s or "compound" not in s:
            raise ValueError('each stop needs "lap" (the in-lap) and "compound"')
        lap, comp = int(s["lap"]), str(s["compound"]).upper()
        if comp not in DRY:
            raise ValueError(f"compound must be one of {DRY}, got {comp!r}")
        if not snap.lap < lap < snap.total_laps:
            raise ValueError(f"in-lap {lap} must be after the current lap {snap.lap} and before the last lap {snap.total_laps}")
        out.append((lap, comp))
    if len({lap for lap, _ in out}) != len(out):
        raise ValueError("two stops on the same lap")
    return sorted(out)


def _rival_stops(snap: LapSnapshot, d, typical: dict[str, float], given: list | None) -> list[tuple[int, str]]:
    """A rival's assumed remaining stops: as given, else one stop if they still need a second compound
    (when their tyres reach this race's typical stint length so far, or 45% of the race), else none."""
    if given is not None:
        laps = given if isinstance(given, list) else [given]
        out = []
        for g in laps:
            lap = int(g["lap"]) if isinstance(g, dict) else int(g)
            comp = str(g.get("compound", "")).upper() if isinstance(g, dict) else ""
            if comp not in DRY:
                comp = "HARD" if d.compound.value != "HARD" else "MEDIUM"
            out.append((min(max(lap, snap.lap + 1), snap.total_laps - 1), comp))
        return sorted(out)
    used = {c.value for c in d.compounds_used if c.value in DRY}
    if not _needs_two(snap, used) or snap.laps_remaining < 3:
        return []
    life = typical.get(d.compound.value, 0.45 * snap.total_laps)
    lap = int(min(max(snap.lap + 1, snap.lap + life - d.tyre_age), snap.total_laps - 2))
    return [(lap, "HARD" if d.compound.value != "HARD" else "MEDIUM")]


def simulate(snap: LapSnapshot, stops: list | None = None, rival_assumptions: dict | None = None,
             window: int = 4) -> dict:
    """Predict our race from now to the flag for a plan, and where it leaves us against nearby cars."""
    model = fit_pace(snap)
    me = snap.ego
    plan = _check_stops(snap, stops or [])
    used = {c.value for c in me.compounds_used if c.value in DRY} | {c for _, c in plan}
    mine = plan_time(model, snap, me.driver, me.compound.value if me.compound.value in DRY else "MEDIUM",
                     me.tyre_age, plan)

    typical = _typical_stints(snap)
    running = [d for d in snap.drivers if not d.retired and d.position is not None and d.gap_to_leader is not None]
    i = next((k for k, d in enumerate(running) if d.driver == me.driver), None)
    rivals, wet_ahead = [], 0
    if i is not None:
        for d in running[max(0, i - window): i + window + 1]:
            if d.driver == me.driver:
                continue
            if d.compound.value not in DRY:      # no dry pace model for them: they keep their place
                wet_ahead += d.gap_to_leader < me.gap_to_leader
                continue
            assumed = _rival_stops(snap, d, typical, (rival_assumptions or {}).get(d.driver))
            theirs = plan_time(model, snap, d.driver, d.compound.value, d.tyre_age, assumed)
            gap_now = d.gap_to_leader - me.gap_to_leader            # negative: they're ahead
            rivals.append({"driver": d.driver, "gap_now_s": round(gap_now, 1),
                           "gap_at_flag_s": round(gap_now + theirs - mine, 1),   # negative: they finish ahead
                           "assumed_stops": [{"lap": lap, "compound": c} for lap, c in assumed]})
    ahead = sum(r["gap_at_flag_s"] < 0 for r in rivals) + wet_ahead
    first_in_window = min((d.position for d in running[max(0, i - window): i + window + 1]), default=me.position) \
        if i is not None else me.position
    return {
        "plan": [{"lap": lap, "compound": c} for lap, c in plan] or "no more stops",
        "predicted_time_to_flag_s": round(mine, 1),
        "two_compound_rule_met": not _needs_two(snap, used),
        "predicted_position": None if i is None else first_in_window + ahead,
        "rivals": rivals,
        "after_first_stop": ({k: v for k, v in rejoin(snap, plan[0][0], plan[0][1], model,
                                                    passing(snap, model)["pace_needed_for_even_chance_s"]).items()
                              if k not in ("stop_lap", "compound")} if plan else None),
        "model": {"confidence": model.confidence, "clean_laps": model.clean_laps,
                  "wear_s_per_lap": {c: round(w, 3) for c, w in model.wear.items()},
                  "offset_vs_medium_s": {c: round(o, 2) for c, o in model.offset.items()},
                  "pit_loss_s": round(model.pit_loss, 1), "notes": model.notes},
        "not_modelled": "traffic beyond the first lap after a stop, rivals reacting to us, future safety cars; "
                        "nearby cars on intermediates "
                        "or wets aren't in `rivals` and keep their current place",
    }


def best_plans(snap: LapSnapshot, model: PaceModel | None = None, *, max_stops: int = 2,
               compounds: set[str] | None = None, top: int = 5,
               extra_s_per_lap: float = 0.0) -> list[tuple[float, list[tuple[int, str]]]]:
    """Every legal plan with up to max_stops (<= 2) stops, ranked by predicted time to the flag (fastest
    first). compounds: tyres we may fit (default: dry compounds anyone has run so far).
    extra_s_per_lap: time the current tyres lose per lap on top of the model's wear (a cliff seen in
    clean air), charged on every lap still run on them."""
    model = model or fit_pace(snap)
    me, n, total = snap.ego, snap.lap, snap.total_laps
    cur = me.compound.value if me.compound.value in DRY else "MEDIUM"
    allowed = sorted(compounds or {r.compound.value for r in snap.history if r.compound.value in DRY} or {cur})
    used = {c.value for c in me.compounds_used if c.value in DRY} | {cur}
    factor = NEUTRAL_PIT_FACTOR.get(snap.track_status.value, 1.0)
    cost = lambda lap: model.pit_loss * np.where(lap == n + 1, factor, 1.0)  # noqa: E731
    st = lambda c, a, b, age: model.stint_time(me.driver, c, a, b, age)    # noqa: E731
    a0 = me.tyre_age + 1
    on_current = lambda last: st(cur, n + 1, last, a0) + extra_s_per_lap * (last - n)  # noqa: E731
    found: list[tuple[float, list[tuple[int, str]]]] = []

    def keep(times, plans):
        for i in np.argsort(times)[:top]:
            found.append((float(times[i]), plans(i)))

    if not _needs_two(snap, used):
        found.append((on_current(total), []))
    laps = np.arange(n + 1, total)
    if max_stops >= 1 and len(laps):
        for c1 in allowed:
            if _needs_two(snap, used | {c1}):
                continue
            t = on_current(laps) + st(c1, laps + 1, total, 1) + cost(laps)
            keep(t, lambda i, c1=c1: [(int(laps[i]), c1)])
    if max_stops >= 2 and len(laps) > 1:
        l1, l2 = np.meshgrid(laps, laps, indexing="ij")
        ok = l2 > l1
        l1, l2 = l1[ok], l2[ok]
        for c1, c2 in itertools.product(allowed, repeat=2):
            if _needs_two(snap, used | {c1, c2}):
                continue
            t = on_current(l1) + st(c1, l1 + 1, l2, 1) + st(c2, l2 + 1, total, 1) + cost(l1) + cost(l2)
            keep(t, lambda i, c1=c1, c2=c2: [(int(l1[i]), c1), (int(l2[i]), c2)])
    found.sort(key=lambda r: r[0])
    return found[:top]


def stop_cost_error(snap: LapSnapshot, model: PaceModel, plan: list[tuple[int, str]]) -> float:
    """How far off the plan's stop costs can be while the stop cost is borrowed, not yet measured in
    this race (0 once it is): ASSUMED_PIT_LOSS_ERROR of each stop's cost, a stop on the coming lap
    under SC/VSC at its reduced cost, a red-flag stop at none."""
    if model.pit_loss_measured:
        return 0.0
    factor = NEUTRAL_PIT_FACTOR.get(snap.track_status.value, 1.0)
    return sum(ASSUMED_PIT_LOSS_ERROR * model.pit_loss * (factor if lap == snap.lap + 1 else 1.0) for lap, _ in plan)


def cautious_pick(snap: LapSnapshot, model: PaceModel, ranked: list[tuple[float, list]]) -> tuple[float, list] | None:
    """The fastest plan, unless a plan with fewer stops is slower by less than the extra stops' cost
    error (an assumed stop cost can't tell them apart): then the fastest of those with fewer stops."""
    if not ranked:
        return None
    t0, best = ranked[0]
    close = [(t, plan) for t, plan in ranked if len(plan) < len(best)
             and t - t0 < stop_cost_error(snap, model, best) - stop_cost_error(snap, model, plan)]
    return min(close, key=lambda r: r[0]) if close else ranked[0]


def plan_search(snap: LapSnapshot, max_stops: int = 2) -> dict:
    """The optimiser as a tool: the fastest plan for each tyre sequence (up to max_stops more stops),
    fastest first, so the Strategist starts from a full search instead of a few hand-picked plans.
    A tyre cliff stint_pace sees in clean air is included: its extra loss per lap is charged on every
    lap still run on these tyres, so whether to stop for it or ride it out is in the answer."""
    model = fit_pace(snap)
    pace = stint_pace(snap)
    cliff = max(0.0, float(pace.get("recent_clean_air_vs_trend_s") or 0.0)) if pace.get("cliff") is True else 0.0
    best: dict[tuple, tuple[float, list]] = {}
    for t, plan in best_plans(snap, model, max_stops=min(2, max_stops), top=60, extra_s_per_lap=cliff):
        key = tuple(c for _, c in plan)
        if key not in best or t < best[key][0]:
            best[key] = (t, plan)
    ranked = sorted(best.values(), key=lambda r: r[0])[:6]
    fastest = ranked[0][0] if ranked else 0.0
    free = snap.track_status.value == "RED"
    pas = passing(snap, model)
    need = pas["pace_needed_for_even_chance_s"]

    def row(t, plan):
        r = {"stops": [{"lap": lap, "compound": c} for lap, c in plan] or "no more stops",
             "predicted_time_to_flag_s": round(t, 1), "slower_than_best_s": round(t - fastest, 1)}
        if plan:
            r["after_first_stop"] = {k: v for k, v in rejoin(snap, plan[0][0], plan[0][1], model, need).items()
                                     if k not in ("stop_lap", "compound")}
        return r

    stuck = stuck_now(snap, model)
    pick = cautious_pick(snap, model, ranked)
    close = None
    if pick and ranked and pick[1] != ranked[0][1]:
        shown = lambda plan: ", ".join(f"lap {lap} {c}" for lap, c in plan) or "no more stops"  # noqa: E731
        close = (f"The fastest plan ({shown(ranked[0][1])}) beats {shown(pick[1])} by only "
                 f"{pick[0] - ranked[0][0]:.1f} s, less than its extra stops' cost could be off by "
                 f"(±{stop_cost_error(snap, model, ranked[0][1]) - stop_cost_error(snap, model, pick[1]):.1f} s: "
                 f"the stop cost is assumed, not yet measured in this race). Too close to call: "
                 f"take the plan with fewer stops.")
    factor = NEUTRAL_PIT_FACTOR.get(snap.track_status.value, 1.0)
    return {
        "plans": [row(t, plan) for t, plan in ranked],
        "too_close_to_call": close,
        "passing_here": pas,
        "stuck_now": stuck or "no: not stuck behind a car",
        "stop_cost_s": 0.0 if free else round(model.pit_loss * factor, 1),
        "stop_cost_measured": model.pit_loss_measured or
            f"no: assumed (fewer than 2 green-flag stops in this race yet), could be off by "
            f"±{ASSUMED_PIT_LOSS_ERROR * model.pit_loss:.0f} s per green-flag stop",
        "note": ("Red flag: the race is stopped and a tyre change now is free." if free else
                 "Stops on the coming lap cost less under a safety car or VSC." if snap.track_status.value in ("SC", "VSC")
                 else "") or None,
        "model": {"confidence": model.confidence, "clean_laps": model.clean_laps},
        "tyre_cliff_included_s_per_lap": round(cliff, 2) if cliff else None,
        "not_modelled": "rivals and undercuts, traffic beyond the first lap after a stop, future safety cars: "
                        "check those with simulate and the "
                        "Rival Modeler's report",
    }
