"""Build the LapSnapshot an agent sees at the end of the ego's lap N, from the simulated field.

Interim until Aidan's data/state.get_state (#3) lands; get_state can call this or
replace it. The lookahead rules it implements, which get_state must keep:

- **Slice by time, not lap number.** The snapshot is taken when the ego crosses the
  line at the end of lap N (time T). A rival's lap counts only if it ended by T.
  Slicing by lap number instead would leak the pit-ins of the 11-13 cars that
  haven't finished lap N yet.
- **And cap at lap N.** LapSnapshot rejects records numbered above N, so a leader
  who already finished lap N+1 is shown at lap N. Slightly conservative, never a leak.
- **Race control by time too**, renumbered to the ego's lap it happened on.
- Nothing from meta.json except driver teams (not rain, not warnings, not results).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from data.schema import (Compound, DriverState, LapRecord, LapSnapshot, RaceControlMessage, TrackStatus,
                         WeatherReading)

RETIRED_AFTER_LAPS = 2.0   # a car not seen for this many median laps has retired


def _compound(c) -> Compound:
    try:
        return Compound(str(c))
    except ValueError:
        return Compound.UNKNOWN


def _status(s) -> TrackStatus:
    try:
        return TrackStatus(str(s))
    except ValueError:
        return TrackStatus.GREEN


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def build_snapshot(field: pd.DataFrame, race_control: pd.DataFrame, meta: dict, lap: int, ego: str, weather: pd.DataFrame | None = None) -> LapSnapshot:
    """field: everyone's laps (RaceSim.field_laps()); lap: the ego's last completed lap."""
    mine = field[(field["driver"] == ego) & (field["lap"] == lap)]
    if mine.empty:
        raise ValueError(f"{ego} has no lap {lap}")
    now = float(mine["lap_end"].iloc[0])

    seen = field[(field["lap_end"] <= now + 1e-9) & (field["lap"] <= lap)].sort_values(["lap", "lap_end"])
    teams = {d: v.get("team", "") for d, v in (meta.get("drivers") or {}).items()}
    median_lap = float(seen["lap_time"].median())

    history = tuple(
        LapRecord(
            driver=r.driver, lap=int(r.lap), lap_time=_num(r.lap_time), position=int(r.position),
            compound=_compound(r.compound), tyre_age=int(r.tyre_age), stint=int(r.stint),
            pit_in=bool(r.pit_in), pit_out=bool(r.pit_out), track_status=_status(r.track_status),
            is_accurate=not (r.pit_in or r.pit_out or r.lap == 1 or r.track_status != "GREEN"),
        )
        for r in seen.itertuples()
    )

    # Order on track at time T: most laps first, then who crossed the line first.
    last = seen.groupby("driver").tail(1).copy()
    last["retired"] = (now - last["lap_end"]) > RETIRED_AFTER_LAPS * median_lap
    last = last.sort_values(["retired", "lap", "lap_end"], ascending=[True, False, True]).reset_index(drop=True)
    end_at = seen.set_index(["driver", "lap"])["lap_end"]
    leader = last.iloc[0]

    def gap(a, b):
        """Seconds a is behind b, compared at a's latest lap (None if b hadn't done it yet or is a lap ahead)."""
        t = end_at.get((b.driver, a.lap))
        return None if t is None or b.retired or a.retired else round(float(a.lap_end - t), 3)

    # A car still out on track (often in the pit lane) shows its gap from its last line crossing,
    # which can put it "ahead" of cars it's now behind. Real timing shows no gap until it crosses
    # again, so drop any gap that contradicts the running order.
    to_leader, floor = [], 0.0
    for i, r in last.iterrows():
        g = gap(r, leader) if i else 0.0
        if g is not None and g < floor:
            g = None
        floor = g if g is not None else floor
        to_leader.append(g)

    def between(a, b):
        g = gap(a, b)
        return g if g is not None and g > 0 else None

    drivers = []
    for i, r in last.iterrows():
        laps_d = seen[seen["driver"] == r.driver]
        changes = laps_d["stint"].diff().fillna(0) > 0
        drivers.append(DriverState(
            driver=r.driver, team=teams.get(r.driver, ""), position=None if r.retired else i + 1,
            gap_to_leader=to_leader[i],
            gap_ahead=between(r, last.iloc[i - 1]) if i else None,
            gap_behind=between(last.iloc[i + 1], r) if i + 1 < len(last) else None,
            last_lap_time=_num(r.lap_time), compound=_compound(r.compound), tyre_age=int(r.tyre_age),
            stint=int(r.stint), pit_stops=int(changes.sum()),
            compounds_used=tuple(dict.fromkeys(_compound(c) for c in laps_d["compound"])),
            retired=bool(r.retired),
        ))

    # Race control up to T, numbered by the ego lap it happened during.
    ego_ends = np.sort(field[field["driver"] == ego]["lap_end"].to_numpy())
    rc = race_control[race_control["time"] <= now]
    messages = tuple(
        RaceControlMessage(
            lap=int(min(max(np.searchsorted(ego_ends, m.time, side="left") + 1, 1), lap)),
            category=str(m.category), message=str(m.message),
            flag=None if m.flag is None or (isinstance(m.flag, float) and math.isnan(m.flag)) else str(m.flag),
        )
        for m in rc.itertuples()
    )

    # Weather up to T, averaged per ego lap (readings before the start count as lap 1).
    readings = ()
    if weather is not None and len(weather):
        w = weather[weather["time"] <= now].copy()
        w["lap"] = np.clip(np.searchsorted(ego_ends, w["time"].to_numpy(), side="left") + 1, 1, lap)
        readings = tuple(
            WeatherReading(lap=int(k), air_temp=_mean(g, "air_temp"), track_temp=_mean(g, "track_temp"),
                           humidity=_mean(g, "humidity"),
                           rainfall=bool("rainfall" in g and g["rainfall"].fillna(False).astype(bool).any()))
            for k, g in w.groupby("lap")
        )

    return LapSnapshot(
        race_id=meta["race_id"], lap=lap, total_laps=int(meta["total_laps"]),
        track_status=_status(mine["track_status"].iloc[0]), ego_driver=ego,
        drivers=tuple(drivers), history=history, race_control=messages, weather=readings,
    )


def _mean(g: pd.DataFrame, col: str) -> float | None:
    if col not in g or g[col].isna().all():
        return None
    return round(float(g[col].mean()), 1)
