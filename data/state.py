"""The LapSnapshot an agent sees at the end of the ego's lap N: the data layer's only output to agents.

    get_state("2026_spielberg", 20, "VER")              # the real race, as it stood when VER finished lap 20
    get_state(race_id, sim.lap, ego, field=sim.field_laps())   # inside a replay: simulated ego, real rivals

The lookahead rules (CLAUDE.md core rule; tested in tests/test_no_lookahead.py):

- **Everything is sliced by time.** The snapshot is taken when the ego crosses the line
  at the end of lap N (time T). A rival's lap counts only if it ended by T; race control
  and weather only if they came by T. Slicing by lap number instead would leak the
  pit-ins of the 11-13 cars that haven't finished lap N yet.
- **And capped at lap N**, because LapSnapshot rejects records numbered above N: a leader
  who already finished lap N+1 is shown at lap N. Slightly conservative, never a leak.
- **Track status comes from race control up to T**, per lap and per car (the worst status
  during that car's lap), and the snapshot's own status is what is in force at T. A lap
  number's field-wide status would show a VSC deployed after the ego crossed the line.
- Race control is renumbered to the ego's lap it happened on; weather is averaged per ego lap.
- Nothing from meta.json except driver teams and race length (not rain, not warnings), and
  never results.parquet.

Moved here from eval/snapshot.py (Valarie's interim builder for the replay loop).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from data.loader import RACES_DIR, read_race, read_weather
from data.schema import (Compound, DriverState, LapRecord, LapSnapshot, RaceControlMessage, TrackStatus,
                         WeatherReading)
from data.sources.common import STATUS_RANK
from data.sources.openf1 import status_periods

RETIRED_AFTER_LAPS = 2.0   # a car not seen for this many median laps has retired
_EPOCH = pd.Timestamp("2000-01-01", tz="UTC")  # status_periods works on timestamps; snapshot times are seconds
_OPEN = 1e9                                     # a status still in force at T has no known end yet
_BY_RANK = {rank: status for status, rank in STATUS_RANK.items()}


def get_state(race_id: str, lap: int, ego_driver: str, *, field: pd.DataFrame | None = None,
              races_dir: Path | str = RACES_DIR) -> LapSnapshot:
    """Snapshot at the end of `ego_driver`'s lap `lap`.

    field: everyone's laps so far (RaceSim.field_laps()) once the ego's race is simulated;
    by default the real race's laps.
    """
    laps, rc, meta, weather = _race(race_id, str(races_dir))
    return build_snapshot(laps if field is None else field, rc, meta, lap, ego_driver, weather)


@lru_cache(maxsize=32)
def _race(race_id: str, races_dir: str):
    laps, rc, meta = read_race(race_id, races_dir)
    return laps, rc, meta, read_weather(race_id, races_dir)


def build_snapshot(field: pd.DataFrame, race_control: pd.DataFrame, meta: dict, lap: int, ego: str,
                   weather: pd.DataFrame | None = None) -> LapSnapshot:
    """field: everyone's laps (real, or RaceSim.field_laps()); lap: the ego's last completed lap."""
    mine = field[(field["driver"] == ego) & (field["lap"] == lap)]
    if mine.empty:
        raise ValueError(f"{ego} has no lap {lap}")
    now = float(mine["lap_end"].iloc[0])

    seen = field[(field["lap_end"] <= now + 1e-9) & (field["lap"] <= lap)].sort_values(["lap", "lap_end"]).copy()
    rc = race_control[race_control["time"] <= now + 1e-9]
    periods = _periods(rc)
    seen["track_status"] = _lap_status(seen, periods)
    teams = {d: v.get("team", "") for d, v in (meta.get("drivers") or {}).items()}
    median_lap = float(seen["lap_time"].median())
    source_ok = seen["is_accurate"].fillna(True).astype(bool) if "is_accurate" in seen else pd.Series(True, seen.index)

    history = tuple(
        LapRecord(
            driver=r.driver, lap=int(r.lap), lap_time=_num(r.lap_time), position=int(r.position),
            compound=_compound(r.compound), tyre_age=int(r.tyre_age), stint=int(r.stint),
            pit_in=bool(r.pit_in), pit_out=bool(r.pit_out), track_status=_status(r.track_status),
            is_accurate=bool(ok) and _num(r.lap_time) is not None
            and not (r.pit_in or r.pit_out or r.lap == 1 or r.track_status != "GREEN"),
        )
        for r, ok in zip(seen.itertuples(), source_ok)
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
        w = weather[weather["time"] <= now + 1e-9].copy()
        w["lap"] = np.clip(np.searchsorted(ego_ends, w["time"].to_numpy(), side="left") + 1, 1, lap)
        readings = tuple(
            WeatherReading(lap=int(k), air_temp=_mean(g, "air_temp"), track_temp=_mean(g, "track_temp"),
                           humidity=_mean(g, "humidity"),
                           rainfall=bool("rainfall" in g and g["rainfall"].fillna(False).astype(bool).any()))
            for k, g in w.groupby("lap")
        )

    return LapSnapshot(
        race_id=meta["race_id"], lap=lap, total_laps=int(meta["total_laps"]),
        track_status=_status_at(periods, now), ego_driver=ego,
        drivers=tuple(drivers), history=history, race_control=messages, weather=readings,
    )


# ---------- Track status from race control (seconds from the race start) ----------

def _periods(rc: pd.DataFrame) -> np.ndarray:
    """(start, end, rank) rows from the race control messages seen so far; still-open ones end at _OPEN."""
    if rc.empty:
        return np.zeros((0, 3))
    dated = rc.assign(date=_EPOCH + pd.to_timedelta(rc["time"], unit="s"))
    rows = [((s - _EPOCH).total_seconds(), (e - _EPOCH).total_seconds(), STATUS_RANK[st])
            for s, e, st in status_periods(dated, until=_EPOCH + pd.Timedelta(seconds=_OPEN))]
    return np.array(rows, dtype=float).reshape(-1, 3)


def _lap_status(laps: pd.DataFrame, periods: np.ndarray) -> list[str]:
    """Worst status in force during each lap (its own start to end), like the loader does for real laps."""
    end = laps["lap_end"].to_numpy(float)
    start = (laps["lap_start"] if "lap_start" in laps else laps["lap_end"] - laps["lap_time"]).to_numpy(float)
    start = np.where(np.isnan(start), end, start)
    if not len(periods):
        return [TrackStatus.GREEN.value] * len(laps)
    overlap = (periods[None, :, 0] < end[:, None]) & (periods[None, :, 1] > start[:, None])
    worst = np.where(overlap, periods[None, :, 2], 0).max(axis=1)
    return [_BY_RANK[int(r)].value for r in worst]


def _status_at(periods: np.ndarray, t: float) -> TrackStatus:
    active = periods[(periods[:, 0] <= t) & (periods[:, 1] > t)] if len(periods) else periods
    return _BY_RANK[int(active[:, 2].max())] if len(active) else TrackStatus.GREEN


# ---------- Conversions ----------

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


def _mean(g: pd.DataFrame, col: str) -> float | None:
    if col not in g or g[col].isna().all():
        return None
    return round(float(g[col].mean()), 1)
