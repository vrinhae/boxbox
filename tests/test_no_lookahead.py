"""No lookahead (#4): a snapshot at the end of the ego's lap N contains nothing that happened later.

The strongest form: a snapshot built from the whole race must equal one built from data cut
at the moment T the ego crossed the line. If anything after T leaked in, cutting it off would
change the snapshot.
"""

import pandas as pd
import pytest

from data.loader import read_race, read_weather
from data.schema import LapRecord, LapSnapshot, TrackStatus
from data.state import build_snapshot, get_state
from sim.model import fit_race_model
from sim.simulate import RaceSim

RACES = ["2026_spielberg", "2026_budapest", "2026_silverstone"]   # VSCs, safety cars and a late SC


def cut_at(laps, rc, weather, t):
    return laps[laps["lap_end"] <= t + 1e-9], rc[rc["time"] <= t + 1e-9], weather[weather["time"] <= t + 1e-9]


@pytest.mark.parametrize("race_id", RACES)
def test_snapshot_equals_one_built_from_data_cut_when_the_ego_crossed_the_line(race_id):
    laps, rc, meta = read_race(race_id)
    weather = read_weather(race_id)
    total = meta["total_laps"]
    checked = 0
    for ego in sorted(laps["driver"].unique()):
        mine = laps[laps["driver"] == ego].set_index("lap")
        for lap in sorted({2, 10, total // 2, total - 1} & set(mine.index)):
            t = float(mine.loc[lap, "lap_end"])
            full = build_snapshot(laps, rc, meta, lap, ego, weather)
            assert full == build_snapshot(*cut_at(laps, rc, weather, t)[:2], meta, lap, ego,
                                          cut_at(laps, rc, weather, t)[2]), (ego, lap)
            checked += 1
    assert checked > 60


@pytest.mark.parametrize("race_id", ["2026_spielberg", "2026_budapest"])
def test_safety_car_status_only_once_race_control_has_called_it(race_id):
    """Status comes from messages seen by T, not from what most of the field had on lap N."""
    laps, rc, meta = read_race(race_id)
    neutral = set(laps.loc[laps["track_status"].isin(["SC", "VSC"]), "lap"])
    near = sorted({n + d for n in neutral for d in (-1, 0)} - {0, 1, meta["total_laps"]})
    for ego in sorted(laps["driver"].unique()):
        for lap in near:
            if not ((laps["driver"] == ego) & (laps["lap"] == lap)).any():
                continue
            snap = build_snapshot(laps, rc, meta, lap, ego)
            if snap.track_status in (TrackStatus.SC, TrackStatus.VSC):
                assert any(m.category == "SafetyCar" and "DEPLOYED" in m.message.upper() for m in snap.race_control)


def test_vsc_deployed_after_the_ego_crossed_the_line_is_not_shown():
    """Budapest: the lap-56 VSC was deployed 24 s after LEC finished lap 55; most of the field
    was still on lap 55, so a lap-number status would have shown it."""
    laps, rc, meta = read_race("2026_budapest")
    snap = build_snapshot(laps, rc, meta, 55, "LEC")
    assert snap.track_status == TrackStatus.GREEN
    assert not any(m.category == "SafetyCar" and m.lap == 55 for m in snap.race_control)


def test_future_ego_decisions_dont_change_the_past():
    """Inside a replay: whatever the ego does after lap N (and however rivals react to it),
    the snapshot at lap N stays the same."""
    laps, rc, meta = read_race("2026_budapest")
    model = fit_race_model(laps, meta, rc)

    def snap_at(lap, box_on, run_to):
        sim = RaceSim(model, laps, "LEC", seed=3)
        while sim.lap < run_to:
            if sim.stopping:
                sim.step()
            else:
                sim.step(pit=sim.lap + 1 == box_on, compound="HARD")
        return get_state("2026_budapest", lap, "LEC", field=sim.field_laps())

    base = snap_at(20, box_on=None, run_to=20)
    for box_on in (21, 22, 24):
        assert snap_at(20, box_on=box_on, run_to=30) == base


def test_meta_rain_and_warnings_never_reach_the_snapshot():
    laps, rc, meta = read_race("2026_budapest")
    noisy = {**meta, "rain": True, "warnings": ["finishing order differs: everyone"], "results": "P1 VER"}
    assert build_snapshot(laps, rc, noisy, 30, "VER") == build_snapshot(laps, rc, meta, 30, "VER")


def test_get_state_matches_the_real_race():
    snap = get_state("2026_spielberg", 20, "VER")
    laps, _, _ = read_race("2026_spielberg")
    t = float(laps[(laps.driver == "VER") & (laps.lap == 20)].lap_end.iloc[0])
    assert snap.lap == 20 and snap.ego_driver == "VER" and snap.ego.compound
    assert all(r.lap <= 20 for r in snap.history)
    ends = laps.set_index(["driver", "lap"])["lap_end"]
    assert all(ends[(r.driver, r.lap)] <= t + 1e-9 for r in snap.history)
    assert len(snap.weather) == 20                                 # one reading per lap so far


def test_schema_rejects_future_records():
    rec = LapRecord("VER", 21, 90.0, 1, "MEDIUM", 5, 1, False, False, TrackStatus.GREEN, True)
    snap = get_state("2026_spielberg", 20, "VER")
    with pytest.raises(ValueError, match="lookahead"):
        LapSnapshot(snap.race_id, 20, snap.total_laps, snap.track_status, "VER", snap.drivers,
                    snap.history + (rec,), snap.race_control)
