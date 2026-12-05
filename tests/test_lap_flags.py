"""Lap flags: why a lap was slow other than the tyres, from what the snapshot shows."""

from data.schema import (Compound, DriverState, LapRecord, LapSnapshot, RaceControlMessage, TrackStatus)
from tools.analysis import lap_flags, stint_pace


def snapshot(times: dict[str, list[float]], rc=(), ego="EGO", lap=None):
    """Race from per-driver lap times (everyone starts together, as in our data)."""
    lap = lap or min(len(v) for v in times.values())
    hist = tuple(LapRecord(d, n + 1, t, None, Compound.HARD, n + 1, 1, False, False, TrackStatus.GREEN, n > 0)
                 for d, ts in times.items() for n, t in enumerate(ts[:lap]))
    drivers = tuple(DriverState(d, "T", i + 1, None, None, None, None, Compound.HARD, lap, 1, 0, (Compound.HARD,))
                    for i, d in enumerate(times))
    return LapSnapshot("x", lap, 60, TrackStatus.GREEN, ego, drivers, hist,
                       tuple(RaceControlMessage(*m) for m in rc))


def test_stuck_behind_a_car_is_dirty_air_but_clean_air_isnt():
    # EGO starts lap 2 1.0 s behind LED and stays behind it; then LED pulls away.
    times = {"LED": [90.0, 90.0, 88.0, 88.0], "EGO": [91.0, 90.4, 90.0, 90.0]}
    f = lap_flags(snapshot(times))
    assert any("dirty air behind LED" in w for w in f[2])
    assert 4 not in f                                             # 4+ s back by then: clean air


def test_passing_a_car_is_a_battle():
    times = {"AAA": [90.0, 91.0], "EGO": [90.3, 90.0]}             # EGO 0.3 s behind, passes on lap 2
    assert any("battle with AAA (swapped places)" in w for w in lap_flags(snapshot(times))[2])


def test_blue_flags_lapping_a_backmarker_vs_both_being_lapped():
    # BAK is a lap down: it crosses the line (end of its lap 2) just before EGO ends lap 3.
    times = {"EGO": [90.0, 90.0, 90.0], "BAK": [100.0, 168.5, 200.0]}
    rc = [(3, "Flag", "WAVED BLUE FLAG FOR CAR 99 (BAK) TIMED AT 15:00:00")]
    assert "lapping BAK (blue flags)" in lap_flags(snapshot(times, rc), "EGO")[3]
    # Blue flags for a car on our own lap (both being lapped by the leader): not lapping it.
    times = {"EGO": [90.0, 90.0, 90.0], "MID": [89.0, 90.0, 90.0]}
    rc = [(3, "Flag", "WAVED BLUE FLAG FOR CAR 5 (MID) TIMED AT 15:00:00"),
          (3, "Flag", "WAVED BLUE FLAG FOR CAR 1 (EGO) TIMED AT 15:00:01")]
    assert not any("lapping MID" in w for w in lap_flags(snapshot(times, rc))[3])
    assert "being lapped (blue flags for us)" in lap_flags(snapshot(times, rc))[3]


def test_yellow_and_deleted_lap():
    times = {"EGO": [90.0, 90.0, 90.0], "FAR": [60.0, 60.0, 60.0]}
    rc = [(2, "Flag", "YELLOW IN TRACK SECTOR 2"), (3, "Other", "CAR 1 (EGO) LAP DELETED - TRACK LIMITS AT TURN 4 LAP 3 15:00:00")]
    f = lap_flags(snapshot(times, rc))
    assert f[2] == ["yellow flag"] and f[3] == ["lap deleted for track limits (ran wide)"]


def test_traffic_isnt_a_cliff():
    # 10 laps on flat tyres, then 3 laps falling away (+1.5, +2.5, +3.5 s).
    ego = [90.0] * 10 + [91.5, 92.5, 93.5]
    slow = [89.0] * 10 + [91.5, 92.5, 93.5]                       # ...because of a slower car 0.6 s ahead
    start_gap = sum(ego[:10]) - sum(slow[:10]) - 0.6              # SLW 0.6 s ahead from lap 11
    slow[9] += start_gap
    alone = stint_pace(snapshot({"EGO": ego}))
    assert alone["cliff"] is True                                 # no reason given: looks like the tyres
    sp = stint_pace(snapshot({"EGO": ego, "SLW": slow}))
    assert sp["cliff"] is not True and set(sp["recent_laps_slowed_by_other_things"]) == {"11", "12", "13"}


def test_a_slow_lap_in_traffic_doesnt_trigger_the_agents():
    from agents.multi import MultiAgent
    ego = [90.0] * 8 + [92.0]                                    # last lap 2 s slow...
    alone = snapshot({"EGO": ego})
    assert MultiAgent._pace_drop(alone).startswith("pace drop")
    # ...but stuck 0.8 s behind AHD, which was just as slow on that lap: dirty air, not the tyres.
    times = {"EGO": ego, "AHD": [ego[0] - 0.8] + ego[1:8] + [91.9]}
    assert MultiAgent._pace_drop(snapshot(times)) is None


def test_a_cliff_is_worth_a_stop_early_but_not_near_the_flag():
    # Synthetic 40-lap race: AAA has run MEDIUM then HARD, so no stop is needed for the rule.
    from tests.test_strategy import synthetic_snapshot
    from tools.strategy import best_plans, fit_pace
    early, late = synthetic_snapshot(28), synthetic_snapshot(37)
    for snap in (early, late):
        assert best_plans(snap, fit_pace(snap))[0][1] == []              # no cliff: no stop
    # 3 s/lap extra: 12 laps of it (36 s) beat a ~22 s stop; 3 laps (9 s) don't.
    assert best_plans(early, fit_pace(early), extra_s_per_lap=3.0)[0][1] != []
    assert best_plans(late, fit_pace(late), extra_s_per_lap=3.0)[0][1] == []


def test_red_flag_laps_are_not_read_as_traffic():
    """Monza 2026 lap 3 was red-flagged: the slow lap is the whole field, not NOR stuck behind COL
    (stuck_now used to say 24 s/lap lost)."""
    from data.state import get_state
    from tools.traffic import stuck_now
    snap = get_state("2026_monza", 3, "NOR")
    assert lap_flags(snap)[3] == ["red flag (whole field slowed)"]
    assert stuck_now(snap) is None
