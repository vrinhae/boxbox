"""Traffic tools: passing difficulty, where a stop rejoins, being stuck now."""

from tests.test_lap_flags import snapshot
from tools.traffic import DEFAULT_PASS_PACE_S, passing, rejoin, stuck_now


def test_few_battles_fall_back_to_a_typical_figure():
    p = passing(snapshot({"AAA": [90.0] * 5, "BBB": [95.0] * 5}, ego="AAA"))
    assert p["battles_seen"] == 0 and p["pace_needed_for_even_chance_s"] == DEFAULT_PASS_PACE_S


def test_a_stop_that_drops_us_right_behind_a_car_on_our_lap():
    # EGO leads SLW by ~22 s (one stop's loss): stopping drops it just behind SLW, on the same lap.
    ego, slw = [90.0] * 10, [90.0] * 10
    slw[0] += 21.0                                                  # SLW 21 s behind from lap 1
    snap = snapshot({"EGO": ego, "SLW": slw})
    r = rejoin(snap, 11, "HARD", pass_pace=5.0)                     # a track where nobody can pass
    assert r["rejoin_behind"]["driver"] == "SLW" and r["rejoin_behind"]["on_our_lap"] is True
    assert r["likely_stuck"] is True
    assert rejoin(snap, 11, "HARD", pass_pace=-5.0)["likely_stuck"] is False   # easy passing: not stuck


def test_stuck_behind_the_same_car():
    ego = [90.0] * 6 + [91.0, 91.0, 91.0]
    led = [89.5] + [90.0] * 5 + [91.0, 91.0, 91.0]                  # 0.5 s ahead, slow for the last 3 laps
    s = stuck_now(snapshot({"EGO": ego, "LED": led}))
    assert s["behind"] == "LED" and s["laps"] >= 2
    assert stuck_now(snapshot({"EGO": ego})) is None                # alone: not stuck
