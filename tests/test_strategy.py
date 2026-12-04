"""The agents' own race model and the simulate tool (#29): fitted from the snapshot only."""

import numpy as np
import pandas as pd
import pytest

from data.loader import read_race, read_weather
from data.state import build_snapshot, get_state
from tests.fixtures.synthetic_race import BASE, FUEL, OFFSET, PIT_LOSS, WEAR, synthetic_race
from tools.registry import run_tool
from tools.strategy import PRIOR, best_plans, fit_pace, plan_time, simulate

RC_COLS = ["lap", "time", "category", "flag", "scope", "sector", "driver", "message"]


def synthetic_snapshot(lap, ego="AAA"):
    laps, meta = synthetic_race(noise=0.02)
    laps["position"] = laps.groupby("lap")["lap_end"].rank(method="first").astype(int)
    return build_snapshot(laps, pd.DataFrame(columns=RC_COLS), meta, lap, ego)


def test_recovers_the_synthetic_race_parameters_late_in_the_race():
    m = fit_pace(synthetic_snapshot(38))
    for c in WEAR:
        assert m.wear[c] == pytest.approx(WEAR[c], abs=0.02), c
        assert m.offset[c] == pytest.approx(OFFSET[c], abs=0.25), c
    assert m.fuel == pytest.approx(FUEL, abs=0.02)
    assert m.pit_loss == pytest.approx(PIT_LOSS, abs=1.5)               # all four stops seen by lap 38
    for d in BASE:                                                       # pace order right
        assert m.base[d] - m.base["AAA"] == pytest.approx(BASE[d] - BASE["AAA"], abs=0.2)


def test_early_in_the_race_the_priors_carry_it():
    m = fit_pace(synthetic_snapshot(3))
    assert m.confidence == "low"
    assert m.wear["HARD"] == pytest.approx(PRIOR["wear"]["HARD"], abs=0.02)
    assert m.pit_loss == PRIOR["pit_loss"]
    assert any("pit loss" in n for n in m.notes)


def test_closed_form_stint_time_matches_lap_by_lap_sum():
    m = fit_pace(synthetic_snapshot(20))
    by_lap = sum(m.lap_time("BBB", "HARD", age, lap) for age, lap in zip(range(3, 3 + 15), range(21, 36)))
    assert m.stint_time("BBB", "HARD", 21, 35, 3) == pytest.approx(by_lap)
    assert np.allclose(m.stint_time("BBB", "HARD", np.array([21, 30]), np.array([35, 29]), 3),
                       [by_lap, 0.0])                                    # vectorised; empty stint is 0


def test_best_plan_is_legal_and_agrees_with_simulate():
    snap = synthetic_snapshot(10, ego="CCC")                             # on HARD: must still fit another compound
    best = best_plans(snap)
    t, plan = best[0]
    assert plan and {c for _, c in plan} - {"HARD"}
    assert [x for x, _ in best] == sorted(x for x, _ in best)
    out = simulate(snap, [{"lap": lap, "compound": c} for lap, c in plan])
    assert out["predicted_time_to_flag_s"] == pytest.approx(t, abs=0.05)
    assert out["two_compound_rule_met"]
    assert not simulate(snap, [])["two_compound_rule_met"]


def test_stop_under_safety_car_is_cheaper():
    laps, meta = synthetic_race(noise=0.02)
    laps["position"] = laps.groupby("lap")["lap_end"].rank(method="first").astype(int)
    t = laps[(laps.driver == "CCC") & (laps.lap == 10)].lap_end.iloc[0]
    rc = pd.DataFrame([dict(lap=10, time=t - 5, category="SafetyCar", flag=None, scope="Track", sector=None,
                            driver=None, message="SAFETY CAR DEPLOYED")], columns=RC_COLS)
    green = build_snapshot(laps, pd.DataFrame(columns=RC_COLS), meta, 10, "CCC")
    sc = build_snapshot(laps, rc, meta, 10, "CCC")
    m = fit_pace(green)
    stop_now = [(11, "MEDIUM")]
    assert plan_time(m, green, "CCC", "HARD", green.ego.tyre_age, stop_now) - \
        plan_time(m, sc, "CCC", "HARD", sc.ego.tyre_age, stop_now) == pytest.approx(0.5 * m.pit_loss, abs=0.01)


def test_same_answer_whatever_comes_after_now():
    laps, rc, meta = read_race("2026_budapest")
    weather = read_weather("2026_budapest")
    t = float(laps[(laps.driver == "LEC") & (laps.lap == 30)].lap_end.iloc[0])
    full = build_snapshot(laps, rc, meta, 30, "LEC", weather)
    cut = build_snapshot(laps[laps.lap_end <= t], rc[rc.time <= t], meta, 30, "LEC", weather[weather.time <= t])
    plan = [{"lap": 45, "compound": "HARD"}]
    assert simulate(full, plan) == simulate(cut, plan)
    assert best_plans(full) == best_plans(cut)


def test_bad_plans_come_back_as_errors_through_the_registry(tmp_path):
    snap = get_state("2026_budapest", 30, "LEC")
    for stops in ([{"lap": 20, "compound": "HARD"}], [{"lap": 40, "compound": "INTER"}], "box now", [{"lap": 40}]):
        out = run_tool("simulate", {"stops": stops}, snap, agent="Strategist", log_dir=tmp_path)
        assert "error" in out, stops
    ok = run_tool("simulate", {"stops": [{"lap": 45, "compound": "HARD"}], "rival_assumptions": {"VER": [33]}},
                  snap, agent="Strategist", log_dir=tmp_path)
    assert ok["predicted_time_to_flag_s"] > 0
    ver = next((r for r in ok["rivals"] if r["driver"] == "VER"), None)
    assert ver is None or ver["assumed_stops"] == [{"lap": 33, "compound": ver["assumed_stops"][0]["compound"]}]


def test_a_nearby_car_on_wets_keeps_its_place():
    import dataclasses
    from data.schema import Compound
    snap = get_state("2026_budapest", 30, "LEC")
    me = snap.ego
    ahead = next(d for d in snap.drivers if d.position == me.position - 1)
    wet = dataclasses.replace(ahead, compound=Compound.INTERMEDIATE)
    swapped = dataclasses.replace(snap, drivers=tuple(wet if d.driver == ahead.driver else d for d in snap.drivers))
    out = simulate(swapped, [{"lap": 45, "compound": "HARD"}])
    assert ahead.driver not in {r["driver"] for r in out["rivals"]}
    running = [d for d in swapped.drivers if not d.retired and d.position is not None and d.gap_to_leader is not None]
    i = next(k for k, d in enumerate(running) if d.driver == me.driver)
    first = min(d.position for d in running[max(0, i - 4): i + 5])
    dry_ahead = sum(r["gap_at_flag_s"] < 0 for r in out["rivals"])
    assert out["predicted_position"] == first + dry_ahead + 1            # the car on wets still counts ahead
    assert "wets" in out["not_modelled"]
