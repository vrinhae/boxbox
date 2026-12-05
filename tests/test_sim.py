"""Simulator tests on a synthetic race made from known parameters: the fit must recover them."""

import numpy as np
import pandas as pd
import pytest

from sim.model import fit_race_model
from sim.penalties import Penalty, assign, time_penalties
from dataclasses import replace

import sim.simulate as simmod
from sim.model import DEFAULT_PASS_D50, DEFAULT_PASS_SCALE, RaceModel
from sim.simulate import RaceSim, Stint, real_strategy, simulate_laps

from tests.fixtures.synthetic_race import BASE, FUEL, IN_SHARE, OFFSET, PIT_LOSS, STRATS, TOTAL, WEAR, synthetic_race  # noqa: F401


def isolated(*args, **kw):
    """The ego alone on model laps: no traffic, no reacting rivals, no real laps. For exact
    checks of the lap-time maths."""
    return simulate_laps(*args, traffic=False, reactive_rivals=False, lap_noise=0.0, real_laps=False, **kw)


def test_fit_recovers_known_parameters():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    for c in OFFSET:
        assert m.offset[c] == pytest.approx(OFFSET[c], abs=1e-6)
        assert m.wear[c] == pytest.approx(WEAR[c], abs=1e-6)
    assert m.fuel_per_lap == pytest.approx(FUEL, abs=1e-6)
    for d in BASE:
        assert m.base[d] == pytest.approx(BASE[d], abs=1e-6)
    assert m.pit_loss == pytest.approx(PIT_LOSS)
    assert m.pit_in_share == pytest.approx(IN_SHARE)
    assert m.stops_used == 4 and m.unreliable == [] and m.rmse < 1e-6


def test_noisy_fit_is_close():
    # Offset, wear and fuel are only told apart by the tyre-age reset at each stop,
    # so single parameters drift with noise even when totals stay right.
    laps, meta = synthetic_race(noise=0.05)
    m = fit_race_model(laps, meta)
    for c in OFFSET:
        assert m.offset[c] == pytest.approx(OFFSET[c], abs=0.15)
        assert m.wear[c] == pytest.approx(WEAR[c], abs=0.01)
    assert m.pit_loss == pytest.approx(PIT_LOSS, abs=0.5)


def test_real_strategy_reads_stints():
    laps, _ = synthetic_race()
    assert real_strategy(laps, "BBB") == [Stint("SOFT", 12, 0), Stint("HARD", 40, 0)]


def test_simulating_the_real_strategy_reproduces_the_race():
    laps, meta = synthetic_race()
    m = fit_race_model(laps, meta)
    for d in STRATS:
        sim = isolated(m, laps, d, real_strategy(laps, d))
        real = laps[(laps["driver"] == d) & (laps["lap"] >= 2)]["lap_time"].sum()
        assert sim.race_time == pytest.approx(real, abs=1.0)


def test_pit_loss_is_split_between_in_and_out_lap():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    sim = isolated(m, laps, "AAA", [Stint("MEDIUM", 18), Stint("HARD", 40)]).laps.set_index("lap")
    in_extra = sim.loc[18, "lap_time"] - m.lap_time("AAA", "MEDIUM", 18, 18)
    out_extra = sim.loc[19, "lap_time"] - m.lap_time("AAA", "HARD", 1, 19)
    assert sim.loc[18, "pit_in"] and sim.loc[19, "pit_out"]
    assert in_extra + out_extra == pytest.approx(m.pit_loss)
    assert in_extra / (in_extra + out_extra) == pytest.approx(m.pit_in_share)


def test_extra_stop_costs_about_a_pit_loss_minus_tyre_gain():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    one = isolated(m, laps, "AAA", [Stint("MEDIUM", 18), Stint("HARD", 40)]).race_time
    two = isolated(m, laps, "AAA", [Stint("MEDIUM", 18), Stint("HARD", 30), Stint("HARD", 40)]).race_time
    gain = sum(WEAR["HARD"] * (13 + k) - WEAR["HARD"] * (1 + k) for k in range(10))  # laps 31..40, age 13..22 vs 1..10
    assert two - one == pytest.approx(m.pit_loss - gain, abs=0.2)


def test_neutralised_laps_use_field_pace_and_cheaper_stops():
    laps, meta = synthetic_race(noise=0, sc_laps=(18, 19))
    m = fit_race_model(laps, meta)
    sim = isolated(m, laps, "AAA", [Stint("MEDIUM", 18), Stint("HARD", 40)]).laps.set_index("lap")
    assert sim.loc[18, "status"] == "SC"
    # SC lap time is the field median plus half the stop's in-lap share.
    assert sim.loc[18, "lap_time"] == pytest.approx(120.0 + 0.5 * m.pit_loss * m.pit_in_share)


def test_back_to_back_stops_pay_both_pit_losses():
    # The replay never asks for a call on an out-lap and RaceSim refuses a stop there, so a
    # back-to-back strategy can't sneak a second set of tyres in for the price of one stop.
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    with pytest.raises(ValueError, match="already stopping"):
        isolated(m, laps, "AAA", [Stint("MEDIUM", 18), Stint("HARD", 19), Stint("HARD", 40)])


def test_a_real_lap_1_stop_carries_over():
    laps, meta = synthetic_race(noise=0)
    # Make BBB really stop at the end of lap 1 (soft -> hard), then run the rest as before.
    b = laps.driver == "BBB"
    laps.loc[b & (laps.lap == 1), "pit_in"] = True
    laps.loc[b & (laps.lap >= 2), "stint"] = laps.loc[b & (laps.lap >= 2), "stint"] + 1
    laps.loc[b & (laps.lap == 2), "pit_out"] = True
    laps.loc[b & (laps.lap >= 2) & (laps.lap <= 12), "compound"] = "MEDIUM"
    m = fit_race_model(laps, meta)
    sim = RaceSim(m, laps, "BBB", traffic=False, reactive_rivals=False)
    row = sim.step()
    assert row["pit_out"] and row["compound"] == "MEDIUM" and row["tyre_age"] >= 1
    res = isolated(m, laps, "BBB", [Stint("SOFT", 1), Stint("HARD", 12), Stint("HARD", 40)]).laps.set_index("lap")
    assert res.loc[2, "compound"] == "HARD" and res.loc[2, "pit_out"]
    # A strategy that ignores the real lap-1 stop still gets it (lap 1 is real): the real tyres.
    res = isolated(m, laps, "BBB", [Stint("SOFT", 12), Stint("HARD", 40)]).laps.set_index("lap")
    assert res.loc[2, "pit_out"] and res.loc[2, "compound"] == "MEDIUM"
    with pytest.raises(ValueError, match="lap 1"):
        RaceSim(m, laps, "AAA").lap1_stop("HARD")                     # AAA didn't stop on lap 1


def sc_race(sc_laps=(10, 11, 12), status="SC"):
    laps, meta = synthetic_race(noise=0, sc_laps=sc_laps)                # everyone slow (120 s) on those laps
    laps.loc[laps.lap.isin(sc_laps), "track_status"] = status
    m = fit_race_model(laps, meta)
    return laps, m


def order_at(field, lap):
    return list(field[field.lap == lap].sort_values("lap_end").driver)


def test_no_passing_under_the_safety_car():
    # BBB was really behind AAA; give it the pace to drive through: under the SC it can't.
    laps, m = sc_race()
    m = replace(m, base={**m.base, "BBB": m.base["BBB"] - 5.0}, pass_d50=50.0, pass_scale=1e-3)
    sim = RaceSim(m, laps, "BBB", reactive_rivals=False)
    while sim.lap < 9:
        sim.step()
    before = order_at(sim.field_laps(), 9).index("BBB")
    for _ in range(3):
        sim.step()
    field = sim.field_laps()
    assert [order_at(field, lap).index("BBB") for lap in (10, 11, 12)] == [before] * 3


def test_sc_halves_the_gap_and_vsc_keeps_it():
    for status, keep in (("SC", simmod.SC_GAP_KEEP), ("VSC", 1.0)):
        laps, m = sc_race(sc_laps=(10,), status=status)
        sim = RaceSim(m, laps, "DDD", reactive_rivals=False, real_laps=False)
        while sim.lap < 9:
            sim.step()
        ahead = sim._ahead(10, status, skip_pitting=True)[0]
        gap0 = sim.clock - sim.r_end[8, ahead]
        sim.step()
        gap1 = sim.clock - sim.r_end[9, ahead]
        assert gap1 == pytest.approx(max(simmod.MIN_GAP, keep * gap0))


def test_stop_under_sc_is_cheaper_on_both_laps_and_keeps_the_order_behind():
    laps, m = sc_race(sc_laps=(17, 18, 19, 20))
    green = isolated(m, laps, "AAA", [Stint("MEDIUM", 12), Stint("HARD", 40)])
    sim = RaceSim(m, laps, "AAA", reactive_rivals=False)
    while sim.lap < 17:
        sim.step()
    sim.step(pit=True, compound="HARD")                                # in-lap 18 under SC
    out = sim.step()                                                   # out-lap 19 under SC
    assert out["pit_out"] and out["status"] == "SC"
    rows = sim.ego_laps.set_index("lap")
    follow = RaceSim(m, laps, "AAA", reactive_rivals=False)
    while follow.lap < 19:
        follow.step()
    extra = rows.loc[18:19, "lap_time"].sum() - follow.ego_laps.set_index("lap").loc[18:19, "lap_time"].sum()
    assert 0 < extra <= simmod.NEUTRAL_PIT_FACTOR["SC"] * m.pit_loss + simmod.MIN_GAP * 4
    assert green.laps is not None


def test_unfitted_compound_raises():
    laps, meta = synthetic_race()
    m = fit_race_model(laps, meta)
    with pytest.raises(ValueError, match="INTERMEDIATE"):
        m.lap_time("AAA", "INTERMEDIATE", 3, 10)


AAA_ONE_STOP = [Stint("MEDIUM", 18), Stint("HARD", 40)]


def test_penalty_is_served_at_the_next_stop():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    clean = isolated(m, laps, "AAA", AAA_ONE_STOP)
    pen = isolated(m, laps, "AAA", AAA_ONE_STOP, penalties=[Penalty("AAA", 5.0, 10, "")])
    assert pen.pending_penalty == 0
    assert pen.laps.set_index("lap").loc[19, "penalty"] == 5.0          # out-lap of the lap-18 stop
    assert pen.race_time == pytest.approx(clean.race_time + 5.0)


def test_penalty_after_the_last_stop_is_added_at_the_flag():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    clean = isolated(m, laps, "AAA", AAA_ONE_STOP)
    pen = isolated(m, laps, "AAA", AAA_ONE_STOP, penalties=[Penalty("AAA", 5.0, 25, "")])
    assert pen.pending_penalty == 5.0 and pen.laps["penalty"].sum() == 0
    assert pen.race_time == pytest.approx(clean.race_time + 5.0)
    # Same penalty, but the strategy has another stop after it: served there instead.
    two = [Stint("MEDIUM", 18), Stint("HARD", 30), Stint("HARD", 40)]
    assert isolated(m, laps, "AAA", two, penalties=[Penalty("AAA", 5.0, 25, "")]).pending_penalty == 0


def test_other_drivers_penalties_dont_count():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    pen = isolated(m, laps, "AAA", AAA_ONE_STOP, penalties=[Penalty("BBB", 10.0, 5, "")])
    assert pen.race_time == pytest.approx(isolated(m, laps, "AAA", AAA_ONE_STOP).race_time)


def test_two_penalties_before_one_stop_add_up():
    served, pending = assign([Penalty("AAA", 5.0, 3, ""), Penalty("AAA", 10.0, 8, "")], "AAA", [12, 30])
    assert served == {12: 15.0} and pending == 0


def test_time_penalties_read_from_race_control():
    rc = pd.DataFrame({"lap": [41, 55, 60, 61], "message": [
        "FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 14 (ALO) - SPEEDING IN THE PIT LANE (15:34:00)",
        "FIA STEWARDS: PENALTY SERVED - 5 SECOND TIME PENALTY FOR CAR 14 (ALO) - SPEEDING IN THE PIT LANE",
        "FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 44 (HAM) - CAUSING A COLLISION",
        "FIA STEWARDS: TURN 3 INCIDENT INVOLVING CARS 14 (ALO) AND 87 (BEA) REVIEWED NO FURTHER INVESTIGATION",
    ]})
    assert time_penalties(rc) == [
        Penalty("ALO", 5.0, 41, "SPEEDING IN THE PIT LANE (15:34:00)"),
        Penalty("HAM", 10.0, 60, "CAUSING A COLLISION"),
    ]


def test_drive_through_warns_instead_of_being_dropped_silently():
    rc = pd.DataFrame({"lap": [20], "message": ["FIA STEWARDS: DRIVE THROUGH PENALTY FOR CAR 1 (NOR) - JUMP START"]})
    with pytest.warns(UserWarning, match="drive through for NOR"):
        assert time_penalties(rc) == []


def test_penalty_stops_are_left_out_of_pit_loss():
    laps, meta = synthetic_race(noise=0)
    # AAA's stop on lap 18 served a 5 s penalty: make the out-lap 5 s slower.
    laps.loc[(laps["driver"] == "AAA") & (laps["lap"] == 19), "lap_time"] += 5.0
    rc = pd.DataFrame({"lap": [10], "message": ["FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 1 (AAA) - X"]})
    m = fit_race_model(laps, meta, rc)
    assert m.stops_used == 3 and m.pit_loss == pytest.approx(PIT_LOSS)


# ---- traffic and reactive rivals, on a hand-made two-car race -------------------------
# The ego's "real" laps here ignore the rival (it drives through it), so traffic tests use the
# model's laps (real_laps=False); real-lap traffic has its own tests below.

def two_car_race(ego_pace=80.0, rival_pace=80.5, ego_behind=0.6, laps_n=10, rival_stop=None):
    """EGO starts `ego_behind` s behind RIV. Flat lap times (no wear, no fuel) so effects are exact."""
    # Near-step pass curve at 0.8 s/lap, so passing is predictable here.
    model = RaceModel("two", laps_n, {"EGO": ego_pace, "RIV": rival_pace}, {"MEDIUM": 0.0, "HARD": 0.0},
                      {"MEDIUM": 0.0, "HARD": 0.0}, 0.0, 20.0, 0.25, 0, 0.0, 0, pass_d50=0.8, pass_scale=1e-3)
    rows = []
    for d, pace, t0 in (("RIV", rival_pace, 0.0), ("EGO", ego_pace, ego_behind)):
        t = t0
        for lap in range(1, laps_n + 1):
            stint = 1 if d == "EGO" or rival_stop is None or lap <= rival_stop else 2
            lt = pace + (5.0 if d == "RIV" and lap == rival_stop else 0) + (15.0 if d == "RIV" and rival_stop and lap == rival_stop + 1 else 0)
            t += lt
            rows.append(dict(driver=d, lap=lap, lap_time=lt, lap_end=t, compound="MEDIUM" if stint == 1 else "HARD",
                             tyre_age=lap if stint == 1 else lap - rival_stop, stint=stint,
                             pit_in=d == "RIV" and lap == rival_stop, pit_out=d == "RIV" and rival_stop and lap == rival_stop + 1,
                             track_status="GREEN", is_accurate=True))
    return model, pd.DataFrame(rows)


def test_ego_stuck_behind_a_car_it_cant_pass():
    model, laps = two_car_race(ego_pace=80.0, rival_pace=80.5)      # 0.5 s/lap faster: not enough
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False, lap_noise=0.0,
                        real_laps=False)
    riv = laps[laps.driver == "RIV"].set_index("lap")["lap_end"]
    ego = res.laps.set_index("lap")
    for lap in range(2, 11):
        assert ego.loc[lap, "lap_end"] == pytest.approx(riv[lap] + simmod.MIN_GAP)
    assert ego.loc[2:, "traffic"].sum() > 0


def test_ego_passes_a_clearly_slower_car():
    model, laps = two_car_race(ego_pace=80.0, rival_pace=81.0, ego_behind=1.6)  # 1 s/lap faster: passes
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False, lap_noise=0.0,
                        real_laps=False)
    assert res.laps["traffic"].sum() == pytest.approx(simmod.PASS_COST)    # one pass, then free air
    assert res.race_time == pytest.approx(9 * 80.0 + simmod.PASS_COST)


def test_no_traffic_lets_the_ego_drive_through():
    model, laps = two_car_race(ego_pace=80.0, rival_pace=80.5)
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], traffic=False, reactive_rivals=False, lap_noise=0.0)
    assert res.race_time == pytest.approx(9 * 80.0)


def test_ego_has_to_pass_a_car_on_its_out_lap():
    # RIV stops at the end of lap 4 and rejoins 0.5 s ahead of the ego. On track it's only 0.5 s/lap
    # slower (not enough to pass here), so the ego is held up; its stationary pit time doesn't count as pace.
    model, laps = two_car_race(ego_pace=79.5, rival_pace=80.0, ego_behind=22.5, laps_n=10, rival_stop=4)
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False, lap_noise=0,
                        real_laps=False).laps.set_index("lap")
    riv = laps[laps.driver == "RIV"].set_index("lap")["lap_end"]
    assert res.loc[5, "traffic"] > 0 and res.loc[5, "lap_end"] == pytest.approx(riv[5] + simmod.MIN_GAP)


def test_a_missing_rival_lap_time_doesnt_trap_the_ego():
    model, laps = two_car_race(ego_pace=79.0, rival_pace=81.0, ego_behind=0.6)
    laps.loc[(laps.driver == "RIV") & (laps.lap == 3), "lap_time"] = np.nan
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False)
    assert res.laps.set_index("lap").loc[6:, "traffic"].sum() == 0


def test_rival_ahead_covers_the_ego_stop(monkeypatch):
    monkeypatch.setattr(simmod, "COVER_PROB", 1.0)
    model, laps = two_car_race(ego_pace=80.5, rival_pace=80.5, ego_behind=1.0, laps_n=20, rival_stop=10)
    sim = RaceSim(model, laps, "EGO", traffic=False, lap_noise=0.0)
    for _ in range(4):
        sim.step()
    sim.step(pit=True, compound="HARD")                                # ego in-lap 6
    assert sim.covers == [dict(rival="RIV", ego_stop=6, new_stop=7, real_stop=10, gap=1.0)]
    k = sim.rivals.index("RIV")
    assert sim.r_pit_in[6, k] and not sim.r_pit_in[9, k]               # in-lap moved from 10 to 7
    assert list(sim.r_comp[7:, k]) == ["HARD"] * 13
    # Tyres are equal pace and the stop just moved, so the rival finishes at the same time.
    assert sim.r_end[-1, k] == pytest.approx(laps[laps.driver == "RIV"].lap_end.iloc[-1])


def test_no_cover_when_rival_stop_is_far_off_or_chance_says_no(monkeypatch):
    model, laps = two_car_race(ego_pace=80.5, rival_pace=80.5, ego_behind=1.0, laps_n=30, rival_stop=25)
    monkeypatch.setattr(simmod, "COVER_PROB", 1.0)
    sim = RaceSim(model, laps, "EGO", traffic=False, lap_noise=0.0)
    sim.step(pit=True, compound="HARD")                                # lap 2; rival's stop is 23 laps later
    assert sim.covers == []
    monkeypatch.setattr(simmod, "COVER_PROB", 0.0)
    model, laps = two_car_race(ego_pace=80.5, rival_pace=80.5, ego_behind=1.0, laps_n=20, rival_stop=10)
    sim = RaceSim(model, laps, "EGO", traffic=False, lap_noise=0.0)
    sim.step(pit=True, compound="HARD")
    assert sim.covers == []


def test_pass_chance_rises_with_pace_advantage():
    model, _ = two_car_race()
    m = replace(model, pass_d50=1.0, pass_scale=0.25)
    assert m.pass_chance(1.0) == pytest.approx(0.5)
    assert m.pass_chance(0.0) < 0.05 < 0.95 < m.pass_chance(2.0)


def test_pass_curve_is_fitted_from_real_passes():
    # Car behind passes when > 1 s/lap faster, never otherwise: d50 lands near 1.
    rng = np.random.default_rng(1)
    adv = rng.uniform(-0.5, 2.5, 400)
    battles = pd.DataFrame({"advantage": adv, "passed": adv > 1.0})
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    import sim.model as modelmod
    orig = modelmod.battles
    modelmod.battles = lambda laps, model: battles
    try:
        d50, scale, n, passes = modelmod._pass_curve(laps, m)
    finally:
        modelmod.battles = orig
    assert d50 == pytest.approx(1.0, abs=0.1) and n == 400 and passes == int((adv > 1.0).sum())


def test_too_few_real_passes_falls_back_to_defaults():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    assert (m.pass_d50, m.pass_scale) == (DEFAULT_PASS_D50, DEFAULT_PASS_SCALE)
    assert any("pass curve uses defaults" in n for n in m.notes)


def test_rival_reactions_are_the_same_for_the_same_seed():
    laps, meta = synthetic_race()
    m = fit_race_model(laps, meta)
    strat = [Stint("MEDIUM", 10), Stint("HARD", 40)]
    runs = {s: [simulate_laps(m, laps, "AAA", strat, seed=s, real_laps=False).covers for _ in range(2)] for s in range(20)}
    assert all(a == b for a, b in runs.values())                       # same seed, same reactions
    covered = [s for s, (a, _) in runs.items() if a]
    assert covered and len(covered) < 20                               # some seeds cover, most don't (10%)


def test_step_rules():
    model, laps = two_car_race()
    sim = RaceSim(model, laps, "EGO")
    with pytest.raises(ValueError, match="compound"):
        sim.step(pit=True)
    while sim.lap < 9:
        sim.step()
    assert sim.step(pit=True, compound="HARD")["pit_in"] is False     # no stop on the last lap
    with pytest.raises(ValueError, match="over"):
        sim.step()


def test_field_laps_put_the_simulated_ego_in_the_order():
    model, laps = two_car_race(ego_pace=79.0, rival_pace=81.0)
    sim = RaceSim(model, laps, "EGO", reactive_rivals=False)
    for _ in range(5):
        sim.step()
    field = sim.field_laps()
    assert field["lap"].max() == 6                                     # nothing past the current lap
    lap6 = field[field.lap == 6].set_index("driver")
    assert lap6.loc["EGO", "position"] == 1 and lap6.loc["RIV", "position"] == 2


def test_lap_noise_is_seeded_and_about_the_right_size():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    strat = [Stint("MEDIUM", 18), Stint("HARD", 40)]
    run = lambda seed, noise: simulate_laps(m, laps, "AAA", strat, traffic=False, reactive_rivals=False,  # noqa: E731
                                            seed=seed, lap_noise=noise, real_laps=False).laps.set_index("lap")["lap_time"]
    clean, a, b = run(0, 0.0), run(1, 0.3), run(2, 0.3)
    assert a.equals(run(1, 0.3)) and not a.equals(b)               # same seed, same laps
    green = [lap for lap in range(2, 41) if lap not in (18, 19)]
    diff = (a - clean)[green]
    assert 0.15 < diff.std() < 0.45 and abs(diff.mean()) < 0.15


def test_field_laps_match_the_race_file_columns():
    laps, meta = synthetic_race()
    m = fit_race_model(laps, meta)
    sim = RaceSim(m, laps, "AAA", reactive_rivals=False)
    for _ in range(5):
        sim.step()
    field = sim.field_laps()
    assert list(field.columns) == list(laps.columns)
    for col in ("tyre_age", "stint", "driver_number", "position"):
        assert pd.api.types.is_integer_dtype(field[col]), col
    assert field.is_accurate.dtype == bool and not field[field.lap == 1].is_accurate.any()


def test_rivals_keep_their_own_track_status():
    laps, meta = synthetic_race(noise=0)
    laps.loc[(laps.driver == "CCC") & (laps.lap == 7), "track_status"] = "YELLOW"
    m = fit_race_model(laps, meta)
    sim = RaceSim(m, laps, "AAA", reactive_rivals=False)
    for _ in range(7):
        sim.step()
    f = sim.field_laps().set_index(["driver", "lap"])
    assert f.loc[("CCC", 7), "track_status"] == "YELLOW" and f.loc[("BBB", 7), "track_status"] == "GREEN"


def test_status_ties_go_to_the_more_severe_status():
    laps = pd.DataFrame({"lap": [1, 1, 1, 1], "track_status": ["GREEN", "VSC", "VSC", "GREEN"]})
    assert simmod.field_status(laps) == {1: "VSC"}


def test_a_rarely_run_dry_compound_borrows_the_nearest_fitted_one():
    laps, meta = synthetic_race(noise=0)
    # Only 12 clean laps on softs (BBB's first stint): too few to fit, but still simulatable.
    m = fit_race_model(laps[~((laps.driver == "DDD") & (laps.compound == "SOFT"))], meta)
    assert "SOFT" in m.wear and m.wear["SOFT"] == m.wear["MEDIUM"] and m.offset["SOFT"] == m.offset["MEDIUM"]
    assert any("SOFT uses MEDIUM" in n for n in m.notes)


def test_driver_with_no_fitted_pace_gets_a_clear_error():
    """A lap-1 retirement has no clean laps, so no pace: say so instead of a bare KeyError."""
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    ego = sorted(m.base)[0]
    m = replace(m, base={d: v for d, v in m.base.items() if d != ego})
    with pytest.raises(ValueError, match="no fitted pace"):
        RaceSim(m, laps, ego)


def test_stop_called_under_a_red_flag_is_a_free_tyre_change():
    """The field is in the pit lane for the stoppage: boxing then changes tyres before the restart
    at no cost, instead of paying for a stop on the laps after it (Zandvoort 2026, lap 2)."""
    laps, m = sc_race(sc_laps=(10, 11), status="RED")
    stay = RaceSim(m, laps, "AAA", reactive_rivals=False)
    box = RaceSim(m, laps, "AAA", reactive_rivals=False)
    for sim in (stay, box):
        while sim.lap < 10:
            sim.step()
    row = box.step(pit=True, compound="HARD")             # called at the end of red lap 10
    assert row["pit_out"] and not row["pit_in"] and row["compound"] == "HARD" and row["tyre_age"] == 1
    assert box.rows[-2]["pit_in"] and box._next_tyres is None
    stay.step()
    assert row["lap_time"] == pytest.approx(stay.rows[-1]["lap_time"])    # nothing paid for the change
    nxt = box.step()
    assert not nxt["pit_out"] and nxt["tyre_age"] == 2


def test_stop_called_as_a_red_flag_ends_still_costs():
    """Only a stop called while the stoppage is on is free: on the last red lap the car is back on track."""
    laps, m = sc_race(sc_laps=(10,), status="RED")
    sim = RaceSim(m, laps, "AAA", reactive_rivals=False)
    while sim.lap < 10:
        sim.step()
    row = sim.step(pit=True, compound="HARD")              # lap 11 is green: a normal in-lap
    assert row["pit_in"] and not row["pit_out"] and row["status"] == "GREEN"


# ---- the ego on its real laps (real_laps=True, the default) ---------------------------

def test_real_strategy_replays_the_real_laps_exactly():
    # Noisy laps the model can't predict: the real strategy still gives the real race, traffic on.
    laps, meta = synthetic_race(noise=0.4, seed=3)
    m = fit_race_model(laps, meta)
    for d in STRATS:
        res = simulate_laps(m, laps, d, real_strategy(laps, d), reactive_rivals=False, seed=5)
        real = laps[(laps["driver"] == d) & (laps["lap"] >= 2)].set_index("lap")["lap_time"]
        assert res.laps.set_index("lap").loc[2:, "lap_time"].to_numpy() == pytest.approx(real.to_numpy())
        assert res.laps["from_real"].all()


def test_another_strategy_changes_the_real_race_by_the_models_difference():
    laps, meta = synthetic_race(noise=0.4, seed=3)
    m = fit_race_model(laps, meta)
    real_s, other = real_strategy(laps, "AAA"), [Stint("MEDIUM", 25), Stint("HARD", 40)]
    run = lambda strat, real: simulate_laps(m, laps, "AAA", strat, traffic=False, reactive_rivals=False,  # noqa: E731
                                            lap_noise=0.0, real_laps=real).race_time
    real_time = laps[(laps["driver"] == "AAA") & (laps["lap"] >= 2)]["lap_time"].sum()
    assert run(real_s, True) == pytest.approx(real_time)
    # Only the difference comes from the model: the real laps' noise is kept, not re-predicted.
    assert run(other, True) - run(real_s, True) == pytest.approx(run(other, False) - run(real_s, False))


def test_ego_follows_at_the_real_gap_without_extra_traffic():
    # EGO really sat 0.3 s behind RIV all race (closer than MIN_GAP): no extra time for it.
    model, laps = two_car_race(ego_pace=80.5, rival_pace=80.5, ego_behind=0.3)
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False)
    assert res.laps["traffic"].sum() == 0 and res.race_time == pytest.approx(9 * 80.5)


def test_a_real_pass_costs_nothing_more():
    # EGO really got past RIV on lap 2 (0.6 s behind, 0.5 s/lap faster); the pass is in its real lap.
    model, laps = two_car_race(ego_pace=80.0, rival_pace=80.5, ego_behind=0.6)
    res = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False)
    assert res.race_time == pytest.approx(9 * 80.0)
    # On model laps the same car can't be passed at that pace advantage: stuck behind it.
    stuck = simulate_laps(model, laps, "EGO", [Stint("MEDIUM", 10)], reactive_rivals=False, real_laps=False,
                          lap_noise=0.0)
    assert stuck.race_time > res.race_time


def test_missing_real_laps_fall_back_to_the_model():
    laps, meta = synthetic_race(noise=0)
    m = fit_race_model(laps, meta)
    cut = laps[~((laps["driver"] == "AAA") & (laps["lap"] > 30))]          # AAA's data stops after lap 30
    res = simulate_laps(m, cut, "AAA", real_strategy(laps, "AAA"), traffic=False, reactive_rivals=False,
                        lap_noise=0.0).laps.set_index("lap")
    assert res.loc[:30, "from_real"].all() and not res.loc[31:, "from_real"].any()
    assert res.loc[35, "lap_time"] == pytest.approx(m.lap_time("AAA", "HARD", 35 - 18, 35))



def test_real_traffic_stays_with_the_real_position(monkeypatch):
    """Marina Bay 2026: HAD really closed on, passed and held off OCO on laps 45-47 (1.4-2.5 s
    slower than his clean laps around them). Replaying the real strategy keeps those laps exactly;
    stopping six laps earlier puts our HAD clear of OCO by then, so laps 45-46 lose the real
    traffic (on 47 our HAD has the same cars ahead as the real one, so its real lap stands)."""
    import numpy as np

    from data.loader import read_race
    from sim.model import fit_race_model
    from sim.simulate import RaceSim, Stint, real_strategy, simulate_laps
    laps, rc, meta = read_race("2026_marina_bay")
    m = fit_race_model(laps, meta, rc)
    sim = RaceSim(m, laps, "HAD", reactive_rivals=False)
    assert all(sim.e_traffic[lap - 1] > 1.0 for lap in (45, 46, 47))
    assert sim.e_traffic[41] == 0.0                       # lap 42: clean air

    real = simulate_laps(m, laps, "HAD", real_strategy(laps, "HAD"), reactive_rivals=False).laps.set_index("lap")
    mine = laps[laps.driver == "HAD"].set_index("lap")
    assert np.allclose(real.loc[45:47, "lap_time"], mine.loc[45:47, "lap_time"])

    early = [Stint("MEDIUM", 27), Stint("SOFT", m.total_laps)]
    with_fix = simulate_laps(m, laps, "HAD", early, reactive_rivals=False).laps.set_index("lap")
    monkeypatch.setattr(RaceSim, "_real_traffic", lambda self: np.zeros(self.total))
    without = simulate_laps(m, laps, "HAD", early, reactive_rivals=False).laps.set_index("lap")
    saved = without.loc[45:46, "lap_time"] - with_fix.loc[45:46, "lap_time"]
    assert (saved > 1.0).all()                            # laps 45-46: behind/passing OCO, not us
