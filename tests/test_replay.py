"""Replay loop, interim snapshot builder and baselines, on the synthetic 40-lap race."""

import pandas as pd
import pytest

from baselines.real_strategy import RealStrategy
from baselines.rule_based import RuleBased
from data.schema import Compound
from eval.decision import Decision
from eval.replay import replay
from eval.snapshot import build_snapshot
from sim.model import fit_race_model
from sim.simulate import RaceSim, real_strategy, simulate_laps
from tests.fixtures.synthetic_race import STRATS, TOTAL, synthetic_race
from tools.jsonl_log import read_events

RC_COLS = ["lap", "time", "category", "flag", "scope", "sector", "driver", "message"]


def race(rc_rows=()):
    laps, meta = synthetic_race()
    return laps, pd.DataFrame(list(rc_rows), columns=RC_COLS), meta


class Always:
    """Boxes every lap it's asked: checks the loop never asks during a stop."""
    name = "always"

    def decide(self, snap):
        return Decision(box=True, compound="HARD", reason="test")


# ---- snapshot: lookahead by time -----------------------------------------------------

def test_snapshot_only_has_what_happened_before_the_ego_crossed_the_line():
    laps, rc, meta = race()
    ego = laps[laps.lap == 10].sort_values("lap_end").driver.iloc[0]   # leading on lap 10: others finish it later
    sim = RaceSim(fit_race_model(laps, meta), laps, ego, traffic=False, reactive_rivals=False)
    for _ in range(9):
        sim.step()
    field = sim.field_laps()
    snap = build_snapshot(field, rc, meta, 10, ego)
    now = field[(field.driver == ego) & (field.lap == 10)].lap_end.iloc[0]
    ends = field.set_index(["driver", "lap"]).lap_end
    assert all(ends[(r.driver, r.lap)] <= now + 1e-9 for r in snap.history)
    assert max(r.lap for r in snap.history) == 10                       # capped at the ego's lap
    # Someone slower hasn't finished lap 10 yet, so their lap 10 isn't in the snapshot.
    slower = [d for d in STRATS if ends[(d, 10)] > now]
    assert slower and all(r.lap < 10 for r in snap.history if r.driver in slower)


def test_race_control_is_sliced_by_time_and_renumbered_to_the_ego_lap():
    laps, _, meta = race()
    m = fit_race_model(laps, meta)
    sim = RaceSim(m, laps, "DDD", reactive_rivals=False)
    for _ in range(9):
        sim.step()
    field = sim.field_laps()
    now = field[(field.driver == "DDD") & (field.lap == 10)].lap_end.iloc[0]
    rc = pd.DataFrame([
        dict(lap=11, time=now - 0.1, category="Flag", flag="YELLOW", message="YELLOW IN SECTOR 3"),  # leader's lap 11
        dict(lap=11, time=now + 5.0, category="SafetyCar", flag=None, message="SAFETY CAR DEPLOYED"),  # future
    ], columns=RC_COLS)
    snap = build_snapshot(field, rc, meta, 10, "DDD")
    assert [(r.lap, r.message) for r in snap.race_control] == [(10, "YELLOW IN SECTOR 3")]


def test_snapshot_order_and_gaps():
    laps, rc, meta = race()
    sim = RaceSim(fit_race_model(laps, meta), laps, "AAA", reactive_rivals=False)
    for _ in range(4):
        sim.step()
    snap = build_snapshot(sim.field_laps(), rc, meta, 5, "AAA")
    pos = [d.position for d in snap.drivers]
    assert pos == sorted(pos) and pos[0] == 1 and snap.drivers[0].gap_to_leader == 0.0
    for a, b in zip(snap.drivers, snap.drivers[1:]):
        if b.gap_ahead is not None:
            assert b.gap_ahead >= 0 and a.gap_behind == b.gap_ahead



def test_car_still_in_the_pit_lane_has_no_gap_rather_than_a_stale_one():
    # A car that was ahead hasn't finished this lap yet (e.g. a long pit stop): it now runs
    # behind us, and its last crossing must not show up as a negative gap or a tiny gap to the leader.
    laps, rc, meta = race()
    # Model laps: AAA really leads this fixture, and the test needs a car ahead of it.
    sim = RaceSim(fit_race_model(laps, meta), laps, "AAA", reactive_rivals=False, real_laps=False)
    for _ in range(4):
        sim.step()
    field = sim.field_laps()
    snap = build_snapshot(field, rc, meta, 5, "AAA")
    ahead = next(d.driver for d in snap.drivers if d.driver != "AAA")
    assert [d.driver for d in snap.drivers].index(ahead) < [d.driver for d in snap.drivers].index("AAA")
    late = field[~((field.driver == ahead) & (field.lap == 5))]
    snap = build_snapshot(late, rc, meta, 5, "AAA")
    order = [d.driver for d in snap.drivers]
    assert order.index(ahead) > order.index("AAA")                 # behind us on track now
    me, them = snap.drivers[order.index("AAA")], snap.drivers[order.index(ahead)]
    assert them.gap_to_leader is None and them.gap_ahead is None
    if order.index(ahead) == order.index("AAA") + 1:
        assert me.gap_behind is None
    for d in snap.drivers:
        assert d.gap_ahead is None or d.gap_ahead > 0
        assert d.gap_behind is None or d.gap_behind > 0


# ---- replay loop ---------------------------------------------------------------------

def test_real_strategy_through_the_loop_matches_the_simulator(tmp_path):
    laps, rc, meta = race()
    m = fit_race_model(laps, meta)
    for d in STRATS:
        r = replay("synthetic", d, RealStrategy(laps, d), data=(laps, rc, meta), log_dir=tmp_path, seed=3)
        direct = simulate_laps(m, laps, d, real_strategy(laps, d), seed=3)
        lap1 = laps[(laps.driver == d) & (laps.lap == 1)].lap_end.iloc[0]
        assert r["race_time"] == pytest.approx(lap1 + direct.race_time)
        assert r["stops"] == [st.end_lap for st in real_strategy(laps, d)[:-1]]


def test_log_has_a_decision_and_state_every_lap_and_reruns_replace_it(tmp_path):
    laps, rc, meta = race()
    for _ in range(2):
        r = replay("synthetic", "AAA", RuleBased(), data=(laps, rc, meta), log_dir=tmp_path)
    events = read_events(tmp_path / f"{r['run_id']}.jsonl")
    states = [e for e in events if e["event"] == "lap_state"]
    decisions = [e for e in events if e["event"] == "decision"]
    assert [e["lap"] for e in states if not e.get("final")] == list(range(1, TOTAL + 1))
    assert states[-1]["final"] and states[-1]["result"]["position"] == r["position"]
    assert len(decisions) == TOTAL - 1 - len(r["stops"])        # no call on out-laps
    assert all(e["reason"] for e in decisions)


def test_loop_never_asks_during_a_stop(tmp_path):
    laps, rc, meta = race()
    r = replay("synthetic", "AAA", Always(), data=(laps, rc, meta), log_dir=tmp_path)
    assert r["stops"] == list(range(2, TOTAL, 2))                # box, out-lap, box, out-lap...


def test_unknown_compound_is_refused(tmp_path):
    class Wets:
        name = "wets"

        def decide(self, snap):
            return Decision(box=True, compound="WET")

    laps, rc, meta = race()
    with pytest.raises(ValueError, match="WET"):
        replay("synthetic", "AAA", Wets(), data=(laps, rc, meta), log_dir=tmp_path)


# ---- rule-based baseline -------------------------------------------------------------

def test_rule_based_runs_a_legal_race(tmp_path):
    laps, rc, meta = race()
    for d in STRATS:
        r = replay("synthetic", d, RuleBased(), data=(laps, rc, meta), log_dir=tmp_path)
        events = read_events(tmp_path / f"{r['run_id']}.jsonl")
        last = [e for e in events if e["event"] == "lap_state" and not e.get("final")][-1]
        me = next(o for o in last["order"] if o["driver"] == d)
        assert 1 <= len(r["stops"]) <= 3
        assert all(s <= TOTAL - 3 for s in r["stops"])           # no stop in the last laps
        assert me["pit_stops"] == len(r["stops"])


def _sc_race(share):
    """Synthetic race with an SC on laps 15-16, deployed `share` of the way round CCC's lap 15."""
    laps, meta = synthetic_race(sc_laps=(15, 16))
    me = laps[(laps.driver == "CCC") & (laps.lap == 15)].iloc[0]
    deployed = me.lap_start + share * me.lap_time
    cleared = laps.loc[laps.lap == 16, "lap_end"].max()
    # Snapshots read track status from race control, so the SC needs its messages (as real races have).
    rc = pd.DataFrame([
        dict(lap=15, time=deployed, category="SafetyCar", flag=None, scope="Track", sector=None, driver=None,
             message="SAFETY CAR DEPLOYED"),
        dict(lap=16, time=cleared, category="Flag", flag="CLEAR", scope="Track", sector=None, driver=None,
             message="TRACK CLEAR"),
    ], columns=RC_COLS)
    return laps, rc, meta


def test_safety_car_called_before_the_pit_entry_is_answered_the_same_lap(tmp_path):
    r = replay("synthetic", "CCC", RuleBased(), data=_sc_race(0.3), log_dir=tmp_path)
    assert r["stops"][0] == 15                                   # pinged mid-lap 15, boxed that lap
    mid = [e for e in read_events(tmp_path / f"{r['run_id']}.jsonl") if e.get("mid_lap")]
    assert [(e["lap"], e["action"], e["mid_lap"]) for e in mid] == [(14, "box", "SC")]


def test_safety_car_called_past_the_pit_entry_waits_for_the_next_lap(tmp_path):
    r = replay("synthetic", "CCC", RuleBased(), data=_sc_race(0.95), log_dir=tmp_path)
    assert r["stops"][0] == 16                                   # too late for lap 15: decided at its end
    # No ping during lap 15 (it would be logged on lap 14). The simulated lap 15 can end a little
    # before the real one, so the call may land early in lap 16 and be answered there: still in-lap 16.
    assert not [e for e in read_events(tmp_path / f"{r['run_id']}.jsonl") if e.get("mid_lap") and e["lap"] == 14]


def test_mid_lap_call_never_shows_the_coming_lap(tmp_path):
    class Spy(RuleBased):
        seen = []

        def decide(self, snap):
            self.seen.append(snap)
            return super().decide(snap)
    spy = Spy()
    replay("synthetic", "CCC", spy, data=_sc_race(0.3), log_dir=tmp_path)
    mid = [s for s in spy.seen if s.lap == 14 and s.track_status.value == "SC"]
    assert mid and max(r.lap for r in mid[0].history) == 14       # only laps up to 14, plus the SC message


def test_rule_based_two_compound_rule():
    rb = RuleBased()

    class Snap:  # just the fields RuleBased reads
        total_laps, laps_remaining, lap = 40, 5, 35
        track_status = "GREEN"
        ego = type("E", (), dict(compound=Compound.HARD, tyre_age=12, compounds_used=(Compound.HARD,)))()
        history = [type("R", (), dict(compound=c))() for c in (Compound.HARD, Compound.MEDIUM, Compound.SOFT)]

    d = rb.decide(Snap())
    assert d.box and d.compound in ("SOFT", "MEDIUM") and "two-compound" in d.reason


def _rb_snap(compound, used, seen, left=5, total=40):
    class Snap:  # just the fields RuleBased reads
        total_laps, laps_remaining, lap = total, left, total - left
        track_status = "GREEN"
        ego = type("E", (), dict(compound=compound, tyre_age=12, compounds_used=used))()
        history = [type("R", (), dict(compound=c))() for c in seen]
    return Snap()


def test_rule_based_never_breaks_the_two_compound_rule_whatever_was_run():
    rb = RuleBased()
    # Only mediums and hards run so far, we're on mediums: the only legal change is to hards.
    d = rb.decide(_rb_snap(Compound.MEDIUM, (Compound.MEDIUM,), (Compound.MEDIUM, Compound.HARD)))
    assert d.box and d.compound == "HARD"
    # Same on hards with softs and hards run: softs, never back onto hards.
    d = rb.decide(_rb_snap(Compound.HARD, (Compound.HARD,), (Compound.HARD, Compound.SOFT)))
    assert d.box and d.compound == "SOFT"


def test_rule_based_choice_doesnt_depend_on_set_order():
    import subprocess, sys
    code = ("from tests.test_replay import _rb_snap; from baselines.rule_based import RuleBased; "
            "from data.schema import Compound as C; "
            "print(RuleBased().decide(_rb_snap(C.MEDIUM, (C.MEDIUM,), (C.SOFT, C.MEDIUM, C.HARD), left=20)).compound)")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(h), "PATH": "/usr/bin:/bin"}, cwd=".").stdout.strip()
            for h in range(6)}
    assert len(outs) == 1 and outs != {""}


def test_real_strategy_refits_used_sets(tmp_path):
    laps, rc, meta = race()
    # AAA's second stint is on a used set: the hards already had 3 laps on them.
    second = (laps.driver == "AAA") & (laps.stint == 2)
    laps.loc[second, "tyre_age"] += 3
    ref = RealStrategy(laps, "AAA")
    assert ref.stops[18].start_age == 3
    r = replay("synthetic", "AAA", ref, data=(laps, rc, meta), log_dir=tmp_path, reactive_rivals=False)
    sim = RaceSim(fit_race_model(laps, meta), laps, "AAA", reactive_rivals=False)
    direct = simulate_laps(sim.model, laps, "AAA", real_strategy(laps, "AAA"), reactive_rivals=False)
    assert r["race_time"] == pytest.approx(float(direct.laps.lap_end.iloc[-1]) + direct.pending_penalty)
    boxes = [e for e in read_events(tmp_path / f"{r['run_id']}.jsonl") if e["event"] == "decision" and e["action"] == "box"]
    assert boxes[0]["start_age"] == 3 and "used set" in boxes[0]["reason"]


class EveryFive:
    name = "every_five"

    def decide(self, snap):
        return Decision(box=snap.lap % 5 == 0, compound="HARD", reason="test")


def test_lapped_ego_is_classified_laps_down(tmp_path):
    laps, rc, meta = race()
    r = replay("synthetic", "DDD", EveryFive(), data=(laps, rc, meta), log_dir=tmp_path, reactive_rivals=False)
    assert r["laps_down"] >= 1 and r["laps"] == TOTAL - r["laps_down"] and r["position"] == 4


def test_box_on_the_second_last_lap_is_logged_as_staying_out(tmp_path):
    class Late:
        name = "late"

        def decide(self, snap):
            return Decision(box=snap.lap == TOTAL - 1, compound="HARD", reason="late")

    laps, rc, meta = race()
    r = replay("synthetic", "AAA", Late(), data=(laps, rc, meta), log_dir=tmp_path, reactive_rivals=False)
    last = [e for e in read_events(tmp_path / f"{r['run_id']}.jsonl") if e["event"] == "decision"][-1]
    assert last["action"] == "stay" and "last one" in last["reason"] and TOTAL not in r["stops"]


def test_retired_driver_stops_at_their_lap_and_isnt_scored(tmp_path):
    laps, rc, meta = race()
    r = replay("synthetic", "AAA", RuleBased(), data=(laps, rc, meta), log_dir=tmp_path, retire_after=12)
    assert r["retired_on_lap"] == 12 and r["total_laps"] == TOTAL
    assert r["position"] is None and r["race_time"] is None
    events = read_events(tmp_path / f"{r['run_id']}.jsonl")
    states = [e for e in events if e["event"] == "lap_state" and not e.get("final")]
    assert [e["lap"] for e in states] == list(range(1, 13))
    assert max(e["lap"] for e in events if e["event"] == "decision") == 11
