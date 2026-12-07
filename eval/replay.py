"""The replay loop: a system makes the ego's pit calls lap by lap inside the simulated race.

    python -m eval.replay 2026_budapest LEC rule_based

Each lap N (from 1 to the second-last):
    snapshot at the end of lap N  ->  system.decide(snapshot)  ->  RaceSim.step(...)
"box" at the end of lap N makes lap N+1 the in-lap, so the new tyres start on lap N+2.

Mid-lap calls: real teams react to a safety car or VSC called partway round the lap. If race
control deploys one during lap N+1 before the ego reaches the pit entry, and the system said
stay at the end of lap N, it's asked again with the same snapshot plus that message (nothing
else it couldn't have known yet). "box" then makes lap N+1 the in-lap, under the SC/VSC.

A system is anything with a `name` and `decide(snapshot) -> Decision`. It only ever
gets the LapSnapshot (CLAUDE.md core rule); the simulator and its model are the world
and stay in here. Every lap logs a `decision` and a `lap_state` event to
logs/<race>_<driver>_<system>[_s<seed>].jsonl for the viewer (docs/PLAN.md).

Shared with Aidan's eval harness (#28): eval/run.py should call replay().
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
from pathlib import Path

import pandas as pd

from data.loader import read_race, read_weather  # noqa: F401  (read_weather re-exported)
from data.schema import LapSnapshot, RaceControlMessage, TrackStatus
from eval.decision import Decision, System
from data.state import build_snapshot
from sim.model import fit_race_model
from sim.penalties import assign, time_penalties
from sim.simulate import RaceSim, real_strategy, stop_laps
from tools.jsonl_log import log_event


PIT_ENTRY_SHARE = 0.85   # a call later than this share of the lap is too late to make the pit entry
DEPLOYED = {"VSC DEPLOYED": TrackStatus.VSC, "SAFETY CAR DEPLOYED": TrackStatus.SC}


def mid_lap_call(sim: RaceSim, rc: pd.DataFrame, snap: LapSnapshot) -> tuple[TrackStatus, str] | None:
    """A safety car or VSC that race control deploys during the ego's coming lap, early enough to
    box at the end of it: (status, message), or None. Uses only the message's time, which is when
    the pit wall would hear it."""
    if snap.track_status in (TrackStatus.SC, TrackStatus.VSC, TrackStatus.RED):
        return None                      # already known at the line: the normal call handles it
    field = sim.field_laps()
    mine = field[(field["driver"] == snap.ego_driver) & (field["lap"] == snap.lap)]
    if mine.empty or pd.isna(mine["lap_time"].iloc[0]):
        return None
    start, length = float(mine["lap_end"].iloc[0]), float(mine["lap_time"].iloc[0])
    calls = rc[(rc["category"] == "SafetyCar") & (rc["time"] > start) & (rc["time"] < start + PIT_ENTRY_SHARE * length)]
    for m in calls.itertuples():
        status = DEPLOYED.get(str(m.message).split(" - ")[0].strip())
        if status:
            return status, str(m.message)
    return None


def run_id_for(race_id: str, driver: str, system: str, seed: int = 0) -> str:
    return f"{race_id}_{driver}_{system}" + (f"_s{seed}" if seed else "")




def replay(race_id: str, driver: str, system: System, *, seed: int = 0, traffic: bool = True,
           reactive_rivals: bool = True, log_dir: Path | str = "logs", run_id: str | None = None,
           data: tuple[pd.DataFrame, pd.DataFrame, dict] | None = None,
           weather: pd.DataFrame | None = None, retire_after: int | None = None) -> dict:
    """Run one race for one driver and system; returns the result (also logged).

    retire_after: for a driver who retired in the real race, stop after that lap. The run is
    logged up to there with a result marked retired (no position or time): for the viewer only,
    never scored."""
    laps, rc, meta = data if data is not None else read_race(race_id)
    if weather is None and data is None:
        weather = read_weather(race_id)
    model = fit_race_model(laps, meta, rc)
    penalties = time_penalties(rc)
    # The real team's stops: the rivals' real laps already hold how they reacted to them.
    sim = RaceSim(model, laps, driver, penalties=penalties, traffic=traffic,
                  reactive_rivals=reactive_rivals and system.name != "real", seed=seed)
    run_id = run_id or run_id_for(race_id, driver, system.name, seed)
    log = dict(run_id=run_id, log_dir=log_dir)
    (Path(log_dir) / f"{run_id}.jsonl").unlink(missing_ok=True)   # a rerun replaces the old log
    if hasattr(system, "start"):      # LLM systems log their messages into the same run
        system.start(run_id=run_id, log_dir=log_dir)

    covers_logged = 0
    snap = build_snapshot(sim.field_laps(), rc, meta, 1, driver, weather)
    _log_state(snap, race_id, [], **log)
    end = min(sim.total, retire_after) if retire_after else sim.total
    while sim.lap < end:
        if sim.stopping:      # just did the in-lap: the out-lap follows, nothing to decide
            sim.step()
            snap = build_snapshot(sim.field_laps(), rc, meta, sim.lap, driver, weather)
            _log_state(snap, race_id, sim.covers[covers_logged:], **log)
            covers_logged = len(sim.covers)
            continue
        decision = system.decide(snap)
        if not isinstance(decision, Decision):
            raise TypeError(f"{system.name}.decide must return a Decision, got {type(decision).__name__}")
        if decision.box and decision.compound not in model.wear:
            raise ValueError(f"{system.name} asked for {decision.compound}; this race has {sorted(model.wear)}")
        box, reason = decision.box, decision.reason
        if box and sim.lap + 1 >= sim.total:      # the in-lap would be the last lap: no stop
            box, reason = False, f"asked to box, but the next lap is the last one: staying out ({reason})"
        log_event(race_id, sim.lap, "decision", system=system.name, action="box" if box else "stay",
                  compound=decision.compound if box else None, start_age=decision.start_age if box else None,
                  reason=reason, **log)
        call = None if box or system.name == "real" or sim.lap + 1 >= sim.total else mid_lap_call(sim, rc, snap)
        if call:                                  # SC/VSC called partway round the coming lap: ask again
            status, message = call
            mid = dataclasses.replace(snap, track_status=status, race_control=snap.race_control + (
                RaceControlMessage(lap=snap.lap, category="SafetyCar", message=message),))
            again = system.decide(mid)
            if not isinstance(again, Decision):
                raise TypeError(f"{system.name}.decide must return a Decision, got {type(again).__name__}")
            if again.box and again.compound not in model.wear:
                raise ValueError(f"{system.name} asked for {again.compound}; this race has {sorted(model.wear)}")
            if again.box:
                decision, box, reason = again, True, again.reason
            log_event(race_id, sim.lap, "decision", system=system.name, action="box" if again.box else "stay",
                      compound=again.compound if again.box else None,
                      start_age=again.start_age if again.box else None, mid_lap=status.value,
                      reason=f"{message} during lap {sim.lap + 1}: {again.reason}", **log)
        sim.step(pit=box, compound=decision.compound, start_age=max(0, int(decision.start_age)))
        snap = build_snapshot(sim.field_laps(), rc, meta, sim.lap, driver, weather)
        _log_state(snap, race_id, sim.covers[covers_logged:], **log)
        covers_logged = len(sim.covers)

    if end < sim.total:
        result = dict(position=None, race_time=None, laps=sim.lap, laps_down=None, penalty_at_flag=None,
                      retired_on_lap=sim.lap)
    else:
        result = _classify(sim, laps, penalties, driver)
    result.update(total_laps=sim.total, run_id=run_id, race_id=race_id, driver=driver, system=system.name, seed=seed,
                  stops=[int(r["lap"]) for r in sim.rows if r["pit_in"] and r["lap"] > 1],
                  compounds=_compounds_run(sim.rows),
                  rival_covers=sim.covers)
    log_event(race_id, sim.lap, "lap_state", final=True, result=result, **log)
    return result


def _compounds_run(rows: list[dict]) -> list[str]:
    """The ego's compounds in the order it ran them, one entry per change (for the two-compound check)."""
    out: list[str] = []
    for r in rows:
        c = getattr(r["compound"], "value", r["compound"])
        if not out or out[-1] != c:
            out.append(str(c))
    return out


def _log_state(snap: LapSnapshot, race_id: str, covers: list[dict], **log) -> None:
    log_event(race_id, snap.lap, "lap_state", track_status=snap.track_status,
              order=[dict(driver=d.driver, position=d.position, gap_to_leader=d.gap_to_leader,
                          compound=d.compound, tyre_age=d.tyre_age, pit_stops=d.pit_stops, retired=d.retired)
                     for d in snap.drivers],
              rival_covers=covers, **log)


def _classify(sim: RaceSim, laps: pd.DataFrame, penalties, driver: str) -> dict:
    """Ego's finishing position among everyone, by laps then time incl. penalties paid at the flag.

    The race ends for each car at its first crossing after the winner takes the flag, so a
    lapped ego is classified a lap (or more) down instead of running every lap. Rivals'
    real laps already end that way."""
    field = sim.field_laps()
    total = int(field["lap"].max())
    flag = float(field.loc[field["lap"] == total, "lap_end"].min())     # the winner crosses the line
    mine = field[field["driver"] == driver].sort_values("lap")
    done = mine[mine["lap_end"] >= flag - 1e-9]
    ego_last = done.iloc[0] if len(done) else mine.iloc[-1]
    last = field[field["driver"] != driver].groupby("driver").tail(1).set_index("driver")
    finish = {driver: (-int(ego_last["lap"]), float(ego_last["lap_end"]) + sim.pending_penalty)}
    for d, r in last.iterrows():
        pen = assign(penalties, d, stop_laps(real_strategy(laps, d)))[1]
        finish[d] = (-int(r["lap"]), float(r["lap_end"]) + pen)
    order = sorted(finish, key=finish.get)
    return dict(position=order.index(driver) + 1, race_time=round(finish[driver][1], 3),
                laps=int(ego_last["lap"]), laps_down=total - int(ego_last["lap"]),
                penalty_at_flag=sim.pending_penalty)


SYSTEMS = {
    "rule_based": "baselines.rule_based:RuleBased",
    "optimiser": "baselines.optimiser:Optimiser",
    "real": "baselines.real_strategy:RealStrategy",
    "single_agent": "agents.single:SingleAgent",
    "multi_agent": "agents.multi:MultiAgent",
}


def load_system(name: str, **kw) -> System:
    module, cls = SYSTEMS[name].split(":")
    return getattr(importlib.import_module(module), cls)(**kw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("race_id")
    p.add_argument("driver")
    p.add_argument("system", choices=sorted(SYSTEMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--routing", choices=["event", "fixed"], default="event", help="multi_agent only")
    p.add_argument("--tools", choices=["tools", "code"], default="tools", help="multi_agent only: code = run_python + library")
    p.add_argument("--library", help="multi_agent --tools code: shared library dir (cross-race memory)")
    p.add_argument("--retire-after", type=int, help="stop after this lap (a driver who retired there); not scored")
    a = p.parse_args()
    kw = dict(routing=a.routing, tools=a.tools, library_dir=a.library) if a.system == "multi_agent" else {}
    if a.system == "real":
        laps, rc, meta = read_race(a.race_id)
        kw = dict(laps=laps, driver=a.driver)
    r = replay(a.race_id, a.driver, load_system(a.system, **kw), seed=a.seed, retire_after=a.retire_after)
    if r.get("retired_on_lap"):
        print(f"{r['run_id']}: retired after lap {r['retired_on_lap']}, stops on laps {r['stops']}")
        return
    print(f"{r['run_id']}: P{r['position']}, {r['race_time']:.1f} s, stops on laps {r['stops']}, "
          f"rival covers {len(r['rival_covers'])}")


if __name__ == "__main__":
    main()
