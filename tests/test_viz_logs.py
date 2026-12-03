"""The viewer's log reader (viz/logs.py), on a small hand-written log."""

import json

from viz.logs import list_runs, load_run, parse_run_id


def _order(lap, ego_comp, ego_stops, ego_gap=5.0):
    return [{"driver": "AAA", "position": 1, "gap_to_leader": 0.0, "compound": "HARD", "tyre_age": lap, "pit_stops": 0, "retired": False},
            {"driver": "LEC", "position": 2, "gap_to_leader": ego_gap, "compound": ego_comp, "tyre_age": 1, "pit_stops": ego_stops, "retired": False},
            {"driver": "BBB", "position": 3, "gap_to_leader": ego_gap + 2.0, "compound": "SOFT", "tyre_age": lap, "pit_stops": 0, "retired": False}]


def _write(tmp_path, run_id="2026_spa_francorchamps_LEC_multi_agent_s2", final=True):
    race = "2026_spa_francorchamps"
    ev = []
    for lap in range(1, 6):
        comp, stops = ("SOFT", 0) if lap <= 3 else ("MEDIUM", 1)
        ev.append({"race_id": race, "lap": lap, "event": "lap_state", "track_status": "SC" if lap == 2 else "GREEN",
                   "order": _order(lap, comp, stops)})
        if lap == 1:
            ev.append({"race_id": race, "lap": 1, "event": "route", "triggers": ["no plan yet"], "agents": ["Strategist"]})
            ev.append({"race_id": race, "lap": 1, "event": "plan", "plan_a": [{"lap": 3, "compound": "MEDIUM"}],
                       "contingencies": [], "reason": "start", "revised": False})
        ev.append({"race_id": race, "lap": lap, "event": "decision", "action": "box" if lap == 2 else "stay"})
    ev.append({"race_id": race, "lap": 3, "event": "agent_msg", "agent": "Strategist", "content": "x", "tokens_in": 10, "tokens_out": 3})
    if final:
        ev.append({"race_id": race, "lap": 5, "event": "lap_state", "final": True,
                   "result": {"position": 2, "race_time": 500.0, "stops": [3], "penalty_at_flag": 0}})
    path = tmp_path / f"{run_id}.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in ev) + "\n{\"half a li")   # a killed run's last line
    return path


def test_run_ids_with_underscored_races_and_seeds():
    assert parse_run_id("2026_spa_francorchamps_LEC_multi_agent_fixed_code_s2", "2026_spa_francorchamps") == \
        ("2026_spa_francorchamps", "LEC", "multi_agent_fixed_code", 2)
    assert parse_run_id("2026_budapest_VER_real") == ("2026_budapest", "VER", "real", 0)
    assert parse_run_id("ask_demo") is None


def test_list_runs_skips_non_replay_logs(tmp_path):
    _write(tmp_path)
    (tmp_path / "ask_demo.jsonl").write_text(json.dumps({"race_id": "fake", "lap": 1, "event": "agent_msg"}) + "\n")
    runs = list_runs(tmp_path)
    assert [(r.race_id, r.driver, r.system, r.seed) for r in runs] == [("2026_spa_francorchamps", "LEC", "multi_agent", 2)]
    assert runs[0].result["position"] == 2


def test_run_contents(tmp_path):
    run = load_run(_write(tmp_path))
    assert run.laps == [1, 2, 3, 4, 5]
    assert run.stints() == [(1, 3, "SOFT"), (4, 5, "MEDIUM")]
    assert run.pit_laps() == [3] and run.pit_laps("BBB") == []
    assert run.decision_laps() == [2]
    assert run.plan_at(4)["plan_a"] == [{"lap": 3, "compound": "MEDIUM"}] and run.plan_at(0) is None
    g = run.gaps()[0]
    assert (g["ahead"], g["gap_ahead"], g["behind"], g["gap_behind"]) == ("AAA", 5.0, "BBB", 2.0)
    assert run.track_status(2) == "SC"
    assert run.tokens() == {"calls": 1, "tokens_in": 10, "tokens_out": 3}


def test_unfinished_run_falls_back_to_stints_for_pit_laps(tmp_path):
    run = load_run(_write(tmp_path, final=False))
    assert run.info.result is None and run.pit_laps() == [3]
