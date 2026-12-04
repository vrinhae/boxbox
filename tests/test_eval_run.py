"""Eval harness (#28): which pairs, how runs are scored, resuming a sweep."""

import json

import pandas as pd

from eval.run import MODEL_CUTOFF, all_pairs, eligible_races, pairs_for, sweep
from sim.model import fit_race_model
from data.loader import read_race


def test_races_are_after_the_model_cutoff():
    races = eligible_races()
    assert races and "2026_budapest" in races
    for r in races:
        assert json.load(open(f"data/races/{r}/meta.json"))["date"] > MODEL_CUTOFF


def test_pairs_are_classified_modellable_drivers_who_stopped():
    for race in ("2026_budapest", "2026_monza"):            # Monza has unreliable drivers (LEC)
        laps, rc, meta = read_race(race)
        model = fit_race_model(laps, meta, rc)
        res = pd.read_parquet(f"data/races/{race}/results.parquet").set_index("driver")
        pairs = pairs_for(race)
        assert len(pairs) == 3 and len({p.driver for p in pairs}) == 3
        assert [p.real_position for p in pairs] == sorted(p.real_position for p in pairs)
        for p in pairs:
            assert not (res.loc[p.driver, ["dnf", "dns", "dsq"]].any())
            assert p.driver in model.base and p.driver not in model.unreliable


def test_same_pairs_every_time():
    assert all_pairs(["2026_budapest", "2026_spielberg"]) == all_pairs(["2026_budapest", "2026_spielberg"])


def test_sweep_scores_against_the_real_strategy_and_resumes(tmp_path):
    pair = pairs_for("2026_budapest")[:1]
    out, logs = tmp_path / "out", tmp_path / "logs"
    rows = sweep(pair, ["real", "optimiser"], [0], out_dir=out, log_dir=logs, echo=lambda *_: None)
    real, opt = (next(r for r in rows if r["system"] == s) for s in ("real", "optimiser"))
    assert real["dt_vs_real_sim"] == 0 and real["dpos_vs_real_sim"] == 0
    assert opt["dt_vs_real_sim"] == round(opt["race_time"] - real["race_time"], 3)
    assert opt["real_position"] == pair[0].real_position
    assert (logs / f"{opt['run_id']}.jsonl").exists()

    seen = []
    again = sweep(pair, ["real", "optimiser", "rule_based"], [0], out_dir=out, log_dir=logs, echo=seen.append)
    assert len(seen) == 1 and "rule_based" in seen[0]           # only the new system ran
    assert len(again) == 3 and len((out / "runs.jsonl").read_text().splitlines()) == 3
    summary = pd.read_csv(out / "summary.csv").set_index("system")
    assert set(summary.index) == {"real", "optimiser", "rule_based"}
    assert summary.loc["real", "mean_dt_vs_real_sim"] == 0


def test_times_compare_only_over_the_same_number_of_laps():
    """Marina Bay HAD in Valarie's ablation: a run a lap down scored as 83.6 s 'faster'."""
    from eval.run import Pair, score
    pair = Pair("2026_marina_bay", "HAD", 10, 6097.2, 62)
    real_sim = dict(position=10, race_time=6109.6, laps=62)
    run = dict(run_id="x", system="optimiser", seed=0, position=12, race_time=6026.0, laps=61, stops=[19],
               penalty_at_flag=0, rival_covers=[])
    row = score(run, pair, real_sim)
    assert row["dt_vs_real_sim"] is None and row["dt_vs_real"] is None
    assert row["dpos_vs_real_sim"] == 2 and row["laps_down_vs_real_sim"] == 1
    same = score({**run, "laps": 62, "race_time": 6100.0}, pair, real_sim)
    assert same["dt_vs_real_sim"] == -9.6


def test_safety_car_finishes_are_left_out_unless_asked_for():
    races = ["2026_silverstone", "2026_budapest"]
    assert {p.race_id for p in all_pairs(races)} == set(races)            # named races are kept
    default = {p.race_id for p in all_pairs()}
    assert "2026_silverstone" not in default and "2026_baku" not in default and "2026_budapest" in default
    assert {p.race_id for p in all_pairs(include_neutral=True)} >= {"2026_silverstone", "2026_baku"}


def test_one_compound_dry_finishes_are_flagged_and_not_scored(tmp_path):
    """The sim doesn't enforce the two-compound rule; e636c22 could plan MEDIUM->MEDIUM at Marina Bay."""
    from eval.run import Pair, score, write_summary
    pair = Pair("2026_marina_bay", "HAD", 10, 6097.2, 62)
    real_sim = dict(position=10, race_time=6109.6, laps=62)
    run = dict(run_id="x", system="multi_agent", seed=0, position=8, race_time=6090.0, laps=62, stops=[30],
               penalty_at_flag=0, rival_covers=[])
    broken = score({**run, "compounds": ["MEDIUM"]}, pair, real_sim)
    legal = score({**run, "compounds": ["MEDIUM", "SOFT"], "race_time": 6110.6, "position": 11}, pair, real_sim)
    wet = score({**run, "compounds": ["INTERMEDIATE"], "race_time": 6111.6}, pair, real_sim)
    assert broken["rule_broken"] and not legal["rule_broken"] and not wet["rule_broken"]
    assert not score(run, pair, real_sim)["rule_broken"]        # old rows without compounds
    s = write_summary([broken, legal], tmp_path / "summary.csv").iloc[0]
    assert s["rule_broken"] == 1 and s["time_scored_runs"] == 1 and s["place_scored_runs"] == 1
    assert s["mean_dt_vs_real_sim"] == 1.0 and s["mean_dpos_vs_real_sim"] == 1.0


def test_replay_records_the_compounds_run():
    from eval.replay import _compounds_run
    rows = [dict(compound="MEDIUM")] * 3 + [dict(compound="SOFT")] * 2 + [dict(compound="SOFT")]
    assert _compounds_run(rows) == ["MEDIUM", "SOFT"]
