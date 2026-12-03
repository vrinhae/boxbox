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
