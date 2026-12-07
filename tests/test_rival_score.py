"""Rival Modeler scoring: outcomes come from real tyre changes, and the scores behave."""

import json

import numpy as np
import pandas as pd

from eval.rival_score import auc, predictions, stop_laps


def test_stop_laps_are_the_in_laps_of_tyre_changes():
    laps = pd.DataFrame(dict(driver="AAA", lap=range(1, 9), stint=[1, 1, 1, 2, 2, 2, 3, 3]))
    assert stop_laps(laps) == {"AAA": {3, 6}}


def test_auc_ranks():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5


def test_predictions_skip_a_rival_that_covered_our_stop(tmp_path):
    def msg(lap, threats):
        return json.dumps(dict(event="agent_msg", agent="Rival Modeler", run_id="r", race_id="x", lap=lap,
                               content=json.dumps(dict(threats=threats))))
    lines = [msg(5, [dict(driver="BBB", p_pit_next_3_laps=0.4), dict(driver="CCC", p_pit_next_3_laps=1.7)]),
             json.dumps(dict(event="lap_state", lap=12, rival_covers=[dict(rival="BBB", ego_stop=12)])),
             msg(10, [dict(driver="BBB", p_pit_next_3_laps=0.9)])]
    (tmp_path / "x_multi_agent.jsonl").write_text("\n".join(lines))
    got = {(r["lap"], r["driver"]): r["p"] for r in predictions(tmp_path / "x_multi_agent.jsonl")}
    assert got == {(5, "BBB"): 0.4, (5, "CCC"): 1.0}         # lap 10 BBB is within 3 laps of the cover
