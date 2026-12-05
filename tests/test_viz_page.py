"""The replay page's data (viz/page.py): plain-English agent replies, names, the summary, the filled page."""

import json

from tests.test_viz_logs import _write
from viz.logs import load_run
from viz.page import page_data, plain_message, render_page, system_name


def test_agent_json_becomes_plain_sentences():
    tele = plain_message("Telemetry Analyst", json.dumps(
        {"wear_s_per_lap": 0.17, "confidence": "medium", "cliff": False, "laps_left_on_set": 7, "summary": "No cliff yet"}))
    assert "0.17 s slower every lap" in tele and "7 good laps left" in tele and "How sure: medium." in tele
    rival = plain_message("Rival Modeler", json.dumps({"summary": "ANT likely to stop", "threats": [
        {"driver": "ANT", "p_pit_next_3_laps": 0.9}, {"driver": "PIA", "p_pit_next_3_laps": 0.01}]}))
    assert "ANT has a 90% chance" in rival and "PIA" not in rival
    plan = plain_message("Strategist", json.dumps({"keep_plan": False, "stops": [{"lap": 23, "compound": "HARD"}],
                                                   "reason": "fastest in the sim"}))
    assert plan == "Proposed plan: pit on lap 23 for Hards. fastest in the sim."
    back = plain_message("Race Engineer", json.dumps({"verdict": "send_back", "question": "Why lap 8?", "action": "stay"}))
    assert "sends the plan back" in back and "Why lap 8?" in back
    assert plain_message("Rival Modeler", None, ["rival_summary", "simulate"]) == \
        "Checking the cars nearby and race simulations…"


def test_system_names_are_plain():
    assert system_name("multi_agent") == "AI pit wall"
    assert system_name("real") == "Real team"
    assert system_name("multi_agent_fixed") == "AI pit wall (fixed)"


def test_page_data_and_render(tmp_path):
    run = load_run(_write(tmp_path))
    data = page_data(run, None)
    assert data["race"] == "Spa Francorchamps 2026" and data["driver"] == "LEC" and data["total"] == 5
    assert data["story"].startswith("With AI pit wall making the pit calls, LEC finished P2 with 1 stop (lap 3).")
    a = data["a"]
    assert a["events"][2]["call"]["box"] and "end of lap 3" in a["events"][2]["call"]["text"]
    assert a["plans"][0]["stops"] == [{"lap": 3, "tyre": "Medium", "c": "MEDIUM"}]
    assert [r["d"] for r in a["laps"][0]["order"]] == ["AAA", "LEC", "BBB"] and a["laps"][0]["order"][1]["gap"] == 5.0
    assert a["laps"][3]["order"][1]["pit"]                       # LEC's stop count went up on lap 4
    html = render_page(data)
    assert "/*DATA*/" not in html and '"driver": "LEC"' in html


def test_logged_text_cannot_close_the_script(tmp_path):
    run = load_run(_write(tmp_path))
    run.events[1][1]["reason"] = "</script><b>hi</b>"
    assert "</script><b>" not in render_page(page_data(run, None))


def test_retired_run_says_so_and_keeps_the_full_race_length(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    final = json.loads(lines[-2])
    final["result"] = {"position": None, "race_time": None, "laps": 4, "retired_on_lap": 4, "total_laps": 50,
                       "stops": [3]}
    lines[-2] = json.dumps(final)
    path.write_text("\n".join(lines))
    run = load_run(path)
    assert run.info.label.endswith("retired lap 4, stops [3]")
    data = page_data(run, None)
    assert data["total"] == 50 and data["a"]["result"]["retired"] == 4
    assert data["story"].startswith("In the real race LEC retired on lap 4, so the replay stops there.")
