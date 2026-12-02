"""Multi-agent system with a fake LLM that answers by role: routing, committed plan, send-back."""

import json
import re
from types import SimpleNamespace as NS

import pandas as pd

from agents.multi import MultiAgent
from eval.replay import replay
from tests.fixtures.synthetic_race import TOTAL, synthetic_race
from tools.jsonl_log import read_events

RC_COLS = ["lap", "time", "category", "flag", "scope", "sector", "driver", "message"]


def reply(obj):
    return NS(choices=[NS(message=NS(content=json.dumps(obj) if not isinstance(obj, str) else obj,
                                     tool_calls=None))], usage=NS(prompt_tokens=800, completion_tokens=60))


class PitWallLLM:
    """Telemetry and rivals give fixed reports; the Strategist plans one stop (in-lap `stop`) and later
    tries to move it to `later_move` with no stated reason; the Engineer accepts (or always sends back)."""

    def __init__(self, stop=18, later_move=None, send_back=False, bad_first_plan=False, rogue_box=None):
        self.stop, self.later_move, self.send_back, self.bad_first = stop, later_move, send_back, bad_first_plan
        self.rogue_box = rogue_box      # laps where the Engineer boxes against Plan A
        self.calls = {"Telemetry": 0, "Rival": 0, "Strategist": 0, "Engineer": 0}
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        system, user = kw["messages"][0]["content"], kw["messages"][1]["content"]
        lap = int(re.match(r"Lap (\d+)/", user).group(1))
        if "Telemetry Analyst" in system:
            self.calls["Telemetry"] += 1
            return reply({"wear_s_per_lap": 0.05, "confidence": "medium", "cliff": False,
                          "laps_left_on_set": 10, "summary": "steady"})
        if "Rival Modeler" in system:
            self.calls["Rival"] += 1
            return reply({"threats": [], "summary": "quiet"})
        if "You are the Strategist" in system:
            self.calls["Strategist"] += 1
            if self.calls["Strategist"] == 1 and self.bad_first:
                return reply("let me think about it")
            if self.calls["Strategist"] == 1 or self.later_move is None:
                return reply({"keep_plan": self.calls["Strategist"] > 1, "belief_change": "",
                              "stops": [{"lap": self.stop, "compound": "HARD"}], "contingencies": ["SC: box"],
                              "reason": "one stop to hards"})
            return reply({"keep_plan": False, "belief_change": "", "stops": [{"lap": self.later_move, "compound": "HARD"}],
                          "contingencies": [], "reason": "feels better"})
        self.calls["Engineer"] += 1
        stops = re.findall(r'"lap": (\d+), "compound": "(\w+)"', user.split("Strategist proposal")[-1])
        due = [c for s, c in stops if int(s) == lap + 1]
        if self.rogue_box and lap in self.rogue_box:
            return reply({"verdict": "accept", "action": "box", "compound": "MEDIUM", "reason": "cover the undercut"})
        if self.send_back:
            return reply({"verdict": "send_back", "question": "why?", "action": "stay", "reason": "unconvinced"})
        if due:
            return reply({"verdict": "accept", "action": "box", "compound": due[0], "reason": "plan says box"})
        return reply({"verdict": "accept", "action": "stay", "reason": "plan says stay"})


def run(tmp_path, llm, routing="event"):
    laps, meta = synthetic_race()
    rc = pd.DataFrame(columns=RC_COLS)
    agent = MultiAgent(client=llm, model="fake", routing=routing)
    r = replay("synthetic", "AAA", agent, data=(laps, rc, meta), log_dir=tmp_path, reactive_rivals=False)
    return r, read_events(tmp_path / f"{r['run_id']}.jsonl"), agent


def test_event_routing_follows_the_plan_and_stays_quiet_in_between(tmp_path):
    llm = PitWallLLM(stop=18)
    r, events, agent = run(tmp_path, llm)
    assert r["stops"] == [18]
    routes = [e for e in events if e["event"] == "route"]
    assert routes[0]["lap"] == 1 and "no plan yet" in routes[0]["triggers"]
    assert {"Telemetry Analyst", "Rival Modeler", "Strategist", "Race Engineer"} <= set(routes[0]["agents"])
    assert any("planned stop in 2 laps" in t for e in routes for t in e["triggers"])   # lap 15 confirmation
    decisions = [e for e in events if e["event"] == "decision"]
    quiet = [e for e in decisions if e["reason"].startswith("Plan A")]
    assert len(routes) < len(decisions) / 2 and len(quiet) > len(decisions) / 2       # most laps: no LLM
    assert sum(llm.calls.values()) == len([e for e in events if e["event"] == "agent_msg"])
    plans = [e for e in events if e["event"] == "plan"]
    assert plans[0]["lap"] == 1 and plans[0]["plan_a"] == [{"lap": 18, "compound": "HARD"}]


def test_plan_is_committed_without_a_stated_belief_change(tmp_path):
    r, events, _ = run(tmp_path, PitWallLLM(stop=18, later_move=30))
    assert r["stops"] == [18]                                                         # never moved to 30
    assert len([e for e in events if e["event"] == "plan"]) == 1


def test_send_back_is_capped_and_the_engineer_decides(tmp_path):
    llm = PitWallLLM(stop=18, send_back=True)
    r, events, _ = run(tmp_path, llm)
    routes = len([e for e in events if e["event"] == "route"])
    assert llm.calls["Strategist"] == llm.calls["Engineer"] == 3 * routes             # 1 proposal + 2 send-backs
    rounds = {e["negotiation_round"] for e in events if e["event"] == "agent_msg" and e["agent"] == "Strategist"}
    assert rounds == {1, 2, 3}


def test_fixed_routing_asks_everyone_every_lap(tmp_path):
    llm = PitWallLLM(stop=18)
    r, events, _ = run(tmp_path, llm, routing="fixed")
    decisions = len([e for e in events if e["event"] == "decision"])
    assert llm.calls["Telemetry"] == llm.calls["Rival"] == llm.calls["Strategist"] == decisions
    assert r["stops"] == [18] and r["system"] == "multi_agent_fixed"


def test_unusable_first_plan_is_retried_next_lap(tmp_path):
    r, events, _ = run(tmp_path, PitWallLLM(stop=18, bad_first_plan=True))
    routes = [e for e in events if e["event"] == "route"]
    assert routes[0]["lap"] == 1 and routes[1]["lap"] == 2 and "no plan yet" in routes[1]["triggers"]
    assert r["stops"] == [18]


def test_undercut_range_alerts_once_per_car_until_it_drops_back():
    agent = MultiAgent(client=None, model="fake")

    def snap(lap, gap_ahead, ahead="VER"):
        cars = [NS(driver=ahead, position=1, retired=False, gap_ahead=None, gap_behind=gap_ahead),
                NS(driver="LEC", position=2, retired=False, gap_ahead=gap_ahead, gap_behind=None)]
        return NS(drivers=cars, ego_driver="LEC", lap=lap)

    alerts = [bool(agent._undercut_range(snap(i * 5, g))) for i, g in enumerate((3.0, 1.2, 1.6, 1.3, 1.4, 2.8, 1.1), 1)]
    assert alerts == [False, True, False, False, False, False, True]   # wobble ignored; re-closing counts
    # Passing through traffic: a new car ahead every lap only alerts once per cool-down.
    traffic = [bool(agent._undercut_range(snap(100 + i, 1.0, ahead=c))) for i, c in enumerate("ABCDEF")]
    assert traffic == [True, False, False, False, False, True]


def test_logging_from_threads_keeps_lines_whole(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from tools.jsonl_log import log_event
    big = "x" * 20000
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: log_event("r", i, "tool_call", run_id="t", log_dir=tmp_path, blob=big), range(40)))
    events = read_events(tmp_path / "t.jsonl")
    assert len(events) == 40 and all(e["blob"] == big for e in events)


def test_code_mode_swaps_analysis_tools_for_run_python(tmp_path):
    seen = {}

    class Recorder(PitWallLLM):
        def _create(self, **kw):
            role = kw["messages"][0]["content"].split(".")[0]
            seen.setdefault(role, {t["function"]["name"] for t in kw.get("tools", [])})
            return super()._create(**kw)

    laps, meta = synthetic_race()
    agent = MultiAgent(client=Recorder(stop=18), model="fake", tools="code")
    r = replay("synthetic", "AAA", agent, data=(laps, pd.DataFrame(columns=RC_COLS), meta), log_dir=tmp_path,
               reactive_rivals=False)
    assert r["system"] == "multi_agent_code" and r["stops"] == [18]
    tele = seen["You are the Telemetry Analyst on an F1 pit wall"]
    assert {"run_python", "list_functions", "save_function"} <= tele and "stint_pace" not in tele
    assert seen["You are the Race Engineer, in charge of the pit wall"] == set()      # no tools, no code
    assert agent.library.saved_dir == tmp_path / f"{r['run_id']}_library"             # fresh library per run


def test_engineer_cant_add_a_stop_that_plan_a_doesnt_have(tmp_path):
    # Fixed routing asks every lap; after the planned stop the Engineer keeps boxing off-plan. Green
    # flag, no cliff, no tyre-rule problem, so the stop is refused and the race stays one-stop.
    llm = PitWallLLM(stop=18, rogue_box=set(range(20, 40)))
    r, events, _ = run(tmp_path, llm, routing="fixed")
    assert r["stops"] == [18]
    refused = [e for e in events if e["event"] == "decision" and "unplanned stop" in e["reason"]]
    assert refused and all(not e.get("compound") for e in refused)
    asks = [e for e in events if e["event"] == "agent_msg" and e["agent"] == "Strategist"
            and e["lap"] == refused[0]["lap"]]
    assert len(asks) == 3                                    # asked to revise twice before staying out


def test_engineer_off_plan_stop_goes_back_to_the_strategist_who_can_revise(tmp_path):
    class Persuadable(PitWallLLM):
        def _create(self, **kw):
            user = kw["messages"][1]["content"]
            lap = int(re.match(r"Lap (\d+)/", user).group(1))
            if "You are the Strategist" in kw["messages"][0]["content"] and "wants to box this lap" in user:
                self.calls["Strategist"] += 1
                return reply({"keep_plan": False, "belief_change": "engineer's tyre read: set won't last",
                              "stops": [{"lap": lap + 1, "compound": "MEDIUM"}], "contingencies": [], "reason": "box"})
            return super()._create(**kw)

    r, events, _ = run(tmp_path, Persuadable(stop=18, rogue_box={30}), routing="fixed")
    assert r["stops"] == [18, 31]
    assert [e["lap"] for e in events if e["event"] == "plan" and e["revised"]] == [30]
