"""Single-agent baseline with a fake LLM: no network, no key, no cost."""

import json
from types import SimpleNamespace as NS

import pandas as pd

from agents.briefing import briefing, parse_decision
from agents.single import SingleAgent
from eval.replay import replay
from tests.fixtures.fake_snapshot import fake_snapshot
from tests.fixtures.synthetic_race import synthetic_race
from tools.jsonl_log import read_events

RC_COLS = ["lap", "time", "category", "flag", "scope", "sector", "driver", "message"]


def reply(content):
    return NS(choices=[NS(message=NS(content=content, tool_calls=None))],
              usage=NS(prompt_tokens=500, completion_tokens=30))


class LapScriptedLLM:
    """Says box (for HARD) when the briefing shows lap `box_on`, stay otherwise."""

    def __init__(self, box_on):
        self.box_on, self.calls = box_on, 0
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        user = kw["messages"][1]["content"]
        if user.startswith(f"Lap {self.box_on}/"):
            return reply('```json\n{"action": "box", "compound": "HARD", "reason": "softs are gone"}\n```')
        return reply('{"action": "stay", "reason": "tyres fine"}')


def test_parse_decision():
    snap = fake_snapshot(18)                       # SOFT and HARD have been run
    d = parse_decision('{"action": "box", "compound": "hard", "reason": "x"}', snap)
    assert d.box and d.compound == "HARD"
    assert not parse_decision('{"action": "box", "compound": "MEDIUM"}', snap).box   # nobody has run mediums
    assert not parse_decision("I think we should pit", snap).box
    assert not parse_decision(None, snap).box
    assert parse_decision('Sure! {"action": "stay", "reason": "gap too small"}', snap).reason == "gap too small"


def test_briefing_has_the_essentials():
    text = briefing(fake_snapshot(14, ego_driver="LEC"))
    assert text.startswith("Lap 14/57") and "We are LEC" in text and "<- us" in text
    assert "HAM" in text                            # nearby car shown


def test_single_agent_drives_the_replay(tmp_path):
    laps, meta = synthetic_race()
    rc = pd.DataFrame(columns=RC_COLS)
    llm = LapScriptedLLM(box_on=20)
    r = replay("synthetic", "AAA", SingleAgent(client=llm, model="fake"), data=(laps, rc, meta), log_dir=tmp_path)
    assert r["stops"] == [21]                        # box decided at end of lap 20 -> in-lap 21
    events = read_events(tmp_path / f"{r['run_id']}.jsonl")
    msgs = [e for e in events if e["event"] == "agent_msg"]
    assert len(msgs) == llm.calls == 38              # one call per decision lap (39 minus the out-lap)
    assert all(e["agent"] == "Single Agent" and e["tokens_in"] == 500 for e in msgs)
    box = next(e for e in events if e["event"] == "decision" and e["action"] == "box")
    assert box["lap"] == 20 and box["reason"] == "softs are gone"


def test_parse_decision_survives_stray_braces_and_spaces():
    snap = fake_snapshot(18)
    d = parse_decision('Tyres are {14} laps old: {"action": "box", "compound": "HARD", "reason": "worn"}', snap)
    assert d.box and d.compound == "HARD"
    d = parse_decision('{"note": {"x": 1}} then {"action": "box ", "compound": "hard", "reason": "r"}', snap)
    assert d.box and d.compound == "HARD"


class FlakyLLM(LapScriptedLLM):
    """Rate-limited on lap 5 (twice, then fine) and down for good on lap 9."""

    def _create(self, **kw):
        user = kw["messages"][1]["content"]
        if user.startswith("Lap 5/") and self.calls < 6:
            self.calls += 1
            raise type("RateLimitError", (Exception,), {"status_code": 429})("slow down")
        if user.startswith("Lap 9/"):
            raise type("InternalServerError", (Exception,), {"status_code": 503})("provider down")
        return super()._create(**kw)


def test_llm_errors_are_retried_then_mean_stay_out(tmp_path, monkeypatch):
    import agents.ask as ask_mod
    monkeypatch.setattr(ask_mod, "RETRY_DELAYS", (0.0, 0.0))
    laps, meta = synthetic_race()
    r = replay("synthetic", "AAA", SingleAgent(client=FlakyLLM(box_on=20), model="fake"),
               data=(laps, pd.DataFrame(columns=RC_COLS), meta), log_dir=tmp_path, reactive_rivals=False)
    assert r["stops"] == [21]                                         # the race still runs to the end
    events = read_events(tmp_path / f"{r['run_id']}.jsonl")
    errors = [e for e in events if e["event"] == "error"]
    assert [e["lap"] for e in errors] == [9] and "provider down" in errors[0]["error"]   # lap 5 retried fine
    lap9 = [e for e in events if e["event"] == "decision" and e["lap"] == 9][0]
    assert lap9["action"] == "stay" and "LLM call failed" in lap9["reason"]


def test_start_clears_the_previous_runs_memory(tmp_path):
    laps, meta = synthetic_race()
    agent = SingleAgent(client=LapScriptedLLM(box_on=20), model="fake")
    data = (laps, pd.DataFrame(columns=RC_COLS), meta)
    replay("synthetic", "AAA", agent, data=data, log_dir=tmp_path, reactive_rivals=False)
    seen = []
    agent.client.chat.completions.create = lambda **kw: (seen.append(kw["messages"][1]["content"]),
                                                         reply('{"action": "stay", "reason": "x"}'))[1]
    replay("synthetic", "BBB", agent, data=data, log_dir=tmp_path, reactive_rivals=False)
    assert "Our recent calls" not in seen[0]


def test_single_agent_has_the_same_early_stop_guard(tmp_path):
    """The single agent gets the multi-agent system's rules, so the comparison is fair: a green-flag
    box on healthy tyres in the first 15% of the race is overruled."""
    from data.state import get_state

    class AlwaysBox:
        chat = NS(completions=NS(create=lambda **kw: reply('{"action": "box", "compound": "MEDIUM", "reason": "x"}')))

    agent = SingleAgent(client=AlwaysBox(), model="fake")
    agent.start(run_id="t", log_dir=tmp_path)
    assert not agent.decide(get_state("2026_budapest", 8, "LEC")).box
    assert agent.decide(get_state("2026_budapest", 15, "LEC")).box
