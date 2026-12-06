"""Single-agent baseline: one LLM makes every pit call, every lap, with the query tools.

The comparison point for the multi-agent system: same model, same tools, same
snapshot, but no roles, routing, committed plan or negotiation.
"""

from __future__ import annotations

from pathlib import Path

from agents.ask import ask
from agents.briefing import DECISION_FORMAT, briefing, parse_decision
from tools.jsonl_log import log_event
from tools.registry import ANALYSIS_TOOLS
from data.schema import LapSnapshot
from eval.decision import Decision

ROLE = (
    "You are the race strategist for an F1 team, making the pit-stop call at the end of every lap. "
    "Most races need one or two stops in total; a set of tyres usually lasts 15-35 laps. "
    "A stop costs about 22 s, so new tyres must gain roughly 0.7 s per lap over 30 laps just to "
    "break even: never stop again soon after a stop, and the default is to stay out. "
    "Box only for a concrete reason: lap times clearly rising with tyre age, a cheap stop under "
    "safety car or VSC, an undercut on a close car ahead, or the rule that a dry race must use at "
    "least two different compounds (one stop to a different compound satisfies it). "
    "If the briefing gives the weather, use it: a hotter track wears tyres faster (softs most), so harder compounds go further; a cooling track lets softs last longer. "
    "Use the tools if the briefing isn't enough; simulate predicts your time to the flag and finishing "
    "place for a plan of stops, so compare a few plans with it before boxing. " + DECISION_FORMAT
)
MEMORY = 4   # own recent calls shown each lap


class SingleAgent:
    name = "single_agent"

    def __init__(self, *, client=None, model: str | None = None, max_rounds: int = 3):
        self.client, self.model, self.max_rounds = client, model, max_rounds
        self.run_id: str | None = None
        self.calls: list[str] = []      # our own past calls, e.g. "L18 box HARD: softs gone"
        self.log_dir: Path | str = "logs"

    def start(self, *, run_id: str, log_dir: Path | str) -> None:
        """Called by the replay loop so the agent's messages and tool calls land in the run's log."""
        self.run_id, self.log_dir = run_id, log_dir
        self.calls = []                 # a reused instance starts each run with no memory

    def decide(self, snap: LapSnapshot) -> Decision:
        me = snap.ego
        since = next((snap.lap - r.lap for r in reversed(snap.laps_for(me.driver)) if r.pit_in), None)
        memory = [f"Laps since our last stop: {since}." if since is not None else "We haven't stopped yet."]
        if self.calls:
            memory.append("Our recent calls: " + " | ".join(self.calls[-MEMORY:]))
        prompt = briefing(snap) + "\n" + "\n".join(memory) + "\n\nBox or stay?"
        try:
            reply = ask(prompt, snap, client=self.client, model=self.model,
                        agent="Single Agent", run_id=self.run_id, log_dir=self.log_dir,
                        max_rounds=self.max_rounds, system=ROLE, tools=ANALYSIS_TOOLS)   # not run_python
        except Exception as e:          # noqa: BLE001  one failed call mustn't end the race
            why = f"{type(e).__name__}: {str(e)[:200]}"
            log_event(snap.race_id, snap.lap, "error", run_id=self.run_id, log_dir=self.log_dir,
                      agent="Single Agent", error=why)
            return Decision(reason=f"LLM call failed ({why}): staying out")
        d = parse_decision(reply, snap)
        self.calls.append(f"L{snap.lap} " + (f"box {d.compound}" if d.box else "stay") + f": {d.reason[:60]}")
        return d
