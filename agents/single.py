"""Single-agent baseline: one LLM makes every pit call, every lap, with the query tools.

The comparison point for the multi-agent system: same model, same tools, same
snapshot, and the same strategy rules (written into one prompt) and early-stop guard, but no
roles, routing, committed plan or negotiation.
"""

from __future__ import annotations

from pathlib import Path

from agents.ask import ask
from agents.briefing import DECISION_FORMAT, briefing, parse_decision
from tools.jsonl_log import log_event
from tools.registry import ANALYSIS_TOOLS
from data.schema import LapSnapshot
from eval.decision import Decision
from agents.multi import NEUTRAL, MultiAgent

ROLE = (
    "You are the race strategist for an F1 team, making the pit-stop call at the end of every lap. "
    "Most races need one or two stops in total; a set of tyres usually lasts 15-35 laps. "
    "A stop costs about 22 s, so new tyres must gain roughly 0.7 s per lap over 30 laps just to "
    "break even: never stop again soon after a stop, and the default is to stay out. "
    "Box only for a concrete reason: lap times clearly rising with tyre age, a cheap stop under "
    "safety car or VSC, an undercut on a close car ahead, or the rule that a dry race must use at "
    "least two different compounds (one stop to a different compound satisfies it). "
    "If the briefing gives the weather, use it: a hotter track wears tyres faster (softs most), so harder compounds go further; a cooling track lets softs last longer. "
    # The same rules the multi-agent system's roles were given (version B), so the comparison is fair.
    "A stop under a safety car or VSC is cheaper, not free (about 11-13 s): use one to take a stop you'd "
    "make anyway, sooner, but don't box for one on tyres less than about 10 laps old unless they're damaged. "
    "A red flag stops the race and the teams change tyres for free: under a red flag, box unless our tyres "
    "can already reach the flag and the two-compound rule is met. "
    "Start with plan_search: it searches every legal plan with up to two stops. Follow its fastest plan "
    "unless something it doesn't model (a rival's undercut threat, cars about to pit, traffic) is worth more "
    "than the time difference; check that with simulate. Its times have errors of several seconds: once the "
    "two-compound rule is met, add or keep a green-flag stop only if plan_search shows it at least 10 s "
    "faster than the plan with one stop fewer, or the tyres can't reach the flag. Check each plan's "
    "after_first_stop: rejoining stuck behind a car we can't pass costs time every lap. Until this race has "
    "shown two green-flag stops, the stop cost is assumed: if plan_search says too_close_to_call, take the "
    "plan with fewer stops, under a safety car or VSC too. If stuck_now says we're losing time behind a car, "
    "a stop into clean air pays only if that loss times the laps left is more than plan_search's extra time "
    "for the stop. stint_pace lists laps slowed by something other than the tyres (dirty air, a battle, "
    "blue flags, a yellow) and checks for a cliff on clean-air laps only; if it can't fit wear yet, don't "
    "guess the tyre life, and a guessed tyre life is not a reason to move plan_search's stop timing. "
    "A tyre cliff is a reason to look again, not to box: plan_search already includes its loss. "
    "Use the other tools if the briefing isn't enough. " + DECISION_FORMAT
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
        if d.box and snap.track_status not in NEUTRAL and not MultiAgent._pace_drop(snap):
            early = MultiAgent._too_early(snap)        # the multi-agent system's guard, same reasons
            if early:
                d = Decision(reason=f"Box called ({d.reason[:120]}), but {early}: staying out")
        self.calls.append(f"L{snap.lap} " + (f"box {d.compound}" if d.box else "stay") + f": {d.reason[:60]}")
        return d
