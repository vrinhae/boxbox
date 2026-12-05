"""Optimiser baseline (#30, Q6): no LLM, just search.

Each lap it fits the agents' lap-time model on the race so far (tools/strategy.py, the same
model behind the agents' `simulate` tool, so the same no-lookahead rules), scores every legal
plan with up to two more stops, and takes the best plan's next action: box now if its next
stop is the coming lap, else stay out. While the stop cost is still assumed (fewer than two
green-flag stops seen), a plan with fewer stops wins when the fastest beats it by less than the
extra stops' cost error (tools.strategy.cautious_pick, the same rule plan_search gives the agents).
It answers "do we need LLM agents, or does plain
optimisation do as well?".

Tyres: only compounds someone has run in this race so far, like the LLM systems.
"""

from __future__ import annotations

from data.schema import LapSnapshot
from eval.decision import Decision
from tools.strategy import best_plans, cautious_pick, fit_pace


class Optimiser:
    name = "optimiser"

    def __init__(self, max_stops: int = 2):
        self.max_stops = max_stops

    def decide(self, snap: LapSnapshot) -> Decision:
        if snap.laps_remaining <= 1:
            return Decision(reason="last lap")
        model = fit_pace(snap)
        # The fastest plan, or one with fewer stops when the gap is within an assumed stop cost's error.
        best = cautious_pick(snap, model, best_plans(snap, model, max_stops=self.max_stops, top=60))
        if not best:
            return Decision(reason="no legal plan with the tyres seen so far")
        t, plan = best
        shown = ", ".join(f"L{lap} {c}" for lap, c in plan) or "no more stops"
        why = f"best plan: {shown} ({t:.0f} s to the flag, {model.confidence} confidence)"
        if plan and plan[0][0] == snap.lap + 1:
            return Decision(box=True, compound=plan[0][1], reason=why)
        return Decision(reason=why)
