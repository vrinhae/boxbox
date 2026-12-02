"""Reference, not a strategy: makes the stops the real team made, on the same laps and tyres.

Replayed through the same simulator as every other system, so comparing a system
with this measures the strategy alone (both carry the same simulator error). It reads
the real race to know those stops, which is fine because it doesn't decide anything;
no agent or real system may do this.
"""

from __future__ import annotations

import pandas as pd

from data.schema import LapSnapshot
from eval.decision import Decision
from sim.simulate import real_strategy


class RealStrategy:
    name = "real"

    def __init__(self, laps: pd.DataFrame, driver: str):
        stints = real_strategy(laps, driver)
        self.stops = {st.end_lap: nxt.compound for st, nxt in zip(stints, stints[1:])}

    def decide(self, snap: LapSnapshot) -> Decision:
        compound = self.stops.get(snap.lap + 1)
        if compound:
            return Decision(box=True, compound=compound, reason="the real team boxed here")
        return Decision(reason="the real team stayed out")
