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
        # The real tyres, including used sets (start_age > 0): fitting new ones would make the
        # reference faster than the real team was.
        self.stops = {st.end_lap: nxt for st, nxt in zip(stints, stints[1:])}

    def decide(self, snap: LapSnapshot) -> Decision:
        nxt = self.stops.get(snap.lap + 1)
        if nxt:
            used = f" (used set, {nxt.start_age} laps old)" if nxt.start_age else ""
            return Decision(box=True, compound=nxt.compound, start_age=nxt.start_age,
                            reason="the real team boxed here" + used)
        return Decision(reason="the real team stayed out")
