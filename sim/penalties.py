"""Time penalties (5 s, 10 s) from race control, and where they get paid.

F1 rule: a time penalty is served at the driver's next pit stop (the car is held
in the box before work starts). If they don't stop again, it's added to their
race time at the flag. So the same penalty costs the same seconds either way,
but a served one also drops the car back on track mid-race.

Race control messages are visible to agents up to the current lap, so knowing a
penalty exists is not lookahead. Drive-throughs and stop-and-gos are not modelled
(none in our races yet); `time_penalties` reports them so they don't slip by silently.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import pandas as pd

_TIME = re.compile(r"(\d+) SECOND TIME PENALTY FOR CAR \d+ \((\w+)\)")
_OTHER = re.compile(r"(DRIVE THROUGH|STOP AND GO|STOP/GO) PENALTY FOR CAR \d+ \((\w+)\)")


@dataclass(frozen=True)
class Penalty:
    driver: str
    seconds: float
    lap: int        # lap the stewards announced it on; only stops after this lap serve it
    reason: str


def time_penalties(race_control: pd.DataFrame) -> list[Penalty]:
    out = []
    for r in race_control.itertuples():
        msg = str(r.message)
        if "SERVED" in msg or "REVOKED" in msg or "WITHDRAWN" in msg:
            continue
        if m := _TIME.search(msg):
            reason = msg.split(" - ", 1)[1] if " - " in msg else ""
            out.append(Penalty(m.group(2), float(m.group(1)), int(r.lap), reason))
        elif m := _OTHER.search(msg):
            warnings.warn(f"{m.group(1).lower()} for {m.group(2)} on lap {r.lap} is not modelled", stacklevel=2)
    return out


def assign(penalties: list[Penalty], driver: str, stop_laps: list[int]) -> tuple[dict[int, float], float]:
    """Which stop pays each of `driver`'s penalties.

    stop_laps: in-laps of the driver's stops, in order. Returns ({in_lap: seconds served
    at that stop}, seconds not yet served). Unserved seconds are added at the flag.
    """
    served: dict[int, float] = {}
    pending = 0.0
    for p in penalties:
        if p.driver != driver:
            continue
        stop = next((s for s in stop_laps if s > p.lap), None)
        if stop is None:
            pending += p.seconds
        else:
            served[stop] = served.get(stop, 0.0) + p.seconds
    return served, pending
