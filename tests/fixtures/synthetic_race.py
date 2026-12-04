"""A 40-lap race made from known lap-time parameters, for simulator and replay tests.

Four drivers, one stop each, no traffic in the numbers themselves (all cars start at
time 0, so they do overlap on track). sc_laps turns laps into safety-car laps.
"""

import numpy as np
import pandas as pd

TOTAL = 40
BASE = {"AAA": 80.0, "BBB": 80.5, "CCC": 81.0, "DDD": 81.2}
OFFSET = {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.4}
WEAR = {"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03}
FUEL = 0.05
PIT_LOSS, IN_SHARE = 22.0, 0.2
# driver -> [(compound, end_lap)]
STRATS = {
    "AAA": [("MEDIUM", 18), ("HARD", 40)],
    "BBB": [("SOFT", 12), ("HARD", 40)],
    "CCC": [("HARD", 24), ("MEDIUM", 40)],
    "DDD": [("MEDIUM", 15), ("SOFT", 40)],
}


def synthetic_race(noise=0.05, sc_laps=(), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d, strat in STRATS.items():
        t, start = 0.0, 1
        for s, (c, end) in enumerate(strat, start=1):
            for lap in range(start, end + 1):
                age = lap - start + 1
                lt = BASE[d] + OFFSET[c] + WEAR[c] * age + FUEL * (TOTAL - lap) + rng.normal(0, noise)
                pit_in, pit_out = lap == end and s < len(strat), lap == start and s > 1
                lt += PIT_LOSS * IN_SHARE * pit_in + PIT_LOSS * (1 - IN_SHARE) * pit_out
                status = "SC" if lap in sc_laps else "GREEN"
                if status == "SC":
                    lt = 120.0
                t += lt
                rows.append(dict(driver=d, driver_number=0, lap=lap, lap_time=lt, lap_start=t - lt, lap_end=t,
                                 position=0, compound=c, tyre_age=age, stint=s, pit_in=pit_in, pit_out=pit_out,
                                 track_status=status, is_accurate=not (pit_in or pit_out or lap == 1 or status != "GREEN")))
            start = end + 1
    return pd.DataFrame(rows), {"race_id": "synthetic", "total_laps": TOTAL}
