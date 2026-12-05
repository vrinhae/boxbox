"""The race "world": one simulated driver (the ego) inside the real race around them.

The ego drives its own real laps too, adjusted by the model only where its strategy differs
(real_laps=True, the default):

    ego lap = real lap - (model tyre time + pit loss + penalty in the real lap)
                       + (model tyre time + pit loss + penalty for our strategy)

So the real strategy replays the real race exactly, and a different strategy only takes the
difference from the model, not every lap. The real lap keeps everything the model can't see:
the driver's real pace that day, traffic, mistakes, how the restart really went. Under an SC,
VSC or red flag the tyre term is left out (pace is set by the field, not the tyres). Where the
ego is no longer where it really was on track (a different set of cars ahead as the lap starts),
neutralised laps fall back to the follow-the-car-ahead model below; green laps keep the real
lap, less the traffic in it: on a real lap spent behind a car (within REAL_TRAFFIC_GAP of it at the
start or the end), passing one, or with one close behind (within REAL_DEFEND_GAP at both ends),
the time it ran slower than the driver's own clean laps around it is removed, since the ego isn't in that
traffic; the cars it does meet cost time through the traffic model below. Laps with no real lap (a lapped car's missing last lap, a tyre the model can't price) use
the model, with LAP_NOISE. real_laps=False is the old simulator: every ego lap from the model.

Every other car replays its real laps, with two exceptions:
- Traffic: the ego can't drive through cars. If it catches a car on the same lap,
  it gets past with the track's pass chance for its pace advantage (fitted from
  real passes, RaceModel.pass_chance), paying PASS_COST; otherwise it's stuck
  MIN_GAP behind for that lap and tries again on the next.
- Reactive rivals: when the ego pits, a car up to COVER_GAP ahead may cover by
  pulling its next real stop forward to the next lap (COVER_PROB, measured from
  real races). Its later laps are adjusted with the lap-time model for the tyre
  change. Rivals never react to each other; their real laps already include that.

Neutralised laps (SC, VSC, red flag): no passing. Under a VSC the ego keeps its gap
to the car ahead; under an SC or red flag the gap halves each lap (the field bunches
up), down to MIN_GAP. Both measured on 9 races (see SC_GAP_KEEP). The leader takes
the field's real median lap time. Stops under them are cheaper. Time penalties are
paid at the next stop after they're given, else at the flag (sim/penalties.py).

A real stop at the end of lap 1 (lap 1 is always replayed from real data) carries
over: the ego starts lap 2 on the tyres it really fitted, unless a strategy says
otherwise.

While the ego is where it really was on track, traffic uses what really happened on that lap:
a car the real driver got past costs nothing more (the pass is in the real lap), and a car they
stayed behind is followed at the real gap, not MIN_GAP.

Not modelled: the ego holding rivals up, being lapped, damage, retirements.

Step by step, as the replay loop uses it:
    sim = RaceSim(model, laps, "LEC", penalties=time_penalties(rc))
    sim.step()                          # lap 2 on the current tyres
    sim.step(pit=True, compound="HARD") # lap 3 is the in-lap; lap 4 starts on new hards
Or a whole strategy at once (validation, baselines): simulate_laps(...).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sim.model import RaceModel
from sim.penalties import Penalty, assign

NEUTRAL = {"SC", "VSC", "RED"}
# Share of the green-flag pit loss a stop costs under each neutralisation.
# Everyone else is slowed too, so a stop loses less time relative to the field.
NEUTRAL_PIT_FACTOR = {"SC": 0.5, "VSC": 0.6, "RED": 0.0}

MIN_GAP = 0.5          # s: closest the ego can follow a car it can't pass
PASS_COST = 0.3        # s: time lost making a pass
# Gap to the car ahead after one SC lap, as a share of the gap before. 9 races (2026),
# 137 car pairs on SC laps with neither car pitting: median 0.52 (large gaps shrink
# faster). On VSC laps gaps hold: median 1.03 over 269 pairs. Passes: 1 and 9.
SC_GAP_KEEP = 0.5
# A lap counts as neutralised for the ego if the field ran it this much slower than its
# usual green pace, whatever the label: restarts after a red flag (labelled YELLOW at
# Monza, 158 s against 89 s) and laps where the label changed partway round the field.
SLOW_FIELD = 1.10
# Under the SC a car this much slower than the field's lap isn't in the queue (damage, a
# stop on track: Baku 2026 COL, 251 s against a 145 s median) and holds nobody up. Not lower:
# SC queues themselves vary (Silverstone 2026: 110-171 s on one lap).
CRAWLING = 1.50
SEVERITY = {"RED": 4, "SC": 3, "VSC": 2, "YELLOW": 1, "GREEN": 0}

EPS = 1e-6             # s: float tolerance when the ego's lap is exactly its real one
LAP_NOISE = 0.3        # s: sd of the ego's lap-to-lap variation on green laps (real laps jump around too)
REAL_TRAFFIC_GAP = 1.5  # s: a real lap starting this close behind a car (and ending behind it) was in its air
REAL_DEFEND_GAP = 1.0   # s: a real lap with a car this close behind at both ends was spent defending
REAL_CLEAN_WINDOW = 5   # laps: the driver's clean pace around a traffic lap, from its clean laps this close

COVER_GAP = 3.0        # s: rivals this close ahead consider covering an ego stop
COVER_WINDOW = 8       # laps: only if their own next stop is at most this far off
COVER_PROB = 0.10      # real races: car ahead pitted the next lap 2 times out of 20


@dataclass(frozen=True)
class Stint:
    compound: str
    end_lap: int          # last lap on this set; the stop happens at the end of it
    start_age: int = 0    # laps already on the set before this stint (used sets)


def real_strategy(laps: pd.DataFrame, driver: str) -> list[Stint]:
    """The strategy a driver actually ran, as stints."""
    mine = laps[laps["driver"] == driver].sort_values("lap")
    stints = []
    for _, g in mine.groupby("stint", sort=True):
        first = g.iloc[0]
        stints.append(Stint(first["compound"], int(g["lap"].max()), int(first["tyre_age"]) - 1))
    return stints


def stop_laps(strategy: list[Stint]) -> list[int]:
    """In-laps of the strategy's stops."""
    return [st.end_lap for st in strategy[:-1]]


def field_status(laps: pd.DataFrame) -> dict[int, str]:
    """Track status per lap as most of the field saw it; a tie goes to the more severe status
    (not alphabetical). The simulator's physics only: agents get status from race control."""
    def pick(s: pd.Series) -> str:
        counts = s.value_counts()
        top = counts[counts == counts.max()].index
        return max(top, key=lambda x: SEVERITY.get(x, 0))
    return laps.groupby("lap")["track_status"].agg(pick).to_dict()


def _normal(seed: int, *key) -> float:
    """Deterministic standard-normal draw for a situation (Box-Muller on two _chance values)."""
    u1, u2 = max(_chance(seed, "n1", *key), 1e-12), _chance(seed, "n2", *key)
    return float(np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2))


def _chance(seed: int, *key) -> float:
    """Deterministic number in [0, 1) for a situation: same seed, rival and lap give the
    same outcome, so every system under test faces the same rival behaviour and luck."""
    h = hashlib.sha256(repr((seed, *key)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class RaceSim:
    """The ego's race, advanced one lap at a time. Lap 1 is always real (the start)."""

    def __init__(self, model: RaceModel, laps: pd.DataFrame, driver: str, *,
                 penalties: list[Penalty] = (), traffic: bool = True,
                 reactive_rivals: bool = True, seed: int = 0, lap_noise: float = LAP_NOISE,
                 real_laps: bool = True):
        if driver not in model.base:
            ran = int((laps["driver"] == driver).sum())
            raise ValueError(f"{driver} has no fitted pace in {model.race_id} ({ran} laps in the data, no clean "
                             "ones): can't simulate their race. A lap-1 retirement? Pick a driver who ran.")
        self.model, self.driver, self.seed, self.lap_noise = model, driver, seed, lap_noise
        self.traffic, self.reactive = traffic, reactive_rivals
        self.penalties = [p for p in penalties if p.driver == driver]
        self.status = field_status(laps)
        self.neutral_time = laps.groupby("lap")["lap_time"].median().to_dict()
        green = [t for lap, t in self.neutral_time.items() if self.status.get(lap) == "GREEN" and lap > 1]
        typical = float(np.median(green)) if green else np.inf
        self.slow = {lap for lap, t in self.neutral_time.items() if lap > 1 and t > SLOW_FIELD * typical}
        self.total = model.total_laps

        # Rivals' laps as (lap x driver) arrays; row i is lap i + 1. Reactive covers edit them.
        rivals = laps[laps["driver"] != driver]
        self.rivals = sorted(rivals["driver"].unique())

        def pv(col):
            return rivals.pivot(index="lap", columns="driver", values=col).reindex(
                index=range(1, self.total + 1), columns=self.rivals)

        self.r_end = pv("lap_end").to_numpy(float, copy=True)
        self.r_time = pv("lap_time").to_numpy(float, copy=True)
        self.r_pit_in = pv("pit_in").astype("boolean").fillna(False).to_numpy(bool, copy=True)
        self.r_pit_out = pv("pit_out").astype("boolean").fillna(False).to_numpy(bool, copy=True)
        self.r_stint = pv("stint").to_numpy(float, copy=True)
        self.r_comp = pv("compound").to_numpy(object, copy=True)
        self.r_age = pv("tyre_age").to_numpy(float, copy=True)
        self.r_status = pv("track_status").to_numpy(object, copy=True)   # each car's own, unchanged by covers
        self.numbers = (laps.drop_duplicates("driver").set_index("driver")["driver_number"].to_dict()
                        if "driver_number" in laps else {})
        self.covers: list[dict] = []     # rival reactions, for logs and the viewer
        self.r_end_real = self.r_end.copy()   # before any cover: where the cars really were

        # The ego's own real laps; row i is lap i + 1 (NaN after a real retirement).
        self.real_laps = real_laps
        mine = laps[laps["driver"] == driver].set_index("lap").reindex(range(1, self.total + 1))
        self.e_time = mine["lap_time"].to_numpy(float, copy=True)
        self.e_end = mine["lap_end"].to_numpy(float, copy=True)
        gaps = np.isnan(self.e_time[1:])            # a lap with an end but no time (Zandvoort 2026 LIN, lap 4)
        self.e_time[1:][gaps] = np.diff(self.e_end)[gaps]
        self.e_comp = mine["compound"].to_numpy(object, copy=True)
        self.e_age = mine["tyre_age"].to_numpy(float, copy=True)
        self.e_status = np.array([s if isinstance(s, str) else "GREEN" for s in mine["track_status"]], object)
        self.e_part = self._real_parts(mine["stint"].to_numpy(float))
        self.e_stint = mine["stint"].to_numpy(float, copy=True)
        self.e_traffic = self._real_traffic() if real_laps else np.zeros(self.total)

        first = laps[(laps["driver"] == driver) & (laps["lap"] == 1)].iloc[0]
        self.lap = 1
        self.clock = float(first["lap_end"])
        self.compound, self.age, self.stint = first["compound"], int(first["tyre_age"]), int(first["stint"])
        self._next_tyres = None          # set by a pit: (compound, start_age, stint) for the out-lap
        nxt = laps[(laps["driver"] == driver) & (laps["lap"] == 2)]
        n = nxt.iloc[0] if len(nxt) else None
        # A real stop at the end of lap 1 (flagged as an in-lap, or a new stint on lap 2): lap 2 is
        # its out-lap on the tyres really fitted, unless a strategy picks others (lap1_stop).
        self.lap1_stopped = n is not None and (bool(first["pit_in"]) or bool(n["pit_out"])
                                               or int(n["stint"]) != int(first["stint"]))
        if self.lap1_stopped:
            self._next_tyres = (n["compound"], int(n["tyre_age"]) - 1, int(n["stint"]))
        self.served_upto = 0             # penalties announced on or before this lap are paid
        self.pending_penalty = 0.0
        self.rows = [dict(lap=1, lap_time=float(first["lap_time"]), lap_end=self.clock, compound=self.compound,
                          tyre_age=self.age, stint=self.stint, pit_in=bool(first["pit_in"]),
                          pit_out=bool(first["pit_out"]), status=first["track_status"], penalty=0.0,
                          traffic=0.0, real=True, from_real=True)]

    # ---- one lap ---------------------------------------------------------------
    def step(self, pit: bool = False, compound: str | None = None, start_age: int = 0) -> dict:
        """Simulate the next lap. pit=True makes it the in-lap; the next lap starts on
        `compound` (with `start_age` laps already on it)."""
        if self.lap >= self.total:
            raise ValueError("race is over")
        if pit and compound is None:
            raise ValueError("pit=True needs a compound")
        if pit and self._next_tyres is not None:
            raise ValueError("already stopping: the next lap is the out-lap")
        lap, m = self.lap + 1, self.model
        pit = pit and lap < self.total            # no stop on the last lap
        out = self._next_tyres is not None
        like = self._like_real(lap)
        status = self.e_status[lap - 1] if like else self._status_for(lap)

        # Red flag: the field is already in the pit lane for the stoppage, so a stop called now is a
        # free tyre change before the restart (new tyres from this lap, no in- or out-lap). Calling
        # it before the red flag was shown would need lookahead.
        red_change = pit and status == "RED" and self.rows[-1]["status"] == "RED"
        if red_change:
            self.rows[-1]["pit_in"] = True
            self._next_tyres = (compound, start_age, self.stint + 1)
            out, pit = True, False
        if out:
            self.compound, self.age, self.stint = self._next_tyres
            self._next_tyres = None
        self.age += 1
        neutral = status in NEUTRAL or lap in self.slow
        real = self._from_real(lap, neutral) if self.real_laps else None
        if real is not None and not like and not neutral:
            real -= self.e_traffic[lap - 1]   # the real traffic isn't where the ego is now
        if real is not None and (like or not neutral):
            t = real
        elif neutral:   # without traffic the ego is alone on track: just the field's pace
            t = self._neutral_time(lap, status) if self.traffic else float(self.neutral_time[lap])
            # Catching the queue can't be quicker than a racing lap.
            t = max(t, m.lap_time(self.driver, self.compound, self.age, lap))
        else:
            t = m.lap_time(self.driver, self.compound, self.age, lap)
            t += self.lap_noise * _normal(self.seed, "lap", self.driver, lap)

        # Each part of a stop is charged on its own lap, at that lap's neutral discount. A lap
        # that is both an out-lap and an in-lap (back-to-back stops) pays both parts.
        loss = m.pit_loss * NEUTRAL_PIT_FACTOR.get(status, 1.0)
        pen = 0.0
        if out:
            t += loss * (1 - m.pit_in_share)
            # The car is held in the box, which is past the timing line: the out-lap pays.
            pen = 0.0 if red_change else self._take_penalties(lap - 1)   # penalties can't be served under red
            t += pen
        if pit:
            t += loss * m.pit_in_share

        start_clock = self.clock
        held = 0.0
        if neutral and self.traffic:
            end = max(self.clock + t, self._no_passing(lap, status, like))
            held, t = end - (self.clock + t), end - self.clock
        elif self.traffic:
            end = self._traffic(lap, self.clock + t, status, like)
            held = end - (self.clock + t)
            t = end - self.clock

        self.clock += t
        row = dict(lap=lap, lap_time=t, lap_end=self.clock, compound=self.compound, tyre_age=self.age,
                   stint=self.stint, pit_in=pit, pit_out=out, status=status, penalty=pen, traffic=held, real=False,
                   from_real=real is not None and (like or not neutral))
        self.rows.append(row)
        self.lap = lap
        if pit:
            self._next_tyres = (compound, start_age, self.stint + 1)
            if self.reactive:
                self._covers(lap, start_clock)
        self.pending_penalty = self._unserved()
        return row

    # ---- the ego's real laps ------------------------------------------------------
    def _tyre(self, compound: str, age: float) -> float:
        return self.model.offset[compound] + self.model.wear[compound] * age

    def _real_parts(self, stint: np.ndarray) -> np.ndarray:
        """Per real lap, the seconds of pit loss (as the model prices it) and served penalty in
        it: the parts a different strategy replaces. Stops are tyre changes (a new stint). A
        change under a red flag is free and serves no penalty, as in step()."""
        m, part = self.model, np.zeros(self.total)
        ins = [i + 1 for i in range(self.total - 1)
               if not np.isnan(stint[i]) and not np.isnan(stint[i + 1]) and stint[i + 1] != stint[i]]
        red = {lap for lap in ins if self.e_status[lap - 1] == "RED"}
        served, _ = assign(self.penalties, self.driver, [lap for lap in ins if lap not in red])
        for lap in ins:
            i = lap - 1
            if lap not in red:
                part[i] += m.pit_loss * NEUTRAL_PIT_FACTOR.get(self.e_status[i], 1.0) * m.pit_in_share
                part[i + 1] += m.pit_loss * NEUTRAL_PIT_FACTOR.get(self.e_status[i + 1], 1.0) * (1 - m.pit_in_share)
            part[i + 1] += served.get(lap, 0.0)
        return part

    def _real_traffic(self) -> np.ndarray:
        """Per real green lap, seconds the real car lost to traffic: on a lap spent behind a car on
        the same lap and within REAL_TRAFFIC_GAP of it at the start or the end, passing a car that
        started within that gap ahead, or with a car within REAL_DEFEND_GAP behind at both ends,
        the time over the driver's own clean pace then (the median of its traffic-free green laps
        within REAL_CLEAN_WINDOW laps on the same tyres), 0 if none. On the cars' real lap ends."""
        n = self.total
        usable = np.zeros(n, bool)
        busy = np.zeros(n, bool)
        for lap in range(2, n + 1):
            i, j = lap - 1, lap - 2
            if (np.isnan(self.e_end[j]) or np.isnan(self.e_end[i]) or self.e_status[i] != "GREEN"
                    or lap in self.slow or self.e_part[i] or self.e_part[j]):
                continue
            usable[i] = True
            before = self.e_end[j] - self.r_end_real[j]        # > 0: that car started the lap ahead
            after = self.e_end[i] - self.r_end_real[i]
            ok = ~np.isnan(before) & ~np.isnan(after)
            # behind the same car all lap and within the gap at the start or the end (stuck or closing in)
            behind = ok & (before > 0) & (after > 0) & (np.minimum(before, after) <= REAL_TRAFFIC_GAP)
            passing = ok & (before > 0) & (before <= REAL_TRAFFIC_GAP) & (after < 0)
            defend = ok & (before < 0) & (before >= -REAL_DEFEND_GAP) & (after < 0) & (after >= -REAL_DEFEND_GAP)
            busy[i] = bool(behind.any() or passing.any() or defend.any())
        out = np.zeros(n)
        for i in np.flatnonzero(busy):
            near = [k for k in range(max(0, i - REAL_CLEAN_WINDOW), min(n, i + REAL_CLEAN_WINDOW + 1))
                    if usable[k] and not busy[k] and self.e_stint[k] == self.e_stint[i]]
            if len(near) >= 3:
                out[i] = max(0.0, float(self.e_time[i] - np.median(self.e_time[near])))
        return out

    def _from_real(self, lap: int, neutral: bool) -> float | None:
        """This lap's time from the ego's real lap, before our strategy's pit loss and penalty.
        None if there's no real lap or the model can't price the tyre difference."""
        i = lap - 1
        if np.isnan(self.e_time[i]):
            return None
        t = self.e_time[i] - self.e_part[i]
        comp, age = self.e_comp[i], self.e_age[i]
        if neutral or (comp == self.compound and age == self.age):
            return float(t)
        if comp not in self.model.wear or self.compound not in self.model.wear or np.isnan(age):
            return None
        return float(t + self._tyre(self.compound, self.age) - self._tyre(comp, age))

    def _like_real(self, lap: int) -> bool:
        """Is the ego where it really was on track as this lap starts: the same cars ahead?"""
        j = lap - 2
        if not self.real_laps or np.isnan(self.e_end[j]) or np.isnan(self.e_time[lap - 1]):
            return False
        return bool(np.array_equal(self.r_end[j] < self.clock, self.r_end_real[j] < self.e_end[j]))

    def _gap_to_keep(self, i: int, car_end: float, end: float, like: bool) -> float | None:
        """How close behind a car (ending its lap at car_end) the ego can finish lap i + 1. None:
        no limit, because the real driver got past it or level on this lap (ties happen: timing
        is to the millisecond) and the ego is no slower, so the pass is already in the real lap.
        Otherwise MIN_GAP, or the real gap if the real driver followed it closer than that."""
        if not like:
            return MIN_GAP
        real_gap = float(self.e_end[i] - car_end)
        if real_gap <= 0:
            return None if end <= car_end + EPS else MIN_GAP
        return min(MIN_GAP, real_gap)

    def _take_penalties(self, stop_lap: int) -> float:
        """Seconds of penalties announced before this stop's in-lap and not yet paid."""
        due = sum(p.seconds for p in self.penalties if self.served_upto < p.lap < stop_lap)
        self.served_upto = stop_lap - 1
        return due

    def _unserved(self) -> float:
        """Penalties announced so far and not yet paid (added at the flag if no stop follows)."""
        return sum(p.seconds for p in self.penalties if self.served_upto < p.lap <= self.lap)

    # ---- neutralised laps ----------------------------------------------------------
    def _ahead(self, lap: int, status: str, *, skip_pitting: bool) -> list[int]:
        """Rivals on track ahead of the ego as this lap starts, closest first. A car on its
        out-lap only counts once it has left the pit lane (start + its out-lap pit time)."""
        i, j = lap - 1, lap - 2
        start = self.r_end[j].copy()
        out_extra = self.model.pit_loss * (1 - self.model.pit_in_share) * NEUTRAL_PIT_FACTOR.get(status, 1.0)
        start[self.r_pit_out[i]] += out_extra
        order = np.argsort(-np.nan_to_num(start, nan=-np.inf))
        crawl = CRAWLING * self.neutral_time.get(lap, np.inf)
        return [k for k in order
                if start[k] < self.clock and not np.isnan(self.r_end[i, k]) and not np.isnan(self.r_time[i, k])
                and not (skip_pitting and (self.r_pit_in[i, k] or self.r_pit_out[i, k] or self.r_time[i, k] > crawl))]

    def _status_for(self, lap: int) -> str:
        """Track status the ego meets on this lap: the car just ahead of it on track saw the
        same flags (statuses change partway round the field). The leader gets the field's."""
        ahead = self._ahead(lap, "GREEN", skip_pitting=False)
        if ahead:
            st = self.r_status[lap - 1, ahead[0]]
            if isinstance(st, str):
                return st
        return self.status.get(lap, "GREEN")

    def _neutral_time(self, lap: int, status: str) -> float:
        """Behind the SC/VSC: follow the car ahead (VSC keeps the gap, SC halves it)."""
        ahead = self._ahead(lap, status, skip_pitting=True)
        if not ahead:
            return float(self.neutral_time[lap])            # leading the field: real field pace
        k = ahead[0]
        gap = self.clock - self.r_end[lap - 2, k]
        keep = gap if status == "VSC" else max(MIN_GAP, SC_GAP_KEEP * gap)
        return float(self.r_end[lap - 1, k] + keep - self.clock)

    def _no_passing(self, lap: int, status: str, like: bool = False) -> float:
        """Earliest lap end that passes nobody who was ahead and stayed on track. Where the ego is
        where it really was, cars the real driver got past are passed and gaps are the real ones."""
        i = lap - 1
        ends = []
        for k in self._ahead(lap, status, skip_pitting=True):
            gap = self._gap_to_keep(i, self.r_end[i, k], self.e_end[i], like)
            if gap is not None:
                ends.append(self.r_end[i, k] + gap)
        return max(ends, default=-np.inf)

    # ---- traffic -----------------------------------------------------------------
    def _traffic(self, lap: int, free_end: float, status: str = "GREEN", like: bool = False) -> float:
        """Ego's lap end after dealing with cars ahead on the same lap, including cars on
        their in- or out-lap (slow, so usually passed, but they cost a pass). With `like` (the
        ego is where it really was), a car the real driver got past this lap costs nothing more,
        and one they stayed behind is followed at the real gap."""
        i = lap - 1
        free_time = free_end - self.clock
        ahead = self._ahead(lap, status, skip_pitting=False)
        end = free_end
        loss = self.model.pit_loss * NEUTRAL_PIT_FACTOR.get(status, 1.0)
        for k in ahead:
            # Where the car is on track, not in the pit lane: a car on its in-lap turns off
            # before the line (its lap ends inside the pit lane, `in_part` later), so it can
            # only hold the ego up until then.
            in_part = loss * self.model.pit_in_share * self.r_pit_in[i, k]
            out_part = loss * (1 - self.model.pit_in_share) * self.r_pit_out[i, k]
            car_end = self.r_end[i, k] - in_part
            gap = self._gap_to_keep(i, car_end, end, like)
            if gap is None:
                continue                            # the real driver got past: it's in the real lap
            if end >= car_end + gap - EPS:
                break                               # doesn't catch it, nor anyone further ahead
            # Pace on track: an in- or out-lap's time includes the pit lane, which isn't speed.
            chance = self.model.pass_chance(self.r_time[i, k] - in_part - out_part - free_time)
            if _chance(self.seed, "pass", self.rivals[k], lap) < chance:
                end += PASS_COST                    # gets past: check the next car
            else:
                return car_end + gap                # stuck behind it this lap
        return end

    # ---- reactive rivals ---------------------------------------------------------
    def _covers(self, lap: int, start_clock: float) -> None:
        """After the ego's in-lap `lap`, rivals just ahead may pit on lap + 1. The gap that
        counts is the one when the ego started its in-lap, before the pit lane."""
        i = lap - 1
        if lap + 2 > self.total:
            return
        for k, rival in enumerate(self.rivals):
            gap = start_clock - self.r_end[i - 1, k]
            if not 0 < gap <= COVER_GAP or self.r_pit_in[i, k] or self.r_pit_in[i + 1, k]:
                continue
            stop = self._next_stop(k, lap + 2)
            if stop is None or stop > lap + 1 + COVER_WINDOW:
                continue
            if _chance(self.seed, rival, lap) >= COVER_PROB:
                continue
            if self._move_stop(k, stop, lap + 1):
                self.covers.append(dict(rival=rival, ego_stop=lap, new_stop=lap + 1, real_stop=stop,
                                        gap=round(float(gap), 2)))

    def _next_stop(self, k: int, from_lap: int) -> int | None:
        """In-lap of rival k's next real tyre change at or after from_lap."""
        st = self.r_stint[:, k]
        for lap in range(from_lap, self.total):
            if self.r_pit_in[lap - 1, k] and not np.isnan(st[lap]) and st[lap] != st[lap - 1]:
                return lap
        return None

    def _move_stop(self, k: int, old: int, new: int) -> bool:
        """Pull rival k's stop from in-lap `old` forward to in-lap `new` and adjust its laps
        by the model's difference in tyre pace, so the real lap-to-lap noise is kept."""
        m = self.model
        o, n = old - 1, new - 1                     # array rows of the two in-laps
        new_comp, cur_comp = self.r_comp[o + 1, k], self.r_comp[n, k]
        if new_comp not in m.wear or cur_comp not in m.wear:
            return False
        new_stint = self.r_stint[o + 1, k]
        new_start_age = self.r_age[o + 1, k] - 1
        end = o + 1                                 # last row of the next stint (unchanged)
        while end + 1 < self.total and self.r_stint[end + 1, k] == new_stint:
            end += 1

        def tyre(c, a):
            return m.offset[c] + m.wear[c] * a

        def pit_part(in_lap, share):
            return m.pit_loss * NEUTRAL_PIT_FACTOR.get(self.status.get(in_lap, "GREEN"), 1.0) * share

        delta = np.zeros(self.total)
        for r in range(n + 1, end + 1):             # rows now on the new set
            age = new_start_age + (r - n)
            if self.status.get(r + 1, "GREEN") not in NEUTRAL:
                delta[r] += tyre(new_comp, age) - tyre(self.r_comp[r, k], self.r_age[r, k])
            self.r_comp[r, k], self.r_age[r, k], self.r_stint[r, k] = new_comp, age, new_stint
        # Move the pit loss from the old in/out laps to the new ones.
        delta[o] -= pit_part(old, m.pit_in_share)
        delta[o + 1] -= pit_part(old, 1 - m.pit_in_share)
        delta[n] += pit_part(new, m.pit_in_share)
        delta[n + 1] += pit_part(new, 1 - m.pit_in_share)
        self.r_pit_in[o, k] = self.r_pit_out[o + 1, k] = False
        self.r_pit_in[n, k] = self.r_pit_out[n + 1, k] = True
        self.r_time[:, k] += delta
        self.r_end[:, k] += np.cumsum(delta)
        return True

    @property
    def stopping(self) -> bool:
        """True after an in-lap: the next lap is the out-lap, so there's no call to make."""
        return self._next_tyres is not None

    def lap1_stop(self, compound: str, start_age: int = 0) -> None:
        """Choose the tyres for a stop at the end of lap 1. Lap 1 is real, so only a driver who
        really stopped then can; the in-lap's pit time is already in the real lap 1."""
        if self.lap != 1 or not self.lap1_stopped:
            raise ValueError("only a real stop at the end of lap 1 can be given tyres")
        self._next_tyres = (compound, start_age, self.stint + 1)

    # ---- results -----------------------------------------------------------------
    @property
    def ego_laps(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def field_laps(self) -> pd.DataFrame:
        """Everyone's laps up to the current lap (ego simulated, rivals possibly covering),
        with positions recomputed. What get_state slices snapshots from."""
        frames = []
        for k, d in enumerate(self.rivals):
            frames.append(pd.DataFrame(dict(
                driver=d, lap=np.arange(1, self.total + 1), lap_time=self.r_time[:, k], lap_end=self.r_end[:, k],
                compound=self.r_comp[:, k], tyre_age=self.r_age[:, k], stint=self.r_stint[:, k],
                pit_in=self.r_pit_in[:, k], pit_out=self.r_pit_out[:, k],
                track_status=self.r_status[:, k])).dropna(subset=["lap_end"]))
        ego = (self.ego_laps.rename(columns={"status": "track_status"})
               .drop(columns=["penalty", "traffic", "real", "from_real"]).assign(driver=self.driver))
        out = pd.concat(frames + [ego], ignore_index=True)
        out = out[out["lap"] <= self.lap].copy()
        out["lap_start"] = out["lap_end"] - out["lap_time"]
        out["driver_number"] = out["driver"].map(self.numbers).fillna(0).astype(int)
        out["tyre_age"], out["stint"] = out["tyre_age"].astype(int), out["stint"].astype(int)
        out["pit_in"], out["pit_out"] = out["pit_in"].astype(bool), out["pit_out"].astype(bool)
        out["position"] = out.groupby("lap")["lap_end"].rank(method="first").astype(int)
        out["is_accurate"] = ~(out["pit_in"] | out["pit_out"] | (out["lap"] == 1) | (out["track_status"] != "GREEN"))
        cols = ["driver", "driver_number", "lap", "lap_time", "lap_start", "lap_end", "position", "compound",
                "tyre_age", "stint", "pit_in", "pit_out", "track_status", "is_accurate"]   # as in laps.parquet
        return out.sort_values(["lap", "position"]).reset_index(drop=True)[cols]


@dataclass(frozen=True)
class SimResult:
    laps: pd.DataFrame          # the ego's laps, lap 1 (real) to the last simulated lap
    pending_penalty: float      # seconds of time penalty not served at a stop; added at the flag
    covers: list[dict]          # rivals that pitted early to cover the ego

    @property
    def race_time(self) -> float:
        """Ego time over laps 2.. plus unserved penalties. Lap 1 is real and the same in
        every run, so this ranks strategies; add lap 1's end for the classification time."""
        return float(self.laps.loc[self.laps["lap"] >= 2, "lap_time"].sum()) + self.pending_penalty


def simulate_laps(model: RaceModel, laps: pd.DataFrame, driver: str, strategy: list[Stint], *,
                  to_lap: int | None = None, penalties: list[Penalty] = (), traffic: bool = True,
                  reactive_rivals: bool = True, seed: int = 0, lap_noise: float = LAP_NOISE,
                  real_laps: bool = True) -> SimResult:
    """Run a whole strategy through RaceSim, from lap 2 to `to_lap` (default: the flag)."""
    to_lap = to_lap or model.total_laps
    sim = RaceSim(model, laps, driver, penalties=penalties, traffic=traffic,
                  reactive_rivals=reactive_rivals, seed=seed, lap_noise=lap_noise, real_laps=real_laps)
    if strategy[0].compound != sim.compound:
        raise ValueError(f"{driver} started on {sim.compound}, strategy starts on {strategy[0].compound}")
    stops = {st.end_lap: nxt for st, nxt in zip(strategy, strategy[1:])}
    if 1 in stops:                                   # stop at the end of (real) lap 1
        nxt = stops[1]
        sim.lap1_stop(nxt.compound, nxt.start_age)
    while sim.lap < to_lap:
        nxt = stops.get(sim.lap + 1)
        sim.step(pit=nxt is not None, compound=nxt.compound if nxt else None,
                 start_age=nxt.start_age if nxt else 0)
    return SimResult(sim.ego_laps, sim.pending_penalty, sim.covers)
