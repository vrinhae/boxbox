"""The race "world": one simulated driver (the ego) inside the real race around them.

Every other car replays its real laps, with two exceptions:
- Traffic: the ego can't drive through cars. If it catches a car on the same lap,
  it gets past with the track's pass chance for its pace advantage (fitted from
  real passes, RaceModel.pass_chance), paying PASS_COST; otherwise it's stuck
  MIN_GAP behind for that lap and tries again on the next.
- Reactive rivals: when the ego pits, a car up to COVER_GAP ahead may cover by
  pulling its next real stop forward to the next lap (COVER_PROB, measured from
  real races). Its later laps are adjusted with the lap-time model for the tyre
  change. Rivals never react to each other; their real laps already include that.

Neutralised laps (SC, VSC, red flag) take the field's real median lap time, and
stops under them are cheaper. Time penalties are paid at the next stop after
they're given, else at the flag (sim/penalties.py).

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
from sim.penalties import Penalty

NEUTRAL = {"SC", "VSC", "RED"}
# Share of the green-flag pit loss a stop costs under each neutralisation.
# Everyone else is slowed too, so a stop loses less time relative to the field.
NEUTRAL_PIT_FACTOR = {"SC": 0.5, "VSC": 0.6, "RED": 0.0}

MIN_GAP = 0.5          # s: closest the ego can follow a car it can't pass
PASS_COST = 0.3        # s: time lost making a pass

LAP_NOISE = 0.3        # s: sd of the ego's lap-to-lap variation on green laps (real laps jump around too)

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
    """Track status per lap as most of the field saw it."""
    return laps.groupby("lap")["track_status"].agg(lambda s: s.mode().iloc[0]).to_dict()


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
                 reactive_rivals: bool = True, seed: int = 0, lap_noise: float = LAP_NOISE):
        self.model, self.driver, self.seed, self.lap_noise = model, driver, seed, lap_noise
        self.traffic, self.reactive = traffic, reactive_rivals
        self.penalties = [p for p in penalties if p.driver == driver]
        self.status = field_status(laps)
        self.neutral_time = laps.groupby("lap")["lap_time"].median().to_dict()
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
        self.covers: list[dict] = []     # rival reactions, for logs and the viewer

        first = laps[(laps["driver"] == driver) & (laps["lap"] == 1)].iloc[0]
        self.lap = 1
        self.clock = float(first["lap_end"])
        self.compound, self.age, self.stint = first["compound"], int(first["tyre_age"]), int(first["stint"])
        self._next_tyres = None          # set by a pit: (compound, start_age, stint) for the out-lap
        self.served_upto = 0             # penalties announced on or before this lap are paid
        self.pending_penalty = 0.0
        self.rows = [dict(lap=1, lap_time=float(first["lap_time"]), lap_end=self.clock, compound=self.compound,
                          tyre_age=self.age, stint=self.stint, pit_in=bool(first["pit_in"]),
                          pit_out=bool(first["pit_out"]), status=first["track_status"], penalty=0.0,
                          traffic=0.0, real=True)]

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
        status = self.status.get(lap, "GREEN")

        if out:
            self.compound, self.age, self.stint = self._next_tyres
            self._next_tyres = None
        self.age += 1
        if status in NEUTRAL:
            t = self.neutral_time[lap]
        else:
            t = m.lap_time(self.driver, self.compound, self.age, lap)
            t += self.lap_noise * _normal(self.seed, "lap", self.driver, lap)

        pen = 0.0
        if pit or out:
            stop_lap = lap if pit else lap - 1
            loss = m.pit_loss * NEUTRAL_PIT_FACTOR.get(self.status.get(stop_lap, "GREEN"), 1.0)
            t += loss * (m.pit_in_share if pit else 1 - m.pit_in_share)
        if out:
            # The car is held in the box, which is past the timing line: the out-lap pays.
            pen = self._take_penalties(lap - 1)
            t += pen

        start_clock = self.clock
        held = 0.0
        if self.traffic and status not in NEUTRAL:
            end = self._traffic(lap, self.clock + t)
            held = end - (self.clock + t)
            t = end - self.clock

        self.clock += t
        row = dict(lap=lap, lap_time=t, lap_end=self.clock, compound=self.compound, tyre_age=self.age,
                   stint=self.stint, pit_in=pit, pit_out=out, status=status, penalty=pen, traffic=held, real=False)
        self.rows.append(row)
        self.lap = lap
        if pit:
            self._next_tyres = (compound, start_age, self.stint + 1)
            if self.reactive:
                self._covers(lap, start_clock)
        self.pending_penalty = self._unserved()
        return row

    def _take_penalties(self, stop_lap: int) -> float:
        """Seconds of penalties announced before this stop's in-lap and not yet paid."""
        due = sum(p.seconds for p in self.penalties if self.served_upto < p.lap < stop_lap)
        self.served_upto = stop_lap - 1
        return due

    def _unserved(self) -> float:
        """Penalties announced so far and not yet paid (added at the flag if no stop follows)."""
        return sum(p.seconds for p in self.penalties if self.served_upto < p.lap <= self.lap)

    # ---- traffic -----------------------------------------------------------------
    def _traffic(self, lap: int, free_end: float) -> float:
        """Ego's lap end after dealing with cars ahead on the same lap."""
        i, j = lap - 1, lap - 2                     # array rows for `lap` and `lap - 1`
        start_prev = self.r_end[j]
        free_time = free_end - self.clock
        ahead = [k for k in np.argsort(-np.nan_to_num(start_prev, nan=-np.inf))  # closest car ahead first
                 if start_prev[k] < self.clock and not np.isnan(self.r_end[i, k])
                 and not self.r_pit_in[i, k] and not self.r_pit_out[i, k]]
        end = free_end
        for k in ahead:
            car_end = self.r_end[i, k]
            if end >= car_end + MIN_GAP:
                break                               # doesn't catch it, nor anyone further ahead
            chance = self.model.pass_chance(self.r_time[i, k] - free_time)
            if _chance(self.seed, "pass", self.rivals[k], lap) < chance:
                end += PASS_COST                    # gets past: check the next car
            else:
                return car_end + MIN_GAP            # stuck behind it this lap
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
                pit_in=self.r_pit_in[:, k], pit_out=self.r_pit_out[:, k])).dropna(subset=["lap_end"]))
        ego = self.ego_laps.drop(columns=["status", "penalty", "traffic", "real"]).assign(driver=self.driver)
        out = pd.concat(frames + [ego], ignore_index=True)
        out = out[out["lap"] <= self.lap].copy()
        out["lap_start"] = out["lap_end"] - out["lap_time"]
        out["track_status"] = out["lap"].map(self.status)
        out["position"] = out.groupby("lap")["lap_end"].rank(method="first").astype(int)
        return out.sort_values(["lap", "position"]).reset_index(drop=True)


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
                  reactive_rivals: bool = True, seed: int = 0, lap_noise: float = LAP_NOISE) -> SimResult:
    """Run a whole strategy through RaceSim, from lap 2 to `to_lap` (default: the flag)."""
    to_lap = to_lap or model.total_laps
    sim = RaceSim(model, laps, driver, penalties=penalties, traffic=traffic,
                  reactive_rivals=reactive_rivals, seed=seed, lap_noise=lap_noise)
    if strategy[0].compound != sim.compound:
        raise ValueError(f"{driver} started on {sim.compound}, strategy starts on {strategy[0].compound}")
    stops = {st.end_lap: nxt for st, nxt in zip(strategy, strategy[1:])}
    while sim.lap < to_lap:
        nxt = stops.get(sim.lap + 1)
        sim.step(pit=nxt is not None, compound=nxt.compound if nxt else None,
                 start_age=nxt.start_age if nxt else 0)
    return SimResult(sim.ego_laps, sim.pending_penalty, sim.covers)
