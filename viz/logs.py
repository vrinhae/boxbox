"""Read replay logs (logs/<run_id>.jsonl) into what the viewer shows. No Streamlit here, so it's testable.

The viewer only ever reads these files: no agent or LLM calls, no race data, no future laps
beyond what the replay itself logged (docs/PLAN.md, "Replay viewer").

    runs = list_runs("logs")                 # one row per replay log: race, driver, system, seed, result
    run = load_run(runs[0].path)
    run.order(30)                            # race order at the end of lap 30
    run.events_at(30)                        # route / agent_msg / tool_call / plan / decision / error
    run.plan_at(30)                          # the committed plan in force at lap 30
    run.stints()                             # ego stints [(first_lap, last_lap, compound)]
    run.gaps()                               # per lap: gap to the car ahead / behind
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

RACE_RE = re.compile(r"^(\d{4}_[a-z_]+?)_([A-Z]{3})_(.+)$")
SEED_RE = re.compile(r"^(.*)_s(\d+)$")
AGENT_EVENTS = ("route", "agent_msg", "tool_call", "plan", "decision", "error")


@dataclass(frozen=True)
class RunInfo:
    path: Path
    run_id: str
    race_id: str
    driver: str
    system: str
    seed: int
    result: dict | None          # the replay's final result, None if the run didn't finish

    @property
    def label(self) -> str:
        r = self.result
        if r and r.get("retired_on_lap"):
            tail = f"retired lap {r['retired_on_lap']}, stops {r['stops']}"
        else:
            tail = f"P{r['position']}, stops {r['stops']}" if r else "unfinished"
        return f"{self.system}" + (f" (seed {self.seed})" if self.seed else "") + f": {tail}"


def parse_run_id(run_id: str, race_id: str | None = None) -> tuple[str, str, str, int] | None:
    """run_id_for() in eval/replay.py: <race_id>_<DRIVER>_<system>[_s<seed>]. None for other logs."""
    if race_id and run_id.startswith(race_id + "_"):
        rest = run_id[len(race_id) + 1:]
        driver, _, system = rest.partition("_")
    else:
        m = RACE_RE.match(run_id)
        if not m:
            return None
        race_id, driver, system = m.groups()
    if not re.fullmatch(r"[A-Z]{3}", driver) or not system:
        return None
    seed = 0
    if m := SEED_RE.match(system):
        system, seed = m.group(1), int(m.group(2))
    return race_id, driver, system, seed


def _read(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:      # a run killed mid-write leaves half a line
                continue
    return out


def _first_race_id(path: Path) -> str | None:
    with path.open() as f:
        for line in f:
            try:
                return json.loads(line).get("race_id")
            except json.JSONDecodeError:
                return None
    return None


def list_runs(log_dir: Path | str = "logs") -> list[RunInfo]:
    """Every replay log in log_dir (not the ask_demo-style logs), sorted by race, driver, system, seed."""
    runs = []
    for path in sorted(Path(log_dir).glob("*.jsonl")):
        parsed = parse_run_id(path.stem, _first_race_id(path))
        if parsed is None:
            continue
        events = _read(path)
        if not any(e.get("event") == "lap_state" and "order" in e for e in events):
            continue
        result = next((e["result"] for e in reversed(events) if e.get("final") and "result" in e), None)
        runs.append(RunInfo(path, path.stem, *parsed, result))
    return sorted(runs, key=lambda r: (r.race_id, r.driver, r.system, r.seed))


@dataclass
class Run:
    info: RunInfo
    states: dict[int, dict]                      # lap -> lap_state event
    events: dict[int, list[dict]] = field(default_factory=dict)   # lap -> agent-side events, in order

    @property
    def ego(self) -> str:
        return self.info.driver

    @property
    def laps(self) -> list[int]:
        return sorted(self.states)

    def order(self, lap: int) -> list[dict]:
        return self.states.get(lap, {}).get("order", [])

    def track_status(self, lap: int) -> str:
        return self.states.get(lap, {}).get("track_status", "GREEN")

    def events_at(self, lap: int, kind: str | None = None) -> list[dict]:
        return [e for e in self.events.get(lap, []) if kind is None or e["event"] == kind]

    def plan_at(self, lap: int) -> dict | None:
        """The last plan committed at or before `lap`."""
        for n in sorted((n for n in self.events if n <= lap), reverse=True):
            plans = self.events_at(n, "plan")
            if plans:
                return plans[-1]
        return None

    def decision_laps(self, action: str = "box") -> list[int]:
        return sorted(n for n in self.events for e in self.events_at(n, "decision") if e.get("action") == action)

    def ego_row(self, lap: int) -> dict | None:
        return next((d for d in self.order(lap) if d["driver"] == self.ego), None)

    def stints(self, driver: str | None = None) -> list[tuple[int, int, str]]:
        """[(first_lap, last_lap, compound)] for a driver (default the ego), from the logged race order.
        A new stint starts when the driver's stop count goes up or their compound changes."""
        driver = driver or self.ego
        out: list[list] = []
        last_stops = None
        for lap in self.laps:
            row = next((d for d in self.order(lap) if d["driver"] == driver), None)
            if row is None or row.get("retired"):
                continue
            comp, stops = row.get("compound") or "UNKNOWN", row.get("pit_stops", 0)
            if out and comp == out[-1][2] and stops == last_stops:
                out[-1][1] = lap
            else:
                out.append([lap, lap, comp])
            last_stops = stops
        return [tuple(s) for s in out]

    def pit_laps(self, driver: str | None = None) -> list[int]:
        """In-laps: the lap before each new stint (the ego's from the result when the run finished)."""
        if (driver is None or driver == self.ego) and self.info.result:
            return list(self.info.result.get("stops", []))
        return [first - 1 for first, _, _ in self.stints(driver)[1:]]

    def gaps(self) -> list[dict]:
        """Per lap: position, gap to leader, gap to the car ahead (s, positive) and behind, track status."""
        out = []
        for lap in self.laps:
            order = [d for d in self.order(lap) if not d.get("retired") and d.get("gap_to_leader") is not None]
            order.sort(key=lambda d: d["position"])
            i = next((k for k, d in enumerate(order) if d["driver"] == self.ego), None)
            if i is None:
                continue
            me = order[i]
            out.append(dict(
                lap=lap, position=me["position"], gap_to_leader=me["gap_to_leader"],
                ahead=order[i - 1]["driver"] if i > 0 else None,
                gap_ahead=round(me["gap_to_leader"] - order[i - 1]["gap_to_leader"], 3) if i > 0 else None,
                behind=order[i + 1]["driver"] if i + 1 < len(order) else None,
                gap_behind=round(order[i + 1]["gap_to_leader"] - me["gap_to_leader"], 3) if i + 1 < len(order) else None,
                track_status=self.track_status(lap)))
        return out

    def tokens(self) -> dict[str, int]:
        msgs = [e for evs in self.events.values() for e in evs if e["event"] == "agent_msg"]
        return {"calls": len(msgs),
                "tokens_in": sum(e.get("tokens_in") or 0 for e in msgs),
                "tokens_out": sum(e.get("tokens_out") or 0 for e in msgs)}


def load_run(path: Path | str) -> Run:
    path = Path(path)
    events = _read(path)
    race_id = next((e.get("race_id") for e in events), None)
    parsed = parse_run_id(path.stem, race_id) or (race_id or "?", "???", path.stem, 0)
    result = next((e["result"] for e in reversed(events) if e.get("final") and "result" in e), None)
    run = Run(RunInfo(path, path.stem, *parsed, result), {})
    for e in events:
        lap = int(e.get("lap", 0))
        if e.get("event") == "lap_state" and "order" in e:
            run.states[lap] = e
        elif e.get("event") in AGENT_EVENTS:
            run.events.setdefault(lap, []).append(e)
    return run
