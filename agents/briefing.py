"""Short text summaries of a LapSnapshot for agent prompts, and parsing their pit calls.

The briefing saves a tool call every lap just to learn where we are; tools stay
available for anything deeper. Built only from the snapshot, so no lookahead.
"""

from __future__ import annotations

import json

from data.schema import Compound, LapSnapshot
from eval.decision import Decision

DRY = [Compound.SOFT, Compound.MEDIUM, Compound.HARD]
NEARBY = 3   # cars either side of the ego shown in the briefing


def _gap(x: float | None) -> str:
    return "-" if x is None else f"{x:.1f}s"


def briefing(snap: LapSnapshot) -> str:
    me = snap.ego
    mine = snap.laps_for(me.driver)
    recent = [r.lap_time for r in mine[-4:] if r.lap_time is not None and r.is_accurate]
    trend = ", ".join(f"{t:.1f}" for t in recent) or "none clean"
    used = ", ".join(c.value for c in me.compounds_used)
    seen = sorted({r.compound.value for r in snap.history if r.compound in DRY})

    lines = [
        f"Lap {snap.lap}/{snap.total_laps} ({snap.laps_remaining} to go). Track: {snap.track_status.value}.",
        f"We are {me.driver}, P{me.position}, on {me.compound.value} aged {me.tyre_age} laps "
        f"(stint {me.stint}, {me.pit_stops} stops, compounds used: {used}).",
        f"Gap ahead {_gap(me.gap_ahead)}, behind {_gap(me.gap_behind)}, to leader {_gap(me.gap_to_leader)}.",
        f"Our last clean lap times: {trend}.",
        f"Compounds run in this race so far: {', '.join(seen)}.",
        "Nearby cars (position, driver, tyres, age, stops, gap to leader):",
    ]
    running = [d for d in snap.drivers if not d.retired and d.position is not None]
    i = next(k for k, d in enumerate(running) if d.driver == me.driver)
    for d in running[max(0, i - NEARBY): i + NEARBY + 1]:
        mark = "  <- us" if d.driver == me.driver else ""
        lines.append(f"  P{d.position} {d.driver} {d.compound.value} {d.tyre_age}L {d.pit_stops} stops "
                     f"{_gap(d.gap_to_leader)}{mark}")
    if snap.weather:
        lines.append(weather_line(snap))
    msgs = [m for m in snap.race_control if m.lap >= snap.lap - 2]
    if msgs:
        lines.append("Recent race control: " + " | ".join(f"L{m.lap} {m.message}" for m in msgs[-4:]))
    return "\n".join(lines)


def weather_line(snap: LapSnapshot, window: int = 10) -> str:
    """Track and air temperature now, the trend over the last `window` laps, and rain."""
    now = snap.weather[-1]
    then = next((w for w in snap.weather if w.lap >= now.lap - window and w.track_temp is not None), None)
    track = "track ?" if now.track_temp is None else f"track {now.track_temp:.0f} °C"
    if then is not None and now.track_temp is not None and then.lap < now.lap:
        d = now.track_temp - then.track_temp
        track += (f" ({'up' if d > 0 else 'down'} {abs(d):.1f} °C since lap {then.lap})" if abs(d) >= 1
                  else f" (steady since lap {then.lap})")
    air = "" if now.air_temp is None else f", air {now.air_temp:.0f} °C"
    rain = "raining" if now.rainfall else "dry"
    return f"Weather: {track}{air}, {rain}."


DECISION_FORMAT = (
    'Reply with only a JSON object: {"action": "box" or "stay", "compound": "SOFT"|"MEDIUM"|"HARD" '
    '(only when boxing), "reason": "one short sentence"}. "box" means pit at the end of the next lap.'
)


def first_json_object(text: str, want: str | None = None) -> dict | None:
    """The first JSON object in the text (with key `want`, if given). Tries each `{` in turn, so
    stray braces before it ("tyres are {14} laps old") don't hide the real reply."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (want is None or want in obj):
            return obj
    return None


def parse_decision(text: str | None, snap: LapSnapshot) -> Decision:
    """Turn an LLM reply into a Decision. Anything unusable means stay out, with the reason saying why."""
    if not text:
        return Decision(reason="no reply: staying out")
    data = first_json_object(text, "action") or first_json_object(text)
    if not isinstance(data, dict):
        return Decision(reason=f"unparseable reply, staying out: {text[:120]!r}")
    action = str(data.get("action", "")).strip().lower()
    reason = str(data.get("reason", ""))[:300]
    if action != "box":
        return Decision(reason=reason or "stay")
    compound = str(data.get("compound", "")).upper()
    allowed = {r.compound.value for r in snap.history if r.compound in DRY}
    if compound not in allowed:
        return Decision(reason=f"asked to box for {compound or 'no compound'}, not available "
                               f"({sorted(allowed)}): staying out")
    return Decision(box=True, compound=compound, reason=reason)
