"""Turn replay logs into the data the replay page (viz/viewer.html) draws, in plain English.

No Streamlit here, so it's testable. Like the rest of viz/, it only reads logs.

    data = page_data(run, ref)        # run: the one to explain; ref: what to compare it with (or None)
    html = render_page(data)          # viewer.html with the data filled in
"""

from __future__ import annotations

import json
from pathlib import Path

from viz.logs import Run

TEMPLATE = Path(__file__).with_name("viewer.html")

SYSTEMS = {                      # system -> (name, one-line description)
    "multi_agent": ("AI pit wall", "four AI agents: tyre expert, rival watcher, strategist and race engineer"),
    "single_agent": ("Single AI", "one AI agent that makes every call on its own"),
    "rule_based": ("Simple rules", "fixed rules of thumb, no AI"),
    "optimiser": ("Optimiser", "searches every stop plan in the simulator, no AI"),
    "real": ("Real team", "what the real team did in the race"),
}
AI_SYSTEMS = ("multi_agent", "single_agent")
TOOLS = {"stint_pace": "tyre wear", "rival_summary": "the cars nearby", "simulate": "race simulations",
         "pit_loss_seen": "time lost in the pits", "query_laps": "lap times", "get_race_control": "race control",
         "run_python": "its own analysis code"}
ROLES = {"Telemetry Analyst": "tyre expert", "Rival Modeler": "watches rivals", "Strategist": "plans the stops",
         "Race Engineer": "makes the call", "Single Agent": "makes every call"}
TYRES = {"SOFT": "Soft", "MEDIUM": "Medium", "HARD": "Hard", "INTERMEDIATE": "Intermediate", "WET": "Wet"}


def _base(system: str) -> str:
    return next((k for k in SYSTEMS if system == k or system.startswith(k + "_")), system)


def system_name(system: str) -> str:
    base = _base(system)
    name = SYSTEMS.get(base, (system.replace("_", " ").title(), ""))[0]
    extra = system[len(base) + 1:] if system != base else ""
    return name + (f" ({extra.replace('_', ' ')})" if extra else "")


def system_about(system: str) -> str:
    return SYSTEMS.get(_base(system), ("", ""))[1]


def race_name(race_id: str) -> str:
    year, _, name = race_id.partition("_")
    return f"{name.replace('_', ' ').title()} {year}"


def tyre(comp) -> str:
    return TYRES.get(str(comp or "").upper(), str(comp or "?").title())


def _json_obj(content):
    from agents.briefing import first_json_object
    obj = first_json_object(content) if content else None
    return obj if isinstance(obj, dict) else None


def _join(items: list[str]) -> str:
    items = list(dict.fromkeys(i for i in items if i))
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


def _sentence(s) -> str:
    s = str(s or "").strip()
    return s if not s or s[-1] in ".!?”\"" else s + "."


def plain_message(agent: str, content, tool_calls=None) -> str:
    """One agent reply in plain English. Agents answer in JSON; this keeps what a fan would want to know."""
    obj = _json_obj(content)
    if obj is None:
        if content:
            return str(content).strip()[:700]
        tools = [TOOLS.get(t, t.replace("_", " ")) for t in tool_calls or []]
        return f"Checking {_join(tools)}…" if tools else ""
    summary = obj.get("summary")
    if "wear_s_per_lap" in obj or "laps_left_on_set" in obj:
        bits = []
        if obj.get("wear_s_per_lap") is not None:
            bits.append(f"the tyres are getting about {float(obj['wear_s_per_lap']):.2f} s slower every lap")
        if obj.get("laps_left_on_set") is not None:
            bits.append(f"they have about {obj['laps_left_on_set']} good laps left")
        head = ("So far " + " and ".join(bits) + ".") if bits else ""
        if obj.get("cliff"):
            head += " Warning: they're about to fall off a cliff (lose grip suddenly)."
        if obj.get("confidence"):
            head += f" How sure: {obj['confidence']}."
        return (head + " " + _sentence(summary)).strip()
    if "threats" in obj:
        risky = sorted((t for t in obj.get("threats") or [] if (t.get("p_pit_next_3_laps") or 0) >= 0.3),
                       key=lambda t: -t["p_pit_next_3_laps"])[:2]
        odds = "; ".join(f"{t['driver']} has a {t['p_pit_next_3_laps']:.0%} chance of pitting in the next 3 laps"
                         for t in risky)
        return (_sentence(summary) + (" " + _sentence(odds) if odds else "")).strip()
    if "stops" in obj or "keep_plan" in obj:
        stops = obj.get("stops") or []
        plan = _join([f"pit on lap {s.get('lap')} for {tyre(s.get('compound'))}s" for s in stops]) or "no more stops"
        head = ("Stick with the plan: " if obj.get("keep_plan") else "Proposed plan: ") + plan + "."
        return (head + " " + _sentence(obj.get("reason") or obj.get("belief_change"))).strip()
    if "verdict" in obj:
        if obj["verdict"] == "send_back":
            return f"Not convinced yet, so it sends the plan back with a question: “{obj.get('question', '')}”"
        return f"Agrees with the plan. {_sentence(obj.get('reason'))}".strip()
    if "action" in obj:
        call = f"Pit for {tyre(obj.get('compound'))}s." if obj["action"] == "box" else "Stay out."
        return f"{call} {_sentence(obj.get('reason'))}".strip()
    return _sentence(summary or obj.get("reason") or json.dumps(obj)[:400])


def _trigger(t: str) -> str:
    t = t.strip()
    return {"no plan yet": "The race is starting and there's no plan yet"}.get(t, t[:1].upper() + t[1:])


def _decision_text(run: Run, e: dict, lap: int) -> str:
    reason = str(e.get("reason") or "")
    if e.get("action") == "box":
        head = f"Pit at the end of lap {lap + 1} for {tyre(e.get('compound'))} tyres."
    else:
        head = "Stay out."
    if run.info.system == "real" or not reason:
        return head
    if e.get("action") != "box" and reason.lower().startswith("stay"):
        return _sentence(reason)          # "Stay out this lap and …" already says it
    return f"{head} {_sentence(reason)}"


def _orders(run: Run) -> list[dict]:
    laps, prev = [], {}
    for lap in run.laps:
        rows = sorted(run.order(lap), key=lambda d: (d.get("retired", False), d.get("position") or 99))
        out, ahead_gap = [], None
        for d in rows:
            gl = d.get("gap_to_leader")
            gap = None if d.get("retired") or gl is None or ahead_gap is None else round(gl - ahead_gap, 1)
            stops = d.get("pit_stops") or 0
            out.append({"p": d.get("position"), "d": d["driver"], "gap": gap, "lead": gl is not None and gl == 0,
                        "c": str(d.get("compound") or "UNKNOWN").upper(), "age": d.get("tyre_age"), "st": stops,
                        "pit": stops > prev.get(d["driver"], stops), "out": bool(d.get("retired"))})
            prev[d["driver"]] = stops
            if not d.get("retired") and gl is not None:
                ahead_gap = gl
        laps.append({"lap": lap, "status": run.track_status(lap), "order": out})
    return laps


def _events(run: Run) -> dict:
    ai = _base(run.info.system) in AI_SYSTEMS
    out = {}
    for lap in run.laps:
        evs = run.events_at(lap)
        if not evs:
            continue
        item: dict = {}
        routes = [e for e in evs if e["event"] == "route"]
        if routes:
            item["triggers"] = [_trigger(t) for t in routes[-1].get("triggers") or []]
            item["agents"] = list(routes[-1].get("agents") or [])
        msgs = []
        for e in evs:
            if e["event"] == "agent_msg":
                text = plain_message(e.get("agent", ""), e.get("content"), e.get("tool_calls"))
                if text and (e.get("content") or not msgs or msgs[-1]["who"] != e.get("agent")):
                    msgs.append({"who": e.get("agent", "?"), "round": e.get("negotiation_round") or 1, "text": text,
                                 "checking": not e.get("content")})
            elif e["event"] == "error":
                msgs.append({"who": e.get("agent", "?"), "round": 1, "text": f"Something went wrong: {e.get('error')}",
                             "checking": False})
        # A "Checking …" line followed by that agent's answer is noise: keep the answer.
        item["msgs"] = [m for i, m in enumerate(msgs)
                        if not (m["checking"] and any(n["who"] == m["who"] and not n["checking"] for n in msgs[i + 1:]))]
        dec = next((e for e in reversed(evs) if e["event"] == "decision"), None)
        if dec:
            item["call"] = {"box": dec.get("action") == "box", "tyre": tyre(dec.get("compound")),
                            "text": _decision_text(run, dec, lap)}
        if ai or item.get("call", {}).get("box"):
            out[lap] = item
    return out


def _plans(run: Run) -> list[dict]:
    out = []
    for lap in sorted(run.events):
        for p in run.events_at(lap, "plan"):
            out.append({"lap": lap, "revised": bool(p.get("revised")),
                        "stops": [{"lap": s.get("lap"), "tyre": tyre(s.get("compound")),
                                   "c": str(s.get("compound") or "").upper()} for s in p.get("plan_a") or []],
                        "cont": [str(c) for c in p.get("contingencies") or []], "reason": str(p.get("reason") or "")})
    return out


def _calls(run: Run) -> dict:
    n, out = 0, {}
    for lap in run.laps:
        n += len(run.events_at(lap, "agent_msg"))
        out[lap] = n
    return out


def run_data(run: Run, key: str) -> dict:
    r = run.info.result or {}
    drivers = list(dict.fromkeys(d["driver"] for lap in run.laps for d in run.order(lap)))
    return {
        "key": key, "system": run.info.system, "name": system_name(run.info.system),
        "about": system_about(run.info.system), "ai": _base(run.info.system) in AI_SYSTEMS,
        "seed": run.info.seed,
        "result": {"pos": r.get("position"), "time": r.get("race_time"), "laps": r.get("laps"),
                   "stops": list(r.get("stops") or run.pit_laps()), "retired": r.get("retired_on_lap"),
                   "last_pos": (run.ego_row(max(run.laps)) or {}).get("position")},
        "laps": _orders(run),
        "gaps": [{"lap": g["lap"], "ahead": g["gap_ahead"], "behind": g["gap_behind"], "a": g["ahead"],
                  "b": g["behind"], "pos": g["position"]} for g in run.gaps()],
        "stints": {d: [[f, l, c] for f, l, c in run.stints(d)] for d in drivers},
        "events": _events(run), "plans": _plans(run), "calls": _calls(run),
    }


def story(a: dict, b: dict | None, driver: str) -> str:
    """The run in one or two sentences, for someone who doesn't follow F1 strategy."""
    ra = a["result"]
    if ra.get("retired"):
        n = len(ra["stops"])
        return (f"In the real race {driver} retired on lap {ra['retired']}, so the replay stops there. Up to then, "
                f"with {a['name']} making the pit calls, {driver} was running P{ra['last_pos']} after "
                f"{n} stop{'s' if n != 1 else ''}" + (f" (lap{'s' if n > 1 else ''} {_join([str(s) for s in ra['stops']])})"
                                                     if n else "") + ".")
    if not ra.get("pos"):
        return "This run didn't finish, so there's no result to show."
    stops = lambda r: (f"{len(r['stops'])} stop{'s' if len(r['stops']) != 1 else ''}"
                       + (f" (lap{'s' if len(r['stops']) > 1 else ''} {_join([str(s) for s in r['stops']])})"
                          if r["stops"] else ""))
    first = f"With {a['name']} making the pit calls, {driver} finished P{ra['pos']} with {stops(ra)}."
    if not b or not b["result"].get("pos"):
        return first
    rb = b["result"]
    dp = rb["pos"] - ra["pos"]
    place = ("the same place as" if dp == 0 else f"{abs(dp)} place{'s' if abs(dp) > 1 else ''} "
             + ("ahead of" if dp > 0 else "behind"))
    timing = ""
    if ra.get("time") and rb.get("time") and ra.get("laps") == rb.get("laps"):
        dt = rb["time"] - ra["time"]
        timing = " and finished at the same time" if abs(dt) < 0.05 else \
            f", {abs(dt):.1f} s {'faster' if dt > 0 else 'slower'} over the race"
    return f"{first} That's {place} the {b['name'].lower()}{timing}. The {b['name'].lower()} made {stops(rb)}."


def page_data(run: Run, ref: Run | None) -> dict:
    a = run_data(run, "a")
    b = run_data(ref, "b") if ref else None
    total = (run.info.result or {}).get("total_laps") or max(run.laps)
    return {"race": race_name(run.info.race_id), "driver": run.ego, "total": total,
            "a": a, "b": b, "story": story(a, b, run.ego), "roles": ROLES}


def render_page(data: dict) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("/*DATA*/null", payload)
