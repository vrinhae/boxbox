"""Multi-agent system: a Race Engineer coordinating three specialists around a committed plan.

Each lap (box = next lap is the in-lap):
1. Code checks for triggers (safety car, a nearby rival pitting, a planned stop
   coming up, a pace drop, a car moving into undercut range, a check-in every
   HEARTBEAT laps, a plan that has gone out of date). No trigger: follow Plan A with
   no LLM call at all. That's event-driven routing; routing="fixed" consults
   every agent every lap instead (the ablation).
2. Route: the Race Engineer calls only the specialists those triggers need:
   - Telemetry Analyst: tyre wear on our set, confidence, cliff (tools: stint_pace, query_laps)
   - Rival Modeler: chance each nearby car pits soon, undercut/overcut threats
     (tools: rival_summary, query_laps, get_race_control)
3. Strategist: keeps Plan A (planned stops) plus contingencies and may change it
   only by naming the belief that changed; otherwise the plan stands (tools:
   pit_loss_seen, stint_pace, rival_summary).
4. Race Engineer reviews the proposal: accept, or send it back with a question
   (at most MAX_SEND_BACK times), then makes the final call. It runs no tools or code.

Logs: route (triggers, agents), agent_msg (with negotiation round), tool_call, plan
(whenever Plan A is set or revised), decision (from the replay loop).
"""

from __future__ import annotations

import shutil

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from agents.ask import ask
from agents.briefing import DRY, briefing
from data.schema import LapSnapshot, TrackStatus
from eval.decision import Decision
from tools.jsonl_log import log_event
from tools.analysis import lap_flags

HEARTBEAT = 5          # laps between routine check-ins
STOP_WARNING = 2       # laps before a planned stop to confirm it
PACE_DROP_S = 0.7      # last clean lap this much slower than our recent median
UNDERCUT_GAP_S = 1.5   # a car this close ahead or behind is in undercut range...
UNDERCUT_CLEAR_S = 2.5  # ...and it only counts as news if the gap was above this before (gaps wobble)
UNDERCUT_COOLDOWN = 5   # laps before another undercut-range alert on the same side (passing traffic)
MAX_SEND_BACK = 2
EARLY_STOP_SHARE = 0.15  # a green-flag stop before this share of the race needs damage, a cliff or SC/VSC
NEUTRAL = (TrackStatus.SC, TrackStatus.VSC, TrackStatus.RED)

JSON_ONLY = "Reply with only a JSON object, no other text."

TELEMETRY = (
    "You are the Telemetry Analyst on an F1 pit wall. Estimate how fast our tyres are wearing, how "
    "sure you are, and whether they are falling off a cliff. <<TOOLS>> "
    "Be honest about confidence: few laps or noisy times mean low confidence. "
    "stint_pace lists recent laps slowed by something other than the tyres (dirty air, a battle, blue "
    "flags, a yellow) and checks for a cliff on clean-air laps only: those slow laps are not the tyres, "
    "and cliff null means it can't tell yet. A cliff is clean-air pace falling away; "
    "a slow clean-air lap with no listed reason can be the tyres, damage or a mistake, so check whether "
    "the pace comes back before calling it a cliff. If stint_pace can't fit wear yet (too few clean laps), "
    "don't guess the tyre life: say laps_left_on_set null. "
    "If the briefing gives the weather, use it: a hotter track wears tyres faster (softs most), so harder compounds go further; a cooling track lets softs last longer. " + JSON_ONLY +
    ' Format: {"wear_s_per_lap": number, "confidence": "low"|"medium"|"high", "cliff": true|false, '
    '"laps_left_on_set": integer estimate before the set is worth changing, or null if not measurable yet, "summary": "one sentence"}'
)
RIVALS = (
    "You are the Rival Modeler on an F1 pit wall. For the cars near us, estimate the chance each pits "
    "in the next 3 laps and whether it threatens us with an undercut (it pits first and gains on new "
    "tyres) or overcut. <<TOOLS>> " + JSON_ONLY +
    ' Format: {"threats": [{"driver": "XXX", "p_pit_next_3_laps": 0-1, "threat": "undercut"|"overcut"|"none", '
    '"note": "short"}], "summary": "one sentence"}'
)
STRATEGIST = (
    "You are the Strategist on an F1 pit wall. You own Plan A: the remaining planned stops (in-lap "
    "number and tyres to fit) plus contingencies. Most races need one or two stops; a stop costs about "
    "22 s; a dry race must use two different compounds. Plan the fewest stops that meet that rule and get "
    "the tyres to the flag: every extra green-flag stop must win back more than its 22 s in tyre pace, and "
    "stopping before the tyres are worn out only makes the next stint longer. A stop under a safety car or VSC is "
    "cheaper, not free (about 11-13 s): use one to take a stop you'd make anyway, sooner, but don't add a "
    "stop for it on tyres less than about 10 laps old. A red flag stops the race and the teams change tyres "
    "for free: under a red flag, plan a stop for the next lap unless our tyres can already reach the flag "
    "and the two-compound rule is met. Before adding or bringing forward a stop, compare it "
    "with the plan that has one stop fewer. A plan made in the first laps is a guess: when a planned stop "
    "comes up, also compare it with the same stop 3-5 laps later, and move it if the tyres can go further. If the briefing gives the weather, use it: a hotter track wears tyres faster (softs most), so harder compounds go further; a cooling track lets softs last longer. <<TOOLS>> "
    "Plans are committed: keep the current plan unless a belief has changed (tyres wearing faster or "
    "slower than planned, a safety car making a stop cheap, a rival threat), and name that belief. "
    "A stop's lap is its in-lap: to box at the end of the next lap, plan a stop on lap current+1. " + JSON_ONLY +
    ' Format: {"keep_plan": true|false, "belief_change": "what changed, empty if keeping", '
    '"stops": [{"lap": integer, "compound": "SOFT"|"MEDIUM"|"HARD"}], "contingencies": ["if X then Y"], '
    '"reason": "one sentence"}'
)
ENGINEER = (
    "You are the Race Engineer, in charge of the pit wall. The Strategist proposes Plan A; you check it "
    "against the specialists' reports and make the final call for this lap. If something doesn't add up, "
    "send it back with one specific question (you can do this at most twice). Box means pit at the end "
    "of the next lap. A low-confidence or unmeasured estimate (a tyre life guessed before there are clean laps) "
    "is not a reason to move plan_search's stop timing. A stop under a safety car or VSC is cheaper, not free (about 11-13 s): don't box for "
    "one on tyres less than about 10 laps old unless they're damaged or the plan needs that stop. If plan_search says 'too_close_to_call', the stop cost is only assumed and the extra stop's gain is within its error: take the plan with fewer stops, under a safety car or VSC too. Under a red flag a tyre change is free: box unless our tyres already reach the flag "
    "and the two-compound rule is met. A tyre cliff is a reason to look again, not to box: near the "
    "flag or on a small loss it's faster to ride it out. plan_search already includes the cliff's loss, so "
    "box for one only if the Strategist's plan, checked against plan_search, has the stop. " + JSON_ONLY +
    ' Format: {"verdict": "accept"|"send_back", "question": "only when sending back", '
    '"action": "box"|"stay", "compound": "SOFT"|"MEDIUM"|"HARD" (only when boxing), "reason": "one sentence"}'
)


# Tools per role. "tools" mode: ready-made analysis tools. "code" mode (ablation): the agents write
# their own analysis with run_python and share functions through the library instead.
ROLE_TOOLS = {
    "tools": {
        "Telemetry Analyst": (["stint_pace", "query_laps"], "Use stint_pace (and query_laps if needed)."),
        "Rival Modeler": (["rival_summary", "query_laps", "get_race_control"],
                          "Use rival_summary (and query_laps, get_race_control if needed)."),
        "Strategist": (["plan_search", "simulate", "pit_loss_seen", "stint_pace", "rival_summary"],
                       "Start with plan_search: it searches every legal plan with up to two stops. Take its "
                       "fastest plan unless something it doesn't model (a rival's undercut threat, cars about to "
                       "pit, traffic) is worth more than the time difference; check that with simulate and say "
                       "why. Its times have errors of several seconds: once the two-compound rule is met, add or "
                       "keep a green-flag stop only if plan_search shows it at least 10 s faster than the plan "
                       "with one stop fewer, or the tyres can't reach the flag. Check each plan's after_first_stop: "
                       "rejoining stuck behind a car we can't pass costs time every lap until we get by, and moving "
                       "the stop a lap or two (or another compound) can avoid it. Until this race has shown two green-flag stops, the stop cost is assumed (stop_cost_measured says by how much it could be off): if plan_search says too_close_to_call, take the plan with fewer stops, under a safety car or VSC too. If stuck_now says we're losing time "
                       "behind a car, a stop into clean air pays only if that loss times the laps left is more than "
                       "plan_search's extra time for the stop (being stuck often ends on its own). pit_loss_seen, stint_pace and "
                       "rival_summary are there too."),
    },
    "code": {
        "Telemetry Analyst": (["run_python", "list_functions", "save_function", "query_laps"], ""),
        "Rival Modeler": (["run_python", "list_functions", "save_function", "query_laps", "get_race_control"], ""),
        "Strategist": (["plan_search", "simulate", "run_python", "list_functions", "save_function"],
                       "Use simulate to compare candidate plans before committing."),
    },
}
CODE_HINT = ("Analyse the data by writing Python with run_python. Check list_functions first and reuse "
             "library functions; when you write something other agents could reuse, save it with save_function.")


def parse_json(text: str | None) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


@dataclass
class Plan:
    stops: list[dict] = field(default_factory=list)       # [{"lap": in-lap, "compound": "HARD"}]
    contingencies: list[str] = field(default_factory=list)
    made_on_lap: int = 0
    reason: str = ""

    def due(self, lap: int) -> dict | None:
        """The stop whose in-lap is the next lap, i.e. box now."""
        return next((s for s in self.stops if s["lap"] == lap + 1), None)

    def text(self) -> str:
        stops = ", ".join(f"in-lap {s['lap']} -> {s['compound']}" for s in self.stops) or "no more stops"
        cont = "; ".join(self.contingencies) or "none"
        return f"Plan A (set on lap {self.made_on_lap}): {stops}. Contingencies: {cont}."


class MultiAgent:
    def __init__(self, *, client=None, model: str | None = None, routing: str = "event",
                 tools: str = "tools", max_send_back: int = MAX_SEND_BACK, library_dir: Path | str | None = None):
        if routing not in ("event", "fixed"):
            raise ValueError("routing must be 'event' or 'fixed'")
        if tools not in ROLE_TOOLS:
            raise ValueError("tools must be 'tools' or 'code'")
        self.client, self.model, self.routing, self.max_send_back = client, model, routing, max_send_back
        self.tools_mode, self.library_dir = tools, library_dir
        self.name = "multi_agent" + ("_fixed" if routing == "fixed" else "") + ("_code" if tools == "code" else "")
        self.library = None
        self.run_id: str | None = None
        self.log_dir: Path | str = "logs"
        self.plan: Plan | None = None
        self.last_routed = 0
        self.prev: LapSnapshot | None = None
        self.planned_done: set[int] = set()     # in-laps of stops taken because Plan A said so
        self.close: dict[str, str | None] = {"ahead": None, "behind": None}   # car we last alerted on, per side
        self.close_lap: dict[str, int] = {"ahead": -99, "behind": -99}

    def start(self, *, run_id: str, log_dir: Path | str) -> None:
        self.run_id, self.log_dir = run_id, log_dir
        if self.tools_mode == "code":
            from tools.library import Library
            # Fresh library per run (a rerun starts empty, like its log) unless a shared one is
            # given for cross-race memory; the Library hides same-race functions from other runs.
            own = Path(log_dir) / f"{run_id}_library"
            if not self.library_dir:
                shutil.rmtree(own, ignore_errors=True)
            self.library = Library(self.library_dir or own)   # race set on the first lap (decide)

    # ---- each lap ------------------------------------------------------------------
    def decide(self, snap: LapSnapshot) -> Decision:
        if self.library is not None and self.library.race_id is None:
            self.library.race_id = snap.race_id       # hides other runs' functions from this race
        triggers = self._triggers(snap)
        self.prev = snap
        if not triggers:
            due = self.plan.due(snap.lap) if self.plan else None
            if due:
                self._take_stop(snap.lap + 1, planned=True)
                return Decision(box=True, compound=_seen_compound(due["compound"], snap), reason=f"Plan A: planned stop ({self.plan.reason})")
            return Decision(reason="Plan A: no stop due and nothing has changed")

        agents = self._route(triggers)
        self._log("route", snap, triggers=triggers, agents=agents + ["Strategist", "Race Engineer"])
        self.last_routed = snap.lap
        # The specialists don't depend on each other: ask them at the same time.
        jobs = {"Telemetry Analyst": TELEMETRY, "Rival Modeler": RIVALS}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {a: pool.submit(self._specialist, a, jobs[a], snap) for a in agents if a in jobs}
            reports = {a: f.result() for a, f in futures.items()}

        feedback, proposal, verdict = None, None, None
        emergency = self._emergency(snap, triggers, reports)
        for rnd in range(1, self.max_send_back + 2):
            proposal = self._strategist(snap, triggers, reports, feedback, rnd)
            verdict = self._engineer(snap, triggers, reports, proposal, rnd)
            off_plan = (str(verdict.get("action", "")).lower() == "box" and not emergency
                        and not self._boxes_now(snap, proposal))
            if rnd > self.max_send_back or not (verdict.get("verdict") == "send_back" or off_plan):
                break
            if off_plan:   # the Engineer wants a stop the plan doesn't have: the Strategist must revise or answer
                feedback = (f"The Race Engineer wants to box this lap: {verdict.get('reason') or 'no reason given'}. "
                            "Revise Plan A with a stop next lap and the belief change behind it, or explain why not.")
            else:
                feedback = str(verdict.get("question") or "please justify the plan")

        # After a stop Plan A didn't have, or with a planned stop missed, the old plan is void:
        # take the Strategist's new one even without keep_plan:false and a belief change.
        replan = any(t.startswith(("we just made an unplanned stop", "plan out of date")) for t in triggers)
        agreed = self._boxes_now(snap, proposal)    # both the Strategist and Engineer want this stop
        self._adopt(snap, proposal, force=replan)
        return self._final(snap, verdict, emergency, agreed=agreed)

    def _boxes_now(self, snap: LapSnapshot, proposal: dict | None) -> bool:
        """Plan A, or the Strategist's proposal this lap, has a stop at the end of this lap."""
        if self.plan and self.plan.due(snap.lap):
            return True
        return any(s["lap"] == snap.lap + 1 for s in _stops(proposal, snap))

    # ---- routing -------------------------------------------------------------------
    def _triggers(self, snap: LapSnapshot) -> list[str]:
        if self.routing == "fixed":
            return ["fixed routing: every lap"]
        t = []
        me = snap.ego
        if self.plan is None:
            t.append("no plan yet")
        else:
            if any(s["lap"] <= snap.lap for s in self.plan.stops):
                t.append("plan out of date: a planned stop was not taken")
            nxt = min((s["lap"] for s in self.plan.stops), default=None)
            if nxt is not None and nxt - (snap.lap + 1) == STOP_WARNING:
                t.append(f"planned stop in {STOP_WARNING} laps: confirm")
            mine = snap.laps_for(me.driver)
            if mine and mine[-1].pit_out and mine[-1].lap - 1 not in self.planned_done:
                t.append("we just made an unplanned stop: update the plan")
        prev_status = self.prev.track_status if self.prev else TrackStatus.GREEN
        if snap.track_status in NEUTRAL and snap.track_status != prev_status:
            t.append(f"{snap.track_status.value} deployed")
        nearby = self._nearby(snap)
        pitted = [r.driver for r in snap.history if r.lap == snap.lap and r.pit_in and r.driver in nearby]
        if pitted:
            t.append(f"nearby rival pitted: {', '.join(pitted)}")
        t += [x for x in (self._pace_drop(snap),) if x]
        t += self._undercut_range(snap)
        t += [x for x in (self._rule_risk(snap),) if x]
        if not t and snap.lap - self.last_routed >= HEARTBEAT:
            t.append("routine check-in")
        return t

    @staticmethod
    def _pace_drop(snap: LapSnapshot) -> str | None:
        """Our last lap well off our recent pace, with no other reason for it (lap_flags: dirty air,
        a battle, blue flags, a yellow): a slow lap in traffic says nothing new about the tyres."""
        clean = [r.lap_time for r in snap.laps_for(snap.ego_driver) if r.is_accurate and r.lap_time]
        if len(clean) >= 6 and clean[-1] > sorted(clean[-6:-1])[2] + PACE_DROP_S and snap.lap not in lap_flags(snap):
            return f"pace drop: last lap {clean[-1] - sorted(clean[-6:-1])[2]:.1f} s off our recent pace"
        return None

    def _rule_risk(self, snap: LapSnapshot) -> str | None:
        used = {c for c in snap.ego.compounds_used if c in DRY}
        if len(used) < 2 and snap.laps_remaining <= 8 and not (self.plan and self.plan.stops):
            return "two-compound rule not met and no stop planned"
        return None

    def _undercut_range(self, snap: LapSnapshot) -> list[str]:
        """A car newly within UNDERCUT_GAP_S: a different car than last time, or one that had
        dropped back beyond UNDERCUT_CLEAR_S. Gap noise around the threshold doesn't re-trigger."""
        out = []
        running = [d for d in snap.drivers if not d.retired and d.position is not None]
        i = next(k for k, d in enumerate(running) if d.driver == snap.ego_driver)
        me = running[i]
        for side, gap, other in (("ahead", me.gap_ahead, running[i - 1] if i else None),
                                 ("behind", me.gap_behind, running[i + 1] if i + 1 < len(running) else None)):
            if gap is None or other is None:
                continue
            if gap > UNDERCUT_CLEAR_S and self.close[side] == other.driver:
                self.close[side] = None                     # cleared: next time it closes in is news
            elif 0 < gap < UNDERCUT_GAP_S and self.close[side] != other.driver \
                    and snap.lap - self.close_lap[side] >= UNDERCUT_COOLDOWN:
                self.close[side], self.close_lap[side] = other.driver, snap.lap
                out.append(f"car {side} ({other.driver}) now within {UNDERCUT_GAP_S} s (undercut range)")
        return out

    def _route(self, triggers: list[str]) -> list[str]:
        """Which specialists each trigger needs (the Strategist and Race Engineer always take part)."""
        agents = set()
        for tr in triggers:
            if tr.startswith(("no plan", "fixed", "routine", "planned stop", "plan out of date", "we just")):
                agents |= {"Telemetry Analyst", "Rival Modeler"}
            elif tr.startswith(("pace drop",)):
                agents.add("Telemetry Analyst")
            elif tr.startswith(("nearby rival", "car ahead", "car behind", "SC", "VSC", "RED")):
                agents.add("Rival Modeler")
        return sorted(agents)

    def _nearby(self, snap: LapSnapshot, window: int = 3) -> set[str]:
        running = [d.driver for d in snap.drivers if not d.retired and d.position is not None]
        i = running.index(snap.ego_driver)
        return set(running[max(0, i - window): i + window + 1]) - {snap.ego_driver}

    # ---- agents --------------------------------------------------------------------
    def _ask(self, agent: str, role: str, prompt: str, snap: LapSnapshot, rnd: int) -> dict:
        if agent == "Race Engineer":
            tools, hint = [], ""                                  # the Engineer runs no tools or code
        else:
            tools, hint = ROLE_TOOLS[self.tools_mode][agent]
            if self.tools_mode == "code":
                hint = f"{CODE_HINT} {hint}".strip()
        text = ask(prompt, snap, client=self.client, model=self.model, agent=agent, run_id=self.run_id,
                   log_dir=self.log_dir, max_rounds=4 if self.tools_mode == "code" else 3,
                   system=role.replace("<<TOOLS>>", hint), tools=tools,
                   log_fields={"negotiation_round": rnd}, library=self.library)
        data = parse_json(text)
        return data if data is not None else {"error": f"unparseable reply: {(text or '')[:120]}"}

    def _specialist(self, agent: str, role: str, snap: LapSnapshot) -> dict:
        return self._ask(agent, role, briefing(snap) + "\n\nYour report:", snap, 1)

    def _context(self, snap, triggers, reports) -> str:
        parts = [briefing(snap), "", "Why we're talking this lap: " + "; ".join(triggers),
                 self.plan.text() if self.plan else "There is no Plan A yet: make one."]
        for name, rep in reports.items():
            parts.append(f"{name} report: {json.dumps(rep)}")
        return "\n".join(parts)

    def _strategist(self, snap, triggers, reports, feedback, rnd) -> dict:
        prompt = self._context(snap, triggers, reports)
        if feedback:
            prompt += f"\nThe Race Engineer sent your proposal back: {feedback}"
        prompt += f"\n\nCurrent lap is {snap.lap}. Your proposal:"
        return self._ask("Strategist", STRATEGIST, prompt, snap, rnd)

    def _engineer(self, snap, triggers, reports, proposal, rnd) -> dict:
        prompt = self._context(snap, triggers, reports) + f"\nStrategist proposal (round {rnd}): {json.dumps(proposal)}"
        if rnd > self.max_send_back:
            prompt += "\nYou can't send it back again: make the final call."
        prompt += "\n\nYour verdict and call for this lap:"
        return self._ask("Race Engineer", ENGINEER, prompt, snap, rnd)

    # ---- plan and final call -------------------------------------------------------
    def _adopt(self, snap: LapSnapshot, proposal: dict | None, *, force: bool = False) -> None:
        """Take the Strategist's plan if it's new, revised with a stated belief change, or forced
        (the old plan is void after an unplanned or missed stop)."""
        if not isinstance(proposal, dict) or "error" in proposal:
            return
        stops = _stops(proposal, snap)
        new = self.plan is None or force or any(s["lap"] <= snap.lap for s in self.plan.stops)
        revise = proposal.get("keep_plan", True) is False and str(proposal.get("belief_change") or "").strip()
        if not (new or revise):
            return                                               # committed: no stated reason, no change
        old = self.plan
        reason = str(proposal.get("belief_change") or proposal.get("reason") or "")[:200]
        self.plan = Plan(stops, _texts(proposal.get("contingencies")), snap.lap, reason)
        self._log("plan", snap, plan_a=self.plan.stops, contingencies=self.plan.contingencies,
                  reason=self.plan.reason, revised=old is not None)

    def _emergency(self, snap: LapSnapshot, triggers: list[str], reports: dict) -> str | None:
        """A reason the Engineer may box off-plan: anything else has to go through a revised Plan A.
        Checked from the snapshot, not the triggers, so fixed routing gets the same reasons."""
        if snap.track_status in NEUTRAL:
            return f"{snap.track_status.value} out"
        if (reports.get("Telemetry Analyst") or {}).get("cliff") is True:
            return "tyre cliff"
        return self._pace_drop(snap) or self._rule_risk(snap)

    def _final(self, snap: LapSnapshot, verdict: dict | None, emergency: str | None = None, *,
               agreed: bool = False) -> Decision:
        verdict = verdict or {}
        reason = str(verdict.get("reason") or "")[:300]
        allowed = {r.compound.value for r in snap.history if r.compound in DRY}
        due = self.plan.due(snap.lap) if self.plan else None
        early = None if emergency else self._too_early(snap)
        if early and (str(verdict.get("action", "")).lower() == "box" or (due and ("error" in verdict or not verdict))):
            return Decision(reason=f"Box called ({reason or 'Plan A'}), but {early}: staying out")
        if str(verdict.get("action", "")).lower() == "box" and not due and not emergency and not agreed:
            # Plan A has no stop here and nothing forces one, and the Strategist didn't revise
            # it when asked (see decide): a stop costs ~22 s, so stay out.
            return Decision(reason=f"Race Engineer wanted an unplanned stop ({reason or 'no reason'}); Plan A has "
                                   "none and there's no SC/VSC, cliff, pace drop or tyre-rule reason: staying out")
        if str(verdict.get("action", "")).lower() == "box":
            comp = str(verdict.get("compound") or (due or {}).get("compound") or "").upper()
            if comp in {c.value for c in DRY} and comp not in allowed:
                comp = _seen_compound(comp, snap)          # a tyre nobody has run: the sim can't model it
            if comp in allowed:
                planned = bool(due and _seen_compound(due["compound"], snap) == comp)
                self._take_stop(snap.lap + 1, planned=planned)
                return Decision(box=True, compound=comp, reason=reason or "Race Engineer: box")
            return Decision(reason=f"Race Engineer asked to box for {comp or 'no compound'}, not available: staying out")
        if "error" in verdict or not verdict:
            if due:   # engineer unusable: the committed plan still stands
                self._take_stop(snap.lap + 1, planned=True)
                return Decision(box=True, compound=_seen_compound(due["compound"], snap), reason="Plan A (no usable engineer reply)")
        return Decision(reason=reason or "Race Engineer: stay out")

    @staticmethod
    def _too_early(snap: LapSnapshot) -> str | None:
        """A green-flag stop in the first EARLY_STOP_SHARE of the race needs a forcing reason: damage
        (a pace drop), a cliff, an SC/VSC/red flag or the tyre rule, all checked as emergencies.
        Real teams made 5 of 191 green-flag stops that early in our races (a wet start, damage)."""
        status, total = getattr(snap, "track_status", None), getattr(snap, "total_laps", None)
        if status is None or total is None or status in NEUTRAL or snap.lap + 1 >= EARLY_STOP_SHARE * total:
            return None
        return (f"lap {snap.lap + 1} is in the first {EARLY_STOP_SHARE:.0%} of the race and nothing forces a stop "
                "(no damage, cliff or SC/VSC): healthy tyres don't come off this early")

    def _take_stop(self, in_lap: int, *, planned: bool) -> None:
        """Remove the stop from Plan A; an unplanned one makes the next routed lap replan."""
        if planned:
            self.planned_done.add(in_lap)
        if self.plan is not None:
            self.plan.stops = [s for s in self.plan.stops if s["lap"] != in_lap]

    def _log(self, event: str, snap: LapSnapshot, **fields) -> None:
        log_event(snap.race_id, snap.lap, event, run_id=self.run_id, log_dir=self.log_dir, system=self.name, **fields)


def _stops(proposal, snap: LapSnapshot) -> list[dict]:
    """The proposal's stops as [{"lap", "compound"}], future laps and dry compounds only, sorted.
    Tolerates what LLMs send: a single stop as a dict, a bare number, junk entries."""
    raw = (proposal or {}).get("stops") if isinstance(proposal, dict) else None
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out = []
    for s in raw:
        if not isinstance(s, dict):
            continue
        try:
            lap, comp = int(s["lap"]), str(s["compound"]).upper()
        except (KeyError, TypeError, ValueError):
            continue
        if snap.lap < lap < snap.total_laps and comp in {c.value for c in DRY}:
            out.append({"lap": lap, "compound": comp})
    return sorted(out, key=lambda s: s["lap"])


def _seen_compound(comp: str, snap: LapSnapshot) -> str:
    """A dry compound someone has run in this race so far: `comp` if so, else the nearest one
    (SOFT < MEDIUM < HARD; ties go harder). The simulator can't model a tyre nobody ran.
    While we've used only one dry compound, the substitute is never that one: swapping a
    planned HARD for the MEDIUM we're on would break the two-compound rule (Marina Bay 2026)."""
    order = [c.value for c in DRY]
    seen = {r.compound.value for r in snap.history if r.compound in DRY}
    if comp in seen or not seen:
        return comp
    used = {c.value for c in snap.ego.compounds_used if c in DRY}
    if len(used) < 2 and seen - used:
        seen -= used
    return min(seen, key=lambda c: (abs(order.index(c) - order.index(comp)), -order.index(c)))


def _texts(raw) -> list[str]:
    """A list of strings from a list, a single string, or nothing."""
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    return []
