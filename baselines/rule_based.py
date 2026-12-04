"""Rule-based baseline: the simple pit-wall rules a human might write down. No LLM.

Checked in this order at the end of every lap (box = next lap is the in-lap):
1. Never box in the last NO_STOP_LAPS laps, except to meet the two-compound rule.
2. Two-compound rule: on one compound with MANDATORY_BY laps left, box.
3. Cheap stop: SC or VSC out, tyres at least CHEAP_MIN_AGE laps old and at least
   CHEAP_MIN_LEFT laps left, box.
4. Tyre life: box when tyres reach their life for this race (a share of race distance:
   soft 30%, medium 45%, hard 60%).
Next tyres: from the compounds the field has run this race (teams know their allocation;
the snapshot shows what's used), leaving out our only compound so far when the race must
still use a second one: the softest whose life covers the laps left, else the hardest.
"""

from __future__ import annotations

from data.schema import Compound, LapSnapshot, TrackStatus
from eval.decision import Decision

ORDER = [Compound.SOFT, Compound.MEDIUM, Compound.HARD]
LIFE_SHARE = {Compound.SOFT: 0.30, Compound.MEDIUM: 0.45, Compound.HARD: 0.60}
NO_STOP_LAPS = 3
MANDATORY_BY = 5
CHEAP_MIN_AGE = 8
CHEAP_MIN_LEFT = 8


class RuleBased:
    name = "rule_based"

    def decide(self, snap: LapSnapshot) -> Decision:
        me = snap.ego
        left = snap.laps_remaining                 # laps still to run, including the in-lap
        one_compound = len(set(me.compounds_used) & set(ORDER)) < 2
        life = {c: LIFE_SHARE[c] * snap.total_laps for c in ORDER}

        if one_compound and left <= MANDATORY_BY:
            return self._box(snap, left, "two-compound rule: must change compound before the flag")
        if left <= NO_STOP_LAPS:
            return Decision(reason="too close to the flag to stop")
        if snap.track_status in (TrackStatus.SC, TrackStatus.VSC) and me.tyre_age >= CHEAP_MIN_AGE \
                and left >= CHEAP_MIN_LEFT:
            return self._box(snap, left, f"{snap.track_status.value}: cheap stop on {me.tyre_age}-lap-old tyres")
        if me.compound in life and me.tyre_age >= life[me.compound]:
            return self._box(snap, left, f"{me.compound.value} at {me.tyre_age} laps, life {life[me.compound]:.0f}")
        return Decision(reason="tyres within life")

    def _box(self, snap: LapSnapshot, left: int, why: str) -> Decision:
        me = snap.ego
        on_new = left - 1                          # the in-lap is still on the old set
        used = set(me.compounds_used) & set(ORDER)
        # Only compounds someone has run this race (in ORDER, so ties don't depend on set order),
        # and not the only one we've used if that would break the two-compound rule.
        options = [c for c in ORDER if any(r.compound == c for r in snap.history)] or [me.compound]
        if len(used) < 2 and len(options) > 1:
            options = [c for c in options if c not in used] or options
        lasts = [c for c in options if LIFE_SHARE[c] * snap.total_laps >= on_new]
        want = lasts[0] if lasts else options[-1]  # softest that lasts, else the hardest there is
        return Decision(box=True, compound=want.value, reason=f"{why}; fit {want.value} for {on_new} laps")
