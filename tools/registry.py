"""Tools as the LLM sees them, and the single entry point that runs them.

TOOL_SPECS describes each tool in the OpenAI function-calling format. The LLM
picks a tool and arguments; run_tool executes it against the snapshot the
caller supplies and logs a tool_call event. The LLM never chooses the lap or
the snapshot, so it can't ask for data past the current lap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from data.schema import LapSnapshot
from tools.jsonl_log import DEFAULT_LOG_DIR, log_event
from tools.analysis import pit_loss_seen, rival_summary, stint_pace
from tools.library import Library
from tools.sandbox import run_python
from tools.query import get_race_control, query_laps
from tools.strategy import plan_search, simulate

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "query_laps",
            "description": (
                "Completed laps so far: lap time, position, tyre compound, tyre age, stint, "
                "pit in/out and track status. Filter with driver and last_n to keep results small."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "driver": {"type": "string", "description": "Three-letter driver code, e.g. VER. Omit for all drivers."},
                    "last_n": {"type": "integer", "minimum": 1, "description": "Only the last n completed laps."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_race_control",
            "description": "Race control messages so far: flags, safety car, DRS.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

TOOL_SPECS += [
    {
        "type": "function",
        "function": {
            "name": "stint_pace",
            "description": (
                "Tyre wear on a driver's current stint from clean-air laps so far: seconds lost per lap of tyre "
                "age (fuel-corrected), its standard error and confidence, lap-time noise, and whether the "
                "recent clean-air laps fall off the trend of the laps before them (a cliff; null if too few to tell). Recent laps "
                "slowed by something other than the tyres (dirty air behind a car, a battle, blue flags, a "
                "yellow, a lap deleted for track limits) are listed with the reason."
            ),
            "parameters": {
                "type": "object",
                "properties": {"driver": {"type": "string", "description": "Three-letter code. Omit for us."}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rival_summary",
            "description": (
                "Cars within a few places of us: gap to us (negative = ahead), tyres, tyre age, stops, recent "
                "pace vs ours (negative = faster), and how far past this race's typical stint length they are."
            ),
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "integer", "minimum": 1, "maximum": 10,
                                          "description": "Places either side (default 4)."}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pit_loss_seen",
            "description": "Median time green-flag pit stops have cost in this race so far.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

TOOL_SPECS += [
    {
        "type": "function",
        "function": {
            "name": "simulate",
            "description": (
                "Predict our race from now to the flag for a plan of remaining stops, using a lap-time model "
                "fitted on this race's laps so far (pace per driver, compound offset, tyre wear, fuel, pit loss). "
                "Returns our predicted time to the flag, whether the two-compound rule is met, our predicted "
                "position, and the predicted gap at the flag to nearby cars (negative = they finish ahead) "
                "under stated assumptions about their stops, and after_first_stop: who we'd rejoin behind and "
                "whether we'd likely be stuck there. Compare plans by calling it once per plan. "
                "Ignores later traffic, rivals reacting to us and future safety cars."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "stops": {
                        "type": "array",
                        "description": "Our remaining stops; empty for no more stops.",
                        "items": {"type": "object", "properties": {
                            "lap": {"type": "integer", "description": "In-lap: we box at the end of it."},
                            "compound": {"type": "string", "enum": ["SOFT", "MEDIUM", "HARD"]}},
                            "required": ["lap", "compound"]},
                    },
                    "rival_assumptions": {
                        "type": "object",
                        "description": ('Optional: a rival\'s remaining in-laps, e.g. {"VER": [25]}. Rivals not '
                                        "given are assumed to stop once if they still need a second compound."),
                        "additionalProperties": {"type": "array", "items": {"type": "integer"}},
                    },
                },
                "required": ["stops"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_SPECS += [
    {
        "type": "function",
        "function": {
            "name": "plan_search",
            "description": (
                "Search every legal plan with up to two more stops in the same lap-time model as simulate, and "
                "return the fastest plan for each tyre sequence, fastest first, with how much slower each is than "
                "the best. Knows that a stop under a safety car or VSC is cheaper and under a red flag is free, and "
                "includes a tyre cliff stint_pace sees in clean air (its extra loss on every lap still run on "
                "these tyres), so it says whether stopping for the cliff beats riding it out. Each plan's "
                "after_first_stop says who we'd rejoin behind and whether we'd likely be stuck there (within "
                "1.5 s of a car on our lap we're not fast enough to pass, by passing_here: how hard passing has "
                "been in this race); stuck_now says if we're stuck behind a car now and what it costs per lap. "
                "Until two green-flag stops have been seen the stop cost is assumed (stop_cost_measured says by how "
                "much it could be off), and too_close_to_call names a plan with fewer stops when the fastest beats "
                "it by less than that error. "
                "Doesn't model rivals, undercuts, later traffic or future safety cars: check those with simulate."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

CODE_TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run Python on the race so far in a sandbox (no network, no files, 10 s). Preloaded: pd, np, "
                "laps (every completed lap: driver, lap, lap_time, position, compound, tyre_age, stint, pit_in, "
                "pit_out, track_status, is_accurate), drivers (current standings, gaps, tyres), race_control, weather (per-lap air/track temp °C, humidity, rainfall; may be empty), "
                "ego, lap, total_laps, and every library function (see list_functions). Set `result = ...` to "
                "return a value; printed output comes back too."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python source to run."}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_functions",
            "description": "Functions in the shared library (preloaded in run_python): signature, what it does, who wrote it.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_function",
            "description": (
                "Add a function you wrote to the shared library so every agent can call it in run_python on later "
                "laps. Must be exactly one function with a docstring, taking data as arguments (e.g. laps)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "code": {"type": "string"}},
                "required": ["name", "code"],
                "additionalProperties": False,
            },
        },
    },
]
TOOL_SPECS += CODE_TOOL_SPECS
CODE_TOOLS = [t["function"]["name"] for t in CODE_TOOL_SPECS]
LIBRARY_TOOLS = {"run_python", "list_functions", "save_function"}

_TOOLS: dict[str, Callable[..., Any]] = {
    "query_laps": query_laps, "get_race_control": get_race_control,
    "stint_pace": stint_pace, "rival_summary": rival_summary, "pit_loss_seen": pit_loss_seen,
    "simulate": simulate, "plan_search": plan_search,
}
ANALYSIS_TOOLS = sorted(_TOOLS)       # everything except run_python and the library


def run_tool(
    name: str,
    args: dict,
    snap: LapSnapshot,
    *,
    agent: str,
    run_id: str | None = None,
    log_dir: Path | str = DEFAULT_LOG_DIR,
    library: Library | None = None,
    allowed: set[str] | None = None,
) -> Any:
    """Run one tool call and log it. Errors come back as {"error": ...} so the LLM can retry;
    no tool error ends a run. library: the run's shared function library (code tools only).
    allowed: the tools this agent was given; anything else is refused (and logged)."""
    lib = library or Library()
    fn = _TOOLS.get(name)
    if name in LIBRARY_TOOLS:
        fn = {"run_python": lambda snap, code: run_python(snap, code, library=lib.functions()),
              "list_functions": lambda snap: lib.listing(),
              "save_function": lambda snap, name, code: lib.save(name, code, snap)}[name]
    if allowed is not None and name not in allowed:
        result: Any = {"error": f"{name!r} isn't one of your tools; yours: {sorted(allowed)}"}
    elif fn is None:
        result = {"error": f"unknown tool {name!r}; available: {sorted(set(_TOOLS) | LIBRARY_TOOLS)}"}
    else:
        try:
            result = fn(snap, **args)
        except Exception as e:  # noqa: BLE001  bad arguments, unknown driver, no sandbox...: tell the LLM
            result = {"error": f"{type(e).__name__}: {e}"}

    log_event(snap.race_id, snap.lap, "tool_call", run_id=run_id, log_dir=log_dir,
              agent=agent, tool=name, args=args, result=result)
    return result
