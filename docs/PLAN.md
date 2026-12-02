# PitWall plan

Owners: **Valarie**, **Aidan**. Update this file in the same PR as the work it describes.

## Current week: Week 1

### Aidan: data layer
- [ ] `data/loader.py`: load the first 2026 race (see decisions log) from OpenF1, clean it, save per-lap parquet to `data/races/<race_id>/` (committed; `data/cache/` holds raw downloads and stays gitignored)
- [ ] `data/state.py`: `get_state(race_id, lap, ego_driver) -> LapSnapshot`
- [ ] `tests/test_no_lookahead.py`: snapshot at lap N contains nothing after lap N
- [ ] Notebook: lap time vs tyre age per compound (inputs for the week 2 sim fit)

Done when `get_state("2026_<race>", 20, "VER")` returns a correct snapshot and the test passes.

### Valarie: setup + plumbing
- [x] `pyproject.toml` (Python 3.11+, fastf1, pandas, pyarrow, pytest, LLM SDK + framework), setup steps in README
- [x] `.gitignore` entry for `data/cache/` and `logs/`
- [x] `tools/jsonl_log.py`: JSONL logger (timestamp, race, lap, event type + fields; see Replay viewer)
- [x] `tools/query.py`: `query_laps`, `get_race_control`, built against a hand-made fake `LapSnapshot`
- [x] One LLM call that uses a tool, logged to JSONL (`python -m agents.ask "..."`)

Done when an LLM calls `query_laps` on the fake snapshot and the call appears in the log.

### End of week, together
- [ ] Swap the fake snapshot for `get_state`; LLM answers "what tyres is VER on at lap 20?" from real data

## Interfaces

Shared contract: `data/schema.py` (`LapSnapshot`). Changes to it get their own small PR reviewed by both.

```python
# data/state.py (Aidan)
def get_state(race_id: str, lap: int, ego_driver: str) -> LapSnapshot: ...

# tools/query.py (Valarie): take a snapshot, never touch raw race data or the cache
def query_laps(snap: LapSnapshot, driver: str | None = None, last_n: int | None = None) -> list[dict]: ...
def get_race_control(snap: LapSnapshot) -> list[dict]: ...

# tools/jsonl_log.py (Valarie)
def log_event(race_id: str, lap: int, event: str, *, run_id: str | None = None, **fields) -> None: ...  # writes logs/<run_id>.jsonl; event types: see Replay viewer
def read_events(path) -> list[dict]: ...
```

## Schedule to the deadline (Tue 8 Dec)

Full scope kept (Must, Should, viewer, sandbox, both ablations, optimiser). Issue numbers in brackets.

| Day | Valarie | Aidan |
|---|---|---|
| Wed 2 | Simulator (#26) | `get_state`, sliced by time (#3) |
| Thu 3 | Replay loop + rule-based baseline | Lookahead test (#4); speed/sector columns (#25), then 6–8 more 2026 races (#27) |
| Fri 4 | Single agent → 4 agents: routing, send-back (max 2), committed plan | Eval harness (#28), agent-facing `simulate` tool (#29), optimiser baseline (#30) |
| Sat 5 | `run_python` sandbox + shared function library (#32) | Full eval runs (#31) |
| Sun 6 | Both ablations | Plots (#31) |
| Mon 7 | Streamlit viewer: picker, on-demand runs, DNF what-ifs (Q5) | Tyre notebook (#5), report |
| Tue 8 | Report + presentation together | Report + presentation together |

Replay loop and eval harness share one loop function (#28).

## Replay viewer

Streamlit app (`viz/app.py`) for debugging and the final demo. Design reference: [viewer-mockup.html](viewer-mockup.html) (made-up data; open in a browser). It **only reads `logs/*.jsonl`**: no agent or LLM calls, so replays are free and it never touches FastF1 or future data.

Screens:
- **Lap scrubber**: slider over laps; everything below updates to that lap.
- **Race order**: position, gaps, compound, tyre age for each driver at that lap.
- **Agent panel**: what triggered routing, which agents ran, their messages, send-back rounds, the final call, and the current Plan A + contingencies.
- **Strategy timeline**: stint bars coloured by compound, agent strategy vs real strategy.
- **Gap chart**: ego gap to car ahead/behind over the race, pit laps marked.
- **Compare runs**: pick two logs (e.g. multi-agent vs rule-based) for the same race.

Log events the viewer needs (`tools/jsonl_log.py` must support these from week 1):

| `event` | When | Key fields |
|---|---|---|
| `lap_state` | Once per lap, from the replay loop | positions, gaps, compounds, tyre ages, track status |
| `route` | Race Engineer picks agents | trigger(s), agents called |
| `agent_msg` | Each agent output or send-back | agent, round, content |
| `tool_call` | Every tool call / executed code | tool, args, result |
| `plan` | Strategist commits or revises | plan A, contingencies, reason |
| `decision` | Final call each lap | action (stay/box), compound |

Not in the Must tier: build v1 only once the Must items are done (end of week 5).

## Open questions

Raised but not decided. Decide together, then move the outcome to the decisions log and delete the question here.

### Q5. Viewer race / driver / system picker (Valarie, Mon 7 Dec)
Dropdowns for race, driver and system, in two layers:
- **Already run:** drivers with a log in `logs/` replay instantly. Free, since the viewer only reads logs.
- **Not run yet:** the driver dropdown lists every driver; for one without a log, a **"Run this driver"** button starts the replay in the background (same code as `python -m eval.run --race ... --driver ... --system ...`), shows progress, and writes a log so it's instant next time. Costs real LLM calls and needs `OPENROUTER_API_KEY` on the machine running the viewer.
- Drivers the simulator can't model reliably (too few clean laps, e.g. BOT at 2026 Spielberg) are shown greyed out.
- Drivers who retired (DNF) are never in evaluation (no real result to score against; eval uses classified finishers only), but can be watched as a **what-if** in the viewer. What the user sees:
  - **Driver dropdown:** `PIA (DNF lap 55, what-if)`. Drivers out too early to model are greyed out with the reason, e.g. `BOT (DNF lap 2, too few laps)`.
  - **Banner** above the replay: "PIA's real car retired on lap 55. This run carries on to the flag as if it hadn't (the simulator's car never breaks down). Not part of the evaluation."
  - **Strategy timeline:** the real strategy bar stops at lap 55 with a DNF marker; the agents' bar runs to the end.
  - **Race order and gap chart:** normal up to lap 55; after that the driver's row is tagged "what-if", since there's no real car to compare with.
  - **Result:** the simulated finishing position and time, next to "real result: DNF" instead of a time gained or lost. Compare runs still works between systems (e.g. multi-agent vs rule-based on the same what-if).
- `run_id` encodes race, driver and system, e.g. `2026_spielberg_LEC_multi_agent`.
- For the presentation, pre-run the drivers to show so the demo doesn't depend on the API or Wi-Fi.
- Valarie: yes. Aidan: ?

### Q6. Optimiser baseline (both; Should tier, after the simulator)
A non-LLM baseline that, each lap, tries every remaining pit lap and compound in the simulator and picks the lowest predicted race time. It answers "do we need LLM agents, or does plain optimisation do as well?", which the rule-based baseline can't.
- Same lookahead rules as the agents: tyre wear fitted only from laps so far (or pre-race data), never the full race.
- Same simulator as the agents' `simulate` tool, so the comparison is fair.
- A fitted formula (base + wear × tyre age + fuel + pit loss) is enough; an ML lap-time model (XGBoost etc.) would overfit 8–10 races and is harder to validate.
- Valarie: yes. Aidan: ?

### Q7. Evaluation model (both; decide by Thu 3 Dec, before races are built for #27)
Decides which races are eligible (only races after the model's training cutoff, see the 2026-11-06 decision). Cheap tool-calling options on OpenRouter with a documented cutoff:

| Model | Cutoff | $/M in / out |
|---|---|---|
| `openai/gpt-6-luna` | 18 May 2026 | 0.10 / 0.50 |
| `anthropic/claude-haiku-5.5` | Jun 2026 | 0.10 / 0.50 |
| `openai/gpt-6.1-terra` | 1 Jun 2026 | 1.00 / 5.00 |
| `google/gemini-4-hydrogen` | Mar 2026 | 1.50 / 7.50 |
| `anthropic/claude-sonnet-5.5` | Jun 2026 | 2.00 / 10.00 |

- Full evaluation (~200 runs) is roughly $6 on the two cheapest, $60–120 on the others.
- Any of them: races from **Silverstone (5 Jul 2026) on** are safe (14 races to Lusail). Spielberg (28 Jun) only with GPT-6 Luna. Budapest is fine with all.
- DeepSeek V4.1 Flash is cheaper but has no published cutoff, so we couldn't show the races are after it.
- Proposal: `openai/gpt-6-luna` (cheapest, earliest cutoff so Spielberg stays in, same family as the development model). Eligible races: Spielberg (28 Jun 2026) and later. Development stays on `openai/gpt-4o-mini`.
- Valarie: Luna. Aidan: ?

## Decisions log
- 2026-10-15: ~~First race is 2023 Bahrain~~ (replaced 2026-11-06: post-cutoff 2026 races, see below).
- 2026-10-15: `LapSnapshot` is frozen and rejects records after `lap` on construction.
- 2026-10-15: Strategist uses deterministic `simulate` calls for Must tier; Monte Carlo is stretch.
- 2026-10-15: LLM calls go through OpenRouter via the `openai` SDK; model set by `PITWALL_MODEL` in `.env`.
- 2026-10-15: Add a Streamlit replay viewer that reads JSONL logs only; weeks 6–7.
- 2026-10-15: One ego driver per run; all other cars replay their real race. Once the ego strategy diverges from reality, ego laps come from the sim and positions/gaps are recomputed, so from week 2 `get_state` builds snapshots from real rival data + simulated ego laps. Run 2–3 ego drivers per race; every system uses the same race/driver pairs.
- 2026-11-18: Race data comes from OpenF1 (#16), built by `python -m data.loader <year> <event>` into `data/races/<race_id>/`, which is committed so nobody needs a data server again (campus, grading, demo day). FastF1 3.9 needs an F1 TV subscription for all timing data (that was the HTTP 401, not the Wi-Fi). Valarie has F1 TV, so FastF1 builds (`--source fastf1`) are used locally to validate new races but never committed, since the repo is public. On 2026 Spielberg the two sources matched on every lap, position, tyre and stint; FastF1 additionally caught 3 pit-lane visits without a tyre change and VSC laps up to the green flag.
- 2026-11-06: Evaluate only on races after the training cutoff of the model we evaluate with (#18). LLMs may remember earlier races from training data, which the no-lookahead rule can't block. Newer models can have cutoffs well into 2026, so in practice that means late-2026 races; record the evaluation model and its cutoff here once chosen. Development model `openai/gpt-4o-mini` (cutoff around late 2023) can use any 2026 race. First development race: a clean dry 2026 race (Aidan picks; not Austin, whose data has a 1-lap stint on lap 1 and a DNF). Older races are fine for browsing in the library. Stretch: measure LLM memory by comparing old races, old races with names hidden, and 2026 races.
- 2026-11-06: Agent framework is our own loop (#10): plain Python over the `openai` SDK, growing from `agents/ask.py`. No LangGraph.
- 2026-12-02: The loader takes any race (Q2, #17): `python -m data.loader <year> <event>` / `load_race(year, event)`, by name or session key, so races build into a browsable library. Committed races start at 2023, where OpenF1 begins; older ones (FastF1 goes back to 2018) can be built locally with F1 TV but are never committed, since the repo is public.
- TODO: evaluation model and its training cutoff (decides which 2026 races are eligible).
