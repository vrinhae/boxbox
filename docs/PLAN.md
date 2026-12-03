# PitWall plan

Owners: **Valarie**, **Aidan**. Update this file in the same PR as the work it describes.

## Current week: Week 1

### Aidan: data layer
- [x] `data/loader.py`: load the first 2026 race (see decisions log) from OpenF1, clean it, save per-lap parquet to `data/races/<race_id>/` (committed; `data/cache/` holds raw downloads and stays gitignored)
- [x] `data/state.py`: `get_state(race_id, lap, ego_driver) -> LapSnapshot`
- [x] `tests/test_no_lookahead.py`: snapshot at lap N contains nothing after lap N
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
def get_state(race_id: str, lap: int, ego_driver: str, *, field=None) -> LapSnapshot: ...  # field=sim.field_laps() in a replay
build_snapshot(field_laps, race_control, meta, lap, ego, weather=None) -> LapSnapshot      # what get_state and replay call

# tools/strategy.py (Aidan, #29): the agents' own model, fitted from the snapshot only (never sim/)
fit_pace(snap) -> PaceModel; simulate(snap, stops, rival_assumptions) -> dict; best_plans(snap) -> [(time, [(lap, compound)])]

# tools/query.py (Valarie): take a snapshot, never touch raw race data or the cache
def query_laps(snap: LapSnapshot, driver: str | None = None, last_n: int | None = None) -> list[dict]: ...
def get_race_control(snap: LapSnapshot) -> list[dict]: ...

# sim/ (Valarie): the race "world". Fitted from the whole race, so agents must never see it.
model = fit_race_model(laps, meta, race_control)          # sim/model.py
sim = RaceSim(model, laps, ego_driver, penalties=time_penalties(race_control))
sim.step(pit=False)                                        # one lap; pit=True, compound="HARD" to box
sim.field_laps()                                           # everyone's laps so far, ego simulated: get_state slices this
simulate_laps(model, laps, driver, [Stint("MEDIUM", 18), Stint("HARD", 71)]).race_time  # whole strategy

# eval/replay.py (Valarie): the loop every system runs in; eval/run.py (#28) calls it
class System(Protocol):                                   # eval/decision.py
    name: str
    def decide(self, snap: LapSnapshot) -> Decision: ... # Decision(box, compound, reason): box = next lap is the in-lap
replay(race_id, driver, system, *, seed=0) -> dict        # position, race_time, stops, rival_covers; logs decision + lap_state per lap
# eval/snapshot.py: re-exports data.state.build_snapshot (kept for old imports)

# eval/run.py (Aidan, #28): python -m eval.run --systems rule_based optimiser --seeds 0 1 2 [--tag NAME] [--list]
all_pairs() -> [Pair]; sweep(pairs, systems, seeds, out_dir=...) -> rows   # results/<tag>/runs.jsonl + summary.csv

# tools/jsonl_log.py (Valarie)
def log_event(race_id: str, lap: int, event: str, *, run_id: str | None = None, **fields) -> None: ...  # writes logs/<run_id>.jsonl; event types: see Replay viewer
def read_events(path) -> list[dict]: ...
```

## Roadmap

| Week | Valarie | Aidan |
|---|---|---|
| 1 | Setup, JSONL logger, query tools | Loader, `get_state`, lookahead test |
| 2 | Replay loop (wires sim output back into snapshots) | Simulator v1, validated against real results; `get_state` merges sim laps for ego; rule-based baseline |
| 3 | Single-agent baseline | `simulate` tool; expand to 8–10 races |
| 4 | Race Engineer + Strategist (committed plan) | Telemetry Analyst |
| 5 | Event-driven routing, send-back (max 2 rounds) | Rival Modeler |
| 6 | `run_python` sandbox, ablations; replay viewer v1 | Eval harness, metrics |
| 7 | Replay viewer polish (demo), writeup | Plots, writeup |

Weeks 2+ are a draft; reassign as needed.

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

None right now.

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
- 2026-12-02: Simulator (`sim/`, `python -m sim.validate <race_id>`). Lap time = driver pace + compound offset + wear × tyre age + fuel × laps remaining, fitted per race by least squares; pit loss (~22 s, ~80% on the out-lap) measured from that race's green-flag stops. We trust the fitted compound numbers (option A) even where they look backwards (2026 softs used late, mixed with fuel and track evolution): single numbers drift but race totals come out right, and forcing the usual ordering would only make the numbers look right. Validated by replaying every classified finisher's real strategy: typical error 3–5 s per race, everyone within 1–2 places of the official result.
- 2026-12-02: Time penalties come from race control and are paid at the driver's next stop after they're given, else added at the flag (the F1 rule). Evaluation scores the official classification (with penalties), not the order cars crossed the line. Drive-throughs and stop-and-gos aren't modelled yet (warns).
- 2026-12-02: Traffic: the ego can't drive through cars. When it catches one it gets past with a per-race pass chance fitted from real passes (Spielberg 50% at 1.1 s/lap faster, Budapest 1.3 s/lap), which covers how many real passing spots a track has without modelling corners. The ego doesn't hold rivals up.
- 2026-12-02: Reactive rivals: when the ego pits, a car up to 3 s ahead covers by pulling its next real stop forward to the next lap with 10% chance (real races: 2 of 20). Chances are fixed per seed, rival and lap, so every system faces the same rivals and luck. Off when validating real strategies, since real laps already contain the real reactions.
- 2026-12-02: Retired drivers (DNF) aren't evaluated (no real result to score against); evaluation uses classified finishers from `results.parquet`. See Q5 for the viewer.
- 2026-12-02: Snapshots are sliced by time: at the end of the ego's lap N, a rival's lap counts only if it ended by then, and race control likewise, renumbered to the ego's lap it happened on. Everything is also capped at lap N because LapSnapshot rejects later lap numbers, so a leader already on lap N+1 shows at lap N (conservative, never a leak). `eval/snapshot.py` does this until `get_state` (#3) lands.
- 2026-12-02: Systems are compared with the real strategy replayed through the same simulator (`baselines/real_strategy.py`, `--system real`), not only with the real result, since both then carry the same simulator error.
- 2026-12-02: Development model moves from `openai/gpt-4o-mini` to `openai/gpt-6-luna` (also the proposed evaluation model, Q7). On 2026 Budapest the single agent on gpt-4o-mini made 5–23 stops (it re-boxed a lap after stopping, ignoring the prompt); on Luna it made 2 sensible stops and beat the real strategy, for about $0.01 per race. Luna is also cheaper per token.
- 2026-12-02: Multi-agent design (`agents/multi.py`). Code checks triggers every lap (no plan yet, plan out of date, planned stop in 2 laps, unplanned stop just made, SC/VSC/red deployed, nearby rival pitted, a car newly within 1.5 s with hysteresis, pace drop, two-compound rule at risk, check-in every 5 laps). No trigger: follow Plan A with no LLM call. Otherwise the Race Engineer routes to the specialists the triggers need (Telemetry Analyst and Rival Modeler, asked in parallel), the Strategist proposes, and the Engineer accepts or sends back (max 2), then makes the final call; it runs no tools. Plan A changes only with a stated belief change, in both routing modes. `--routing fixed` asks everyone every lap (ablation). Analysts' tools: `stint_pace`, `rival_summary`, `pit_loss_seen` (`tools/analysis.py`, snapshot only). The Strategist's `simulate` tool plugs in with #29.
- 2026-12-02: `run_python` sandbox (`tools/sandbox.py`): agent code runs in a child process under bubblewrap (`sudo apt install bubblewrap`), in a fresh filesystem holding only `/usr`, the Python install and a temp workdir, with no network. The repo (`data/races/`, `logs/`, `.env`), the home directory and the FastF1 cache don't exist in there, so the future can't be read even by libraries that open files from C (pyarrow read the race file straight past an earlier Python-only audit hook). The audit hook stays as a second layer (sockets, subprocesses, ctypes, deletes, Python-level opens), plus memory/CPU/file-size limits, a 10 s timeout and no API keys in its environment. It sees only the lap-truncated snapshot as DataFrames. Shared function library (`tools/library.py`): starter functions in `library/starter/`; agents can `list_functions` and `save_function` (one documented function, checked in the sandbox, max 40). Each run gets its own library in `logs/<run_id>_library/` so runs stay independent; `--library DIR` shares one across runs (cross-race memory, stretch). `--tools code` swaps the analysis tools for `run_python` + library (ablation 2). The undercut-range trigger has a 5-lap cool-down per side, since passing through traffic otherwise re-routed nearly every lap.
- 2026-12-02: Only Plan A adds stops. The Race Engineer can't box off-plan unless the SC/VSC is out, the Telemetry Analyst flags a cliff, the last lap shows a pace drop, or the two-compound rule is at risk; any other extra stop goes back to the Strategist as a send-back ("the Engineer wants to box: revise Plan A or explain why not"), within the usual 2, and happens only if the Strategist revises Plan A. A plain refusal was tried first and cost 6.5 s on Budapest: the Strategist had wrongly dropped the second stop and the Engineer's call to box was right. On Budapest the Engineer added a stop to "cover" VER against the Strategist's no-stop plan, because of a stale gap (next item). Not a cap on stop count: a safety car or rain can still justify a third stop.
- 2026-12-02: Snapshot gaps that contradict the running order are dropped (None, shown as unknown). A car still in the pit lane when the ego crosses the line hasn't finished the lap, so its last crossing put it 7 s *ahead* of cars it was now behind; that gave a −7 s gap, which the undercut trigger read as "within 1.5 s". Real timing also shows no gap until the car crosses again.
- 2026-12-02: Agents see the weather: `LapSnapshot.weather` is one `WeatherReading` per lap so far (air/track temp °C, humidity, rainfall), sliced by time like race control so nothing after the ego crossed the line. The briefing gives track and air temperature, the trend over the last 10 laps and rain; run_python gets a `weather` DataFrame. Read from `data/races/<race_id>/weather.parquet` (columns `time` in seconds from the race start like race_control, `air_temp`, `track_temp`, `humidity`, `rainfall`), which the loader doesn't write yet (#38, Aidan); without it there's no weather line. The simulator doesn't model temperature: wear is fitted per race, so each race's conditions are already in its numbers, but a track cooling during the race doesn't change wear (too few races to fit wear per °C honestly; a limitation for the report).
- 2026-12-03: Loader takes any race (was Q2): `python -m data.loader <year> <event> [--source openf1|fastf1]`. Nine 2026 races are built and committed (Spielberg, Silverstone, Spa, Budapest, Zandvoort, Monza, Madrid, Baku, Marina Bay; #27). OpenF1 2026 sends red flags as category "Other" with "RED FLAG" in the message and no flag value; a red flag now runs to the next standing/rolling start, and a VSC to the TRACK CLEAR after "VSC ENDING" (or 60 s after it if none comes).
- 2026-12-03: Evaluation model is `openai/gpt-6-luna`, training cutoff 18 May 2026 (was Q7), so every race above is eligible.
- 2026-12-03: Optimiser baseline (was Q6, #30): `--system optimiser` (`baselines/optimiser.py`), no LLM. Each lap it fits the agents' model (`tools/strategy.py`) on the snapshot, searches every plan with up to two more stops on the compounds seen so far, and boxes if the best plan's next stop is the next lap. It answers whether LLM agents beat plain search with the same information.
- 2026-12-03: Viewer (was Q5): full design. Race/driver/system pickers built from `logs/`, a button that runs a missing combination on demand (`eval.run`), and what-if runs for drivers who retired (shown as what-ifs, never scored).
- 2026-12-03: Track status in snapshots comes from race control messages seen by the time the ego crossed the line (`data/state.py`), per lap and car, not from the lap number's field-wide status, which showed a VSC deployed 24 s after LEC finished Budapest lap 55. `tests/test_no_lookahead.py` checks every snapshot equals one built from data cut at that moment.
- 2026-12-03: The Strategist's `simulate` tool uses its own model fitted from the snapshot (`tools/strategy.py`), never the simulator: ridge least squares toward priors (pace per driver, compound offset, wear, fuel, pit loss from stops seen so far), so early laps lean on the priors and report low confidence. Rivals are assumed to keep to one more stop if they still need a compound. SC/VSC stops cost 0.5/0.6 of the pit loss.
- 2026-12-03: Eval harness (`eval/run.py`, #28): races after the model cutoff; three drivers per race (front, middle and back of the official order among classified finishers the simulator can model who stopped at least once); seeds 0, 1, 2; every system scored against the real strategy replayed with the same seed. Races that finished under SC/VSC/red (Silverstone, Baku) are flagged `neutral_finish`: the simulator doesn't bunch the ego up behind the safety car (#26), so places there are noise. Drivers who really finished a lap down are flagged `lapped`, since the replay ranks the ego on the lead lap (#33). summary.csv averages places only over runs with neither flag (times over all). Runs append to `results/<tag>/runs.jsonl` and a rerun skips what's there, so an interrupted LLM sweep resumes.
