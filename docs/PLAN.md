# PitWall plan

Owners: **Valarie**, **Aidan**. Update this file in the same PR as the work it describes.

## In flight (2026-12-04, Valarie)

Status for both of us. Delete this section when these land.
- **Slides: keep going, but every result number will change.** Use `docs/final-results.md` for
  layout only; Valarie will send the new numbers after the rerun (see the simulator item below).
- **Simulator rebuild, started 2026-12-04 evening** (`sim/simulate.py`, `sim/validate.py`):
  - Why: our car's laps from lap 2 were all predicted by the lap-time model, so even the real team's
    own stops replayed wrong (Monza: Antonelli won, but his real strategy came out P5).
  - Change: our car now drives its own real laps, and the model only adds the difference where our
    strategy differs (tyres, stops). This is the method reactive rivals already use. Replaying the
    real strategy then gives the real race.
  - Then: revalidate the simulator and rerun the final evaluation; `final-results.md` and the
    results slides get new numbers.
  - Please don't edit `sim/` until it lands.
- **Multi-agent improvements, being tested** (branch `agents/red-flag-optimiser`):
  - the Strategist and Engineer are told a stop under a red flag is free (Monza was −19 s median);
  - a new `plan_search` tool gives the Strategist the optimiser's full search as a starting point.
  Checked on the 9-pair ablation set first. Only if that's a clear gain: rerun the final evaluation's
  63 multi-agent runs and update `final-results.md`.
  Please don't edit `agents/multi.py`, `tools/registry.py` or `tools/strategy.py` until it lands.
- **Viewer, every driver** (branch `viz/all-drivers`, PR coming): `eval.fill_viewer` runs every
  driver into `logs/viewer/`; drivers who retired run up to their retirement lap with "no info"
  after; a "Run a new replay" button. The AI runs for all drivers are in progress; the logs will
  be shared as a zip on a GitHub release (too big for the repo).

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
| `error` | An LLM call failed after retries; the run went on (stayed out) | agent, error |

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
- 2026-11-06: Evaluate only on races after the training cutoff of the model we evaluate with (#18). LLMs may remember earlier races from training data, which the no-lookahead rule can't block. Newer models can have cutoffs well into 2026, so in practice that means late-2026 races; record the evaluation model and its cutoff here once chosen. ~~Development model `openai/gpt-4o-mini` (cutoff around late 2023) can use any 2026 race.~~ (Replaced 2026-12-02: development and evaluation both on `openai/gpt-6-luna`, see below, so only races after its cutoff count.) First development race: a clean dry 2026 race (Aidan picks; not Austin, whose data has a 1-lap stint on lap 1 and a DNF). Older races are fine for browsing in the library. Stretch: measure LLM memory by comparing old races, old races with names hidden, and 2026 races.
- 2026-11-06: Agent framework is our own loop (#10): plain Python over the `openai` SDK, growing from `agents/ask.py`. No LangGraph.
- 2026-12-02: Simulator (`sim/`, `python -m sim.validate <race_id>`). Lap time = driver pace + compound offset + wear × tyre age + fuel × laps remaining, fitted per race by least squares; pit loss (~22 s, ~80% on the out-lap) measured from that race's green-flag stops. We trust the fitted compound numbers (option A) even where they look backwards (2026 softs used late, mixed with fuel and track evolution): single numbers drift but race totals come out right, and forcing the usual ordering would only make the numbers look right. Validated by replaying every classified finisher's real strategy: typical error 3–5 s per race, everyone within 1–2 places of the official result.
- 2026-12-02: Time penalties come from race control and are paid at the driver's next stop after they're given, else added at the flag (the F1 rule). Evaluation scores the official classification (with penalties), not the order cars crossed the line. Drive-throughs and stop-and-gos aren't modelled yet (warns).
- 2026-12-02: Traffic: the ego can't drive through cars. When it catches one it gets past with a per-race pass chance fitted from real passes (Spielberg 50% at 1.1 s/lap faster, Budapest 1.3 s/lap), which covers how many real passing spots a track has without modelling corners. The ego doesn't hold rivals up.
- 2026-12-03: Neutralised laps (fixes from the #26 review). No passing under SC/VSC/red: the ego follows the car ahead, keeping its gap under a VSC and halving it each lap under an SC or red flag, never closer than 0.5 s and never quicker than a racing lap. Measured on the 9 races: on SC laps gaps shrink to a median 0.52 of the lap before (137 car pairs), on VSC laps they hold (1.03, 269 pairs). The ego meets the flags the car just ahead of it saw (statuses change partway round the field), and any lap the whole field ran 10%+ slower than usual counts as neutralised whatever its label (restarts after a red flag). A car 50%+ slower than the field under the SC (damage, stopped) isn't in the queue. Also: back-to-back stops pay both pit losses; a real stop at the end of lap 1 carries over; traffic includes cars on in- and out-laps, judged by their pace on track and only up to an in-lap car's pit entry; `field_laps()` has the same columns as `laps.parquet`. Validation, median error per race, before → after: Spielberg 1.7 → 4.2 s, Budapest 5.0 → 4.1, Spa 5.6 → 5.8, Marina Bay 7.4 → 3.2, Madrid 11.3 → 7.7, Baku 34.2 → 6.0, Silverstone 31.1 → 1.6, Monza 60.6 → 10.7, Zandvoort 117 → 9.3.
- 2026-12-02: Reactive rivals: when the ego pits, a car up to 3 s ahead covers by pulling its next real stop forward to the next lap with 10% chance (real races: 2 of 20). Chances are fixed per seed, rival and lap, so every system faces the same rivals and luck. Off when validating real strategies, since real laps already contain the real reactions.
- 2026-12-02: Retired drivers (DNF) aren't evaluated (no real result to score against); evaluation uses classified finishers from `results.parquet`. See Q5 for the viewer.
- 2026-12-02: Snapshots are sliced by time: at the end of the ego's lap N, a rival's lap counts only if it ended by then, and race control likewise, renumbered to the ego's lap it happened on. Everything is also capped at lap N because LapSnapshot rejects later lap numbers, so a leader already on lap N+1 shows at lap N (conservative, never a leak). `eval/snapshot.py` does this until `get_state` (#3) lands.
- 2026-12-02: Systems are compared with the real strategy replayed through the same simulator (`baselines/real_strategy.py`, `--system real`), not only with the real result, since both then carry the same simulator error.
- 2026-12-02: Development model moves from `openai/gpt-4o-mini` to `openai/gpt-6-luna` (also the evaluation model: Q7, decided by both in #24/#41, training cutoff 18 May 2026). On 2026 Budapest the single agent on gpt-4o-mini made 5–23 stops (it re-boxed a lap after stopping, ignoring the prompt); on Luna it made 2 sensible stops and beat the real strategy, for about $0.01 per race. Luna is also cheaper per token.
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
- 2026-12-03: Eval harness (`eval/run.py`, #28): races after the model cutoff, except races that finished under SC (Silverstone, Baku: the order freezes behind the safety car and finish times pin to the car ahead, so strategies can't be told apart; `--include-neutral` keeps them); three drivers per race (front, middle and back of the official order among classified finishers the simulator can model who stopped at least once), 21 pairs; seeds 0, 1, 2; every system scored against the real strategy replayed with the same seed. Race times are compared only over the same number of laps: a run that ends a lap down (#33) is scored on places only, since subtracting times over different lap counts made Marina Bay HAD look 84 s faster (#41). Runs append to `results/<tag>/runs.jsonl` and a rerun skips what's there, so an interrupted LLM sweep resumes.
- 2026-12-04: The single agent gets `simulate` too, on purpose: `ANALYSIS_TOOLS` is every tool except `run_python` and the library, and its prompt now says what `simulate` is for. Both systems then have the same information and tools, so the comparison measures roles, routing and the committed plan, not tool access. `simulate` keeps nearby cars on intermediates or wets in their current place (it has no wet pace model).
- 2026-12-04: OpenF1 sometimes ends stint 1 on lap 1 although the car stopped later (the pit endpoint has the real stop): 2026 Marina Bay HAD, ALO, STR and Budapest PER. The loader now moves that tyre change to the first stop with no stint boundary, only when there was no stop on lap 1, and warns in meta.json. Before, the real strategy met the two-compound rule for free and lost its real stop (why Valarie's ablation dropped Marina Bay HAD); HAD's real strategy now replays to its real P10.
- 2026-12-04: The harness checks the two-compound rule, since neither the simulator nor the replay does (`penalty_at_flag` is race-control time penalties only). Replay results list the compounds the ego ran; a dry race finished on one dry compound (inters or wets lift the rule) is `rule_broken`, counted in summary.csv and scored on neither time nor place. Prompted by e636c22 on #35, whose nearest-compound fallback can turn a planned HARD stop into MEDIUM->MEDIUM at Marina Bay (no one ran HARD). Both baselines: 0 of 63 runs broke it.
- 2026-12-03: The reference refits the real tyres, used sets included (`Decision.start_age`); fitting new ones made it up to 8 s too fast (Budapest VER). A lapped ego is classified laps down: its race ends at its first crossing after the winner takes the flag (results carry `laps` and `laps_down`). The rule-based fallback picks only compounds run so far, never its only compound when two are still needed, in a fixed order.
- 2026-12-03: LLM failures don't end a run: rate limits, 5xx and connection errors are retried twice (2 s, 6 s), then the agent stays out and an `error` event is logged. A dry compound some cars ran but on fewer than 15 clean laps borrows the nearest fitted compound's numbers (noted in the model), so a system can always fit any compound the race has seen instead of crashing the replay.
- 2026-12-03: Agents only get, and can only call, their own tools: a call to a tool an agent wasn't given is refused and logged, and the single agent gets the analysis tools, not `run_python` (keeps the tools-vs-code ablation clean). No tool error ends a run; it goes back to the LLM. Saved library functions record the race and run that saved them; a run sees its own and other races' functions, never another run's from the same race (a function can hard-code that race's future, e.g. `return 34  # SC lap`), and a rerun starts with an empty library. Off-plan stop reasons (SC/VSC, cliff, pace drop, tyre rule) are checked from the snapshot, so fixed routing gets them too; a stop the Strategist proposes for next lap and the Engineer boxes for happens even without a plan revision; after an unplanned or missed stop the next plan is taken as new.
- 2026-12-03: Replay viewer v1 (`viz/app.py`, `viz/logs.py`; Q5): sidebar pickers for race, driver and system built from `logs/*.jsonl`, plus a "compare with" run (default: the real strategy replayed with the same seed). Lap scrubber with ◀ ▶ and "next event" (a route, plan or box call); race order, pit wall (triggers, agents called, each agent's reply with its tool calls and code, Plan A in force, the decision), strategy timeline vs the compared run, gaps ahead/behind with stops and SC/VSC marked, and a compare tab (position and gap to leader, box calls side by side). Still reads logs only. Next: on-demand runs and DNF what-ifs.
- 2026-12-03: Strategist instructions, from the ablation pilot (GPT-6 Luna, 3 pairs): plan the fewest stops that meet the compound rule; an extra green-flag stop must win back its ~22 s; a third stop usually pays only under SC/VSC; compare against the plan with one stop fewer; and a plan made in the first laps is a guess, so when a planned stop comes up also compare it with the same stop 3-5 laps later. The pilot had set a lap-9 stop on lap 1 with no wear data and confirmed it on lap 6 without trying a later stop. Budapest LEC went from +6.0 s on three green-flag stops to -2.9 s on two.
- 2026-12-03: Red flag (simulator): a stop called while the stoppage is on is a free tyre change before the restart (new tyres from the next lap, no in- or out-lap, no penalties served). Before, the earliest call (end of the red lap) made the next lap the in-lap and cost ~16 s (Zandvoort) to ~31 s (Monza) once racing resumed, while real teams changed for free; getting it free needed lookahead.
- 2026-12-03: Ablation results (`docs/ablation-results.md`): 9 pairs x {normal, fixed routing, code mode}, seed 0, GPT-6 Luna, final instructions. Marina Bay HAD left out (data: an unrecorded lap-1 tyre change then a 61-lap soft stint, which no system can match). Silverstone and Baku left out of the pair choice (SC finish: the order freezes, so times pin to the car ahead). Lapped runs score on place only: `eval/run.py` subtracts race times over different lap counts (#41). All three versions are close to the real strategy (medians +0.1 / +0.1 / +1.8 s). Fixed routing is slightly best on the mean (-1.1 s, 7/8 same or better place) at ~3x the tokens of event routing, mostly from Spa COL and Monza; at Monza event routing was triggered by the red flag but treated it as an undercut question only (the instructions name SC/VSC as cheap stops, not red flags). Code mode is weakest (+4.1 s mean) and uses ~40% more tokens than the tools. One seed: indications, not significance.
- 2026-12-04: Final evaluation (`docs/final-results.md`): all five systems on the harness's 21 pairs x 3 seeds (315 runs, GPT-6 Luna, final instructions, red-flag fix). Median time vs the real strategy: multi_agent +1.5 s, optimiser +2.4 s, single_agent +4.4 s, rule_based +6.7 s; mean +4.4 / +2.0 / +6.7 / +11.8 s. Paired, multi_agent is 2.6 s faster than single_agent on average (faster in 62% of 52 pairs; Wilcoxon p = 0.14) and stops less (1.59 vs 2.22). No system beats the real teams overall; Monza (lap-3 red flag) costs every system 15-38 s. A Plan-A stop to a compound nobody has run now takes the nearest one run (Marina Bay has no HARD running).
- 2026-12-04: A stop to a tyre nobody has run yet (Plan A's HARD at Marina Bay 2026, where no one ran HARD) fits the nearest compound someone has run, but while the ego has used only one dry compound never that one: HAD on MEDIUM gets SOFT, not MEDIUM again, which would break the two-compound rule. Applies to Plan-A stops and to the Engineer's box calls (which used to stay out when the planned tyre wasn't available).
- 2026-12-04: Replay viewer for the demo: the main **Replay** tab is the mockup's design (`viz/viewer.html`, dark theme, steel-blue highlight for our driver) filled from the logs by `viz/page.py`, written for a non-technical audience: a one-line result summary, key-moment buttons, Play, agent replies rewritten as plain sentences, plain system names (AI pit wall, Single AI, Simple rules, Optimiser, Real team; seeds shown as run 1–3), a reading guide and glossary. The earlier Streamlit view stays as a **Technical details** tab (raw replies, tool calls, compare charts). On-demand runs and DNF what-ifs are still not built.
