# PitWall

A multi-agent LLM system that makes lap-by-lap F1 pit-stop calls on replayed 2026 races, tested against the
teams' real strategies, a plain optimiser, a rule-based baseline and a single LLM agent. A CS486 Multi-Agent
Systems final project by Valarie and Aidan.

## Results

21 race/driver pairs from 7 races after the model's training cutoff (GPT-6 Luna), 3 seeds each: 63 runs per
system. Every run is scored against the team's real strategy, replayed through the same simulator with the
same seed. Negative = faster than the real team.

| System | Mean vs real | Median vs real | Same or better place | Cost per race |
|---|---|---|---|---|
| **Multi-agent (4 agents)** | **−2.5 s** | **−0.6 s** | **87%** | $0.088 |
| Optimiser (no LLM) | −2.2 s | 0.0 s | 86% | — |
| Single LLM agent | −0.6 s | 0.0 s | 78% | $0.044 |
| Rule-based | +4.7 s | +3.8 s | 46% | — |

![Race time against the real team, every timed run](docs/figures/time_vs_real.png)

- **It beats the real teams on average and ties plain search.** Against the optimiser it's 16 runs faster and
  15 slower (p = 0.98). The Strategist starts from the same plan search, and where the agents depart from it
  (rival threats, a safety car mid-plan) they win as often as they lose.
- **Four agents beat one.** On the same race, driver and seed it's 2.1 s faster than the single agent, in 20
  runs against 12. That's p = 0.036 per run, but 0.135 once each driver's seeds are averaged, so it's
  promising, not proven. The single agent also broke the two-compound rule in 4 runs; the multi-agent system
  never did.
- **The rules only work with the structure.** Given the multi-agent system's rules in one prompt, the single
  agent got much worse: 8.5 stops a race, repeating its own last call. The committed plan and the reviewer
  are what make the rules hold.
- **The Rival Modeler ranks well but runs hot.** Over 6,754 "will this car pit in 3 laps?" predictions
  checked against real stops, its AUC is 0.72, against 0.65 for a tyre-age model, but when it says 84%,
  about 26% stop.
- **Event-driven routing** uses about a third of the tokens of calling every agent every lap, for the same
  results ([ablations](docs/ablation-results.md): 8 pairs, 1 seed, an earlier version).

**Caveats.** Everything is measured in our simulator: the real strategy reproduces every real race exactly,
but other strategies are adjusted with a fitted model. Several agent fixes were found by reading losing runs
on these same 7 races, so results on unseen races are likely a little worse. The agents before those fixes
don't work on the final simulator at all, so we can't measure how much the fixes are fitted.

Full results, paired tests, per-race tables and the failures we found in the logs:
[docs/final-results.md](docs/final-results.md). Slides: [docs/slides.html](docs/slides.html). To watch any run
lap by lap, use the [replay viewer](#replay-viewer).

Rules for contributors (human or AI) are in [CLAUDE.md](CLAUDE.md). Tasks, owners and every design decision
are in [docs/PLAN.md](docs/PLAN.md).

## How it works

```
               real race data (OpenF1)
                        │
        ┌───────────────┴────────────────┐
        ▼                                ▼
  simulator (sim/)                 snapshot at the end of lap N (data/state.py)
  the "world": rivals replay       only what was known when our car crossed
  their real race, our car's       the line: laps, gaps, tyres, race control,
  laps are simulated               weather. Nothing from later laps.
        ▲                                │
        │                                ▼
        │                        system.decide(snapshot)
        │                          stay out / box + compound
        └──────── step one lap ──────────┘
```

Each lap, the system under test gets a snapshot and answers "stay out" or "box, onto X". The simulator
runs the lap with that call. Our car drives its own real laps, and the model changes them only where our
strategy differs from the real one (different tyres, different stops). So replaying the team's real
strategy reproduces the real race (`python -m sim.validate <race_id>`), and a different strategy only
takes the difference from the model. The model covers:
- tyre wear, fuel load and pit loss
- traffic and passing
- safety cars and penalties
- rivals reacting to an undercut

At the flag, our car is classified against the real field.

**No lookahead.** Agents never see raw race data, the simulator's fitted model or later laps.
- Snapshots are built from data cut at the moment our car crossed the line. `tests/test_no_lookahead.py`
  checks that cutting the data changes nothing.
- Agent code runs in a sandbox that can't read the repo.

## The systems

| System | What it is |
|---|---|
| `multi_agent` | Four LLM agents ([agents/multi.py](agents/multi.py)), described below. |
| `single_agent` | One LLM with the same analysis tools, deciding every lap ([agents/single.py](agents/single.py)). |
| `optimiser` | No LLM. It fits the same lap-time model as `simulate` and searches every 0/1/2-stop plan ([baselines/optimiser.py](baselines/optimiser.py)). |
| `rule_based` | Fixed pit-wall rules ([baselines/rule_based.py](baselines/rule_based.py)): box when the tyres reach their life (a share of race distance per compound), take a cheap stop under SC/VSC, and meet the two-compound rule. |
| `real` | The team's real strategy, replayed through the simulator. It's the reference every system is scored against. |

The four agents in `multi_agent`:
- **Race Engineer:** the coordinator. It calls only the agents a lap needs (a new rival stop, a pace drop,
  a safety car, a planned stop coming up...). It can send a proposal back to the Strategist, at most twice,
  and it makes the final call.
- **Telemetry Analyst:** fits tyre wear and flags cliffs.
- **Rival Modeler:** estimates who will pit soon and the undercut/overcut threats.
- **Strategist:** keeps a committed Plan A plus contingencies and revises it only when beliefs change. It
  starts from `plan_search` (every legal plan, ranked) and checks alternatives with `simulate`.

The agents' tools are in [tools/](tools/):
- Analysis tools: `query_laps`, `get_race_control`, `stint_pace` (with lap flags: dirty air, battles,
  blue flags), `rival_summary`, `pit_loss_seen`, `plan_search` (with traffic after each stop, and whether we're stuck
  behind a car now) and `simulate`.
- Code mode: `run_python`, which runs code in a bubblewrap sandbox with the lap-truncated data preloaded,
  plus a shared function library (`list_functions`, `save_function`).
- The tyre model behind `simulate` and the optimiser starts from last year's race at the same track
  ([tools/track_priors.json](tools/track_priors.json), built by `python -m tools.track_priors build`
  from 2025 races) and moves to this race's own laps as they come in. Madrid is new, so it starts from
  typical F1 values.

Every LLM message, tool call and executed piece of code is logged as JSONL in `logs/`.

## Setup

You need Python 3.11+. The project is developed in WSL (Ubuntu).

```bash
uv venv .venv && uv pip install -e ".[dev,viz]"     # or: python3 -m venv .venv && pip install -e ".[dev,viz]"
sudo apt install bubblewrap                          # the run_python sandbox; without it its tests fail
cp .env.example .env                                 # add your OpenRouter key and PITWALL_MODEL
pytest
```

LLM calls go through [OpenRouter](https://openrouter.ai) with the `openai` SDK. Set `OPENROUTER_API_KEY`
and `PITWALL_MODEL` in `.env`.

**Use `openai/gpt-6-luna` for evaluation runs.** The eval races are chosen to come after its training
cutoff. A cheap model is fine while developing, but it makes different calls, so don't mix its results
in. To override `.env` for a single run:

```bash
PITWALL_MODEL=openai/gpt-6-luna python -m eval.run --systems multi_agent --seeds 0
```

Rate limits and server errors are retried. A call that still fails logs an `error` event and the car
stays out, so a run never dies mid-race.

If `python3 -m venv` says "ensurepip is not available", run `sudo apt install python3-venv` or use uv.
macOS has no bubblewrap, so everything except code mode works there.

## Running

One race, one driver, one system:

```bash
python -m eval.replay 2026_budapest LEC rule_based
python -m eval.replay 2026_budapest LEC multi_agent                    # LLM: costs API credit
python -m eval.replay 2026_budapest LEC multi_agent --routing fixed    # ablation: every agent every lap
python -m eval.replay 2026_budapest LEC multi_agent --tools code       # ablation: run_python instead of tools
```

The evaluation harness runs the systems over the eval pairs and seeds, and scores each run against `real`.
The pairs are races after the model's training cutoff, with three classified drivers per race from the
front, middle and back of the order.

```bash
python -m eval.run --list                                  # the pairs
python -m eval.run --systems rule_based optimiser          # every pair, seeds 0 1 2
python -m eval.run --systems multi_agent --seeds 0 --tag llm
```

Results go to `results/<tag>/runs.jsonl`, which lets a crashed sweep resume, and to
`results/<tag>/summary.csv`.

## Replay viewer

```bash
streamlit run viz/app.py                   # reads logs/viewer/
streamlit run viz/app.py -- --logs DIR     # another log directory
```

Fill `logs/viewer/` with every driver in a race:

```bash
python -m eval.fill_viewer 2026_budapest                              # real team, simple rules, optimiser: free
PITWALL_MODEL=openai/gpt-6-luna python -m eval.fill_viewer 2026_budapest --systems multi_agent
```

Finishers run to the flag. A driver who retired in the real race runs up to that lap, and the viewer
shows "no info" after it. Lap-1 retirements, DNS and DSQ are skipped. Runs already in the folder are
skipped, so it's safe to rerun. These runs are for the viewer and are never scored (`eval.run` is the
evaluation). The sidebar's **Run a new replay** starts the same script for one driver.

Pick a race, a driver and who makes the pit calls in the sidebar, then press Play or scrub through the laps.
The **Replay** tab is written for people who don't follow F1 strategy:
- a one-line summary of the result against the compared run (by default the real team)
- key moments to jump to: pit calls, plan changes, safety cars and red flags
- the race order, with tyres and stops
- the pit wall: the call (BOX or STAY OUT), why the agents were called, each agent's reply in plain English,
  and the plan with its backups
- the tyre strategy against the compared run and the cars nearby, and the gaps to the cars around us
- a reading guide and a glossary

The **Technical details** tab shows the raw replies, every tool call with its inputs and results, and the
compare charts. The viewer reads logs only and makes no LLM calls. The page is `viz/viewer.html`, filled by
`viz/page.py`; the design started from `docs/viewer-mockup.html`.

## Data

`data/races/<race_id>/` holds each race built from [OpenF1](https://openf1.org) by
`python -m data.loader <year> <event>`: laps, race control, results and weather. It's committed so nobody
needs a data server.

FastF1 builds (`--source fastf1`) need F1 TV. They're only used locally to validate races and are never
committed, because the repo is public.

Downloads are cached in `data/cache/`. Logs and the cache are gitignored.

## Layout

```
data/       loader (OpenF1/FastF1), snapshot schema, get_state, built races
sim/        race model fitting, lap-by-lap simulator, penalties, validation against real results
agents/     LLM tool loop, single agent, multi-agent system, briefings
tools/      agent tools, simulate, run_python sandbox, function library, JSONL logger
library/    starter functions for the shared library
baselines/  real strategy, rule-based, optimiser
eval/       replay loop, eval harness
viz/        Streamlit replay viewer
tests/      pytest suite (sandbox tests need bubblewrap)
docs/       PLAN.md (tasks, decisions), final results, figures, slides, viewer mockup
```
