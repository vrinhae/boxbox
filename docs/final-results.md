# Final results (2026-12-05)

All systems ran on the eval harness's pairs (`python -m eval.run`).
- **Pairs:** 21, from the 7 races after GPT-6 Luna's training cutoff that didn't finish under a safety car.
  Each race gives three classified drivers, from the front, middle and back of the order.
- **Seeds:** 0, 1 and 2.
- **Runs:** 63 per system.
- **Model:** GPT-6 Luna. Multi-agent runs use event routing with the analysis tools.

Every run is scored against the **real strategy replayed through the same simulator with the same seed**.
- **vs real:** race time against that reference; negative = faster.
- **Place:** change in finishing place against the reference; negative = better.
- **Runs whose lap count differs from the reference** (one of them lapped) are scored on place only. That's
  the gap between "runs" and "timed".
- **Runs that broke the two-compound rule** (a disqualification in F1) are counted but scored on neither time
  nor place, the harness rule (`eval.run.write_summary`, PLAN decision 2026-12-04).

Raw rows: [final-results-runs.jsonl](final-results-runs.jsonl) (one line per run). Summary: [final-results-summary.csv](final-results-summary.csv).

**Code:** branch `agents/cliff-rule` (#46).
- The AI systems (final8) ran on `36b5c0e`.
- The single agent with the same rules ran on `e2fd648` (results: [final-results-single-with-rules.jsonl](final-results-single-with-rules.jsonl));
  that prompt was then taken back out (see "The single agent with the same rules").
- The no-LLM baselines and the reference ran on `3cba494`. The only later change is in `agents/multi.py`,
  which they don't use.

**What changed since the 2026-12-04 results:** the simulator and the agents were rebuilt, so every number
here replaces the earlier ones. All of it is in the PLAN decisions log.
- **Simulator on real laps:** our car drives its real laps, adjusted only where its strategy differs. The
  real strategy now reproduces all 9 races exactly; before, the median error per race was 1.6–10.7 s.
- **Real traffic stays with the real position:** when our car is elsewhere on track, it no longer pays for
  the real car's traffic.
- **Agents:**
  - version B instructions: a free red-flag stop, a full plan search and a 10 s margin;
  - lap flags (dirty air, battles, blue flags) and a cliff check on clean-air laps only;
  - traffic in plan search;
  - starting tyre numbers from last year's race at the same track;
  - "too close to call" while the stop cost is still assumed;
  - no green-flag stop in the first 15% of the race without damage, a cliff or SC/VSC.

## Summary

| System | Timed / runs | Mean vs real | Median vs real | Faster than real | Same or better place | Mean place change | Mean stops | Two-compound rule broken |
|---|---|---|---|---|---|---|---|---|
| **multi_agent** | 55 / 63 | **−2.5 s** | **−0.6 s** | **53%** | **87%** | **+0.05** | 1.59 | 0 |
| optimiser (no LLM) | 54 / 63 | −2.2 s | 0.0 s | 46% | 86% | +0.14 | 1.67 | 0 |
| single_agent | 53 / 63 | −0.6 s | 0.0 s | 42% | 78% (of 59) | +0.20 | 1.54 | 4 (not scored) |
| rule_based | 50 / 63 | +4.7 s | +3.8 s | 36% | 46% | +1.03 | 1.81 | 0 |
| real (reference) | 63 / 63 | 0 | 0 | — | 100% | 0 | 1.67 | 0 |
| *single_agent, same rules as multi* | *7 / 63* | *+51.5 s* | *+37.7 s* | *0%* | *0%* | *+6.49* | *8.46* | *0* |
| *multi_agent, version A (before the fixes)* | *0 / 63* | *—* | *—* | *—* | *0%* | *+7.62* | *9.97* | *0* |

The single agent is the version without the multi-agent system's rules. The two rows in italics are the
same agent with those rules added to its prompt, and the multi-agent system as it was before any fix found in
these races (version A); see below.

**Paired comparisons** (same race, driver and seed). Wilcoxon signed-rank on the time difference, ties dropped.
The last p averages each driver's three seeds first, so the 21 pairs aren't counted three times; the number in
brackets is the driver pairs left once ties are dropped.

| Pair | Timed for both | Mean diff | Median diff | Faster / slower / same | p (runs) | p (driver pairs) | Places ahead / behind |
|---|---|---|---|---|---|---|---|
| **multi vs single** | 53 | **−2.1 s** | 0.0 s | 20 / 12 / 21 | **0.036** | 0.135 (14) | 11 / 3 (of 59) |
| multi vs optimiser | 54 | −0.1 s | 0.0 s | 16 / 15 / 23 | 0.98 | 0.79 (13) | 6 / 1 |
| multi vs rules | 45 | −5.6 s | −0.6 s | 25 / 13 / 7 | 0.045 | 0.24 (14) | 31 / 4 |
| single vs optimiser | 53 | +2.0 s | 0.0 s | 8 / 14 / 31 | 0.014 | 0.052 (12) | 2 / 5 (of 59) |
| optimiser vs rules | 44 | −4.4 s | −1.7 s | 22 / 16 / 6 | 0.18 | 0.50 (13) | 31 / 9 |

## Cost

Calls and tokens over all 63 runs per system, priced at GPT-6 Luna's $0.10 / $0.50 per million tokens in / out:

| System | LLM calls | Per run | Tokens in | Tokens out | Cost | Per run |
|---|---|---|---|---|---|---|
| single_agent | 6,929 | 110 | 23.8M | 0.84M | $2.80 | $0.044 |
| multi_agent | 10,772 | 171 | 36.3M | 3.83M | $5.55 | $0.088 |
| single_agent, same rules | 8,507 | 135 | 21.9M | 0.26M | $2.33 | $0.037 |
| multi_agent, version A | 18,764 | 298 | 26.6M | 1.28M | $3.30 | $0.052 |

The multi-agent system costs about twice as much as the single agent: about 4 cents more per race, for a
2.1 s mean gain on the runs both finished legally, and no broken tyre rules. Event routing keeps most laps free of agent calls.

## By race

Median time vs real (s):

| Race | multi_agent | single_agent | optimiser | rule_based |
|---|---|---|---|---|
| Budapest | −11.1 | −14.2 | −14.0 | −10.4 |
| Madrid | 0.0 | 0.0 | 0.0 | +30.8 |
| Marina Bay | +0.9 | 0.0 | −0.7 | +7.4 |
| Monza | 0.0 | +4.5 | 0.0 | +35.5 |
| Spa | +2.2 | +5.1 | −0.4 | +5.1 |
| Spielberg | −7.1 | +0.2 | +0.2 | −12.3 |
| Zandvoort | +0.4 | −2.1 | +2.2 | +1.6 |

Mean place change:

| Race | multi_agent | single_agent | optimiser | rule_based |
|---|---|---|---|---|
| Budapest | −1.00 | −0.89 | −1.00 | −0.67 |
| Madrid | −0.33 | −0.33 | −0.33 | +1.33 |
| Marina Bay | 0.00 | 0.00 | 0.00 | +0.89 |
| Monza | 0.00 | +0.78 | 0.00 | +3.67 |
| Spa | +1.11 | +1.11 | +1.00 | +1.22 |
| Spielberg | −0.22 | +0.44 | +0.44 | −0.33 |
| Zandvoort | +0.78 | +0.40 | +0.89 | +1.11 |

## Rival Modeler against real teams' stops

`python -m eval.rival_score logs/`, on the 63 multi-agent runs. Each prediction is "probability this car pits
in the next 3 laps"; rivals drive their real laps, so the outcome is a real team's stop.
- **Predictions:** 6,754.
- **Tyre model:** a logistic regression on tyre age, compound, laps left, stops so far, whether only one dry
  compound has been used (the tyre rule) and SC/VSC/red, fitted leaving one race out.

| Predictor | Brier (lower is better) | AUC (0.5 = guessing) |
|---|---|---|
| Rival Modeler, as said | 0.182 | **0.72** |
| Rival Modeler, recalibrated (other races) | **0.096** | 0.70 |
| Tyre model | 0.097 | 0.65 |
| Base rate | 0.099 | — |

**Calibration** (said → happened): 5% → 4%, 19% → 11%, 42% → 14%, 63% → 17%, 84% → 26%.
- It saw 374 of 591 real stops coming (p ≥ 0.5 within the 3 laps before).
- 1,522 of its 1,951 "likely" calls had no stop.
- **Reading:** it ranks which cars will stop better than the tyre model, but its numbers run hot.
  Recalibrated, it's the best of the four.

## Reading it

- **The multi-agent system beats the single agent, but not significantly once seeds are averaged.**
  - On the runs both finished legally it's faster in 20 against 12 and finishes ahead in 11 against 3
    (p = 0.036 per run; 0.135 with each driver's seeds averaged, so it may not hold on new races).
  - The single agent also broke the two-compound rule in 4 of 63 runs (a disqualification in F1); the
    multi-agent system never did. Those runs aren't in its time or place numbers.
- **The single agent with the same rules collapsed.** It didn't get the version-B rules above (they live in
  the multi-agent roles), so we reran it with all of them in its prompt and the same early-stop guard. It got
  much worse: 8.5 stops a race and 6.5 places lost on average, lapped in 56 of 63 runs.
  - In Madrid HUL, plan_search showed no more stops was best by 16-20 s from lap 36, and it boxed on laps 37,
    39, 41 and 43, giving its previous call's reason each time ("fresh tyres needed... undercut imminent").
  - The rules help only with the structure around them: the committed plan and the Engineer's check are
    what stop a stop being repeated. The headline uses the single agent without the rules, the stronger of
    the two.
- **The multi-agent system beats the real teams on median and mean** (−0.6 s, −2.5 s), and keeps or
  improves its place in 87% of runs.
- **It matches the optimiser but doesn't beat it** (16 faster, 15 slower, p = 0.98).
  - The Strategist starts from plan_search, so the two finish level in 23 of 54 timed runs.
  - Where the agents depart from it (rival threats, undercut covers), they win as often as they lose: Spielberg
    PIA −4.2 and −6.4 s where the optimiser was +5.5 and +9.2 s; Marina Bay NOR +3.1 s.
- **The single agent is worse than the optimiser** (p = 0.014 per run, 0.052 with seeds averaged), and
  the multi-agent system matches it: the structure (a committed plan, a search tool as the starting point, an
  engineer that checks) is what makes the LLM competitive.
- **Spa costs every system 3–5 s on the mean,** almost all of it HAM: about +10 s in every system. That's a
  model limit, not a decision difference: the optimiser and the agents pick the same one-stop for him.

## How we got here: failures found in the logs

Each fix came from reading a losing run's log. Each one was fixed generally, not for that race.

| Failure (race) | Cause | Fix | Effect |
|---|---|---|---|
| Real strategy replayed P5 instead of winning (Monza ANT) | The simulator drove every lap from the model | Our car drives its real laps, adjusted for strategy | Real strategy reproduces all 9 races exactly |
| Softs at a free red-flag stop, then a second stop: +35 s (Monza NOR) | Generic tyre numbers before any data | Start from last year's race at the track | Hards to the flag, as the real team did |
| VSC stop that looked 2.2 s faster lost 2 s and 3 places (Monza NOR) | Stop cost never measured (all stops under the red flag) | Too close to call while the stop cost is assumed | 0.0 s; the optimiser's 6 Monza runs went from +10–13 s to 0 |
| Extra stop for a false cliff: +8 s (Marina Bay HAD) | Real traffic copied into a clean-air lap | Real traffic stays with the real position | One stop, −1.6 s |
| Healthy softs boxed on lap 9: +7 s (Budapest LEC) | A tyre life guessed with no data, then defended by the committed plan | No guessing; no green-flag stop in the first 15% without a reason | 16/39/56, −2.0 to −3.1 s |
| Red-flag laps read as being stuck in traffic (Monza) | Traffic check didn't skip neutralised laps | SC/VSC/red laps flagged as such | Correct traffic report |

**Version A on the final simulator.** To measure how much the fixes are fitted to these races, we reran the
agents as they were before any of them (`agents/` and `tools/` from `74915a1`, on the final simulator and harness
at `c418a14`; rows in [final-results-version-a.jsonl](final-results-version-a.jsonl)). They don't work there:
10.0 stops a race, every run lapped, 7.6 places lost on average. Two things compound:
- Version A was built on the old simulator, whose lap times came from the model and were smooth. Its pace-drop
  trigger (last lap 0.7 s off the recent pace) fires on ordinary traffic in real lap times, and a pace drop lets
  the Engineer box off-plan. A new set of tyres then sets off the next one: Spielberg PIA stopped on laps 9, 11,
  13, 15 and 17.
- With no 10 s bar, the Strategist moves a planned stop to the next lap for a vague reason ("undercut risk")
  and it's accepted.

So the fixes were needed to work on real lap times at all, not only fitted to these races, but this rerun can't
say how much of B's result is fitted. That stays an open caveat.

**Bias warning.** These fixes were found on the same 7 races we report.
- They're general rules, not race-specific settings. Each was checked on the optimiser (no LLM) or the real
  data, not only on the run that exposed it. For example, last year's numbers: 26 runs faster, 8 slower,
  p = 0.0006. The early-stop rule would have allowed 186 of the real teams' 191 green-flag stops.
- Even so, the final numbers are likely a little optimistic for unseen races.

## Figures

Made by `python -m eval.plots` from the rows above and the Cost and ablation tables (`docs/figures/`, PNG and PDF):

| Figure | Shows |
|---|---|
| ![](figures/time_vs_real.png) | Every timed run's race time against the real strategy, per system, with median and interquartile range. The single agent with the same rules isn't plotted (7 timed runs); a caption gives its stops and laps down. |
| ![](figures/places.png) | Share of runs finishing ahead of, level with, or behind the real strategy. |
| ![](figures/race_heatmap.png) | Median time against the real strategy per race and system: every system gains in Budapest, and the simple rules lose 31–36 s in Madrid and Monza. |
| ![](figures/paired.png) | Multi-agent against single agent on the same race, driver and seed: 20 faster, 12 slower, 21 the same. |
| ![](figures/cost.png) | LLM cost per run against median time; the baselines cost nothing. |
| ![](figures/ablation.png) | Event routing, fixed routing and code mode (earlier agents and simulator, 8 pairs, seed 0) and their tokens. |

## Caveats

- **Only 3 seeds.** The seed varies the simulator's noise, not the LLM, so the run-to-run variation of the
  LLM itself is only partly sampled.
- **Everything is measured in our simulator.**
  - The real strategy replays exactly, but other strategies are adjusted with a fitted tyre model.
  - The tyre model can't see damage, so a real cliff stays in the real laps.
  - Traffic for a different position comes from a model, not from what happened. That model charges more
    than real traffic: the real strategy run as if it were off its real position finishes +3.5 s median
    (+5.7 s mean) behind itself. So any strategy that leaves the real position starts behind, and "beats the
    real teams" is, if anything, an underestimate.
- **Fixes found on the test races** (above). The agents before those fixes (version A) don't work on the
  final simulator, so there's no fixed-before-results number to compare with.
- **Last year's tyre numbers include wet races' wear.** A 2025 race with wet tyres gives no stop cost, but its
  dry-tyre wear and offsets are still used (Spa, Silverstone). Skipping those races entirely would be cleaner.
- **The ablations** (fixed routing, code mode with the shared function library) ran on an earlier version
  of the agents and simulator, on a 9-pair, 1-seed set: [ablation-results.md](ablation-results.md). Their
  absolute numbers aren't comparable with these.
