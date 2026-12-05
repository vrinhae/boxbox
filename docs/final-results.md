# Final results (2026-12-04)

All five systems ran on the eval harness's pairs: `python -m eval.run`, #41.
- **Pairs:** 21, from the 7 races after GPT-6 Luna's training cutoff that didn't finish under a safety car.
  Each race gives three classified drivers, from the front, middle and back of the order.
- **Seeds:** 0, 1 and 2.
- **Runs:** 63 per system, 315 in all.
- **Model:** GPT-6 Luna, with the final Strategist instructions and the red-flag simulator fix. Multi-agent
  runs use event routing with the analysis tools.

Every run is scored against the **real strategy replayed through the same simulator with the same seed**.
- **vs real:** race time against that reference; negative = faster.
- **Place:** change in finishing place against the reference; negative = better.
- **Runs whose lap count differs from the reference** (one of them lapped) are scored on place only. That's
  the gap between "runs" and "timed".

Raw rows: [final-results-runs.jsonl](final-results-runs.jsonl) (one line per run). Summary: [final-results-summary.csv](final-results-summary.csv).

**Code:** the sweep ran on `data/get-state` at `cc27ca8` (#41), merged locally with `agents/multi-agent` at
`e636c22` (local merge `1e44c54`), on Linux (WSL). The rows predate the harness's `compounds` and
`rule_broken` columns (`b41c6fa`). A separate check read the ego's compound on every lap of all 315 logs:
no run finished a dry race on one compound, so no row would be flagged.

## Summary

| System | Timed / runs | Mean vs real | Median vs real | Faster than real | Same or better place | Mean place change | Mean stops |
|---|---|---|---|---|---|---|---|
| optimiser (no LLM) | 55 / 63 | +2.0 s | +2.4 s | 40% | 62% | +0.40 | 1.75 |
| **multi_agent** | 54 / 63 | +4.4 s | **+1.5 s** | 39% | **65%** | +0.63 | 1.59 |
| single_agent | 58 / 63 | +6.7 s | +4.4 s | 33% | 62% | +0.76 | 2.22 |
| rule_based | 50 / 63 | +11.8 s | +6.7 s | 28% | 52% | +0.71 | 1.71 |
| real (reference) | 63 / 63 | 0 | 0 | — | 100% | 0 | 1.67 |

**Multi-agent against single agent, paired** (same race, driver and seed; 52 pairs timed for both):
- The multi-agent system is **2.6 s faster on the mean** (median 2.5 s) and faster in 62% of pairs.
- Over all 63 paired runs, including ones scored on place only, it finishes ahead in 27% and behind in 21%.
- Wilcoxon signed-rank test on time: **p = 0.14**, so not significant at 3 seeds.

**Reproducibility:**
- The rule-based baseline and the real-strategy reference match Aidan's harness run run for run.
- The optimiser picks different stop laps in 10 of 63 runs (e.g. Spielberg LIN s1: [22, 38, 52] here, [22, 46]
  on his Mac). That moves its mean by about 0.1 s: +1.95 s here vs his +1.86 s; median +2.42 vs +2.17 s.
- Current `main` gives the same result as this sweep on this machine. So the difference is between
  machines, not commits: floating-point differences flip near-tied plans.

## Cost

Calls and tokens over all 63 runs per system, priced at GPT-6 Luna's $0.10 / $0.50 per million tokens in / out:

| System | LLM calls | Per run | Tokens in | Tokens out | Cost | Per run |
|---|---|---|---|---|---|---|
| single_agent | 7,863 | 125 | 27.9M | 1.15M | $3.36 | $0.053 |
| multi_agent | 9,511 | 151 | 28.8M | 3.71M | $4.73 | $0.075 |

The multi-agent system makes about 20% more calls than the single agent. Event routing means most laps
call no agent at all, so it costs only about 40% more, for a 2.6 s mean gain. The ablations
([ablation-results.md](ablation-results.md)) put fixed routing at about 3x the tokens of event routing.

## By race

Median time vs real (s):

| Race | multi_agent | single_agent | optimiser | rule_based |
|---|---|---|---|---|
| Budapest | −7.9 | −3.1 | −11.1 | −3.6 |
| Madrid | +8.8 | +10.8 | 0.0 | +44.0 |
| Marina Bay | +14.9 | +5.9 | +3.1 | +17.6 |
| Monza | +19.2 | +17.0 | +15.7 | +38.3 |
| Spa | +0.4 | +0.9 | +13.2 | +3.0 |
| Spielberg | −2.0 | +0.5 | −2.0 | −1.3 |
| Zandvoort | +3.8 | +13.5 | +1.7 | +5.1 |

Mean place change:

| Race | multi_agent | single_agent | optimiser | rule_based |
|---|---|---|---|---|
| Budapest | −0.44 | −0.33 | −1.11 | −0.33 |
| Madrid | +0.78 | +0.56 | +0.33 | +1.56 |
| Marina Bay | +1.11 | +0.44 | +0.67 | +1.22 |
| Monza | +3.22 | +2.67 | +2.22 | +2.22 |
| Spa | −0.56 | −0.33 | +0.22 | −0.33 |
| Spielberg | −0.11 | +0.56 | +0.33 | −0.11 |
| Zandvoort | +0.44 | +1.78 | +0.11 | +0.78 |

## Reading it

- **The multi-agent system beats the single agent.** It's faster on the mean and the median, and in most
  paired runs. It also stops far less often: 1.59 stops against 2.22. The committed plan and the routing
  stop the single agent's habit of over-stopping. The edge is consistent but not significant yet (p = 0.14).
- **The multi-agent system has the best median and keeps the most places**, but the plain optimiser has
  the better mean. LLM agents don't clearly beat simple optimisation on time. Their advantage is fewer bad
  outliers than the single agent and rule-based baseline, and decisions you can read.
- **Nothing beats the real teams overall.** All systems are 1.5–7 s behind on the median.
- **Monza hurts every system, by 15–38 s.** It had a red flag on lap 3, where the real teams changed tyres
  for free. The systems mostly stay out (see `docs/ablation-results.md`: the Strategist's instructions name
  SC/VSC as cheap stops, but not red flags).
- **Marina Bay is the multi-agent system's worst race** (+14.9 s median). It was rebuilt after the lap-1
  stint fix in #41. In one run, the Strategist planned hard tyres in a race where nobody ran them; that's
  fixed (`e636c22`), and the run was redone.

## Figures

Made by `python -m eval.plots` from the rows above and the Cost and ablation tables (`docs/figures/`, PNG and PDF):

| Figure | Shows |
|---|---|
| ![](figures/time_vs_real.png) | Every timed run's race time against the real strategy, per system, with median and interquartile range. |
| ![](figures/places.png) | Share of runs finishing ahead of, level with, or behind the real strategy. |
| ![](figures/race_heatmap.png) | Median time against the real strategy per race: Monza (red flag) costs everyone. |
| ![](figures/paired.png) | Multi-agent against single agent on the same race, driver and seed. |
| ![](figures/cost.png) | LLM cost per run against median time; the baselines cost nothing. |
| ![](figures/ablation.png) | Event routing, fixed routing and code mode (8 pairs, seed 0) and their tokens. |

## Caveats

- **Only 3 seeds.** The seed varies the simulator's noise, not the LLM, so the run-to-run variation of the
  LLM itself is only partly sampled.
- **Everything is measured in our simulator.** Times include its error; see `sim.validate` in PLAN.md,
  where median error per race is 1.6–10.7 s after the fixes. Scoring against the real strategy in the same
  simulator cancels part of that error.
- **Ablations (fixed routing, code mode)** were run on a separate 9-pair, 1-seed set:
  [ablation-results.md](ablation-results.md).
