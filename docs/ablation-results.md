# Ablation results (2026-12-03)

The multi-agent system, run three ways on 9 race/driver pairs:
- **normal:** event-driven routing with ready-made analysis tools.
- **fixed:** every agent on every lap (ablation 1).
- **code:** `run_python` and the shared library instead of the analysis tools (ablation 2).

All runs use GPT-6 Luna on seed 0, with the final Strategist instructions (see the PLAN decisions log,
2026-12-03).

Every run is scored against the real strategy replayed through the same simulator with the same seed.
"vs real" is race time against that reference (negative = faster); "place" is the finishing place with the
real strategy's place in brackets. Zandvoort and Monza (both red flags) were rerun after the red-flag
simulator fix.

## Summary (8 pairs, Marina Bay HAD excluded)

| Version | Mean vs real | Median vs real | Faster than real | Same or better place | Mean places | Mean stops | LLM calls | Tokens (in + out) |
|---|---|---|---|---|---|---|---|---|
| normal | +3.9 s | +0.1 s | 4/8 | 6/8 | +0.62 | 1.38 | 1,319 | 4.5M |
| fixed  | −1.1 s | +0.1 s | 3/8 | 7/8 | −0.12 | 1.50 | 4,373 | 13.8M |
| code   | +4.1 s | +1.8 s | 2/8 | 5/8 | +0.62 | 1.50 | 2,092 | 6.3M |

Token totals cover all 9 pairs.

## Every run

| Pair | normal | fixed | code | Real strategy (in-laps) |
|---|---|---|---|---|
| Budapest LEC | P5 (P5), −2.9 s, [14, 43] | P5 (P5), −1.6 s, [38, 57] | P5 (P5), −7.1 s, [18, 44] | [16, 36, 56] |
| Madrid LEC | P4 (P4), +0.3 s, [51] | P4 (P4), +0.1 s, [50] | P4 (P4), +0.4 s, [52] | |
| Marina Bay NOR | P4 (P4), −0.1 s, [33] | P4 (P4), +0.2 s, [30] | P4 (P4), −0.1 s, [33] | |
| Monza NOR | P10 (P7), +28.5 s, [31] | P7 (P7), +0.0 s, [3] | P9 (P7), +22.2 s, [26] | [3] (red flag) |
| Spa HAM | P7 (P7), +4.6 s, [15] | P7 (P7), +0.4 s, [18] | P7 (P7), +7.6 s, [21] | |
| Spa COL | P13 (P13), −3.4 s, [19] | P10 (P13), −12.8 s, [20] | P13 (P13), +0.4 s, [16] | |
| Spielberg PIA | P4 (P4), −1.4 s, [26, 53] | P4 (P4), −0.0 s, [16, 26, 53] | P5 (P4), +3.1 s, [26, 50] | [19, 42] |
| Zandvoort RUS | P5 (P3), +5.7 s, [34, 52] | P5 (P3), +4.7 s, [35, 56] | P5 (P3), +6.6 s, [26, 35, 54] | [2, 17, 40] (red flag) |
| *Marina Bay HAD (excluded)* | *P12 (P10), lapped, [19]* | *P12 (P10), lapped, [29]* | *P12 (P10), lapped, [29]* | *none (data)* |

## Reading it

- **All three versions are about as good as the real teams.** Medians are within 2 s, and most runs finish
  in the real strategy's place.
- **Fixed routing is slightly best on the mean, at about 3x the tokens of event routing.** Its lead comes
  mostly from two races, Spa COL and Monza.
- **At Monza, event routing reacted to the red flag but stayed out.** The red flag did trigger a routing
  round, but the agents treated it only as an undercut question and didn't take the nearly free tyre change.
  Fixed routing took it and matched the real team. The Strategist's instructions name SC/VSC as cheap stops
  but not red flags.
- **Code mode is the weakest.** It's 4.1 s slower on the mean and uses about 40% more tokens than the
  ready-made tools.
- **Zandvoort:** no version took the red-flag change, even after the simulator fix. The real team changed
  tyres under the red flag, and all three versions lost two places.

## Caveats

- **One seed, 8 pairs:** these differences are indications, not significance.
- **Marina Bay HAD is excluded.** The data has an unrecorded tyre change on lap 1, then a 61-lap soft stint.
  The reference meets the two-compound rule for free, so every system pays for a real stop and gets lapped.
- **Lapped runs are scored on place only.** `eval/run.py` subtracts race times over different lap counts.
- **Silverstone and Baku were not used.** Both finished under a safety car: the order freezes and finish
  times pin to the car ahead, so strategies can't be told apart (seen in the pilot).
- **The pilot ran on the earlier instructions**, so this sweep doesn't reuse its runs.
