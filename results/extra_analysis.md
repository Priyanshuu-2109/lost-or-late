## Extra analysis (exploratory)

Planned in `docs/extra_analysis_plan.md` before any result existed. It cannot change the main conclusion.

| | All test questions (main test) | Right in English | Wrong in English |
|---|---|---|---|
| Questions | 700 | 396 | 304 |
| Accuracy, english | 56.6% | 100.0% | 0.0% |
| Accuracy, devanagari | 46.0% | 70.2% | 14.5% |
| Accuracy, romanized | 34.3% | 45.5% | 19.7% |
| Accuracy gap (points) | 11.7 (95% interval 7.6 to 15.9) | 24.7 (95% interval 18.7 to 30.6) | -5.3 (95% interval -10.5 to -0.3) |
| Margin gap | 2.90 (95% interval 1.93 to 3.85) | 6.80 (95% interval 5.44 to 8.11) | -2.17 (95% interval -3.30 to -1.05) |
| Gap unstable | no | no | yes |
| A | 0.13 (95% interval 0.06 to 0.22) | 0.12 (95% interval 0.08 to 0.17) | 0.08 (95% interval -0.11 to 0.24) |
| B | 0.30 (95% interval 0.20 to 0.46) | 0.02 (95% interval -0.03 to 0.07) | -0.83 (95% interval -1.90 to -0.46) |
| B wrong word | 0.33 (95% interval 0.22 to 0.49) | 0.04 (95% interval -0.02 to 0.09) | -0.86 (95% interval -1.97 to -0.48) |
| C | 0.11 (95% interval -0.19 to 0.37) | -0.32 (95% interval -0.55 to -0.14) | -1.64 (95% interval -3.99 to -0.83) |
| C equal depth | -0.35 (95% interval -0.80 to -0.07) | -0.39 (95% interval -0.64 to -0.20) | -0.50 (95% interval -1.61 to -0.01) |
| C wrong word | 0.00 (95% interval -0.36 to 0.28) | -0.32 (95% interval -0.56 to -0.13) | -1.30 (95% interval -3.30 to -0.55) |
| B minus wrong word | -0.03 (95% interval -0.05 to -0.01) | -0.01 (95% interval -0.02 to -0.00) | 0.03 (95% interval -0.00 to 0.09) |
| Late effect | 0.91 (95% interval 0.58 to 1.40) | 0.90 (95% interval 0.68 to 1.17) | 0.88 (95% interval 0.31 to 1.85) |
| Output of the decision rule | Inconclusive | Word identity at these positions is not the main problem | Inconclusive |

The groups are defined by English accuracy, so that row is 100% or 0% by construction. Differences between the groups were not tested.
