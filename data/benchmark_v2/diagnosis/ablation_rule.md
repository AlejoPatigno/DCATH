# Ablation of the one-rule hybrid: which part carries the gain

Written on 2026-12-15, before any result of this test exists. Nothing below changes after the run starts. It answers the r02 review (W3): the confirmation changed the weights and the width at once, so it cannot say which part carries the gain.

## Data, splitting, calibration and measure

These are the same as `confirm_rule.md`, on the same cells (`kaggle_out_confirm/confirm_cells.pkl`, 4,499 series):
- The same two halves (seed 2026).
- The same 70% / 30% train / calibrate split of the other half (seed 2026 + h).
- The same five training seeds.
- The same split conformal quantile.
- The same interval score at 90% divided by level.
- The same bootstrap over series (4,000 resamples, seed 1).

No forecaster is refitted, because the cells already hold ETS, Theta and the last-year total.

## Arms

All arms are trained with the same `train` routine and the same interval-score loss as the hybrid.

1. **Hybrid:** learned convex weights and a learned log-linear width over the seven inputs, as in the confirmation. It is re-run here so every arm shares one execution.
2. **C1 alone (learned width, equal weights):** the weights are fixed at one third each (not trained), and only the width exp(b + X B) is learned.
3. **C2 alone (learned weights, fixed unit):** the weights are learned, and the width is exp(b) times z, the simple rule's unit. Only the scalar b and the weights are trained, and the conformal quantile is taken on |error| / z.
4. **Simple rule:** Theta plus or minus s times z.
5. **Mean rule:** the mean of the three centres plus or minus s times z.

## Decisions

Each comparison has three outcomes:
- *supported* if the ratio of mean scores minus one and its 95% upper bound are both below zero, and the tested arm's coverage is between 87% and 93%;
- *refuted* if the lower bound is above zero;
- *inconclusive* otherwise.

The comparisons are:
1. C1 alone against the simple rule. Does a learned width alone beat the one-number rule?
2. C2 alone against the simple rule. Do learned weights alone beat it?
3. The hybrid against C1 alone. Do the learned weights add anything to the learned width?
4. The hybrid against C2 alone. Does the learned width add anything to the learned weights?

## Fixed interpretation

- **The learned error unit (C1) stands as a contribution** only if comparison 1 is supported. If comparison 1 is not supported and comparison 2 is, the proposal's title and C1 are rewritten around the learned combination.
- **A part is redundant** in the full rule if its comparison with the hybrid (3 for the weights, 4 for the width) is inconclusive or refuted. That is reported as such.

## What this does not test

Removing individual inputs from the width: r01 measured two of them. Other datasets: M5 is a separate test (`m5_rule.md`).
