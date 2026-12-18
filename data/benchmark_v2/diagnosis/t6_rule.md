# In-year update of the 12-month total: public test (H5, Problem 3 of `icmd_rule.md`)

Written on 2026-12-15, before any result of this test exists. Nothing below is changed after the run starts. Code: `t6_data.py` (series and cell), `t6_kernel.py` (test), `t6_build.py` -> `kaggle_t6/run.py`.

## Data

- **4,500 public M4 monthly series never used in any earlier result.** Eligible: at least 72 months and positive values in the last 72. Excluded: every M4 id found in `experiments/series_v2.csv.gz`, in any pickle or npz under the diagnosis folder (the pool, the learning curve, the confirmation, the ablation, the KRR origins, the foundation-model keys, the earlier annual and layer sets, the paths of the diagnosis series), and in the id lists embedded in every `kaggle_*/run.py`. Exclusion is by id string, so it also drops a few M4 ids that collide with Tourism ids; that only makes the set more conservative. From the remainder, drawn with a fixed seed (2027, permutation, first 4,500). If fewer than 4,500 were eligible, all would be taken; this did not happen. The kernel embeds the excluded ids and asserts that none is in the fresh set.
- Only the last 72 months of each series are used. The test year is the last 12 months (origin o = 0). The year before (o = 1) is the only data used to train and calibrate.
- Known history before the target year: L = 36 and 48 months. Each series' score is the mean over the two.

## Update point and target

After k = 3, 6, 9 months of the target year are known. Target: the remaining total R = sum of months k+1..12 of the target year, so that year total = known k months + R (proposal Eq. 12). The interval for the year total is the known months plus the interval for R; its score and coverage equal those of R (the kernel asserts this).

## Forecasters at each k

Refit on all L + k known months, forecast the remaining 12 - k months. Same code as `pool_fit.light`, extended with the horizon (`light_h` in `t6_data.py`; `pool_fit.py` is not edited).

- ETS, AICc over four forms, 1,000 simulated paths: the 5%, 50% and 95% of the simulated sum over the remaining horizon.
- Theta, summed over the remaining horizon.
- Last year: the sum of the same calendar months one year earlier (months k+1..12 of the year before the target year).

## Level and unit

- Level of R: 12 x mean of the L + k known months, scaled by (12 - k) / 12. Centres, widths and R are divided by it before the layer sees them.
- z: mean absolute year-on-year change over the L + k known months x 12, scaled by (12 - k) / 12 (`icmd_rule.md`, Problem 3). The other inputs (ETS width, dispersion of the centres, mean of the centres, step, form, L = 48) are those of `confirm_kernel.py`.

## Arms, at each k

1. **Hybrid (tested):** one rule per k. Convex weights over the three centres and a log-linear width over the seven inputs, trained on the 90% interval score on the o = 1 cells, five seeds averaged, then the split conformal quantile of |error| / width. **One model per k**, trained at that k.
2. **Naive update (reference, decides):** Theta centre plus or minus s x z_k, with s the calibrated 90% quantile of |error| / z_k.
3. **Mean rule (reported):** mean of the three centres plus or minus s x z_k.
4. **Hybrid with equal weights (reported):** centre weights fixed at 1/3, width learned and trained as the hybrid.

## Splitting

As in `confirm_rule.md`. The series are split into two halves with seed 2026. For each half in turn: the other half's o = 1 cells are split 70% / 30% (seed 2026 + half); the 70% trains the hybrid, the 30% calibrates every arm; the test is this half's o = 0 cells. Every series is tested once, at every k, with the same split at every k. A series enters only if all cells (both L, three k, both origins) exist.

## Measure

- Interval score at 90% of the year-total interval (width + 20 x shortfall) divided by the annual level, which is 12 x mean of the L known months **before the target year** (so the scale is the same at every k). Coverage, mean width (same unit) and the shares of misses above and below are reported at each k and each arm.
- Bootstrap: 95% interval over series, 4,000 resamples, seed 1, the same resamples at every k.

## Decision, hybrid against naive update

The statistic is the mean over k = 3, 6, 9 of (mean hybrid score / mean naive score - 1), with the hybrid's coverage averaged over k.

- **Supported:** the statistic is below zero, its 95% upper bound is below zero, and the hybrid's coverage (averaged over k) is between 87% and 93%.
- **Refuted:** its 95% lower bound is above zero.
- **Inconclusive:** anything else.

Per-k results (same statistic at one k), the hybrid against the mean rule and against equal weights, and the mean rule against naive update are reported with the same three outcomes. They do not decide.

## Model export

The kernel also trains, for each k, the hybrid on the o = 1 cells of **all** fresh series (both L, five seeds) and saves its parameters (A, B, b of each seed) with the input normalisation (mu, sd) in `t6_model.pkl`, and the cells in `t6_cells.pkl`. The private ICMD step can then apply these models locally to ICMD series with the same `prep`; the models are not fitted on ICMD.

## What this does not test

ICMD (descriptive, with no decision, in `icmd_rule.md`), series below 72 months, M3, Tourism, and any rival other than the three arms above.
