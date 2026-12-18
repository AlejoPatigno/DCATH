# Confirmation of the one-rule hybrid for the next 12-month total

Written on 2026-12-15, before any result of this test exists. Nothing below is changed after the run starts.

## Data

- The 4,500 public M4 monthly series packed for the Kaggle learning-curve run (`kaggle_pool/run.py`, seed 31, at least 72 months, none used in any earlier result).
- Their last 12 months were never read into a result. They are the test year (origin o = 0).
- The year before the last one (o = 1) is the only data used to train the layer and to calibrate every arm.
- Known history: 36 and 48 months. Each series' score is the mean of the two.

## Forecasters

ETS chosen by AICc among four forms (1,000 simulated paths, 5% and 95% of the simulated total), Theta, and the total of the last 12 known months. Same code as `pool_fit.py`.

## Arms

All arms are 90% intervals for the total, centred and scaled as stated, and calibrated with the same split conformal quantile on the same calibration series.

1. **Hybrid (tested):** one rule. Convex weights over the three centres and a log-linear width over the seven inputs of `learn_curve.py`, trained on the 90% interval score, five seeds averaged, then the split conformal quantile of |error| / width.
2. **Simple rule (reference):** Theta centre plus or minus s times z, where z is the mean absolute year-on-year change times 12 and s is the 90% quantile of |error| / z.
3. **Mean rule (secondary reference):** mean of the three centres plus or minus s times z.
4. **ETS own interval, scaled (secondary reference):** ETS centre plus or minus q times its own half width, q from the calibration quantile.
5. **ETS own interval, raw (reported only).**

## Splitting

The series are split into two halves with a fixed seed (2026). For each half in turn: the other half's o = 1 cells are split 70% / 30% with a fixed seed; the 70% trains the hybrid, the 30% calibrates every arm; the test is this half's o = 0 cells. Every series is tested once.

## Measure

Interval score at 90% divided by the series level (12 times the mean of the known history). Coverage, mean width, and the share of misses above and below are reported for every arm. A 95% bootstrap interval of the ratio of mean scores is taken over series (4,000 resamples, seed 1).

## Decision for the hybrid against the simple rule

- **Supported:** the ratio of mean scores minus one is below zero, its 95% upper bound is below zero, and the hybrid's coverage is between 87% and 93%.
- **Refuted:** the 95% lower bound is above zero.
- **Inconclusive:** anything else.

The comparison against the mean rule decides whether the learned part adds anything beyond averaging the three centres, with the same three outcomes. It is reported whatever the primary outcome is.

## What this does not test

A second collection, short series below 36 months, and the rivals of Sabashvili, the global quantile model and the bias-corrected Zarpas method. These are later tests.
