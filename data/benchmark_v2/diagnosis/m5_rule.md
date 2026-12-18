# Second public collection: M5 demand totals

Written on 2026-12-15, before any M5 data was read into a result. Nothing below changes after the run starts. Feature document: `odd/tasks/icmd-annual-total-case.md` (T8).

## Why

The hybrid was trained and confirmed only on M4 monthly series, which are mostly macro, industry and finance series. This test asks whether the same model, unchanged, holds on retail demand.

## Data

- Kaggle competition `m5-forecasting-accuracy`, file `sales_train_evaluation.csv` (daily unit sales of 3,049 Walmart items in 10 stores, 2011-01-29 to 2016-05-22). It is read on Kaggle only and never downloaded.
- Each item's sales are summed over the 10 stores and over calendar months. Only full months are kept: 2011-02 to 2016-04, 63 months.
- **Test year (o = 0):** 2015-05 to 2016-04. **Calibration year (o = 1):** 2014-05 to 2015-04.
- **Items:** positive mean, and sales in at least 90% of the 48 months 2011-05 to 2015-04. This is measured only on months before the test year.
- **Known history at the test origin:** 36 and 48 months; each item's score is the mean of the two. At the calibration origin only 36 months exist (the data start in 2011-02), so calibration uses 36 months.

## Model

The hybrid's weights and width are the model trained on the o = 1 cells of the 4,499 M4 confirmation series (`kaggle_out_confirm/confirm_cells.pkl`), five seeds averaged. It is the same model as the ICMD case. **Nothing of the model is fitted on M5.** The forecasters are ETS (AICc over four forms, 1,000 paths), Theta and the last-year total, as in `pool_fit.py`.

## Arms

These are the same as `confirm_rule.md`. All are 90% intervals for the 12-month total, calibrated with the same split conformal quantile:

1. hybrid (tested);
2. simple rule (Theta plus or minus s times z);
3. mean rule;
4. ETS own interval, scaled;
5. ETS own interval, raw (reported only).

**Calibration.**
- *Primary:* each arm's quantile comes from M5's own o = 1 errors. The items are split in two halves (seed 2026), and each half is calibrated on the other half's o = 1 errors, so no item calibrates itself.
- *Reported:* the quantiles carried over from M4 unchanged. This measures pure transfer.

## Measure and decision (H1 on demand data)

The score is the interval score at 90% divided by the item level, with a 95% bootstrap interval of the ratio of mean scores over items (4,000 resamples, seed 1).

Against the simple rule:
- *supported* if the ratio minus one and its 95% upper bound are both below zero and the hybrid's coverage is between 87% and 93%;
- *refuted* if the lower bound is above zero;
- *inconclusive* otherwise.

The same rule is applied against the mean rule. Both comparisons are reported whatever the outcome.

## Production cost (H3 on demand data)

The quantity is the centre plus the calibrated tau = r / (r + 1) quantile of signed errors times the unit, for r in {1, 2, 4, 9}. One item's cost is (excess + r times shortage) / level, averaged over the four ratios.

The decision arms are:
- the simple rule with the same calibration;
- the textbook safety stock: the last-year total plus Phi^-1(tau) times sqrt(12) times the standard deviation of the monthly seasonal-naive errors over the known history.

Each comparison uses the three outcomes above with a Bonferroni-corrected 97.5% interval (two comparisons). H3 is supported on M5 only if it is supported against both. KRR is not run here, because tuning it per item is out of reach for about 3,000 items; the ICMD case carries that comparison.

## What this does not settle

- It covers one retailer and one test year.
- Item totals over 10 stores are smoother than the demand of one plant.
- Intermittent items (sales in fewer than 90% of months) are excluded.
