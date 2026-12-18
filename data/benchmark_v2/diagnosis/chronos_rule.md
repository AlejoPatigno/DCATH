# Pretrained baseline on D1-D3 (Chronos-2): rule

Written on 2026-12-18, before any Chronos-2 forecast of D1, D2 or D3 exists. Added after the planned comparisons, so every result is **reported, not decided on**, whatever its direction.

- **Model:** `amazon/chronos-2` with `chronos-forecasting==3.0.0`, zero-shot, on CPU, univariate, one history per series. Input: the same 36 or 48 known months that every other arm reads. Output: the 5%, 50% and 95% quantiles of each of the next 12 months.
- **From months to the annual total:** the model gives one distribution per month and no joint distribution. The annual quantiles are the sums of the monthly quantiles (months move together). This choice was fixed earlier on other M4 series (`fm.txt`, 1,199 series): it scored best among independent, lag-1 and fully dependent months.
- **Arms:** (1) *Chronos-2 raw*: the summed 90% band. (2) *Conformal Chronos-2*: centre = sum of medians, unit = half width of the summed band, with the halves, calibration cells and conformal rank of every other added arm (`posthoc_baselines.py`).
- **Measures:** mean 90% relative interval score, coverage, misses, width, on D1, D2 and D3; mean relative production cost of arm 2 on D3 at r = 1, 2, 4, 9. DCATH (equal weights) against each arm with the paired bootstrap of `posthoc_baselines.py` (95%, 4,000 resamples, seed 1).
- **Caution fixed beforehand:** the report of Chronos-2 lists M4 Monthly in its pretraining data, so D1 can flatter it. M5 and Dominick's are not listed there.
