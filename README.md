# DCATH: annual totals from short monthly series

Code behind the results of "Conformal Prediction Intervals for Annual Demand Totals from Short Monthly Series with a Cross-Series Width Unit".
The scripts are in `data/benchmark_v2/diagnosis/`. No data is included.

| Experiment | Question | Scripts | Data |
| --- | --- | --- | --- |
| Confirmation | Learned-weight hybrid against the simple and mean rules | `confirm_*` | D1 |
| Ablation | Learned width alone (equal weights) and learned weights alone | `ablation_*` | D1 |
| M5 transfer | Confirmation model on retail items | `m5_*` | D1, D2 |
| E1 | 90% interval score against re-tuned Zarpas | `e1_*` | D1, D2 |
| E2 | Calibration of cost-ratio quantiles | `e2_*` | D1, D2 |
| E3 | Interval score and production cost | `e3_*`, `dominicks_data.py` | D1, D2, D3 |
| E4 | Product risk ranking | `e4_icmd.py`, `t5_risk.py`, `t4_production.py` | D1, D4 |
| E5 | Company production quantities | `e5_icmd.py`, `t4_production.py`, `krr_origin*.py`, `/optimize_krr.py` | D1, D4 |
| E6 | In-year update | `t6_*` | 4,500 other M4 series |
| E7 | Pooled mid-year bias correction | `e7_*` | D3 |

`*_rule.md` are the decision rules written before each run. The confirmation rule tested learned weights; equal weights come from the later ablation on the same series.
`posthoc_baselines.py` scores the reference arms added after the planned comparisons (conformal ETS, constant unit, combined centre with the ETS unit, raw and conformal Zarpas).
`chronos_*` runs the pretrained model Chronos-2 zero-shot on D1-D3 and scores it, also after the planned comparisons. `chronos_rule.md` was written before its run; the `fm.txt` it names is an earlier exploratory log that is not included.
`review_checks.py` holds checks added after an internal review of the paper: no calibration, no limits on the centres, a zero floor, production cost on D2, coverage by group, medians, group resampling, the error of each centre, and D3 without the categories that have bridged weeks. `zarpas_scale_check.py` repeats the Zarpas tuning with the scale of the source paper. Both read the saved cells of the runs above and fit no forecaster again.
`width_unit_coefficients.json` holds the coefficients, means and standard deviations of the width unit for each D1 half and for the transfer model. They come from a retraining with the same code, seeds and data; its mean scores differ from the published ones by less than 0.2%.
`layer_fit.py`, `pool_fit.py`, `annual_fit.py`, `year_fit.py` and `lib.py` hold shared functions. From them, only `ets`, `FORMS` and `light` reach the final results. Their exploratory entry points are not supported here.

## Data

- **D1 and E6 (M4 monthly):** `Monthly-train.csv` and `Monthly-test.csv` in `data/raw/m4/`. `m4_ids.json` lists the 4,500 confirmation series, the 4,500 E6 series, and the ids that the E6 draw excluded.
- **D2 (M5):** `sales_train_evaluation.csv` and `calendar.csv` from the Kaggle competition. Set `M5_SALES` and `M5_CAL` to their paths.
- **D3 (Dominick's):** the movement files (`w*.zip`) and `upc*.csv` from the Kilts Center, in `data/raw/dominicks/`. Not redistributed here. `dominicks_gap_rule.md` is the rule for weeks missing from a whole category. It corrects the first version of this panel (2,015 products), which read those weeks as zero demand; E3, E7, the added arms and the checks were rerun on the corrected panel (1,275 products in 15 categories).
- **D4 (company panel):** confidential and not included. E4 and E5 run on a synthetic panel with `SMOKE=1`. The script that anonymised the panel and the company decision rules (`icmd_rule.md`) are not included either.

## Run

Use Python 3.12 or 3.13, install `requirements.txt` (CPU `torch` is enough), and run from the repository root, in this order. `D` is the scripts folder. Each `*_build.py` writes a self-contained `kaggle_<name>/run.py`; each `run.py` writes to `OUT`.

```bash
D=data/benchmark_v2/diagnosis
python $D/confirm_data.py $D ids      && OUT=$D/kaggle_out_confirm  python $D/kaggle_confirm/run.py
python $D/ablation_build.py $D        && OUT=$D/kaggle_out_ablation python $D/kaggle_ablation/run.py
python $D/m5_build.py $D              && OUT=$D/kaggle_out_m5       python $D/kaggle_m5/run.py
export E1_DATA=$D/kaggle_e1_data E3_DATA=$D/kaggle_e3_data E7_DATA=$D/kaggle_e3_data
python $D/e1_build.py $D              && OUT=$D/kaggle_out_e1       python $D/kaggle_e1/run.py
python $D/e2_build.py $D              && OUT=$D/kaggle_out_e2       python $D/kaggle_e2/run.py
python $D/dominicks_data.py catgap4_pre60
python $D/e3_build.py $D              && OUT=$D/kaggle_out_e3       python $D/kaggle_e3/run.py
python $D/t6_data.py $D ids && python $D/t6_build.py $D && OUT=$D/kaggle_out_t6 python $D/kaggle_t6/run.py
python $D/e7_build.py $D              && OUT=$D/kaggle_out_e7       python $D/kaggle_e7/run.py
python $D/posthoc_baselines.py   # after E3; also reads the confirmation and M5 cells
mkdir -p $D/kaggle_chronos && python $D/chronos_build.py $D && OUT=$D/kaggle_out_chronos M5_DIR=<folder with the M5 files> python $D/kaggle_chronos/run.py && python $D/chronos_score.py   # downloads Chronos-2
SMOKE=1 python $D/e4_icmd.py   # needs the confirmation run (first line)
SMOKE=1 python $D/e5_icmd.py   # needs the confirmation run (first line)
python $D/review_checks.py     # last: needs the confirmation, M5, E3, posthoc and Chronos-2 outputs
python $D/zarpas_scale_check.py
```

Create each `OUT` folder first. E1-E3, E6 and E7 originally took 24 to 90 minutes each on a four-core Kaggle CPU with Python 3.13 and torch 2.11. `SMOKE=1` runs a small subset that checks the code path, not the results.
`e*_kernel.sha256` and `t6_rule.sha256` record the hashes of the files that produced the reported results.

## License

MIT, see `LICENSE`. It covers the code only. The data keep the terms of their owners.
