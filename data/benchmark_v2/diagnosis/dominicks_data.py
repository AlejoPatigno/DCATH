"""Dominick's Finer Foods -> monthly chain-wide UPC totals (dataset D3, data preparation only).

Rule (protocol experiments-annual-totals-from-short-monthly-series-v01, D3):
  * rows with OK == 0 are dropped (manual p.10: flagged weeks are suspect and are not used);
  * units = MOVE (manual p.10: MOVE counts items sold, not bundles), summed over all stores per UPC and week;
  * each week is split evenly over its 7 days into calendar months (week w = start + 7 (w - 1), start 1989-09-14);
  * only calendar months whose every day lies in a week present in the data are kept;
  * eligible UPC: last 72 full months, positive mean, sales > 0 in >= 90% of those months.

Modes (argv[1]):
  strict    (default) the rule as written. Week 219 is OK=0 in every row of every category, so it is dropped and
            April 1993 is a partial month; the 72 months must then be contiguous full months.
  bridge219 DEVIATION for the operator to decide: week 219 is imputed as the mean of weeks 218 and 220 per UPC.
  bridge219_pre60  first D3 rule (superseded): bridge219 + eligibility on the 60 pre-test months. A week missing from one
            category only is read as zero demand.
  catgap4_pre60    D3 rule in use (dominicks_gap_rule.md): runs of up to 4 weeks missing from a category are bridged, categories
            with longer runs are dropped, eligibility on the 60 pre-test months -> dominicks_monthly_d3.pkl
Run: PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" python -I dominicks_data.py catgap4_pre60   (numpy + pandas, CPU).
"""
import datetime as dt
import os
import pickle
import sys
import time
import zipfile

import numpy as np
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(os.path.dirname(OUT)), "raw", "dominicks")
WEEK1 = dt.date(1989, 9, 14)  # manual p.21, week 1 starts 09/14/89
N_MONTHS = 72
MIN_SHARE = 0.9
MAX_GAP = 4  # longest run of weeks missing from a category that is bridged
# rows copied from the manual's decode table, pp.21-26
MANUAL_ROWS = [(1, "1989-09-14", "1989-09-20"), (16, "1989-12-28", "1990-01-03"), (100, "1991-08-08", "1991-08-14"),
               (200, "1993-07-08", "1993-07-14"), (277, "1994-12-29", "1995-01-04"), (323, "1995-11-16", "1995-11-22")]
CHUNK = 3_000_000


def week_start(w):
    return WEEK1 + dt.timedelta(days=7 * (int(w) - 1))


def missing_runs(present, first, last):
    """Runs (a, b) of weeks absent from `present` that overlap [first, last]; each run is returned whole."""
    miss = np.setdiff1d(np.arange(1, last + 1), present)
    runs = np.split(miss, np.flatnonzero(np.diff(miss) != 1) + 1) if len(miss) else []
    return [(int(r[0]), int(r[-1])) for r in runs if r[-1] >= first]


assert missing_runs([1, 2, 5, 6, 9], 4, 9) == [(3, 4), (7, 8)] and missing_runs([1, 2, 3], 1, 3) == []


def read_category(zpath):
    """Stream one movement zip -> weekly (UPC, WEEK) sums over OK rows, store-week keys, row counts."""
    parts, sw_any, sw_pos = [], [], []
    n = dict(rows=0, ok0=0, ok_other=0, neg=0, nan_move=0)
    with zipfile.ZipFile(zpath) as z:
        (info,) = z.infolist()
        with z.open(info) as f:
            for ch in pd.read_csv(f, usecols=["STORE", "UPC", "WEEK", "MOVE", "OK"], chunksize=CHUNK):
                n["rows"] += len(ch)
                n["ok0"] += int((ch["OK"] == 0).sum())
                n["ok_other"] += int((~ch["OK"].isin([0, 1])).sum())
                ch = ch[ch["OK"] == 1]
                n["nan_move"] += int(ch["MOVE"].isna().sum())
                n["neg"] += int((ch["MOVE"] < 0).sum())
                parts.append(ch.groupby(["UPC", "WEEK"])["MOVE"].sum())
                sw = ch.groupby(["WEEK", "STORE"])["MOVE"].sum()
                key = sw.index.get_level_values(0).to_numpy().astype(np.int64) * 1000 + \
                    sw.index.get_level_values(1).to_numpy().astype(np.int64)
                sw_any.append(np.unique(key))
                sw_pos.append(np.unique(key[sw.to_numpy() > 0]))  # per-chunk positivity; see report note
                if len(parts) >= 20:
                    parts = [pd.concat(parts).groupby(level=[0, 1]).sum()]
    wk = pd.concat(parts).groupby(level=[0, 1]).sum()
    return wk, np.unique(np.concatenate(sw_any)), np.unique(np.concatenate(sw_pos)), n


def build_calendar(max_week):
    """M[w-1, m] = share of week w falling in calendar month m (even split by day)."""
    last = week_start(max_week) + dt.timedelta(days=6)
    months, idx = [], {}
    y, m = WEEK1.year, WEEK1.month
    while (y, m) <= (last.year, last.month):
        idx[(y, m)] = len(months)
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    M = np.zeros((max_week, len(months)))
    for w in range(1, max_week + 1):
        for d in range(7):
            day = week_start(w) + dt.timedelta(days=d)
            M[w - 1, idx[(day.year, day.month)]] += 1 / 7
    return months, M


def month_days(y, m):
    return (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days


def main(mode="strict"):
    t0 = time.time()
    for w, s, e in MANUAL_ROWS:  # decode formula vs manual table
        assert week_start(w).isoformat() == s and (week_start(w) + dt.timedelta(days=6)).isoformat() == e, w

    cache = os.path.join(OUT, "dominicks_weekly_cache.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            weekly, sw_any, sw_pos, counts = pickle.load(f)
        print("loaded weekly cache", cache)
    else:
        weekly, counts, a_l, p_l = {}, {}, [], []
        for fn in sorted(os.listdir(RAW)):
            if not (fn.startswith("w") and fn.endswith(".zip")) or "(1)" in fn:
                continue
            cat = fn[1:-4].replace("_csv", "")
            t = time.time()
            wk, a, p, n = read_category(os.path.join(RAW, fn))
            weekly[cat], counts[cat] = wk, n
            a_l.append(a)
            p_l.append(p)
            ww = wk.index.get_level_values(1)
            print(f"{cat}: rows={n['rows']:,} ok0={n['ok0']:,} other_ok={n['ok_other']} neg={n['neg']} "
                  f"nan={n['nan_move']} upcs={wk.index.get_level_values(0).nunique()} "
                  f"weeks={ww.min()}-{ww.max()} ({time.time() - t:.0f}s)", flush=True)
        sw_any, sw_pos = np.unique(np.concatenate(a_l)), np.unique(np.concatenate(p_l))
        with open(cache, "wb") as f:
            pickle.dump((weekly, sw_any, sw_pos, counts), f)

    # week coverage: a week is present when any category has an OK row in it
    present = np.unique(np.concatenate([wk.index.get_level_values(1).unique().to_numpy() for wk in weekly.values()])
                        ).astype(int)
    max_week = int(present.max())
    gaps = sorted(set(range(int(present.min()), max_week + 1)) - set(present.tolist()))
    print("week range", int(present.min()), max_week, "| weeks with no row in any category:", gaps)
    covered = np.zeros(max_week)
    covered[present - 1] = 1
    imputed = []
    if mode.startswith(("bridge219", "catgap4")):
        imputed = gaps
        covered[np.array(gaps) - 1] = 1

    months, M = build_calendar(max_week)
    cov_days = np.rint(7 * covered @ M).astype(int)  # days of each month lying in a present week
    full = np.array([cov_days[i] == month_days(*ym) for i, ym in enumerate(months)])
    fidx = np.flatnonzero(full)
    brk = np.flatnonzero(np.diff(fidx) != 1)
    tail = fidx[brk[-1] + 1:] if len(brk) else fidx  # contiguous run of full months ending at the last full month
    print("full months:", len(fidx), months[fidx[0]], "->", months[fidx[-1]], "| non-full months inside:",
          [months[i] for i in range(fidx[0], fidx[-1]) if not full[i]])
    print("contiguous run ending at the last full month:", len(tail), months[tail[0]], "->", months[tail[-1]])
    win = tail[-N_MONTHS:] if len(tail) >= N_MONTHS else tail[:0]
    pre = win[: N_MONTHS - 12]  # months before the test year
    wide = tail[-(N_MONTHS + 12):] if len(tail) >= N_MONTHS + 12 else None

    ids, cats, vals, cnt, sums = [], [], [], {}, {}
    weeks_in = np.flatnonzero(M[:, win].sum(1) > 0) + 1  # weeks that overlap the 72 months
    bridged, dropped = {}, {}
    for cat, wk in weekly.items():
        upcs, ui = np.unique(wk.index.get_level_values(0).to_numpy(), return_inverse=True)
        w = wk.index.get_level_values(1).to_numpy().astype(int)
        W = np.zeros((len(upcs), max_week))
        np.add.at(W, (ui, w - 1), wk.to_numpy(dtype=float))
        if mode == "catgap4_pre60":
            runs = missing_runs(np.flatnonzero(W.sum(0) > 0) + 1, weeks_in[0], weeks_in[-1])
            if any(b - a + 1 > MAX_GAP for a, b in runs):
                dropped[cat] = runs
                cnt[cat] = dict(upcs=len(upcs), eligible=0, eligible_on_pretest60=0)
                continue
            bridged[cat] = runs
        else:
            runs = [(g, g) for g in imputed]
        for a, b in runs:  # mean of the weeks on both sides of the run
            W[:, a - 1:b] = ((W[:, a - 2] + W[:, b]) / 2)[:, None]
        if mode == "catgap4_pre60":
            assert (W[:, weeks_in - 1].sum(0) > 0).all(), cat  # no week of a kept category is empty
        Mo = W @ M  # all months, partial ones included
        tw, tm = W.sum(), Mo.sum()
        assert abs(tm - tw) <= 1e-9 * max(abs(tw), 1), (cat, tm, tw)  # day-split conserves mass
        rs, rm = W.sum(1), Mo.sum(1)
        assert np.all(np.abs(rm - rs) <= 1e-9 * np.maximum(np.abs(rs), 1)), cat
        sums[cat] = (tw, tm)
        X = Mo[:, win]
        if len(win) == 0:
            cnt[cat] = dict(upcs=len(upcs), eligible=0, eligible_on_pretest60=0)
            continue
        ok = lambda A: (A.mean(1) > 0) & ((A > 0).mean(1) >= MIN_SHARE)
        pre60 = mode.endswith("_pre60")  # criteria on the 60 months before the test year only
        elig = ok(Mo[:, pre]) if pre60 else ok(X)
        c = dict(upcs=len(upcs), eligible=int(elig.sum()), eligible_on_pretest60=int(ok(Mo[:, pre]).sum()), eligible_on_72=int(ok(X).sum()))
        if wide is not None:  # 84-month window, criteria on its first 72 months
            c["eligible_72_before_test"] = int(ok(Mo[:, wide[:N_MONTHS]]).sum())
        cnt[cat] = c
        for k in np.flatnonzero(elig):
            ids.append(f"{cat}:{upcs[k]}")
            cats.append(cat)
            vals.append(X[k])
    values = np.vstack(vals) if vals else np.zeros((0, N_MONTHS))
    assert values.shape == (len(ids), N_MONTHS) and np.isfinite(values).all()
    assert full[win].all()  # no partial month in a kept series
    assert len(ids) == len(set(ids)) == sum(c["eligible"] for c in cnt.values())

    # store churn: active stores per week (any OK row / positive units)
    wk_all, st_all = (sw_any // 1000).astype(int), (sw_any % 1000).astype(int)
    active = np.bincount(wk_all, minlength=max_week + 1)[1:]
    active_pos = np.bincount((sw_pos // 1000).astype(int), minlength=max_week + 1)[1:]
    churn = dict(active_any=active, active_pos=active_pos, n_stores_ever=int(np.unique(st_all).size),
                 store_first_week=pd.Series(wk_all).groupby(st_all).min().to_dict(),
                 store_last_week=pd.Series(wk_all).groupby(st_all).max().to_dict())
    months_cal = [dt.date(months[i][0], months[i][1], 1).isoformat() for i in win]
    meta = dict(rule="D3 of experiments-annual-totals-from-short-monthly-series-v01", week1=WEEK1.isoformat(),
                week_range=(int(present.min()), max_week), global_gap_weeks=gaps,
                last_week_end=(week_start(max_week) + dt.timedelta(days=6)).isoformat(),
                mode=mode, imputed_weeks=imputed, bridged_runs=bridged, dropped_categories=dropped, max_gap_weeks=MAX_GAP, contiguous_run=(len(tail), months[tail[0]], months[tail[-1]]),
                full_months=(months[fidx[0]], months[fidx[-1]], len(fidx)), data_quality=counts, mass_check=sums,
                eligibility_variants=cnt,
                test_year_months=months_cal[-12:], calibration_year_months=months_cal[-24:-12],
                decisions=["1. " + ("runs of up to 4 weeks missing from a category bridged by the per-UPC mean of the weeks on both sides, categories with longer runs dropped"
                                    if mode == "catgap4_pre60" else "week 219 bridged by the per-UPC mean of weeks 218 and 220"),
                           "2. eligibility (positive mean, sales > 0 in >= 90% of months) measured on the 60 months before the test year only; every kept series still has all 72 months 1991-05..1997-04, full and present",
                           "3. no store-churn adjustment (to be declared as a threat)"] if mode.endswith("_pre60") else [])
    out = dict(series_id=ids, category=cats, values=values, months=months_cal,
               counts_per_category={k: v["eligible"] for k, v in cnt.items()}, n_series=len(ids),
               store_churn=churn, meta=meta)
    name = {"strict": "dominicks_monthly.pkl", "catgap4_pre60": "dominicks_monthly_d3.pkl"}.get(mode, f"dominicks_monthly_{mode}.pkl")
    with open(os.path.join(OUT, name), "wb") as f:
        pickle.dump(out, f)

    print("\nmode", mode, "->", name)
    print("months kept:", (months_cal[0], months_cal[-1]) if months_cal else None, f"({len(months_cal)})")
    for k, v in dropped.items():
        print(f"  dropped {k}: runs of missing weeks {v}")
    for k, v in bridged.items():
        print(f"  bridged {k}: {v}")
    for k, v in cnt.items():
        print(f"  {k}: upcs={v['upcs']} eligible={v['eligible']} on_pretest60={v['eligible_on_pretest60']} "
              f"72_before_test={v.get('eligible_72_before_test')}")
    print("TOTAL eligible:", len(ids), "| criteria on 60 pre-test months:",
          sum(v["eligible_on_pretest60"] for v in cnt.values()), "| 72 months before test year:",
          sum(v.get("eligible_72_before_test", 0) for v in cnt.values()))
    print("runtime %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "strict")
