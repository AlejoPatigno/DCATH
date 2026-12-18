"""KRR retuned at each forecast origin (task T3 of icmd-annual-total-case).

For each (series, origin): run optimize_krr's search on the known months only,
refit the chosen configuration on all of them, forecast 12 months recursively as
krr_icmd_forecast.py does (ceiling included) and record the totals.
Env: SMOKE=1 (tiny run), PANEL (panel.csv path), OUT (output dir).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# IMPORTS-BEGIN (the builder inlines optimize_krr.py instead of this block)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from optimize_krr import (CONFIGS, MAX_LAG, a_nivel, construir_matriz, crear_scorer,
                          limpiar, nombres_features, pipeline, rejilla, seleccionar_1se)
# IMPORTS-END

warnings.filterwarnings("ignore")
PART, NPARTS = None, 3  # BUILDER: one Kaggle kernel per part (jobs[PART::NPARTS])
M4_VALUES = None  # BUILDER: replaced in run.py by {id: 60 values = v[-72:-12]}
FACTOR_TECHO = 1.5   # krr_icmd_forecast.FACTOR_TECHO (optimize_krr uses the same literal)
ORIGINS = ["2022-12", "2023-02", "2023-12", "2024-02"]
MIN_SPAN, MIN_NONZERO = 36, 0.75
_PARENTS = Path(__file__).resolve().parents
REPO = _PARENTS[3] if len(_PARENTS) > 3 else Path(".")  # on Kaggle the script sits at /kaggle/src/script.py


def search_and_forecast(y: pd.Series, horizon: int = 12) -> dict:
    """y: known months (DatetimeIndex, MS). Search + refit + recursive forecast."""
    techo = FACTOR_TECHO * float(y.to_numpy(float).max())
    best = None
    for cfg in CONFIGS:  # same loop as optimizar_por_serie, with no hold-out (N_TEST=0)
        tabla = construir_matriz(y, cfg)
        cols = nombres_features(tabla)
        obj = (tabla["y"] - tabla["ancla"] if cfg.diff else tabla["y"]).to_numpy()
        mu, sd = float(obj.mean()), float(obj.std() or 1.0)
        extras = np.column_stack([tabla["ancla"].to_numpy(), np.full(len(tabla), mu),
                                  np.full(len(tabla), sd), np.full(len(tabla), techo)])
        X, z = np.column_stack([tabla[cols].to_numpy(), extras]), (obj - mu) / sd
        bus = GridSearchCV(pipeline(), rejilla(), scoring=crear_scorer(cfg),
                           cv=TimeSeriesSplit(n_splits=6, test_size=2), n_jobs=1)
        bus.fit(X, z)
        params, cv = seleccionar_1se(bus)
        if best is None or cv < best["cv"]:
            best = dict(cv=cv, cfg=cfg, params=params, cols=cols, X=X, z=z, mu=mu, sd=sd)
    cfg, cols, mu, sd = best["cfg"], best["cols"], best["mu"], best["sd"]
    est = pipeline().set_params(**best["params"]).fit(best["X"], best["z"])
    hist, fc = y.copy(), []
    for _ in range(horizon):  # recursive, as KRRPorSerie.pronosticar
        date = hist.index[-1] + pd.DateOffset(months=1)
        aux = hist.copy()
        aux.loc[date] = 0.0  # placeholder, never a feature
        row = construir_matriz(aux, cfg).loc[[date]]
        ex = np.array([[row["ancla"].iloc[0], mu, sd, techo]])
        pred = float(a_nivel(est.predict(np.column_stack([row[cols].to_numpy(), ex])), ex, cfg)[0])
        hist.loc[date] = pred
        fc.append(pred)
    return dict(config={"name": cfg.nombre, **limpiar(best["params"])}, cv_mae=best["cv"], fc=fc)


def job(sid, source, origin, known, target, span=None):
    """known/target: Series with DatetimeIndex. Asserts no target month is known."""
    t0 = time.time()
    assert len(target) == 12 and known.index.max() < target.index.min()
    assert len(known.index.intersection(target.index)) == 0
    assert target.index[0] == known.index[-1] + pd.DateOffset(months=1)
    out = dict(series=sid, source=source, origin=origin, n_known=len(known), span=span,
               naive_total=float(known.to_numpy(float)[len(known) - 12:].sum()),
               actual_total=float(target.to_numpy(float).sum()))
    try:
        r = search_and_forecast(known)
        out.update(r, fc_total=float(sum(r["fc"])))
    except Exception as e:  # keep the other jobs; the error is recorded
        out["error"] = repr(e)
    out["seconds"] = time.time() - t0
    return out


def wide_set(wide: pd.DataFrame, cohort: set, origin: str) -> dict:
    """{product: span} using only months up to origin."""
    known = wide.loc[:origin]
    res = {}
    for p in known.columns:
        v = known[p].to_numpy(float)
        nz = np.flatnonzero(v != 0)
        if len(nz) == 0:
            continue
        span = len(v) - nz[0]
        ok = span >= MIN_SPAN and v.mean() > 0 and len(nz) / span >= MIN_NONZERO
        if ok or p in cohort:
            res[p] = int(span)
    return res


def load_m4_local():
    """500 public M4 series: {id: v[-72:-12]} (the 12 last values are never read)."""
    d = pickle.load(open(REPO / "data/benchmark_v2/diagnosis/kaggle_out_confirm/confirm_cells.pkl", "rb"))
    cells = {}
    for i, l, o in d:
        cells.setdefault(i, set()).add((l, o))
    ids = sorted(i for i, c in cells.items() if len(c) == 4 and {(36, 0), (36, 1), (48, 0), (48, 1)} == c)
    pick = np.sort(np.random.default_rng(2026).choice(len(ids), 500, replace=False))
    ids = [ids[k] for k in pick]
    tr = pd.read_csv(REPO / "data/raw/m4/Monthly-train.csv", index_col=0)
    te = pd.read_csv(REPO / "data/raw/m4/Monthly-test.csv", index_col=0)
    out = {}
    for i in ids:
        v = np.concatenate([tr.loc[i].dropna().to_numpy(float), te.loc[i].dropna().to_numpy(float)])[-72:]
        out[i] = [float(x) for x in v[:-12]]  # v[-72:-12]
    return out


def main():
    smoke = os.environ.get("SMOKE") == "1"
    import glob  # Kaggle's dataset mount path varies (e.g. /kaggle/input/datasets/<owner>/<slug>/)
    found = sorted(glob.glob("/kaggle/input/**/panel.csv", recursive=True))
    local = str(REPO / "data/raw/icmd/anon/panel.csv")
    panel_path = os.environ.get("PANEL") or (found[0] if found else local)
    print("panel:", panel_path, "| found under /kaggle/input:", found, flush=True)
    assert os.path.exists(panel_path), "panel.csv not found"
    out_dir = Path(os.environ.get("OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "out_krr"))
    out_dir.mkdir(parents=True, exist_ok=True)
    pan = pd.read_csv(panel_path)
    wide = pan.pivot(index="month", columns="product", values="units").sort_index()
    wide.index = pd.to_datetime(wide.index + "-01")
    wide = wide.asfreq("MS").fillna(0.0)
    cohort = set(pan.loc[pan["cohort19"], "product"])
    assert len(cohort) == 19 and len(wide) == 62

    jobs, counts = [], {}
    origins = ORIGINS[:2] if smoke else ORIGINS
    for o in origins:
        ws = wide_set(wide, cohort, o)
        counts[o] = dict(wide=len(ws), cohort=sum(p in cohort for p in ws),
                         span48=sum(s >= 48 for s in ws.values()))
        print(f"origin {o}: {counts[o]}", flush=True)
        prods = sorted(ws)[:2] if smoke else sorted(ws)
        o_end = pd.Timestamp(o + "-01")
        known_idx = wide.index[wide.index <= o_end]
        tgt_idx = wide.index[(wide.index > o_end)][:12]
        for p in prods:
            jobs.append((p, "icmd", o, wide.loc[known_idx, p], wide.loc[tgt_idx, p], ws[p]))

    m4 = M4_VALUES if M4_VALUES is not None else load_m4_local()
    idx = pd.date_range("2000-01-01", periods=60, freq="MS")  # synthetic months (start dates unavailable)
    for i in (sorted(m4)[:2] if smoke else sorted(m4)):
        v = pd.Series(np.asarray(m4[i], float), index=idx)
        jobs.append((i, "m4", "m4_o1", v.iloc[:48], v.iloc[48:], None))
    if PART is not None:
        jobs = jobs[PART::NPARTS]
    print(f"jobs: {len(jobs)}  part: {PART}  cpus: {os.cpu_count()}", flush=True)

    t0 = time.time()
    res = Parallel(n_jobs=os.cpu_count(), verbose=5)(delayed(job)(*j) for j in jobs)
    errs = [r for r in res if "error" in r]
    print(f"done {len(res)} jobs in {time.time() - t0:.0f}s, errors: {len(errs)}; "
          f"mean seconds/job: {np.mean([r['seconds'] for r in res]):.1f}")
    with open(out_dir / f"krr_origins{'' if PART is None else f'_part{PART}'}.pkl", "wb") as f:
        pickle.dump(dict(results=res, wide_counts=counts, min_span=MIN_SPAN), f)
    print("wrote", out_dir / f"krr_origins{'' if PART is None else f'_part{PART}'}.pkl")


if __name__ == "__main__":
    main()
