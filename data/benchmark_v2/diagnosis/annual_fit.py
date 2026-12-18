"""Annual totals for series never used before: not in series_v2 (development, evaluation) nor in the diagnosis series. Exception: Tourism has only 6 unused series, so its 130 diagnosis series come back and do not decide. ETS with one free choice of trend and season, at 2 origins.
Saves what every calibration arm needs: observed sum, simulated quantiles, seasonal flag, and simple measures of the known months."""
import sys, time; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, 'experiments'); from lib import *; from pathlib import Path; from joblib import Parallel, delayed
from year_fit import one; from experiments.build_series_v2 import eligible_series, SERIES_PATH
def cell(y, l, o, k):
    e = len(y) - 12 * o; h, S = y[e-12-l:e-12], y[e-12:e].sum(); r = one(h, k)
    if r is None or not h.std(): return None
    s = np.abs(h[12:] - h[:-12]).mean() * 12; return dict(S=S, mid=np.median(r[1]), half=(np.quantile(r[1], .95) - np.quantile(r[1], .05)) / 2, kind=r[3], z=s, step=np.abs(np.diff(h)).mean() * 12, level=np.abs(h).mean() * 12, years=np.abs(np.diff(h.reshape(-1, 12).sum(1))).mean(), last=h[-12:].sum())
def m4(used, n, g):
    """Read n unused M4 series straight from the files: the general loader dates all 48,000 of them."""
    a, b = (pd.read_csv(f'data/raw/m4/Monthly-{x}.csv', index_col=0) for x in ('train', 'test')); out = {}
    for k in (a.index[j] for j in g.permutation(len(a))):
        v = np.concatenate([a.loc[k].dropna().to_numpy(float), b.loc[k].dropna().to_numpy(float)])[-120:]
        if ('m4', k) not in used and len(v) >= 60 and (v > 0).all(): out[k] = v
        if len(out) == n: return out
if __name__ == '__main__':
    used = set(map(tuple, pd.read_csv(SERIES_PATH, dtype=str)[['dataset', 'series_id']].drop_duplicates().to_numpy())) | {(r['dataset'], r['id']) for r in load(sys.argv[1]) if r['dataset'] != 'tourism'}; g = np.random.default_rng(7); J = []; n = int(sys.argv[2])
    for d in ('m3', 'm4', 'tourism'):
        A = {k: v for k, v in (m4(used, n, g) if d == 'm4' else eligible_series(d, Path('data/raw'))).items() if (d, k) not in used and len(v) >= 60 and (np.asarray(v) > 0).all()}; ids = sorted(A); ids = [ids[j] for j in g.permutation(len(ids))[:n]]; print(d, 'available', len(A), 'taken', len(ids), flush=True)
        J += [((d, k), np.asarray(A[k], float), l, o) for k in ids for l in (24, 36, 48, 60) for o in (0, 1) if len(A[k]) >= l + 24]
    t = time.time(); out = Parallel(n_jobs=8, batch_size=16)(delayed(cell)(y, l, o, q) for q, (_, y, l, o) in enumerate(J)); R = {(*k, l, o): r for (k, _, l, o), r in zip(J, out) if r}; print(len(J), 'fits', round(time.time() - t), 's; dropped', len(J) - len(R))
    if n > 50: pickle.dump(R, open(sys.argv[1] + '/annual.pkl', 'wb'))
