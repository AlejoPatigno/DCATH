"""Centre and interval of the next 12-month total for the strong rivals, at two origins, on M4 series never used before (decide) and 500 M3 series already used in annual.pkl (reported).
Rivals: ETS simulated; ETS sieve bootstrap with state replay (Zarpas and Gomez-Abejon 2026); cross-validated residual blocks of 3 months (Sabashvili 2606.16356, on ETS instead of ARIMA).
Point-only models: Theta and the total of the last year."""
import sys, time; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, 'experiments'); from lib import *; from joblib import Parallel, delayed; from annual_fit import m4, SERIES_PATH, eligible_series, Path
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel
FORMS = ((None, None), ('add', None), (None, 'add'), ('add', 'add'))
def ets(y, form): return ETSModel(y, trend=form[0], seasonal=form[1], seasonal_periods=12 if form[1] else None, damped_trend=bool(form[0])).fit(disp=False, maxiter=200)
def cell(y, l, o, seed, K=1000):
    warnings.filterwarnings('ignore'); e = len(y) - 12 * o; h, S = np.asarray(y[e-12-l:e-12], float), y[e-12:e].sum(); s = h.mean(); x = h / s; g = np.random.default_rng(seed); best = None
    if not h.std(): return None
    for form in FORMS:
        try:
            f = ets(x, form)
            if np.isfinite(f.aicc) and (best is None or f.aicc < best[0]): best = (f.aicc, f, form)
        except Exception: pass
    if best is None: return None
    f, form = best[1:]; out = {'S': S, 'level': s * 12, 'kind': form != FORMS[0], 'z': np.abs(h[12:] - h[:-12]).mean() * 12, 'step': np.abs(np.diff(h)).mean() * 12, 'hist': x[-36:]}
    def keep(n, sums): a, m, b = np.quantile(sums, [.05, .5, .95]) * s; out[n] = (a, m, b)
    keep('ets', np.asarray(f.simulate(12, anchor='end', repetitions=K, rng=g)).sum(0))
    r = np.asarray(f.resid); r = r - r.mean(); phi = float(np.clip(r[1:] @ r[:-1] / (r[:-1] @ r[:-1] + 1e-12), -.95, .95)); u = r[1:] - phi * r[:-1]; u -= u.mean(); E = np.empty((12, K)); last = np.full(K, r[-1])
    for t in range(12): last = phi * last + g.choice(u, K); E[t] = last
    keep('sieve', np.asarray(f.simulate(12, anchor='end', repetitions=K, random_errors=E)).sum(0))
    C = np.full((len(range(24, l - 2, 3)), 12), np.nan)
    for i, c in enumerate(range(24, l - 2, 3)):
        try: p = np.asarray(ets(x[:c], form).forecast(12)); n = min(12, l - c); C[i, :n] = x[c:c+n] - p[:n]
        except Exception: pass
    C = C - np.nanmean(C, 0); B = np.array([C[i, j:j+3] for i in range(len(C)) for j in range(10) if np.isfinite(C[i, j:j+3]).all()]); path = np.asarray(f.forecast(12)).sum()
    keep('blocks', path + B[g.integers(0, len(B), (K, 4))].sum((1, 2))) if len(B) else keep('blocks', np.full(K, path))
    try: out['theta'] = float(np.asarray(ThetaModel(x, period=12).fit().forecast(12)).sum()) * s
    except Exception: out['theta'] = out['ets'][1]
    out['last'] = h[-12:].sum(); return out
if __name__ == '__main__':
    p, n = sys.argv[1], int(sys.argv[2]); old = {k[:2] for k in pickle.load(open(p + '/annual.pkl', 'rb'))}
    used = set(map(tuple, pd.read_csv(SERIES_PATH, dtype=str)[['dataset', 'series_id']].drop_duplicates().to_numpy())) | {(r['dataset'], r['id']) for r in load(p)} | old | {('m4', k[0]) for k in pickle.load(open(p + '/annual_confirm.pkl', 'rb'))}
    Y = {('m4', k): v for k, v in m4(used, 5 * n, np.random.default_rng(23)).items() if len(v) >= 72}; Y = dict(list(Y.items())[:3 * n]); assert not set(Y) & used
    A = eligible_series('m3', Path('data/raw')); Y |= {k: np.asarray(A[k[1]], float) for k in [k for k in sorted(old) if k[0] == 'm3' and len(A[k[1]]) >= 72][:n]}
    J = [(k, l, o) for k in Y for l in (36, 48) for o in (0, 1)]; t = time.time(); out = Parallel(n_jobs=8, batch_size=8)(delayed(cell)(Y[k], l, o, q) for q, (k, l, o) in enumerate(J)); R = {(*k, l, o): r for (k, l, o), r in zip(J, out) if r}
    print({d: sum(k[0] == d for k in Y) for d in ('m3', 'm4')}, len(J), 'cells', round(time.time() - t), 's; dropped', len(J) - len(R)); pickle.dump(R, open(p + ('/layer.pkl' if n > 50 else '/layer_try.pkl'), 'wb'))
