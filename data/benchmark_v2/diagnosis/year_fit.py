"""Forecast of the next 12 months and of their sum from only L months, at two origins: before the test year and one year earlier."""
import sys, time; sys.path.insert(0, sys.argv[1]); from lib import *
from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
def one(y, seed):
    """Additive ETS chosen by AICc (as Zarpas 2026), 1000 simulated paths."""
    warnings.filterwarnings('ignore'); y = np.asarray(y, float); best = None; s = np.abs(y).mean() or 1
    for tr, sea in ((None, None), ('add', None), (None, 'add'), ('add', 'add')):
        try:
            f = ETSModel(y / s, trend=tr, seasonal=sea, seasonal_periods=12 if sea else None, damped_trend=bool(tr)).fit(disp=False, maxiter=200)
            if np.isfinite(f.aicc) and (best is None or f.aicc < best[0]): best = (f.aicc, f, bool(tr or sea))
        except Exception: pass
    if best is None: return None
    sim = np.asarray(best[1].simulate(12, anchor='end', repetitions=1000, rng=np.random.default_rng(seed))) * s
    return np.asarray(best[1].forecast(12)) * s, sim.sum(0), np.quantile(sim, [.05, .5, .95], axis=1), best[2]
if __name__ == '__main__':
    rows = load(sys.argv[1]); t = time.time(); print(one(rows[0]['y'].iloc[-48:-12], 0)[0][:3], flush=True)
    jobs = [(i, l, o) for i, r in enumerate(rows) for l in (24, 36, 48, 60) for o in (0, 1) if len(r['y']) >= l + 12 + 12 * o]
    cut = lambda i, l, o: rows[i]['y'].iloc[len(rows[i]['y']) - 12 - 12 * o - l:len(rows[i]['y']) - 12 - 12 * o]
    out = Parallel(n_jobs=6)(delayed(one)(cut(*j), k) for k, j in enumerate(jobs)); pickle.dump(dict(zip(jobs, out)), open(sys.argv[1] + '/year.pkl', 'wb')); print(len(jobs), 'fits', round(time.time() - t), 's; failed', sum(o is None for o in out))
