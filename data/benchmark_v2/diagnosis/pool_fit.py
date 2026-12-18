"""Training pool for the learned layer: ETS, Theta and last-year total on many M4 series never used before, ONLY for the year before the last one (o = 1). The last year of these series is never read into a result.
Known history of 36 and 48 months, as in layer_fit.py, without the two slow rivals (sieve, blocks)."""
import sys, time; sys.path.insert(0, sys.argv[1]); from layer_fit import *
def light(y, l, seed, o=1, K=1000):
    warnings.filterwarnings('ignore'); e = len(y) - 12 * o; h, S = np.asarray(y[e-12-l:e-12], float), y[e-12:e].sum(); s = h.mean(); x = h / s; best = None
    if not h.std(): return None
    for form in FORMS:
        try:
            f = ets(x, form)
            if np.isfinite(f.aicc) and (best is None or f.aicc < best[0]): best = (f.aicc, f, form)
        except Exception: pass
    if best is None: return None
    f, form = best[1:]; v = np.asarray(f.simulate(12, anchor='end', repetitions=K, rng=np.random.default_rng(seed))).sum(0); out = {'S': S, 'level': s * 12, 'kind': form != FORMS[0], 'z': np.abs(h[12:] - h[:-12]).mean() * 12, 'step': np.abs(np.diff(h)).mean() * 12, 'ets': tuple(np.quantile(v, [.05, .5, .95]) * s), 'last': h[-12:].sum()}
    try: out['theta'] = float(np.asarray(ThetaModel(x, period=12).fit().forecast(12)).sum()) * s
    except Exception: out['theta'] = out['ets'][1]
    return out
if __name__ == '__main__':
    p, n = sys.argv[1], int(sys.argv[2]); seen = lambda f: {tuple(k[:2]) for k in pickle.load(open(f'{p}/{f}.pkl', 'rb'))}
    used = set(map(tuple, pd.read_csv(SERIES_PATH, dtype=str)[['dataset', 'series_id']].drop_duplicates().to_numpy())) | {(r['dataset'], r['id']) for r in load(p)} | seen('annual') | seen('layer') | {('m4', k[0]) for k in pickle.load(open(p + '/annual_confirm.pkl', 'rb'))}
    Y = {k: v for k, v in m4(used, int(1.3 * n), np.random.default_rng(31)).items() if len(v) >= 72}; Y = dict(list(Y.items())[:n]); assert not {('m4', k) for k in Y} & used
    J = [(k, l) for k in Y for l in (36, 48)]; t = time.time(); out = Parallel(n_jobs=8, batch_size=16)(delayed(light)(Y[k], l, q) for q, (k, l) in enumerate(J)); R = {('m4', k, l, 1): r for (k, l), r in zip(J, out) if r}; print(len(Y), 'series', len(J), 'cells', round(time.time() - t), 's; dropped', len(J) - len(R)); pickle.dump(R, open(p + ('/pool.pkl' if n > 50 else '/pool_try.pkl'), 'wb'))
