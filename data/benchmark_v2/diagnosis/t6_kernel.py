"""T6, public part: in-year update of the 12-month total at k = 3, 6, 9 known months, rule fixed beforehand in t6_rule.md. Fresh public M4 series; o = 1 trains and calibrates, o = 0 (last year) tests.
Also exports each k's hybrid trained on all fresh o = 1 cells (t6_model.pkl) for the private ICMD step."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE:  # internet is off in the kernel metadata: the pinned version is installed only if the index is reachable, else the preinstalled statsmodels runs
    try: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--retries', '0', '--timeout', '10', 'statsmodels==0.15.0'], check=True, timeout=180)
    except Exception as ex: print('pip install skipped:', type(ex).__name__, flush=True)
import base64, lzma, pickle, time, warnings, numpy as np, torch; from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel
import statsmodels; print('statsmodels', statsmodels.__version__, 'torch', torch.__version__, flush=True)
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time()
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
ids = g('ids').decode().split('|'); Y = unplane(g('H'), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100; used = set(g('used').decode().split('|'))
assert len(set(ids)) == len(ids) and not set(ids) & used, 'fresh set shares a series with an earlier set'; print(len(ids), 'fresh series,', len(used), 'ids used by earlier results, none shared', flush=True)
if SMOKE: ids, Y = ids[:30], Y[:30]
#CODE#
KS, LS = (3, 6, 9), (36, 48); J = [(i, l, k, o) for i in range(len(ids)) for l in LS for k in KS for o in (1, 0)]; print(len(J), 'cells', os.cpu_count(), 'cores', flush=True)
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(light_h)(Y[i], l, k, q, o) for q, (i, l, k, o) in enumerate(J)); R = {(ids[i], l, k, o): r for (i, l, k, o), r in zip(J, out) if r}
for (i, l, k, o), r in zip(J, out):  # data checks independent of the cell code
    if r: e = 72 - 12 * o; assert r['nfit'] == l + k and r['k'] == k and abs(r['year'] - Y[i][e-12:e].sum()) < 1e-6 and abs(r['known'] - Y[i][e-12:e-12+k].sum()) < 1e-6 and abs(r['known'] + r['S'] - r['year']) < 1e-6 * max(1, abs(r['year']))
print(len(J), 'cells', round(time.time() - t0), 's; dropped', len(J) - len(R), '; known months + remaining sum = year total, histories of l + k months: checked', flush=True); pickle.dump(R, open(OUT + '/t6_cells.pkl', 'wb'))
torch.set_num_threads(os.cpu_count()); q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]; tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
S = [s for s in ids if all((s, l, k, o) in R for l in LS for k in KS for o in (0, 1))]; n = len(S); print('series with all', len(LS) * len(KS) * 2, 'cells:', n, flush=True)
#PREP#
def prep(rows, l):
    g = lambda f: np.array([f(r) for r in rows], float); L = g(lambda r: r['level']); C = np.column_stack([g(lambda r: r['ets'][1]), g(lambda r: r['theta']), g(lambda r: r['last'])]) / L[:, None]; z = g(lambda r: r['z']) / L + 1e-4; w = g(lambda r: r['ets'][2] - r['ets'][0]) / 2 / L + 1e-4
    X = np.column_stack([np.log(w), np.log(z), np.log(C.std(1) + 1e-3), C.mean(1) - 1, np.log(g(lambda r: r['step']) / L + 1e-4), g(lambda r: r['kind']), np.full(len(L), l == 48)])
    return dict(X=X, C=np.clip(C, 0, 4), y=g(lambda r: r['S']) / L, z=z, w=w, L=L, fac=L / g(lambda r: r['ann']), kn=g(lambda r: r['known']), yr=g(lambda r: r['year']))
#/PREP#
class One(torch.nn.Module):
    def __init__(s, p, m, fix=False): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m), requires_grad=not fix); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))
loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C']))
def train(d, seed, fix=False):
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = One(a['X'].shape[1], a['C'].shape[1], fix); opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(3 if SMOKE else 300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m
def ensemble(ms, mu, sd):
    def f(d):
        with torch.no_grad(): o = [m(tt((d['X'] - mu) / sd), tt(d['C'])) for m in ms]
        return np.mean([x[0].numpy() for x in o], 0).astype(float), np.exp(np.mean([np.log(x[1].numpy()) for x in o], 0)).astype(float)
    return f
fit = lambda d, fix=False: (lambda mu, sd: (mu, sd, [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y'])), seed, fix) for seed in range(5)]))(d['X'].mean(0), d['X'].std(0) + 1e-9)
ARMS = ('hybrid', 'naive update', 'mean rule', 'hybrid equal weights'); res = {k: {a: np.zeros((5, n)) for a in ARMS} for k in KS}; perm = np.random.default_rng(2026).permutation(n); half = np.zeros(n, int); half[perm[n // 2:]] = 1; weights = {k: [] for k in KS}; chk = 0
for k in KS:
    rows = lambda idx, l, o: [R[S[i], l, k, o] for i in idx]
    for h in (0, 1):
        te = np.flatnonzero(half == h); other = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); c = int(.7 * len(other)); tr, ca = other[:c], other[c:]
        d = {x: np.concatenate([prep(rows(tr, 36, 1), 36)[x], prep(rows(tr, 48, 1), 48)[x]]) for x in ('X', 'C', 'y')}; mu, sd, ms = fit(d); _, _, me = fit(d, True); weights[k].append([torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms])
        UNIT = {'hybrid': ensemble(ms, mu, sd), 'hybrid equal weights': ensemble(me, mu, sd), 'naive update': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z'])}
        for l in LS:
            T, Q = prep(rows(te, l, 0), l), prep(rows(ca, l, 1), l)
            for a in ARMS:
                c1, u1 = UNIT[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = UNIT[a](T); lo, hi = c0 - s * u0, c0 + s * u0; y = T['y']; e = 1e-9
                assert np.all(((T['yr'] >= T['kn'] + lo * T['L'] - e * T['L']) & (T['yr'] <= T['kn'] + hi * T['L'] + e * T['L'])) == ((y >= lo - e) & (y <= hi + e))); chk += len(y)  # year interval = known months + interval for R
                res[k][a][:, te] += np.stack([(y >= lo) & (y <= hi), ((hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))) * T['fac'], (hi - lo) * T['fac'], y > hi, y < lo]) / 2
        print(f'k = {k}, half {h} trained and tested, {round(time.time() - t0)} s', flush=True)
assert all(np.isfinite(v).all() for r in res.values() for v in r.values()), 'non-finite score'; print('year interval = known months + interval for R on', chk, 'test rows; all scores finite')
for k in KS: print(f'hybrid weights on (ETS, Theta, last year), five seeds, per half, k = {k}:', weights[k])
print(f'\n{n} series, 36 and 48 months averaged per series; score, width in units of the annual level (12 x mean of the 36/48 months before the target year)')
for k in KS:
    print(f'k = {k}')
    for a in ARMS: v = res[k][a]; print(f'  {a:21s} score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | width {v[2].mean():.3f} | misses above {v[3].mean():.1%} below {v[4].mean():.1%}')
Jb = np.random.default_rng(1).integers(0, n, (4000, n))
def ratio(a, b, ks=KS, say=True):
    r = np.mean([res[k][a][1][Jb].mean(1) / res[k][b][1][Jb].mean(1) - 1 for k in ks], 0); lo, hi = np.percentile(r, [2.5, 97.5]); m = np.mean([res[k][a][1].mean() / res[k][b][1].mean() - 1 for k in ks]); c = np.mean([res[k][a][0].mean() for k in ks])
    v = 'SUPPORTED' if m < 0 and hi < 0 and .87 <= c <= .93 else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'
    if say: print(f'  {a} against {b}, k {list(ks)}: {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] coverage {c:.1%} -> {v}')
    return v
print('\nDecision (t6_rule.md): hybrid against naive update, ratio of mean scores averaged over k = 3, 6, 9'); ratio('hybrid', 'naive update')
print('\nPer k (reported)')
for k in KS: ratio('hybrid', 'naive update', (k,))
print('\nReported'); ratio('hybrid', 'mean rule'); ratio('hybrid', 'hybrid equal weights'); ratio('mean rule', 'naive update')
M = {}
for k in KS:  # export: hybrid trained on the o = 1 cells of every fresh series, five seeds
    rows = lambda l: [R[s, l, k, 1] for s in S]; d = {x: np.concatenate([prep(rows(36), 36)[x], prep(rows(48), 48)[x]]) for x in ('X', 'C', 'y')}; mu, sd, ms = fit(d)
    M[k] = dict(mu=mu, sd=sd, models=[dict(A=m.A.detach().numpy(), B=m.B.detach().numpy(), b=float(m.b)) for m in ms], features='log w, log z, log std(C), mean(C) - 1, log step, kind, l == 48 (as prep in t6_kernel.py); output: centre = softmax(A) . C, half width = exp(clip(b + X B, -7, 2)); five seeds averaged (mean centre, geometric mean width)')
    print(f'k = {k} model exported on {len(d["y"])} rows, {round(time.time() - t0)} s', flush=True)
pickle.dump(M, open(OUT + '/t6_model.pkl', 'wb')); pickle.dump(dict(S=S, half=half, res=res, weights=weights), open(OUT + '/t6_result.pkl', 'wb')); print(round(time.time() - t0), 's')
