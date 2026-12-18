"""Confirmation of the one-rule hybrid for the next 12-month total, rule fixed beforehand in confirm_rule.md. Public M4 series; o = 1 trains and calibrates, o = 0 (last year) tests."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'
if not os.environ.get('SMOKE'): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, lzma, pickle, time, warnings, numpy as np, torch; from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
ids = g('ids').decode().split('|'); Y = unplane(g('H'), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100
#CODE#
J = [(i, l, o) for i in range(len(ids)) for l in (36, 48) for o in (1, 0)]; t = time.time(); print(len(ids), 'series', os.cpu_count(), 'cores', flush=True)
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(light)(Y[i], l, q, o) for q, (i, l, o) in enumerate(J)); R = {(ids[i], l, o): r for (i, l, o), r in zip(J, out) if r}
print(len(J), 'cells', round(time.time() - t), 's; dropped', len(J) - len(R), flush=True); pickle.dump(R, open(OUT + '/confirm_cells.pkl', 'wb'))
torch.set_num_threads(os.cpu_count()); q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]; tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
S = [s for s in ids if all((s, l, o) in R for l in (36, 48) for o in (0, 1))]; n = len(S); print('series with all four cells', n, flush=True)
def prep(rows, l):
    g = lambda f: np.array([f(r) for r in rows], float); L = g(lambda r: r['level']); C = np.column_stack([g(lambda r: r['ets'][1]), g(lambda r: r['theta']), g(lambda r: r['last'])]) / L[:, None]; z = g(lambda r: r['z']) / L + 1e-4; w = g(lambda r: r['ets'][2] - r['ets'][0]) / 2 / L + 1e-4
    X = np.column_stack([np.log(w), np.log(z), np.log(C.std(1) + 1e-3), C.mean(1) - 1, np.log(g(lambda r: r['step']) / L + 1e-4), g(lambda r: r['kind']), np.full(len(L), l == 48)])
    return dict(X=X, C=np.clip(C, 0, 4), y=g(lambda r: r['S']) / L, z=z, w=w, lo=g(lambda r: r['ets'][0]) / L, hi=g(lambda r: r['ets'][2]) / L)
class One(torch.nn.Module):
    def __init__(s, p, m): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m)); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))
loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C']))
def train(d, seed):
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = One(a['X'].shape[1], a['C'].shape[1]); opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m
ARMS = ('hybrid', 'simple rule', 'mean rule', 'ETS own, scaled', 'ETS own, raw'); res = {a: np.zeros((5, n)) for a in ARMS}; perm = np.random.default_rng(2026).permutation(n); half = np.zeros(n, int); half[perm[n // 2:]] = 1; weights = []
for h in (0, 1):
    te = np.flatnonzero(half == h); other = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); k = int(.7 * len(other)); tr, ca = other[:k], other[k:]
    rows = lambda idx, l, o: [R[S[i], l, o] for i in idx]; d = {x: np.concatenate([prep(rows(tr, 36, 1), 36)[x], prep(rows(tr, 48, 1), 48)[x]]) for x in ('X', 'C', 'y')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9
    ms = [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y'])), seed) for seed in range(5)]; weights.append([torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms])
    def hybrid(d):
        with torch.no_grad(): o = [m(tt((d['X'] - mu) / sd), tt(d['C'])) for m in ms]
        return np.mean([x[0].numpy() for x in o], 0).astype(float), np.exp(np.mean([np.log(x[1].numpy()) for x in o], 0)).astype(float)
    UNIT = {'hybrid': hybrid, 'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z']), 'ETS own, scaled': lambda d: (d['C'][:, 0], d['w'])}
    for l in (36, 48):
        T, Q = prep(rows(te, l, 0), l), prep(rows(ca, l, 1), l)
        for a in ARMS:
            if a == 'ETS own, raw': lo, hi = T['lo'], T['hi']
            else: c1, u1 = UNIT[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = UNIT[a](T); lo, hi = c0 - s * u0, c0 + s * u0
            y = T['y']; res[a][:, te] += np.stack([(y >= lo) & (y <= hi), (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo]) / 2
print('hybrid weights on (ETS, Theta, last year), five seeds, per half:', weights)
print(f'\n{n} series, 36 and 48 months averaged per series')
for a in ARMS: v = res[a]; print(f'  {a:18s} score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | width {v[2].mean():.3f} | misses above {v[3].mean():.1%} below {v[4].mean():.1%}')
def ratio(a, b):
    x, y = res[a][1], res[b][1]; J = np.random.default_rng(1).integers(0, n, (4000, n)); r = x[J].mean(1) / y[J].mean(1) - 1; lo, hi = np.percentile(r, [2.5, 97.5]); m = x.mean() / y.mean() - 1; c = res[a][0].mean()
    v = 'SUPPORTED' if m < 0 and hi < 0 and .87 <= c <= .93 else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'; print(f'  {a} against {b}: {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {v}'); return v
print('\nDecision (confirm_rule.md)'); ratio('hybrid', 'simple rule'); ratio('hybrid', 'mean rule')
print('\nReported'); ratio('hybrid', 'ETS own, scaled'); ratio('mean rule', 'simple rule')
pickle.dump(dict(S=S, half=half, res=res, weights=weights), open(OUT + '/confirm_result.pkl', 'wb'))
