"""Pre-registered M5 test (m5_rule.md): the hybrid trained on M4 only (o = 1 confirmation cells) is applied unchanged to M5 item totals. o = 1 calibrates, o = 0 (2015-05..2016-04) tests."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, glob, io, lzma, pickle, time, warnings, numpy as np, pandas as pd, torch; from joblib import Parallel, delayed; from statistics import NormalDist
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time()
#DATA#
P = np.load(io.BytesIO(lzma.decompress(base64.b85decode(B['M4'])))); P = {l: {k: P[f'{l}_{k}'].astype(float) for k in ('X', 'C', 'y', 'z', 'w', 'lo', 'hi')} for l in (36, 48)}
#CODE#
def cell(y, l, seed, o):
    r = light(y, l, seed, o)
    if r: e = len(y) - 12 * o; h = y[e-12-l:e-12]; assert len(h) == l; r['sd12'] = float(np.std(h[12:] - h[:-12], ddof=1))
    return r
find = lambda e, f: os.environ.get(e) or next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)), ''); SALES, CAL = find('M5_SALES', 'sales_train_evaluation.csv'), find('M5_CAL', 'calendar.csv'); print(SALES, CAL, flush=True); assert os.path.exists(SALES) and os.path.exists(CAL)
df = pd.read_csv(SALES); dc = [c for c in df.columns if c.startswith('d_')]; per = pd.PeriodIndex(pd.to_datetime(pd.read_csv(CAL).set_index('d').loc[dc, 'date']), freq='M')
M = df.groupby('item_id')[dc].sum().T.groupby(per).sum().T; mon = pd.period_range('2011-02', '2016-04', freq='M'); assert len(mon) == 63 and (pd.Series(per).value_counts().reindex(mon).values == mon.days_in_month).all(); M = M[mon]
Y = M.values.astype(float); w = Y[:, 3:51]; assert str(mon[3]) == '2011-05' and str(mon[50]) == '2015-04'; keep = (w.mean(1) > 0) & ((w > 0).mean(1) >= .9); items = list(M.index[keep]); print(len(M), 'items;', len(items), 'after the filter', flush=True)
CELLS = ((36, 0), (48, 0), (36, 1))
for l, o in CELLS: e = 63 - 12 * o; assert e - 12 - l >= 0 and str(mon[e-12]) == ('2015-05', '2014-05')[o] and str(mon[e-1]) == ('2016-04', '2015-04')[o] and mon[e-12-l:e-12].max() < mon[e-12:e].min()
J = [(i, l, o) for i in np.flatnonzero(keep) for l, o in CELLS]; print(os.cpu_count(), 'cores', flush=True)
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(cell)(Y[i], l, q, o) for q, (i, l, o) in enumerate(J)); R = {(M.index[i], l, o): r for (i, l, o), r in zip(J, out) if r}
print(len(J), 'cells', round(time.time() - t0), 's; dropped', len(J) - len(R), flush=True); pickle.dump(R, open(OUT + '/m5_cells.pkl', 'wb'))
torch.set_num_threads(os.cpu_count()); q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]; tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
S = [s for s in items if all((s, l, o) in R for l, o in CELLS)]; n = len(S); print('items with all three cells', n, flush=True)
#PREP#
def prep(rows, l):
    g = lambda f: np.array([f(r) for r in rows], float); L = g(lambda r: r['level']); C = np.column_stack([g(lambda r: r['ets'][1]), g(lambda r: r['theta']), g(lambda r: r['last'])]) / L[:, None]; z = g(lambda r: r['z']) / L + 1e-4; w = g(lambda r: r['ets'][2] - r['ets'][0]) / 2 / L + 1e-4
    X = np.column_stack([np.log(w), np.log(z), np.log(C.std(1) + 1e-3), C.mean(1) - 1, np.log(g(lambda r: r['step']) / L + 1e-4), g(lambda r: r['kind']), np.full(len(L), l == 48)])
    return dict(X=X, C=np.clip(C, 0, 4), y=g(lambda r: r['S']) / L, z=z, w=w, lo=g(lambda r: r['ets'][0]) / L, hi=g(lambda r: r['ets'][2]) / L)
#/PREP#
class One(torch.nn.Module):
    def __init__(s, p, m): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m)); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))
loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C']))
def train(d, seed):
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = One(a['X'].shape[1], a['C'].shape[1]); opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(3 if SMOKE else 300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m
d = {x: np.concatenate([P[l][x] for l in (36, 48)]) for x in ('X', 'C', 'y')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9; print('M4 training rows', len(d['y']), flush=True)
ms = [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y'])), seed) for seed in range(5)]; weights = [torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms]; print('hybrid weights on (ETS, Theta, last year), five seeds, M4 only:', weights, flush=True)
def hybrid(d):
    with torch.no_grad(): o = [m(tt((d['X'] - mu) / sd), tt(d['C'])) for m in ms]
    return np.mean([x[0].numpy() for x in o], 0).astype(float), np.exp(np.mean([np.log(x[1].numpy()) for x in o], 0)).astype(float)
UNIT = {'hybrid': hybrid, 'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z']), 'ETS own, scaled': lambda d: (d['C'][:, 0], d['w'])}
ARMS = ('hybrid', 'simple rule', 'mean rule', 'ETS own, scaled', 'ETS own, raw'); H3 = ('hybrid', 'simple rule', 'safety stock'); RS = (1, 2, 4, 9); sq12 = np.sqrt(12); rows = lambda idx, l, o: [R[S[i], l, o] for i in idx]
perm = np.random.default_rng(2026).permutation(n); half = np.zeros(n, int); half[perm[n // 2:]] = 1
def run(mode):  # primary: each half calibrated on the other half's o = 1 cells (l = 36); reported: M4 o = 1 cells of the same length
    res = {a: np.zeros((5, n)) for a in ARMS}; cost = {a: np.zeros(n) for a in H3}; exc = {a: np.zeros((len(RS), n)) for a in H3}
    for h in (0, 1):
        te = np.flatnonzero(half == h)
        for l in (36, 48):
            Q = prep(rows(np.flatnonzero(half != h), 36, 1), 36) if mode == 'primary' else P[l]; rr = rows(te, l, 0); T = prep(rr, l); y = T['y']
            for a in ARMS:
                if a == 'ETS own, raw': lo, hi = T['lo'], T['hi']
                else: c1, u1 = UNIT[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = UNIT[a](T); lo, hi = c0 - s * u0, c0 + s * u0
                res[a][:, te] += np.stack([(y >= lo) & (y <= hi), (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo]) / 2
            for a in H3:
                if a != 'safety stock': c1, u1 = UNIT[a](Q); e = (Q['y'] - c1) / u1; c0, u0 = UNIT[a](T)
                for k, r in enumerate(RS):
                    tau = r / (r + 1); x = c0 + q(e, tau) * u0 if a != 'safety stock' else np.array([(v['last'] + NormalDist().inv_cdf(tau) * sq12 * v['sd12']) / v['level'] for v in rr])
                    cost[a][te] += (np.maximum(x - y, 0) + r * np.maximum(y - x, 0)) / len(RS) / 2; exc[a][k, te] += (x >= y) / 2
    return res, cost, exc
def ratio(x, y, lab, ci=95, c=None):
    J = np.random.default_rng(1).integers(0, n, (4000, n)); r = x[J].mean(1) / y[J].mean(1) - 1; lo, hi = np.percentile(r, [(100 - ci) / 2, 100 - (100 - ci) / 2]); m = x.mean() / y.mean() - 1
    v = 'SUPPORTED' if m < 0 and hi < 0 and (c is None or .87 <= c <= .93) else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'; print(f'  {lab}: {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {v}'); return v
DEC = {}
for mode, tag in (('primary', 'DECISION: calibrated on the other half of M5 o = 1'), ('reported', 'REPORTED: M4 o = 1 quantiles (in-sample for the hybrid)')):
    res, cost, exc = run(mode); print(f'\n=== {tag}; {n} items, 36 and 48 months averaged per item\nH1 interval score (m5_rule.md)')
    for a in ARMS: v = res[a]; print(f'  {a:18s} score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | width {v[2].mean():.3f} | misses above {v[3].mean():.1%} below {v[4].mean():.1%}')
    c = res['hybrid'][0].mean(); h1 = [ratio(res['hybrid'][1], res[b][1], f'hybrid against {b}', 95, c) for b in ('simple rule', 'mean rule')]; ratio(res['hybrid'][1], res['ETS own, scaled'][1], 'hybrid against ETS own, scaled (reported only)', 95, c)
    print('H3 production cost per item (excess + r * shortage) / level, mean over r = 1, 2, 4, 9'); [print(f'  {a:12s} cost {cost[a].mean():.4f} | share in excess at r = 1, 2, 4, 9: ' + ', '.join(f'{exc[a][k].mean():.1%} (target {r / (r + 1):.1%})' for k, r in enumerate(RS))) for a in H3]
    h3 = [ratio(cost['hybrid'], cost[b], f'hybrid against {b}', 97.5) for b in ('simple rule', 'safety stock')]; print(f'  H3 on M5: {"SUPPORTED" if h3 == ["SUPPORTED"] * 2 else "NOT SUPPORTED (" + ", ".join(h3) + ")"}'); DEC[mode] = dict(res=res, cost=cost, exc=exc, h1=h1, h3=h3)
print(f'\n{len(M)} items, {len(items)} after the filter, {n} with all cells, {len(J)} cells, {len(J) - len(R)} dropped, {round(time.time() - t0)} s')
pickle.dump(dict(S=S, half=half, weights=weights, DEC=DEC), open(OUT + '/m5_result.pkl', 'wb'))
