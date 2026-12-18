"""Pre-registered ablation of the one-rule hybrid (ablation_rule.md): hybrid, C1 alone (learned width, equal weights), C2 alone (learned weights, width exp(b) * z), simple rule, mean rule. Prepared M4 confirmation cells, no forecaster refit."""
import os; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
import base64, io, lzma, pickle, time, numpy as np, torch
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time()
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); S = g('S').decode().split('|'); P = np.load(io.BytesIO(g('P')))
if SMOKE: S = S[:300]
n = len(S); P = {(l, o): {k: P[f'{l}_{o}_{k}'][:n].astype(float) for k in ('X', 'C', 'y', 'z')} for l in (36, 48) for o in (0, 1)}; print(n, 'series with all four cells', flush=True)
torch.set_num_threads(os.cpu_count()); q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]; tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
class One(torch.nn.Module):
    def __init__(s, p, m, fix=False): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m), requires_grad=not fix); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C, z): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))
class Two(torch.nn.Module):  # C2: learned weights, width exp(b) * z
    def __init__(s, p, m): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m)); s.b = torch.nn.Parameter(torch.tensor(0.))
    def forward(s, X, C, z): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp(s.b.clamp(-7, 2)) * z
loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C'], d['z']))
def train(d, seed, mk):
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = mk(a['X'].shape[1], a['C'].shape[1]); opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(3 if SMOKE else 300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m
MK = {'hybrid': One, 'C1 alone': lambda p, m: One(p, m, True), 'C2 alone': lambda p, m: Two(p, m)}
ARMS = ('hybrid', 'C1 alone', 'C2 alone', 'simple rule', 'mean rule'); res = {a: np.zeros((5, n)) for a in ARMS}; perm = np.random.default_rng(2026).permutation(n); half = np.zeros(n, int); half[perm[n // 2:]] = 1; weights = {a: [] for a in MK}; bias = []
for h in (0, 1):
    te = np.flatnonzero(half == h); other = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); k = int(.7 * len(other)); tr, ca = other[:k], other[k:]
    rows = lambda idx, l, o: {x: y[idx] for x, y in P[l, o].items()}; d = {x: np.concatenate([rows(tr, 36, 1)[x], rows(tr, 48, 1)[x]]) for x in ('X', 'C', 'y', 'z')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9
    ens = {}
    for a, mk in MK.items():
        ms = [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y']), z=tt(d['z'])), seed, mk) for seed in range(5)]; weights[a].append([torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms]); print(f'half {h} {a} trained, {round(time.time() - t0)} s', flush=True)
        if a == 'C2 alone': bias.append([round(float(m.b.exp()), 3) for m in ms])
        def f(d, ms=ms):
            with torch.no_grad(): o = [m(tt((d['X'] - mu) / sd), tt(d['C']), tt(d['z'])) for m in ms]
            return np.mean([x[0].numpy() for x in o], 0).astype(float), np.exp(np.mean([np.log(x[1].numpy()) for x in o], 0)).astype(float)
        ens[a] = f
    UNIT = {**ens, 'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z'])}
    for l in (36, 48):
        T, Q = rows(te, l, 0), rows(ca, l, 1)
        for a in ARMS: c1, u1 = UNIT[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = UNIT[a](T); lo, hi = c0 - s * u0, c0 + s * u0; y = T['y']; res[a][:, te] += np.stack([(y >= lo) & (y <= hi), (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo]) / 2
for a in MK: print(f'{a} weights on (ETS, Theta, last year), five seeds, per half:', weights[a])
print('C2 alone exp(b), five seeds, per half:', bias); print(f'\n{n} series, 36 and 48 months averaged per series')
for a in ARMS: v = res[a]; print(f'  {a:12s} score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | width {v[2].mean():.3f} | misses above {v[3].mean():.1%} below {v[4].mean():.1%}')
def ratio(a, b):
    x, y = res[a][1], res[b][1]; J = np.random.default_rng(1).integers(0, n, (4000, n)); r = x[J].mean(1) / y[J].mean(1) - 1; lo, hi = np.percentile(r, [2.5, 97.5]); m = x.mean() / y.mean() - 1; c = res[a][0].mean()
    v = 'SUPPORTED' if m < 0 and hi < 0 and .87 <= c <= .93 else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'; print(f'  {a} against {b}: {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {v}'); return v
print('\nDecision (ablation_rule.md)'); v = [ratio('C1 alone', 'simple rule'), ratio('C2 alone', 'simple rule'), ratio('hybrid', 'C1 alone'), ratio('hybrid', 'C2 alone')]
print('\nFixed interpretation'); print('  C1 (learned error unit) ' + ('STANDS as a contribution (comparison 1 supported)' if v[0] == 'SUPPORTED' else 'does NOT stand; comparison 2 supported: rewrite the proposal title and C1 around the learned combination' if v[1] == 'SUPPORTED' else 'does NOT stand; comparison 2 not supported either (the rule names no further branch)'))
print(f'  learned weights {"REDUNDANT" if v[2] != "SUPPORTED" else "not redundant"} in the full rule (comparison 3 {v[2]}); learned width {"REDUNDANT" if v[3] != "SUPPORTED" else "not redundant"} (comparison 4 {v[3]})')
print('\nReported'); ratio('hybrid', 'simple rule'); print(round(time.time() - t0), 's')
pickle.dump(dict(S=S, half=half, res=res, weights=weights, bias=bias, verdicts=v), open(OUT + '/ablation_result.pkl', 'wb'))
