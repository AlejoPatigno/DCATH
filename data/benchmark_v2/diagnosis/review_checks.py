"""Checks added after the independent review (2026-12-18). Saved forecast cells only: no forecaster is refitted and no decision rule is changed.

Needs confirm_cells.pkl, m5_cells.pkl, e3_cells.pkl, e3_result.pkl, posthoc_baselines.pkl and chronos_score.pkl.
1. Retrains the equal-weight width unit (same code path, seeds and rows as E1) and writes its coefficients to width_unit_coefficients.json,
   after asserting that it reproduces the published per-series scores and costs on D1, D2 and D3.
2. Scores it with the limits on the centres removed, and, separately, with zero as the lowest value of every bound and quantity of
   every arm while the [0, 4] limit on the centres stays in place.
3. Scores it without the conformal multiplier (trained half width used as it is).
4. Production cost on D2 for the equal-weight arm, and pure transfer of the D1 calibration to D2.
5. Coverage by category (D3) and by exponential smoothing form (D1, D2, D3); medians, trimmed means and rank tests.
6. Bootstrap over the 15 categories of D3 and the 7 departments of D2 instead of over products.
7. Absolute error of each centre (ETS, Theta, last twelve months, their mean).
8. D3 only: the comparisons on the categories with no bridged week in the calibration or test year, and the share of the misses below
   that comes from products with no sale in the last three months of the test year.
"""
import json, os, pickle, sys
from statistics import NormalDist
import numpy as np, torch
from scipy.stats import rankdata, wilcoxon

D = os.path.dirname(os.path.abspath(__file__)); load = lambda p: pickle.load(open(os.path.join(D, p), 'rb'))
q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]
RS, TAU, LS, PHI = (1, 2, 4, 9), (.5, 2 / 3, .8, .9), (36, 48), NormalDist().inv_cdf
NAMES = ['log ETS relative half width', 'log z / level', 'log SD of the three forecasts', 'mean forecast - 1', 'log d / level', 'trend or seasonal form', 'L = 48']
tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)


def prep(rows, l):
    g = lambda f: np.array([f(r) for r in rows], float); L = g(lambda r: r['level'])
    C = np.column_stack([g(lambda r: r['ets'][1]), g(lambda r: r['theta']), g(lambda r: r['last'])]) / L[:, None]; z = g(lambda r: r['z']) / L + 1e-4; w = g(lambda r: r['ets'][2] - r['ets'][0]) / 2 / L + 1e-4
    X = np.column_stack([np.log(w), np.log(z), np.log(C.std(1) + 1e-3), C.mean(1) - 1, np.log(g(lambda r: r['step']) / L + 1e-4), g(lambda r: r['kind']), np.full(len(L), l == 48)])
    d = {k: v.astype(np.float32).astype(float) for k, v in dict(X=X, C=np.clip(C, 0, 4), y=g(lambda r: r['S']) / L, z=z).items()}
    return dict(d, raw=C, w=w, last=g(lambda r: r['last']) / L, level=L)


class One(torch.nn.Module):
    def __init__(s, p, m): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m), requires_grad=False); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))


loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C']))


def train(d, seed):  # ablation_kernel.py, arm 'C1 alone'
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = One(a['X'].shape[1], a['C'].shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m


def fit(rows):  # five seeds averaged on the log scale: one intercept and seven slopes (the clamp to [-7, 2] is kept in unit())
    mu, sd = rows['X'].mean(0), rows['X'].std(0) + 1e-9; ms = [train(dict(X=tt((rows['X'] - mu) / sd), C=tt(rows['C']), y=tt(rows['y'])), s) for s in range(5)]
    return dict(mean=mu, sd=sd, b=np.array([float(m.b) for m in ms]), B=np.array([m.B.detach().numpy() for m in ms], float))


def unit(m, X):
    e = m['b'][None] + (X - m['mean']) / m['sd'] @ m['B'].T; unit.clamped += int(((e < -7) | (e > 2)).any(1).sum()); return np.exp(np.clip(e, -7, 2).mean(1))


unit.clamped = 0
score = lambda y, lo, hi: np.stack([(y >= lo) & (y <= hi), hi - lo + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo])
short = lambda x, y, r: np.maximum(x - y, 0) + r * np.maximum(y - x, 0)


def ratio(x, y, g=None, ci=95, B=4000):  # g: cluster labels; None resamples products
    rng = np.random.default_rng(1)
    if g is None: J = rng.integers(0, len(x), (B, len(x))); r = x[J].mean(1) / y[J].mean(1) - 1
    else:
        c = np.unique(g, return_inverse=True)[1]; n = c.max() + 1; W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(5 * B)]); r = (W @ np.bincount(c, x)) / (W @ np.bincount(c, y)) - 1
    return f'{100 * (x.mean() / y.mean() - 1):+.1f}% [{100 * np.percentile(r, (100 - ci) / 2):+.1f}, {100 * np.percentile(r, 50 + ci / 2):+.1f}]'


def rb(x, y): d = x - y; d = d[d != 0]; k = rankdata(np.abs(d)); return f'{(k[d > 0].sum() - k[d < 0].sum()) / k.sum():+.3f} (p {wilcoxon(x, y).pvalue:.1e})'


def main():
    torch.set_num_threads(4); R, Z = load('kaggle_out_e3/e3_result.pkl'), load('kaggle_out_e3/e3_cells.pkl'); PB, CH = load('posthoc_baselines.pkl'), load('chronos_score.pkl'); OUT = {}
    SETS = {'D1': ('M4', load('kaggle_out_confirm/confirm_cells.pkl'), R['S'], R['half'], R['res']), 'D2': ('M5', load('kaggle_out_m5/m5_cells.pkl'), R['S5'], R['half5'], R['res5']), 'D3': ('D3', Z['LT'], R['S3'], R['half3'], R['res3'])}
    P = {(n, l, o): prep([lt[s, l, o] for s in ids], l) for n, (_, lt, ids, _, _) in SETS.items() for l in LS for o in (1, 0) if (n, l, o) != ('D2', 48, 1)}
    join = lambda idx: {k: np.concatenate([P['D1', l, 1][k][idx] for l in LS]) for k in ('X', 'C', 'y')}
    half = R['half']; M = {}
    for h in (0, 1): p = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); M[h] = fit(join(p[:int(.7 * len(p))]))
    M['all'] = fit(join(np.arange(len(half))))
    raw = np.concatenate([P['D1', l, 1]['raw'] for l in LS]); print(f'D1 training cells with a centre outside [0, 4]: {((raw < 0) | (raw > 4)).any(1).sum()} of {len(raw)}')
    js = {('transfer (D2, D3, D4), trained on all D1 prior-origin cells' if k == 'all' else f'D1 test half {k}'): dict(features=NAMES, feature_mean=m['mean'].tolist(), feature_sd=m['sd'].tolist(), intercept_by_seed=m['b'].tolist(), slopes_by_seed=m['B'].tolist(), intercept=float(m['b'].mean()), slopes=m['B'].mean(0).tolist()) for k, m in M.items()}
    json.dump(js, open(os.path.join(D, 'width_unit_coefficients.json'), 'w'), indent=1)
    for k, m in M.items(): print(f'\nmodel {k}: intercept {m["b"].mean():.3f}'); [print(f'  {n:32s} {v:+.3f}  (seeds {lo:+.3f} to {hi:+.3f})') for n, v, lo, hi in zip(NAMES, m['B'].mean(0), m['B'].min(0), m['B'].max(0))]
    for name, (tag, lt, ids, hf, ref) in SETS.items():
        n = len(ids); groups = dict(D1=None, D2=np.array([s.rsplit('_', 1)[0] for s in ids]), D3=np.array(R['CAT3']))[name]
        V = ('DCATH', 'DCATH no limit', 'DCATH no multiplier', 'DCATH floor', 'Theta', 'Theta no limit', 'Theta floor', 'Mean rule', 'Mean no limit', 'Mean floor', 'Constant', 'Zarpas floor', 'Transfer')
        S = {a: np.zeros((5, n)) for a in V}; K = {a: np.zeros((4, n)) for a in V + ('Safety stock', 'Safety stock floor')}; E = {a: np.zeros((4, n)) for a in K}; clipped = np.zeros(n, bool); form = {}
        for h in (0, 1):
            te, ca = np.flatnonzero(hf == h), np.flatnonzero(hf != h)
            if name == 'D1': p = np.random.default_rng(2026 + h).permutation(ca); ca = p[int(.7 * len(p)):]
            assert not set(te) & set(ca); m = M[h if name == 'D1' else 'all']
            for l in LS:
                T, Q = ({k: v[i] for k, v in P[name, a, b].items()} for a, b, i in ((l, 0, te), (36 if name == 'D2' else l, 1, ca))); y = T['y']; F = {k: v for k, v in P['D1', l, 1].items()}
                clipped[te] |= ((T['raw'] < 0) | (T['raw'] > 4)).any(1); one = lambda d: np.ones(len(d['y']))
                A = {'DCATH': (lambda d: d['C'].mean(1), lambda d: unit(m, d['X'])), 'DCATH no limit': (lambda d: d['raw'].mean(1), lambda d: unit(m, d['X'])), 'Theta': (lambda d: d['C'][:, 1], lambda d: d['z']), 'Theta no limit': (lambda d: d['raw'][:, 1], lambda d: d['z']),
                     'Mean rule': (lambda d: d['C'].mean(1), lambda d: d['z']), 'Mean no limit': (lambda d: d['raw'].mean(1), lambda d: d['z']), 'Constant': (lambda d: d['C'].mean(1), one), 'Transfer': (lambda d: d['C'].mean(1), lambda d: unit(m, d['X']))}
                def put(a, lo, hi, qty):
                    if lo is not None: S[a][:, te] += score(y, lo, hi) / 2
                    for k, r in enumerate(RS): K[a][k, te] += short(qty[k], y, r) / 2; E[a][k, te] += (qty[k] >= y) / 2
                for a, (c, u) in A.items():
                    G = F if a == 'Transfer' else Q; e = (G['y'] - c(G)) / u(G); s = q(np.abs(e)); c0, u0 = c(T), u(T); qt = [c0 + q(e, t) * u0 for t in TAU]; put(a, c0 - s * u0, c0 + s * u0, qt)
                    if a == 'DCATH': put('DCATH no multiplier', c0 - u0, c0 + u0, [c0 + PHI(t) / PHI(.95) * u0 for t in TAU])
                    if a in ('DCATH', 'Theta', 'Mean rule'):  # same rule for every arm: nothing below zero; the centres keep their limit
                        b = {'DCATH': 'DCATH floor', 'Theta': 'Theta floor', 'Mean rule': 'Mean floor'}[a]; put(b, np.maximum(c0 - s * u0, 0), np.maximum(c0 + s * u0, 0), [np.maximum(x, 0) for x in qt])
                i_, lo, hi, *_ = R['Zd'][tag, h, 'Zarpas re-tuned', l]; assert (i_ == te).all(); S['Zarpas floor'][:, te] += score(y, np.maximum(lo, 0), np.maximum(hi, 0)) / 2
                if name == 'D1': continue
                sd = np.array([lt[ids[i], l, 0]['sd12'] for i in te]) / T['level']; qt = [T['last'] + PHI(t) * np.sqrt(12) * sd for t in TAU]; put('Safety stock', None, None, qt); put('Safety stock floor', None, None, [np.maximum(x, 0) for x in qt])
        d = np.abs(S['DCATH'][1] - ref['C1 alone'][1]); print(f'\n===== {name}: n = {n}; retrained DCATH {S["DCATH"][1].mean():.4f} against published {ref["C1 alone"][1].mean():.4f}, largest per-series difference {d.max():.4f}'); assert abs(S['DCATH'][1].mean() / ref['C1 alone'][1].mean() - 1) < 5e-3
        for a, b in (('Theta', 'simple rule'), ('Mean rule', 'mean rule')): assert np.allclose(S[a][1], ref[b][1], atol=1e-3)
        ce = {a: np.mean([np.abs((P[name, l, 0]['C'].mean(1) if k is None else P[name, l, 0]['C'][:, k]) - P[name, l, 0]['y']) for l in LS], 0) for a, k in (('ETS', 0), ('Theta', 1), ('Last year', 2), ('Mean of three', None))}
        print('  centre error |error| / level:', ', '.join(f'{a} {v.mean():.4f}' for a, v in ce.items()), '| mean of three', ', '.join(f'vs {a} {ratio(ce["Mean of three"], ce[a])}' + (f' by group {ratio(ce["Mean of three"], ce[a], groups)}' if groups is not None else '') for a in ('ETS', 'Theta', 'Last year')))
        pub = ref['C1 alone']; print(f'series with a centre outside [0, 4] in the test cells: {clipped.sum()}')
        for a in V: v = S[a]; print(f'  {a:20s} RIS {v[1].mean():.4f} | cov {v[0].mean():.1%} above {v[3].mean():.1%} below {v[4].mean():.1%} width {v[2].mean():.3f}')
        print('  limits removed: DCATH vs Theta', ratio(S['DCATH no limit'][1], S['Theta no limit'][1]), '| vs Mean rule', ratio(S['DCATH no limit'][1], S['Mean no limit'][1]), '| vs Zarpas re-tuned', ratio(S['DCATH no limit'][1], ref['Zarpas re-tuned'][1]))
        print('  zero floor in every arm: DCATH vs Theta', ratio(S['DCATH floor'][1], S['Theta floor'][1]), '| vs Mean rule', ratio(S['DCATH floor'][1], S['Mean floor'][1]), '| vs Zarpas re-tuned', ratio(S['DCATH floor'][1], S['Zarpas floor'][1]))
        print('  calibration alone: DCATH vs no multiplier', ratio(pub[1], S['DCATH no multiplier'][1]))
        arms = {'Theta': ref['simple rule'], 'Mean rule': ref['mean rule'], 'Zarpas re-tuned': ref['Zarpas re-tuned'], 'Constant unit': PB[name, 'constant unit']['res'], 'Conformal ETS': PB[name, 'conformal ETS']['res'], 'Mean centre, ETS unit': PB[name, 'ETS unit']['res'], 'Conformal Zarpas': PB[name, 'CQR Zarpas']['res'], 'Conformal Chronos-2': CH[name, 'conformal']['res'], 'Raw Chronos-2': CH[name, 'raw']['res']}
        x = pub[1]; trim = lambda v, b: np.sort(v)[:int(.99 * n)].mean(); top = x.argmax(); print(f'  DCATH median {np.median(x):.3f}, mean of lowest 99% {trim(x, x):.3f}; largest series {x[top] / x.sum():.1%} of the sum, mean without it {np.delete(x, top).mean():.4f}, top 1% {np.sort(x)[-max(n // 100, 1):].sum() / x.sum():.1%}')
        for a, v in arms.items(): print(f'    vs {a:20s} mean {ratio(x, v[1])} | median {np.median(v[1]):.3f} | 99% mean {trim(v[1], v[1]):.3f} | rank-biserial {rb(x, v[1])}' + (f' | by group 95% {ratio(x, v[1], groups)} 98.33% {ratio(x, v[1], groups, 100 - 5 / 3)}' if groups is not None else '') + f' | without the largest series {100 * (np.delete(x, top).mean() / np.delete(v[1], top).mean() - 1):+.1f}%')
        fm = np.array([[Z['ZR'][tag, s, l, 0]['form'] for l in LS] for s in ids]); cells = {a: np.zeros((n, 2)) for a in ('DCATH',)}; iv = R['IV3']['C1 alone'] if name == 'D3' else R['IV'][tag, 'C1 alone']
        for (l, h), (i, lo, hi, yy) in iv.items(): cells['DCATH'][i, LS.index(l)] = (yy >= lo) & (yy <= hi)
        assert abs(cells['DCATH'].mean() - pub[0].mean()) < 1e-9; print('  coverage by ETS form (cells):', ', '.join(f'{f} {cells["DCATH"][fm == k].mean():.1%} ({(fm == k).sum()})' for k, f in enumerate(('ANN', 'AAdN', 'ANA', 'AAdA'))))
        if groups is not None: t = sorted((pub[0][groups == g].mean(), g, int((groups == g).sum())) for g in np.unique(groups)); print('  coverage by group:', ', '.join(f'{g} {c:.1%} ({k})' for c, g, k in t)); print(f'  groups below 87%: {sum(c < .87 for c, *_ in t)}, above 93%: {sum(c > .93 for c, *_ in t)} of {len(t)}')
        if name == 'D3':
            d3 = load('dominicks_monthly_d3.pkl'); V3 = np.array(d3['values']); assert list(d3['series_id']) == list(ids); cal_test = range(294, 399)  # weeks of 1995-05 to 1997-04
            gap = {c for c, rs in d3['meta']['bridged_runs'].items() if any(a <= cal_test[-1] and b >= cal_test[0] for a, b in rs)}; ok = ~np.isin(groups, list(gap)); rs0 = R['cost3']['C1 alone'].mean(0)
            print(f'  no bridged week in the calibration or test year: {ok.sum()} UPCs, categories {sorted(set(groups[ok]))}; DCATH {x[ok].mean():.4f}, coverage {pub[0][ok].mean():.1%}')
            for a, v in arms.items(): print(f'    vs {a:22s} {ratio(x[ok], v[1][ok])}, 98.33% {ratio(x[ok], v[1][ok], None, 100 - 5 / 3)}')
            for a, b in (('Theta', 'simple rule'), ('safety stock', 'safety stock'), ('Mean rule', 'mean rule')): print(f'    cost vs {a:12s} {ratio(rs0[ok], R["cost3"][b].mean(0)[ok])}')
            stop, zero = (V3[:, 69:] == 0).all(1), V3[:, 60:].sum(1) == 0; bl = pub[4]; early = (V3[:, 57:60] == 0).all(1)
            print(f'  no sale in the last 3 months: {stop.sum()} UPCs ({stop.mean():.1%}), {bl[stop].sum() / bl.sum():.1%} of the misses below, coverage {pub[0][stop].mean():.1%}; the rest: below {bl[~stop].mean():.1%}, above {pub[3][~stop].mean():.1%}, coverage {pub[0][~stop].mean():.1%}; no sale in the whole test year {zero.sum()}; no sale in the 3 months before it {early.sum()}')
        if name != 'D1':
            kd = K['DCATH'].mean(0); print('  cost, mean over r:', ', '.join(f'{a} {v.mean():.4f}' for a, v in K.items())); pg = lambda a: 100 * np.mean([abs(E[a][k].mean() - TAU[k]) for k in range(4)])
            if name == 'D3': assert np.allclose(K['Safety stock'], R['cost3']['safety stock'], atol=1e-6) and abs(kd.mean() - R['cost3']['C1 alone'].mean()) < 5e-3; kd = R['cost3']['C1 alone'].mean(0)
            for a in ('Theta', 'Mean rule', 'Constant', 'Safety stock', 'DCATH no multiplier'): v = K[a].mean(0); print(f'    DCATH vs {a:20s} 97.5% {ratio(kd, v, None, 97.5)} | 95% {ratio(kd, v)} | by group 95% {ratio(kd, v, groups)} 97.5% {ratio(kd, v, groups, 97.5)} | DCATH cheaper in {(kd < v).mean():.1%} of products | rb {rb(kd, v)}')
            print('    zero floor in every arm: vs Theta', ratio(K['DCATH floor'].mean(0), K['Theta floor'].mean(0)), '| vs safety stock', ratio(K['DCATH floor'].mean(0), K['Safety stock floor'].mean(0)))
            print('    mean calibration gap (pp):', ', '.join(f'{a} {pg(a):.2f}' for a in ('DCATH', 'DCATH no multiplier', 'Theta', 'Mean rule', 'Constant', 'Safety stock')))
        if name == 'D2': print('  cost by r, DCATH vs safety stock:', [f'{100 * (K["DCATH"][k].mean() / K["Safety stock"][k].mean() - 1):+.1f}%' for k in range(4)], '| vs Theta', [f'{100 * (K["DCATH"][k].mean() / K["Theta"][k].mean() - 1):+.1f}%' for k in range(4)])
        OUT[name] = dict(score=S, cost=K, excess=E)
    print('\nunits outside the clamp [exp(-7), exp(2)] in any seed, over all unit calls:', unit.clamped)
    pickle.dump(OUT, open(os.path.join(D, 'review_checks.pkl'), 'wb'))


if __name__ == '__main__': main()
