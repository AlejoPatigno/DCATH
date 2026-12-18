"""Baselines added after the pre-specified comparisons (2026-12-18), from the saved E3 cells; no forecaster is refitted.

Needs confirm_cells.pkl, m5_cells.pkl, e3_cells.pkl and e3_result.pkl. First reproduces the published Theta, mean-rule and
raw Zarpas scores, then scores the new arms with the same halves, calibration cells and paired bootstrap (95%, reported only).
New arms: conformal ETS (ETS centre, own half width), constant unit (equal-weight centre, level as unit), ETS unit (equal-weight
centre, ETS half width), conformal Zarpas (raw bootstrap interval, one conformal multiplier around its median, or CQR offset).
"""
import os, pickle
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
load = lambda p: pickle.load(open(os.path.join(D, p), 'rb'))
q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]
TAU, RS = (.5, 2 / 3, .8, .9), (1, 2, 4, 9)


def score(y, lo, hi):
    return np.stack([(y >= lo) & (y <= hi), hi - lo + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo])


def cells(light, zar, ids, l, o, tag):
    r = [light[s, l, o] for s in ids]; z = [zar[tag, s, l, o] for s in ids]; g = lambda f, v=r: np.array([f(x) for x in v], float)
    L = g(lambda x: x['level']); Z = np.array([x['Q'][:101] for x in z]) / g(lambda x: x['level'], z)[:, None]
    C = np.clip(np.column_stack([g(lambda x: x['ets'][1]), g(lambda x: x['theta']), g(lambda x: x['last'])]) / L[:, None], 0, 4)
    return dict(C=C, y=g(lambda x: x['S']) / L, z=g(lambda x: x['z']) / L + 1e-4, w=g(lambda x: x['ets'][2] - x['ets'][0]) / 2 / L + 1e-4, q05=Z[:, 5], med=Z[:, 50], q95=Z[:, 95])


UNIT = {'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z']),
        'conformal ETS': lambda d: (d['C'][:, 0], d['w']), 'constant unit': lambda d: (d['C'].mean(1), np.ones(len(d['y']))), 'ETS unit': lambda d: (d['C'].mean(1), d['w'])}


def interval(a, T, Q):
    if a == 'Zarpas raw': return T['q05'], T['q95']
    if a == 'conformal Zarpas':
        s = q(np.maximum((Q['med'] - Q['y']) / np.maximum(Q['med'] - Q['q05'], 1e-4), (Q['y'] - Q['med']) / np.maximum(Q['q95'] - Q['med'], 1e-4)))
        return T['med'] - s * np.maximum(T['med'] - T['q05'], 1e-4), T['med'] + s * np.maximum(T['q95'] - T['med'], 1e-4)
    if a == 'CQR Zarpas': s = q(np.maximum(Q['q05'] - Q['y'], Q['y'] - Q['q95'])); return T['q05'] - s, np.maximum(T['q95'] + s, T['q05'] - s)
    (c1, u1), (c0, u0) = UNIT[a](Q), UNIT[a](T); s = q(np.abs(Q['y'] - c1) / u1); return c0 - s * u0, c0 + s * u0


def ratio(x, y, B=4000):
    J = np.random.default_rng(1).integers(0, len(x), (B, len(x))); r = x[J].mean(1) / y[J].mean(1) - 1
    return 100 * (x.mean() / y.mean() - 1), *100 * np.percentile(r, [2.5, 97.5])


def main():
    R, Z = load('kaggle_out_e3/e3_result.pkl'), load('kaggle_out_e3/e3_cells.pkl')
    SETS = {'D1': ('M4', load('kaggle_out_confirm/confirm_cells.pkl'), R['S'], R['half'], R['res']), 'D2': ('M5', load('kaggle_out_m5/m5_cells.pkl'), R['S5'], R['half5'], R['res5']), 'D3': ('D3', Z['LT'], R['S3'], R['half3'], R['res3'])}
    ARMS = [*UNIT, 'Zarpas raw', 'conformal Zarpas', 'CQR Zarpas']; OUT = {}
    for name, (tag, light, ids, half, ref) in SETS.items():
        n = len(ids); P = {(l, o): cells(light, Z['ZR'], ids, l, o, tag) for l, o in ((36, 1), (48, 1), (36, 0), (48, 0)) if (name, l, o) != ('D2', 48, 1)}
        res = {a: np.zeros((5, n)) for a in ARMS}; cost = {a: np.zeros((4, n)) for a in UNIT}
        for h in (0, 1):
            te, ot = np.flatnonzero(half == h), np.flatnonzero(half != h); ca = ot
            if name == 'D1': p = np.random.default_rng(2026 + h).permutation(ot); ca = p[int(.7 * len(p)):]
            assert not set(te) & set(ca)
            for l in (36, 48):
                T = {k: v[te] for k, v in P[l, 0].items()}; Q = {k: v[ca] for k, v in P[36 if name == 'D2' else l, 1].items()}
                for a in ARMS: res[a][:, te] += score(T['y'], *interval(a, T, Q)) / 2
                for a in UNIT:
                    (c1, u1), (c0, u0) = UNIT[a](Q), UNIT[a](T)
                    for k, r in enumerate(RS): x = c0 + q((Q['y'] - c1) / u1, TAU[k]) * u0; cost[a][k, te] += (np.maximum(x - T['y'], 0) + r * np.maximum(T['y'] - x, 0)) / 2
        for a in ('simple rule', 'mean rule', 'Zarpas raw'): d = np.abs(res[a][1] - ref[a][1]).max(); assert d < 1e-3 and abs(res[a][1].mean() - ref[a][1].mean()) < 1e-5, (name, a, d)
        if name == 'D3':
            for a in ('simple rule', 'mean rule'): assert np.abs(cost[a] - R['cost3'][a]).max() < 1e-3, a
        print(f'\n{name}: n = {n}; Theta, mean rule and raw Zarpas reproduce the published per-series scores')
        H = ref['C1 alone']; print(f'  {"DCATH equal weights":18s} {H[1].mean():.4f} | cov {H[0].mean():.1%} above {H[3].mean():.1%} below {H[4].mean():.1%} width {H[2].mean():.3f}')
        for a in ARMS:
            v = res[a]; e = ratio(H[1], v[1]); OUT[name, a] = dict(res=v, change=e)
            print(f'  {a:18s} {v[1].mean():.4f} | cov {v[0].mean():.1%} above {v[3].mean():.1%} below {v[4].mean():.1%} width {v[2].mean():.3f} | DCATH change {e[0]:+.1f}% [{e[1]:+.1f}, {e[2]:+.1f}]')
        if name == 'D3':
            hc = R['cost3']['C1 alone'].mean(0)
            for a in UNIT: e = ratio(hc, cost[a].mean(0)); OUT[name, a]['cost'] = (cost[a], e); print(f'  cost {a:18s} {cost[a].mean():.4f} | DCATH {hc.mean():.4f}, change {e[0]:+.1f}% [{e[1]:+.1f}, {e[2]:+.1f}]')
    pickle.dump(OUT, open(os.path.join(D, 'posthoc_baselines.pkl'), 'wb'))


if __name__ == '__main__': main()
