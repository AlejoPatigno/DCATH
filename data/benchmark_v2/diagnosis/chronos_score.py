"""Score zero-shot Chronos-2 on D1-D3 under chronos_rule.md, with the halves, calibration cells and paired bootstrap of posthoc_baselines.py.
Run after the notebook: python chronos_score.py (needs kaggle_out_chronos/chronos.pkl and the cells named in posthoc_baselines.py)."""
import os, pickle
import numpy as np
from posthoc_baselines import D, RS, TAU, load, q, ratio, score


def main():
    K = load('kaggle_out_chronos/chronos.pkl'); row = {k: i for i, k in enumerate(K['keys'])}; V = K['Q'].astype(float).sum(1); R = load('kaggle_out_e3/e3_result.pkl'); OUT = {}
    SETS = {'D1': (load('kaggle_out_confirm/confirm_cells.pkl'), R['S'], R['half'], R['res']), 'D2': (load('kaggle_out_m5/m5_cells.pkl'), R['S5'], R['half5'], R['res5']), 'D3': (load('kaggle_out_e3/e3_cells.pkl')['LT'], R['S3'], R['half3'], R['res3'])}
    for name, (light, ids, half, ref) in SETS.items():
        def cell(l, o):
            c = [light[s, l, o] for s in ids]; i = [row[name, s, l, o] for s in ids]; L, y = (np.array([x[k] for x in c], float) for k in ('level', 'S'))
            assert np.allclose(K['total'][i], y, rtol=1e-6), (name, l, o, 'the notebook read another test year'); v = V[i] / L[:, None]
            return dict(y=y / L, lo=v[:, 0], mid=v[:, 1], hi=v[:, 2], u=np.maximum((v[:, 2] - v[:, 0]) / 2, 1e-4))
        P = {(l, o): cell(l, o) for l, o in ((36, 1), (48, 1), (36, 0), (48, 0)) if (name, l, o) != ('D2', 48, 1)}
        res = {a: np.zeros((5, len(ids))) for a in ('raw', 'conformal')}; cost = np.zeros((4, len(ids)))
        for h in (0, 1):
            te, ca = np.flatnonzero(half == h), np.flatnonzero(half != h)
            if name == 'D1': p = np.random.default_rng(2026 + h).permutation(ca); ca = p[int(.7 * len(p)):]
            assert not set(te) & set(ca)
            for l in (36, 48):
                T = {k: v[te] for k, v in P[l, 0].items()}; C = {k: v[ca] for k, v in P[36 if name == 'D2' else l, 1].items()}; e = (C['y'] - C['mid']) / C['u']; s = q(np.abs(e))
                res['raw'][:, te] += score(T['y'], T['lo'], T['hi']) / 2; res['conformal'][:, te] += score(T['y'], T['mid'] - s * T['u'], T['mid'] + s * T['u']) / 2
                for k, r in enumerate(RS): x = T['mid'] + q(e, TAU[k]) * T['u']; cost[k, te] += (np.maximum(x - T['y'], 0) + r * np.maximum(T['y'] - x, 0)) / 2
        H = ref['C1 alone']; print(f'\n{name}: n = {len(ids)}; DCATH {H[1].mean():.4f}')
        for a, v in res.items():
            e = ratio(H[1], v[1]); OUT[name, a] = dict(res=v, change=e); print(f'  Chronos-2 {a:10s} {v[1].mean():.4f} | cov {v[0].mean():.1%} above {v[3].mean():.1%} below {v[4].mean():.1%} width {v[2].mean():.3f} | DCATH change {e[0]:+.1f}% [{e[1]:+.1f}, {e[2]:+.1f}]')
        if name == 'D3':
            hc = R['cost3']['C1 alone']; e = ratio(hc.mean(0), cost.mean(0)); OUT[name, 'cost'] = (cost, e); print(f'  cost {cost.mean():.4f} | DCATH {hc.mean():.4f}, change {e[0]:+.1f}% [{e[1]:+.1f}, {e[2]:+.1f}]; per r', [f'{c.mean():.4f}' for c in cost], [f'{c.mean():.4f}' for c in hc])
    pickle.dump(OUT, open(os.path.join(D, 'chronos_score.pkl'), 'wb'))


if __name__ == '__main__': main()
