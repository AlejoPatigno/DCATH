"""E5 of experiments-annual-totals-from-short-monthly-series-v01.md: company production quantities (Problem 1 of icmd_rule.md) with the public calibration
errors taken from series DISJOINT from those that trained the width (T4 calibrated in-sample). Reuses t4_production.py (exec of its source up to its hybrid training:
same ICMD cells, KRR rows, wide sets, prep/train/wq/ratio helpers). D1 series split in two halves (seed 2026): width trained on the o = 1 cells of one half (5 seeds),
public calibration errors from the other half's o = 1 cells; both assignments run, each product's cost/share/coverage is the mean over the two.
Untrained arms (Theta one factor = 'simple rule', mean rule) keep the all-series public errors, KRR calibrated keeps its 500-series subset (icmd_rule.md amendment).
Local CPU only (private data). SMOKE=1: synthetic panel. Outputs: e5_icmd.txt / .pkl (e5_smoke.* in smoke mode). key.csv is never opened (open is wrapped)."""
import io, builtins, pickle
from pathlib import Path
D = Path(__file__).resolve().parent; T4 = D / 't4_production.py'
_open = builtins.open
def _guard(f, *a, **kw):
    assert 'key.csv' not in str(f), 'key.csv access refused'
    return _open(f, *a, **kw)
builtins.open = io.open = _guard
src = T4.read_text(encoding='utf8'); cut = src.index('# hybrids:')
n4 = {'__file__': str(T4), '__name__': '__main__'}; exec(compile(src[:cut], str(T4), 'exec'), n4)
(np, torch, P, LINES, SMOKE, prep, train, One, tt, loss, wq, ratio, CELLS, CELL, KR, K4, S, SET, WIN, LS, RS, TAU, pos, cohort, NormalDist, time, t0) = (n4[k] for k in (
    'np', 'torch', 'P', 'LINES', 'SMOKE', 'prep', 'train', 'One', 'tt', 'loss', 'wq', 'ratio', 'CELLS', 'CELL', 'KR', 'K4', 'S', 'SET', 'WIN', 'LS', 'RS', 'TAU', 'pos', 'cohort', 'NormalDist', 'time', 't0'))
LINES.clear(); NB = 4000

# ---- public cells: only o = 1 is ever read (the test year o = 0 of the public series is never touched) ----
USED = set()
def rows(ids, l):
    USED.update((s, l, 1) for s in ids); return [CELLS[s, l, 1] for s in ids]
PUB = {l: prep(rows(S, l), l) for l in LS}
ids500 = sorted(K4); assert len(ids500) == (60 if SMOKE else 500) and all((s, 48, 1) in CELLS for s in ids500)
P500 = prep(rows(ids500, 48), 48); P500['K'] = np.array([K4[s]['fc_total'] for s in ids500]) / P500['L']; assert np.allclose([K4[s]['actual_total'] for s in ids500], P500['y'] * P500['L'])

# ---- the two halves (seed 2026) ----
perm = np.random.default_rng(2026).permutation(len(S)); HALF = [[S[i] for i in perm[:len(S) // 2]], [S[i] for i in perm[len(S) // 2:]]]
assert not set(HALF[0]) & set(HALF[1]) and set(HALF[0]) | set(HALF[1]) == set(S)

def ens_on(ids, mk):
    """five seeds averaged, trained only on the o = 1 cells of `ids` (both history lengths), exactly as t4_production.ens"""
    d = {x: np.concatenate([prep(rows(ids, l), l)[x] for l in LS]) for x in ('X', 'C', 'y', 'z')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9
    dt = dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y']), z=tt(d['z'])); ms = [train(dt, seed, mk) for seed in range(5)]
    with torch.no_grad(): ls = float(np.mean([float(loss(m, dt)) for m in ms]))
    def f(x):
        with torch.no_grad(): o = [m(tt((x['X'] - mu) / sd), tt(x['C']), tt(x['z'])) for m in ms]
        return np.mean([a[0].numpy() for a in o], 0).astype(float), np.exp(np.mean([np.log(a[1].numpy()) for a in o], 0)).astype(float)
    return f, [torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms], ls
MODELS = []
for h in (0, 1):
    Hh, wH, lH = ens_on(HALF[h], One); HEh, wE, lE = ens_on(HALF[h], lambda p, m: One(p, m, True)); MODELS.append((Hh, HEh))
    P(f'width trained on half {h} ({len(HALF[h])} series, {round(time.time() - t0)} s): train-half interval-score loss learned {lH:.4f}, equal {lE:.4f}; learned weights (ETS, Theta, last) five seeds {wH}; equal weights {wE[0]}')
ARMS = ('hybrid', 'hybrid equal weights', 'simple rule', 'mean rule', 'KRR calibrated'); ALL = ARMS + ('safety stock', 'company plan'); NAME = {'hybrid': 'Hybrid, learned weights', 'hybrid equal weights': 'Hybrid, equal weights', 'KRR calibrated': 'KRR calibrated', 'simple rule': 'Theta with one factor', 'mean rule': 'Mean rule', 'safety stock': 'Textbook safety stock', 'company plan': 'Company plan, no margin'}
def units(h): return {'hybrid': MODELS[h][0], 'hybrid equal weights': MODELS[h][1], 'simple rule': lambda x: (x['C'][:, 1], x['z']), 'mean rule': lambda x: (x['C'].mean(1), x['z']), 'KRR calibrated': lambda x: (x['K'], x['z'])}
def ci(b): return np.percentile(b, [2.5, 97.5])

def window(w):
    cal, tst = WIN[w]; assert pos(cal) + 12 <= pos(tst), 'calibration year must end by the test origin'; cp, tp = SET[w]
    ok_t = [p for p in tp if all((p, tst, l) in CELL for l in LS) and (p, tst) in KR]; ok_c = [p for p in cp if (p, cal, 36) in CELL and (p, cal) in KR]; n = len(ok_t); assert n == len(set(ok_t))
    def mk(o, ps, l):
        x = prep([CELL[p, o, l] for p in ps], l); x['K'] = np.array([KR[p, o]['fc_total'] for p in ps]) / x['L']; assert np.allclose([KR[p, o]['actual_total'] for p in ps], x['y'] * x['L'], rtol=1e-6)
        x['last'] = np.array([CELL[p, o, l]['last'] for p in ps]) / x['L']; x['sd'] = np.array([CELL[p, o, l]['sd12'] for p in ps]) / x['L']; return x
    T = {l: mk(tst, ok_t, l) for l in LS}; Q = mk(cal, ok_c, 36); coh = np.array([p in cohort for p in ok_t]); assert coh.sum() == 19; nd = NormalDist()
    z = lambda: {a: np.zeros(n) for a in ALL}; cost, cov, qty4 = z(), z(), z(); share = {a: np.zeros((4, n)) for a in ALL}; yy = np.zeros(n)
    for l in LS: yy += T[l]['y'] / len(LS)
    for h in (0, 1):
        U = units(h); trained = {'hybrid', 'hybrid equal weights'}; wgt = .5 / 2  # each assignment weighs 1/2
        for l in LS:
            t_ = T[l]; y = t_['y']; f = wgt / len(LS)
            def add(a, k, x):
                assert np.all(np.isfinite(x)) and 0 < TAU[k] < 1; r = RS[k]; cc = np.maximum(x - y, 0) + r * np.maximum(y - x, 0); assert np.all(cc >= 0)
                cost[a] += cc / len(RS) * f * 2; share[a][k] += (y <= x) * f * 2
                if k == 2: qty4[a] += x * f * 2
            for k in range(4): add('safety stock', k, t_['last'] + nd.inv_cdf(TAU[k]) * np.sqrt(12) * t_['sd']); add('company plan', k, t_['K'])
            for a in ARMS:
                c1, u1 = U[a](Q); e_i = (Q['y'] - c1) / u1
                pub = P500 if a == 'KRR calibrated' else PUB[l]  # untrained arms: all-series public errors; trained: other half only
                if a in trained: pub = prep(rows(HALF[1 - h], l), l)
                c2, u2 = U[a](pub); e_p = (pub['y'] - c2) / u2; c0, u0 = U[a](t_)
                E, W = np.r_[e_i, e_p], np.r_[np.full(len(e_i), .5 / len(e_i)), np.full(len(e_p), .5 / len(e_p))]
                for k in range(4): add(a, k, c0 + wq(E, W, TAU[k]) * u0)
                s = wq(np.abs(E), W, .9); assert np.isfinite(s); cov[a] += ((y >= c0 - s * u0) & (y <= c0 + s * u0)) * f * 2
    return dict(ps=ok_t, coh=coh, cost=cost, share=share, cov=cov, qty4=qty4, y=yy, cal_n=len(ok_c))

def report(w, R):
    n, coh = len(R['ps']), R['coh']; P(f'\n########## {w} ({"PRIMARY" if w == "W2" else "reported"}): calibration origin {WIN[w][0]}, test origin {WIN[w][1]}; test products {n}, ICMD calibration products {R["cal_n"]}; mean over history 36 and 48 and over the two halves ##########')
    try: old = pickle.load(open(D / ('t4_smoke.pkl' if SMOKE else 't4_result.pkl'), 'rb'))['RES'][w]; assert old['ps'] == R['ps']
    except Exception as e: old = None; P(f'  (earlier in-sample run not comparable: {e!r})')
    for pop, m in (('COHORT (19 products, the population of the question)', coh), ('WIDE SET (reported)', np.ones(n, bool))):
        J = np.random.default_rng(1).integers(0, m.sum(), (NB, m.sum())); P(f'\n===== {w} {pop}: {m.sum()} products; 95% bootstrap over products, {NB} resamples, seed 1 (descriptive, no decision) =====')
        P(f'  {"arm":26s} mean rel. cost   [lower, upper]   coverage 90%   mean |per-tau gap|   earlier in-sample cost (change)')
        for a in [a for a in ALL if a != 'company plan' or pop[0] == 'C']:
            c = R['cost'][a][m]; lo, hi = ci(c[J].mean(1)); gap = np.mean([abs(R['share'][a][k][m].mean() - TAU[k]) for k in range(4)]); cv = f'{R["cov"][a][m].mean():.3f}' if a in ARMS else 'n/a'
            o = f'{old["cost"]["half"][a][m].mean():.4f} ({c.mean() - old["cost"]["half"][a][m].mean():+.4f})' if old else 'n/a'
            P(f'  {NAME[a]:26s} {c.mean():.4f}          [{lo:.4f}, {hi:.4f}]   {cv:>8s}       {gap:.3f}               {o}')
        P('  share of products at or below the quantity (target ' + ', '.join(f'{t:.3f}' for t in TAU) + '):'); [P(f'    {NAME[a]:26s} ' + ' '.join(f'{R["share"][a][k][m].mean():.3f}' for k in range(4))) for a in ALL if a != 'company plan' or pop[0] == 'C']
        P('  descriptive comparisons of the equal-weight hybrid (95% interval of cost ratio - 1; labels describe the interval only, 19 products cannot decide H3):')
        for b in ('KRR calibrated', 'simple rule', 'safety stock') + (('company plan',) if pop[0] == 'C' else ()):
            r, lo, hi, v = ratio(R['cost']['hybrid equal weights'][m], R['cost'][b][m]); P(f'    equal-weight hybrid vs {NAME[b]}: {100 * r:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {v}')
        if pop[0] == 'C':
            rg = np.random.default_rng(1); idx = np.flatnonzero(m); pick = rg.choice(idx, 6, replace=False); P('  (c) examples at r = 4, 6 cohort products drawn with seed 1 (opaque ids; quantities relative to the product level): realized | hybrid eq | KRR calibrated | company plan')
            for i in pick: P(f'    {R["ps"][i]}: {R["y"][i]:.3f} | {R["qty4"]["hybrid equal weights"][i]:.3f} | {R["qty4"]["KRR calibrated"][i]:.3f} | {R["qty4"]["company plan"][i]:.3f}')

P('E5 company production quantities, public calibration disjoint from training' + (' (SMOKE: synthetic panel)' if SMOKE else '') + f': D1 halves seed 2026 ({len(HALF[0])} + {len(HALF[1])} series); calibration weights 0.5 ICMD / 0.5 public; cost ratios r = 1, 2, 4, 9')
RES = {w: window(w) for w in ('W2', 'W1')}
for w in RES: report(w, RES[w])
# asserts: only o = 1 public cells read (test year o = 0 never used), all scores finite
assert all(o == 1 for _, _, o in USED) and all(np.all(np.isfinite(RES[w]['cost'][a])) for w in RES for a in ALL)
P(f'\nChecks passed: key.csv never opened (open wrapped); training halves disjoint from calibration halves (asserted on ids); only public o = 1 cells read ({len(USED)} cells); ICMD calibration year ends by the test origin; all scores finite. Total {round(time.time() - t0)} s')
sfx = 'e5_smoke' if SMOKE else 'e5_icmd'; open(D / f'{sfx}.txt', 'w', encoding='utf8').write('\n'.join(LINES) + '\n'); pickle.dump(dict(RES=RES, halves=HALF), open(D / f'{sfx}.pkl', 'wb'))
