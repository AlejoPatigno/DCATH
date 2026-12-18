"""E4 of experiments-annual-totals-from-short-monthly-series-v01.md: new comparators for the risk ranking on the company's products (ICMD wide set).
Extends t5_risk.py (exec of its source up to `def window`: same ICMD cells, KRR rows, hybrids, rank/rho/topq helpers). Local CPU only (private data).
Statistic D = rho(hybrid, equal weights) - max(rho(ETS relative half width), rho(z/l)); the better comparator is re-chosen inside every bootstrap resample.
SMOKE=1: T4's synthetic panel. Outputs: e4_icmd.txt / .pkl (e4_smoke.* in smoke mode). key.csv is never opened (open is wrapped)."""
import io, builtins, pickle
from pathlib import Path
D = Path(__file__).resolve().parent; T5 = D / 't5_risk.py'
_open = builtins.open
def _guard(f, *a, **kw):
    assert 'key.csv' not in str(f), 'key.csv access refused'
    return _open(f, *a, **kw)
builtins.open = io.open = _guard
src = T5.read_text(encoding='utf8'); cut = src.index('def window(w):')
ns5 = {'__file__': str(T5), '__name__': '__main__'}; exec(compile(src[:cut], str(T5), 'exec'), ns5); n4 = ns5['ns']  # n4: T4's namespace
np, P, LINES, SMOKE, rho, avg_rank, topq, verdict = (ns5[k] for k in ('np', 'P', 'LINES', 'SMOKE', 'rho', 'avg_rank', 'topq', 'verdict'))
H, HE, prep, CELL, KR, SET, WIN, LS, Y, col, pos, cohort = (n4[k] for k in ('H', 'HE', 'prep', 'CELL', 'KR', 'SET', 'WIN', 'LS', 'Y', 'col', 'pos', 'cohort'))
LINES.clear(); NB = 4000

def boot_idx(n): return np.random.default_rng(1).integers(0, n, (NB, n))  # the same resamples for every statistic of a window
def ci(b): b = b[np.isfinite(b)]; return np.percentile(b, [2.5, 97.5])
def pval(b): b = b[np.isfinite(b)]; return min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
assert abs(pval(np.array([1., 2, 3])) - 0.0) < 1e-12 and pval(np.array([-1., 1])) == 1.0

def window(w):
    _, tst = WIN[w]; _, tp = SET[w]; ps = [p for p in tp if all((p, tst, l) in CELL for l in LS) and (p, tst) in KR]; i = pos(tst); n = len(ps)
    S = {k: np.zeros(n) for k in ('hyb', 'hybL', 'ets', 'zl')}; err = np.zeros(n)
    for l in LS:
        x = prep([CELL[p, tst, l] for p in ps], l)
        S['hyb'] += H_eq(x)[1] / len(LS); S['hybL'] += H(x)[1] / len(LS); S['ets'] += x['w'] / len(LS); S['zl'] += x['z'] / len(LS)  # w = ETS 90% half width / level, z = yearly change / level (Eq. 3 / Eq. 2)
        fc = np.array([KR[p, tst]['fc_total'] if p in cohort else KR[p, tst]['naive_total'] for p in ps]); act = np.array([KR[p, tst]['actual_total'] for p in ps]); assert np.allclose(act, x['y'] * x['L'], rtol=1e-6)
        err += np.abs(act - fc) / x['L'] / len(LS)
    h24 = np.array([Y[i - 23:i + 1, col[p]] for p in ps]); m24 = h24.mean(1); assert np.all(m24 > 0); S['cv'] = h24.std(1, ddof=1) / m24
    assert n == len(set(ps)) and np.all(err >= 0) and all(np.all(np.isfinite(v)) for v in list(S.values()) + [err]), 'non-finite score'
    # D = rho(hybrid) - max(rho(ets), rho(z/l)), recomputed on the resample: the better comparator is chosen inside it
    def Dstat(j, drop=None):
        r = lambda k: rho(S[k][j], err[j]); return r('hyb') - max(r('ets'), r('zl'))
    def Dvs(k): return lambda j: rho(S['hyb'][j], err[j]) - rho(S[k][j], err[j])
    J = boot_idx(n); allj = np.arange(n); rs = {k: rho(S[k], err) for k in S}
    bD = np.array([Dstat(j) for j in J]); d = Dstat(allj); lo, hi = ci(bD); pD = pval(bD)
    bv = {k: np.array([Dvs(k)(j) for j in J]) for k in ('ets', 'zl')}; dv = {k: (Dvs(k)(allj),) + tuple(ci(bv[k])) for k in bv}
    br = {k: np.array([rho(S[k][j], err[j]) for j in J]) for k in S}; rci = {k: tuple(ci(br[k])) for k in S}
    loo = np.array([Dstat(np.delete(allj, m)) for m in range(n)])
    top = {k: topq(S[k], err) for k in S}
    strict = verdict(d, lo, hi)  # criterion as declared: SUPPORTED iff lower bound > 0, REFUTED iff upper < 0
    P(f'\n===== {w}{" (PRIMARY, decides)" if w == "W2" else " (reported)"}: test origin {tst}, wide set {n} products (cohort {sum(p in cohort for p in ps)}); realized risk = |company practice error| / level, mean over L = 36 and 48 =====')
    names = {'hyb': 'Hybrid relative width, equal weights', 'ets': 'ETS relative half width', 'zl': 'Relative yearly change z/l', 'cv': 'CV of the last 24 months (reported)', 'hybL': 'Hybrid relative width, learned weights (reported)'}
    P(f'  {"risk score":52s} Spearman  [lower, upper]  top-quartile catch (k = {int(np.ceil(n / 4))})')
    for k in ('hyb', 'ets', 'zl', 'cv', 'hybL'): P(f'  {names[k]:52s} {rs[k]:+.3f}   [{rci[k][0]:+.3f}, {rci[k][1]:+.3f}]   {top[k]:.2f}')
    P(f'  D vs ETS relative half width: {dv["ets"][0]:+.3f} [{dv["ets"][1]:+.3f}, {dv["ets"][2]:+.3f}]; D vs z/l: {dv["zl"][0]:+.3f} [{dv["zl"][1]:+.3f}, {dv["zl"][2]:+.3f}]')
    better = 'ETS relative half width' if rs['ets'] >= rs['zl'] else 'z/l'
    P(f'  D = hybrid - better comparator (re-chosen in each resample; on the observed sample the better is {better}): {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (95%, {NB} resamples, seed 1), bootstrap two-sided p {pD:.4f} (no correction, one decision), n = {n}')
    P(f'  leave-one-product-out range of D: [{loo.min():+.3f}, {loo.max():+.3f}] (min product removed {ps[int(loo.argmin())]}, max {ps[int(loo.argmax())]})')
    P(f'  criterion as declared -> {strict}')
    return dict(ps=ps, S=S, err=err, rho=rs, rho_ci=rci, D=(d, lo, hi, pD), Dvs=dv, loo=loo, top=top, strict=strict, ranks={k: avg_rank(S[k]) for k in S}, ranks_err=avg_rank(err))

def matrix(R2, R1):
    d2, lo2, hi2, _ = R2['D']; one = [R2['Dvs'][k][1] > 0 for k in ('ets', 'zl')]; w1 = R1['strict']
    if hi2 < 0: return 'NOT SUPPORTED (refuted)'
    if lo2 > 0: return 'SUPPORTED' if w1 == 'SUPPORTED' else 'PARTIALLY SUPPORTED (W2 supported, W1 ' + w1.lower() + ')'
    if sum(one) == 1: return 'PARTIALLY SUPPORTED (lower bound above zero against one comparator only)'
    return 'INCONCLUSIVE'

def H_eq(x): return HE(x)
P('E4 risk ranking against new comparators' + (' (SMOKE: synthetic panel)' if SMOKE else '') + ': D = rho(hybrid, equal weights) - max(rho(ETS relative half width), rho(z/l)); 95% bootstrap over products, 4,000 resamples, seed 1; nothing fitted on ICMD (width = D1 model)')
RES = {w: window(w) for w in ('W2', 'W1')}
V = matrix(RES['W2'], RES['W1']); P(f'\nHYPOTHESIS MATRIX, H4 against the better comparator: {V}')
P('Readings: hybrid = equal-weight hybrid (t4 HE); learned-weight hybrid and CV reported only; D bootstrap p = 2 x min(share of resamples <= 0, >= 0); matrix labels: SUPPORTED = W2 lower bound > 0 and W1 also supported, PARTIALLY = W2 supported with W1 not, or lower bound > 0 against one comparator only, NOT SUPPORTED = W2 upper bound < 0.')
sfx = 'e4_smoke' if SMOKE else 'e4_icmd'; open(D / f'{sfx}.txt', 'w', encoding='utf8').write('\n'.join(LINES) + '\n'); pickle.dump(dict(RES=RES, verdict=V), open(D / f'{sfx}.pkl', 'wb'))
