"""T5 of icmd-annual-total-case: risk ranking (Problem 2 of icmd_rule.md, as amended on 2026-12-15).
Reuses t4_production.py up to (not including) its production scoring: same ICMD cells, KRR rows and hybrid.
Local CPU only (private data). SMOKE=1 runs on T4's synthetic panel. Outputs: t5_risk.txt / t5_smoke.txt."""
import os, sys, pickle
from pathlib import Path
D = Path(__file__).resolve().parent; T4 = D / 't4_production.py'
src = T4.read_text(encoding='utf8'); cut = src.index('RES = {w: window(w)')
ns = {'__file__': str(T4), '__name__': '__main__'}; exec(compile(src[:cut], str(T4), 'exec'), ns)
np, P, LINES, SMOKE = ns['np'], ns['P'], ns['LINES'], ns['SMOKE']
LINES.clear()  # keep only T5 lines in the output
H, prep, CELL, CELLS, KR, SET, WIN, LS, S = (ns[k] for k in ('H', 'prep', 'CELL', 'CELLS', 'KR', 'SET', 'WIN', 'LS', 'S'))
Y, col, pos, cohort = ns['Y'], ns['col'], ns['pos'], ns['cohort']

def rank(a): return np.argsort(np.argsort(a, kind='stable'), kind='stable').astype(float)
def avg_rank(a):  # average ranks for ties, as Spearman expects
    a = np.asarray(a, float); r = rank(a)
    vals, cnt = np.unique(a, return_counts=True)
    for v in vals[cnt > 1]:
        m = a == v; r[m] = r[m].mean()
    return r
def rho(x, y): return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])
def boot(f, n, ci=95.):
    J = np.random.default_rng(1).integers(0, n, (4000, n)); b = np.array([f(j) for j in J]); b = b[np.isfinite(b)]
    return np.percentile(b, [(100 - ci) / 2, 100 - (100 - ci) / 2])
def verdict(m, lo, hi): return 'SUPPORTED' if m > 0 and lo > 0 else 'REFUTED' if hi < 0 else 'INCONCLUSIVE'
def topq(score, real):
    k = int(np.ceil(len(real) / 4)); a = set(np.argsort(-score, kind='stable')[:k]); b = set(np.argsort(-real, kind='stable')[:k]); return len(a & b) / k

assert rho([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and rho([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0 and abs(rho([1, 1, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-12

def window(w):
    _, tst = WIN[w]; _, tp = SET[w]; ps = [p for p in tp if all((p, tst, l) in CELL for l in LS) and (p, tst) in KR]; i = pos(tst); n = len(ps)
    width, err = np.zeros(n), np.zeros(n)
    for l in LS:
        x = prep([CELL[p, tst, l] for p in ps], l); _, u = H(x)  # relative unit; the calibrated width is a common multiple of it
        fc = np.array([KR[p, tst]['fc_total'] if p in cohort else KR[p, tst]['naive_total'] for p in ps])  # company practice: KRR for the cohort, Naive for the rest
        act = np.array([KR[p, tst]['actual_total'] for p in ps]); assert np.allclose(act, x['y'] * x['L'], rtol=1e-6)
        width += u / len(LS); err += np.abs(act - fc) / x['L'] / len(LS)
    h24 = np.array([Y[i - 23:i + 1, col[p]] for p in ps]); m24 = h24.mean(1); assert np.all(m24 > 0), 'zero mean in the last 24 months'
    cv = h24.std(1, ddof=1) / m24
    assert n == len(set(ps)) and np.all(np.isfinite(width)) and np.all(np.isfinite(err)) and np.all(err >= 0) and np.all(np.isfinite(cv))
    rh, rc = rho(width, err), rho(cv, err); dlo, dhi = boot(lambda j: rho(width[j], err[j]) - rho(cv[j], err[j]), n); hlo, hhi = boot(lambda j: rho(width[j], err[j]), n); clo, chi = boot(lambda j: rho(cv[j], err[j]), n)
    P(f'\n===== {w}{" (DECIDES H4)" if w == "W2" else " (reported)"}: test origin {tst}, wide set {n} products (cohort {sum(p in cohort for p in ps)}); realized risk = |company practice error| / level, mean over 36 and 48 months =====')
    P(f'  Spearman, hybrid relative width vs realized risk: {rh:+.3f} [{hlo:+.3f}, {hhi:+.3f}]')
    P(f'  Spearman, CV of the last 24 months vs realized risk: {rc:+.3f} [{clo:+.3f}, {chi:+.3f}]')
    v = verdict(rh - rc, dlo, dhi); P(f'  DECISION (fourth amendment), difference hybrid - CV: {rh - rc:+.3f} [{dlo:+.3f}, {dhi:+.3f}] (95%) -> {v}')
    P(f'  share of the realized top-quartile errors caught by the top quartile: hybrid {topq(width, err):.2f}, CV {topq(cv, err):.2f} (k = {int(np.ceil(n / 4))})')
    return dict(ps=ps, width=width, err=err, cv=cv, rho=(rh, rc), diff=(rh - rc, dlo, dhi), verdict=v)

P('T5 risk ranking' + (' (SMOKE)' if SMOKE else '') + ': decision on the difference of Spearman correlations (icmd_rule.md, fourth amendment); 95% bootstrap over products, 4,000 resamples, seed 1')
RES = {w: window(w) for w in ('W2', 'W1')}

# public check (already used series, reported as such): o = 0 test year of the confirmation series; realized risk = |y - hybrid centre| (relative)
wp, ep = np.zeros(len(S)), np.zeros(len(S))
for l in LS:
    x = prep([CELLS[s, l, 0] for s in S], l); c, u = H(x); wp += u / len(LS); ep += np.abs(x['y'] - c) / len(LS)
rp = rho(wp, ep); plo, phi = boot(lambda j: rho(wp[j], ep[j]), len(S))
P(f'\n===== public check (reported; the {len(S)} confirmation series, already used): Spearman, hybrid relative width vs |realized total - hybrid centre| / level, o = 0: {rp:+.3f} [{plo:+.3f}, {phi:+.3f}] =====')
P(f'\nH4 on W2: {RES["W2"]["verdict"]}')
sfx = 't5_smoke' if SMOKE else 't5_risk'; open(D / f'{sfx}.txt', 'w', encoding='utf8').write('\n'.join(LINES) + '\n')
pickle.dump(dict(RES=RES, public=(rp, plo, phi)), open(D / f'{sfx}.pkl', 'wb'))
