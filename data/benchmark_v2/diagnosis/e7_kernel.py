"""E7 of experiments-annual-totals-from-short-monthly-series-v03.md: company-pooled mid-year correction (H8) on Dominick's 15 categories, plus the H7 read. Rule fixed in the protocol before any run; nothing is trained.
Method: the H8 proof of concept (Engram topic proposal/h8-poc-method). Cells: T6's light_h (k = 3, 6, 9) and pool_fit.light (k = 0, same seeds as E3), spliced by e7_build.py. Data: d3_monthly.npz of the private dataset annual-total-e3-data."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE and not os.environ.get('NO_PIP'): subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, glob, hashlib, io, lzma, pickle, time, warnings, numpy as np; from joblib import Parallel, delayed; from scipy.stats import wilcoxon, rankdata
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel; import statsmodels; print('statsmodels', statsmodels.__version__, flush=True)
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time(); LS = (36, 48); KS = (3, 6, 9); KALL = (0, 3, 6, 9); NB, NG, SEED = 5000, 1000, 2026
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k]))
W6 = np.load(io.BytesIO(g('W6')))  # (3 k, 5 seeds, 3): softmax weights over (ETS, Theta, last year) of T6's exported hybrid (t6_model.pkl, trained on fresh M4 o = 1 cells only)
REF = np.load(io.BytesIO(g('REF')))  # (1275 UPC, 2 L, 2 o in (1, 0)): mean-rule k = 0 centre of E3's D3 cells, divided by the level
_f = lambda f: os.path.join(os.environ['E7_DATA'], f) if os.environ.get('E7_DATA') else next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)))
d3 = np.load(_f('d3_monthly.npz')); S3 = [str(x) for x in d3['series_id']]; CAT3 = [str(x) for x in d3['category']]; Y3 = d3['values'].astype(float); MON3 = [str(x) for x in d3['months']]
# ---- assert: categories and UPCs consistent with d3_monthly.npz (the file that fed E3)
assert Y3.shape == (len(S3), 72) and len(set(S3)) == len(S3) == len(CAT3) and MON3[0] == '1991-05' and MON3[-1] == '1997-04' and np.isfinite(Y3).all() and (Y3 >= 0).all(), 'D3 file'
assert all(m == f'{1991 + (4 + i) // 12}-{(4 + i) % 12 + 1:02d}' for i, m in enumerate(MON3)), 'D3 months are not 72 consecutive months'
DIG = hashlib.sha256(('|'.join(S3) + '#' + '|'.join(CAT3)).encode()).hexdigest(); assert DIG == g('DIG').decode() and len(S3) == 1275 and len(set(CAT3)) == 15, 'UPCs or categories differ from d3_monthly.npz as packed'
print(len(S3), 'D3 UPCs', len(set(CAT3)), 'categories; ids and categories match the packed digest', flush=True)
FULL = {s: i for i, s in enumerate(S3)}
if SMOKE:  # 5 categories, at most 20 UPCs each
    cs = sorted(set(CAT3))[:5]; sel = [i for c in cs for i in [j for j, x in enumerate(CAT3) if x == c][:20]]; S3, CAT3, Y3 = [S3[i] for i in sel], [CAT3[i] for i in sel], Y3[sel]
n3 = len(S3); CATS = sorted(set(CAT3)); NC = len(CATS); cat = np.array([CATS.index(c) for c in CAT3]); fidx = np.array([FULL[s] for s in S3])
#CODE#
# ---- cells: k = 0 is pool_fit.light with E3's seeds; k = 3, 6, 9 is T6's light_h. Seed of a cell = E3's D3 offset + 8060 per k-block + (full UPC index * 4 + L index * 2 + o index), so the k = 0 block is E3's own
def cell(i, l, k, o):
    q = 22796 + 8060 * KALL.index(k) + int(fidx[i]) * 4 + LS.index(l) * 2 + (0 if o == 1 else 1)
    if k == 0:
        r = light(Y3[i], l, q, o);
        if r: r['ann'] = r['level']; r['known'] = 0.; r['k'] = 0
        return r
    return light_h(Y3[i], l, k, q, o)
J = [(i, l, k, o) for k in KALL for i in range(n3) for l in LS for o in (1, 0)]; print(len(J), 'cells', os.cpu_count(), 'cores', flush=True)
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(cell)(*j) for j in J); R = {j: r for j, r in zip(J, out)}
print(len(J), 'cells', round(time.time() - t0), 's; missing', sum(r is None for r in out), flush=True); pickle.dump(R, open(OUT + '/e7_cells.pkl', 'wb'))
# ---- assert: known_k uses only months 1..k of the target year, the remaining total only months k+1..12, read from the monthly file independently of the cell code
for (i, l, k, o), r in R.items():
    if not r: continue
    ts = 60 - 12 * o; assert MON3[ts] == ('1996-05', '1995-05')[o == 1], 'target year start'
    assert abs(r['known'] - Y3[i, ts:ts + k].sum()) < 1e-6 * max(1, abs(r['known'])) and abs(r['S'] - Y3[i, ts + k:ts + 12].sum()) < 1e-6 * max(1, r['S']), 'known months or remaining total are not months 1..k / k+1..12 of the target year'
    assert abs(r['ann'] - 12 * Y3[i, ts - l:ts].mean()) < 1e-6 * max(1, r['ann']), 'annual level is not 12 x mean of the L months before the target year'
print('known_k = months 1..k and remaining total = months k+1..12 of the target year, annual level from the L months before it: checked on', sum(r is not None for r in R.values()), 'cells', flush=True)
# ---- assert: the mean-rule k = 0 centre reproduces E3's D3 cells (same seeds, same code)
dev = [abs(((r['ets'][1] + r['theta'] + r['last']) / 3) / r['level'] - REF[fidx[i], LS.index(l), 0 if o == 1 else 1]) for (i, l, k, o), r in R.items() if k == 0 and r]
dev = np.array(dev); print(f'mean-rule k = 0 centre against E3 D3 cells, |difference| / level on {len(dev)} cells: median {np.median(dev):.1e}, 99.9th percentile {np.percentile(dev, 99.9):.1e}, max {dev.max():.1e}, cells above 1e-3: {(dev > 1e-3).sum()} (same seeds and code as E3; a cell above 1e-3 is an ETS optimiser landing on a different optimum on another platform)')
assert np.median(dev) < 1e-6 and np.percentile(dev, 99.9) < 1e-3 and dev.max() < 5e-2, 'mean-rule k = 0 centre does not reproduce E3'
# ---- per (k, o): residual r, deviation x (UPC level, averaged over L), for the mean-rule centre and the hybrid's centre
def rows(k, o):
    I, rm, rh, x, drop = [], [], [], [], 0
    for i in range(n3):
        cs = [R[i, l, k, o] for l in LS]; cs = [c for c in cs if c and np.isfinite(c['ann']) and c['ann'] > 0]; drop += len(LS) - len(cs)
        if not cs: continue
        a, b, xx = [], [], []
        for c in cs:
            Cn = np.array([c['ets'][1], c['theta'], c['last']]) / c['level']; y = c['S'] / c['level']; a.append(y - Cn.mean())
            if k: b.append(y - W6[KS.index(k)].mean(0) @ np.clip(Cn, 0, 4)); xx.append(c['known'] / (c['ann'] * k / 12) - 1)
        if not all(np.isfinite(a + b + xx)): drop += len(cs); continue
        I.append(i); rm.append(np.mean(a)); rh.append(np.mean(b) if k else np.nan); x.append(np.clip(np.mean(xx), -2, 2) if k else np.nan)
    return dict(I=np.array(I), o=o, k=k, rm=np.array(rm), rh=np.array(rh), x=np.array(x), cat=cat[I], dropped=drop)
D = {(k, o): rows(k, o) for k in KALL for o in (1, 0)}; print('cells dropped (non-positive annual level or non-finite):', {kk: v['dropped'] for kk, v in D.items()}, '; UPCs per (k, o):', {kk: len(v['I']) for kk, v in D.items()}, flush=True)
gmed = lambda d: np.array([np.median(d['x'][d['cat'] == c]) if (d['cat'] == c).any() else np.nan for c in range(NC)])[d['cat']]  # company deviation g: median of x over the UPCs of the category, same year
FM = {'individual': lambda g_, x: np.column_stack([np.ones(len(x)), x]), 'company': lambda g_, x: np.column_stack([np.ones(len(x)), g_]), 'both': lambda g_, x: np.column_stack([np.ones(len(x)), g_, x])}
def corrected(k, key):  # e = r - F beta, beta fitted on o = 1 rows only and applied to the o = 0 rows; also the corrected centres' shifts
    d1, d0 = D[k, 1], D[k, 0]; assert d1['o'] == 1 and d0['o'] == 0 and (D[k, 1]['k'] == k), 'beta is fitted on the earlier year (o = 1) only'
    assert MON3[48] == '1995-05' and MON3[59] == '1996-04' and MON3[60] == '1996-05', 'o = 1 is 1995-05 to 1996-04, o = 0 is 1996-05 to 1997-04'
    e, shift = {'none': d0[key].copy()}, {'none': np.zeros(len(d0['I']))}; g1, g0 = gmed(d1), gmed(d0)
    for a, F in FM.items():
        beta = np.linalg.lstsq(F(g1, d1['x']), d1[key], rcond=None)[0]; shift[a] = F(g0, d0['x']) @ beta; e[a] = d0[key] - shift[a]
    return e, shift, d0
ARMS = ('none', 'individual', 'company', 'both'); IDX = np.random.default_rng(SEED).integers(0, NC, (NB, NC)); pct = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
def catmed(e, d): return np.array([np.median(e[d['cat'] == c]) if (d['cat'] == c).any() else np.nan for c in range(NC)])
def rbc(a, b): d = a - b; d = d[d != 0]; rk = rankdata(np.abs(d)); return (rk[d < 0].sum() - rk[d > 0].sum()) / max(rk.sum(), 1e-300)  # positive: the first arm's |median| is smaller
RES = {}
for centre, key in (('mean rule (decides)', 'rm'), ('hybrid centre (reported)', 'rh')):
    print(f'\n=== {centre}'); RES[key] = {}
    for k in KS:
        e, shift, d0 = corrected(k, key); m = {a: np.abs(catmed(e[a], d0)) for a in ARMS}; assert all(np.isfinite(v).all() for v in m.values()) or SMOKE, 'a category has no UPC at o = 0'
        Bv = {a: np.nanmean(m[a]) for a in ARMS}; Bb = {a: np.nanmean(m[a][IDX], 1) for a in ARMS}; mae = {a: np.abs(e[a]).mean() for a in ARMS}
        rat = {a: (Bv[a] / Bv['none'], *pct(Bb[a] / Bb['none'])) for a in ARMS}; dif = (Bv['company'] - Bv['individual'], *pct(Bb['company'] - Bb['individual']))
        RES[key][k] = dict(B=Bv, ratio=rat, diff=dif, mae=mae, m=m, med={a: catmed(e[a], d0) for a in ARMS}, shift=shift, d0=d0)
        print(f'k = {k}: ' + ' | '.join(f'{a} B {Bv[a]:.4f} ratio {rat[a][0]:.3f} [{rat[a][1]:.3f}, {rat[a][2]:.3f}] MAE {mae[a]:.4f} ({mae[a] / mae["none"]:.3f})' for a in ARMS) + f' | company - individual {dif[0]:+.4f} [{dif[1]:+.4f}, {dif[2]:+.4f}]')
print('\n=== Decision of H8 (mean rule), rule of the protocol')
sup, ref = True, False
for k in (6, 9):
    q = RES['rm'][k]; r_, lo, hi = q['ratio']['company']; d_, dlo, dhi = q['diff']; c1 = r_ <= .75 and hi < 1; c2 = d_ < 0 and dhi < 0; sup &= c1 and c2; ref |= lo >= 1 or dlo > 0
    print(f'k = {k}: (i) ratio {r_:.3f} [{lo:.3f}, {hi:.3f}] -> {c1}; (ii) difference {d_:+.4f} [{dlo:+.4f}, {dhi:+.4f}] -> {c2}; refutation lower ends: ratio {lo >= 1}, difference {dlo > 0}')
VERDICT = 'SUPPORTED' if sup else 'REFUTED' if ref else 'INCONCLUSIVE'; print('H8 verdict (k = 6 and k = 9):', VERDICT)
print('\n=== Secondary: Wilcoxon signed-rank over the categories (two-sided), Holm over k = 6 and 9 within each comparison; effect size = rank-biserial correlation (positive: company smaller)')
WIL = {}
for other in ('none', 'individual'):
    pr = {}
    for k in (3, 6, 9):
        a, b = RES['rm'][k]['m']['company'], RES['rm'][k]['m'][other]; ok = np.isfinite(a) & np.isfinite(b); st = wilcoxon(a[ok], b[ok], alternative='two-sided'); pr[k] = (st.statistic, st.pvalue, rbc(a[ok], b[ok]), ok.sum())
    p6, p9 = pr[6][1], pr[9][1]  # Holm over k = 6 and 9
    lo_p, hi_p = sorted((p6, p9)); a_lo, a_hi = min(1, 2 * lo_p), min(1, max(min(1, 2 * lo_p), hi_p)); adj = {6: a_lo if p6 <= p9 else a_hi, 9: a_lo if p9 < p6 else a_hi}
    for k in (3, 6, 9): WIL[other, k] = pr[k] + ((adj[k],) if k != 3 else (None,)); print(f'company vs {other}, k = {k}: W {pr[k][0]:.1f}, raw p {pr[k][1]:.4g}, Holm-adjusted p {WIL[other, k][4] if k != 3 else "n/a (reported)"}, rank-biserial {pr[k][2]:+.3f}, n {pr[k][3]}')
# ---- H7 read: uncorrected signed residual (mean rule) at k = 6 and at k = 0, o = 1 and 0
print('\n=== H7 read (reported, decides nothing): dispersion of category medians against 1000 random groupings with the same group sizes (seed 2026), and persistence across years')
rg = np.random.default_rng(SEED); H7 = {}
for k in (6, 0):
    med = {}
    for o in (1, 0):
        d = D[k, o]; m_ = catmed(d['rm'], d); sd = np.nanstd(m_); lab = d['cat']; null = np.array([np.nanstd([np.median(d['rm'][p == c]) for c in range(NC) if (p == c).any()]) for p in (rg.permutation(lab) for _ in range(NG))]); pv = (1 + (null >= sd).sum()) / (1 + NG); med[o] = m_
        H7[k, o] = dict(sd=sd, null_mean=null.mean(), null_p99=np.percentile(null, 99), p=pv); print(f'k = {k}, o = {o}: SD of the category medians {sd:.4f}, random groupings mean {null.mean():.4f} (99th percentile {np.percentile(null, 99):.4f}), permutation p {pv:.4f}')
    ok = np.isfinite(med[1]) & np.isfinite(med[0]); cor = np.corrcoef(med[1][ok], med[0][ok])[0, 1]; bs = []
    for ix in IDX:
        a, b = med[1][ix], med[0][ix]; ok2 = np.isfinite(a) & np.isfinite(b)
        if ok2.sum() > 2 and a[ok2].std() > 0 and b[ok2].std() > 0: bs.append(np.corrcoef(a[ok2], b[ok2])[0, 1])
    H7[k, 'corr'] = (cor, *pct(bs)); print(f'k = {k}: Pearson correlation of category medians, o = 1 against o = 0: {cor:+.3f}, 95% bootstrap interval [{H7[k, "corr"][1]:+.3f}, {H7[k, "corr"][2]:+.3f}] ({len(bs)} usable resamples)')
# ---- per-category signed medians and the illustrative examples (c)
print('\n=== Per-category signed medians of e at o = 0 (mean rule): category, k, none, individual, company, both')
for k in KS:
    q = RES['rm'][k]
    for c in range(NC): print(f'{CATS[c]}, k = {k}, ' + ', '.join(f'{q["med"][a][c]:+.4f}' for a in ARMS))
pick = np.random.default_rng(1).choice(NC, min(6, NC), replace=False); EX = {}
for k in KS:
    q = RES['rm'][k]; d0 = q['d0']; rr = d0['rm']
    for c in pick:
        s_ = d0['cat'] == c; y = None
        EX[k, CATS[c]] = dict(r_med=float(np.median(rr[s_])), shift_individual=float(np.median(q['shift']['individual'][s_])), shift_company=float(np.median(q['shift']['company'][s_])))
print('\nIllustrative (c): categories drawn with seed 1:', [CATS[c] for c in pick])
for kk, v in EX.items(): print(' ', kk, {a: round(b, 4) for a, b in v.items()}, '(median realized-minus-centre residual over level; corrected centre = centre + shift)')
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for a_, c in zip(ax.ravel(), pick):
        xs = np.arange(len(KS)); v = lambda f: [f(EX[k, CATS[c]]) for k in KS]
        a_.plot(xs, [0] * 3, 'k--', lw=.8, label='centre'); a_.plot(xs, v(lambda z: z['r_med']), 'o-', label='realized'); a_.plot(xs, v(lambda z: z['shift_individual']), 's-', label='individual centre'); a_.plot(xs, v(lambda z: z['shift_company']), '^-', label='company centre'); a_.set_xticks(xs, [f'k = {k}' for k in KS]); a_.set_title(CATS[c], fontsize=9)
    ax.ravel()[0].legend(fontsize=7); fig.supylabel('remaining total minus centre, over the level (category median)'); fig.tight_layout(); fig.savefig(OUT + '/e7-centre-examples.png', dpi=120)
except Exception as ex: print('figure skipped:', type(ex).__name__, ex)
assert all(np.isfinite(v).all() for q in RES['rm'].values() for v in q['m'].values()) or SMOKE; assert all(np.isfinite(q['mae'][a]) for r_ in RES.values() for q in r_.values() for a in ARMS) and np.isfinite(RES['rm'][6]['diff']).all(), 'non-finite output'
pickle.dump(dict(RES={a: {k: {x: y for x, y in v.items() if x != 'd0'} for k, v in b.items()} for a, b in RES.items()}, VERDICT=VERDICT, WIL=WIL, H7=H7, EX=EX, CATS=CATS, D={k: v for k, v in D.items()}), open(OUT + '/e7_result.pkl', 'wb')); print('finite outputs checked;', round(time.time() - t0), 's')
