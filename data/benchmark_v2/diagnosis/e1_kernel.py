"""E1 of experiments-annual-totals-from-short-monthly-series-v01.md: the equal-weight hybrid against the Zarpas and Gomez-Abejon interval (DATA 2026), re-tuned by its own procedure and at its published defaults, on M4 (D1, the 4,499 confirmation series) and M5 (D2, the 1,600 items of m5_rule.md).
The hybrid arms run the ablation kernel's code verbatim (spliced by e1_build.py); the Zarpas arm is re-implemented from the paper, Sections 3.1 to 3.5: additive ETS by AICc, sieve AR(1) bootstrap of the centred one-step residuals, K = 1000 annual sums by state replay, kappa dilation around the bootstrap median (Eq. 2), Tier-2 bias correction gamma * r_s * s_i (Eq. 3)."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, glob, io, lzma, pickle, time, warnings, numpy as np, pandas as pd, torch; from joblib import Parallel, delayed; from scipy.stats import wilcoxon, rankdata
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; import statsmodels; print('statsmodels', statsmodels.__version__, 'torch', torch.__version__, flush=True)
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time()
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
ids = g('ids').decode().split('|'); Y4 = unplane(g('H'), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100  # M4 last 72 months (kaggle_confirm/run.py)
S = g('S').decode().split('|'); P = np.load(io.BytesIO(g('P'))); S5 = g('S5').decode().split('|'); P5 = np.load(io.BytesIO(g('P5')))
if SMOKE: S, S5 = S[:30], S5[:30]
#CODE#
NAMES = ('ANN', 'AAN', 'ANA', 'AAA')  # FORMS order; trend forms are damped, as in every earlier rule
# --- Zarpas cell ---
QS, BURN = np.arange(101) / 100, 100  # stored sum quantiles (0.05, 0.50, 0.95 exactly at 5, 50, 95); burn-in of the sieve AR(1)
def replay(f, form, eps):  # additive-error ETS recursions (Hyndman et al. 2008) from the terminal state, eps of shape (12, K)
    p = dict(zip(f.param_names, np.asarray(f.params, float))); a, b, gm, ph = p['smoothing_level'], p.get('smoothing_trend', 0.), p.get('smoothing_seasonal', 0.), p.get('damping_trend', 1.)
    K = eps.shape[1]; L = np.full(K, f.level[-1]); T = np.full(K, f.slope[-1] if form[0] else 0.); Sq = [np.full(K, v) for v in (f.season[-12:] if form[1] else np.zeros(12))]; out = np.empty_like(eps)
    for t in range(len(eps)):
        s0 = Sq.pop(0); out[t] = L + ph * T + s0 + eps[t]; L, T = L + ph * T + a * eps[t], ph * T + b * eps[t]; Sq.append(s0 + gm * eps[t])
    return out
def zcell(y, l, seed, o, K=1000):
    warnings.filterwarnings('ignore'); e = len(y) - 12 * o; h, S = np.asarray(y[e-12-l:e-12], float), y[e-12:e].sum(); s = h.mean(); x = h / s; best = None
    if not h.std(): return None
    for form in FORMS:  # the selection of light() in pool_fit.py: AICc over the four additive forms
        try:
            f = ets(x, form)
            if np.isfinite(f.aicc) and (best is None or f.aicc < best[0]): best = (f.aicc, f, form)
        except Exception: pass
    if best is None: return None
    f, form = best[1:]; rng = np.random.default_rng(seed); r = np.asarray(f.resid, float); r = r - r.mean()  # centred one-step residuals (Sec. 3.2)
    phi = float(r[1:] @ r[:-1] / (r @ r)) if r @ r > 0 else 0.; u = r[1:] - phi * r[:-1]; u = u - u.mean()  # sieve AR(1), Yule-Walker, centred AR residuals (Sec. 3.3)
    U = rng.choice(u, size=(BURN + 12, K)); E = np.zeros(K); eps = np.empty((12, K))
    for t in range(BURN + 12):
        E = phi * E + U[t]
        if t >= BURN: eps[t - BURN] = E
    sim = np.asarray(f.simulate(12, anchor='end', repetitions=K, random_errors=eps))  # state replay (Sec. 3.4)
    zero = np.asarray(f.simulate(12, anchor='end', repetitions=1, random_errors=np.zeros((12, 1)))).ravel()
    return dict(form=FORMS.index(form), s=float(np.abs(h).mean()), level=s * 12, S=S, Q=np.quantile(sim.sum(0) * s, QS), phi=phi,
                d_replay=float(np.abs(replay(f, form, eps) - sim).max()), d_zero=float(np.abs(zero - np.asarray(f.forecast(12))).max()), d_zero_hand=float(np.abs(replay(f, form, np.zeros((12, 1))).ravel() - zero).max()))
# --- end Zarpas cell ---
# M5 monthly item totals, read on Kaggle only (the lines of m5_kernel.py)
find = lambda e, f: os.environ.get(e) or next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)), ''); SALES, CAL = find('M5_SALES', 'sales_train_evaluation.csv'), find('M5_CAL', 'calendar.csv'); print(SALES, CAL, flush=True); assert os.path.exists(SALES) and os.path.exists(CAL)
df = pd.read_csv(SALES); dc = [c for c in df.columns if c.startswith('d_')]; per = pd.PeriodIndex(pd.to_datetime(pd.read_csv(CAL).set_index('d').loc[dc, 'date']), freq='M')
M = df.groupby('item_id')[dc].sum().T.groupby(per).sum().T; mon = pd.period_range('2011-02', '2016-04', freq='M'); assert len(mon) == 63 and (pd.Series(per).value_counts().reindex(mon).values == mon.days_in_month).all(); M = M[mon]
Y = M.values.astype(float); w = Y[:, 3:51]; assert str(mon[3]) == '2011-05' and str(mon[50]) == '2015-04'; keep = (w.mean(1) > 0) & ((w > 0).mean(1) >= .9); items = list(M.index[keep]); print(len(M), 'items;', len(items), 'after the filter', flush=True)
CELLS = ((36, 0), (48, 0), (36, 1))
for l, o in CELLS: e = 63 - 12 * o; assert e - 12 - l >= 0 and str(mon[e-12]) == ('2015-05', '2014-05')[o] and str(mon[e-1]) == ('2016-04', '2015-04')[o] and mon[e-12-l:e-12].max() < mon[e-12:e].min()
assert items == S5, 'M5 items after the filter differ from the m5_rule.md set'; n5 = len(S5); row5 = {s: i for i, s in enumerate(M.index)}
# Zarpas cells: every series and cell of both collections (D1: L = 36, 48 at o = 0, 1; D2: the three M5 cells)
i4 = {s: i for i, s in enumerate(ids)}; J = [('M4', s, l, o) for s in S for l in (36, 48) for o in (1, 0)] + [('M5', s, l, o) for s in S5 for l, o in CELLS]; print(len(J), 'Zarpas cells', os.cpu_count(), 'cores', flush=True)
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(zcell)(Y4[i4[s]] if c == 'M4' else Y[row5[s]], l, q, o) for q, (c, s, l, o) in enumerate(J)); ZR = dict(zip(J, out))
pickle.dump(ZR, open(OUT + '/e1_cells.pkl', 'wb')); miss = [k for k, v in ZR.items() if v is None]; print(len(J), 'cells', round(time.time() - t0), 's; missing', len(miss), miss[:5], flush=True); assert not miss
dr, dz, dh = (max(v[k] for v in ZR.values()) for k in ('d_replay', 'd_zero', 'd_zero_hand')); print(f'state replay: hand-coded recursions vs statsmodels simulate max |diff| {dr:.2e}; zero-error replay vs ETS point forecast {dz:.2e} (statsmodels), {dh:.2e} (hand)', flush=True)
assert dr < 1e-8 and dz < 1e-8 and dh < 1e-8, 'state replay does not reproduce the ETS recursions'
#ABLATION_A#
P5 = {(l, o): {k: P5[f'{l}_{o}_{k}'][:n5].astype(float) for k in ('X', 'C', 'y', 'z')} for l, o in CELLS}
pos = {'M4': {s: i for i, s in enumerate(S)}, 'M5': {s: i for i, s in enumerate(S5)}}
for (c, s, l, o), v in ZR.items():  # the refitted ETS sees the same history and total as the earlier cells
    if c == 'M4' or not SMOKE: y0 = (P if c == 'M4' else P5)[l, o]['y'][pos[c][s]]; assert abs(v['S'] / v['level'] - y0) < 1e-5 * max(1, abs(y0)), (c, s, l, o)
print('Zarpas cells reproduce the total / level of the earlier cells' + (' (M4 only: M5 smoke data are synthetic)' if SMOKE else ''), flush=True)
REC = []  # records every model built by MK, with the training rows and the validation outputs per epoch; it changes no computation
def _rec(mk, arm):
    def make(p, m):
        mod, G, log = mk(p, m), globals(), {'v': None, 'out': []}; REC.append(dict(arm=arm, h=G['h'], mod=mod, log=log, mu=G['mu'], sd=G['sd'], y=np.array(G['d']['y']), te=G.get('te'), ca=G.get('ca')))
        def hook(_, inp, o):
            if not torch.is_grad_enabled():
                if log['v'] is None: log['v'] = inp[0]
                if inp[0] is log['v']: log['out'].append((o[0].detach().clone(), o[1].detach().clone()))
        mod.register_forward_hook(hook); return mod
    return make
MK = {a: _rec(mk, a) for a, mk in MK.items()}
#ABLATION_B#
print('D1 hybrid arms (ablation code path) done', round(time.time() - t0), 's', flush=True)
def ens_of(arm, h):  # the five models of one arm and half, averaged as f() of the ablation loop
    rs = [r for r in REC if r['arm'] == arm and r['h'] == h]; assert len(rs) == 5
    def f(d):
        with torch.no_grad(): o = [r['mod'](tt((d['X'] - r['mu']) / r['sd']), tt(d['C']), tt(d['z'])) for r in rs]
        return np.mean([x[0].numpy() for x in o], 0).astype(float), np.exp(np.mean([np.log(x[1].numpy()) for x in o], 0)).astype(float)
    return f, rs[0]
def score(y, lo, hi): return np.stack([(y >= lo) & (y <= hi), (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)), hi - lo, y > hi, y < lo])
HY = ('C1 alone', 'hybrid', 'simple rule', 'mean rule'); IV = {('M4', a): {} for a in HY}; chk = {a: np.zeros((5, n)) for a in HY}
for h in (0, 1):  # per-cell intervals of the hybrid arms, rebuilt from the recorded models and checked against the ablation loop's scores
    U = {a: ens_of(a, h)[0] for a in ('C1 alone', 'hybrid')}; r0 = ens_of('C1 alone', h)[1]; te_, ca_ = r0['te'], r0['ca']; U.update({'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z'])})
    for l in (36, 48):
        T, Q = rows(te_, l, 0), rows(ca_, l, 1)
        for a in HY: c1, u1 = U[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = U[a](T); lo, hi = c0 - s * u0, c0 + s * u0; IV['M4', a][l, h] = (te_, lo, hi, T['y']); chk[a][:, te_] += score(T['y'], lo, hi) / 2
for a in HY: assert np.allclose(chk[a], res[a], rtol=0, atol=1e-12), a
print('equal-weight hybrid (C1 alone): per-cell intervals reproduce the ablation loop scores exactly', flush=True)
def terms(arm, h):  # Eq. (6) width and miss terms on the validation rows of train(), per epoch, for each of the five seeds
    out = []
    for k, r in enumerate([r for r in REC if r['arm'] == arm and r['h'] == h]):
        torch.manual_seed(k); kk = len(r['y']); v = torch.randperm(kk)[:kk // 5]; yv = tt(r['y'])[v]; T_ = [(float((2 * hh).mean()), float((20 * torch.relu((yv - c).abs() - hh)).mean())) for c, hh in r['log']['out']]
        assert T_ and len(r['log']['out'][0][0]) == len(v), 'validation rows not reconstructed'; out.append(np.array(T_))
    return out
LOSS = {h: terms('C1 alone', h) for h in (0, 1)}
for h in (0, 1):
    fin = np.array([t[np.argmin(t.sum(1))] for t in LOSS[h]]); print(f'D1 half {h} equal-weight hybrid, best validation epoch: width term {fin[:, 0].mean():.4f} (sd {fin[:, 0].std():.4f}), miss term {fin[:, 1].mean():.4f} (sd {fin[:, 1].std():.4f}), epochs {[len(t) for t in LOSS[h]]}', flush=True)
# Zarpas arm
GK, GG = np.round(np.arange(10, 21) / 10, 1), np.round(np.arange(0, 11) / 10, 1); DEFAULT = (1.2, 0.7)
def zcol(c, keys):  # cell arrays over (series index, l, o) keys of one collection
    L_ = (S if c == 'M4' else S5); v = [ZR[c, L_[i], l, o] for i, l, o in keys]; a = lambda k: np.array([x[k] for x in v], float)
    Q_ = np.array([x['Q'] for x in v]); return dict(q05=Q_[:, 5], med=Q_[:, 50], q95=Q_[:, 95], s=a('s'), level=a('level'), S=a('S'), form=a('form').astype(int), u=np.array([k[0] for k in keys]), l=np.array([k[1] for k in keys]), o=np.array([k[2] for k in keys]))
sub = lambda Z, m: {k: v[m] for k, v in Z.items()}
def zint(Z, kap, gam, r): d = gam * r[Z['form']] * Z['s']; return Z['med'] + kap * (Z['q05'] - Z['med']) + d, Z['med'] + kap * (Z['q95'] - Z['med']) + d  # Eqs. (2) and (3)
def rstrat(Z): e = (Z['S'] - Z['med']) / Z['s']; return np.array([np.median(e[Z['form'] == k]) if (Z['form'] == k).any() else 0. for k in range(4)])  # r_s per ETS stratum
def isn(Z, lo, hi): return ((hi - lo) + 20 * (np.maximum(lo - Z['S'], 0) + np.maximum(Z['S'] - hi, 0))) / Z['s']  # IS / s_i (Sec. 3.1)
def tune(Z):  # paper's procedure: 5-fold CV over the pool series stratified by ETS form (form of the 36-month cell), kappa first with gamma = 0, then gamma given kappa
    assert (Z['o'] == 1).all(), 'the Zarpas tuning pool holds a test-year cell'
    us = np.unique(Z['u']); f36 = {u: k for u, k, l in zip(Z['u'], Z['form'], Z['l']) if l == 36}; rng = np.random.default_rng(2026); fold = {}
    for k in range(4):
        for j, u in enumerate(rng.permutation([u for u in us if f36[u] == k])): fold[u] = j % 5
    F = np.array([fold[u] for u in Z['u']])
    def cv(kap, gam):
        sc = []
        for f in range(5):
            A, Bm = sub(Z, F != f), sub(Z, F == f); lo, hi = zint(Bm, kap, gam, rstrat(A)); v = isn(Bm, lo, hi); _, inv = np.unique(Bm['u'], return_inverse=True); sc.append((np.bincount(inv, v) / np.bincount(inv)).mean())
        return float(np.mean(sc))
    ck = [cv(k, 0.) for k in GK]; kap = float(GK[int(np.argmin(ck))]); cg = [cv(kap, g) for g in GG]; gam = float(GG[int(np.argmin(cg))]); return kap, gam, ck, cg, np.bincount(F)
def zarpas(c, te, other, pool_cells, test_cells, res):
    Zp = zcol(c, [(i, l, o) for i in other for l, o in pool_cells]); assert not set(Zp['u']) & set(te), 'a test series is in the Zarpas pool'
    kap, gam, ck, cg, fs = tune(Zp); r = rstrat(Zp); out = {}
    for l, o in test_cells:
        Zt = zcol(c, [(i, l, o) for i in te]); assert (Zt['o'] == 0).all(); lo1, hi1 = zint(Zt, 1., 0., r); tol = 1e-12 * np.abs(Zt['med']).max(); assert np.allclose(lo1, Zt['q05'], rtol=0, atol=tol) and np.allclose(hi1, Zt['q95'], rtol=0, atol=tol),'kappa = 1, gamma = 0 is not the raw interval'
        for a, (k_, g_) in (('Zarpas re-tuned', (kap, gam)), ('Zarpas defaults', DEFAULT), ('Zarpas raw', (1., 0.))):
            lo, hi = zint(Zt, k_, g_, r); lv = Zt['level']; res[a][:, te] += score(Zt['S'] / lv, lo / lv, hi / lv) / len(test_cells); out[a, l] = (te, lo / lv, hi / lv, Zt['S'] / lv, Zt['form'])
    return dict(kappa=kap, gamma=gam, cv_kappa=ck, cv_gamma=cg, r_s=r, fold_sizes=fs, pool_cells=len(Zp['u'])), out
ZA = ('Zarpas re-tuned', 'Zarpas defaults', 'Zarpas raw'); res.update({a: np.zeros((5, n)) for a in ZA}); TUNE, ZIV = {}, {}
for h in (0, 1):
    te_ = np.flatnonzero(half == h); TUNE['M4', h], o_ = zarpas('M4', te_, np.flatnonzero(half != h), ((36, 1), (48, 1)), ((36, 0), (48, 0)), res)
    ZIV.update({('M4', h) + k: v for k, v in o_.items()}); t_ = TUNE['M4', h]; print(f'D1 half {h}: Zarpas kappa {t_["kappa"]}, gamma {t_["gamma"]}, r_s {np.round(t_["r_s"], 4).tolist()}, pool cells {t_["pool_cells"]}, fold sizes {t_["fold_sizes"].tolist()}', flush=True)
print('Zarpas tuning pools: o = 1 cells of the other half only, disjoint from the test half (asserted per half)', flush=True)
# D2: the D1 model trained on all o = 1 cells, unchanged; each half calibrated on the other half's o = 1 (36-month) cells (m5_kernel.py)
h, te, ca = 'M5', None, None; d = {x: np.concatenate([P[l, 1][x] for l in (36, 48)]) for x in ('X', 'C', 'y', 'z')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9; ens5 = {}
for a in ('C1 alone', 'hybrid'): ms = [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y']), z=tt(d['z'])), seed, MK[a]) for seed in range(5)]; ens5[a] = ens_of(a, 'M5')[0]
weights['M5 hybrid'] = [torch.softmax(r['mod'].A, 0).detach().numpy().round(3).tolist() for r in REC if r['arm'] == 'hybrid' and r['h'] == 'M5']
U5 = {**ens5, 'simple rule': lambda d: (d['C'][:, 1], d['z']), 'mean rule': lambda d: (d['C'].mean(1), d['z'])}; rows5 = lambda idx, l, o: {x: y[idx] for x, y in P5[l, o].items()}
res5 = {a: np.zeros((5, n5)) for a in HY + ZA}; half5 = np.zeros(n5, int); half5[np.random.default_rng(2026).permutation(n5)[n5 // 2:]] = 1
IV.update({('M5', a): {} for a in HY})
for h in (0, 1):
    te_, ot_ = np.flatnonzero(half5 == h), np.flatnonzero(half5 != h)
    for l in (36, 48):
        T, Q = rows5(te_, l, 0), rows5(ot_, 36, 1)
        for a in HY: c1, u1 = U5[a](Q); s = q(np.abs(Q['y'] - c1) / u1); c0, u0 = U5[a](T); lo, hi = c0 - s * u0, c0 + s * u0; IV['M5', a][l, h] = (te_, lo, hi, T['y']); res5[a][:, te_] += score(T['y'], lo, hi) / 2
    TUNE['M5', h], o_ = zarpas('M5', te_, ot_, ((36, 1),), ((36, 0), (48, 0)), res5); ZIV.update({('M5', h) + k: v for k, v in o_.items()})
    t_ = TUNE['M5', h]; print(f'D2 half {h}: Zarpas kappa {t_["kappa"]}, gamma {t_["gamma"]}, r_s {np.round(t_["r_s"], 4).tolist()}, pool cells {t_["pool_cells"]}, fold sizes {t_["fold_sizes"].tolist()}', flush=True)
# Report and decisions (Validation scheme and E1)
LAB = {'C1 alone': 'Hybrid, equal weights (evaluated)', 'Zarpas re-tuned': 'Zarpas re-tuned (decision arm)', 'Zarpas defaults': 'Zarpas with published defaults', 'hybrid': 'Hybrid, learned weights', 'simple rule': 'Theta with one factor (simple rule)', 'mean rule': 'Mean rule', 'Zarpas raw': 'Zarpas raw bootstrap (kappa 1, gamma 0)'}
def compare(R_, a, b, ci, cov=True):
    x, y = R_[a][1], R_[b][1]; m_ = len(x); Jb = np.random.default_rng(1).integers(0, m_, (4000, m_)); r = x[Jb].mean(1) / y[Jb].mean(1) - 1; lo, hi = np.percentile(r, [(100 - ci) / 2, 100 - (100 - ci) / 2]); m = x.mean() / y.mean() - 1; c = R_[a][0].mean()
    v = 'SUPPORTED' if m < 0 and hi < 0 and (not cov or .87 <= c <= .93) else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'; dd = x - y; nz = dd[dd != 0]; rk = rankdata(np.abs(nz)); rb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum() if len(nz) else 0.
    W = wilcoxon(x, y) if len(nz) else None; return dict(a=a, b=b, ci=ci, effect=m, lo=lo, hi=hi, cov=c, verdict=v, score_met=bool(m < 0 and hi < 0), W=None if W is None else float(W.statistic), p=1. if W is None else float(W.pvalue), rb=float(rb), n=m_)
def holm(ps):
    o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0.
    for j, i in enumerate(o): run = max(run, min(1., (k - j) * ps[i])); adj[i] = run
    return adj
DEC = {}
for c, R_, nn in (('M4', res, n), ('M5', res5, n5)):
    print(f'\n=== E1 on {"D1 M4 confirmation set" if c == "M4" else "D2 M5 items"}: {nn} series, 36 and 48 months averaged per series')
    for a in ('C1 alone', 'Zarpas re-tuned', 'Zarpas defaults', 'hybrid', 'simple rule', 'mean rule', 'Zarpas raw'): v = R_[a]; print(f'  {LAB[a]:42s} score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | misses above {v[3].mean():.1%} below {v[4].mean():.1%} | width {v[2].mean():.3f}')
    assert all(np.isfinite(R_[a]).all() for a in R_), 'non-finite score'
    fam = [compare(R_, 'C1 alone', b, 100 - 5 / 3) for b in ('simple rule', 'mean rule', 'Zarpas re-tuned')]; adj = holm(np.array([x['p'] for x in fam]))
    print('Decision family (m = 3, Bonferroni 98.33% bootstrap interval of the ratio of mean scores minus one; Wilcoxon signed-rank Holm-adjusted, secondary)')
    for x, pa in zip(fam, adj): x['p_holm'] = float(pa); print(f'  hybrid (equal weights) vs {x["b"]}: {100 * x["effect"]:+.1f}% [{100 * x["lo"]:+.1f}, {100 * x["hi"]:+.1f}] -> {x["verdict"]}{"" if x["b"] == "Zarpas re-tuned" else " (verdict fixed by the earlier rule; not revisited)"} | Wilcoxon W {x["W"]}, p {x["p"]:.2e}, Holm p {pa:.2e}, rank-biserial {x["rb"]:+.3f}')
    rep = [compare(R_, 'C1 alone', 'Zarpas defaults', 95), compare(R_, 'C1 alone', 'hybrid', 95, cov=False)]; print('Reported, not decided (95%)')
    for x in rep: print(f'  hybrid (equal weights) vs {LAB[x["b"]]}: {100 * x["effect"]:+.1f}% [{100 * x["lo"]:+.1f}, {100 * x["hi"]:+.1f}] | Wilcoxon p {x["p"]:.2e}, rank-biserial {x["rb"]:+.3f}')
    zc = {}
    for a in ('C1 alone', 'Zarpas re-tuned'):  # per-cell reading by the ETS form of the cell
        for l in (36, 48):
            for h in (0, 1):
                if a == 'C1 alone': te_, lo, hi, y = IV[c, a][l, h]
                else: te_, lo, hi, y, _ = ZIV[c, h, a, l]
                tz, *_, fm = ZIV[c, h, 'Zarpas re-tuned', l]; assert (tz == te_).all(); sc = score(y, lo, hi)
                for k in range(4): zc.setdefault((a, k), []).append(sc[:, fm == k])
    print('  stratum (cell ETS form): cells | hybrid score, coverage | Zarpas re-tuned score, coverage')
    for k in range(4):
        hh, zz = np.concatenate(zc['C1 alone', k], 1), np.concatenate(zc['Zarpas re-tuned', k], 1)
        if hh.shape[1]: print(f'    {NAMES[k]}: {hh.shape[1]} | {hh[1].mean():.4f}, {hh[0].mean():.1%} | {zz[1].mean():.4f}, {zz[0].mean():.1%}')
    zf = fam[2]; DEC[c] = dict(family=fam, reported=rep, met=zf['verdict'] == 'SUPPORTED', refuted=zf['verdict'] == 'REFUTED', score_met=zf['score_met'], spans=zf['lo'] <= 0 <= zf['hi'])
    dif = R_['C1 alone'][1] - R_['Zarpas re-tuned'][1]; Sx = S if c == 'M4' else S5; o_ = np.argsort(-np.abs(dif)); DEC[c]['qualitative'] = {sg: [(Sx[i], float(dif[i])) for i in o_ if np.sign(dif[i]) == sg][:20] for sg in (1, -1)}
    f36 = np.zeros(nn, int)
    for h in (0, 1): te_, *_, fm = ZIV[c, h, 'Zarpas re-tuned', 36]; f36[te_] = fm
    rg = np.random.default_rng(1); DEC[c]['examples'] = {NAMES[k]: [Sx[i] for i in rg.choice(np.flatnonzero(f36 == k), min(12, (f36 == k).sum()), replace=False)] for k in range(4) if (f36 == k).any()}
d1, d2 = DEC['M4'], DEC['M5']
H1 = 'NOT SUPPORTED' if d1['refuted'] or d2['refuted'] else 'SUPPORTED' if d1['met'] and d2['met'] else 'PARTIALLY SUPPORTED' if d1['met'] or d2['met'] or d1['score_met'] or d2['score_met'] else 'INCONCLUSIVE' if d1['spans'] and d2['spans'] else 'NOT SUPPORTED'
print(f'\nH1 against Zarpas re-tuned (hypothesis matrix): {H1} (M4 {d1["family"][2]["verdict"]}, M5 {d2["family"][2]["verdict"]})')
print(f'{len(J)} Zarpas cells; {round(time.time() - t0)} s')
pickle.dump(dict(S=S, S5=S5, half=half, half5=half5, res=res, res5=res5, weights=weights, bias=bias, TUNE=TUNE, DEC=DEC, H1=H1, LOSS=LOSS, IV=IV, ZIV=ZIV, Y4={s: Y4[i4[s]] for s in S}, Y5={s: Y[row5[s]] for s in S5}, QS=QS, grids=(GK, GG)), open(OUT + '/e1_result.pkl', 'wb'))
