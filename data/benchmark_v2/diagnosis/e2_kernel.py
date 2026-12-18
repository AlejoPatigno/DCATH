"""E2 of experiments-annual-totals-from-short-monthly-series-v01.md: calibration of the production quantity Q_i(r) = c_i + q_tau u_i (Eq. 10), tau = r / (r + 1), r = 1, 2, 4, 9, of the equal-weight hybrid on M4 (D1, the 4,499 confirmation series; decides)
and, reported only, on M5 (D2). Reported beside it: Zarpas re-tuned (the tau-quantile of its K = 1000 bootstrap sums, dilated and bias-corrected with the kappa and gamma the E1 procedure selects) and Theta with one factor (the simple rule).
Everything of E1 that E2 needs is spliced verbatim from e1_kernel.py by e2_build.py (Zarpas cell, M5 reading, ablation code, recorded models, Zarpas tuning); the new code is the per-tau block at the end. The Zarpas cells are those of E1: same J order, same seeds; the only change is that QS also stores the four tau quantiles (appended, so the 0.05 / 0.50 / 0.95 indices are unchanged)."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, glob, io, lzma, pickle, time, warnings, numpy as np, pandas as pd, torch; from joblib import Parallel, delayed
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; import statsmodels; print('statsmodels', statsmodels.__version__, 'torch', torch.__version__, flush=True)
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time(); RS = (1, 2, 4, 9); TAU = [r / (r + 1) for r in RS]; LS = (36, 48)
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
ids = g('ids').decode().split('|'); Y4 = unplane(g('H'), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100  # M4 last 72 months (kaggle_confirm/run.py)
S = g('S').decode().split('|'); P = np.load(io.BytesIO(g('P'))); S5 = g('S5').decode().split('|'); P5 = np.load(io.BytesIO(g('P5')))
if SMOKE: S, S5 = S[:30], S5[:30]
#CODE#
NAMES = ('ANN', 'AAN', 'ANA', 'AAA')
#ZCELL#
QS = np.r_[np.arange(101) / 100, TAU]; IT = 101  # stored sum quantiles: 0.00 ... 1.00, then the four taus at IT + k (indices of 0.05, 0.50, 0.95 are unchanged)
#M5READ#
i4 = {s: i for i, s in enumerate(ids)}; J = [('M4', s, l, o) for s in S for l in (36, 48) for o in (1, 0)] + [('M5', s, l, o) for s in S5 for l, o in CELLS]; print(len(J), 'Zarpas cells', os.cpu_count(), 'cores', flush=True)  # J as in E1: same seeds, same cells
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(zcell)(Y4[i4[s]] if c == 'M4' else Y[row5[s]], l, q, o) for q, (c, s, l, o) in enumerate(J)); ZR = dict(zip(J, out))
pickle.dump(ZR, open(OUT + '/e2_cells.pkl', 'wb')); miss = [k for k, v in ZR.items() if v is None]; print(len(J), 'cells', round(time.time() - t0), 's; missing', len(miss), miss[:5], flush=True); assert not miss
dr, dz, dh = (max(v[k] for v in ZR.values()) for k in ('d_replay', 'd_zero', 'd_zero_hand')); assert dr < 1e-8 and dz < 1e-8 and dh < 1e-8, 'state replay does not reproduce the ETS recursions'
assert all(np.all(np.diff(v['Q'][:101]) >= -1e-9 * max(1., abs(v['Q'][100]))) and v['Q'][IT] == v['Q'][50] and v['Q'][IT + 3] == v['Q'][90] for v in ZR.values()), 'stored sum quantiles inconsistent'
#ABLATION_A#
#X1#
#X2#
#ABLATION_B#
print('D1 hybrid arms (ablation code path) done', round(time.time() - t0), 's', flush=True)
#X3#
#X4#
ZA = ('Zarpas re-tuned',)
#X5#
# ======================= E2: quantities at each cost ratio =======================
ARM = ('C1 alone', 'simple rule'); LAB = {'C1 alone': 'Hybrid, equal weights (decision arm)', 'Zarpas re-tuned': 'Zarpas re-tuned', 'simple rule': 'Theta, one factor (simple rule)'}; TAUA = np.array(TAU)
assert np.allclose(TAUA, [.5, 2 / 3, .8, .9]) and [q(np.arange(1., 100.), t) for t in TAU] == [50., 67., 80., 90.], 'q_tau is not the ceil(tau (m + 1))-th smallest'
IND = {('M4', a): np.zeros((4, n)) for a in ARM + ('Zarpas re-tuned',)}; IND.update({('M5', a): np.zeros((4, n5)) for a in ARM + ('Zarpas re-tuned',)}); QT = {}  # share-below indicators per series (mean over the two histories) and the per-cell quantities
SUP = [0, 0]  # checks: quantities inside the support of the signed calibration scores, monotone in tau
def quantities(c, a, U, T, Q, te_, key):  # Eq. (10) on one cell: c0 + q_tau u0, q_tau from the signed calibration scores of Q
    c1, u1 = U[a](Q); e = (Q['y'] - c1) / u1; c0, u0 = U[a](T); assert np.all(u0 > 0) and np.isfinite(e).all() and len(e) >= (5 if SMOKE else 100)
    qt = np.array([c0 + q(e, t) * u0 for t in TAU]); y = T['y']; assert np.isfinite(qt).all()
    assert (qt >= (c0 + e.min() * u0) - 1e-12).all() and (qt <= (c0 + e.max() * u0) + 1e-12).all(); SUP[0] += 1  # inside the support of the calibrated distribution of the total
    assert (np.diff(qt, axis=0) >= -1e-12).all(); SUP[1] += 1  # monotone in tau
    IND[c, a][:, te_] += (y[None] <= qt) / 2; QT[c, a, key] = (te_, qt, y); return qt
# D1: per half, the models of the E1 D1 path (C1 alone = equal weights), the 30% calibration part ca_ of the other half at o = 1, the test half at o = 0
tune_ = {}; TUNE = {}
for h in (0, 1):
    U = {a: ens_of(a, h)[0] for a in ('C1 alone',)}; U['simple rule'] = lambda d: (d['C'][:, 1], d['z']); r0 = ens_of('C1 alone', h)[1]; te_, ca_ = r0['te'], r0['ca']
    other = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); k = int(.7 * len(other)); tr_ = other[:k]; assert (ca_ == other[k:]).all() and (te_ == np.flatnonzero(half == h)).all()
    assert not (set(te_) & set(other)) and not (set(tr_) & set(ca_)), 'test series in training or calibration, or training and calibration overlap'
    ytr = np.concatenate([P[36, 1]['y'][tr_], P[48, 1]['y'][tr_]])
    for r in [r for r in REC if r['arm'] == 'C1 alone' and r['h'] == h]: assert np.allclose(r['y'], ytr), 'training rows are not the o = 1 cells of the 70% part'  # o = 0 never trains
    for l in LS:
        T, Q = rows(te_, l, 0), rows(ca_, l, 1)
        for a in ARM: quantities('M4', a, U, T, Q, te_, (a, h, l))
    # Zarpas re-tuned: E1's kappa, gamma (CV on the other half's o = 1 cells, never the test half) applied to the tau-quantile of the bootstrap sums, Eqs. (2) and (3)
    Zp = zcol('M4', [(i, l, 1) for i in np.flatnonzero(half != h) for l in LS]); assert not set(Zp['u']) & set(te_) and (Zp['o'] == 1).all(); kap, gam, ck, cg, fs = tune(Zp); rs_ = rstrat(Zp); TUNE['M4', h] = dict(kappa=kap, gamma=gam, cv_kappa=ck, cv_gamma=cg, r_s=rs_)
    for l in LS:
        cells = [(i, l, 0) for i in te_]; Zt = zcol('M4', cells); assert (Zt['o'] == 0).all(); qraw = np.array([[ZR['M4', S[i], l, 0]['Q'][IT + k] for i in te_] for k in range(4)]); dlt = gam * rs_[Zt['form']] * Zt['s']
        qty = Zt['med'][None] + kap * (qraw - Zt['med'][None]) + dlt[None]; assert (np.diff(qty, axis=0) >= -1e-9 * np.abs(qty).max()).all() and np.isfinite(qty).all(); lv = Zt['level']; IND['M4', 'Zarpas re-tuned'][:, te_] += (Zt['S'][None] <= qty) / 2; QT['M4', 'Zarpas re-tuned', ('Zarpas re-tuned', h, l)] = (te_, qty / lv, Zt['S'] / lv)
    print(f'D1 half {h}: Zarpas kappa {kap}, gamma {gam}', flush=True)
print(f'quantity checks on D1 cells passed: inside the support of the signed calibration scores {SUP[0]}, monotone in tau {SUP[1]}', flush=True)
# check against the E1/ablation path: the equal-weight hybrid's 90% interval reproduces the stored scores (done above by the spliced ens_of block); here the signed scores' tau = 0.9 quantity is a one-sided bound, not the interval's upper end
# D2 (reported only): the D1 model trained on all o = 1 cells, each half calibrated on the other half's o = 1 (36-month) cells; Zarpas as in E1
for h in (0, 1):
    te_, ot_ = np.flatnonzero(half5 == h), np.flatnonzero(half5 != h); assert not set(te_) & set(ot_)
    for l in LS:
        T, Q = rows5(te_, l, 0), rows5(ot_, 36, 1)
        for a in ARM: quantities('M5', a, U5, T, Q, te_, (a, h, l))
    Zp = zcol('M5', [(i, 36, 1) for i in ot_]); assert not set(Zp['u']) & set(te_) and (Zp['o'] == 1).all(); kap, gam, ck, cg, fs = tune(Zp); rs_ = rstrat(Zp); TUNE['M5', h] = dict(kappa=kap, gamma=gam, cv_kappa=ck, cv_gamma=cg, r_s=rs_)
    for l in LS:
        Zt = zcol('M5', [(i, l, 0) for i in te_]); qraw = np.array([[ZR['M5', S5[i], l, 0]['Q'][IT + k] for i in te_] for k in range(4)]); dlt = gam * rs_[Zt['form']] * Zt['s']
        qty = Zt['med'][None] + kap * (qraw - Zt['med'][None]) + dlt[None]; assert (np.diff(qty, axis=0) >= -1e-9 * np.abs(qty).max()).all() and np.isfinite(qty).all(); lv = Zt['level']; IND['M5', 'Zarpas re-tuned'][:, te_] += (Zt['S'][None] <= qty) / 2; QT['M5', 'Zarpas re-tuned', ('Zarpas re-tuned', h, l)] = (te_, qty / lv, Zt['S'] / lv)
    print(f'D2 half {h}: Zarpas kappa {kap}, gamma {gam}', flush=True)
assert all(np.isfinite(v).all() and set(np.unique(v)) <= {0., .5, 1.} for v in IND.values()), 'indicator not finite or not in {0, .5, 1}'
# Report: shares, gaps, bootstrap over series (4000 resamples, seed 1), the decision on D1
def gaps(v): sh = v.mean(1); return sh, np.abs(sh - TAUA), sh - TAUA
def boot(v, Jb):  # per-resample shares (4000, 4) over series
    return np.stack([v[k][Jb].mean(1) for k in range(4)], 1)
def decide(lo, hi, gap_r):
    exc = int((gap_r > .05).sum()); return 'SUPPORTED' if hi <= .05 else 'NOT SUPPORTED (refuted)' if lo > .05 else 'PARTIALLY SUPPORTED' if exc == 1 else 'INCONCLUSIVE'
RES = {}
for c, nn in (('M4', n), ('M5', n5)):
    Jb = np.random.default_rng(1).integers(0, nn, (4000, nn)); print(f'\n=== E2 on {"D1 M4 confirmation set (decides)" if c == "M4" else "D2 M5 items (reported only)"}: {nn} series, 36 and 48 months averaged per series; quantity = c + q_tau u from the signed calibration scores')
    for a in ARM + ('Zarpas re-tuned',):
        v = IND[c, a]; sh, gp, sg = gaps(v); bs = boot(v, Jb); bg = np.abs(bs - TAUA).mean(1); bsg = (bs - TAUA).mean(1); lo, hi = np.percentile(bg, [2.5, 97.5]); h95 = np.percentile(bg, 95); mg = gp.mean()
        p_ge = float((bg >= .05).mean()); p_le = float((bg <= .05).mean()); shl, shh = np.percentile(bs, [2.5, 97.5], axis=0); gl, gh = np.percentile(np.abs(bs - TAUA), [2.5, 97.5], axis=0); vd = decide(lo, hi, gp)
        RES[c, a] = dict(share=sh, gap=gp, signed=sg, mean_gap=mg, mean_signed=sg.mean(), ci95=(lo, hi), upper_one_sided95=h95, boot_gap=bg, share_ci=(shl, shh), gap_ci=(gl, gh), p_ge5=p_ge, p_le5=p_le, verdict=vd, n=nn, signed_ci=tuple(np.percentile(bsg, [2.5, 97.5])))
        print(f'  {LAB[a]:38s} share ' + ' '.join(f'{x:.3f}' for x in sh) + f' (tau {" ".join(f"{t:.3f}" for t in TAU)}) | gap pts ' + ' '.join(f'{100 * x:.1f}' for x in gp) + f' | mean abs gap {100 * mg:.2f} pts, 95% [{100 * lo:.2f}, {100 * hi:.2f}] (one-sided 95% upper {100 * h95:.2f}) | signed mean {100 * sg.mean():+.2f} | {vd if (a == "C1 alone" and c == "M4") else "reported"}')
d1 = RES['M4', 'C1 alone']; H3 = d1['verdict']; print(f'\nE2 decision on D1 (hybrid, equal weights): mean absolute gap {100 * d1["mean_gap"]:.2f} points, 95% bootstrap interval [{100 * d1["ci95"][0]:.2f}, {100 * d1["ci95"][1]:.2f}], upper bound against 5 points -> {H3}')
print(f'  bootstrap p (resamples with mean gap >= 5 points) {d1["p_ge5"]:.4f}; (<= 5 points) {d1["p_le5"]:.4f}; one-sided 95% upper bound {100 * d1["upper_one_sided95"]:.2f} -> would give {decide(d1["ci95"][0], d1["upper_one_sided95"], d1["gap"])}')
print(f'  per-r gaps (points): {np.round(100 * d1["gap"], 2).tolist()}; ratios beyond 5 points: {int((d1["gap"] > .05).sum())}')
# Examples: the 12 series per ETS form of E1 (c): rg = default_rng(1), form of the 36-month test cell
EX = {}
for c, Sx, nn in (('M4', S, n), ('M5', S5, n5)):
    f36 = np.array([ZR[c, s, 36, 0]['form'] for s in Sx]); rg = np.random.default_rng(1); EX[c] = {NAMES[k]: [Sx[i] for i in rg.choice(np.flatnonzero(f36 == k), min(12, (f36 == k).sum()), replace=False)] for k in range(4) if (f36 == k).any()}
print('examples per ETS form (as E1):', {c: {k: len(v) for k, v in e.items()} for c, e in EX.items()})
print(f'{len(J)} Zarpas cells; {round(time.time() - t0)} s')
pickle.dump(dict(S=S, S5=S5, half=half, half5=half5, IND=IND, QT=QT, RES=RES, H3=H3, TUNE=TUNE, EX=EX, TAU=TAU, RS=RS, Y4={s: Y4[i4[s]] for s in S}, Y5={s: Y[row5[s]] for s in S5}, checks=tuple(SUP)), open(OUT + '/e2_result.pkl', 'wb'))
