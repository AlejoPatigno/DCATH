"""E3 of experiments-annual-totals-from-short-monthly-series-v02.md: Dominick's Finer Foods (D3): H1, H3 and the Zarpas arm, plus the sensitivity arm (Zarpas with undamped trends also allowed) on D1 (M4), D2 (M5) and D3.
Everything of E1 that E3 reuses is spliced verbatim from e1_kernel.py / ablation_kernel.py by e3_build.py (Zarpas cell, M5 reading, ablation code, recorded models, Zarpas tuning and the D1 and D2 loops); the new code is the D3 block, the six-form Zarpas cells
(the E1 cell source with FORMS6 in place of FORMS, produced by text substitution in the build) and the report. The M4 / M5 Zarpas cells are those of E1: same J order, same seeds. D3 data: the derived chain-wide monthly unit totals of the private dataset annual-total-e3-data."""
import os, subprocess, sys; os.environ['OMP_NUM_THREADS'] = '1'; SMOKE = bool(os.environ.get('SMOKE'))
if not SMOKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'statsmodels==0.15.0'], check=True)
import base64, glob, io, lzma, pickle, time, warnings, numpy as np, pandas as pd, torch; from joblib import Parallel, delayed; from scipy.stats import wilcoxon, rankdata; from statistics import NormalDist
from statsmodels.tsa.exponential_smoothing.ets import ETSModel; from statsmodels.tsa.forecasting.theta import ThetaModel; import statsmodels; print('statsmodels', statsmodels.__version__, 'torch', torch.__version__, flush=True)
OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time(); RS = (1, 2, 4, 9); TAU = [r / (r + 1) for r in RS]; LS = (36, 48)
#DATA#
g = lambda k: lzma.decompress(base64.b85decode(B[k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
ids = g('ids').decode().split('|'); Y4 = unplane(g('H'), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100  # M4 last 72 months (kaggle_confirm/run.py)
S = g('S').decode().split('|'); P = np.load(io.BytesIO(g('P'))); S5 = g('S5').decode().split('|'); P5 = np.load(io.BytesIO(g('P5')))
# D3: derived chain-wide monthly unit totals per UPC (units = MOVE summed over stores, week 219 bridged, weeks split by day over calendar months), 72 months 1991-05 to 1997-04; no store-level rows, prices or profits
_e3f = lambda f: os.path.join(os.environ['E3_DATA'], f) if os.environ.get('E3_DATA') else next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)))
d3 = np.load(_e3f('d3_monthly.npz')); S3 = [str(x) for x in d3['series_id']]; CAT3 = [str(x) for x in d3['category']]; Y3 = d3['values'].astype(float); MON3 = [str(x) for x in d3['months']]
assert Y3.shape == (len(S3), 72) and len(set(S3)) == len(S3) and MON3[0] == '1991-05' and MON3[-1] == '1997-04' and np.isfinite(Y3).all() and (Y3 >= 0).all(), 'D3 file'
assert all(m == f'{1991 + (4 + i) // 12}-{(4 + i) % 12 + 1:02d}' for i, m in enumerate(MON3)), 'D3 months are not 72 consecutive months'
w3 = Y3[:, :60]; assert (w3.mean(1) > 0).all() and ((w3 > 0).mean(1) >= .9).all(), 'D3 eligibility (positive mean and sales in 90% of the 60 months before the test year)'
if SMOKE: S, S5 = S[:30], S5[:30]; sel = np.linspace(0, len(S3) - 1, 30).astype(int); S3, CAT3, Y3 = [S3[i] for i in sel], [CAT3[i] for i in sel], Y3[sel]
n3 = len(S3); row3 = {s: i for i, s in enumerate(S3)}; print(n3, 'D3 UPCs', len(set(CAT3)), 'categories', flush=True)
#CODE#
FORMS6 = ((None, None, False), ('add', None, True), (None, 'add', False), ('add', 'add', True), ('add', None, False), ('add', 'add', False))  # ANN, AAdN, ANA, AAdA (FORMS order, indices 0-3), then the undamped AAN and AAA (4, 5)
NAMES = ('ANN', 'AAdN', 'ANA', 'AAdA', 'AAN', 'AAA'); assert all(f6[:2] == f[:2] and f6[2] == bool(f[0]) for f6, f in zip(FORMS6, FORMS))
_ets4 = ets; _FC = {}
def ets(y, form):  # the fit of one history and form is shared by the damped cell, the six-form cell and light() of the same job (same arguments, same fit); forms of length 2 are the E1 damped forms
    dm = bool(form[0]) if len(form) == 2 else form[2]; k = (np.asarray(y).tobytes(), form[0], form[1], dm)
    if k not in _FC:
        try: _FC[k] = ETSModel(y, trend=form[0], seasonal=form[1], seasonal_periods=12 if form[1] else None, damped_trend=dm).fit(disp=False, maxiter=200)
        except Exception as e: _FC[k] = e
    if isinstance(_FC[k], Exception): raise _FC[k]
    return _FC[k]
#LIGHT#
#PREP#
#ZCELL#
QS = np.r_[np.arange(101) / 100, TAU]; IT = 101  # stored sum quantiles 0.00 ... 1.00, then the four taus (as e2_kernel.py: the indices of 0.05, 0.50, 0.95 are unchanged)
#ZCELL6#
def sd12_of(y, l, o): e = len(y) - 12 * o; h = np.asarray(y[e-12-l:e-12], float); assert len(h) == l; return float(np.std(h[12:] - h[:-12], ddof=1))
def job(c, y, l, q, o):  # one cell: the damped Zarpas cell (E1), the six-form Zarpas cell, and on D3 the light() cell of the hybrid arms with the safety-stock input
    _FC.clear(); a = zcell(y, l, q, o); b = zcell6(y, l, q, o); lt = None
    if c == 'D3' and a is not None: lt = light(y, l, q, o); lt['sd12'] = sd12_of(y, l, o) if lt else None
    _FC.clear(); return a, b, lt
def check_forms(Yh, ncheck):  # zero-error replay equals the ETS point path, and the hand-coded replay equals statsmodels simulate, for each of the six forms (undamped included)
    warnings.filterwarnings('ignore'); d0, dr, cnt = {}, {}, {}; rg = np.random.default_rng(7)
    for y in Yh[:ncheck]:
        h = np.asarray(y[24:60], float); x = h / h.mean(); _FC.clear()
        for k, form in enumerate(FORMS6):
            try: f = ets(x, form)
            except Exception: continue
            fc = np.asarray(f.forecast(12)); zero = np.asarray(f.simulate(12, anchor='end', repetitions=1, random_errors=np.zeros((12, 1)))).ravel(); eps = rg.normal(0, np.sqrt(f.mse), (12, 20))
            d0[k] = max(d0.get(k, 0.), float(np.abs(zero - fc).max()), float(np.abs(replay(f, form, np.zeros((12, 1))).ravel() - fc).max())); dr[k] = max(dr.get(k, 0.), float(np.abs(replay(f, form, eps) - np.asarray(f.simulate(12, anchor='end', repetitions=20, random_errors=eps))).max())); cnt[k] = cnt.get(k, 0) + 1
    _FC.clear(); return d0, dr, cnt
_S = set(S); d0, dr_, cnt = check_forms(Y4[[i for i, s in enumerate(ids) if s in _S]], 40)
print('replay check per form', {NAMES[k]: (cnt[k], f'{d0[k]:.1e}', f'{dr_[k]:.1e}') for k in sorted(cnt)}, flush=True); assert set(cnt) == set(range(6)) and max(d0.values()) < 1e-8 and max(dr_.values()) < 1e-8, 'zero-error replay does not equal the ETS point path for all six forms'
#M5READ#
CELLS = ((36, 0), (48, 0), (36, 1)); C3 = [(l, o) for l in LS for o in (1, 0)]
for l, o in C3: e = 72 - 12 * o; assert e - 12 - l >= 0 and MON3[e-12] == ('1996-05', '1995-05')[o] and MON3[e-1] == ('1997-04', '1996-04')[o] and e <= 72, 'D3 windows'
# Zarpas cells: every series and cell of the three collections (J of E1 first, same seeds; D3 after)
i4 = {s: i for i, s in enumerate(ids)}; J = [('M4', s, l, o) for s in S for l in (36, 48) for o in (1, 0)] + [('M5', s, l, o) for s in S5 for l, o in CELLS] + [('D3', s, l, o) for s in S3 for l in LS for o in (1, 0)]
print(len(J), 'cells (damped Zarpas, six-form Zarpas, D3 light)', os.cpu_count(), 'cores', flush=True); yof = lambda c, s: Y4[i4[s]] if c == 'M4' else Y[row5[s]] if c == 'M5' else Y3[row3[s]]
out = Parallel(n_jobs=os.cpu_count(), batch_size=16)(delayed(job)(c, yof(c, s), l, q, o) for q, (c, s, l, o) in enumerate(J)); ZR = {k: v[0] for k, v in zip(J, out)}; ZR6 = {k: v[1] for k, v in zip(J, out)}; LT = {(k[1], k[2], k[3]): v[2] for k, v in zip(J, out) if k[0] == 'D3'}
pickle.dump(dict(ZR=ZR, ZR6=ZR6, LT=LT), open(OUT + '/e3_cells.pkl', 'wb')); miss = [k for k in J if ZR[k] is None or ZR6[k] is None or (k[0] == 'D3' and LT[k[1:]] is None)]; print(len(J), 'cells', round(time.time() - t0), 's; missing', len(miss), miss[:5], flush=True); assert not miss
for ZZ in (ZR, ZR6): assert max(v[k] for v in ZZ.values() for k in ('d_replay', 'd_zero', 'd_zero_hand')) < 1e-8, 'state replay does not reproduce the ETS recursions'
print('state replay (damped and six-form cells, chosen form of every cell): hand-coded recursions vs statsmodels simulate, zero-error replay vs ETS point forecast: max |diff|', max(max(v[k] for v in ZZ.values()) for ZZ in (ZR, ZR6) for k in ('d_replay', 'd_zero', 'd_zero_hand')), flush=True)
assert all(np.all(np.diff(v['Q'][:101]) >= -1e-9 * max(1., abs(v['Q'][100]))) and v['Q'][IT] == v['Q'][50] and v['Q'][IT + 3] == v['Q'][90] for ZZ in (ZR, ZR6) for v in ZZ.values()), 'stored sum quantiles inconsistent'
if os.environ.get('E1_CELLS'):  # local verification only: the M4 cells of the first series have E1's seeds, so the damped cells must equal E1's real output exactly
    E1C = pickle.load(open(os.environ['E1_CELLS'], 'rb')); ks = [k for k in ZR if k[0] == 'M4' and k in E1C]; dq = max(float(np.abs(ZR[k]['Q'][:101] - E1C[k]['Q']).max() / np.abs(E1C[k]['Q']).max()) for k in ks); dp = max(abs(ZR[k]['phi'] - E1C[k]['phi']) for k in ks)
    assert all(ZR[k]['form'] == E1C[k]['form'] and ZR[k]['s'] == E1C[k]['s'] and ZR[k]['S'] == E1C[k]['S'] and ZR[k]['level'] == E1C[k]['level'] for k in ks) and dq < 1e-3, dq  # the ETS optimiser differs in the last digits between this CPU and Kaggle's
    print(f'E1 check: {len(ks)} M4 damped Zarpas cells vs the real E1 output: same forms, same s / level / total, max relative |diff| of the 101 sum quantiles {dq:.1e}, of phi {dp:.1e} (optimiser noise across machines)', flush=True)
same = np.mean([ZR6[k]['form'] == ZR[k]['form'] for k in ZR]); print(f'six-form cell chose the same form as the damped cell in {same:.1%} of cells; six-form choices:', {NAMES[k]: int(sum(v["form"] == k for v in ZR6.values())) for k in range(6)}, flush=True)
# D3 light cells -> prepared arrays (prep of the M4 / M5 cells, stored as float32 like them)
P3 = {(l, o): {k: v.astype(np.float32).astype(float) for k, v in prep([LT[s, l, o] for s in S3], l).items() if k in ('X', 'C', 'y', 'z')} for l, o in C3}
assert MON3[48] == '1995-05' and MON3[59] == '1996-04' and MON3[60] == '1996-05' and MON3[71] == '1997-04'
for s in S3:  # the D3 cells reproduce the totals of the monthly file: o = 1 cells read months 48..59 (1995-05..1996-04) with history before month 48, the test year is months 60..71 (1996-05..1997-04) and only o = 0 cells read it
    for l, o in C3: e = 72 - 12 * o; assert abs(LT[s, l, o]['S'] - Y3[row3[s]][e-12:e].sum()) < 1e-9 * max(1., LT[s, l, o]['S']) and abs(ZR['D3', s, l, o]['S'] - LT[s, l, o]['S']) < 1e-9 * max(1., LT[s, l, o]['S'])
assert all(abs(ZR['D3', s, l, o]['S'] / ZR['D3', s, l, o]['level'] - P3[l, o]['y'][i]) < 1e-5 * max(1, abs(P3[l, o]['y'][i])) for i, s in enumerate(S3) for l, o in C3) and all(ZR6['D3', s, l, o]['S'] == ZR['D3', s, l, o]['S'] for s in S3 for l, o in C3), 'D3 cells'
print('D3 cells reproduce the totals of the monthly file and the total / level of the prepared arrays', flush=True)
#ABLATION_A#
#X1#
#X2#
#ABLATION_B#
print('D1 hybrid arms (ablation code path) done', round(time.time() - t0), 's', flush=True)
#X3#
for h in (0, 1):  # the test year (o = 0) never trains or calibrates the D1 hybrid: training rows are the o = 1 cells of the 70% part, calibration is the 30% part, both from the other half
    r0 = [r for r in REC if r['arm'] == 'C1 alone' and r['h'] == h]; te_, ca_ = r0[0]['te'], r0[0]['ca']; other = np.random.default_rng(2026 + h).permutation(np.flatnonzero(half != h)); k = int(.7 * len(other)); tr_ = other[:k]; ytr = np.concatenate([P[36, 1]['y'][tr_], P[48, 1]['y'][tr_]])
    assert (ca_ == other[k:]).all() and (te_ == np.flatnonzero(half == h)).all() and not (set(te_) & set(other)) and not (set(tr_) & set(ca_)), 'test series in training or calibration, or training and calibration overlap'
    assert all(np.allclose(r['y'], ytr) for r in REC if r['h'] == h), 'D1 training rows are not the o = 1 cells of the 70% part'
print('D1: training rows = o = 1 cells of the 70% part, calibration = the 30% part, test half disjoint (asserted per half)', flush=True)
NF = 4  # number of ETS strata of the Zarpas tuning (E1: the four damped forms; the sensitivity arm: six)
#X4#
assert all(np.allclose(r['y'], np.concatenate([P[l, 1]['y'] for l in (36, 48)])) for r in REC if r['h'] == 'M5'), 'D2/D3 hybrid is not the D1 model trained on all o = 1 cells'
print('D2 and D3 use the D1 model trained on the o = 1 cells of D1 only (asserted)', round(time.time() - t0), 's', flush=True)
# ======================= E3 =======================
half3 = np.zeros(n3, int); half3[np.random.default_rng(2026).permutation(n3)[n3 // 2:]] = 1; assert len(set(half3)) == 2
COLL = {'M4': (n, half, ((36, 1), (48, 1)), ((36, 0), (48, 0))), 'M5': (n5, half5, ((36, 1),), ((36, 0), (48, 0))), 'D3': (n3, half3, ((36, 1), (48, 1)), ((36, 0), (48, 0)))}; ZA3 = ('Zarpas re-tuned', 'Zarpas defaults', 'Zarpas raw')
def zarm(Zr, nf):  # the E1 Zarpas procedure (spliced functions, ZR and NF swapped in) on the three collections; the tuning pool is the other half's o = 1 cells, never the test half
    global ZR, NF; sv = (ZR, NF); ZR, NF = Zr, nf; R_, T_, I_ = {}, {}, {}
    try:
        for c, (nn, hf, pool, test) in COLL.items():
            R_[c] = {a: np.zeros((5, nn)) for a in ZA3}
            for h in (0, 1): te_, ot_ = np.flatnonzero(hf == h), np.flatnonzero(hf != h); T_[c, h], o_ = zarpas(c, te_, ot_, pool, test, R_[c]); I_.update({(c, h) + k: v for k, v in o_.items()})
    finally: ZR, NF = sv
    return R_, T_, I_
ZRd, ZRs = ZR, ZR6
Rd, Td, Id = zarm(ZRd, 4); Rs, Ts, Is = zarm(ZRs, 6)
for c, rr in (('M4', res), ('M5', res5)):  # the refactored call reproduces the verbatim E1 loops exactly
    for a in ZA3: assert np.array_equal(Rd[c][a], rr[a]), (c, a)
for c in COLL:
    for h in (0, 1): print(f'{c} half {h}: Zarpas re-tuned (damped) kappa {Td[c, h]["kappa"]}, gamma {Td[c, h]["gamma"]}; six-form kappa {Ts[c, h]["kappa"]}, gamma {Ts[c, h]["gamma"]}', flush=True)
print('damped Zarpas on M4 and M5 through zarm() equals the spliced E1 loops (asserted); tuning pools are o = 1 cells of the other half (asserted in zarpas)', flush=True)
# D3 hybrid arms: the D1 model unchanged (ens5), each half calibrated on the other half's o = 1 cells of the same history length; quantities and the textbook safety stock
ND = NormalDist(); HYS = HY + ('safety stock',); rows3 = lambda idx, l, o: {x: y[idx] for x, y in P3[l, o].items()}
res3 = {a: np.zeros((5, n3)) for a in HY}; IV3 = {a: {} for a in HY}; cost3 = {a: np.zeros((4, n3)) for a in HYS}; exc3 = {a: np.zeros((4, n3)) for a in HYS}; qty3 = {}
for h in (0, 1):
    te_, ot_ = np.flatnonzero(half3 == h), np.flatnonzero(half3 != h); assert not set(te_) & set(ot_)
    for l in LS:
        assert all(abs(LT[S3[i], l, 1]['S'] - Y3[i][48:60].sum()) < 1e-9 * max(1., LT[S3[i], l, 1]['S']) and abs(LT[S3[i], l, 0]['S'] - Y3[i][60:72].sum()) < 1e-9 * max(1., LT[S3[i], l, 0]['S']) for i in range(n3)), 'calibration cells are not o = 1 (1995-05..1996-04) or test cells are not the test year'
        T, Q = rows3(te_, l, 0), rows3(ot_, l, 1); rr = [LT[S3[i], l, 0] for i in te_]; y = T['y']
        for a in HY:
            c1, u1 = U5[a](Q); e = (Q['y'] - c1) / u1; s = q(np.abs(e), .9); c0, u0 = U5[a](T); lo, hi = c0 - s * u0, c0 + s * u0; IV3[a][l, h] = (te_, lo, hi, y); res3[a][:, te_] += score(y, lo, hi) / 2
            for k, r in enumerate(RS): x = c0 + q(e, TAU[k]) * u0; cost3[a][k, te_] += (np.maximum(x - y, 0) + r * np.maximum(y - x, 0)) / 2; exc3[a][k, te_] += (x >= y) / 2; qty3[a, h, l, k] = (te_, x)
        for k, r in enumerate(RS):
            x = np.array([(v['last'] + ND.inv_cdf(TAU[k]) * np.sqrt(12) * v['sd12']) / v['level'] for v in rr]); cost3['safety stock'][k, te_] += (np.maximum(x - y, 0) + r * np.maximum(y - x, 0)) / 2; exc3['safety stock'][k, te_] += (x >= y) / 2; qty3['safety stock', h, l, k] = (te_, x)
# Zarpas quantities at each tau (E2 reading: the tau-quantile of the K = 1000 bootstrap sums, dilated by kappa about the median, plus the Tier-2 shift), re-tuned and with the published defaults
for a, kg in (('Zarpas re-tuned', None), ('Zarpas defaults', DEFAULT)):
    cost3[a] = np.zeros((4, n3)); exc3[a] = np.zeros((4, n3))
    for h in (0, 1):
        te_ = np.flatnonzero(half3 == h); kap, gam = (Td['D3', h]['kappa'], Td['D3', h]['gamma']) if kg is None else kg; rs_ = Td['D3', h]['r_s']
        for l in LS:
            ZR = ZRd; Zt = zcol('D3', [(i, l, 0) for i in te_]); lv = Zt['level']; qraw = np.array([[ZRd['D3', S3[i], l, 0]['Q'][IT + k] for i in te_] for k in range(4)]); qty = Zt['med'][None] + kap * (qraw - Zt['med'][None]) + (gam * rs_[Zt['form']] * Zt['s'])[None]
            assert np.isfinite(qty).all() and (np.diff(qty, axis=0) >= -1e-9 * np.abs(qty).max()).all(); y = Zt['S'] / lv
            for k, r in enumerate(RS): x = qty[k] / lv; cost3[a][k, te_] += (np.maximum(x - y, 0) + r * np.maximum(y - x, 0)) / 2; exc3[a][k, te_] += (x >= y) / 2
res3.update({a: Rd['D3'][a] for a in ZA3}); res3['Zarpas six-form'] = Rs['D3']['Zarpas re-tuned']; resM4, resM5 = dict(res), dict(res5); resM4['Zarpas six-form'] = Rs['M4']['Zarpas re-tuned']; resM5['Zarpas six-form'] = Rs['M5']['Zarpas re-tuned']; ZR = ZRd
assert all(np.isfinite(v).all() for v in res3.values()) and all(np.isfinite(v).all() for v in resM4.values()) and all(np.isfinite(v).all() for v in resM5.values()) and all(np.isfinite(v).all() for v in cost3.values()), 'non-finite score'
assert all(set(np.unique(v)) <= {0., .5, 1.} for v in exc3.values())
# ---- report ----
LAB = {'C1 alone': 'Hybrid, equal weights (evaluated)', 'simple rule': 'Theta with one factor (decision rival)', 'safety stock': 'Textbook safety stock (decision rival for H3)', 'Zarpas re-tuned': 'Zarpas re-tuned (decision rival)', 'Zarpas defaults': 'Zarpas with published defaults (reported)',
       'mean rule': 'Mean rule (reported)', 'hybrid': 'Hybrid, learned weights (reported)', 'Zarpas raw': 'Zarpas raw bootstrap (kappa 1, gamma 0)', 'Zarpas six-form': 'Zarpas six ETS forms (sensitivity arm)'}
def cmp_(x, y, ci, c=None, m=1):  # paired bootstrap of the ratio of mean scores minus one over series (4000 resamples, seed 1), the E1 rule; Wilcoxon signed-rank and rank-biserial beside it
    m_ = len(x); Jb = np.random.default_rng(1).integers(0, m_, (4000, m_)); r = x[Jb].mean(1) / y[Jb].mean(1) - 1; lo, hi = np.percentile(r, [(100 - ci) / 2, 100 - (100 - ci) / 2]); mm = x.mean() / y.mean() - 1
    v = 'SUPPORTED' if mm < 0 and hi < 0 and (c is None or .87 <= c <= .93) else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'; dd = x - y; nz = dd[dd != 0]; rk = rankdata(np.abs(nz)); rb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum() if len(nz) else 0.
    W = wilcoxon(x, y) if len(nz) else None; pb = max(2 * min((r <= 0).mean(), (r >= 0).mean()), 1 / 4000)
    return dict(ci=ci, effect=mm, lo=lo, hi=hi, cov=c, verdict=v, score_met=bool(mm < 0 and hi < 0), W=None if W is None else float(W.statistic), p=1. if W is None else float(W.pvalue), rb=float(rb), n=m_, p_boot=float(pb), p_boot_adj=float(min(1., m * pb)), m=m)
def holm(ps):
    o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0.
    for j, i in enumerate(o): run = max(run, min(1., (k - j) * ps[i])); adj[i] = run
    return adj
def line(x): return f'{100 * x["effect"]:+.1f}% [{100 * x["lo"]:+.1f}, {100 * x["hi"]:+.1f}] ({x["ci"]:.2f}%) -> {x["verdict"]} | bootstrap p {x["p_boot"]:.4f} (x{x["m"]}: {x["p_boot_adj"]:.4f}) | Wilcoxon W {x["W"]}, p {x["p"]:.2e}, rank-biserial {x["rb"]:+.3f}'
BON = 100 - 5 / 3; DEC = {}
print(f'\n=== E3 on D3 Dominick\'s: {n3} UPCs, 36 and 48 months averaged per UPC; categories {({str(k): int(v) for k, v in zip(*np.unique(CAT3, return_counts=True))} if not SMOKE else "(smoke subset)")}')
print('  arm | interval score / level | coverage | misses above | misses below | mean width | mean relative cost over r = 1, 2, 4, 9')
for a in ('C1 alone', 'simple rule', 'safety stock', 'Zarpas re-tuned', 'Zarpas defaults', 'mean rule', 'hybrid', 'Zarpas raw', 'Zarpas six-form'):
    v = res3.get(a); cs = cost3.get(a); print(f'  {LAB[a]:48s} ' + (f'score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | above {v[3].mean():.1%} below {v[4].mean():.1%} | width {v[2].mean():.3f}' if v is not None else 'no interval' + ' ' * 70) + (f' | cost {cs.mean():.4f}' if cs is not None else ' | cost n/a'))
fam = [cmp_(res3['C1 alone'][1], res3[b][1], BON, res3['C1 alone'][0].mean(), 3) for b in ('simple rule', 'mean rule', 'Zarpas re-tuned')]; hp = holm(np.array([x['p'] for x in fam]))
print('Decision family on interval score (m = 3, Bonferroni 98.33% interval; Wilcoxon Holm-adjusted secondary): the mean-rule comparison is the third family member, reported (H2), not decided')
for x, b, pa in zip(fam, ('Theta with one factor (H1)', 'mean rule (H2, reported)', 'Zarpas re-tuned'), hp): x['p_holm'] = float(pa); print(f'  hybrid vs {b}: {line(x)}, Holm p {pa:.2e}')
H1_3 = 'PARTIALLY SUPPORTED (score criterion met, coverage outside 87% to 93%)' if fam[0]['score_met'] and not .87 <= fam[0]['cov'] <= .93 else {'SUPPORTED': 'SUPPORTED', 'REFUTED': 'REFUTED', 'INCONCLUSIVE': 'INCONCLUSIVE'}[fam[0]['verdict']]
vZ = 'PARTIALLY SUPPORTED (score criterion met, coverage outside 87% to 93%)' if fam[2]['score_met'] and not .87 <= fam[2]['cov'] <= .93 else {'SUPPORTED': 'SUPPORTED', 'REFUTED': 'NOT SUPPORTED (refuted)', 'INCONCLUSIVE': 'INCONCLUSIVE'}[fam[2]['verdict']]
rep = {'H2 hybrid vs mean rule': cmp_(res3['C1 alone'][1], res3['mean rule'][1], 95, res3['C1 alone'][0].mean(), 1), 'H6 mean rule vs Theta one factor': cmp_(res3['mean rule'][1], res3['simple rule'][1], 95, res3['mean rule'][0].mean(), 1), 'hybrid vs Zarpas defaults': cmp_(res3['C1 alone'][1], res3['Zarpas defaults'][1], 95, res3['C1 alone'][0].mean(), 1),
       'hybrid vs learned-weight hybrid': cmp_(res3['C1 alone'][1], res3['hybrid'][1], 95, None, 1)}
print('Reported, not decided (95%, no correction)'); [print(f'  {k}: {line(x)}') for k, x in rep.items()]
cm = {b: cmp_(cost3['C1 alone'].mean(0), cost3[b].mean(0), 97.5, None, 2) for b in ('simple rule', 'safety stock')}; hc = holm(np.array([x['p'] for x in cm.values()]))
print('H3 production cost per UPC (excess + r * shortage) / level, mean over r = 1, 2, 4, 9 and over the two histories (m = 2, Bonferroni 97.5% interval of the ratio of mean costs minus one; no coverage condition)')
for (b, x), pa in zip(cm.items(), hc): x['p_holm'] = float(pa); print(f'  hybrid vs {LAB[b]}: {line(x)}, Holm p {pa:.2e}')
vs = [x['verdict'] for x in cm.values()]; H3_3 = 'SUPPORTED' if vs == ['SUPPORTED'] * 2 else 'NOT SUPPORTED (refuted against a rival)' if 'REFUTED' in vs else 'PARTIALLY SUPPORTED' if 'SUPPORTED' in vs else 'INCONCLUSIVE'
print(f'  H3 on D3: {H3_3}  | H1 on D3: {H1_3}  | Zarpas on D3: {vZ}')
print('Per-tau shares (share of realized totals at or below the quantity; target tau)')
for k, r in enumerate(RS): print(f'  r = {r}, tau {TAU[k]:.3f}: hybrid {exc3["C1 alone"][k].mean():.3f}, Theta one factor {exc3["simple rule"][k].mean():.3f}, safety stock {exc3["safety stock"][k].mean():.3f} (Zarpas re-tuned {exc3["Zarpas re-tuned"][k].mean():.3f}, mean rule {exc3["mean rule"][k].mean():.3f}); mean cost at r: hybrid {cost3["C1 alone"][k].mean():.4f}, Theta {cost3["simple rule"][k].mean():.4f}, safety stock {cost3["safety stock"][k].mean():.4f}')
DEC['D3'] = dict(family=fam, reported=rep, cost=cm, H1=H1_3, H3=H3_3, Zarpas=vZ)
# sensitivity arm: six ETS forms, reported on D1, D2, D3: against Zarpas re-tuned (damped) and against the equal-weight hybrid, 95%, no correction
SENS = {}; RC = {'M4': resM4, 'M5': resM5, 'D3': res3}; CN = {'M4': 'M4 confirmation set', 'M5': 'M5 items', 'D3': "Dominick's"}
print('\n=== Sensitivity arm: Zarpas with undamped trends allowed (ETS by AICc over ANN, AAdN, ANA, AAdA, AAN, AAA), 95%, no correction (reported; decides nothing)')
for c, rr in RC.items():
    v = rr['Zarpas six-form']; a1 = cmp_(v[1], rr['Zarpas re-tuned'][1], 95, None, 1); a2 = cmp_(v[1], rr['C1 alone'][1], 95, None, 1); SENS[c] = dict(score=float(v[1].mean()), coverage=float(v[0].mean()), above=float(v[3].mean()), below=float(v[4].mean()), width=float(v[2].mean()), vs_damped=a1, vs_hybrid=a2)
    print(f'  {CN[c]}: score {v[1].mean():.4f} | coverage {v[0].mean():.1%} | above {v[3].mean():.1%} below {v[4].mean():.1%} | width {v[2].mean():.3f}\n    six-form vs Zarpas re-tuned: {line(a1)}\n    six-form vs hybrid:          {line(a2)}')
# E1 verdict with the sensitivity arm in place of the decision arm (the E1 criterion: 98.33% interval, coverage of the hybrid in 87% to 93%)
print('\nE1 verdict with Zarpas re-tuned and read with the sensitivity arm (E1 criterion, m = 3, 98.33%)'); V1 = {}
for c in ('M4', 'M5'):
    rr = RC[c]; cov = rr['C1 alone'][0].mean(); x0 = cmp_(rr['C1 alone'][1], rr['Zarpas re-tuned'][1], BON, cov, 3); x1 = cmp_(rr['C1 alone'][1], rr['Zarpas six-form'][1], BON, cov, 3); V1[c] = (x0, x1)
    print(f'  {CN[c]}: damped arm {x0["verdict"]} ({100 * x0["effect"]:+.1f}% [{100 * x0["lo"]:+.1f}, {100 * x0["hi"]:+.1f}]); six-form arm {x1["verdict"]} ({100 * x1["effect"]:+.1f}% [{100 * x1["lo"]:+.1f}, {100 * x1["hi"]:+.1f}]); changed: {"YES" if x0["verdict"] != x1["verdict"] else "no"}')
def h1(x1, x2): return 'NOT SUPPORTED' if x1['verdict'] == 'REFUTED' or x2['verdict'] == 'REFUTED' else 'SUPPORTED' if x1['verdict'] == x2['verdict'] == 'SUPPORTED' else 'PARTIALLY SUPPORTED' if 'SUPPORTED' in (x1['verdict'], x2['verdict']) or x1['score_met'] or x2['score_met'] else 'INCONCLUSIVE' if x1['lo'] <= 0 <= x1['hi'] and x2['lo'] <= 0 <= x2['hi'] else 'NOT SUPPORTED'
hd, hs = h1(*(V1[c][0] for c in ('M4', 'M5'))), h1(*(V1[c][1] for c in ('M4', 'M5'))); chg = any(V1[c][0]['verdict'] != V1[c][1]['verdict'] for c in V1) or hd != hs
print(f'  E1 H1 against Zarpas: {hd} with the decision arm, {hs} with the sensitivity arm -> the E1 verdict {"WOULD CHANGE under the sensitivity arm (disclose beside the E1 verdict)" if chg else "would NOT change under the sensitivity arm"}')
# qualitative analysis and prediction examples (D3)
cd = cost3['C1 alone'][2] - cost3['safety stock'][2]; oq = np.argsort(-np.abs(cd)); QUAL = {sg: [(S3[i], CAT3[i], float(cd[i])) for i in oq if np.sign(cd[i]) == sg][:20] for sg in (1, -1)}
ex = np.random.default_rng(1).choice(n3, min(12, n3), replace=False); EXM = {}
for i in ex:
    s = S3[i]; h = int(half3[i]); d_ = dict(series=s, category=CAT3[i], y=Y3[i], half=h, hybrid={l: tuple(float(IV3['C1 alone'][l, h][k][list(IV3['C1 alone'][l, h][0]).index(i)]) for k in (1, 2, 3)) for l in LS}, zarpas={}, band={}, safety={}, hybrid_q={})
    for l in LS: t_, lo, hi, y_, fm = Id['D3', h, 'Zarpas re-tuned', l]; j = list(t_).index(i); d_['zarpas'][l] = (float(lo[j]), float(hi[j])); d_['band'][l] = ZRd['D3', s, l, 0]['Q'][:101] / ZRd['D3', s, l, 0]['level']; d_['safety'][l] = [float(qty3['safety stock', h, l, k][1][list(qty3['safety stock', h, l, k][0]).index(i)]) for k in range(4)]; d_['hybrid_q'][l] = [float(qty3['C1 alone', h, l, k][1][list(qty3['C1 alone', h, l, k][0]).index(i)]) for k in range(4)]
    EXM[s] = d_
print('prediction examples: 12 UPCs drawn at random with seed 1:', [S3[i] for i in ex][:3], '...'); print('qualitative: largest cost differences hybrid vs safety stock at r = 4 (first 3 each side):', QUAL[1][:3], QUAL[-1][:3])
pickle.dump(dict(S=S, S5=S5, S3=S3, CAT3=CAT3, half=half, half5=half5, half3=half3, res=resM4, res5=resM5, res3=res3, cost3=cost3, exc3=exc3, IV=IV, IV3=IV3, ZIV=ZIV, Zd=Id, Zs=Is, TUNE_d=Td, TUNE_s=Ts, DEC=DEC, SENS=SENS, V1=V1, E1_H1=(hd, hs), E1_changed=bool(chg), QUAL=QUAL, EXAMPLES=EXM, RS=RS, TAU=TAU, QS=QS,
                 Y3=Y3, MON3=MON3, qty3=qty3, grids=(GK, GG), weights=weights), open(OUT + '/e3_result.pkl', 'wb'))
print(f'{len(J)} cells; {round(time.time() - t0)} s')
