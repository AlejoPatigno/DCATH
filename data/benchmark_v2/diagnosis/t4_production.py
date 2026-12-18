"""T4 of icmd-annual-total-case: how much to produce for the next 12 months (Problem 1 of icmd_rule.md, with its five amendments).
Local CPU only (private data). SMOKE=1 runs the whole pipeline on a synthetic panel and 300 public series (no ICMD data read).
Outputs: t4_result.pkl and t4_production.txt (t4_smoke.* in smoke mode)."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['PYTHONUTF8'] = '1'
import sys, pickle, time, warnings; from pathlib import Path; from statistics import NormalDist
SMOKE = bool(os.environ.get('SMOKE')); D = Path(__file__).resolve().parent; REPO = D.parents[2]
os.chdir(REPO); sys.path.insert(0, str(D)); sys.argv = [sys.argv[0], str(D)]  # pool_fit reads sys.argv[1]
import numpy as np, pandas as pd, torch; from joblib import Parallel, delayed
from krr_origin import wide_set; warnings.filterwarnings('ignore'); torch.set_num_threads(min(8, os.cpu_count())); t0 = time.time()
RS = (1, 2, 4, 9); TAU = [r / (r + 1) for r in RS]; LS = (36, 48); WIN = {'W2': ('2023-02', '2024-02'), 'W1': ('2022-12', '2023-12')}  # (calibration origin, test origin)
LINES = []
def P(s=''): print(s, flush=True); LINES.append(str(s))

# ---------------- forecasters (pool_fit.light, run in workers because pool_fit reads sys.argv[1] at import) ----------------
def _cell(Dp, Rp, y, l, seed):
    import sys, os; os.chdir(Rp); sys.argv = ['x', Dp]; sys.path.insert(0, Dp); import pool_fit, numpy as np
    r = pool_fit.light(y, l, seed, 0)  # o = 0: y ends exactly at the end of the target year
    if r: e = len(y); h = y[e-12-l:e-12]; assert len(h) == l; r['sd12'] = float(np.std(h[12:] - h[:-12], ddof=1))
    return r

# ---------------- confirm_kernel.prep (verbatim) + ablation_kernel One/train (verbatim) ----------------
def prep(rows, l):
    g = lambda f: np.array([f(r) for r in rows], float); L = g(lambda r: r['level']); C = np.column_stack([g(lambda r: r['ets'][1]), g(lambda r: r['theta']), g(lambda r: r['last'])]) / L[:, None]; z = g(lambda r: r['z']) / L + 1e-4; w = g(lambda r: r['ets'][2] - r['ets'][0]) / 2 / L + 1e-4
    X = np.column_stack([np.log(w), np.log(z), np.log(C.std(1) + 1e-3), C.mean(1) - 1, np.log(g(lambda r: r['step']) / L + 1e-4), g(lambda r: r['kind']), np.full(len(L), l == 48)])
    return dict(X=X, C=np.clip(C, 0, 4), y=g(lambda r: r['S']) / L, z=z, w=w, L=L)
tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
class One(torch.nn.Module):
    def __init__(s, p, m, fix=False): super().__init__(); s.A = torch.nn.Parameter(torch.zeros(m), requires_grad=not fix); s.B = torch.nn.Parameter(torch.zeros(p)); s.b = torch.nn.Parameter(torch.tensor(-1.6))
    def forward(s, X, C, z): return (torch.softmax(s.A, 0) * C).sum(1), torch.exp((s.b + X @ s.B).clamp(-7, 2))
loss = lambda m, d: (lambda c, h: (2 * h + 20 * torch.relu((d['y'] - c).abs() - h)).mean())(*m(d['X'], d['C'], d['z']))
def train(d, seed, mk):
    torch.manual_seed(seed); k = len(d['y']); i = torch.randperm(k); v, t = i[:k // 5], i[k // 5:]; a, b = ({x: y[j] for x, y in d.items()} for j in (t, v)); m = mk(a['X'].shape[1], a['C'].shape[1]); opt = torch.optim.Adam(m.parameters(), lr=.01, weight_decay=1e-4); best, keep, wait = 1e9, None, 0
    for ep in range(3 if SMOKE else 300):
        for j in torch.randperm(len(t)).split(256): opt.zero_grad(); loss(m, {x: y[j] for x, y in a.items()}).backward(); opt.step()
        with torch.no_grad(): s = float(loss(m, b))
        if s < best - 1e-5: best, keep, wait = s, {x: y.clone() for x, y in m.state_dict().items()}, 0
        else: wait += 1
        if wait == 25: break
    m.load_state_dict(keep); return m

# ---------------- conformal quantile ----------------
q = lambda x, a=.9: np.sort(x)[min(int(np.ceil(a * (len(x) + 1))) - 1, len(x) - 1)]  # confirm_kernel.py / ablation_kernel.py / m5_kernel.py
def wq(e, w, a):
    """Weighted generalisation of q: the test point carries the mean point weight (1/N) at +inf; equal weights reduce exactly to q (asserted below)."""
    e, w = np.asarray(e, float), np.asarray(w, float); w = w / w.sum(); o = np.argsort(e, kind='stable'); c = np.cumsum(w[o]) / (1 + 1 / len(e)); k = np.flatnonzero(c >= a - 1e-12)
    return e[o][k[0]] if len(k) else e[o][-1]
for n_ in (7, 19, 27, 30, 100, 4499):
    ee = np.random.default_rng(n_).normal(size=n_)
    for a in TAU + [.9, .95]: assert wq(ee, np.ones(n_), a) == q(ee, a), (n_, a)

# ---------------- bootstrap ----------------
def ratio(x, y, ci=95.):
    n = len(x); J = np.random.default_rng(1).integers(0, n, (4000, n)); r = x[J].mean(1) / y[J].mean(1) - 1; lo, hi = np.percentile(r, [(100 - ci) / 2, 100 - (100 - ci) / 2]); m = x.mean() / y.mean() - 1
    return m, lo, hi, 'SUPPORTED' if m < 0 and hi < 0 else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'
BONF = 100 * (1 - .05 / 3)
def line(lab, x, y, ci=95.): m, lo, hi, v = ratio(x, y, ci); P(f'    {lab}: {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}] ({ci:.2f}%) -> {v}'); return v

# ---------------- data ----------------
CELLS = pickle.load(open(D / 'kaggle_out_confirm/confirm_cells.pkl', 'rb')); S = list(dict.fromkeys(k[0] for k in CELLS)); S = [s for s in S if all((s, l, o) in CELLS for l in LS for o in (0, 1))]
if not SMOKE: assert S == pickle.load(open(D / 'kaggle_out_confirm/confirm_result.pkl', 'rb'))['S'] and len(S) == 4499
else: S = S[:300]
KRR = []
if SMOKE:  # synthetic panel, synthetic KRR rows; public KRR rows from the confirmation cells
    rg = np.random.default_rng(5); idx = pd.date_range('2020-01-01', periods=62, freq='MS'); NP = 24
    base = rg.uniform(500, 2000, NP)[None]; seas = 1 + .3 * np.sin(2 * np.pi * np.arange(62) / 12)[:, None]; wide = pd.DataFrame(base * seas * rg.lognormal(0, .25, (62, NP)), index=idx, columns=[f'P{i:03d}' for i in range(NP)])
    cohort = set(wide.columns[:19])
else:
    pan = pd.read_csv(REPO / 'data/raw/icmd/anon/panel.csv'); wide = pan.pivot(index='month', columns='product', values='units').sort_index(); wide.index = pd.to_datetime(wide.index + '-01'); wide = wide.asfreq('MS').fillna(0.0); cohort = set(pan.loc[pan['cohort19'], 'product'])
assert len(cohort) == 19 and len(wide) == 62 and cohort <= set(wide.columns); Y = wide.to_numpy(float); col = {p: j for j, p in enumerate(wide.columns)}; pos = lambda o: wide.index.get_loc(pd.Timestamp(o + '-01'))
if SMOKE:
    for cal, tst in WIN.values():
        for o in (cal, tst):
            for p, sp in wide_set(wide, cohort, o).items():
                i = pos(o); KRR.append(dict(series=p, source='icmd', origin=o, n_known=i + 1, span=sp, naive_total=Y[i-11:i+1, col[p]].sum(), actual_total=Y[i+1:i+13, col[p]].sum(), fc_total=Y[i-11:i+1, col[p]].sum() * rg.lognormal(0, .3)))
    KRR += [dict(series=s, source='m4', origin='m4_o1', n_known=48, span=None, naive_total=CELLS[s, 48, 1]['last'], actual_total=CELLS[s, 48, 1]['S'], fc_total=CELLS[s, 48, 1]['last'] * rg.lognormal(0, .3)) for s in S[:60]]
else:
    for i in range(3): KRR += pickle.load(open(D / f'kaggle_out_krr{i}/krr_origins_part{i}.pkl', 'rb'))['results']
    assert len(KRR) == 629 and not any('error' in r for r in KRR) and len({(r['series'], r['origin']) for r in KRR}) == 629
KR = {(r['series'], r['origin']): r for r in KRR if r['source'] == 'icmd'}; K4 = {r['series']: r for r in KRR if r['source'] == 'm4'}; assert all(np.isfinite(r['fc_total']) for r in KRR)
P(f'T4 production run{" (SMOKE)" if SMOKE else ""}: {len(wide.columns)} products, {len(wide)} months, cohort {len(cohort)}, public series {len(S)}, KRR m4 rows {len(K4)}')

# ICMD cells: calibration origin with 36 months; test origin with 36 and 48 (wide sets as in krr_origin.wide_set, span >= 36 at calibration, >= 48 at test, cohort always in)
SET = {}; jobs = []
for w, (cal, tst) in WIN.items():
    ws_c, ws_t = wide_set(wide, cohort, cal), wide_set(wide, cohort, tst); tp = sorted(p for p, s in ws_t.items() if s >= 48 or p in cohort); cp = sorted(ws_c)
    assert sum(p in cohort for p in tp) == 19 and all(ws_t[p] >= 48 for p in cohort), 'cohort count / span at the test origin'
    SET[w] = (cp, tp); jobs += [(p, cal, 36) for p in cp] + [(p, tst, l) for p in tp for l in LS]
    P(f'{w}: calibration origin {cal} wide set {len(cp)} (cohort {sum(p in cohort for p in cp)}); test origin {tst} wide set {len(tp)} (cohort {sum(p in cohort for p in tp)})')
jobs = sorted(set(jobs)); P(f'ICMD cells to fit: {len(jobs)}'); ys = [Y[:pos(o) + 13, col[p]] for p, o, l in jobs]
for (p, o, l), y in zip(jobs, ys): assert len(y) == pos(o) + 13 and (len(y) <= 62), (p, o)
out = Parallel(n_jobs=min(8, os.cpu_count()), batch_size=4)(delayed(_cell)(str(D), str(REPO), y, l, 1000 + q_) for q_, ((p, o, l), y) in enumerate(zip(jobs, ys))); CELL = {j: r for j, r in zip(jobs, out) if r}
P(f'ICMD cells fitted {len(CELL)} of {len(jobs)} ({round(time.time() - t0)} s); dropped {len(jobs) - len(CELL)}')

# hybrids: o = 1 cells of the confirmation series, all of them, five seeds averaged (learned weights = hybrid; fixed 1/3 = C1 alone of ablation_rule.md)
rows = lambda ids, l, o: [CELLS[s, l, o] for s in ids]; PUB = {l: prep(rows(S, l, 1), l) for l in LS}; d = {x: np.concatenate([PUB[l][x] for l in LS]) for x in ('X', 'C', 'y', 'z')}; mu, sd = d['X'].mean(0), d['X'].std(0) + 1e-9
def ens(mk):
    ms = [train(dict(X=tt((d['X'] - mu) / sd), C=tt(d['C']), y=tt(d['y']), z=tt(d['z'])), seed, mk) for seed in range(5)]
    def f(x):
        with torch.no_grad(): o = [m(tt((x['X'] - mu) / sd), tt(x['C']), tt(x['z'])) for m in ms]
        return np.mean([a[0].numpy() for a in o], 0).astype(float), np.exp(np.mean([np.log(a[1].numpy()) for a in o], 0)).astype(float)
    return f, [torch.softmax(m.A, 0).detach().numpy().round(3).tolist() for m in ms]
H, wH = ens(One); HE, wE = ens(lambda p, m: One(p, m, True)); P(f'hybrid trained on {len(d["y"])} rows ({round(time.time() - t0)} s); learned weights on (ETS, Theta, last year), five seeds: {wH}; equal-weight arm weights: {wE[0]}')
UNIT = {'hybrid': H, 'hybrid equal weights': HE, 'simple rule': lambda x: (x['C'][:, 1], x['z']), 'mean rule': lambda x: (x['C'].mean(1), x['z']), 'KRR calibrated': lambda x: (x['K'], x['z'])}
# public half for KRR calibrated: the 500 series KRR was run on, 48 known months at o = 1
ids500 = sorted(K4); assert len(ids500) == (60 if SMOKE else 500) and all((s, 48, 1) in CELLS for s in ids500); P500 = prep(rows(ids500, 48, 1), 48); P500['K'] = np.array([K4[s]['fc_total'] for s in ids500]) / P500['L']; assert np.allclose([K4[s]['actual_total'] for s in ids500], P500['y'] * P500['L'])
CAL = ('half', 'icmd', 'public'); ARMS = tuple(UNIT); ALL = ARMS + ('safety stock', 'company plan')

def window(w):
    cal, tst = WIN[w]; cp, tp = SET[w]; ok_t = [p for p in tp if all((p, tst, l) in CELL for l in LS) and (p, tst) in KR]; ok_c = [p for p in cp if (p, cal, 36) in CELL and (p, cal) in KR]
    assert len(ok_t) == len(set(ok_t)); P(f'  {w}: test products {len(ok_t)} of {len(tp)} (cohort {sum(p in cohort for p in ok_t)}), calibration products {len(ok_c)} of {len(cp)}')
    def mk(o, ps, l):
        x = prep([CELL[p, o, l] for p in ps], l); k = np.array([KR[p, o]['fc_total'] for p in ps]); assert np.allclose([KR[p, o]['actual_total'] for p in ps], x['y'] * x['L'], rtol=1e-6) and np.all([KR[p, o]['n_known'] == pos(o) + 1 for p in ps])
        x['K'] = k / x['L']; x['last'] = np.array([CELL[p, o, l]['last'] for p in ps]) / x['L']; x['sd'] = np.array([CELL[p, o, l]['sd12'] for p in ps]) / x['L']; return x
    T = {l: mk(tst, ok_t, l) for l in LS}; Q = mk(cal, ok_c, 36); n = len(ok_t); coh = np.array([p in cohort for p in ok_t]); assert coh.sum() == 19 and len(set(ok_t)) == n
    cost = {c: {a: np.zeros(n) for a in ALL} for c in CAL}; share = {c: {a: np.zeros((4, n)) for a in ALL} for c in CAL}; nd = NormalDist()
    for l in LS:
        t_ = T[l]; y = t_['y']
        def add(c, a, k, x):
            assert np.all(np.isfinite(x)) and 0 < TAU[k] < 1; r = RS[k]; cc = (np.maximum(x - y, 0) + r * np.maximum(y - x, 0)); assert np.all(cc >= 0)
            cost[c][a] += cc / len(RS) / len(LS); share[c][a][k] += (y <= x) / len(LS)
        for c in CAL:
            for k, r in enumerate(RS):
                add(c, 'safety stock', k, t_['last'] + nd.inv_cdf(TAU[k]) * np.sqrt(12) * t_['sd']); add(c, 'company plan', k, t_['K'])
            for a in ARMS:
                c1, u1 = UNIT[a](Q); e_i = (Q['y'] - c1) / u1; pub = P500 if a == 'KRR calibrated' else PUB[l]; c2, u2 = UNIT[a](pub); e_p = (pub['y'] - c2) / u2; c0, u0 = UNIT[a](t_)
                E, W = {'half': (np.r_[e_i, e_p], np.r_[np.full(len(e_i), .5 / len(e_i)), np.full(len(e_p), .5 / len(e_p))]), 'icmd': (e_i, np.ones(len(e_i))), 'public': (e_p, np.ones(len(e_p)))}[c]
                for k in range(4): add(c, a, k, c0 + wq(E, W, TAU[k]) * u0)
    return dict(ps=ok_t, coh=coh, cost=cost, share=share, cal_n=len(ok_c))

def report(w, R):
    n, coh = len(R['ps']), R['coh']; P(f'\n########## {w} ({"PRIMARY, decides H3" if w == "W2" else "reported, same rule"}): calibration origin {WIN[w][0]}, test origin {WIN[w][1]}; each product: mean over 36 and 48 months of history; calibration ICMD products {R["cal_n"]} ##########'); V = {}
    for pop, m in (('COHORT (the 19 products of the company selection; the population of the decision)', coh), ('WIDE SET (reported)', np.ones(n, bool))):
        P(f'\n===== {w} {pop}: {m.sum()} products =====')
        for c in CAL:
            cs, sh = R['cost'][c], R['share'][c]; arms = [a for a in ALL if a != 'company plan' or m is coh]; tag = {'half': 'PRIMARY calibration: half ICMD, half public M4', 'icmd': 'reported: pure ICMD calibration', 'public': 'reported: pure public calibration'}[c]
            P(f'\n--- {tag} ---\n  cost per product (excess + r x shortage) / level, mean over r = 1, 2, 4, 9; mean over products'); [P(f'    {a:22s} {cs[a][m].mean():.4f}') for a in arms]
            P('  share of products whose realized total is at or below the quantity (target tau = ' + ', '.join(f'{t:.3f}' for t in TAU) + ') | mean absolute gap'); [P(f'    {a:22s} ' + ' '.join(f'{sh[a][k][m].mean():.3f}' for k in range(4)) + f' | gap {np.mean([abs(sh[a][k][m].mean() - TAU[k]) for k in range(4)]):.3f}') for a in arms]
            P(f'  DECISION, hybrid against each decision arm (Bonferroni {BONF:.2f}% interval):'); v = [line(f'hybrid vs {b}', cs['hybrid'][m], cs[b][m], BONF) for b in ('KRR calibrated', 'simple rule', 'safety stock')]
            h3 = 'SUPPORTED' if all(x == 'SUPPORTED' for x in v) else 'REFUTED' if 'REFUTED' in v else 'INCONCLUSIVE'; P(f'  H3 ({w}, {pop.split(" (")[0]}, {c} calibration): {h3}'); V[w, pop[:6], c] = (h3, v)
            if m is coh: P('  reported, reference (95%):'); line('hybrid vs company plan (no margin)', cs['hybrid'][m], cs['company plan'][m]); line('hybrid equal weights vs company plan (no margin)', cs['hybrid equal weights'][m], cs['company plan'][m])
            P(f'  reported, equal-weight hybrid against each decision arm ({BONF:.2f}%):'); [line(f'hybrid equal weights vs {b}', cs['hybrid equal weights'][m], cs[b][m], BONF) for b in ('KRR calibrated', 'simple rule', 'safety stock')]
            P('  reported (95%):'); line('hybrid equal weights vs hybrid', cs['hybrid equal weights'][m], cs['hybrid'][m]); line('mean rule vs hybrid', cs['mean rule'][m], cs['hybrid'][m]); line('mean rule vs hybrid equal weights', cs['mean rule'][m], cs['hybrid equal weights'][m])
    return V

RES = {w: window(w) for w in ('W2', 'W1')}; VER = {}
for w in ('W2', 'W1'): VER.update(report(w, RES[w]))
P('\n########## SUMMARY (H3 on the cohort, primary calibration) ##########')
for w in ('W2', 'W1'): h3, v = VER[w, 'COHORT', 'half']; P(f'  {w}: H3 {h3} (vs KRR calibrated {v[0]}, simple rule {v[1]}, safety stock {v[2]})')
P(f'\nTotal {round(time.time() - t0)} s')
sfx = 't4_smoke' if SMOKE else 't4_production'; pickle.dump(dict(RES=RES, VER=VER, weights=dict(hybrid=wH, equal=wE), SET=SET), open(D / ('t4_smoke.pkl' if SMOKE else 't4_result.pkl'), 'wb')); open(D / f'{sfx}.txt', 'w', encoding='utf8').write('\n'.join(LINES) + '\n')
