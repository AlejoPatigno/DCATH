"""Pack E3 (experiments-annual-totals-from-short-monthly-series-v02.md) into e3_kernel.py -> kaggle_e3/run.py, and the D3 monthly values into kaggle_e3_data/ (private dataset alejopatio2001/annual-total-e3-data).
Nothing of M4 / M5 is re-prepared: the data lines are copied from kaggle_e1/run.py (as e2_build.py); every code block of E1 that E3 reuses is spliced verbatim from e1_kernel.py / ablation_kernel.py; the six-form Zarpas cell is the E1 cell source with FORMS replaced by FORMS6 (text substitution, asserted);
light() comes from pool_fit.py and prep() from m5_kernel.py (identical to confirm_kernel.py's, asserted). Run: python data/benchmark_v2/diagnosis/e3_build.py data/benchmark_v2/diagnosis"""
import sys, inspect, json, os, hashlib, pickle; import numpy as np; p = sys.argv[1]
rd = lambda f: open(p + '/' + f, encoding='utf8').read(); src = rd('e3_kernel.py'); e1 = rd('e1_kernel.py').split('\n'); built = rd('kaggle_e1/run.py').split('\n'); ab = rd('ablation_kernel.py').split('\n')
sys.path.insert(0, p); from layer_fit import FORMS, ets
def seg(L, a, b, incl=True):  # lines of L from the first starting with a up to the first starting with b (inclusive or not)
    i = next(k for k, x in enumerate(L) if x.startswith(a)); j = next(k for k, x in enumerate(L) if k >= i and x.startswith(b)); assert sum(x.startswith(a) for x in L) == 1, a
    return '\n'.join(L[i:j + 1] if incl else L[i:j])
at = lambda pre: [i for i, x in enumerate(ab) if x.startswith(pre)]; (i0,), (i1,), (i2,), (i3,) = at('n = len(S); P = '), at('MK = '), at('ARMS = '), at('for a in MK: print'); assert i0 < i1 and i2 == i1 + 1 < i3
A, Bk = '\n'.join(ab[i0:i1 + 1]), '\n'.join(ab[i2:i3]); assert A + '\n' + Bk in '\n'.join(ab)
data = '\n'.join(x for x in built if x.startswith('_e1f = ') or any(x.startswith(f"B['{k}'] = ") for k in ('ids', 'H', 'S', 'P', 'S5', 'P5'))); assert data.count('\n') == 6
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets)
zc = seg(e1, '# --- Zarpas cell ---', '# --- end Zarpas cell ---'); z6 = zc[zc.index('def zcell('):zc.index('# --- end Zarpas cell ---')]
for a_, b_ in (('def zcell(', 'def zcell6('), ('for form in FORMS:', 'for form in FORMS6:'), ('FORMS.index(form)', 'FORMS6.index(form)')): assert z6.count(a_) == 1, a_; z6 = z6.replace(a_, b_)
assert 'FORMS' not in z6.replace('FORMS6', ''), 'zcell6 still reads FORMS'
x4 = seg(e1, 'GK, GG = ', '# Report and decisions', incl=False)  # tuning functions, the D1 and D2 Zarpas loops, the D2 hybrid: generalised only in the number of ETS strata and the series list of D3
for a_, b_, k in (('range(4)', 'range(NF)', 2), ("L_ = (S if c == 'M4' else S5)", "L_ = {'M4': S, 'M5': S5, 'D3': S3}[c]", 1)): assert x4.count(a_) == k, (a_, x4.count(a_)); x4 = x4.replace(a_, b_)
x1 = seg(e1, 'P5 = {(l, o)', "print('Zarpas cells reproduce"); a_ = 'for (c, s, l, o), v in ZR.items():'; assert x1.count(a_) == 1; x1 = x1.replace(a_, "for (c, s, l, o), v in [kv for kv in ZR.items() if kv[0][0] != 'D3']:")
light = open(p + '/pool_fit.py', encoding='utf8').read(); light = light[light.index('def light('):light.index("if __name__ == '__main__':")].rstrip(); assert light.count('def ') == 1
prep = rd('m5_kernel.py').split('#PREP#\n')[1].split('#/PREP#')[0].strip(); assert prep == ('def prep' + rd('confirm_kernel.py').split('def prep')[1].split('class One')[0]).strip(), 'prep of m5_kernel.py differs from confirm_kernel.py'
SEG = {'#ZCELL#': zc, '#ZCELL6#': z6, '#M5READ#': seg(e1, '# M5 monthly item totals', 'assert items == S5'), '#X1#': x1, '#X2#': seg(e1, 'REC = []', 'MK = {a: _rec'), '#X3#': seg(e1, 'def ens_of', "print('equal-weight hybrid (C1 alone)"), '#X4#': x4,
       '#LIGHT#': light, '#PREP#': prep, '#DATA#': data, '#CODE#': code, '#ABLATION_A#': A, '#ABLATION_B#': Bk}
out = src
for k, v in SEG.items(): assert out.count(k) == 1, k; out = out.replace(k, v)
assert not [x for x in out.split('\n') if x.startswith('#') and x.rstrip().endswith('#') and x.strip('#').isupper()], 'unreplaced placeholder'
for k in ('#ZCELL#', '#X1#', '#X2#', '#X3#', '#M5READ#', '#ABLATION_A#', '#ABLATION_B#'): assert SEG[k] in out or k == '#X1#'
os.makedirs(p + '/kaggle_e3', exist_ok=True); open(p + '/kaggle_e3/run.py', 'w', encoding='utf8', newline='\n').write(out)
print(f'{len(out) // 1024} KB -> kaggle_e3/run.py; e1_kernel.py sha256 {hashlib.sha256(rd("e1_kernel.py").encode()).hexdigest()[:16]}; ablation blocks sha256 {hashlib.sha256((A + Bk).encode()).hexdigest()[:16]}; light() sha256 {hashlib.sha256(light.encode()).hexdigest()[:16]}')
meta = json.load(open(p + '/kaggle_e1/kernel-metadata.json')); meta.update(id='alejopatio2001/annual-total-e3-dominicks', title='annual-total-e3-dominicks', is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=['alejopatio2001/annual-total-e1-data', 'alejopatio2001/annual-total-e3-data'], competition_sources=['m5-forecasting-accuracy'])
json.dump(meta, open(p + '/kaggle_e3/kernel-metadata.json', 'w'))
# D3 dataset: only the derived chain-wide monthly unit totals per UPC (no store-level rows, prices or profits)
d = pickle.load(open(p + '/dominicks_monthly_d3.pkl', 'rb')); assert d['values'].shape == (len(d['series_id']), 72) and len(d['months']) == 72 and np.isfinite(d['values']).all()
os.makedirs(p + '/kaggle_e3_data', exist_ok=True); mon = np.array([str(m)[:7] for m in d['months']]); f = p + '/kaggle_e3_data/d3_monthly.npz'
np.savez_compressed(f, series_id=np.array(d['series_id'], dtype=str), category=np.array(d['category'], dtype=str), months=mon, values=d['values'].astype(np.float64))
z = np.load(f); assert list(z['series_id']) == list(d['series_id']) and list(z['category']) == list(d['category']) and np.array_equal(z['values'], d['values']) and mon[0] == '1991-05' and mon[-1] == '1997-04', 'round trip'
json.dump({"title": "annual-total-e3-data", "id": "alejopatio2001/annual-total-e3-data", "licenses": [{"name": "other"}]}, open(p + '/kaggle_e3_data/dataset-metadata.json', 'w'))
print(len(d['series_id']), 'D3 UPCs x 72 months ->', os.path.getsize(f) // 1024, 'KB kaggle_e3_data/d3_monthly.npz (round trip equal to dominicks_monthly_d3.pkl)')
