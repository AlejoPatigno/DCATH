"""Pack E2 (experiments-annual-totals-from-short-monthly-series-v01.md) into e2_kernel.py -> kaggle_e2/run.py. Nothing is re-prepared: the data lines (M4 ids, S and S5 lists, M5 prepared cells inline; M4 histories and prepared M4 cells read from the private
dataset alejopatio2001/annual-total-e1-data) are copied from kaggle_e1/run.py, and every code block of E1 that E2 reuses is spliced verbatim from e1_kernel.py / ablation_kernel.py. Run: python data/benchmark_v2/diagnosis/e2_build.py data/benchmark_v2/diagnosis"""
import sys, inspect, json, os, hashlib; import numpy as np; p = sys.argv[1]; sys.path.insert(0, p); from layer_fit import FORMS, ets
rd = lambda f: open(p + '/' + f, encoding='utf8').read(); src = rd('e2_kernel.py'); e1 = rd('e1_kernel.py').split('\n'); built = rd('kaggle_e1/run.py').split('\n'); ab = rd('ablation_kernel.py').split('\n')
def seg(L, a, b, incl=True):  # lines of L from the first starting with a up to the first starting with b (inclusive or not)
    i = next(k for k, x in enumerate(L) if x.startswith(a)); j = next(k for k, x in enumerate(L) if k >= i and x.startswith(b)); assert sum(x.startswith(a) for x in L) == 1, a
    return '\n'.join(L[i:j + 1] if incl else L[i:j])
at = lambda pre: [i for i, x in enumerate(ab) if x.startswith(pre)]; (i0,), (i1,), (i2,), (i3,) = at('n = len(S); P = '), at('MK = '), at('ARMS = '), at('for a in MK: print'); assert i0 < i1 and i2 == i1 + 1 < i3
A, Bk = '\n'.join(ab[i0:i1 + 1]), '\n'.join(ab[i2:i3]); assert A + '\n' + Bk in '\n'.join(ab)
data = '\n'.join(x for x in built if x.startswith('_e1f = ') or any(x.startswith(f"B['{k}'] = ") for k in ('ids', 'H', 'S', 'P', 'S5', 'P5'))); assert data.count('\n') == 6
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets)
SEG = {'#ZCELL#': seg(e1, '# --- Zarpas cell ---', '# --- end Zarpas cell ---'), '#M5READ#': seg(e1, '# M5 monthly item totals', 'assert items == S5'), '#X1#': seg(e1, 'P5 = {(l, o)', "print('Zarpas cells reproduce"),
       '#X2#': seg(e1, 'REC = []', 'MK = {a: _rec'), '#X3#': seg(e1, 'def ens_of', "print('equal-weight hybrid (C1 alone)"), '#X4#': seg(e1, 'GK, GG = ', 'def zarpas(', incl=False), '#X5#': seg(e1, '# D2: the D1 model', "IV.update({('M5'"),
       '#DATA#': data, '#CODE#': code, '#ABLATION_A#': A, '#ABLATION_B#': Bk}
out = src
for k, v in SEG.items(): assert out.count(k) == 1, k; out = out.replace(k, v)
assert '#' not in ''.join(x for x in out.split('\n') if x.startswith('#') and x.rstrip().endswith('#')), 'unreplaced placeholder'
for k in ('#ZCELL#', '#X1#', '#X2#', '#X3#', '#X4#', '#X5#', '#M5READ#', '#ABLATION_A#', '#ABLATION_B#'): assert SEG[k] in out
os.makedirs(p + '/kaggle_e2', exist_ok=True); open(p + '/kaggle_e2/run.py', 'w', encoding='utf8', newline='\n').write(out)
print(f'{len(out) // 1024} KB -> kaggle_e2/run.py; e1_kernel.py sha256 {hashlib.sha256(rd("e1_kernel.py").encode()).hexdigest()[:16]}; ablation blocks sha256 {hashlib.sha256((A + Bk).encode()).hexdigest()[:16]}')
meta = json.load(open(p + '/kaggle_e1/kernel-metadata.json')); meta.update(id='alejopatio2001/annual-total-e2-tau', title='annual-total-e2-tau', is_private=True, enable_gpu=False, enable_internet=True); json.dump(meta, open(p + '/kaggle_e2/kernel-metadata.json', 'w'))
