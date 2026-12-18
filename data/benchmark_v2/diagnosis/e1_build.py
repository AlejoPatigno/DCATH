"""Pack E1 (experiments-annual-totals-from-short-monthly-series-v01.md) into e1_kernel.py -> kaggle_e1/run.py: the M4 72-month histories of kaggle_confirm/run.py, the prepared M4 confirmation cells (as ablation_build.py),
the prepared M5 cells of kaggle_out_m5/m5_cells.pkl, the ETS code of layer_fit.py and two verbatim blocks of ablation_kernel.py. Run from the repo root: python data/benchmark_v2/diagnosis/e1_build.py data/benchmark_v2/diagnosis"""
import sys, io, base64, lzma, inspect, json, pickle, os, hashlib; import numpy as np; p = sys.argv[1]; sys.path.insert(0, p); from layer_fit import FORMS, ets
src = open(p + '/e1_kernel.py', encoding='utf8').read(); ab = open(p + '/ablation_kernel.py', encoding='utf8').read().split('\n'); at = lambda pre: [i for i, x in enumerate(ab) if x.startswith(pre)]
(i0,), (i1,), (i2,), (i3,) = at('n = len(S); P = '), at('MK = '), at('ARMS = '), at('for a in MK: print'); assert i0 < i1 and i2 == i1 + 1 < i3
A, Bk = '\n'.join(ab[i0:i1 + 1]), '\n'.join(ab[i2:i3]); assert A + '\n' + Bk in '\n'.join(ab)
ns = {'np': np}; exec(open(p + '/confirm_kernel.py', encoding='utf8').read().split('def prep')[1].split('class One')[0].join(('def prep', '')), ns); prep = ns['prep']
R = pickle.load(open(p + '/kaggle_out_confirm/confirm_cells.pkl', 'rb')); ids = list(dict.fromkeys(k[0] for k in R)); S = [s for s in ids if all((s, l, o) in R for l in (36, 48) for o in (0, 1))]
assert S == list(pickle.load(open(p + '/kaggle_out_confirm/confirm_result.pkl', 'rb'))['S']) == list(pickle.load(open(p + '/kaggle_out_ablation/ablation_result.pkl', 'rb'))['S'])
R5 = pickle.load(open(p + '/kaggle_out_m5/m5_cells.pkl', 'rb')); S5 = list(pickle.load(open(p + '/kaggle_out_m5/m5_result.pkl', 'rb'))['S']); C5 = ((36, 0), (48, 0), (36, 1)); assert all((s, l, o) in R5 for s in S5 for l, o in C5)
z = lambda b: base64.b85encode(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)).decode()
def arrays(R_, S_, cells):
    b = io.BytesIO(); np.savez(b, **{f'{l}_{o}_{k}': v.astype(np.float32) for l, o in cells for k, v in prep([R_[s, l, o] for s in S_], l).items() if k in ('X', 'C', 'y', 'z')}); return b.getvalue()
H = [x for x in open(p + '/kaggle_confirm/run.py', encoding='utf8').read().split('\n') if x.startswith("B['ids'] = ") or x.startswith("B['H'] = ")]; assert len(H) == 2
ns2 = {'B': {}}; exec('\n'.join(H), ns2); g = lambda k: lzma.decompress(base64.b85decode(ns2['B'][k])); unplane = lambda b, t: np.frombuffer(np.frombuffer(b, np.uint8).reshape(4, -1).T.tobytes(), t)
hid = g('ids').decode().split('|'); Y4 = unplane(g('H'), np.int32).astype(np.int64).reshape(len(hid), 72).cumsum(1) / 100; assert set(S) <= set(hid)
for s in S[:200]:  # the embedded histories give the totals of the confirmation cells
    for l in (36, 48):
        for o in (0, 1): e = 72 - 12 * o; assert abs(Y4[hid.index(s)][e-12:e].sum() - R[s, l, o]['S']) < 1e-6 * max(1, abs(R[s, l, o]['S']))
data = '\n'.join(H + [f"B['S'] = r'''{z('|'.join(S).encode())}'''", f"B['P'] = r'''{z(arrays(R, S, [(l, o) for l in (36, 48) for o in (0, 1)]))}'''", f"B['S5'] = r'''{z('|'.join(S5).encode())}'''", f"B['P5'] = r'''{z(arrays(R5, S5, C5))}'''"])
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets); out = src
for k, v in (('#DATA#', data), ('#CODE#', code), ('#ABLATION_A#', A), ('#ABLATION_B#', Bk)): assert out.count(k) == 1, k; out = out.replace(k, v)
os.makedirs(p + '/kaggle_e1', exist_ok=True); open(p + '/kaggle_e1/run.py', 'w', encoding='utf8', newline='\n').write(out)
print(len(S), 'M4 series,', len(S5), 'M5 items;', len(out) // 1024, 'KB -> kaggle_e1/run.py; ablation blocks spliced verbatim: lines', i0 + 1, '-', i1 + 1, 'and', i2 + 1, '-', i3, 'sha256', hashlib.sha256((A + Bk).encode()).hexdigest()[:16])
meta = json.load(open(p + '/kaggle_confirm/kernel-metadata.json')); meta.update(id='alejopatio2001/annual-total-e1-zarpas', title='annual-total-e1-zarpas', is_private=True, enable_gpu=False, enable_internet=True, competition_sources=['m5-forecasting-accuracy'])
json.dump(meta, open(p + '/kaggle_e1/kernel-metadata.json', 'w'))
# E1 ran with H and P in a data folder instead of inside run.py (size limit); E2 and E3 are built from this split version.
L = out.split('\n'); os.makedirs(p + '/kaggle_e1_data', exist_ok=True); L.insert(L.index("OUT = os.environ.get('OUT', '/kaggle/working'); B = {}; t0 = time.time()") + 1, "_e1f = lambda f: os.path.join(os.environ['E1_DATA'], f) if os.environ.get('E1_DATA') else next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)))")
for k in 'HP':
    i, = [i for i, x in enumerate(L) if x.startswith(f"B['{k}'] = r'''")]; open(p + f'/kaggle_e1_data/e1_{k}.b85', 'w', encoding='ascii', newline='\n').write(L[i].split("r'''")[1][:-3]); L[i] = f"B['{k}'] = open(_e1f('e1_{k}.b85'), encoding='ascii').read()"
open(p + '/kaggle_e1/run.py', 'w', encoding='utf8', newline='\n').write('\n'.join(L))
meta['dataset_sources'] = ['alejopatio2001/annual-total-e1-data']; json.dump(meta, open(p + '/kaggle_e1/kernel-metadata.json', 'w'))
