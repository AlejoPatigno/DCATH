"""Pack E7 (experiments-annual-totals-from-short-monthly-series-v03.md) into e7_kernel.py -> kaggle_e7/run.py. Small embedded data only: T6's exported hybrid weights (t6_model.pkl), E3's mean-rule k = 0 centres of the D3 cells (e3_cells.pkl) as a reproduction reference, and the digest of the UPC ids and categories of d3_monthly.npz.
The D3 values themselves stay in the existing private dataset alejopatio2001/annual-total-e3-data. Run: python data/benchmark_v2/diagnosis/e7_build.py data/benchmark_v2/diagnosis"""
import sys, io, inspect, json, os, hashlib, pickle, base64, lzma; import numpy as np; p = sys.argv[1]; sys.path.insert(0, p); from layer_fit import FORMS, ets; import t6_data
pack = lambda b: base64.b85encode(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)).decode(); npy = lambda a: (lambda f: (np.save(f, a), f.getvalue())[1])(io.BytesIO())
d = pickle.load(open(p + '/dominicks_monthly_d3.pkl', 'rb')); z = np.load(p + '/kaggle_e3_data/d3_monthly.npz'); S3 = [str(x) for x in z['series_id']]; CAT = [str(x) for x in z['category']]
assert S3 == list(d['series_id']) and CAT == list(d['category']) and np.array_equal(z['values'], d['values']), 'npz differs from its pickle source'; assert len(S3) == 2015 and len(set(CAT)) == 23
DIG = hashlib.sha256(('|'.join(S3) + '#' + '|'.join(CAT)).encode()).hexdigest()
M = pickle.load(open(p + '/kaggle_out_t6/t6_model.pkl', 'rb')); W6 = np.array([[np.exp(m['A']) / np.exp(m['A']).sum() for m in M[k]['models']] for k in (3, 6, 9)], float); assert W6.shape == (3, 5, 3) and np.allclose(W6.sum(2), 1)
LT = pickle.load(open(p + '/kaggle_out_e3/e3_cells.pkl', 'rb'))['LT']; REF = np.full((len(S3), 2, 2), np.nan)
for i, s in enumerate(S3):
    for li, l in enumerate((36, 48)):
        for oi, o in enumerate((1, 0)): c = LT[s, l, o]; REF[i, li, oi] = (c['ets'][1] + c['theta'] + c['last']) / 3 / c['level']
assert np.isfinite(REF).all()
data = f"B['W6'] = r'''{pack(npy(W6))}'''\nB['REF'] = r'''{pack(npy(REF))}'''\nB['DIG'] = r'''{pack(DIG.encode())}'''"
light = open(p + '/pool_fit.py', encoding='utf8').read(); light = light[light.index('def light('):light.index("if __name__ == '__main__':")].rstrip(); assert light.count('def ') == 1
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets) + light + '\n' + inspect.getsource(t6_data.light_h)
src = open(p + '/e7_kernel.py', encoding='utf8').read(); assert src.count('#DATA#') == 1 and src.count('#CODE#') == 1; out = src.replace('#DATA#', data).replace('#CODE#', code)
os.makedirs(p + '/kaggle_e7', exist_ok=True); open(p + '/kaggle_e7/run.py', 'w', encoding='utf8', newline='\n').write(out); print(len(out) // 1024, 'KB -> kaggle_e7/run.py; digest of ids and categories', DIG[:16])
json.dump({"id": "alejopatio2001/annual-total-e7-pooled", "title": "annual-total-e7-pooled", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": ["alejopatio2001/annual-total-e3-data"], "competition_sources": [], "kernel_sources": []}, open(p + '/kaggle_e7/kernel-metadata.json', 'w'))
