"""Pack the fresh M4 series (t6_fresh.pkl), the ids used by earlier results and the cell code into t6_kernel.py -> kaggle_t6/run.py. Run from the repo root: python data/benchmark_v2/diagnosis/t6_build.py data/benchmark_v2/diagnosis"""
import sys, base64, lzma, inspect, json, pickle, os; import numpy as np; sys.path.insert(0, sys.argv[1]); from layer_fit import *; import t6_data
p = sys.argv[1]; F = pickle.load(open(p + '/t6_fresh.pkl', 'rb')); ids, H, used = F['ids'], F['H'], F['used']; assert H.shape == (len(ids), 72) and not set(ids) & set(used)
I = np.rint(H * 100).astype(np.int64); print('largest rounding', np.abs(I / 100 - H).max()); I[:, 1:] = np.diff(I, axis=1); assert np.abs(I).max() < 2**31
pack = lambda a: base64.b85encode(lzma.compress(a, preset=9 | lzma.PRESET_EXTREME)).decode(); planes = lambda a: np.frombuffer(a.tobytes(), np.uint8).reshape(-1, a.itemsize).T.tobytes()
data = f"B['ids'] = r'''{pack('|'.join(ids).encode())}'''\nB['H'] = r'''{pack(planes(I.astype(np.int32)))}'''\nB['used'] = r'''{pack('|'.join(used).encode())}'''"
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets) + inspect.getsource(t6_data.light_h)
src = open(p + '/t6_kernel.py', encoding='utf8').read().replace('#DATA#', data).replace('#CODE#', code); os.makedirs(p + '/kaggle_t6', exist_ok=True)
open(p + '/kaggle_t6/run.py', 'w', encoding='utf8', newline='\n').write(src); print(len(ids), 'series;', len(src) // 1024, 'KB -> kaggle_t6/run.py')
json.dump({"id": "alejopatio2001/annual-total-inyear", "title": "annual-total-inyear", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(p + '/kaggle_t6/kernel-metadata.json', 'w'))
