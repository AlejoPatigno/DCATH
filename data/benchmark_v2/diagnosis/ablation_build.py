"""Pack the prepared M4 arrays of the series with all four confirmation cells (confirm order) into ablation_kernel.py -> kaggle_ablation/run.py. Run: python ablation_build.py <this directory>."""
import sys, io, base64, lzma, json, pickle, os; import numpy as np
p = sys.argv[1]; src = open(p + '/ablation_kernel.py', encoding='utf8').read(); ns = {'np': np}; exec(open(p + '/confirm_kernel.py', encoding='utf8').read().split('def prep')[1].split('class One')[0].join(('def prep', '')), ns)
R = pickle.load(open(p + '/kaggle_out_confirm/confirm_cells.pkl', 'rb')); ids = list(dict.fromkeys(k[0] for k in R)); S = [s for s in ids if all((s, l, o) in R for l in (36, 48) for o in (0, 1))]
S0 = pickle.load(open(p + '/kaggle_out_confirm/confirm_result.pkl', 'rb'))['S']; assert S == list(S0), 'S order differs from confirm_result.pkl'; print(len(S), 'series; S order equals confirm_result.pkl[S]')
z = lambda b: base64.b85encode(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)).decode(); b = io.BytesIO()
np.savez(b, **{f'{l}_{o}_{k}': v.astype(np.float32) for l in (36, 48) for o in (0, 1) for k, v in ns['prep']([R[s, l, o] for s in S], l).items() if k in ('X', 'C', 'y', 'z')})
data = f"B['S'] = r'''{z('|'.join(S).encode())}'''\nB['P'] = r'''{z(b.getvalue())}'''"
os.makedirs(p + '/kaggle_ablation', exist_ok=True); src = src.replace('#DATA#', data); open(p + '/kaggle_ablation/run.py', 'w', encoding='utf8', newline='\n').write(src); print(len(S), 'series;', len(src) // 1024, 'KB -> kaggle_ablation/run.py')
json.dump({"id": "alejopatio2001/annual-total-ablation", "title": "annual-total-ablation", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(p + '/kaggle_ablation/kernel-metadata.json', 'w'))
