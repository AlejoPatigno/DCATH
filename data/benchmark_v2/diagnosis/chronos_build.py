"""Build kaggle_chronos/run.py: the series lists are the inline lines of kaggle_e3/run.py; histories are read from the private datasets and the M5 competition. Run: python chronos_build.py <folder>"""
import json, sys
p = sys.argv[1]; rd = lambda f: open(f'{p}/{f}', encoding='utf8').read()
L = [next(x for x in rd('kaggle_e3/run.py').split('\n') if x.startswith(f"B['{k}'] = ")) for k in ('ids', 'S', 'S5')]
src = rd('chronos_kernel.py'); assert src.count('#DATA#') == 1
out = src.replace('#DATA#', '\n'.join(['B = {}', *L])); open(f'{p}/kaggle_chronos/run.py', 'w', encoding='utf8', newline='\n').write(out)
meta = json.loads(rd('kaggle_e3/kernel-metadata.json')); meta.update(id='alejopatio2001/annual-total-chronos2', title='annual-total-chronos2', is_private=True, enable_gpu=False)
json.dump(meta, open(f'{p}/kaggle_chronos/kernel-metadata.json', 'w')); print(len(out) // 1024, 'KB')
