"""Pack the last 72 months of the confirmation series (or 40 already-used series for a smoke test) into confirm_kernel.py."""
import sys, io, base64, lzma, inspect, json; sys.path.insert(0, sys.argv[1]); from layer_fit import *; import pool_fit
p, mode = sys.argv[1], sys.argv[2]; seen = lambda f: {tuple(k[:2]) for k in pickle.load(open(f'{p}/{f}.pkl', 'rb'))}
if mode == 'ids':  # public rebuild: the same 4,500 series, listed in m4_ids.json, without the earlier result files that 'pool' excludes against
    a, b = (pd.read_csv(f'data/raw/m4/Monthly-{x}.csv', index_col=0) for x in ('train', 'test')); import os; os.makedirs(p + '/kaggle_confirm', exist_ok=True)
    Y = {k: np.concatenate([a.loc[k].dropna().to_numpy(float), b.loc[k].dropna().to_numpy(float)])[-120:] for k in json.load(open(p + '/m4_ids.json'))['confirm']}
elif mode == 'pool':
    used = set(map(tuple, pd.read_csv(SERIES_PATH, dtype=str)[['dataset', 'series_id']].drop_duplicates().to_numpy())) | {(r['dataset'], r['id']) for r in load(p)} | seen('annual') | seen('layer') | {('m4', k[0]) for k in pickle.load(open(p + '/annual_confirm.pkl', 'rb'))}
    Y = {k: v for k, v in m4(used, int(1.3 * 4500), np.random.default_rng(31)).items() if len(v) >= 72}; Y = dict(list(Y.items())[:4500]); assert not {('m4', k) for k in Y} & used
    P = pickle.load(open(p + '/kaggle_out_pool/pool.pkl', 'rb')); assert {k[1] for k in P} <= set(Y) and len(Y) - len({k[1] for k in P}) <= 2
else:
    a, b = (pd.read_csv(f'data/raw/m4/Monthly-{x}.csv', index_col=0) for x in ('train', 'test')); ids = sorted(k[1] for k in seen('layer') if k[0] == 'm4')[:40]
    Y = {k: np.concatenate([a.loc[k].dropna().to_numpy(float), b.loc[k].dropna().to_numpy(float)])[-120:] for k in ids}
H = np.array([v[-72:] for v in Y.values()]); I = np.rint(H * 100).astype(np.int64); I[:, 1:] = np.diff(I, axis=1); assert np.abs(I).max() < 2**31
pack = lambda a: base64.b85encode(lzma.compress(a, preset=9 | lzma.PRESET_EXTREME)).decode(); planes = lambda a: np.frombuffer(a.tobytes(), np.uint8).reshape(-1, a.itemsize).T.tobytes()
data = f"B['ids'] = r'''{pack('|'.join(Y).encode())}'''\nB['H'] = r'''{pack(planes(I.astype(np.int32)))}'''"
code = f'FORMS = {FORMS!r}\n' + inspect.getsource(ets) + inspect.getsource(pool_fit.light)
src = open(p + '/confirm_kernel.py', encoding='utf8').read().replace('#DATA#', data).replace('#CODE#', code); f = p + ('/kaggle_confirm/run.py' if mode != 'smoke' else '/confirm_smoke.py'); open(f, 'w', encoding='utf8', newline='\n').write(src); print(len(Y), 'series;', len(src) // 1024, 'KB ->', f)
if mode != 'smoke': json.dump({"id": "alejopatio2001/annual-total-confirmation", "title": "annual-total-confirmation", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(p + '/kaggle_confirm/kernel-metadata.json', 'w'))
