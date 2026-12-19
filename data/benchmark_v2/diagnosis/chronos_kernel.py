"""Zero-shot Chronos-2 monthly quantiles for the histories of D1 (M4), D2 (M5) and D3 (Dominick's). Rule: chronos_rule.md. FAKE=1 checks the data path without the model."""
import base64, glob, io, lzma, os, pickle, subprocess, sys, time
FAKE = bool(os.environ.get('FAKE')); OUT = os.environ.get('OUT', '/kaggle/working'); t0 = time.time()
if not FAKE: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'chronos-forecasting==3.0.0'], check=True)
import numpy as np, pandas as pd
#DATA#
find = lambda e, f: os.path.join(os.environ[e], f) if os.environ.get(e) else next(iter(glob.glob(f'/kaggle/input/**/{f}', recursive=True)), '')
g = lambda k: lzma.decompress(base64.b85decode(B[k])); B['H'] = open(find('E1_DATA', 'e1_H.b85'), encoding='ascii').read()
ids = g('ids').decode().split('|'); S = g('S').decode().split('|'); S5 = g('S5').decode().split('|')
Y4 = np.frombuffer(np.frombuffer(g('H'), np.uint8).reshape(4, -1).T.tobytes(), np.int32).astype(np.int64).reshape(len(ids), 72).cumsum(1) / 100; row = {s: i for i, s in enumerate(ids)}
d3 = np.load(find('E3_DATA', 'd3_monthly.npz')); Y3 = d3['values'].astype(float); S3 = [str(x) for x in d3['series_id']]; assert Y3.shape == (len(S3), 72) == (1275, 72)
HIST = {('D1', s): Y4[row[s]] for s in S} | {('D3', s): y for s, y in zip(S3, Y3)}
if find('M5_DIR', 'sales_train_evaluation.csv') or not FAKE:
    df = pd.read_csv(find('M5_DIR', 'sales_train_evaluation.csv')); dc = [c for c in df.columns if c.startswith('d_')]
    per = pd.PeriodIndex(pd.to_datetime(pd.read_csv(find('M5_DIR', 'calendar.csv')).set_index('d').loc[dc, 'date']), freq='M')
    M = df.groupby('item_id')[dc].sum().T.groupby(per).sum().T[pd.period_range('2011-02', '2016-04', freq='M')]; assert M.shape[1] == 63; HIST |= {('D2', s): M.loc[s].to_numpy(float) for s in S5}
CELLS = {'D1': ((36, 0), (48, 0), (36, 1), (48, 1)), 'D2': ((36, 0), (48, 0), (36, 1)), 'D3': ((36, 0), (48, 0), (36, 1), (48, 1))}
keys, C, tot = [], [], []
for (d, s), y in HIST.items():
    for l, o in CELLS[d]: e = len(y) - 12 * o; h = y[e-12-l:e-12]; assert len(h) == l; keys.append((d, s, l, o)); C.append(h); tot.append(y[e-12:e].sum())
print({d: sum(k[0] == d for k in keys) for d in CELLS}, 'histories', round(time.time() - t0), 's', flush=True)
if FAKE: Q = np.stack([np.tile(c.mean() * np.array([.8, 1, 1.2]), (12, 1)) for c in C])
else:
    import torch; from chronos import BaseChronosPipeline
    m = BaseChronosPipeline.from_pretrained('amazon/chronos-2', device_map='cpu'); t1 = time.time()
    q, _ = m.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in C], prediction_length=12, quantile_levels=[.05, .5, .95]); Q = np.stack([np.asarray(x).reshape(12, 3) for x in q]); print('chronos-2', round(time.time() - t1), 's', torch.get_num_threads(), 'threads', flush=True)
assert Q.shape == (len(keys), 12, 3) and np.isfinite(Q).all(); pickle.dump(dict(keys=keys, Q=Q.astype(np.float32), total=np.array(tot)), open(OUT + '/chronos.pkl', 'wb')); print(Q.shape, 'saved; total', round(time.time() - t0), 's', flush=True)
