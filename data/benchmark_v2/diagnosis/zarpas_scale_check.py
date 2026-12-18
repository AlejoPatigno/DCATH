"""Check added after the independent review (2026-12-18): the Zarpas tuning with the scale of the source paper.

The E1 and E3 runs used the mean monthly level as s_i. Zarpas and Gomez-Abejon (Section 3.1) define s_i as the mean absolute month-to-month
change of the history. This repeats the tuning and the test of e1_kernel.py on the saved cells with each scale; no path is simulated again.
"""
import os, pickle, sys
import numpy as np
from joblib import Parallel, delayed
from review_checks import D, load, ratio, score

SRC = open(os.path.join(D, 'e1_kernel.py'), encoding='utf8').read(); SRC = 'GK, GG = ' + SRC.split('\nGK, GG = ')[1].split("\nZA = ")[0]


def run(name, scale):
    R, Z = load('kaggle_out_e3/e3_result.pkl'), load('kaggle_out_e3/e3_cells.pkl')
    tag, lt, ids, hf, ref = {'D1': ('M4', load('kaggle_out_confirm/confirm_cells.pkl'), R['S'], R['half'], R['res']), 'D2': ('M5', load('kaggle_out_m5/m5_cells.pkl'), R['S5'], R['half5'], R['res5']), 'D3': ('D3', Z['LT'], R['S3'], R['half3'], R['res3'])}[name]
    ZR = {k: dict(v, s=lt[k[1:]]['step'] / 12 if scale == 'change' else v['s']) for k, v in Z['ZR'].items() if k[0] == tag}
    ns = dict(np=np, score=score, ZR=ZR, S=ids, S5=ids); exec(SRC, ns); res = {a: np.zeros((5, len(ids))) for a in ('Zarpas re-tuned', 'Zarpas defaults', 'Zarpas raw')}; pool = ((36, 1),) if name == 'D2' else ((36, 1), (48, 1)); T = []
    for h in (0, 1): t, _ = ns['zarpas'](tag, np.flatnonzero(hf == h), np.flatnonzero(hf != h), pool, ((36, 0), (48, 0)), res); T.append((t['kappa'], t['gamma']))
    if scale == 'level': assert np.allclose(res['Zarpas re-tuned'], ref['Zarpas re-tuned'])
    return [f'{name} s = {scale:6s} {a:16s} (kappa, gamma) {T if "tuned" in a else ""} RIS {res[a][1].mean():.4f} cov {res[a][0].mean():.1%} above {res[a][3].mean():.1%} below {res[a][4].mean():.1%} width {res[a][2].mean():.3f} | DCATH {ratio(ref["C1 alone"][1], res[a][1])}, 98.33% {ratio(ref["C1 alone"][1], res[a][1], None, 100 - 5 / 3)}' for a in ('Zarpas re-tuned', 'Zarpas defaults')]


if __name__ == '__main__': [print(x) for r in Parallel(n_jobs=3)(delayed(run)(n, s) for n in ('D1', 'D2', 'D3') for s in ('level', 'change')) for x in r]
