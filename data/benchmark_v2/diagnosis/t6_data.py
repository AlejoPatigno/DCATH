"""T6 (in-year update, public part): draw the fresh M4 series (seed 2027) that no earlier result touched, and define the update-point cell `light_h`.
Run from the repo root: python data/benchmark_v2/diagnosis/t6_data.py data/benchmark_v2/diagnosis   -> t6_fresh.pkl (ids, last 72 months, used-id map)."""
import sys, os, re, glob, base64, lzma, pickle, warnings; sys.path.insert(0, sys.argv[1]); from layer_fit import *


def light_h(y, l, k, seed, o=1, K=1000):
    """Cell at update point k (months of the target year known) for the remaining total R = months k+1..12 of the target year. l = months of history before the target year.
    pool_fit.light extended with a horizon: refit on l + k known months, forecast 12 - k months. o = 1: year before the last, o = 0: last year."""
    warnings.filterwarnings('ignore'); e = len(y) - 12 * o; ts = e - 12; y = np.asarray(y, float); hist, known = y[ts - l:ts], y[ts:ts + k]; full = y[ts - l:ts + k]; m = 12 - k
    assert 0 < k < 12 and len(hist) == l and len(known) == k and len(full) == l + k, 'history length'
    S, Y = y[ts + k:e].sum(), y[ts:e].sum(); assert abs(known.sum() + S - Y) <= 1e-9 * max(1., abs(Y)), 'known + R != year'
    s = full.mean(); x = full / s; best = None
    if not full.std(): return None
    for form in FORMS:
        try:
            f = ets(x, form)
            if np.isfinite(f.aicc) and (best is None or f.aicc < best[0]): best = (f.aicc, f, form)
        except Exception: pass
    if best is None: return None
    f, form = best[1:]; sim = f.simulate; g = np.random.default_rng(seed); kw = {'rng': g} if 'rng' in sim.__code__.co_varnames else {'random_state': g}
    v = np.asarray(sim(m, anchor='end', repetitions=K, **kw)).sum(0); sc = m / 12
    out = {'S': S, 'known': known.sum(), 'year': Y, 'k': k, 'nfit': len(full), 'ann': hist.mean() * 12, 'level': s * m, 'kind': form != FORMS[0], 'z': np.abs(full[12:] - full[:-12]).mean() * 12 * sc,
           'step': np.abs(np.diff(full)).mean() * 12 * sc, 'ets': tuple(np.quantile(v, [.05, .5, .95]) * s), 'last': full[l - 12 + k:l].sum()}
    assert len(full[l - 12 + k:l]) == m
    try: out['theta'] = float(np.asarray(ThetaModel(x, period=12).fit().forecast(m)).sum()) * s
    except Exception: out['theta'] = out['ets'][1]
    return out


def m4_all():
    a, b = (pd.read_csv(f'data/raw/m4/Monthly-{x}.csv', index_col=0) for x in ('train', 'test')); out = {}
    for k, r, t in zip(a.index, a.to_numpy(float), b.loc[a.index].to_numpy(float)):
        v = np.concatenate([r[~np.isnan(r)], t[~np.isnan(t)]])[-120:]
        if len(v) >= 72 and (v[-72:] > 0).all(): out[k] = v[-72:]
    return out, set(a.index)


def used_map(p, allids):
    """M4 ids touched by any earlier result: series_v2, every pickle/npz in the diagnosis folder (any string that is an M4 id), and the id lists embedded in every kaggle_*/run.py."""
    M = {}
    def walk(o, acc):
        if isinstance(o, str): acc.add(o)
        elif isinstance(o, dict): [(walk(k, acc), walk(v, acc)) for k, v in o.items()]
        elif isinstance(o, (list, tuple, set, frozenset)): [walk(v, acc) for v in o]
        elif isinstance(o, np.ndarray) and o.dtype.kind in 'USO': [walk(v, acc) for v in o.ravel().tolist()]
    sv = pd.read_csv(SERIES_PATH, dtype=str); M['series_v2.csv.gz (development, evaluation, diagnosis)'] = set(sv.loc[sv.dataset == 'm4', 'series_id']) & allids
    for f in sorted(glob.glob(p + '/**/*.pkl', recursive=True)):
        acc = set()
        try: walk(pickle.load(open(f, 'rb')), acc)
        except Exception as ex: print('  could not read', f, type(ex).__name__)
        M[os.path.relpath(f, p)] = acc & allids
    for f in sorted(glob.glob(p + '/**/*.npz', recursive=True)):
        z = np.load(f, allow_pickle=True); acc = set(); [walk(z[k], acc) for k in z.files]; M[os.path.relpath(f, p)] = acc & allids
    for f in sorted(glob.glob(p + '/kaggle_*/run.py')):
        for m in re.finditer(r"B\['(?:ids|S)'\] = r'''(.*?)'''", open(f, encoding='utf8').read(), re.S): M[os.path.relpath(f, p) + ' (embedded ids)'] = set(lzma.decompress(base64.b85decode(m.group(1))).decode().split('|')) & allids
    return M


if __name__ == '__main__':
    p = sys.argv[1]; eligible, allids = m4_all()
    if sys.argv[2:] == ['ids']:  # public rebuild: the series already drawn, listed in m4_ids.json
        import json; I = json.load(open(p + '/m4_ids.json')); pickle.dump(dict(ids=I['fresh'], H=np.array([eligible[i] for i in I['fresh']]), used=I['used']), open(p + '/t6_fresh.pkl', 'wb')); print(len(I['fresh']), 'series -> t6_fresh.pkl'); sys.exit()
    M = used_map(p, allids); used = set().union(*M.values())
    print('M4 monthly series', len(allids), '| with >= 72 months and positive last 72:', len(eligible))
    for k, v in M.items():
        if v: print(f'  {len(v):6d}  {k}')
    rest = sorted(set(eligible) - used); print('used by any earlier result:', len(used), '| eligible and fresh:', len(rest))
    take = [rest[j] for j in np.random.default_rng(2027).permutation(len(rest))[:4500]]; assert len(take) == min(4500, len(rest)) and not set(take) & used
    print('fresh set drawn (seed 2027):', len(take), 'series')
    pickle.dump(dict(ids=take, H=np.array([eligible[i] for i in take]), used=sorted(used), counts={k: len(v) for k, v in M.items()}), open(p + '/t6_fresh.pkl', 'wb'))
