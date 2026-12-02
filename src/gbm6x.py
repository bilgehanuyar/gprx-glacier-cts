"""GPRX v6 amendment 1: glacier-disjoint cross-frequency for GBM (M_fz, M2s under N_I and N_T; GBM-ctx N_I). Seeds 0-2."""
import sys, json, numpy as np, pandas as pd
OUT = sys.argv[1]; S = sys.argv[2]
src = open(__import__('os').path.join(__import__('os').path.dirname(__file__), 'gbm6.py')).read().split("R, PRED = {}, {}")[0]
sys.argv = ['x', OUT, S]; exec(src)
gf = D.groupby('g').mhz.agg(lambda v: tuple(sorted(set(v)))); only25 = gf[gf == (25.0,)].index; only100 = gf[gf == (100.0,)].index
a25 = np.where(D.g.isin(only25))[0]; a100 = np.where(D.g.isin(only100))[0]; base = np.column_stack([D.H.values, D.mhz.values]); R = {}
print('glaciers 25-only', list(only25), '100-only', len(only100), flush=True)
for seed in [int(s) for s in S.split(',')]:
    R[seed] = {}
    for nm, tr, te in (('25->100', a25, a100), ('100->25', a100, a25)):
        ts = sub(tr, seed); out = {}
        for mode in ('I', 'T'):
            X = np.column_stack([base, normalize(F, tr, mode)])
            out[f'Mfz_{mode}'] = np.clip(reg(seed).fit(X[ts], y[ts]).predict(X[te]), 0, 1); out[f'M2s_{mode}'] = two_stage(X, ts, te, seed)
        Xc = np.column_stack([base, normalize(F, tr, 'I'), normalize(CX, tr, 'I')]); out['ctx_I'] = two_stage(Xc, ts, te, seed)
        R[seed][nm] = {k: float(pd.Series(np.abs(v - y[te])).groupby(G[te]).mean().mean()) for k, v in out.items()}
        print(seed, nm, json.dumps(R[seed][nm]), flush=True)
    json.dump(R, open(f'{OUT}/gbm6x_results.json', 'w'), indent=1)
