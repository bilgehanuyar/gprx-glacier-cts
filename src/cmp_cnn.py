"""Per-glacier M_fz and M2s (seed s) for comparison with CNN2D; glacier bootstrap CI of CNN - M_fz (PREREG_v3 A)."""
import sys, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
RUN = sys.argv[1]; seed = int(sys.argv[2])
sys.argv = ['x', RUN, '', 'none']
exec(open('/home/claude/work/gpr/phase3_gpr.py').read().replace("SEEDS = [int(s) for s in sys.argv[2].split(',')]", "SEEDS = []"))
Fz = F0.copy()
for f in np.unique(D.mhz.values):
    m = D.mhz.values == f; mu = np.nanmean(F0[m, 2:], 0); sd = np.nanstd(F0[m, 2:], 0) + 1e-6; Fz[m, 2:] = (F0[m, 2:] - mu) / sd
allidx = np.arange(N); P1, P2 = np.zeros(N), np.zeros(N); y = D.y.values
for g in np.unique(G):
    te = allidx[G == g]; tr = allidx[G != g]; ts = sub(tr, seed, 2000)
    P1[te] = np.clip(gbm(seed).fit(Fz[ts], y[ts]).predict(Fz[te]), 0, 1)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed).fit(Fz[ts], (y[ts] >= 0.05).astype(int))
    tp = ts[y[ts] >= 0.05]; P2[te] = clf.predict_proba(Fz[te])[:, 1] * np.clip(gbm(seed).fit(Fz[tp], y[tp]).predict(Fz[te]), 0, 1)
per = pd.DataFrame({'M_fz': pd.Series(np.abs(P1 - y)).groupby(G).mean(), 'M2s': pd.Series(np.abs(P2 - y)).groupby(G).mean()})
cnn = pd.Series(json.load(open(f'{RUN}/phase4A_cnn/cnn_seed{seed}.json'))['per_glacier']); per['CNN2D'] = cnn
rng = np.random.default_rng(seed); gl = per.index.values; d1, d2 = [], []
for _ in range(1000):
    s = rng.choice(gl, len(gl)); d1.append(per.loc[s, 'CNN2D'].mean() - per.loc[s, 'M_fz'].mean()); d2.append(per.loc[s, 'CNN2D'].mean() - per.loc[s, 'M2s'].mean())
out = dict(seed=seed, macro=per.mean().to_dict(), cnn_minus_Mfz=float(per.CNN2D.mean() - per.M_fz.mean()), ci_Mfz=[float(np.quantile(d1, .025)), float(np.quantile(d1, .975))],
           cnn_minus_M2s=float(per.CNN2D.mean() - per.M2s.mean()), ci_M2s=[float(np.quantile(d2, .025)), float(np.quantile(d2, .975))],
           cnn_better_glaciers=int((per.CNN2D < per.M2s).sum()), per_glacier=per.round(4).to_dict())
print(json.dumps({k: v for k, v in out.items() if k != 'per_glacier'})); json.dump(out, open(f'{RUN}/phase4A_cnn/compare_seed{seed}.json', 'w'), indent=1)
print(per.round(3).to_string())
