"""GPRX v6 CPU part (PREREG_v6_audit.txt): M_fz and M2s under N_I / N_T, and GBM-ctx (M2s on centre + mean of +-8
label-independent neighbours, N_I). Leave-one-glacier-out, seeds 0-2. Writes gbm6_results.json and per-trace preds."""
import sys, glob, os, json, numpy as np, pandas as pd, pyarrow.feather as pf, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGR, HistGradientBoostingClassifier as HGC
OUT = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(',')]
C = '/home/claude/data/svalgpr/compact/'; NB = 20; K = 8
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow').to_pandas()

def binfeat(sc, amp, H):
    hb = min(max(int(H / 0.5), 30), 640); top = int(0.1 * hb); s = sc[:hb]; a = amp[:hb]
    sn = s - np.nanmedian(s[top:max(top + 4, int(0.35 * hb))]); e = np.linspace(0, hb, NB + 1).astype(int)
    return [np.nanmean(sn[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)] + [np.nanmean(a[e[k]:max(e[k + 1], e[k] + 1)]) for k in range(NB)]

rows, CTX = [], []
for f in sorted(glob.glob(C + '*.npz')):
    key = os.path.basename(f)[:-4]; z = np.load(f); lab = L[L.radar_key == key].reset_index(drop=True)
    amp = z['amp'].astype(np.float32); sc = z['scat'].astype(np.float32); mhz = float(str(z['antenna']).split(' ')[0])
    order = np.argsort(lab.distance.values); elig = []
    for i in order:
        H = lab.thickness[i]
        if not np.isfinite(H) or H <= 0: continue
        hb = min(max(int(H / 0.5), 30), 640)
        if np.isnan(sc[i, :hb]).mean() > 0.2: continue
        elig.append(i)
    EF = np.array([binfeat(sc[i], amp[i], lab.thickness[i]) for i in elig], np.float32); pos = {i: j for j, i in enumerate(elig)}
    for i in order:
        H = lab.thickness[i]
        if not np.isfinite(H) or H < 15 or not np.isfinite(lab.temperate_frac[i]) or np.isnan(sc[i, :int(H / 0.5)]).mean() > 0.2 or i not in pos: continue
        j = pos[i]; nb = np.clip(np.arange(j - K, j + K + 1), 0, len(elig) - 1)
        rows.append(dict(g=key.split('-')[0], mhz=mhz, H=float(H), y=float(lab.temperate_frac[i]), F=EF[j])); CTX.append(np.nanmean(EF[nb], 0))
D = pd.DataFrame(rows); F = np.vstack(D.F.values); CX = np.vstack(CTX); G = D.g.values; y = D.y.values; N = len(D)
print('traces', N, flush=True)

def normalize(A, tr, mode):
    Z = np.empty_like(A)
    if mode == 'T':
        for g in np.unique(G):
            m = G == g; Z[m] = (A[m] - np.nanmean(A[m], 0)) / (np.nanstd(A[m], 0) + 1e-6)
    else:
        pm, ps = np.nanmean(A[tr], 0), np.nanstd(A[tr], 0) + 1e-6
        for fq in np.unique(D.mhz):
            m = D.mhz.values == fq; t = tr[D.mhz.values[tr] == fq]
            mu, sd = (np.nanmean(A[t], 0), np.nanstd(A[t], 0) + 1e-6) if len(t) else (pm, ps); Z[m] = (A[m] - mu) / sd
    return Z

def sub(idx, seed, cap=2000):
    rng = np.random.default_rng(seed); return np.concatenate([rng.choice(idx[G[idx] == g], min((G[idx] == g).sum(), cap), replace=False) for g in np.unique(G[idx])])
def reg(seed): return HGR(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed)
def clf(seed): return HGC(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=seed)
def two_stage(X, tr_s, te, seed):
    c = clf(seed).fit(X[tr_s], (y[tr_s] >= 0.05).astype(int)); tp = tr_s[y[tr_s] >= 0.05]
    return c.predict_proba(X[te])[:, 1] * np.clip(reg(seed).fit(X[tp], y[tp]).predict(X[te]), 0, 1)

R, PRED = {}, {}; allidx = np.arange(N); base = np.column_stack([D.H.values, D.mhz.values])
for seed in SEEDS:
    P = {k: np.zeros(N) for k in ('Mfz_I', 'M2s_I', 'Mfz_T', 'M2s_T', 'ctx_I')}
    for g in np.unique(G):
        te = allidx[G == g]; tr = allidx[G != g]; ts = sub(tr, seed)
        for mode in ('I', 'T'):
            X = np.column_stack([base, normalize(F, tr, mode)])
            P[f'Mfz_{mode}'][te] = np.clip(reg(seed).fit(X[ts], y[ts]).predict(X[te]), 0, 1); P[f'M2s_{mode}'][te] = two_stage(X, ts, te, seed)
        Xc = np.column_stack([base, normalize(F, tr, 'I'), normalize(CX, tr, 'I')]); P['ctx_I'][te] = two_stage(Xc, ts, te, seed)
        print('seed', seed, g, flush=True)
    per = pd.DataFrame({k: pd.Series(np.abs(v - y)).groupby(G).mean() for k, v in P.items()})
    R[seed] = dict(macro=per.mean().to_dict(), per_glacier=per.round(4).to_dict()); PRED[seed] = P
    print('RESULT', seed, json.dumps(R[seed]['macro']), flush=True)
    json.dump(R, open(f'{OUT}/gbm6_results.json', 'w'), indent=1)
    pd.DataFrame({'glacier': G, 'y': y, **P}).to_parquet(f'{OUT}/gbm6_preds_seed{seed}.parquet')
